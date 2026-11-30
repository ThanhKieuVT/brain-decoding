"""Train lại NICE và ATM-S trên THINGS-EEG2, giữ đúng vòng train của code gốc.

Khác code gốc ở đúng ba điểm, đều để tuân thủ quy tắc 1.4 của PLAN.md và để tái lập được:
1. Seed được cố định và ghi lại (code gốc không cố định).
2. ATM không chọn checkpoint theo độ chính xác test. Hàm trả về embedding test của
   ``keep_last`` epoch cuối, để báo cáo epoch cuối và trung bình 10 epoch cuối. Nếu có tập
   validation thì trả thêm checkpoint có loss validation nhỏ nhất.
3. Embedding test của các epoch được lưu lại để chạy control và PRR sau này.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from brain.decoders.eeg_models import NICE_LOGIT_SCALE, NiceEncoder, build_atms, nice_weights_init

__all__ = [
    "set_seed",
    "TrainResult",
    "nice_loss",
    "train_nice",
    "train_atm",
    "retrieval_topk",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainResult:
    """Kết quả một lần train. Embedding test có dạng (200, d), chưa chuẩn hoá."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int | None = None  # theo loss validation, đếm từ 1
    test_emb_best: np.ndarray | None = None
    test_emb_by_epoch: dict[int, np.ndarray] = field(default_factory=dict)  # các epoch cuối
    best_state: dict | None = None
    seconds: float = 0.0


def _embed(model, x: np.ndarray, device, batch: int = 400, subject_id: int | None = None):
    """Embedding ở chế độ eval. ``subject_id`` chỉ dùng cho ATM."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.as_tensor(np.asarray(x[i : i + batch]), dtype=torch.float32, device=device)
            if subject_id is None:
                out.append(model(xb).float().cpu().numpy())
            else:
                sid = torch.full((xb.shape[0],), subject_id, dtype=torch.long, device=device)
                out.append(model(xb, sid).float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- NICE


def nice_loss(eeg_feat: torch.Tensor, img_feat: torch.Tensor) -> torch.Tensor:
    """Loss của NICE: chuẩn hoá L2 cả hai phía, logit cố định 1/0,07, CE hai chiều chia đôi."""
    e = eeg_feat / eeg_feat.norm(dim=1, keepdim=True)
    i = img_feat / img_feat.norm(dim=1, keepdim=True)
    logits = NICE_LOGIT_SCALE * e @ i.t()
    labels = torch.arange(e.shape[0], device=e.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


def train_nice(
    train_x: np.ndarray,
    train_img: np.ndarray,
    val_x: np.ndarray,
    val_img: np.ndarray,
    test_x: np.ndarray,
    epochs: int = 200,
    batch_size: int = 1000,
    lr: float = 2e-4,
    seed: int = 0,
    device: str = "cuda",
    keep_last: int = 10,
    log=print,
) -> TrainResult:
    """Vòng train của ``IE.train`` trong ``nice_stand.py``.

    Chọn checkpoint theo ``vloss <= best`` (loss validation tính trên toàn bộ tập validation
    trong một batch, như code gốc khi tập validation nhỏ hơn batch size).
    """
    set_seed(seed)
    t0 = time.time()
    model = NiceEncoder().to(device)
    model.apply(nice_weights_init)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.999))
    # Dữ liệu train (khoảng 1 GB) nằm sẵn trên thiết bị. DataLoader chỉ sinh chỉ số, với
    # cùng generator, nên thứ tự batch giống hệt DataLoader(TensorDataset, shuffle=True) cũ
    # nhưng không phải gom từng mẫu trên CPU.
    xt = torch.as_tensor(np.asarray(train_x), dtype=torch.float32, device=device)
    it = torch.as_tensor(np.asarray(train_img), dtype=torch.float32, device=device)
    loader = torch.utils.data.DataLoader(
        torch.arange(len(xt)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    vx = torch.as_tensor(val_x, dtype=torch.float32, device=device)
    vi = torch.as_tensor(val_img, dtype=torch.float32, device=device)
    res, best = TrainResult(), np.inf
    for e in range(epochs):
        model.train()
        losses = []
        for bi in loader:
            bi = bi.to(device)
            loss = nice_loss(model(xt[bi]), it[bi])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vloss = nice_loss(model(vx), vi).item()
        res.train_loss.append(float(np.mean(losses)))
        res.val_loss.append(vloss)
        if vloss <= best:
            best, res.best_epoch = vloss, e + 1
            res.best_state = copy.deepcopy(model.state_dict())
        if e >= epochs - keep_last:
            res.test_emb_by_epoch[e + 1] = _embed(model, test_x, device)
        if (e + 1) % 10 == 0 or e == 0:
            log(f"epoch {e + 1}/{epochs}  train {res.train_loss[-1]:.4f}  val {vloss:.4f}")
    model.load_state_dict(res.best_state)
    res.test_emb_best = _embed(model, test_x, device)
    res.seconds = time.time() - t0
    return res


# ---------------------------------------------------------------- ATM


def train_atm(
    mods: dict,
    train_x: np.ndarray,
    train_img_idx: np.ndarray,
    img_feats: np.ndarray,
    text_feats: np.ndarray,
    test_x: np.ndarray,
    subject_id: int,
    val_x: np.ndarray | None = None,
    val_img_idx: np.ndarray | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 3e-4,
    seed: int = 0,
    device: str = "cuda",
    keep_last: int = 10,
    images_per_concept: int = 10,
    log=print,
) -> TrainResult:
    """Vòng ``train_model`` của ``ATMS_retrieval.py``.

    ``train_x``: mỗi lần lặp là một mẫu (N, 63, 250); ``train_img_idx``: chỉ số ảnh của mẫu.
    Đặc trưng ảnh và text lấy từ ``ViT-H-14_features_train.pt`` (đã chuẩn hoá).
    Loss = 0,99 * ClipLoss(eeg, ảnh) + 0,01 * ClipLoss(eeg, text), ``logit_scale`` được train.
    DataLoader: ``shuffle=True, drop_last=True`` như code gốc.
    """
    set_seed(seed)
    t0 = time.time()
    model = build_atms(mods).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    img_t = torch.as_tensor(img_feats, dtype=torch.float32, device=device)
    txt_t = torch.as_tensor(text_feats, dtype=torch.float32, device=device)
    n = len(train_x)
    loader = torch.utils.data.DataLoader(
        torch.arange(n),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
    )
    sid = lambda b: torch.full((b,), subject_id, dtype=torch.long, device=device)  # noqa: E731

    def loss_on(xb, idx):
        feats = model(xb, sid(xb.shape[0])).float()
        img_loss = model.loss_func(feats, img_t[idx], model.logit_scale)
        txt_loss = model.loss_func(feats, txt_t[idx // images_per_concept], model.logit_scale)
        return 0.99 * img_loss + 0.01 * txt_loss

    res, best = TrainResult(), np.inf
    for e in range(epochs):
        model.train()
        losses = []
        for b in loader:
            bi = b.numpy()
            xb = torch.as_tensor(np.asarray(train_x[bi]), dtype=torch.float32, device=device)
            idx = torch.as_tensor(train_img_idx[bi], device=device)
            loss = loss_on(xb, idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        res.train_loss.append(float(np.mean(losses)))
        if val_x is not None:
            model.eval()
            vl = []
            with torch.no_grad():
                for i in range(0, len(val_x) - batch_size + 1, batch_size):
                    xb = torch.as_tensor(
                        val_x[i : i + batch_size], dtype=torch.float32, device=device
                    )
                    idx = torch.as_tensor(val_img_idx[i : i + batch_size], device=device)
                    vl.append(loss_on(xb, idx).item())
            vloss = float(np.mean(vl))
            res.val_loss.append(vloss)
            if vloss <= best:
                best, res.best_epoch = vloss, e + 1
                res.best_state = copy.deepcopy(model.state_dict())
        if e >= epochs - keep_last:
            res.test_emb_by_epoch[e + 1] = _embed(model, test_x, device, subject_id=subject_id)
        vtxt = f"  val {res.val_loss[-1]:.4f}" if res.val_loss else ""
        log(f"epoch {e + 1}/{epochs}  train {res.train_loss[-1]:.4f}{vtxt}")
    if res.best_state is not None:
        model.load_state_dict(res.best_state)
        res.test_emb_best = _embed(model, test_x, device, subject_id=subject_id)
    res.seconds = time.time() - t0
    return res


# ---------------------------------------------------------------- đánh giá


def retrieval_topk(
    pred: np.ndarray, candidates: np.ndarray, ks=(1, 5), normalize_pred: bool = True
) -> dict[int, np.ndarray]:
    """Top-k trên 200 ứng viên bằng tích vô hướng, như phần test của NICE và ATM.

    NICE: chuẩn hoá embedding EEG, nhân với đặc trưng đích giữ nguyên độ dài.
    ATM: nhân thẳng với đặc trưng ảnh đã chuẩn hoá; chuẩn hoá EEG không đổi thứ hạng.
    """
    p = np.asarray(pred, dtype=np.float64)
    if normalize_pred:
        p = p / np.linalg.norm(p, axis=1, keepdims=True)
    s = p @ np.asarray(candidates, dtype=np.float64).T
    rank = (s > np.diag(s)[:, None]).sum(axis=1)
    return {k: (rank < k).astype(float) for k in ks}

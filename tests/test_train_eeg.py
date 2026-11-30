"""Kiểm tra vòng train NICE/ATM trên dữ liệu giả, CPU, vài epoch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from brain.decoders.eeg_models import NiceEncoder  # noqa: E402
from brain.decoders.train_eeg import nice_loss, retrieval_topk, train_atm, train_nice  # noqa: E402


def _fake(n_img=60, d=32, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    feats = rng.standard_normal((n_img, d)).astype(np.float32)
    mix = rng.standard_normal((d, 63 * 250)).astype(np.float32) / np.sqrt(d)
    x = (feats @ mix).reshape(n_img, 63, 250) + noise * rng.standard_normal((n_img, 63, 250))
    return x.astype(np.float32), feats


def test_nice_encoder_shape_and_loss():
    m = NiceEncoder()
    y = m(torch.zeros(3, 63, 250))
    assert y.shape == (3, 768)
    loss = nice_loss(torch.randn(5, 8), torch.randn(5, 8))
    assert loss.item() > 0


def test_train_nice_runs_and_keeps_best():
    x, f = _fake()
    img = np.pad(f, ((0, 0), (0, 768 - f.shape[1])))
    res = train_nice(
        x[:40],
        img[:40],
        x[40:50],
        img[40:50],
        x[50:],
        epochs=3,
        batch_size=16,
        device="cpu",
        keep_last=2,
        log=lambda *_: None,
    )
    assert len(res.val_loss) == 3 and res.best_epoch == int(np.argmin(res.val_loss)) + 1
    assert sorted(res.test_emb_by_epoch) == [2, 3] and res.test_emb_best.shape == (10, 768)


def test_train_atm_loop_with_stub_modules():
    """Thay lớp con của ATM bằng bản tối giản để kiểm tra vòng train (không cần repo ATM)."""
    nn = torch.nn

    class Emb(nn.Module):
        def __init__(self, c_in, d_model, *a, num_subjects=None, **k):
            super().__init__()
            self.lin, self.subj = nn.Linear(c_in, d_model), nn.Embedding(num_subjects, d_model)

        def forward(self, x, mark, sid):
            return torch.cat([self.subj(sid)[:, None], self.lin(x)], dim=1)

    class Enc(nn.Module):
        def __init__(self, layers, norm_layer=None):
            super().__init__()
            self.norm = norm_layer

        def forward(self, x, attn_mask=None):
            return self.norm(x), None

    class Dummy(nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

    class Clip(nn.Module):
        def forward(self, a, b, scale):
            logits = scale * a @ b.t()
            lab = torch.arange(a.shape[0])
            return (
                nn.functional.cross_entropy(logits, lab)
                + nn.functional.cross_entropy(logits.t(), lab)
            ) / 2

    mods = dict(
        DataEmbedding=Emb,
        Encoder=Enc,
        EncoderLayer=Dummy,
        AttentionLayer=Dummy,
        FullAttention=Dummy,
        ClipLoss=Clip,
    )
    x, f = _fake(n_img=40)
    img = np.pad(f, ((0, 0), (0, 1024 - f.shape[1])))
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    txt = img[::10]
    res = train_atm(
        mods,
        x[:30],
        np.arange(30),
        img,
        txt,
        x[30:],
        subject_id=1,
        val_x=x[:16],
        val_img_idx=np.arange(16),
        epochs=2,
        batch_size=8,
        device="cpu",
        keep_last=1,
        log=lambda *_: None,
    )
    assert list(res.test_emb_by_epoch) == [2] and res.test_emb_by_epoch[2].shape == (10, 1024)
    assert res.best_epoch in (1, 2)


def test_retrieval_topk_perfect_and_chance():
    c = np.eye(20)
    assert retrieval_topk(c, c)[1].mean() == 1.0
    r = retrieval_topk(
        np.random.default_rng(0).standard_normal((200, 64)),
        np.random.default_rng(1).standard_normal((200, 64)),
    )
    assert r[1].mean() < 0.05


def test_nice_batch_order_matches_dataloader():
    """Chỉ số từ DataLoader(arange) giống thứ tự của DataLoader(TensorDataset) cũ."""
    n, bs, seed = 2503, 1000, 0
    x = torch.arange(n) * 10
    old = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x),
        batch_size=bs,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    new = torch.utils.data.DataLoader(
        torch.arange(n),
        batch_size=bs,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    for _ in range(3):  # nhiều epoch: trạng thái generator phải đi cùng nhau
        batches_old = [b[0] for b in old]
        batches_new = [x[b] for b in new]
        assert len(batches_old) == len(batches_new)
        for a, b in zip(batches_old, batches_new, strict=True):
            assert torch.equal(a, b)


def _fake_atm_repo(root, layout):
    """Repo ATM giả với một trong hai cấu trúc thư mục; mỗi module chỉ có tên lớp cần import."""
    base = root / ("Retrieval" if layout == "retrieval" else "models")
    (base / "subject_layers").mkdir(parents=True)
    tag = f"'{layout}'"
    (base / "loss.py").write_text(f"class ClipLoss:\n    src = {tag}\n")
    files = {
        "Embed.py": ["DataEmbedding"],
        "SelfAttention_Family.py": ["AttentionLayer", "FullAttention"],
        "Transformer_EncDec.py": ["Encoder", "EncoderLayer"],
    }
    for f, classes in files.items():
        body = "".join(f"class {c}:\n    src = {tag}\n" for c in classes)
        (base / "subject_layers" / f).write_text(body)
    if layout == "models":
        (base / "__init__.py").write_text("")
        (base / "subject_layers" / "__init__.py").write_text("")
    return root


def test_load_atm_modules_both_layouts(tmp_path):
    from brain.decoders.eeg_models import load_atm_modules

    old = load_atm_modules(_fake_atm_repo(tmp_path / "old", "retrieval"))
    new = load_atm_modules(_fake_atm_repo(tmp_path / "new", "models"))
    old_again = load_atm_modules(tmp_path / "old")  # đổi qua lại trong cùng một phiên
    assert old["layout"] == "retrieval" and new["layout"] == "models"
    assert old["DataEmbedding"].src == "retrieval" and old["ClipLoss"].src == "retrieval"
    assert new["DataEmbedding"].src == "models" and new["Encoder"].src == "models"
    assert old_again["DataEmbedding"].src == "retrieval"
    with pytest.raises(FileNotFoundError):
        load_atm_modules(tmp_path)

"""Encoder EEG của NICE và ATM-S, chép từ code gốc để train lại đúng kiến trúc.

Nguồn (commit ghi trong ``third_party/VERSIONS.md``):
- NICE @ a7709d8, ``nice_stand.py``: ``PatchEmbedding``, ``Enc_eeg``, ``Proj_eeg``,
  ``weights_init_normal``. ``Rearrange`` của einops được thay bằng phép đổi trục tương
  đương (không có tham số), để không cần einops.
- ATM @ c892f70 (``ATM_PAPER_COMMIT``), ``Retrieval/ATMS_retrieval.py``: ``Config``,
  ``iTransformer``, ``PatchEmbedding``, ``Proj_eeg``, ``ATMS``. Phần này giống hệt ở 49cb3a2.
  Các lớp con (``DataEmbedding``, ``Encoder``, ``FullAttention``, ``ClipLoss``) được import
  thẳng từ repo ATM đã clone, qua ``load_atm_modules``. Giữa c892f70 và 49cb3a2, các lớp con
  chỉ khác nhau ở positional embedding trong ``DataEmbedding`` (xem ``ATM_PAPER_COMMIT``).

Hai chi tiết của code gốc được giữ nguyên vì ảnh hưởng đến kết quả:
- NICE: ``logit_scale`` không nằm trong optimizer, nên cố định ở 1/0,07. ``Proj_img`` trả về
  chính đầu vào, nên đặc trưng ảnh chỉ được chuẩn hoá L2.
- ATM: ``ClipLoss`` nhân thẳng với ``logit_scale`` (không lấy exp), và ``logit_scale`` được train.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import init

__all__ = [
    "NiceEncoder",
    "nice_weights_init",
    "NICE_LOGIT_SCALE",
    "load_atm_modules",
    "build_atms",
    "ATM_PAPER_COMMIT",
]

NICE_LOGIT_SCALE = 1 / 0.07  # exp(log(1/0,07)), tham số không được tối ưu trong NICE


class _ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class _ToTokens(nn.Module):
    """Tương đương ``Rearrange('b e (h) (w) -> b (h w) e')``."""

    def forward(self, x):
        return x.flatten(2).transpose(1, 2)


class _Flatten(nn.Module):
    def forward(self, x):
        return x.contiguous().view(x.size(0), -1)


def _patch_embedding(emb_size: int = 40, n_channels: int = 63) -> nn.Sequential:
    """``PatchEmbedding`` của NICE (ATM dùng y hệt, chỉ thêm ``unsqueeze(1)``)."""
    return nn.Sequential(
        nn.Conv2d(1, 40, (1, 25), (1, 1)),
        nn.AvgPool2d((1, 51), (1, 5)),
        nn.BatchNorm2d(40),
        nn.ELU(),
        nn.Conv2d(40, 40, (n_channels, 1), (1, 1)),
        nn.BatchNorm2d(40),
        nn.ELU(),
        nn.Dropout(0.5),
        nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
        _ToTokens(),
    )


def _proj(embedding_dim: int, proj_dim: int, drop_proj: float = 0.5) -> nn.Sequential:
    """``Proj_eeg`` của NICE (proj_dim 768) và ATM (proj_dim 1024)."""
    return nn.Sequential(
        nn.Linear(embedding_dim, proj_dim),
        _ResidualAdd(
            nn.Sequential(nn.GELU(), nn.Linear(proj_dim, proj_dim), nn.Dropout(drop_proj))
        ),
        nn.LayerNorm(proj_dim),
    )


class NiceEncoder(nn.Module):
    """``Proj_eeg(Enc_eeg(x))`` của NICE. Đầu vào (B, 63, 250), đầu ra (B, 768)."""

    def __init__(self, n_channels: int = 63, proj_dim: int = 768):
        super().__init__()
        self.enc_eeg = nn.Sequential(_patch_embedding(40, n_channels), _Flatten())
        self.proj_eeg = _proj(1440, proj_dim)

    def forward(self, x):
        return self.proj_eeg(self.enc_eeg(x.unsqueeze(1)))


def nice_weights_init(m: nn.Module) -> None:
    """``weights_init_normal`` của NICE."""
    name = m.__class__.__name__
    if name.find("Conv") != -1 or name.find("Linear") != -1:
        init.normal_(m.weight.data, 0.0, 0.02)
    elif name.find("BatchNorm") != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


ATM_PAPER_COMMIT = "c892f7033f84cbc24e2808a23eaedf13320a48ee"
"""Bản sớm nhất còn trên GitHub (12/2025). Ở bản này ``DataEmbedding`` chỉ cộng positional
embedding khi có ``x_mark``; ATM-S truyền ``x_mark=None`` nên không có positional embedding.
Từ commit 61fc9c3 (24/12/2025) positional embedding luôn được cộng. Dự án dùng bản này vì nó
gần nhất với code đã tạo ra số trong bài báo."""


def load_atm_modules(atm_repo: str | Path) -> dict:
    """Import các lớp con của ATM từ repo đã clone (cần ``einops`` và ``reformer_pytorch``).

    Nhận cả hai cấu trúc thư mục:
    - bản cũ (``ATM_PAPER_COMMIT``): ``Retrieval/loss.py``, ``Retrieval/subject_layers/``;
    - bản mới (từ 22c84ad): ``models/loss.py``, ``models/subject_layers/``.
    Khoá ``"layout"`` trong kết quả cho biết đã nạp bản nào.
    """
    repo = Path(atm_repo).resolve()
    if (repo / "Retrieval" / "subject_layers").is_dir():
        layout, root, pkg = "retrieval", repo / "Retrieval", ""
    elif (repo / "models" / "subject_layers").is_dir():
        layout, root, pkg = "models", repo, "models."
    else:
        raise FileNotFoundError(f"Không thấy subject_layers trong {repo}")
    # Xoá module cùng tên đã nạp từ bản khác, để không trộn hai phiên bản trong một phiên chạy.
    for name in list(sys.modules):
        if name.split(".")[0] in {"models", "subject_layers", "loss", "utils"}:
            mod_file = getattr(sys.modules[name], "__file__", None) or ""
            if not mod_file.startswith(str(root)):
                del sys.modules[name]
    for p in (str(repo), str(repo / "Retrieval")):
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(root))
    import importlib

    def get(mod, attr):
        return getattr(importlib.import_module(pkg + mod), attr)

    ClipLoss = get("loss", "ClipLoss")
    DataEmbedding = get("subject_layers.Embed", "DataEmbedding")
    AttentionLayer = get("subject_layers.SelfAttention_Family", "AttentionLayer")
    FullAttention = get("subject_layers.SelfAttention_Family", "FullAttention")
    Encoder = get("subject_layers.Transformer_EncDec", "Encoder")
    EncoderLayer = get("subject_layers.Transformer_EncDec", "EncoderLayer")

    return {
        "layout": layout,
        "ClipLoss": ClipLoss,
        "DataEmbedding": DataEmbedding,
        "AttentionLayer": AttentionLayer,
        "FullAttention": FullAttention,
        "Encoder": Encoder,
        "EncoderLayer": EncoderLayer,
    }


def build_atms(mods: dict, num_subjects: int = 2) -> nn.Module:
    """Dựng ``ATMS`` như code gốc. ``mods`` lấy từ ``load_atm_modules``.

    Giữ nguyên ``num_subjects=2`` mặc định của ``ATMS.__init__`` và của ``iTransformer``
    (10): subject id lấy từ tên ``sub-XX``.
    """
    cfg = dict(
        seq_len=250,
        d_model=250,
        embed="timeF",
        freq="h",
        dropout=0.25,
        factor=1,
        n_heads=4,
        e_layers=1,
        d_ff=256,
        activation="gelu",
        output_attention=False,
    )

    class ITransformer(nn.Module):
        def __init__(self, n_subj: int = 10):
            super().__init__()
            self.enc_embedding = mods["DataEmbedding"](
                cfg["seq_len"],
                cfg["d_model"],
                cfg["embed"],
                cfg["freq"],
                cfg["dropout"],
                joint_train=False,
                num_subjects=n_subj,
            )
            self.encoder = mods["Encoder"](
                [
                    mods["EncoderLayer"](
                        mods["AttentionLayer"](
                            mods["FullAttention"](
                                False,
                                cfg["factor"],
                                attention_dropout=cfg["dropout"],
                                output_attention=cfg["output_attention"],
                            ),
                            cfg["d_model"],
                            cfg["n_heads"],
                        ),
                        cfg["d_model"],
                        cfg["d_ff"],
                        dropout=cfg["dropout"],
                        activation=cfg["activation"],
                    )
                    for _ in range(cfg["e_layers"])
                ],
                norm_layer=torch.nn.LayerNorm(cfg["d_model"]),
            )

        def forward(self, x_enc, x_mark_enc, subject_ids=None):
            enc_out = self.enc_embedding(x_enc, x_mark_enc, subject_ids)
            enc_out, _ = self.encoder(enc_out, attn_mask=None)
            return enc_out[:, :63, :]

    class ATMS(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = ITransformer()
            self.subject_wise_linear = nn.ModuleList(
                [nn.Linear(cfg["d_model"], 250) for _ in range(num_subjects)]
            )  # không dùng trong forward, giữ để số tham số khớp code gốc
            self.enc_eeg = nn.Sequential(_patch_embedding(40, 63), _Flatten())
            self.proj_eeg = _proj(1440, 1024)
            self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
            self.loss_func = mods["ClipLoss"]()

        def forward(self, x, subject_ids):
            x = self.encoder(x, None, subject_ids)
            return self.proj_eeg(self.enc_eeg(x.unsqueeze(1)))

    return ATMS()

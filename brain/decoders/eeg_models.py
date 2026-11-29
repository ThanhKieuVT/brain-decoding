"""Encoder EEG của NICE và ATM-S, chép từ code gốc để train lại đúng kiến trúc.

Nguồn (commit ghi trong ``third_party/VERSIONS.md``):
- NICE @ a7709d8, ``nice_stand.py``: ``PatchEmbedding``, ``Enc_eeg``, ``Proj_eeg``,
  ``weights_init_normal``. ``Rearrange`` của einops được thay bằng phép đổi trục tương
  đương (không có tham số), để không cần einops.
- ATM @ 49cb3a2, ``Retrieval/ATMS_retrieval.py``: ``Config``, ``iTransformer``,
  ``PatchEmbedding``, ``Proj_eeg``, ``ATMS``. Các lớp con (``DataEmbedding``, ``Encoder``,
  ``FullAttention``, ``ClipLoss``) được import thẳng từ repo ATM đã clone, qua
  ``load_atm_modules``.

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


def load_atm_modules(atm_repo: str | Path) -> dict:
    """Import các lớp con của ATM từ repo đã clone (cần ``einops`` và ``reformer_pytorch``)."""
    root = str(Path(atm_repo).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from models.loss import ClipLoss
    from models.subject_layers.Embed import DataEmbedding
    from models.subject_layers.SelfAttention_Family import AttentionLayer, FullAttention
    from models.subject_layers.Transformer_EncDec import Encoder, EncoderLayer

    return {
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

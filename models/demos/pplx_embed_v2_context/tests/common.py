# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the pplx-embed-v2-context PCC tests."""

from __future__ import annotations

import torch
from loguru import logger

import ttnn
from models.demos.pplx_embed_v2_context.tt.text_model import build_text_inputs, pack_hidden, unpack_hidden

PCC_BAR = 0.995

# Logical sequence lengths: 1 (pads to one tile), tile-aligned and non-aligned, up to 8192.
SEQ_LENS = [1, 32, 77, 128, 511, 1000, 2048, 8192]
# Padded batch-2 case: different real lengths in one batch.
BATCH2_LENS = [333, 128]


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    if torch.equal(a, b):
        return 1.0
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def valid_rows(x: torch.Tensor, lengths) -> torch.Tensor:
    """[B, L, ...] -> concatenation of each row's first lengths[b] tokens."""
    return torch.cat([x[b, :n] for b, n in enumerate(lengths)], dim=0)


def valid_pcc(tt: torch.Tensor, ref: torch.Tensor, lengths) -> float:
    return pcc(valid_rows(tt, lengths), valid_rows(ref, lengths))


WINDOW = 64  # pooled-window gate: non-overlapping 64-token windows
WINDOW_COS_BAR = 0.99


def window_cosines(tt: torch.Tensor, ref: torch.Tensor, window: int = WINDOW) -> torch.Tensor:
    """tt/ref [L, H] -> cosine(mean-pooled tt, mean-pooled ref) per consecutive non-overlapping
    window of `window` tokens; a last partial window (L % window tokens) is included, so every token
    is in exactly one window (L < window gives one window over all tokens)."""
    tt, ref = tt.double(), ref.double()
    n = tt.shape[0]
    cuts = list(range(0, n, window)) + [n]
    pt = torch.stack([tt[a:b].mean(0) for a, b in zip(cuts[:-1], cuts[1:])])
    pr = torch.stack([ref[a:b].mean(0) for a, b in zip(cuts[:-1], cuts[1:])])
    return torch.nn.functional.cosine_similarity(pt, pr, dim=-1)


def stack_metrics(tt: torch.Tensor, ref: torch.Tensor) -> dict:
    """Gate and informational metrics of one sequence's stack output, tt/ref [L, H]."""
    tt, ref = tt.double(), ref.double()
    cos = torch.nn.functional.cosine_similarity(tt, ref, dim=-1)
    return {
        "pcc": pcc(tt, ref),
        "min_window_cos": window_cosines(tt, ref).min().item(),
        "token_cos_min": cos.min().item(),
        "token_cos_p1": torch.quantile(cos, 0.01).item() if cos.numel() > 1 else cos.min().item(),
        "token_cos_p50": cos.median().item(),
    }


def format_metrics(m: dict) -> str:
    return (
        f"pcc={m['pcc']:.6f} min_window64_cos={m['min_window_cos']:.6f} token_cos p50={m['token_cos_p50']:.6f} "
        f"p1={m['token_cos_p1']:.4f} min={m['token_cos_min']:.4f}"
    )


def report(name: str, value: float, lengths, extra: str = "") -> None:
    logger.info(f"PCC {name} lengths={list(lengths)}: {value:.6f} {extra}")


def to_device_packed(x: torch.Tensor, s_pad: int, device, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """Host [B, L, H] -> device packed [1, 1, B*S_pad, H] TILE."""
    return ttnn.from_torch(pack_hidden(x.float(), s_pad), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def from_device_packed(t: ttnn.Tensor, batch: int, s_pad: int, seq_len: int) -> torch.Tensor:
    return unpack_hidden(ttnn.to_torch(t).float(), batch, s_pad, seq_len)


def inputs_for(device, ref, with_ids: bool = False):
    ids, mask = ref.input_ids, ref.attention_mask
    batch, seq_len = ids.shape
    return build_text_inputs(device, batch, seq_len, mask, ids if with_ids else None)

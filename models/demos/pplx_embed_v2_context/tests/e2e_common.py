# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the end-to-end (full model) tests: TT embedder vs HF fp32 encode*."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from loguru import logger

COS_BAR = 0.99  # per chunk / query / band cosine, projected float vectors and int8 vectors


def e2e_metrics(tt_int8, tt_projected, ref) -> dict:
    """Per-row lists of [chunks, D] (TT int8, TT projected float) vs the HF reference dict."""
    cos_f = torch.cat(
        [F.cosine_similarity(a.double(), b.double(), dim=-1) for a, b in zip(tt_projected, ref["projected"])]
    )
    cos_i = torch.cat([F.cosine_similarity(a.double(), b.double(), dim=-1) for a, b in zip(tt_int8, ref["int8"])])
    eq = torch.cat([(a == b).flatten() for a, b in zip(tt_int8, ref["int8"])]).float()
    worst = int(cos_f.argmin())
    return {
        "vectors": cos_f.numel(),
        "min_cos_float": cos_f.min().item(),
        "worst_vector": worst,
        "min_cos_int8": cos_i.min().item(),
        "int8_exact_frac": eq.mean().item(),
        "int8_max_abs_diff": max((a - b).abs().max().item() for a, b in zip(tt_int8, ref["int8"])),
        "hf_seconds": ref.get("seconds", float("nan")),
        "cos_float": cos_f,
    }


def log_metrics(name: str, m: dict, tt_seconds: float | None = None, extra: str = "") -> None:
    t = f" tt_s={tt_seconds:.2f}" if tt_seconds is not None else ""
    logger.info(
        f"E2E {name}: vectors={m['vectors']} min_cos_float={m['min_cos_float']:.6f} (vector {m['worst_vector']}) "
        f"min_cos_int8={m['min_cos_int8']:.6f} int8_exact={m['int8_exact_frac']:.4f} "
        f"int8_max_abs_diff={m['int8_max_abs_diff']:.0f} hf_s={m['hf_seconds']:.2f}{t} {extra}"
    )


def check_shapes(tt_rows, ref) -> None:
    assert [tuple(r.shape) for r in tt_rows] == [tuple(r.shape) for r in ref["int8"]]


def normalized(rows) -> list[torch.Tensor]:
    """HF's normalize_embeddings=True applied to int8 rows (F.normalize, p=2, dim=-1)."""
    return [F.normalize(torch.as_tensor(r).float(), p=2, dim=-1) for r in rows]


def ranking(scores: torch.Tensor) -> torch.Tensor:
    """Indices by descending score per row (stable)."""
    return torch.sort(scores, dim=-1, descending=True, stable=True).indices

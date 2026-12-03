# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Span-length-dependent precision: short spans run on a precise twin of the model.

Pooling over a span of a few tokens exposes the per-token error that long spans average away. Some tokens are
ill-conditioned (a small error anywhere flips their final state), and on them every precision cut of the fast policy
adds up.

The decision is per row and depends only on span and row lengths (documents: chunk_token_spans; queries: the whole
row). A row runs on the twin if it has a valid span shorter than PRECISE_SPAN_ANY tokens, or a valid span shorter than
PRECISE_SPAN tokens in a row of fewer than PRECISE_ROW valid tokens. The twin is the same code, imported a second time
with tt.policy.PRECISE set (fp32 residual, bf16 weights and activations, HiFi4 everywhere, exact-softmax matmul
attention, the GDN through chunk_gated_delta_rule, unfused norms), so every module constant read at import takes its
precise value without touching the fast model's modules. All other rows, e.g. 512-token query rows and documents with
chunks of at least PRECISE_SPAN tokens, run the fast model unchanged. A batch with both kinds of rows is split into a
fast sub-batch and a twin sub-batch (each trimmed to its own longest row) whose outputs are concatenated on device
(SplitInputs in tt/model.py).

A milder step for the fast model: a batch with a valid span shorter than HP_DOWN_SPAN tokens runs the bf16 copy of the
down projection in tt/mlp.py DOWN_BF16_LAYERS (short spans pool few tokens, so per-token error shows). Long-span
batches, e.g. single-chunk 512-token rows, keep the bfp8 weight.
"""

from __future__ import annotations

import importlib
import sys

# A span shorter than PRECISE_SPAN tokens takes the twin in a row shorter than PRECISE_ROW tokens. 32 and not 16:
# an ill-conditioned 17-token chunk fails on the fast path.
PRECISE_SPAN = 32
PRECISE_ROW = 64
# A span shorter than this takes the twin at any row length: spans of 1-8 tokens fail often and badly on the fast
# path in long rows (down to a cosine of 0.62), 9-16 fail rarely, and 17-32 hold at least 0.9968. Raising it to 16 or
# more would send 1024-token rows with 15-token chunks to the twin.
PRECISE_SPAN_ANY = 9
HP_DOWN_SPAN = 64
PKG = "models.demos.pplx_embed_v2_context.tt"


def precise_rows(spans, chunk_mask, attention_mask) -> list[int]:
    """Rows that take the twin. spans int [B, C, 2] [start, end), chunk_mask bool [B, C], attention_mask [B, S]."""
    lengths = (spans[..., 1] - spans[..., 0]).long()
    valid = chunk_mask.bool() & (lengths > 0)
    short = (valid & (lengths < PRECISE_SPAN)).any(-1)
    tiny = (valid & (lengths < PRECISE_SPAN_ANY)).any(-1)
    row_len = attention_mask.long().sum(-1)
    sel = (short & (row_len < PRECISE_ROW)) | tiny
    return [int(b) for b in sel.nonzero().flatten()]


def needs_hp_down(spans, chunk_mask) -> bool:
    """Any valid span shorter than HP_DOWN_SPAN tokens. spans int [B, C, 2] [start, end), chunk_mask bool [B, C]."""
    lengths = (spans[..., 1] - spans[..., 0]).long()
    valid = chunk_mask.bool() & (lengths > 0)
    return bool(valid.any()) and int(lengths[valid].min()) < HP_DOWN_SPAN


def sub_features(features: dict, rows: list[int]) -> dict:
    """HF text features restricted to `rows` (in that order), the sequence trimmed to the last valid token of
    those rows (works for any padding side: columns after the last attended position of every kept row are padding
    only). chunk_token_spans / chunk_mask keep the full chunk dimension so both halves pool to the same C_pad."""
    import torch

    idx = torch.tensor(rows, dtype=torch.long)
    batch = features["input_ids"].shape[0]
    out = {}
    for k, v in features.items():
        out[k] = v.index_select(0, idx) if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == batch else v
    m = out["attention_mask"]
    nz = m.long().sum(0).nonzero().flatten()
    keep = int(nz[-1]) + 1 if nz.numel() else 1
    for k in ("input_ids", "attention_mask"):
        out[k] = out[k][:, :keep].contiguous()
    return out


def build_precise_twin(device, **kwargs):
    """A PplxContextualModelTT whose modules are a separate import of this package under the precise policy."""
    own = {k: m for k, m in sys.modules.items() if k == PKG or k.startswith(PKG + ".")}
    for k in own:
        del sys.modules[k]
    try:
        importlib.import_module(PKG + ".policy").PRECISE = True
        mod = importlib.import_module(PKG + ".model")
        twin = mod.PplxContextualModelTT.from_pretrained(device, with_vision=False, **kwargs)
        twin.is_precise_twin = True
    finally:
        fresh = [k for k in sys.modules if k == PKG or k.startswith(PKG + ".")]
        for k in fresh:
            del sys.modules[k]
        sys.modules.update(own)
        for k, m in own.items():  # package attributes (a.b.c -> a.b.c) back to the fast model's modules
            parent, _, child = k.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], child, m)
    return twin

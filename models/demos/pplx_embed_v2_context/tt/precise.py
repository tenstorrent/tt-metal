# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Span-length-dependent precision (precision role, -PPLX iteration 4).

Why: pooling over a 1-5-token span exposes the per-token error that long spans average away. Some tokens are
ill-conditioned (a small error anywhere flips their final state), and on them every precision cut of the fast
policy adds up: integrator_robust tinyc:32 (bench-like tiny32c) int8 min cos head 0.721, all env precision knobs at
max 0.987, + base matmul attention 0.997; every knob group is needed. Spans of >= 17 tokens hold >= 0.9956 on the fast policy.

What: a batch with ANY valid chunk span shorter than PRECISE_SPAN tokens (documents: chunk_token_spans; queries: the
whole row) runs on a precise twin of the model: the same code, imported a second time with the precise env below
(fp32 residual, bf16 weights and activations, HiFi4 everywhere, exact-softmax matmul attention, bring-up GDN and
unfused norms), so every module
constant read at import takes its precise value without touching the fast model's modules. Every other batch,
e.g. the perf512 query rows (one 512-token span each) and documents of >= PRECISE_SPAN-token chunks, runs the fast
model unchanged. The decision depends only on span lengths (allowed by the user, 18:14Z brief).

Env: PPLX_PRECISE_SPAN (default 32; 0 disables the twin), PPLX_PRECISE_ROW (, default 64).

 (per row, not per batch): the per-batch switch sent every real document batch with one short last chunk to the
twin (bench 1024x8 31 -> 344 ms; user 19:54Z DOC SHAPE REGRESSION). Now only rows with a short span AND fewer than
PRECISE_ROW valid tokens take the twin; a mixed batch is split into a fast sub-batch and a twin sub-batch (each trimmed to
its own longest row) whose outputs are concatenated on device (SplitInputs in tt/model.py).
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys

# 32 (NOT 16): at 16 an ill-conditioned 17-token chunk (HF ref norm 2.36) of shortin:8x2048:16:18 fails on the fast path,
# int8 min 0.98368 (0.98680 with GDN L0/2 HiFi2 too; 0.99845 on the twin with 32),.
PRECISE_SPAN = int(os.environ.get("PPLX_PRECISE_SPAN", "32"))
# only rows SHORTER than this many valid tokens take the twin (per row, see precise_rows); 0 = any row.
PRECISE_ROW = int(os.environ.get("PPLX_PRECISE_ROW", "64"))
# twin rows of >= this many valid tokens run the twin with the v2 GDN instead of the bring-up GDN
# (chunk_gated_delta_rule):, twin + v2 GDN: tinyl:8x512:4:8 int8 min 0.99488 (bring-up 0.99544) at
# 65.6 vs 180.7 ms, shortin:32x512 0.99922 (0.99939) at 231.7 vs 866.1 ms; but tinyc:32 (~16-token rows) 0.97926 FAIL
# (bring-up 0.99304). 0 = always the bring-up GDN.
# Same seeds: shortin:32x512 0.98932 vs 0.99778,
# tinyl:16x1024:5:9 0.99166 vs 0.99826, tinyl:32x512:4:8 0.98141 vs 0.98974 -> v2 twin is consistently worse: default OFF.
PRECISE_V2_ROW = int(os.environ.get("PPLX_PRECISE_V2_ROW", "0"))  # OFF: same-seed A/B below
# rows with a span shorter than this many tokens take the twin at ANY row length (1-5-token spans fail
# on the fast path everywhere: see precise_rows).
# 9: spans of 1-8 tokens fail often and badly on the fast path in long rows (: 6-8-token spans down to
# 0.62 in tinyl:8x512:4:8, 4-5 down to 0.64); 9-16 fail rarely (min 0.948 over 371 chunks of tinyl:16x1024:5:9, 0.987 in
# shortin:8x2048:5:10); 17-32 held >= 0.9968. Raising it to 16+ would send the bench's 1024-token rows (15-token chunks)
# to the twin. Residual fast-path risk for 9-16-token spans in rows >= PRECISE_ROW: precision Track 2.
PRECISE_SPAN_ANY = int(os.environ.get("PPLX_PRECISE_SPAN_ANY", "9"))
PKG = "models.demos.pplx_embed_v2_context.tt"

# The precise policy: every env precision switch at its most accurate setting, plus the bring-up attention.
PRECISE_ENV = {
    "PPLX_RESID_DTYPE": "fp32",
    "PPLX_WEIGHT_DTYPE": "bf16",
    "PPLX_MLP_DOWN_WDTYPE": "bf16",
    "PPLX_MM_FID": "hifi4",
    "PPLX_MLP_FIDELITY": "hifi4",
    "PPLX_MLP_DOWN_FID": "hifi4",
    "PPLX_MLP_LOFI_LAYERS": "",
    "PPLX_MLP_H_DTYPE": "bf16",
    "PPLX_MLP_X_DTYPE": "bf16",
    "PPLX_ATTN_X_DTYPE": "bf16",
    "PPLX_GDN_X_DTYPE": "bf16",
    "PPLX_GDN_QKV_BFP8": "0",
    "PPLX_NORM_FID": "hifi4",
    "PPLX_MM_ROW_NORM_FID": "hifi4",
    "PPLX_GNORM_FID": "4",
    "PPLX_CONV2_FID": "4",
    "PPLX_REC_PREP_FID": "4",
    "PPLX_REC_SCAN_FID": "4",
    "PPLX_GATES_FID": "hifi4",
    "PPLX_GATES_FID_BF8": "hifi4",
    "PPLX_MLP_SWIGLU_FP32ACC": "1",
    "PPLX_GDN_O_BF16": "0",
    "PPLX_GDN_PROJ_HIFI2_LAYERS": "",
    "PPLX_GDN_DEFAULT_FLAGS": "",  # no fast-path GDN default flags (outlofi / gatedbf8) in the twin
    "PPLX_GDN_QKV_OUT_BFP8": "0",  # gdn's qkvo8 (port shapes) never in the twin
    "PPLX_REC_FID_SHORT": "",  # no short-row recurrence fidelity cut in the twin
    "PPLX_ATTN_IMPL": "matmul",
    # batched matmul attention (no per-row host loop): bit-identical, tinyc:32 replay 71.5 -> 62.6 ms, shortin:32x512
    # 863.6 -> 854.0
    "PPLX_ATTN_MM_BATCHED": "1",
    # bring-up structure: GDN through chunk_gated_delta_rule (no conv2 / port / fold), unfused add + RMSNorm, ttnn matmuls.
    # Bench tiny32c min proj/int8 (, bench --configs 512x8): twin without these 0.97901/0.97809,
    # + GDN base only 0.98986/0.98819, + all four 0.99824/0.99763
    "PPLX_GDN_IMPL": "base",
    "PPLX_FUSED_ADD_NORM": "0",
    "PPLX_MM_ROW": "0",
    "PPLX_MLP_ADDNORM": "0",
    "PPLX_PRECISE_SPAN": "0",  # the twin never builds a twin of its own
}
# A/B: PPLX_PRECISE_EXTRA="K=V:K=V" adds / overrides twin env entries (probes only)
PRECISE_ENV.update(dict(kv.split("=", 1) for kv in os.environ.get("PPLX_PRECISE_EXTRA", "").split(":") if "=" in kv))


@contextlib.contextmanager
def precise_env(extra: dict | None = None):
    """os.environ = the precise policy (+ extra) for the block (some modules read env at call / program-build time)."""
    env = dict(PRECISE_ENV, **(extra or {}))
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# a batch with a valid chunk span < HP_DOWN_SPAN tokens runs the bf16 copy of the down projection in
# tt/mlp.py MLP_DOWN_BF16_LAYERS (layer 11: its massive-activation output column 0 shares bfp8 exponents with columns 1-15).
# Short spans pool few tokens, so per-token error shows: 9-16-word spans (tinyl:16x1024:9:16) int8 min 0.970 -> 0.985,
# mean 0.99544 -> 0.99587; bench docs worst mean 0.99614 -> 0.99678.
# Long-span rows (spans >= 64 tokens: e.g. single-chunk 512-token rows) keep bfp8 (bf16 down costs +0.4 % perf512).
# 0 = never, a huge value = always.
HP_DOWN_SPAN = int(os.environ.get("PPLX_HP_DOWN_SPAN", "64"))


def needs_hp_down(spans, chunk_mask) -> bool:
    if HP_DOWN_SPAN <= 0:
        return False
    lengths = (spans[..., 1] - spans[..., 0]).long()
    valid = chunk_mask.bool() & (lengths > 0)
    return bool(valid.any()) and int(lengths[valid].min()) < HP_DOWN_SPAN


def needs_precise(spans, chunk_mask) -> bool:
    """spans int [B, C, 2] [start, end), chunk_mask bool [B, C]: any valid span shorter than PRECISE_SPAN tokens."""
    if PRECISE_SPAN <= 0:
        return False
    lengths = (spans[..., 1] - spans[..., 0]).long()
    valid = chunk_mask.bool() & (lengths > 0)
    return bool(valid.any()) and int(lengths[valid].min()) < PRECISE_SPAN


def precise_rows(spans, chunk_mask, attention_mask) -> list[int]:
    """ PER-ROW routing. Row b takes the precise twin iff it has a valid chunk span shorter than
    PRECISE_SPAN tokens AND its valid length (attention_mask sum) is below PRECISE_ROW tokens, OR it has a valid span
    shorter than PRECISE_SPAN_ANY tokens (any row length). Depends only on span and row lengths.
    Evidence: 1-5-token spans fail at ANY row length (1-token spans cos 0.13-0.40 in
    64..512-token rows, 4-5-token spans down to 0.48), spans >= 6 tokens in long rows hold >= 0.995 (shortin 8x1024:6:24
    min 0.99513, 8x2048:16:18 0.99592) but 6-8 fail too with more samples (see PRECISE_SPAN_ANY). Bench document rows never take the twin."""
    if PRECISE_SPAN <= 0:
        return []
    lengths = (spans[..., 1] - spans[..., 0]).long()
    valid = chunk_mask.bool() & (lengths > 0)
    short = (valid & (lengths < PRECISE_SPAN)).any(-1)
    tiny = (valid & (lengths < PRECISE_SPAN_ANY)).any(-1)
    row_len = attention_mask.long().sum(-1)
    sel = (short & (row_len < PRECISE_ROW) if PRECISE_ROW > 0 else short) | tiny
    return [int(b) for b in sel.nonzero().flatten()]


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
    """A PplxContextualModelTT whose modules are a separate import of this package under PRECISE_ENV."""
    own = {k: m for k, m in sys.modules.items() if k == PKG or k.startswith(PKG + ".")}
    for k in own:
        del sys.modules[k]
    try:
        with precise_env():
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

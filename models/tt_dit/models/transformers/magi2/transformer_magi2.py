# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview DiT modules (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_preview.py`): attention
with sinks and output gate, dense swiglu7 MLP, multi-head MoE layer, the 4-stream mHC residual, one transformer layer,
and the pre / post adapters. State dicts are the reference modules' own (`load_torch_state_dict`, strict).

Mesh (see `layers_magi2.py`): rows over the sequence-parallel axis, attention heads (24 -> 6 per device) and the MoE's
12 heads (-> 3 per device) over the tensor-parallel axis, and each MoE head's 256 experts over the sequence-parallel
axis (32 per device): every device routes its own rows, gathers its head group's rows from the ring, runs each of its 32
experts on the rows routed to it (`CoreMultiHeadMoE`), and a reduce-scatter sums the expert groups and returns each device its rows.

Precision follows the reference: residual streams bf16; mHC norm, projections, Sinkhorn and the stream mixes in fp32
rounded to bf16 where the reference rounds; q / k norm and RoPE fp32, attention bf16; linears bf16 in, fp32 accumulate.
"""

from __future__ import annotations

import itertools
import math
import os
import time

import torch
from loguru import logger

import ttnn

from ....layers.module import Module, ModuleList, Parameter
from ....utils import tensor
from .layers_magi2 import (
    MagiLinear,
    MeshLayout,
    ModalityMasks,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    fourier_rope_table,
    head_gate_expand,
    head_perm_matrix,
    hifi4,
    linear_compute,
    matmul,
    merge_heads,
    modality_masks,
    padded_len,
    rope_head_perm,
    sdpa_auto_chunks,
    sdpa_auto_chunks_extra,
    sdpa_single_chunk,
    sdpa_setup,
    select_rows,
    split_heads,
    sumsq,
    swiglu7,
    swiglu7_halves,
    swiglu7_scaled,
    to_bf16,
    to_f32,
)
from . import a36_kernels as a36k
from . import mhc_mix as mix_mod
from . import a69_kernels as a69k
from .mhc_mix import mhc_mix
from .mhc_stats import (PendingStats, coef_consts, coef_res_consts, hres_consts, mhc_coef, mhc_fincoef, mhc_hres,
                        mhc_post_stats, mhc_stats)  # fmt: skip
from .ops_magi2 import MHCSinkhorn, ring_attention_with_sink, sink_tensor
from . import router_fpu as rfpu
from .router_kernel import router_logits as router_kernel_logits
from . import expert_kernel

HIDDEN, HEAD_DIM, HEADS = 3072, 128, 24
MHC_STREAMS = 4
FUSED_MHC_MIX = os.environ.get("MAGI2_MHC_FUSED", "1") != "0"
FOLD_MHC_NORM = os.environ.get("MAGI2_MHC_FOLD", "1") != "0"
# Fused sublayer ops: pre-norms as one fused RMSNorm, q / k norm + RoPE + head split as one op per tensor (head dims
# reordered, see rope_head_perm), v head split and head merge by the nlp head ops, sigmoid gate and swiglu7 fused.
FAST_SUBLAYERS = os.environ.get("MAGI2_FAST_SUBLAYERS", "1") != "0"
# a42 "presk": cores given to the Sinkhorn kernel beside the pre mix (mhc_mix.mhc_mix_sk); the mix gets the rest
# (shared host a42k1, 928 / 1888 rows: 58 cores 0.105 / 0.195 ms, 40: 0.100 / 0.180, 29: 0.098 / 0.178; the two ops
# 0.143 / 0.225)
PRESK_CORES = int(os.environ.get("MAGI2_A42_SKCORES", "29"))
FUSED_QK = os.environ.get("MAGI2_FUSED_QK", "0") == "1"  # fused q / k norm + RoPE: fewer ops, not lossless
# Ring attention program config "<q chunk>,<k chunk>[,<min_blocked_pack_tiles>[,<worker grid width>]]" (a34; unset:
# 128,256, op default pack (0 = default), full width). Lossless: online-softmax order only. Pass A/B name for the same
# config: sdpa_q<q>k<k>[p<pack>][w<width>].
# Default "auto" (a34, job 252346: q chunk and grid width from the local rows, k 512; CFG step -0.8 % test size,
# -4.4 % full size; more accurate vs fp32 at 58k tokens). MAGI2_SDPA= (empty) for the old 128,256.
SDPA_CHUNKS = os.environ.get("MAGI2_SDPA", "auto")
# a59: with auto, the ring SDPA also runs on the reserved CCL row's cores the all-gather leaves free (116 instead of 108
# workers on the 12 x 10 grid: q chunk 192, 2 per core, busiest core 12 Q tiles instead of 14). Default on: -55 to -60 ms
# per full-size step at 160 W (255166); MAGI2_SDPA_EXTRA=0 for the 108-core config.
SDPA_EXTRA = os.environ.get("MAGI2_SDPA_EXTRA", "1") == "1"
# a59, with MAGI2_SDPA_EXTRA: K chunk of the one-Q-chunk-per-core config (e.g. 384: q384 / k384 at full size, -3 % op
# time but RMSE/std 2.5 % vs fp32 on the structured preview sink test, over its 2 % bar; 0, default: q192 / k512)
SDPA_EXTRA_SINGLE_K = int(os.environ.get("MAGI2_SDPA_EXTRA_K1", "0"))
# s24 a71: the time embedding's host sources and device tensors kept alive for 8 calls (no host->device write from a
# temporary torch tensor freed while the write may still be pending; the 10 s device-latents pipeline fails at random,
# 257731 / 257732). Tested: does NOT fix it (257771 lossless fox 33.30, 257774 LP fox 32.50 with it): default off.
EMB_CACHE = os.environ.get("MAGI2_EMB_CACHE", "0") == "1"
# a71: ring SDPA softmax with one constant offset per layer instead of the running row max (SDPAProgramConfig.fixed_max):
# exp(scale * q.k - c), c = the Cauchy-Schwarz bound of the scaled score from the q / k norm weights (|q| <= sqrt(d) *
# max|1 + w_q| after the RMSNorm, RoPE keeps norms), so no exp input exceeds 0. No max reduce, max subtraction or
# rescale; the exp runs on the Q@K^T output in DEST. Same exp and matmul fidelity. Layers whose bound exceeds `limit`
# keep the online softmax (terms below exp(c - 88) of the bound underflow, as terms below the row max do today).
SDPA_FIXMAX = {
    "on": os.environ.get("MAGI2_SDPA_FIXMAX", "1") == "1",  # default on since session 23 (MAGI2_SDPA_FIXMAX=0: online)
    # 50 since session 23: layer 37 (c 54.4) was further from the CPU reference on audio rows with fixmax (257257)
    "limit": float(os.environ.get("MAGI2_SDPA_FIXMAX_LIMIT", "50")),
}


def sdpa_score_bound(q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, head_dim: int) -> float:
    """Upper bound of |q.k| / sqrt(d) for q, k after MAGI's per-head RMSNorm (weights zero-centred, [M * d]) and RoPE:
    sum_c gq_c gk_c qh_c kh_c <= max_c |gq_c gk_c| * |qh| |kh| = max_c |gq_c gk_c| * d (|qh| = sqrt(d) at most)."""
    gq = q_norm_w.float().view(-1, head_dim) + 1.0
    gk = k_norm_w.float().view(-1, head_dim) + 1.0
    prod = (gq.abs().unsqueeze(1) * gk.abs().unsqueeze(0)).amax()  # over modality pairs and channels
    return float(prod) * head_dim**0.5


def sdpa_fixed_offset(bound: float) -> float:
    """The exp offset for a score bound: 2 % + 0.25 margin for bf16 q / k / RoPE rounding, rounded up to 1/8."""
    return math.ceil((bound * 1.02 + 0.25) * 8) / 8


def sdpa_with_fixed_max(pc, c: float):
    """A copy of SDPAProgramConfig `pc` with fixed_max = c."""
    return ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size, sub_core_grids=pc.sub_core_grids,
        q_chunk_size=pc.q_chunk_size, k_chunk_size=pc.k_chunk_size, exp_approx_mode=pc.exp_approx_mode,
        max_cores_per_head_batch=pc.max_cores_per_head_batch, k_splits=pc.k_splits,
        matmul_math_fidelity=pc.matmul_math_fidelity, segmented_accumulation=pc.segmented_accumulation,
        min_blocked_pack_tiles=pc.min_blocked_pack_tiles, fixed_max=c,
    )  # fmt: skip
QK_BATCHED = os.environ.get("MAGI2_QK_BATCHED", "1") != "0"  # one-modality q / k norm on the head-split [1, H, R, D]
# MoE layer output: merge linear + shared + modality shared expert partial sums added before one all-reduce (a
# different summation order of the same bf16 partials); MAGI2_MOE_SUM_AR=0: three all-reduces, then the adds.
MOE_SUM_AR = {"on": os.environ.get("MAGI2_MOE_SUM_AR", "1") != "0"}
# mHC h_pre and h_post of a sublayer in one pass of 5 ops over h (per-column scale / bias / factor rows), read by the
# stream mixes at their column offsets: no column slices (untilize / slice / tilize). Bit-identical; MAGI2_MHC_COEF=0
# for the separate ops.
MHC_COEF = {"on": os.environ.get("MAGI2_MHC_COEF", "1") != "0"}
# PostAdapter norms by MultiModalityRMSNorm.exact (exact fp32 row sums, generic_op apply); MAGI2_POST_EXACT=0 for
# the ttnn ops (ttnn.sum's FPU reduce). Not bit-identical: the sums of squares are summed in another order.
POST_EXACT = {"on": os.environ.get("MAGI2_POST_EXACT", "1") != "0"}
# Routed experts of the fused path as the expert-parallel generic_op (expert_kernel.py: each core runs whole experts)
# instead of unified_routed_expert_moe (all cores on one expert at a time). Same numerics; MAGI2_EXPERT_KERNEL=0 for
# the op.
EXPERT_KERNEL = {"on": os.environ.get("MAGI2_EXPERT_KERNEL", "1") != "0"}
# The fused path's combine as expert_kernel.combine (reads routed rows only; fp32 routing weights, fp32 sums) instead
# of post_combine_reduce; MAGI2_COMBINE_KERNEL=0 for the op.
COMBINE_KERNEL = {"on": os.environ.get("MAGI2_COMBINE_KERNEL", "1") != "0"}
# Routing index of the fused MoE path as two generic_ops plus a combine that derives its rows from the routing weights
# (expert_kernel.routing_index / combine_idx), instead of _fused_inputs' index ops and the combine row index; needs
# both kernels above. Bit-identical; 0.560-0.584 -> 0.508-0.510 s per CFG step (job 251657). MAGI2_EXPIDX=0 to turn off.
EXPIDX = {"on": os.environ.get("MAGI2_EXPIDX", "1") != "0"}
# a46: the MoE x all-gather row-major with 4 rows per page (see CoreMultiHeadMoE.forward); opt-in MAGI2_XRMAG4=1
# (job 254290 full size: 2.3889 -> 2.3891 s, bit-identical: no gain, rejected)
XRMAG4 = {"on": os.environ.get("MAGI2_XRMAG4", "0") == "1"}
# a46: no routing mask (gtz of the routing weights) when the routing-index path runs: it is not read there (a44's
# nomask, bit-identical; job 254290 full size: 2.3883 -> 2.3818 s). MAGI2_NOMASK=0: the mask as before.
NOMASK = {"on": os.environ.get("MAGI2_NOMASK", "1") != "0"}
# Diagnostic (a30's, copied by a35): MAGI2_NANWATCH=1 keeps per fused-path call device-side per-row non-finite flags
# of x_all and the output, read at the pipeline's per-step diag (steps 1-3), no host syncs in the pass.
NAN_WATCH = {"on": os.environ.get("MAGI2_NANWATCH", "0") == "1", "items": []}
# a58 ring2 MoE block (ring2.py): the routing as a compact all-gathered table (top-k ids + bf16 weights) instead of
# the dense weights' all-to-all, index / combine kernels on it, and each SP device also holding the previous device's
# expert group so each group's pairs are split per call between its owner and the next device (balance). Lossless:
# the same experts compute the same rows. MAGI2_MOE_R2=1; MAGI2_MOE_R2_BALANCE=0 keeps every pair on its owner (the
# compact routing alone). "on" / "balance" are read at each call (A/B). Default on: 160 W A/B 255385 lossless 1.995 -> 1.80 s,
# LP 1.884 -> 1.724 s per preview CFG step; MAGI2_MOE_R2=0 for the previous path.
# a67: ring2's x rows untilized before the SP all-gather (this device's rows only, 1 / 8 of the untilize of the
# gathered rows) and gathered row-major: "xrm" 1 = one row per 512 B page, 4 = four rows per 2 KB page (the expert
# kernel's reader reads row id from page id / 4); 0 = the gathered tiles untilized (as before). Bit-identical rows.
# Row-major all-gathers are slow (test_a67_moedata, 255633: 4 rows / page 4.5 ms, 1 row / page 14.2 ms vs tiles
# 1.8 ms). "xrm" 8: the local rows written row-major (4 per page) into a tile tensor's pages (ring2.rm4_tiles) and
# gathered as tiles (whole pages, device order): the expert kernel reads the gathered pages as with 4.
R2X = {"xrm": int(os.environ.get("MAGI2_R2_XRM", "8"))}
R2 = {"on": os.environ.get("MAGI2_MOE_R2", "1") == "1", "balance": os.environ.get("MAGI2_MOE_R2_BALANCE", "1") != "0",
      "calls": 0, "lp": os.environ.get("MAGI2_MOE_R2_LP", "1") == "1"}  # lp: also in the low-precision configuration
# a72, low-precision configuration only (set by set_low_precision; off in lossless): bfloat8_b on the MoE transfers.
# "xag": ring2's x rows all-gathered over SP as bf8 tiles (typecast of the local rows; the untilize before the expert
# kernel turns them back into bf16 rows), MAGI2_LP_XAG8; "rs": ring2's combine packs bf8 and the SP reduce-scatter of
# the expert sums runs on bf8 (typecast back to bf16 on the local rows), MAGI2_LP_RS8; "tprs": on the row-split
# residual the MoE output matmul (K-concat) writes bf8 partials and the TP reduce-scatter along the rows runs on bf8,
# MAGI2_LP_TPRS8. "s8": on the row-split residual the mHC streams are kept in bfloat8_b (the post mix packs bf8, the
# pre / post mixes read bf8; the pre mix in mode 4, the post mix with its products on the FPU (mhc_mix mode 1,
# MAGI2_LP_S8=1) or in a36's pair mode (MAGI2_LP_S8=2).
# A failure switches that item off (the bf16 path from then on).
LP8 = {"xag": False, "rs": False, "tprs": False, "s8": False}


# Diagnostic (a35): MAGI2_CANARY=1 allocates zero-filled canary tensors (1 MB and 6 MB per device) at points of the
# fused MoE path (after the routing weights, after the routed part, after the reduce-scatter) and keeps them until the
# pipeline's per-step diag (steps 1-3) reads them: a canary that is no longer all zero was written by something else
# after its allocation (a late writer into memory freed before it). Reports the hit canaries (call, site, size,
# devices, first / last nonzero byte offset). No host syncs in the pass.
CANARY = {"on": os.environ.get("MAGI2_CANARY", "0") == "1", "items": [], "calls": 0}
_CANARY_ROWS = (16, 96)  # x 32 rows x 1024 bf16: 1 MB, 6 MB


def _canary(site: str, device) -> None:
    if not CANARY["on"]:
        return
    for rows in _CANARY_ROWS:
        t = ttnn.zeros([1, 1, rows * 32, 1024], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        CANARY["items"].append((CANARY["calls"], site, rows, t))


def canary_report(label: str) -> None:
    """Reads and frees the canaries kept since the last report; logs the ones that are no longer all zero."""
    items, CANARY["items"] = CANARY["items"], []
    CANARY["calls"] = 0
    if not items:
        return
    hits = []
    for call, site, rows, t in items:
        devs = [ttnn.to_torch(d).reshape(-1) for d in ttnn.get_device_tensors(t)]
        bad = []
        for i, v in enumerate(devs):
            nz = torch.nonzero(v.view(torch.int16) != 0).flatten()
            if nz.numel():
                bad.append((i, int(nz.numel()), int(nz[0]) * 2, int(nz[-1]) * 2))
        if bad:
            hits.append(dict(call=call, site=site, mb=rows * 32 * 1024 * 2 / 2**20, devices=bad[:6], ndev=len(bad)))
        ttnn.deallocate(t)
    logger.info(f"CANARY {label}: {len(items)} canaries, {len(hits)} hit")
    for h in hits[:24]:
        logger.info(f"CANARY {label} hit: {h}")


def _nonfinite_rows(t: ttnn.Tensor) -> ttnn.Tensor:
    """[.., R, C] -> [1, 1, R', 1] fp32: per row (heads flattened into rows), the count of non-finite values."""
    t = t if t.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(t, ttnn.TILE_LAYOUT)
    t = ttnn.reshape(t, [1, 1, t.shape[-2] * (t.shape[1] if len(t.shape) == 4 else 1), t.shape[-1]])
    bad = ttnn.typecast(ttnn.logical_not(ttnn.isfinite(t)), ttnn.float32)
    return ttnn.sum(bad, dim=3, keepdim=True)


def _nan_rows_mul0(t: ttnn.Tensor) -> ttnn.Tensor:
    """A second, independent non-finite row check (a35): per row sum of t * 0 (non-finite values give NaN, finite
    rows 0), [1, 1, R', 1] fp32; for telling real non-finite values from artifacts of one check."""
    t = ttnn.reshape(t, [1, 1, t.shape[-2] * (t.shape[1] if len(t.shape) == 4 else 1), t.shape[-1]])
    return ttnn.sum(ttnn.multiply(ttnn.typecast(t, ttnn.float32), 0.0), dim=3, keepdim=True)


def _slots_per_row(mask: ttnn.Tensor) -> ttnn.Tensor:
    """mask [1, hl, n, ec] -> [1, 1, hl * n, 1] fp32: this device's routed experts per (head, token)."""
    m = ttnn.sum(ttnn.typecast(mask, ttnn.float32) if mask.dtype != ttnn.float32 else mask, dim=3, keepdim=True)
    return ttnn.reshape(m, [1, 1, m.shape[1] * m.shape[2], 1])


def nanwatch_report(label: str) -> None:
    """Logs per call kept since the last report the devices with non-finite input rows / output and, for the first
    bad calls, the bad rows (head, token) per device with their routed-slot counts."""
    items, NAN_WATCH["items"] = NAN_WATCH["items"], []
    if not items:
        return
    host = lambda s: [ttnn.to_torch(d).float().reshape(-1) for d in ttnn.get_device_tensors(s)]  # noqa: E731
    summary, details = [], []
    for i, (xr, orow, slots, n, *more) in enumerate(items):
        xs, os_ = host(xr), host(orow)
        dx = [d for d, v in enumerate(xs) if v.gt(0).any()]
        do = [d for d, v in enumerate(os_) if v.gt(0).any()]
        if more:  # a35: second check of the output (t * 0), and the reduce-scatter's output rows
            o2, rs = host(more[0]), host(more[1])
            do2 = [d for d, v in enumerate(o2) if (~torch.isfinite(v)).any()]
            drs = [d for d, v in enumerate(rs) if v.gt(0).any()]
            summary.append((i, len(dx), len(do), len(do2), len(drs)))
        else:
            summary.append((i, len(dx), len(do)))
        if do and len(details) < 6:
            sl = host(slots)
            for d in do[:3]:
                bad = torch.nonzero(os_[d].gt(0)).flatten()
                hd, tk = (bad // n).tolist(), (bad % n).tolist()
                details.append(dict(call=i, dev=d, bad_rows=int(len(bad)), x_bad_rows=int(xs[d].gt(0).sum()),
                                    first=list(zip(hd[:8], tk[:8])), token_min=min(tk), token_max=max(tk),
                                    slots=[int(sl[d][r]) for r in bad[:8].tolist()],
                                    bad_rows_unrouted=int((sl[d][bad] == 0).sum()), n=n))  # fmt: skip
    bad_calls = [s for s in summary if any(s[1:])]
    logger.info(f"NANWATCH {label}: {len(summary)} MoE calls; (call, devices with non-finite x, devices with "
                f"non-finite out[, by the second check, devices with non-finite reduce-scatter output]): "
                f"{bad_calls[:16]}")  # fmt: skip
    for dd in details:
        logger.info(f"NANWATCH {label} detail: {dd}")
# mHC statistics of the streams (row sum of squares + the projection to the 24 coefficients) as one split-K
# generic_op over all cores (mhc_stats.py) instead of row_sumsq (one core per row-tile) + the narrow matmul;
# a different fp32 summation order only. MAGI2_LAYERFUSE=0 restores the separate ops; "on" is toggled by the A/B.
LAYERFUSE = {"on": os.environ.get("MAGI2_LAYERFUSE", "1") != "0", "stats": True,
             # with "on": the post mix also makes the next _h's statistics (mhc_post_stats: the new streams read once)
             "post": os.environ.get("MAGI2_LAYERFUSE_POST", "1") != "0",
             # with "on": the MoE head split / merge as one tile permutation each (heads_kernel.py, bit-identical)
             "heads": os.environ.get("MAGI2_LAYERFUSE_HEADS", "1") != "0",
             # with "on": _h's tail and _hp (9 small ops) as one generic_op (mhc_coef; one-modality layers), checked
             # bitwise against the ttnn ops on the first call per shape
             "coef": os.environ.get("MAGI2_LAYERFUSE_COEF", "1") != "0",
             # with "on": h_res (slice, pad, 5 small ops, Sinkhorn, slice, typecast) as one generic_op (mhc_hres),
             # checked bitwise against the ttnn path on the first call per shape; opt-in (MAGI2_LAYERFUSE_HRES=1):
             # its self-check failed in job 251288 (max diff 0.00195), so it fell back anyway
             "hres": os.environ.get("MAGI2_LAYERFUSE_HRES", "0") == "1"}  # fmt: skip


_HRES_CHECKED: dict = {}  # padded shape -> mhc_hres was bitwise the ttnn path on the first call
_COEF_CHECKED: dict = {}  # padded shape -> mhc_coef's h / hp were bitwise the ttnn ops' on the first call
_POST_CHECKED: dict = {}  # padded shape -> mhc_post_stats' streams were bitwise mhc_mix's on the first call


def _heads(x: ttnn.Tensor, heads: int, head_dim: int, to_heads: bool) -> ttnn.Tensor:
    """split_heads (to_heads) / merge_heads, by the tile permutation kernel when LAYERFUSE allows."""
    if LAYERFUSE["on"] and LAYERFUSE["heads"]:
        from .heads_kernel import can_permute, permute_heads

        if can_permute(x, head_dim):
            try:
                return permute_heads(x, heads, to_heads)
            except Exception as e:  # noqa: BLE001 - any rejection falls back to reshape + permute
                LAYERFUSE["heads"] = False
                logger.warning(f"permute_heads failed, using reshape + permute: {type(e).__name__}: {e}")
    return split_heads(x, heads, head_dim) if to_heads else merge_heads(x)


# MoE routing weights of this device's experts by one all-to-all over SP instead of an all-gather of all 256 experts'
# weights and a 0/1 selection matmul (the same bf16 values: bit-identical); MAGI2_MOE_A2A=0 for the old ops.
MOE_A2A = {"on": os.environ.get("MAGI2_MOE_A2A", "1") != "0"}
# MoE input head split [1, 1, R, hl * d] -> [1, hl, R, d] (the split linear's output) by nlp_create_qkv_heads (Q only)
# instead of reshape + permute (~140 us per call at 928 rows); data movement, bit-identical. MAGI2_MOE_HEADS=0: old
# (or a21's tile permutation, LAYERFUSE["heads"]).
MOE_HEADS = {"on": os.environ.get("MAGI2_MOE_HEADS", "1") != "0"}
# MoE layer output: merge linear + shared expert fc2 + modality shared expert fc2 as ONE matmul over the
# K-concatenated input [MoE heads | shared hidden | modality-masked hidden] (eltwise_kernel.moe_kcat: reads the MoE
# heads as they come from the reduce-scatter, no head merge) and the stacked weights: one fp32 accumulation rounded
# once instead of three bf16 matmul outputs and two bf16 adds. Lossless path only (bf16 weights); MAGI2_MOE_KCAT=0
# for the separate linears.
MOE_KCAT = {"on": os.environ.get("MAGI2_MOE_KCAT", "1") != "0"}
# a52: MOE_KCAT's matmul with the video block of the modality fc2 only (K 768 + 320 + 320 instead of 768 + 320 + 3 *
# 320: the other two blocks multiply exact zeros on video rows) on every row, then the MODSPLIT tail row-tiles (the
# audio / text rows) again with the full K-concatenated weight, written over those rows (eltwise_kernel.patch_rows).
# Video rows: the same products, another K blocking (summation order). For >= min_rows rows per device; MAGI2_MOE_KSPLIT=0.
# Opt-in (MAGI2_MOE_KSPLIT=1): no gain measured (254810 -8 ms, 254837 +9 ms, noise ~15 ms; the tail's moe_kcat +
# matmul eat the K saving).
MOE_KSPLIT = {"on": os.environ.get("MAGI2_MOE_KSPLIT", "0") == "1", "min_rows": 4096}
# Attention gate projection (linear_g, 32 local columns: a 1-tile-wide matmul, ~37 us at 928 rows) inside the qkv matmul
# as one extra 128-column q "head" [q | g, 0 | k | v]: one matmul, nlp_create_qkv_heads splits it (hl + 1 q heads),
# then q and the gate head are sliced apart. The same bf16 weights and outputs (fp32 accumulation, rounded once to
# bf16); only the K blocking of the gate columns changes. Lossless path (bf16 weights, one modality or
# K-concatenated); a26 / a33 (ported by a38), MAGI2_GQKV=1, toggled by the pass test's A/B ("gqkv"). Off: on the a36
# tip it is slower (252603: 0.4415 -> 0.4442 s per CFG step; the two slices cost more than linear_g's matmul).
# a52 "mono": one-modality attentions only (the MoE layers'; the dense layers' multi-modality qkv keeps MODSPLIT, which
# GQKV's K-concatenated weight would bypass). MAGI2_GQKV_MONO=1.
GQKV = {"on": os.environ.get("MAGI2_GQKV", "0") == "1", "mono": os.environ.get("MAGI2_GQKV_MONO", "0") == "1"}
# Column-split mHC residual (PreviewBlock): each TP device keeps only its 768 columns of each of the 4 streams
# (PreviewLayer._forward_colsplit). Stream mixes on the local columns; row statistics (mHC sum of squares and
# projection, pre-norm sum of squares) as local partials summed over TP in fp32 (MeshLayout.tp_sum); the normalised
# sublayer input all-gathered (bf16) for the column-parallel linears; the row-parallel outputs stay reduce-scattered
# (no all-gather). Only fp32 summation orders change (lossless). Opt-in MAGI2_COLSPLIT=1; "on" toggled by the A/B.
# a31: "fin": the mHC statistics' TP sum inside the stats kernels' finish (mhc_stats._finish_tp: one all-gather of the
# unfolded [R, (1 + W) tiles] fp32 partials, then the finish with the TP partials as chunks) instead of two tp_sum (2
# all-gathers, 8 slices, 6 adds); "norm_local": a27's pre-norm on the local columns (row sum of squares by tp_sum,
# then the normalised input all-gathered); off (default): the mix output all-gathered (bf16, exact) and the sublayer's
# own pre-norm on it, as the replicated path (no third collective round, bit-identical norm input).
COLSPLIT = {"on": os.environ.get("MAGI2_COLSPLIT", "0") == "1",
            "fin": os.environ.get("MAGI2_COLSPLIT_FIN", "1") == "1",
            "norm_local": os.environ.get("MAGI2_COLSPLIT_NORM", "0") == "1",
            # with "fin": the post mix's stats partials gathered as they are (K in 2 chunks, no per-device partial
            # finish): 0 never, 1 when 2 chunks still fill most cores (the CFG pass' rows), 2 always
            "direct": int(os.environ.get("MAGI2_COLSPLIT_DIRECT", "0")),
            # on in traced passes only (Magi2PreviewTransformer._block_traced), whatever "on" is
            "traced": os.environ.get("MAGI2_COLSPLIT_TRACED", "0") == "1",
            # a46: on (whatever "on" says) for >= min_rows rows per device: at the 10 s clip (14,496 rows) the
            # column split saves the mHC bytes (job 254109: CFG step 2.991 -> 2.843 s, PCC 0.9995); at the 1 s test
            # size its collectives cost more (a27 / a31). MAGI2_COLSPLIT_ROWS=0: off.
            "min_rows": int(os.environ.get("MAGI2_COLSPLIT_ROWS", "4096"))}  # fmt: skip
COLSPLIT_DEFAULTS = dict(COLSPLIT)
# a50: row-split mHC residual (PreviewBlock, PreviewLayer._forward_rowsplit): each TP device keeps all 4 streams of a
# quarter of its SP shard's rows (rows t * R / 4 ...). The mHC statistics, coefficients, Sinkhorn, both mixes and the
# sublayer pre-norm run on the device's own rows with the replicated path's kernels (full rows: the same fp32 orders,
# nothing copied over TP, no statistics collectives); the normalised bf16 sublayer input is all-gathered over TP
# along the rows for the column-parallel linears and the row-parallel output reduce-scattered along the rows
# (MeshLayout.rs_rows). Needs each SP shard's rows in whole tiles per TP device (layers_magi2.ROW_PAD, on with
# MAGI2_ROWSPLIT=1). Takes precedence over COLSPLIT where it applies.
ROWSPLIT = {"on": os.environ.get("MAGI2_ROWSPLIT", "1") == "1",
            # only from this many rows per device (the 1 s test size keeps the replicated residual, as COLSPLIT)
            "min_rows": int(os.environ.get("MAGI2_ROWSPLIT_ROWS", "4096"))}
# a58: MAGI2_MOE_LOADSTATS=<path>: every MoE call's routed rows per (head, expert) read to the host (the routing index's
# device counts; a host read per call: statistics runs only) and saved at exit as {"calls": [(layer, n, [H, E] int32)]}
# (a41's format, workers/a58-moeblock/balance_sim.py reads it).
_LOADSTATS_PATH = os.environ.get("MAGI2_MOE_LOADSTATS", "")
LOADSTATS = {"on": bool(_LOADSTATS_PATH), "calls": []}


def _save_loadstats() -> None:
    if LOADSTATS["calls"]:
        path = f"{_LOADSTATS_PATH}.{os.getpid()}.pt"  # one file per process (job steps share the environment)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"calls": LOADSTATS["calls"], "argv": list(__import__("sys").argv),
                    "prompt_file": os.environ.get("MAGI2_PROMPT_FILE", "")}, path)  # fmt: skip
        logger.info(f"MoE load statistics: {len(LOADSTATS['calls'])} calls saved to {path}")


if LOADSTATS["on"]:
    import atexit

    atexit.register(_save_loadstats)

ROPE_DIMS = 96
MM_LAYERS = (0, 1, 38, 39)
MOE_LAYERS = range(2, 38)
_TOPK_TOO_LARGE: set[tuple[int, int]] = set()  # (k, width) pairs ttnn.topk rejected ("not enough cores or cache")
_ZERO_ROWS: dict[tuple[int, int, int], ttnn.Tensor] = {}  # (mesh id, rows, width) -> zero bf16 rows (MoE row padding)
_SERIAL = itertools.count()  # speculative plan serial numbers (trace signatures)


class Sections:
    """Opt-in time per named section of a forward: with `sync` the mesh is synchronized at each mark (device time plus
    dispatch; profiling only), without it the host's time to issue the section's ops."""

    def __init__(self, mesh_device: ttnn.MeshDevice, sync: bool = True):
        self.mesh_device, self.sync, self.ms, self.t = mesh_device, sync, {}, 0.0

    def start(self) -> None:
        if self.sync:
            ttnn.synchronize_device(self.mesh_device)
        self.t = time.perf_counter()

    def mark(self, name: str) -> None:
        if self.sync:
            ttnn.synchronize_device(self.mesh_device)
        now = time.perf_counter()
        self.ms[name] = self.ms.get(name, 0.0) + 1000 * (now - self.t)
        self.t = now


class PreviewAttention(Module):
    """`Attention`: pre-norm, q / k / v and per-head gate projections, per-head q / k RMSNorm (fp32), RoPE on dims
    0-95, full non-causal ring attention with one sink logit per head, out * sigmoid(gate), output projection."""

    # q / k chunks 128 / 256 (were 256 / 512: 4 q chunks x 6 local heads left most cores idle at ~930 rows per
    # sequence and device): CFG step 0.867-0.868 -> 0.847-0.851 s, same job (250895); online-softmax order only
    def __init__(self, layout: MeshLayout, *, num_modality: int, q_chunk: int = 128, k_chunk: int = 256):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.local_heads = HEADS // layout.tp
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=dev)
        self.linear_qkv = MagiLinear(HIDDEN, 3 * HIDDEN, layout=layout, mode="col", num_modality=num_modality,
                                     segments=[HIDDEN] * 3)  # fmt: skip
        self.linear_g = MagiLinear(HIDDEN, HEADS, layout=layout, mode="col", num_modality=num_modality)
        self.linear_proj = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        self.q_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.k_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.scale = HEAD_DIM**-0.5
        self.sink = None
        self.gate_expand = head_gate_expand(self.linear_g.local_out, HEAD_DIM, layout)
        self.gate_expand = ttnn.slice(self.gate_expand, [0, 0, 0, 0], [1, 1, self.linear_g.local_out,
                                                                        self.local_heads * HEAD_DIM])  # fmt: skip
        # "auto[,<k chunk>]": Q chunk and worker width per call from the local rows (sdpa_auto_chunks), k chunk 512
        self.sdpa_auto = SDPA_CHUNKS.startswith("auto")
        self.sdpa_auto_k = int(SDPA_CHUNKS.split(",")[1]) if self.sdpa_auto and "," in SDPA_CHUNKS else 512
        self._sdpa_configs = {}  # local rows -> (program config, ccl offset)
        self.sdpa_k1 = SDPA_EXTRA_SINGLE_K  # one-Q-chunk k chunk (0 = off); LP may set it (a71, SDPA_K1)
        self._sdpa_kdefault = (self.sdpa_auto_k, self.sdpa_k1)
        self._sdpa_fix_configs = {}  # id(program config) -> (it, its fixed_max copy) (a71)
        self.fix_c = None  # a71: this layer's fixed softmax offset (from the q / k norm weights)
        self.sink_fix = None
        self.sdpa_extra = SDPA_EXTRA  # a59: auto mode also on the CCL row's free cores (reset _sdpa_configs to toggle)
        sdpa_env = [] if self.sdpa_auto else [int(v) for v in SDPA_CHUNKS.split(",") if v]
        if sdpa_env:
            q_chunk, k_chunk = sdpa_env[0], sdpa_env[1]
        g = dev.compute_with_storage_grid_size()
        worker = (sdpa_env[3], g.y - 1) if len(sdpa_env) > 3 and sdpa_env[3] else None
        self.program_config, self.sdpa_compute, self.ccl_offset = sdpa_setup(
            dev, q_chunk=q_chunk, k_chunk=k_chunk, reserve="row", worker=worker
        )
        if len(sdpa_env) > 2 and sdpa_env[2]:
            self.program_config.min_blocked_pack_tiles = sdpa_env[2]
        self.ring_ccl = None  # another CCLManager (link count) for the ring, set by the pass A/B
        self.compute = hifi4(dev)
        self.head_perm = rope_head_perm(HEAD_DIM, ROPE_DIMS)
        self._qkv_perm: tuple | None = None  # (weight data, q / k columns in head_perm order)
        self._qkvg: tuple | None = None  # (qkv weight data, g weight data, kcat, [q | g, 0 | k | v] weight) for GQKV
        self._gate_head: ttnn.Tensor | None = None  # 0/1 [128, hl * 128]: the gate head's columns 0..hl-1 broadcast
        self.lp_fused = False  # low-precision configuration: fused q / k norm + RoPE (as MAGI2_FUSED_QK=1)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        sinks = state.pop("sinks", None)
        if sinks is not None:
            self.sink = sink_tensor(sinks.float().view(-1), self.scale, self.layout.mesh_device, self.layout.tp_axis)
        # a71 fixed-offset softmax: the layer's score bound from the norm weights (still in `state` for the children
        # when loading from the checkpoint; from the loaded parameters otherwise, see fixed_offset_from_device)
        if sinks is not None:
            self._sinks_host = sinks.float().view(-1).clone()
        qw, kw = state.get("q_norm.weight"), state.get("k_norm.weight")
        if sinks is not None and qw is not None and kw is not None:
            self._set_fixed_offset(sdpa_fixed_offset(sdpa_score_bound(qw, kw, HEAD_DIM)))

    def _set_fixed_offset(self, c: float) -> None:
        """Offset c and the sink as the kernel adds it with fixed_max: -exp(sink - c) (sinks are scaled logits)."""
        self.fix_c = c
        logger.debug(f"a71 fixed-offset SDPA: c {c} (limit {SDPA_FIXMAX['limit']}, used: {c <= SDPA_FIXMAX['limit']})")
        dims = [None, None]
        if self.layout.tp_axis is not None:
            dims[self.layout.tp_axis] = 1
        dev = self.layout.mesh_device
        self.sink_fix = ttnn.from_torch(
            (-torch.exp(self._sinks_host - c)).view(1, -1, 1, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims),
        )  # fmt: skip

    def fixed_offset_from_device(self) -> float | None:
        """The fixed softmax offset from the loaded q / k norm parameters (1 + w, fp32), once (a71; cache loads carry
        no norm weights in their state). Call outside a trace."""
        if self.fix_c is None and getattr(self, "_sinks_host", None) is not None:
            def host(p):
                return ttnn.to_torch(ttnn.get_device_tensors(p.data)[0]).float().reshape(-1) - 1.0

            self._set_fixed_offset(sdpa_fixed_offset(sdpa_score_bound(host(self.q_norm.weight),
                                                                      host(self.k_norm.weight), HEAD_DIM)))  # fmt: skip
        return self.fix_c

    def _sdpa_fixed(self, program_config):
        """(program config, sink) of a ring call: with MAGI2_SDPA_FIXMAX and this layer's offset within the limit, the
        fixed-offset softmax (a71); else the online softmax."""
        if not SDPA_FIXMAX["on"]:
            return program_config, self.sink
        c = self.fixed_offset_from_device()
        if c is None or c > SDPA_FIXMAX["limit"]:
            return program_config, self.sink
        key = id(program_config)
        hit = self._sdpa_fix_configs.get(key)
        if hit is None or hit[0] is not program_config:
            hit = (program_config, sdpa_with_fixed_max(program_config, c))
            self._sdpa_fix_configs[key] = hit
        return hit[1], self.sink_fix

    def _qkv_weight(self, kcat: bool) -> ttnn.Tensor:
        """linear_qkv's weight with each q and k head's columns in `head_perm` order (v unchanged), made on device
        once (exact: a bf16 matmul with a 0/1 permutation); the cached parameter keeps the checkpoint order. `kcat`:
        in MagiLinear's K-concatenated layout."""
        w = self.linear_qkv.weight.data
        if self._qkv_perm is not None and self._qkv_perm[0] is w and self._qkv_perm[2] == kcat:
            return self._qkv_perm[1]
        if self._qkv_perm is not None:
            ttnn.deallocate(self._qkv_perm[1])
            self._qkv_perm = None
        n, local = self.local_heads * HEAD_DIM, self.linear_qkv.local_out
        p = self.layout.replicated(head_perm_matrix(self.local_heads, HEAD_DIM, self.head_perm), dtype=ttnn.bfloat16)
        parts = []
        for mod in range(self.num_modality):
            for i in range(3):
                a = mod * local + i * n
                s = ttnn.slice(w, [0, a], [w.shape[0], a + n])
                if i < 2:
                    # the weight's dtype (bf8 in the low-precision configuration: v stays bf8, concat needs one dtype)
                    s2 = ttnn.matmul(s, p, dtype=w.dtype, compute_kernel_config=self.compute)
                    ttnn.deallocate(s)
                    s = s2
                parts.append(s)
        out = ttnn.concat(parts, dim=-1)
        for s in parts:
            ttnn.deallocate(s)
        ttnn.deallocate(p)
        if kcat:
            stacked = MagiLinear.kcat_blocks(out, self.num_modality)
            ttnn.deallocate(out)
            out = stacked
        self._qkv_perm = (w, out, kcat)
        return out

    def _gqkv_ok(self, m) -> bool:
        """GQKV applies: bf16 weights, the gate fits one head, one modality or the K-concatenated layout."""
        wq, wg = self.linear_qkv.weight.data, self.linear_g.weight.data
        return (GQKV["on"] and (self.num_modality == 1 or not GQKV["mono"])
                and wq.dtype == ttnn.bfloat16 and wg.dtype == ttnn.bfloat16
                and self.linear_g.local_out <= HEAD_DIM and self.linear_g.bias is None
                and (self.num_modality == 1 or (self.linear_qkv.uses_kcat(m))))  # fmt: skip

    def _qkvg_weight(self, kcat: bool) -> ttnn.Tensor:
        """linear_qkv's and linear_g's weights as one, per modality block [q | g, zeros to 128 | k | v] (exact copies,
        made on device once; the cached parameters keep their own layout). `kcat`: MagiLinear's K-concatenated
        layout (the qkv parameter's own K-concatenated copy is dropped, DRAM)."""
        wq, wg = self.linear_qkv.weight.data, self.linear_g.weight.data
        hit = self._qkvg
        if hit is not None and hit[0] is wq and hit[1] is wg and hit[2] == kcat:
            return hit[3]
        if hit is not None:
            ttnn.deallocate(hit[3])
            self._qkvg = None
        n, lq, lg, rows = self.local_heads * HEAD_DIM, self.linear_qkv.local_out, self.linear_g.local_out, wq.shape[0]
        zeros = self.layout.replicated(torch.zeros(rows, HEAD_DIM - lg), dtype=ttnn.bfloat16)
        parts, owned = [], []
        for mod in range(self.num_modality):
            q = ttnn.slice(wq, [0, mod * lq], [rows, mod * lq + n])
            g = ttnn.slice(wg, [0, mod * lg], [rows, (mod + 1) * lg])
            kv = ttnn.slice(wq, [0, mod * lq + n], [rows, (mod + 1) * lq])
            parts += [q, g, zeros, kv]
            owned += [q, kv]  # not g: a full-width slice of linear_g's weight (one modality) is that weight itself
        out = ttnn.concat(parts, dim=-1)
        for t in owned + [zeros]:
            ttnn.deallocate(t)
        if kcat:
            stacked = MagiLinear.kcat_blocks(out, self.num_modality)
            ttnn.deallocate(out)
            out = stacked
            old = getattr(self.linear_qkv, "_kcat", None)
            if old is not None:
                ttnn.deallocate(old[1])
                self.linear_qkv._kcat = None
        self._qkvg = (wq, wg, kcat, out)
        return out

    def _gate_head_expand(self) -> ttnn.Tensor:
        """0/1 [1, 1, 128, hl * 128]: gate head column h (< hl) broadcast over head h's 128 columns, the rest zero
        (the gate head's padding columns: zero weights)."""
        if self._gate_head is None:
            hl = self.local_heads
            e = torch.zeros(HEAD_DIM, hl * HEAD_DIM)
            for h in range(hl):
                e[h, h * HEAD_DIM : (h + 1) * HEAD_DIM] = 1.0
            self._gate_head = self.layout.replicated(e.view(1, 1, HEAD_DIM, hl * HEAD_DIM), dtype=ttnn.bfloat16)
        return self._gate_head

    def _qkv_gate_heads(self, x: ttnn.Tensor, m):
        """GQKV: (q, k, v heads [1, hl, R, 128], gate head [1, 1, R, 128]) from one matmul; None if rejected (GQKV off
        from then on)."""
        hl = self.local_heads
        try:
            w = self._qkvg_weight(self.num_modality > 1 and self.linear_qkv.uses_kcat(m))
            qkvg = self.linear_qkv(x, m, weight=w)
            q_all, k_h, v = ttnn.experimental.nlp_create_qkv_heads(qkvg, num_heads=hl + 1, num_kv_heads=hl,
                                                                   transpose_k_heads=False)  # fmt: skip
            ttnn.deallocate(qkvg)
            r = q_all.shape[2]
            q_h = ttnn.slice(q_all, [0, 0, 0, 0], [1, hl, r, HEAD_DIM])
            g_head = ttnn.slice(q_all, [0, hl, 0, 0], [1, hl + 1, r, HEAD_DIM])
            ttnn.deallocate(q_all)
            return q_h, k_h, v, g_head
        except Exception as e:  # noqa: BLE001 - any rejection: linear_g and the qkv matmul separately
            GQKV["on"] = False
            logger.warning(f"qkv + gate as one matmul failed, using separate linears: {type(e).__name__}: {e}")
            return None

    def forward(self, x: ttnn.Tensor, rope: PartialRope, masks: list[ttnn.Tensor], logical_n: int, *,
                normed: bool = False) -> ttnn.Tensor:  # fmt: skip
        """x [1, 1, R, 3072] bf16 (this device's rows) -> [1, 1, R, 3072] bf16 (summed over the TP axis).
        `normed`: x is already pre_norm's bf16 output (column-split residual)."""
        assert self.sink is not None, "load_torch_state_dict first"
        if FAST_SUBLAYERS:
            fused_qk = (FUSED_QK or self.lp_fused) and getattr(rope, "cos_i", None) is not None and self.q_norm.can_fuse(masks)
            return self._forward_fused(x, rope, masks, logical_n, fused_qk, normed=normed)
        assert not normed, "normed input needs FAST_SUBLAYERS"
        m = masks if self.num_modality > 1 else None
        hl = self.local_heads
        x = to_bf16(self.pre_norm(x, m))
        g = self.linear_g(x, m)
        qkv = self.linear_qkv(x, m)
        r = qkv.shape[2]
        w = hl * HEAD_DIM
        q, k, v = (split_heads(ttnn.slice(qkv, [0, 0, 0, i * w], [1, 1, r, (i + 1) * w]), hl, HEAD_DIM)
                   for i in range(3))  # fmt: skip
        q = to_bf16(rope(self.q_norm(q, m)))
        k = to_bf16(rope(self.k_norm(k, m)))
        out = self._attend(q, k, v, logical_n)
        gate = ttnn.matmul(g, self.gate_expand, dtype=ttnn.float32, compute_kernel_config=self.compute)
        out = to_bf16(ttnn.multiply(to_f32(merge_heads(out)), ttnn.sigmoid(gate)))
        return to_bf16(self.layout.all_reduce(self.linear_proj(out, m)))

    def _sdpa_config(self, rows: int, heads: int):
        """(program config, ccl offset) of a ring call over `rows` local rows: the fixed one, or with MAGI2_SDPA=auto
        the Q chunk / worker width sdpa_auto_chunks picks for these rows (cached per row count)."""
        if not self.sdpa_auto:
            return self.program_config, self.ccl_offset
        if rows not in self._sdpa_configs:
            dev = self.layout.mesh_device
            g = dev.compute_with_storage_grid_size()
            ccl = getattr(self, "ring_ccl", None) or self.layout.ccl_manager
            ccl_cores = 2 * ccl.num_links
            extra = max(g.x - ccl_cores, 0) if self.sdpa_extra else 0
            q_chunk, width, use_extra = sdpa_auto_chunks_extra(rows, heads, g.x, g.y - 1, self.sdpa_auto_k, extra)
            k_chunk = self.sdpa_auto_k
            if use_extra and self.sdpa_k1:  # one Q chunk per core where it does not add busiest-core work
                cores = g.x * (g.y - 1) + extra
                per_core = math.ceil(heads * math.ceil(rows / 32 / (q_chunk // 32)) / cores)
                qt = sdpa_single_chunk(rows, heads, cores, per_core * (q_chunk // 32))
                if qt:
                    q_chunk, k_chunk = qt * 32, self.sdpa_k1
            pc, _, offset = sdpa_setup(dev, q_chunk=q_chunk, k_chunk=k_chunk, reserve="row",
                                       worker=(width, g.y - 1) if width else None, extra=use_extra,
                                       ccl_cores=ccl_cores)  # fmt: skip
            self._sdpa_configs[rows] = (pc, offset)
        return self._sdpa_configs[rows]

    def _attend(self, q: ttnn.Tensor, k: ttnn.Tensor, v: ttnn.Tensor, logical_n) -> ttnn.Tensor:
        """Ring attention of q / k / v [1, H, R, D] bf16 -> [1, H, R, D] bf16."""
        hl, r = q.shape[1], q.shape[2]
        # logical_n: one sequence's token count, or (first row, end row, token count) per sequence when several
        # sequences (CFG cond and uncond) share the rows; they never attend to each other.
        segments = logical_n if isinstance(logical_n, (list, tuple)) else [(0, r, logical_n)]
        outs = []
        ccl = getattr(self, "ring_ccl", None) or self.layout.ccl_manager  # ring_ccl: another link count (A/B)
        kv8 = getattr(self, "sdpa_kv8", False) and k.dtype == ttnn.bfloat16  # a71 LP: K / V moved and read in bf8
        if kv8:
            k, v = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
        for a, b, n_tokens in segments:
            part = (lambda t: t) if (a, b) == (0, r) else (lambda t: ttnn.slice(t, [0, 0, a, 0], [1, hl, b, HEAD_DIM]))
            program_config, offset = self._sdpa_config(b - a, hl)
            program_config, sink = self._sdpa_fixed(program_config)
            outs.append(ring_attention_with_sink(
                part(q), part(k), part(v), sink, ccl_manager=ccl,
                sp_axis=self.layout.sp_axis, logical_n=n_tokens, scale=self.scale, program_config=program_config,
                compute_kernel_config=self.sdpa_compute, ccl_core_grid_offset=offset,
            ))  # fmt: skip
        if kv8:
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)

    def _forward_fused(self, x: ttnn.Tensor, rope: PartialRope, masks, logical_n, fused_qk: bool, *,
                       normed: bool = False) -> ttnn.Tensor:  # fmt: skip
        """`forward` in fewer ops: the norms as `MultiModalityRMSNorm.fused` (exact composite by default), q / k / v
        head split by one nlp_create_qkv_heads, RoPE rounded to bf16 in its last op, head merge by nlp_concat_heads,
        sigmoid gate as an input activation of the gate multiply. Same dtypes as `forward`.
        fused_qk (MAGI2_FUSED_QK=1, not lossless): q / k norm + RoPE (+ head split) one op each on head dims in
        `head_perm` order (q . k unchanged; v and the output keep the checkpoint order)."""
        m = masks if self.num_modality > 1 else None
        hl = self.local_heads
        if not normed:
            x = self.pre_norm.fused(x, m, dtype=ttnn.bfloat16)
        expand = self.gate_expand
        heads = self._qkv_gate_heads(x, m) if not fused_qk and self._gqkv_ok(m) else None
        if heads is not None:  # GQKV: the gate as an extra q head of the qkv matmul
            q_h, k_h, v, g = heads
            expand = self._gate_head_expand()
        else:
            g = self.linear_g(x, m)
            qkv = self.linear_qkv(x, m, weight=self._qkv_weight(self.linear_qkv.uses_kcat(m)) if fused_qk else None)
            segs = self._qkh(qkv, rope, logical_n) if not fused_qk and m is None else None
            if segs is not None:  # a68: head split + q / k norm + RoPE + segment slices as one op
                ttnn.deallocate(qkv)
                return self._attend_gate_segs(segs, g, logical_n, m)
            q_h, k_h, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=hl, num_kv_heads=hl,
                                                                 transpose_k_heads=False)  # fmt: skip
        perm = self.head_perm
        if not fused_qk:
            ref = lambda: (rope.apply(self.q_norm.exact(q_h, m), dtype=ttnn.bfloat16),  # noqa: E731
                           rope.apply(self.k_norm.exact(k_h, m), dtype=ttnn.bfloat16))  # fmt: skip
            got = self._qk_a36(q_h, k_h, rope, ref) if m is None and a36k.A36["qk"] else None
            q, k = got if got is not None else ref()
        elif self.num_modality == 1 and QK_BATCHED:
            # [1, H, R, D]: one norm per row of each head, broadcast weight and RoPE tables
            q = self.q_norm.fused(q_h, None, dtype=ttnn.bfloat16, rope=rope, perm=perm)
            k = self.k_norm.fused(k_h, None, dtype=ttnn.bfloat16, rope=rope, perm=perm)
        else:
            r, w = qkv.shape[2], hl * HEAD_DIM
            kw = dict(dtype=ttnn.bfloat16, rope=rope, perm=perm, heads=hl, per_head=True)
            q = self.q_norm.fused(ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, r, w]), m, **kw)
            k = self.k_norm.fused(ttnn.slice(qkv, [0, 0, 0, w], [1, 1, r, 2 * w]), m, **kw)
        ttnn.deallocate(q_h)
        ttnn.deallocate(k_h)
        out = ttnn.experimental.nlp_concat_heads(self._attend(q, k, v, logical_n))
        if (heads is None and a36k.A36["gexp"] and a36k.A36["gate"] and a36k._ok(out, ttnn.bfloat16)
                and a36k._ok(g, ttnn.bfloat16) and g.padded_shape[-1] == 32 and g.padded_shape[-2] == out.padded_shape[-2]
                and out.padded_shape[-1] == expand.padded_shape[-1] and g.padded_shape[-1] >= expand.shape[-2]):  # fmt: skip
            got = a36k.checked("gexp", tuple(out.padded_shape), lambda: a36k.gate_mul_g(out, g, HEAD_DIM // 32),
                               lambda: self._gate_ref(out, g, expand))  # fmt: skip
            if got is not None:
                return to_bf16(self.layout.linear_all_reduce(self.linear_proj, got, m))
        out = self._gate_ref(out, g, expand)
        return to_bf16(self.layout.linear_all_reduce(self.linear_proj, out, m))

    def _segments(self, r: int, logical_n) -> list[tuple[int, int, int]]:
        return list(logical_n) if isinstance(logical_n, (list, tuple)) else [(0, r, logical_n)]

    def _qkh(self, qkv: ttnn.Tensor, rope, logical_n) -> list[tuple] | None:
        """a68 "qkh": per row segment (q, k, v) [1, hl, R_s, 128] bf16 from the qkv matmul output in one op
        (a36k.qkv_heads_norm_rope: the a36 q / k norm + RoPE kernel, bit-identical, self-checked on the first call per
        shape against nlp_create_qkv_heads + the exact norm / RoPE + slices); None when it does not apply."""
        from . import eltwise_kernel as ek
        from . import layers_magi2 as lm

        hl = self.local_heads
        r = qkv.shape[2]
        segs = self._segments(r, logical_n)
        half = getattr(rope, "half", 0)
        if not (a36k.A36["qkh"] and a36k.A36["qk"] and ek.ROPE["on"] and ek.ROPE_ROT["on"] and lm.ELTWISE["on"]
                and lm.SUMSQ["on"] and getattr(rope, "sin_s", None) is not None and half % 16 == 0 and half > 0
                and self.q_norm.eps == self.k_norm.eps and 1 <= len(segs) <= 2 and segs[0][0] == 0
                and segs[-1][1] == r and (len(segs) == 1 or segs[0][1] == segs[1][0]) and segs[0][1] % 32 == 0
                and qkv.padded_shape[-2] == r and r % 32 == 0 and qkv.shape[-1] == 3 * hl * HEAD_DIM
                and a36k._ok(qkv, ttnn.bfloat16) and rope.cos.padded_shape[-2] == r
                and all(a36k._ok(t, ttnn.float32) for t in (rope.cos, rope.sin_s))):  # fmt: skip
            return None
        wq, wk = self.q_norm._weight_bcast(), self.k_norm._weight_bcast()
        r0 = segs[0][1]

        def fast():
            return tuple(a36k.qkv_heads_norm_rope(qkv, hl, r0, wq, wk, rope.cos, rope.sin_s, eps=self.q_norm.eps,
                                                  half=half))  # fmt: skip

        def ref():
            q_h, k_h, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=hl, num_kv_heads=hl,
                                                                 transpose_k_heads=False)  # fmt: skip
            q = rope.apply(self.q_norm.exact(q_h, None), dtype=ttnn.bfloat16)
            k = rope.apply(self.k_norm.exact(k_h, None), dtype=ttnn.bfloat16)
            out = []
            for a, b, _ in segs:
                out += [t if (a, b) == (0, r) else ttnn.slice(t, [0, 0, a, 0], [1, hl, b, HEAD_DIM]) for t in (q, k, v)]
            return tuple(out)

        got = a36k.checked("qkh", (tuple(qkv.padded_shape), r0), fast, ref)
        if got is None:
            return None
        return [tuple(got[3 * i : 3 * i + 3]) for i in range(len(segs))]

    def _attend_gate_segs(self, segs, g: ttnn.Tensor, logical_n, m) -> ttnn.Tensor:
        """a68: ring attention per segment on qkh's per-segment q / k / v, then the gate (gseg: read from the
        per-segment outputs, no concat / nlp_concat_heads) and the output projection."""
        r = sum(q.shape[2] for q, _, _ in segs)
        outs = []
        ccl = getattr(self, "ring_ccl", None) or self.layout.ccl_manager
        for (q, k, v), (a, b, n_tokens) in zip(segs, self._segments(r, logical_n)):
            program_config, offset = self._sdpa_config(b - a, self.local_heads)
            program_config, sink = self._sdpa_fixed(program_config)
            if getattr(self, "sdpa_kv8", False) and k.dtype == ttnn.bfloat16:  # a71 LP: K / V in bf8
                k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
                ttnn.deallocate(k)
                ttnn.deallocate(v)
                k, v = k8, v8
            outs.append(ring_attention_with_sink(
                q, k, v, sink, ccl_manager=ccl,
                sp_axis=self.layout.sp_axis, logical_n=n_tokens, scale=self.scale, program_config=program_config,
                compute_kernel_config=self.sdpa_compute, ccl_core_grid_offset=offset,
            ))  # fmt: skip
            for t in (q, k, v):
                ttnn.deallocate(t)
        expand = self.gate_expand

        def ref():
            out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
            return self._gate_ref(ttnn.experimental.nlp_concat_heads(out), g, expand)

        got = None
        if a36k.A36["gseg"] and g.padded_shape[-1] == 32 and g.padded_shape[-2] == r:
            got = a36k.checked("gseg", (r, outs[0].shape[2]), lambda: a36k.gate_mul_gseg(outs, g, HEAD_DIM // 32), ref)
        if got is None:
            got = ref()
        for t in outs:
            ttnn.deallocate(t)
        return to_bf16(self.layout.linear_all_reduce(self.linear_proj, got, m))

    def _gate_ref(self, out: ttnn.Tensor, g: ttnn.Tensor, expand: ttnn.Tensor) -> ttnn.Tensor:
        """bf16(out * sigmoid(g @ expand)) (the expand matmul, then gate_mul or the ttnn multiply)."""
        gate = ttnn.matmul(g, expand, dtype=ttnn.float32, compute_kernel_config=self.compute)
        sigmoid = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
        ref = lambda: ttnn.multiply(to_f32(out), gate, input_tensor_b_activations=[sigmoid], dtype=ttnn.bfloat16)  # noqa: E731
        got = None
        if a36k.A36["gate"] and a36k._ok(out, ttnn.bfloat16) and a36k._ok(gate, ttnn.float32):
            got = a36k.checked("gate", tuple(out.padded_shape), lambda: a36k.gate_mul(out, gate), ref)
        return got if got is not None else ref()

    def _qk_a36(self, q_h, k_h, rope, ref):
        """a36: q / k norm + RoPE of a one-modality attention as one op (a36_kernels.qk_norm_rope), checked bitwise
        against `ref` on the first call per shape; None when not applicable."""
        from . import eltwise_kernel as ek
        from . import layers_magi2 as lm

        half = getattr(rope, "half", 0)
        if not (ek.ROPE["on"] and ek.ROPE_ROT["on"] and lm.ELTWISE["on"] and lm.SUMSQ["on"]
                and getattr(rope, "sin_s", None) is not None and half % 16 == 0 and half > 0
                and self.q_norm.eps == self.k_norm.eps and q_h.shape[-1] == HEAD_DIM
                and a36k._ok(q_h, ttnn.bfloat16) and a36k._ok(k_h, ttnn.bfloat16)
                and all(a36k._ok(t, ttnn.float32) for t in (rope.cos, rope.sin_s))):  # fmt: skip
            return None
        wq, wk = self.q_norm._weight_bcast(), self.k_norm._weight_bcast()
        fast = lambda: a36k.qk_norm_rope(q_h, k_h, wq, wk, rope.cos, rope.sin_s, eps=self.q_norm.eps, half=half)  # noqa: E731
        return a36k.checked("qk", tuple(q_h.padded_shape), fast, ref)


class PreviewMLP(Module):
    """`MLP` (layers 0, 1, 38, 39): pre-norm, up/gate projection (interleaved gate / linear columns, de-interleaved at
    load), swiglu7, down projection. Intermediate 8192 split over the TP axis."""

    def __init__(self, layout: MeshLayout, *, num_modality: int, intermediate: int = 8192):
        super().__init__()
        self.layout, self.num_modality, self.inter = layout, num_modality, intermediate
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * intermediate, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[intermediate] * 2, out_perm=deinterleave_perm(2 * intermediate))  # fmt: skip
        self.down_proj = MagiLinear(intermediate, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        self.swiglu_kw: dict = {}  # low-precision configuration: swiglu7_halves' dtype / f32

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor], *, normed: bool = False) -> ttnn.Tensor:
        """`normed`: x is already pre_norm's bf16 output (column-split residual)."""
        m = masks if self.num_modality > 1 else None
        if FAST_SUBLAYERS:
            xn = x if normed else self.pre_norm.fused(x, m, dtype=ttnn.bfloat16)
            h = swiglu7_halves(self.up_gate_proj(xn, m), **self.swiglu_kw)
            return to_bf16(self.layout.linear_all_reduce(self.down_proj, h, m))
        assert not normed, "normed input needs FAST_SUBLAYERS"
        x = to_bf16(self.pre_norm(x, m))
        h = self.up_gate_proj(x, m)
        half = h.shape[-1] // 2
        g = ttnn.slice(h, [0, 0, 0, 0], [1, 1, h.shape[2], half])
        u = ttnn.slice(h, [0, 0, 0, half], [1, 1, h.shape[2], 2 * half])
        h = to_bf16(swiglu7(to_bf16(g), to_bf16(u)))
        return to_bf16(self.layout.all_reduce(self.down_proj(h, m)))


class CoreMultiHeadMoE(Module):
    """`CoreMultiHeadMoE`: 12 heads x 256 experts (256 -> 1280 -> 256), sigmoid router with expert bias, top-6,
    L1-normalised, x4.9. Heads over the TP axis, each head's experts over the SP axis (see the module docstring).
    Router logits as an fp32 elementwise multiply-accumulate (stage 1b: ttnn.matmul's ~2^-12 rounding flips top-6
    choices; stage 4: it accumulates below fp32 even for exact bf16 products) in `ROUTER_LANES` accumulator lanes held
    in L1 (DRAM if L1 is too full); the top-k mask by one scatter.

    Experts are routed: each local expert runs only on its own tokens. Real routing is very uneven (a few experts take
    most rows of a noisy latent), and every device runs the same shapes, so per head the host reads every device's
    expert loads, sorts each device's experts by load, and splits the ranks into up to three tiers; a tier's capacity
    is the largest load at its first rank over all devices (`_plan`). The host sends each device its permutation.
    Per tier: a top-k over (routed ? n - row : 0) lists each ranked expert's tokens in row order, `ttnn.embedding`
    gathers their rows and the ranked experts' weights (stored row-major [experts * d, I], down transposed), one
    batched matmul per projection runs the tier (HiFi4, fp32 accumulate), and `post_combine_reduce` sums each token's
    expert rows (row = its expert's region offset + the token's rank in that expert; unrouted pairs are not read), for
    all local heads in one call."""

    ROUTER_LANES = 16  # router fp32 accumulator lanes (inputs per multiply-add op)
    ROUTER_L1_MAX_BYTES: dict[int, int] = {}  # rows -> largest lane set tried in L1 (0 after a failure; default 64 MB)
    CAPACITIES = (128, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7680, 9216,
                  12288, 16384)  # expert capacities (rows): a tier's capacity is the next one above its load  # fmt: skip
    TIER_STARTS = (1, 2, 3, 4, 6, 8, 12, 16, 24)  # ranks where a tier may start (bounds the number of shapes)
    MAX_TIERS = 5
    TIER_COST_ROWS = 4096  # a tier's fixed cost (op launches) in expert rows, for _plan
    REGATHER_COST_ROWS = 49152  # a new ranking's cost (weight gather, ~8 ms per layer) in expert rows
    COMBINE_ROWS_STEP = 4096  # expert rows padded to a multiple of this (bounds post_combine_reduce's program shapes)
    SKIP_ROW = 1 << 24  # combine row index of a (token, expert) pair that is not routed: never read (exact in fp32)

    def __init__(self, layout: MeshLayout, *, num_heads: int = 12, num_experts: int = 256, d: int = 256,
                 inter: int = 1280, top_k: int = 6, route_scale: float = 4.9):  # fmt: skip
        super().__init__()
        self.layout = layout
        self.num_heads, self.num_experts, self.d, self.inter = num_heads, num_experts, d, inter
        self.top_k, self.route_scale = top_k, route_scale
        tp, sp = layout.tp, layout.sp
        assert num_heads % tp == 0 and num_experts % sp == 0
        self.local_heads, self.local_experts = num_heads // tp, num_experts // sp
        dev, ta, sa = layout.mesh_device, layout.tp_axis, layout.sp_axis
        ec = self.local_experts
        # gate [H, d, E] per head group; expert weights row-major [H, E * d, I] (gate, up, and down transposed) so
        # ttnn.embedding can gather any device's ranked experts; experts over SP.
        self.gate = Parameter(total_shape=[num_heads, d, num_experts], mesh_axes=[ta, None, None], device=dev,
                              dtype=ttnn.float32)  # fmt: skip
        self.expert_bias = Parameter(total_shape=[num_heads, 1, num_experts], mesh_axes=[ta, None, None],
                                     device=dev, dtype=ttnn.float32)  # fmt: skip
        rm = dict(mesh_axes=[ta, sa, None], device=dev, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.w_gate = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.w_up = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        self.w_down_t = Parameter(total_shape=[num_heads, num_experts * d, inter], **rm)
        # Per device: [E, ec] 0/1 that picks this device's ec experts' routing weights.
        sel = torch.zeros(sp, num_experts, ec)
        for s in range(sp):
            sel[s, s * ec : (s + 1) * ec] = torch.eye(ec)
        mapper = [None, None]
        mapper[sa] = 1
        self.select = ttnn.from_torch(sel.view(1, sp, num_experts, ec), dtype=ttnn.bfloat16,
                                      layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=mapper))  # fmt: skip
        self.eye = layout.replicated(torch.eye(ec).view(1, ec, 1, ec), dtype=ttnn.bfloat16)
        self.iota = layout.replicated(torch.arange(num_experts, dtype=torch.float32).view(1, 1, 1, num_experts))
        self.compute = hifi4(dev)  # router / 0/1 selections (exact)
        # routed expert matmuls: the lossless linear fidelity (a74: HiFi2, MAGI2_HIFI4=1 HiFi4; lower fidelity in the
        # low-precision configuration); fused_precise: the fused op's precise mode at that fidelity
        self.expert_compute = linear_compute(dev, experts=True)
        self.fused_precise = self.expert_compute
        self.bf8_experts = False  # low-precision configuration: gathered expert weights in bfloat8_b
        self._consts: dict = {}
        self.stats: list[tuple[int, int, int, int]] = []  # (rows, max expert load, capacity, most pairs) per call
        self.sections: Sections | None = None  # set by profiling tests
        self.fused_swiglu = True  # swiglu7_scaled (fused input activations); False: the unfused chain
        self.router_lanes = int(os.environ.get("MAGI2_ROUTER_LANES", self.ROUTER_LANES))
        self.router_l1 = os.environ.get("MAGI2_ROUTER_L1", "1") == "1"  # router accumulators in L1
        # router logits as one generic_op (router_kernel.py), bit-identical to the lanes ops; False: the ttnn ops
        self.router_kernel = os.environ.get("MAGI2_ROUTER_KERNEL", "1") == "1"
        self.scatter_mask = True  # top-k mask by one scatter; False: k comparisons with an iota
        self.router_matmul = False  # low-precision configuration: router logits by split-bf16 matmuls
        self.fused_fma = True  # "lanes" router multiply-adds as addcmul; False: multiply + add
        self.scatter_slots = True  # slot table by scatter (_slots_scatter); False: by sort (_slots)
        self.ranked: dict | None = None  # kept expert ranking, tier bounds and gathered weights (_rank_tensors)
        self.regathers = 0
        self.speculate = False  # speculative capacities (see finish_speculative); the whole transformer turns it on
        self.spec: dict[int, dict] = {}  # row count n -> speculative plan
        self.pending: list = []  # (n, device loads, plan) of speculative calls since the last finish
        self.replans = self.spec_redos = 0
        self.replan_reasons: dict[str, int] = {}
        self.prev_loads: dict[int, torch.Tensor] = {}  # n -> the previous exact call's loads
        # replicated hot experts (_hot), opt-in: slower in the pass test and out of DRAM in the pipeline (job 248364)
        self.hot = os.environ.get("MAGI2_HOT", "0") == "1"
        self.hot_min = 0  # at least this many hot experts per head (tests)
        # Routed experts as one fused op (`_fused_experts`), the default: no host read, no tiers, no weight gather.
        # MAGI2_FUSED_EXPERTS=0: the tiered path (host-read loads, capacity tiers, optional speculation / hot experts).
        self.fused_experts = os.environ.get("MAGI2_FUSED_EXPERTS", "1") == "1"
        # low-precision configuration: the fused op's fast mode (LoFi, bf16 DEST, bf8 x / hidden); None = precise
        self.fused_compute = None
        # low-precision configuration: routed experts on the expert kernel (bf8 weights as bf8_experts) at this
        # fidelity instead of the fused op; None = the fused op (as before)
        self.lp_expk_fidelity = None
        self.lp_idx = False  # low precision on the expert kernel: the routing index kernels too (as lossless)
        self.lp_expk_bf4 = False  # low precision on the expert kernel: expert weights in bfloat4_b (with bf8_experts)
        self.lp_expk_act = None  # low precision on the expert kernel: SwiGLU activation variant (2: approximate exp)
        self._fused_w: list[list[ttnn.Tensor]] | None = None
        self._expk_w: tuple[ttnn.Tensor, ttnn.Tensor] | None = None  # expert kernel weights (_expk_weights)
        self._r2_w: tuple[ttnn.Tensor, ttnn.Tensor] | None = None  # ring2: own + previous group's (_r2_weights)
        self._r2_dev: ttnn.Tensor | None = None

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        h, e, d, i = self.num_heads, self.num_experts, self.d, self.inter
        if "gate" in state:
            state["gate"] = state["gate"].float().view(h, e, d).transpose(1, 2).contiguous()
        if "router.expert_bias" in state:
            state["expert_bias"] = state.pop("router.expert_bias").float().view(h, 1, e)
        state.pop("router.expert_bias_ema", None)
        for name, key in (("W_gate", "w_gate"), ("W_up", "w_up")):
            if name in state:  # [H*E, d, I] -> [H, E*d, I]
                state[key] = state.pop(name).reshape(h, e * d, i)
        if "W_down" in state:  # [H*E, I, d] -> [H, E*d, I] (transposed)
            state["w_down_t"] = state.pop("W_down").view(h, e, i, d).transpose(2, 3).reshape(h, e * d, i)

    def deallocate_weights(self) -> None:
        self._drop_spec()
        self._drop_ranked()
        self._drop_fused()
        for key in [k for k in self._consts if isinstance(k, tuple) and k[0] == "gate_chunks"]:  # from the gate
            self._consts.pop(key)
        super().deallocate_weights()

    def _drop_ranked(self) -> None:
        for w in (self.ranked or {}).get("weights", {}).values():
            for t in w:
                ttnn.deallocate(t)
        self.ranked = None

    def _drop_fused(self) -> None:
        for ws in self._fused_w or []:
            for t in ws:
                ttnn.deallocate(t)
        self._fused_w = None
        for t in self._expk_w or ():
            ttnn.deallocate(t)
        self._expk_w = None
        for t in self._r2_w or ():
            ttnn.deallocate(t)
        self._r2_w = None

    # ---- routed experts as one fused op (the default; MAGI2_FUSED_EXPERTS=0 for the tiered path)
    # `unified_routed_expert_moe` (deepseek_prefill) in its precise mode (HiFi4, fp32 DEST and partials, bf16 x and
    # hidden) runs every local (head, expert) on its own routed rows in one program: it gathers the rows by
    # x_row_index, runs gate / up, swiglu7 (its SwiGLU-OAI: clamp 7, alpha 1.702, up + 1), down, and writes each
    # expert's rows into a fixed region of n rows (region of local expert g = head * ec + e starts at g * n). Counts
    # stay on device: no host read, no capacity tiers, no weight gather. post_combine_reduce then sums each token's
    # expert rows times its routing weight (the reference's order: (hidden @ W_down) * prob, summed).

    def _fused_weights(self) -> list[list[ttnn.Tensor]]:
        """Per local (head, expert) its gate / up [1, d, I] and down [1, I, d] TILE weights, made once."""
        if self._fused_w is None:
            hl, ec, d, inter = self.local_heads, self.local_experts, self.d, self.inter
            self._fused_w = []
            for k, w in enumerate((self.w_gate, self.w_up, self.w_down_t)):
                t = ttnn.to_layout(ttnn.reshape(w.data, [hl * ec, d, inter]), ttnn.TILE_LAYOUT)
                if k == 2:
                    t = ttnn.transpose(t, -2, -1)  # down [hl * ec, I, d]
                if self.bf8_experts:
                    t = ttnn.typecast(t, ttnn.bfloat8_b)
                rows, cols = t.shape[-2], t.shape[-1]
                self._fused_w.append([ttnn.slice(t, [g, 0, 0], [g + 1, rows, cols]) for g in range(hl * ec)])
                ttnn.deallocate(t)
        return self._fused_w

    def _expk_weights(self) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """The expert kernel's gate / up (interleaved, hidden-blocked) and down weights (expert_kernel.prepare_weights),
        made once (bfloat8_b with bf8_experts)."""
        dtype = ttnn.bfloat8_b if self.bf8_experts else ttnn.bfloat16
        if self.bf8_experts and self.lp_expk_bf4:
            dtype = ttnn.bfloat4_b
        if self._expk_w is not None and (self._expk_w[0].shape[-1] != 64 * expert_kernel.cfg()["nb"]
                                         or self._expk_w[0].dtype != dtype):  # fmt: skip
            for t in self._expk_w:  # made for another hidden block size / dtype
                ttnn.deallocate(t)
            self._expk_w = None
        if self._fused_w is not None:  # the fused op's copy (an earlier low-precision setting): DRAM
            for ws in self._fused_w:
                for t in ws:
                    ttnn.deallocate(t)
            self._fused_w = None
        if self._expk_w is None:
            for t in self._r2_w or ():  # (ring2's copy: DRAM)
                ttnn.deallocate(t)
            self._r2_w = None
            hl, ec, d, inter = self.local_heads, self.local_experts, self.d, self.inter
            self._expk_w = expert_kernel.prepare_weights(self.w_gate.data, self.w_up.data, self.w_down_t.data,
                                                         hl * ec, d, inter, dtype=dtype)  # fmt: skip
        return self._expk_w

    def _r2_weights(self) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """ring2: the expert kernel's weights of 64 local experts per head (own group, then the previous SP device's),
        made once; the 32-expert copy is dropped (DRAM)."""
        from . import ring2

        dtype = ttnn.bfloat8_b if self.bf8_experts else ttnn.bfloat16  # (low precision: as _expk_weights)
        if self.bf8_experts and self.lp_expk_bf4:
            dtype = ttnn.bfloat4_b
        if self._r2_w is not None and self._r2_w[0].dtype != dtype:
            for t in self._r2_w:
                ttnn.deallocate(t)
            self._r2_w = None
        if self._r2_w is None:
            for t in self._expk_w or ():
                ttnn.deallocate(t)
            self._expk_w = None
            hl, ec, d, inter = self.local_heads, self.local_experts, self.d, self.inter
            both = []
            for w in (self.w_gate, self.w_up, self.w_down_t):
                prev = ring2.prev_group_weights(self.layout, w.data, hl, ec, d)
                both.append(ttnn.concat([ttnn.reshape(w.data, [hl, ec * d, inter]), prev], dim=1))
                ttnn.deallocate(prev)
            self._r2_w = expert_kernel.prepare_weights(*both, hl * 2 * ec, d, inter, dtype=dtype)
            for t in both:
                ttnn.deallocate(t)
        return self._r2_w

    def _use_r2(self, x_heads: ttnn.Tensor, pre: bool = False) -> bool:
        """`pre`: before route() (last_indices not yet set by this call)."""
        from . import ring2

        return (R2["on"] and self.fused_experts and self._use_expk() and (self.lp_expk_fidelity is None or R2["lp"])
                and not NAN_WATCH["on"] and not LOADSTATS["on"] and self.local_experts == 32
                and (pre or getattr(self, "last_indices", None) is not None) and x_heads.layout == ttnn.TILE_LAYOUT
                and ring2.supported(x_heads.device(), self.local_heads, x_heads.shape[2] * self.layout.sp,
                                    self.layout.sp, self.top_k))  # fmt: skip

    def _forward_r2(self, x_heads: ttnn.Tensor, weights: ttnn.Tensor) -> ttnn.Tensor:
        """ring2.py: x_heads [1, hl, R, d] bf16, weights [1, hl, R, E] fp32 (route) -> combined [1, hl, n, d] bf16
        (this device's pairs; the caller's reduce-scatter sums the devices)."""
        from . import layers_magi2 as lm
        from . import ring2
        from .layers_magi2 import CCL_HYPER

        lay, hl, d, sec = self.layout, self.local_heads, self.d, self.sections
        R2["calls"] += 1
        if self._r2_dev is None:
            self._r2_dev = ring2.device_info(lay)
        xrm, r_loc = R2X["xrm"], x_heads.shape[2]
        if xrm == 8 and r_loc % 32 == 0 and d == 256:
            xr = ring2.rm4_tiles(x_heads)
            x_all = lm.all_gather(lay.ccl_manager, xr, dim=2, mesh_axis=lay.sp_axis, use_hyperparams=CCL_HYPER["on"])
            ttnn.deallocate(xr)
        elif xrm in (1, 4) and r_loc % 32 == 0:
            xr = ttnn.to_layout(x_heads, ttnn.ROW_MAJOR_LAYOUT)
            if xrm == 4:
                xr = ttnn.reshape(xr, [1, hl, r_loc // 4, 4 * d])
            x_all = lm.all_gather(lay.ccl_manager, xr, dim=2, mesh_axis=lay.sp_axis, use_hyperparams=CCL_HYPER["on"])
            ttnn.deallocate(xr)
        else:
            xrm = 0
            x_all = None
            if LP8["xag"]:  # a72 LP: the rows gathered as bf8 tiles (the untilize below makes bf16 rows)
                try:
                    x8 = ttnn.typecast(x_heads, ttnn.bfloat8_b)
                    x_all = lm.all_gather(lay.ccl_manager, x8, dim=2, mesh_axis=lay.sp_axis,
                                          use_hyperparams=CCL_HYPER["on"])  # fmt: skip
                    ttnn.deallocate(x8)
                except Exception as e:  # noqa: BLE001 - the bf16 gather from then on
                    LP8["xag"] = False
                    x_all = None
                    logger.warning(f"a72 LP bf8 MoE all-gather failed, gathering bf16: {type(e).__name__}: {e}")
            if x_all is None:
                x_all = lm.all_gather(lay.ccl_manager, x_heads, dim=2, mesh_axis=lay.sp_axis,
                                      use_hyperparams=CCL_HYPER["on"])  # fmt: skip
        packed, self._r2_packed = getattr(self, "_r2_packed", None), None  # a68 rtp: packed by route()
        if packed is None:
            packed = ring2.pack_routing(self.last_indices, weights)
        r2_all = lm.all_gather(lay.ccl_manager, packed, dim=2, mesh_axis=lay.sp_axis, use_hyperparams=CCL_HYPER["on"])
        ttnn.deallocate(packed)
        if sec:
            sec.mark("all_gather")
        n = x_all.shape[2] * {4: 4, 8: 1}.get(xrm, 1) // (8 if xrm == 8 else 1)
        xri, info, tables = ring2.ring2_index(r2_all, self._r2_dev, self.top_k, lay.sp, balance=R2["balance"])
        if xrm == 4:  # [1, hl, n / 4, 4 d] -> [hl n / 4, 4 d]: the same pages
            x_rm = ttnn.reshape(x_all, [hl * n // 4, 4 * d])
        elif xrm == 8:  # the gathered rm4 tiles: 4 rows per page, read as with 4
            x_rm = x_all
        else:  # (bf8 tiles: untilize converts to bf16 rows)
            x_rm = ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
            ttnn.deallocate(x_all)
        gu, dn = self._r2_weights()
        y = expert_kernel.routed_experts(x_rm, xri, info, gu, dn, n, hl * ring2.SLOTS, info=info,
                                         y_rows=ring2.y_rows(hl, n, self.top_k), fidelity=self.lp_expk_fidelity,
                                         act=self.lp_expk_act, xpack=4 if xrm in (4, 8) else 1)  # fmt: skip
        if sec:
            sec.mark("fused_experts")
        for t in (xri, x_rm):
            ttnn.deallocate(t)
        combined = None
        if LP8["rs"]:  # a72 LP: the expert sums packed as bf8 (for the bf8 reduce-scatter in forward)
            try:
                combined = ring2.ring2_combine(y, r2_all, tables, info, self.top_k, self.top_k, lay.sp,
                                               out_dtype=ttnn.bfloat8_b)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - bf16 from then on
                LP8["rs"] = False
                logger.warning(f"a72 LP bf8 ring2 combine failed, packing bf16: {type(e).__name__}: {e}")
        if combined is None:
            combined = ring2.ring2_combine(y, r2_all, tables, info, self.top_k, self.top_k, lay.sp)
        if R2.get("debug"):  # tests: per device (tp, sp) the pairs it ran and its own group's pairs (host read)
            g2, lw = hl * ring2.SLOTS, ring2.layout(hl)
            iv = tensor.to_torch(info, mesh_axes=[lay.tp_axis, lay.sp_axis]).to(torch.int64).reshape(lay.tp, lay.sp, -1)
            own = iv[:, :, :g2].reshape(lay.tp, lay.sp, hl, ring2.SLOTS)[..., :32].sum((-1, -2))
            R2.setdefault("debug_log", []).append({
                "layer": getattr(self, "layer_idx", -1), "pairs_run": iv[:, :, lw["cuts"] + 2].tolist(),
                "own_pairs_run": own.tolist()})  # fmt: skip
        for t in (y, r2_all, info, tables[0], tables[1]):
            ttnn.deallocate(t)
        return ttnn.reshape(combined, [1, hl, n, d])

    def _use_expk(self) -> bool:
        """Routed experts on the expert kernel: lossless (precise, bf16), or the low-precision configuration with
        lp_expk_fidelity set (also with MAGI2_EXPERT_KERNEL=0, which then sets the lossless path only); else the
        fused op."""
        if self.lp_expk_fidelity is not None:
            return True
        return EXPERT_KERNEL["on"] and self.fused_compute is None and not self.bf8_experts

    @staticmethod
    def _activation_swiglu_oai():
        return ttnn.RoutedExpertActivation.SwiGluOai

    def _fused_experts(self, x_all: ttnn.Tensor, wl: ttnn.Tensor, mask: ttnn.Tensor) -> ttnn.Tensor:
        """x_all [1, hl, n, d] bf16, wl [1, hl, n, ec] fp32 routing weights of this device's experts (0 off the
        top-k), mask = wl > 0 -> [1, hl, n, d] bf16: the sum over this device's experts of expert(x) * weight."""
        lay, hl, d, ec = self.layout, self.local_heads, self.d, self.local_experts
        n = x_all.shape[2]
        rm = ttnn.ROW_MAJOR_LAYOUT
        # (lossless: _use_expk = the expert kernel on, bf16; low precision: on the expert kernel with lp_idx)
        if (EXPIDX["on"] and COMBINE_KERNEL["on"] and self._use_expk()
                and (self.lp_expk_fidelity is None or self.lp_idx) and expert_kernel.index_supported(wl)):  # fmt: skip
            # routing index as kernels (expert_kernel.routing_index / combine_idx): the same rows, bit-identical
            EXPIDX["calls"] = EXPIDX.get("calls", 0) + 1
            x_row_index, counts, tables = expert_kernel.routing_index(wl)
            if LOADSTATS["on"]:
                self._record_counts(counts, n)
            x_rm = ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), rm)
            y = self._routed_rows(x_rm, x_row_index, counts, n)
            if self.sections:
                self.sections.mark("fused_experts")
            for t in (x_row_index, counts):
                ttnn.deallocate(t)
            combined = expert_kernel.combine_idx(y, wl, tables, min(self.top_k, ec))
            for t in (y, tables[0], tables[1], *tables[3:]):  # tables[3]: the combine's mask rows (a35 cmask)
                ttnn.deallocate(t)
            return ttnn.reshape(combined, [1, hl, n, d])
        rank, x_rm, x_row_index, counts = self._fused_inputs(x_all, mask)
        y = self._routed_rows(x_rm, x_row_index, counts, n)
        if self.sections:
            self.sections.mark("fused_experts")
        region = self._fused_consts(n)[4]
        # Combine: token (h, t), slot e reads row (h * ec + e) * n + rank, times its routing weight.
        row_index = ttnn.typecast(ttnn.where(mask, ttnn.add(rank, region), float(self.SKIP_ROW)), ttnn.uint32)
        ri = ttnn.to_layout(ttnn.reshape(row_index, [1, 1, hl * n, ec]), rm)
        if COMBINE_KERNEL["on"]:  # routed rows only, fp32 weights (expert_kernel.combine)
            wf = ttnn.to_layout(ttnn.reshape(to_f32(wl), [1, 1, hl * n, ec]), rm)
            combined = expert_kernel.combine(y, ri, wf, self.SKIP_ROW, min(self.top_k, ec))
            ttnn.deallocate(y)
            return ttnn.reshape(combined, [1, hl, n, d])
        wt = ttnn.to_layout(ttnn.reshape(to_bf16(wl), [1, 1, hl * n, ec]), rm)
        combined = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y, wt, expert_dim=3, output_memory_config=ttnn.DRAM_MEMORY_CONFIG, combine_row_index=ri,
            skip_row=self.SKIP_ROW,
        )  # [1, 1, hl * n, d]  # fmt: skip
        ttnn.deallocate(y)
        return ttnn.reshape(to_bf16(combined), [1, hl, n, d])

    def _record_counts(self, counts: ttnn.Tensor, n: int) -> None:
        """LOADSTATS: counts [1, hl * ec] uint32 per device (local expert g = head * ec + e) -> [H, E] on the host."""
        lay, hl, ec = self.layout, self.local_heads, self.local_experts
        c = tensor.to_torch(counts, mesh_axes=[lay.tp_axis, lay.sp_axis]).to(torch.int64)  # [tp, sp * hl * ec]
        c = c.reshape(lay.tp, lay.sp, hl, ec).permute(0, 2, 1, 3).reshape(self.num_heads, self.num_experts)
        LOADSTATS["calls"].append((getattr(self, "layer_idx", -1), n, c.to(torch.int32)))

    def _routed_rows(self, x_rm: ttnn.Tensor, x_row_index: ttnn.Tensor, counts: ttnn.Tensor, n: int) -> ttnn.Tensor:
        """The routed expert rows [g_count * n, d] bf16 row-major (region g at g * n): the expert kernel, or the fused
        op (also in the low-precision configuration)."""
        g_count = self.local_heads * self.local_experts
        if self._use_expk():
            gu, dn = self._expk_weights()
            return expert_kernel.routed_experts(x_rm, x_row_index, counts, gu, dn, n, g_count,
                                                fidelity=self.lp_expk_fidelity, act=self.lp_expk_act)  # fmt: skip
        if self._expk_w is not None:  # the expert kernel's copy (an earlier setting): DRAM
            for t in self._expk_w:
                ttnn.deallocate(t)
            self._expk_w = None
        idx_table, offsets = self._fused_consts(n)[:2]
        w_g, w_u, w_d = self._fused_weights()
        return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            x_rm, offsets, counts, idx_table, w_g, w_u, w_d, n,
            compute_kernel_config=self.fused_compute or self.fused_precise, activation=self._activation_swiglu_oai(),
            x_row_index=x_row_index, output_row_major=True,
        )  # fmt: skip

    def _fused_inputs(self, x_all: ttnn.Tensor, mask: ttnn.Tensor):
        """(rank, x_rm, x_row_index, counts) of the routed rows: each routed token's rank among its expert's tokens
        [1, hl, n, ec], x as [hl * n, d] row-major, the buffer row -> x row index [1, g_count * n] and the counts
        [1, g_count] (uint32 row-major)."""
        hl, d, ec = self.local_heads, self.d, self.local_experts
        n, g_count = x_all.shape[2], hl * ec
        rm = ttnn.ROW_MAJOR_LAYOUT
        tokens, base = self._fused_consts(n)[2:4]
        counts = ttnn.typecast(ttnn.sum(mask, dim=2, keepdim=True), ttnn.uint32)  # [1, hl, 1, ec]
        counts = ttnn.reshape(ttnn.to_layout(counts, rm), [1, g_count])
        rank = ttnn.subtract(ttnn.cumsum(mask, dim=2), 1.0)  # each routed token's rank among its expert's tokens
        # Buffer row of (expert g, rank r) = g * n + r reads token row h * n + t (scatter of the routed pairs; the
        # unrouted ones go to the spare column n, sliced off).
        dest = ttnn.where(mask, rank, float(n))
        dest = ttnn.to_layout(ttnn.typecast(ttnn.transpose(dest, -2, -1), ttnn.uint32), rm)  # [1, hl, ec, n]
        slots = ttnn.slice(ttnn.scatter(base, -1, dest, tokens), [0, 0, 0, 0], [1, hl, ec, n])
        x_row_index = ttnn.reshape(slots, [1, g_count * n])
        x_rm = ttnn.to_layout(ttnn.reshape(x_all, [hl * n, d]), rm)
        return rank, x_rm, x_row_index, counts

    def _fused_consts(self, n: int):
        lay, hl, ec = self.layout, self.local_heads, self.local_experts
        g_count = hl * ec
        rm = ttnn.ROW_MAJOR_LAYOUT
        u32 = lambda t: lay.replicated(t, dtype=ttnn.uint32, layout=rm)  # noqa: E731
        return self._const(("fused_consts", n), lambda: (
            u32(torch.arange(g_count, dtype=torch.int32).view(1, g_count)),
            u32((torch.arange(g_count, dtype=torch.int32) * n).view(1, g_count)),
            # x_row_index values: head h's token t is row h * n + t of the [hl * n, d] input
            u32((torch.arange(hl, dtype=torch.int32).view(1, hl, 1, 1) * n
                 + torch.arange(n, dtype=torch.int32).view(1, 1, 1, n)).expand(1, hl, ec, n).contiguous()),
            # unused buffer rows read input row hl * n: past the last row, never read
            u32(torch.full((1, hl, ec, n + 1), hl * n, dtype=torch.int32)),
            lay.replicated(((torch.arange(hl).view(hl, 1) * ec + torch.arange(ec).view(1, ec)) * n).float()
                           .view(1, hl, 1, ec)),
        ))  # fmt: skip

    def _const(self, key, make):
        if key not in self._consts:
            self._consts[key] = make()
        return self._consts[key]

    def _fma(self, acc: ttnn.Tensor, a: ttnn.Tensor, b: ttnn.Tensor, mem=None) -> ttnn.Tensor:
        """acc + a * b (fp32, a broadcast over the last dim, b over rows): addcmul, else multiply and add."""
        if self.fused_fma:
            try:
                return ttnn.addcmul(acc, a, b, memory_config=mem)
            except Exception as e:  # noqa: BLE001 - any rejection falls back to the unfused ops
                self.fused_fma = False
                logger.warning(f"addcmul not supported here, using multiply + add: {e}")
        return ttnn.add(acc, ttnn.multiply(a, b, memory_config=mem), memory_config=mem)

    def _swiglu_scaled(self, g: ttnn.Tensor, u: ttnn.Tensor, ws: ttnn.Tensor) -> ttnn.Tensor:
        """swiglu7(g, u) * ws -> bf16: fused input activations (3 ops), else the unfused chain if ttnn rejects them."""
        if self.fused_swiglu:
            try:
                return swiglu7_scaled(g, u, ws)
            except Exception as e:  # noqa: BLE001 - any rejection falls back to the unfused ops
                self.fused_swiglu = False
                logger.warning(f"fused swiglu7 not supported, using the unfused chain: {e}")
        return to_bf16(ttnn.multiply(swiglu7(g, u), ws))

    def _slots_scatter(self, mask_r: ttnn.Tensor, capacity: int) -> ttnn.Tensor | None:
        """Each ranked expert's tokens in row order, by scatter: mask_r [1, h, n, ec] (0/1) -> uint32 row-major
        [1, h, ec, capacity], token t of expert k at its rank among k's tokens; unused slots hold token 0. None (and
        the sort from then on) if ttnn rejects the scatter."""
        _, h, n, ec = mask_r.shape
        try:
            rank = ttnn.subtract(ttnn.cumsum(mask_r, dim=2), 1.0)
            # unrouted pairs (and, with speculative capacities, ranks past the capacity) -> the spare column `capacity`
            dest = ttnn.where(mask_r, ttnn.clamp(rank, min=0.0, max=float(capacity)), float(capacity))
            dest = ttnn.to_layout(ttnn.typecast(ttnn.transpose(dest, -2, -1), ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            tokens = self._const(("tokens", h, ec, n), lambda: self.layout.replicated(
                torch.arange(n, dtype=torch.int32).view(1, 1, 1, n).expand(1, h, ec, n).contiguous(),
                dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT))  # fmt: skip
            base = self._const(("slot_base", h, ec, capacity), lambda: self.layout.replicated(
                torch.zeros(1, h, ec, capacity + 1, dtype=torch.int32), dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT))  # fmt: skip
            slots = ttnn.scatter(base, -1, dest, tokens)
            return ttnn.slice(slots, [0, 0, 0, 0], [1, h, ec, capacity])
        except Exception as e:  # noqa: BLE001 - any rejection falls back to the sort
            self.scatter_slots = False
            logger.warning(f"scatter slots not supported, using sort: {e}")
            return None

    def _slots(self, key_t: ttnn.Tensor, capacity: int) -> ttnn.Tensor:
        """Row indices of the `capacity` largest keys per expert row of key_t [1, h, ec, n] -> uint32 [1, h, ec, cap]."""
        idx = None
        if (capacity, key_t.shape[-1]) not in _TOPK_TOO_LARGE:
            try:
                _, idx = ttnn.topk(key_t, k=capacity, dim=-1, largest=True, sorted=True)
            except RuntimeError:
                _TOPK_TOO_LARGE.add((capacity, key_t.shape[-1]))
                logger.info(f"topk k={capacity} over {key_t.shape[-1]} does not fit; using sort")
        if idx is None:
            _, idx = ttnn.sort(key_t, dim=-1, descending=True)
            idx = ttnn.slice(idx, [0, 0, 0, 0], [1, key_t.shape[1], key_t.shape[2], capacity])
        return ttnn.typecast(idx, ttnn.uint32) if idx.dtype != ttnn.uint32 else idx

    @classmethod
    def _capacity(cls, load: int, n: int) -> int:
        """Load rounded up to the next of CAPACITIES (at most 25 % padding above 512 rows), at most the n gathered rows
        (a multiple of 32). Few capacities keep the expert programs' shapes few: routing changes at every denoising
        step, and each new shape compiles its kernels."""
        return min(n, next((c for c in cls.CAPACITIES if c >= load), n))

    @classmethod
    def _plan(cls, caps: list[int], n: int) -> list[tuple[int, int, int]]:
        """Tiers (first rank, end rank, capacity) over the ranks of experts sorted by load, from `caps`, the largest
        load at each rank over the devices (non-increasing): the cheapest split into at most MAX_TIERS tiers starting
        at TIER_STARTS, counting each tier's rows plus TIER_COST_ROWS (dynamic programming over the starts)."""
        return cls._plan_cost(caps, n)[1]

    @classmethod
    def _plan_cost(cls, caps: list[int], n: int) -> tuple[int, list[tuple[int, int, int]]]:
        """(cost in rows, tiers) of `_plan`."""
        ec = len(caps)
        bounds = [0] + [a for a in cls.TIER_STARTS if a < ec] + [ec]
        capb = [cls._capacity(caps[b], n) for b in bounds[:-1]]
        nb, tc = len(bounds), cls.TIER_COST_ROWS
        # best[k][j]: cheapest (cost, tier end indices) covering ranks [0, bounds[j]) with k tiers.
        best = [{0: (0, [])}]
        for _ in range(cls.MAX_TIERS):
            prev, cur = best[-1], {}
            for i, (c0, ends) in prev.items():
                for j in range(i + 1, nb):
                    c = c0 + (bounds[j] - bounds[i]) * capb[i] + tc
                    if j not in cur or c < cur[j][0]:
                        cur[j] = (c, ends + [j])
            best.append(cur)
        last = nb - 1
        cost, ends = min((b[last] for b in best[1:] if last in b), key=lambda t: t[0])
        starts = [0] + ends[:-1]
        return cost, [(bounds[i], bounds[j], capb[i]) for i, j in zip(starts, ends)]

    # ---- replicated ("hot") experts
    # Real routing is very uneven: per head one or a few experts take thousands of the n gathered rows, and since
    # every device runs the same shapes, their capacity is paid by all 8 devices. A hot expert is instead replicated
    # over the SP axis (its weights gathered once per ranking to every device) and runs on each device's own R = n / sp
    # rows only, scaled by its routing weight (zero off its tokens: the same sum as routing), added after the
    # reduce-scatter. The cold experts keep the tiered path with the hot ones masked out. Per local head the number
    # of hot experts (the same on every TP device) is the cheapest of a few candidates: k * R rows plus the cold tiers'.
    HOT_MAX = 16  # most hot experts per head

    def _hot(self, loads: torch.Tensor, n: int) -> dict:
        """From every device's expert loads [H, sp, ec]: per local head the hot experts (cost-minimal count, highest
        loads), as {"k": [k per local head], "experts": [[tp, k] flat expert ids (device * ec + local) per local
        head], "cold": [H, sp, ec] 0/1 (0 = hot), "cost": hot rows + cold tier rows (fresh ranking)}."""
        hl = self.local_heads
        h_all, sp, ec = loads.shape
        tp, r = h_all // hl, n // sp
        cold = torch.ones(h_all, sp, ec)
        ks, experts, total = [], [], 0
        for hh in range(hl):
            lh = loads[hh::hl].reshape(tp, sp * ec).float()
            top = torch.sort(lh, dim=-1, descending=True, stable=True).indices
            best = None
            # candidate counts: the experts above R / 2, R, 2 R rows on the busiest TP device, and R's neighbours
            cnt = [int((lh > t).sum(-1).max()) for t in (r / 2, r, 2 * r)]
            cands = {0, *cnt, cnt[1] + 1, max(cnt[1] - 1, 0)} if self.hot else {0}
            lo = min(self.hot_min, sp * ec) if self.hot else 0
            for k in sorted({min(max(k, lo), self.HOT_MAX, sp * ec) for k in cands}):
                if best is not None and k * r >= best[0]:
                    break
                c = torch.ones(tp, sp * ec)
                c.scatter_(1, top[:, :k], 0.0)
                caps = (lh * c).view(tp, sp, ec).sort(dim=-1, descending=True).values.reshape(-1, ec).max(dim=0).values
                cost = self._plan_cost([int(v) for v in caps], n)[0] + k * r + (self.TIER_COST_ROWS if k else 0)
                if best is None or cost < best[0]:
                    best = (cost, k, c)
            cost, k, c = best
            ks.append(k)
            experts.append(top[:, :k].clone())
            cold[hh::hl] = c.view(tp, sp, ec)
            total += cost
        return {"k": ks, "experts": experts, "cold": cold, "cost": total}

    def _hot_rows(self, ks: list[int], n: int) -> int:
        """Rows (with tier costs) one device runs for the hot experts `ks` (per local head) on its n / sp rows."""
        return sum(k * (n // self.layout.sp) + self.TIER_COST_ROWS for k in ks if k)

    def _hot_tensors(self, hot: dict) -> dict:
        """Device tables of the hot experts: cold [1, hl, 1, ec] fp32 per device (1 = cold); sel [1, hl, E, kmax]
        bf16 per TP device (column j of local head hh picks its j-th hot expert's routing weight); hot_rows
        [1, K * d] uint32 per device (K = sum of k: each slot's d weight rows on its owner device, row 0 elsewhere)
        and own [1, K, 1, 1] bf16 (1 on the owner)."""
        lay, hl, d, e = self.layout, self.local_heads, self.d, self.num_experts
        ks, sp, ec = hot["k"], lay.sp, self.local_experts
        tp, kt, kmax = lay.tp, sum(ks), max(ks)
        out = {"k": ks, "experts": hot["experts"], "cold": hot["cold"], "cold_t": None}
        if kt == 0:
            return out
        dev = lay.mesh_device
        out["cold_t"] = self._upload(hot["cold"])
        sel = torch.zeros(1, tp * hl, e, kmax)
        rows = torch.zeros(1, tp, sp, kt * d, dtype=torch.int32)
        own = torch.zeros(tp, kt, sp, 1)
        q = 0
        for hh, k in enumerate(ks):
            for j in range(k):
                for t in range(tp):
                    f = int(hot["experts"][hh][t, j])
                    s, loc = divmod(f, ec)
                    sel[0, t * hl + hh, f, j] = 1.0
                    rows[0, t, s, q * d : (q + 1) * d] = (hh * ec + loc) * d + torch.arange(d, dtype=torch.int32)
                    own[t, q, s, 0] = 1.0
                q += 1
        out["sel"] = tensor.from_torch(sel, device=dev, dtype=ttnn.bfloat16, mesh_axes=[None, lay.tp_axis, None, None])
        out["hot_rows"] = tensor.from_torch(rows, device=dev, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                            mesh_axes=[None, lay.tp_axis, lay.sp_axis, None])  # fmt: skip
        out["own"] = tensor.from_torch(own, device=dev, dtype=ttnn.bfloat16, mesh_axes=[lay.tp_axis, None, lay.sp_axis, None])
        return out

    def _hot_weights(self, hot: dict, tables: list[ttnn.Tensor]) -> list[ttnn.Tensor]:
        """The hot experts' gate / up [1, K, d, I] and down [1, K, I, d] weights on every device: each device gathers
        its own slots' rows (zero elsewhere), an all-gather over the SP axis, and the sum of the 8 blocks (exact:
        one non-zero term per slot)."""
        lay, d, inter, kt = self.layout, self.d, self.inter, sum(hot["k"])
        sp = lay.sp
        idx = ttnn.reshape(hot["hot_rows"], [1, kt * d])
        out = []
        for t in tables:
            w = ttnn.reshape(ttnn.embedding(idx, t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16), [1, kt, d, inter])
            w = ttnn.multiply(w, hot["own"])
            g = lay.ccl_manager.all_gather(w, dim=1, mesh_axis=lay.sp_axis, use_hyperparams=False)  # [1, sp * K, d, I]
            acc = ttnn.slice(g, [0, 0, 0, 0], [1, kt, d, inter])
            for s in range(1, sp):
                acc = ttnn.add(acc, ttnn.slice(g, [0, s * kt, 0, 0], [1, (s + 1) * kt, d, inter]))
            out.append(acc)
        out[2] = ttnn.transpose(out[2], -2, -1)
        if self.bf8_experts:  # low-precision configuration only
            out = [ttnn.typecast(w, ttnn.bfloat8_b) for w in out]
        return out

    def _hot_forward(self, x_heads: ttnn.Tensor, w_bf16: ttnn.Tensor, tables: list[ttnn.Tensor]) -> ttnn.Tensor | None:
        """Hot experts on this device's own rows: x_heads [1, hl, R, d] bf16, w_bf16 [1, hl, R, E] routing weights
        -> [1, hl, R, d] fp32 (per head the sum of its hot experts' bf16 outputs), or None without hot experts."""
        hot = self.ranked
        ks = hot["k"]
        if not sum(ks):
            return None
        d, r = self.d, x_heads.shape[2]
        if "hot" not in hot["weights"]:
            hot["weights"]["hot"] = self._hot_weights(hot, tables)
        w_g, w_u, w_d = hot["weights"]["hot"]
        # each hot slot's routing weight (exact: 0/1 selection)
        ws_all = ttnn.matmul(w_bf16, hot["sel"], dtype=ttnn.float32, compute_kernel_config=self.compute)  # [1, hl, R, kmax]
        xs, ws = [], []
        for hh, k in enumerate(ks):
            if k:
                x_h = ttnn.slice(x_heads, [0, hh, 0, 0], [1, hh + 1, r, d])
                xs.extend([x_h] * k)
                ws.append(ttnn.permute(ttnn.slice(ws_all, [0, hh, 0, 0], [1, hh + 1, r, k]), (0, 3, 2, 1)))
        xs = ttnn.concat(xs, dim=1) if len(xs) > 1 else xs[0]  # [1, K, R, d]
        ws = ttnn.concat(ws, dim=1) if len(ws) > 1 else ws[0]  # [1, K, R, 1]
        emm = lambda t, w, dt=ttnn.float32: ttnn.matmul(t, w, dtype=dt, compute_kernel_config=self.expert_compute)  # noqa: E731
        hidden = self._swiglu_scaled(emm(xs, w_g), emm(xs, w_u), ws)
        y = emm(hidden, w_d, ttnn.bfloat16)  # [1, K, R, d]
        heads, q = [], 0
        for k in ks:
            if not k:
                heads.append(self._const(("hot_zero", r, d), lambda: self.layout.replicated(torch.zeros(1, 1, r, d))))
                continue
            acc = None
            for j in range(q, q + k):
                yj = to_f32(ttnn.slice(y, [0, j, 0, 0], [1, j + 1, r, d]))
                acc = yj if acc is None else ttnn.add(acc, yj)
            heads.append(acc)
            q += k
        return ttnn.concat(heads, dim=1) if len(heads) > 1 else heads[0]

    def _plans(self, loads: torch.Tensor, order: torch.Tensor, n: int,
               bounds: list[list[tuple[int, int]]] | None = None) -> tuple[list[list[tuple[int, int, int]]], int]:  # fmt: skip
        """Per local head the tiers for the experts in `order` [H, sp, ec] (rank -> expert): planned (`_plan`) or, with
        `bounds`, the given rank ranges with capacities from these loads; and their cost in rows."""
        hl, ec = self.local_heads, loads.shape[-1]
        plans = []
        for hh in range(hl):
            ranked = torch.gather(loads[hh::hl].long(), -1, order[hh::hl])  # [tp, sp, ec]
            caps = [int(c) for c in ranked.reshape(-1, ec).max(dim=0).values]
            if bounds is None:
                plans.append(self._plan(caps, n))
            else:
                plans.append([(a, b, self._capacity(max(caps[a:b]), n)) for a, b in bounds[hh]])
        return plans, sum((b - a) * c + self.TIER_COST_ROWS for tiers in plans for a, b, c in tiers)

    def _rank_tensors(self, loads: torch.Tensor, n: int) -> tuple[list[list[tuple[int, int, int]]], ttnn.Tensor, ttnn.Tensor,
                                                           ttnn.Tensor]:  # fmt: skip
        """From every device's expert loads [H, sp, ec] (H = tp * local heads): per local head the tiers, and per
        device and local head its experts sorted by load (ties in expert order):
        perm [1, hl, ec, ec] bf16 0/1 (column k picks the rank-k expert), offset [1, hl, 1, ec] fp32 (each expert's
        first row in the expert rows of all local heads, concatenated head by head and tier by tier), weight_rows
        [1, hl, 1, ec * d] uint32 row-major (rows of the ranked experts in the [hl * ec * d, I] weight tables).

        The ranking, its tier bounds and the ranked experts' gathered weights are kept (`self.ranked`) and reused while
        the kept ranking costs at most REGATHER_COST_ROWS more rows than a fresh one (routing changes slowly between
        the CFG passes and denoising steps; the gather is the expensive part)."""
        lay, hl, d = self.layout, self.local_heads, self.d
        h_all, sp, ec = loads.shape
        kept, hot = self.ranked, None
        if kept is not None:
            # Hot experts as kept: their loads 0 (masked out of the tiered path, last in the ranking).
            kept_plans, kept_cost = self._plans(loads * kept["cold"], kept["order"], n, kept["bounds"])
            kept_cost += self._hot_rows(kept["k"], n)
            base = kept["base"].get(n)  # the last fresh cost for n (planning is ~10 ms of host time: not every call)
            if base is None or kept_cost > base + self.REGATHER_COST_ROWS // 2:
                hot = self._hot(loads, n)
                kept["base"][n] = hot["cost"]
                if kept_cost > hot["cost"] + self.REGATHER_COST_ROWS:
                    kept = None
            if kept is not None:
                order, plans = kept["order"], kept_plans
        dev, axes = lay.mesh_device, [None, lay.tp_axis, lay.sp_axis, None]
        if kept is None:
            hot = hot or self._hot(loads, n)
            cold = loads * hot["cold"]  # hot experts' loads 0: last in the ranking, masked out of the tiered path
            order = torch.sort(cold.long(), dim=-1, descending=True, stable=True).indices  # [H, sp, ec] rank -> expert
            plans, _ = self._plans(cold, order, n)
            self._drop_spec()  # speculative plans hold the old ranking
            self._drop_ranked()
            # perm and weight_rows built on device from the order (integers below 2^24: exact in fp32).
            order_t = tensor.from_torch(order.float().view(1, h_all, sp, ec), device=dev, dtype=ttnn.float32,
                                        mesh_axes=axes)  # [1, hl, 1, ec (rank)] per device  # fmt: skip
            iota_e, iota_d, head_base = self._const("rank_consts", lambda: (
                lay.replicated(torch.arange(ec, dtype=torch.float32).view(1, 1, ec, 1)),
                lay.replicated(torch.arange(d, dtype=torch.float32).view(1, 1, 1, d)),
                lay.replicated((torch.arange(hl, dtype=torch.float32) * ec).view(1, hl, 1, 1))))  # fmt: skip
            perm_t = to_bf16(ttnn.eq(order_t, iota_e))  # [1, hl, ec (expert), ec (rank)]
            base = ttnn.multiply(ttnn.add(ttnn.reshape(order_t, [1, hl, ec, 1]), head_base), float(d))  # [1, hl, ec, 1]
            rows_t = ttnn.reshape(ttnn.add(base, iota_d), [1, hl, 1, ec * d])
            rows_t = ttnn.to_layout(ttnn.typecast(rows_t, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            self.ranked = kept = {"order": order, "bounds": [[(a, b) for a, b, _ in tiers] for tiers in plans],
                                  "perm": perm_t, "rows": rows_t, "weights": {}, "base": {n: hot["cost"]}}  # fmt: skip
            kept.update(self._hot_tensors(hot))
            self.regathers += 1
        # The offset table depends only on the ranking and the tiers, which repeat across calls: upload it once per
        # (ranking, plan) (small host-to-device writes cost ~50 ms on some nodes).
        key = (id(kept["order"]), tuple(tuple(t) for t in plans))
        cache = kept.setdefault("offsets", {})
        if key not in cache:
            if len(cache) >= 64:
                cache.clear()
            cache[key] = self._plan_tensors(plans, order, with_caps=False)[0]
        return plans, kept["perm"], cache[key], kept["rows"]

    def _plan_tensors(self, plans: list[list[tuple[int, int, int]]], order: torch.Tensor,
                      with_caps: bool = True) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:  # fmt: skip
        """Per device and local head, for the experts ranked by `order` [H, sp, ec] and tiered by `plans`: each
        expert's first row in the expert rows of all local heads (offset [1, hl, 1, ec] fp32) and its tier's capacity
        (cap [1, hl, 1, ec] fp32, `with_caps`)."""
        offset, cap = self._plan_host(plans, order)
        return self._upload(offset), self._upload(cap) if with_caps else None

    def _upload(self, x: torch.Tensor) -> ttnn.Tensor:
        """Host [k?, H, sp, ec] -> device [k or 1, hl, 1, ec] per (tp, sp) device, fp32."""
        lay = self.layout
        x = x if x.dim() == 4 else x.unsqueeze(0)
        return tensor.from_torch(x.contiguous(), device=lay.mesh_device, dtype=ttnn.float32,
                                 mesh_axes=[None, lay.tp_axis, lay.sp_axis, None])  # fmt: skip

    def _plan_host(self, plans: list[list[tuple[int, int, int]]], order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Host offset and capacity per (head, device, expert) [H, sp, ec] (see _plan_tensors)."""
        hl = self.local_heads
        h_all, sp, ec = order.shape
        offset_rank, cap_rank, total = torch.zeros(h_all, sp, ec), torch.zeros(h_all, sp, ec), 0
        for hh, tiers in enumerate(plans):
            off, cap = torch.zeros(ec), torch.zeros(ec)
            for a, b, c in tiers:
                off[a:b] = total + c * torch.arange(b - a)
                cap[a:b] = c
                total += (b - a) * c
            offset_rank[hh::hl], cap_rank[hh::hl] = off, cap
        by_expert = lambda r: torch.zeros(h_all, sp, ec).scatter_(-1, order, r)  # noqa: E731
        return by_expert(offset_rank), by_expert(cap_rank)

    # ---- speculative capacities: no host read inside the layer stack
    # With `speculate`, a call whose row count n was seen before runs with the tiers planned for the previous call
    # (from its loads with SPEC_MARGIN headroom) instead of reading this call's loads first: the expert loads stay on
    # device (`pending`), routed (token, expert) pairs past their expert's capacity are dropped from the slots and the
    # combine, and `finish_speculative` (once per transformer pass) reads every layer's loads in one transfer. If any
    # expert overflowed its capacity the pass is wrong and the caller runs it again with host-read loads (exact, the
    # old path); otherwise every result is exact and the loads plan the next call.
    trace_owned: set[int] = set()  # ids of load tensors owned by a captured trace (never deallocated by finish)
    finish_timing: dict[str, float] = {}  # host seconds in finish_speculative: loads read, checks + plans + upload
    SPEC_MARGIN = 1.25  # planned load = max(load of the last two calls) * margin + SPEC_SLACK (pipeline job 247329:
    SPEC_SLACK = 64  # 1.15 and 16 rows overflowed at every denoising step, mostly small low-rank loads)
    REPLAN_SAVING = 1.25  # replan a kept speculative plan when it runs this many times the rows of a fresh one

    def _spec_state(self, loads: torch.Tensor, n: int, bounds=None, defer: bool = False) -> dict:
        order, cold = self.ranked["order"], self.ranked["cold"]
        margin = self._margin(loads, cold, n)
        plans, rows = self._plans(margin, order, n, bounds if bounds is not None else self.ranked["bounds"])
        rows += self._hot_rows(self.ranked["k"], n)
        state = {"plans": plans, "rows": rows, "order": order, "cold": cold, "serial": next(_SERIAL)}
        if defer:  # host tables only; finish_speculative uploads every deferred plan in one transfer
            state["host"] = self._plan_host(plans, order)
            state["offset"] = state["cap"] = None
        else:
            state["offset"], state["cap"] = self._plan_tensors(plans, order)
        return state

    def _margin(self, loads: torch.Tensor, cold: torch.Tensor, n: int) -> torch.Tensor:
        """Planned cold loads: load * SPEC_MARGIN + SPEC_SLACK, hot experts 0 (an expert never gets more than the
        n rows: capacities stop at n)."""
        return (loads.float() * self.SPEC_MARGIN + self.SPEC_SLACK).ceil().clamp(max=n) * cold

    def traceable(self, n: int) -> bool:
        """The next call with n rows runs the speculative path with every weight already gathered (no host
        transfer, no new persistent tensor): it can run inside a captured trace. The fused-expert path has no host
        transfer at all: traceable once its weights and per-n constants exist (made by an untraced call)."""
        if self.fused_experts:
            weights = self._expk_w if self._use_expk() else self._fused_w
            return weights is not None and ("fused_consts", n) in self._consts
        st = self.spec.get(n)
        return (self.speculate and st is not None and self.ranked is not None and st["order"] is self.ranked["order"]
                and all((hh, a, b) in self.ranked["weights"] for hh, tiers in enumerate(st["plans"])
                        for a, b, _ in tiers)
                and (not sum(self.ranked["k"]) or "hot" in self.ranked["weights"]))  # fmt: skip

    def _fits(self, loads: torch.Tensor, state: dict, log: bool = False) -> bool:
        """Every device's cold load at every rank within its tier's capacity in `state` (hot experts have none)."""
        hl = self.local_heads
        loads = loads * state["cold"]
        for hh, tiers in enumerate(state["plans"]):
            ranked = torch.gather(loads[hh::hl].long(), -1, state["order"][hh::hl])  # [tp, sp, ec]
            for a, b, c in tiers:
                if int(ranked[..., a:b].max()) > c:
                    if log:
                        logger.info(f"MoE overflow: local head {hh}, ranks {a}-{b}: load {int(ranked[..., a:b].max())}"
                                    f" > capacity {c}")  # fmt: skip
                    return False
        return True

    def _drop_spec(self) -> None:
        for st in self.spec.values():
            self._free_state(st)
        self.spec = {}

    def _update_spec(self, loads: torch.Tensor, n: int, allow_rerank: bool = True, defer: bool = False) -> dict | None:
        """After an exact call with these loads: keep the speculative plan for n if it still has headroom and is not
        much larger than a fresh one, else plan again (re-ranking if the kept ranking got too costly)."""
        prev = self.prev_loads.get(n)
        self.prev_loads[n] = loads
        if prev is not None and prev.shape == loads.shape:
            loads = torch.maximum(loads, prev)  # routing drifts between steps: plan for the larger of the last two
        state = self.spec.get(n)
        reason = "new" if state is None else "ranking"
        if state is not None and state["order"] is self.ranked["order"]:
            margin = self._margin(loads, state["cold"], n)
            _, fresh = self._plans(margin, state["order"], n, self.ranked["bounds"])
            fresh += self._hot_rows(self.ranked["k"], n)
            fits = self._fits(margin, state)
            if fits and state["rows"] <= self.REPLAN_SAVING * fresh + self.TIER_COST_ROWS:
                return None
            reason = "headroom" if not fits else "smaller"
        self.replan_reasons[reason] = self.replan_reasons.get(reason, 0) + 1
        free = self._hot(loads, n)["cost"] if allow_rerank else 0
        _, kept = self._plans(loads * self.ranked["cold"], self.ranked["order"], n, self.ranked["bounds"])
        kept += self._hot_rows(self.ranked["k"], n)
        if allow_rerank and kept > free + self.REGATHER_COST_ROWS:
            self._drop_spec()
            self._rank_tensors(loads, n)  # new ranking (and its gathered weights at the next call)
        if n in self.spec:
            self._free_state(self.spec.pop(n))
        self.spec[n] = self._spec_state(loads, n, defer=defer)
        self.replans += 1
        return self.spec[n]

    @staticmethod
    def _free_state(st: dict) -> None:
        for key in ("offset", "cap"):
            if st.get(key) is not None:
                ttnn.deallocate(st[key])

    @staticmethod
    def finish_speculative(moes: list[CoreMultiHeadMoE]) -> bool:
        """Reads the expert loads of every speculative call since the last finish (one transfer) and checks them
        against their capacities. True: all fit (results exact; plans updated for the next calls). False: some expert
        overflowed; every speculative plan is dropped, so the next pass runs with host-read loads."""
        calls = [(m, n, load, st) for m in moes for n, load, st in m.pending]
        if not calls:
            return True
        t0, ft = time.perf_counter(), CoreMultiHeadMoE.finish_timing
        lay = moes[0].layout
        stacked = ttnn.concat([load for _, _, load, _ in calls], dim=0) if len(calls) > 1 else calls[0][2]
        # Row-major before the read: one row per (call, head) instead of a padded 32x32 tile (32x less to transfer).
        rm = ttnn.to_layout(stacked, ttnn.ROW_MAJOR_LAYOUT)
        loads = tensor.to_torch(rm, mesh_axes=[None, lay.tp_axis, lay.sp_axis, None]).float()  # [calls, H, sp, ec]
        ttnn.deallocate(rm)
        if len(calls) > 1:
            ttnn.deallocate(stacked)
        t_read = time.perf_counter()
        ok = all(m._fits(loads[i], st, log=True) for i, (m, _, _, st) in enumerate(calls))
        for i, (m, n, load, st) in enumerate(calls):
            if id(load) not in CoreMultiHeadMoE.trace_owned:  # a traced pass's loads are its persistent outputs
                ttnn.deallocate(load)
            m.last_loads, m.last_plans = loads[i], st["plans"]
            m.stats.append((n, int(loads[i].max()), st["rows"], int(loads[i].sum(-1).max())))
        for m in moes:
            m.pending = []
        if not ok:
            for m in moes:
                m._drop_spec()
                m.spec_redos += 1
            return False
        deferred = [(m, st) for i, (m, n, _, _) in enumerate(calls)
                    if (st := m._update_spec(loads[i], n, defer=True)) is not None]  # fmt: skip
        if deferred:  # every new plan's tables in one upload per kind, then sliced per layer on device
            for j, key in enumerate(("offset", "cap")):
                stacked = moes[0]._upload(torch.stack([st["host"][j] for _, st in deferred]))
                for i, (_, st) in enumerate(deferred):
                    st[key] = ttnn.slice(stacked, [i, 0, 0, 0], [i + 1, *list(stacked.shape)[1:]])
                    st[f"{key}_stack"] = stacked  # (kept alive with the slices)
            for _, st in deferred:
                del st["host"]
        t_end = time.perf_counter()
        for k, dt in (("read", t_read - t0), ("plan_upload", t_end - t_read)):
            ft[k] = ft.get(k, 0.0) + dt
        return True

    def router_logits(self, x_heads: ttnn.Tensor) -> ttnn.Tensor:
        """x_heads [1, h, S, d] bf16 -> router logits x . g [1, h, S, E] fp32 in DRAM, by fp32 elementwise
        multiply-adds (ttnn.matmul accumulates below fp32 precision, see test_moe_router_matmul_precision):
        `router_lanes` accumulator lanes, held in L1 when `router_l1` (else DRAM, or if L1 is too full).
        Low-precision configuration (`router_matmul`): three bf16 matmuls over the gate split into bf16 parts (lossy:
        ttnn.matmul accumulates below fp32; top-6 agreement with fp64 0.9976, sub-agent a2)."""
        if rfpu.FPU["on"] and not self.router_matmul:  # a60: exact-lane matrix-unit route (router_fpu.py)
            return rfpu.router_logits_fpu(x_heads, self.gate.data)
        if self.router_matmul:
            h, d, e = x_heads.shape[1], self.d, self.num_experts
            parts = self._const("gate_parts", lambda: self._split_bf16(ttnn.reshape(self.gate.data, [1, h, d, e])))
            out = None
            for g in parts:
                p = ttnn.matmul(x_heads, g, dtype=ttnn.float32, compute_kernel_config=self.compute)
                out = p if out is None else ttnn.add(out, p)
            return out
        if self.router_kernel:
            try:
                # a36: two expert tiles (router2) / 2 x 2 tiles (router4) per unit, bit-identical, self-checked once
                for name, mode in (("router4", 4), ("router2", True)):
                    if name == "router4" and not self._router4_balanced(x_heads):
                        continue  # router2's deal finishes first for this row count (e.g. 928 rows: profile 252219)
                    if a36k.A36[name]:
                        g = self.gate.data
                        got = a36k.checked(name, tuple(x_heads.padded_shape),
                                           lambda: router_kernel_logits(x_heads, g, self.router_lanes, pair=mode),
                                           lambda: router_kernel_logits(x_heads, g, self.router_lanes))  # fmt: skip
                        if got is not None:
                            return got
                return router_kernel_logits(x_heads, self.gate.data, self.router_lanes)
            except Exception as e:  # noqa: BLE001 - any rejection falls back to the ttnn ops
                self.router_kernel = False
                logger.warning(f"router logits kernel failed, using the ttnn ops: {e}")
        h, s = x_heads.shape[1], x_heads.shape[2]
        lane_bytes = self.router_lanes * h * s * self.num_experts * 4
        if self.router_l1 and lane_bytes <= self.ROUTER_L1_MAX_BYTES.get(s, 64 << 20):
            fused = self.fused_fma
            try:
                return ttnn.to_memory_config(self._router_lanes(x_heads, ttnn.L1_MEMORY_CONFIG),
                                             ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - e.g. out of L1: DRAM for this row count from then on
                self.fused_fma = fused  # (an L1 allocation failure is not addcmul's fault)
                self.ROUTER_L1_MAX_BYTES[s] = 0
                logger.warning(f"router accumulators in L1 failed for {s} rows, using DRAM: {e}")
        return self._router_lanes(x_heads, None)

    def _router4_balanced(self, x_heads: ttnn.Tensor) -> bool:
        """router4 (2 x 2 output tiles per unit, ~0.9 of router2's time per tile) only when its deal over the cores
        ends first: ceil(units4 / cores) * 4 * 0.9 < ceil(units2 / cores) * 2. At 928 rows per device router4 was
        slower (672 vs 552 us, profiles 252219 / 252018: 180 units on 120 cores), at 1888 faster (test_a36_kernels)."""
        g = x_heads.device().compute_with_storage_grid_size()
        n = g.x * g.y
        h, rt, ep = x_heads.shape[1], x_heads.padded_shape[2] // 32, self.num_experts // 64
        u2, u4 = h * rt * ep, h * ((rt + 1) // 2) * ep
        return -(-u4 // n) * 4 * 0.9 < -(-u2 // n) * 2

    @staticmethod
    def _split_bf16(g: ttnn.Tensor) -> list[ttnn.Tensor]:
        """fp32 g -> three bf16 tensors whose sum is g to fp32 precision."""
        parts, rest = [], g
        for _ in range(3):
            p = ttnn.typecast(rest, ttnn.bfloat16)
            parts.append(p)
            rest = ttnn.subtract(rest, ttnn.typecast(p, ttnn.float32))
        return parts

    def _router_lanes(self, x_heads: ttnn.Tensor, mem) -> ttnn.Tensor:
        h, s, d, e, b = x_heads.shape[1], x_heads.shape[2], self.d, self.num_experts, self.router_lanes
        # Inputs on dim 0: x_t [d, h, S, 1], gate_t [d, h, 1, E]. b fp32 accumulator lanes [b, h, S, E]: lane i sums
        # x_j * g_j over j = i (mod b) with fp32 multiply-adds (addcmul), then the lanes are summed pairwise.
        x_t = ttnn.permute(to_f32(x_heads), (3, 1, 2, 0))
        g_chunks = self._const(("gate_chunks", b), lambda: [
            ttnn.slice(ttnn.permute(ttnn.reshape(self.gate.data, [h, d, 1, e]), (1, 0, 2, 3)), [j, 0, 0, 0],
                       [j + b, h, 1, e]) for j in range(0, d, b)])  # fmt: skip
        acc = None
        for i, j in enumerate(range(0, d, b)):
            xs = ttnn.slice(x_t, [j, 0, 0, 0], [j + b, h, s, 1])
            if acc is None:
                acc = ttnn.multiply(xs, g_chunks[i], memory_config=mem)
            else:
                acc = self._fma(acc, xs, g_chunks[i], mem)
        k = b
        while k > 1:
            k //= 2
            acc = ttnn.add(ttnn.slice(acc, [0, 0, 0, 0], [k, h, s, e]), ttnn.slice(acc, [k, 0, 0, 0], [2 * k, h, s, e]),
                           memory_config=mem)  # fmt: skip
        return ttnn.reshape(acc, [1, h, s, e])

    def _topk_mask_scatter(self, indices: ttnn.Tensor) -> ttnn.Tensor | None:
        """0/1 fp32 [1, h, S, E], 1 at the top-k indices [1, h, S, k], by one scatter (else 3 ops per k). None (and
        the comparisons from then on) if ttnn rejects it."""
        _, h, s, k = indices.shape
        try:
            idx = ttnn.to_layout(ttnn.typecast(indices, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
            zeros, ones = self._const(("mask_consts", h, s, k), lambda: (
                self.layout.replicated(torch.zeros(1, h, s, self.num_experts), layout=ttnn.ROW_MAJOR_LAYOUT),
                self.layout.replicated(torch.ones(1, h, s, k), layout=ttnn.ROW_MAJOR_LAYOUT)))  # fmt: skip
            return ttnn.to_layout(ttnn.scatter(zeros, -1, idx, ones), ttnn.TILE_LAYOUT)
        except Exception as e:  # noqa: BLE001 - any rejection falls back to the comparisons
            self.scatter_mask = False
            logger.warning(f"top-k mask scatter not supported, using comparisons: {e}")
            return None

    def route(self, x_heads: ttnn.Tensor, pack_ok: bool = False) -> ttnn.Tensor | None:
        """x_heads [1, h, S, d] bf16 -> dense routing weights [1, h, S, E] fp32 (zero off the top-k). pack_ok (ring2
        will run): may instead leave ring2.pack_routing(indices, weights) in self._r2_packed and return None (a68 rtp)."""
        h, s = x_heads.shape[1], x_heads.shape[2]
        bias = ttnn.reshape(self.expert_bias.data, [1, h, 1, self.num_experts])
        scores = sb = None
        rfpu.maybe_compare(self, x_heads)
        if rfpu.FPU["on"] and rfpu.FPU["kernel"] and rfpu.FPU["epi"] and not self.router_matmul:
            # a60: logits on the matrix unit, sigmoid and the bias add in the kernel's epilogue
            scores, sb = rfpu.router_logits_fk(x_heads, self.gate.data, bias)
        if scores is None and a36k.A36["rte"] and self.router_kernel and not self.router_matmul and not rfpu.FPU["on"]:
            # a36: sigmoid and the bias add in the router kernel's epilogue (router2 / router4), checked bitwise
            mode = 4 if a36k.A36["router4"] and self._router4_balanced(x_heads) else True if a36k.A36["router2"] else None
            if mode is not None:
                def ref():
                    sc = ttnn.sigmoid(self.router_logits(x_heads))
                    return sc, ttnn.add(sc, bias)

                got = a36k.checked("rte", tuple(x_heads.padded_shape), lambda: router_kernel_logits(
                    x_heads, self.gate.data, self.router_lanes, pair=mode, bias=bias), ref)  # fmt: skip
                if got is not None:
                    scores, sb = got
        if scores is None:
            logits = self.router_logits(x_heads)
            if self.sections:
                self.sections.mark("route_logits")
            scores = ttnn.sigmoid(logits)
            sb = ttnn.add(scores, bias)
        _, indices = ttnn.topk(sb, k=self.top_k, dim=-1, sorted=True)
        self.last_indices = indices  # [1, h, S, top_k], read by the tests
        if a36k.A36["rtw"]:  # a36: the tail below in 4 ops instead of 9 (the same ttnn.sum: checked bitwise)
            def fast():
                probs = a36k.route_probs(scores, indices, self.top_k)
                denom = ttnn.clamp(ttnn.sum(probs, dim=-1, keepdim=True), min=1e-12)
                return a36k.route_divide(probs, denom, self.route_scale)

            from . import ring2

            if (pack_ok and a36k.A36["rtw1"] and a36k.A36["rtp"] and ring2.PACK["one"] and ring2.PACK["kernel"]
                    and ring2.PACK["round"] == 1 and 2 * self.top_k <= 16
                    and not ring2.PACK.get("check")):  # fmt: skip  (test_moe_r2's pack check needs pack_routing)
                # a68 rtp: the 4 ops + ring2's pack as one, checked bitwise against rtw1 + pack_kernel
                got = a36k.checked("rtp", tuple(scores.padded_shape), lambda: a36k.route_weights(
                    scores, indices, self.top_k, self.route_scale, mode=3, pack=True), lambda: ring2.pack_kernel(
                    indices, a36k.route_weights(scores, indices, self.top_k, self.route_scale, mode=3)))  # fmt: skip
                if got is not None:
                    self._r2_packed = got
                    return None
            if a36k.A36["rtw1"]:  # a68: the 4 ops as one (mode 3), checked bitwise against them
                got = a36k.checked("rtw1", tuple(scores.padded_shape), lambda: a36k.route_weights(
                    scores, indices, self.top_k, self.route_scale, mode=3), fast)  # fmt: skip
                if got is not None:
                    return got
            got = a36k.checked("rtw", tuple(scores.padded_shape), fast, lambda: self._route_tail(scores, indices))
            if got is not None:
                return got
        return self._route_tail(scores, indices)

    def _route_tail(self, scores: ttnn.Tensor, indices: ttnn.Tensor) -> ttnn.Tensor:
        """route() after the top-k: the 0/1 mask, the masked scores normalised to sum 1, times route_scale."""
        h, s = scores.shape[1], scores.shape[2]
        mask = self._topk_mask_scatter(indices) if self.scatter_mask else None
        if mask is None:
            try:
                idx_f = ttnn.typecast(indices, ttnn.float32)
            except RuntimeError:
                idx_f = ttnn.typecast(ttnn.typecast(indices, ttnn.uint32), ttnn.float32)
            for j in range(self.top_k):
                hit = ttnn.eq(ttnn.slice(idx_f, [0, 0, 0, j], [1, h, s, j + 1]), self.iota)
                mask = hit if mask is None else ttnn.add(mask, hit)
        probs = ttnn.multiply(scores, mask)
        # F.normalize(p=1, eps=1e-12) as the reference: top-k scores that all underflow to 0 give 0, not 0 / 0 = NaN
        denom = ttnn.clamp(ttnn.sum(probs, dim=-1, keepdim=True), min=1e-12)
        return ttnn.multiply(ttnn.divide(probs, denom), self.route_scale)

    def _local_weights(self, w_bf16: ttnn.Tensor) -> ttnn.Tensor | None:
        """This device's experts' routing weights for every row of the ring, [1, hl, n, ec] fp32, by one all-to-all
        over SP (expert group j of every device's rows to device j, received in device order: the all-gather's row
        order) instead of an all-gather of all experts' weights and a 0/1 selection matmul (the same bf16 values);
        None if the op is rejected (MOE_A2A off from then on)."""
        lay = self.layout
        try:
            wl = ttnn.experimental.all_to_all_async_generic(
                w_bf16, in_dim=2, out_dim=3, num_links=lay.ccl_manager.num_links,
                memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=lay.ccl_manager.topology, cluster_axis=lay.sp_axis,
            )  # fmt: skip
            return ttnn.typecast(wl, ttnn.float32)
        except Exception as e:  # noqa: BLE001 - any rejection: all-gather + selection matmul
            MOE_A2A["on"] = False
            logger.warning(f"MoE routing weights all-to-all failed, using all-gather + select: {type(e).__name__}: {e}")
            return None

    def forward(self, x: ttnn.Tensor, merge: bool = True) -> ttnn.Tensor:
        """x [1, 1, R, local_heads * d] bf16 (this device's head group) -> same shape bf16 (merge=False: the heads
        [1, local_heads, R, d], fused path only)."""
        lay, hl, d, sec = self.layout, self.local_heads, self.d, self.sections
        if sec:
            sec.start()
        x_heads = None
        if MOE_HEADS["on"] and x.layout == ttnn.TILE_LAYOUT and x.shape[-1] == hl * d:
            try:  # one TM op (Q-only head split) instead of reshape + permute
                x_heads = ttnn.experimental.nlp_create_qkv_heads(x, num_heads=hl, num_kv_heads=0,
                                                                 transpose_k_heads=False)[0]  # fmt: skip
            except Exception as e:  # noqa: BLE001 - any rejection: a21's permutation or reshape + permute
                MOE_HEADS["on"] = False
                logger.warning(f"MoE head split by nlp_create_qkv_heads failed: {type(e).__name__}: {e}")
        if x_heads is None:
            x_heads = _heads(x, hl, d, True)  # [1, hl, R, d]
        # a68 rtp: with ring2, route() may return None and leave the packed routing in self._r2_packed
        weights = self.route(x_heads, pack_ok=self._use_r2(x_heads, pre=True))  # [1, hl, R, E] fp32
        if sec:
            sec.mark("route_topk_weights")
        if self._use_r2(x_heads):
            from . import layers_magi2 as lm

            combined = self._forward_r2(x_heads, weights)
            if sec:
                sec.mark("combine")
            out = None
            if combined.dtype == ttnn.bfloat8_b:  # a72 LP (LP8 "rs"): the sums over SP on bf8, bf16 local rows after
                try:
                    out8 = ttnn.reduce_scatter(combined, 2, cluster_axis=lay.sp_axis,
                                               memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                               num_links=lay.ccl_manager.num_links,
                                               topology=lay.ccl_manager.reduce_scatter_topology)  # fmt: skip
                    out = ttnn.typecast(out8, ttnn.bfloat16)
                    ttnn.deallocate(out8)
                except Exception as e:  # noqa: BLE001 - the bf16 reduce-scatter (now and from then on)
                    LP8["rs"] = False
                    logger.warning(f"a72 LP bf8 MoE reduce-scatter failed, using bf16: {type(e).__name__}: {e}")
                    combined = ttnn.typecast(combined, ttnn.bfloat16)
            if out is None:
                out = lm.reduce_scatter(lay.ccl_manager, combined, dim=2, mesh_axis=lay.sp_axis)  # [1, hl, R, d]
            if sec:
                sec.mark("reduce_scatter")
            return _heads(out, hl, d, False) if merge else out
        if weights is None:  # (rtp packed for ring2, which then did not apply: the dense weights after all)
            self._r2_packed = None
            weights = self.route(x_heads)
        # Every row of the ring for this head group; then this device's experts on all of them.
        from . import layers_magi2 as lm
        from .layers_magi2 import CCL_HYPER

        x_all = None
        r_loc = x_heads.shape[2]
        if (XRMAG4["on"] and self.fused_experts and EXPIDX["on"] and COMBINE_KERNEL["on"] and self._use_expk()
                and self.lp_expk_fidelity is None and not NAN_WATCH["on"] and r_loc % 128 == 0):  # fmt: skip
            # a46: this device's rows untilized (1/8 of x_all) and gathered row-major, 4 rows per 2 KB page (a
            # free view), instead of the gathered tiles untilized in _fused_experts (bit-identical rows)
            try:
                xr = ttnn.reshape(ttnn.to_layout(x_heads, ttnn.ROW_MAJOR_LAYOUT), [1, hl, r_loc // 4, 4 * d])
                g = lm.all_gather(lay.ccl_manager, xr, dim=2, mesh_axis=lay.sp_axis, use_hyperparams=CCL_HYPER["on"])
                x_all = ttnn.reshape(g, [1, hl, g.shape[2] * 4, d])
            except Exception as e:  # noqa: BLE001 - any rejection: the tiled all-gather from then on
                XRMAG4["on"] = False
                logger.warning(f"row-major MoE all-gather failed, gathering tiles: {type(e).__name__}: {e}")
                x_all = None
        if x_all is None:
            x_all = lm.all_gather(lay.ccl_manager, x_heads, dim=2, mesh_axis=lay.sp_axis,
                                  use_hyperparams=CCL_HYPER["on"])  # fmt: skip
        w_bf16 = to_bf16(weights)
        mm = lambda t, w, dt=ttnn.float32: ttnn.matmul(t, w, dtype=dt, compute_kernel_config=self.compute)  # noqa: E731
        wl = self._local_weights(w_bf16) if MOE_A2A["on"] and lay.sp > 1 else None
        if wl is None:
            w_all = lay.ccl_manager.all_gather(w_bf16, dim=2, mesh_axis=lay.sp_axis, use_hyperparams=False)
            wl = mm(w_all, self.select)  # [1, hl, n, ec] this device's experts' weights (exact: 0/1 selection)
        if sec:
            sec.mark("all_gather")
        n, ec, inter = x_all.shape[2], self.local_experts, self.inter
        if (NOMASK["on"] and self.fused_experts and not NAN_WATCH["on"] and EXPIDX["on"] and COMBINE_KERNEL["on"]
                and self._use_expk() and (self.lp_expk_fidelity is None or self.lp_idx)
                and expert_kernel.index_supported(wl)):  # fmt: skip
            mask = None  # a46 (a44's nomask): the routing-index path does not read it
        else:
            mask = ttnn.gtz(wl)
        if x_all.layout != ttnn.TILE_LAYOUT and not expert_kernel.index_supported(wl):
            x_all = ttnn.to_layout(x_all, ttnn.TILE_LAYOUT)  # (XRMAG4, but the routing-index path is not taken)
        if self.fused_experts:  # one fused expert op, counts on device (no host read)
            _canary("weights", wl.device())
            combined = self._fused_experts(x_all, wl, mask)
            _canary("routed", wl.device())
            if NAN_WATCH["on"]:
                NAN_WATCH["items"].append([_nonfinite_rows(x_all), _nonfinite_rows(combined), _slots_per_row(mask),
                                           x_all.shape[2], _nan_rows_mul0(combined)])  # fmt: skip
            if sec:
                sec.mark("combine")
            out = lm.reduce_scatter(lay.ccl_manager, combined, dim=2, mesh_axis=lay.sp_axis)  # [1, hl, R, d]
            if NAN_WATCH["on"]:
                NAN_WATCH["items"][-1].append(_nonfinite_rows(out))
            _canary("reduce_scatter", wl.device())
            CANARY["calls"] += int(CANARY["on"])
            if sec:
                sec.mark("reduce_scatter")
            return _heads(out, hl, d, False) if merge else out
        # Every device's expert loads (host sync): the tiers and each device's experts in load order.
        load = ttnn.sum(mask, dim=2, keepdim=True)  # [1, hl, 1, ec] tokens per local expert
        state = self.spec.get(n) if self.speculate and self.ranked is not None else None
        if state is not None and state["order"] is not self.ranked["order"]:
            state = None  # planned for another ranking
        if state is not None:  # tiers from the previous call; loads checked in finish_speculative
            self.pending.append((n, load, state))
            plans, perm, offset, weight_rows = state["plans"], self.ranked["perm"], state["offset"], self.ranked["rows"]
        else:
            self.last_loads = tensor.to_torch(load, mesh_axes=[None, lay.tp_axis, lay.sp_axis, None])[0]  # [H, sp, ec]
            if sec:
                sec.mark("load_read")
            plans, perm, offset, weight_rows = self._rank_tensors(self.last_loads, n)
            self.last_plans = plans
            rows_run = sum((b - a) * c for tiers in plans for a, b, c in tiers) + sum(self.ranked["k"]) * (n // lay.sp)
            pairs = int(self.last_loads.sum(-1).max().item())  # most routed (token, expert) pairs of a device and head
            self.stats.append((n, int(self.last_loads.max().item()), rows_run, pairs))
            if self.speculate:  # (_rank_tensors just chose the ranking: no re-ranking here)
                self._update_spec(self.last_loads, n, allow_rerank=False)
        if self.ranked["cold_t"] is not None:  # hot experts run on every device's own rows (_hot_forward)
            mask = ttnn.multiply(mask, self.ranked["cold_t"])
        if sec:
            sec.mark("select_load")
        # Combine table: token row -> its expert's first row + its rank among the expert's tokens; SKIP_ROW (not read)
        # where the token does not route to the expert (or, speculative, its rank is past the expert's capacity).
        rank = ttnn.subtract(ttnn.cumsum(mask, dim=2), 1.0)
        keep = mask if state is None else ttnn.multiply(mask, ttnn.lt(rank, state["cap"]))
        row_index = ttnn.typecast(ttnn.where(keep, ttnn.add(rank, offset), float(self.SKIP_ROW)), ttnn.uint32)
        row_key = self._const(("row_key", n), lambda: self.layout.replicated(
            (n - torch.arange(n, dtype=torch.float32)).view(1, 1, n, 1)))  # fmt: skip
        tables = [ttnn.reshape(w.data, [hl * ec * d, inter]) for w in (self.w_gate, self.w_up, self.w_down_t)]
        if sec:
            sec.mark("combine_index")
        # Ranked experts (column k = the rank-k expert): routing mask and weights (0/1 permutation: exact).
        mask_r = mm(to_bf16(mask), perm)  # [1, hl, n, ec]
        wl_r_all = mm(to_bf16(wl), perm, ttnn.bfloat16)
        # Each ranked expert's tokens in row order: top-cap of (n - row) over its routed rows.
        # (with a kept ranking the loads are not sorted by rank any more: any tier may be the widest)
        cap = max(c for tiers in plans for _, _, c in tiers)
        slots_all = self._slots_scatter(mask_r, cap) if self.scatter_slots else None
        if slots_all is None:
            slots_all = ttnn.to_layout(self._slots(ttnn.transpose(ttnn.multiply(mask_r, row_key), -2, -1), cap),
                                       ttnn.ROW_MAJOR_LAYOUT)  # [1, hl, ec, cap]  # fmt: skip
        if sec:
            sec.mark("slots")
        ys = []  # expert rows of every local head, head by head and tier by tier (the order of `offset`)
        for hh, tiers in enumerate(plans):
            head = lambda t, w: ttnn.slice(t, [0, hh, 0, 0], [1, hh + 1, t.shape[2], w])  # noqa: E731 [1, 1, n, w]
            slots, wl_r = head(slots_all, cap), head(wl_r_all, ec)
            # Gather table: this head's rows [n, d | ec ranked routing weights], bf16 row-major.
            table = ttnn.to_layout(ttnn.reshape(ttnn.concat([head(x_all, d), wl_r], dim=-1), [n, d + ec]),
                                   ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
            for a, b, c in tiers:
                # One gather per tier, not one over the tiers' concatenated slots: a row-major concat compiles a
                # program per combination of tier sizes, which routing changes at every step.
                idx = ttnn.reshape(ttnn.slice(slots, [0, 0, a, 0], [1, 1, b, c]), [1, (b - a) * c])
                g = ttnn.reshape(ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
                                 [1, b - a, c, d + ec])  # fmt: skip
                if sec:
                    sec.mark("row_gather")
                xs = ttnn.slice(g, [0, 0, 0, 0], [1, b - a, c, d])
                ws = ttnn.sum(ttnn.multiply(ttnn.slice(g, [0, 0, 0, d], [1, b - a, c, d + ec]),
                                            ttnn.slice(self.eye, [0, a, 0, 0], [1, b, 1, ec])), dim=-1,
                              keepdim=True)  # [1, n_t, c, 1]: each slot's own expert weight  # fmt: skip
                kept = self.ranked["weights"]
                if (hh, a, b) not in kept:
                    wr = ttnn.reshape(ttnn.slice(weight_rows, [0, hh, 0, a * d], [1, hh + 1, 1, b * d]), [1, (b - a) * d])
                    w_g, w_u, w_dt = [ttnn.reshape(ttnn.embedding(wr, t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16),
                                                   [1, b - a, d, inter]) for t in tables]  # fmt: skip
                    kept[(hh, a, b)] = [w_g, w_u, ttnn.transpose(w_dt, -2, -1)]  # down as [1, b - a, I, d]
                    if self.bf8_experts:  # low-precision configuration only
                        kept[(hh, a, b)] = [ttnn.typecast(w, ttnn.bfloat8_b) for w in kept[(hh, a, b)]]
                w_g, w_u, w_d = kept[(hh, a, b)]
                if sec:
                    sec.mark("experts_weight_gather")
                emm = lambda t, w: ttnn.matmul(t, w, dtype=ttnn.float32, compute_kernel_config=self.expert_compute)  # noqa: E731
                hidden = self._swiglu_scaled(emm(xs, w_g), emm(xs, w_u), to_f32(ws))
                if sec:
                    sec.mark("experts_gate_up")
                y = ttnn.matmul(hidden, w_d, dtype=ttnn.bfloat16, compute_kernel_config=self.expert_compute)
                ys.append(ttnn.reshape(y, [(b - a) * c, d]))
                if sec:
                    sec.mark("experts_down")
        # Expert rows padded to a multiple of COMBINE_ROWS_STEP (zero rows, never read): post_combine_reduce compiles
        # the table's row count into its reader.
        rows = sum((b - a) * c for tiers in plans for a, b, c in tiers)
        pad = -rows % self.COMBINE_ROWS_STEP
        for k in range(pad.bit_length()):  # zero blocks of 2^k rows (shared by all layers), k from the binary of pad
            if pad >> k & 1:
                key = (id(lay.mesh_device), 1 << k, d)
                if key not in _ZERO_ROWS:
                    _ZERO_ROWS[key] = lay.replicated(torch.zeros(1 << k, d), dtype=ttnn.bfloat16)
                ys.append(_ZERO_ROWS[key])
        y =ttnn.to_layout(ttnn.concat(ys, dim=0) if len(ys) > 1 else ys[0], ttnn.ROW_MAJOR_LAYOUT)
        if sec:
            sec.mark("experts_concat")
        # Every local head at once: (head, token) pairs as rows.
        ri = ttnn.to_layout(ttnn.reshape(row_index, [1, 1, hl * n, ec]), ttnn.ROW_MAJOR_LAYOUT)
        wt = ttnn.to_layout(ttnn.reshape(to_bf16(mask), [1, 1, hl * n, ec]), ttnn.ROW_MAJOR_LAYOUT)
        combined = ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y, wt, expert_dim=3, output_memory_config=ttnn.DRAM_MEMORY_CONFIG, combine_row_index=ri,
            skip_row=self.SKIP_ROW,
        )  # [1, 1, hl * n, d]: sum of each (head, token)'s local expert rows  # fmt: skip
        combined = ttnn.reshape(to_bf16(combined), [1, hl, n, d])
        if sec:
            sec.mark("combine")
        out = lay.ccl_manager.reduce_scatter(combined, dim=2, mesh_axis=lay.sp_axis)  # [1, hl, R, d]
        if sec:
            sec.mark("reduce_scatter")
        hot = self._hot_forward(x_heads, w_bf16, tables)
        if hot is not None:
            out = to_bf16(ttnn.add(to_f32(out), hot))
            if sec:
                sec.mark("hot_experts")
        return merge_heads(out) if merge else out


class MultiHeadMoELayer(Module):
    """`MultiHeadMoELayer`: pre-norm (3 modalities), split linear -> multi-head MoE -> merge linear, plus a shared
    expert (1280) and a per-modality shared expert (1280), swiglu7 over both."""

    def __init__(self, layout: MeshLayout, *, shared: int = 1280, **moe_kwargs):
        super().__init__()
        self.layout, self.shared = layout, shared
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=3, mesh_device=dev)
        self.split_linear = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="col")
        self.split_linear.set_router_input()  # session 24: HiFi4 with MAGI2_SPLIT_HIFI4=1 (the router's input)
        self.merge_linear = MagiLinear(HIDDEN, HIDDEN, layout=layout, mode="row")
        self.moe_mlp = CoreMultiHeadMoE(layout, **moe_kwargs)
        kw = dict(layout=layout, mode="col", segments=[shared] * 2, out_perm=deinterleave_perm(2 * shared))
        self.shared_expert_fc1 = MagiLinear(HIDDEN, 2 * shared, num_modality=1, **kw)
        self.modality_specific_shared_expert_fc1 = MagiLinear(HIDDEN, 2 * shared, num_modality=3, **kw)
        self.shared_expert_fc2 = MagiLinear(shared, HIDDEN, layout=layout, mode="row")
        self.modality_specific_shared_expert_fc2 = MagiLinear(shared, HIDDEN, layout=layout, mode="row", num_modality=3)
        self.swiglu_kw: dict = {}  # low-precision configuration: swiglu7_halves' dtype / f32 (shared experts)
        self.lp_kcat = False  # low-precision configuration: the MoE output K-concat (MOE_KCAT) with bf8 weights too

    def _swiglu(self, h: ttnn.Tensor) -> ttnn.Tensor:
        if FAST_SUBLAYERS:
            return swiglu7_halves(h, **self.swiglu_kw)
        half = h.shape[-1] // 2
        g = ttnn.slice(h, [0, 0, 0, 0], [1, 1, h.shape[2], half])
        u = ttnn.slice(h, [0, 0, 0, half], [1, 1, h.shape[2], 2 * half])
        return to_bf16(swiglu7(to_bf16(g), to_bf16(u)))

    def _kcat_ok(self, masks) -> bool:
        from . import layers_magi2 as lm

        lins = (self.merge_linear, self.shared_expert_fc2, self.modality_specific_shared_expert_fc2)
        return (MOE_KCAT["on"] and MOE_SUM_AR["on"] and FAST_SUBLAYERS and lm.ELTWISE["on"] and masks is not None
                and len(masks) >= 3 and self.modality_specific_shared_expert_fc2.uses_kcat(masks)
                and (all(lin.weight.data.dtype == ttnn.bfloat16 for lin in lins)
                     or (self.lp_kcat and all(lin.weight.data.dtype == ttnn.bfloat8_b for lin in lins))))  # fmt: skip

    def _sum_weight(self) -> ttnn.Tensor:
        """[merge; shared fc2; modality fc2 (K-concatenated)] stacked along K: [768 + 320 + 3 * 320, 3072] per device,
        made on device once (exact copies); the modality fc2's own K-concatenated copy is dropped (DRAM)."""
        mod = self.modality_specific_shared_expert_fc2
        ws = (self.merge_linear.weight.data, self.shared_expert_fc2.weight.data, mod.weight.data)
        hit = getattr(self, "_sum_w", None)
        if hit is None or any(a is not b for a, b in zip(hit[0], ws)):
            if hit is not None:
                ttnn.deallocate(hit[1])
            kc = MagiLinear.kcat_blocks(ws[2], mod.num_modality)
            hit = self._sum_w = (ws, ttnn.concat([ws[0], ws[1], kc], dim=0))
            ttnn.deallocate(kc)
            old = getattr(mod, "_kcat", None)
            if old is not None:
                ttnn.deallocate(old[1])
                mod._kcat = None
        return hit[1]

    def _sum_weight_video(self) -> ttnn.Tensor:
        """[merge; shared fc2; modality fc2's video block] stacked along K: [768 + 320 + 320, 3072] per device (a52
        MOE_KSPLIT), made on device once (exact copies)."""
        mod = self.modality_specific_shared_expert_fc2
        ws = (self.merge_linear.weight.data, self.shared_expert_fc2.weight.data, mod.weight.data)
        hit = getattr(self, "_sum_wv", None)
        if hit is None or any(a is not b for a, b in zip(hit[0], ws)):
            if hit is not None:
                ttnn.deallocate(hit[1])
            n = ws[2].shape[-1] // mod.num_modality
            v = ttnn.slice(ws[2], [0, 0], [ws[2].shape[0], n])
            hit = self._sum_wv = (ws, ttnn.concat([ws[0], ws[1], v], dim=0))
            ttnn.deallocate(v)
        return hit[1]

    def _ones_mask(self) -> ttnn.Tensor:
        """fp32 [1, 1, 32, 1] ones (moe_kcat's single mask on every row: c unmasked)."""
        if getattr(self, "_ones", None) is None:
            self._ones = self.layout.replicated(torch.ones(1, 1, 32, 1), dtype=ttnn.float32)
        return self._ones

    def _ksplit(self, moe_out, x1, x2, masks, tail) -> ttnn.Tensor:
        """a52 MOE_KSPLIT: [MoE heads | x1 | x2] @ [merge; shared fc2; modality fc2 video] on every row, the tail
        row-tiles' full K-concat product written over them; then the TP all-reduce (bf16)."""
        from . import layers_magi2 as lm
        from .eltwise_kernel import moe_kcat, patch_rows

        cfg = self.merge_linear.compute
        xv = moe_kcat(moe_out, x1, x2, [self._ones_mask()])
        y = matmul(xv, self._sum_weight_video(), compute=cfg, dtype=ttnn.bfloat16)
        ttnn.deallocate(xv)
        n0, d1 = tail[0][1] - tail[0][0], (tail[1][0] if len(tail) > 1 else 0)
        n_out = sum(b - a for a, b in tail)
        xt = moe_kcat(moe_out, x1, x2, list(masks)[:3], rows=(n0, tail[0][0], d1, n_out))
        yt = matmul(xt, self._sum_weight(), compute=cfg, dtype=ttnn.bfloat16)
        ttnn.deallocate(xt)
        patch_rows(y, yt, n0, tail[0][0], d1)
        ttnn.deallocate(yt)
        return to_bf16(self.layout.all_reduce(y))

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor], *, normed: bool = False) -> ttnn.Tensor:
        """`normed`: x is already pre_norm's bf16 output (column-split residual)."""
        sec = self.moe_mlp.sections
        if sec:
            sec.start()
        if normed:
            norm = x
        else:
            norm = self.pre_norm.fused(x, masks, dtype=ttnn.bfloat16) if FAST_SUBLAYERS else to_bf16(self.pre_norm(x, masks))
        split = self.split_linear(norm)
        if sec:
            sec.mark("norm_split_linear")
        kcat = self._kcat_ok(masks)
        moe_out = self.moe_mlp(split, merge=not kcat)
        if kcat:
            try:
                from . import layers_magi2 as lm
                from .eltwise_kernel import moe_kcat

                x1 = self._swiglu(self.shared_expert_fc1(norm))
                x2 = self._swiglu(self.modality_specific_shared_expert_fc1(norm, masks))
                tail = lm.tail_of(masks)
                if (MOE_KSPLIT["on"] and tail and 1 <= len(tail) <= 2 and not lm.MMRS["on"]
                        and x2.padded_shape[-2] >= MOE_KSPLIT["min_rows"]):  # fmt: skip
                    try:
                        out = self._ksplit(moe_out, x1, x2, masks, tail)
                        if sec:
                            sec.mark("shared_experts")
                        return out
                    except Exception as e:  # noqa: BLE001 - any rejection: the K-concat on every row from then on
                        MOE_KSPLIT["on"] = False
                        logger.warning(f"MoE output K split failed, K-concat on all rows: {type(e).__name__}: {e}")
                xc = moe_kcat(moe_out, x1, x2, list(masks)[:3])
                w, cfg, out = self._sum_weight(), self.merge_linear.compute, None
                lay = self.layout
                if LP8["tprs"] and lay.tp > 1 and lay.rs_only and lay.rs_rows and not lay.a2a_ok(xc):
                    try:  # a72 LP: bf8 partial sums, the TP reduce-scatter along the rows on bf8
                        y8 = matmul(xc, w, compute=cfg, dtype=ttnn.bfloat8_b)
                        out = ttnn.reduce_scatter(y8, 2, cluster_axis=lay.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                  num_links=lay.ccl_manager.num_links,
                                                  topology=lay.ccl_manager.reduce_scatter_topology)  # fmt: skip
                        ttnn.deallocate(y8)
                    except Exception as e:  # noqa: BLE001 - the bf16 path from then on
                        LP8["tprs"] = False
                        out = None
                        logger.warning(f"a72 LP bf8 MoE output reduce-scatter failed, using bf16: {type(e).__name__}: {e}")
                if out is None and lm.MMRS["on"] and self.layout.tp > 1:
                    try:
                        out = self.layout.matmul_all_reduce(xc, w, cfg)
                    except Exception as e:  # noqa: BLE001 - matmul, then the all-reduce
                        lm.MMRS["on"] = False
                        logger.warning(f"fused matmul + reduce-scatter failed: {type(e).__name__}: {e}")
                if out is None:  # a61: matmul_sum = this, or the all-to-all + full-K matmul (TP_A2A)
                    out = self.layout.matmul_sum(xc, w, cfg)
                ttnn.deallocate(xc)
                out = to_bf16(out)
                if sec:
                    sec.mark("shared_experts")
                return out
            except Exception as e:  # noqa: BLE001 - any rejection: the separate linears from then on
                MOE_KCAT["on"] = False
                logger.warning(f"MoE output K-concat failed, using the separate linears: {type(e).__name__}: {e}")
                moe_out = merge_heads(moe_out)
        if MOE_SUM_AR["on"]:
            # the three row-parallel partial sums (bf16) added on each device, then one all-reduce: the same 3 x tp
            # bf16 partials summed in another order (instead of three all-reduces and two adds after them)
            pm = self.merge_linear(moe_out)
            if sec:
                sec.mark("merge_linear")
            x1 = self._swiglu(self.shared_expert_fc1(norm))
            x2 = self._swiglu(self.modality_specific_shared_expert_fc1(norm, masks))
            p = ttnn.add(pm, ttnn.add(self.shared_expert_fc2(x1), self.modality_specific_shared_expert_fc2(x2, masks)))
            out = to_bf16(self.layout.all_reduce(p))
            if sec:
                sec.mark("shared_experts")
            return out
        merged = to_bf16(self.layout.all_reduce(self.merge_linear(moe_out)))
        if sec:
            sec.mark("merge_linear")
        x1 = self._swiglu(self.shared_expert_fc1(norm))
        x2 = self._swiglu(self.modality_specific_shared_expert_fc1(norm, masks))
        y1 = to_bf16(self.layout.all_reduce(self.shared_expert_fc2(x1)))
        y2 = to_bf16(self.layout.all_reduce(self.modality_specific_shared_expert_fc2(x2, masks)))
        out = ttnn.add(merged, ttnn.add(y1, y2))
        if sec:
            sec.mark("shared_experts")
        return out


class PreviewLayer(Module):
    """`TransformerLayer` with the mHC residual: the hidden state is 4 streams of 3072 (bf16 [1, 1, R, 12288]).
    Before attention and before the MLP: RMSNorm over all 12288 (fp32), a projection to 24 numbers per row, then
    h_pre = sigmoid(a * x / sqrt(12288) + b) mixes the streams into the sublayer input; after it h_post = 2 * sigmoid(..)
    and the Sinkhorn-normalised 4x4 h_res give s'_i = sum_j h_res_ij s_j + h_post_i * out."""

    def __init__(self, layout: MeshLayout, layer_idx: int, **moe_kwargs):
        super().__init__()
        self.layout, self.layer_idx = layout, layer_idx
        nm = 3 if layer_idx in MM_LAYERS else 1
        dev = layout.mesh_device
        self.attention = PreviewAttention(layout, num_modality=nm)
        self.mlp = MultiHeadMoELayer(layout, **moe_kwargs) if layer_idx in MOE_LAYERS else PreviewMLP(layout,
                                                                                                    num_modality=nm)  # fmt: skip
        if layer_idx in MOE_LAYERS:
            self.mlp.moe_mlp.layer_idx = layer_idx  # (LOADSTATS records)
        n, c = MHC_STREAMS, HIDDEN
        self.mhc_norm = MultiModalityRMSNorm(n * c, num_modality=nm, mesh_device=dev)
        self.mhc_phi_fused_attn = Parameter(total_shape=[n * c, 2 * n + n * n], device=dev, dtype=ttnn.float32)
        self.mhc_phi_fused_mlp = Parameter(total_shape=[n * c, 2 * n + n * n], device=dev, dtype=ttnn.float32)
        self.matmul_scale = 1.0 / math.sqrt(n * c)
        self.affine = {}
        self.compute = hifi4(dev)
        self.fused_mix = FUSED_MHC_MIX  # stream mixes as one generic_op each (mhc_mix.py) instead of ~40 eltwise ops
        self.fold_norm = FOLD_MHC_NORM  # mHC norm weight folded into the projection (_h)
        self._folded: dict[int, ttnn.Tensor] = {}
        self.sections: Sections | None = None  # opt-in time per mHC / sublayer section (profiling)
        self.next_layer: tuple = ()  # (the next PreviewLayer,) in a PreviewBlock
        self._stats = None  # (s, phi, ss, p): s's mHC statistics, made by the post mix before (LAYERFUSE)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        n = MHC_STREAMS
        if "mhc_alpha_pre_attn" not in state:
            return
        for where in ("attn", "mlp"):
            alpha = {k: float(state.pop(f"mhc_alpha_{k}_{where}")) for k in ("pre", "post", "res")}
            pre_b, post_b = state.pop(f"mhc_bias_pre_{where}"), state.pop(f"mhc_bias_post_{where}")
            res_b = state.pop(f"mhc_bias_res_{where}")
            self.affine[where] = {
                "pre": (alpha["pre"] * self.matmul_scale, self.layout.replicated(pre_b.float().view(1, 1, 1, n))),
                "post": (alpha["post"] * self.matmul_scale, self.layout.replicated(post_b.float().view(1, 1, 1, n))),
                "res": MHCSinkhorn(self.layout.mesh_device, alpha["res"], res_b.float(), self.matmul_scale),
            }

    def _phi_folded(self, phi: Parameter) -> ttnn.Tensor:
        """phi with the mHC norm's weight folded in, diag(1 + w_m) phi (fp32 [12288, 24]); with 3 modalities the 3
        products side by side, each padded to 32 columns. Made on device once per layer (the cache keeps phi)."""
        key, norm = id(phi), self.mhc_norm
        hit = self._folded.get(key)
        if hit is not None and hit[0] is phi.data and hit[1] is norm.weight.data:
            return hit[2]
        nw = phi.data.shape[-1]
        parts = []
        for m in range(norm.num_modality):
            w = ttnn.slice(norm.weight.data, [m, 0, 0, 0], [m + 1, 1, 1, norm.dim])
            col = ttnn.reshape(ttnn.transpose(w, -2, -1), [norm.dim, 1])
            part = ttnn.multiply(phi.data, col)
            if norm.num_modality > 1:
                part = ttnn.pad(part, [(0, 0), (0, 32 - nw)], 0.0)
            parts.append(part)
        folded = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=-1)
        self._folded[key] = (phi.data, norm.weight.data, folded)
        return folded

    def _phi_local(self, phi: Parameter) -> ttnn.Tensor:
        """`_phi_folded` for the column-split streams: device t holds the rows of its columns, [n * C / tp, W] fp32
        (stream i's rows i * C + t * C / tp ..., streams stacked as in the local streams). Exact copies, made once."""
        folded = self._phi_folded(phi)
        hit = self._folded.get(("local", id(phi)))
        if hit is not None and hit[0] is folded:
            return hit[1]
        tp, n = self.layout.tp, MHC_STREAMS
        f = ttnn.to_torch(ttnn.get_device_tensors(folded)[0]).float()
        f = f.reshape(-1, f.shape[-1])[: n * HIDDEN]  # [n * C, W] (rows of stream i at i * C)
        w = f.shape[-1]
        per_dev = f.reshape(n, tp, HIDDEN // tp, w).transpose(0, 1).reshape(tp * n * (HIDDEN // tp), w)
        dev = tensor.from_torch(per_dev.contiguous(), device=self.layout.mesh_device, dtype=ttnn.float32,
                                mesh_axes=[self.layout.tp_axis, None])  # fmt: skip
        self._folded[("local", id(phi))] = (folded, dev)
        return dev

    def colsplit_ok(self, rows: int | None = None) -> bool:
        """The column-split residual applies: TP > 1, the fused mHC path (fold, fused mixes, one-pass coefficients),
        the fused sublayers with the exact pre-norms (norm_apply), bf16 linear weights for the reduce-scatter path."""
        from . import layers_magi2 as lm

        subs = (self.attention, self.mlp)
        return (self.layout.tp > 1 and HIDDEN % (self.layout.tp * 32) == 0 and self.fold_norm and self.fused_mix
                and MHC_COEF["on"] and FAST_SUBLAYERS and lm.ELTWISE["on"] and not lm.FUSED_NORM
                and not (any(sub.pre_norm.lp_fused for sub in subs)  # (fused LP norms only below LP_NORM rows)
                         and (rows is None or rows < lm.LP_NORM["fused_max_rows"]))
                and bool(self.affine))  # fmt: skip

    def _h(self, s: ttnn.Tensor, phi: Parameter, masks, local: bool = False) -> ttnn.Tensor:
        """The mHC projection of rms(s) * (1 + w) -> [1, 1, R, 24] fp32. fold_norm: rsqrt(mean(s^2) + eps) *
        (s @ diag(1 + w) phi) -- the same product without the fp32 [R, 12288] normalised copy (s is bf16, exact in the
        matmul's operand registers). `local`: s holds this TP device's columns of the streams (column-split
        residual): ss and p are the local partials summed over TP (fp32, MeshLayout.tp_sum)."""
        norm = self.mhc_norm
        if not self.fold_norm:
            assert not local, "the column-split residual needs fold_norm"
            y = norm(s, masks if norm.num_modality > 1 else None)
            return matmul(y, phi.data, dtype=ttnn.float32, compute=self.compute)
        phi_f = self._phi_local(phi) if local else self._phi_folded(phi)
        ss = p = None
        hit, self._stats = self._stats, None
        if hit is not None and isinstance(hit[2], PendingStats) and not (hit[0] is s and hit[1] is phi):
            hit[2].release()
        if hit is not None and hit[0] is s and hit[1] is phi:
            ss, p = hit[2], hit[3]  # from the post mix that made s (mhc_post_stats; local: already summed over TP)
            if isinstance(ss, PendingStats):  # a36 fincoef: the finish op inside the coefficient pass
                got = self._fincoef(ss, phi)
                if got is not None:
                    return got
                ss, p = ss.finish()
        else:
            if s.dtype == ttnn.bfloat8_b:  # a72 LP bf8 streams without the post mix's statistics: from a bf16 copy
                s = ttnn.typecast(s, ttnn.bfloat16)
            if LAYERFUSE["on"] and LAYERFUSE["stats"] and s.dtype == ttnn.bfloat16 and not s.memory_config().is_sharded():
                try:
                    if local and COLSPLIT["fin"]:  # summed over TP inside (one small all-gather)
                        ss, p = mhc_stats(s, phi_f, gather=self.layout.tp_gather_cols)
                        local = False
                    else:
                        ss, p = mhc_stats(s, phi_f)  # both in one split-K pass over the streams
                except Exception as e:  # noqa: BLE001 - any rejection falls back to the separate ops
                    LAYERFUSE["stats"] = False
                    logger.warning(f"mhc_stats failed, using row_sumsq + matmul: {type(e).__name__}: {e}")
            if ss is None:
                ss = sumsq(s)
                p = matmul(s, phi_f, dtype=ttnn.float32, compute=self.compute)
            if local:
                ss, p = self.layout.tp_sum(ss), self.layout.tp_sum(p)
        sel = (norm.num_modality > 1 and a36k.A36["coef3"] and masks is not None
               and p.padded_shape[-1] == 32 * norm.num_modality)  # fmt: skip
        if (norm.num_modality == 1 or sel) and LAYERFUSE["on"] and LAYERFUSE["coef"] and self.fused_mix and MHC_COEF["on"]:
            where = "attn" if phi is self.mhc_phi_fused_attn else "mlp"
            got = self._coef_fused(ss, p, where, list(masks)[: norm.num_modality] if sel else None)
            if got is not None:
                return got
        ms = ttnn.multiply(ss, 1.0 / norm.dim)
        rs = ttnn.rsqrt(ttnn.add(ms, norm.eps))
        if norm.num_modality > 1:
            nw, r = phi.data.shape[-1], p.shape[2]
            p = select_rows([ttnn.slice(p, [0, 0, 0, 32 * m], [1, 1, r, 32 * m + nw]) for m in range(norm.num_modality)],
                            masks)  # fmt: skip
        return ttnn.multiply(p, rs)

    @staticmethod
    def _cols(t: ttnn.Tensor, start: int, count: int) -> list[ttnn.Tensor]:
        r = t.shape[2]
        return [ttnn.slice(t, [0, 0, 0, start + i], [1, 1, r, start + i + 1]) for i in range(count)]

    def _stream(self, s: ttnn.Tensor, i: int) -> ttnn.Tensor:
        return to_f32(ttnn.slice(s, [0, 0, 0, i * HIDDEN], [1, 1, s.shape[2], (i + 1) * HIDDEN]))

    def _mark(self, name: str) -> None:
        if self.sections is not None:
            self.sections.mark(name)

    def _coef_rows(self, where: str) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Per-column scale, bias and output factor [1, 1, 1, 24] fp32 for h_pre (columns 0-3) and h_post (4-7) in
        one pass over h: (scale, bias, 1 | 2); zeros (scale, bias) / ones past column 7."""
        hit = self.affine[where].get("rows")
        if hit is None:
            n = MHC_STREAMS
            (s_pre, b_pre), (s_post, b_post) = self.affine[where]["pre"], self.affine[where]["post"]
            w = 2 * n + n * n
            scale, bias, factor = torch.zeros(1, 1, 1, w), torch.zeros(1, 1, 1, w), torch.ones(1, 1, 1, w)
            scale[..., :n], scale[..., n : 2 * n] = s_pre, s_post
            host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1)[:n]  # noqa: E731
            bias[..., :n], bias[..., n : 2 * n] = host(b_pre), host(b_post)
            factor[..., n : 2 * n] = 2.0
            hit = self.affine[where]["rows"] = tuple(self.layout.replicated(t) for t in (scale, bias, factor))
        return hit

    def _coef_fused(self, ss: ttnn.Tensor, p: ttnn.Tensor, where: str, masks=None) -> ttnn.Tensor | None:
        """h and hp by mhc_coef (one generic_op instead of _h's 4 tail ops and _hp's 5); hp kept for _hp. On the first
        call per shape, checked bitwise against the ttnn ops (switched off for good if they differ). None: not used.
        masks (a36 "coef3", multi-modality layers): p holds one block per modality, selected in the kernel."""
        norm = self.mhc_norm
        nw = self.mhc_phi_fused_attn.data.shape[-1]
        sel = dict(masks=masks, width=nw) if masks is not None else {}

        def off(e=None):  # a failure switches off coef3 only (multi-modality), else the whole coefficient pass
            if masks is not None:
                a36k.A36["coef3"] = False
            else:
                LAYERFUSE["coef"] = False
            if e is not None:
                logger.warning(f"mhc_coef{' (coef3)' if masks is not None else ''} failed, using the ttnn ops: "
                               f"{type(e).__name__}: {e}")  # fmt: skip

        try:
            consts = self.affine[where].get("coef_consts")
            if consts is None:
                n = MHC_STREAMS
                (s_pre, b_pre), (s_post, b_post) = self.affine[where]["pre"], self.affine[where]["post"]
                w = 2 * n + n * n
                scale, bias, factor = torch.zeros(w), torch.zeros(w), torch.ones(w)
                scale[:n], scale[n : 2 * n] = s_pre, s_post
                host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1)[:n]  # noqa: E731
                bias[:n], bias[n : 2 * n] = host(b_pre), host(b_post)
                factor[n : 2 * n] = 2.0
                consts = self.affine[where]["coef_consts"] = coef_consts(self.layout.replicated, 1.0 / norm.dim,
                                                                         norm.eps, scale, bias, factor)  # fmt: skip
            hr = None
            if a36k.A36["coefres"] and self.fused_mix and not (LAYERFUSE["on"] and LAYERFUSE["hres"]):
                try:  # a36: the coefficient pass also makes the Sinkhorn logits (no slice / pad / multiply / add)
                    rc = self.affine[where].get("coef_res_consts")
                    if rc is None:
                        n, sk = MHC_STREAMS, self.affine[where]["res"]
                        (s_pre, b_pre), (s_post, b_post) = self.affine[where]["pre"], self.affine[where]["post"]
                        w = 2 * n + n * n
                        scale, bias, factor = torch.zeros(w), torch.zeros(w), torch.ones(w)
                        scale[:n], scale[n : 2 * n] = s_pre, s_post
                        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1)  # noqa: E731
                        bias[:n], bias[n : 2 * n] = host(b_pre)[:n], host(b_post)[:n]
                        factor[n : 2 * n] = 2.0
                        rc = self.affine[where]["coef_res_consts"] = coef_res_consts(
                            self.layout.replicated, 1.0 / norm.dim, norm.eps, scale, bias, factor, sk.scale,
                            host(sk.bias)[: n * n], off=2 * n)  # fmt: skip
                    h, hp, hr = mhc_coef(ss, p, rc, res=True, **sel)
                except Exception as e:  # noqa: BLE001 - the plain coefficient pass from then on
                    if masks is not None:
                        raise
                    a36k.A36["coefres"] = False
                    hr = None
                    logger.warning(f"a36 coefres failed, using mhc_coef: {type(e).__name__}: {e}")
            if hr is None:
                h, hp = mhc_coef(ss, p, consts, **sel)
            key = tuple(p.padded_shape) + (("sel",) if masks is not None else ())
            if key not in _COEF_CHECKED:
                rs = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / norm.dim), norm.eps))
                if masks is not None:
                    r = p.shape[2]
                    p_sel = select_rows([ttnn.slice(p, [0, 0, 0, 32 * m], [1, 1, r, 32 * m + nw])
                                         for m in range(len(masks))], masks)  # fmt: skip
                    h_ref = ttnn.multiply(p_sel, rs)
                else:
                    h_ref = ttnn.multiply(p, rs)
                sc, bi, fa = self._coef_rows(where)
                hp_ref = to_bf16(ttnn.multiply(ttnn.sigmoid(ttnn.add(ttnn.multiply(h_ref, sc), bi)), fa))
                dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
                r, w_ = p.shape[2], (nw if masks is not None else p.shape[-1])
                same_h = bool((dev(h).float()[..., :r, :w_].view(torch.int32) ==
                               dev(h_ref).float()[..., :r, :w_].view(torch.int32)).all())  # fmt: skip
                same_hp = bool((dev(hp)[..., :r, :w_].view(torch.int16) == dev(hp_ref)[..., :r, :w_].view(torch.int16)).all())
                _COEF_CHECKED[key] = same_h and same_hp
                logger.info(f"mhc_coef self-check {key}: h bitwise {same_h}, hp bitwise {same_hp}")
            if not _COEF_CHECKED[key]:
                off()
                return None
            self._coef_hp = (h, where, hp)
            self._coef_hr = (h, where, hr) if hr is not None else None
            return h
        except Exception as e:  # noqa: BLE001 - any rejection: the ttnn ops
            off(e)
            return None

    def _fincoef(self, pend: PendingStats, phi: Parameter) -> ttnn.Tensor | None:
        """a36 "fincoef": _coef_fused's h / hp (/ hr) from mhc_post_stats' unfinished partials in one op
        (mhc_fincoef), once the coefficient pass is set up and checked for this shape; checked bitwise against the
        finish op + mhc_coef once. None: not used (the caller finishes the partials)."""
        norm = self.mhc_norm
        if not (norm.num_modality == 1 and LAYERFUSE["on"] and LAYERFUSE["coef"] and self.fused_mix and MHC_COEF["on"]
                and pend.wt == 1):  # fmt: skip
            return None
        where = "attn" if phi is self.mhc_phi_fused_attn else "mlp"
        res = a36k.A36["coefres"] and self.fused_mix and not (LAYERFUSE["on"] and LAYERFUSE["hres"])
        consts = self.affine[where].get("coef_res_consts" if res else "coef_consts")
        key = tuple(pend.p.padded_shape)
        if consts is None or not _COEF_CHECKED.get(key, False):
            return None
        got = a36k.checked("fincoef", key + (res,), lambda: mhc_fincoef(pend, consts, res),
                           lambda: mhc_coef(*pend.finish(), consts, res=res))  # fmt: skip
        if got is None:
            return None
        pend.release()
        self._coef_hp = (got[0], where, got[1])
        self._coef_hr = (got[0], where, got[2]) if res else None
        return got[0]

    def _h_res_fused(self, h: ttnn.Tensor, where: str) -> ttnn.Tensor | None:
        """h_res = bf16(MHCSinkhorn(h[:, 8:24])) by mhc_hres (one generic_op instead of slice, pad, multiply, add, max,
        subtract, exp, Sinkhorn, slice, typecast). Checked bitwise against the ttnn path on the first call per shape
        (switched off for good if they differ). None: not used."""
        n = MHC_STREAMS
        if h.dtype != ttnn.float32 or h.padded_shape[-1] != 32 or h.memory_config().is_sharded():
            return None
        try:
            sk = self.affine[where]["res"]
            hc = self.affine[where].get("hres_consts")
            if hc is None:
                dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
                hc = self.affine[where]["hres_consts"] = hres_consts(
                    self.layout.replicated, sk.scale, dev(sk.bias).reshape(-1)[:32],
                    dev(sk.col_sum).reshape(32, 32), dev(sk.row_sum).reshape(32, 32))  # fmt: skip
            h_res = mhc_hres(h, hc[0], hc[1], sk.num_iters, sk.eps, off=2 * n, nn=n * n)
            key = tuple(h.padded_shape)
            if key not in _HRES_CHECKED:
                r = h.shape[2]
                ref = to_bf16(sk(ttnn.slice(h, [0, 0, 0, 2 * n], [1, 1, r, 2 * n + n * n]), fused=True))
                dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
                a, b = dev(h_res), dev(ref)
                same = list(a.shape) == list(b.shape) and bool((a.view(torch.int16) == b.view(torch.int16)).all())
                diff = float((a.float() - b.float()).abs().max()) if list(a.shape) == list(b.shape) else -1.0
                _HRES_CHECKED[key] = same
                logger.info(f"mhc_hres self-check {key}: bitwise {same}, max diff {diff}")
            if not _HRES_CHECKED[key]:
                LAYERFUSE["hres"] = False
                return None
            return h_res
        except Exception as e:  # noqa: BLE001 - any rejection: the ttnn ops
            LAYERFUSE["hres"] = False
            logger.warning(f"mhc_hres failed, using the ttnn ops: {type(e).__name__}: {e}")
            return None

    def _hp(self, h: ttnn.Tensor, where: str) -> ttnn.Tensor:
        """h_pre (columns 0-3) and h_post (4-7) of one sublayer as one bf16 [1, 1, R, 24] tensor: the same per-element
        fp32 ops as `_pre` / `_post` (x * scale + bias, sigmoid, x 1 or 2, rounded), on all columns at once."""
        hit, self._coef_hp = getattr(self, "_coef_hp", None), None
        if hit is not None and hit[0] is h and hit[1] == where:
            return hit[2]  # made with h by mhc_coef
        scale, bias, factor = self._coef_rows(where)
        return to_bf16(ttnn.multiply(ttnn.sigmoid(ttnn.add(ttnn.multiply(h, scale), bias)), factor))

    def _pre(self, s: ttnn.Tensor, h: ttnn.Tensor, where: str) -> ttnn.Tensor:
        """Sublayer input sum_n h_pre_n * s_n (h_pre rounded to bf16 as the reference), bf16."""
        if s.dtype == ttnn.bfloat8_b:  # a72 LP bf8 streams: presk or the mode 4 mix (no bitwise checks: lossy)
            try:
                hp = self._hp(h, where)
                out = self._pre_sk(s, h, hp, where) if a36k.A36["presk"] else None
                if out is None:
                    out = mhc_mix(s, hp, MHC_STREAMS, mode=4, n_out=1)
                self._hp_cache = (where, h, hp)
                return out
            except Exception as e:  # noqa: BLE001 - bf16 streams from then on
                LP8["s8"] = False
                logger.warning(f"a72 LP bf8 pre mix failed, bf16 streams from then on: {type(e).__name__}: {e}")
                s = ttnn.typecast(s, ttnn.bfloat16)
        if self.fused_mix and MHC_COEF["on"]:
            try:
                hp = self._hp(h, where)
                out = self._pre_ss(s, hp) if a36k.A36["pmss"] else None
                if out is None and a36k.A36["presk"]:
                    out = self._pre_sk(s, h, hp, where)
                if (out is None and a36k.A36["prev3"] and MHC_STREAMS == 4 and mix_mod.MIX["mode"] == 0
                        and not mix_mod.MIX["fma"]):  # fmt: skip
                    out = a36k.checked("prev3", tuple(s.padded_shape),
                                       lambda: mhc_mix(s, hp, MHC_STREAMS, mode=4, n_out=1),
                                       lambda: mhc_mix(s, hp, MHC_STREAMS, mode=0, n_out=1))  # fmt: skip
                if out is None:
                    out = mhc_mix(s, hp, MHC_STREAMS, n_out=1)
                self._hp_cache = (where, h, hp)
                return out
            except Exception as e:  # noqa: BLE001 - falls back to the per-coefficient ops
                MHC_COEF["on"] = False
                logger.warning(f"mHC coefficients in one pass failed, using the separate ops: {type(e).__name__}: {e}")
        scale, bias = self.affine[where]["pre"]
        h_pre = ttnn.slice(h, [0, 0, 0, 0], [1, 1, h.shape[2], MHC_STREAMS])
        h_pre = to_bf16(ttnn.sigmoid(ttnn.add(ttnn.multiply(h_pre, scale), bias)))
        if self.fused_mix:
            return mhc_mix(s, h_pre, MHC_STREAMS)
        h_pre = to_f32(h_pre)
        out = None
        for i, col in enumerate(self._cols(h_pre, 0, MHC_STREAMS)):
            term = ttnn.multiply(self._stream(s, i), col)
            out = term if out is None else ttnn.add(out, term)
        return to_bf16(out)

    def _pre_sk(self, s: ttnn.Tensor, h: ttnn.Tensor, hp: ttnn.Tensor, where: str) -> ttnn.Tensor | None:
        """a42 "presk": the pre mix and this sublayer's Sinkhorn (h_res from the coefficient pass' logits, as a36 hsk)
        in one op on disjoint cores (mhc_mix.mhc_mix_sk); h_res kept for _post (checked there against the ttnn path
        on the first call per shape). The row max of the logits stays a separate op before it. None: not used."""
        from .mhc_mix import mhc_mix_sk

        hr_hit = getattr(self, "_coef_hr", None)
        n = MHC_STREAMS
        if (hr_hit is None or hr_hit[0] is not h or hr_hit[1] != where or n != 4 or not a36k.A36["hsk"]
                or not a36k.A36["coefres"] or (LAYERFUSE["on"] and LAYERFUSE["hres"])
                or mix_mod.MIX["mode"] != 0 or mix_mod.MIX["fma"]):  # fmt: skip
            return None
        sk = self.affine[where]["res"]
        try:
            hr = hr_hit[2]
            mx = ttnn.max(hr, dim=-1, keepdim=True)
            out, h_res = mhc_mix_sk(s, hp, n, hr, mx, sk.col_sum, sk.row_sum, sk.num_iters, sk.eps, n * n,
                                    PRESK_CORES, half=bool(a36k.A36["skq"]),
                                    mode=4 if a36k.A36["prev3"] or s.dtype == ttnn.bfloat8_b else 0)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - the separate ops from then on
            if s.dtype == ttnn.bfloat8_b:  # (a72 LP bf8 streams: the caller turns them off)
                raise
            a36k.A36["presk"] = False
            logger.warning(f"a42 presk failed, using mhc_mix + the Sinkhorn op: {type(e).__name__}: {e}")
            return None
        ck = ("presk_mix", tuple(s.padded_shape))
        if s.dtype != ttnn.bfloat8_b and ck not in a36k.CHECKED:  # the mix output bitwise as mhc_mix (h_res: _post)
            ref = mhc_mix(s, hp, n, n_out=1)
            same = a36k.bitwise(out, ref)
            a36k.CHECKED[ck] = same
            logger.info(f"a42 presk pre mix self-check {ck[1]}: bitwise {same}")
            if not same:
                a36k.A36["presk"] = False
                return ref
        self._presk = (h, where, h_res)
        return out

    def _pre_ss(self, s: ttnn.Tensor, hp: ttnn.Tensor) -> ttnn.Tensor | None:
        """a36 "pmss": the pre mix that also leaves its output's partial row sums of squares for the sublayer's
        pre-norm (layers_magi2.PRE_SS, read by MultiModalityRMSNorm.exact). The mix output checked bitwise against
        mhc_mix once per shape. None: not used."""
        from . import layers_magi2 as lm
        from .mhc_mix import mhc_mix_ss

        ct = HIDDEN // 32
        q = next((k for k in (4, 3, 2, 1) if ct % k == 0), 1)
        try:
            out, parts = mhc_mix_ss(s, hp, MHC_STREAMS, q)
        except Exception as e:  # noqa: BLE001 - the plain mix from then on
            a36k.A36["pmss"] = False
            logger.warning(f"a36 pmss failed, using mhc_mix: {type(e).__name__}: {e}")
            return None
        ck = ("pmss", ("x", tuple(s.padded_shape)))
        if ck not in a36k.CHECKED:
            ref = mhc_mix(s, hp, MHC_STREAMS, n_out=1)
            same = a36k.bitwise(out, ref)
            a36k.CHECKED[ck] = same
            logger.info(f"a36 pmss pre mix self-check {ck[1]}: bitwise {same}")
            if not same:
                a36k.A36["pmss"] = False
                return ref
        lm.PRE_SS.clear()
        lm.PRE_SS[id(out)] = (out, parts, q)
        return out

    def _stats_target(self, where: str):
        """(layer, phi) of the _h that reads this sublayer's post-mix output: this layer's MLP one after attention,
        the next layer's attention one after the MLP; None without a next layer or with the fold off."""
        if not LAYERFUSE["on"]:
            return None
        layer = self if where == "attn" else (self.next_layer[0] if self.next_layer else None)
        if layer is None or not layer.fold_norm or not layer.affine:
            return None
        return layer, layer.mhc_phi_fused_mlp if where == "attn" else layer.mhc_phi_fused_attn

    def _post(self, s: ttnn.Tensor, h: ttnn.Tensor, out: ttnn.Tensor, where: str, local: bool = False) -> ttnn.Tensor:
        """s'_i = sum_j h_res_ij s_j + h_post_i * out, h_post / h_res rounded to bf16; returns bf16 [1, 1, R, 12288].
        `local`: s / out are this TP device's columns (column-split residual; [1, 1, R, 4 * 768] / [1, 1, R, 768]);
        the next _h's statistics are the local partials summed over TP."""
        n, r = MHC_STREAMS, h.shape[2]
        assert not local or self.fused_mix, "the column-split residual needs the fused mixes"
        hit, self._hp_cache = getattr(self, "_hp_cache", None), None
        if self.fused_mix and hit is not None and hit[0] == where and hit[1] is h:
            hp = hit[2]
            h_res = self._h_res_fused(h, where) if LAYERFUSE["on"] and LAYERFUSE["hres"] else None
            ref = lambda: to_bf16(self.affine[where]["res"](  # noqa: E731
                ttnn.slice(h, [0, 0, 0, 2 * n], [1, 1, r, 2 * n + n * n]), fused=True))  # fmt: skip
            hr_hit, self._coef_hr = getattr(self, "_coef_hr", None), None
            pk_hit, self._presk = getattr(self, "_presk", None), None
            if h_res is None and pk_hit is not None and pk_hit[0] is h and pk_hit[1] == where:  # a42 presk
                h_res = a36k.checked("presk", tuple(h.padded_shape), lambda: pk_hit[2], ref)
            if h_res is None and a36k.A36["coefres"] and hr_hit is not None and hr_hit[0] is h and hr_hit[1] == where:
                sk = self.affine[where]["res"]
                if a36k.A36["hsk"]:  # checked against the whole ttnn path from h (coefres + hsk)
                    h_res = a36k.checked("hsk", tuple(h.padded_shape), lambda: sk.from_affine_bf16(hr_hit[2]), ref)
                if h_res is None:
                    h_res = a36k.checked("coefres", tuple(h.padded_shape),
                                         lambda: to_bf16(sk.from_affine(hr_hit[2])), ref)  # fmt: skip
            if h_res is None and a36k.A36["hsk"]:  # multi-modality layers (no coefres): the Sinkhorn from the logits
                sk = self.affine[where]["res"]
                h_res = a36k.checked("hsk", ("call",) + tuple(h.padded_shape), lambda: sk.call_bf16(
                    ttnn.slice(h, [0, 0, 0, 2 * n], [1, 1, r, 2 * n + n * n])), ref)  # fmt: skip
            if h_res is None:
                h_res = ref()
            if out.memory_config().is_sharded():
                out = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)
            y = to_bf16(out)
            target = self._stats_target(where)
            # a72 LP bf8 streams: the post mix writes bf8 (a36 pair mode; lossy, no bitwise self-checks); the last
            # post mix of the block (no next statistics) and the other paths take bf16 streams
            s8 = bool(LP8["s8"]) and n == 4 and target is not None and LAYERFUSE["post"] and not local
            if s.dtype == ttnn.bfloat8_b and not s8:
                s = ttnn.typecast(s, ttnn.bfloat16)
            if target is not None and LAYERFUSE["post"]:
                layer, phi = target
                fma = bool(mix_mod.MIX["fma"]) and 3 not in mix_mod._BAD_MODES
                pair = False
                deep = bool(a36k.A36["postdeep"])
                if n == 4 and a36k.A36["postv3"] and _POST_CHECKED.get((tuple(s.padded_shape), fma, "v3"), True):
                    pair = "v3"
                elif n == 4 and a36k.A36["postv2"] and _POST_CHECKED.get((tuple(s.padded_shape), fma, "v2"), True):
                    pair = "v2"
                elif (n == 4 and a36k.A36["postpair"]
                      and _POST_CHECKED.get((tuple(s.padded_shape), fma, "pair"), True)):  # fmt: skip
                    pair = True
                if s8:  # S8=1: the FPU column-broadcast mix (mhc_mix mode 1); S8=2: a36's pair mode
                    pair, deep = (True if LP8["s8"] == 2 else False), False
                try:
                    # the post mix and the next _h's statistics of the new streams in one pass (mhc_post_stats)
                    defer = (bool(a36k.A36["fincoef"]) and layer.mhc_norm.num_modality == 1 and phi.data.shape[-1] <= 32
                             and not local)  # fmt: skip
                    phi_f = layer._phi_local(phi) if local else layer._phi_folded(phi)
                    fin = local and COLSPLIT["fin"]  # summed over TP inside (one small all-gather)
                    s_new, ss, p = mhc_post_stats(s, h_res, y, hp, phi_f, post_off=n, n=n, fma=fma,
                                                  gather=self.layout.tp_gather_cols if fin else None,
                                                  direct=COLSPLIT["direct"], pair=pair, defer=defer,
                                                  deep=deep, v3ss=bool(a36k.A36["postv3ss"]) and not s8,
                                                  rbatch=bool(a36k.A36["postrb"]) and not a36k.A36["postrm"],
                                                  rmajor=bool(a36k.A36["postrm"]) and not s8,
                                                  rot=bool(a36k.A36["postrot"]) and not s8,
                                                  out_dtype=ttnn.bfloat8_b if s8 else ttnn.bfloat16,
                                                  fpu=bool(s8) and LP8["s8"] != 2)  # fmt: skip
                    shape_key = (tuple(s.padded_shape), fma) + ((pair,) if pair in ("v2", "v3") else
                                                                ("pair",) if pair else ())  # fmt: skip
                    if s8:
                        if local and not fin:
                            ss, p = self.layout.tp_sum(ss), self.layout.tp_sum(p)
                        layer._stats = (s_new, phi, ss, p)
                        return s_new
                    if shape_key not in _POST_CHECKED:  # once per shape: the new streams bitwise as mhc_mix's mode 0
                        ref = mhc_mix(s, h_res, n, y=y, post=hp, mode=0, n_out=n, post_off=n)
                        dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
                        same = bool((dev(s_new).view(torch.int16) == dev(ref).view(torch.int16)).all())
                        _POST_CHECKED[shape_key] = same
                        logger.info(f"mhc_post_stats self-check {shape_key}: bitwise equal to mhc_mix: {same}")
                        if not same:
                            if pair:
                                a36k.A36[{"v2": "postv2", "v3": "postv3"}.get(pair, "postpair")] = False  # that one
                            elif fma:
                                mix_mod.MIX["fma"] = False  # the fused multiply-adds only; post_stats stays on
                            else:
                                LAYERFUSE["post"] = False
                            return ref
                    v3ss_key = shape_key + ("v3ss", defer, bool(fin))
                    if a36k.A36["postv3ss"] and v3ss_key not in _POST_CHECKED:
                        # a42: the SFPI sum of squares' statistics bitwise as the tile-call ones (once per shape)
                        _, ss2, p2 = mhc_post_stats(s, h_res, y, hp, phi_f, post_off=n, n=n, fma=fma,
                                                    gather=self.layout.tp_gather_cols if fin else None,
                                                    direct=COLSPLIT["direct"], pair=pair, defer=defer, deep=deep,
                                                    v3ss=False)  # fmt: skip
                        if defer:
                            same = a36k.bitwise(ss.part, ss2.part)
                        else:
                            same = a36k.bitwise(ss, ss2) and a36k.bitwise(p, p2)
                        _POST_CHECKED[v3ss_key] = same
                        logger.info(f"a42 postv3ss self-check {v3ss_key}: statistics bitwise {same}")
                        if not same:
                            a36k.A36["postv3ss"] = False
                            ss, p = ss2, p2
                    if local and not fin:
                        ss, p = self.layout.tp_sum(ss), self.layout.tp_sum(p)
                    layer._stats = (s_new, phi, ss, p)
                    return s_new
                except Exception as e:  # noqa: BLE001 - any rejection falls back to the mix (+ mhc_stats in _h)
                    if s8:  # a72: bf16 streams from then on (the other variants untouched)
                        LP8["s8"] = False
                        logger.warning(f"a72 LP bf8 post mix failed, bf16 streams from then on: {type(e).__name__}: {e}")
                        if s.dtype == ttnn.bfloat8_b:
                            s = ttnn.typecast(s, ttnn.bfloat16)
                        return mhc_mix(s, h_res, n, y=y, post=hp, n_out=n, post_off=n)
                    if a36k.A36["postrm"]:  # a42: the row-major deal off first
                        a36k.A36["postrm"] = False
                    elif a36k.A36["postrb"]:  # a42: the batched data movement off first
                        a36k.A36["postrb"] = False
                    elif deep:  # a42: the deep CBs off first
                        a36k.A36["postdeep"] = False
                    elif pair:  # a36: that variant off from then on
                        a36k.A36[{"v2": "postv2", "v3": "postv3"}.get(pair, "postpair")] = False
                    elif fma:  # e.g. the MHC_FMA build: post_stats without it from the next call on
                        mix_mod.MIX["fma"] = False
                        mix_mod._BAD_MODES.add(3)
                    else:
                        LAYERFUSE["post"] = False
                    logger.warning(f"mhc_post_stats (fma {fma}) failed, using mhc_mix: {type(e).__name__}: {e}")
            return mhc_mix(s, h_res, n, y=y, post=hp, n_out=n, post_off=n)
        scale, bias = self.affine[where]["post"]
        h_post = ttnn.slice(h, [0, 0, 0, n], [1, 1, r, 2 * n])
        h_post = to_bf16(ttnn.multiply(ttnn.sigmoid(ttnn.add(ttnn.multiply(h_post, scale), bias)), 2.0))
        h_res = to_bf16(self.affine[where]["res"](ttnn.slice(h, [0, 0, 0, 2 * n], [1, 1, r, 2 * n + n * n]),
                                                  fused=self.fused_mix))  # fmt: skip
        if self.fused_mix:
            if out.memory_config().is_sharded():
                out = ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)
            return mhc_mix(s, h_res, n, y=to_bf16(out), post=h_post)
        h_post, h_res = to_f32(h_post), to_f32(h_res)
        res_cols = self._cols(h_res, 0, n * n)
        post_cols = self._cols(h_post, 0, n)
        streams = [self._stream(s, j) for j in range(n)]
        out32 = to_f32(out)
        new = []
        for i in range(n):
            acc = ttnn.multiply(out32, post_cols[i])
            for j in range(n):
                acc = ttnn.add(acc, ttnn.multiply(streams[j], res_cols[i * n + j]))
            new.append(to_bf16(acc))
        return ttnn.concat(new, dim=-1)

    def _sublayer_colsplit(self, sub, x: ttnn.Tensor, rope, masks, logical_n) -> ttnn.Tensor:
        """A sublayer on the column-split residual: x [1, 1, R, 768] (this TP device's columns of the pre-mix output)
        -> the sublayer output's local columns [1, 1, R, 768] bf16. The pre-norm on the local columns (row sum of
        squares summed over TP), the normalised input all-gathered over TP (bf16, exact) for the column-parallel
        linears, the row-parallel output left reduce-scattered (layout.rs_only)."""
        lay = self.layout
        from .layers_magi2 import CCL_HYPER

        normed = COLSPLIT["norm_local"]
        if normed:
            nrm = sub.pre_norm
            xn = nrm.colsplit(x, masks if nrm.num_modality > 1 else None, lay, dtype=ttnn.bfloat16)
            ttnn.deallocate(x)
        else:  # the mix output gathered, the sublayer's own pre-norm on it (the replicated path's input, bitwise)
            xn = x
        x_full = lay.ccl_manager.all_gather(xn, dim=3, mesh_axis=lay.tp_axis, use_hyperparams=CCL_HYPER["on"])
        ttnn.deallocate(xn)
        lay.rs_only = True
        try:
            if sub is self.attention:
                out = sub(x_full, rope, masks, logical_n, normed=normed)
            else:
                out = sub(x_full, masks, normed=normed)
        finally:
            lay.rs_only = False
        assert out.shape[-1] * lay.tp == HIDDEN, f"sublayer output not reduce-scattered: {out.shape}"
        return out

    def _forward_colsplit(self, s: ttnn.Tensor, rope, masks, logical_n) -> ttnn.Tensor:
        """`forward` on the column-split residual: s [1, 1, R, 4 * 768] bf16 (this TP device's columns of each
        stream, see MeshLayout.cols_local) -> same. h / h_pre / h_post / h_res as before (from the TP-summed row
        statistics, the same on every TP device); the stream mixes on the local columns (the same per-element math)."""
        for where, phi, sub in (("attn", self.mhc_phi_fused_attn, self.attention),
                                ("mlp", self.mhc_phi_fused_mlp, self.mlp)):  # fmt: skip
            h = self._h(s, phi, masks, local=True)
            self._mark("mhc_h")
            x = self._pre(s, h, where)
            self._mark("mhc_pre")
            out = self._sublayer_colsplit(sub, x, rope, masks, logical_n)
            self._mark("attention" if where == "attn" else "mlp")
            s = self._post(s, h, out, where, local=True)
            self._mark("mhc_post")
        return s

    def _pre_norm_a69(self, s: ttnn.Tensor, h: ttnn.Tensor, where: str, nrm, lmasks) -> ttnn.Tensor | None:
        """a69 "pmn": `_pre` + the sublayer's `pre_norm.fused` (bf16) as one op (a69_kernels.pre_mix_norm) where the
        norm is the exact one (row_sumsq + norm_apply); checked bitwise against those ops once per shape. The Sinkhorn
        then runs as its own op in `_post` (no presk). None: not used."""
        from .layers_magi2 import FUSED_NORM, LP_NORM

        mm = nrm.num_modality
        if not (self.fused_mix and MHC_COEF["on"] and MHC_STREAMS == 4 and s.dtype == ttnn.bfloat16
                and not s.memory_config().is_sharded() and (mm == 1 or lmasks is not None)
                and not (FUSED_NORM or (nrm.lp_fused and s.padded_shape[-2] < LP_NORM["fused_max_rows"]))):  # fmt: skip
            return None
        masks = list(lmasks)[:mm] if mm > 1 else None
        try:
            hp = self._hp(h, where)
            wb = nrm._weight_bcast()
        except Exception as e:  # noqa: BLE001
            a69k.A69["pmn"] = False
            logger.warning(f"a69 pmn setup failed: {type(e).__name__}: {e}")
            return None

        def ref():
            self._hp_cache, self._coef_hp = None, (h, where, hp)
            x = self._pre(s, h, where)
            return nrm.fused(x, lmasks if mm > 1 else None, dtype=ttnn.bfloat16)

        sk, sk_res = None, []
        hr_hit = getattr(self, "_coef_hr", None)
        if (a69k.A69["sk"] > 0 and hr_hit is not None and hr_hit[0] is h and hr_hit[1] == where and a36k.A36["hsk"]
                and a36k.A36["coefres"] and not (LAYERFUSE["on"] and LAYERFUSE["hres"])):  # fmt: skip
            res_ = self.affine[where]["res"]
            sk = dict(h=hr_hit[2], mx=ttnn.max(hr_hit[2], dim=-1, keepdim=True), col_sum=res_.col_sum,
                      row_sum=res_.row_sum, iters=res_.num_iters, eps=res_.eps, nn=MHC_STREAMS * MHC_STREAMS,
                      cores=a69k.A69["sk"], half=bool(a36k.A36["skq"]))  # fmt: skip

        def fast():
            got = a69k.pre_mix_norm(s, hp, wb, masks, 1.0 / (s.shape[-1] // MHC_STREAMS), nrm.eps, sk=sk)
            if sk is None:
                return got
            sk_res.append(got[1])
            return got[0]

        got = a36k.checked("a69pmn", (tuple(s.padded_shape), mm, sk is not None), fast, ref)  # fmt: skip
        if got is None:
            a69k.A69["pmn"] = False
            return None
        if not a36k.A36.get("a69pmn", True):  # mismatch: ref's output (made by _pre, which set the caches)
            a69k.A69["pmn"] = False
            return got
        # the Sinkhorn from this op (checked in _post as presk's), else by its own op in _post
        self._presk = (h, where, sk_res[-1]) if sk_res else None
        self._hp_cache = (where, h, hp)
        return got

    def _forward_rowsplit(self, s: ttnn.Tensor, rope, masks, lmasks, logical_n) -> ttnn.Tensor:
        """`forward` on the row-split residual (a50, ROWSPLIT): s [1, 1, R / tp, 12288] bf16 = this TP device's rows
        of all 4 streams; lmasks = the modality masks of those rows. The mHC chain and the pre-norm as the replicated
        path on the local rows; the normalised input all-gathered along the rows; the output reduce-scattered along
        the rows (layout.rs_rows)."""
        lay = self.layout
        for where, phi, sub in (("attn", self.mhc_phi_fused_attn, self.attention),
                                ("mlp", self.mhc_phi_fused_mlp, self.mlp)):  # fmt: skip
            h = self._h(s, phi, lmasks)
            self._mark("mhc_h")
            nrm = sub.pre_norm
            xn = self._pre_norm_a69(s, h, where, nrm, lmasks) if a69k.A69["pmn"] else None
            if xn is None:
                x = self._pre(s, h, where)
                self._mark("mhc_pre")
                xn = nrm.fused(x, lmasks if nrm.num_modality > 1 else None, dtype=ttnn.bfloat16)
            # a61 TP_AGMM (attention, one modality): the rows all-gather fused into the qkv matmul, linear_g on the
            # local rows + all-to-all (their outputs kept in the linears; x_full a stand-in only they read). The
            # MoE side keeps rows_full (job 255299: the fused op is fabric-bound at N 768, no gain).
            x_full = None
            if sub is self.attention and not (GQKV["on"] or FUSED_QK or sub.lp_fused):
                x_full = lay.rows_full_mm(xn, sub.linear_qkv, (sub.linear_g,))
            if x_full is None:
                x_full = lay.rows_full(xn)
            ttnn.deallocate(xn)
            lay.rs_only, lay.rs_rows = True, True
            try:
                if sub is self.attention:
                    out = sub(x_full, rope, masks, logical_n, normed=True)
                else:
                    out = sub(x_full, masks, normed=True)
            finally:
                lay.rs_only, lay.rs_rows = False, False
            assert out.shape[-1] == HIDDEN and out.shape[-2] == s.shape[-2], f"output not row-scattered: {out.shape}"
            self._mark("attention" if where == "attn" else "mlp")
            s = self._post(s, h, out, where)
            self._mark("mhc_post")
        return s

    def forward(self, s: ttnn.Tensor, rope: PartialRope, masks: list[ttnn.Tensor], logical_n: int, *,
                local: bool = False, lmasks=None) -> ttnn.Tensor:  # fmt: skip
        """s [1, 1, R, 12288] bf16 -> same. `local`: s is column-split over TP ([1, 1, R, 4 * 768], see
        `_forward_colsplit`). `lmasks` (a50): s is row-split over TP ([1, 1, R / tp, 12288], `_forward_rowsplit`)."""
        assert self.affine, "load_torch_state_dict first"
        if lmasks is not None:
            if self.sections is not None:
                self.sections.start()
            return self._forward_rowsplit(s, rope, masks, lmasks, logical_n)
        if local:
            if self.sections is not None:
                self.sections.start()
            return self._forward_colsplit(s, rope, masks, logical_n)
        if self.sections is not None:
            self.sections.start()
        h = self._h(s, self.mhc_phi_fused_attn, masks)
        self._mark("mhc_h")
        x = self._pre(s, h, "attn")
        self._mark("mhc_pre")
        attn_out = self.attention(x, rope, masks, logical_n)
        self._mark("attention")
        s = self._post(s, h, attn_out, "attn")
        self._mark("mhc_post")
        h = self._h(s, self.mhc_phi_fused_mlp, masks)
        self._mark("mhc_h")
        x = self._pre(s, h, "mlp")
        self._mark("mhc_pre")
        mlp_out = self.mlp(x, masks)
        self._mark("mlp")
        s = self._post(s, h, mlp_out, "mlp")
        self._mark("mhc_post")
        return s


class PreAdapter(Module):
    """`PreAdapter`: per-modality fp32 linears with bias (video 48, audio 64, text 5120 -> 12288). The RoPE table
    (the reference's `rope` output) is host work: `layers_magi2.fourier_rope_table`."""

    def __init__(self, layout: MeshLayout, *, width: int = HIDDEN * MHC_STREAMS, channels=(48, 64, 5120)):
        super().__init__()
        # Input widths padded to whole tiles (zero weight columns), so the input slices stay tile-aligned.
        self.channels = tuple(32 * math.ceil(c / 32) for c in channels)
        kw = dict(layout=layout, dtype=ttnn.float32, bias=True)
        self.video_embedder = MagiLinear(self.channels[0], width, **kw)
        self.audio_embedder = MagiLinear(self.channels[1], width, **kw)
        self.text_embedder = MagiLinear(self.channels[2], width, **kw)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        state.pop("rope.bands", None)
        for name, c in zip(("video_embedder", "audio_embedder", "text_embedder"), self.channels):
            w = state.get(f"{name}.weight")
            if w is not None and w.shape[1] < c:
                state[f"{name}.weight"] = torch.cat([w, w.new_zeros(w.shape[0], c - w.shape[1])], dim=1)

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
        """x [1, 1, R, 5120] fp32 (each row's channels at the front, zeros after) -> [1, 1, R, 12288] fp32."""
        r = x.shape[2]
        parts = [
            emb(ttnn.slice(x, [0, 0, 0, 0], [1, 1, r, c]) if c < x.shape[-1] else x, dtype=ttnn.float32)
            for emb, c in zip((self.video_embedder, self.audio_embedder, self.text_embedder), self.channels)
        ]
        return select_rows(parts, masks)


class PostAdapter(Module):
    """`PostAdapter`: per-modality fp32 RMSNorm over 12288 and linear to 48 (video) / 64 (audio); text rows 0."""

    def __init__(self, layout: MeshLayout, *, width: int = HIDDEN * MHC_STREAMS, channels=(48, 64)):
        super().__init__()
        dev = layout.mesh_device
        self.final_norm_video = MultiModalityRMSNorm(width, mesh_device=dev)
        self.final_norm_audio = MultiModalityRMSNorm(width, mesh_device=dev)
        self.out_dim = max(channels)
        self.channels = channels
        # Both projections write out_dim columns (the video one zero-padded), as the reference's x_out.
        self.final_linear_video = MagiLinear(width, self.out_dim, layout=layout, dtype=ttnn.float32)
        self.final_linear_audio = MagiLinear(width, self.out_dim, layout=layout, dtype=ttnn.float32)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        for name in ("final_linear_video.weight", "final_linear_audio.weight"):
            if name in state:
                w = state[name]
                state[name] = torch.cat([w, w.new_zeros(self.out_dim - w.shape[0], w.shape[1])])

    def forward(self, x: ttnn.Tensor, masks: list[ttnn.Tensor]) -> ttnn.Tensor:
        """x [1, 1, R, 12288] -> [1, 1, R, 64] fp32 (video rows: 48 channels then zeros)."""
        if POST_EXACT["on"]:
            # the norms as MultiModalityRMSNorm.exact: row sums of squares by the exact fp32 kernel, the apply as one
            # generic_op (instead of typecast, multiply, ttnn.sum, multiply, multiply on fp32 [R, 12288])
            v = self.final_linear_video(self.final_norm_video.exact(x, dtype=ttnn.float32), dtype=ttnn.float32)
            a = self.final_linear_audio(self.final_norm_audio.exact(x, dtype=ttnn.float32), dtype=ttnn.float32)
            return select_rows([v, a], masks[:2])
        v = self.final_linear_video(self.final_norm_video(x), dtype=ttnn.float32)
        a = self.final_linear_audio(self.final_norm_audio(x), dtype=ttnn.float32)
        return select_rows([v, a], masks[:2])


class PreviewBlock(Module):
    """A stack of preview layers (`TransformerBlock`), e.g. a few layers for tests or all 40."""

    def __init__(self, layout: MeshLayout, layer_ids: list[int], **moe_kwargs):
        super().__init__()
        self.layers = ModuleList(PreviewLayer(layout, i, **moe_kwargs) for i in layer_ids)
        layers = list(self.layers)
        for a, b in zip(layers, layers[1:]):
            a.next_layer = (b,)  # (a tuple: not a child module) its MLP post mix also gives b's first mHC statistics

    def _local_masks(self, masks, lay):
        """a50: the modality masks of this TP device's rows (mesh_partition along the rows), once per masks object."""
        hit = getattr(self, "_lmasks", None)
        if hit is not None and hit[0] is masks:
            return hit[1]
        lm_ = ModalityMasks(lay.rows_local(m) for m in masks)
        self._lmasks = (masks, lm_)
        return lm_

    def forward(self, s, rope, masks, logical_n):
        layers = list(self.layers)
        lay0 = layers[0].layout if layers else None
        if (ROWSPLIT["on"] and layers and lay0.tp > 1 and s.padded_shape[-2] % (32 * lay0.tp) == 0
                and s.padded_shape[-2] >= ROWSPLIT["min_rows"]
                and all(layer.colsplit_ok(s.padded_shape[-2]) for layer in layers)):  # fmt: skip
            try:
                lmasks = self._local_masks(masks, lay0)
                x = lay0.rows_local(s)
                for layer in layers:
                    x = layer(x, rope, masks, logical_n, lmasks=lmasks)
                return lay0.rows_full(to_bf16(x))  # (a72 LP bf8 streams: the last post mix already writes bf16)
            except Exception as e:  # noqa: BLE001 - any rejection: the other layouts from then on (rerun)
                ROWSPLIT["on"] = False
                lay0.rs_only = lay0.rs_rows = False
                for layer in layers:
                    layer._stats = None
                logger.warning(f"row-split residual failed, using the other layouts: {type(e).__name__}: {e}")
        big = 0 < COLSPLIT.get("min_rows", 0) <= s.padded_shape[-2]
        if (COLSPLIT["on"] or big) and layers and all(layer.colsplit_ok(s.padded_shape[-2]) for layer in layers):
            lay = layers[0].layout
            try:
                x = lay.cols_local(s, MHC_STREAMS)
                for layer in layers:
                    x = layer(x, rope, masks, logical_n, local=True)
                return lay.cols_full(x, MHC_STREAMS)
            except Exception as e:  # noqa: BLE001 - any rejection: the replicated residual from then on (rerun)
                COLSPLIT["on"] = False
                COLSPLIT["min_rows"] = 0
                lay.rs_only = False
                for layer in layers:
                    layer._stats = None
                logger.warning(f"column-split residual failed, using the replicated streams: {type(e).__name__}: {e}")
        for layer in layers:
            s = layer(s, rope, masks, logical_n)
        return s


# ---------------------------------------------------------------- whole model


TIME_CHANNELS = 64  # data proxy `time_channel_dim`: per-token sinusoidal time written over the first 64 channels


def get_coords(shape, ref_shape, offset_thw=(0, 0, 0)) -> torch.Tensor:
    """`magi2_preview.get_coords`: rows (t, h, w, T, H, W, ref_T, ref_H, ref_W) over a (T, H, W) grid, fp32."""
    rng = [torch.arange(n, dtype=torch.float32) + o for n, o in zip(shape, offset_thw)]
    grid = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], dtype=torch.float32).expand(grid.shape[0], -1)
    return torch.cat([grid, meta], dim=-1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """`magi2_preview.sinusoidal_embedding_1d` (positions are t / 1000; scaled back by 1000 inside)."""
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class PreviewSequence:
    """Host-side geometry of one preview sequence, as the data proxy packs it (`preview_data_proxy.SingleData`):
    video tokens (T, H, W) in raster order, then audio, then text, padded at the end for the sequence-parallel split.
    Holds the device RoPE tables and modality masks, which only depend on the shape."""

    def __init__(self, layout: MeshLayout, video_thw: tuple[int, int, int], n_audio: int, n_text: int,
                 rope_bands: torch.Tensor | None = None):  # fmt: skip
        t, h, w = video_thw
        self.layout, self.video_thw = layout, video_thw
        self.n_video, self.n_audio, self.n_text = t * h * w, n_audio, n_text
        self.n = self.n_video + n_audio + n_text
        self.padded = padded_len(self.n, layout.sp)
        audio_ref_t = (n_audio - 1) // 8 + 1  # the proxy's "magic_audio_ref_t"
        coords = torch.cat([
            get_coords(video_thw, video_thw),  # spatial_rope_interpolation "extra": reference grid = own grid
            get_coords((n_audio, 1, 1), (audio_ref_t, 1, 1)),
            get_coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
        ])  # fmt: skip
        self.coords = coords
        self.rope = PartialRope(self.pad(fourier_rope_table(coords, HEAD_DIM, rope_bands)), HEAD_DIM, layout)
        modality = torch.tensor([0] * self.n_video + [1] * n_audio + [2] * n_text + [-1] * (self.padded - self.n))
        self.masks = modality_masks(modality, layout)
        self.noisy_mask = ttnn.add(self.masks[0], self.masks[1])  # video and audio rows carry the diffusion time

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 0, 0, self.padded - x.shape[0]))

    def rows(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        """Host [rows <= padded, C] in sequence order -> device rows [1, 1, padded, C] sharded over SP."""
        return self.layout.rows(self.pad(x.float()).view(1, 1, self.padded, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        return self.layout.rows_to_torch(x).float().view(self.padded, -1)[: self.n]


class PreviewSequencePair:
    """Two sequences (CFG cond and uncond) in one set of rows: each device holds its rows of the first sequence then
    its rows of the second. Every op but attention is per row; attention runs per sequence (`segments`)."""

    def __init__(self, first: PreviewSequence, second: PreviewSequence):
        self.seqs, self.layout = (first, second), first.layout
        sp = first.layout.sp
        self.local = (first.padded // sp, second.padded // sp)
        r0, r1 = self.local
        self.segments = [(0, r0, first.n), (r0, r0 + r1, second.n)]
        cat = lambda a, b: ttnn.concat([a, b], dim=2)  # noqa: E731  (per device: its rows of each)
        self.masks = ModalityMasks(cat(a, b) for a, b in zip(first.masks, second.masks))
        t0, t1 = getattr(first.masks, "tail", None), getattr(second.masks, "tail", None)
        if t0 and t1:  # a46 (MODSPLIT): each sequence's tail row-tiles, the second's after the first's rows
            self.masks.tail = [t0[0], (r0 // 32 + t1[0][0], r0 // 32 + t1[0][1])]
        t0, t1 = getattr(first.masks, "tail_real", None), getattr(second.masks, "tail_real", None)
        if t0 and t1:  # a52 (A52 tailreal): the audio / text row-tiles only
            self.masks.tail_real = [t0[0], (r0 // 32 + t1[0][0], r0 // 32 + t1[0][1])]
        if getattr(first.masks, "onehot", None) is not None and getattr(second.masks, "onehot", None) is not None:
            self.masks.onehot = cat(first.masks.onehot, second.masks.onehot)
        if getattr(first.masks, "bf16", None) is not None and getattr(second.masks, "bf16", None) is not None:
            self.masks.bf16 = [cat(a, b) for a, b in zip(first.masks.bf16, second.masks.bf16)]
        self.noisy_mask = cat(first.noisy_mask, second.noisy_mask)
        self.rope = PartialRope.concat_rows(first.rope, second.rope)
        self.n = first.n + second.n

    def rows(self, xs: list[torch.Tensor]) -> ttnn.Tensor:
        return ttnn.concat([s.rows(x) for s, x in zip(self.seqs, xs)], dim=2)

    def to_host(self, x: ttnn.Tensor) -> list[torch.Tensor]:
        sp, (r0, r1) = self.layout.sp, self.local
        t = self.layout.rows_to_torch(x).float().view(sp, r0 + r1, -1)
        return [t[:, :r0].reshape(sp * r0, -1)[: self.seqs[0].n], t[:, r0:].reshape(sp * r1, -1)[: self.seqs[1].n]]


class Magi2PreviewTransformer(Module):
    """`magi2_preview.Transformer`: PreAdapter (+ per-token time channels), 40 mHC layers, PostAdapter. One call
    runs one sequence (CFG cond and uncond are separate calls; the reference packs them as two varlen sequences, which
    never attend to each other). State dict keys are the checkpoint's (`pre_adapter.*`, `block.layers.N.*`,
    `post_adapter.*`); the router uses `expert_bias_ema` as the reference's loader does."""

    def __init__(self, layout: MeshLayout, *, num_layers: int = 40, **moe_kwargs):
        super().__init__()
        self.layout = layout
        self.pre_adapter = PreAdapter(layout)
        self.block = PreviewBlock(layout, list(range(num_layers)), **moe_kwargs)
        self.post_adapter = PostAdapter(layout)
        keep = torch.ones(1, 1, 1, HIDDEN * MHC_STREAMS)
        keep[..., :TIME_CHANNELS] = 0
        self.keep_cols = layout.replicated(keep)
        self.rope_bands = None  # the checkpoint's pre_adapter.rope.bands, for PreviewSequence
        # MoE expert capacities from the previous call, checked once per pass (lossless). Off by default: in real
        # denoising some experts' loads jump 45 % between steps and ~90 % of passes overflowed and ran again
        # (pipeline job 247375); it pays only where small host-device transfers are slow (b04u08).
        self.speculate = False
        self.timing: dict[str, float] = {}  # host seconds per forward phase, summed over calls
        self.trace = False  # the 40 layers as a captured trace when the MoE plans allow (_block_traced)
        self._tracer, self._tracer_sig = None, None
        self.trace_captures = self.traced_passes = 0
        self.low_precision = None  # set_low_precision's settings when the lossy configuration is on

    def sequence(self, video_thw: tuple[int, int, int], n_audio: int, n_text: int) -> PreviewSequence:
        return PreviewSequence(self.layout, video_thw, n_audio, n_text, rope_bands=self.rope_bands)

    def cfg_sequences(self, video_thw: tuple[int, int, int], n_audio: int, n_texts) -> list[PreviewSequence]:
        """The CFG pair's sequences. With the row-split residual (a50) and ROW_PAD["mode"] "last" (MAGI2_ROW_PAD_MODE)
        only the pair's total rows per device are padded to whole tiles per TP device, the extra tiles on the last
        sequence (instead of each sequence to whole tiles per TP device, "each")."""
        from . import layers_magi2 as lm

        mode = lm.ROW_PAD.get("mode", "each")
        tp = self.layout.tp
        if not ROWSPLIT["on"] or mode == "each" or tp == 1:
            return [self.sequence(video_thw, n_audio, n) for n in n_texts]
        q = 32 * self.layout.sp
        saved = lm.ROW_PAD["tp"]
        lm.ROW_PAD["tp"] = 1
        try:
            n_tok = [math.prod(video_thw) + n_audio + n for n in n_texts]
            tiles = [-(-n // q) for n in n_tok]
            tiles[-1] += (-sum(tiles)) % tp
            lm.ROW_PAD["force"] = [t * q for t in tiles]
            seqs = [self.sequence(video_thw, n_audio, n) for n in n_texts]
            assert all(s.n == n for s, n in zip(seqs, n_tok)), ([s.n for s in seqs], n_tok)
            return seqs
        finally:
            lm.ROW_PAD["tp"], lm.ROW_PAD["force"] = saved, None

    @staticmethod
    def remap_router_bias(state: dict[str, torch.Tensor]) -> None:
        """`magi2_checkpointing._apply_router_bias_ema`: inference routes with the EMA bias."""
        for key in [k for k in state if k.endswith("moe_mlp.router.expert_bias_ema")]:
            state[key[: -len("_ema")]] = state.pop(key)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        self.remap_router_bias(state)

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Loads a safetensors checkpoint directory one submodule at a time (the whole preview is 228 GB)."""
        weight_map = _safetensors_weight_map(checkpoint_dir)
        used = set()
        self._extras = {}
        for prefix, module in self._groups():
            used.update(self.load_group(weight_map, prefix, module))
        unused = sorted(set(weight_map) - used)
        assert not unused, f"checkpoint keys not loaded: {unused[:10]}"
        self._mark_loaded()

    @staticmethod
    def read_group(weight_map: dict[str, str], prefix: str) -> dict[str, torch.Tensor]:
        """The checkpoint tensors under `prefix` (prefix stripped), as stored."""
        from safetensors import safe_open

        keys = [k for k in weight_map if k.startswith(prefix)]
        state = {}
        for path in sorted({weight_map[k] for k in keys}):
            with safe_open(path, framework="pt") as f:
                state.update({k[len(prefix) :]: f.get_tensor(k) for k in keys if weight_map[k] == path})
        return state

    def load_group(self, weight_map: dict[str, str], prefix: str, module: Module) -> list[str]:
        """Loads one submodule (`pre_adapter.`, `post_adapter.`, `block.layers.N.`) from the checkpoint; returns the
        keys used. load_checkpoint's per-group step (the real-weight tests call it on single layers)."""
        state = self.read_group(weight_map, prefix)
        keys = [prefix + k for k in state]
        self.remap_router_bias(state)
        if "rope.bands" in state:
            self.rope_bands = state["rope.bands"].float().clone()
            default = 1.0 / (10000.0 ** (torch.arange(HEAD_DIM // 8).float() / (HEAD_DIM // 8)))
            diff = (self.rope_bands - default).abs().max().item() if self.rope_bands.shape == default.shape else -1
            logger.info(f"checkpoint rope.bands {tuple(self.rope_bands.shape)}, max |diff| to default {diff:.3g}")
        if not hasattr(self, "_extras"):
            self._extras = {}
        self._extras.update({prefix + k: v.clone() for k, v in state.items() if self._is_extra(k)})
        module.load_torch_state_dict(state)
        return keys

    def _groups(self) -> list[tuple[str, Module]]:
        groups = [("pre_adapter.", self.pre_adapter), ("post_adapter.", self.post_adapter)]
        return groups + [(f"block.layers.{i}.", layer) for i, layer in enumerate(self.block.layers)]

    @staticmethod
    def _is_extra(key: str) -> bool:
        """Checkpoint entries kept as module state other than Parameters (not in a tensorbin cache)."""
        return key in ("attention.sinks", "rope.bands") or key.startswith(("mhc_alpha_", "mhc_bias_"))

    CACHE_MARKER = "magi2_preview_cache_complete"

    def save_cache(self, cache_dir: str) -> None:
        """Device tensors as tensorbin files plus the small non-Parameter state (`extras.pt`), after load_checkpoint."""
        import os

        self.save(cache_dir)
        torch.save(self._extras, os.path.join(cache_dir, "extras.pt"))
        open(os.path.join(cache_dir, self.CACHE_MARKER), "w").close()

    @classmethod
    def cache_exists(cls, cache_dir: str) -> bool:
        import os

        return os.path.exists(os.path.join(cache_dir, cls.CACHE_MARKER))

    def load_cache(self, cache_dir: str) -> None:
        import os

        self.load(cache_dir)
        extras = torch.load(os.path.join(cache_dir, "extras.pt"))
        for prefix, module in self._groups():
            state = {k[len(prefix) :]: v for k, v in extras.items() if k.startswith(prefix)}
            if "rope.bands" in state:
                self.rope_bands = state["rope.bands"].float().clone()
            if state:
                module.load_torch_state_dict(state, strict=False)
        self._mark_loaded()
        self.prepare_sdpa_fixed()

    def prepare_sdpa_fixed(self) -> None:
        """a71: each preview attention's fixed softmax offset from its loaded norm weights (host reads), so no host
        read happens inside a forward. Only with MAGI2_SDPA_FIXMAX=1."""
        if not SDPA_FIXMAX["on"]:
            return
        offsets = [m.fixed_offset_from_device() for m in self._all_modules() if isinstance(m, PreviewAttention)]
        logger.info(f"a71 fixed-offset SDPA: offsets {offsets} (limit {SDPA_FIXMAX['limit']})")

    def prepare_expert_weights(self) -> int:
        """The expert kernel's gate / up and down weights of every MoE layer (CoreMultiHeadMoE._expk_weights), made
        now and followed by one device sync, instead of on each layer's first call: the first denoising step then
        does no weight preparation in front of the kernels (MAGI2_EXPK_PREBUILD=0: on the first call, as before).
        Returns the number of layers prepared. Also for the low-precision configuration on the expert kernel (bf8)."""
        if os.environ.get("MAGI2_EXPK_PREBUILD", "1") == "0":
            return 0
        count = 0
        for module in self._all_modules():
            if isinstance(module, CoreMultiHeadMoE) and module._use_expk():
                if R2["on"] and (module.lp_expk_fidelity is None or R2["lp"]) and module.layout.sp == 8:
                    module._r2_weights()
                else:
                    module._expk_weights()
                count += 1
        if count:
            ttnn.synchronize_device(self.layout.mesh_device)
        return count

    def prepare_text(self, seq: PreviewSequence, text_feat: torch.Tensor) -> ttnn.Tensor:
        """Text rows of the PreAdapter output (fp32 [1, 1, padded, 12288], zero on other rows), once per prompt."""
        x = torch.zeros(seq.n_video + seq.n_audio + seq.n_text, self.pre_adapter.channels[2])
        x[seq.n_video + seq.n_audio :, : text_feat.shape[-1]] = text_feat.float()
        out = self.pre_adapter.text_embedder(seq.rows(x), dtype=ttnn.float32)
        return ttnn.multiply(out, seq.masks[2])

    def forward(self, seq: PreviewSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor,
                audio_tokens: torch.Tensor, t: float) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """video_tokens [T*H*W, 48], audio_tokens [A, 64] (host, fp32), t the scheduler timestep (0..1000) ->
        velocity (video [T*H*W, 48], audio [A, 64]) fp32 on host."""
        out = self._run(seq, seq.rows(self._noisy_rows(seq, video_tokens, audio_tokens)), text_rows, t, seq.n)
        return self._split(seq, out)

    def forward_cfg(self, pair: PreviewSequencePair, text_rows: ttnn.Tensor, video_tokens: torch.Tensor,
                    audio_tokens: torch.Tensor, t: float) -> list[tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
        """Both CFG sequences of `pair` in one pass (same noisy tokens, text_rows = both sequences' prepare_text rows
        concatenated per device: `pair_text_rows`) -> [(video, audio) of the first, (video, audio) of the second]."""
        x = pair.rows([self._noisy_rows(s, video_tokens, audio_tokens) for s in pair.seqs])
        outs = self._run(pair, x, text_rows, t, pair.segments)
        return [self._split(s, o) for s, o in zip(pair.seqs, outs)]

    def forward_cfg_device(self, pair: PreviewSequencePair, text_rows: ttnn.Tensor, x: ttnn.Tensor,
                           t: float) -> ttnn.Tensor:  # fmt: skip
        """a57 (MAGI2_DEVICE_LATENTS): forward_cfg on device input rows x (pair layout, fp32 [1, 1, r0 + r1, 64]: each
        sequence's noisy rows, zeros elsewhere) -> the PostAdapter output rows on device (same layout), no host IO."""
        return self._run(pair, x, text_rows, t, pair.segments, host=False)

    @staticmethod
    def pair_text_rows(rows: list[ttnn.Tensor]) -> ttnn.Tensor:
        return ttnn.concat(rows, dim=2)

    def _noisy_rows(self, seq: PreviewSequence, video_tokens: torch.Tensor, audio_tokens: torch.Tensor) -> torch.Tensor:
        nv, na = seq.n_video, seq.n_audio
        x = torch.zeros(nv + na, self.pre_adapter.channels[0])
        x[:nv, : video_tokens.shape[-1]] = video_tokens
        x[nv:, : audio_tokens.shape[-1]] = audio_tokens
        return x

    @staticmethod
    def _split(seq: PreviewSequence, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nv, na = seq.n_video, seq.n_audio
        return out[:nv, :48], out[nv : nv + na, :64]

    def embed(self, seq, x: ttnn.Tensor, text_rows: ttnn.Tensor, t: float) -> ttnn.Tensor:
        """PreAdapter on the noisy rows x plus the prepared text rows, time channels written over the first 64:
        the first layer's input, bf16 [1, 1, R, 12288]."""
        pa = self.pre_adapter
        v = pa.video_embedder(x, dtype=ttnn.float32)
        a = pa.audio_embedder(x, dtype=ttnn.float32)
        # Transformer.forward: x[:, :64] = time_token_sequence (sinusoidal of t / 1000 on video / audio rows, of 0 on
        # text rows).
        emb = sinusoidal_embedding_1d(TIME_CHANNELS, torch.tensor([t / 1000.0, 0.0]))
        emb = torch.nn.functional.pad(emb, (0, HIDDEN * MHC_STREAMS - TIME_CHANNELS)).view(2, 1, 1, 1, -1)
        if EMB_CACHE:  # s24 a71: host sources and device tensors of the last 8 calls kept alive (same values)
            keep = self.__dict__.setdefault("_emb_keep", [])
            host = emb.clone().contiguous()
            e_t, e_0 = self.layout.replicated(host[0]), self.layout.replicated(host[1])
            keep.append((host, e_t, e_0))
            del keep[:-8]
        else:
            e_t, e_0 = self.layout.replicated(emb[0]), self.layout.replicated(emb[1])
        if a36k.A36["emb"]:  # a36: the elementwise tail below as one op, checked bitwise once per shape
            m = seq.masks
            got = a36k.checked("emb", tuple(v.padded_shape), lambda: a36k.embed_rows(
                v, a, text_rows, m[0], m[1], m[2], seq.noisy_mask, self.keep_cols, e_t, e_0),
                lambda: self._embed_tail(seq, v, a, text_rows, e_t, e_0))  # fmt: skip
            if got is not None:
                return got
        return self._embed_tail(seq, v, a, text_rows, e_t, e_0)

    def _embed_tail(self, seq, v, a, text_rows, e_t, e_0) -> ttnn.Tensor:
        h = ttnn.add(select_rows([v, a], seq.masks[:2]), text_rows)
        time_rows = ttnn.add(ttnn.multiply(seq.noisy_mask, e_t), ttnn.multiply(seq.masks[2], e_0))
        return to_bf16(ttnn.add(ttnn.multiply(h, self.keep_cols), time_rows))

    def _run(self, seq, x: ttnn.Tensor, text_rows: ttnn.Tensor, t: float, logical_n, host: bool = True):
        """PreAdapter + time channels, the 40 layers and the PostAdapter on device rows x; `seq` a PreviewSequence
        or PreviewSequencePair (its masks, RoPE and to_host)."""
        h = self.embed(seq, x, text_rows, t)
        moes = self.moes()
        for m in moes:
            m.speculate = self.speculate
        tm = self.timing
        while True:
            t0 = time.perf_counter()
            s = self._block_traced(h, seq, logical_n, moes) if self.trace else None
            if s is None:
                s = self.block(h, seq.rope, seq.masks, logical_n)
            t1 = time.perf_counter()
            out = self.post_adapter(s, seq.masks)
            if host:
                out = seq.to_host(out)
            t2 = time.perf_counter()
            # Speculative MoE capacities: if an expert overflowed, run again with host-read loads (exact).
            ok = CoreMultiHeadMoE.finish_speculative(moes)
            t3 = time.perf_counter()
            for k, dt in (("block_issue", t1 - t0), ("output_read", t2 - t1), ("finish_moe", t3 - t2)):
                tm[k] = tm.get(k, 0.0) + dt
            if ok:
                break
            logger.info("MoE capacity overflow in a speculative pass: running the pass again")
        return out

    def _block_traced(self, h: ttnn.Tensor, seq, logical_n, moes: list[CoreMultiHeadMoE]) -> ttnn.Tensor | None:
        """The 40 layers as a captured trace (no host dispatch per op), when every MoE layer runs speculatively with
        its plan and weights in place; None otherwise (run untraced). One trace at a time, keyed by the sequence and
        every MoE layer's plan: a new plan releases it and the next call captures again (an untraced preparation
        run, then the capture). Nothing persistent is allocated while a trace is live, except by its own capture."""
        from ....utils.tracing import Tracer

        n = h.shape[2] * self.layout.sp
        if not all(m.traceable(n) for m in moes):
            self.release_trace()
            return None
        # fused-expert layers have no plan (no loads to read back): only the speculative ones key and return loads
        spec_moes = [m for m in moes if not m.fused_experts]
        sig = (id(seq), n, tuple(m.spec[n]["serial"] for m in spec_moes), tuple(COLSPLIT.items()), ROWSPLIT["on"])
        if self._tracer is None or self._tracer_sig != sig:
            self.release_trace()

            def run(x):
                # COLSPLIT["traced"]: the column-split residual in traced passes only (it saves device time, but adds
                # small collectives whose host dispatch an untraced pass pays: a31, job 251805)
                was = COLSPLIT["on"]
                forced = COLSPLIT["traced"] and not was
                if forced:
                    COLSPLIT["on"] = True
                try:
                    s = self.block(x, seq.rope, seq.masks, logical_n)
                finally:
                    if forced:
                        if not COLSPLIT["on"]:  # it failed and fell back (warning): not again
                            COLSPLIT["traced"] = False
                        COLSPLIT["on"] = was
                loads = []
                for m in spec_moes:
                    loads.append(m.pending[-1][1])
                    m.pending = []
                return s, loads

            self._tracer, self._tracer_sig = Tracer(run, device=self.layout.mesh_device), sig
            self.trace_captures += 1
        s, loads = self._tracer(h, tracer_blocking_execution=False)
        CoreMultiHeadMoE.trace_owned = {id(t) for t in loads}
        for m, load in zip(spec_moes, loads):
            m.pending = [(n, load, m.spec[n])]
        self.traced_passes += 1
        return s

    def release_trace(self) -> None:
        if self._tracer is not None:
            self._tracer.release_trace()
        self._tracer, self._tracer_sig = None, None
        CoreMultiHeadMoE.trace_owned = set()

    @staticmethod
    def low_precision_env(spec: str | None = None) -> dict:
        """set_low_precision's arguments from MAGI2_LP_* env vars, or from `spec` ("KEY=v,KEY=v", the same keys
        without the MAGI2_LP_ prefix, e.g. "EXPERT_FIDELITY=LoFi,FUSED=1"; unset keys take the env / defaults).
        Defaults (the low-precision configuration, jobs 250000 / 250020): HiFi2 + bf8 weights; split-bf16 router
        matmuls (ROUTER=1: ~55 ms per CFG pass faster than the router kernel in LP, same PCC); routed experts in the
        fused op's fast mode (EXPERT_FIDELITY=LoFi, -45 ms); fused pre-norms (FUSED_NORM=1, -65 ms). Off: fused q-k
        norm + RoPE (FUSED_QK=0: -30 ms but one-step audio PCC 0.992 / 0.990, below the lossless reorder level),
        bf16 swiglu (no gain), bf8 hidden (no gain, audio PCC down)."""
        spec = os.environ.get("MAGI2_LP_SPEC", "") if spec is None else spec  # (MAGI2_LP_SPEC: the same, one var)
        over = dict(kv.split("=", 1) for kv in spec.replace("+", ",").split(",") if "=" in kv)
        get = lambda k, d: over.get(k, os.environ.get(f"MAGI2_LP_{k}", d))  # noqa: E731
        fid = lambda k, d="": getattr(ttnn.MathFidelity, get(k, d)) if get(k, d) else None  # noqa: E731
        opt = lambda k, d="": get(k, d) == "1" if get(k, d) else None  # noqa: E731
        return dict(fidelity=getattr(ttnn.MathFidelity, get("FIDELITY", "HiFi2")), bf8_weights=get("BF8", "1") == "1",
                    # a64: ROUTER=0 default (the exact a60 matrix-unit route: 1.827 vs 1.882 s at full size, 255347)
                    router_matmul=get("ROUTER", "0") == "1", expert_fidelity=fid("EXPERT_FIDELITY", "LoFi"),
                    fused=get("FUSED", "1") == "1", fused_norm=opt("FUSED_NORM"), fused_qk=opt("FUSED_QK", "0"),
                    bf16_swiglu=get("BF16_SWIGLU", "0") == "1",
                    # a64: SDPA=LoFi default (-73 ms at full size, 255347 / 255456; LP pipelines fox 34.00 / apple
                    # 33.14 vs lossless 33.65 / 33.27, frames clean, 255476); MAGI2_LP_SDPA=HiFi2: as before
                    bf8_hidden=get("BF8_HIDDEN", "0") == "1", sdpa_fidelity=fid("SDPA", "LoFi"),
                    expk_fidelity=fid("EXPK", "LoFi") if get("EXPK", "LoFi") != "0" else None,
                    moe_kcat=get("KCAT", "1") == "1", mm_bf8=get("MM", "1") == "1",
                    lofi_linears=[s for s in get("LOFI", "").split("/") if s], lp_idx=get("IDX", "1") == "1",
                    expk_bf4=get("EXPK_BF4", "0") == "1",
                    expk_act=int(get("EXPK_ACT", "2")) or None,  # (253108: LP 0.357-0.360 -> 0.3534-0.3537 s)
                    sdpa_approx=get("SDPA_APPROX", "0") == "1",  # a64: approximate exp in the ring SDPA
                    bf4_linears=[s for s in get("BF4", "").split("/") if s],  # a64: bfloat4_b weights
                    # a71: preview ring SDPA K / V in bfloat8_b (-72..-85 ms at 160 W, 257455 / 257542). LP default since
                    # s24: test-size LP pipelines pass (257429); 10 s host loop LP+kv8 fox 35.56 / apple 32.31 vs
                    # lossless 34.97 / 32.35, frames clean (257763). (The 10 s failures in 257589 / 257623 were the
                    # device-latents race, which hits lossless too: 257731.)
                    sdpa_kv8=get("SDPA_KV8", "1") == "1",
                    # a72: bf8 MoE transfers (LP8 above)
                    xag8=get("XAG8", "0") == "1", rs8=get("RS8", "0") == "1", tprs8=get("TPRS8", "0") == "1",
                    s8=int(get("S8", "0") or 0),
                    # a71: the MoE split linear (router input) at HiFi4 in LP too (lossless default since 0281ff77)
                    split_hifi4=get("SPLIT_HIFI4", "0") == "1",
                    # a71: ring SDPA k chunk (auto mode) / one-Q-chunk k chunk in LP (0 = the lossless choice). SDPA_K1
                    # default 512 since session 24: LP step -16 ms at 160 W (257927, 257561), 10 s LP pipeline clean
                    sdpa_k=int(get("SDPA_K", "0") or 0), sdpa_k1=int(get("SDPA_K1", "512") or 0))  # fmt: skip

    def set_low_precision(self, *, fidelity=ttnn.MathFidelity.HiFi2, bf8_weights: bool = True,
                          router_matmul: bool = False, expert_fidelity=None, fused: bool = False, fused_norm=None,
                          fused_qk=None, bf16_swiglu: bool = False, bf8_hidden: bool = False,
                          sdpa_fidelity=None, expk_fidelity=None, moe_kcat: bool = False,
                          mm_bf8: bool = False, lofi_linears=(), lp_idx: bool = False,
                          expk_bf4: bool = False, expk_act=None, sdpa_approx: bool = False,
                          bf4_linears=(), sdpa_kv8: bool = False, xag8: bool = False, rs8: bool = False,
                          tprs8: bool = False, s8: int = 0, split_hifi4: bool = False, sdpa_k: int = 0,
                          sdpa_k1: int = 0) -> None:  # fmt: skip
        """The lossy low-precision configuration (separate from the lossless default): the bf16 linears (attention,
        MLP, MoE split / merge / shared experts) and the routed experts at `fidelity` (fp32 accumulation kept), their
        weights in bfloat8_b. Router, mHC, norms, RoPE, adapters (fp32) and attention stay as they are, unless:
        `router_matmul`: router logits by three split-bf16 matmuls (else the exact router kernel);
        `expert_fidelity`: the routed expert matmuls at this fidelity instead of `fidelity`; for the fused routed
        experts LoFi selects the op's fast mode (LoFi, bf16 DEST, bf8 x / hidden), anything else its precise mode
        (HiFi4, fp32 DEST; bf8 weights still apply);
        `fused`: pre-norms and q / k norm + RoPE as the fused ops (as MAGI2_FUSED_NORM / MAGI2_FUSED_QK);
        `fused_norm` / `fused_qk`: either part alone (None = `fused`);
        `bf16_swiglu`: dense MLP / shared expert swiglu math in bf16 (no fp32 typecast);
        `bf8_hidden`: dense MLP / shared expert swiglu outputs (the down projections' inputs) in bfloat8_b;
        `sdpa_fidelity`: attention at this fidelity (default HiFi2);
        `expk_fidelity`: the routed experts on the expert kernel (expert_kernel.py, bf8 weights with `bf8_weights`,
        fp32 dest / partials) at this fidelity instead of the fused op (`expert_fidelity` then applies to the
        tiered path only). MAGI2_LP_EXPK=LoFi (default since 252564: -8 ms, PCC as HiFi4) / HiFi4 / HiFi2 (cond audio
        PCC 0.985 in 252564),
        0 = the fused op; `moe_kcat`: the MoE output linears as one K-concatenated matmul (MOE_KCAT) with bf8 weights
        too (MAGI2_LP_KCAT=1, default);
        `mm_bf8`: the MM matmul blockings for bf8 weights too (MAGI2_LP_MM=1 default since 252564: -4 ms, PCC as off;
        process-wide, off when LP is off);
        `lofi_linears`: linears whose attribute name contains one of these strings at LoFi instead of `fidelity`
        (MAGI2_LP_LOFI="qkv/fc1", "/"-separated; the MoE output K-concat follows merge_linear);
        `lp_idx`: with the expert kernel, the routing index / combine_idx kernels as lossless (MAGI2_LP_IDX=1, default;
        0 = the ttnn index ops: scatter, cumsum, untilize, ~0.6 ms more per MoE layer and sequence, job 252426);
        `expk_bf4`: the expert kernel's weights in bfloat4_b (MAGI2_LP_EXPK_BF4=1; bf8_weights needed).
        `sdpa_approx` (a64): the ring SDPA with math_approx_mode (approximate exp; MAGI2_LP_SDPA_APPROX=1);
        `bf4_linears` (a64): linears whose attribute name contains one of these strings with bfloat4_b weights
        (MAGI2_LP_BF4="down_proj/fc2", "/"-separated; irreversible within a process, as bf8).
        `sdpa_kv8` (a71): the preview ring SDPA's K / V typecast to bfloat8_b before the ring (half the K / V bytes
        gathered and read; MAGI2_LP_SDPA_KV8=1).
        May be called again with other settings (bf8 weights, once set, stay bf8)."""
        dev = self.layout.mesh_device
        expert_fidelity = fidelity if expert_fidelity is None else expert_fidelity  # (LoFi is 0: no `or`)
        sdpa_fidelity = ttnn.MathFidelity.HiFi2 if sdpa_fidelity is None else sdpa_fidelity
        fused_norm = fused if fused_norm is None else fused_norm
        fused_qk = fused if fused_qk is None else fused_qk
        mk =lambda f, acc=True: ttnn.init_device_compute_kernel_config(  # noqa: E731
            dev.arch(), math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=acc, packer_l1_acc=acc)
        cfg, expert_cfg = mk(fidelity), mk(expert_fidelity)
        fused_cfg = mk(ttnn.MathFidelity.LoFi, False) if expert_fidelity == ttnn.MathFidelity.LoFi else None
        sdpa_cfg = mk(sdpa_fidelity, False)
        if sdpa_approx:
            sdpa_cfg = ttnn.init_device_compute_kernel_config(
                dev.arch(), math_fidelity=sdpa_fidelity, math_approx_mode=True, fp32_dest_acc_en=False,
                packer_l1_acc=False)  # fmt: skip
        swiglu_kw = {"dtype": ttnn.bfloat8_b if bf8_hidden else ttnn.bfloat16, "f32": not bf16_swiglu}
        self.release_trace()  # captured with the previous settings
        from . import layers_magi2 as lm

        lm.MM_BF8["on"] = mm_bf8
        LP8.update(xag=xag8, rs=rs8, tprs=tprs8, s8=s8)

        def walk(m, name=""):
            yield name, m
            for n, c in m.named_children():
                yield from walk(c, n)

        lofi_cfg = mk(ttnn.MathFidelity.LoFi)
        for name, mod in walk(self):
            if isinstance(mod, MagiLinear) and mod.weight.dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b):
                mod.compute = lofi_cfg if any(s in name for s in lofi_linears) else cfg
                if split_hifi4 and getattr(mod, "router_input", False):  # a71: the router's input linear at HiFi4
                    mod.compute = mk(ttnn.MathFidelity.HiFi4)
                if bf8_weights and mod.weight.dtype == ttnn.bfloat16:
                    w = ttnn.typecast(mod.weight.data, ttnn.bfloat8_b)
                    mod.weight.dtype = ttnn.bfloat8_b
                    mod.weight.data = w
                if any(s in name for s in bf4_linears) and mod.weight.dtype != ttnn.bfloat4_b:
                    w = ttnn.typecast(mod.weight.data, ttnn.bfloat4_b)
                    mod.weight.dtype = ttnn.bfloat4_b
                    mod.weight.data = w
            elif isinstance(mod, CoreMultiHeadMoE):
                if mod.bf8_experts != bf8_weights:  # expert weights made again (in the new dtype) at the next call
                    for ws in (mod.ranked or {}).get("weights", {}).values():
                        for t in ws:
                            ttnn.deallocate(t)
                    if mod.ranked:
                        mod.ranked["weights"] = {}
                    mod._drop_fused()
                mod.expert_compute, mod.bf8_experts, mod.router_matmul = expert_cfg, bf8_weights, router_matmul
                mod.fused_compute = fused_cfg
                mod.lp_expk_fidelity = expk_fidelity
                mod.lp_idx = lp_idx
                mod.lp_expk_bf4 = expk_bf4
                mod.lp_expk_act = expk_act
            elif isinstance(mod, MultiModalityRMSNorm):
                mod.lp_fused = fused_norm
            elif isinstance(mod, PreviewAttention):
                mod.lp_fused = fused_qk
                mod.sdpa_compute = sdpa_cfg
                mod.sdpa_kv8 = sdpa_kv8
                ks = (sdpa_k or mod._sdpa_kdefault[0], sdpa_k1 or mod._sdpa_kdefault[1])
                if ks != (mod.sdpa_auto_k, mod.sdpa_k1):
                    mod.sdpa_auto_k, mod.sdpa_k1, mod._sdpa_configs = ks[0], ks[1], {}
            elif isinstance(mod, (PreviewMLP, MultiHeadMoELayer)):
                mod.swiglu_kw = swiglu_kw
                if isinstance(mod, MultiHeadMoELayer):
                    mod.lp_kcat = moe_kcat
        self.low_precision = {"fidelity": str(fidelity), "bf8_weights": bf8_weights, "router_matmul": router_matmul,
                              "expert_fidelity": str(expert_fidelity), "fused_experts_fast": fused_cfg is not None,
                              "fused_norm": fused_norm, "fused_qk": fused_qk, "bf16_swiglu": bf16_swiglu, "bf8_hidden": bf8_hidden,
                              "sdpa_fidelity": str(sdpa_fidelity),
                              "expk_fidelity": None if expk_fidelity is None else str(expk_fidelity),
                              "moe_kcat": moe_kcat, "mm_bf8": mm_bf8, "lofi_linears": list(lofi_linears),
                              "lp_idx": lp_idx, "expk_bf4": expk_bf4, "expk_act": expk_act, "sdpa_kv8": sdpa_kv8,
                              "sdpa_approx": sdpa_approx, "bf4_linears": list(bf4_linears),
                              "xag8": xag8, "rs8": rs8, "tprs8": tprs8, "s8": s8, "split_hifi4": split_hifi4,
                              "sdpa_k": sdpa_k, "sdpa_k1": sdpa_k1}  # fmt: skip
        logger.info(f"preview DiT low-precision configuration: {self.low_precision}")

    def moes(self) -> list[CoreMultiHeadMoE]:
        return [layer.mlp.moe_mlp for layer in self.block.layers if isinstance(layer.mlp, MultiHeadMoELayer)]


def _safetensors_weight_map(checkpoint_dir: str) -> dict[str, str]:
    """Tensor name -> file for a HF-style safetensors directory (index or single file)."""
    import json
    import os

    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return {k: os.path.join(checkpoint_dir, v) for k, v in json.load(f)["weight_map"].items()}
    from safetensors import safe_open

    single = os.path.join(checkpoint_dir, "model.safetensors")
    with safe_open(single, framework="pt") as f:
        return {k: single for k in f.keys()}

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner DiT modules (SandAI-org/MAGI-2-preview @ f68a0f9, `inference/model/magi2_refiner.py`): attention
(GQA 32:8, 3D block-window attention on `sparse_ring_sdpa`, output gate), dense swiglu7 MLP, one transformer layer.
The adapters are the preview's (`transformer_magi2.PreAdapter` / `PostAdapter` with width 4096).

Rows are the device rows of `ops_magi2.RefinerWindowLayout` (each 8x4x4 window in two 64-token blocks, the text tail in
its own blocks, zero padding rows), sharded over the sequence-parallel axis; every op except attention is per row, so
the whole layer runs in that order. Heads over the tensor-parallel axis: 8 q and 2 kv heads per device.

Precision follows the reference: attention input and output bf16, q / k norm and RoPE fp32, the MLP's output rounded
to bf16 then added in fp32; the residual is fp32 from layer 0's MLP on (bf16 + fp32 in torch).
"""

from __future__ import annotations

import math
import os

import torch
from loguru import logger

import ttnn

from ....layers.module import Module, ModuleList
from . import ops_magi2 as _om
from .layers_magi2 import (
    MagiLinear,
    MeshLayout,
    MultiModalityRMSNorm,
    PartialRope,
    deinterleave_perm,
    fourier_rope_table,
    head_gate_expand,
    hifi4,
    merge_heads,
    modality_masks,
    sdpa_setup,
    split_heads,
    swiglu7,
    swiglu7_halves,
    to_bf16,
    to_f32,
)
from .ops_magi2 import SPARSE_BLOCK, RefinerWindowLayout, refiner_window_attention
from .reference_magi2 import RefinerWindowGeometry

HIDDEN, HEAD_DIM, Q_HEADS, KV_HEADS = 4096, 128, 32, 8
INTERMEDIATE = int(HIDDEN * 4 * 2 / 3) // 4 * 4  # 10920
MM_LAYERS = (0, 1, 28, 29)
NUM_LAYERS = 30
# configs/magi2_refiner.json attn_config: 8x4x4 window blocks, grid mode, radius 2 on each axis.
BLOCK_SIZES, RADIUS = (8, 4, 4), (2, 2, 2)
HEADS_PER_CALL = (
    4  # q heads per sparse_ring_sdpa call (RefinerAttention default); the routing is uploaded for that many
)
WORKER_GRID = (8, 8)  # stage 1c: heads x blocks per shard must split evenly over the SDPA worker cores

# a45 (stage 4): the refiner layer with fewer, fused ops, same math (lossless). MAGI2_RF=1 turns it on (default off
# until measured); toggled by tests (same-job A/B). Parts:
#  - pre-norms on the fp32 residual as row_sumsq + norm_apply generic_ops (exact fp32 SFPU sums; the ttnn rms chain
#    of ~8 ops over [R, 4096] fp32 otherwise)
#  - q / k / v head split by nlp_create_qkv_heads (GQA), q / k norm + RoPE as the preview's a36 qk_norm_rope (k
#    repeated to the q heads first: per-row ops, the same values), head merge by nlp_concat_heads
#  - the output gate as a36 gate_mul, swiglu7 as a36 swiglu7 (the preview's kernels, fp32 SFPU, bf16 out)
#  - row-parallel linears through MeshLayout.linear_all_reduce (MMRS when MAGI2_MMRS=1)
#  - "hpc": q heads per sparse_ring_sdpa call (MAGI2_RF_HPC, default 4 = two calls as before; 8 = one call)
#  - "mm": the refiner's linears as tt_dit's minimal_matmul (layers_magi2._minimal_matmul; MAGI2_RF_MM=1)
RF = {"on": os.environ.get("MAGI2_RF", "0") == "1", "hpc": int(os.environ.get("MAGI2_RF_HPC", "4")),
      "mm": os.environ.get("MAGI2_RF_MM", "0") == "1"}  # fmt: skip


RF["addss"] = os.environ.get("MAGI2_RF_ADDSS", "0") == "1"
# a45 "nochain": sparse_ring_sdpa without its head-group K/V chains (TT_SPARSE_RING_KV_CHAINS=0, read by the op on
# every call and keyed in its program hash): with chains every Q pass streams every live K/V piece of every shard,
# which at full size (64 Q passes per core) is ~all of the attention time
RF["nochain"] = os.environ.get("MAGI2_RF_NOCHAIN", "0") == "1"
# a45 "kc": the window attention's K chunk (0: vsa_k_chunk_size of the rows, 1024 at full size; smaller ones need the
# op's 256-piece limit and fit more Q blocks per pass)
RF["kc"] = int(os.environ.get("MAGI2_RF_KC", "0"))
# a45 "grid": the window attention's worker grid (MAGI2_RF_GRID=10x10; default WORKER_GRID 8x8). With K chunk 256
# 10x10 is 18 % faster (34.5 vs 42.2 ms per call, bit-identical; 11x10 39 ms)
_g = os.environ.get("MAGI2_RF_GRID", "")
RF["grid"] = tuple(int(v) for v in _g.split("x")) if _g else None
# The accepted bundle (a45, default on; MAGI2_REFINER_FAST=0 for the stage-2 path): row-split layout, fused residual
# add + sumsq, attention without K/V chains at K chunk 256 on a 10x10 worker grid (the individual MAGI2_RF_* switches
# still override when set). Full size (514k tokens, 160 W, 254253): 214.3 -> 14.9 s per CFG pass.
if os.environ.get("MAGI2_REFINER_FAST", "1") == "1":
    RF.update(on=True, rows=os.environ.get("MAGI2_RF_ROWS", "1") == "1",
              addss=os.environ.get("MAGI2_RF_ADDSS", "1") == "1", nochain=os.environ.get("MAGI2_RF_NOCHAIN", "1") == "1",
              kc=int(os.environ.get("MAGI2_RF_KC", "256")), grid=RF["grid"] or (10, 10))  # fmt: skip


# a51 "gqa": the window attention on the 2 local kv heads as they are (sparse_ring_sdpa GQA, chains off): no
# repeat_interleave of K / V to the q heads (4x less K / V to gather and read), q / k norm + RoPE on the unrepeated k.
# With hpc 8 (MAGI2_RF_HPC, set by default here) one call over all 8 local q heads: no slices / concat.
# Defaults on with MAGI2_REFINER_FAST (a51, 254466 at 160 W: CFG pass 14.65 -> 9.81 s with spread + gqa + bs128,
# velocity PCC vs the previous default 0.99999).
_FAST = os.environ.get("MAGI2_REFINER_FAST", "1") == "1"
_d = "1" if _FAST else "0"
RF["gqa"] = os.environ.get("MAGI2_RF_GQA", _d) == "1"
if RF["gqa"] and "MAGI2_RF_HPC" not in os.environ:
    RF["hpc"] = 8
# a51 "bs": the sparse block (= SDPA Q chunk) of the window layout, 64 (two blocks per 8x4x4 window) or 128 (one
# block per window: twice the Q rows per step). Fixed when a RefinerSequence is made.
RF["bs"] = int(os.environ.get("MAGI2_RF_BS", "128" if _FAST else str(SPARSE_BLOCK)))
# a45 / a51 "spread": the text (tail) blocks spread over their shard (RefinerWindowLayout.spread_tail; a reordering
# of rows, same attention): the uncond pass's text Q blocks no longer sit on one core per head
RF["spread"] = os.environ.get("MAGI2_RF_SPREAD", _d) == "1"


# a51 "share": with gqa, the op streams each kept K/V piece once for the 4 q heads of its kv head
# (TT_SPARSE_RING_GQA_SHARE=1: units in (kv head, Q block, q head) order; load balancing off)
RF["share"] = os.environ.get("MAGI2_RF_SHARE", "0") == "1"
# a51 "qkva2a": row-split layout, one all-to-all of the qkv projection (rank-major weight columns) instead of three
RF["qkva2a"] = os.environ.get("MAGI2_RF_QKVA2A", "0") == "1"
# a51 "mmsplit": row-split multi-modality layers (0, 1, 28, 29): the linears as x @ W_video on all rows plus the
# K-concatenated product on the text rows only (the spread puts them at the same local rows on every device), instead
# of the K-concatenated product (3x the FLOPs) on all rows; video rows bit-identical (the other modalities' products
# are exact zeros), pad rows differ (ignored by the attention's block counts)
# default on with MAGI2_REFINER_FAST (254749, functional node: 8.96 -> 8.34 s per CFG pass, velocity PCC 0.999993)
RF["mmsplit"] = os.environ.get("MAGI2_RF_MMSPLIT", _d) == "1"
# a63 "side": the text (tail) Q blocks as sparse_ring_sdpa side queries: every device computes them over its own
# shard's keys (one partial per device, merged with the stored max / sum: lossless up to accumulation order) instead
# of the text shard's device computing them over every key (~40x a window block each, on one device). Fixed when a
# RefinerSequence is made. Default on with MAGI2_REFINER_FAST (255386, 160 W, alternated A/B: CFG pass 8.23 -> 7.51 s
# lossless, 5.90 -> 5.23 s LP; velocity PCC vs off 0.999994; layer vs CPU unchanged; refined pipeline CLIP 33.09 vs
# 33.20 on the same inputs, 255497).
RF["side"] = os.environ.get("MAGI2_RF_SIDE", _d) == "1"
# a66 "gexp": row-split layout, the gate linear on the 32 real gate columns and the gate multiply broadcasting them per
# head in its reader (a36 gate_mul_g), instead of a [R, 128] gate linear + [R, 4096] fp32 expand matmul + gate_mul
# (bit-identical, self-checked on first use). Off: no gain (255578: gate path 3.03 -> 3.01 ms per layer; the
# gate_mul_g kernel takes as long as the expand matmul + gate_mul)
RF["gexp"] = os.environ.get("MAGI2_RF_GEXP", "0") == "1"
# a66 "swfuse": row-split single-modality layers, up/gate linear + swiglu7 as one minimal_matmul (refiner_rows
# _up_gate_swiglu; checked against the two-op path on first use)
RF["swfuse"] = os.environ.get("MAGI2_RF_SWFUSE", _d) == "1"
# a66 "srem": sparse_ring_sdpa's cross-device load balancing kept on with the side queries (TT_SPARSE_RING_SIDE_REMOTE;
# the sequence shards at the ends of the T axis have 3-4 neighbour slices of work instead of 5: per-call device times
# 30 / 37 / 43-46 ms, so every layer waits ~7 ms for the busiest shard). Opt-in until measured.
RF["srem"] = os.environ.get("MAGI2_RF_SREM", "0") == "1"
# a66 "bal": sparse_ring_sdpa's load balancing at all at full size (it was off: 513 Q blocks per head overflow the
# balance kernel's local-memory scratch; TT_SPARSE_RING_BALANCE_L1 puts it in L1). Off: PCC 1.0 vs off but no gain
# (255700 attention bench 53.0 -> 53-56 ms per call); srem likewise off (53 -> 83 ms).
RF["bal"] = os.environ.get("MAGI2_RF_BAL", "0") == "1"
# a66 "sbal": window rows swapped between sequence shards so each shard has the same attention work
# (RefinerWindowLayout._balance_shards; a reordering of rows: same attention, K/V accumulation order differs).
# Fixed when a RefinerSequence is made. Attention bench 51.0 -> 49.6 ms per call, shard work within 1 %, text rows
# vs CPU unchanged (255860). Off: no gain in the full model (256092, functional, alternated: CFG pass 10.19 / 10.22,
# 10.24 / 10.24 s off vs 10.24 / 10.23, 10.23 / 10.25 s on; velocity PCC 0.999987; refined pipeline CLIP 33.12 with it).
RF["sbal"] = os.environ.get("MAGI2_RF_SBAL", "0") == "1"
# a73 "band<N>": windows ordered in bands of N window rows, column-major inside a band (RefinerWindowLayout band):
# each core's consecutive Q blocks form compact patches, so sparse_ring_sdpa streams fewer K/V pieces per pass
# (MAGI2_RF_BAND=N; 0 = raster). Fixed when a RefinerSequence is made.
RF["band"] = int(os.environ.get("MAGI2_RF_BAND", "0"))
# a73 "kv1": sparse_ring_sdpa's reader issues a K/V piece's K and V reads under one barrier (TT_SPARSE_RING_KV_ONEBAR;
# same data). MAGI2_RF_KV1=1. Off: no gain (256825 bench 49.1 -> 50.0 ms; reader-only 33.9 -> 34.4 ms).
RF["kv1"] = os.environ.get("MAGI2_RF_KV1", "0") == "1"
# a73 bundle (MAGI2_RF_A73, default on with MAGI2_REFINER_FAST; 0 = the previous path): the window attention at full
# size is limited by both its K/V streaming and its compute (TT_SPARSE_RING_DIAG bench: each ~31 ms of a ~53 ms call).
# band 2 (compact per-core Q patches: less K/V streamed), grid 11x10 (the most the CCL column leaves: more compute),
# GQA share (K/V streamed once per kv head; with one side unit per spread position, sparse_balance::share_side_unit)
# and sbal (window runs swapped between shards for equal work). All row reorders / the same math: velocity PCC
# 0.999981-0.999983 vs off. Functional c01u08 (256825, 256850): CFG pass 10.14-10.18 -> 9.60-9.62 s; LP 6.10 -> 6.02 s.
if _FAST and os.environ.get("MAGI2_RF_A73", "1") == "1":
    RF["band"] = int(os.environ.get("MAGI2_RF_BAND", "2"))
    RF["share"] = os.environ.get("MAGI2_RF_SHARE", "1") == "1"
    RF["sbal"] = os.environ.get("MAGI2_RF_SBAL", "1") == "1"
    if not _g:
        RF["grid"] = (11, 10)
# a73 "wsplit": sparse_ring_sdpa's cores get equal work (kept K blocks + unit cost) instead of equal unit counts
# (ops_magi2.WSPLIT, RefinerWindowLayout.core_units, TT_SPARSE_RING_CORE_UNITS; GQA share only). The same units, each
# computed alike on another core: bit-identical. MAGI2_RF_WSPLIT=1, MAGI2_RF_WSPLIT_CAP (units per core, default 42).
_om.WSPLIT["on"] = os.environ.get("MAGI2_RF_WSPLIT", "0") == "1"
_om.WSPLIT["cap"] = int(os.environ.get("MAGI2_RF_WSPLIT_CAP", "48"))
_om.NEED["on"] = os.environ.get("MAGI2_RF_NEED", "0") == "1"  # a73 (ops_magi2.NEED); off: no gain (256939)
# a73 session 22 bundle (MAGI2_RF_A73B, default on with MAGI2_REFINER_FAST and MAGI2_RF_A73): wsplit (cap 48) + gexp
# with gexpc (the compact gate and gate_mul_g with its gate tile copied per head). Functional A/Bs: wsplit 7.70-7.80 ->
# 7.53-7.62 s (256914 c03u02), gexp + gexpc 9.54-9.68 -> 9.39-9.50 s (256939 c01u02); qkrmg (a36_kernels, default on)
# 9.96-10.05 -> 9.81-9.98 s (256911).
if _FAST and os.environ.get("MAGI2_RF_A73", "1") == "1" and os.environ.get("MAGI2_RF_A73B", "1") == "1":
    _om.WSPLIT["on"] = os.environ.get("MAGI2_RF_WSPLIT", "1") == "1"
    RF["gexp"] = os.environ.get("MAGI2_RF_GEXP", "1") == "1"
    from . import a36_kernels as _a36k

    _a36k.A36["gexpc"] = os.environ.get("MAGI2_A36_GEXPC", "1") == "1"


def _set_chains() -> None:
    os.environ["TT_SPARSE_RING_KV_CHAINS"] = "0" if RF["nochain"] else "1"
    os.environ["TT_SPARSE_RING_SIDE_REMOTE"] = "1" if RF.get("srem") else "0"
    os.environ["TT_SPARSE_RING_BALANCE_L1"] = "1" if RF.get("bal") else "0"
    os.environ["TT_SPARSE_RING_GQA_SHARE"] = "1" if RF.get("share") and RF.get("gqa") else "0"
    os.environ["TT_SPARSE_RING_KV_ONEBAR"] = "1" if RF.get("kv1") else "0"


# a45 "rows": the row-split layout (refiner_rows.py: rows over TP too, full weights, all-to-all around attention)
# (a51: setdefault: this line used to run after the MAGI2_REFINER_FAST block and turned its rows=True off, so the
# pipeline ran the TP layout unless MAGI2_RF_ROWS=1 was set)
RF.setdefault("rows", os.environ.get("MAGI2_RF_ROWS", "0") == "1")
# a45 "addss": id(h) -> (h, ss) of the residual add that made h (rf_kernels.add_sumsq), read by the next norm_bf16 of
# h; at most one entry
_SS: dict = {}


def residual_add(x: ttnn.Tensor, d: ttnn.Tensor) -> ttnn.Tensor:
    """x (fp32) + d (bf16) in fp32; with RF "addss" as rf_kernels.add_sumsq (the sum and the next norm's row sums of
    squares in one pass, self-checked bitwise against add + row_sumsq once per shape)."""
    from . import a36_kernels as a36k

    if RF["addss"] and a36k.A36.get("rf_addss", True) and x.dtype == ttnn.float32 and d.dtype == ttnn.bfloat16:
        from .rf_kernels import add_sumsq
        from .router_kernel import row_sumsq

        def ref():
            h = ttnn.add(x, to_f32(d))
            return h, row_sumsq(h)

        got = a36k.checked("rf_addss", tuple(x.padded_shape), lambda: add_sumsq(x, d), ref)
        if got is not None:
            _SS.clear()
            _SS[id(got[0])] = got
            return got[0]
    return ttnn.add(to_f32(x), to_f32(d))


def norm_bf16(norm: MultiModalityRMSNorm, x: ttnn.Tensor, masks) -> ttnn.Tensor:
    """bf16(norm(x, masks)) for x [1, 1, R, C] fp32 or bf16 (a45): row_sumsq + norm_apply with the in-kernel
    (ss / C + eps) and rsqrt (MultiModalityRMSNorm.exact's arithmetic, on fp32 inputs too)."""
    from .eltwise_kernel import norm_apply
    from .router_kernel import row_sumsq

    mk = list(masks)[: norm.num_modality] if norm.num_modality > 1 else None
    hit = _SS.pop(id(x), None)
    ss = hit[1] if hit is not None and hit[0] is x else row_sumsq(x)
    out = norm_apply(x, ss, norm._weight_bcast(), mk, dtype=ttnn.bfloat16, ss=(1.0 / x.shape[-1], norm.eps))
    ttnn.deallocate(ss)
    return out


class RefinerAttention(Module):
    def __init__(self, layout: MeshLayout, *, num_modality: int, k_chunk: int, worker=None, heads_per_call: int = 4):
        """`heads_per_call`: q heads per sparse_ring_sdpa call (its routing must be uploaded for that many heads);
        stage 1b validated the op with 4."""
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.heads_per_call = heads_per_call
        self.hq, self.hkv = Q_HEADS // layout.tp, KV_HEADS // layout.tp
        dev = layout.mesh_device
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=dev)
        self.linear_qkv = MagiLinear(HIDDEN, (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, layout=layout, mode="col",
                                     num_modality=num_modality,
                                     segments=[Q_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM])  # fmt: skip
        self.linear_g = MagiLinear(HIDDEN, Q_HEADS, layout=layout, mode="col", num_modality=num_modality)
        self.linear_proj = MagiLinear(Q_HEADS * HEAD_DIM, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        for lin in (self.linear_qkv, self.linear_g, self.linear_proj):
            lin.mm_opts = RF
        self.q_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        self.k_norm = MultiModalityRMSNorm(HEAD_DIM, num_modality=num_modality, mesh_device=dev)
        expand = head_gate_expand(self.linear_g.local_out, HEAD_DIM, layout)
        self.gate_expand = ttnn.slice(expand, [0, 0, 0, 0], [1, 1, self.linear_g.local_out, self.hq * HEAD_DIM])
        self.program_config, self.sdpa_compute, self.ccl_offset = sdpa_setup(
            dev, q_chunk=RF["bs"], k_chunk=k_chunk, reserve="column", worker=worker  # a51: Q chunk = the block
        )
        self.compute = hifi4(dev)

    def forward(self, x, rope: PartialRope, masks, routing: dict, logical_n: int) -> ttnn.Tensor:
        """x [1, 1, R, 4096] (fp32 or bf16 residual) -> [1, 1, R, 4096] bf16."""
        if RF["on"]:
            return self.forward_fast(x, rope, masks, routing, logical_n)
        m = masks if self.num_modality > 1 else None
        x = to_bf16(self.pre_norm(x, m))
        g = self.linear_g(x, m)
        qkv = self.linear_qkv(x, m)
        r = qkv.shape[2]
        wq, wk = self.hq * HEAD_DIM, self.hkv * HEAD_DIM
        q = split_heads(ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, r, wq]), self.hq, HEAD_DIM)
        k = split_heads(ttnn.slice(qkv, [0, 0, 0, wq], [1, 1, r, wq + wk]), self.hkv, HEAD_DIM)
        v = split_heads(ttnn.slice(qkv, [0, 0, 0, wq + wk], [1, 1, r, wq + 2 * wk]), self.hkv, HEAD_DIM)
        q = to_bf16(rope(self.q_norm(q, m)))
        k = to_bf16(rope(self.k_norm(k, m)))
        hc, group = self.heads_per_call, self.hq // self.hkv
        _set_chains()
        outs = []
        for a in range(0, self.hq, hc):
            qa = ttnn.slice(q, [0, a, 0, 0], [1, a + hc, r, HEAD_DIM]) if hc < self.hq else q
            ka, va = (ttnn.slice(t, [0, a // group, 0, 0], [1, (a + hc) // group, r, HEAD_DIM]) if hc < self.hq else t
                      for t in (k, v))  # fmt: skip
            outs.append(refiner_window_attention(
                qa, ka, va, routing, ccl_manager=self.layout.ccl_manager, sp_axis=self.layout.sp_axis,
                logical_n=logical_n, program_config=self.program_config, compute_kernel_config=self.sdpa_compute,
                ccl_core_grid_offset=self.ccl_offset,
            ))  # fmt: skip
        out = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
        gate = ttnn.matmul(g, self.gate_expand, dtype=ttnn.float32, compute_kernel_config=self.compute)
        out = to_bf16(ttnn.multiply(to_f32(merge_heads(out)), ttnn.sigmoid(gate)))
        return to_bf16(self.layout.all_reduce(self.linear_proj(out, m)))

    def forward_fast(self, x, rope: PartialRope, masks, routing: dict, logical_n: int) -> ttnn.Tensor:
        """`forward` with fewer ops (a45, RF): same dtypes and fp32 arithmetic."""

        m = masks if self.num_modality > 1 else None
        xn = norm_bf16(self.pre_norm, x, masks)
        g = self.linear_g(xn, m)
        qkv = self.linear_qkv(xn, m)
        ttnn.deallocate(xn)
        group = self.hq // self.hkv
        q_h, k_h, v_h = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=self.hq, num_kv_heads=self.hkv,
                                                               transpose_k_heads=False)  # fmt: skip
        ttnn.deallocate(qkv)
        att = self.attend_heads(q_h, k_h, v_h, rope, masks, routing, logical_n)
        side_rows = None
        if isinstance(att, tuple):  # a63: (attention, merged text rows)
            att, side_rows = att
        out = ttnn.experimental.nlp_concat_heads(att)
        ttnn.deallocate(att)
        if side_rows is not None:
            from .ops_magi2 import side_write

            side_write(out, side_rows, self._side, self.layout)
            ttnn.deallocate(side_rows)
        gate = ttnn.matmul(g, self.gate_expand, dtype=ttnn.float32, compute_kernel_config=self.compute)
        ttnn.deallocate(g)
        gated = self.gate_out(out, gate)
        ttnn.deallocate(out)
        ttnn.deallocate(gate)
        return to_bf16(self.layout.linear_all_reduce(self.linear_proj, gated, m))

    def attend_heads(self, q_h, k_h, v_h, rope: PartialRope, masks, routing: dict, logical_n: int) -> ttnn.Tensor:
        """q_h [1, hq, R, D], k_h / v_h [1, hkv, R, D] bf16 (raw projections, SP rows) -> attention [1, hq, R, D]
        bf16: kv heads repeated to the q heads, q / k norm + RoPE (a36 qk_norm_rope where it applies), window SDPA."""
        from . import a36_kernels as a36k

        m = masks if self.num_modality > 1 else None
        group = self.hq // self.hkv
        gqa = RF.get("gqa", False) and group > 1
        if gqa:  # a51: K / V stay at the kv heads (sparse_ring_sdpa GQA)
            k_r, v = k_h, v_h
        else:
            k_r = ttnn.repeat_interleave(k_h, group, dim=1) if group > 1 else k_h
            v = ttnn.repeat_interleave(v_h, group, dim=1) if group > 1 else v_h
            if group > 1:
                ttnn.deallocate(k_h)
                ttnn.deallocate(v_h)
        q = k = None
        if (a36k.A36.get("rf_qk", True) and m is None and self.q_norm.eps == self.k_norm.eps
                and getattr(rope, "half", 0) % 16 == 0):  # fmt: skip
            wq, wk = self.q_norm._weight_bcast(), self.k_norm._weight_bcast()
            ref = lambda: (rope.apply(self.q_norm.exact(q_h, None), dtype=ttnn.bfloat16),  # noqa: E731
                           rope.apply(self.k_norm.exact(k_r, None), dtype=ttnn.bfloat16))  # fmt: skip
            got = a36k.checked("rf_qk", tuple(q_h.padded_shape) + tuple(k_r.padded_shape), lambda: a36k.qk_norm_rope(
                q_h, k_r, wq, wk, rope.cos, rope.sin_s, eps=self.q_norm.eps, half=rope.half), ref)  # fmt: skip
            if got is not None:
                q, k = got
        if q is None:
            q = rope.apply(self.q_norm.exact(q_h, m), dtype=ttnn.bfloat16)
            k = rope.apply(self.k_norm.exact(k_r, m), dtype=ttnn.bfloat16)
        ttnn.deallocate(q_h)
        ttnn.deallocate(k_r)
        if RF.get("kv8"):  # a51, low precision only: K / V to bfloat8_b (half the attention's K / V bytes)
            k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            k, v = k8, v8
        r = q.shape[2]
        hc = max(1, min(RF["hpc"], self.hq))
        if gqa:
            assert hc % group == 0, f"GQA: q heads per call {hc} must be a multiple of the group {group}"
        if "_by_heads" in routing:
            by = routing["_by_heads"]
            if hc not in by:
                by[hc] = routing["_upload"](hc)
            routing = by[hc]
        _set_chains()
        outs = []
        side = routing.get("side")
        assert side is None or hc == self.hq, "a63 side queries: one sparse_ring_sdpa call for every q head"
        self._side = side
        for a in range(0, self.hq, hc):
            sl = (lambda t: ttnn.slice(t, [0, a, 0, 0], [1, a + hc, r, HEAD_DIM])) if hc < self.hq else (lambda t: t)
            if gqa:
                kvs = ((lambda t: ttnn.slice(t, [0, a // group, 0, 0], [1, (a + hc) // group, r, HEAD_DIM]))
                       if hc < self.hq else (lambda t: t))  # fmt: skip
            else:
                kvs = sl
            outs.append(refiner_window_attention(
                sl(q), kvs(k), kvs(v), routing, ccl_manager=self.layout.ccl_manager, sp_axis=self.layout.sp_axis,
                logical_n=logical_n, program_config=self.program_config, compute_kernel_config=self.sdpa_compute,
                ccl_core_grid_offset=self.ccl_offset, gqa=gqa,
            ))  # fmt: skip
        if RF.get("syncattn"):  # diagnosis: a device sync after the attention calls (cross-device buffer hazards)
            ttnn.synchronize_device(self.layout.mesh_device)
        for t in (q, k, v):
            ttnn.deallocate(t)
        if side is not None:
            return outs[0]  # (attention, merged text rows)
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)

    @staticmethod
    def gate_out(out: ttnn.Tensor, gate: ttnn.Tensor) -> ttnn.Tensor:
        """bf16(out * sigmoid(gate)) (out bf16, gate fp32), a36 gate_mul where it applies."""
        from . import a36_kernels as a36k

        sigmoid = ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)
        ref = lambda: ttnn.multiply(
            to_f32(out), gate, input_tensor_b_activations=[sigmoid], dtype=ttnn.bfloat16
        )  # noqa: E731
        got = None
        if a36k.A36.get("rf_gate", True) and a36k._ok(out, ttnn.bfloat16) and a36k._ok(gate, ttnn.float32):
            got = a36k.checked("rf_gate", tuple(out.padded_shape), lambda: a36k.gate_mul(out, gate), ref)
        return got if got is not None else ref()


class RefinerMLP(Module):
    """swiglu7 MLP, intermediate 10920 (2730 per device, zero-padded to 2752)."""

    def __init__(self, layout: MeshLayout, *, num_modality: int):
        super().__init__()
        self.layout, self.num_modality = layout, num_modality
        self.pre_norm = MultiModalityRMSNorm(HIDDEN, num_modality=num_modality, mesh_device=layout.mesh_device)
        self.up_gate_proj = MagiLinear(HIDDEN, 2 * INTERMEDIATE, layout=layout, mode="col", num_modality=num_modality,
                                       segments=[INTERMEDIATE] * 2, out_perm=deinterleave_perm(2 * INTERMEDIATE))  # fmt: skip
        self.down_proj = MagiLinear(INTERMEDIATE, HIDDEN, layout=layout, mode="row", num_modality=num_modality)
        self.up_gate_proj.mm_opts = self.down_proj.mm_opts = RF

    def forward(self, x, masks) -> ttnn.Tensor:
        """-> [1, 1, R, 4096] fp32 holding bf16 values (the reference's down_proj(..).to(float32))."""
        m = masks if self.num_modality > 1 else None
        if RF["on"]:
            xn = norm_bf16(self.pre_norm, x, masks)
            h = self.up_gate_proj(xn, m)
            ttnn.deallocate(xn)
            s = swiglu7_halves(h)
            ttnn.deallocate(h)
            return to_bf16(self.layout.linear_all_reduce(self.down_proj, s, m))  # bf16: RefinerLayer widens it
        x = to_bf16(self.pre_norm(x, m))
        h = self.up_gate_proj(x, m)
        half = h.shape[-1] // 2
        g = ttnn.slice(h, [0, 0, 0, 0], [1, 1, h.shape[2], half])
        u = ttnn.slice(h, [0, 0, 0, half], [1, 1, h.shape[2], 2 * half])
        h = to_bf16(swiglu7(to_bf16(g), to_bf16(u)))
        return to_f32(to_bf16(self.layout.all_reduce(self.down_proj(h, m))))


class RefinerLayer(Module):
    """`TransformerLayer` (no post norms): h += attention(h); h += mlp(h)."""

    def __init__(self, layout: MeshLayout, layer_idx: int, *, k_chunk: int, worker=None):
        super().__init__()
        nm = 3 if layer_idx in MM_LAYERS else 1
        self.attention = RefinerAttention(layout, num_modality=nm, k_chunk=k_chunk, worker=worker)
        self.mlp = RefinerMLP(layout, num_modality=nm)

    def forward(self, x, rope, masks, routing, logical_n) -> ttnn.Tensor:
        """x [1, 1, R, 4096] bf16 (layer 0 input) or fp32 -> fp32."""
        attn = self.attention(x, rope, masks, routing, logical_n)
        if RF["on"]:
            if x.dtype == ttnn.bfloat16:  # layer 0: bf16 + bf16 stays bf16 in torch
                h = to_f32(to_bf16(ttnn.add(to_f32(x), to_f32(attn))))
            else:
                h = residual_add(x, attn)
            ttnn.deallocate(attn)
            d = self.mlp(h, masks)
            out = residual_add(h, d)
            ttnn.deallocate(d)
            ttnn.deallocate(h)
            return out
        h = ttnn.add(to_f32(x), to_f32(attn))
        if x.dtype == ttnn.bfloat16:  # bf16 + bf16 stays bf16 in torch
            h = to_f32(to_bf16(h))
        return ttnn.add(h, self.mlp(h, masks))


# ---------------------------------------------------------------- whole model


def _coords(shape, ref_shape, offset_thw=(0, 0, 0)) -> torch.Tensor:
    """`refiner_data_proxy.get_coords`: rows (t, h, w, T, H, W, ref_T, ref_H, ref_W) over a (T, H, W) grid, fp32."""
    rng = [torch.arange(n, dtype=torch.float32) + o for n, o in zip(shape, offset_thw)]
    grid = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], dtype=torch.float32).expand(grid.shape[0], -1)
    return torch.cat([grid, meta], dim=-1)


class RefinerSequence:
    """Host-side geometry of one refiner sequence as `Magi2RefinerDataProxy.process_input` packs it with the shipped
    config (patch 1, no audio tokens, no reference tokens): video tokens reordered into 8x4x4 window blocks, then the
    text tokens; device rows from `RefinerWindowLayout` (two 64-token blocks per window, text in its own blocks).
    Holds the device RoPE tables, modality masks and the attention block mask, which only depend on the shape."""

    def __init__(self, layout: MeshLayout, video_thw: tuple[int, int, int], n_text: int,
                 rope_bands: torch.Tensor | None = None):  # fmt: skip
        self.layout, self.video_thw, self.n_text = layout, tuple(video_thw), n_text
        g = RefinerWindowGeometry(self.video_thw, BLOCK_SIZES, RADIUS, n_text)
        self.geometry = g
        bs = RF["bs"]  # a51: 64 or 128 tokens per sparse block
        natural = RefinerWindowLayout(g, layout.sp, block=bs).bps
        self.rows = RefinerWindowLayout(g, layout.sp, blocks_per_shard=8 * math.ceil(natural / 8), block=bs,
                                        spread_tail=RF["spread"],
                                        spread_parts=layout.tp if RF.get("mmsplit") else 1,
                                        side=RF.get("side", False),
                                        balance_shards=RF.get("sbal", False),
                                        band=RF.get("band", 0))  # fmt: skip
        self.n_video, self.n = g.n_video, g.n_tokens
        self.video_order = g.video_order()  # refiner token i (< n_video) -> raster (t, h, w) video index
        tor = self.rows.token_of_row
        self.real = tor >= 0
        self.real_rows = torch.nonzero(self.real).squeeze(1)
        self.row_token = tor[self.real]
        # spatial_rope_interpolation "extra": the reference grid is the video's own; text at t = -n_text ... -1.
        coords = torch.cat([
            _coords(self.video_thw, self.video_thw)[self.video_order],
            _coords((n_text, 1, 1), (1, 1, 1), offset_thw=(-n_text, 0, 0)),
        ])  # fmt: skip
        self.rope = PartialRope(self.to_rows(fourier_rope_table(coords, HEAD_DIM, rope_bands)), HEAD_DIM, layout)
        modality = torch.tensor([0] * self.n_video + [2] * n_text)
        row_modality = torch.full((self.rows.padded_len,), -1)
        row_modality[self.real] = modality[self.row_token]
        self.masks = modality_masks(row_modality, layout, extras=False)  # the preview's fused paths not validated here
        self.routing = self.rows.upload(layout.mesh_device, HEADS_PER_CALL, layout.sp_axis)
        # a45: routings for other head counts per call, uploaded on first use (refiner_routing)
        self.routing["_by_heads"] = {HEADS_PER_CALL: dict(self.routing)}
        self.routing["_upload"] = lambda h: self.rows.upload(layout.mesh_device, h, layout.sp_axis)
        from ..minimax_h3.attention_minimax_h3 import vsa_k_chunk_size

        self.k_chunk = math.ceil(vsa_k_chunk_size(self.rows.rows_per_shard) / bs) * bs  # a multiple of the block

    def to_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[n, C] in refiner token order -> [padded_len, C] in device row order (zeros at pad rows)."""
        out = torch.zeros(self.rows.padded_len, x.shape[-1], dtype=torch.float32)
        out[self.real_rows] = x[self.row_token].float()
        return out

    def to_device(self, x: torch.Tensor, dtype=ttnn.float32) -> ttnn.Tensor:
        return self.layout.rows(self.to_rows(x).view(1, 1, self.rows.padded_len, -1), dtype=dtype)

    def to_host(self, x: ttnn.Tensor) -> torch.Tensor:
        """Device rows -> [n, C] in refiner token order."""
        flat = self.layout.rows_to_torch(x).float().view(self.rows.padded_len, -1)
        out = torch.zeros(self.n, flat.shape[-1])
        out[self.row_token] = flat[self.real_rows]
        return out


class Magi2RefinerTransformer(Module):
    """`magi2_refiner.Transformer`: PreAdapter (video / audio / text embedders to 4096; no time input), 30 dense
    layers with 3D block-window attention, PostAdapter. One call runs one sequence (CFG cond and uncond are separate
    calls). State dict keys are the checkpoint's (`pre_adapter.*`, `block.layers.N.*`, `post_adapter.*`)."""

    CACHE_MARKER = "magi2_refiner_cache_complete"

    def __init__(self, layout: MeshLayout, *, num_layers: int = NUM_LAYERS, k_chunk: int = 256):
        super().__init__()
        from .transformer_magi2 import PostAdapter, PreAdapter

        self.layout = layout
        self.pre_adapter = PreAdapter(layout, width=HIDDEN)
        self.layers = ModuleList(
            RefinerLayer(layout, i, k_chunk=k_chunk, worker=WORKER_GRID) for i in range(num_layers)
        )
        self.post_adapter = PostAdapter(layout, width=HIDDEN)
        self.k_chunk = k_chunk
        self.rope_bands = None  # the checkpoint's pre_adapter.rope.bands, for RefinerSequence

    @staticmethod
    def low_precision_env() -> dict:
        """MAGI2_RLP_FIDELITY (LoFi default / HiFi2 / HiFi4), MAGI2_RLP_SDPA (attention fidelity, default LoFi),
        MAGI2_RLP_BF8 (bf8 weights, default 1), MAGI2_RLP_KV8 (attention K / V in bf8, default 1)."""
        f = lambda name, d: getattr(ttnn.MathFidelity, os.environ.get(name, d))  # noqa: E731
        # a51 defaults LoFi + K / V bf8 (254686, functional node: lossless 11.95 s -> LP 7.16 s per CFG pass, velocity
        # PCC vs lossless 0.9986; HiFi2 without kv8: 9.27 s, 0.99997)
        return {"fidelity": f("MAGI2_RLP_FIDELITY", "LoFi"), "sdpa_fidelity": f("MAGI2_RLP_SDPA", "LoFi"),
                "bf8_weights": os.environ.get("MAGI2_RLP_BF8", "1") == "1",
                "kv8": os.environ.get("MAGI2_RLP_KV8", "1") == "1",
                # a64: approximate exp in the window attention (MAGI2_RLP_SDPA_APPROX=1); bf4 weights for linears
                # whose name contains one of MAGI2_RLP_BF4 ("up_gate_proj/down_proj", "/"-separated)
                "sdpa_approx": os.environ.get("MAGI2_RLP_SDPA_APPROX", "0") == "1",
                "bf4_linears": [s for s in os.environ.get("MAGI2_RLP_BF4", "").split("/") if s]}  # fmt: skip

    def set_low_precision(self, *, fidelity=ttnn.MathFidelity.HiFi2, sdpa_fidelity=ttnn.MathFidelity.HiFi2,
                          bf8_weights: bool = True, kv8: bool = False, sdpa_approx: bool = False,
                          bf4_linears=()) -> None:  # fmt: skip
        RF["kv8"] = kv8  # a51: the attention's K / V in bfloat8_b
        """The refiner's lossy configuration (a45; the pipeline applies it with MAGI2_LOW_PRECISION=1): the layers'
        linears at `fidelity` (fp32 accumulation kept) with bfloat8_b weights, the window attention at
        `sdpa_fidelity`. Norms, RoPE, residual (fp32) and the adapters stay as they are. Row-split weights are made
        again from the new ones."""
        dev = self.layout.mesh_device
        mk = lambda fid, acc=True: ttnn.init_device_compute_kernel_config(  # noqa: E731
            dev.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=acc, packer_l1_acc=acc
        )
        cfg, sdpa_cfg = mk(fidelity), mk(sdpa_fidelity, False)
        if sdpa_approx:
            sdpa_cfg = ttnn.init_device_compute_kernel_config(
                dev.arch(), math_fidelity=sdpa_fidelity, math_approx_mode=True, fp32_dest_acc_en=False,
                packer_l1_acc=False)  # fmt: skip
        names = ("linear_qkv", "linear_g", "linear_proj", "up_gate_proj", "down_proj")
        for layer in self.layers:
            att, mlp = layer.attention, layer.mlp
            for name, lin in zip(
                names, (att.linear_qkv, att.linear_g, att.linear_proj, mlp.up_gate_proj, mlp.down_proj)
            ):
                lin.compute = cfg
                if bf8_weights and lin.weight.dtype == ttnn.bfloat16:
                    w = ttnn.typecast(lin.weight.data, ttnn.bfloat8_b)
                    lin.weight.dtype = ttnn.bfloat8_b
                    lin.weight.data = w
                if any(s in name for s in bf4_linears) and lin.weight.dtype != ttnn.bfloat4_b:
                    w = ttnn.typecast(lin.weight.data, ttnn.bfloat4_b)
                    lin.weight.dtype = ttnn.bfloat4_b
                    lin.weight.data = w
            att.sdpa_compute = sdpa_cfg
            layer.__dict__.pop("_rows_w", None)
        self.low_precision = {"fidelity": str(fidelity), "sdpa_fidelity": str(sdpa_fidelity),
                              "bf8_weights": bf8_weights, "sdpa_approx": sdpa_approx,
                              "bf4_linears": list(bf4_linears)}  # fmt: skip
        logger.info(f"refiner DiT low-precision configuration: {self.low_precision}")

    def sequence(self, video_thw: tuple[int, int, int], n_text: int) -> RefinerSequence:
        return RefinerSequence(self.layout, video_thw, n_text, rope_bands=self.rope_bands)

    def _set_k_chunk(self, k_chunk: int, block: int = SPARSE_BLOCK) -> None:
        """The SDPA K chunk follows the rows per device (`vsa_k_chunk_size`); the Q chunk is the sequence's block."""
        grid = RF["grid"] or WORKER_GRID
        if (k_chunk == self.k_chunk and grid == getattr(self, "_grid", WORKER_GRID)
                and block == getattr(self, "_block", SPARSE_BLOCK)):  # fmt: skip
            return
        for layer in self.layers:
            attn = layer.attention
            attn.program_config, _, attn.ccl_offset = sdpa_setup(  # sdpa_compute kept (low precision may set it)
                self.layout.mesh_device, q_chunk=block, k_chunk=k_chunk, reserve="column", worker=grid
            )
        self.k_chunk, self._grid, self._block = k_chunk, grid, block

    def _groups(self) -> list[tuple[str, Module]]:
        groups = [("pre_adapter.", self.pre_adapter), ("post_adapter.", self.post_adapter)]
        return groups + [(f"block.layers.{i}.", layer) for i, layer in enumerate(self.layers)]

    def _set_bands(self, bands: torch.Tensor) -> None:
        self.rope_bands = bands.float().clone()
        default = 1.0 / (10000.0 ** (torch.arange(HEAD_DIM // 8).float() / (HEAD_DIM // 8)))
        diff = (self.rope_bands - default).abs().max().item() if self.rope_bands.shape == default.shape else -1
        logger.info(f"refiner rope.bands {tuple(self.rope_bands.shape)}, max |diff| to default {diff:.3g}")

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Safetensors checkpoint directory (`refiner/`, 13 GB), one submodule at a time."""
        from safetensors import safe_open

        from .transformer_magi2 import _safetensors_weight_map

        weight_map = _safetensors_weight_map(checkpoint_dir)
        used = set()
        for prefix, module in self._groups():
            keys = [k for k in weight_map if k.startswith(prefix)]
            state = {}
            for path in sorted({weight_map[k] for k in keys}):
                with safe_open(path, framework="pt") as f:
                    state.update({k[len(prefix) :]: f.get_tensor(k) for k in keys if weight_map[k] == path})
            if "rope.bands" in state:
                self._set_bands(state["rope.bands"])
            module.load_torch_state_dict(state)
            used.update(keys)
        unused = sorted(set(weight_map) - used)
        assert not unused, f"checkpoint keys not loaded: {unused[:10]}"
        self._mark_loaded()

    def save_cache(self, cache_dir: str) -> None:
        self.save(cache_dir)
        torch.save({"rope_bands": self.rope_bands}, os.path.join(cache_dir, "extras.pt"))
        open(os.path.join(cache_dir, self.CACHE_MARKER), "w").close()

    @classmethod
    def cache_exists(cls, cache_dir: str) -> bool:
        return os.path.exists(os.path.join(cache_dir, cls.CACHE_MARKER))

    def load_cache(self, cache_dir: str) -> None:
        self.load(cache_dir)
        bands = torch.load(os.path.join(cache_dir, "extras.pt"))["rope_bands"]
        if bands is not None:
            self._set_bands(bands)
        self._mark_loaded()

    def prepare_text(self, seq: RefinerSequence, text_feat: torch.Tensor) -> ttnn.Tensor:
        """Text rows of the PreAdapter output (fp32 [1, 1, padded, 4096], zero on other rows), once per prompt."""
        x = torch.zeros(seq.n, self.pre_adapter.channels[2])
        x[seq.n_video :, : text_feat.shape[-1]] = text_feat.float()
        out = self.pre_adapter.text_embedder(seq.to_device(x), dtype=ttnn.float32)
        rows = ttnn.multiply(out, seq.masks[2])
        if not hasattr(seq, "_text_feat"):
            seq._text_feat = {}
        seq._text_feat[id(rows)] = text_feat  # a45 row-split layout: its text rows are made from the features
        return rows

    def forward(self, seq: RefinerSequence, text_rows: ttnn.Tensor, video_tokens: torch.Tensor) -> torch.Tensor:
        """video_tokens [T*H*W, 48] host fp32 in raster (t, h, w) order -> velocity [T*H*W, 48] fp32 on host."""
        self._set_k_chunk(RF["kc"] or seq.k_chunk, seq.rows.block)
        if RF["rows"]:
            from .refiner_rows import model_forward_rows

            return model_forward_rows(self, seq, text_rows, video_tokens, RF)
        nv = seq.n_video
        x = torch.zeros(seq.n, self.pre_adapter.channels[0])
        x[:nv, : video_tokens.shape[-1]] = video_tokens.float()[seq.video_order]
        v = self.pre_adapter.video_embedder(seq.to_device(x), dtype=ttnn.float32)
        h = to_bf16(ttnn.add(ttnn.multiply(v, seq.masks[0]), text_rows))  # x.to(params_dtype) after the adapter
        for layer in self.layers:
            h = layer(h, seq.rope, seq.masks, seq.routing, seq.rows.padded_len)
        out = seq.to_host(self.post_adapter(h, seq.masks))
        video = torch.empty(nv, 48)
        video[seq.video_order] = out[:nv, :48]
        return video

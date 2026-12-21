# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 indexer of an index-source layer with its own compressed index keys (reference/ds41_ref.py:_indexer,
enc_source layers 2 / 8 / 14: ratio 2; the candidate source layer 20: ratio 1 plus the candidate pool,
TtCandidateIndexer below; the re-index layers 24 / 28 / 32 / 36 over layer 20's keys and pool, TtReindexer) on the
SP x TP mesh. Adapted from models/demos/hy4_preview_d_p/tt/indexer.py
(ring score over SP, TP query sub-shard, topk_large_indices, TP gather) and deepseek_v3_d_p/tt/mla/indexer.py:
TtCsaIndexer (compressed keys); no Hadamard (the DS41 reference has none), keys from the compressor's served cache.

    q     = fp4_qdq(rope(fp8_linear(q_resid, wq_b)), 32)      [S, 32 heads, 128], RoPE on each head's last 64 dims
    w     = (attn_norm @ weights_proj^T) / 64                  [S, 32] (fp32 x, bf16 weight, no act quant)
    score = sum_h w_h relu(q_h . k_t), key t visible iff t < (pos + 1) // ratio
    topk  = the 512 best visible keys per query (fewer visible: pads)
(the released code's fp8 / fp4 quant-dequant of the query and its matmul input is not emulated: the device keeps
bf16 and computes in it, agent rule 17; FIX.8. INDEX_Q_FORMAT / INDEX_K_FORMAT=bfp4 (DS41-150, the defaults): the
query and the keys in the device's own 4-bit format, bfloat4_b, rounded to nearest even by ttnn.bringup.bfp_round;
the score op and its ring read them as such)

Per chip (r, c), inputs attn_norm [1, 1, W, H/TP] fp32 (hidden split) and q_resid [1, 1, W, 1280] fp32 (row split,
replicated over TP), W = S / SP; the chip's queries are rows [c Sq, (c+1) Sq) of its row block, Sq = W / TP, i.e.
positions start + r W + c Sq + [0, Sq) (natural blocks, any 32-aligned start):

    w   attn_norm (fp32) @ the chip's K rows of (weights_proj / 64)^T (bf16, exact: 1/64 = 2^-6) -> tt/common.tp_sum (exact
        fp32, K-30) -> the chip's Sq rows (mesh_partition over axis 1) -> bf16 (the score op's gate dtype);
        INDEXER_GLUE=on (P.16): the linear writes the CCL's partial dtype and ONE reduce-scatter by row blocks
        (tt/ccl.sum_rows) gives the chip's Sq rows of the sum directly
    q   the chip's Sq rows of q_resid -> bf16 @ wq_b^T (replicated, all 32 heads; DENSE_WEIGHTS; every head's rope
        rows de-interleaved at load, tt/rope.deinterleave_perm) at ATTN_FIDELITY + fp32 acc -> [1, 32, Sq, 128] fp32
        -> tt/rope.rope_heads (fp32 SFPU, the reference's interleaved order back) -> bf16; ROPE_IMPL=on (P.17, the
        default): wq_b in checkpoint order writing bf16 -> nlp_create_q_heads_split -> ONE stock rotary op with the
        nope prepended (tt/rope.rope_stock)
    k   the layer's served index-key cache (tt/compressor.TtServedRows, 2_index_k_r2: SP-sharded, TP-replicated,
        bf16 ROW_MAJOR in token units, [rows, 64] per chip; the compressor wrote this chunk's keys) viewed as
        compressed rows [rows / 2, 128] and tiled: block-cyclic over SP with W / 2 compressed rows per SP rank per
        chunk (position-based: token g on mesh row (g / W) % SP)
    score ttnn.bringup.ring_indexer_score_dsa (fork indexer_score: fp32 DEST + HiFi4, k_chunk 32, K-13 / K-14),
        ringing the keys over axis 0, key_compression_ratio 2 (fork option: causal t < (pos + 1) // 2) and
        natural_query_blocks (fork option: queries start + r W + c Sq + i at any tile-aligned start while the keys
        keep the cache's block-cyclic layout) -> [1, 1, Sq, T] bf16 ROW_MAJOR, columns >= kv_len unwritten
    top-k ttnn.bringup.topk_large_indices (INDEX_TOPK_OP; k 512, valid_length = kv_len) -> [1, 1, Sq, 512] uint32 (descending
        score, -inf -> 0xFFFFFFFF tail) -> all_gather over axis 1 -> [1, 1, W, 512], replicated over TP;
        INDEXER_TOPK_LOCAL=on (P.8, ``local``, set by the all-device model): no gather, the chip keeps its own
        [1, 1, Sq, 512] rows (the sparse attention reads exactly those)

ATTN_SP32=on (P.10, ``full_rows``; tt/model.py): attn_norm [1, 1, Sq, H] and q_resid [1, 1, Sq, q_lora] are already
the chip's query rows: w = ONE local matmul with weights_proj replicated (whole K in fp32 DEST, written bf16; no TP
sum), q_resid read as it is (no mesh_partition).

The key buffer the ring gathers into ([1, 1, T, 128], T = the cache's compressed capacity) is allocated once per
cache capacity (``setup``). No host work in ``__call__``: the per-chunk inputs are integers (start) and device
tensors. Ties: the scores are bf16 (topk_large_indices is bf16-only), so near ties flip where the reference's fp32
scores do not (plan.md "Accuracy notes", K-42).
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.demos.common.bringup.testing import profiler

from . import ccl, chunk_scalars, cores, index_keys
from . import mm_configs as mm
from . import store_api
from .ccl import dealloc
from .common import DRAM, SP_AXIS, TP_AXIS, attn_compute_config, cast, dense_dtype, gemm_dtype, gemm_input, tp_sum
from .cores import from_torch, max_grid, mm_cores, sub_cores, sub_cores_tiled, to_rm
from .rope import RopeTable, deinterleave_perm, indexer_glue, rope_chain, rope_chains, rope_heads, rope_stock
from .settings import settings

# INDEX_K_FORMAT -> the dtype the ring scores the index keys in (and its gathered-key buffer's)
INDEX_K_DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
Q_CHUNK, K_CHUNK = 64, 32  # score work unit: k 32 is the fork's fidelity-honouring head reduction (K-13 / K-14)


def lowbit_host() -> bool:
    """LOWBIT_HOST=on (P.12): the low-bit writes' host time cut (bfp_round compact into persistent buffers here; the
    window blocks in one compact call in tt/attention.py)."""
    return settings.get("LOWBIT_HOST") == "on"


class Kept:
    """A persistent tensor held by a ChunkMemo slot (tt/sparse_attention.py): the memo frees ttnn.Tensor values when
    it drops a slot, not this wrapper's."""

    __slots__ = ("t",)

    def __init__(self, t: ttnn.Tensor):
        self.t = t


def topk_local() -> bool:
    """INDEXER_TOPK_LOCAL=on (P.8): the all-device model's indexers keep each chip's own top-k rows (no TP gather)."""
    return settings.get("INDEXER_TOPK_LOCAL") == "on"


def topk_large_indices(x: ttnn.Tensor, **kw) -> ttnn.Tensor:
    """INDEX_TOPK_OP (DS41-151): fork = ttnn.bringup.topk_large_indices (K' 512 split body), stock = the original."""
    op = (
        ttnn.bringup.topk_large_indices
        if settings.get("INDEX_TOPK_OP") == "fork"
        else ttnn.experimental.topk_large_indices
    )
    return op(x, sub_core_grids=mm_cores(x), **kw)  # FIX.15: a fork: the matmul cap (MAX_WORKER_CORES), None elsewhere


# PB.BM (OWNER 2026-11-21, INDEXER_BLOCK_SELECT): the index top-k by block-max pre-selection, EXACT. Per query: the
# max of each block of BSEL_BLOCK consecutive keys (the score op's writer writes the max of every SCORE_BLOCK keys,
# block_max_out; ttnn.bringup.block_max_bf16 folds BSEL_BLOCK / SCORE_BLOCK of them into bf16), the top-512 blocks by
# max, their keys' scores (ttnn.bringup.block_gather), the top-512 of those, back to key ids (ttnn.bringup.block_keys).
# The top-512 keys always lie in the top-512 blocks by max (a key outside them would have 512 blocks each holding a key
# >= it): the same SET as the plain top-k up to ties at the 512th value (which the plain op leaves undefined too).
SCORE_BLOCK = 8  # the score writer's block (block_max_out needs block_keys <= 8)
BSEL_BLOCK = 32  # the pre-selection's block (PB.BM probe at 1M: 32 -> 1.03 ms vs 8 -> 1.62 vs plain 3.22)
_BSEL_FORCE = [None]  # runtime.compile: True = the block path whatever the length (both paths' programs warmed)
BSEL_CHECK = [None]  # tests: a callable (indexer, scores, block top-k, keys' valid length) after every block top-k


def block_select_on() -> bool:
    """INDEXER_BLOCK_SELECT=on (call-time, PB.BM)."""
    return settings.get("INDEXER_BLOCK_SELECT") == "on"


def bmax_compute_on() -> bool:
    """INDEXER_BMAX_COMPUTE=on (call-time, PB.FBM): the block path's 32-key block maxes made on the score op's compute
    kernel (a row reduce of each score tile, ring_indexer_score_dsa block_max_compute: a strip-major bf16 tensor) and
    transposed by ttnn.bringup.block_max_bf16(strip_major=True); off = PB.BM's writer-core 8-key fp32 maxes + the fold.
    """
    return settings.get("INDEXER_BMAX_COMPUTE") == "on"


class force_block_select:
    """Context: every eligible indexer call takes the block path (``True``) or the plain one (``False``) whatever its
    length (runtime.compile warms both paths' programs: they depend on shapes only)."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.prev = _BSEL_FORCE[0]
        _BSEL_FORCE[0] = self.value

    def __exit__(self, *a):
        _BSEL_FORCE[0] = self.prev


def bsel_blocks(t: int) -> int:
    """The block-max row's width a capacity of ``t`` keys: blocks of BSEL_BLOCK (the score writer's SCORE_BLOCK maxes
    padded to whole 16-byte bf16 runs after the fold)."""
    return -(-(t // SCORE_BLOCK) // 128) * 128 // (BSEL_BLOCK // SCORE_BLOCK)


def use_block_select(ix, kv_len: int, t: int) -> bool:
    """Whether this call (its key count ``kv_len``, capacity ``t``) takes the block path: switch on, a plain TtIndexer
    with room for the pre-selection, and kv_len >= INDEXER_BLOCK_SELECT_MIN keys (a host decision on the chunk's
    length: both paths' programs depend on shapes only and runtime.compile warms both, so neither is built on the
    request path)."""
    if not block_select_on() or not getattr(ix, "bsel_ok", False) or bsel_blocks(t) < ix.topk:
        return False
    if _BSEL_FORCE[0] is not None:
        return bool(_BSEL_FORCE[0])
    return int(kv_len) >= bsel_min()


# MB.8 (from PB.FBM): INDEXER_BLOCK_SELECT_MIN "auto" = each block-max path's measured wall crossover in keys at the
# 8x4 5120 chunk: INDEXER_BMAX_COMPUTE on (the compute kernel's maxes, MB.8: pooled block - plain wall +0.35 ms at
# 199168 keys, -0.16 at 264704) / off (PB.BM's writer maxes, MB.7)
BSEL_MIN_AUTO = {"on": 262144, "off": 262144}


def bsel_min() -> int:
    """The block path's smallest key count (setting INDEXER_BLOCK_SELECT_MIN; auto: BSEL_MIN_AUTO by
    INDEXER_BMAX_COMPUTE)."""
    v = settings.get("INDEXER_BLOCK_SELECT_MIN")
    if str(v) == "auto":
        return BSEL_MIN_AUTO[settings.get("INDEXER_BMAX_COMPUTE")]
    return int(v)


def _upload(mesh, t, dtype, layout=ttnn.TILE_LAYOUT, dims=None):
    return from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=DRAM,
        mesh_mapper=(
            ttnn.ReplicateTensorToMesh(mesh)
            if dims is None
            else ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=dims)
        ),
    )


def zone_ix_trace_on() -> bool:
    """pone perf-trace trace B (audit_trace.md §15.1 step 1; PONE_P_TRACE_ZONE_IX=1, default off until its device check): the candidate
    source (layer 20) and re-index (24-36) indexers, which run on zone chunks only, take the trace-safe metadata form too (score start /
    kv_len and the top-k valid lengths as chunk scalars), on their INDEXER_GLUE=on path (the only one without kv_len-shaped ops).
    """
    return os.environ.get("PONE_P_TRACE_ZONE_IX", "0") == "1"


def _zone_cs(mesh, glue: bool):
    """the chunk scalars for a candidate / re-index indexer (``zone_ix_trace_on`` and INDEXER_GLUE=on), else None (host scalars)"""
    return chunk_scalars.instance(mesh) if glue and zone_ix_trace_on() else None


def share_kbuf_on() -> bool:
    """PONE_P_SHARE_KBUF=1 (tail 12-04, the B=16 DRAM blocker g4i2; default off): a sibling chunk size's indexer (pone M1, PONE_P_SIZES)
    uses the main model's ring gathered-key buffers instead of its own. ``_kbuf`` is capacity T -> [1, 1, T, hd] bfp8, replicated, T the
    slot's whole compressed capacity (1M / ratio), so it does not shrink with the chunk: at 1M the 8 indexers hold 110 MiB a bank, which
    the 1024 lane allocated a second time (g4i2 [M]: the lane 188.4 MiB a bank). Safe to share: ring_indexer_score_dsa's ``k`` is the
    all-gather's scratch output (each call gathers the remote SP shards of every slab up to kv_len; its reader takes the local shard
    from k_local), nothing in it outlives the op, Indexer.scores is its only reader, and P runs one chunk at a time on CQ0: a trace of
    either size bakes the same address and finds nothing of the other size's there that it reads."""
    return os.environ.get("PONE_P_SHARE_KBUF", "0") == "1"


def share_kbuf(ix, main) -> None:
    """PONE_P_SHARE_KBUF=1: the sibling-size indexer ``ix`` takes ``main``'s (the main model's indexer of the same layer) capacity ->
    gathered-key buffer dict by reference; whichever size sets a capacity up first allocates it (``setup``), the other reuses it. Refuses
    indexers whose buffers would differ (kind, key width / dtype, ratio, SP, mesh)."""
    assert main is not None, "PONE_P_SHARE_KBUF: the main model has no indexer at this layer"
    mine = (type(ix).__name__, ix.hd, str(ix.k_dtype), ix.ratio, ix.sp, id(ix.mesh))
    theirs = (type(main).__name__, main.hd, str(main.k_dtype), main.ratio, main.sp, id(main.mesh))
    assert mine == theirs, f"PONE_P_SHARE_KBUF: the indexers' key buffers differ: {mine} vs the main model's {theirs}"
    ix._kbuf = main._kbuf
    ix.kbuf_shared = True


class TtIndexer:
    """indexer step of one index-source layer that owns its index keys (enc_source). ``setup(cache)`` once per
    served index-key cache capacity (load time), then ``__call__(x, qr, start, cache)`` per chunk: attn_norm
    [1, 1, W, H/TP] fp32 + q_resid [1, 1, W, q_lora] fp32 -> top-k [1, 1, W, topk] uint32 ROW_MAJOR (key
    positions; 0xFFFFFFFF = none), row-split, replicated over TP; with ``local`` (INDEXER_TOPK_LOCAL=on, P.8: the
    all-device model sets it; component harnesses keep the gathered layout) [1, 1, Sq, topk], the chip's own query
    rows. Does not consume its inputs."""

    def __init__(
        self, mesh, w: dict[str, torch.Tensor], cfg, ratio: int, rope: RopeTable, chunk: int, full_rows: bool = False
    ):
        from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl

        # ATTN_SP32=on (P.10, ``full_rows``): attn_norm [1, 1, Sq, H] and q_resid [1, 1, Sq, q_lora] are the chip's own
        # query rows: weights_proj replicated, the gates one local matmul (no TP sum), q_resid used as it is
        self.full_rows = full_rows

        self.mesh, self.rope, self.ratio, self.chunk = mesh, rope, ratio, chunk
        self.sp, self.tp = mesh.shape[SP_AXIS], mesh.shape[TP_AXIS]
        self.nh, self.hd, self.rd, self.topk = cfg.index_heads, cfg.index_dim, cfg.rope_dim, cfg.index_topk
        assert ratio in (2, 4) or ratio == 1, ratio
        assert self.sp > 1, "the ring score needs an SP axis of at least 2 chips"
        self.w_rows = chunk // self.sp  # W: query tokens per SP row per chunk
        assert self.w_rows % (32 * self.tp) == 0, (chunk, self.sp, self.tp)
        self.sq = self.w_rows // self.tp  # query rows per chip
        # the served index keys' block-cyclic stripe (query tokens per SP row of the chunk that WROTE them): this
        # chunk's W, except in the decoder tail (DECODER_SKIP=replay128, P.31: tt/model.py sets the main chunk's W),
        # whose queries then go to the score as natural blocks of their own W (fork option natural_query_rows)
        self.key_rows = self.w_rows
        assert (self.w_rows // ratio) % 32 == 0, f"W / ratio = {self.w_rows // ratio} compressed rows not tile-aligned"
        assert chunk // ratio >= self.topk, f"a chunk's {chunk // ratio} keys < topk {self.topk} (valid_length >= k)"
        assert rope.half * 2 == self.rd, (rope.half, self.rd)
        self.ckc = attn_compute_config(mesh)  # weights_proj, wq_b: ATTN_FIDELITY (P.7)
        # wq_b [nh * hd, q_lora] -> W^T [q_lora, nh * hd], every head's rope rows de-interleaved; replicated
        # ROPE_IMPL=on (P.17): checkpoint order (the stock rope reads interleaved pairs)
        self.stock = rope.stock
        perm = torch.arange(self.hd) if self.stock else deinterleave_perm(self.hd, self.rd)
        wq = w["wq_b"].float()
        q_lora = wq.shape[1]
        wq = wq.view(self.nh, self.hd, q_lora)[:, perm, :].reshape(self.nh * self.hd, q_lora)
        wq_t = wq.t().contiguous()
        assert torch.equal(wq_t.bfloat16().float(), wq_t), "wq_b must be bf16-exact (e4m3 x 2^k)"
        # DENSE_WEIGHTS (P.13): bf16 (exact fp8 values) or bfloat8_b (the checkpoint's 8-bit width). weights_proj is
        # bf16 in the checkpoint: it stays bf16 (rule 7)
        from . import (
            weight_share as WS,  # (pone M1: sibling models of other chunk sizes reuse these, tt/weight_share.py)
        )

        self.wq_b = WS.site(
            mesh,
            "TtIndexer.wq_b",
            wq_t.shape,
            None,
            lambda: _upload(mesh, wq_t.reshape(1, 1, q_lora, -1), dense_dtype(wq_t, "indexer.wq_b")),
        )
        # weights_proj [nh, H] scaled by hd^-0.5 nh^-0.5 (a power of two: exact) -> W^T [H, nh], K rows split over TP
        scale = self.hd**-0.5 * self.nh**-0.5
        wp = w["weights_proj"].float() * scale
        assert torch.equal(wp.bfloat16().float(), wp), "weights_proj x scale must stay bf16-exact"
        hidden = wp.shape[1]
        assert hidden % (32 * self.tp) == 0, (hidden, self.tp)
        dims = (None, 2) if TP_AXIS == 1 else (2, None)
        if full_rows:
            dims = None  # replicated
        self.wproj = WS.site(
            mesh,
            "TtIndexer.wproj",
            wp.shape,
            dims,
            lambda: _upload(mesh, wp.t().reshape(1, 1, hidden, self.nh), ttnn.bfloat16, dims=dims),
        )
        self.ccl = get_tt_ccl(mesh)
        # pone perf-trace Blocker 3 (PONE_P_TRACE=1, default off): a FIXED all-gather semaphore pair of this call site
        # (load time, on the CCL's sub-device cores) instead of the CCL's A/B cycle, which a trace freezes in its
        # capture-time order (two consecutive calls across a replay boundary could then share a pair). Consecutive uses
        # of one site are a whole chunk apart. relpf/pone/audit_trace.md section 3.
        self._ag_fixed = None
        if os.environ.get("PONE_P_TRACE", "0") == "1":
            crs = self.ccl.sub_device_crs
            self._ag_fixed = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]
        # pone perf-trace Blocker 2 (PONE_P_TRACE=1): the score's start / kv_len and the top-k's valid length as device
        # scalars (tt/chunk_scalars.py, declared per capacity in ``setup``: load time). Plain TtIndexer only (the
        # source layers 2 / 8 / 14 of trace A); the candidate / re-index subclasses (the tail) keep the host values unless
        # PONE_P_TRACE_ZONE_IX=1 (trace B, their glue path: _zone_cs in their __init__).
        self._cs = chunk_scalars.instance(mesh) if type(self) is TtIndexer else None
        self._vl = None  # (the call's kv_len tensor, its block count tensor or None): scores -> topk_of
        self.topology = ttnn.Topology.Linear  # FABRIC_2D: no wrap assumed on the SP axis (every box)
        self.num_links = 2 if mesh.arch() == ttnn.Arch.BLACKHOLE else 1
        # the q work unit divides the chip's query rows (indexer_score: whole q chunks): 64 at the seed's 1280 rows,
        # 32 at 8x4's 160 (5 tiles; DS41-117)
        q_chunk = max(q for q in range(32, min(Q_CHUNK, self.sq) + 1, 32) if self.sq % q == 0)
        mg = max_grid(mesh)  # FIX.15 (MAX_WORKER_CORES): the score and its all-gather workers on the capped grid
        self.score_cfg = ttnn.bringup.IndexerScoreProgramConfig(
            q_chunk_size=q_chunk,
            k_chunk_size=K_CHUNK,
            head_group_size=0,
            max_grid_x=0 if mg is None else mg.x,
            max_grid_y=0 if mg is None else mg.y,
        )
        self.score_ckc = attn_compute_config(mesh)  # the ring score: ATTN_FIDELITY (P.7)
        self._kbuf = {}  # compressed capacity T -> the ring's persistent gathered-key buffer [1, 1, T, hd]
        self.glue = indexer_glue()  # INDEXER_GLUE=on (P.16)
        self._memo = None  # (tt/sparse_attention.ChunkMemo, KV source layer): ``share``
        self.local = False  # INDEXER_TOPK_LOCAL=on (P.8): the top-k not gathered over TP (tt/model.py sets it)
        # INDEX_K_FORMAT / INDEX_Q_FORMAT=bfp4 (DS41-150): keys and query rounded to bfloat4_b before the score;
        # INDEX_K_FORMAT=bfp8 (P.40): the keys rounded to bfloat8_b instead (bfp_round, nearest even), the ring's key
        # buffer bfloat8_b; bf16: no rounding step
        self.k_dtype = INDEX_K_DTYPES[settings.get("INDEX_K_FORMAT")]
        self.q_bfp4 = settings.get("INDEX_Q_FORMAT") == "bfp4"
        self.prepared = settings.get("CKV_BFP4_PREPARED") == "on"  # P.7: bfp_round built once, addresses patched
        # LOWBIT_HOST=on (P.12): bfp_round compact (no per-core runtime args) into this layer's own output buffers
        self.lowbit_host = lowbit_host()
        self._rounded = {}  # (what, shape) -> the persistent bfp_round output (LOWBIT_HOST=on)
        # PB.BM (INDEXER_BLOCK_SELECT): the block path's persistent buffers a capacity (setup); plain indexers only (the
        # candidate source's block maxes are pinned, the re-index layers' scores biased: neither is eligible)
        self.bsel_ok = type(self) is TtIndexer
        # capacity T -> {"bm8": the writer's block max fp32 [1, 1, Sq, NB8] (INDEXER_BMAX_COMPUTE=off), "strip": the
        # compute kernel's strip-major bf16 [1, 1, Sq / 32 x NB / 8, 256] (on), "bm": bf16 [1, 1, Sq, NB], "gath": gathered}
        self._bsel = {}

    def share(self, memo, kv_src: int | None) -> None:
        """INDEXER_GLUE=on (P.16): the chunk's ChunkMemo and this layer's KV source (the tiled index keys are made once
        per (source, start, cache version)); ``share(None, None)``: every call tiles its own."""
        self._memo = (memo, kv_src) if memo is not None else None

    # ------------------------------------------------------------------ load time
    def setup(self, cache) -> None:
        """The ring's gathered-key buffer for this cache's capacity (allocated once per capacity)."""
        t = self._capacity(cache)
        if t in self._kbuf and getattr(self, "kbuf_shared", False):  # (PONE_P_SHARE_KBUF: the other size's buffer)
            kb = self._kbuf[t]
            assert tuple(kb.shape)[-2:] == (t, self.hd) and kb.dtype == self.k_dtype, (
                f"PONE_P_SHARE_KBUF: the shared key buffer of capacity {t} is {tuple(kb.shape)} {kb.dtype}, "
                f"this indexer needs [.., {t}, {self.hd}] {self.k_dtype}"
            )
        if t not in self._kbuf:
            self._kbuf[t] = from_torch(
                torch.zeros(1, 1, t, self.hd),
                dtype=self.k_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        if self.bsel_ok and block_select_on() and bsel_blocks(t) >= self.topk:
            self.bsel_buffers(t)  # (PB.BM: at load; a later switch on allocates at its first call)
        if self._cs is not None:  # PONE_P_TRACE=1: this capacity's device scalars (load time, before any capture)
            r = self.ratio
            self._cs.declare(("ix_start", r), chunk_scalars.ix_start_rows(r))
            self._cs.declare(("ix_kvlen", r, t, self.chunk), chunk_scalars.ix_kv_len(r, t, self.chunk))
            self._cs.declare(
                ("ix_nblk", r, t, self.chunk, BSEL_BLOCK), chunk_scalars.ix_bsel_blocks(r, t, self.chunk, BSEL_BLOCK)
            )

    def _meta(self, start: int, t: int) -> dict | None:
        """PONE_P_TRACE=1: the score's metadata form (chunk_start_idx_tensor = start / r, valid_end_tensor = kv_len, key
        rows: the trace-safe natural_query_blocks path of the fork) when the chunk scalars hold this chunk; sets
        ``_vl`` for topk_of. None: the host-scalar call (off, a start not a multiple of 32 r, or a subclass)."""
        self._vl = None
        cs = self._cs
        if cs is None or start % (32 * self.ratio) or not cs.has(("ix_kvlen", self.ratio, t, self.chunk)):
            return None
        assert (
            cs.ctx is not None and cs.ctx["start"] == start and cs.ctx["chunk"] == self.chunk
        ), f"indexer at {start}: the chunk scalars hold {cs.ctx} (ChunkScalars.begin_chunk before the chunk)"
        kvl = cs.scalar(("ix_kvlen", self.ratio, t, self.chunk))
        self._vl = (kvl, cs.scalar(("ix_nblk", self.ratio, t, self.chunk, BSEL_BLOCK)))
        return dict(chunk_start_idx_tensor=cs.scalar(("ix_start", self.ratio)), valid_end_tensor=kvl)

    def bsel_buffers(self, t: int):
        """PB.BM: the block path's buffers for capacity ``t`` (setup at load; a buffer the other INDEXER_BMAX_COMPUTE
        side needs at its first call): (the score op's block_max_out for the current side, bf16 maxes [1, 1, Sq, NB],
        gathered scores)."""
        hit = self._bsel.get(t)
        nb = bsel_blocks(t)
        sq = self.sq
        alloc = lambda shape, dt: ttnn.allocate_tensor_on_device(  # noqa: E731
            ttnn.Shape(shape), dt, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
        )
        if hit is None:
            hit = self._bsel[t] = {
                "bm": alloc([1, 1, sq, nb], ttnn.bfloat16),
                "gath": alloc([1, 1, sq, self.topk * BSEL_BLOCK], ttnn.bfloat16),
            }
        cmax = bmax_compute_on()
        key = "strip" if cmax else "bm8"
        if key not in hit:
            if (
                cmax
            ):  # PB.FBM: the score op's compute-kernel maxes, strip-major (a block's 32 row maxes: 64 B), 512 B pages
                assert sq % 32 == 0 and nb % 8 == 0, (sq, nb)
                hit[key] = alloc([1, 1, sq // 32 * nb // 8, 256], ttnn.bfloat16)
            else:  # (block_max_out: NB8 * 8 >= T; whole 16-byte bf16 runs after the fold)
                hit[key] = ttnn.zeros(
                    [1, 1, sq, nb * (BSEL_BLOCK // SCORE_BLOCK)],
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh,
                    memory_config=DRAM,
                )
        return hit[key], hit["bm"], hit["gath"]

    def bsel_epilogue(self, t: int) -> dict:
        """The score op's block epilogue of the block path (INDEXER_BMAX_COMPUTE: on = the compute kernel's 32-key
        maxes, strip-major bf16; off = the writer's 8-key fp32 maxes)."""
        if bmax_compute_on():
            return dict(block_keys=BSEL_BLOCK, block_max_out=self.bsel_buffers(t)[0], block_max_compute=True)
        return dict(block_keys=SCORE_BLOCK, block_max_out=self.bsel_buffers(t)[0])

    def block_topk(
        self, logits: ttnn.Tensor, t: int, n: int | None = None, n_tensor=None, phase=None, keys_vl=None
    ) -> ttnn.Tensor:
        """PB.BM: the chip's top-k [1, 1, Sq, topk] uint32 of ``logits`` [1, 1, Sq, T] bf16 RM by block-max
        pre-selection, from the block maxes the score op wrote into ``bsel_buffers(t)[0]`` (block_max_out: blocks of
        SCORE_BLOCK, or with INDEXER_BMAX_COMPUTE=on the compute kernel's strip-major BSEL_BLOCK maxes). ``n`` / ``n_tensor``: the valid BSEL_BLOCK blocks (kv_len / BSEL_BLOCK; a runtime value or each
        chip's [1] uint32 on the device). ``phase``: a row move applied to the bf16 block maxes (the glued path's roll
        to the alone chip rows, as its scores were rolled). ``keys_vl``: the plain top-k's valid length (an int or the
        chips' tensor) for BSEL_CHECK only (tests/test_indexer_block_select.py). Every op on the matmul grid
        (max_grid: 11 x 10 on the Galaxy), the compute sub-device of a gather-hide region (tt/gather_hide.py)."""
        src_max, bm, gath = self.bsel_buffers(t)
        mg = max_grid()
        kw = dict(n=int(n)) if n_tensor is None else dict(n_tensor=n_tensor)
        profiler.signpost("indexer_bmax")  # (PB.BM's sections: the fold, the top-k's, the gather)
        if bmax_compute_on():  # PB.FBM: the compute kernel's strip-major maxes -> [Sq, NB] (a transpose)
            ttnn.bringup.block_max_bf16(src_max, strip_major=True, output_tensor=bm, max_grid=mg, **kw)
        else:
            ttnn.bringup.block_max_bf16(src_max, factor=BSEL_BLOCK // SCORE_BLOCK, output_tensor=bm, max_grid=mg, **kw)
        src = bm if phase is None else phase(bm)
        vl = dict(valid_length=int(n)) if n_tensor is None else dict(valid_length_tensor=n_tensor)
        profiler.signpost("indexer_topk")
        ids = topk_large_indices(src, k=self.topk, **vl)  # the top blocks (none: 0xFFFFFFFF)
        if src is not bm:
            dealloc(src)
        profiler.signpost("indexer_gather")
        g = ttnn.bringup.block_gather(logits, ids, block=BSEL_BLOCK, output_tensor=gath, max_grid=mg)
        profiler.signpost("indexer_topk")
        pos = topk_large_indices(g, k=self.topk)  # positions in the gathered row (-inf: 0xFFFFFFFF)
        out = ttnn.bringup.block_keys(pos, ids, block=BSEL_BLOCK, width=int(logits.shape[-1]), max_grid=mg)
        dealloc(pos)
        dealloc(ids)
        if BSEL_CHECK[0] is not None:  # (tests only: the plain top-k of the same scores beside it)
            BSEL_CHECK[0](self, logits, out, n * BSEL_BLOCK if keys_vl is None and n is not None else keys_vl)
        return out

    def _capacity(self, cache) -> int:
        assert cache.ratio == self.ratio and cache.width == self.hd and cache.tp_axis is None, (
            cache.ratio,
            cache.width,
            cache.tp_axis,
        )
        return cache.rows // self.ratio * self.sp

    # ------------------------------------------------------------------ per chunk (device only)
    def _round(self, x: ttnn.Tensor, what: str) -> tuple[ttnn.Tensor, bool]:
        """x bf16 TILE -> (x on the bfloat4_b grid (keys: k_dtype's, bfloat8_b under INDEX_K_FORMAT=bfp8), nearest even; whether that tensor is this layer's persistent
        buffer, which the caller never frees). LOWBIT_HOST=on (P.12): bfp_round compact into the layer's buffer for
        ``what`` (allocated at the first call; each call rewrites all of it, and the layer's next call of the same kind
        comes after every reader of the last one on the queue); off: a new tensor each call (FIX.14's path)."""
        dtype = self.k_dtype if what == "keys" else ttnn.bfloat4_b
        if not self.lowbit_host:
            return (
                ttnn.bringup.bfp_round(x, dtype, memory_config=DRAM, prepared=self.prepared, max_grid=max_grid()),
                False,
            )
        key = (what, tuple(x.shape))
        out = self._rounded.get(key)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)), dtype, ttnn.TILE_LAYOUT, self.mesh, DRAM)
            self._rounded[key] = out
        return ttnn.bringup.bfp_round(x, out=out, prepared=self.prepared, compact=True, max_grid=max_grid()), True

    def _keys(self, cache, start: int) -> ttnn.Tensor:
        """The served index-key cache's slab [1, 1, rows / r, hd] bf16 ROW_MAJOR (ND-sharded) -> compressed rows
        [1, 1, rows / r, hd] bf16 TILE (INDEX_K_FORMAT=bfp4 / bfp8: rounded to bfloat4_b / bfloat8_b), interleaved: the ring's k_local
        (block-cyclic layout unchanged). INDEX_K_COPY=bfp8 (P.41): the cache's persistent bfloat8_b copy itself (the
        compressor rounded each chunk's keys into it once; never freed here). INDEX_K_SOURCE=served (P.76): the served
        192-byte rows of [0, the chunk's end) decoded into the source's shared bfloat8_b buffer (tt/index_keys.keys;
        the history usually prefetched at the engram wait; never freed here)."""
        if store_api.key_block_on():  # pone ST2-P3 (INDEX_K_SOURCE=store): the store's block-cyclic key cache, as it is
            assert self.k_dtype == ttnn.bfloat8_b, "INDEX_K_SOURCE=store needs INDEX_K_FORMAT=bfp8"
            return store_api.key_block_view(cache.store_role)
        if getattr(cache, "k_served", False):
            assert self.k_dtype == ttnn.bfloat8_b, "INDEX_K_SOURCE=served needs INDEX_K_FORMAT=bfp8"
            return index_keys.keys(cache, start)
        if cache.k8 is not None:
            assert self.k_dtype == ttnn.bfloat8_b, "INDEX_K_COPY=bfp8 needs INDEX_K_FORMAT=bfp8"
            return cache.k8
        rm = cache.slab.slice_rows(0, cache.crows)
        kt = ttnn.to_layout(rm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(rm))
        dealloc(rm)
        if self.k_dtype == ttnn.bfloat16:
            return kt
        k4, _ = self._round(kt, "keys")
        dealloc(kt)
        return k4

    def _sub(self, t: ttnn.Tensor) -> ttnn.Tensor:
        """This chip's Sq query rows of a row-split, TP-replicated [1, 1, W, n] tensor (ATTN_SP32=on, P.10: ``t``
        itself, already the chip's rows; the caller frees the result only when it is not ``t``)."""
        if self.full_rows and t.shape[-2] == self.sq:
            return t
        if self.tp == 1:
            return ttnn.clone(t, memory_config=DRAM)
        return ttnn.mesh_partition(t, dim=2, cluster_axis=TP_AXIS, memory_config=DRAM)

    def gates(self, x: ttnn.Tensor) -> ttnn.Tensor:
        """attn_norm [1, 1, W, H/TP] fp32 -> the chip's per-head gates [1, 1, Sq, nh] bf16."""
        # INDEXER_GLUE=on (P.16): the partial in the CCL's partial dtype (bf16 under fabric_bf16, as q_a's) and ONE
        # reduce-scatter by row blocks: its block is the chip's Sq query rows (no all_gather, mesh_partition, casts)
        if self.full_rows:  # ATTN_SP32=on (P.10): the chip's rows, the whole sum in fp32 DEST, written bf16
            return mm.linear(
                x,
                self.wproj,
                site="indexer.weights_proj",
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.ckc,
                memory_config=DRAM,
            )
        rs = self.glue and settings.get("HC_TP_SUM") == "gather_add"
        pdt = ccl.partial_dtype(self.mesh) if rs else ttnn.float32
        part = mm.linear(
            x, self.wproj, site="indexer.weights_proj", dtype=pdt, compute_kernel_config=self.ckc, memory_config=DRAM
        )
        sub = ccl.sum_rows(self.mesh, part) if rs else None
        if sub is not None:
            dealloc(part)
            if sub.dtype == ttnn.bfloat16:
                return sub
            out = ttnn.typecast(sub, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(sub))
            dealloc(sub)
            return out
        if part.dtype != ttnn.float32:  # (tp_sum's stock / untiled path sums fp32)
            pf = ttnn.typecast(part, ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores_tiled(part))
            dealloc(part)
            part = pf
        full = tp_sum(self.mesh, part)
        dealloc(part)
        sub = self._sub(full)
        dealloc(full)
        out = ttnn.typecast(sub, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(sub))
        dealloc(sub)
        return out

    def query(self, qr: ttnn.Tensor, start: int) -> ttnn.Tensor:
        """q_resid [1, 1, W, q_lora] fp32 -> the chip's index queries [1, nh, Sq, hd] bf16. ``qr_twin`` (set by the
        caller for this call, NORM_GEMM_DTYPE=on, P.21): qr already as wq_b's bfloat8_b input (q_norm's bfp8_twin)."""
        tw, self.qr_twin = getattr(self, "qr_twin", None), None
        sub = self._sub(qr)
        if tw is not None and sub is qr and tuple(tw.shape) == tuple(qr.shape) and tw.dtype == gemm_dtype():
            qq = tw  # (pinned: the dealloc below leaves it alone)
        else:
            qq = gemm_input(sub)  # GEMM_INPUTS (FIX.7): bfloat8_b, the reference's fp8 act quant of q_resid
        if qq is not sub and sub is not qr:
            dealloc(sub)
        qdt = ttnn.bfloat16 if self.stock else ttnn.float32  # ROPE_IMPL=on: the bf16 heads the stock rope reads
        q = mm.linear(qq, self.wq_b, site="indexer.wq_b", dtype=qdt, compute_kernel_config=self.ckc, memory_config=DRAM)
        if qq is not qr:  # (ATTN_SP32=on: qr itself when it is already the matmul's dtype)
            dealloc(qq)
        if self.stock and rope_chains():
            return self._query_chain(q, start)
        if self.stock:
            return self._query_stock(q, start)
        if self.rope.pairs is not None:
            return self._query_glue(q, start)
        q4 = ttnn.reshape(q, [1, self.sq, self.nh, self.hd], sub_core_grids=sub_cores(q))
        qh = ttnn.permute(q4, (0, 2, 1, 3), memory_config=DRAM)  # [1, nh, Sq, hd]
        dealloc(q)
        cos, sin = self.rope.rows(start, self.chunk, tp_split=True)  # the chip's Sq positions
        qr_ = rope_heads(qh, cos, sin, interleave=True)
        dealloc(qh)
        self.rope.free(cos, sin)  # INDEXER_GLUE=on: the chunk's memoized rows stay
        out = cast(qr_, ttnn.bfloat16)
        if out is not qr_:
            dealloc(qr_)
        return out

    def _query_chain(self, q: ttnn.Tensor, start: int) -> ttnn.Tensor:
        """ROPE_CHAINS=on (P.22): wq_b's bf16 output [1, 1, Sq, nh hd] (consumed) -> the index queries [1, nh, Sq, hd]
        in ONE fork call (tt/rope.rope_chain): each head read straight from wq_b's tile columns, its [.., 64] tail
        roped; INDEX_Q_FORMAT=bfp4: written as bfloat4_b rounded to nearest even (bfp_round's rule, bit for bit; the
        caller's _round is skipped), under LOWBIT_HOST=on into the layer's persistent query buffer
        (``self._q_kept``)."""
        cos, sin = self.rope.rows(start, self.chunk, tp_split=True)  # the chip's Sq positions
        self._q_kept = False
        chain = {"input_heads": self.nh}
        out = None
        if self.q_bfp4:
            chain["output_dtype"] = ttnn.bfloat4_b
            if self.lowbit_host:  # (the buffer _round would have written: same key)
                shape = (1, self.nh, int(q.shape[-2]), self.hd)
                key = ("query", shape)
                out = self._rounded.get(key)
                if out is None:
                    out = ttnn.allocate_tensor_on_device(
                        ttnn.Shape(list(shape)), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, self.mesh, DRAM
                    )
                    self._rounded[key] = out
                self._q_kept = True
        r = rope_chain(q, cos, sin, self.rope.trans, self.hd - self.rd, out=out, **chain)
        self.rope.free(cos, sin)
        dealloc(q)
        return r

    def _query_stock(self, q: ttnn.Tensor, start: int) -> ttnn.Tensor:
        """ROPE_IMPL=on (P.17): wq_b's bf16 output [1, 1, Sq, nh hd] (consumed) -> the index queries [1, nh, Sq, hd]
        bf16: the heads split by nlp_create_q_heads_split, then ONE stock rotary op on the [.., 64] tails with the
        nope prepended (tt/rope.rope_stock, concat_prefix)."""
        qn, qt = ttnn.bringup.nlp_create_q_heads_split(
            q, num_heads=self.nh, split_head_dim=self.hd - self.rd, memory_config=DRAM, max_grid=max_grid()
        )
        dealloc(q)
        cos, sin = self.rope.rows(start, self.chunk, tp_split=True)  # the chip's Sq positions
        out = rope_stock(qt, cos, sin, self.rope.trans, prefix=qn)
        self.rope.free(cos, sin)
        dealloc(qt)
        dealloc(qn)
        return out

    def _query_glue(self, q: ttnn.Tensor, start: int) -> ttnn.Tensor:
        """ATTN_GLUE=on (P.15): wq_b's output [1, 1, Sq, nh hd] fp32 (consumed) -> the index queries [1, nh, Sq, hd]
        bf16, the values of the reshape + permute path bit for bit: the heads split by nlp_create_q_heads_split (a
        data move), RoPE on the [.., 64] tails only, its last ops writing bf16, the interleave a PairPerm matmul on the
        bf16 tail."""
        qn, qt = ttnn.bringup.nlp_create_q_heads_split(
            q, num_heads=self.nh, split_head_dim=self.hd - self.rd, memory_config=DRAM, max_grid=max_grid()
        )
        dealloc(q)
        cos, sin = self.rope.rows(start, self.chunk, tp_split=True)  # the chip's Sq positions
        tb = rope_heads(qt, cos, sin, dtype=ttnn.bfloat16)  # [re | ro] bf16
        dealloc(qt)
        self.rope.free(cos, sin)
        ti = self.rope.pairs(tb, self.rope.pairs.to_inter)
        dealloc(tb)
        nb = ttnn.typecast(qn, ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores_tiled(qn))
        dealloc(qn)
        out = ttnn.concat([nb, ti], dim=-1, memory_config=DRAM, sub_core_grids=sub_cores())
        dealloc(nb)
        dealloc(ti)
        return out

    def scores(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache, **epilogue) -> tuple[ttnn.Tensor, int]:
        """The chip's index scores [1, 1, Sq, T] bf16 ROW_MAJOR (future columns -inf, columns >= kv_len unwritten)
        and kv_len (the written width, a multiple of 32). ``epilogue`` (INDEXER_GLUE=on, P.16): the score op's block
        epilogue options (block_keys, block_bias, block_max_out, block_max_pin), passed through."""
        assert start % 32 == 0, start
        t = self._capacity(cache)
        kbuf = self._kbuf[t]  # setup(cache) at load
        end = start + self.chunk  # the padded window's end; later keys are causally masked for every real query
        kv_len = min(t, -(-(end // self.ratio) // 32) * 32)
        assert kv_len >= self.topk and start < kv_len * self.ratio, (start, kv_len, self.topk)
        w = self.gates(x)
        q = self.query(qr, start)
        q_kept = False  # (LOWBIT_HOST=on: q is the layer's persistent bfp_round buffer, never freed)
        if self.q_bfp4 and q.dtype == ttnn.bfloat4_b:  # ROPE_CHAINS=on (P.22): the rope wrote it rounded
            q_kept = self._q_kept
        elif self.q_bfp4:  # INDEX_Q_FORMAT=bfp4: the roped query on the bfloat4_b grid (nearest even)
            q4, q_kept = self._round(q, "query")
            dealloc(q)
            q = q4
        shared = self._memo is not None
        kkey = (start, id(cache), cache.version)
        k_local = self._memo[0].get(("keys", self._memo[1]), kkey) if shared else None
        if isinstance(k_local, Kept):
            k_local = k_local.t
        # (LOWBIT_HOST=on with INDEX_K_FORMAT=bfp4 / bfp8: the keys are the layer's persistent buffer, never freed; a memo
        # holds it as Kept, which its drop leaves alone; INDEX_K_COPY=bfp8, P.41: the cache's own bfp8 copy, likewise)
        k_kept = (self.lowbit_host and self.k_dtype != ttnn.bfloat16) or cache.k8 is not None
        k_kept = k_kept or getattr(
            cache, "k_served", False
        )  # (P.76: the shared decoded-key buffer; ST2-P3: the store's)
        if k_local is None:
            k_local = self._keys(cache, start)
            if shared:  # INDEXER_GLUE=on (P.16): the re-index layers score the same tiled keys (L24 = L20's)
                self._memo[0].put(("keys", self._memo[1]), kkey, Kept(k_local) if k_kept else k_local)
        meta = self._meta(start, t)  # PONE_P_TRACE=1: the trace-safe metadata form (None: host scalars)
        logits = ttnn.bringup.ring_indexer_score_dsa(
            q,
            kbuf,
            w,
            k_local,
            self._ag_fixed
            if self._ag_fixed is not None
            else self.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
            cluster_axis=SP_AXIS,
            topology=self.topology,
            num_links=self.num_links,
            key_compression_ratio=self.ratio,
            program_config=self.score_cfg,
            compute_kernel_config=self.score_ckc,
            **(meta if meta is not None else dict(chunk_start_idx=start, kv_len=kv_len)),
            seq_subshard_axis=TP_AXIS if self.tp > 1 else None,
            block_cyclic_sp_axis=SP_AXIS,
            block_cyclic_chunk_local=self.key_rows,
            natural_query_blocks=True,
            # (P.31: the queries' own W when the keys were laid out by another chunk; 0 = the same)
            natural_query_rows=0 if self.key_rows == self.w_rows else self.w_rows,
            **epilogue,
        )  # [1, 1, Sq, T] bf16 ROW_MAJOR; future columns -inf, columns >= kv_len unwritten
        for u in (() if q_kept else (q,)) + (w,) + (() if shared or k_kept else (k_local,)):
            dealloc(u)
        return logits, kv_len

    def topk_of(self, logits: ttnn.Tensor, kv_len: int, bsel_t: int | None = None) -> ttnn.Tensor:
        """The 512 best keys per query of the chip's scores -> [1, 1, W, topk] uint32, gathered over TP (``local``:
        the chip's own [1, 1, Sq, topk]). ``bsel_t`` (PB.BM): the capacity whose block maxes the score op wrote: the
        block path."""
        vl, self._vl = self._vl, None  # PONE_P_TRACE=1: the device kv_len / block count of this call (scores)
        if bsel_t is not None:
            if vl is not None:
                local = self.block_topk(logits, bsel_t, n_tensor=vl[1], keys_vl=vl[0])
            else:
                local = self.block_topk(logits, bsel_t, n=kv_len // BSEL_BLOCK, keys_vl=kv_len)
        else:
            profiler.signpost("indexer_topk")  # (PB.BM: the top-k its own section, on and off alike)
            if vl is not None:
                local = topk_large_indices(logits, k=self.topk, valid_length_tensor=vl[0])
            else:
                local = topk_large_indices(logits, k=self.topk, valid_length=kv_len)
        if self.tp == 1 or self.local:
            return local
        out = ccl.all_gather(local, 2, TP_AXIS)  # [1, 1, W, topk]
        dealloc(local)
        return out

    def kv_len_of(self, start: int, t: int) -> int:
        """The scores' written width at ``start`` (scores' kv_len, a multiple of 32)."""
        return min(t, -(-((start + self.chunk) // self.ratio) // 32) * 32)

    def __call__(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache) -> ttnn.Tensor:
        t = self._capacity(cache)
        bsel = use_block_select(self, self.kv_len_of(start, t), t)
        ep = self.bsel_epilogue(t) if bsel else {}
        logits, kv_len = self.scores(x, qr, start, cache, **ep)
        out = self.topk_of(logits, kv_len, t if bsel else None)
        dealloc(logits)
        return out


def _same(a: ttnn.Tensor, b: ttnn.Tensor) -> bool:
    """Whether two tensors share a buffer (a no-op slice / to_layout returns a new wrapper over its input's, K-1)."""
    return a.buffer_address() == b.buffer_address()


BIG = 1.0e30  # the pinned block's score boost: above any real score, finite (0 x BIG = 0 off the pin), bf16-exact


class TtCandidateIndexer(TtIndexer):
    """indexer step of the candidate-source layer (dec_candidate, layer 20: ratio 1, its own index keys). As TtIndexer
    (top 512 over every visible key: layer 20 itself is not restricted to candidates), plus the candidate pool
    (reference/ds41_ref.py:select_candidate_blocks) from the same scores, per chip:

        block score  max over each block of ``block`` (8) key positions: the scores sliced to kv_len, padded with -inf
                     to a multiple of 32 blocks, 8 strided slices (step 8) folded by ttnn.maximum (exact; bf16)
        pin          the block of the query's own (newest) position, (start + r W + c Sq + i) // 8, gets + BIG: fp32
                     integer ops on a load-time row-position column and block-column iota (exact below 2^24), eq,
                     x BIG, added (-inf + 0 stays -inf: entirely future blocks stay out)
        top blocks   topk_large_indices(k = candidate_topk_blocks (2048), the block row padded with -inf to k) ->
                     [1, 1, Sq, 2048] uint32 block ids, descending score, 0xFFFFFFFF = none (-inf: no visible key)

    ``forward`` returns (top-k [1, 1, W, 512] uint32 gathered over TP, candidates [1, 1, Sq, 2048] uint32 of the chip's
    own query rows, not gathered: the dec_reindex layers 24-36 score the same rows of the same chunk). The order
    within a row is free (index sets; ties: bf16 scores, K-42).

    INDEXER_GLUE=on (P.16): the block max and the pin come out of the score op itself (ttnn.bringup
    ring_indexer_score_dsa's block epilogue: block_keys 8, block_max_out = a load-time [1, 1, Sq, ceil32(T / 8)] fp32
    buffer, block_max_pin = +inf at each query's own block), then a bf16 cast (exact) and the same top blocks: the
    same candidate sets as the slices + maximum + pin ops."""

    def __init__(self, mesh, w, cfg, ratio: int, rope: RopeTable, chunk: int, full_rows: bool = False):
        super().__init__(mesh, w, cfg, ratio, rope, chunk, full_rows=full_rows)
        assert ratio == 1, "the candidate pool is over key positions (the candidate source is ratio 1)"
        self._cs = _zone_cs(
            mesh, self.glue
        )  # (trace B §15.1: the zone class's metadata form; None = host scalars as before)
        self.block, self.ctopk = cfg.cand_block, cfg.cand_topk_blocks
        assert 16 <= self.ctopk <= 2048 and self.ctopk % 16 == 0, self.ctopk  # topk_large_indices' k range
        assert 32 % self.block == 0, self.block  # kv_len (a multiple of 32) holds whole blocks
        # position offset of each of the chip's query rows within the chunk: r W + c Sq + i (fp32, exact)
        sp, tp, sq = self.sp, self.tp, self.sq
        rows = (torch.arange(sp).view(sp, 1, 1) * self.w_rows + torch.arange(tp).view(1, tp, 1) * sq) + torch.arange(
            sq
        ).view(1, 1, sq)
        dims = (0, 1) if SP_AXIS == 0 else (1, 0)
        self.row_pos = _upload(mesh, rows.float().reshape(sp, tp, sq, 1), ttnn.float32, dims=dims)  # [1, 1, Sq, 1]
        self._cols = {}  # capacity T -> block-column iota [1, 1, 1, ceil32(T / block)] fp32
        self._bmax = {}  # INDEXER_GLUE=on: capacity T -> the score op's block-max buffer [1, 1, Sq, ceil32(T / 8)] fp32

    def setup(self, cache) -> None:
        super().setup(cache)
        t = self._capacity(cache)
        nb = -(-(t // self.block) // 32) * 32
        if self.glue:
            if self._cs is not None:  # (trace B: the candidate top-k's valid block count kv_len / block, load time)
                self._cs.declare(
                    ("ix_nblk", self.ratio, t, self.chunk, self.block),
                    chunk_scalars.ix_bsel_blocks(self.ratio, t, self.chunk, self.block),
                )
            if t not in self._bmax:  # written by every call's score op (block_max_out), read by the top blocks
                self._bmax[t] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, self.sq, nb]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
                )
            return
        if t not in self._cols:
            self._cols[t] = _upload(self.mesh, torch.arange(nb, dtype=torch.float32).reshape(1, 1, 1, nb), ttnn.float32)

    # pone F-S10 (wire pb5): the short-history candidates (kv_len / 8 < ctopk) took a slice / typecast / pad of width nbv: 5 device
    # programs per history length, built at serve time after rel7's capture. CAND_SHORT_FIXED (default on): the long path's fixed-shape
    # ops (the whole block-max buffer, valid_length = nbv: one program set for every length). topk_large_indices' valid_length below k
    # (the fork documents a short valid prefix as -inf lanes -> 0xFFFFFFFF) is untested in its own suite, so the first short call of the
    # process also runs the padded path and compares the candidate SETS per row (with nbv < k every finite block is selected, so the
    # sets must be equal; the order within a row is free, the consumer masks by membership); a difference -> the padded path for the
    # rest of the process, logged (correct, but programs per length again). _SHORT_OK: None = unchecked, True / False = the verdict.
    _SHORT_OK = [None]

    def _short_fixed(self, bm) -> bool:
        return (
            os.environ.get("DS41_CAND_SHORT_FIXED", "1") == "1"
            and settings.get("INDEX_TOPK_OP") == "fork"
            and TtCandidateIndexer._SHORT_OK[0] is not False
            and int(bm.shape[-1]) >= self.ctopk
        )

    def _check_short(self, bm, nbv: int, out) -> bool:
        """the one-time device check of the fixed-shape short path (see _SHORT_OK): candidate sets per row == the padded path's"""
        ref = self._candidates_padded(bm, nbv)
        sentinel = 0xFFFFFFFF
        ok = True
        for a, b in zip(ttnn.get_device_tensors(out), ttnn.get_device_tensors(ref)):
            x = ttnn.to_torch(a).reshape(-1, self.ctopk).long() & sentinel
            y = ttnn.to_torch(b).reshape(-1, self.ctopk).long() & sentinel
            if not torch.equal(torch.sort(x, dim=-1).values, torch.sort(y, dim=-1).values):
                ok = False
                break
        dealloc(ref)
        TtCandidateIndexer._SHORT_OK[0] = ok
        print(
            f"indexer: CAND_SHORT_FIXED check at {nbv} blocks (< k {self.ctopk}): "
            + (
                "candidate sets equal: the fixed-shape path"
                if ok
                else "SETS DIFFER: the padded path for this process (F-S10 programs per length)"
            )
        )
        return ok

    def _candidates_glue(self, kv_len: int, t: int) -> ttnn.Tensor:
        """INDEXER_GLUE=on (P.16): the candidate pool from the block maxes the score op wrote (its block epilogue:
        max over each block's 8 bf16 scores as fp32, +inf at each query's own block; the old path's pin was +1e30
        in bf16: the same selection) -> bf16 (exact) -> top ctopk blocks of the first kv_len / 8."""
        nbv = kv_len // self.block
        bm = self._bmax[t]
        # (trace B §15.1: with the metadata form on (scores set ``_vl``), the valid block count is the chunk scalar kv_len / block)
        nbt = (  # (getattr: test stand-ins built with object.__new__ have neither, tail's test_fs10_glue_ring)
            self._cs.scalar(("ix_nblk", self.ratio, t, self.chunk, self.block))
            if getattr(self, "_vl", None) is not None
            else None
        )
        if nbv >= self.ctopk or self._short_fixed(bm):
            rm = cores.typecast(bm, ttnn.bfloat16, memory_config=DRAM)
            if nbt is not None:
                out = topk_large_indices(rm, k=self.ctopk, valid_length_tensor=nbt)
            else:
                out = topk_large_indices(rm, k=self.ctopk, valid_length=nbv)
            dealloc(rm)
            from .p_trace_set import capturing

            # (the one-time check reads the device: never inside a capture; the eager chunks before it ran it)
            if (
                nbv < self.ctopk
                and TtCandidateIndexer._SHORT_OK[0] is None
                and not capturing()
                and not self._check_short(bm, nbv, out)
            ):
                dealloc(out)
                return self._candidates_padded(bm, nbv)
            return out
        return self._candidates_padded(bm, nbv)

    def _candidates_padded(self, bm, nbv: int) -> ttnn.Tensor:
        """the short-history path before F-S10: slice the first nbv block maxes, bf16, pad with -inf to ctopk, top ctopk"""
        sl = ttnn.slice(
            bm, [0, 0, 0, 0], [1, 1, self.sq, nbv], memory_config=DRAM, sub_core_grids=sub_cores(bm)
        )  # fewer blocks than k: pad -inf
        rm = cores.typecast(sl, ttnn.bfloat16, memory_config=DRAM)
        if not _same(sl, bm):  # DS41-52: a full-range slice is a wrapper over the persistent buffer
            dealloc(sl)
        padded = ttnn.pad(rm, [(0, 0), (0, 0), (0, 0), (0, self.ctopk - nbv)], value=float("-inf"))
        dealloc(rm)
        out = topk_large_indices(padded, k=self.ctopk)
        dealloc(padded)
        return out

    def candidates_of(self, logits: ttnn.Tensor, kv_len: int, start: int, t: int) -> ttnn.Tensor:
        """The chip's candidate blocks [1, 1, Sq, ctopk] uint32 from its scores (does not consume them)."""
        b = self.block
        nb = -(-(kv_len // b) // 32) * 32  # block columns, tile-aligned
        sq = self.sq
        lg = ttnn.slice(
            logits, [0, 0, 0, 0], [1, 1, sq, kv_len], memory_config=DRAM, sub_core_grids=sub_cores(logits)
        )  # logits itself if kv_len == T
        if nb * b > kv_len:
            padded = ttnn.pad(lg, [(0, 0), (0, 0), (0, 0), (0, nb * b - kv_len)], value=float("-inf"))
            if not _same(lg, logits):  # K-1: a full-range slice returns its input's buffer
                dealloc(lg)
            lg = padded
        acc = None
        for i in range(b):  # block max: column j of slice i = score j b + i
            part = ttnn.slice(
                lg, [0, 0, 0, i], [1, 1, sq, nb * b], [1, 1, 1, b], memory_config=DRAM, sub_core_grids=sub_cores(lg)
            )
            if acc is None:
                acc = part
                continue
            nxt = cores.maximum(acc, part, memory_config=DRAM)
            dealloc(acc)
            dealloc(part)
            acc = nxt
        if not _same(lg, logits):
            dealloc(lg)
        blk = ttnn.to_layout(
            acc, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(acc)
        )  # [1, 1, Sq, nb] bf16
        if not _same(blk, acc):  # K-1
            dealloc(acc)
        # pin: block (start + row offset) // b of every query row
        pos = ttnn.add(self.row_pos, float(start), memory_config=DRAM, sub_core_grids=sub_cores(self.row_pos))
        pin = ttnn.floor(
            ttnn.multiply(pos, 1.0 / b, memory_config=DRAM, sub_core_grids=sub_cores(pos)),
            memory_config=DRAM,
            sub_core_grids=sub_cores(pos),
        )  # b a power of two
        dealloc(pos)
        cols = ttnn.slice(self._cols[t], [0, 0, 0, 0], [1, 1, 1, nb], memory_config=DRAM, sub_core_grids=sub_cores())
        hit = ttnn.eq(  # [1, 1, Sq, nb] 1 at the pinned block (FIX.36: capped, rule 18)
            cols, pin, dtype=ttnn.float32, memory_config=DRAM, sub_core_grids=sub_cores(pin)
        )
        dealloc(pin)
        if not _same(cols, self._cols[t]):  # K-1: never free the load-time iota
            dealloc(cols)
        boost = ttnn.multiply(hit, BIG, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(hit))
        dealloc(hit)
        pinned = ttnn.add(blk, boost, dtype=ttnn.bfloat16, memory_config=DRAM, sub_core_grids=sub_cores(blk))
        for u in (blk, boost):
            dealloc(u)
        rm = to_rm(pinned, memory_config=DRAM)
        if not _same(rm, pinned):
            dealloc(pinned)
        if nb < self.ctopk:  # fewer blocks than k: the rest are none (-inf -> 0xFFFFFFFF)
            padded = ttnn.pad(rm, [(0, 0), (0, 0), (0, 0), (0, self.ctopk - nb)], value=float("-inf"))
            dealloc(rm)
            rm = padded
        out = topk_large_indices(rm, k=self.ctopk)
        dealloc(rm)
        return out

    def forward(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        if self.glue:  # INDEXER_GLUE=on (P.16): the block maxes come out of the score op (fork block epilogue)
            t = self._capacity(cache)
            ep = dict(block_keys=self.block, block_max_out=self._bmax[t], block_max_pin=True)
            logits, kv_len = self.scores(x, qr, start, cache, **ep)
            cands = self._candidates_glue(kv_len, t)
            out = self.topk_of(logits, kv_len)
            dealloc(logits)
            return out, cands
        logits, kv_len = self.scores(x, qr, start, cache)
        cands = self.candidates_of(logits, kv_len, start, self._capacity(cache))
        out = self.topk_of(logits, kv_len)
        dealloc(logits)
        return out, cands

    def __call__(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache) -> ttnn.Tensor:
        out, cands = self.forward(x, qr, start, cache)
        dealloc(cands)
        return out


class TtReindexer(TtIndexer):
    """indexer step of a decoder re-index layer (dec_reindex: 24, 28, 32, 36): its own queries and gates over the KV
    source's (layer 20's) index keys at ratio 1, restricted to the candidate source's pool of the same queries
    (reference/ds41_ref.py:_indexer, ``uses_candidates``: scores outside the query's candidate blocks -> -inf, then the
    512 best). Per chip, the same Sq query rows as the candidate source (natural blocks, any 32-aligned start):

        score    TtIndexer.scores on the KV source's served 4_index_k_r1 cache (ring over axis 0, ratio 1)
        bias     ttnn.scatter of the chip's candidate block ids [1, 1, Sq, 2048] uint32 ROW_MAJOR (layer 20's device
                 pool, any order; 0xFFFFFFFF = none, skipped by scatter as out of range) as 0 into a load-time
                 -inf row [1, 1, Sq, nb] bf16 ROW_MAJOR (bf16: K-4) -> ttnn.repeat_interleave x block (8) ->
                 [1, 1, Sq, kv_len]: 0 on every key of a candidate block, -inf elsewhere (exact)
        mask     scores [:, :kv_len] + bias (ROW_MAJOR bf16: s + 0 = s, s + -inf = -inf; future keys stay -inf)
        top-k    topk_large_indices(k 512) -> all_gather over axis 1 -> [1, 1, W, 512] uint32 (-inf -> 0xFFFFFFFF)

    A query sees at least min(pos + 1, 2047 x 8 + 1) candidate keys, so -inf never fills the 512 where the
    reference would count a masked key (its ``idx < lens`` keeps them) except below 512 visible keys, where both pad.

    INDEXER_GLUE=on (P.16): the bias (the same scatter, then tiled) goes into the score op (ring_indexer_score_dsa's
    block epilogue: block_keys 8, block_bias): its writer writes -inf over every key of a non-candidate block, so the
    scores come out masked (no repeat_interleave, slice or add)."""

    def __init__(self, mesh, w, cfg, ratio: int, rope: RopeTable, chunk: int, full_rows: bool = False):
        super().__init__(mesh, w, cfg, ratio, rope, chunk, full_rows=full_rows)
        assert ratio == 1, "the re-index layers score the candidate source's key positions (ratio 1)"
        self._cs = _zone_cs(
            mesh, self.glue
        )  # (trace B §15.1: the zone class's metadata form; None = host scalars as before)
        self.block, self.ctopk = cfg.cand_block, cfg.cand_topk_blocks
        assert 32 % self.block == 0, self.block  # kv_len (a multiple of 32) holds whole blocks
        self.src = _upload(mesh, torch.zeros(1, 1, self.sq, self.ctopk), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self._neg = {}  # capacity T -> the -inf block row [1, 1, Sq, ceil16(T / block)] bf16 ROW_MAJOR
        self._cbias = {}  # DSV41_RFP2_IDX_BIAS: capacity T -> cand_bias.CandBias

    def setup(self, cache) -> None:
        super().setup(cache)
        t = self._capacity(cache)
        if self.glue and os.environ.get("DSV41_RFP2_IDX_BIAS", "0") == "1":
            # (rf-pstep2: the bias by tt/cand_bias.CandBias's two programs, its own persistent TILE bias instead of the -inf row)
            if t not in self._cbias:
                from .cand_bias import CandBias

                self._cbias[t] = CandBias(self.mesh, self.sq, -(-(t // self.block) // 32) * 32, self.ctopk)
            return
        if t not in self._neg:
            # 32-byte ROW_MAJOR pages; INDEXER_GLUE=on: 64-byte (the score op reads the bias in DRAM-aligned windows)
            al = 32 if self.glue else 16
            nb = -(-(t // self.block) // al) * al
            self._neg[t] = _upload(
                self.mesh, torch.full((1, 1, self.sq, nb), float("-inf")), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )

    def bias_of(self, cands: ttnn.Tensor, kv_len: int, t: int) -> ttnn.Tensor:
        """The chip's candidate bias [1, 1, Sq, kv_len] bf16 ROW_MAJOR (0 on candidate keys, -inf elsewhere)."""
        b, sq = self.block, self.sq
        nb = -(-(kv_len // b) // 16) * 16
        neg = self._neg[t]
        base = ttnn.slice(neg, [0, 0, 0, 0], [1, 1, sq, nb], memory_config=DRAM, sub_core_grids=sub_cores(neg))
        blk = ttnn.scatter(
            base, -1, cands, self.src, memory_config=DRAM, sub_core_grids=sub_cores(base)
        )  # does not write its input
        if not _same(base, neg):  # K-1 / DS41-52: never free the load-time row
            dealloc(base)
        full = ttnn.repeat_interleave(blk, b, dim=-1, memory_config=DRAM)  # [1, 1, Sq, nb b]
        dealloc(blk)
        if nb * b == kv_len:
            return full
        out = ttnn.slice(full, [0, 0, 0, 0], [1, 1, sq, kv_len], memory_config=DRAM, sub_core_grids=sub_cores(full))
        dealloc(full)
        return out

    def __call__(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache, cands: ttnn.Tensor) -> ttnn.Tensor:
        """attn_norm, q_resid as TtIndexer; ``cands`` the candidate source's pool of the chip's Sq query rows
        [1, 1, Sq, 2048] uint32 ROW_MAJOR (read, not consumed) -> top-k [1, 1, W, 512] uint32, gathered over TP."""
        t = self._capacity(cache)
        if self.glue:  # INDEXER_GLUE=on (P.16): the score op applies the block bias itself (fork block epilogue)
            cb = self._cbias.get(t)
            if cb is not None:  # (DSV41_RFP2_IDX_BIAS: the same tensor by two small programs; persistent, not freed)
                bias = cb(cands)
            else:
                brm = ttnn.scatter(
                    self._neg[t], -1, cands, self.src, memory_config=DRAM, sub_core_grids=sub_cores()
                )  # [1, 1, Sq, NB]: 0 / -inf
                bias = ttnn.to_layout(
                    brm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(brm)
                )  # the op reads it by tiles
                dealloc(brm)
            logits, kv_len = self.scores(x, qr, start, cache, block_keys=self.block, block_bias=bias)
            if cb is None:
                dealloc(bias)
            out = self.topk_of(logits, kv_len)
            dealloc(logits)
            return out
        logits, kv_len = self.scores(x, qr, start, cache)
        lg = ttnn.slice(
            logits, [0, 0, 0, 0], [1, 1, self.sq, kv_len], memory_config=DRAM, sub_core_grids=sub_cores(logits)
        )
        bias = self.bias_of(cands, kv_len, t)
        masked = ttnn.add(
            lg, bias, memory_config=DRAM, sub_core_grids=sub_cores(lg)
        )  # ROW_MAJOR bf16 [1, 1, Sq, kv_len]
        if not _same(lg, logits):  # K-1 / DS41-52: a full-range slice is a wrapper over the scores' buffer
            dealloc(lg)
        dealloc(bias)
        dealloc(logits)
        out = self.topk_of(masked, kv_len)
        dealloc(masked)
        return out


def indexer_weights(ck, layer: int) -> dict[str, torch.Tensor]:
    p = f"layers.{layer}.attn.indexer."
    return {
        "wq_b": ck.weight(p + "wq_b.weight", torch.float32),
        "weights_proj": ck.weight(p + "weights_proj.weight", torch.float32),
    }


def build_indexer(
    mesh, ck, cfg, layer: int, max_seq: int, chunk: int, rope: RopeTable | None = None, full_rows: bool = False
) -> TtIndexer:
    """The indexer of an index-source layer (enc_source: own keys; the candidate source, layer 20: TtCandidateIndexer;
    the re-index layers over layer 20's keys and pool: TtReindexer) with its own RoPE table (component tests); the
    assembled model passes the layer's shared table."""
    from .kv import rope_freqs

    rope = rope or RopeTable(mesh, rope_freqs(cfg, layer), max_seq)
    if cfg.is_cand_source(layer):
        cls = TtCandidateIndexer
    elif cfg.uses_candidates(layer):
        cls = TtReindexer
    else:
        cls = TtIndexer
    return cls(mesh, indexer_weights(ck, layer), cfg, cfg.ratio(layer), rope, chunk, full_rows=full_rows)

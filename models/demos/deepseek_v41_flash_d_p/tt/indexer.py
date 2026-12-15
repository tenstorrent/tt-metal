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
query and the keys in the device's own 4-bit format, bfloat4_b, rounded to nearest even by ttnn.bringup.ds41.bfp_round;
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
    score ttnn.bringup.ds41.ring_indexer_score (fork indexer_score: fp32 DEST + HiFi4, k_chunk 32, K-13 / K-14),
        ringing the keys over axis 0, key_compression_ratio 2 (fork option: causal t < (pos + 1) // 2) and
        natural_query_blocks (fork option: queries start + r W + c Sq + i at any tile-aligned start while the keys
        keep the cache's block-cyclic layout) -> [1, 1, Sq, T] bf16 ROW_MAJOR, columns >= kv_len unwritten
    top-k ttnn.bringup.ds41.topk_large_indices (INDEX_TOPK_OP; k 512, valid_length = kv_len) -> [1, 1, Sq, 512] uint32 (descending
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

import torch

import ttnn
from models.demos.common.bringup.testing import profiler

from . import ccl, cores, index_keys
from . import mm_configs as mm
from .ccl import dealloc
from .common import DRAM, SP_AXIS, TP_AXIS, attn_compute_config, dense_dtype, gemm_dtype, gemm_input, tp_sum
from .cores import dm_grid, from_torch, in_region, max_grid, sub_cores, sub_cores_tiled
from .rope import RopeTable, rope_chain
from .settings import settings

# INDEX_K_FORMAT -> the dtype the ring scores the index keys in (and its gathered-key buffer's)
INDEX_K_DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
Q_CHUNK, K_CHUNK = 64, 32  # score work unit: k 32 is the fork's fidelity-honouring head reduction (K-13 / K-14)


def qchunk256() -> int:
    """INDEXER_QCHUNK256 (IQ.1, read per call; DS41-519): the score's q chunk cap where a chip holds 256 query rows
    (128: 110 score cores; 64: the cap before, 88 cores)."""
    return int(settings.get("INDEXER_QCHUNK256"))


def qk_mode() -> str:
    """INDEXER_QK_LOFI (IL.1, read per call): the plain indexers' transposed exact-LoFi ring score ("on": bit-identical
    to the HiFi2 path; "off": the HiFi2 path)."""
    return settings.get("INDEXER_QK_LOFI")


def qk_all_mode() -> str:
    """INDEXER_QK_LOFI_ALL (IL.2, read per call): the candidate source's and the re-index layers' transposed exact-LoFi
    ring score ("on": bit-identical to the HiFi2 path, block maxes and pool included; "off": the HiFi2 path)."""
    return settings.get("INDEXER_QK_LOFI_ALL")


def score_qchunk(sq: int, wide: bool = True, cap: int = Q_CHUNK) -> int:
    """The score's q work unit for ``sq`` query rows a chip: the largest multiple of 32 <= the cap that divides sq
    (indexer_score: whole q chunks; DS41-117), the cap INDEXER_QCHUNK256's at 256 rows (IQ.1) where ``wide`` (the
    indexer kind's QCHUNK256)."""
    cap = qchunk256() if sq == 256 and wide else cap
    return max(q for q in range(32, min(cap, sq) + 1, 32) if sq % q == 0)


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
    """INDEX_TOPK_OP (DS41-151): fork = ttnn.bringup.ds41.topk_large_indices (K' 512 split body), stock = the original."""
    op = (
        ttnn.bringup.ds41.topk_large_indices
        if settings.get("INDEX_TOPK_OP") == "fork"
        else ttnn.experimental.topk_large_indices
    )
    # CC.1 (OWNER 2026-12-03, agent rule 18: only matmuls are capped): no matmul, so the whole grid (sub_cores; inside
    # a gather-hide region the region's compute sub-device). Its tie order follows the core count (DS41-427): the
    # whole grid is one fixed grid outside regions, so the bits are still the same run to run (new reference records
    # bt_cc1_*). A top-k site both inside and outside regions has one program a grid: runtime.compile warms both
    # (warm_topk_grids; whether a region runs at a site is a host decision on runtime data, rule 20)
    out = op(x, sub_core_grids=sub_cores(x), **kw)
    if _TOPK_WARM[0] is not None and max_grid(x) is not None:
        _topk_twin(op, x, kw)
    return out


_TOPK_WARM = [None]  # runtime.compile (warm_topk_grids): the in-region top-k calls whose whole-grid twin is pending


def _topk_twin(op, x: ttnn.Tensor, kw: dict) -> None:
    """Warm-up only: the same top-k's program on the other grid. Outside a region: the region grid's (max_grid's cores)
    now, on the same input; inside one (the whole grid spans both sub-devices, DS41-382): its spec kept, run on zeros
    of that spec when warm_topk_grids ends."""
    if in_region():
        spec = lambda t: (tuple(int(d) for d in t.shape), t.dtype, t.layout, t.memory_config())  # noqa: E731
        _TOPK_WARM[0].append(
            (op, spec(x), {k: (("tensor", spec(v)) if isinstance(v, ttnn.Tensor) else v) for k, v in kw.items()})
        )
        return
    twin = op(x, sub_core_grids=cores.mm_cores(x), **kw)
    ttnn.deallocate(twin)


class warm_topk_grids:
    """``with warm_topk_grids(mesh):`` (runtime.compile) every index top-k also builds its program on the other grid
    (CC.1: the whole grid outside gather-hide regions, the compute sub-device's 11 x 10 inside), so neither is built on
    the request path. A no-op where no cap applies."""

    def __init__(self, mesh):
        self.mesh = mesh

    def __enter__(self):
        self.prev, _TOPK_WARM[0] = _TOPK_WARM[0], []
        return self

    def __exit__(self, *exc):
        pending, _TOPK_WARM[0] = _TOPK_WARM[0], self.prev
        if exc[0] is not None:
            return False
        done = set()
        for op, (shape, dt, lay, mc), kw in pending:
            key = (id(op), shape, dt, lay, str(mc), tuple(sorted((k, str(v)) for k, v in kw.items())))
            if key in done:
                continue
            done.add(key)
            made = []

            def zeros(sp):
                t = ttnn.zeros(list(sp[0]), dtype=sp[1], layout=sp[2], device=self.mesh, memory_config=sp[3])
                made.append(t)
                return t

            x = zeros((shape, dt, lay, mc))
            args = {k: (zeros(v[1]) if isinstance(v, tuple) and v and v[0] == "tensor" else v) for k, v in kw.items()}
            out = op(x, sub_core_grids=sub_cores(x), **args)
            ttnn.deallocate(out)
            for t in made:
                ttnn.deallocate(t)
        return False


# PB.BM (OWNER 2026-11-21, INDEXER_BLOCK_SELECT): the index top-k by block-max pre-selection, EXACT. Per query: the
# max of each block of BSEL_BLOCK consecutive keys (the score op's writer writes the max of every SCORE_BLOCK keys,
# block_max_out; ttnn.bringup.ds41.block_max_bf16 folds BSEL_BLOCK / SCORE_BLOCK of them into bf16), the top-512 blocks by
# max, their keys' scores (ttnn.bringup.ds41.block_gather), the top-512 of those, back to key ids (ttnn.bringup.ds41.block_keys).
# The top-512 keys always lie in the top-512 blocks by max (a key outside them would have 512 blocks each holding a key
# >= it): the same SET as the plain top-k up to ties at the 512th value (which the plain op leaves undefined too).
# IX.4 (INDEXER_BLOCK_TOPK): fbm = the above (PB.FBM's compute-kernel maxes, strip-major, + block_max_bf16); chain =
# main's block maxima (the score op's block_max_output, #68623: [1, 1, Sq, T / 32] bf16) + the same chain; two_level =
# main's block maxima + main's two-level topk_large_indices (block_max_tensor: the top 2048 blocks, then the top-k of
# their keys, one op; the fork runs k 512 at K' 2048).
SCORE_BLOCK = 8  # the score writer's block (block_max_out needs block_keys <= 8)
BSEL_BLOCK = 32  # the pre-selection's block (PB.BM probe at 1M: 32 -> 1.03 ms vs 8 -> 1.62 vs plain 3.22)
_BSEL_FORCE = [None]  # runtime.compile: True = the block path whatever the length (both paths' programs warmed)
BSEL_CHECK = [None]  # tests: a callable (indexer, scores, block top-k, keys' valid length) after every block top-k


_WIDE_CFG = {}  # id(config) -> (config, its ccl_beyond_grid copy)


def score_config(cfg, gathered: bool = False):
    """P1.6d (CORE_CAPS=matmul, agent rule 18 as of owner 2026-12-01: only the matmul cores of a fused op are capped):
    the ring score's program config with the fork option ccl_beyond_grid, so the fused all-gather's worker column
    sits past max_grid (the 12th column of the Galaxy's 12 x 10) and the score's matmul cores keep the whole max_grid
    (11 x 10 = 110 instead of 10 x 10 = 100). ``cfg`` itself where no cap applies (max_grid 0), with CORE_CAPS=op
    (the workers inside max_grid, as before), inside a gather-hide region (column 11 is the gather sub-device's) or
    on a build without the option. The same scores: each is one core's dot products and head sum on any grid.
    ``gathered`` (PB.KR keys_gathered: no all-gather, no worker column; the option changes no core): the wide config
    inside a gather-hide region too (GZ.1's score region: one program in and out of it)."""
    if not cfg.max_grid_x or (in_region() and not gathered) or not hasattr(cfg, "ccl_beyond_grid"):
        return cfg
    hit = _WIDE_CFG.get(id(cfg))
    if hit is None or hit[0] is not cfg:
        wide = ttnn.bringup.ds41.IndexerScoreProgramConfig(
            q_chunk_size=cfg.q_chunk_size,
            k_chunk_size=cfg.k_chunk_size,
            head_group_size=cfg.head_group_size,
            max_grid_x=cfg.max_grid_x,
            max_grid_y=cfg.max_grid_y,
            ccl_beyond_grid=True,
        )
        hit = _WIDE_CFG[id(cfg)] = (cfg, wide)
    return hit[1]


def block_select_on() -> bool:
    """INDEXER_BLOCK_SELECT=on (call-time, PB.BM)."""
    return settings.get("INDEXER_BLOCK_SELECT") == "on"


def block_topk_mode() -> str:
    """INDEXER_BLOCK_TOPK (IX.4): fbm (PB.FBM, the default) / chain / two_level (main's block maxima, #68623)."""
    return settings.get("INDEXER_BLOCK_TOPK")


# main's two-level topk_large_indices (#68623): the physical widths it takes (topk_two_level::min_width / max_width)
TWO_LEVEL_WIDTH = (2048 * 32 + 32, 32 * 2048 * 32)


def two_level_fits(t: int) -> bool:
    """Whether scores of capacity ``t`` keys take main's two-level top-k (whole 32-key blocks, its width range)."""
    return t % BSEL_BLOCK == 0 and TWO_LEVEL_WIDTH[0] <= t <= TWO_LEVEL_WIDTH[1]


def bmax_compute_on() -> bool:
    """INDEXER_BMAX_COMPUTE=on (PB.FBM; its only value since CU.1, which removed PB.BM's writer-core 8-key fp32 maxes +
    the fold): the block path's 32-key block maxes made on the score op's compute kernel (a row reduce of each score
    tile, ring_indexer_score block_max_compute: a strip-major bf16 tensor) and transposed by
    ttnn.bringup.ds41.block_max_bf16(strip_major=True)."""
    return True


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


def use_block_select(ix, kv_len: int, t: int, packed: bool = False) -> bool:
    """Whether this call (its largest key count ``kv_len``, capacity ``t``) takes the block path: switch on, a plain
    TtIndexer with room for the pre-selection, and kv_len >= INDEXER_BLOCK_SELECT_MIN keys (``packed``, the glued
    one-call ring: INDEXER_BLOCK_SELECT_MIN_PACKED) (a host decision on the chunk's length: both paths' programs
    depend on shapes only, so neither is built on the request path)."""
    if not block_select_on() or not getattr(ix, "bsel_ok", False) or bsel_blocks(t) < ix.topk:
        return False
    if _BSEL_FORCE[0] is not None:
        return bool(_BSEL_FORCE[0])
    return int(kv_len) >= bsel_min(packed)


# INDEXER_BLOCK_SELECT_MIN / _MIN_PACKED "auto" (single, packed) by INDEXER_BMAX_COMPUTE on / off. Single: P1.2 (OWNER
# 2026-11-30 Phase 1: the single-request path runs model_bringup's computation) takes model_bringup's MB.8 values
# (262144 either way: the 8x4 5120 chunk's measured wall crossover, pooled block - plain +0.35 ms at 199168 keys, -0.16
# at 264704); this branch's PB.FBM single values were 163840 / 131072 (set INDEXER_BLOCK_SELECT_MIN to one of them for
# the path before P1.2). Packed: PB.FBM's measured crossover of the glued one-call ring (196608; off: never)
BSEL_MIN_AUTO = (262144, 196608)  # (unpacked, packed) under INDEXER_BMAX_COMPUTE=on


def bsel_min(packed: bool = False) -> int:
    """The block path's smallest key count (settings INDEXER_BLOCK_SELECT_MIN / _MIN_PACKED; auto: BSEL_MIN_AUTO)."""
    v = settings.get("INDEXER_BLOCK_SELECT_MIN_PACKED" if packed else "INDEXER_BLOCK_SELECT_MIN")
    if str(v) == "auto":
        return BSEL_MIN_AUTO[1 if packed else 0]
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


class TtIndexer:
    """indexer step of one index-source layer that owns its index keys (enc_source). ``setup(cache)`` once per
    served index-key cache capacity (load time), then ``__call__(x, qr, start, cache)`` per chunk: attn_norm
    [1, 1, W, H/TP] fp32 + q_resid [1, 1, W, q_lora] fp32 -> top-k [1, 1, W, topk] uint32 ROW_MAJOR (key
    positions; 0xFFFFFFFF = none), row-split, replicated over TP; with ``local`` (INDEXER_TOPK_LOCAL=on, P.8: the
    all-device model sets it; component harnesses keep the gathered layout) [1, 1, Sq, topk], the chip's own query
    rows. Does not consume its inputs."""

    # IQ.1 (INDEXER_QCHUNK256): this kind's score takes q chunk 128 at 256 rows a chip (110 score cores; measured
    # -1.21..-1.24 ms a call at 1024000, -0.18 at 131072, bit-identical: tests/perf/test_iq1_qchunk_probe.py)
    QCHUNK256 = True
    # IL.1 (INDEXER_QK_LOFI): this kind's transposed exact-LoFi ring score; the candidate source and the re-index
    # layers take it under INDEXER_QK_LOFI_ALL (IL.2): the switch a kind reads, per call
    QK_SWITCH = "INDEXER_QK_LOFI"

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
        # ROPE_IMPL (P.17): checkpoint order (the stock rope reads interleaved pairs)
        perm = torch.arange(self.hd)
        wq = w["wq_b"].float()
        q_lora = wq.shape[1]
        wq = wq.view(self.nh, self.hd, q_lora)[:, perm, :].reshape(self.nh * self.hd, q_lora)
        wq_t = wq.t().contiguous()
        assert torch.equal(wq_t.bfloat16().float(), wq_t), "wq_b must be bf16-exact (e4m3 x 2^k)"
        # DENSE_WEIGHTS (P.13): bf16 (exact fp8 values) or bfloat8_b (the checkpoint's 8-bit width). weights_proj is
        # bf16 in the checkpoint: it stays bf16 (rule 7)
        self.wq_b = _upload(mesh, wq_t.reshape(1, 1, q_lora, -1), dense_dtype(wq_t, "indexer.wq_b"))
        # weights_proj [nh, H] scaled by hd^-0.5 nh^-0.5 (a power of two: exact) -> W^T [H, nh], K rows split over TP
        scale = self.hd**-0.5 * self.nh**-0.5
        wp = w["weights_proj"].float() * scale
        assert torch.equal(wp.bfloat16().float(), wp), "weights_proj x scale must stay bf16-exact"
        hidden = wp.shape[1]
        assert hidden % (32 * self.tp) == 0, (hidden, self.tp)
        dims = (None, 2) if TP_AXIS == 1 else (2, None)
        if full_rows:
            dims = None  # replicated
        self.wproj = _upload(mesh, wp.t().reshape(1, 1, hidden, self.nh), ttnn.bfloat16, dims=dims)
        self.ccl = get_tt_ccl(mesh)
        self.topology = ttnn.Topology.Linear  # FABRIC_2D: no wrap assumed on the SP axis (every box)
        self.num_links = 2 if mesh.arch() == ttnn.Arch.BLACKHOLE else 1
        # the q work unit divides the chip's query rows (indexer_score: whole q chunks): 64 at the seed's 1280 rows,
        # 32 at 8x4's 160 (5 tiles; DS41-117), INDEXER_QCHUNK256 at 256 (IQ.1: 128, read per call: ``score_cfg``)
        mg = max_grid(mesh)  # rule 18: the score's matmul cores on the capped grid (its workers: score_config)
        self._score_grid = (0, 0) if mg is None else (mg.x, mg.y)
        self._score_cfgs = {}  # q chunk -> its IndexerScoreProgramConfig (built once; score_config keys on the object)
        self.score_cfg_for(score_qchunk(self.sq, self.QCHUNK256))
        # the ring score at ATTN_FIDELITY (P.7); with INDEXER_QK_LOFI=on the op runs its qk matmul alone at LoFi
        # (IL.1: ``score_qk``)
        self.score_ckc = attn_compute_config(mesh)
        self._kbuf = {}  # compressed capacity T -> the ring's persistent gathered-key buffer [1, 1, T, hd]
        self._memo = None  # (tt/sparse_attention.ChunkMemo, KV source layer): ``share``
        self.local = False  # INDEXER_TOPK_LOCAL=on (P.8): the top-k not gathered over TP (tt/model.py sets it)
        # INDEX_K_FORMAT / INDEX_Q_FORMAT=bfp4 (DS41-150): keys and query rounded to bfloat4_b before the score;
        # INDEX_K_FORMAT=bfp8 (P.40): the keys rounded to bfloat8_b instead (bfp_round, nearest even), the ring's key
        # buffer bfloat8_b; bf16: no rounding step
        self.k_dtype = INDEX_K_DTYPES[settings.get("INDEX_K_FORMAT")]
        self.q_bfp4 = settings.get("INDEX_Q_FORMAT") == "bfp4"
        # LOWBIT_HOST=on (P.12): bfp_round compact (no per-core runtime args) into this layer's own output buffers
        self.lowbit_host = lowbit_host()
        self._rounded = {}  # (what, shape) -> the persistent bfp_round output (LOWBIT_HOST=on)
        # PB.BM (INDEXER_BLOCK_SELECT): the block path's persistent buffers a capacity (setup); plain indexers only (the
        # candidate source's block maxes are pinned, the re-index layers' scores biased: neither is eligible)
        self.bsel_ok = type(self) is TtIndexer
        # capacity T -> {"strip": the compute kernel's strip-major bf16 [1, 1, Sq / 32 x NB / 8, 256], "bm": bf16
        # [1, 1, Sq, NB], "gath": gathered}
        self._bsel = {}
        self._bsel_main = {}  # IX.4: capacity T -> main's block maxima [1, 1, Sq, T / 32] bf16 (INDEXER_BLOCK_TOPK)

    def share(self, memo, kv_src: int | None) -> None:
        """INDEXER_GLUE=on (P.16): the chunk's ChunkMemo and this layer's KV source (the tiled index keys are made once
        per (source, start, cache version)); ``share(None, None)``: every call tiles its own."""
        self._memo = (memo, kv_src) if memo is not None else None

    # ------------------------------------------------------------------ load time
    def setup(self, cache) -> None:
        """The ring's gathered-key buffer for this cache's capacity (allocated once per capacity)."""
        t = self._capacity(cache)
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
            if block_topk_mode() != "fbm":
                self.main_maxima(t)  # (IX.4: main's block maxima, likewise)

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
        key = "strip"
        if key not in hit:
            # PB.FBM: the score op's compute-kernel maxes, strip-major (a block's 32 row maxes: 64 B), 512 B pages
            assert sq % 32 == 0 and nb % 8 == 0, (sq, nb)
            hit[key] = alloc([1, 1, sq // 32 * nb // 8, 256], ttnn.bfloat16)
        return hit[key], hit["bm"], hit["gath"]

    def main_maxima(self, t: int) -> ttnn.Tensor:
        """IX.4 (INDEXER_BLOCK_TOPK chain / two_level): the score op's block maxima for capacity ``t``, main's
        block_max_output (#68623) [1, 1, Sq, T / 32] bf16 row-major (setup at load; else at its first call)."""
        hit = self._bsel_main.get(t)
        if hit is None:
            hit = self._bsel_main[t] = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, self.sq, t // BSEL_BLOCK]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh, DRAM
            )
        return hit

    def bsel_epilogue(self, t: int) -> dict:
        """The score op's block epilogue of the block path. INDEXER_BLOCK_TOPK=fbm (PB.FBM): the compute kernel's
        32-key maxes, strip-major bf16 (CU.1 / CU.2 removed the writer's 8-key fp32 maxes + block_max_bf16's fold);
        chain / two_level (IX.4): main's block maxima, block_max_output."""
        if block_topk_mode() != "fbm":
            return dict(block_max_output=self.main_maxima(t))
        return dict(block_keys=BSEL_BLOCK, block_max_out=self.bsel_buffers(t)[0], block_max_compute=True)

    def block_topk(
        self, logits: ttnn.Tensor, t: int, n: int | None = None, n_tensor=None, phase=None, keys_vl=None
    ) -> ttnn.Tensor:
        """PB.BM: the chip's top-k [1, 1, Sq, topk] uint32 of ``logits`` [1, 1, Sq, T] bf16 RM by block-max
        pre-selection, from the block maxes the score op wrote into ``bsel_buffers(t)[0]`` (block_max_out: blocks of
        SCORE_BLOCK, or with INDEXER_BMAX_COMPUTE=on the compute kernel's strip-major BSEL_BLOCK maxes). ``n`` / ``n_tensor``: the valid BSEL_BLOCK blocks (kv_len / BSEL_BLOCK; a runtime value or each
        chip's [1] uint32 on the device). ``phase``: a row move applied to the bf16 block maxes (the glued path's roll
        to the alone chip rows, as its scores were rolled). ``keys_vl``: the plain top-k's valid length (an int or the
        chips' tensor) for BSEL_CHECK only (tests/test_indexer_block_select.py). The block ops (data movement) on
        dm_grid (P1.4: the whole grid; inside a gather-hide region its compute sub-device, tt/gather_hide.py), the two
        top-k on the whole grid too (CC.1: no matmul; sub_cores, the region's grid inside one)."""
        src_max, bm, gath = self.bsel_buffers(t)
        mg = dm_grid()
        kw = dict(n=int(n)) if n_tensor is None else dict(n_tensor=n_tensor)
        mode = block_topk_mode()
        if mode != "fbm":  # IX.4: main's block maxima (block_max_output) are already [Sq, T / 32]
            bm = self.main_maxima(t)
            if mode == "two_level" and phase is None and two_level_fits(t):
                # main's two-level selection (#68623), every search length two-level (cutover 0: the host already
                # chose the block path, use_block_select); the search length is the keys' valid length
                if keys_vl is None:
                    keys_vl = int(n) * BSEL_BLOCK
                vlk = (
                    dict(valid_length_tensor=keys_vl)
                    if isinstance(keys_vl, ttnn.Tensor)
                    else dict(valid_length=int(keys_vl))
                )
                profiler.signpost("indexer_topk")
                out = topk_large_indices(logits, k=self.topk, block_max_tensor=bm, two_level_cutover=0, **vlk)
                if BSEL_CHECK[0] is not None:
                    BSEL_CHECK[0](self, logits, out, keys_vl)
                return out
        else:
            profiler.signpost("indexer_bmax")  # (PB.BM's sections: the fold, the top-k's, the gather)
            # PB.FBM: the compute kernel's strip-major maxes -> [Sq, NB] (a transpose)
            ttnn.bringup.ds41.block_max_bf16(src_max, strip_major=True, output_tensor=bm, max_grid=mg, **kw)
        src = bm if phase is None else phase(bm)
        vl = dict(valid_length=int(n)) if n_tensor is None else dict(valid_length_tensor=n_tensor)
        profiler.signpost("indexer_topk")
        ids = topk_large_indices(src, k=self.topk, **vl)  # the top blocks (none: 0xFFFFFFFF)
        if src is not bm:
            dealloc(src)
        profiler.signpost("indexer_gather")
        g = ttnn.bringup.ds41.block_gather(logits, ids, block=BSEL_BLOCK, output_tensor=gath, max_grid=mg)
        profiler.signpost("indexer_topk")
        pos = topk_large_indices(g, k=self.topk)  # positions in the gathered row (-inf: 0xFFFFFFFF)
        out = ttnn.bringup.ds41.block_keys(pos, ids, block=BSEL_BLOCK, width=int(logits.shape[-1]), max_grid=mg)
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
                ttnn.bringup.ds41.bfp_round(x, dtype, memory_config=DRAM, max_grid=dm_grid()),
                False,
            )
        key = (what, tuple(x.shape))
        out = self._rounded.get(key)
        if out is None:
            out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)), dtype, ttnn.TILE_LAYOUT, self.mesh, DRAM)
            self._rounded[key] = out
        return ttnn.bringup.ds41.bfp_round(x, out=out, compact=True, max_grid=dm_grid()), True

    def _keys(self, cache, start: int) -> ttnn.Tensor:
        """The served index-key cache's slab [1, 1, rows / r, hd] bf16 ROW_MAJOR (ND-sharded) -> compressed rows
        [1, 1, rows / r, hd] bf16 TILE (INDEX_K_FORMAT=bfp4 / bfp8: rounded to bfloat4_b / bfloat8_b), interleaved: the ring's k_local
        (block-cyclic layout unchanged). INDEX_K_COPY=bfp8 (P.41): the cache's persistent bfloat8_b copy itself (the
        compressor rounded each chunk's keys into it once; never freed here). INDEX_K_SOURCE=served (P.76): the served
        192-byte rows of [0, the chunk's end) decoded into the source's shared bfloat8_b buffer (tt/index_keys.keys;
        the history usually prefetched at the engram wait; never freed here)."""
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
        pdt = ccl.partial_dtype(self.mesh)
        part = mm.linear(
            x, self.wproj, site="indexer.weights_proj", dtype=pdt, compute_kernel_config=self.ckc, memory_config=DRAM
        )
        sub = ccl.sum_rows(self.mesh, part)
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
        qdt = ttnn.bfloat16  # ROPE_IMPL=on: the bf16 heads the stock rope reads
        q = mm.linear(qq, self.wq_b, site="indexer.wq_b", dtype=qdt, compute_kernel_config=self.ckc, memory_config=DRAM)
        if qq is not qr:  # (ATTN_SP32=on: qr itself when it is already the matmul's dtype)
            dealloc(qq)
        return self._query_chain(q, start)  # (ROPE_CHAINS=on; the stock / glue / SFPU queries removed in CU.1)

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
        k_kept = k_kept or getattr(cache, "k_served", False)  # (P.76: the shared decoded-key buffer)
        if k_local is None:
            k_local = self._keys(cache, start)
            if shared:  # INDEXER_GLUE=on (P.16): the re-index layers score the same tiled keys (L24 = L20's)
                self._memo[0].put(("keys", self._memo[1]), kkey, Kept(k_local) if k_kept else k_local)
        logits = ttnn.bringup.ds41.ring_indexer_score(
            q,
            kbuf,
            w,
            k_local,
            self.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
            cluster_axis=SP_AXIS,
            topology=self.topology,
            num_links=self.num_links,
            chunk_start_idx=start,
            key_compression_ratio=self.ratio,
            program_config=score_config(self.score_cfg),  # P1.6d: the gather workers past the matmul cap
            compute_kernel_config=self.score_ckc,
            **self.score_qk,  # IL.1: INDEXER_QK_LOFI
            kv_len=kv_len,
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

    def score_cfg_for(self, q_chunk: int):
        """The ring score's program config at ``q_chunk`` (one object a q chunk, kept: score_config's wide copy and
        the program cache see the same config every call)."""
        c = self._score_cfgs.get(q_chunk)
        if c is None:
            c = self._score_cfgs[q_chunk] = ttnn.bringup.ds41.IndexerScoreProgramConfig(
                q_chunk_size=q_chunk,
                k_chunk_size=K_CHUNK,
                head_group_size=0,
                max_grid_x=self._score_grid[0],
                max_grid_y=self._score_grid[1],
            )
        return c

    @property
    def score_qk(self) -> dict:
        """The ring score's IL.1 options at this call (the kind's QK_SWITCH on: INDEXER_QK_LOFI for the plain indexers,
        INDEXER_QK_LOFI_ALL for the candidate source and the re-index layers, IL.2): transposed score tiles with the qk
        matmul at LoFi (exact products: the HiFi2 path's bytes; the writer's block epilogues read the transposed-back
        bf16 tiles' strip as before); {} = the HiFi2 path."""
        mode = qk_mode() if self.QK_SWITCH == "INDEXER_QK_LOFI" else qk_all_mode()
        if mode == "off":
            return {}
        return dict(qk_transposed=True, qk_lofi=True)

    @property
    def score_cfg(self):
        """The score's program config at this call's q chunk (IQ.1: INDEXER_QCHUNK256 read per call at 256 rows)."""
        return self.score_cfg_for(score_qchunk(self.sq, self.QCHUNK256))

    def topk_of(self, logits: ttnn.Tensor, kv_len: int, bsel_t: int | None = None) -> ttnn.Tensor:
        """The 512 best keys per query of the chip's scores -> [1, 1, W, topk] uint32, gathered over TP (``local``:
        the chip's own [1, 1, Sq, topk]). ``bsel_t`` (PB.BM): the capacity whose block maxes the score op wrote: the
        block path."""
        if bsel_t is not None:
            local = self.block_topk(logits, bsel_t, n=kv_len // BSEL_BLOCK, keys_vl=kv_len)
        else:
            profiler.signpost("indexer_topk")  # (PB.BM: the top-k its own section, on and off alike)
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


class _QkAllKind:
    """IL.2 (INDEXER_QK_LOFI_ALL, read per call): the candidate source's and the re-index layers' ring score. on: IL.1's
    transposed exact-LoFi score (QK_SWITCH) at q chunk 128 where a chip holds 256 rows (INDEXER_QCHUNK256's cap; the
    op probe at 131072 / 1024000: -8..-14 % a candidate call, -16..-21 % a re-index call, 0 bytes differ, scores and
    block maxes); off: the HiFi2 score at the old q chunk (32 on the dynamic glued call, 64 on the single path; IQ.1:
    q chunk 128 measured slower there for the candidate source, DS41-521). Every q chunk gives the same bytes."""

    QK_SWITCH = "INDEXER_QK_LOFI_ALL"

    @property
    def QCHUNK256(self) -> bool:  # noqa: N802 (the kind flag TtIndexer.QCHUNK256, per call here)
        return qk_all_mode() == "on"


class TtCandidateIndexer(_QkAllKind, TtIndexer):
    """indexer step of the candidate-source layer (dec_candidate, layer 20: ratio 1, its own index keys). As TtIndexer
    (top 512 over every visible key: layer 20 itself is not restricted to candidates), plus the candidate pool
    (reference/ds41_ref.py:select_candidate_blocks) from the same scores, per chip:

        block score  max over each block of ``block`` (8) key positions, +inf at each query's own (newest) block:
                     INDEXER_GLUE (P.16), the score op itself (ttnn.bringup ring_indexer_score's block epilogue:
                     block_keys 8, block_max_out = a load-time [1, 1, Sq, ceil32(T / 8)] fp32 buffer, block_max_pin),
                     then a bf16 cast (exact)
        top blocks   topk_large_indices(k = candidate_topk_blocks (2048), the block row padded with -inf to k) ->
                     [1, 1, Sq, 2048] uint32 block ids, descending score, 0xFFFFFFFF = none (-inf: no visible key)

    ``forward`` returns (top-k [1, 1, W, 512] uint32 gathered over TP, candidates [1, 1, Sq, 2048] uint32 of the chip's
    own query rows, not gathered: the dec_reindex layers 24-36 score the same rows of the same chunk). The order
    within a row is free (index sets; ties: bf16 scores, K-42)."""

    # IQ.1 / IL.2 (_QkAllKind): q chunk and the qk form per call from INDEXER_QK_LOFI_ALL (off: the old q chunk; its
    # fp32 8-key block-max epilogue made q chunk 128 slower at 1M on the HiFi2 score, 24.25 -> 24.91 ms a call)

    def __init__(self, mesh, w, cfg, ratio: int, rope: RopeTable, chunk: int, full_rows: bool = False):
        super().__init__(mesh, w, cfg, ratio, rope, chunk, full_rows=full_rows)
        assert ratio == 1, "the candidate pool is over key positions (the candidate source is ratio 1)"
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
        self._bmax = (
            {}
        )  # INDEXER_GLUE (P.16): capacity T -> the score op's block-max buffer [1, 1, Sq, ceil32(T / 8)] fp32

    def setup(self, cache) -> None:
        super().setup(cache)
        t = self._capacity(cache)
        nb = -(-(t // self.block) // 32) * 32
        if t not in self._bmax:  # written by every call's score op (block_max_out), read by the top blocks
            # (zeros, PB.7C: a column no call wrote yet is finite: PACKED_GLUED_DYNAMIC's short pool min())
            self._bmax[t] = ttnn.zeros(
                [1, 1, self.sq, nb],
                dtype=ttnn.float32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
            )

    def _candidates_glue(self, kv_len: int, t: int) -> ttnn.Tensor:
        """INDEXER_GLUE=on (P.16): the candidate pool from the block maxes the score op wrote (its block epilogue:
        max over each block's 8 bf16 scores as fp32, +inf at each query's own block; the old path's pin was +1e30
        in bf16: the same selection) -> bf16 (exact) -> top ctopk blocks of the first kv_len / 8."""
        nbv = kv_len // self.block
        bm = self._bmax[t]
        if nbv >= self.ctopk:
            rm = cores.typecast(bm, ttnn.bfloat16, memory_config=DRAM)
            out = topk_large_indices(rm, k=self.ctopk, valid_length=nbv)
            dealloc(rm)
            return out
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

    def forward(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        # INDEXER_GLUE (P.16): the block maxes come out of the score op (fork block epilogue)
        t = self._capacity(cache)
        ep = dict(block_keys=self.block, block_max_out=self._bmax[t], block_max_pin=True)
        logits, kv_len = self.scores(x, qr, start, cache, **ep)
        cands = self._candidates_glue(kv_len, t)
        out = self.topk_of(logits, kv_len)
        dealloc(logits)
        return out, cands

    def __call__(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache) -> ttnn.Tensor:
        out, cands = self.forward(x, qr, start, cache)
        dealloc(cands)
        return out


class TtReindexer(_QkAllKind, TtIndexer):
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

    INDEXER_GLUE=on (P.16): the bias (the same scatter, then tiled) goes into the score op (ring_indexer_score's
    block epilogue: block_keys 8, block_bias): its writer writes -inf over every key of a non-candidate block, so the
    scores come out masked (no repeat_interleave, slice or add)."""

    # IQ.1 / IL.2 (_QkAllKind): q chunk and the qk form per call from INDEXER_QK_LOFI_ALL (off: the old q chunk)

    def __init__(self, mesh, w, cfg, ratio: int, rope: RopeTable, chunk: int, full_rows: bool = False):
        super().__init__(mesh, w, cfg, ratio, rope, chunk, full_rows=full_rows)
        assert ratio == 1, "the re-index layers score the candidate source's key positions (ratio 1)"
        self.block, self.ctopk = cfg.cand_block, cfg.cand_topk_blocks
        assert 32 % self.block == 0, self.block  # kv_len (a multiple of 32) holds whole blocks
        self.src = _upload(mesh, torch.zeros(1, 1, self.sq, self.ctopk), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self._neg = {}  # capacity T -> the -inf block row [1, 1, Sq, ceil16(T / block)] bf16 ROW_MAJOR

    def setup(self, cache) -> None:
        super().setup(cache)
        t = self._capacity(cache)
        if t not in self._neg:
            # INDEXER_GLUE (P.16): 64-byte ROW_MAJOR pages (the score op reads the bias in DRAM-aligned windows)
            nb = -(-(t // self.block) // 32) * 32
            self._neg[t] = _upload(
                self.mesh, torch.full((1, 1, self.sq, nb), float("-inf")), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
            )

    def __call__(self, x: ttnn.Tensor, qr: ttnn.Tensor, start: int, cache, cands: ttnn.Tensor) -> ttnn.Tensor:
        """attn_norm, q_resid as TtIndexer; ``cands`` the candidate source's pool of the chip's Sq query rows
        [1, 1, Sq, 2048] uint32 ROW_MAJOR (read, not consumed) -> top-k [1, 1, W, 512] uint32, gathered over TP."""
        t = self._capacity(cache)
        # INDEXER_GLUE (P.16): the score op applies the block bias itself (fork block epilogue)
        brm = ttnn.scatter(
            self._neg[t], -1, cands, self.src, memory_config=DRAM, sub_core_grids=sub_cores()
        )  # [1, 1, Sq, NB]: 0 / -inf
        bias = ttnn.to_layout(
            brm, ttnn.TILE_LAYOUT, memory_config=DRAM, sub_core_grids=sub_cores(brm)
        )  # the op reads it by tiles
        dealloc(brm)
        logits, kv_len = self.scores(x, qr, start, cache, block_keys=self.block, block_bias=bias)
        dealloc(bias)
        out = self.topk_of(logits, kv_len)
        dealloc(logits)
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

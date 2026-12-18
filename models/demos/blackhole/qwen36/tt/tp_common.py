# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP helpers for Qwen3.5/3.6 on Blackhole (9B single-device + 27B TP=4 / TP=8).

Used only when num_devices > 1. DRAM-sharded matmul cfgs, prefill progcfgs,
mesh shard/replicate, FP8 dequant, HF weight reorder for per-device sharding.
"""
import math
import os

import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.tt_transformers.tt.ccl import tt_all_reduce

# Hardware constants
TILE_SIZE = 32
DRAM_CORES = 8
DRAM_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(DRAM_CORES - 1, 0))})


# Compute kernel configs
COMPUTE_HIFI2 = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=True,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)


# Grid helpers
def prefill_grid_default():
    """BH P150: (8,10); WH: (8,8). y capped at 10 on BH (grid_x=10 breaks matmul)."""
    return (8, 10) if is_blackhole() else (8, 8)


# Max grid COLUMNS a tuned prefill config may use. A Blackhole galaxy reports a 12-wide worker
# grid, but harvested P150s expose only 11, so tuning to 12 would not port. 11 x 10 = 110 cores.
PREFILL_MAX_COLS_PORTABLE = 11

# Longest prefill chunk (rows) tuned for L1: up to it the S-sized activations stay L1-resident and the 2D matmuls take
# one M block per core. Beyond it the activations go to DRAM (`prefill_act_mem`) -- at S=3072 they clash with a matmul's
# static CBs -- and a 2D matmul whose output block would be too big walks M in smaller blocks (`_large_m_blocking`) --
# at S=4096 the MLP w2 CBs alone exceed L1. S <= PREFILL_L1_MAX_SEQ is unchanged.
PREFILL_L1_MAX_SEQ = 2048


def prefill_act_mem(seq_len, l1_cfg=ttnn.L1_MEMORY_CONFIG):
    """Placement of a prefill activation whose size scales with S: `l1_cfg` up to PREFILL_L1_MAX_SEQ rows, else DRAM."""
    return l1_cfg if seq_len <= PREFILL_L1_MAX_SEQ else ttnn.DRAM_MEMORY_CONFIG


def is_2d_mesh(mesh):
    """True on a (rows, tp) mesh with both dims > 1: TP along axis 1, rows (axis 0) replicate or split the sequence."""
    return all(d > 1 for d in tuple(mesh.shape))


def tp_shard_mapper(mesh, dim):
    """Mesh mapper sharding `dim` over the TP axis, replicated over rows on a 2D mesh."""
    if not is_2d_mesh(mesh):
        return ttnn.ShardTensorToMesh(mesh, dim=dim)
    return ttnn.ShardTensor2dMesh(mesh, dims=(None, dim), mesh_shape=tuple(mesh.shape))


def tp_reduce_scatter(partial, mesh, tt_ccl, args, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """Row-parallel output reduce-scatter over the TP axis (prefill).

    1xN: tt_all_reduce (its reduce_scatter branch). 2D mesh: the same reduce_scatter_minimal_async on cluster_axis=1,
    so each row reduce-scatters among its own TP devices and the rows stay independent.

    args.prefill_rs_bf8 (default off): the partial is cast to bfloat8_b before the reduce-scatter (half the fabric bytes)
    and the result is cast back to the partial's dtype in `memory_config`. Numerics change: the partials and the ring's
    running sums are held in bf8, so validate accuracy before enabling."""
    if not getattr(args, "prefill_rs_bf8", False) or partial.dtype == ttnn.bfloat8_b:
        return _tp_reduce_scatter(partial, mesh, tt_ccl, args, dim, memory_config)
    orig = partial.dtype
    p8 = ttnn.typecast(partial, ttnn.bfloat8_b, memory_config=partial.memory_config())
    partial.deallocate(True)
    reduced = _tp_reduce_scatter(p8, mesh, tt_ccl, args, dim, memory_config)  # consumes p8
    out = ttnn.typecast(reduced, orig, memory_config=memory_config)
    reduced.deallocate(True)
    return out


# Workers per link and direction of a 1xN prefill reduce-scatter (tp_reduce_scatter of more than one tile row: the
# MLP-down and attention-wo partials). These reduce-scatters are worker-bound at tt_all_reduce's 2;
# reduce_scatter_minimal_async's own Blackhole default above 1 MB per link is 8. The ring sums a tile's partials in the
# same order whatever the worker split, so the output does not change.
PREFILL_RS_WORKERS_PER_LINK = 8


def _tp_reduce_scatter(partial, mesh, tt_ccl, args, dim, memory_config):
    """tp_reduce_scatter without the bf8 option; consumes `partial`."""
    if not is_2d_mesh(mesh):
        # A partial of at most one tile row (a decode or verify width) keeps tt_all_reduce's workers, so decode and its
        # traces do not change. args.prefill_rs_hparams, when set, takes precedence.
        rs = {} if partial.shape[-2] <= TILE_SIZE else {"num_workers_per_link": PREFILL_RS_WORKERS_PER_LINK}
        # tt_all_reduce takes cluster_axis=0 on 1xN to reach its reduce-scatter branch, but link discovery on that
        # size-1 axis falls back to 1 link (#58659); the TP ring is axis 1, so pass its link count explicitly.
        return tt_all_reduce(
            partial,
            mesh,
            tt_ccl,
            cluster_axis=0,
            dim=dim,
            num_reduce_scatter_links=tt_ccl.get_num_links(1),
            num_all_gather_links=tt_ccl.get_num_links(1),
            topology=args.ccl_topology(),
            memory_config=memory_config,
            **{**rs, **prefill_rs_kwargs(args)},
        )
    # tt_all_reduce wants dims 0 and 1 to be 1
    shape = partial.shape
    if shape[0] != 1 or shape[1] != 1:
        partial = ttnn.reshape(partial, (1, 1, shape[-4] * shape[-3] * shape[-2], shape[-1]))
    if partial.is_sharded():
        partial_sharded = partial
        partial = ttnn.sharded_to_interleaved(partial_sharded, ttnn.L1_MEMORY_CONFIG)
        partial_sharded.deallocate(True)
    rs = prefill_rs_kwargs(args)  # tt_all_reduce defaults when a key is absent
    reduced = ttnn.experimental.reduce_scatter_minimal_async(
        partial,
        persistent_output_buffers=None,
        dim=dim,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(1),
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(1),
        num_links=tt_ccl.get_num_links(1),
        cluster_axis=1,
        memory_config=memory_config,
        intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG,
        topology=args.ccl_topology(),
        chunks_per_sync=rs.get("chunks_per_sync", 10),
        num_workers_per_link=rs.get("num_workers_per_link", 2),
        num_buffers_per_channel=rs.get("num_buffers_per_channel", 2),
    )
    partial.deallocate(True)
    return reduced


# Why TP=8 wants different values (measured at S=2048, 27B, 1x8 Ring):
#   * widest_cols -- `_best_prefill_cols` ranks candidate widths by (out_subblock_w, cols), i.e.
#     subblock first. At TP=8 the halved N makes wide grids yield a small per_core_N and hence a
#     narrow subblock, so that ranking retreats to fewer columns and leaves cores idle. Measured
#     device time is monotonically decreasing in column count instead: attn_wo went 1944us @ 60
#     cores -> 700us @ 110, and mlp_gate 2943us @ 60 -> 1935us @ 110. So take the width.
#   * in0_block_w_divisor -- `min(cap, k_tiles // grid_x)` is a function of the per-device K, which
#     halves. attn_wo/gdn_out go k_tiles 48 -> 24 and `24 // 11 = 2`, but in0_block_w only has to
#     DIVIDE k_tiles, so a larger block is legal and much faster (attn_wo @ 11 cols, from the sweep:
#     bw2 786us, bw4 719us, bw6 700us, bw8 705us).
#
# in0_block_w_cap is L1-BOUND, NOT just a legality bound. in0_block_w sizes the in0 circular
# buffer, and `_wo_proj` / the MLP prefill arm write their OUTPUT to L1 (attention/tp.py:246,
# mlp.py:284) -- so the CBs and a resident L1 output tensor compete for the same 1536 KB. Measured
# on the real model: cap=8 overflows and test_model_tp_long_prefill dies with
#   "Statically allocated circular buffers in program N clash with L1 buffers on core range
#    [0-0 - 10-8]. L1 buffer allocated at 1314560 and static circular buffer region ends at 1372032"
# from attention/tp.py:241. A standalone per-op sweep CANNOT see this: in isolation the only L1
# tenant is the op under test, so it reports a win that the full model has no room for. Any future
# raise of this cap must be validated by test_model_tp_long_prefill, not by the sweep alone.
_PREFILL_TUNING = {
    4: dict(widest_cols=False, in0_block_w_divisor=False, in0_block_w_cap=4),
    8: dict(widest_cols=True, in0_block_w_divisor=True, in0_block_w_cap=4),
}


def prefill_tuning(num_devices):
    """Prefill matmul tuning for this TP; unknown TP falls back to the frozen TP=4 values."""
    return _PREFILL_TUNING.get(num_devices, _PREFILL_TUNING[4])


def _roundup(a, b):
    return b * math.ceil(a / b)


def aliases(a, b):
    """Whether two handles name the same device buffer (a metadata re-view, not a copy).

    Returns True when the address is unavailable, so the caller skips the extra free: that leaks a
    copy at worst and never double-frees an alias."""
    try:
        return a.buffer_address() == b.buffer_address()
    except Exception:  # pragma: no cover
        return True


def free_unless_view(src, out):
    """Free ``src`` after an op that returned ``out`` from it, unless ``out`` is a view of ``src``.

    ttnn.pad that adds no tile (the padding fits in ``src``'s tiles) fills the tile padding in place and returns a view
    of the same buffer. ttnn.deallocate frees a buffer even while a view of it is live, and the next allocations can
    then land on it before ``out`` is read. The owner of ``out`` frees the shared buffer."""
    if not aliases(out, src):
        ttnn.deallocate(src)


def _find_largest_divisor(n, max_div=8):
    for d in range(max_div, 0, -1):
        if n % d == 0:
            return d
    return 1


def _find_grid(n_tiles, target=32):
    max_r, max_c = 8, 8
    possible = [k for k in range(1, max_r * max_c + 1) if n_tiles % k == 0]
    possible.sort(key=lambda x: abs(x - target))
    for cores in possible:
        for rows in range(1, max_r + 1):
            if cores % rows == 0:
                cols = cores // rows
                if cols <= max_c:
                    return rows, cols
    raise ValueError(f"Cannot find grid for {n_tiles} tiles")


# DRAM-sharded config builders
def create_dram_sharded_mem_config(k, n):
    """WIDTH_SHARDED DRAM memory config for a weight matrix [k, n]."""
    padded_n = _roundup(n, TILE_SIZE * DRAM_CORES)
    shard_spec = ttnn.ShardSpec(
        DRAM_GRID,
        (k, padded_n // DRAM_CORES),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        shard_spec,
    )


def create_dram_sharded_matmul_program_config(m, k, n, num_cores=None):
    """DRAM-sharded matmul program config (decode, small M)."""
    m_tiles = math.ceil(m / TILE_SIZE)
    k_tiles = math.ceil(k / TILE_SIZE)
    n_padded = _roundup(n, TILE_SIZE * DRAM_CORES)
    n_tiles = n_padded // TILE_SIZE

    if num_cores is None:
        rows, cols = _find_grid(k_tiles)
        num_cores = rows * cols

    k_tiles_per_core = k_tiles // num_cores
    if k_tiles_per_core == 0:
        k_tiles_per_core = k_tiles
        num_cores = 1
    in0_block_w = _find_largest_divisor(k_tiles_per_core)
    per_core_N = n_tiles // num_cores if n_tiles >= num_cores else 1

    return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=m_tiles,
        per_core_N=per_core_N,
        fused_activation=None,
    )


def create_matmul_1d_decode_progcfg(
    m, k, n, num_cores, fused_activation=None, fp32_acc=True, grid_w=8, max_in0_block_w=8
):
    """Explicit-grid 1D (mcast_in0) decode matmul progcfg on ~`num_cores` cores — small grids beat
    the ~80-core DRAM-sharded grid on the bandwidth-bound skinny decode matmuls. Weight must be interleaved.

    Grid is shaped WIDE-first (cols up to `grid_w`, the device worker-grid width — 11 on BH P150, 8 on
    WH): for a fixed core budget a wide-short grid shortens the in0 multicast column and beats a
    tall-narrow one (~2% on this matmul; see test_mlp_matmul_sweep wide1d_* vs forced1d_*). Default
    grid_w=8 preserves the legacy shaping for callers that don't pass the device width.

    in0_block_w is the largest divisor of k_tiles up to `max_in0_block_w`."""
    cols = min(grid_w, num_cores)
    rows = math.ceil(num_cores / cols)
    m_tiles = math.ceil(m / TILE_SIZE)
    k_tiles = math.ceil(k / TILE_SIZE)
    n_tiles = math.ceil(n / TILE_SIZE)
    # mcast_in0: every core streams the full K, so in0_block_w must divide the full k_tiles.
    per_core_k = _find_largest_divisor(k_tiles, max_in0_block_w)
    per_core_n = math.ceil(n_tiles / (cols * rows))
    cap = 4 if fp32_acc else 8  # fp32_dest_acc caps subblock area at 4
    sub_w = max(i for i in range(1, cap + 1) if per_core_n % i == 0)
    sub_h = max(i for i in range(1, cap + 1) if m_tiles % i == 0 and i * sub_w <= cap)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(cols, rows),
        in0_block_w=per_core_k,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        per_core_M=m_tiles,
        per_core_N=per_core_n,
        fuse_batch=True,
        fused_activation=fused_activation,
        mcast_in0=True,
    )


def matmul_1d_decode(x, weight, decode_1d_progcfg, compute_cfg, out_memory_config=ttnn.L1_MEMORY_CONFIG):
    """Small-grid 1D (mcast_in0) decode matmul on an interleaved weight; interleaves the K-sharded
    activation first since mcast_in0 needs the full K per core. See test_mlp_matmul_sweep."""
    x_il = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
    out = ttnn.linear(
        x_il,
        weight,
        compute_kernel_config=compute_cfg,
        program_config=decode_1d_progcfg,
        memory_config=out_memory_config,
    )
    if x_il is not x:
        ttnn.deallocate(x_il)
    return out


def create_activation_shard_config(k):
    """WIDTH_SHARDED L1 activation config for a [*, k] activation."""
    k_tiles = k // TILE_SIZE
    rows, cols = _find_grid(k_tiles)
    num_cores = rows * cols
    width_per_core = k // num_cores
    return ttnn.create_sharded_memory_config(
        shape=(TILE_SIZE, width_per_core),
        core_grid=ttnn.CoreGrid(x=cols, y=rows),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


# 2D prefill matmul config
def _get_out_subblock_w(per_core_n, out_subblock_h):
    for w in range(min(per_core_n, 4 // out_subblock_h), 0, -1):
        if per_core_n % w == 0:
            return w
    return 1


def _full_grid_crs(grid):
    """Full-grid allowed_worker_cores for CCL-fused matmuls, which bypass ttnn::prim::matmul()'s normalize_program_config()."""
    gx, gy = grid
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})


# Per-core static-CB budget of a 2D prefill matmul at M > PREFILL_L1_MAX_SEQ: S=3072 at TP=4 (per_core_M=10,
# per_core_N=16, in0_block_w=4; 1.29 MB of the 1.5 MB L1) is the largest config validated, S=2048 is 0.94 MB.
_PREFILL_MM_CB_BUDGET = 1_300_000


def _large_m_blocking(m_tiles, rows, per_core_N, in0_block_w):
    """(per_core_M, out_block_h) for M > PREFILL_L1_MAX_SEQ: the S <= 2048 one-block config while its CBs fit
    _PREFILL_MM_CB_BUDGET, else per_core_M walked in blocks of the tallest out_block_h that fits.

    Static CBs per core, in bytes (bh = out_block_h; bf16 in0/out 2048 B, bf8 in1 1088 B, fp32 interm 4096 B per tile):
    in0 2*bh*in0_block_w + in1 2*per_core_N*in0_block_w + out and interm bh*per_core_N each. TP=4 w2 at S=4096 (10 rows,
    per_core_N=16, in0_block_w=4): bh=per_core_M=13 -> 212,992 + 139,264 + 425,984 + 851,968 = 1,630,208 B, over the
    1.5 MB L1 with the CB base; per_core_M=14, bh=7 -> 114,688 + 139,264 + 229,376 + 458,752 = 942,080 B (the S=2048
    footprint). The cost is in1 re-streamed once per block, hidden behind the compute at this block height. per_core_M
    is padded by <= 2 tiles when the plain ceil has no usable divisor (13 is prime)."""
    base = math.ceil(m_tiles / rows)
    max_bh = (_PREFILL_MM_CB_BUDGET - 2 * in0_block_w * per_core_N * 1088) // (4096 * in0_block_w + 6144 * per_core_N)
    if base <= max_bh:
        return base, base
    cands = [(pcm, _find_largest_divisor(pcm, max_bh)) for pcm in range(base, base + 3)]
    return min(cands, key=lambda c: c[0] * (1 + 1 / c[1]))


def create_prefill_matmul_program_config(m, k, n, grid_size=None, fused_activation=None, tuning=None):
    """2D prefill matmul progcfg (DRAM-interleaved).

    fused_activation in packer; sharded kernel rejects ttnn.linear(activation=...) with progcfg.
    tuning: a `_PREFILL_TUNING` entry (see `prefill_tuning`); None = the frozen TP=4 behavior.

    M > PREFILL_L1_MAX_SEQ may walk per_core_M in out_block_h blocks to keep the CBs in L1 (`_large_m_blocking`)."""
    if grid_size is None:
        grid_size = prefill_grid_default()
    tuning = tuning or _PREFILL_TUNING[4]
    per_core_M = max(1, math.ceil(m / TILE_SIZE / grid_size[1]))
    per_core_N = max(1, math.ceil(n / TILE_SIZE / grid_size[0]))

    out_subblock_h = 1
    out_subblock_w = _get_out_subblock_w(per_core_N, out_subblock_h)

    k_tiles = math.ceil(k / TILE_SIZE)
    cap = tuning["in0_block_w_cap"]
    if tuning["in0_block_w_divisor"]:
        # in0_block_w only has to divide k_tiles (no K tail in the 2D mcast kernel), so take the
        # largest legal block rather than scaling with grid width -- see _PREFILL_TUNING.
        in0_block_w = _find_largest_divisor(k_tiles, cap)
    else:
        in0_block_w = min(cap, max(1, k_tiles // grid_size[0]))

    out_block_h = per_core_M
    if m > PREFILL_L1_MAX_SEQ:
        per_core_M, out_block_h = _large_m_blocking(math.ceil(m / TILE_SIZE), grid_size[1], per_core_N, in0_block_w)

    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid_size,
        in0_block_w=in0_block_w,
        out_subblock_h=out_subblock_h,
        out_subblock_w=out_subblock_w,
        out_block_h=out_block_h,
        per_core_M=per_core_M,
        per_core_N=per_core_N,
        transpose_mcast=False,
        fused_activation=fused_activation,
        fuse_batch=False,
    )


def _widest_prefill_cols(n, max_cols, subblock_slack=1):
    """Widest grid whose output subblock stays within `subblock_slack` of the best achievable.

    The TP=8 counterpart to `_best_prefill_cols`. More columns is usually a win at TP=8 (the halved
    per-device N leaves cores idle), but NOT when the extra width collapses the subblock: measured
    at S=2048, mlp_gate (N=2176 -> 68 tiles) goes cols 9 -> 11, per_core_N 8 -> 7, and 7 is prime so
    out_subblock_w drops 4 -> 1 -- a 2058us -> 2118us REGRESSION, i.e. the subblock-first ranking
    was right for that shape. Guarding on the subblock keeps the wide grid exactly where it pays:

        matmul     default        this rule       measured
        attn_wo    c10_bw2_sw4    c11_bw4_sw3     803.5 -> 718.7us
        gdn_out    c10_bw2_sw4    c11_bw4_sw3     802.3 -> 719.9us
        mlp_down   c10_bw4_sw4    c11_bw4_sw3    1787.4 -> 1724.9us
        mlp_gate   c9_bw4_sw4     c9_bw4_sw4     2058.1us (unchanged -- already optimal)
    """
    n_tiles = math.ceil(n / TILE_SIZE)
    sw = {cols: _get_out_subblock_w(math.ceil(n_tiles / cols), 1) for cols in range(1, max_cols + 1)}
    floor = max(sw.values()) - subblock_slack
    return max((cols for cols, w in sw.items() if w >= floor), default=1)


def _best_prefill_cols(n, max_cols):
    """Grid width (<=max_cols) maximizing the output subblock, tie-broken to more cores — avoids the
    1x1-subblock stall (e.g. gate/up N=4352 -> 7-wide -> 1x4) the default full width can force."""
    n_tiles = math.ceil(n / TILE_SIZE)
    best_cols, best_key = 1, None
    for cols in range(1, max_cols + 1):
        sw = _get_out_subblock_w(math.ceil(n_tiles / cols), 1)
        key = (sw, cols)  # prefer wider subblock, then more columns (more compute cores)
        if best_key is None or key > best_key:
            best_key, best_cols = key, cols
    return best_cols


def create_prefill_mlp_matmul_program_config(m, k, n, fused_activation=None, max_cols=None, tuning=None):
    """FPU-tuned 2D prefill progcfg for MLP matmuls: picks the grid width that maximizes the output
    subblock (drives prefill FPU) instead of the default full width.

    max_cols caps the grid width. Default = prefill_grid_default()[0] (8). Pass the device worker-grid
    width (11 on BH P150) to let the subblock heuristic go wide -> the measured prefill winners
    (gate 9-wide, down/wo 10-wide, gdn_qkvz 11-wide; test_mlp_matmul_sweep_prefill). Fused AG/RS paths
    pin 8-wide separately and are unaffected.

    tuning: a `_PREFILL_TUNING` entry. With `widest_cols` (TP=8) the subblock-first width heuristic
    is replaced by "take the width, clamped to PREFILL_MAX_COLS_PORTABLE" -- measured device time at
    TP=8 falls monotonically with column count, so trading cores for a wider subblock loses."""
    grid = prefill_grid_default()
    tuning = tuning or _PREFILL_TUNING[4]
    limit = max_cols or grid[0]
    if tuning["widest_cols"]:
        # Cap the width at PREFILL_MAX_COLS_PORTABLE (harvested parts expose 11, not 12) and never
        # exceed the output tile count -- columns beyond it get per_core_N=1 with nothing to compute,
        # paying mcast cost for no work.
        cols = _widest_prefill_cols(n, max(1, min(limit, PREFILL_MAX_COLS_PORTABLE, math.ceil(n / TILE_SIZE))))
    else:
        cols = _best_prefill_cols(n, limit)
    return create_prefill_matmul_program_config(
        m, k, n, grid_size=(cols, grid[1]), fused_activation=fused_activation, tuning=tuning
    )


# Mesh tensor helpers
def shard_w(torch_tensor, mesh, dim, memory_config, cache_path, dtype=ttnn.bfloat8_b):
    """Torch weight [out,in] -> sharded mesh tensor. Transpose to [in,out]; dim=-1 column, dim=0 row.

    The bf16 cast + transpose runs as the as_tensor preprocess, so it only executes on a tensor-cache
    miss. On a hit the checkpoint tensor is never materialised (it may be a memory-mapped safetensor
    on a network mount, and reading 27B parameters through it is what pushed the CI weight load past
    its 1200 s pytest timeout)."""
    return ttnn.as_tensor(
        torch_tensor,
        preprocess=lambda t: t.to(torch.bfloat16).T.contiguous(),
        dtype=dtype,
        device=mesh,
        mesh_mapper=tp_shard_mapper(mesh, dim),
        layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config,
        cache_file_name=cache_path,
    )


# Prefill CCL experiments are model-args flags (Qwen36ModelArgs.prefill_agmm_bf8 / .prefill_fused_dist_norm, default from
# QWEN36_AGMM_BF8 / QWEN36_FUSED_DIST_NORM = off), passed down as `act_bf8` / read when the layer is built. bf8 AGMM: every prefill
# AGMM gathers its activation as bf8 (half the fabric bytes); matmul output stays bf16. Fused norm: prefill distributed norm is the
# single dit_fused_distributed_rmsnorm op. Their buffers are allocated lazily in the warm pass, never during trace capture.
# QWEN36_FUSED_NORM_LINKS = the fused norm's num_preferred_links, default 1 = the stats all-gather it replaces.
FUSED_NORM_LINKS = int(os.environ.get("QWEN36_FUSED_NORM_LINKS", "1"))


def agmm_k_block_size(k_local, default=8):
    """Largest power-of-2 K_block_size <= `default` that divides K_tiles/device (AGMM Ring has no tail).

    TP=4: 1280->40 tiles->8; TP=8: 640->20 tiles->4. Odd divisors (e.g. 5|20) are unsafe on Ring.
    """
    k_tiles = k_local // TILE_SIZE
    b = 1 << (min(default, max(1, k_tiles)).bit_length() - 1)
    while b > 1 and k_tiles % b:
        b //= 2
    return b


def agmm_gather_buffer(tt_ccl, x, cluster_axis=1, act_bf8=False):
    """Persistent gather buffer for all_gather_minimal_matmul_async on activation x [.,S,K/tp].

    TODO(#57458): once all_gather_minimal_matmul_async honours barrier_semaphore (an in-kernel receiver-ready
    handshake), drop this buffer and pass barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis)
    instead; test_gdn_out_agmm_deterministic_under_device_skew must keep passing."""
    cache = tt_ccl.__dict__.setdefault("_agmm_gather_buffers", {})
    mesh = tt_ccl.mesh_device
    S, K_local = x.shape[-2], x.shape[-1]
    dtype = ttnn.bfloat8_b if act_bf8 else x.dtype
    key = (S, K_local, cluster_axis, dtype)
    if key not in cache:
        shape = ttnn.Shape([1, 1, S, K_local * mesh.shape[cluster_axis]])
        pair = [
            ttnn.allocate_tensor_on_device(shape, dtype, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
            for _ in range(2)
        ]
        cache[key] = [pair, 0]
    pair, idx = cache[key]
    cache[key][1] = idx ^ 1
    return pair[idx]


def _agmm_bf8_inputs(x4, tt_ccl, persistent_output_buffer):
    """prefill_agmm_bf8: (bf8 activation, bf8 gather buffer, temp to free after the op).

    The op sizes its gather by the input's tile format and the matmul output by `dtype`, so the gather buffer must be bf8
    like the input (a bf16 buffer, or the op's own one at dtype=bf16, would be tile-size-mismatched)."""
    tmp = None
    if x4.dtype != ttnn.bfloat8_b:
        x4 = tmp = ttnn.typecast(x4, ttnn.bfloat8_b, memory_config=x4.memory_config())
    if persistent_output_buffer is None or persistent_output_buffer.dtype != ttnn.bfloat8_b:
        persistent_output_buffer = agmm_gather_buffer(tt_ccl, x4, act_bf8=True)
    return x4, persistent_output_buffer, tmp


def fused_norm_resources(tt_ccl, x, weight, num_links, cluster_axis=1):
    """(global semaphore list, stats buffer) for one dit_fused_distributed_rmsnorm launch on x [1,1,S,dim/tp].

    2-deep ping-pong per (shape, links) like agmm_gather_buffer: each launch resets its semaphore at the end but a fast
    chip's next launch must not write the stats buffer a lagging peer is still reading. Allocated lazily on the first use
    of a shape, i.e. in the warm pass before any trace capture (the sync lets every chip zero its semaphores first)."""
    cache = tt_ccl.__dict__.setdefault("_fused_norm_resources", {})
    mesh = tt_ccl.mesh_device
    key = (tuple(x.shape), x.dtype, tuple(weight.shape), num_links, cluster_axis)
    if key not in cache:
        pairs = []
        for _ in range(2):
            sem = [ttnn.create_global_semaphore(mesh, tt_ccl.sub_device_crs, 0)]
            stats = ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer(
                x, cluster_axis, mesh, num_links=num_links, weight=weight
            )
            pairs.append((sem, stats))
        ttnn.synchronize_device(mesh)
        cache[key] = [pairs, 0]
    pairs, idx = cache[key]
    cache[key][1] = idx ^ 1
    return pairs[idx]


def prefill_options(args):
    """args.prefill_options (Qwen36PrefillOptions), or the defaults for args without one."""
    opts = getattr(args, "prefill_options", None)
    if opts is None:
        from models.demos.blackhole.qwen36.tt.model_config import Qwen36PrefillOptions

        opts = Qwen36PrefillOptions()
    return opts


def norm_compute_cfg(args):
    """RMSNorm compute config: HiFi4 + fp32 accumulation when args.prefill_options.exact_norms, else None (the op's).
    HiFi2 truncates x*x and biases sum(x^2): 0.88% relative error vs fp32 on Qwen3.5-9B layer inputs (mean x^2 ~ 1e-4),
    HiFi4 + fp32 0.29% (= the bf16 output rounding)."""
    if not prefill_options(args).exact_norms:
        return None
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )


def lm_head_kwargs(args):
    """ttnn.linear kwargs for an LM-head matmul: args.prefill_options.lm_head_cfg "hifi2_fp32" / "hifi4_fp32" (that
    fidelity, fp32 dest accumulation, packer L1 accumulation), or None: {} (the ttnn default)."""
    mode = prefill_options(args).lm_head_cfg
    if mode is None:
        return {}
    fid = {"hifi2_fp32": ttnn.MathFidelity.HiFi2, "hifi4_fp32": ttnn.MathFidelity.HiFi4}.get(mode)
    if fid is None:
        raise ValueError(f"lm_head_cfg={mode!r} invalid (None|hifi2_fp32|hifi4_fp32)")
    cfg = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    return {"compute_kernel_config": cfg}


def fused_distributed_rmsnorm(x, weight, eps, tt_ccl, topology, compute_cfg, memory_config, cluster_axis=1, dtype=None):
    """Prefill distributed RMSNorm as ONE op (stats partial sums + fabric all-gather + normalize) replacing
    rms_norm_pre_all_gather / all_gather_async / rms_norm_post_all_gather.

    x: hidden-fractured [1,1,S,dim/tp] bf16 TILE; weight: TILE [1,1,dim] (1+gamma) sharded on dim 2 -> [1,1,dim/tp] per
    chip. Output dtype/placement match the 3-op path: x's dtype (or `dtype`), `memory_config`. compute_cfg needs
    fp32_dest_acc_en."""
    sems, stats = fused_norm_resources(tt_ccl, x, weight, FUSED_NORM_LINKS, cluster_axis)
    return ttnn.experimental.dit_fused_distributed_rmsnorm(
        x,
        cluster_axis,
        tt_ccl.mesh_device,
        sems,
        topology=topology,
        epsilon=eps,
        weight=weight,
        dtype=dtype if dtype is not None else x.dtype,
        persistent_output_buffer=stats,
        num_preferred_links=FUSED_NORM_LINKS,
        memory_config=memory_config,
        compute_kernel_config=compute_cfg,
    )


_AGMM_OVERRIDE_KEYS = frozenset(
    "M_block K_block N_block subblock_h subblock_w grid_x grid_y num_links num_workers_per_link".split()
)


def agmm_config_override(args, S, shape_name):
    """`config_override` for one prefill AGMM call site: args.prefill_agmm_config_fn(S, shape_name) -> dict | None.

    shape_name: "mlp_gateup" | "gdn_in" | "attn_qkv" | "gdn_out". None when the hook is unset (the default)."""
    fn = getattr(args, "prefill_agmm_config_fn", None)
    return fn(S, shape_name) if fn is not None else None


def prefill_rs_kwargs(args):
    """tt_all_reduce kwargs for a prefill reduce-scatter: args.prefill_rs_hparams = (chunks_per_sync, num_workers_per_link,
    num_buffers_per_channel) -> the kwargs; {} (the tt_all_reduce defaults) when unset (the default)."""
    hp = getattr(args, "prefill_rs_hparams", None)
    if hp is None:
        return {}
    chunks_per_sync, num_workers_per_link, num_buffers_per_channel = hp
    return dict(
        chunks_per_sync=chunks_per_sync,
        num_workers_per_link=num_workers_per_link,
        num_buffers_per_channel=num_buffers_per_channel,
    )


def _agmm_launch_config(K_local, grid, M_block, N_block, config_override=None):
    """(MinimalMatmulConfig, num_links, num_workers_per_link) for one prefill AGMM launch.

    The call site's defaults (2 links, 8-wide grid, K_block = agmm_k_block_size, subblock 1x4, workers = ceil(grid_x /
    links)), with any key of `config_override` replaced: {M_block, K_block, N_block, subblock_h, subblock_w, grid_x,
    grid_y, num_links, num_workers_per_link}. The op validates the result (Ring: K_block | K tiles; links x workers
    must cover grid_x; ...). None / {} = the defaults."""
    o = config_override or {}
    unknown = set(o) - _AGMM_OVERRIDE_KEYS
    assert not unknown, f"unknown AGMM config_override keys {sorted(unknown)}"
    num_links = o.get("num_links", 2)
    grid_x, grid_y = o.get("grid_x", 8), o.get("grid_y", grid[1])
    cfg = ttnn.MinimalMatmulConfig(
        M_block_size=o.get("M_block", M_block),
        K_block_size=o.get("K_block", agmm_k_block_size(K_local)),
        N_block_size=o.get("N_block", N_block),
        subblock_h=o.get("subblock_h", 1),
        subblock_w=o.get("subblock_w", 4),
        compute_with_storage_grid_size=ttnn.CoreCoord(grid_x, grid_y),
    )
    return cfg, num_links, o.get("num_workers_per_link", -(-grid_x // num_links))


def prefill_sdpa_chunks(args, S, default_chunk, max_chunk=None):
    """(q_chunk, k_chunk, exp_approx_mode) for a prefill SDPA of S query rows.

    (default_chunk, default_chunk, False) unless args.prefill_sdpa_config_fn is set: it is called as fn(S) and returns
    (q_chunk, k_chunk, exp_approx). The chunks are then clamped to the tile-padded S and to max_chunk (the chunked SDPA
    needs chunk_start_idx % chunk == 0 for both)."""
    fn = getattr(args, "prefill_sdpa_config_fn", None)
    if fn is None:
        return default_chunk, default_chunk, False
    q_chunk, k_chunk, exp_approx = fn(S)
    cap = max(TILE_SIZE, -(-S // TILE_SIZE) * TILE_SIZE)
    if max_chunk is not None:
        cap = min(cap, max_chunk)
    return min(q_chunk, cap), min(k_chunk, cap), bool(exp_approx)


def prefill_sdpa_prefix_reuse(rows, q_chunk, k_chunk, n_heads, n_cores, chunk_start=0):
    """(q_chunk, SDPAProgramConfig.prefix_reuse) for a chunked (paged) causal prefill SDPA of ``rows`` Q rows per head,
    ``n_heads`` Q heads and Q and K chunks of ``q_chunk`` and ``k_chunk`` rows on ``n_cores`` cores.

    Every causal Q chunk walks the whole K/V prefix on its own core. Both choices below only move K/V reads or Q chunks
    between cores: each Q row still meets the same K chunks in the same order with the same masks, so the output is
    bit-identical to (q_chunk, 0).

    * Q split: a call with q_chunk = k_chunk = 128 halves its Q chunk (to 64, then 32) while ``chunk_start`` stays a
      multiple of it and the call keeps at most 2/5 of the cores' worth of Q chunks. The short calls at depth then walk
      their prefix on more cores; beyond about 2/5 of the grid the DRAM reads of the extra walks cost more than they
      gain.
    * prefix_reuse: more Q chunks than cores (the 8192-row chunks): 2, K/V prefix chains; otherwise 4, one Q chunk per
      core; a split call of at most 1/5 of the cores' worth of Q chunks: 5, also K/V read batches sized by the cores that
      read DRAM.

    Measured on one TP=8 Galaxy row (12x10 grid, op level, prefix 24K to 96K): the SDPA alone 1.8x to 6x faster for
    128 to 2048 rows and up to 1.27x for 8192 rows; a prefill of 600 tokens after 98K tokens 942 -> 413 ms. Calls of
    fewer than 128 rows (the spec verify bucket) keep (q_chunk, 0)."""
    if rows < 128:
        return q_chunk, 0
    if q_chunk == k_chunk == 128:
        max_units = max(1, 2 * n_cores // 5)
        q = q_chunk // 2
        while q >= 32 and chunk_start % q == 0 and n_heads * -(-rows // q) <= max_units:
            q_chunk = q
            q //= 2
    units = n_heads * -(-rows // q_chunk)
    if units > n_cores:
        return q_chunk, 2
    if q_chunk < k_chunk and units <= n_cores // 5:
        return q_chunk, 5
    return q_chunk, 4


# Tuned launch configs of the prefill all_gather_minimal_matmul_async (all_gather_matmul_prefill,
# all_gather_swiglu_prefill) per weight shape and row count: (swiglu, K, N per device), both rounded up to a tile (the
# GDN in-projection is 2060 wide), -> {rows: (grid_x, grid_y, M_block, N_block, transpose)}. Qwen3.8-27B at TP=8: MLP
# gate|up, GDN qkvzab, attention QKV, GDN out (column-parallel). 2 links, workers per link = ceil(in0 sender axis / 2)
# (grid_x transposed, grid_y not), subblock (1, 4) and K_block = agmm_k_block_size(K per device) as the default config:
# every output tile accumulates the same K blocks in the same order, so the output does not change. A shape or row
# count without an entry, or an entry wider than the device grid, keeps the default config. Device ms per op on an
# 8-chip Blackhole ring with a 12-wide grid (bf16 activation, bfloat8_b weight), default -> tuned:
#   gate|up   8192: 3.03 -> 2.21  2048: 0.714 -> 0.586  1024: 0.414 -> 0.369  512: 0.297 -> 0.265  128: 0.286 -> 0.236
#   qkvzab    8192: 1.64 -> 1.49  128: 0.109 -> 0.099
#   attn qkv  8192: 1.63 -> 1.49  128: 0.107 -> 0.100
#   gdn_out   8192: 1.65 -> 1.56  2048: 0.428 -> 0.409  1024: 0.226 -> 0.214
_AGMM_TUNED = {
    (True, 5120, 4352): {
        128: (12, 9, 8, 16, False),
        512: (12, 9, 8, 16, False),
        1024: (12, 9, 8, 16, False),
        2048: (11, 9, 8, 16, True),
        8192: (12, 9, 8, 16, True),
    },
    (False, 5120, 2080): {128: (12, 9, 4, 8, False), 8192: (12, 9, 8, 8, True)},
    (False, 5120, 2048): {128: (12, 9, 4, 8, False), 8192: (12, 9, 8, 16, True)},
    (False, 6144, 640): {1024: (12, 9, 4, 8, True), 2048: (11, 9, 4, 8, True), 8192: (11, 9, 4, 8, True)},
}
_AGMM_TUNED_LOGGED = set()


def agmm_tuned_config(rows, weight, k_local, swiglu, mesh_device):
    """(MinimalMatmulConfig, num_links, num_workers_per_link, force_transpose) of the tuned prefill AGMM for this
    weight and row count (_AGMM_TUNED), or None for the default config: no entry, a decode width, an entry wider than
    the device grid, or a non-transposed entry that the op would transpose anyway because rows > N."""
    if rows <= TILE_SIZE:
        return None
    key = (bool(swiglu), _roundup(int(weight.shape[-2]), TILE_SIZE), _roundup(int(weight.shape[-1]), TILE_SIZE))
    entry = _AGMM_TUNED.get(key, {}).get(int(rows))
    if entry is None:
        return None
    gx, gy, mb, nb, transpose = entry
    full = mesh_device.compute_with_storage_grid_size()
    if gx > full.x or gy >= full.y:  # the fabric muxes take the row below the compute grid
        return None
    if not transpose and rows > (key[2] // 2 if swiglu else key[2]):
        return None  # force_transpose=False only means "do not force": the op transposes M > N itself
    num_links = 2
    workers = -(-(gx if transpose else gy) // num_links)
    if key not in _AGMM_TUNED_LOGGED:
        _AGMM_TUNED_LOGGED.add(key)
        logger.info(f"prefill AGMM: tuned configs for swiglu={key[0]} K={key[1]} N={key[2]}")
    cfg = ttnn.MinimalMatmulConfig(
        M_block_size=mb,
        K_block_size=agmm_k_block_size(k_local),
        N_block_size=nb,
        subblock_h=1,
        subblock_w=4,
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
    )
    return cfg, num_links, workers, transpose


def _agmm_config(S, weight, K_local, swiglu, tt_ccl, grid, M_block, N_block, config_override):
    """(MinimalMatmulConfig, num_links, num_workers_per_link, force_transpose) of one prefill AGMM launch:
    `config_override` when given (_agmm_launch_config), else the tuned config for the shape and row count, else the
    default config."""
    tuned = None if config_override else agmm_tuned_config(S, weight, K_local, swiglu, tt_ccl.mesh_device)
    if tuned is not None:
        return tuned
    return (*_agmm_launch_config(K_local, grid, M_block, N_block, config_override), True)


def all_gather_matmul_prefill(
    x,
    weight,
    tt_ccl,
    compute_cfg,
    topology,
    grid=(7, 9),
    cluster_axis=1,
    fused_activation=None,
    out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    persistent_output_buffer=None,
    act_bf8=False,
    config_override=None,
):
    """Fused all-gather(dim=3) + column-parallel matmul for prefill (all_gather_minimal_matmul_async).

    x: K-sharded activation [.,S,K/tp]; weight: [K,N] col-sharded (K full). Gathers x to full K and
    matmuls in one op, replacing a separate all_gather + linear. fused_activation applied per tile
    before pack (non-parametrized op, e.g. ttnn.UnaryOpType.SILU). out_memory_config places the result
    (default DRAM; L1 keeps it resident for downstream slices). persistent_output_buffer: the gather buffer
    (agmm_gather_buffer); None lets the op allocate one per call. act_bf8: gather the activation as bf8.
    config_override: optional dict replacing the block sizes / grid / links (see _agmm_launch_config); the gather
    buffer's spec is [1,1,S,K] and does not depend on it."""
    S, K_local = x.shape[-2], x.shape[-1]
    x4 = ttnn.reshape(x, (1, 1, S, K_local))
    bf8_tmp = None
    if act_bf8:
        x4, persistent_output_buffer, bf8_tmp = _agmm_bf8_inputs(x4, tt_ccl, persistent_output_buffer)
    # AG-bound: 2 ethernet links parallelize the gather (P150x4 max; traced_8k TTFT win). grid.x must
    # = num_links*workers, and the 7-wide default (prime) forces 1 link -> widen to 8 (2 links, 4 workers).
    cfg, num_links, workers, transpose = _agmm_config(S, weight, K_local, False, tt_ccl, grid, 4, 8, config_override)
    out = ttnn.experimental.all_gather_minimal_matmul_async(
        input_tensor=x4,
        weight_tensor=weight,
        config=cfg,
        fused_activation=fused_activation,
        compute_kernel_config=compute_cfg,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis),
        num_links=num_links,
        topology=topology,
        cluster_axis=cluster_axis,
        memory_config=out_memory_config,
        dtype=ttnn.bfloat16,
        force_transpose=transpose,
        num_workers_per_link=workers,
        num_buffers_per_channel=8,
        persistent_output_buffer=persistent_output_buffer,
    )[0]
    if bf8_tmp is not None:
        ttnn.deallocate(bf8_tmp)

    return out


def mlp_gateup_agmm_enabled(num_devices):
    """Fuse the ff_norm all-gather into the MLP gate/up matmul (prefill). TP-only (needs the gather)."""
    return num_devices > 1


def all_gather_swiglu_prefill(
    x,
    weight,
    tt_ccl,
    compute_cfg,
    topology,
    grid=(7, 9),
    cluster_axis=1,
    out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    act_bf8=False,
    config_override=None,
):
    """Fused all-gather + col-parallel gate/up matmul + SwiGLU for prefill (packing gate+up lets ff_norm's AG fuse in).

    x: K-sharded [.,S,K/tp]; weight: tile-pair-interleaved [gate|up] [K, 2N/tp]. Emits silu(gate)*up of width N/tp.
    config_override: as all_gather_matmul_prefill."""
    S, K_local = x.shape[-2], x.shape[-1]
    x4 = ttnn.reshape(x, (1, 1, S, K_local))
    bf8_tmp, gather_buf = None, None
    if act_bf8:
        x4, gather_buf, bf8_tmp = _agmm_bf8_inputs(x4, tt_ccl, None)
    cfg, num_links, workers, transpose = _agmm_config(S, weight, K_local, True, tt_ccl, grid, 8, 16, config_override)
    out = ttnn.experimental.all_gather_minimal_matmul_async(
        input_tensor=x4,
        weight_tensor=weight,
        config=cfg,
        compute_kernel_config=compute_cfg,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_ag_semaphore_handles(cluster_axis),
        num_links=num_links,
        topology=topology,
        cluster_axis=cluster_axis,
        memory_config=out_memory_config,
        dtype=ttnn.bfloat16,
        force_transpose=transpose,
        num_workers_per_link=workers,
        num_buffers_per_channel=8,
        fuse_swiglu=True,
        persistent_output_buffer=gather_buf,
    )[0]
    if bf8_tmp is not None:
        ttnn.deallocate(bf8_tmp)
    return out


def use_small_m(args, S):
    """True when a prefill projection of S tokens/device takes the separate all-gather + 1D-multicast matmul instead of
    the fused all-gather-matmul: args.prefill_small_m_max > 0 and S <= it (default 0 = off, also when the attribute is
    absent)."""
    return 0 < getattr(args, "prefill_small_m_max", 0) and S <= args.prefill_small_m_max


def tp_all_gather(x, tt_ccl, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Ring):
    """All-gather x along `dim` over the TP axis (cluster_axis=1): [.., K/tp] -> [.., K], same dtype as x.

    The direct ttnn.experimental.all_gather_async call of tests/test_small_m_bench.py (chunks_per_sync=10, 2 workers per
    link, 2 buffers per channel, all the TP axis' links up to 4, the TT_CCL ag + barrier semaphores). Unlike
    tt_all_gather it takes no dtype / DRAM-copy detour and does not skip the gather on a (1, N) mesh, so it works on 1xN
    and on 2D meshes alike. x is not deallocated and keeps its dtype and layout; `memory_config` places the result."""
    links = tt_ccl.__dict__.get("_tp_ag_num_links")
    if links is None:
        links = tt_ccl.__dict__["_tp_ag_num_links"] = max(1, min(4, int(tt_ccl.get_num_links(1))))
    return ttnn.experimental.all_gather_async(
        x,
        persistent_output_buffer=None,
        dim=dim,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_ag_semaphore_handles(1),
        num_links=links,
        cluster_axis=1,
        topology=topology,
        memory_config=memory_config,
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(1),
        chunks_per_sync=10,
        num_workers_per_link=2,
        num_buffers_per_channel=2,
        subdevice_id=None,
    )


def small_m_matmul(
    x_full,
    weight,
    S,
    K,
    N,
    num_cores,
    compute_cfg,
    grid_w=8,
    fused_activation=None,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    dtype=ttnn.bfloat16,
):
    """Short-S prefill matmul: x_full [.., S, K] (gathered activation) @ weight [K, N] (DRAM-interleaved) on the 1D
    multicast program config of the model's decode matmuls (create_matmul_1d_decode_progcfg, ~`num_cores` cores on a
    grid up to `grid_w` wide, per_core_M = S/32). Below ~128 tokens/device it beats the fused all-gather-matmul's ~100 us
    floor (all-gather + this matmul, tests/test_small_m_bench.py variant E). The program config's fp32 subblock cap
    follows compute_cfg.fp32_dest_acc_en (True for every qwen36 compute config, as the bench's default)."""
    fp32_acc = bool(getattr(compute_cfg, "fp32_dest_acc_en", True))
    return ttnn.linear(
        x_full,
        weight,
        compute_kernel_config=compute_cfg,
        program_config=create_matmul_1d_decode_progcfg(
            S, K, N, num_cores=num_cores, fused_activation=fused_activation, fp32_acc=fp32_acc, grid_w=grid_w
        ),
        memory_config=memory_config,
        dtype=dtype,
    )


def build_mmrs_decode_state(mesh_device, M, K_local, N, nd, dtype=ttnn.bfloat16):
    """Build (progcfg, intermediate_buffer, output_buffer) for a decode matmul_reduce_scatter out-proj.

    M = LOGICAL decode batch (max_batch_size) — the op returns the persistent buffer with its logical
    shape, so an oversized (tile-padded) M leaks into the residual stream. TILE layout pads M<32.
    dtype MUST match the out-proj input activation (bf16 for MLP/attn; FLOAT32 for GDN, which keeps
    fp32 for stability) — the op's default output dtype is the input's, and writing it into a
    mismatched buffer corrupts the output. Matmul on reduced grid (8,6); RS workers at offset (0,6).
    interm [1,1,M,N], out [1,1,M,N/nd]."""
    cg = (8, 6)
    per_core_N = max(1, math.ceil(N / TILE_SIZE / cg[0]))
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=cg,
        in0_block_w=min(4, max(1, K_local // TILE_SIZE // cg[0])),
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=max(1, math.ceil(M / TILE_SIZE / cg[1])),
        per_core_N=per_core_N,
        out_block_w=max(1, per_core_N // 2),
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
        allowed_worker_cores=_full_grid_crs(cg),
    )
    mk = lambda w: ttnn.from_torch(
        torch.zeros(1, 1, M, w),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    return pc, mk(N), mk(N // nd)


def matmul_reduce_scatter_decode(
    x, weight, tt_ccl, interm_buf, out_buf, progcfg, compute_cfg, topology, rs_offset=(0, 6)
):
    """Fused row-parallel matmul + reduce-scatter(dim=3) for decode (matmul_reduce_scatter_async).

    x: K-sharded [.,M,K_local]; weight: [K_local,N] K-sharded. Matmul runs on progcfg's (reduced)
    grid; RS workers land at rs_offset (disjoint rows) to avoid the collision that deadlocks a
    full-grid fused CCL. Persistent buffers are caller-owned. Returns [.,M,N/nd] (fractured, DRAM)."""
    _, rs_out = ttnn.experimental.matmul_reduce_scatter_async(
        x,
        weight,
        persistent_intermediate_buffer=interm_buf,
        persistent_output_buffer=out_buf,
        dim=3,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(),
        reduce_scatter_core_grid_offset=rs_offset,
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
        num_links=1,
        memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
        topology=topology,
        subdevice_id=None,
        memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
        program_config=progcfg,
        compute_kernel_config=compute_cfg,
    )
    # rs_out IS the persistent output buffer; clone so the caller can deallocate its copy while the
    # persistent buffer survives for the next token (else layer.py's deallocate frees it -> corruption).
    return ttnn.clone(rs_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _mmrs_prefill_shared_bufs(tt_ccl, M, N, nd, dtype):
    """Lazily allocate (and cache on tt_ccl) shared persistent buffers for the prefill fused out-proj.

    Prefill M (=chunk seq, e.g. 2048) makes per-layer buffers huge (fp32 [1,1,2048,5120]≈42MB × 64
    layers = infeasible). Prefill runs layers sequentially and each op's output is cloned before the
    next layer reuses the buffer, so ONE shared set per (M,N,nd,dtype) is safe. Allocated during the
    pre-capture warmup forward (eager), reused inside the trace. Keyed so variable M/dtype coexist."""
    cache = getattr(tt_ccl, "_qwen36_mmrs_prefill_bufs", None)
    if cache is None:
        cache = {}
        tt_ccl._qwen36_mmrs_prefill_bufs = cache
    key = (M, N, nd, str(dtype))
    if key not in cache:
        mesh = tt_ccl.mesh_device
        mk = lambda w: ttnn.from_torch(
            torch.zeros(1, 1, M, w),
            device=mesh,
            layout=ttnn.TILE_LAYOUT,
            dtype=dtype,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        cache[key] = (mk(N), mk(N // nd))
    return cache[key]


def matmul_reduce_scatter_prefill(x, weight, tt_ccl, compute_cfg, topology, nd, dtype, grid=(8, 8), rs_offset=(0, 8)):
    """Fused row-parallel out-proj matmul + reduce-scatter for PREFILL (matmul_reduce_scatter_async).

    Unlike decode (M=1, where the 2D matmul collapses to ~8 cores and this loses), at prefill M>>1 the
    2D matmul fills the grid, so overlapping the RS with the matmul is a WIN (biggest for the fp32
    GDN-out with its large RS). grid=(8,8): matmul rows 0-7, RS workers rows 8-9. x: K-sharded
    [.,M,K_local]; weight [K_local,N]. Returns [1,1,M,N/nd] (cloned; shared buffer survives)."""
    M, K_local = x.shape[-2], x.shape[-1]
    N = weight.shape[-1]
    interm, out_buf = _mmrs_prefill_shared_bufs(tt_ccl, M, N, nd, dtype)
    x4 = ttnn.reshape(x, (1, 1, M, K_local))
    # RS-bound: 2 ethernet links parallelize the fp32 cross-device reduce (P150x4 max; traced_8k win).
    # grid (8,8) leaves rows 8-9 for the 2 RS worker rows.
    num_links = 2
    per_core_N = max(1, math.ceil(N / TILE_SIZE / grid[0]))
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=min(4, max(1, K_local // TILE_SIZE // grid[0])),
        out_subblock_h=1,
        # Keep 1x1: op242 is RS-bound and this op is pipelined to overlap the matmul with the RS.
        # Widening the subblock desyncs that overlap and measured net-negative on traced_8k TTFT.
        out_subblock_w=1,
        per_core_M=max(1, math.ceil(M / TILE_SIZE / grid[1])),
        per_core_N=per_core_N,
        out_block_w=max(1, per_core_N // 2),
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
        allowed_worker_cores=_full_grid_crs(grid),
    )
    _, rs = ttnn.experimental.matmul_reduce_scatter_async(
        x4,
        weight,
        persistent_intermediate_buffer=interm,
        persistent_output_buffer=out_buf,
        dim=3,
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(),
        reduce_scatter_core_grid_offset=rs_offset,
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(),
        num_links=num_links,
        memory_config_rs=ttnn.DRAM_MEMORY_CONFIG,
        topology=topology,
        subdevice_id=None,
        memory_config_mm=ttnn.DRAM_MEMORY_CONFIG,
        program_config=pc,
        compute_kernel_config=compute_cfg,
    )
    return ttnn.clone(rs, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def sharded_decode_matmul(
    x,
    weight,
    compute_cfg,
    decode_progcfg,
    act_shard_cfg,
    prefill_progcfg_fn,
    prefill_k,
    decode_out_memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """DRAM-WIDTH_SHARDED weight matmul; branches on M (decode vs prefill).

    Decode (M<=32): L1-sharded act + DRAM-sharded kernel. Prefill: 2D matmul.
    Gate on x.shape[-2] (seq/M), not x.shape[1] (Z=1 in both modes). Decode result placement is
    `decode_out_memory_config` (default DRAM-interleaved; pass L1 to keep the small decode
    activation resident). Prefill result is always DRAM-interleaved."""
    seq = x.shape[-2]
    if seq <= TILE_SIZE:
        # Reshard act to L1 if needed; skip dealloc when x already sharded (GDN reuses x).
        already_sharded = x.memory_config() == act_shard_cfg
        x_sh = x if already_sharded else ttnn.to_memory_config(x, act_shard_cfg)
        out = ttnn.linear(
            x_sh,
            weight,
            compute_kernel_config=compute_cfg,
            program_config=decode_progcfg,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        )
        if not already_sharded:
            ttnn.deallocate(x_sh)
        return ttnn.to_memory_config(out, decode_out_memory_config)
    pc = prefill_progcfg_fn(seq, prefill_k, weight.shape[-1])
    return ttnn.linear(
        x, weight, compute_kernel_config=compute_cfg, program_config=pc, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def replicate(torch_tensor, mesh, cache_path, dtype=ttnn.bfloat16):
    """Small tensor (norm/bias) -> replicated on every device."""
    if torch_tensor.dim() == 1:
        torch_tensor = torch_tensor.unsqueeze(0).unsqueeze(0)
    elif torch_tensor.dim() == 2:
        torch_tensor = torch_tensor.unsqueeze(0)
    return ttnn.as_tensor(
        torch_tensor.to(torch.bfloat16),
        dtype=dtype,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def shard_small(torch_tensor, mesh, cache_path, dim=-1, dtype=ttnn.bfloat16):
    """Small per-head tensor (conv taps, A_log, dt_bias) -> sharded."""
    if torch_tensor.dim() == 1:
        torch_tensor = torch_tensor.unsqueeze(0).unsqueeze(0)
    elif torch_tensor.dim() == 2:
        torch_tensor = torch_tensor.unsqueeze(0)
    return ttnn.as_tensor(
        torch_tensor.to(torch.bfloat16),
        dtype=dtype,
        device=mesh,
        mesh_mapper=tp_shard_mapper(mesh, dim),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def replicate_kv_weight(weight, n_kv_heads, tp, head_dim):
    """Replicate KV weight so each device gets >=1 head. No-op when tp <= n_kv_heads."""
    if tp <= n_kv_heads:
        return weight
    chunks = weight.reshape(n_kv_heads, head_dim, -1)
    parts = []
    for d in range(tp):
        kv_idx = (d * n_kv_heads) // tp
        parts.append(chunks[kv_idx])
    return torch.cat(parts, dim=0).reshape(tp * head_dim, -1)


# FP8 dequantization
def dequant_fp8_block(weight_fp8, scale_inv, block_size=128):
    """Dequantize a block-wise FP8 weight tensor to bfloat16."""
    out_f, in_f = weight_fp8.shape
    weight_bf16 = weight_fp8.to(torch.bfloat16).reshape(out_f // block_size, block_size, in_f // block_size, block_size)
    weight_bf16 = weight_bf16 * scale_inv[:, None, :, None].to(torch.bfloat16)
    return weight_bf16.reshape(out_f, in_f)


# Weight-prep (reorder HF weights for per-device sharding)
def prepare_attn_qkv(q_w, k_w, v_w, qg_per, kv_per, tp):
    """Fuse attn q+gate/k/v for column-parallel shard: each device gets [qg_d|k_d|v_d].

    q_w: [n_heads*head_dim*2, in]; k_w/v_w: [n_kv_heads*head_dim, in].
    qg_per/kv_per: per-device out block sizes."""
    parts = []
    for d in range(tp):
        parts.append(q_w[d * qg_per : (d + 1) * qg_per, :])
        parts.append(k_w[d * kv_per : (d + 1) * kv_per, :])
        parts.append(v_w[d * kv_per : (d + 1) * kv_per, :])
    return torch.cat(parts, dim=0)


def prepare_attn_qkv_deint(q_w, k_w, v_w, nh_local, hd, kv_per, tp):
    """Like prepare_attn_qkv but de-interleaves [q,g] per head -> [all_q|all_gate|k|v] per device.

    Avoids prefill relayout in _make_heads (column perm only; numerically identical).
    q_w: [nh_total*hd*2, in]; nh_local/kv_per: per-device block sizes."""
    hd2 = hd * 2
    parts = []
    for d in range(tp):
        base = d * nh_local * hd2
        q_rows = [q_w[base + h * hd2 : base + h * hd2 + hd, :] for h in range(nh_local)]
        g_rows = [q_w[base + h * hd2 + hd : base + h * hd2 + hd2, :] for h in range(nh_local)]
        # Per-device layout [all_q | k | v | all_gate]: q/k/v contiguous so _make_heads* can hand
        # the fused q|k|v block straight to nlp_create_qkv_heads (no re-concat); gate trails, applied
        # post-SDPA. (Column perm only; numerically identical to [q|gate|k|v].)
        parts.append(torch.cat(q_rows, dim=0))  # all_q
        parts.append(k_w[d * kv_per : (d + 1) * kv_per, :])
        parts.append(v_w[d * kv_per : (d + 1) * kv_per, :])
        parts.append(torch.cat(g_rows, dim=0))  # all_gate (last)
    return torch.cat(parts, dim=0)


def prepare_gdn_qkv(qkv_w, key_dim, value_dim, nk, dk, nv, dv, tp):
    """Interleave GDN Q/K/V heads for row-parallel shard (contiguous q/k/v block per device).

    qkv_w: [key_dim*2 + value_dim, hidden]."""
    q_part = qkv_w[:key_dim, :]
    k_part = qkv_w[key_dim : 2 * key_dim, :]
    v_part = qkv_w[2 * key_dim :, :]

    q_per = nk // tp
    v_per = nv // tp
    shards = []
    for s in range(tp):
        q_s = q_part[s * q_per * dk : (s + 1) * q_per * dk, :]
        k_s = k_part[s * q_per * dk : (s + 1) * q_per * dk, :]
        v_s = v_part[s * v_per * dv : (s + 1) * v_per * dv, :]
        shards.append(torch.cat([q_s, k_s, v_s], dim=0))
    return torch.cat(shards, dim=0)


def prepare_conv_taps(conv_w, key_dim, nk, dk, nv, dv, kernel_size, tp):
    """Split fused conv1d into kernel taps, reordered to match prepare_gdn_qkv grouping."""
    cw = conv_w.float()
    q_per = nk // tp
    v_per = nv // tp
    taps = []
    for j in range(kernel_size):
        tap = cw[:, 0, j]
        q_tap = tap[:key_dim]
        k_tap = tap[key_dim : 2 * key_dim]
        v_tap = tap[2 * key_dim :]
        shards = []
        for s in range(tp):
            q_s = q_tap[s * q_per * dk : (s + 1) * q_per * dk]
            k_s = k_tap[s * q_per * dk : (s + 1) * q_per * dk]
            v_s = v_tap[s * v_per * dv : (s + 1) * v_per * dv]
            shards.append(torch.cat([q_s, k_s, v_s]))
        taps.append(torch.cat(shards))
    return taps

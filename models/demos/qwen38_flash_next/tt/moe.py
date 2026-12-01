# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Expert-parallel sparse MoE for Qwen3.8-Flash-Next on Blackhole Galaxy (mesh (8, 4)).

Reference: HF Qwen4ExpTextSparseMoeBlock -- softmax router, top-k (10 of 512), renormalised weights,
SwiGLU experts (fused gate_up_proj [E, 2I, H], gate first), plus a shared SwiGLU expert scaled by
sigmoid(shared_expert_gate(x)).

Layout (same scheme as models/demos/gpt_oss/tt/experts_throughput):
- Activations: each mesh row holds its own tokens, replicated over the row's 4 columns (TP group).
- Routed experts: spread over all 32 chips, experts_per_device = E / 32, in row-major device order.
  all_to_all_dispatch / combine run along axis 0, so the 8 chips of a column exchange tokens and each
  column serves the experts placed on it; a token's top-k experts are spread over the 4 columns.
- Shared expert: tensor parallel over the TP axis (columns), intermediate split 4 ways.
- One all_reduce over the TP axis sums [routed partial of this column + shared partial of this column],
  leaving the full MoE output replicated on the row.

forward(x): x [1, 1, N, H] TILE (N tokens of this row) -> [1, 1, N, H] TILE, replicated on the row.
"""

import collections
import functools
import os
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.fused import expert_mask, moe_ksum
from models.demos.qwen38_flash_next.tt.fused import router_tail as fused_router_tail
from models.demos.qwen38_flash_next.tt.matmul_configs import (
    DECODE_CONFIGS,
    DECODE_MATMULS,
    call_program_config,
    check,
    config_key,
    mcast_1d_config,
)
from models.demos.qwen38_flash_next.tt.sparse_moe import SPARSE_MIN_TOKENS_PER_ROW, SparseRoutedExperts
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu


def _use_fused_routed_swiglu(enabled: bool, m: int, threshold: int) -> bool:
    """Use fused routed-expert SwiGLU only above the configured dispatch size."""
    return enabled and m >= threshold


COMPUTE_HIFI2 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)
# Sparse prefill experts (unified_routed_expert_moe): LoFi measured closest to both the dense path and HF on real
# layers (HiFi2 / HiFi4 deviate more inside the fused kernel), and is DeepSeek's setting.
COMPUTE_SPARSE_EXPERTS = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)
# The routed experts' weight formats (gate / up, down) per QWEN38_MOE_EXPERT_WEIGHTS (tt/run_config.py).
# The decode expert matmuls are bound by DRAM bandwidth (gate / up 75.6 us at 72% of the peak, m = 32, bf8_b), so the
# bytes per weight set their time: a bfp4_b tile is ~576 B against ~1088 B for bf8_b. bfp4-gate-up keeps the down
# projection in bf8_b, as upstream DeepSeek V3 does (models/demos/deepseek_v3/tt/experts.py). The device cache file
# names carry the dtype, so each format has its own cache files.
EXPERT_WEIGHTS = {
    "bf8": (ttnn.bfloat8_b, ttnn.bfloat8_b),
    "bfp4": (ttnn.bfloat4_b, ttnn.bfloat4_b),
    "bfp4-gate-up": (ttnn.bfloat4_b, ttnn.bfloat8_b),
}
DEFAULT_EXPERT_WEIGHTS = "bfp4"


def expert_weights_name(cfg):
    """The EXPERT_WEIGHTS name of a MoE config's routed-expert dtypes, 'custom' for a pair without a name."""
    pair = (getattr(cfg, "expert_dtype", ttnn.bfloat8_b), getattr(cfg, "expert_down_dtype", ttnn.bfloat8_b))
    return next((name for name, dtypes in EXPERT_WEIGHTS.items() if dtypes == pair), "custom")


# Router logits decide the expert selection: keep them as exact as the matmul allows.
COMPUTE_HIFI4 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)

# Router weights: exact exp, fp32 accumulation.
COMPUTE_SOFTMAX_FP32 = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)

# Batched expert down projection [1, epd, m, I] x [1, epd, I, H]: 2D multicast over a 10x8 core grid (in0 along
# grid rows, in1 down grid columns), in0_block_w 10. Swept on Galaxy (H 2560, I 640, epd 16, bf8_b weights): 1.54x
# the default matmul at N=32 tokens per row (263 vs 406 us) and 1.50x at N=128 (567 vs 852 us), output bit-identical.
# Per-core M grows with the token count and L1 with it, so larger N (prefill) keeps the default config.
DOWN_GRID_COLS, DOWN_GRID_ROWS = 10, 8
DOWN_IN0_BLOCK_W = 10
DOWN_MAX_TOKENS_PER_ROW = 128  # largest swept N
# The routed path's intermediates stay in L1 up to this many dispatched rows: a decode step's 32 (one tile row), and a
# speculative verify step's 32 (k + 1) up to k = 3. Measured on the Galaxy 2026-11-26 (test_galaxy_moe_verify_rows,
# routed vs routed-l1): 0.662 / 0.755 / 0.833 -> 0.624 / 0.667 / 0.732 ms per layer at 64 / 96 / 128 rows (DRAM -> L1),
# i.e. -1.8 / -4.2 / -4.8 ms per 48-layer step; it fit in L1 next to the decode step's other buffers.
L1_ROUTED_MAX_ROWS = 4 * ttnn.TILE_SIZE
MAX_SUBBLOCK_TILES = 4  # out_subblock_h * out_subblock_w limit with fp32 dest accumulation
# A speculative verify step dispatches 32 (k + 1) rows (k <= 3: up to 4 tile rows). Its down projection runs as one
# call on the decode step's tuned routed_down program (matmul_configs DECODE_CONFIGS) widened to all of its tile rows
# (1D, per_core_M = m / 32: the weights are read once), where the default program ran before. Measured on the Galaxy
# 2026-11-26 (test_galaxy_moe_verify_rows, routed path, ms per layer at 64 / 96 / 128 rows): default 0.624 / 0.669 /
# 0.733, one tile row at a time on the 32-row program 0.571 / 0.696 / 0.838 (it reads the weights m / 32 times), this
# 0.506 / 0.552 / 0.618: -5.6 / -5.6 / -5.5 ms per 48-layer step vs the default. Neither changed the verify rows'
# rounding vs the plain step (75 / 10240 values differ either way: the cause is elsewhere).
VERIFY_DOWN_MAX_ROWS = L1_ROUTED_MAX_ROWS  # the swept verify widths


def verify_down_config(m, inter, hidden, experts_per_device, device_grid, weight_dtype):
    """The tuned routed_down 1D program for weight_dtype (matmul_configs DECODE_CONFIGS: routed_down_bfp4 on bfloat4_b
    weights, else routed_down) over m dispatched rows of a verify step (2 .. VERIFY_DOWN_MAX_ROWS / 32 whole tile
    rows), or None outside that range or when it fails matmul_configs.check on this device. On bfp4 weights the bfp4
    entry is bit-identical to the bf8 one and faster (one chip, traced): 83.3 -> 69.0 / 100.1 -> 77.0 / 120.3 -> 95.6
    us per call at 64 / 96 / 128 rows."""
    if not (m % ttnn.TILE_SIZE == 0 and ttnn.TILE_SIZE < m <= VERIFY_DOWN_MAX_ROWS):
        return None
    key = config_key("routed_down", weight_dtype)
    mm = replace(DECODE_MATMULS[key], m=m, k=inter, n=hidden, batch=experts_per_device)
    grid, in0_block_w = DECODE_CONFIGS[key]
    config = mcast_1d_config(mm, grid, in0_block_w)
    return None if check(mm, config, device_grid) else config


def verify_gate_config(m, hidden, width, weight_dtype, device_grid):
    """The tuned routed gate / up 1D program (matmul_configs DECODE_CONFIGS, bfloat4_b weights) over m dispatched rows
    of a verify step (2 .. VERIFY_DOWN_MAX_ROWS / 32 whole tile rows, per_core_M = m / 32), or None outside that range,
    without a tuned program for weight_dtype or when it fails matmul_configs.check on this device. It takes the
    active-expert mask (the default program cannot), and without a mask it beat the default program at these rows on
    the Galaxy, bit-identical: 66.9 -> 57.4 / 71.8 -> 62.5 / 77.4 -> 63.0 us per call at 64 / 96 / 128 rows."""
    if not (m % ttnn.TILE_SIZE == 0 and ttnn.TILE_SIZE < m <= VERIFY_DOWN_MAX_ROWS):
        return None
    key = config_key("routed_gate", weight_dtype)
    if key not in DECODE_CONFIGS:
        return None
    mm = replace(DECODE_MATMULS[key], m=m, k=hidden, n=width, weight_dtype=weight_dtype)
    grid, in0_block_w = DECODE_CONFIGS[key]
    config = mcast_1d_config(mm, grid, in0_block_w)
    return None if check(mm, config, device_grid) else config


def down_program_config(n, m, inter, hidden, device_grid):
    """2D multicast program config for the down projection of n tokens per row (m dispatched rows), or None
    (default matmul config) when the shape falls outside the swept range, does not split over the grid, or the
    device's compute grid (device_grid, a CoreCoord) is smaller than the grid."""
    mt, kt, nt = m // ttnn.TILE_SIZE, inter // ttnn.TILE_SIZE, hidden // ttnn.TILE_SIZE
    fits_grid = (
        m % ttnn.TILE_SIZE == 0 and mt % DOWN_GRID_ROWS == 0 and nt % DOWN_GRID_COLS == 0 and kt % DOWN_IN0_BLOCK_W == 0
    )
    device_has_grid = device_grid.x >= DOWN_GRID_COLS and device_grid.y >= DOWN_GRID_ROWS
    if n > DOWN_MAX_TOKENS_PER_ROW or not fits_grid or not device_has_grid:
        return None
    per_core_n = nt // DOWN_GRID_COLS
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(DOWN_GRID_COLS, DOWN_GRID_ROWS),
        in0_block_w=DOWN_IN0_BLOCK_W,
        out_subblock_h=1,
        out_subblock_w=max(d for d in range(1, MAX_SUBBLOCK_TILES + 1) if per_core_n % d == 0),
        per_core_M=mt // DOWN_GRID_ROWS,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


# Tilize of the combine output [k, 1, N, H]: as a 4D tensor it walks the k slots one after another (about k times one
# slot); as one [1, 1, k*N, H] matrix it also splits over rows. Measured on Galaxy (k 10, H 2560), output
# bit-identical: 125 -> 42 us at N=32 tokens per row, 249 -> 86 us at 128, 378 -> 121 us at 256; at 512 the 4D
# tilize is faster (136 vs 186 us), so larger N keeps it.
FLAT_TILIZE_MAX_TOKENS_PER_ROW = 256  # largest N measured where the flat tilize wins

# Fused shared expert decode matmul: the activation [N, H] width-sharded in L1 over this many cores (H / 5 = 512
# columns each), the weight DRAM-sharded over the banks. Five cores as upstream Qwen3.8-Flash-Next.
SHARED_FUSED_ACT_CORES = 5


def tilize_combine_output(combined):
    """ROW_MAJOR combine output [k, 1, N, H] -> TILE. Tilized as one [1, 1, k*N, H] matrix when each slot fills whole
    tile rows (the reshapes are then views) and N is in the range where that is faster."""
    k, _, n, hidden = combined.shape
    if n % ttnn.TILE_SIZE != 0 or n > FLAT_TILIZE_MAX_TOKENS_PER_ROW:
        return ttnn.to_layout(combined, ttnn.TILE_LAYOUT)
    flat = ttnn.to_layout(ttnn.reshape(combined, (1, 1, k * n, hidden)), ttnn.TILE_LAYOUT)
    return ttnn.reshape(flat, (k, 1, n, hidden))


def tile_weights(weights):
    """The routing weights in TILE layout for the k-sums that need it: weights itself if it is TILE, else a tilized copy
    (the caller frees it). ROW_MAJOR weights come from the fused router tail with ksum_rm_weights."""
    if weights.layout == ttnn.TILE_LAYOUT:
        return weights
    return ttnn.to_layout(weights, ttnn.TILE_LAYOUT)


def split_experts(act, epd, inter, memory_config, as_view):
    """[1, 1, m, epd*I] -> [1, epd, m, I] for the batched down projection. Returns (per-expert tensor, the tensor to
    free once the down projection has read it).

    as_view (m a multiple of one tile row, TILE layout, interleaved): within one tile row (32 dispatched rows), expert
    j's columns are tiles j*I/32 .. (j+1)*I/32 - 1 of that row, which is where [1, epd, 32, I] keeps expert j's tiles,
    so the split of one tile row is a view of its buffer (no op). At m == 32 (a decode step) that is all: act stays
    allocated until the down projection has read it through the view. At m > 32 (a speculative verify step's rows)
    each tile row is sliced off (a tile-aligned row slice), viewed, and the views concatenated on the token dim: m / 32
    slices and one concat instead of epd column slices and one concat (17 ops per layer at epd = 16; 3 at m = 64, 5 at
    m = 128); the same values, moved. Otherwise tile-aligned column slices + concat (reshape + permute pads the expert
    dim to a tile and was ~5x slower on hardware, decode, Galaxy); act is freed here."""
    m = act.shape[-2]
    T = ttnn.TILE_SIZE
    if as_view:
        assert m % T == 0 and act.layout == ttnn.TILE_LAYOUT and inter % T == 0
        if m == T:
            return ttnn.experimental.view(act, [1, epd, m, inter]), act
        width = act.shape[-1]
        blocks = [ttnn.slice(act, (0, 0, r * T, 0), (1, 1, (r + 1) * T, width)) for r in range(m // T)]
        ttnn.deallocate(act)
        views = [ttnn.experimental.view(b, [1, epd, T, inter]) for b in blocks]
        out = ttnn.concat(views, dim=2, memory_config=memory_config)
        for b in blocks:  # the views share these buffers
            ttnn.deallocate(b)
        return out, out
    per_expert = [ttnn.slice(act, (0, 0, 0, j * inter), (1, 1, m, (j + 1) * inter)) for j in range(epd)]
    ttnn.deallocate(act)
    out = ttnn.concat(per_expert, dim=1, memory_config=memory_config)
    for t in per_expert:
        ttnn.deallocate(t)
    return out, out


def weight_selector_constants(k, n):
    """The constant halves of the routing-weight selector of weighted_sum_over_k, as torch [1, 1, ., k * TILE]: slot j
    of token t is row j * TILE + t of the slot-per-tile-row flat matrix (one tile row per slot, whatever n), so
    expand[j, j' * TILE + t] = 1 if j' == j (repeats weight j over slot j's tile row), and
    mask[t', j * TILE + t] = 1 if t == t' (keeps each token's own row)."""
    T = ttnn.TILE_SIZE
    assert n <= T, f"the slot-per-tile-row selector takes up to {T} tokens per row, got {n}"
    cols = torch.arange(k * T)
    expand = (cols[None, :] // T == torch.arange(k)[:, None]).to(torch.bfloat16)
    mask = (cols[None, :] % T == torch.arange(n)[:, None]).to(torch.bfloat16)
    return expand[None, None], mask[None, None]


def weighted_sum_eltwise(combined, weights, memory_config):
    """sum_j weights[t, j] * combined[j, 0, t, :] as tilize, weights to [k, 1, N, 1], multiply and sum over k (the
    path without decode_glue). combined: the ROW_MAJOR combine output [k, 1, N, H]; weights [1, 1, N, k] (TILE).
    -> [1, 1, N, H] TILE."""
    k, _, n, _ = combined.shape
    tiled = tilize_combine_output(combined)
    w = ttnn.to_layout(weights, ttnn.ROW_MAJOR_LAYOUT)
    w = ttnn.permute(ttnn.reshape(w, (1, 1, n, k)), (3, 1, 2, 0))  # [k, 1, N, 1]
    w = ttnn.to_layout(w, ttnn.TILE_LAYOUT)
    weighted = ttnn.mul(tiled, w, memory_config=memory_config)
    ttnn.deallocate(tiled)
    ttnn.deallocate(w)
    partial = ttnn.sum(weighted, dim=0, keepdim=True)
    ttnn.deallocate(weighted)
    return partial


def flat_slot_rows(combined, memory_config):
    """The combine output [k, 1, N, H] (ROW_MAJOR) -> the matrix weighted_sum_over_k multiplies: TILE [1, 1, k * 32,
    H], slot j's tokens in rows j * 32 .. j * 32 + N - 1 and explicit zeros in the rest of its tile row: a row-major
    pad of each slot to 32 rows, a reshape (row-major: a view) and a tilize.

    Not tilize_with_val_padding + a reshape of its tiles: its output keeps the logical shape [k, 1, N, H] (the zeros
    are tile padding), so the reshape to [1, 1, k * 32, H] changes the volume and ttnn refuses it (TT_FATAL
    new_volume == old_volume, Galaxy 2026-11-27, test_moe_rows_bitwise_by_stage)."""
    k, _, n, hidden = combined.shape
    T = ttnn.TILE_SIZE
    padded = combined
    if n < T:
        padded = ttnn.pad(combined, [(0, 0), (0, 0), (0, T - n), (0, 0)], 0.0, memory_config=memory_config)
    rows = max(n, T)
    flat = ttnn.to_layout(ttnn.reshape(padded, (1, 1, k * rows, hidden)), ttnn.TILE_LAYOUT, memory_config=memory_config)
    if padded is not combined:
        ttnn.deallocate(padded)
    return flat


def weighted_sum_over_k(combined, weights, expand, mask, memory_config):
    """sum_j weights[t, j] * combined[j, 0, t, :] for every token t, as one matmul.

    combined: the ROW_MAJOR combine output [k, 1, N, H] (slot j of token t: its j-th expert's output, or 0), N <= 32;
    weights: the routing weights [1, 1, N, k] (TILE); expand, mask: weight_selector_constants(k, N) on the device.
    Each slot is zero-padded to one whole tile row and the slots flattened to rows j * 32 + t (tilized as one
    matrix); the selector S[t, j * 32 + t'] = weights[t, j] if t' == t else 0 (weights times expand, times mask) sums
    them: S @ flat, accumulated in fp32 (COMPUTE_HIFI4). A token's k terms are then one per K tile, in tile j, at its
    own row, for any N: the same accumulation for a plain step's 4 tokens per row and a verify step's 8 .. 16, so the
    rows round alike. Flattened at rows j * N + t (until 2026-11-27) a token's terms fell into 2 K tiles at N = 4 and
    3 .. 5 at N = 8 .. 16, and 65 / 10240 sums rounded differently (test_moe_rows_bitwise_by_stage). The padding is
    explicit zeros: a tile's padding is not, and S's zeros times a non-finite value would not be 0. -> [1, 1, N, H]
    TILE."""
    k, _, n, hidden = combined.shape
    T = ttnn.TILE_SIZE
    flat = flat_slot_rows(combined, memory_config)
    repeated = ttnn.matmul(weights, expand, compute_kernel_config=COMPUTE_HIFI4, memory_config=memory_config)
    selector = ttnn.mul(repeated, mask, memory_config=memory_config)
    ttnn.deallocate(repeated)
    out = ttnn.matmul(selector, flat, compute_kernel_config=COMPUTE_HIFI4, memory_config=memory_config)
    ttnn.deallocate(selector)
    ttnn.deallocate(flat)
    return out


def packed_local_experts(w, n_devices, experts_per_device, hidden, inter):
    """[E, I, H] (HF out x in) -> [1, devices, H, epd * I]: a device's experts side by side, expert j in columns
    j*I:(j+1)*I, so one 2D matmul serves all local experts. Also used by perf/prebuild_expert_cache.py."""
    return (
        w.transpose(1, 2)
        .reshape(n_devices, experts_per_device, hidden, inter)
        .permute(0, 2, 1, 3)
        .reshape(1, n_devices, hidden, experts_per_device * inter)
    )


def concat_shared_weights(gate, up, scale, tp):
    """[H, I] gate / up and [H, 1] scale -> [H, tp * (2 * I / tp + TILE)]: TP shard d is [gate_d | up_d | scale | 0],
    the scale column replicated into every shard and zero-padded to a tile, so one linear yields all three. The
    gate / up blocks are tile-aligned, so each keeps the bf8_b blocks of its separate weight. Same layout as upstream
    Qwen3.8-Flash-Next ttnn/fused/shared_expert."""
    hidden, inter = gate.shape
    local = inter // tp
    pad = torch.zeros(hidden, ttnn.TILE_SIZE - 1, dtype=gate.dtype)
    shards = [
        torch.cat([gate[:, d * local : (d + 1) * local], up[:, d * local : (d + 1) * local], scale, pad], dim=1)
        for d in range(tp)
    ]
    return torch.cat(shards, dim=1)


@dataclass(frozen=True)
class MoEConfig:
    hidden: int
    n_experts: int
    top_k: int
    inter: int  # routed expert intermediate size
    shared_inter: int
    norm_topk_prob: bool = True
    multicore_router: bool = False
    expert_dtype: object = ttnn.bfloat8_b  # routed gate / up weights
    expert_down_dtype: object = ttnn.bfloat8_b  # routed down weights
    # Dense routed-expert matmuls (decode, short prefill) in LoFi instead of HiFi2 (the fidelity check
    # with bfp4_b weights). Not a serving switch: the tests and latency runs compare the two.
    expert_lofi: bool = False
    tp_axis: int = 1  # shared-expert TP / final all_reduce axis
    ep_axis: int = 0  # dispatch / combine axis
    # Prefill (tokens per row a multiple of 64, at least sparse_min_tokens) through the sparse experts
    # (tt/sparse_moe.py) instead of every local expert on every dispatched row; both paths share the expert weights.
    sparse_prefill: bool = False
    batch_post_combine: bool = False
    sparse_min_tokens: int = SPARSE_MIN_TOKENS_PER_ROW
    # Shared expert gate/up/scale as one linear over the concatenated [gate | up | scale | 0] weight, then slices.
    fused_shared_expert: bool = False
    # Sparse path only: dispatch / combine with the store-and-forward fabric-2D ops (dispatch_fabric2d /
    # combine_fabric2d), which relay each token one hop at a time around the column's ring.
    sparse_fabric2d: bool = False
    # Most tokens per row a forward may take (the model's prefill pass: prefill_chunk per user, times the users of a
    # row in the one-user-per-chip layout). With sparse_fabric2d the dispatch buffers are allocated for it when the
    # MoE is built and never moved; None: allocated at the first sparse call for its token count.
    sparse_max_tokens: int | None = None
    # Fused routed gate/up SwiGLU, disabled by default.
    fused_routed_swiglu: bool = False
    fused_routed_swiglu_min_m: int = 256
    # Decode (the dispatched tokens fill at most one tile row): the routed path's intermediates in L1 instead of DRAM,
    # except the dispatch outputs (all_to_all_combine_untilize needs the metadata in DRAM).
    decode_l1: bool = False
    # Decode: fewer ops between the routed path's big ops. The expert split of the activations is a view instead of
    # 16 slices and a concat, and the routing-weighted sum over k is one matmul (weighted_sum_over_k) instead of the
    # weights' relayout, the multiply and the reduction.
    decode_glue: bool = False
    # Decode (one tile row of tokens): the router tail after the router matmul as one program
    # (tt/fused/router_tail.py) instead of the selection below; ROW_MAJOR uint16 ids, as all_to_all_dispatch takes them.
    fused_router_tail: bool = False
    # Decode with decode_glue: the weighted sum over k after the combine as one program (tt/fused/moe_ksum.py) instead
    # of weighted_sum_over_k's tilize, two selector ops and matmul.
    fused_ksum: bool = False
    # Decode with fused_router_tail + fused_ksum: the routing weights stay ROW_MAJOR from the router tail to the fused
    # k-sum, whose reader takes them as they are (no tilize of the weights per layer). Bitwise the same sum.
    ksum_rm_weights: bool = False
    # Decode (one tile row of dispatched tokens): the routed gate / up projections on the program config of
    # tt/matmul_configs.py instead of the default matmul program.
    decode_matmul_configs: bool = False
    # Decode and speculative verify steps (up to L1_ROUTED_MAX_ROWS dispatched rows): the routed gate / up / down
    # matmuls read only the weights of the experts some dispatched token selected (ttnn.matmul_active_groups on the
    # mask of tt/fused/expert_mask.py) instead of every local expert's. Needs the tuned 1D decode programs
    # (decode_matmul_configs, bfp4 weights for gate / up); a matmul without one runs as before. On by default.
    active_experts: bool = False

    @classmethod
    def from_args(cls, args, **overrides):
        weights = getattr(args, "moe_expert_weights", DEFAULT_EXPERT_WEIGHTS)
        if weights not in EXPERT_WEIGHTS:
            raise ValueError(f"expert weights {weights!r}: expected one of {sorted(EXPERT_WEIGHTS)}")
        gate_up_dtype, down_dtype = EXPERT_WEIGHTS[weights]
        kw = dict(
            expert_dtype=gate_up_dtype,
            expert_down_dtype=down_dtype,
            hidden=args.dim,
            n_experts=args.moe_num_experts,
            top_k=args.moe_top_k,
            inter=args.moe_intermediate_size,
            shared_inter=args.moe_shared_intermediate_size,
            norm_topk_prob=args.moe_norm_topk_prob,
            multicore_router=getattr(args, "moe_multicore_router", False),
            tp_axis=getattr(args, "tp_axis", 1),
            sparse_prefill=getattr(args, "moe_sparse_prefill", False),
            sparse_min_tokens=getattr(args, "moe_sparse_min_tokens", SPARSE_MIN_TOKENS_PER_ROW),
            batch_post_combine=getattr(args, "moe_batch_post_combine", False),
            fused_shared_expert=getattr(args, "moe_fused_shared_expert", False),
            sparse_fabric2d=getattr(args, "moe_sparse_fabric2d", False),
            fused_routed_swiglu=(
                os.getenv("TT_QWEN38_FUSED_ROUTED_SWIGLU", "0") == "1"
                or getattr(args, "moe_fused_routed_swiglu", False)
            ),
            fused_routed_swiglu_min_m=int(os.getenv("TT_QWEN38_FUSED_ROUTED_SWIGLU_MIN_M", "256")),
            decode_l1=getattr(args, "moe_decode_l1", False),
            decode_glue=getattr(args, "moe_decode_glue", False),
            fused_router_tail=getattr(args, "moe_fused_router_tail", False),
            fused_ksum=getattr(args, "moe_fused_ksum", False),
            ksum_rm_weights=getattr(args, "moe_ksum_rm_weights", False),
            decode_matmul_configs=getattr(args, "moe_decode_matmul_configs", False),
            active_experts=getattr(args, "moe_active_experts", False),
        )
        kw.update(overrides)
        return cls(**kw)


# The expert selection a MoE layer runs (Qwen38MoE.router_path), as the active-configuration line, the router call
# counters (Qwen38MoE.router_calls) and the log name it.
# Multicore TopK16 (ttnn.experimental.topk_large_indices) cut to Top10, the FP32 logits of the ten gathered. Its indices
# come from the TopK XL compute kernel, not from an index tile written by a dataflow kernel, so the NoC-built index tile
# of the topk / sort / sampling readers (upstream tt-metal #53618) does not change it.
ROUTER_MULTICORE = "multicore_topk16"
# BF16 ttnn.topk Top10 (its reader builds the index tile), the FP32 logits of the ten gathered.
ROUTER_TOPK = "topk"
# Without norm_topk_prob: ttnn.topk over the softmax probabilities (multicore_router does not apply).
ROUTER_TOPK_PROBS = "topk_probs"
# Decode with fused_router_tail: softmax over all experts, top-k of the FP32 probabilities, renormalized, one program.
ROUTER_FUSED_TAIL = "fused_tail"
ROUTER_DESCRIPTIONS = {
    ROUTER_MULTICORE: "multicore TopK16 (topk_large_indices) -> Top10, FP32 logits gathered",
    ROUTER_TOPK: "BF16 ttnn.topk Top10, FP32 logits gathered",
    ROUTER_TOPK_PROBS: "ttnn.topk Top10 of the softmax probabilities",
    ROUTER_FUSED_TAIL: "fused router tail: softmax, Top10 of the FP32 probabilities, renormalized, one program",
}

_LOGGED_PATHS = set()
_LOGGED_ROUTERS = set()


def router_path(cfg):
    """The expert selection a MoE of this config runs (ROUTER_*)."""
    if not cfg.norm_topk_prob:
        return ROUTER_TOPK_PROBS
    return ROUTER_MULTICORE if cfg.multicore_router else ROUTER_TOPK


def _log_router(path):
    """Log the expert selection the MoE layers run, once per path per process (a traced decode logs it at capture)."""
    if path in _LOGGED_ROUTERS:
        return
    _LOGGED_ROUTERS.add(path)
    logger.info(f"MoE router: {path} ({ROUTER_DESCRIPTIONS[path]})")


def _log_path(n, sparse_on, sparse):
    """Log which routed-expert path n tokens per row take, once per (n, switch) per process."""
    if n == 1 or (n, sparse_on) in _LOGGED_PATHS:
        return
    _LOGGED_PATHS.add((n, sparse_on))
    why = "" if sparse or not sparse_on else " (below the sparse minimum or not a multiple of 64)"
    logger.info(f"MoE prefill of {n} tokens per row: {'sparse' if sparse else 'dense'} experts{why}")


def expert_mapping(mesh, n_experts):
    """[1, 1, E, D] one-hot expert -> device (row-major device ids), replicated, as all_to_all expects."""
    nd = mesh.get_num_devices()
    mapping = torch.eye(nd, dtype=torch.int32).repeat_interleave(n_experts // nd, dim=0)[None, None]
    return ttnn.from_torch(
        mapping,
        device=mesh,
        dtype=ttnn.uint16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


class Qwen38MoE:
    def __init__(self, mesh, cfg: MoEConfig, sd, cache_dir=None, async_tp_reducer=None, fabric2d_buffers=None):
        """sd: one layer's MoE weights with HF names relative to `mlp.` (gate.weight, experts.gate_up_proj, ...);
        a lazy mapping (Qwen4ExpCheckpoint.layer(i).sub(f"layers.{i}.mlp.")) is read only for uncached weights.
        cache_dir: device-weight cache directory (e.g. args.layer_cache_dir(i) / "mlp").
        fabric2d_buffers: the model's sparse_moe.Fabric2dBuffers shared by its MoE layers (None: allocate our own)."""
        self.mesh = mesh
        self.cfg = cfg
        self.async_tp_reducer = async_tp_reducer
        self.grid = mesh.compute_with_storage_grid_size()

        # Select routing implementation once, before TTNN trace capture.
        if cfg.multicore_router and cfg.top_k != 10:
            raise ValueError("Multicore MoE router currently requires top_k=10")
        self.router_path = router_path(cfg)
        if cfg.multicore_router and self.router_path != ROUTER_MULTICORE:
            logger.warning(f"multicore_router is on but the router selects over probabilities: {self.router_path} runs")
        # route() calls per expert selection that ran, counted by the selection itself; in a traced decode the
        # capture's calls, whose ops every replay runs.
        self.router_calls = collections.Counter()
        self._use_multicore_router = self.router_path == ROUTER_MULTICORE
        self._select_router_logits = (
            self._select_router_logits_multicore if self._use_multicore_router else self._select_router_logits_standard
        )
        # The fused router tail's index tiles and lane cores, made before any trace capture and owned by this MoE.
        self._router_tail = fused_router_tail.prepare(mesh) if cfg.fused_router_tail else None
        rows, cols = mesh.shape
        nd = rows * cols
        if cfg.n_experts % nd != 0:
            raise ValueError(f"{cfg.n_experts} experts do not split over {nd} devices")
        if cfg.shared_inter % (cols * ttnn.TILE_SIZE) != 0:
            raise ValueError(
                f"shared expert intermediate {cfg.shared_inter} does not split into {cols} tile-aligned TP shards"
            )
        self.experts_per_device = cfg.n_experts // nd
        self.ep_size = mesh.shape[cfg.ep_axis]

        def cached(name, dtype, layout):
            """True when ttnn.as_tensor will load this weight from its device cache file."""
            if cache_dir is None:
                return False
            return Path(f"{cache_dir / name}_dtype_{dtype.name}_layout_{layout.name}.tensorbin").is_file()

        def put(
            make, mapper, name, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
        ):
            # make() builds the host tensor from the checkpoint. With a cached device tensor it is not
            # called, so a lazy state dict never reads the (~5 GB per layer) expert weights from disk.
            t = None if cached(name, dtype, layout) else make().contiguous()
            return ttnn.as_tensor(
                t,
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=None if cache_dir is None else str(cache_dir / name),
            )

        replicate = ttnn.ReplicateTensorToMesh(mesh)
        tp_dims = lambda d: (None, d) if cfg.tp_axis == 1 else (d, None)
        tp_shard = lambda d: ttnn.ShardTensor2dMesh(mesh, mesh_shape=(rows, cols), dims=tp_dims(d))
        expert_shard = ttnn.ShardTensorToMesh(mesh, dim=1)  # expert dim over all devices, row-major
        gate_up = functools.lru_cache(maxsize=1)(lambda: sd["experts.gate_up_proj"])  # [E, 2I, H], read once
        inter = cfg.inter

        # Router (replicated; every device routes its row's tokens).
        self.w_router = put(lambda: sd["gate.weight"].float().T[None, None], replicate, "router")  # [1,1,H,E]

        # Routed experts: [E, 2I, H] -> gate/up packed per device [1, nd, H, epd * I] (a device's experts side by
        # side, expert j in columns j*I:(j+1)*I), so one 2D matmul serves all local experts; down [E, H, I] ->
        # [1, E, I, H]. I is tile-aligned, so packing keeps every block-float block of the per-expert layout.
        epd = self.experts_per_device

        def packed(w):  # [E, I, H] -> [1, nd, H, epd * I]
            return packed_local_experts(w, nd, epd, cfg.hidden, inter)

        self.w_gate = put(lambda: packed(gate_up()[:, :inter]), expert_shard, "experts_gate_packed", cfg.expert_dtype)
        self.w_up = put(lambda: packed(gate_up()[:, inter:]), expert_shard, "experts_up_packed", cfg.expert_dtype)

        # prepare fused gate/up weights only when enabled.
        # Preserve the original tensors for sparse prefill and decode.
        self.fused_routed_swiglu = cfg.fused_routed_swiglu
        self.fused_routed_swiglu_min_m = cfg.fused_routed_swiglu_min_m
        if self.fused_routed_swiglu_min_m < 1:
            raise ValueError("fused SwiGLU threshold must be positive")
        self.w_gate_up_fused = None
        self.fused_routed_mm_cfg = (
            ttnn.MinimalMatmulConfig(
                M_block_size=int(os.getenv("TT_QWEN38_FUSED_MM_M_BLOCK", "8")),
                K_block_size=int(os.getenv("TT_QWEN38_FUSED_MM_K_BLOCK", "8")),
                N_block_size=int(os.getenv("TT_QWEN38_FUSED_MM_N_BLOCK", "16")),
                subblock_h=int(os.getenv("TT_QWEN38_FUSED_MM_SUBBLOCK_H", "1")),
                subblock_w=int(os.getenv("TT_QWEN38_FUSED_MM_SUBBLOCK_W", "4")),
                compute_with_storage_grid_size=self.grid,
            )
            if self.fused_routed_swiglu
            else None
        )

        if self.fused_routed_swiglu:

            def packed_fused_gate_up():
                weights = gate_up()
                gate = packed(weights[:, :inter])
                up = packed(weights[:, inter:])

                width = epd * inter
                gate = gate.reshape(nd * cfg.hidden, width)
                up = up.reshape(nd * cfg.hidden, width)

                combined = torch.cat([gate, up], dim=-1)

                if width % 32 != 0:
                    raise ValueError(f"expert width {width} is not tile-aligned")

                if combined.shape != (nd * cfg.hidden, 2 * width):
                    raise ValueError(f"unexpected packed shape {combined.shape}")

                fused = prepare_for_fused_swiglu(
                    combined,
                    ndev=1,
                    gate_is_first=True,
                )
                return fused.reshape(1, nd, cfg.hidden, 2 * width)

            self.w_gate_up_fused = put(
                packed_fused_gate_up,
                expert_shard,
                "experts_gate_up_fused_swiglu",
                cfg.expert_dtype,
            )

        gate_up.cache_clear()
        self.w_down = put(
            lambda: sd["experts.down_proj"].transpose(1, 2)[None], expert_shard, "experts_down", cfg.expert_down_dtype
        )
        # The dense routed path's matmuls (decode and the prefill passes below the sparse minimum).
        self.expert_compute = COMPUTE_SPARSE_EXPERTS if cfg.expert_lofi else COMPUTE_HIFI2
        # Sparse prefill experts (tt/sparse_moe.py) read these same packed weights: no second copy.
        self.sparse = (
            SparseRoutedExperts(
                mesh,
                cfg,
                self.w_gate,
                self.w_up,
                self.w_down,
                compute_kernel_config=COMPUTE_SPARSE_EXPERTS,
                fabric2d_buffers=fabric2d_buffers,
            )
            if cfg.sparse_prefill
            else None
        )

        # Shared expert: column-parallel gate/up, row-parallel down over the TP axis.
        self.w_sh_down = put(
            lambda: sd["shared_expert.down_proj.weight"].T[None, None], tp_shard(-2), "shared_down", ttnn.bfloat8_b
        )
        # Fused shared expert: gate / up / scale as one bf8_b weight [1,1,H,2*I/tp+TILE] per device, width-sharded
        # over the DRAM banks. Decode runs it as one DRAM-sharded matmul, prefill as a 2D matmul on the same weight.
        # Only one of the two forms is loaded: the fused weight, or the separate gate / up / scale weights.
        if cfg.fused_shared_expert:
            self.w_sh_gate = self.w_sh_up = self.w_sh_scale = None
            if cfg.hidden % (SHARED_FUSED_ACT_CORES * ttnn.TILE_SIZE) != 0:
                raise ValueError(
                    f"hidden {cfg.hidden} does not split into {SHARED_FUSED_ACT_CORES} tile-aligned shards"
                )
            fused_width = 2 * (cfg.shared_inter // mesh.shape[cfg.tp_axis]) + ttnn.TILE_SIZE
            self.w_sh_gate_up_scale = put(
                lambda: concat_shared_weights(
                    sd["shared_expert.gate_proj.weight"].float().T,
                    sd["shared_expert.up_proj.weight"].float().T,
                    sd["shared_expert_gate.weight"].float().T,
                    mesh.shape[cfg.tp_axis],
                )[None, None],
                tp_shard(-1),
                "shared_gate_up_scale_dramshard",
                ttnn.bfloat8_b,
                memory_config=tpc.create_dram_sharded_mem_config(cfg.hidden, fused_width),
            )
            self.sh_fused_act_memcfg = ttnn.create_sharded_memory_config(
                shape=(ttnn.TILE_SIZE, cfg.hidden // SHARED_FUSED_ACT_CORES),
                core_grid=ttnn.CoreGrid(x=SHARED_FUSED_ACT_CORES, y=1),
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self.sh_fused_progcfg = tpc.create_dram_sharded_matmul_program_config(
                ttnn.TILE_SIZE, cfg.hidden, fused_width, num_cores=SHARED_FUSED_ACT_CORES
            )
        else:
            self.w_sh_gate = put(
                lambda: sd["shared_expert.gate_proj.weight"].T[None, None],
                tp_shard(-1),
                "shared_gate",
                ttnn.bfloat8_b,
            )
            self.w_sh_up = put(
                lambda: sd["shared_expert.up_proj.weight"].T[None, None], tp_shard(-1), "shared_up", ttnn.bfloat8_b
            )
            self.w_sh_scale = put(
                lambda: sd["shared_expert_gate.weight"].float().T[None, None], replicate, "shared_scale"
            )  # [1,1,H,1]
            self.w_sh_gate_up_scale = None

        self.mapping = expert_mapping(mesh, cfg.n_experts)
        # Each chip's first expert id, for the readers of the active-expert programs (made before any trace capture).
        self._expert_base = expert_mask.local_expert_base(mesh, epd) if cfg.active_experts else None
        # The routing-weight selector's constants per token count (weighted_sum_over_k), built here for the decode
        # token counts (one token per row; one per user of a row with one user per chip) so that no trace capture
        # has to create them; another decode token count builds its own on its first (eager) call.
        self._weight_selectors = {}
        if cfg.decode_glue:
            for n in sorted({1, cols}):
                self._weight_selector(n)

    # ------------------------------------------------------------------------------------------ router

    def _count_router(self, path):
        self.router_calls[path] += 1
        _log_router(path)

    def _select_router_logits_multicore(self, logits):
        """Experimental direct Top10 from sorted multicore Top16."""
        bf16 = row_major = indices16 = indices16_tiled = None
        refined_ids = selected = ids = None
        success = False
        self._count_router(ROUTER_MULTICORE)

        try:
            bf16 = ttnn.typecast(
                logits,
                ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            # TEN-83: avoid a redundant conversion when the router
            # already supplies ROW_MAJOR logits. The multicore TopK
            # kernel consumes ROW_MAJOR BF16 input.
            row_major = bf16 if bf16.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.to_layout(bf16, ttnn.ROW_MAJOR_LAYOUT)
            indices16 = ttnn.experimental.topk_large_indices(row_major, k=16)
            indices16_tiled = ttnn.to_layout(indices16, ttnn.TILE_LAYOUT)

            refined_ids = ttnn.slice(
                indices16_tiled,
                [0, 0, 0, 0],
                [
                    int(indices16_tiled.shape[0]),
                    int(indices16_tiled.shape[1]),
                    int(indices16_tiled.shape[2]),
                    self.cfg.top_k,
                ],
            )

            selected = ttnn.gather(
                logits,
                dim=-1,
                index=refined_ids,
            )
            # route() returns uint16 ids, as ttnn.topk does: the sparse prefill MoE's masked_bincount and the decode
            # all_to_all_dispatch take only uint16 (topk_large_indices gives wider ones).
            ids = refined_ids if refined_ids.dtype == ttnn.uint16 else ttnn.typecast(refined_ids, ttnn.uint16)

            success = True
            return ids, selected

        finally:
            tensors = [
                bf16,
                indices16,
                indices16_tiled,
            ]
            if ids is not None and ids is not refined_ids:
                tensors.append(refined_ids)  # the uint16 copy is returned

            # TEN-83: row_major may alias bf16 when no layout
            # conversion is required. Deallocate it only once.
            if row_major is not bf16:
                tensors.append(row_major)

            if not success:
                tensors.extend([ids if ids is not None else refined_ids, selected])

            for tensor in tensors:
                if tensor is not None:
                    ttnn.deallocate(tensor)

    def _select_router_logits_standard(self, logits):
        """Select experts with BF16 TopK and recover original FP32 logits."""
        logits_bf16 = values = indices = selected = None
        success = False
        self._count_router(ROUTER_TOPK)

        try:
            logits_bf16 = ttnn.typecast(
                logits,
                ttnn.bfloat16,
            )

            values, indices = ttnn.topk(
                logits_bf16,
                k=self.cfg.top_k,
                dim=-1,
                largest=True,
                sorted=True,
            )

            selected = ttnn.gather(
                logits,
                dim=-1,
                index=indices,
            )

            success = True
            return indices, selected

        finally:
            tensors = [logits_bf16, values]

            if not success:
                tensors.extend([indices, selected])

            for tensor in tensors:
                if tensor is not None:
                    ttnn.deallocate(tensor)

    def _decode_config(self, name, x, w, batch=1):
        """The tuned decode program config of matmul `name` (tt/matmul_configs.py) for x [.., m, k] x w [.., k, n],
        or None (the default program) with QWEN38_DECODE_MATMUL_CONFIGS off or outside decode (more than one tile
        row)."""
        return call_program_config(self.cfg.decode_matmul_configs, name, x, w, self.grid, batch=batch)

    def route(self, x):
        """Route tokens to experts and compute routing weights."""
        cfg = self.cfg

        logits = None
        kept = None
        weights_fp32 = None
        probs_fp32 = None
        probs = None
        indices = None
        weights = None
        success = False

        try:
            logits = ttnn.linear(
                x,
                self.w_router,
                program_config=self._decode_config("router", x, self.w_router),
                compute_kernel_config=COMPUTE_HIFI4,
                dtype=ttnn.float32,
            )

            if cfg.fused_router_tail and fused_router_tail.supports(
                logits, n_experts=cfg.n_experts, top_k=cfg.top_k, norm_topk_prob=cfg.norm_topk_prob
            ):
                self._count_router(ROUTER_FUSED_TAIL)
                weights_rm, indices = fused_router_tail.router_tail(logits, self._router_tail, top_k=cfg.top_k)
                # The ids stay ROW_MAJOR uint16 for the dispatch. The fused k-sum takes ROW_MAJOR weights
                # (ksum_rm_weights); the other k-sums take TILE ones (_routed_partial tilizes them if it needs to).
                if self.keeps_row_major_weights:
                    weights = weights_rm
                else:
                    weights = ttnn.to_layout(weights_rm, ttnn.TILE_LAYOUT)
                    ttnn.deallocate(weights_rm)

            elif cfg.norm_topk_prob:
                indices, kept = self._select_router_logits(logits)

                weights_fp32 = ttnn.softmax(
                    kept,
                    dim=-1,
                    numeric_stable=True,
                    compute_kernel_config=COMPUTE_SOFTMAX_FP32,
                )
                weights = ttnn.typecast(weights_fp32, ttnn.bfloat16)

            else:
                self._count_router(ROUTER_TOPK_PROBS)
                probs_fp32 = ttnn.softmax(
                    logits,
                    dim=-1,
                    numeric_stable=True,
                    compute_kernel_config=COMPUTE_SOFTMAX_FP32,
                )
                probs = ttnn.typecast(probs_fp32, ttnn.bfloat16)

                weights, indices = ttnn.topk(
                    probs,
                    k=cfg.top_k,
                    dim=-1,
                    largest=True,
                    sorted=True,
                )

            success = True
            return indices, weights

        finally:
            for tensor in (logits, kept, weights_fp32, probs_fp32, probs):
                if tensor is not None:
                    ttnn.deallocate(tensor)

            if not success:
                for tensor in (indices, weights):
                    if tensor is not None:
                        ttnn.deallocate(tensor)

    # ----------------------------------------------------------------------------------------- experts
    def _weight_selector(self, n):
        """weight_selector_constants(top_k, n) on the device, replicated, cached per n."""
        if n not in self._weight_selectors:
            self._weight_selectors[n] = tuple(
                ttnn.from_torch(
                    t,
                    device=self.mesh,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
                for t in weight_selector_constants(self.cfg.top_k, n)
            )
        return self._weight_selectors[n]

    @property
    def keeps_row_major_weights(self):
        """Whether route() hands the fused router tail's ROW_MAJOR weights on as they are (to the fused k-sum)."""
        cfg = self.cfg
        return cfg.ksum_rm_weights and cfg.fused_ksum and cfg.decode_glue

    def _routed_memory_config(self, m):
        """Where the routed path keeps its intermediates for m dispatched rows: L1 at decode and at a speculative
        verify step's few rows per user (decode_l1, at most L1_ROUTED_MAX_ROWS), else DRAM."""
        return ttnn.L1_MEMORY_CONFIG if self.cfg.decode_l1 and m <= L1_ROUTED_MAX_ROWS else ttnn.DRAM_MEMORY_CONFIG

    def _routed_partial(self, x, indices, weights):
        """Routed experts of this column for the row's N tokens -> [1,1,N,H] partial (sum over columns = output)."""
        cfg = self.cfg
        n = x.shape[-2]
        k = cfg.top_k
        epd = self.experts_per_device
        m = n * self.ep_size
        mem = self._routed_memory_config(m)

        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
        # all_to_all_dispatch takes ROW_MAJOR uint16 indices [1, 1, N, k]. The fused router tail returns them in that
        # form: use them as they are (the caller frees them); the other selections return TILE ids to convert.
        own_idx = not (indices.layout == ttnn.ROW_MAJOR_LAYOUT and indices.dtype == ttnn.uint16)
        if own_idx:
            # topk already returns uint16 indices [1, 1, N, k], the dtype and shape all_to_all_dispatch expects.
            idx_rm = ttnn.to_layout(ttnn.reshape(indices, (1, 1, n, k)), ttnn.ROW_MAJOR_LAYOUT, memory_config=mem)
            # all_to_all_dispatch requires UINT16 expert indices.
            if idx_rm.dtype != ttnn.uint16:
                idx_u16 = ttnn.typecast(idx_rm, ttnn.uint16, memory_config=mem)
                ttnn.deallocate(idx_rm)
                idx_rm = idx_u16
        else:
            # Used as they are, without a reshape that could turn into a copy nobody frees.
            if tuple(int(v) for v in indices.shape) != (1, 1, n, k):
                raise ValueError(f"ROW_MAJOR uint16 expert ids must be [1, 1, {n}, {k}], got {list(indices.shape)}")
            idx_rm = indices

        # Tokens of all ep_size rows of this column, gathered to the chips holding their experts. Both outputs stay in
        # DRAM: they share one memory config, and all_to_all_combine_untilize reads the metadata one DRAM bank at a time
        # (it requires DRAM-interleaved metadata).
        dispatched, metadata = ttnn.all_to_all_dispatch(
            x_rm,
            idx_rm,
            self.mapping,
            cluster_axis=cfg.ep_axis,
            output_concat_dim=2,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(x_rm)
        if own_idx:
            ttnn.deallocate(idx_rm)

        h = ttnn.to_layout(ttnn.reshape(dispatched, (1, 1, m, cfg.hidden)), ttnn.TILE_LAYOUT, memory_config=mem)
        ttnn.deallocate(dispatched)
        # With active_experts at decode: the experts some dispatched token selected, for the expert matmuls to skip
        # the others (their outputs are not written; the combine reads no unselected expert's rows).
        mask = self._active_expert_mask(m, metadata)
        out = self._dense_experts(h, n, m, mem, mask)
        if mask is not None:
            ttnn.deallocate(mask)
        # Untilize only the 32-row blocks the combine reads (rows of experts some token selected), not the whole
        # expert output; the other rows stay unwritten.
        out_tiled = ttnn.reshape(out, (epd, 1, m, cfg.hidden))
        out = ttnn.all_to_all_combine_untilize(out_tiled, metadata, self.mapping, memory_config=mem)
        ttnn.deallocate(out_tiled)

        combined = ttnn.all_to_all_combine(
            out,
            metadata,
            self.mapping,
            cluster_axis=cfg.ep_axis,
            output_shard_dim=2,
            memory_config=mem,
            fast_metadata_scan=True,
        )  # [k, 1, N, H]: slot j holds expert idx[j]'s output if that expert lives on this column, else 0
        ttnn.deallocate(out)
        ttnn.deallocate(metadata)

        if cfg.decode_glue and n <= ttnn.TILE_SIZE and cfg.fused_ksum and moe_ksum.supports(combined, weights):
            partial = moe_ksum.weighted_k_sum(combined, weights, mem)  # TILE or ROW_MAJOR weights
            ttnn.deallocate(combined)
            return partial
        weights_tile = tile_weights(weights)
        try:
            if cfg.decode_glue and n <= ttnn.TILE_SIZE:
                expand, mask = self._weight_selector(n)
                partial = weighted_sum_over_k(combined, weights_tile, expand, mask, mem)
                ttnn.deallocate(combined)
                return partial
            return weighted_sum_eltwise(combined, weights_tile, mem)
        finally:
            if weights_tile is not weights:
                ttnn.deallocate(weights_tile)

    def _active_expert_mask(self, m, metadata):
        """The mask of the local experts some dispatched token selected (tt/fused/expert_mask.py) with active_experts
        on, for a decode step (one tile row of dispatched tokens) and a speculative verify step (whole tile rows up to
        L1_ROUTED_MAX_ROWS), else None."""
        if not (
            self.cfg.active_experts
            and (m <= ttnn.TILE_SIZE or (m % ttnn.TILE_SIZE == 0 and m <= L1_ROUTED_MAX_ROWS))
            and expert_mask.supports(metadata, self._expert_base, self.experts_per_device)
        ):
            return None
        return expert_mask.active_mask(metadata, self._expert_base, self.experts_per_device)

    def _expert_matmul(self, x, w, program_config, mem, mask, group_tiles):
        """An expert matmul of the dense routed path. With mask (active_experts) on a 1D in0-multicast
        program: only the column groups of group_tiles tiles the mask marks, i.e. the selected experts."""
        skips = (
            mask is not None
            and isinstance(program_config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
            and program_config.mcast_in0
        )
        if skips:
            return ttnn.matmul_active_groups(
                x,
                w,
                mask,
                active_group_tiles=group_tiles,
                program_config=program_config,
                compute_kernel_config=self.expert_compute,
                memory_config=mem,
            )
        return ttnn.matmul(
            x, w, program_config=program_config, compute_kernel_config=self.expert_compute, memory_config=mem
        )

    def _dense_experts(self, h, n, m, mem, mask=None):
        """Every local expert on every dispatched row: h [1, 1, m, H] -> [1, epd, m, H] (h freed). With mask
        (_active_expert_mask): only the experts it marks; the others' outputs are not written."""
        cfg, epd = self.cfg, self.experts_per_device
        # Every local expert runs on every dispatched token; combine keeps only the outputs of the experts each
        # token actually selected. Gate/up of all local experts are one 2D matmul each ([m, H] x [H, epd*I]).
        # use fused SwiGLU for sufficiently large dispatched batches.
        if _use_fused_routed_swiglu(self.fused_routed_swiglu, m, self.fused_routed_swiglu_min_m):
            act = ttnn.experimental.minimal_matmul(
                input_tensor=h,
                weight_tensor=self.w_gate_up_fused,
                config=self.fused_routed_mm_cfg,
                compute_kernel_config=self.expert_compute,
                memory_config=mem,
                dtype=ttnn.bfloat16,
                fuse_swiglu=True,
            )
            ttnn.deallocate(h)
            expected_shape = (1, 1, m, epd * cfg.inter)
            if tuple(act.shape) != expected_shape:
                raise RuntimeError(f"fused output shape {tuple(act.shape)}, " f"expected {expected_shape}")
        else:
            # The default program: at decode it beat every swept config (tt/matmul_configs.py DECODE_CONFIGS).
            # A tuned config when tt/matmul_configs.py has one for this weight dtype; else the default program.
            gate_up_config = self._decode_config("routed_gate", h, self.w_gate)
            if gate_up_config is None and cfg.decode_matmul_configs:
                # A verify step's rows: the tuned decode program over all of them (the 1D program the mask needs).
                gate_up_config = verify_gate_config(m, cfg.hidden, epd * cfg.inter, self.w_gate.dtype, self.grid)
            expert_tiles = cfg.inter // ttnn.TILE_SIZE  # an expert's columns of the packed gate / up weight
            gate = self._expert_matmul(h, self.w_gate, gate_up_config, mem, mask, expert_tiles)
            up = self._expert_matmul(h, self.w_up, gate_up_config, mem, mask, expert_tiles)
            ttnn.deallocate(h)
            act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=mem)
            ttnn.deallocate(gate)
            ttnn.deallocate(up)
        return self._routed_down(act, n, m, mem, mask)

    def _down_config(self, per_expert_act, n, m):
        """The program of the batched expert down projection at m dispatched rows (None: the default program): the
        swept 2D config, else the decode step's tuned routed_down at one tile row, else at verify shapes the same
        program over all of its rows (verify_down_config), with the tuned decode configs on."""
        cfg, epd = self.cfg, self.experts_per_device
        return (
            down_program_config(n, m, cfg.inter, cfg.hidden, self.grid)
            or self._decode_config("routed_down", per_expert_act, self.w_down, batch=epd)
            or (
                verify_down_config(m, cfg.inter, cfg.hidden, epd, self.grid, cfg.expert_down_dtype)
                if cfg.decode_matmul_configs
                else None
            )
        )

    def _routed_down(self, act, n, m, mem, mask=None):
        """The batched expert down projection of act [1, 1, m, epd*I] -> [1, epd, m, H] (act freed). With mask: only
        the batch entries (experts) it marks."""
        cfg, epd = self.cfg, self.experts_per_device
        # By tile-row views when that takes fewer ops than one slice per expert (m / 32 row slices < epd: decode and
        # verify shapes; a prefill's thousands of rows keep the expert slices).
        by_rows = m % ttnn.TILE_SIZE == 0 and m // ttnn.TILE_SIZE < epd
        per_expert_act, act = split_experts(act, epd, cfg.inter, mem, as_view=cfg.decode_glue and by_rows)
        out = self._expert_matmul(
            per_expert_act,
            self.w_down,
            self._down_config(per_expert_act, n, m),
            mem,
            mask,
            cfg.hidden // ttnn.TILE_SIZE,  # one group per batch entry: an expert's whole output
        )
        ttnn.deallocate(act)
        return out

    def _shared_projections_fused(self, x):
        """gate / up [1,1,N,I/tp] and the scale logit [1,1,N,1] of this column from one linear over the fused
        [gate | up | scale | 0] weight, sliced. N <= 32: DRAM-sharded matmul; larger N: 2D matmul."""
        n = x.shape[-2]
        local = self.cfg.shared_inter // self.mesh.shape[self.cfg.tp_axis]
        fused = tpc.sharded_decode_matmul(
            x,
            self.w_sh_gate_up_scale,
            COMPUTE_HIFI2,
            self.sh_fused_progcfg,
            self.sh_fused_act_memcfg,
            tpc.create_prefill_matmul_program_config,
            self.cfg.hidden,
        )  # [1,1,N,2*local+TILE], DRAM interleaved
        gate = ttnn.slice(fused, (0, 0, 0, 0), (1, 1, n, local))
        up = ttnn.slice(fused, (0, 0, 0, local), (1, 1, n, 2 * local))
        logit = ttnn.slice(fused, (0, 0, 0, 2 * local), (1, 1, n, 2 * local + 1))
        ttnn.deallocate(fused)
        return gate, up, logit

    def _shared_partial(self, x):
        """This column's slice of the gated shared expert -> [1,1,N,H] partial."""
        if self.w_sh_gate_up_scale is not None:
            gate, up, logit = self._shared_projections_fused(x)
        else:
            gate_up_config = self._decode_config("shared_gate", x, self.w_sh_gate)
            gate = ttnn.linear(x, self.w_sh_gate, program_config=gate_up_config, compute_kernel_config=COMPUTE_HIFI2)
            up = ttnn.linear(x, self.w_sh_up, program_config=gate_up_config, compute_kernel_config=COMPUTE_HIFI2)
            logit = None
        act = ttnn.mul(gate, up, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        ttnn.deallocate(gate)
        ttnn.deallocate(up)
        down = ttnn.linear(
            act,
            self.w_sh_down,
            program_config=self._decode_config("shared_down", act, self.w_sh_down),
            compute_kernel_config=COMPUTE_HIFI2,
        )
        ttnn.deallocate(act)
        if logit is None:
            logit = ttnn.linear(x, self.w_sh_scale, compute_kernel_config=COMPUTE_HIFI4)
        # sigmoid(x . w) is a per-token scalar; scaling each column's partial by it commutes with the sum.
        scale = ttnn.sigmoid(logit)
        ttnn.deallocate(logit)
        out = ttnn.mul(down, scale)
        ttnn.deallocate(down)
        ttnn.deallocate(scale)
        return out

    def uses_sparse_experts(self, n):
        return self.sparse is not None and self.sparse.supports(n)

    def forward(self, x):
        sparse = self.uses_sparse_experts(x.shape[-2])
        if sparse:
            self.sparse.check_request_tokens(x.shape[-2])  # before any op, so a refused pass leaves nothing allocated

        indices, weights = self.route(x)

        _log_path(x.shape[-2], self.cfg.sparse_prefill, sparse)

        if sparse:
            weights_tile = tile_weights(weights)
            routed = self.sparse.routed_partial(x, indices, weights_tile)
            if weights_tile is not weights:
                ttnn.deallocate(weights_tile)
        else:
            routed = self._routed_partial(x, indices, weights)

        ttnn.deallocate(indices)
        ttnn.deallocate(weights)

        shared = self._shared_partial(x)

        partial = ttnn.add(routed, shared, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        ttnn.deallocate(routed)
        ttnn.deallocate(shared)

        out = (
            self.async_tp_reducer.reduce(partial, decode=x.shape[-2] == 1)
            if self.async_tp_reducer is not None
            else ttnn.all_reduce(partial, cluster_axis=self.cfg.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )

        ttnn.deallocate(partial)
        return out

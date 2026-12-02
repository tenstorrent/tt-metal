# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Program configs for the skinny serving-decode matmuls, and the host-side checks each config must pass.

In serving decode (one user per chip, 32 users) every matmul has at most one tile row (M <= 32) and streams a weight
of 4-170 MB from DRAM. With 2·M FLOPs per weight element, about 60 FLOP/B for bf8_b, these matmuls are bound by
DRAM bandwidth (512 GB/s per Blackhole chip), not by compute. The fastest possible call reads the weight once at
peak: floor_us(). A program config cannot reduce those bytes. It can only bring the achieved bandwidth closer to
the peak.

This module holds:
- DECODE_MATMULS: the serving-decode matmuls at their per-chip shapes;
- the builders of the candidate configs (1D in0-multicast, 2D);
- check(): the constraints that otherwise only fail on the device (K blocks, output coverage, dest-register subblock
  limit, device grid, estimated L1);
- sweep_variants(): the candidates tests/test_decode_matmul_sweep.py measures. tests/test_matmul_configs.py checks
  them on the host.
- DECODE_CONFIGS: the configs the model runs with QWEN38_DECODE_MATMUL_CONFIGS (tt/run_config.py, on by default),
  selected at each call site by decode_program_config(), in the one-user-per-chip layout only
  (decode_configs_in_layout()); selected_decode_configs() reports what the calls of this process got. The call sites:
  the MoE (tt/moe.py), the QSA indexer (tt/qsa_indexer.py), the GDN projections (tt/gdn.py) and the one-user-per-chip
  attention projections (tt/slot_attention.py).
"""

from dataclasses import dataclass, replace

from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC

TILE = ttnn.TILE_SIZE
DRAM_PEAK_BYTES_PER_S = 512e9  # Blackhole: 8 GDDR6 banks, ~64 GB/s each
# Bytes per 32x32 tile: bf8_b stores 1024 B of mantissas plus 64 B of shared exponents (one per 16 values).
TILE_BYTES = {ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048, ttnn.float32: 4096}
# out_subblock_h * out_subblock_w limit: fp32 dest accumulation halves the 8-tile dest register.
MAX_DEST_TILES = {True: 4, False: 8}
# Estimated L1 per core available for the matmul's circular buffers. A core has ~1.5 MB, but kernels, semaphores and
# other tensors share it. check() rejects configs above this estimate before they reach the device; the device
# still makes the final decision.
L1_CB_BUDGET_BYTES = 1 << 20

# Candidate sweep axes. Grids are (columns, rows), wide first: a short in0 multicast column was ~2% faster on
# Blackhole (qwen36 tp_common.create_matmul_1d_decode_progcfg). The list spans 20 to 110 cores, including
# qwen36's 11x4 and the full Blackhole worker grid 11x10. Grids larger than the device grid are dropped.
GRIDS_1D = ((10, 2), (8, 4), (8, 5), (10, 4), (11, 4), (8, 8), (10, 8), (11, 8), (11, 10))
IN0_BLOCK_W = (5, 8, 10, 20, 40)  # K tiles per step, those that divide kt
# Variants run with fp32 accumulation off, or with the output in L1, for these grids only (at the largest
# in0_block_w that fits).
SIDE_GRIDS = ((11, 4), (10, 8), (11, 10))


@dataclass(frozen=True)
class DecodeMatmul:
    """One decode matmul at its per-chip shape: [batch, m, k] x [batch, k, n]. batch > 1 means one weight per batch
    entry, as in the routed down projection, one per local expert."""

    name: str
    m: int
    k: int
    n: int
    weight_dtype: object
    math_fidelity: object
    batch: int = 1
    activation: str | None = None  # fused into the matmul in the model (HC W_up: sigmoid)
    calls_per_step: int = 1  # per decode step of the 48-layer model
    output_dtype: object = ttnn.bfloat16  # the dtype the model's call asks for
    # The model's call keeps its input and output in L1 (tt/moe.py decode_l1, QWEN38_MOE_DECODE_L1, on by default);
    # False: DRAM interleaved.
    production_l1: bool = False

    @property
    def tiles(self):
        """(mt, kt, nt), each rounded up to whole tiles (the GDN's folded [qkv | z | a | b] is 4120 wide)."""
        return -(-self.m // TILE), -(-self.k // TILE), -(-self.n // TILE)

    @property
    def weight_bytes(self):
        _, kt, nt = self.tiles
        return self.batch * kt * nt * TILE_BYTES[self.weight_dtype]

    def floor_us(self):
        """The weight read once at the DRAM peak: no program config is faster."""
        return self.weight_bytes / DRAM_PEAK_BYTES_PER_S * 1e6


# Serving decode, per chip: 4 tokens per mesh row, dispatched over the 8 rows of a column -> m = 32 rows for the
# routed experts (tt/moe.py _routed_partial); 512 experts / 32 chips = 16 local experts of intermediate 640, packed
# side by side for gate / up (n = 16 * 640). HC W_up: [N, 320] x [320, 4 * 2560], bf16, sigmoid fused, HiFi4 (two
# hyper-connections per layer). The routed up projection has the shape of the gate projection: its result applies.
DECODE_MATMULS = {
    mm.name: mm
    for mm in (
        DecodeMatmul("routed_gate", 32, 2560, 16 * 640, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=48),
        # In the model the input is a view of the gate / up activation [1, 1, 32, 16 * 640] (tt/moe.py split_experts,
        # decode_glue): the same pages in the same order as a [1, 16, 32, 640] tensor of its own.
        DecodeMatmul(
            "routed_down",
            32,
            640,
            2560,
            ttnn.bfloat8_b,
            ttnn.MathFidelity.HiFi2,
            batch=16,
            calls_per_step=48,
            production_l1=True,
        ),
        DecodeMatmul(
            "hc_up", 32, 320, 4 * 2560, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, activation="sigmoid", calls_per_step=96
        ),
        # The routed experts on bfloat4_b weights (QWEN38_MOE_EXPERT_WEIGHTS=bfp4; bfp4-gate-up keeps the bf8 down).
        # Half the weight bytes of bf8_b, so the bf8 sweep's answer (the default program for gate / up, 8x5 for the
        # down projection) need not hold: the decode reads them far below the DRAM peak. The LoFi cases check whether
        # the bfp4 configs gain from the lower fidelity (bit-identical to HiFi2 on bfp4_b weights).
        DecodeMatmul(
            "routed_gate_bfp4", 32, 2560, 16 * 640, ttnn.bfloat4_b, ttnn.MathFidelity.HiFi2, calls_per_step=96
        ),
        DecodeMatmul(
            "routed_gate_bfp4_lofi", 32, 2560, 16 * 640, ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, calls_per_step=96
        ),
        DecodeMatmul(
            "routed_down_bfp4",
            32,
            640,
            2560,
            ttnn.bfloat4_b,
            ttnn.MathFidelity.HiFi2,
            batch=16,
            calls_per_step=48,
            production_l1=True,
        ),
        DecodeMatmul(
            "routed_down_bfp4_lofi",
            32,
            640,
            2560,
            ttnn.bfloat4_b,
            ttnn.MathFidelity.LoFi,
            batch=16,
            calls_per_step=48,
            production_l1=True,
        ),
        # The routed experts at 1 token per mesh row (m = 1 x 8 rows), the one-user-per-row decode. Swept only: that
        # layout keeps the default programs (decode_configs_in_layout). The slot decode keeps m = 32 at any batch
        # (4 slots per row, idle ones padded). m = 8 pads to the same single tile row: on the Galaxy (2026-11-17)
        # every variant timed like at m = 32.
        DecodeMatmul("routed_gate_m8", 8, 2560, 16 * 640, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=48),
        DecodeMatmul(
            "routed_down_m8", 8, 640, 2560, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, batch=16, calls_per_step=48
        ),
        # The other decode matmuls that ran the TTNN default program.
        # Router logits [N, H] x [H, E], replicated bf16 weight, fp32 output (tt/moe.py route: the top-k reads them).
        DecodeMatmul(
            "router",
            32,
            2560,
            512,
            ttnn.bfloat16,
            ttnn.MathFidelity.HiFi4,
            calls_per_step=48,
            output_dtype=ttnn.float32,
        ),
        # QSA indexer q/k projection [N, H] x [H, (4 + 1) * 128], replicated bf16, the 12 full-attention layers.
        DecodeMatmul("qsa_qk", 32, 2560, 640, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, calls_per_step=12),
        # Shared expert, TP over the 4 mesh columns (640 / 4 = 160 per chip), bf8_b; gate and up have one shape.
        DecodeMatmul("shared_gate", 32, 2560, 160, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=96),
        DecodeMatmul("shared_down", 32, 160, 2560, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=48),
        # HC W_di [N, 4H] x [4H, 320 + 32], bf16. NOTE: the model runs hyper_connection.di_program_config here, not
        # the TTNN default, so "default" in this sweep is not the model's baseline for this one.
        DecodeMatmul("hc_di", 32, 4 * 2560, 352, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, calls_per_step=96),
        # The GDN (36 layers) and one-user-per-chip attention (12 layers) projections, bf8_b interleaved weights,
        # HiFi2 (qwen36 tp_common.COMPUTE_HIFI2). The GDN is TP over the 4 mesh columns, its decode input is the row's
        # users (m = 4, one per chip of the row); the attention runs every head on its chip's own user (m = 1).
        # On the 2D mesh qwen36 runs all of them on the default program (is_2d_tp clears proj_1d_decode). In the model
        # tp_common.matmul_1d_decode copies the input into L1 and the output goes to DRAM.
        # GDN [qkv | z], the separate weight (QWEN38_FUSED_PROJ=0): (2 * 16 * 128 [q, k] + 2 * 48 * 128 [v, z]) / 4.
        DecodeMatmul("gdn_qkvz", 4, 2560, 4096, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=36),
        # The folded [qkv | z | a | b] weight (QWEN38_FUSED_PROJ, on by default): a and b add 2 * 48 / 4 columns.
        DecodeMatmul(
            "gdn_qkvzab", 4, 2560, 4096 + 2 * 48 // 4, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=36
        ),
        # GDN out: [N, 48 * 128 / 4] x [48 * 128 / 4, H], followed by the TP all-reduce.
        DecodeMatmul("gdn_out", 4, 48 * 128 // 4, 2560, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=36),
        # Attention q + gate (24 heads of 256, twice), k and v (2 KV heads of 256 each: k and v share the shape, two
        # calls per layer), the folded [q | k | v | gate] (QWEN38_FUSED_PROJ) and the output projection.
        DecodeMatmul("slot_qg", 1, 2560, 2 * 24 * 256, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=12),
        DecodeMatmul("slot_kv", 1, 2560, 2 * 256, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=24),
        DecodeMatmul(
            "slot_qkvg", 1, 2560, 2 * 24 * 256 + 2 * 2 * 256, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=12
        ),
        DecodeMatmul("slot_wo", 1, 24 * 256, 2560, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, calls_per_step=12),
        # LM head per chip, the vocabulary (248,320) over the 4 mesh columns (tt/model.py COMPUTE_LM_HEAD: HiFi2, fp32
        # logits), once per step.
        DecodeMatmul("lm_head", 32, 2560, 62080, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, output_dtype=ttnn.float32),
        # The MTP draft head's fuse projections fc_embedding / fc_hidden [N, H] x [H, H] (tt/mtp.py), bf16 replicated,
        # HiFi4 + fp32 accumulation (QWEN38_MTP_FUSE_HIFI4). A chain depth runs them on 4 and 16 rows (one tile row),
        # twice per depth; the default program took 64 us per call (measured 11-27 on the Galaxy; floor ~26 us).
        DecodeMatmul("mtp_fc", 32, 2560, 2560, ttnn.bfloat16, ttnn.MathFidelity.HiFi4, calls_per_step=6),
    )
}


def compute_config(mm, fp32_acc=True):
    """The model's compute config for mm (its math fidelity, fp32 dest accumulation), or the same with fp32 off."""
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=mm.math_fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32_acc, packer_l1_acc=PACKER_L1_ACC
    )


def _largest_divisor(n, at_most):
    return max(d for d in range(1, at_most + 1) if n % d == 0)


def _subblock(per_core_m, per_core_n, fp32_acc):
    cap = MAX_DEST_TILES[fp32_acc]
    w = _largest_divisor(per_core_n, cap)
    return _largest_divisor(per_core_m, cap // w), w


def _fused_activation(mm):
    return None if mm.activation is None else ttnn.UnaryWithParam(ttnn.UnaryOpType[mm.activation.upper()])


def mcast_1d_config(mm, grid, in0_block_w, fp32_acc=True):
    """1D config on grid (cols, rows): in0 (one tile row) is multicast to every core, and each core computes
    ceil(nt / cores) output tile columns from its slice of the interleaved weight, in steps of in0_block_w K tiles."""
    cols, rows = grid
    mt, _, nt = mm.tiles
    per_core_n = -(-nt // (cols * rows))
    sub_h, sub_w = _subblock(mt, per_core_n, fp32_acc)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cols, rows),
        in0_block_w=in0_block_w,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        per_core_M=mt,
        per_core_N=per_core_n,
        fuse_batch=mm.batch == 1,  # one weight per batch entry cannot fold the batch into M
        fused_activation=_fused_activation(mm),
        mcast_in0=True,
    )


def mcast_2d_config(mm, grid, in0_block_w, fp32_acc=True):
    """2D config on grid (cols, rows): M split over the grid rows, N over the grid columns. With one tile row only one
    grid row has work, so the batched down projection uses grids of one row."""
    cols, rows = grid
    mt, _, nt = mm.tiles
    per_core_m, per_core_n = -(-mt // rows), -(-nt // cols)
    sub_h, sub_w = _subblock(per_core_m, per_core_n, fp32_acc)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cols, rows),
        in0_block_w=in0_block_w,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=_fused_activation(mm),
        fuse_batch=False,
    )


def _out_block(config):
    """(out_block_h, out_block_w) of a config: the output tiles one block of the program holds (a 1D config may split
    its per-core columns into several blocks; the other configs hold the whole per-core block)."""
    return (
        getattr(config, "out_block_h", None) or config.per_core_M,
        getattr(config, "out_block_w", None) or config.per_core_N,
    )


def l1_estimate(config, weight_dtype, in0_dtype=ttnn.bfloat16, out_dtype=ttnn.bfloat16, fp32_acc=True):
    """Estimated circular-buffer bytes per core: double-buffered in0 and in1 blocks, the output block and, with fp32
    accumulation, the fp32 partials of the output block. The program adds small buffers on top. The in1 and output
    buffers hold one output block (_out_block: the whole per-core block unless the config splits it)."""
    block_h, block_w = _out_block(config)
    in0 = 2 * config.per_core_M * config.in0_block_w * TILE_BYTES[in0_dtype]
    in1 = 2 * config.in0_block_w * block_w * TILE_BYTES[weight_dtype]
    out_tiles = block_h * block_w
    return in0 + in1 + out_tiles * (TILE_BYTES[out_dtype] + (TILE_BYTES[ttnn.float32] if fp32_acc else 0))


def check(mm, config, device_grid, fp32_acc=True):
    """Host-side problems of config for mm on a chip whose compute grid is device_grid (CoreCoord), as strings; []
    when it passes every check."""
    problems = []
    mt, kt, nt = mm.tiles
    grid = config.compute_with_storage_grid_size
    if grid.x > device_grid.x or grid.y > device_grid.y:
        problems.append(f"grid {grid.x}x{grid.y} exceeds the device grid {device_grid.x}x{device_grid.y}")
    if kt % config.in0_block_w:
        problems.append(f"in0_block_w {config.in0_block_w} does not divide kt {kt}")
    if config.out_subblock_h * config.out_subblock_w > MAX_DEST_TILES[fp32_acc]:
        problems.append(
            f"subblock {config.out_subblock_h}x{config.out_subblock_w} exceeds {MAX_DEST_TILES[fp32_acc]} dest tiles"
        )
    block_h, block_w = _out_block(config)
    if block_h % config.out_subblock_h or block_w % config.out_subblock_w:
        problems.append("subblock does not divide the output block")
    if config.per_core_M % block_h or config.per_core_N % block_w:
        problems.append(f"output block {block_h}x{block_w} does not divide the per-core block")
    if isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig):
        if config.per_core_M != mt:
            problems.append(f"1D per_core_M {config.per_core_M} != mt {mt}")
        if config.per_core_N * grid.x * grid.y < nt:
            problems.append(f"{grid.x * grid.y} cores x per_core_N {config.per_core_N} do not cover nt {nt}")
    else:
        if config.per_core_M * grid.y < mt or config.per_core_N * grid.x < nt:
            problems.append("2D grid does not cover the output")
    l1 = l1_estimate(config, mm.weight_dtype, out_dtype=mm.output_dtype, fp32_acc=fp32_acc)
    if l1 > L1_CB_BUDGET_BYTES:
        problems.append(f"estimated L1 {l1 >> 10} KB per core exceeds {L1_CB_BUDGET_BYTES >> 10} KB")
    return problems


@dataclass(frozen=True)
class Variant:
    """One sweep case. name: one word, used in Tracy signposts and reports. config None = the default program, run as
    the model runs it today. in_l1 / out_l1: the input / output in L1 (else DRAM interleaved)."""

    name: str
    config: object = None
    fp32_acc: bool = True
    out_l1: bool = False
    in_l1: bool = False


# The sweep's cases for the model's own call of a DECODE_CONFIGS matmul: the selected config, and the default program,
# both at the call's input / output placement (DecodeMatmul.production_l1). The default program at that placement is
# only added when it differs from the "default" variant (DRAM).
SELECTED_VARIANT = "selected"
DEFAULT_PRODUCTION_VARIANT = "default_production"


def _candidates(mm, device_grid):
    """(grid, in0_block_w, config builder) of the main 1D / 2D sweep, before the checks."""
    _, kt, nt = mm.tiles
    blocks = [b for b in IN0_BLOCK_W if kt % b == 0] or [kt]
    # The device's own full grid too, whatever its width (Blackhole chips may expose 11, 12 or 13 columns).
    full = (device_grid.x, device_grid.y)
    grids = GRIDS_1D + (() if full in GRIDS_1D else (full,))
    one_d = [(g, b, mcast_1d_config) for g in grids for b in blocks]
    if mm.batch == 1:
        return one_d
    # Batched (routed down): the 1D grids too (the default program is 1D in0-multicast on the full grid with
    # in0_block_w 2), plus 2D on one grid row, N split over the columns (one tile row leaves other grid rows idle).
    cols = [c for c in range(4, device_grid.x + 1) if nt % c == 0]
    return one_d + [((c, 1), b, mcast_2d_config) for c in cols for b in blocks]


def sweep_variants(mm, device_grid):
    """The cases tests/test_decode_matmul_sweep.py runs for mm on a chip with device_grid (CoreCoord). The default
    program comes first; every variant is compared with it. Only configs that pass check() are returned."""
    variants = [Variant("default")]
    best_block = {}
    for grid, block, build in _candidates(mm, device_grid):
        config = build(mm, grid, block)
        if check(mm, config, device_grid):
            continue
        kind = "1d" if build is mcast_1d_config else "2d"
        variants.append(Variant(f"{kind}_g{grid[0]}x{grid[1]}_k{block}", config))
        if kind == "1d":
            best_block[grid] = block  # blocks are ascending: the last one that fits is the largest
    for grid in SIDE_GRIDS:
        if grid not in best_block:
            continue
        block = best_block[grid]
        nofp32 = mcast_1d_config(mm, grid, block, fp32_acc=False)
        if not check(mm, nofp32, device_grid, fp32_acc=False):
            variants.append(Variant(f"1d_g{grid[0]}x{grid[1]}_k{block}_nofp32", nofp32, fp32_acc=False))
        variants.append(
            Variant(f"1d_g{grid[0]}x{grid[1]}_k{block}_outl1", mcast_1d_config(mm, grid, block), out_l1=True)
        )
    return variants + production_variants(mm, device_grid)


def production_variants(mm, device_grid):
    """The model's own call of mm when it is a DECODE_CONFIGS matmul: SELECTED_VARIANT (the config
    decode_program_config() selects) and, when the call keeps its tensors in L1, DEFAULT_PRODUCTION_VARIANT (the default
    program at that placement). [] for the other matmuls or when the selector keeps the default program."""
    if mm.name not in DECODE_CONFIGS:
        return []
    config = decode_program_config(mm.name, mm.m, mm.k, mm.n, mm.weight_dtype, device_grid, batch=mm.batch)
    if config is None:
        return []
    l1 = mm.production_l1
    selected = Variant(SELECTED_VARIANT, config, in_l1=l1, out_l1=l1)
    return [Variant(DEFAULT_PRODUCTION_VARIANT, in_l1=True, out_l1=True), selected] if l1 else [selected]


# (grid, in0_block_w) per matmul for QWEN38_DECODE_MATMUL_CONFIGS: the fastest variant with the output in DRAM of
# tests/test_decode_matmul_sweep.py on the Galaxy (2026-11-17, one chip, device time per call, median of 5), at the
# serving-decode shapes of DECODE_MATMULS. Speedups over the TTNN default program:
#   routed_down  203.5 -> 84.7 us (48 calls/step, -5.7 ms), bit-identical. In the whole MoE block (Tracy, 32 chips)
#                203.5 -> 115.9 us and the block 1229 -> 1132 us per layer, output bit-identical.
#   router        35.7 -> 11.0 us (48 calls, -1.2 ms), PCC 0.999997 (fp32 accumulation order).
#   qsa_qk        35.7 -> 11.3 us (12 calls, -0.3 ms), PCC 0.999997.
#   shared_gate   30.5 ->  7.8 us (gate and up, 96 calls, -2.2 ms), bit-identical. The separate shared-expert path
#                only: the fused shared expert (QWEN38_FUSED_SHARED_EXPERT) runs its own DRAM-sharded config.
#   shared_down    8.4 ->  3.4 us (48 calls, -0.2 ms), bit-identical.
# Not here: routed_gate (gate and up): the default program (75.6 us, 72% of the DRAM peak) beat every 1D config, e.g.
# 11x4 in0_block_w 8 at 81.8 us. hc_up: 25.2 -> 22.9 us at most (-0.2 ms). hc_di: the model already runs
# hyper_connection.di_program_config, the swept best.
#
# The GDN and attention projections: the 2026-11-15 Galaxy sweep (all 32 chips, traced, device time per call), each
# grid the wide-first shape of a core budget on the Galaxy's 12 x 10 grid (qwen36
# tp_common.create_matmul_1d_decode_progcfg: cols = min(12, budget), rows = ceil(budget / cols), in0_block_w the
# largest divisor of kt up to 8). tests/test_matmul_configs.py checks that each entry is that program:
#   gdn_qkvz   budget 16 -> 12x2, per_core_N 6: 48.4 -> 35.4 us. The separate [qkv | z] weight only
#              (QWEN38_FUSED_PROJ=0). The folded gdn_qkvzab (the default) keeps the default program for now: a
#              traced Galaxy sweep measured 48.5 -> 36.3 us at budget 16, PCC 1.0; adding it is follow-up TEN-135.
#   gdn_out    budget 33 -> 12x3, per_core_N 3 (qwen36's gdn_out_decode_1d_progcfg budget): 33.1 -> 16.5 us.
#   slot_kv    budget 8  -> 8x1,  per_core_N 2: 36.1 -> 14.2 us (k and v).
#   slot_wo    budget 16 -> 12x2, per_core_N 4: 123.7 -> 50.3 us.
# Not here: slot_qg (88.6 us default vs 92.8 at best), slot_qkvg (98.7 vs 101.5), lm_head (494 vs 495). The 12-column
# grids need the Galaxy's 12 x 10 compute grid: on a chip with 11 columns decode_program_config() keeps the default
# program (logged).
# The routed experts on bfloat4_b weights (one-chip sweep, traced time per call, all variants bit-identical to the
# default program): gate / up 66.5 -> 55.3 us (the default program, 222 GB/s, against 11x10 in0_block_w 5, 267 GB/s);
# down 70.8 -> 61.2 us (8x5 in0_block_w 10 against 10x8 in0_block_w 20, output in L1 as the model keeps it). LoFi is
# within 1-2 us of HiFi2 on the same configs, so the fidelity stays.
DECODE_CONFIGS = {
    "routed_down": ((8, 5), 10),
    "routed_gate_bfp4": ((11, 10), 5),
    "routed_down_bfp4": ((10, 8), 20),
    "router": ((8, 4), 20),
    "qsa_qk": ((10, 2), 20),
    "shared_gate": ((8, 4), 40),
    "shared_down": ((11, 8), 5),
    "gdn_qkvz": ((12, 2), 8),
    "gdn_out": ((12, 3), 8),
    "slot_kv": ((8, 1), 8),
    "slot_wo": ((12, 2), 8),
    # Not swept yet (TEN-152): one output tile column per core over 80 cores, K in steps of 10 tiles, as upstream's
    # 1D drafter fc (139 -> 29 us per call). Used only with QWEN38_MTP_FC_CONFIG=1 (tt/mtp.py, off by default).
    "mtp_fc": ((10, 8), 10),
}


def decode_configs_in_layout(enabled, slot_users):
    """Whether a decoder layer runs its decode matmuls on DECODE_CONFIGS: QWEN38_DECODE_MATMUL_CONFIGS on (enabled) and
    the one-user-per-chip layout (slot_users, tt/decoder_layer.py: the users per mesh row, None in the
    one-user-per-row layout). The configs were swept at the one-user-per-chip decode shapes; the one-user-per-row
    layout keeps the default programs."""
    return bool(enabled) and slot_users is not None


# What the decode calls of this process selected, per call shape: "<name> [<batch>] <m>x<k>x<n>" -> description.
# Filled by decode_program_config() at its first call of each one-tile-row shape (the eager step or the trace capture
# that issues the matmul); read with selected_decode_configs().
_SELECTED = {}


def describe_config(config):
    """'1D <cols>x<rows> in0_block_w <b>' for a 1D config, 'default program' for None."""
    if config is None:
        return "default program"
    grid = config.compute_with_storage_grid_size
    return f"1D {grid.x}x{grid.y} in0_block_w {config.in0_block_w}"


def _record_selection(mm, config, problems):
    key = f"{mm.name} [{mm.batch}] {mm.m}x{mm.k}x{mm.n}"
    if key in _SELECTED:
        return
    _SELECTED[key] = describe_config(config) + (f" ({'; '.join(problems)})" if problems else "")
    if problems:
        logger.warning(f"decode matmul {key}: the DECODE_CONFIGS config fails the host checks, {_SELECTED[key]}")
    else:
        logger.info(f"decode matmul {key}: {_SELECTED[key]}")


def selected_decode_configs():
    """{"<name> [<batch>] <m>x<k>x<n>": the program it runs} for every one-tile-row call decode_program_config() has
    answered in this process."""
    return dict(_SELECTED)


def config_key(name, weight_dtype):
    """The DECODE_MATMULS / DECODE_CONFIGS key of decode matmul `name` on weights of weight_dtype: `<name>_bfp4` for
    bfloat4_b weights when that matmul has a bfp4 entry, else `name`."""
    bfp4 = f"{name}_bfp4"
    return bfp4 if weight_dtype == ttnn.bfloat4_b and bfp4 in DECODE_MATMULS else name


def decode_program_config(name, m, k, n, weight_dtype, device_grid, batch=1):
    """Program config of the decode matmul `name` at the call's shape [batch, m, k] x [batch, k, n]: the DECODE_CONFIGS
    entry of config_key(name, weight_dtype), else of `name`; None (the caller keeps its own program) when neither has
    one, when m is more than one tile row (prefill) or when the config fails check() for this shape on this device. The answer for each one-tile-row shape is logged once and kept
    for selected_decode_configs()."""
    key = config_key(name, weight_dtype)
    entry = DECODE_CONFIGS.get(key) or DECODE_CONFIGS.get(name)
    if entry is None:
        return None  # no tuned config for this matmul: the caller keeps the default program
    mm = replace(DECODE_MATMULS[key], m=m, k=k, n=n, weight_dtype=weight_dtype, batch=batch)
    if mm.tiles[0] != 1:
        return None
    grid, in0_block_w = entry
    config = mcast_1d_config(mm, grid, in0_block_w)
    problems = check(mm, config, device_grid)
    _record_selection(mm, config if not problems else None, problems)
    return None if problems else config


def call_program_config(enabled, name, x, w, device_grid, batch=1):
    """decode_program_config() of a model call x [.., m, k] x w [.., k, n] of matmul `name`, or None (the caller keeps
    its own program) when the calling layer runs without DECODE_CONFIGS (enabled: its decode_matmul_configs, already
    narrowed to the layout)."""
    if not enabled:
        return None
    return decode_program_config(name, x.shape[-2], x.shape[-1], w.shape[-1], w.dtype, device_grid, batch=batch)


# ------------------------------------------------------------------------------------------- prefill projections
# A prefill projection [m, k] x [k, n] with its input, weight and output interleaved in DRAM runs ttnn's automatic 2D
# program on the whole device grid: ceil(mt / rows) x ceil(nt / cols) output tiles per core. ttnn takes that whole
# per-core block as the program's output block only when its circular buffers fit the L1 that is free at the call (up
# to the lowest allocated L1 address), and a smaller block otherwise. A block that only just fits therefore gets one
# program on an emptier L1 and another one a few kilobytes later, and no program may compile once a trace exists
# (Qwen38FlashNextModel.ensure_warm). Measured on the Galaxy (12 x 10 grid, 1,436,800 B of L1 per core, 39 to 43 KB of
# it allocated at the call): the folded [q | k | v | gate] projection of a 1792-token row-split step (6 x 35 tiles per
# core, 1,390,976 B of buffers) took the whole block at the warm-up, with 1,393,920 B free, and a 3 x 35 block when
# serving, with 1,388,288 B free. Such a call gets its config here, from its shapes alone.
# A whole block above this is not left to the L1 of the moment; the budget leaves ~125 KB of a core's L1 to others.
PREFILL_L1_CB_BUDGET_BYTES = 1280 << 10


def _divisors(n):
    return [d for d in range(n, 0, -1) if n % d == 0]


def prefill_2d_config(m, k, n, weight_dtype, device_grid, fp32_acc=True, budget=PREFILL_L1_CB_BUDGET_BYTES):
    """Program config of a prefill projection [m, k] x [k, n] (bf16 in and out, everything interleaved in DRAM) whose
    whole per-core output block does not fit `budget` (l1_estimate): ttnn's automatic 2D program with the output block
    chosen as ttnn chooses it (the largest block of divisors of the per-core block that fits, the squarest of equally
    large ones, K steps reduced before the block), against the fixed budget instead of the free L1 of the moment.
    None when the whole block fits: ttnn then takes it too, so the caller keeps the automatic program."""
    cols, rows = device_grid.x, device_grid.y
    mt, kt, nt = (-(-d // TILE) for d in (m, k, n))
    per_core_m, per_core_n = -(-mt // rows), -(-nt // cols)
    in0_block_w = kt // cols if kt % cols == 0 else 1

    def config(block_h, block_w, block_k):
        sub_h, sub_w = _subblock(block_h, block_w, fp32_acc)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(cols, rows),
            in0_block_w=block_k,
            out_subblock_h=sub_h,
            out_subblock_w=sub_w,
            out_block_h=block_h,
            out_block_w=block_w,
            per_core_M=per_core_m,
            per_core_N=per_core_n,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=False,
        )

    def fits(candidate):
        return l1_estimate(candidate, weight_dtype, fp32_acc=fp32_acc) <= budget

    if fits(config(per_core_m, per_core_n, in0_block_w)):
        return None
    blocks = [(h, w) for h in _divisors(per_core_m) for w in _divisors(per_core_n)]
    for block_h, block_w in sorted(blocks, key=lambda b: (-b[0] * b[1], max(b) / min(b))):
        for block_k in _divisors(in0_block_w):
            candidate = config(block_h, block_w, block_k)
            if fits(candidate):
                return candidate
    return config(1, 1, 1)


# ------------------------------------------------------------------------------- QSA indexer block scores (TEN-149)
# The block scores of one decode / verify step's n queries (one user per chip, every indexer head on the chip) against
# `width` pooled block keys (slot_attention.SlotQSAIndexer._fast_block_scores):
#   qsa_scores    the heads stacked on the rows (row h * n + i: head h of query i, padded with zero rows to a tile)
#                 against the block cache [width, head_dim] (transpose_b), relu fused (the packer's), fp32 out;
#   qsa_head_sum  head_sum_rows [n, tile] (1 at columns i * n_heads .. (i + 1) * n_heads - 1 of row i) times those scores: the sum over the heads,
#                 fp32 out.
# Both are one tile row against `width` output columns (2,048 to 262,144: 64 to 8,192 tiles): N is split over every
# core of the grid, each core's columns in blocks of at most QSA_SCORES_MAX_OUT_BLOCK_W tiles, so the in1 and output
# buffers stay small at any width (one block in L1, not a core's 70 fp32 output tiles at width 262,144).
QSA_SCORES_MAX_OUT_BLOCK_W = 16  # output tiles per block: 16 x (2 x 4 K tiles of bf16 in1 + fp32 out + partials)


def qsa_score_matmuls(width, n_rows, n_heads, head_dim):
    """(qsa_scores, qsa_head_sum) at one width for n_rows queries per user: the two matmuls of the fast block scores.
    The stacked query rows are padded to whole tiles (the padding rows are zero, so their relu'd scores are zero)."""
    stacked = -(-n_heads * n_rows // TILE) * TILE
    hifi4 = ttnn.MathFidelity.HiFi4
    return (
        DecodeMatmul(
            "qsa_scores", stacked, head_dim, width, ttnn.bfloat16, hifi4, activation="relu", output_dtype=ttnn.float32
        ),
        DecodeMatmul("qsa_head_sum", n_rows, stacked, width, ttnn.float32, hifi4, output_dtype=ttnn.float32),
    )


def width_split_config(mm, device_grid):
    """1D in0-multicast config of a one-tile-row matmul with a wide N on the whole device grid: each core takes
    per_core_N output columns (whole K at once: in0_block_w = kt), in out_block_w-tile blocks of at most
    QSA_SCORES_MAX_OUT_BLOCK_W; per_core_N is the cores' even share rounded up to whole blocks (the last cores may
    get fewer columns or none)."""
    cols, rows = device_grid.x, device_grid.y
    mt, kt, nt = mm.tiles
    share = -(-nt // (cols * rows))
    blocks = -(-share // QSA_SCORES_MAX_OUT_BLOCK_W)
    out_block_w = -(-share // blocks)
    sub_h, sub_w = _subblock(mt, out_block_w, fp32_acc=True)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cols, rows),
        in0_block_w=kt,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        out_block_h=mt,
        out_block_w=out_block_w,
        per_core_M=mt,
        per_core_N=blocks * out_block_w,
        fuse_batch=True,
        fused_activation=_fused_activation(mm),
        mcast_in0=True,
    )


def qsa_score_configs(width, n_rows, n_heads, head_dim, device_grid):
    """The program configs of the fast block scores at one width -> ((qsa_scores config, qsa_head_sum config),
    problems): problems lists what fails check() (then the caller keeps the stacked-scores path); the configs are None
    when the stacked rows are more than one tile row (n_heads * n_rows > 32)."""
    if n_heads * n_rows > TILE:
        return None, [f"{n_heads} heads x {n_rows} rows exceed one tile row"]
    matmuls = qsa_score_matmuls(width, n_rows, n_heads, head_dim)
    configs = tuple(width_split_config(mm, device_grid) for mm in matmuls)
    problems = [f"{mm.name}: {p}" for mm, config in zip(matmuls, configs) for p in check(mm, config, device_grid)]
    return configs, problems

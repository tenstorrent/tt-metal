# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-core compute-only benchmark: the K loop of a block matmul, one LLK call per K step vs one for all.

`C[M,N] = A[M,K] @ B[K,N]`, produced one `sb_h x sb_w` output subblock at a time. Each subblock
accumulates `Kt` inner-dimension steps into DEST. Two kernel-level knobs, crossed:

  - **K-step call** — `matmul_block` once per K step (the loop), or `matmul_block_k` once for all
    `Kt` steps. The unpacker runs the same per-step unpacks either way; the math thread gets one
    LLK call instead of `Kt`.
  - **row MOP** (Blackhole only) — `row_mop=false` runs one math MOP per output tile; `row_mop=true`
    runs one MOP per reuse row of the subblock. With `matmul_block_k` and a single reuse row
    (`sb_h == 1` or `sb_w == 1`) the DEST offset is also written once for all K steps.

All variants are bit-identical. A, B and C are sharded in L1 on one Tensix core, so the measured
delta is the matmul's own unpack/math cost. See README.md.
"""

import ttnn

TILE = 32
BF16_TILE_BYTES = TILE * TILE * 2
CB_A = 0
CB_B = 1
CB_C = 16

VARIANTS = ("block_loop", "block_k", "block_loop_row_mop", "block_k_row_mop")
ROW_MOP_VARIANTS = ("block_loop_row_mop", "block_k_row_mop")

# variant -> (one matmul_block_k call for all K steps, row MOP)
_FLAGS = {
    "block_loop": (False, False),
    "block_k": (True, False),
    "block_loop_row_mop": (False, True),
    "block_k_row_mop": (True, True),
}

FIDELITIES = {
    "LoFi": ttnn.MathFidelity.LoFi,
    "HiFi2": ttnn.MathFidelity.HiFi2,
    "HiFi3": ttnn.MathFidelity.HiFi3,
    "HiFi4": ttnn.MathFidelity.HiFi4,
}

_MATMUL_KERNEL = r"""
#include <cstdint>
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Kt = get_compile_time_arg_val(2);
    constexpr uint32_t sb_h = get_compile_time_arg_val(3);
    constexpr uint32_t sb_w = get_compile_time_arg_val(4);
    constexpr uint32_t kernel_iters = get_compile_time_arg_val(5);
    constexpr bool k_steps_call = get_compile_time_arg_val(6) != 0;
    constexpr bool row_mop = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t transpose = get_compile_time_arg_val(8);
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_c = 16;
    constexpr uint32_t a_tiles = Mt * Kt, b_tiles = Kt * Nt, c_tiles = Mt * Nt;

    cb_reserve_back(cb_a, a_tiles);
    cb_push_back(cb_a, a_tiles);
    cb_reserve_back(cb_b, b_tiles);
    cb_push_back(cb_b, b_tiles);
    cb_wait_front(cb_a, a_tiles);
    cb_wait_front(cb_b, b_tiles);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_b, cb_c);
    matmul_block_init<row_mop>(cb_a, cb_b, transpose, /*ct_dim=*/sb_w, /*rt_dim=*/sb_h, /*kt_dim=*/Kt);

    for (uint32_t iter = 0; iter < kernel_iters; ++iter) {
        cb_reserve_back(cb_c, c_tiles);
        for (uint32_t sm = 0; sm < Mt / sb_h; ++sm) {
            for (uint32_t sn = 0; sn < Nt / sb_w; ++sn) {
                const uint32_t in0_index = sm * sb_h * Kt;
                const uint32_t in1_index = sn * sb_w;
                tile_regs_acquire();
                if constexpr (k_steps_call) {
                    matmul_block_k<row_mop>(
                        cb_a, cb_b, in0_index, in1_index, 0, transpose, sb_w, sb_h, Kt, /*k_steps=*/Kt, /*in1_k_stride=*/Nt);
                } else {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block<row_mop>(cb_a, cb_b, in0_index + k, in1_index + k * Nt, 0, transpose, sb_w, sb_h, Kt);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < sb_h; ++r) {
                    for (uint32_t c = 0; c < sb_w; ++c) {
                        pack_tile<true>(r * sb_w + c, cb_c, (sm * sb_h + r) * Nt + sn * sb_w + c);
                    }
                }
                tile_regs_release();
            }
        }
        cb_push_back(cb_c, c_tiles);
        if (iter + 1 < kernel_iters) {
            cb_wait_front(cb_c, c_tiles);
            cb_pop_front(cb_c, c_tiles);
        }
    }
    cb_pop_front(cb_a, a_tiles);
    cb_pop_front(cb_b, b_tiles);
}
"""


def _single_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def create_sharded_memory_config(h_tiles, w_tiles):
    """The whole [h_tiles x w_tiles] tile matrix as one shard on a single core (tiles row-major)."""
    return ttnn.create_sharded_memory_config(
        shape=(h_tiles * TILE, w_tiles * TILE),
        core_grid=_single_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def dest_tiles(fp32_dest_acc_en):
    """Half-sync DEST capacity in tiles."""
    return 4 if fp32_dest_acc_en else 8


def l1_footprint(mt, nt, kt):
    """Bytes of A, B and C (bfloat16 tiles) in one core's L1."""
    return (mt * kt + kt * nt + mt * nt) * BF16_TILE_BYTES


def check_l1_fit(device, mt, nt, kt):
    budget = ttnn._ttnn.reports.get_device_info(device).l1_bank_size
    need = l1_footprint(mt, nt, kt)
    if need > budget:
        raise ValueError(
            f"matmul_block_k: A, B and C need {need} B of one core's L1 (Mt={mt}, Nt={nt}, Kt={kt}), "
            f"the device has {budget} B; reduce Mt, Nt or Kt"
        )


def variant_supported(variant, device):
    return variant not in ROW_MOP_VARIANTS or ttnn.device.is_blackhole(device)


def _single_core_shard(t):
    mc = t.memory_config()
    return (
        t.is_sharded()
        and mc.buffer_type == ttnn.BufferType.L1
        and mc.shard_spec.grid == _single_core()
        and list(mc.shard_spec.shape) == list(t.shape)
    )


def validate(a, b, *, variant, subblock, fidelity, fp32_dest_acc_en):
    if variant not in VARIANTS:
        raise ValueError(f"matmul_block_k: variant must be one of {VARIANTS}, got {variant!r}")
    if not variant_supported(variant, a.device()):
        raise ValueError(f"matmul_block_k: {variant} needs the row MOP, which only Blackhole implements")
    if fidelity not in FIDELITIES:
        raise ValueError(f"matmul_block_k: fidelity must be one of {tuple(FIDELITIES)}, got {fidelity!r}")
    for name, t in (("A", a), ("B", b)):
        if len(t.shape) != 2 or any(d % TILE for d in t.shape):
            raise ValueError(f"matmul_block_k: {name} must be 2-D with tile-aligned dims, got {t.shape}")
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"matmul_block_k: {name} must be bfloat16 TILE_LAYOUT")
        if not _single_core_shard(t):
            raise ValueError(
                f"matmul_block_k: {name} must be one L1 shard on core (0, 0); use create_sharded_memory_config"
            )
    if list(a.shape)[1] != list(b.shape)[0]:
        raise ValueError(f"matmul_block_k: inner dims must match, got A={a.shape} B={b.shape}")
    sb_h, sb_w = subblock
    if sb_h * sb_w > dest_tiles(fp32_dest_acc_en):
        raise ValueError(
            f"matmul_block_k: subblock {sb_h}x{sb_w} exceeds the DEST budget of {dest_tiles(fp32_dest_acc_en)} tiles"
        )
    Mt, Kt = list(a.shape)[0] // TILE, list(a.shape)[1] // TILE
    Nt = list(b.shape)[1] // TILE
    if Mt % sb_h or Nt % sb_w:
        raise ValueError(f"matmul_block_k: Mt={Mt}, Nt={Nt} must be multiples of subblock {sb_h}x{sb_w}")
    check_l1_fit(a.device(), Mt, Nt, Kt)


def create_program_descriptor(
    a, b, c, *, variant, subblock=(1, 4), fidelity="HiFi2", fp32_dest_acc_en=True, kernel_iters=1, transpose=False
):
    validate(a, b, variant=variant, subblock=subblock, fidelity=fidelity, fp32_dest_acc_en=fp32_dest_acc_en)
    sb_h, sb_w = subblock
    Mt, Kt = list(a.shape)[0] // TILE, list(a.shape)[1] // TILE
    Nt = list(b.shape)[1] // TILE
    k_steps_call, row_mop = _FLAGS[variant]

    compute = ttnn.KernelDescriptor(
        kernel_source=_MATMUL_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=_single_core(),
        compile_time_args=[Mt, Nt, Kt, sb_h, sb_w, kernel_iters, int(k_steps_call), int(row_mop), int(transpose)],
        config=ttnn.ComputeConfigDescriptor(
            fp32_dest_acc_en=fp32_dest_acc_en, math_fidelity=FIDELITIES[fidelity], math_approx_mode=False
        ),
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_A, a),
        ttnn.cb_descriptor_from_sharded_tensor(CB_B, b),
        ttnn.cb_descriptor_from_sharded_tensor(CB_C, c),
    ]
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)


def allocate_output(a, b):
    Mt, Nt = list(a.shape)[0] // TILE, list(b.shape)[1] // TILE
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([Mt * TILE, Nt * TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        a.device(),
        create_sharded_memory_config(Mt, Nt),
    )


def matmul_block_k(
    a,
    b,
    *,
    variant="block_k",
    subblock=(1, 4),
    fidelity="HiFi2",
    fp32_dest_acc_en=True,
    kernel_iters=1,
    transpose=False,
):
    """C = A @ B on one core, all operands sharded in L1. `variant` picks how the K loop reaches the
    LLK (see VARIANTS). Every variant produces the same C, bit for bit. `transpose` transposes each
    32x32 tile of B in place before the multiply."""
    if kernel_iters < 1:
        raise ValueError("matmul_block_k: kernel_iters must be >= 1")
    validate(a, b, variant=variant, subblock=subblock, fidelity=fidelity, fp32_dest_acc_en=fp32_dest_acc_en)
    c = allocate_output(a, b)
    descriptor = create_program_descriptor(
        a,
        b,
        c,
        variant=variant,
        subblock=subblock,
        fidelity=fidelity,
        fp32_dest_acc_en=fp32_dest_acc_en,
        kernel_iters=kernel_iters,
        transpose=transpose,
    )
    return ttnn.generic_op([a, b, c], descriptor)

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN linear-branch readout. Per unit (frame f, head, 32 q rows), with the q features q^ and the gate g from
// readout_prep_compute.cpp:
//
//     x   = q^ state^T                       (state as bf16 hi + lo, B-transposed in the matmul; fp32 DST)
//     out = bf16(x / sqrt(mean_c x^2 + eps) * w * g)  (RMSNorm over the head's 128 channels, fp32, then the gate)
//
// Row sums are on the SFPU: lanewise sums of squares over a 4-row group's 16 column chunks (4 tiles x 2 faces x
// even/odd columns), then an 8-lane butterfly (subvec_shflror1), so every lane holds its row's sum.
//
// DST full-sync, fp32: 8 tiles. Slots 0..3 the unit's 4 column tiles; slot 4 the w face (see the reader) for the
// RMSNorm, then the gate in 4..7.
//
// Runtime args: number of units, first unit, RT.

#include <cstdint>

#include "readout_common.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t rt_count = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qn, cb_hi, cb_out);
    cb_wait_front(cb_w, 1);

    for (uint32_t u = first; u < first + count; ++u) {
        if (u == first || u % rt_count == 0) {
            cb_wait_front(cb_hi, STATE_TILES);
            cb_wait_front(cb_lo, STATE_TILES);
        }

        // q^ state^T (hi and lo products), RMSNorm, w, and the gate.
        cb_wait_front(cb_qn, HEAD_TILES);
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(cb_qn, cb_hi);
        matmul_init(cb_qn, cb_hi, 1);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                matmul_tiles(cb_qn, cb_hi, k, c * HEAD_TILES + k, c);
            }
        }
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            for (uint32_t k = 0; k < HEAD_TILES; ++k) {
                matmul_tiles(cb_qn, cb_lo, k, c * HEAD_TILES + k, c);
            }
        }
        // The w face goes to DST after the matmuls: unpacked to DST before them in the same acquire, it left output
        // tile 0 with only its last k term.
        copy_init_for(cb_w);
        copy_tile(cb_w, 0, 4);
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((ckernel::sfpu::sqrt_init<false>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<true>, 0, VectorMode::RC_custom)));
        // The gate tiles overwrite the w face: wait for the SFPU's RMSNorm first. Then bf16(out * gate).
        MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
        cb_wait_front(cb_g, HEAD_TILES);
        copy_init_for(cb_g);
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            copy_tile(cb_g, c, 4 + c);
        }
        MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_gate_mul4, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        cb_pop_front(cb_qn, HEAD_TILES);
        cb_pop_front(cb_g, HEAD_TILES);
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, cb_out);
        tile_regs_release();

        if (u + 1 == first + count || (u + 1) % rt_count == 0) {
            cb_pop_front(cb_hi, STATE_TILES);
            cb_pop_front(cb_lo, STATE_TILES);
        }
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN linear-branch readout from the raw q rows, one launch. Per unit (frame f, head, 32 q rows):
//
//     s   = silu(q)                          (q bf16, exact in fp32 DST; fp32 SiLU, vdn_sfpu.h)
//     q^  = bf16(s / sqrt(sum_c s^2 + eps^2)) (the features' L2 norm, as `F.normalize`, rounded as the reference)
//     x   = q^ state^T                       (state as bf16 hi + lo, B-transposed in the matmul; fp32 DST)
//     out = x / sqrt(mean_c x^2 + 1e-6) * w   (RMSNorm over the head's 128 channels, fp32)
//
// and, gated, out = bf16(out * gate). The gate comes as bf16 tiles (GATE 1) or is computed here from the gate_down
// rows (GATE 2): gate = bf16(sigmoid(bf16(gate_down @ Wg + bias))), the reference's bf16 linear and sigmoid.
//
// The state comes as fp32 tiles, split here at each (frame, head) group's first unit on this core (hi = bf16(x),
// lo = x - hi, packed bf16), or already split by state_gather (PRE_SPLIT).
// Row sums are on the SFPU: lanewise sums of squares over a 4-row group's 16 column chunks (4 tiles x 2 faces x
// even/odd columns), then an 8-lane butterfly (subvec_shflror1), so every lane holds its row's sum.
//
// DST full-sync, fp32: 8 tiles. Slots 0..3 the unit's 4 column tiles; slot 4 the w face (see the reader) in the
// readout, then the gate in 4..7; slots 4..7 the lo parts in the split; the gate's bias rows in 4..7 in the gate.
//
// FEATURES: the q features and the gate come ready from readout_prep_compute.cpp (run beside the delta solve), so
// per unit only q^ state^T, the RMSNorm and the gate multiply are left here (GATE 1).
//
// Compile-time args: GATE (0 none, 1 gate tiles, 2 gate computed from gate_down), PRE_SPLIT, VDN_SFPU_TAG (cache key
// for vdn_sfpu.h and readout_common.h), FEATURES. Runtime args: number of units, first unit, RT, heads.

#include <cstdint>

#include "readout_common.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t rt_count = get_arg_val<uint32_t>(2);
    const uint32_t heads = get_arg_val<uint32_t>(3);
    constexpr uint32_t GATE = get_compile_time_arg_val(0);
    constexpr bool PRE_SPLIT = get_compile_time_arg_val(1) != 0;
    constexpr bool FEATURES = get_compile_time_arg_val(3) != 0;  // 1 DRAM, 2 L1: the same here
    static_assert(!FEATURES || GATE != 2, "with FEATURES the gate comes from the prep");

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_qn, cb_hi, cb_out);
    cb_wait_front(cb_w, 1);
    if constexpr (GATE == 2) {
        cb_wait_front(cb_wg, 2 * HEAD_TILES * HEAD_TILES);
        cb_wait_front(cb_bg, 2 * HEAD_TILES);
    }

    for (uint32_t u = first; u < first + count; ++u) {
        if (u == first || u % rt_count == 0) {
            VDN_ZONE("C-SPLIT");
            if constexpr (!PRE_SPLIT) {
                split_state();
            }
            cb_wait_front(cb_hi, STATE_TILES);
            cb_wait_front(cb_lo, STATE_TILES);
        }
        if constexpr (GATE == 2) {
            VDN_ZONE("C-GATE");
            gate_tiles((u / rt_count) % heads);
        }

        if constexpr (!FEATURES) {
            VDN_ZONE("C-A");
            q_features();
        }

        // q^ state^T (hi and lo products), RMSNorm, w, and the gate.
        VDN_ZONE("C-B");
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
        if constexpr (FEATURES) {
            // The rsqrt's programmable constants (q_features loads them otherwise).
            MATH((ckernel::sfpu::sqrt_init<false>()));
        }
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_row_norm<true>, 0, VectorMode::RC_custom)));
        if constexpr (GATE != 0) {
            // The gate tiles overwrite the w face: wait for the SFPU's RMSNorm first. Then bf16(out * gate).
            MATH((TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU)));
            cb_wait_front(cb_g, HEAD_TILES);
            copy_init_for(cb_g);
            for (uint32_t c = 0; c < HEAD_TILES; ++c) {
                copy_tile(cb_g, c, 4 + c);
            }
            MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::vdn_gate_mul4, 0, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        cb_pop_front(cb_qn, HEAD_TILES);
        if constexpr (GATE != 0) {
            cb_pop_front(cb_g, HEAD_TILES);
        }
        tile_regs_wait();
        pack_tiles(0, HEAD_TILES, cb_out);
        tile_regs_release();

        if (u + 1 == first + count || (u + 1) % rt_count == 0) {
            cb_pop_front(cb_hi, STATE_TILES);
            cb_pop_front(cb_lo, STATE_TILES);
        }
    }
}

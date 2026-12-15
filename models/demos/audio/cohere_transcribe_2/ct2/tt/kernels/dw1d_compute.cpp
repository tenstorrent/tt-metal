// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Zero-Tilize 6-cg Depthwise Conv1d (k=9, C=768) + Bias + SiLU Compute
// Hardware FP32 DST accumulation via TT_OP_ELWMUL(dest_accum_en=1, SRCB_BCAST_ROW)
// + Bias-in-DST via ELWADD(DEST_TO_SRCA, ROW) + SiLU!
// Eliminates cb_acc, pack_reconfig_l1_acc, reconfig_data_format, and 9x tile_regs_acquire/pack per unit!

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/cb_api.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"

FORCE_INLINE void mul_bcast_rows_acc_init(uint32_t icb0, uint32_t icb1) {
    mul_bcast_rows_init(icb0, icb1);
    MATH(({
        constexpr uint32_t nf = to_underlying(MATH_FIDELITY);
        if constexpr (nf > 0u) {
            ckernel_template tmp(
                nf, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0));
            tmp.set_last_inner_loop_instr(
                TT_OP_ELWMUL(0, 1, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_2, 0));
            tmp.set_last_outer_loop_instr(
                TT_OP_ELWMUL(p_setrwc::CLR_AB, 1, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_3, 0));
            tmp.program();
        } else {
            ckernel_template tmp(
                4u, 2u,
                TT_OP_ELWMUL(0, 1 /*dest_accum_en*/, p_elwise::SRCB_BCAST_ROW, ADDR_MOD_0, 0));
            tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
            tmp.program();
        }
    }));
}

FORCE_INLINE void add_bcast_rows_reuse_dest_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWADD, BroadcastType::ROW, MathFidelity::LoFi, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, 0)));
}

FORCE_INLINE void add_bcast_rows_reuse_dest(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::ROW, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWADD, BroadcastType::ROW, DST_ACCUM_MODE, MathFidelity::LoFi, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, idst, true)));
}

void kernel_main() {
    const uint32_t ci           = get_arg_val<uint32_t>(0);
    const uint32_t cores_per_cg = get_arg_val<uint32_t>(1);

    constexpr uint32_t Tp    = get_compile_time_arg_val(0); // 448 or 416
    constexpr uint32_t B_VAL = get_compile_time_arg_val(1); // 10

    constexpr uint32_t cb_tap = 0;  // 36 tiles TILE bf16
    constexpr uint32_t cb_w   = 1;  // 36 tiles TILE bf16 (9 x 4), persistent
    constexpr uint32_t cb_b   = 2;  // 4 tiles TILE bf16, persistent
    constexpr uint32_t cb_L   = 4;  // 128B L_valid from reader
    constexpr uint32_t cb_out = 16; // 8 tiles TILE bf16 (double-buffered)

    compute_kernel_hw_startup(cb_tap, cb_w, cb_out);
    silu_tile_init();

    cb_wait_front(cb_L, 1);
    uint32_t total_v = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t tb = static_cast<int32_t>(read_tile_value(cb_L, 0, b));
        uint32_t u_tb = (tb > 0) ? static_cast<uint32_t>(tb) : 0u;
        if (u_tb > Tp) u_tb = Tp;
        total_v += (u_tb + 31u) >> 5;
    }
    cb_pop_front(cb_L, 1);

    const uint32_t base_v = total_v / cores_per_cg;
    const uint32_t rem_v  = total_v - base_v * cores_per_cg;
    const uint32_t my_v   = base_v + (ci < rem_v ? 1u : 0u);

    cb_wait_front(cb_w, 36);
    cb_wait_front(cb_b, 4);

    for (uint32_t v = 0; v < my_v; ++v) {
        cb_reserve_back(cb_out, 4);
        tile_regs_acquire();
        mul_bcast_rows_acc_init(cb_tap, cb_w);
        for (uint32_t t = 0; t < 9; ++t) {
            cb_wait_front(cb_tap, 4);
            for (uint32_t k = 0; k < 4; ++k) {
                mul_tiles_bcast_rows(cb_tap, cb_w, k, t * 4 + k, k);
            }
            cb_pop_front(cb_tap, 4);
        }
        add_bcast_rows_reuse_dest_init(cb_b);
        for (uint32_t k = 0; k < 4; ++k) {
            add_bcast_rows_reuse_dest(cb_b, k, k);
            silu_tile(k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }

    cb_pop_front(cb_w, 36);
    cb_pop_front(cb_b, 4);
}

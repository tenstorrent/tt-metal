// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ct2_fast_silu_init_dw1() {
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut8si(0.3828125f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut8si(0.1015625f, 0.28125f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut8si(0.0f, 0.4921875f);
}

template <int ITERATIONS = 8>
inline void calculate_ct2_fast_silu_dw1() {
    sfpi::vLut8si si0 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut8si si1 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut8si si2 = sfpi::l_reg[sfpi::LRegs::LReg2];
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat v0 = x0 * 0.5f;
        sfpi::vFloat v1 = x1 * 0.5f;
        sfpi::vFloat l0 = sfpi::lut(v0, si0, si1, si2);
        sfpi::dst_reg[0] = x0 * l0 + v0;
        sfpi::vFloat l1 = sfpi::lut(v1, si0, si1, si2);
        sfpi::dst_reg[1] = x1 * l1 + v1;
        sfpi::dst_reg += 2;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = si0;
    sfpi::l_reg[sfpi::LRegs::LReg1] = si1;
    sfpi::l_reg[sfpi::LRegs::LReg2] = si2;
}
}  // namespace ckernel::sfpu
#endif

FORCE_INLINE void ct2_fast_silu_tile_init_dw1() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::sigmoid>(sfpu::ct2_fast_silu_init_dw1));
}

FORCE_INLINE void ct2_fast_silu_tile_dw1(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        false,
        calculate_ct2_fast_silu_dw1,
        (8),
        idst,
        VectorMode::RC));
}

void kernel_main() {
    const uint32_t unit_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t Ct      = get_compile_time_arg_val(0);  // 8
    constexpr uint32_t FUSE_PW = get_compile_time_arg_val(1);

    constexpr uint32_t cb_in   = 0;
    constexpr uint32_t cb_S    = 1;
    constexpr uint32_t cb_wd1  = 2;
    constexpr uint32_t cb_bd1  = 3;
    constexpr uint32_t cb_taps = 4;
    constexpr uint32_t cb_dw1  = 6;
    constexpr uint32_t cb_wp1  = 7;
    constexpr uint32_t cb_bp1  = 8;
    constexpr uint32_t cb_out  = 16;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_S, cb_in, cb_taps);
    ct2_fast_silu_tile_init_dw1();

    cb_wait_front(cb_S, 6);
    cb_wait_front(cb_wd1, 9 * Ct);
    cb_wait_front(cb_bd1, Ct);
    if constexpr (FUSE_PW != 0u) {
        cb_wait_front(cb_wp1, Ct * Ct);
        cb_wait_front(cb_bp1, Ct);
    }

    for (uint32_t i = 0; i < unit_count; ++i) {
        cb_wait_front(cb_in, 5 * Ct);

        // Phase 1: build all 9 taps (h2_even in rows 0..15 + h2_odd in rows 16..31) -> cb_taps (BF16)
        if (i > 0u) {
            reconfig_data_format(cb_in, cb_S);
        }
        pack_reconfig_data_format(cb_taps);
        cb_reserve_back(cb_taps, 9 * Ct);
        matmul_block_init(cb_S, cb_in, 0, Ct, 1, 1);
        for (uint32_t kh = 0; kh < 3; ++kh) {
            uint32_t row_even = kh * Ct;
            uint32_t row_odd = (kh + 2) * Ct;
            for (uint32_t kw = 0; kw < 3; ++kw) {
                tile_regs_acquire();
                matmul_block(cb_S, cb_in, kw, row_even, 0, 0, Ct, 1, 1);
                matmul_block(cb_S, cb_in, 3 + kw, row_odd, 0, 0, Ct, 1, 1);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < Ct; ++c) {
                    pack_tile(c, cb_taps);
                }
                tile_regs_release();
            }
        }
        cb_pop_front(cb_in, 5 * Ct);
        cb_push_back(cb_taps, 9 * Ct);

        // Phase 2: Hardware FPU FMA across all 9 taps directly into dst[0..7] -> cb_dw1 (or cb_out)
        constexpr uint32_t dw_dst_cb = (FUSE_PW != 0u) ? cb_dw1 : cb_out;
        cb_wait_front(cb_taps, 9 * Ct);
        reconfig_data_format(cb_taps, cb_wd1);
        if constexpr (FUSE_PW == 0u) {
            pack_reconfig_data_format(cb_out);
        }
        cb_reserve_back(dw_dst_cb, Ct);
        tile_regs_acquire();
        copy_init(cb_bd1);
        for (uint32_t c = 0; c < Ct; ++c) {
            copy_tile(cb_bd1, c, c);
        }
        mul_init(cb_taps, cb_wd1);
        for (uint32_t tap = 0; tap < 9; ++tap) {
            uint32_t off = tap * Ct;
            for (uint32_t c = 0; c < Ct; ++c) {
                mul_tiles(cb_taps, cb_wd1, off + c, off + c, c);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < Ct; ++c) {
            pack_tile(c, dw_dst_cb);
        }
        tile_regs_release();
        cb_pop_front(cb_taps, 9 * Ct);
        cb_push_back(dw_dst_cb, Ct);

        // Phase 3 (optional): fused pw1 [32,256]@[256,256] + bp1 + fast_silu -> cb_out!
        if constexpr (FUSE_PW != 0u) {
            cb_wait_front(cb_dw1, Ct);
            cb_reserve_back(cb_out, Ct);
            pack_reconfig_data_format(cb_out);
            tile_regs_acquire();
            copy_init(cb_bp1);
            for (uint32_t c = 0; c < Ct; ++c) {
                copy_tile(cb_bp1, c, c);
            }
            reconfig_data_format_srca(cb_wp1);
            matmul_block_init(cb_dw1, cb_wp1, 0, Ct, 1, 1);
            for (uint32_t k = 0; k < Ct; ++k) {
                matmul_block(cb_dw1, cb_wp1, k, k * Ct, 0, 0, Ct, 1, 1);
            }
            for (uint32_t c = 0; c < Ct; ++c) {
                ct2_fast_silu_tile_dw1(c);
            }
            tile_regs_commit();
            cb_pop_front(cb_dw1, Ct);
            tile_regs_wait();
            for (uint32_t c = 0; c < Ct; ++c) {
                pack_tile(c, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, Ct);
        }
    }
}

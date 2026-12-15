// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused SwiGLU / GLU Compute (TRISC)
// Zero-spill Hardware Dest-Reuse + Hoisted 6-Segment SFPLUTFP32:
//   - copy_tile(cb_a -> DST[0..cnt-1])
//   - Hoisted block-wide 6-segment SFPLUTFP32 silu/sigmoid directly in DST (1 LReg load per block, zero convert)
//   - mul_reuse_dest_tiles<DEST_TO_SRCA>(cb_b -> DST[0..cnt-1]) (zero cb_tmp L1 spill, zero pack_reconfig!)
//   - pack_tile(DST -> cb_out) overlapped on alternate DST half-bank

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

namespace ckernel::sfpu {
template <bool IS_SILU>
inline void fast_act_block(uint32_t num_faces) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);

    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];

    for (uint32_t f = 0; f < num_faces; ++f) {
#pragma GCC unroll 8
        for (int d = 0; d < 8; ++d) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat half = sfpi::vConstFloatPrgm0;
            sfpi::vFloat s = sfpi::lut(x * half, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain) + half;
            if constexpr (IS_SILU) {
                sfpi::vFloat res = sfpi::convert<sfpi::vFloat16b>(x * s, sfpi::RoundMode::Nearest);
                sfpi::dst_reg[0] = res;
            } else {
                sfpi::vFloat res = sfpi::convert<sfpi::vFloat16b>(s, sfpi::RoundMode::Nearest);
                sfpi::dst_reg[0] = res;
            }
            sfpi::dst_reg++;
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }

    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;

    math::clear_dst_reg_addr();
}

inline void fast_act_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 0.5f;
    // 6-segment SFPLUTFP32 TABLE1 fit to 0.5 * tanh(0.5 * x) (pcc=0.9999987)
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.462158f, 0.299561f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.003531f, 0.087158f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.143555f, 0.058868f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.240967f, 0.365967f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.015511f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.452881f, 0.5f);
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t IS_SILU = get_compile_time_arg_val(0);

    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_a   = 0;
    constexpr uint32_t cb_b   = 1;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t BLK    = 8;

    compute_kernel_hw_startup(cb_a, cb_b, cb_out);
    MATH((::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>(sfpu::fast_act_init)));

    for (uint32_t done = 0; done < num_tiles; ) {
        uint32_t cnt = num_tiles - done;
        if (cnt > BLK) cnt = BLK;

        cb_wait_front(cb_a, cnt);
        cb_reserve_back(cb_out, cnt);
        copy_init(cb_a);
        tile_regs_acquire();
        for (uint32_t i = 0; i < cnt; ++i) {
            copy_tile(cb_a, i, i);
        }
        cb_pop_front(cb_a, cnt);

        MATH((sfpu::fast_act_block<IS_SILU != 0>(cnt * 4u)));

        cb_wait_front(cb_b, cnt);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_b);
        for (uint32_t i = 0; i < cnt; ++i) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_b, i, i);
        }
        cb_pop_front(cb_b, cnt);

        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < cnt; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, cnt);
        done += cnt;
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gelu_tanh(x) = x * (0.5 + T(x)), T(x) = 0.5 tanh(sqrt(2/pi) (x + 0.044715 x^3)). T is odd: a six-segment linear
// table of |x| on the SFPU with the sign of x, fitted to the smallest maximum of |x (T_fit - T)| per segment
// (largest error of the result 0.0073, at |x| between 2 and 3; exact 0 / x beyond |x| = 3).
// Compile-time args: BLK. Runtime args: count

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#if defined(TRISC_PACK) || defined(TRISC_MATH)
namespace ckernel::sfpu {
inline void gelu_lut_load() {
    sfpi::vConstFloatPrgm0 = 0.5f;
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.373291f, 0.294434f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.00542450f, 0.0493164f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.180786f, 0.0871582f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.164795f, 0.305176f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.0202637f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.440430f, 0.5f);
}

template <int ITERATIONS = 8>
inline void calculate_gelu_lut() {
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in = sfpi::dst_reg[0];
        sfpi::vFloat t = sfpi::lut(in, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
        t = t + sfpi::vConstFloatPrgm0;
        sfpi::dst_reg[0] = in * t;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t BLK = get_compile_time_arg_val(0);
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t x_cb = tt::CBIndex::c_0;
    constexpr uint32_t o_cb = tt::CBIndex::c_16;
    CircularBuffer cb_x(x_cb);
    CircularBuffer cb_o(o_cb);
    compute_kernel_hw_startup(x_cb, x_cb, o_cb);
    copy_init(x_cb);
    gelu_tile_init<true>();
    MATH((ckernel::sfpu::gelu_lut_load()));
    for (uint32_t done = 0; done < count; done += BLK) {
        const uint32_t nb = (count - done) < BLK ? (count - done) : BLK;
        cb_x.wait_front(nb);
        cb_o.reserve_back(nb);
        tile_regs_acquire();
        for (uint32_t i = 0; i < nb; ++i) {
            copy_tile(x_cb, i, i);
        }
        for (uint32_t i = 0; i < nb; ++i) {
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu_lut, i,
                                                   VectorMode::RC)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, o_cb);
        }
        tile_regs_release();
        cb_x.pop_front(nb);
        cb_o.push_back(nb);
    }
}

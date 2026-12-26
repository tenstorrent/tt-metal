// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR gate, compute: gate = sigmoid(up) (bf16), then per output tile the sum over the branches of normalized x gate in
// the 32-bit DEST, packed bf16.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_tanh.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
// sigmoid(x) = 1/2 + 1/2 tanh(x / 2) by the bf16 tanh polynomial (ckernel_sfpu_tanh.h) with its coefficients rescaled
// to |x|: within a bf16 step of 1/2, a third of the instructions of the exponential and reciprocal.
template <int ITERATIONS>
inline void sigmoid_polynomial() {
    sfpi::vFloat c1 = TANH_POLY_C1 / 4, half = 0.5f;
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat a0 = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0])), a1 = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[1]));
        sfpi::vFloat r0 = sfpi::vConstFloatPrgm0 * a0 + sfpi::vConstFloatPrgm1;
        sfpi::vFloat r1 = sfpi::vConstFloatPrgm0 * a1 + sfpi::vConstFloatPrgm1;
        r0 = r0 * a0 + sfpi::vConstFloatPrgm2;
        r1 = r1 * a1 + sfpi::vConstFloatPrgm2;
        {
            sfpi::vFloat c3 = TANH_POLY_C3 / 16;
            r0 = r0 * a0 + c3;
            r1 = r1 * a1 + c3;
        }
        {
            sfpi::vFloat c2 = TANH_POLY_C2 / 8;
            r0 = r0 * a0 + c2;
            r1 = r1 * a1 + c2;
        }
        r0 = r0 * a0 + c1;
        r1 = r1 * a1 + c1;
        r0 = r0 * a0;
        r1 = r1 * a1;
        r0 = sfpi::min(r0, half);
        r1 = sfpi::min(r1, half);
        sfpi::dst_reg[0] = sfpi::copysgn(r0, sfpi::vFloat(sfpi::dst_reg[0])) + half;
        sfpi::dst_reg[1] = sfpi::copysgn(r1, sfpi::vFloat(sfpi::dst_reg[1])) + half;
        sfpi::dst_reg += 2;
    }
}
template <int UNUSED>
inline void sigmoid_polynomial_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 5.876733921468257904052734375e-3f / 128;  // tanh_init's
    sfpi::vConstFloatPrgm1 = -6.6649019718170166015625e-2f / 64;
    sfpi::vConstFloatPrgm2 = 0.281917631626129150390625f / 32;
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t block = get_named_compile_time_arg_val("block"),
                       branches = get_named_compile_time_arg_val("branches");
    constexpr uint32_t cb_up = 0, cb_norm = 1, cb_gate = 2, cb_out = 16;
    static_assert(branches == 4 && block <= 4, "one DEST window per output tile's branches");
    CircularBuffer up(cb_up), norm(cb_norm), gate(cb_gate), out(cb_out);
    compute_kernel_hw_startup(cb_norm, cb_gate, cb_out);
    for (uint32_t u = 0; u < count; ++u) {
        copy_init(cb_up);
        MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_polynomial_init, (0)));
        for (uint32_t i = 0; i < block; ++i) {
            up.wait_front(branches);
            tile_regs_acquire();
            for (uint32_t b = 0; b < branches; ++b) {
                copy_tile(cb_up, b, b);
                MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, sigmoid_polynomial, (8), b, VectorMode::RC));
            }
            tile_regs_commit();
            tile_regs_wait();
            gate.reserve_back(branches);
            for (uint32_t b = 0; b < branches; ++b) {
                pack_tile(b, cb_gate);
            }
            tile_regs_release();
            gate.push_back(branches);
            up.pop_front(branches);
        }
        gate.wait_front(block * branches);
        norm.wait_front(block * branches);
        mul_init(cb_norm, cb_gate, true);
        tile_regs_acquire();
        for (uint32_t i = 0; i < block; ++i) {
            for (uint32_t b = 0; b < branches; ++b) {
                mul_tiles(cb_norm, cb_gate, i * branches + b, i * branches + b, i);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(block);
        for (uint32_t i = 0; i < block; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        out.push_back(block);
        gate.pop_front(block * branches);
        norm.pop_front(block * branches);
    }
}

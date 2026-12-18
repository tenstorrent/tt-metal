// SPDX-License-Identifier: Apache-2.0
// Prefill eltwise SFPU pass, compute: fp32 tiles (unpacked to DEST as fp32) -> f(x) in fp32 -> bf16 tiles.
// PF_ACT=0: f = nearest value with 1+6 mantissa bits (ncf_sfpu::round_srcb), exact in bf16.
// PF_ACT=1: f = relu(16 tanh(x/16))^2 with the fp32-accurate tanh (the shared expert's activation: the bf16 ttnn
//           tanh uses a 6-term polynomial whose ~1e-3 relative error biased the shared expert's output by +0.16%). The routed experts' LoFi matmuls then multiply these activations
// exactly (the FPU takes the top 1+6 bits of srcB; a plain bf16 operand would be truncated, see sfpu_round.h).
// CT: cb_in, cb_out.  RT: n (tiles, multiple of 2).
#include <cstdint>
#ifndef PF_ACT
#define PF_ACT 0
#endif
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "../../fused/kernels/sfpu_round.h"
#include "../../fused/kernels/sfpu_clamped_sq_relu.h"
namespace ckernel::sfpu {
inline void calculate_nemo_round_srcb() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = ncf_sfpu::round_srcb(x);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t B = 2;
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
#if PF_ACT
    MATH((ncf_sfpu::clamped_sq_relu_init()));
#else
    MATH((ncf_sfpu::round_srcb_init()));
#endif
    for (uint32_t t = 0; t < n; t += B) {
        cb_wait_front(cb_in, B);
        cb_reserve_back(cb_out, B);
        tile_regs_acquire();
        for (uint32_t j = 0; j < B; ++j) {
            copy_tile(cb_in, j, j);
#if PF_ACT
            MATH((_llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_clamped_sq_relu<8, false>, j,
                                                       VectorMode::RC)));
#else
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_nemo_round_srcb, j, VectorMode::RC)));
#endif
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < B; ++j) {
            pack_tile(j, cb_out, j);
        }
        tile_regs_release();
        cb_push_back(cb_out, B);
        cb_pop_front(cb_in, B);
    }
}

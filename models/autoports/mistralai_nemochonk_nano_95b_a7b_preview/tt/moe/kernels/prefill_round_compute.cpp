// SPDX-License-Identifier: Apache-2.0
// Prefill round-to-srcB, compute: fp32 tiles (unpacked to DEST as fp32) -> nearest value with 1+6 mantissa bits
// (ncf_sfpu::round_srcb) -> bf16 tiles, exact. The routed experts' LoFi matmuls then multiply these activations
// exactly (the FPU takes the top 1+6 bits of srcB; a plain bf16 operand would be truncated, see sfpu_round.h).
// CT: cb_in, cb_out.  RT: n (tiles, multiple of 2).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#ifdef TRISC_MATH
#include "../../fused/kernels/sfpu_round.h"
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
    MATH((ncf_sfpu::round_srcb_init()));
    for (uint32_t t = 0; t < n; t += B) {
        cb_wait_front(cb_in, B);
        cb_reserve_back(cb_out, B);
        tile_regs_acquire();
        for (uint32_t j = 0; j < B; ++j) {
            copy_tile(cb_in, j, j);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::calculate_nemo_round_srcb, j, VectorMode::RC)));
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

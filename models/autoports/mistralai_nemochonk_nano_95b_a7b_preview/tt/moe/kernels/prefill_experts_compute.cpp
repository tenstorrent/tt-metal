// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts compute: per entry (expert e, mt row tiles of X):
//   H[:, h] = relu(16 tanh(X W1_h^T / 16))^2     (h = 0..31, hidden tiles of this chip)  -> cb_h (mt x 32 tiles)
//   Y[:, n] = H W2[n, :]^T                         (n = 0..23 latent tiles)                 -> cb_y (mt tiles per n)
// Weights are [N, K] tiles (in1 transpose). fp32 DEST, 4 tiles per acquire.
#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/softcap.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_tanh.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_nemo_moe_act_pf() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat t = _sfpu_tanh_polynomial_(sfpi::dst_reg[0] * 0.0625f) * 16.0f;
        v_if(t < 0.0f) { t = 0.0f; }
        v_endif;
        sfpi::vFloat r = t * t;
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w1 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(2);
    constexpr uint32_t cb_h = get_compile_time_arg_val(3);
    constexpr uint32_t cb_y = get_compile_time_arg_val(4);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(5);
    constexpr uint32_t XCAP = MT_MAX * 24, HCAP = MT_MAX * 32;  // whole-CB pushes keep the pointers aligned
    constexpr uint32_t DB = 4;  // fp32 DEST tiles per acquire (half sync)
    const uint32_t n_entries = get_arg_val<uint32_t>(3);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w1, cb_h);
    for (uint32_t en = 0; en < n_entries; ++en) {
        const uint32_t mt = get_arg_val<uint32_t>(6 + 3 * en);
        // ---- phase 1: H = act(X W1^T)
        cb_wait_front(cb_x, XCAP);
        cb_reserve_back(cb_h, HCAP);
        reconfig_data_format(cb_w1, cb_x);
        pack_reconfig_data_format(cb_h);
        for (uint32_t h = 0; h < 32; ++h) {
            cb_wait_front(cb_w1, 24);
            for (uint32_t m0 = 0; m0 < mt; m0 += DB) {
                const uint32_t mb = mt - m0 < DB ? mt - m0 : DB;
                matmul_init(cb_x, cb_w1, 1);
                tile_regs_acquire();
                for (uint32_t m = 0; m < mb; ++m) {
                    for (uint32_t k = 0; k < 24; ++k) {
                        matmul_tiles(cb_x, cb_w1, (m0 + m) * 24 + k, k, m);
                    }
                }
                MATH(SFPU_UNARY_INIT(softcap));
                for (uint32_t m = 0; m < mb; ++m) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::calculate_nemo_moe_act_pf<DST_ACCUM_MODE, 8>, m, VectorMode::RC)));
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t m = 0; m < mb; ++m) {
                    pack_tile<true>(m, cb_h, (m0 + m) * 32 + h);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_w1, 24);
        }
        cb_push_back(cb_h, HCAP);
        cb_pop_front(cb_x, XCAP);
        // ---- phase 2: Y = H W2^T
        cb_wait_front(cb_h, HCAP);
        reconfig_data_format(cb_w2, cb_h);
        pack_reconfig_data_format(cb_y);
        matmul_init(cb_h, cb_w2, 1);
        for (uint32_t n = 0; n < 24; ++n) {
            cb_wait_front(cb_w2, 32);
            cb_reserve_back(cb_y, MT_MAX);
            for (uint32_t m0 = 0; m0 < mt; m0 += DB) {
                const uint32_t mb = mt - m0 < DB ? mt - m0 : DB;
                tile_regs_acquire();
                for (uint32_t m = 0; m < mb; ++m) {
                    for (uint32_t h = 0; h < 32; ++h) {
                        matmul_tiles(cb_h, cb_w2, (m0 + m) * 32 + h, h, m);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t m = 0; m < mb; ++m) {
                    pack_tile<true>(m, cb_y, m0 + m);
                }
                tile_regs_release();
            }
            cb_push_back(cb_y, MT_MAX);
            cb_pop_front(cb_w2, 32);
        }
        cb_pop_front(cb_h, HCAP);
        reconfig_data_format(cb_w1, cb_x);
    }
}

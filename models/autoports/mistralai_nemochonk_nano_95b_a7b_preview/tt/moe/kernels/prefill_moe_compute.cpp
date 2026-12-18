// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts v2, compute. Per chunk (ctl {mt}, mt row tiles of one expert):
//   X  = tilize(x rows)                                    cb_xrm (row-major) -> cb_x (mt x 24 tiles)
//   H  = relu(16 tanh(X W1^T / 16))^2                      cb_w1 units h=0..31 -> cb_h (mt x 32 tiles)
//   Y  = (H W2^T) * w_row, n-blocks of W2W latent tiles      cb_w2 [h][4] -> DEST -> x weight tile -> pack_untilize
//                                                          -> cb_yrm (32 rows x 32*W2W bf16 per (nb, m))
// Weights are [N, K] tiles (in1 transpose). fp32 DEST (4 tiles per half).
#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/softcap.h"
#ifndef PF_W2W
#define PF_W2W 2  // latent tiles per W2 n-block (2: 64-tile blocks, L1 contract; 4: 128-tile blocks)
#endif
#ifndef PF_ROUND
#define PF_ROUND 0  // 1: H rounded to 1+6 mantissa bits (LoFi experts; x comes rounded from latent_x)
#endif
#ifndef PF_ABL_NOMATH
#define PF_ABL_NOMATH 0  // timing ablation only (wrong results): no expert matmuls
#endif
#ifdef TRISC_MATH
#include "ckernel_sfpu_tanh.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "../../fused/kernels/sfpu_round.h"
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_nemo_moe_act_pf2() {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat t = _sfpu_tanh_polynomial_(sfpi::dst_reg[0] * 0.0625f) * 16.0f;
        v_if(t < 0.0f) { t = 0.0f; }
        v_endif;
        sfpi::vFloat r = t * t;
#if PF_ROUND
        r = ncf_sfpu::round_srcb(r);  // LoFi W2: H is the srcB operand, exact at 1+6 mantissa bits
#endif
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

#ifndef PF_BLOCK
#define PF_BLOCK 1  // block matmuls (matmul_block_k); 0 = per-tile matmul_tiles (v2 original)
#endif

void kernel_main() {
    constexpr uint32_t cb_ctl = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xrm = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wt = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w1 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(5);
    constexpr uint32_t cb_h = get_compile_time_arg_val(6);
    constexpr uint32_t cb_yrm = get_compile_time_arg_val(7);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(8);
    constexpr uint32_t cb_tk = get_compile_time_arg_val(9);  // 1 page: end-of-work handshake with the writer
    constexpr uint32_t XCAP = MT_MAX * 24, HCAP = MT_MAX * 32;  // whole-CB pushes keep the pointers aligned
    constexpr uint32_t DB = 4;
    constexpr uint32_t W2W = PF_W2W;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w1, cb_h);
    while (true) {
        cb_wait_front(cb_ctl, 1);
        const uint32_t mt = read_tile_value(cb_ctl, 0, 0);
        cb_pop_front(cb_ctl, 1);
        if (mt == 0) {
            break;
        }
        // ---- tilize x rows
        cb_reserve_back(cb_x, XCAP);
        reconfig_data_format_srca(cb_xrm);
        pack_reconfig_data_format(cb_x);
        tilize_init(cb_xrm, 24, cb_x);
        for (uint32_t m = 0; m < mt; ++m) {
            cb_wait_front(cb_xrm, 1);
            tilize_block(cb_xrm, 24, cb_x, 0, m * 24);
            cb_pop_front(cb_xrm, 1);
        }
        tilize_uninit(cb_xrm, cb_x);
        cb_push_back(cb_x, XCAP);
        // ---- phase 1: H = act(X W1^T)
        cb_wait_front(cb_x, XCAP);
        cb_reserve_back(cb_h, HCAP);
        reconfig_data_format(cb_w1, cb_x);
        pack_reconfig_data_format(cb_h);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t h = ((i & 7) << 2) | (i >> 3);  // the reader's bank-interleaved unit order
            cb_wait_front(cb_w1, 24);
            for (uint32_t m0 = 0; m0 < mt; m0 += DB) {
                const uint32_t mb = mt - m0 < DB ? mt - m0 : DB;
#if PF_BLOCK
                // one block call: rt = mb row tiles x ct = 1 (this unit), 24 k steps (in0 row-major [mb][24])
                matmul_block_init(cb_x, cb_w1, 1, 1, mb, 24);
                tile_regs_acquire();
#if !PF_ABL_NOMATH
                matmul_block_k(cb_x, cb_w1, m0 * 24, 0, 0, 1, 1, mb, 24, 24, 1);
#endif
#else
                matmul_init(cb_x, cb_w1, 1);
                tile_regs_acquire();
                for (uint32_t m = 0; m < mb; ++m) {
                    for (uint32_t k = 0; k < 24; ++k) {
                        matmul_tiles(cb_x, cb_w1, (m0 + m) * 24 + k, k, m);
                    }
                }
#endif
                MATH(SFPU_UNARY_INIT(softcap));
                for (uint32_t m = 0; m < mb; ++m) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        ckernel::sfpu::calculate_nemo_moe_act_pf2<DST_ACCUM_MODE, 8>, m, VectorMode::RC)));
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
        // ---- phase 2: Y = (H W2^T) * w_row -> row-major pieces
        cb_wait_front(cb_h, HCAP);
        cb_wait_front(cb_wt, MT_MAX);
        pack_reconfig_data_format(cb_yrm);
        pack_untilize_dest_init<W2W, W2W>(cb_yrm);
        for (uint32_t nb = 0; nb < 24 / W2W; ++nb) {
            cb_wait_front(cb_w2, 32 * W2W);
            for (uint32_t m = 0; m < mt; ++m) {
                reconfig_data_format(cb_w2, cb_h);
#if PF_BLOCK
                // rt = 1 x ct = W2W latent tiles, 32 k steps (in1 row-major [h][W2W])
                matmul_block_init(cb_h, cb_w2, 1, W2W, 1, 32);
                tile_regs_acquire();
#if !PF_ABL_NOMATH
                matmul_block_k(cb_h, cb_w2, m * 32, 0, 0, 1, W2W, 1, 32, 32, W2W);
#endif
#else
                matmul_init(cb_h, cb_w2, 1);
                tile_regs_acquire();
                for (uint32_t nl = 0; nl < W2W; ++nl) {
                    for (uint32_t h = 0; h < 32; ++h) {
                        matmul_tiles(cb_h, cb_w2, m * 32 + h, h * W2W + nl, nl);
                    }
                }
#endif
                reconfig_data_format_srcb(cb_h, cb_wt);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wt);
                for (uint32_t nl = 0; nl < W2W; ++nl) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_wt, m, nl);
                }
                tile_regs_commit();
                cb_reserve_back(cb_yrm, 1);
                tile_regs_wait();
                pack_untilize_dest<W2W, W2W>(cb_yrm, 1, 0);
                tile_regs_release();
                cb_push_back(cb_yrm, 1);
            }
            cb_pop_front(cb_w2, 32 * W2W);
        }
        pack_untilize_uninit(cb_yrm);
        cb_pop_front(cb_wt, MT_MAX);
        cb_pop_front(cb_h, HCAP);
    }
    // empty end-of-work page for the writer (compute-side ticks were removed: an UNPACK-thread store through
    // fifo_wr_ptr, which only the pack thread keeps, wrote to a wrong L1 address)
    cb_reserve_back(cb_tk, 1);
    cb_push_back(cb_tk, 1);
}

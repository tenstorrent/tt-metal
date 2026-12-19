// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#ifdef NEMO_FFN_TP
#include "ffn_tp.hpp"
#endif

#ifdef NEMO_WIDE_DENSE
#include "api/compute/reconfig_data_format.h"
#define NEMO_ROUND_SOURCES 1
#include "../gdp/round_source.hpp"
#endif
#include "dense_exchange.hpp"

using namespace dense_exchange;

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t kt = 96;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const uint32_t in_cb = pass ? activation : 0;
        const uint32_t out_cb = pass ? result : 16;
#ifdef NEMO_WIDE_DENSE
        if (pass) {
            pack_reconfig_data_format(result);
            reconfig_data_format<SrcOrder::Reverse>(activation, 1);
            matmul_init(activation, 1);
        }
#endif
        cb_wait_front(in_cb, kt);
        for (uint32_t col = 0; col < cols; ++col) {
            tile_regs_acquire();
            cb_wait_front(1, kt);
            for (uint32_t k = 0; k < kt; ++k) {
                matmul_tiles(in_cb, 1, k, k, 0);
            }
            cb_pop_front(1, kt);
            if (pass == 0) {
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x3d800000);  // 1/16
                tanh_tile_init();
                tanh_tile(0);
                relu_tile_init();
                relu_tile(0);
                mul_binary_tile_init();
                mul_binary_tile(0, 0, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, 0x43800000);  // 256
#ifdef NEMO_WIDE_DENSE
                round_source<2>(0, true);
#endif
#ifdef NEMO_FFN_TP
            } else {
                ffn_tp::send();
#endif
            }
            tile_regs_commit();
            cb_reserve_back(out_cb, 1);
            tile_regs_wait();
            pack_tile(0, out_cb);
            tile_regs_release();
            cb_push_back(out_cb, 1);
            if (pass == 0) {
                matmul_init(0, 1);
            }
        }
        cb_pop_front(in_cb, kt);
    }
}

// SPDX-License-Identifier: Apache-2.0
// Post-attention reducer R (TRISC): rinv = rsqrt(sum_w partial_w / H + eps) per row (column 0 used downstream).
// Compile-time args: cb_x, cb_rinv, NW, NROUNDS, INV_H_BITS, EPS_BITS
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(1);
constexpr uint32_t NW = get_compile_time_arg_val(2);
constexpr uint32_t NROUNDS = get_compile_time_arg_val(3);
constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(4);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(5);

void kernel_main() {
    compute_kernel_hw_startup(cb_x, cb_x, cb_rinv);
    for (uint32_t r = 0; r < NROUNDS; ++r) {
        cb_wait_front(cb_x, NW);
        tile_regs_acquire();
        copy_init(cb_x);
        copy_tile(cb_x, 0, 0);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
        for (uint32_t w = 1; w < NW; ++w) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, w, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        cb_reserve_back(cb_rinv, 1);
        tile_regs_wait();
        pack_tile(0, cb_rinv);
        tile_regs_release();
        cb_push_back(cb_rinv, 1);
        cb_pop_front(cb_x, NW);
    }
}

// SPDX-License-Identifier: Apache-2.0
// Pre-attention head-norm reducer, compute: per head, sum its slots, rinv = rsqrt(sum / head_dim + eps).
// Compile-time args: cb_slot, cb_rinv, NSLOT, NH, INV_HD_BITS, EPS_BITS
// Runtime args: per head: first slot, number of slots
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t cb_slot = get_compile_time_arg_val(0);
constexpr uint32_t cb_rinv = get_compile_time_arg_val(1);
constexpr uint32_t NSLOT = get_compile_time_arg_val(2);
constexpr uint32_t NH = get_compile_time_arg_val(3);
constexpr uint32_t INV_HD_BITS = get_compile_time_arg_val(4);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(5);

void kernel_main() {
    compute_kernel_hw_startup(cb_slot, cb_slot, cb_rinv);
    cb_wait_front(cb_slot, NSLOT);
    cb_reserve_back(cb_rinv, NH);
    for (uint32_t h = 0; h < NH; ++h) {
        const uint32_t s0 = get_arg_val<uint32_t>(2 * h);
        const uint32_t n = get_arg_val<uint32_t>(2 * h + 1);
        tile_regs_acquire();
        copy_init(cb_slot);
        copy_tile(cb_slot, s0, 0);
        if (n > 1) {
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_slot);
            for (uint32_t i = 1; i < n; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_slot, s0 + i, 0);
            }
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_HD_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_rinv, h);
        tile_regs_release();
    }
    cb_push_back(cb_rinv, NH);
    cb_pop_front(cb_slot, NSLOT);
}

// SPDX-License-Identifier: Apache-2.0
// Both workers normalize three full tiles. Repetition of the 128-element
// key leaves its moments unchanged and avoids a subtraction mask.
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

template <bool variance>
void reduce_three(uint32_t in, uint32_t out) {
    compute_kernel_hw_startup(in, 40, out);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(in, 40, out);
    for (uint32_t i = 0; i < 3; ++i) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(in, 40, i, 0, i);
    }
    reduce_uninit(in);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(0, 2, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x39aaaaab);
    if constexpr (variance) {
        add_unary_tile(0, 0x358637bd);
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
    tile_regs_commit();
    cb_reserve_back(out, 1);
    tile_regs_wait();
    pack_reconfig_data_format(out);
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    cb_wait_front(out, 1);
}

void kernel_main() {
    cb_wait_front(40, 1);
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    cb_wait_front(42, 3);
    cb_wait_front(43, 3);
    for (uint32_t row = 0; row < batch; ++row) {
        cb_wait_front(41, 3);
        reduce_three<false>(41, 44);
        compute_kernel_hw_startup(41, 44, 45);
        tile_regs_acquire();
        sub_bcast_scalar_init(41, 44);
        for (uint32_t i = 0; i < 3; ++i) {
            sub_tiles_bcast_scalar(41, 44, i, 0, i);
        }
        tile_regs_commit();
        cb_reserve_back(45, 3);
        tile_regs_wait();
        pack_reconfig_data_format(45);
        for (uint32_t i = 0; i < 3; ++i) {
            pack_tile(i, 45);
        }
        tile_regs_release();
        cb_push_back(45, 3);
        cb_wait_front(45, 3);
        compute_kernel_hw_startup(45, 45, 46);
        tile_regs_acquire();
        mul_init(45, 45);
        for (uint32_t i = 0; i < 3; ++i) {
            mul_tiles(45, 45, i, i, i);
        }
        tile_regs_commit();
        cb_reserve_back(46, 3);
        tile_regs_wait();
        pack_reconfig_data_format(46);
        for (uint32_t i = 0; i < 3; ++i) {
            pack_tile(i, 46);
        }
        tile_regs_release();
        cb_push_back(46, 3);
        cb_wait_front(46, 3);
        reduce_three<true>(46, 47);
        compute_kernel_hw_startup(45, 47, 48);
        tile_regs_acquire();
        mul_bcast_scalar_init(45, 47);
        for (uint32_t i = 0; i < 3; ++i) {
            mul_tiles_bcast_scalar(45, 47, i, 0, i);
        }
        reconfig_data_format_srca(42);
        for (uint32_t i = 0; i < 3; ++i) {
            copy_init(42);
            copy_tile(42, i, 3);
            mul_binary_tile_init();
            mul_binary_tile(i, 3, i);
            copy_init(43);
            copy_tile(43, i, 3);
            add_binary_tile_init();
            add_binary_tile(i, 3, i);
        }
        tile_regs_commit();
        cb_reserve_back(48, 3);
        tile_regs_wait();
        pack_reconfig_data_format(48);
        for (uint32_t i = 0; i < 3; ++i) {
            pack_tile(i, 48);
        }
        tile_regs_release();
        cb_push_back(48, 3);
        cb_pop_front(41, 3);
        cb_pop_front(44, 1);
        cb_pop_front(45, 3);
        cb_pop_front(46, 3);
        cb_pop_front(47, 1);
    }
    cb_pop_front(40, 1);
    cb_pop_front(42, 3);
    cb_pop_front(43, 3);
}

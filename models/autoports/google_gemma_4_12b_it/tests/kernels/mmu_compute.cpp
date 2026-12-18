// SPDX-License-Identifier: Apache-2.0
// probe_mm_unpack compute: REPS x NG groups of CT output columns over KT k-tiles, in1 resident in L1.
// MODE 0: matmul_tiles, column by column (P4's gate/up loop; in1 tile (g, c, k) at (g*CT + c)*KT + k)
// MODE 1: matmul_block ct_dim=CT (in1 tile (g, k, c) at g*KT*CT + k*CT + c)
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"

constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = get_compile_time_arg_val(2);
constexpr uint32_t KT = get_compile_time_arg_val(3);
constexpr uint32_t CT = get_compile_time_arg_val(4);
constexpr uint32_t NG = get_compile_time_arg_val(5);
constexpr uint32_t REPS = get_compile_time_arg_val(6);
constexpr uint32_t MODE = get_compile_time_arg_val(7);

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    cb_wait_front(cb_in0, KT);
    cb_wait_front(cb_in1, NG * CT * KT);
    if constexpr (MODE == 0) {
        matmul_init(cb_in0, cb_in1);
    } else {
        matmul_block_init(cb_in0, cb_in1, 0, CT, 1, KT);
    }
    for (uint32_t r = 0; r < REPS; ++r) {
        for (uint32_t g = 0; g < NG; ++g) {
            tile_regs_acquire();
            if constexpr (MODE == 0) {
                for (uint32_t c = 0; c < CT; ++c) {
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_tiles(cb_in0, cb_in1, k, (g * CT + c) * KT + k, c);
                    }
                }
            } else {
                for (uint32_t k = 0; k < KT; ++k) {
                    matmul_block(cb_in0, cb_in1, k, g * KT * CT + k * CT, 0, 0, CT, 1, KT);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t c = 0; c < CT; ++c) {
                cb_reserve_back(cb_out, 1);
                pack_tile(c, cb_out);
                cb_push_back(cb_out, 1);
            }
            tile_regs_release();
        }
    }
}

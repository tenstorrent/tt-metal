// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_KF_TAIL_TAILAR: the MoE tail's compute (moe_tail2_compute.cpp with TAIL_FOLD: hardware tilize of the row-major
// segments, sum_k act[k] * score_col[k], bf16 round, + the shared-expert fold) for TPC column tiles of this core, then
// the unchanged mHC expand compute (mhc_expand4_compute.cpp), which starts with its own compute_kernel_hw_startup.
// CT args: 0..5 = mhc_expand4_compute's; 6.. = TPC, K, cb_a, cb_s, cb_o, cb_rm, cb_mid, cb_fold.

#define kernel_main kft_mhc_expand4_main
#include "models/demos/blackhole/deepseek_v41_flash/tt/mhc_kernels/mhc_expand4_compute.cpp"
#undef kernel_main

#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t TPC = get_compile_time_arg_val(6);
    constexpr uint32_t K = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ta = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ts = get_compile_time_arg_val(9);
    constexpr uint32_t cb_to = get_compile_time_arg_val(10);
    constexpr uint32_t cb_rm = get_compile_time_arg_val(11);
    constexpr uint32_t cb_mid = get_compile_time_arg_val(12);
    constexpr uint32_t cb_fold = get_compile_time_arg_val(13);
    {
        CircularBuffer ca(cb_ta), cs(cb_ts), co(cb_to), cm(cb_mid), cf(cb_fold);
        compute_kernel_hw_startup(cb_rm, cb_ta);
        compute_kernel_lib::tilize<TPC, cb_rm, cb_ta>(/*num_blocks=*/K, /*total_input_pages=*/32 * K);
        bcast_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_ta, cb_ts);
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MATH_FIDELITY>(
            cb_ta, cb_ts, 1)));
        reconfig_data_format(cb_ta, cb_ts);
        cs.wait_front(K);
        ca.wait_front(K * TPC);
        for (uint32_t j = 0; j < TPC; ++j) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < K; ++k) {
                mul_tiles_bcast_cols(cb_ta, cb_ts, k * TPC + j, k, 0);
            }
            tile_regs_commit();
            cm.reserve_back(1);
            pack_reconfig_data_format(cb_mid);
            tile_regs_wait();
            pack_tile(0, cb_mid);
            tile_regs_release();
            cm.push_back(1);
        }
        ca.pop_front(K * TPC);
        cs.pop_front(K);
        cm.wait_front(TPC);
        cf.wait_front(TPC);
        reconfig_data_format(cb_mid, cb_fold);
        add_init(cb_mid, cb_fold);
        for (uint32_t j = 0; j < TPC; ++j) {
            tile_regs_acquire();
            add_tiles(cb_mid, cb_fold, j, j, 0);
            tile_regs_commit();
            co.reserve_back(1);
            pack_reconfig_data_format(cb_to);
            tile_regs_wait();
            pack_tile(0, cb_to);
            tile_regs_release();
            co.push_back(1);
        }
        cm.pop_front(TPC);
        cf.pop_front(TPC);
    }
    kft_mhc_expand4_main();
}

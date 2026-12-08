// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hidden tap (DSV41_SPEC_TAPMEAN), compute. Phase 1: the reduce of the stock ttnn.mean(x, dim=2) on fp32 (Blackhole default config: HiFi4,
// fp32 DST, accurate fp32 -> the AVG is lowered to SUM on the SFPU with a 1/N post-multiply): the same compute_kernel_lib::reduce
// instantiation as reduce.cpp (SUM, REDUCE_COL, WaitAndPopPerTile, INPUT reconfig, Accurate) and the same post-multiply, over this core's
// T x nt tiles (Ht = 1: every tile reduces on its own). Phase 2: tc_compute.cpp's fp32 -> bf16 typecast of the nt gathered tiles.
#define REDUCE_OP ckernel::PoolType::SUM  // the defines reduce.cpp is compiled with on this path
#define REDUCE_DIM ckernel::ReduceDim::REDUCE_COL
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_y = get_compile_time_arg_val(2);
    constexpr uint32_t cb_g = get_compile_time_arg_val(3);
    constexpr uint32_t cb_o = get_compile_time_arg_val(4);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(5);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(6);
    constexpr uint32_t T = get_compile_time_arg_val(7);
    constexpr uint32_t POST_BITS = get_compile_time_arg_val(8);  // 1 / N as fp32 bits (0x3E800000 for the 4 streams)
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_in, cb_sc, cb_y);
    compute_kernel_lib::reduce<
        REDUCE_OP,
        REDUCE_DIM,
        cb_in,
        cb_sc,
        cb_y,
        compute_kernel_lib::ReduceInputPolicy::WaitAndPopPerTile,
        compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT,
        ReduceFp32Mode::Accurate>(
        compute_kernel_lib::ReduceInputBlockShape::of(1, T * nt, 1),
        compute_kernel_lib::ReduceInputMemoryLayout::contiguous(),
        compute_kernel_lib::NoAccumulation{},
        [](uint32_t dst_idx) {
            if constexpr (POST_BITS == 0x3F800000u) {
                return;
            }
            compute_kernel_lib::detail::reduce_post_mul_tile<DataFormat::Float32>(dst_idx, POST_BITS);
        });
    CircularBuffer sc(cb_sc), g(cb_g), o(cb_o);
    sc.pop_front(1);

    reconfig_data_format_srca(cb_in, cb_g);
    pack_reconfig_data_format(cb_y, cb_o);
    for (uint32_t k = 0; k < nt; ++k) {
        g.wait_front(1);
        o.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_g);
        copy_tile(cb_g, 0, 0);
        typecast_tile_init<DF_IN, DF_OUT>();
        typecast_tile<DF_IN, DF_OUT>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_o);
        tile_regs_release();
        o.push_back(1);
        g.pop_front(1);
    }
}

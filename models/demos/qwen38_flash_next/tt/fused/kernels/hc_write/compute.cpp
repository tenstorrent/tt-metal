// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection write (tt/fused/hc_write.py), compute: out = residual + 2 * block * gain per tile, the gain
// broadcast along the row from column 0. The same SFPU addcmul in a bf16 dest as ttnn.addcmul (ternary_addc_ops_sfpu)
// with the gain already doubled (exact): one rounding to bf16, bitwise equal to the unfused chain.
// Named compile-time args: cb_res, cb_block, cb_gain, cb_out, grid_y. Common runtime args: 0 units per core, 1 cores
// with one more (this core's count from its place in the core order, as the reader's).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/dataflow/dataflow_buffer.h"

using namespace ckernel;

void kernel_main() {
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    const uint32_t units_base = get_common_arg_val<uint32_t>(0);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t units = units_base + (core_index < units_extra ? 1 : 0);
    constexpr uint32_t cb_res = get_named_compile_time_arg_val("cb_res");
    constexpr uint32_t cb_block = get_named_compile_time_arg_val("cb_block");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t dst_res = 0, dst_block = 1, dst_gain = 2;
    constexpr uint32_t two = 0x40000000;  // 2.0f: the factor of 2 sigmoid(.) (exact on bf16)

    DataflowBuffer residual(cb_res);
    DataflowBuffer block(cb_block);
    DataflowBuffer gain(cb_gain);
    DataflowBuffer out(cb_out);

    unary_op_init_common(cb_res, cb_out);
    for (uint32_t u = 0; u < units; ++u) {
        residual.wait_front(1);
        block.wait_front(1);
        gain.wait_front(1);
        out.reserve_back(1);

        tile_regs_acquire();
        copy_tile_init(cb_res);
        copy_tile(cb_res, 0, dst_res);
        copy_tile_init(cb_block);
        copy_tile(cb_block, 0, dst_block);
        // Only the broadcast type changes (all bf16): unary_bcast_init would also re-init the pack sync of the dest,
        // which must not happen while it is acquired.
        reconfigure_unary_bcast<BroadcastType::NONE, BroadcastType::COL>(cb_block, cb_gain, cb_out, cb_out);
        unary_bcast<BroadcastType::COL>(cb_gain, 0, dst_gain);
        unary_bcast_uninit<BroadcastType::COL>(cb_gain);
        addcmul_tile_init();
        addcmul_tile<DataFormat::Float16_b>(dst_res, dst_block, dst_gain, dst_res, two);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(dst_res, cb_out);
        tile_regs_release();

        out.push_back(1);
        residual.pop_front(1);
        block.pop_front(1);
        gain.pop_front(1);
    }
}

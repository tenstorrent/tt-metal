// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

constexpr uint32_t cb_gate_idx = tt::CBIndex::c_0;
constexpr uint32_t cb_up_idx = tt::CBIndex::c_1;
constexpr uint32_t cb_dL_dh_idx = tt::CBIndex::c_2;

constexpr uint32_t block_size = get_compile_time_arg_val(0);
constexpr uint32_t Wt = get_compile_time_arg_val(1);

void kernel_main() {
    uint32_t runtime_args_counter = 0U;
    const uint32_t gate_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t up_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t dL_dh_addr = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t num_rows_to_process = get_arg_val<uint32_t>(runtime_args_counter++);
    const uint32_t start_row = get_arg_val<uint32_t>(runtime_args_counter++);

    const uint32_t tile_bytes = get_tile_size(cb_gate_idx);
    constexpr auto gate_args = TensorAccessorArgs<2>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto dL_dh_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    const auto gate_gen = TensorAccessor(gate_args, gate_addr);
    const auto up_gen = TensorAccessor(up_args, up_addr);
    const auto dL_dh_gen = TensorAccessor(dL_dh_args, dL_dh_addr);

    const uint32_t end_row = start_row + num_rows_to_process;
    for (uint32_t r = start_row; r < end_row; ++r) {
        for (uint32_t c = 0; c < Wt; c += block_size) {
            const uint32_t row_tile_idx = (r * Wt) + c;
            const uint32_t current_block_size = std::min(block_size, Wt - c);

            read_tiles_by_row<false>(cb_gate_idx, gate_gen, row_tile_idx, current_block_size, tile_bytes, block_size);
            read_tiles_by_row<false>(cb_up_idx, up_gen, row_tile_idx, current_block_size, tile_bytes, block_size);
            read_tiles_by_row<false>(cb_dL_dh_idx, dL_dh_gen, row_tile_idx, current_block_size, tile_bytes, block_size);
            noc_async_read_barrier();
            cb_push_back(cb_gate_idx, block_size);
            cb_push_back(cb_up_idx, block_size);
            cb_push_back(cb_dL_dh_idx, block_size);
        }
    }
}

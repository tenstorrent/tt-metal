// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

#include "common_dataflow.hpp"

namespace {

template <typename DFB>
FORCE_INLINE void zero_buffer(const Noc& noc, const DFB& cb, uint32_t bytes) {
    noc.async_write_zeros(cb, bytes);
    noc.write_zeros_l1_barrier();
}

template <typename input_number_t, typename DFB>
FORCE_INLINE void prepare_start_tile_for_cumsum_axis_2(const Noc& noc, DFB& cb, uint32_t tile_size) {
    const WriteCBGuard start_cb_guard{cb, ONE_TILE};

    zero_buffer(noc, cb, tile_size * sizeof(input_number_t));
}

template <typename input_addr_gen_t, typename DFB>
FORCE_INLINE void send_block(
    const input_addr_gen_t& input_addr_gen,
    DFB& cb_input,
    uint32_t channels_slice_i,
    uint32_t column_block_i,
    uint32_t row_chunk_i,
    uint32_t num_blocks_in_column,
    uint32_t num_slices_along_channels,
    uint32_t block_depth,
    uint32_t generic_block_depth) {
    // Tile ids use the full block depth, not this partial count.
    for (uint32_t inner_tile_stride = 0; inner_tile_stride < block_depth; ++inner_tile_stride) {
        const uint32_t read_tile_id = get_tile_id(
            num_blocks_in_column,
            num_slices_along_channels,
            inner_tile_stride,
            channels_slice_i,
            row_chunk_i,
            column_block_i,
            generic_block_depth);
        load_from_dram(cb_input, input_addr_gen, read_tile_id);
    }
}

}  // namespace

void kernel_main() {
    constexpr auto ctas = get_ctas();
    using input_number_type = std_type_t<get_dataformat(dfb::input)>;
    const auto input_addr_gtor = TensorAccessor(tensor::input);
    constexpr uint32_t num_slices_along_channels = ceil(ctas.num_channels, ctas.tile_width);
    constexpr uint32_t num_blocks_in_row = ceil(ctas.input_depth, ctas.block_depth);
    constexpr uint32_t num_blocks_in_column = ceil(ctas.input_height, ctas.tile_height);

    const auto core_x = get_absolute_logical_x();
    const auto core_y = get_absolute_logical_y();
    const uint32_t my_core = (core_y * ctas.cores_x) + core_x;

    const Noc noc;
    DataflowBuffer start_cb(dfb::start);
    DataflowBuffer input_cb(dfb::input);

    const uint32_t num_cores = ctas.cores_x * ctas.cores_y;
    // Slices are independent; with fewer cores than slices each core walks slices my_channel, +num_cores, ...
    for (uint32_t my_channel = my_core; my_channel < num_slices_along_channels; my_channel += num_cores) {
        for (uint32_t batch_i = 0; batch_i < ctas.num_batches;
             ++batch_i) {  // only one batch expected, unit tests don't cover more, also not everything is implemented
                           // in terms of num_batches > 1
            for (uint32_t row_chunk_i = 0; row_chunk_i < num_blocks_in_column; ++row_chunk_i) {
                for (uint32_t column_block_i = 0; column_block_i < num_blocks_in_row; ++column_block_i) {
                    prepare_start_tile_for_cumsum_axis_2<input_number_type>(
                        noc, start_cb, ctas.tile_height * ctas.tile_width);
                    const uint32_t block_depth =
                        std::min(ctas.input_depth - (column_block_i * ctas.block_depth), ctas.block_depth);
                    send_block(
                        input_addr_gtor,
                        input_cb,
                        my_channel,
                        column_block_i,
                        row_chunk_i,
                        num_blocks_in_column,
                        num_slices_along_channels,
                        block_depth,
                        ctas.block_depth);
                }
            }
        }
    }
}

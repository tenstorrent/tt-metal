// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/combine_untilize_units.hpp"

// Writes the untilized rows of this core's units to their rows of the ROW_MAJOR output.
void kernel_main() {
    constexpr uint32_t hit_map_cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t out_cb_id = get_compile_time_arg_val(1);
    constexpr uint32_t num_local_experts = get_compile_time_arg_val(2);
    constexpr uint32_t tokens = get_compile_time_arg_val(3);
    constexpr uint32_t num_planners = get_compile_time_arg_val(4);
    constexpr uint32_t segment_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t num_chunks = get_compile_time_arg_val(6);
    constexpr uint32_t num_cores = get_compile_time_arg_val(7);
    constexpr uint32_t tile_height = get_compile_time_arg_val(8);
    constexpr uint32_t chunk_row_size_bytes = get_compile_time_arg_val(9);
    constexpr auto output_args = TensorAccessorArgs<10>();

    constexpr uint32_t token_blocks = (tokens + tile_height - 1) / tile_height;
    using Map = detail::HitMap<num_local_experts, token_blocks, num_planners, segment_bytes>;

    const auto output_tensor_addr = get_arg_val<uint32_t>(0);
    const auto core_idx = get_arg_val<uint32_t>(1);

    const auto output_addrgen = TensorAccessor(output_args, output_tensor_addr);

    Noc noc;
    CircularBuffer hit_map_cb(hit_map_cb_id);
    CircularBuffer out_cb(out_cb_id);

    hit_map_cb.wait_front(1);
    auto hit_map = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(hit_map_cb.get_read_ptr());

    detail::for_each_owned_unit<Map, num_chunks, num_cores>(
        hit_map, core_idx, [&](const uint32_t slot, const uint32_t token_block, const uint32_t chunk) {
            // The output is not padded: expert slot's rows are slot * tokens + token, and the rows of a partial last
            // token block past the last token are tile padding, not written.
            const uint32_t first_token = token_block * tile_height;
            const uint32_t num_rows = std::min(tile_height, tokens - first_token);
            out_cb.wait_front(tile_height);
            for (uint32_t row = 0; row < num_rows; ++row) {
                noc.async_write(
                    out_cb,
                    output_addrgen,
                    chunk_row_size_bytes,
                    {.offset_bytes = row * chunk_row_size_bytes},
                    {.page_id = slot * tokens + first_token + row, .offset_bytes = chunk * chunk_row_size_bytes});
            }
            noc.async_write_barrier();
            out_cb.pop_front(tile_height);
        });
}

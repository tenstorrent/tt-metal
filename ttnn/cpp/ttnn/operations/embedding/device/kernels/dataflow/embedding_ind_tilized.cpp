// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/operations/embedding/device/kernels/dataflow/embeddings_common.hpp"
#include "experimental/kernel_args.h"
#include "api/debug/dprint.h"

void kernel_main() {
    Noc noc;

    const std::uint32_t tile_offset = get_arg(args::tile_offset);
    const std::uint32_t face_offset = get_arg(args::face_offset);
    const std::uint32_t num_rows = get_arg(args::num_rows);

    const std::uint32_t curr_col = get_arg(args::curr_col);
    const std::uint32_t starting_index = get_arg(args::starting_index);

    constexpr uint32_t weight_stick_size = get_arg(args::weight_stick_size);
    constexpr uint32_t row_length = get_arg(args::row_length);

    const auto input = TensorAccessor(tensor::input);
    const auto weights = TensorAccessor(tensor::weights);

    constexpr uint32_t face_size = 16;
    constexpr uint32_t tile_height = 32;
    constexpr uint32_t face_hw = face_size * face_size;

    // The local weight cache exists only for the embeddings types that serve some weight rows out of
    // local SRAM, so it is bound (and named) only on those builds.
    //
    // Under PADDED the cache substitutes its cached row for every token equal to the pad-token value
    // it is given. The value handed over here is `starting_index`, this core's starting column within
    // the face row, which is the runtime argument this kernel's host factory populates for the pad
    // token.
#if defined PADDED
    prepare_local_cache(noc, scratch::local_cache, weights, weight_stick_size, starting_index);
#elif defined BINARY
    prepare_local_cache(noc, scratch::local_cache, weights, weight_stick_size);
#endif

    // dfb_in0 stages one weight stick per output row; the writer kernel drains it to the output
    // tensor, so it doubles as this program's output buffer.
    DataflowBuffer dfb_in0(dfb::in0);
    // index_scratch is this reader's private scratch page for the tile of indices it is working through.
    Scratchpad<volatile input_token_t> index_scratch(scratch::in1);

    const uint32_t input_page_size = input.get_aligned_page_size();

    auto read_block = [&](const uint32_t& token_idx, const uint32_t& width_size, const uint32_t& offset = 0) {
        dfb_in0.reserve_back(1);
        uint32_t weight_l1_addr = dfb_in0.get_write_ptr();
        input_token_t token;
        {
            // The NoC rewrites this scratchpad with each new index page, so on Quasar the DM core's L2 may
            // still hold the previous page; scoped_lock invalidates the line before the read. No-op on WH/BH.
            auto index_lock = index_scratch.scoped_lock(token_idx + offset, 1);
            token = static_cast<input_token_t>(index_scratch[token_idx + offset]);
        }
        read_token_async(noc, token, weights, weight_l1_addr, width_size);
        noc.async_read_barrier();
        dfb_in0.push_back(1);
    };

    uint32_t curr_tile = tile_offset;
    uint32_t offset = face_offset;
    uint32_t index = starting_index;
    bool read_indices = true;
    uint32_t col_offset = curr_col;
    uint32_t tiles_per_row = (row_length + tile_height - 1) / tile_height;

    for (uint32_t i = 0; i < num_rows; ++i) {
        if (read_indices) {
            noc.async_read(input, index_scratch, input_page_size, {.page_id = curr_tile}, {});
            noc.async_read_barrier();
            read_indices = false;
        }
        read_block(index, weight_stick_size, offset);
        index++;
        col_offset++;
        if (index == face_size || col_offset == row_length) {
            index = 0;
            uint32_t face = offset / (face_size * face_size);
            if (col_offset == row_length) {
                read_indices = true;
                col_offset = 0;
                // Row of the index tile this row sat in; the next row is in the same tile column unless the tile ends.
                uint32_t next_row = (face >= 2 ? face_size : 0) + (offset % face_hw) / face_size + 1;
                if (next_row == tile_height) {
                    curr_tile++;
                    offset = 0;
                } else {
                    curr_tile -= (tiles_per_row - 1);
                    offset =
                        next_row < face_size ? next_row * face_size : 2 * face_hw + (next_row - face_size) * face_size;
                }
            } else if (face % 2 == 0) {
                offset += face_hw;
            } else {
                curr_tile++;
                offset -= face_hw;
                read_indices = true;
            }
        }
    }
}

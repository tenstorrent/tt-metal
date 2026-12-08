// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// KEEP IN SYNC WITH reader_unary_pad_dims_split_rows_multicore.cpp, the form this file forks so that WH/BH keep
// their binary. The block walk and the argument set are the same; the difference is how padding is written when
// the pad value is zero. The store loop (fill_l1_range) writes one 4-byte word per store, so a block with padding
// is cleared by the iDMA zero device (noc.async_write_zeros) in one transaction over the whole block before its rows
// are read into it, and a block of pure padding with one transaction and no stores. The zero barrier is taken
// before the first read of the block is issued, because the window must not be written until the transaction
// has finished. A non-zero pad value keeps the stores.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t tile_height = 32;

    constexpr uint32_t tile_row_shift_bits = get_arg(args::tile_row_shift_bits);
    constexpr uint32_t unpadded_X_size = get_arg(args::unpadded_X_size);
    constexpr uint32_t elem_size = get_arg(args::elem_size);
    constexpr uint32_t num_pages_in_row = get_arg(args::num_pages_in_row);
    constexpr uint32_t page_size = get_arg(args::page_size);
    constexpr uint32_t size_of_valid_data_in_last_page_in_row = get_arg(args::size_of_valid_data_in_last_page_in_row);

    const uint32_t padded_X_size = get_arg(args::padded_X_size);
    const uint32_t pad_value = get_arg(args::pad_value);
    const uint32_t start_page_id = get_arg(args::start_page_id);
    const uint32_t n_block_reps = get_arg(args::n_block_reps);

    const uint32_t num_tiles_per_row =
        padded_X_size >> tile_row_shift_bits;  // bytes per row / bytes per tile row (64 for 2-byte elements)

    const auto s = TensorAccessor(tensor::src);
    Noc noc;
    DataflowBuffer dfb_in0(dfb::in0);

    auto pad_blocks = [&](uint32_t num_blocks) {
        for (uint32_t i = 0; i < num_blocks; i++) {
            dfb_in0.reserve_back(num_tiles_per_row);
            uint32_t l1_write_addr = dfb_in0.get_write_ptr();
            const uint32_t pad_bytes = padded_X_size << 5;  // "<< 5" = "* tile_height"
            if (pad_value == 0) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(l1_write_addr), pad_bytes);
                noc.write_zeros_l1_barrier();
            } else {
                dataflow_kernel_lib::fill_l1_range<elem_size>(l1_write_addr, pad_bytes, pad_value);
            }
            dfb_in0.push_back(num_tiles_per_row);
        }
    };

    auto read_block = [&](uint32_t base_page_id, uint32_t num_rows) {
        uint32_t padding_rows = (tile_height - num_rows) & 31;
        bool has_rows = (num_rows + padding_rows) > 0;

        dfb_in0.reserve_back(num_tiles_per_row * has_rows);
        uint32_t l1_write_addr = dfb_in0.get_write_ptr();
        const bool block_has_padding = padding_rows != 0 || padded_X_size != unpadded_X_size;
        const bool zero_block = pad_value == 0 && has_rows && block_has_padding;
        if (zero_block) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(l1_write_addr), padded_X_size * tile_height);
            noc.write_zeros_l1_barrier();
        }
        for (uint32_t k = 0; k < num_rows; k++) {
            uint32_t start_of_row_l1_write_addr = l1_write_addr;
            for (uint32_t i = 0; i < num_pages_in_row - 1; i++) {
                CoreLocalMem<uint32_t> dst(l1_write_addr);
                noc.async_read(
                    s,
                    dst,
                    page_size,
                    {.page_id = base_page_id + k * num_pages_in_row + i, .offset_bytes = 0},
                    {.offset_bytes = 0});
                l1_write_addr += page_size;
            }
            // Process the last page in a row separately, as it may have padding at the end
            CoreLocalMem<uint32_t> dst(l1_write_addr);
            noc.async_read(
                s,
                dst,
                size_of_valid_data_in_last_page_in_row,
                {.page_id = base_page_id + k * num_pages_in_row + num_pages_in_row - 1, .offset_bytes = 0},
                {.offset_bytes = 0});
            uint32_t size_of_padding_columns = padded_X_size - unpadded_X_size;
            const uint32_t col_pad_addr = start_of_row_l1_write_addr + unpadded_X_size;
            if (!zero_block) {
                dataflow_kernel_lib::fill_l1_range<elem_size>(col_pad_addr, size_of_padding_columns, pad_value);
            }
            l1_write_addr += size_of_valid_data_in_last_page_in_row + size_of_padding_columns;
        }

        const uint32_t row_pad_bytes = padding_rows * padded_X_size;
        if (!zero_block) {
            dataflow_kernel_lib::fill_l1_range<elem_size>(l1_write_addr, row_pad_bytes, pad_value);
        }
        noc.async_read_barrier();
        dfb_in0.push_back(num_tiles_per_row * has_rows);
    };

    uint32_t page_id = start_page_id;
    // The block-representation stream is a variable-count collection walked positionally, so it comes
    // in as runtime varargs (0-indexed within the vararg section) rather than as named arguments.
    uint32_t rt_arg_idx = 0;
    uint32_t count = 1;
    constexpr int32_t n_mixed_idx = 1;
    constexpr int32_t n_pad_idx = 2;
    constexpr int32_t times_idx = 3;
    constexpr uint32_t repeat_ct_idx = 4;
    constexpr int32_t num_rt_idx = 5;

    for (uint32_t block_rep_idx = 0; block_rep_idx < n_block_reps; ++block_rep_idx) {
        const uint32_t repeat_count =
            get_vararg(rt_arg_idx + repeat_ct_idx);      // number of times the same block representation is used
        const uint32_t n_data = get_vararg(rt_arg_idx);  // number of full tile-rows
        const uint32_t n_mixed = get_vararg(rt_arg_idx + n_mixed_idx);  // number of rows in a partially filled tile-row
        const uint32_t n_pads = get_vararg(rt_arg_idx + n_pad_idx);     // number of padding tile-rows
        const uint32_t times = get_vararg(rt_arg_idx + times_idx);  // number of times the pattern of tile-rows repeats
        if (count == repeat_count) {
            rt_arg_idx = rt_arg_idx + num_rt_idx;
            count = 1;
        } else {
            count++;
        }
        for (uint32_t t = 0; t < times; ++t) {
            for (uint32_t y_t = 0; y_t < n_data; y_t++) {
                read_block(page_id, tile_height);
                page_id += tile_height * num_pages_in_row;
            }

            read_block(page_id, n_mixed);
            page_id += n_mixed * num_pages_in_row;

            pad_blocks(n_pads);
        }
    }
}

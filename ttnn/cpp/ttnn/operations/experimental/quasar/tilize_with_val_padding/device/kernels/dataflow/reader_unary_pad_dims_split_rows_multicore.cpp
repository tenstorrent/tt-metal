// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

// Fills n_bytes starting where mem points. The fill's alignment math needs the raw address.
template <uint32_t val_size, typename T>
FORCE_INLINE void fill_with_val(const CoreLocalMem<T>& mem, uint32_t n_bytes, uint32_t val) {
    dataflow_kernel_lib::fill_l1_range<val_size>(
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(mem)), n_bytes, val);
}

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
        padded_X_size >> tile_row_shift_bits;  // means / 64, assuming bfloat16, there are 64 bytes per tile row

    const auto s = TensorAccessor(tensor::input);
    Noc noc;
    DataflowBuffer cb_in0(dfb::in);

    auto pad_blocks = [&](uint32_t num_blocks) {
        for (uint32_t i = 0; i < num_blocks; i++) {
            cb_in0.reserve_back(num_tiles_per_row);
            if (pad_value == 0) {
                // [port of amokan/avgpool_write_zeroes 3ddffac] Zero the whole tile-row with the iDMA zero
                // device: writes TL1 directly, so NO scoped_write_lock and NO D$/L2 flush -- those CPU-side
                // coherency ops are the slow reader work that stalls the tilize compute MOP and trips
                // 0x19/0x119. Zero is the sum/mean pad identity (avgpool); non-zero pads keep the lock+fill.
                noc.async_write_zeros(cb_in0, padded_X_size << 5);  // "<< 5" = "* tile_height"
                noc.write_zeros_l1_barrier();
            } else {
                // Scoped write lock over the whole tile-row: caching and store ordering are handled by
                // it, so the tilize UNPACK sees the fill and it is ordered ahead of the push_back. No
                // NOC traffic in this block, so the lock can cover the entire fill.
                const auto lock = cb_in0.scoped_write_lock(num_tiles_per_row);
                // pad the tile by reading values from zero buffer in L1
                fill_with_val<elem_size>(lock.get_ptr(), padded_X_size << 5, pad_value);  // "<< 5" = "* tile_height"
            }
            cb_in0.push_back(num_tiles_per_row);
        }
    };

    auto read_block = [&](uint32_t base_page_id, uint32_t num_rows) {
        uint32_t padding_rows = (tile_height - num_rows) & 31;
        bool has_rows = (num_rows + padding_rows) > 0;
        // The pad value is the reduction's identity (0 for sum/mean, ±inf for max/min), so zero is the
        // common case but not the only one -- keep the lock + CPU-store path for the rest.
        const bool zero_pad = (pad_value == 0);

        cb_in0.reserve_back(num_tiles_per_row * has_rows);
        if (zero_pad) {
            // [port of amokan/avgpool_write_zeroes 3ddffac] NOC reads write the valid data straight to TL1
            // and the iDMA zero device zeros the pad columns/rows (also TL1) -- no scoped_write_lock and no
            // D$/L2 flush, the CPU-side coherency ops that stall the tilize compute MOP (0x19/0x119). The pad
            // zeros are left in flight; write_zeros_l1_barrier after the loop drains them at once. Reads and
            // zeros target disjoint bytes.
            uint32_t dst_offset = 0;
            for (uint32_t k = 0; k < num_rows; k++) {
                for (uint32_t i = 0; i < num_pages_in_row - 1; i++) {
                    noc.async_read(
                        s,
                        cb_in0,
                        page_size,
                        {.page_id = base_page_id + k * num_pages_in_row + i, .offset_bytes = 0},
                        {.offset_bytes = dst_offset});
                    dst_offset += page_size;
                }
                // Process the last page in a row separately, as it may have padding at the end
                noc.async_read(
                    s,
                    cb_in0,
                    size_of_valid_data_in_last_page_in_row,
                    {.page_id = base_page_id + k * num_pages_in_row + num_pages_in_row - 1, .offset_bytes = 0},
                    {.offset_bytes = dst_offset});
                const uint32_t size_of_padding_columns = padded_X_size - unpadded_X_size;
                // Zero this row's padding columns (offset past the just-read valid payload). Left in flight.
                noc.async_write_zeros(
                    cb_in0,
                    size_of_padding_columns,
                    {.offset_bytes = dst_offset + size_of_valid_data_in_last_page_in_row});
                dst_offset += size_of_valid_data_in_last_page_in_row + size_of_padding_columns;
            }
            // Trailing pad rows (padding_rows is 0 for a full 32-row block -> no-op).
            noc.async_write_zeros(cb_in0, padding_rows * padded_X_size, {.offset_bytes = dst_offset});
            noc.write_zeros_l1_barrier();
            noc.async_read_barrier();
        } else {
            // One write lock over the whole reserved tile-row, covering both the NOC reads and the CPU
            // pad fills. The lock also handles caching and orders the fills ahead of the push_back.
            // The loop walks l1_write_ptr (a byte pointer) itself, so the addressing is unchanged -- get_ptr()
            // only exposes the start of the run.
            const auto lock = cb_in0.scoped_write_lock(num_tiles_per_row * has_rows);
            CoreLocalMem<uint8_t> l1_write_ptr = lock.get_ptr<uint8_t>();
            uint32_t dst_offset = 0;
            for (uint32_t k = 0; k < num_rows; k++) {
                const CoreLocalMem<uint8_t> start_of_row_l1_write_ptr = l1_write_ptr;
                for (uint32_t i = 0; i < num_pages_in_row - 1; i++) {
                    noc.async_read(
                        s,
                        cb_in0,
                        page_size,
                        {.page_id = base_page_id + k * num_pages_in_row + i, .offset_bytes = 0},
                        {.offset_bytes = dst_offset});
                    dst_offset += page_size;
                    l1_write_ptr += page_size;
                }
                // Process the last page in a row separately, as it may have padding at the end
                noc.async_read(
                    s,
                    cb_in0,
                    size_of_valid_data_in_last_page_in_row,
                    {.page_id = base_page_id + k * num_pages_in_row + num_pages_in_row - 1, .offset_bytes = 0},
                    {.offset_bytes = dst_offset});
                uint32_t size_of_padding_columns = padded_X_size - unpadded_X_size;
                fill_with_val<elem_size>(
                    start_of_row_l1_write_ptr + unpadded_X_size, size_of_padding_columns, pad_value);
                dst_offset += size_of_valid_data_in_last_page_in_row + size_of_padding_columns;
                l1_write_ptr += size_of_valid_data_in_last_page_in_row + size_of_padding_columns;
            }

            fill_with_val<elem_size>(l1_write_ptr, padding_rows * padded_X_size, pad_value);
            noc.async_read_barrier();
        }
        cb_in0.push_back(num_tiles_per_row * has_rows);
    };

    uint32_t page_id = start_page_id;
    // The per-BlockRep groups are read positionally via get_vararg() (the named-arg channel
    // carries the fixed prefix; the variable-count 5-uint groups are varargs). The vararg
    // index space is separate from the named args, so it starts at 0.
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

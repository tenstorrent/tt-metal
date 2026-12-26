// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// KEEP IN SYNC WITH reader_unary_pad_multicore_both_dims.cpp, the form this file forks so that WH/BH keep their
// binary; plain tilize binds that file on Quasar too. The block walk and the argument set are the same. Three
// things differ. Zero padding: the store loop (fill_l1_range) writes one 4-byte word per store, so a sub-block
// with padding is cleared by the iDMA zero device (noc.async_write_zeros) in one transaction over the whole
// sub-block before its rows are read into it, and the zero barrier is taken before the first read is issued,
// because the window must not be written until the transaction has finished. A non-zero pad value keeps the
// stores.
// Read barrier: rows that are read straight into the block and have no pad tail to store share one barrier per
// sub-block instead of taking one each. This holds for every pad value.
// Staging read: a row that goes through the staging buffer is read up to its last byte and no further, so the
// read of a tensor's last row stays inside the tensor's buffer.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"
using tt::data_movement::common::tt_memmove;

void kernel_main() {
    constexpr auto total_num_rows = get_arg(args::total_num_rows);
    constexpr auto third_dim = get_arg(args::third_dim);
    constexpr auto tile_height = get_arg(args::tile_height);
    constexpr auto element_size = get_arg(args::element_size);
    constexpr auto unpadded_X_size = get_arg(args::unpadded_X_size);
    constexpr auto dram_alignment = get_arg(args::dram_alignment);
    constexpr uint64_t dram_align_mask = ~static_cast<uint64_t>(dram_alignment - 1);
    constexpr uint64_t dram_align_offset = static_cast<uint64_t>(dram_alignment - 1);

    const uint32_t pad_value = get_arg(args::pad_value);

    const auto s = TensorAccessor(tensor::src);
    Noc noc;
    // `in` is the row-major block this instance fills; `staging` is its per-row DRAM-alignment scratch.
    // Each block width gets its own correctly-sized in/staging pair (bound per KernelSpec) rather than
    // fixed indices, because a factory whose work split gives cores different block widths must give
    // each width its own buffers: the raw block write below cannot wrap, so a buffer's size must stay
    // an exact multiple of the block pushed into it.
    DataflowBuffer dfb_in0(dfb::in);
    Scratchpad<uint8_t> staging(scratch::staging);

    // Raw L1 address needed: rounded up to dram_alignment below and fed to fill_l1_range / tt_memmove arithmetic.
    uint32_t temp_addr_raw = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(staging.local_mem()));
    uint32_t temp_addr = (temp_addr_raw + dram_alignment - 1) & ~(dram_alignment - 1);

    auto read_block = [&](uint32_t num_rows,
                          uint32_t start_row_id,
                          uint32_t start_column_id,
                          uint32_t width_size,
                          uint32_t size_2d,
                          uint32_t single_block_size) {
        const uint32_t padding_rows = tile_height - num_rows;

        dfb_in0.reserve_back(single_block_size);
        uint32_t l1_write_addr = dfb_in0.get_write_ptr();

        // Every row of the sub-block holds the same number of source bytes, so one test covers its column padding.
        const uint32_t block_data_size =
            (start_column_id < unpadded_X_size)
                ? ((unpadded_X_size - start_column_id < width_size) ? unpadded_X_size - start_column_id : width_size)
                : 0;
        const bool zero_block = pad_value == 0 && (padding_rows != 0 || block_data_size != width_size);
        if (zero_block) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(l1_write_addr), tile_height * width_size);
            noc.write_zeros_l1_barrier();
        }
        bool reads_in_flight = false;

        for (uint32_t k = start_row_id; k < start_row_id + num_rows; k++) {
            // Bytes of this row the source still holds past start_column_id. A sub-block that starts in
            // the padding region (wide column padding splits into several sub-blocks) reads nothing and
            // is filled with pad_value; a partial one reads only what the row has, never past the page.
            const uint32_t this_block_size = block_data_size;
            const uint32_t to_pad = width_size - this_block_size;
            if (this_block_size == 0) {
                if (!zero_block) {
                    dataflow_kernel_lib::fill_l1_range<element_size>(l1_write_addr, width_size, pad_value);
                }
                l1_write_addr += width_size;
                continue;
            }

            uint64_t src_noc_addr = s.get_noc_addr(size_2d + k);
            if (((src_noc_addr + (uint64_t)start_column_id) & dram_align_offset) ==
                ((uint64_t)l1_write_addr & dram_align_offset)) {
                // Source and block agree modulo the DRAM alignment: read straight into the block.
                CoreLocalMem<uint32_t> dst(l1_write_addr);
                noc.async_read(
                    s,
                    dst,
                    this_block_size,
                    {.page_id = size_2d + k, .offset_bytes = start_column_id},
                    {.offset_bytes = 0});

                if (zero_block || to_pad == 0) {
                    reads_in_flight = true;
                } else {
                    noc.async_read_barrier();
                    dataflow_kernel_lib::fill_l1_range<element_size>(
                        l1_write_addr + this_block_size, to_pad, pad_value);
                }
            } else {
                // If there is a mis-alignment, we first load the data to a middle L1 buffer, then copy to the
                // final buffer. The aligned-down source is a full NoC address, supplied opaquely via
                // PrecomposedUnicastEndpoint.
                const uint64_t aligned_src_noc_addr = (src_noc_addr + (uint64_t)start_column_id) & dram_align_mask;
                const uint32_t bytes_before_row =
                    static_cast<uint32_t>((src_noc_addr + (uint64_t)start_column_id) & dram_align_offset);
                CoreLocalMem<uint32_t> temp_dst(temp_addr);
                noc.async_read(
                    PrecomposedUnicastEndpoint{},
                    temp_dst,
                    this_block_size + bytes_before_row,
                    {.noc_addr = aligned_src_noc_addr},
                    {.offset_bytes = 0});

                // Block before copying data from tmp to the input buffer
                noc.async_read_barrier();

                if (to_pad > 0 && !zero_block) {
                    uint32_t fill_addr =
                        temp_addr + ((src_noc_addr + (uint64_t)start_column_id) & dram_align_offset) + this_block_size;
                    // fill_l1_range CPU-writes the pad tail into the `staging` Scratchpad; scoped_lock flushes
                    // those writes out of L2 before tt_memmove NOC-reads the region below. No-op on WH/BH.
                    CoreLocalMem<uint8_t> fill_mem(fill_addr);
                    auto fill_lock = fill_mem.scoped_lock(to_pad);
                    dataflow_kernel_lib::fill_l1_range<element_size>(fill_addr, to_pad, pad_value);
                }

                // A cleared sub-block takes the data bytes only: the staged pad tail was not filled, and the tail
                // in the block is already zero.
                tt_memmove<false, false, true, 0>(
                    noc,
                    l1_write_addr,
                    temp_addr + ((src_noc_addr + (uint64_t)start_column_id) & dram_align_offset),
                    zero_block ? this_block_size : width_size);
            }

            l1_write_addr += width_size;
        }

        const uint32_t row_pad_bytes = padding_rows * width_size;
        if (!zero_block) {
            dataflow_kernel_lib::fill_l1_range<element_size>(l1_write_addr, row_pad_bytes, pad_value);
        }
        l1_write_addr += row_pad_bytes;

        if (reads_in_flight) {
            noc.async_read_barrier();
        }
        dfb_in0.push_back(single_block_size);
    };

    const uint32_t width_size = get_arg(args::width_size);

    uint32_t size_2d = 0;
    for (uint32_t dim3 = 0; dim3 < third_dim; dim3++) {
        uint32_t start_row_id = get_arg(args::start_row_id);
        uint32_t start_column_id = get_arg(args::start_column_id);
        uint32_t single_block_size_row_arg = get_arg(args::single_block_size_row_arg);
        uint32_t single_block_size_col_arg = get_arg(args::single_block_size_col_arg);
        uint32_t sub_block_width_size = get_arg(args::sub_block_width_size);
        uint32_t single_sub_block_size_row_arg = get_arg(args::single_sub_block_size_row_arg);

        for (uint32_t b = 0; b < single_block_size_col_arg; b++) {
            // Compute consumes a block for every output tile-row, including those past the source height.
            uint32_t this_block_num_rows = 0;
            if (start_row_id < total_num_rows) {
                this_block_num_rows =
                    (total_num_rows - start_row_id < tile_height) ? total_num_rows - start_row_id : tile_height;
            }
            for (uint32_t m = 0; m < width_size; m += sub_block_width_size) {
                uint32_t start_column_id_u = start_column_id + m;
                read_block(
                    this_block_num_rows,
                    start_row_id,
                    start_column_id_u,
                    sub_block_width_size,
                    size_2d,
                    single_sub_block_size_row_arg);
            }
            start_row_id += tile_height;
        }
        size_2d += total_num_rows;
    }
}

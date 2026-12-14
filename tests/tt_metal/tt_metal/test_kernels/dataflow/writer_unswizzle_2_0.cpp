// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of writer_unswizzle.cpp: named runtime args and a DataflowBuffer binding "in" (consumer).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t dst_addr = get_arg(args::dst_addr);
    uint32_t dst_bank_id = get_arg(args::dst_bank_id);
    uint32_t inner_r = get_arg(args::inner_r);
    uint32_t inner_c = get_arg(args::inner_c);
    uint32_t num_sub_blocks_m = get_arg(args::num_sub_blocks_m);
    uint32_t num_sub_blocks_n = get_arg(args::num_sub_blocks_n);
    uint32_t stride_r = get_arg(args::stride_r);
    uint32_t stride_subblock_r = get_arg(args::stride_subblock_r);
    uint32_t stride_subblock_c = get_arg(args::stride_subblock_c);

    DataflowBuffer dfb_in(dfb::in);
    Noc noc;

    // single-tile ublocks
    uint32_t ublock_size_bytes = dfb_in.get_entry_size();
    uint32_t ublock_size_tiles = 1;

    uint32_t dram_address_block_row_beginning = dst_addr;

    for (uint32_t sb_m = 0; sb_m < num_sub_blocks_m; sb_m++) {
        uint32_t dram_address_block_beginning = dram_address_block_row_beginning;
        for (uint32_t sb_n = 0; sb_n < num_sub_blocks_n; sb_n++) {
            uint32_t dram_address_r = dram_address_block_beginning;
            for (uint32_t r = 0; r < inner_r; r++) {
                uint32_t dram_address_c = dram_address_r;
                for (uint32_t c = 0; c < inner_c; c++) {
                    dfb_in.wait_front(ublock_size_tiles);

                    noc.async_write(
                        dfb_in,
                        AllocatorBank<AllocatorBankType::DRAM>{},
                        ublock_size_bytes,
                        {},
                        {.bank_id = dst_bank_id, .addr = dram_address_c});

                    noc.async_write_barrier();

                    dfb_in.pop_front(ublock_size_tiles);
                    dram_address_c += ublock_size_bytes;
                }
                dram_address_r += stride_r;  // goto next row within sub-block
            }
            dram_address_block_beginning += stride_subblock_c;  // move to next sub-block on c dim
        }
        dram_address_block_row_beginning += stride_subblock_r;  // move to next sub-block on r dim
    }
}

// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Kernel args
    uint32_t src_addr = get_arg(args::src_addr);
    uint32_t src_bank_id = get_arg(args::src_bank_id);
    uint32_t num_tiles_r = get_arg(args::num_tiles_r);
    uint32_t num_tiles_c = get_arg(args::num_tiles_c);

    // How many bytes along a row in the original tensor
    uint32_t num_bytes_per_tensor_row = get_arg(args::num_bytes_per_tensor_row);

    /*
        Constants
        Since I am 'constexpr'ing here, I can multiply
    */
    constexpr uint32_t num_bytes_per_tile_row = 64;  // 32 bfloat16, each 2 bytes
    constexpr uint32_t num_bytes_for_sending_eight_tile_rows = num_bytes_per_tile_row * 8;
    constexpr uint32_t num_bytes_for_sending_seven_tile_rows = num_bytes_per_tile_row * 7;
    constexpr uint32_t num_bytes_for_sending_twenty_four_tile_rows = num_bytes_per_tile_row * 24;

    // Initialize experimental API objects
    DataflowBuffer cb(dfb::out);
    Noc noc;
    constexpr AllocatorBankType bank_type = AllocatorBankType::DRAM;
    AllocatorBank<bank_type> src_dram;

    std::uint32_t num_bytes_per_tile = cb.get_entry_size();

    // Variables
    std::uint32_t start_dram_addr_offset_for_tensor_row = 0;

    for (std::uint32_t i = 0; i < num_tiles_r; i++) {
        for (std::uint32_t j = 0; j < 32; j++) {
            std::uint32_t src_addr_ = src_addr + start_dram_addr_offset_for_tensor_row;
            for (std::uint32_t k = 0; k < num_tiles_c; k++) {
                cb.reserve_back(1);

                // Read one row of data
                uint32_t cb_write_offset = 0;

                noc.async_read(
                    src_dram,
                    cb,
                    num_bytes_per_tile_row,
                    {.bank_id = src_bank_id, .addr = src_addr_},
                    {.offset_bytes = cb_write_offset});

                // We move one row down
                cb_write_offset += num_bytes_per_tile_row;

                /*
                    Move 31 rows of zeros behind the row that we just moved. We send
                    8 rows three times, then we send 7 rows
                */
                for (std::uint32_t z = 0; z < 3; z++) {
                    noc.async_write_zeros(cb, num_bytes_for_sending_eight_tile_rows, {.offset_bytes = cb_write_offset});
                    cb_write_offset += num_bytes_for_sending_eight_tile_rows;
                }

                noc.async_write_zeros(cb, num_bytes_for_sending_seven_tile_rows, {.offset_bytes = cb_write_offset});

                src_addr_ += num_bytes_per_tile;
                noc.async_read_barrier();
                noc.write_zeros_l1_barrier();
                cb.push_back(1);

            }  // End num_tiles_c loop
            start_dram_addr_offset_for_tensor_row += num_bytes_per_tile_row;
        }  // End 32 iter loop
        start_dram_addr_offset_for_tensor_row += num_bytes_per_tensor_row;
    }  // End num_tiles_r loop
}

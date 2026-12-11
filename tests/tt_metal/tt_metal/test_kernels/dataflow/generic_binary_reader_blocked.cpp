// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version: named runtime args and DataflowBuffer bindings "in0" / "in1" (producer).
// Referenced only by test_generic_binary_reader_matmul_large_block.cpp.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

// This kernel is used to read untilized src0 data from DRAM and copy it to L1 in tilized layout.
// For layout transformation, it uses a list of source addresses (a vector in L1 written by the host) to perform
// scattered and multiple reads from DRAM. The kernel writes to contiguous location in the L1 DFB. Therefore, the src
// addresses must be provided in the order in which tiles are generated. It expects src1 data to already be tilized and
// it simply copies it to L1.
void kernel_main() {
    std::uint32_t dram_buffer_src0_addr = get_arg(args::src0_addr);
    std::uint32_t dram_src0_bank_id = get_arg(args::src0_bank_id);
    std::uint32_t dram_buffer_src1_addr = get_arg(args::src1_addr);
    std::uint32_t dram_src1_bank_id = get_arg(args::src1_bank_id);
    std::uint32_t address_map_l1_addr = get_arg(args::address_map_l1_addr);
    std::uint32_t num_blocks = get_arg(args::num_blocks);
    std::uint32_t src0_num_reads_per_block = get_arg(args::src0_num_reads_per_block);
    std::uint32_t src0_dram_read_size_bytes = get_arg(args::src0_dram_read_size_bytes);
    std::uint32_t src1_num_bytes_per_block = get_arg(args::src1_num_bytes_per_block);
    std::uint32_t src0_num_tiles_per_block = get_arg(args::src0_num_tiles_per_block);
    std::uint32_t src1_num_tiles_per_block = get_arg(args::src1_num_tiles_per_block);

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    CoreLocalMem<std::uint32_t> source_addresses(address_map_l1_addr);
    // The host writes this map into L1; on Quasar the lock invalidates the cached copy of it before it is read.
    const auto source_addresses_lock = source_addresses.scoped_lock(num_blocks * src0_num_reads_per_block);
    Noc noc;

    uint32_t source_addresses_list_index = 0;
    // We push one block of tiles of src0 and src1.
    // src0 and src1 can have different number of tiles per block.
    for (uint32_t b = 0; b < num_blocks; b += 1) {
        dfb0.reserve_back(src0_num_tiles_per_block);
        dfb1.reserve_back(src1_num_tiles_per_block);

        // src1 is already tilized in DRAM. Read the whole block of tiles in a single DRAM read access.
        // src0 is not tilized in DRAM.
        noc.async_read(
            AllocatorBank<AllocatorBankType::DRAM>{},
            dfb1,
            src1_num_bytes_per_block,
            {.bank_id = dram_src1_bank_id, .addr = dram_buffer_src1_addr},
            {.offset_bytes = 0});

        // For src0, Do multiple DRAM read accesses using addresses provided in "source_addresses" to produce one block
        // of tiles The source addresses in the list must be in the order of tiles
        for (uint32_t i = 0; i < src0_num_reads_per_block; i++) {
            uint32_t src_addr = source_addresses[source_addresses_list_index];
            noc.async_read(
                AllocatorBank<AllocatorBankType::DRAM>{},
                dfb0,
                src0_dram_read_size_bytes,
                {.bank_id = dram_src0_bank_id, .addr = dram_buffer_src0_addr + src_addr},
                {.offset_bytes = i * src0_dram_read_size_bytes});
            source_addresses_list_index += 1;
        }
        noc.async_read_barrier();

        dram_buffer_src1_addr += src1_num_bytes_per_block;
        dfb0.push_back(src0_num_tiles_per_block);
        dfb1.push_back(src1_num_tiles_per_block);
    }
}

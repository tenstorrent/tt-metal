// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version: named runtime args and DataflowBuffer bindings "in0" / "in1" (producer).
// Referenced only by test_multiple_programs.cpp.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t dram_buffer_src0_addr = get_arg(args::src0_addr);
    uint32_t dram_src0_bank_id = get_arg(args::src0_bank_id);

    uint32_t dram_buffer_src1_addr = get_arg(args::src1_addr);
    uint32_t dram_src1_bank_id = get_arg(args::src1_bank_id);

    uint32_t num_tiles = get_arg(args::num_tiles);

    Noc noc;
    AllocatorBank<AllocatorBankType::DRAM> dram_src;

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);

    // single-tile chunks
    uint32_t chunk_size_bytes_0 = dfb0.get_entry_size();
    uint32_t chunk_size_bytes_1 = dfb1.get_entry_size();
    uint32_t chunk_size_tiles = 1;

    // read a chunk of tiles at the time from DRAM to L1 buffer, and push a chunk at the time to unpacker
    for (uint32_t i = 0; i < num_tiles; i += chunk_size_tiles) {
        dfb0.reserve_back(chunk_size_tiles);
        dfb1.reserve_back(chunk_size_tiles);

        noc.async_read(
            dram_src, dfb0, chunk_size_bytes_0, {.bank_id = dram_src0_bank_id, .addr = dram_buffer_src0_addr}, {});
        noc.async_read(
            dram_src, dfb1, chunk_size_bytes_1, {.bank_id = dram_src1_bank_id, .addr = dram_buffer_src1_addr}, {});

        noc.async_read_barrier();

        dfb0.push_back(chunk_size_tiles);
        dfb1.push_back(chunk_size_tiles);

        dram_buffer_src0_addr += chunk_size_bytes_0;
        dram_buffer_src1_addr += chunk_size_bytes_1;
    }
}

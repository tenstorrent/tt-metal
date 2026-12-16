// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of writer_binary.cpp: drains two DFBs (in0, in1) into DRAM from one data-movement kernel, one
// tile of each per step. For Gen1 (WH/BH), where a program with two outputs cannot afford a writer per output next
// to its reader (only two DM processors).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t dst0_addr = get_arg(args::dst0_addr);
    const uint32_t dst0_bank_id = get_arg(args::dst0_bank_id);
    uint32_t dst1_addr = get_arg(args::dst1_addr);
    const uint32_t dst1_bank_id = get_arg(args::dst1_bank_id);
    const uint32_t num_tiles = get_arg(args::num_tiles);

    Noc noc;
    AllocatorBank<AllocatorBankType::DRAM> dram_dst;

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    const uint32_t tile0_size_bytes = dfb0.get_entry_size();
    const uint32_t tile1_size_bytes = dfb1.get_entry_size();

    for (uint32_t i = 0; i < num_tiles; i++) {
        dfb0.wait_front(1);
        dfb1.wait_front(1);
        noc.async_write(dfb0, dram_dst, tile0_size_bytes, {}, {.bank_id = dst0_bank_id, .addr = dst0_addr});
        noc.async_write(dfb1, dram_dst, tile1_size_bytes, {}, {.bank_id = dst1_bank_id, .addr = dst1_addr});
        noc.async_write_barrier();
        dfb0.pop_front(1);
        dfb1.pop_front(1);
        dst0_addr += tile0_size_bytes;
        dst1_addr += tile1_size_bytes;
    }
}

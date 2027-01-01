// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// direct_reader_unary_2_0.cpp for NUM_IN DataflowBuffers (out0, out1, ...) in one kernel: Blackhole takes two data
// movement kernels per core, so a compute test with two inputs and a writer needs its inputs on one reader. Stream i
// is num_tiles<i> entries from src_addr<i> (DRAM bank 0, entries back to back), pushed one after the other: every
// DFB but the last must hold its whole stream.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

template <typename Token>
void feed(Token token, uint32_t addr, uint32_t num_tiles) {
    AllocatorBank<AllocatorBankType::DRAM> dram;
    Noc noc;
    DataflowBuffer dfb(token);
    const uint32_t entry_bytes = dfb.get_entry_size();
    for (uint32_t i = 0; i < num_tiles; ++i, addr += entry_bytes) {
        dfb.reserve_back(1);
        noc.async_read(dram, dfb, entry_bytes, {.bank_id = 0, .addr = addr}, {});
        noc.async_read_barrier();
        dfb.push_back(1);
    }
    dfb.finish();
}

static_assert(NUM_IN >= 1 && NUM_IN <= 3, "this reader feeds out0 .. out2");

void kernel_main() {
    feed(dfb::out0, get_arg(args::src_addr0), get_arg(args::num_tiles0));
#if NUM_IN > 1
    feed(dfb::out1, get_arg(args::src_addr1), get_arg(args::num_tiles1));
#endif
#if NUM_IN > 2
    feed(dfb::out2, get_arg(args::src_addr2), get_arg(args::num_tiles2));
#endif
}

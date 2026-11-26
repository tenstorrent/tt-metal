// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Measurement only (moe/tests/test_overlap_dram.py): a second set of DRAM readers on a chip. The kernel reads
// `total` bytes of one DRAM bank, chunk by chunk, into a scratch range of its own core's L1 (every chunk over the one
// before: the bytes are not used), two reads in flight, and leaves its start and end stamps. Data movement only: NoC
// reads from DRAM and their barriers; no circular buffer, no semaphore, no fabric, no word of another core.
//
// Runtime args: 0 cycles to hold before the first read; 1 DRAM bank; 2 address in the bank; 3 bytes of the bank
// the reads wrap in; 4 bytes to read in all; 5 bytes a read (a multiple of 64); 6 scratch address (L1, this core);
// 7 address of 4 uint32 words of this core's L1: 0 the wall clock at the first read, 1 at the end, 2 runs.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t hold = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
    const uint32_t span = get_arg_val<uint32_t>(3);
    const uint32_t total = get_arg_val<uint32_t>(4);
    const uint32_t chunk = get_arg_val<uint32_t>(5);
    const uint32_t scratch = get_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));

    const uint32_t t_launch = get_timestamp_32b();
    while (get_timestamp_32b() - t_launch < hold) {
    }
    const uint32_t t0 = get_timestamp_32b();
    uint32_t at = 0;
    uint32_t n = 0;
    for (uint32_t done = 0; done < total; done += chunk) {
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, base + at), scratch, chunk);
        at += chunk;
        if (at + chunk > span) {
            at = 0;
        }
        if ((++n & 1u) == 0) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    w[0] = t0;
    w[1] = get_timestamp_32b();
    w[2] = w[2] + 1;
}

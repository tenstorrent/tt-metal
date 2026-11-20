// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A layer's sink peer for the attention half's merge cores, written at the start of the layer (inside P1, on a core
// P1 does not use) so that one sink buffer serves every layer of a trace: the peer's max / sum tile (512 B: the 8
// heads' sink logits of this chip's head group and sum = 1; the 16 O tiles behind it stay zero) arrives as runtime
// arguments and goes to the same address on each of the merge cores. P2 of the same layer reads it; on a chip P2
// starts after P1 has ended, and P1 ends after this kernel's write barrier.
//
// Data movement only: local stores and NoC writes inside this chip; no circular buffer, no semaphore, no wait on
// anything but the write barrier.
//
// Runtime args: 0 the sink buffer's address (on a merge core), 1 a scratch of `words` uint32 on this core at an
// address congruent to it modulo 16, 2 n merge cores, then n x (NoC x | y << 16), then `words`, then the words.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t sink = get_arg_val<uint32_t>(0);
    const uint32_t scratch = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    const uint32_t words = get_arg_val<uint32_t>(3 + n);
    volatile tt_l1_ptr uint32_t* buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t i = 0; i < words; ++i) {
        buf[i] = get_arg_val<uint32_t>(4 + n + i);
    }
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t core = get_arg_val<uint32_t>(3 + c);
        noc_async_write(scratch, get_noc_addr(core & 0xFFFF, core >> 16, sink), 4 * words);
    }
    noc_async_write_barrier();
}

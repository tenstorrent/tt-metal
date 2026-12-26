// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A store to L1 and the store that issues a NoC command go to different memories, so the NoC can read a source word
// before an earlier store to it has landed and send the old value; a fence only drains the store queue.  Reading the
// last stored word back, and using it, orders the two.
// https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/BabyRISCV/MemoryOrdering.md
//
// Multicasts: one that reserves its path can lose a flit and hang the NoC when it meets another multicast
// (NOC_CMD_PATH_RESERVE in https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/MemoryMap.md).
// Start one only when the receivers have acknowledged the previous: noc_async_write_barrier, noc_async_writes_flushed
// is not enough. Data-movement kernels only.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Call between the last store to a NoC write's source bytes, the word at `last`, and that write.
FORCE_INLINE void settle(uint32_t last) {
    invalidate_l1_cache();  // the load below must come from L1
    const uint32_t word = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(last);
    asm volatile("addi x0, %0, 0" : : "r"(word));
}

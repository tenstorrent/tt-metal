// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "risc_common.h"

namespace conv2d_l1 {

// A NEO thread's load of the word at `addr`, which another writer stores (the NoC, a data-movement hart, another
// NEO). The load follows a fence, as the firmware's own waits on such a word do (invalidate_l1_cache): the thread's
// read cache may hold the line as it was before the write.
ALWI uint32_t fresh_word(uint32_t addr) {
    invalidate_l1_cache();
    return *reinterpret_cast<const volatile uint32_t*>(static_cast<uintptr_t>(addr));
}

// Holds the thread until the word at `addr` is `expect`.
ALWI void wait_word(uint32_t addr, uint32_t expect) {
    while (fresh_word(addr) != expect) {
    }
}

#ifdef TRISC_PACK
// (a NEO's pack thread) Holds the thread until the packer has written what the thread issued: behind the thread's
// own sync and the packer's idle every pack has run.
// LLK direct: no compute-API call waits for the packer without a dataflow buffer to push to.
ALWI void wait_packed() {
    ckernel::tensix_sync();
    ckernel::wait_pack_idle();
}
#endif

}  // namespace conv2d_l1
#endif

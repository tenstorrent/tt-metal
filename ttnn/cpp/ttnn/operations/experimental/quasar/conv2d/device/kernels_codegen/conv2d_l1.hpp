// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d codegen kernels: what a kernel does with its own core's L1 where no dataflow buffer describes it. The plans
// that keep a store or words of their own in L1 share these:
//   l1_address(accessor)     where a tensor's shard lies in this core's L1;
//   fresh_word, wait_word    (a NEO thread) the load of a word that another writer stores, and the wait for a value.

#pragma once

#include <cstdint>

#include "api/tensor/local_tensor_accessor.h"

namespace conv2d_l1 {

// The address in this core's L1 of the shard that a LocalTensorAccessor names.
template <typename Accessor>
inline uint32_t l1_address(const Accessor& accessor) {
    return static_cast<uint32_t>(local_mem::detail::AddressAccess::address(accessor.local_mem()));
}

}  // namespace conv2d_l1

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

}  // namespace conv2d_l1
#endif

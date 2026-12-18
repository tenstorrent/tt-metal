// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "striped.hpp"

namespace pf::stripe {
inline uint64_t remote(uint32_t source, uint32_t addr) {
    const auto xy = get_arg_val<uint32_t>(SENDER_ARG + 3 + source);
    return get_noc_addr(xy >> 16, xy & 65535, addr);
}
inline void enter(uint32_t total) {
    const auto info = get_read_ptr(INFO);
    for (uint32_t source = 0; source < active(0, total); ++source) {
        // Clear the previous invocation's watermark before registration.
        noc_semaphore_set(words(info + status(source)), 0);
        noc_semaphore_inc(remote(source, get_semaphore(REGISTER)), 1);
    }
    noc_async_atomic_barrier();
}
inline void fetch(uint32_t page, uint32_t dst) {
    const auto source = page % PORTS;
    const auto ready = words(get_read_ptr(INFO) + status(source));
    if ((page / PORTS) % RUN == 0) {
        noc_semaphore_wait_min(ready, value(page / SLOT));
    }
    noc_async_read(remote(source, address(ready[0], page)), dst, PAGE);
}
inline void leave(uint32_t page, uint32_t total) {
    // Called after the local read barrier for this page. All preceding
    // pages of this group on every source have also completed.
    if (release(page, total)) {
        const auto group = page / SLOT;
        for (uint32_t source = 0; source < active(group, total); ++source) {
            noc_semaphore_inc(remote(source, get_semaphore(credit(group))), 1);
        }
        noc_async_atomic_barrier();
    }
}
}  // namespace pf::stripe

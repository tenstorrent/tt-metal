// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace ink::distributed {
struct Consumer {
    unsigned index = get_arg_val<uint32_t>(0);
    unsigned cols = get_arg_val<uint32_t>(1);
    unsigned slots = get_arg_val<uint32_t>(2);
    unsigned rank = get_arg_val<uint32_t>(3);
    unsigned base = get_arg_val<uint32_t>(4);
    unsigned column = get_arg_val<uint32_t>(5);
    unsigned valid = get_arg_val<uint32_t>(6);
};

// Producer group j publishes a single local slot each iteration.
// Iteration n also releases the remote slots from n-2. A final
// rendezvous releases any remote tiles still in flight at the end.
template <typename Next, typename Ready>
inline void tasks(const Consumer& p, Next&& next, Ready&& ready) {
    auto remote = [&](unsigned n) {
        for (unsigned j = 1; j < 4; ++j) {
            next((p.rank ^ j) * p.slots + n);
        }
    };
    for (unsigned n = 0; n < p.slots; ++n) {
        ready(n);
        next(p.rank * p.slots + n);
        if (n >= 2) {
            remote(n - 2);
        }
    }
    ready(p.slots);
    for (unsigned n = p.slots > 2 ? p.slots - 2 : 0; n < p.slots; ++n) {
        remote(n);
    }
}
}  // namespace ink::distributed

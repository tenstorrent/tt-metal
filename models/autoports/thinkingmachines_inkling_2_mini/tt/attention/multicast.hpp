// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace ink::attn {
// Runtime 'rectangles' points to a count followed by packed x0,y0,x1,y1 bounds.
// Use the translated 72-worker rectangle cover, including any harvested-column gaps.
template <bool signal>
inline void broadcast(unsigned rectangles, unsigned src, unsigned dst) {
    const unsigned count = get_arg_val<uint32_t>(rectangles);
    for (unsigned i = 0; i < count; ++i) {
        const auto r = get_arg_val<uint32_t>(rectangles + 1 + i);
        unsigned left = r & 255, top = (r >> 8) & 255, right = (r >> 16) & 255, bottom = r >> 24;
        unsigned n = (right - left + 1) * (bottom - top + 1);
        bool sender = my_x[0] >= left && my_x[0] <= right && my_y[0] >= top && my_y[0] <= bottom;
        if (n == 1) {
            if (!signal || !sender) {
                noc_async_write(src, get_noc_addr(left, top, dst), signal ? 4 : 8192);
            }
            continue;
        }
        constexpr bool reverse = noc_index != 0;
        const auto address = get_noc_multicast_addr(
            reverse ? right : left, reverse ? bottom : top, reverse ? left : right, reverse ? top : bottom, dst);
        if constexpr (signal) {
            // src and dst are the same semaphore. Local release was already written.
            noc_semaphore_set_multicast(src, address, n - sender);
        } else if (sender) {
            noc_async_write_multicast_loopback_src(src, address, 8192, n);
        } else {
            noc_async_write_multicast(src, address, 8192, n);
        }
    }
    noc_async_write_barrier();
}
}  // namespace ink::attn

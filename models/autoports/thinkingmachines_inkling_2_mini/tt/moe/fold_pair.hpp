// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/stream.hpp"

namespace ink::moe {
// Two output columns share the same expanded activation. The source
// layout stays gate-then-up and the local FIFO interleaves them.
template <unsigned W, typename Tensor>
inline void stream_pair(const Tensor& pair, unsigned base, [[maybe_unused]] unsigned worker) {
#ifdef INK_MOE_FOLD_BURST
    // A gate/up stripe begins every 144 pages. Each consecutive
    // eight-page burst covers the complete interleave for both.
    constexpr unsigned step = 8;
    DataflowBuffer dst(W == 1 ? 56 : 57);
#else
    constexpr unsigned step = 4;
    DataflowBuffer dst(W);
#endif
    const Noc noc;
    for (unsigned k = 0; k < 72; k += step) {
        dst.reserve_back(step * 2);
        for (unsigned col = 0; col < 2; ++col) {
            for (unsigned j = 0; j < step; ++j) {
#ifdef INK_MOE_FOLD_ROLL
                const unsigned tile = (j + worker) % step;
#else
                const unsigned tile = j;
#endif
                noc.async_read(
                    pair,
                    dst,
                    2048,
                    {.page_id = base + 72 * col + k + tile},
                    {.offset_bytes = (tile * 2 + col) * 2048});
            }
        }
        noc.async_read_barrier();
        dst.push_back(step * 2);
    }
}
}  // namespace ink::moe

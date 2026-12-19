// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/stream.hpp"

namespace ink::moe {
// Two output columns share the same expanded activation. The source
// layout stays gate-then-up and the local FIFO interleaves them.
template <unsigned W, typename Tensor>
inline void stream_pair(const Tensor& pair, unsigned base) {
    DataflowBuffer dst(W);
    const Noc noc;
    for (unsigned k = 0; k < 72; k += 4) {
        dst.reserve_back(8);
        for (unsigned col = 0; col < 2; ++col) {
            for (unsigned j = 0; j < 4; ++j) {
                noc.async_read(
                    pair, dst, 2048, {.page_id = base + 72 * col + k + j}, {.offset_bytes = (j * 2 + col) * 2048});
            }
        }
        noc.async_read_barrier();
        dst.push_back(8);
    }
}
}  // namespace ink::moe

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/stream.hpp"

namespace ink::moe {
#ifdef INK_MOE_FOLD_BOTH
#if !defined(INK_MOE_EARLY) || !defined(INK_MOE_FOLD) || !defined(INK_MOE_TRIM) || defined(INK_MOE_FOLD_BURST)
#error "Paired local readers require four-tile folded bursts"
#endif
// Each producer owns alternate groups of four consecutive K tiles
// in both columns. Different workers stagger the first source, so
// every DRAM bank can supply both NoCs on the first burst.
#ifdef INK_MOE_FOLD_BLEND
inline bool paired_fetch(unsigned worker) { return worker >= 9 * INK_MOE_WRITER_ROWS; }
#else
inline bool paired_fetch(unsigned) { return true; }
#endif
#endif
// Two output columns share the same expanded activation. The source
// layout stays gate-then-up and the local FIFO interleaves them.
template <unsigned W, typename Tensor>
inline void stream_pair(const Tensor& pair, unsigned base, [[maybe_unused]] unsigned worker) {
#ifdef INK_MOE_FOLD_BOTH
    constexpr unsigned step = 4;
    // The 72 NCRISC pages make exactly one rotation of CB48. Its
    // following down projection still starts on the normal boundary.
    DataflowBuffer dst(W == 1 ? 48 : 51);
#elif defined(INK_MOE_FOLD_BURST)
    // A gate/up stripe begins every 144 pages. Each consecutive
    // eight-page burst covers the complete interleave for both.
    constexpr unsigned step = 8;
    DataflowBuffer dst(W == 1 ? 56 : 57);
#else
    constexpr unsigned step = 4;
    DataflowBuffer dst(W);
#endif
    const Noc noc;
#ifdef INK_MOE_FOLD_BOTH
    const bool shared = paired_fetch(worker);
    const unsigned first = shared ? step * ((worker ^ (W == 1)) & 1) : 0;
    const unsigned period = shared ? step * 2 : step;
#else
    constexpr unsigned first = 0, period = step;
#endif
    for (unsigned k = first; k < 72; k += period) {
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

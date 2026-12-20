// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <type_traits>

#if !defined(INK_MOE_SINGLE) || !defined(INK_MOE_ROUTE) || !defined(INK_MOE_TRIM) || !defined(INK_MOE_EARLY) ||        \
    !defined(INK_MOE_LOW_A) || defined(INK_MOE_PUSH) || defined(INK_MOE_RELAY) || defined(INK_MOE_ROWSEND) ||          \
    defined(INK_MOE_ROWCAST) || defined(INK_MOE_FORWARD) || defined(INK_MOE_ONE_SEND) || defined(INK_MOE_FOLD_LINE) || \
    (defined(INK_MOE_FOLD_ACT) && !defined(INK_MOE_FOLD_ONE))
#error "Single-token publication requires the direct XA path and one wave"
#endif

namespace ink::moe {
// One source owns one disjoint 2 KiB stripe on all 72 workers.
// Use the same two validated rectangles and NoC order as the epoch
// releases. Include the sender in exactly one of the multicasts.
inline void publish_one(const Noc& noc, uint32_t worker, uint32_t x0, uint32_t y0, uint32_t source, uint32_t gathered) {
    constexpr bool reverse = noc_index != 0;
    const uint32_t dst = gathered + worker * 2048;
#if defined(INK_MOE_FOLD_ONE) && defined(INK_MOE_ONE_SPLIT)
    constexpr uint32_t fragments = 2, bytes = 9 * 32;
#elif defined(INK_MOE_FOLD_ONE)
    constexpr uint32_t fragments = 1, bytes = 512 + 9 * 32;
#elif defined(INK_MOE_CACHE_LINE)
    constexpr uint32_t fragments = 1, bytes = 128;
#else
    constexpr uint32_t fragments = 4, bytes = 32;
#endif
    for (uint32_t f = 0; f < fragments; ++f) {
        const uint32_t off = f * 512;
        for (uint32_t block = 0; block < 2; ++block) {
            const uint32_t left = block ? x0 + 9 : x0;
            const uint32_t right = block ? x0 + 10 : x0 + 6;
            const uint32_t count = block ? 16 : 56;
            auto send = [&](auto mode) {
                noc.async_write_multicast<decltype(mode)::value, bytes>(
                    UnicastEndpoint{},
                    MulticastEndpoint{},
                    bytes,
                    count,
                    {.addr = source + off},
                    {.noc_x_start = reverse ? right : left,
                     .noc_y_start = reverse ? y0 + 7 : y0,
                     .noc_x_end = reverse ? left : right,
                     .noc_y_end = reverse ? y0 : y0 + 7,
                     .addr = dst + off});
            };
            if (block == uint32_t(worker % 9 >= 7)) {
                send(std::integral_constant<NocOptions, NocOptions::MCAST_INCL_SRC>{});
            } else {
                send(std::integral_constant<NocOptions, NocOptions::DEFAULT>{});
            }
        }
    }
    noc.async_write_barrier();
}
}  // namespace ink::moe

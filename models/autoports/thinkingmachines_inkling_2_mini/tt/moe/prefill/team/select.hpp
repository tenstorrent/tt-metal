// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../writer.hpp"

namespace ink::moe::prefill::resident {
// CB42 holds two independent 1 KiB score windows and 32 shared
// 64-byte records. CB58 and CB59 carry credits, never payloads.
template <bool Reader>
inline void select_half(uint32_t remaining) {
    DataflowBuffer start(58), done(59);
    if constexpr (Reader) {
        start.wait_front(1);
    } else {
        start.reserve_back(1);
        start.push_back(1);
    }
    const auto storage = reinterpret_cast<Words>(DataflowBuffer(42).get_write_ptr());
    const auto scratch = storage + (Reader ? 768 : 0);
    const auto logits = reinterpret_cast<Words>(DataflowBuffer(44).get_read_ptr());
    constexpr uint32_t first = Reader ? 16 : 0;
    for (uint32_t r = 0; r < 16 && first + r < remaining; ++r) {
        for (uint32_t col = 0; col < 4; ++col) {
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t src = (2 * col + first / 16) * 2048 + face * 256 + r * 16;
                const uint32_t dst = col * 32 + face * 16;
#pragma GCC unroll 16
                for (uint32_t j = 0; j < 16; ++j) {
                    scratch[dst + j] = logits[src + j];
                    scratch[128 + dst + j] = logits[src + 1024 + j];
                }
            }
        }
        route(scratch, storage + 256 + (first + r) * 16);
    }
    if constexpr (Reader) {
        start.pop_front(1);
        done.reserve_back(1);
        done.push_back(1);
    } else {
        done.wait_front(1);
        done.pop_front(1);
    }
}
}  // namespace ink::moe::prefill::resident

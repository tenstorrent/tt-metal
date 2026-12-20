// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// A request starts with its count. A second count after the addresses
// splits the 96-token prefix from the rest without reordering duplicates.
constexpr uint32_t REQUEST_WORDS = REQUEST_BYTES / sizeof(uint32_t);
constexpr uint32_t PREFIX_COUNT = TOKEN_COUNT + 1;
static_assert(PREFIX_COUNT < REQUEST_WORDS);
static_assert(6 * REQUEST_BYTES <= PLAN_OFFSET);

inline bool wait_min(uint32_t addr, uint32_t v) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < POLL_LIMIT; ++i) {
        invalidate_l1_cache();
        if (*p >= v) {
            return true;
        }
    }
    return false;
}

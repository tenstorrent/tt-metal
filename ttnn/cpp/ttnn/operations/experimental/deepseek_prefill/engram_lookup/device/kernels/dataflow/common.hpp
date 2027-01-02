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

// A late peer must stall the program (and downstream trace acknowledgements).
// Only the device watchdog can abort it. Never synthesize missing contributions.
inline void wait_min(uint32_t addr, uint32_t value) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), value);
}

// A malformed valid-count must never make the packer consume an unfilled plan.
inline uint32_t local_valid_tokens(uint32_t count) { return count <= TOKEN_COUNT ? count : 0; }

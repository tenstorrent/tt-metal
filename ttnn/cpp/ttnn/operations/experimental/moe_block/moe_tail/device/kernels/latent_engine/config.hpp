// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace engine_cb {
enum : uint8_t {
    CB_UP_WEIGHTS = 0,        // W' (resident: its K ranges pushed in order, never popped)
    CB_RING = 1,              // the row's shares of a step: all of my K half (ring_slots slots)
    CB_ROW_SQUARES = 2,       // the row's squares tiles of a step (fp32, ring_slots slots)
    CB_MY_SQUARES = 3,        // my share's squares (fp32)
    CB_ONES = 4,              // the all-ones tile of the squares' row sums
    CB_FINISHED = 5,          // my finished columns' partials (fp32)
    CB_EXCHANGE_SEND = 6,     // the partner's partials (fp32), padded to exchange_tiles
    CB_SUM_OF_SQUARES = 7,    // my half's sum of squares (fp32)
    CB_EXCHANGE_RECEIVE = 8,  // the partner's exchange (fp32, double buffered)
    CB_SHARED_EXPERT = 9,
    CB_OUTPUT = 10,
    CB_LANDING = 11,   // the landing slots of every step: own steps tilized here, the others landed by the gather
    CB_OWN_ROWS = 12,  // my own shares, row-major
    CB_PORT_STAGING = 13,
    CB_PORT_PACKET_COUNTS = 14,
    CB_PORT_POLL = 15,
    CB_STEP_WORDS = 16,  // the engine's step words, this call's (zeroed each call): after the landing CB, one address
    CB_OUTPUT_FENCE = 17,
    CB_ARGS = 18,  // the data-movement kernels' args blocks (one_program): the last CB, sized to them
};
}  // namespace engine_cb

// The lead releases the block gate after all workers clear their words or
// finish the previous window. The weight gate delays DRAM bursts until the
// first input reads complete. W_LOADED_SEM holds one bit per weight range
// when the multicast does not use a linked ready flag.
namespace engine_semaphore {
enum : uint32_t {
    PARTNER_EXCHANGE_SEM,
    W_LOADED_SEM,
    W_GATE_COUNT_SEM,
    W_GATE_GO_SEM,
    BLOCK_GATE_COUNT_SEM,
    BLOCK_GATE_GO_SEM,
    FINISH_BASE_SEM,
    FINISH_CREDIT_SEM,
};
enum : uint32_t { PORT_READER_GO_SEM, PORT_WRITER_GO_SEM };
}  // namespace engine_semaphore

namespace moe_tail_finish {
// Each K half sends six FP32 partials and a sum. The second group
// uses only five partials but keeps the same slot size.
inline constexpr uint32_t groups = 2;
inline constexpr uint32_t slot_tiles = 3;
inline constexpr uint32_t partials = 2 * slot_tiles;
inline constexpr uint32_t half_pages = partials + 1;
inline constexpr uint32_t address_sem = 2 * groups;  // follows the four arrival counters
constexpr uint32_t tiles(uint32_t group, uint32_t half) { return group && half ? slot_tiles - 1 : slot_tiles; }
inline constexpr uint32_t group_pages = 2 * half_pages;
inline constexpr uint32_t buffer_pages = 4 * partials;  // four six-tile groups for each BF16 buffer
}  // namespace moe_tail_finish

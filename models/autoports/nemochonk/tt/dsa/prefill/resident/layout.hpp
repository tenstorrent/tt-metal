// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../common.hpp"

namespace pf::resident {

constexpr uint32_t MODE = get_compile_time_arg_val(11);
constexpr uint32_t ROUNDS = get_compile_time_arg_val(12);
constexpr bool INVERT = MODE != 0, ROUTE = MODE >= 2, RAW = MODE == 3;
constexpr uint32_t LANES = WORKERS / SHARDS;
constexpr uint32_t INBOX = 38, AUDIT = 39, BOUNDS = 41;
constexpr uint32_t SLOTS = 3, READY_SLOT = 0, FREE_SLOT = SLOTS, REGISTER_SLOT = 2 * SLOTS;
// The score kernel writes rows 0..7 of both top faces. Its two mask
// words per row are in rows 8..15 of the first face.
constexpr uint32_t PACKET = (256 + 128) * 4, ROW = LANES * PACKET;
constexpr uint32_t SAMPLES_PER_PAGE = PACKET / (LANES * 4);
constexpr uint32_t SAMPLE_PAGES = ROUNDS / SAMPLES_PER_PAGE;
static_assert(MODE < 4 && LANES == 16 && QUERIES == 8);
static_assert(SAMPLES_PER_PAGE == 24 && ROUNDS >= SLOTS && ROUNDS % SAMPLES_PER_PAGE == 0);

// Inverted cores keep a key page and rotate the first destination
// across cohorts. Query owners in the control iterate key pages instead.
constexpr uint32_t target(uint32_t lane, uint32_t j) { return INVERT ? (lane + j) % LANES : j; }
constexpr uint32_t key(uint32_t source, uint32_t round) { return (source + round) % LANES; }
constexpr uint32_t signal(uint32_t round) { return (round / SLOTS + 1) * LANES; }
constexpr uint32_t box(uint32_t round) { return (round % SLOTS) * ROW; }

}  // namespace pf::resident

// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "key_masks.hpp"

// Each of four workers scores two key pages against four 8-query
// matrices. Ordinal g of the shared relay carries eight consecutive
// 32-key pages. The original worker still owns all selection state.
namespace pf::resident_four {
static_assert(QUERIES == 8 && SHARDS == 6 && READERS == 16 && RANKS == 4 && EPOCH == 512 && TOKENS == EPOCH);
static_assert(SECOND_CUTOFF == 8192 && THIRD_CUTOFF == 32768 && FINAL_CUTOFF == 81920 && key_filter::DELAY == 512);
static_assert(SAMPLE_THRESHOLD == 4 && RING_PAIRS == 3 && SPLIT_INDEX_ROWS);
constexpr uint32_t KEY = 53, PACKETS = 54, GATE = 12;
constexpr uint32_t LANES = 4, PAGES = 8, KEYS = PAGES * 32, SLOTS = 5;
constexpr uint32_t READ_LEAD = 2, WRITE_LEAD = 1;
static_assert(SLOTS >= WRITE_LEAD + READ_LEAD + 2 && READ_LEAD >= WRITE_LEAD);

// Physical layout in the 72 BF16 tiles of TEMP after the direct reads.
// IQ [0,16), alternating masks [16,20) and [52,56), keys [20,28)
// and [56,64). Four inbox slots occupy [28,52) and [64,72).
// The fifth uses the idle 16 KiB Q_RM. RING_INPUT covers the bank
// of resident operands, KEY advances 36 tiles per pair on its own CB.
constexpr uint32_t BANK = 36, MASK_BASE = 16, KEY_BASE = 20, BOX_BASE = 28;
constexpr uint32_t TILE = 2048, PAIR = 2 * TILE, GROUP = PAGES * TILE;
static_assert(LANES * 4 == MASK_BASE && MASK_BASE + LANES == KEY_BASE && KEY_BASE + 8 == BOX_BASE);
static_assert(BOX_BASE + 3 * PAGES == BANK + MASK_BASE && BOX_BASE + PAGES == BANK);
constexpr uint32_t masks(uint32_t phase) { return MASK_BASE + (phase & 1) * BANK; }
constexpr uint32_t peer(uint32_t id, uint32_t lane) { return id - (id / SHARDS % LANES) * SHARDS + lane * SHARDS; }
constexpr uint32_t lane(uint32_t id) { return id / SHARDS % LANES; }
constexpr uint32_t target(uint32_t id, uint32_t i) { return (lane(id) + i) % LANES; }
#ifdef NEMO_RESIDENT_EARLY
// The full pilot and the 8192 and 32768 updates cover the whole
// shared interval here. The largest query end cannot reach the
// six-shard reduction at 81920. Keep the ordinary relay for the
// transition window and short suffixes.
constexpr bool early(uint32_t start) { return start >= 262144 && start <= SHARDS * FINAL_CUTOFF - TOKENS; }
constexpr bool active(uint32_t start, uint32_t live) { return (early(start) || start >= 524288) && live == TOKENS; }
#else
constexpr bool active(uint32_t start, uint32_t live) { return start >= 524288 && live == TOKENS; }
#endif

struct Plan {
    uint32_t id, rank, start, lo, hi;
    constexpr uint32_t origin(uint32_t q) const {
        return boundary(start + group_start(0, peer(id, q)) + (rank + 1) * QUERIES, id % SHARDS);
    }
    constexpr uint32_t pages() const { return (hi - lo) / 32; }
#ifdef NEMO_RESIDENT_EARLY
    constexpr uint32_t phases() const { return early(start) ? 3 : 4; }
#else
    static constexpr uint32_t phases() { return 4; }
#endif
    constexpr uint32_t rounds() const { return (pages() + PAGES - 1) / PAGES; }
    static constexpr uint32_t cut(uint32_t phase) {
        return phase == 1 ? SECOND_CUTOFF : phase == 2 ? THIRD_CUTOFF : FINAL_CUTOFF;
    }
    constexpr uint32_t limit(uint32_t phase) const {
        // Every query must have consumed its own cutoff before the
        // next phase. Three pages of origin skew plus seven of round
        // alignment still leave room before the first mask refresh.
        return phase == phases() - 1 ? rounds() : (origin(3) + cut(phase + 1) - lo + KEYS - 1) / KEYS;
    }
    constexpr uint32_t metadata(uint32_t phase, uint32_t key, uint32_t q) const {
        const auto old = key < origin(q) + cut(phase) + key_filter::DELAY;
        return masks(phase - old) + q;
    }
    constexpr uint32_t first(uint32_t g) const { return lo + KEYS * g; }
    constexpr uint32_t page(uint32_t g) const {
        // Keep math and send counts equal on the final short round.
        // Padding uses the first real pair, never a past-end page.
        const auto p = PAGES * g + 2 * lane(id);
        return p < pages() ? p : PAGES * g;
    }
};

constexpr Plan plan(uint32_t id, uint32_t rank, uint32_t start) {
    const auto span = shared_stream(start, TOKENS, id % SHARDS);
    return {id, rank, start, span.lo, span.hi};
}
}  // namespace pf::resident_four

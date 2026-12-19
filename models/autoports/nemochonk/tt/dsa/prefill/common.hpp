// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#ifdef NEMO_COLD_SEGMENTS
#include "cold.hpp"
#endif

namespace pf {
constexpr uint32_t QUERIES = get_compile_time_arg_val(8);
#ifdef SPLIT_INDEX
constexpr bool SPLIT_INDEX_ROWS = true;
#else
constexpr bool SPLIT_INDEX_ROWS = false;
#endif
constexpr bool split_direct(uint32_t count, uint32_t rows) {
#ifdef SPLIT_DIRECT
#ifdef NEMO_WIDE_DIRECT
    return rows == 4 && count <= 49152;
#else
    return rows == 4 && count <= 32768;
#endif
#else
    return false;
#endif
}
constexpr bool split_scores([[maybe_unused]] uint32_t count, uint32_t rows) {
#ifdef SPLIT_SUFFIX
    // Short requests use the existing even/odd direct selector.
    // On longer requests both consumers compact independent rows.
    return rows == QUERIES && (QUERIES == 4 || count > 32768);
#else
    return SPLIT_INDEX_ROWS || split_direct(count, rows);
#endif
}
constexpr uint32_t MERGE_READY = 37, MERGE_DONE = 38;
constexpr uint32_t SECOND_LOGITS = 34, K_BLOCK = 35, SECOND_DATA = 36;
constexpr uint32_t PITCH = QUERIES == 8 ? 8 : 4;
constexpr uint32_t mix_offset(uint32_t row) { return (row / 16) * 256 + (row % 16) * 8; }
constexpr bool KEY_NORM = get_compile_time_arg_val(7) != 0;
constexpr uint32_t TOKENS = get_compile_time_arg_val(0), WORKERS = get_compile_time_arg_val(1);
constexpr uint32_t RANKS = get_compile_time_arg_val(9);
constexpr uint32_t SHARDS = get_compile_time_arg_val(10);
constexpr uint32_t SPLIT = SHARDS > QUERIES ? 2 : 1;
constexpr uint32_t LOCAL_ROWS = (QUERIES + SHARDS - 1) / SHARDS;
constexpr uint32_t ID_ROWS = LOCAL_ROWS * RANKS;
constexpr uint32_t GROUP = ID_ROWS / SPLIT;
#ifdef OWN_QUERIES
constexpr bool ALL_HEADS = true;
#else
constexpr bool ALL_HEADS = false;
#endif
// Only the first owners in each cluster receive queries and return
// heads. With eight queries and six shards the last two shards only
// score index keys, giving a 96-worker index and 64-worker attention.
constexpr uint32_t OWNER_SHARDS = QUERIES / LOCAL_ROWS;
constexpr uint32_t OWNERS = WORKERS / SHARDS * OWNER_SHARDS;
constexpr bool owns_heads(uint32_t id) { return id % SHARDS < OWNER_SHARDS; }
constexpr uint32_t owner_worker(uint32_t i) { return i / OWNER_SHARDS * SHARDS + i % OWNER_SHARDS; }
constexpr uint32_t HEADS = ALL_HEADS ? 16 : 4;
// Eight-query compaction uses the idle per-row histograms for the
// local winners and needs just LOCAL_ROWS slots after the merge.
constexpr uint32_t ID_SLOTS = QUERIES == 8 ? LOCAL_ROWS : QUERIES;
constexpr uint32_t ID_PAGES = 4 * (ALL_HEADS ? ID_SLOTS + LOCAL_ROWS : ID_ROWS);
constexpr uint32_t heads(uint32_t base, uint32_t row, uint32_t rank) { return base + (4 * row + rank) * 2048; }
constexpr uint32_t inbox(uint32_t base, uint32_t row, uint32_t rank) {
    return heads(base + ID_SLOTS * 8192, row, rank);
}
static_assert(WORKERS % SHARDS == 0 && QUERIES % LOCAL_ROWS == 0);
static_assert(SHARDS == 1 || RANKS == 4);
static_assert(SHARDS != 6 || (QUERIES == 8 && ALL_HEADS));
constexpr uint32_t EPOCH = WORKERS / SHARDS * QUERIES * RANKS;
constexpr uint32_t CHUNK = get_compile_time_arg_val(2), TOP = 2048;
#ifdef SPLIT_SUFFIX
// The first half of the compact score rows lives in SORT. Place all
// workspace for two independent compact selectors before the remaining
// half at the high end of CUTOFF. Q2 has exactly 144 KiB free here.
namespace suffix {
constexpr uint32_t half = QUERIES / 2, bytes = (CHUNK + TOP) * 4;
constexpr uint32_t first = 262144 - half * bytes;
constexpr uint32_t scratch = TOP * 4 + bytes / 2;
constexpr uint32_t histogram = first - scratch - 8192;
constexpr uint32_t lower = QUERIES == 2 ? 8192 : 32768;
static_assert((QUERIES == 4 && CHUNK == 14336) || (QUERIES == 2 && CHUNK == 26624));
static_assert((SHARDS == 4 || SHARDS == 2) && ID_SLOTS == QUERIES && TOKENS == EPOCH);
static_assert(half * bytes <= 131072 && lower + scratch <= histogram && histogram < first);
}  // namespace suffix
#endif
#ifdef SAMPLE_THRESHOLD
constexpr uint32_t sample_keys(uint32_t total, uint32_t nr) {
    static_assert(QUERIES == 8 && SHARDS == 6 && TOP == 2048 && SPLIT_INDEX_ROWS);
    static_assert(SAMPLE_THRESHOLD >= 1 && SAMPLE_THRESHOLD <= 4);
    // Five samples reside in the final shard. At 192K it has
    // room for at most three 2048-key blocks per sample.
    if (nr != QUERIES || total < 196608) {
        return 0;
    }
#ifdef PILOT_HISTOGRAM
    static_assert(PILOT_HISTOGRAM >= 4 && PILOT_HISTOGRAM <= 12 && SAMPLE_THRESHOLD == 4);
    // Leave one aligned page at each edge around the five disjoint
    // recent blocks. A single block from the previous shard also fits.
    const auto blocks = (total / SHARDS - 64) / (5 * TOP);
    return TOP * (blocks < PILOT_HISTOGRAM ? blocks : PILOT_HISTOGRAM);
#else
    return TOP * ((SAMPLE_THRESHOLD == 4 && total < 262144) ? 3 : SAMPLE_THRESHOLD);
#endif
}
#endif
#ifdef EXPAND_COMPACT
// Eight BF16 tiles cover TEMP's address scratch and page table.
constexpr uint32_t EXPANDED = 52, EXPANDED_PEER = 55;
constexpr uint32_t EXPAND_TILES = 8, EXPAND_OFFSET = EXPAND_TILES * 2048;
constexpr uint32_t expand_steps(uint32_t start, uint32_t live) {
    static_assert(TOKENS == 512 && WORKERS == 96 && QUERIES == 8 && SHARDS == 6);
    static_assert(get_compile_time_arg_val(4) >= 131072 && get_compile_time_arg_val(5) % 32 == 0);
    constexpr uint32_t keys = WORKERS * EXPAND_TILES * 2;
    return live && start + live <= 7 * keys ? (start + live + keys - 1) / keys : 0;
}
#endif
#ifdef NEMO_DENSE_PAGES
namespace dense_page {
constexpr uint32_t raw = 53, key_peer = 55, values = 52, value_peer = 56;
static_assert(WORKERS == 96 && TOKENS == EPOCH && TOKENS == 384 && TOP == 2048);
// Scatter consecutive pages across rows and columns. 35 and 96
// are coprime and 11 is the inverse of 35 modulo 96.
constexpr uint32_t owner(uint32_t page) { return page * 35 % WORKERS; }
constexpr uint32_t page(uint32_t id) { return id * 11 % WORKERS; }
}  // namespace dense_page
#endif

constexpr uint32_t INFO = 0, TEMP = 1, IQ_RM = 2, IQ = 3, WEIGHTS = 4, IK_RM = 5, IK = 6, LOGITS = 7;
constexpr uint32_t SORT = 8, IDS = 9, Q_RM = 10, Q = 11, DATA = 12, TILES = 13, ONES = 14, MASK = 15;
constexpr uint32_t SCORES = 16, MAXIMUM = 17, PROBS = 18, INV = 19, SUMS = 20, OUT = 21, FLAT = 22, K_T = 23,
                   CUTOFF = 33;

#ifdef LOCAL_INDEX
// One epoch at most. Share pages from the previous window only,
// and use all 96 readers for both the publish and release barriers.
static_assert(WORKERS == 96 && TOKENS == EPOCH && TOKENS == 384 && QUERIES == SHARDS && QUERIES == 4);
constexpr uint32_t SLICES = LOCAL_INDEX, SLICE_BYTES = 8192 / SLICES, LANES = WORKERS / SLICES;
static_assert(SLICES && 8 % SLICES == 0 && WORKERS % SLICES == 0);
constexpr uint32_t INDEX_BASE = 4 * 8192;
static_assert(INDEX_BASE + ((1024 + LANES - 1) / LANES) * SLICE_BYTES <= 262144);
constexpr uint32_t shared_pages(uint32_t start, uint32_t live) {
    return start >= TOP && start <= 32768 - TOKENS && live == TOKENS ? start / 32 : 0;
}
constexpr uint32_t index_owner(uint32_t page, uint32_t slice) {
    // Rotate ownership to avoid aligning the starts of all four shards.
    return (page + 7 * (page / LANES)) % LANES * SLICES + slice;
}
constexpr uint32_t index_page(uint32_t worker, uint32_t stripe) {
    return stripe * LANES + (worker / SLICES + LANES - (7 * stripe) % LANES) % LANES;
}
constexpr uint32_t index_slot(uint32_t page) { return INDEX_BASE + (page / LANES) * SLICE_BYTES; }
#endif

constexpr uint32_t length(uint32_t n) { return n < TOP ? n : TOP; }
constexpr uint32_t rows(uint32_t t, uint32_t size, uint32_t valid) {
    return t >= valid ? 0 : (valid - t < size ? valid - t : size);
}
// Each cluster scans the same group of four queries in disjoint
// 32-token-aligned intervals. After merging, each worker owns LOCAL_ROWS
// rows per rank and consumes their IDs directly from the ring sender.
constexpr uint32_t group_start(uint32_t epoch, uint32_t id) { return epoch + id / SHARDS * QUERIES * RANKS; }
constexpr uint32_t query_row(uint32_t first, uint32_t id, uint32_t r, uint32_t owner) {
    if constexpr (ALL_HEADS) {
        return first + owner * QUERIES + (id % SHARDS) * LOCAL_ROWS + r;
    }
    // Each worker in the second half receives rows of ranks 2 and 3
    // from the corresponding worker in the first half.
    const auto shard = id % SHARDS;
    const auto rank = r / LOCAL_ROWS + (shard / QUERIES) * GROUP;
    return first + rank * QUERIES + (shard % QUERIES) * LOCAL_ROWS + r % LOCAL_ROWS;
}
constexpr uint32_t live_rows(uint32_t first, uint32_t id, uint32_t live, uint32_t owner) {
    if constexpr (ALL_HEADS) {
        return owns_heads(id) ? rows(query_row(first, id, 0, owner), LOCAL_ROWS, live) : 0;
    }
    if constexpr (SHARDS == 1) {
        return rows(first, GROUP, live);
    }
    uint32_t n = 0;
    while (n < GROUP && query_row(first, id, n, owner) < live) {
        ++n;
    }
    return n;
}
#ifdef THIRD_DIRECT
static_assert(QUERIES == 8 && SHARDS == 6 && WORKERS == 96 && TOKENS == EPOCH);
constexpr uint32_t direct_mid(uint32_t count) { return (count + 95) / 96 * 32; }
constexpr uint32_t direct_group(uint32_t id) {
    const auto lane = id % SHARDS;
    return lane < 4 ? lane / 2 : lane - 4;
}
constexpr uint32_t direct_rank(uint32_t id) { return id % SHARDS < 4 ? id % 2 : 2; }
#else
constexpr uint32_t direct_mid(uint32_t count) { return (count + 63) / 64 * 32; }
#endif
constexpr uint32_t boundary(uint32_t count, uint32_t index) {
#ifdef DIRECT_MERGE
    if (QUERIES == 4 && SHARDS == 2 && count <= 32768 && index == 1) {
        return direct_mid(count);
    }
#endif
#ifdef RELAY_SKEW
    // From 512K move one page per 24 new pages from shard five to
    // shards 0..3. Round once so the fastest boundary grows at most
    // 14 pages per 512 rows. Cap at 384 pages to preserve the full
    // local pilot for contexts >= 811008.
    static_assert(SHARDS == 6 && TOKENS == 512 && SAMPLE_THRESHOLD == 4 && PILOT_TAIL == 81920);
    if (count > 524288 && index < SHARDS) {
        const auto pages = (count + 31) / 32;
        const auto extra = pages - 16384;
        const auto slope = index < 4 ? index : 4u;
        return (16 * pages * index + (extra < 9216 ? extra : 9216) * slope) / 96 * 32;
    }
#endif
#ifdef BALANCE_TAIL
    // At a long prefix, scoring the most recent keys produces more
    // candidates. Move the two slowest streams' earlier pages to peers
    // without changing key order. The largest boundary slope is 126/144,
    // so a 16-page query window still defers at most 14 score pages.
    static_assert(SHARDS == 6 && TOKENS == 512 && SAMPLE_THRESHOLD == 4 && PILOT_TAIL == 81920);
    if (count > 524288 && index < SHARDS) {
        const auto pages = (count + 31) / 32;
        const auto skew = index <= 3 ? 3 * index : index + 1;
        return (pages * 24 * index + (pages - 16384) * skew) / 144 * 32;
    }
#endif
    return index == SHARDS ? count : ((count + 31) / 32) * index / SHARDS * 32;
}
#ifdef SAMPLE_THRESHOLD
constexpr uint32_t pilot_origin(uint32_t total, uint32_t shard, uint32_t n) {
    return !shard ? boundary(total, SHARDS - 1) - n : ((total - QUERIES) & ~31u) - (SHARDS - shard) * n;
}
#endif
#ifdef MULTICAST_INDEX
constexpr uint32_t SOURCE_RM = 39, SOURCE_TILES = 40;
#ifdef RING_PAIRS
constexpr uint32_t RING_INPUT = 43;
#if defined(NEMO_PILOT_BURST) || defined(NEMO_PILOT_TILES)
constexpr uint32_t PILOT_RING = 57;
#endif
#ifdef NEMO_PILOT_TILES
constexpr uint32_t PILOT_TABLE = 59, PILOT_SHARED = 8192 - TOKENS;
constexpr bool tiled_pilot(uint32_t start, uint32_t live) { return start >= 262144 && live == TOKENS; }
static_assert(TOKENS == 512 && PILOT_SHARED == 15 * 16 * 32 && TOKENS == EPOCH);
#endif
#ifdef DUAL_RING
constexpr uint32_t EVEN_RM = 49, ODD_RM = 50, EVEN_TILES = 51, ODD_TILES = 52;
#endif
#endif
// Credits live on the dedicated loaders. Slot 7 on the disjoint
// reader cores remains available for the global cutoff exchange.
#ifdef FOUR_SLOTS
constexpr uint32_t PAIRS = 4;
#else
constexpr uint32_t PAIRS = 3;
#endif
constexpr uint32_t ARRIVED = 11, REGISTER = 12, CREDIT = ARRIVED - PAIRS;
// Each loader reserves 0–4 for its second stream and 5 for metadata.
// The reader cores keep using their own 0–7 for the original stages.
constexpr uint32_t METADATA_READY = 5;
constexpr uint32_t PAIR_BYTES = 16384;
#ifdef CONSUME_MULTICAST
static_assert(PAIRS == 4 && SHARDS == 6 && SPLIT_INDEX_ROWS);
constexpr bool release_pair(uint32_t k, uint32_t lo, uint32_t hi) {
    return k >= lo && k + 64 * PAIRS < hi && ((k - lo) & 32u);
}
#endif
constexpr uint32_t pair_offset(uint32_t slot) { return (4 - PAIRS + slot) * PAIR_BYTES; }
static_assert(pair_offset(PAIRS) == 65536);
#ifdef MULTICAST_QUARTERS
constexpr uint32_t READERS = 4;
constexpr bool other_stream(uint32_t id) { return id >= WORKERS / 2; }
#else
#ifdef MULTICAST_HALVES
constexpr uint32_t READERS = 8;
#else
constexpr uint32_t READERS = 16;
#endif
constexpr bool other_stream(uint32_t) { return false; }
#endif
#ifdef DETACH_AT
// Count completed copies for active readers in the low 15 bits. Each
// departure retires that reader's previous credits for the slot and
// increments the upper field. Every atomic change remains positive.
// Even a 1M-token scan has at most 912 copies per slot per reader.
constexpr uint32_t DEPARTED = 32768;
constexpr uint32_t BUSY_FLAGS = 1280;
static_assert(SHARDS == 6 && QUERIES == 8 && 912 * READERS < DEPARTED);
constexpr uint32_t depart_after(uint32_t pair, uint32_t slot) { return DEPARTED - (pair + PAIRS - slot) / PAIRS; }
constexpr uint32_t credit_goal(uint32_t state, uint32_t cycle) {
    const auto retired = state / DEPARTED;
    return retired * DEPARTED + (READERS - retired) * cycle;
}
#endif
constexpr uint32_t credit_base(bool other) { return other ? 0 : CREDIT; }
constexpr uint32_t registered(bool other) { return other ? 4 : REGISTER; }
static_assert(TOKENS == EPOCH && WORKERS == 96);
static_assert((SHARDS == 6 && QUERIES == 8) || (SHARDS == 4 && QUERIES == 4 && READERS == 8));
// All query groups on a shard cover this aligned interior. Leave
// ragged edges, current cache writes and partial windows to direct reads.
constexpr uint32_t shared_begin(uint32_t start, uint32_t shard) {
    // When deferring the shared stream, the reader must already have
    // issued the two direct lookahead pages at the last local cutoff.
#ifdef WINDOW_STREAM
    // Before publication on a full window every reader can execute its
    // 2048-key checkpoint, including the two direct lookahead pages.
    static_assert(RING_PAIRS == 2 || RING_PAIRS == 3);
    constexpr uint32_t skip = TOP + 64;
#elif defined(EARLY_STREAM)
    // For a full window with a pilot the first two checkpoints are
    // satisfied after 8192 direct positions and two lookahead pages.
    static_assert(MULTICAST_AFTER == 32768);
    const uint32_t skip = (start >= 262144 ? 8192 : MULTICAST_AFTER) + 64;
#else
    constexpr uint32_t skip = MULTICAST_AFTER ? MULTICAST_AFTER + 64 : 0;
#endif
    return boundary(start + TOKENS, shard) + skip;
}
constexpr uint32_t shared_end(uint32_t start, uint32_t live, uint32_t shard) {
    const auto lo = shared_begin(start, shard);
    const auto hi = boundary(start, shard + 1);
    const bool enabled = QUERIES == 4 ? start >= TOP && start + TOKENS <= 32768 : start >= 32768;
    return live != TOKENS || !enabled || hi <= lo ? lo : lo + (hi - lo) / 64 * 64;
}

// The loader counts keys in transmission order. Its optional pilot
// and first scan intervals may refer to the same positions as the
// regular interval. Keep the offsets distinct through the last ACK.
struct SharedStream {
    uint32_t lo, hi;
#if defined(RELAY_PILOT) || defined(NEMO_PILOT_BURST)
    uint32_t sample, width;
#elif defined(SHARE_STARTUP)
    uint32_t sample, initial, width;
#else
    static constexpr uint32_t width = 0;
#endif
#if defined(RELAY_PILOT) || defined(NEMO_PILOT_BURST)
    constexpr uint32_t size() const { return width + hi - lo; }
#else
    constexpr uint32_t size() const { return 2 * width + hi - lo; }
#endif
    constexpr uint32_t logical(uint32_t offset) const {
#if defined(RELAY_PILOT) || defined(NEMO_PILOT_BURST)
        return offset < width ? sample + offset : lo + offset - width;
#elif defined(SHARE_STARTUP)
        if (offset < width) {
            return sample + offset;
        }
        return offset < 2 * width ? initial + offset - width : lo + offset - 2 * width;
#else
        return lo + offset;
#endif
    }
#ifdef SHARE_STARTUP
    // The caller handles pilot reads separately. An offset equal to
    // size() requests a private copy, including the ragged edges.
    constexpr uint32_t scan_offset(uint32_t k) const {
        if (k - initial < width) {
            return width + k - initial;
        }
        return lo <= k && k < hi ? 2 * width + k - lo : size();
    }
#endif
};
constexpr SharedStream shared_stream(uint32_t start, uint32_t live, uint32_t shard) {
    const auto lo = shared_begin(start, shard);
    const auto hi = shared_end(start, live, shard);
#if defined(RELAY_PILOT) || defined(NEMO_PILOT_BURST)
    // Sixteen query groups on each of four ranks span 512 keys.
    // The common 7680-key pilot is aligned to a whole number of
    // sixteen-page relay blocks as well as six-page DMA groups.
    static_assert(SAMPLE_THRESHOLD == 4 && TOKENS == 512 && SHARDS == 6 && QUERIES == 8);
    if (start >= 262144 && live == TOKENS && hi > lo) {
        return {lo, hi, pilot_origin(start + TOKENS, shard, 8192), 8192 - TOKENS};
    }
    return {lo, hi, 0, 0};
#elif defined(SHARE_STARTUP)
    static_assert(QUERIES == 8 && SHARDS == 6 && READERS == 16 && TOKENS == 512);
    static_assert(SAMPLE_THRESHOLD == 4 && PAIRS == 3 && MULTICAST_AFTER == 32768);
    // The 64 possible origins move by at most 512 keys. Share 118
    // complete pairs and leave at least two private pages at either
    // edge for lookahead, pilot completion and the 8192-key cutoff.
    if (start >= 262144 && live == TOKENS && hi > lo) {
        constexpr uint32_t length = 8192 - TOKENS - 128;
        return {lo, hi, pilot_origin(start + TOKENS, shard, 8192) + 64, boundary(start + TOKENS, shard) + 64, length};
    }
    return {lo, hi, 0, 0, 0};
#else
    return {lo, hi};
#endif
}
#endif
// A six-worker group owns four pairs of output rows, in the same
// order as two consecutive four-query, two-worker groups.
struct Scan {
    uint32_t mine, count, lo, hi;
    bool early;
};
constexpr Scan scan(uint32_t id, uint32_t first, uint32_t start, uint32_t live) {
    const auto n = rows(first, QUERIES, live);
    const auto end = start + first + n;
#ifdef EARLY_DIRECT
    static_assert(ALL_HEADS && QUERIES == 8 && LOCAL_ROWS == 2 && SHARDS % 2 == 0);
    if (end <= 32768) {
#ifdef THIRD_DIRECT
        const auto sub = first + 4 * direct_group(id);
        const auto count = rows(sub, 4, first + n);
        const auto last = start + sub + count;
        const auto span = direct_mid(last);
        const auto lo = direct_rank(id) * span;
        const auto hi = lo + span;
        return {sub, count, lo < last ? lo : last, hi < last ? hi : last, true};
#else
        const auto sub = first + (id % SHARDS / 2) * 4;
        const auto count = owns_heads(id) ? rows(sub, 4, first + n) : 0u;
        const auto last = start + sub + count;
        const auto mid = direct_mid(last);
        return {sub, count, id % 2 ? mid : 0u, id % 2 ? last : mid, true};
#endif
    }
#endif
    return {first, n, boundary(end, id % SHARDS), boundary(end, id % SHARDS + 1), false};
}
// At 1M each worker sees up to 174784 keys after sharding. Four
// approximately threefold intervals after 2048 keys cover that range.
// With five checkpoints both 65536 and 131072 can be multicast.
#ifdef SPACED_CUTOFF
constexpr uint32_t SECOND_CUTOFF = 6144, THIRD_CUTOFF = 18432, FINAL_CUTOFF = 61440;
#elif defined(PILOT_TAIL)
// A fourth checkpoint before the five recent-sample ranges can
// include those disjoint counts while screening the remaining suffix.
constexpr uint32_t SECOND_CUTOFF = 8192, THIRD_CUTOFF = 32768, FINAL_CUTOFF = PILOT_TAIL;
static_assert(FINAL_CUTOFF > THIRD_CUTOFF && FINAL_CUTOFF <= 131072 && FINAL_CUTOFF % 2048 == 0);
#else
constexpr uint32_t SECOND_CUTOFF = 8192, THIRD_CUTOFF = 32768, FINAL_CUTOFF = 131072;
#endif
#ifdef DEFER_TAIL
// Every update must finish before the next checkpoint, final
// selection or the SFPU's switch to the new threshold tile.
static_assert(DEFER_TAIL % 64 == 0 && DEFER_TAIL >= 8192 && DEFER_TAIL <= 20480);
static_assert(SECOND_CUTOFF + DEFER_TAIL < THIRD_CUTOFF && THIRD_CUTOFF + DEFER_TAIL < FINAL_CUTOFF);
constexpr bool defer_bound(uint32_t total, uint32_t k) {
    return total >= 262144 && k >= SECOND_CUTOFF && total > SHARDS * (k + DEFER_TAIL + 1024) &&
           total - boundary(total, SHARDS - 1) > k + DEFER_TAIL + 1024;
}
#endif
#ifdef ALIGN_CUTOFF
// Count from each worker's first key to a fixed shared page on the
// shard. The extra distance is at most ceil(16 * 5 / 6) = 14 pages.
struct CutoffSchedule {
    uint32_t lag;
    bool full;
    static constexpr uint32_t checkpoint([[maybe_unused]] uint32_t processed) {
#ifdef EARLY_STREAM
        static_assert(SECOND_CUTOFF == 8192 && THIRD_CUTOFF == 32768);
        if (processed < FINAL_CUTOFF) {
            return THIRD_CUTOFF;
        }
#elif defined(FIFTH_CUTOFF)
        if (processed < FINAL_CUTOFF) {
            return FINAL_CUTOFF / 2;
        }
#endif
        return FINAL_CUTOFF;
    }
    constexpr uint32_t delay(uint32_t processed) const {
        return full || checkpoint(processed) != FINAL_CUTOFF ? lag : 0;
    }
};
constexpr CutoffSchedule cutoff_lag(uint32_t id, uint32_t rank, uint32_t total, uint32_t nr) {
#ifdef WINDOW_STREAM
    // The ring can absorb the skew between different query groups.
    // Keep every checkpoint at the original logical key and avoid
    // saving or replaying the following pages. See ring.hpp.
    return {0, false};
#endif
    const auto start = total - group_start(0, id) - rank * QUERIES - nr;
    const auto shard = id % SHARDS;
    constexpr auto first = CutoffSchedule::checkpoint(0);
#ifdef EARLY_STREAM
    if (start < 262144) {
        return {0, false};
    }
#endif
    if (nr != QUERIES || start <= SHARDS * (first + TOKENS + 32)) {
        return {0, false};
    }
    return {boundary(start + TOKENS, shard) - boundary(total, shard), start > SHARDS * (FINAL_CUTOFF + TOKENS + 32)};
}
#endif
constexpr uint32_t RANK_ARG = 10 + WORKERS;
constexpr uint32_t SENDER_ARG = 11 + WORKERS;
constexpr uint32_t READY = 2, DELIVERED = 3;
// Four heads of eight consecutive queries fill one 32-row tile.
// For aligned starts all queries end in the same final key tile.
constexpr uint32_t attention_count(uint32_t end) {
#ifdef NEMO_COLD_SEGMENTS
    static_assert(TOKENS == 512 && EPOCH == TOKENS && WORKERS == 64);
    return cold::causal(end);
#else
    return end;
#endif
}

constexpr bool grouped_dense(uint32_t start, uint32_t live) {
#ifdef DENSE_GROUPS
    static_assert(ALL_HEADS && WORKERS * 8 >= TOKENS);
    return !live || (start % 8 == 0 && start + live <= TOP);
#else
    return false;
#endif
}
constexpr bool exchange_needed(uint32_t start, uint32_t live) { return RANKS > 1 && live && start + live > TOP; }
constexpr uint32_t index_tiles(uint32_t n) { return (n + 31) / 32; }
constexpr uint32_t groups(uint32_t n) { return (length(n) + 255) / 256; }
}  // namespace pf

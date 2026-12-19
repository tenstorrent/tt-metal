// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape.hpp"
#ifdef INK_PACK_PROMPTS
#include "../wide/segments.hpp"
#endif

namespace ink::attn::wide {
constexpr unsigned cores = 96;
#ifdef INKLING_LOW_WO
constexpr unsigned output_tiles = 8;
#else
constexpr unsigned output_tiles = 4;
#endif
constexpr unsigned kv_height = 8;

// CB IDs are shared by the DMA kernels, TRISCs and wide.py.
enum Buffers : unsigned {
    metadata = 0,
    kv_input,
    kv_output,
    q_input,
    query,
    rel_query,
    profiles,
    bias,
    masks,
    staging,
    keys,
    values,
    ones,
    scores,
    max_a,
    max_b,
    sum_a,
    sum_b,
    acc_a,
    acc_b,
    factor,
    gated
};
struct Parameters {
    unsigned worker, start, length;
    bool full;
#ifdef INK_PACK_PROMPTS
    unsigned starts = 0;
#endif
#ifdef INK_CACHE_TRIPLES
    // Use six groups for each short 32-row tile and three for
    // widths near multiples of 256. Both keep the 96 workers full
    // at the common 128, 256, 512 and 2048 prompt lengths. All
    // divisions still land on each 128-row prompt boundary.
    bool triples() const { return length <= 128 || (length - 1) % 256 >= 192; }
    unsigned cache_offset(unsigned i) const { return triples() ? i * (length <= 128 ? 16 : 32) / 3 : i * kv_height; }
    unsigned kv_count() const {
        const unsigned n = length <= 128 ? 16 : 32;
        return triples() ? 4 * ((length * 3 + n - 1) / n) : 4 * ((length + kv_height - 1) / kv_height);
    }
#else
    unsigned cache_offset(unsigned i) const { return i * kv_height; }
    unsigned kv_count() const { return 4 * ((length + kv_height - 1) / kv_height); }
#endif
    unsigned cache_rows([[maybe_unused]] unsigned i, unsigned offset) const {
#ifdef INK_CACHE_TRIPLES
        auto next = cache_offset(i + 1);
        return (next < length ? next : length) - offset;
#else
        return length - offset < kv_height ? length - offset : kv_height;
#endif
    }
    unsigned q_count() const { return 6 * ((length + 31) / 32); }
};
#ifdef INK_KV_WINDOW
#if !defined(INK_BYTE_KV) || !defined(INKLING_DYNAMIC) || !defined(INK_CROSS_PAGES) || defined(INK_CAPTURE_CONTEXT) || \
    (defined(INKLING_GROUPED) && !defined(INK_SHARE_TILED))
#error "Expanded windows require dynamic tiled compact attention and compatible reader groups"
#endif
// A 32 MiB temporary holds 256 logical pages of expanded low words.
// All 96 workers traverse the same windows newest first. The first
// window includes every query's newest page, even in a partial batch.
struct Window {
    static constexpr unsigned pages = 256;
    static constexpr unsigned tiles = 8;
    unsigned first, count;
    static unsigned newest(const Parameters& p) { return (p.start + p.length - 1) / 128; }
#ifdef INK_SINGLE_WINDOW
    // Local attention with at most 16384 prompt rows spans at most
    // 137 distinct pages, including a partial page on each side.
    static bool reusable(const Parameters& p) { return !p.full || newest(p) < pages; }
#endif
    static unsigned rounds(const Parameters& p, [[maybe_unused]] unsigned task) {
#ifdef INK_SINGLE_WINDOW
        if (reusable(p)) {
            return task < cores ? 1 : 0;
        }
#endif
        return 1 + newest(p) / pages;
    }
    template <typename Query>
    static bool begin(const Parameters& p, [[maybe_unused]] const Query& t, unsigned page, unsigned step) {
#ifdef INK_SINGLE_WINDOW
        if (reusable(p)) {
            return t.first_wave && step == 0;
        }
#endif
        return step == 0 || (newest(p) - page) % pages == 0;
    }
    Window(const Parameters& p, unsigned page) {
#ifdef INK_SINGLE_WINDOW
        if (reusable(p)) {
            first = p.full || p.start < 1024 ? 0 : (p.start - 1023) / 128;
            count = (newest(p) + 1 - first) * 8;
            return;
        }
#endif
        unsigned end = newest(p) + 1 - (newest(p) - page) / pages * pages;
        first = end > pages ? end - pages : 0;
        count = (end - first) * 8;
    }
#ifdef INK_SHARE_TILED
    // Grouped senders use the same L1 address on all three peers.
    // A short final round of expansions would leave the K queues
    // half a buffer apart. Advance any trailing worker once.
    bool pad(unsigned worker) const { return count % cores && worker >= count % cores; }
#endif
    static unsigned destination(unsigned page, unsigned head) { return page % pages * 64 + head * 16; }
    unsigned page(unsigned task) const { return first + task / 8; }
    static unsigned head(unsigned task) { return task / 2 % 4; }
    static unsigned column(unsigned task) { return task % 2 * tiles; }
};
#endif
struct CacheTask {
    unsigned head, offset, first, last;
    CacheTask(const Parameters& p, unsigned i) :
        head(i % 4),
        offset(p.cache_offset(i / 4)),
#ifdef INK_PACK_PROMPTS
        first(offset && !segments::begins(p.starts, offset) ? 3 : 0),
#else
        first(offset ? 3 : 0),
#endif
        last(first + p.cache_rows(i / 4, offset)) {
    }
    unsigned row(unsigned i) const { return offset + i - first; }
};
struct QueryTask {
    unsigned head, offset, rows, first, last, masked;
#ifdef INK_SINGLE_WINDOW
    bool first_wave;
#endif
    QueryTask(const Parameters& p, unsigned i) : head(i % 6) {
#ifdef INK_SINGLE_WINDOW
        first_wave = i < cores;
#endif
        // Pair early and late rows to balance the causal triangle across processor waves.
        const auto n = p.q_count() / 6;
        const auto idx = i / 6;
        offset = (idx % 2 ? n - 1 - idx / 2 : idx / 2) * 32;
        rows = p.length - offset < 32 ? p.length - offset : 32;
        const unsigned pos = p.start + offset;
        masked = pos < 1024 ? 0 : (pos - 1023) / 128;
        first = p.full ? 0 : masked;
        last = (pos + rows - 1) / 128;
#ifdef INK_PACK_PROMPTS
        // Use the concatenated indices for both Q and KV, so all
        // relative distances and mask offsets stay unchanged.
        unsigned page = segments::base(p.starts, offset) / 128;
        if (page > masked) {
            masked = page;
        }
        if (page > first) {
            first = page;
        }
#endif
    }
};
// If the block straddles two logical pages, the newer rows' stripe 0
// appears one step before the older rows' stripe 0. For a long global
// prefix, store both in traversal order so a single PV tile always
// updates one physical slot. Undo the rotation at final reduction.
inline unsigned stripe_shift(
    [[maybe_unused]] const Parameters& p, [[maybe_unused]] const QueryTask& t, [[maybe_unused]] unsigned i) {
#ifdef INK_CROSS_PAGES
    // Crossing tiles include a leading all-masked page on their older
    // rows. Reserve its stripe and exclude it from the final reduction.
    return t.last - (p.start + t.offset + i) / 128;
#elif defined(INK_RESIDENT_ATTN)
    if (p.full && t.last >= 33) {
        return t.last - (p.start + t.offset + i) / 128;
    }
#endif
    return 0;
}
struct alignas(64) QueryData {
    float q[4][1024];
    float gate[4][1024];
    float rel[1024];
    float sinks[1024];
    uint16_t scale[128];
    uint16_t rel_scale[128];
    uint32_t tau[32];
};
static_assert(sizeof(QueryData) <= 11 * 4096);
struct alignas(64) State {
    uint32_t pages[8192];
    HistoryElement previous[4][3][128];
#ifdef INKLING_DYNAMIC
    uint32_t start, length;
#ifdef INK_PACK_PROMPTS
    uint32_t starts, pad[4];
#endif
#endif
};
constexpr unsigned metadata_pages = (sizeof(State) + 4095) / 4096;
static_assert(metadata_pages == (history_bytes == 256 ? 9 : 10));
}  // namespace ink::attn::wide

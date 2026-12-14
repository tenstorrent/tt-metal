// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Data-movement helpers of the sparse-MLA kernels.
#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

#include "sm_common.hpp"

namespace sm {

// Every semaphore wait of these kernels is bounded: on expiry the kernel goes on as if the event had happened, so
// a protocol error ends in wrong numbers (which the tests catch) and not in a core that waits for ever and takes
// the chip's command queue with it. The bounds are a fraction of a second to a few seconds of spinning: far above
// any real wait (the whole program runs for tens to hundreds of microseconds) and, also when several expire one
// after the other, below the host's operation timeout.
constexpr uint32_t WAIT_SPINS = 10u * 1000u * 1000u;  // a loop that only reads one word
constexpr uint32_t POLL_SPINS = 2u * 1000u * 1000u;   // a loop that polls several conditions

template <typename Pred>
inline __attribute__((always_inline)) bool wait_bounded(Pred&& done) {
    for (uint32_t i = 0; i < WAIT_SPINS; ++i) {
        invalidate_l1_cache();
        if (done()) {
            return true;
        }
    }
    return false;
}

inline __attribute__((always_inline)) bool wait_min_bounded(volatile tt_l1_ptr uint32_t* sem, uint32_t value) {
    return wait_bounded([&]() { return *sem >= value; });
}

// A row of the selection table holds COUNT_CAP ids (the op's "topk"; sm_reader.cpp asserts that they agree). Every
// kernel that reads the count row clamps to it, so all of them (the row reader, the K sender and receiver, the
// attention core's io kernel) hold the same counts whatever the table holds, and the copy the io kernel hands to
// the compute kernel, two counts of 16 bits per word, is exact: no count can make the reader and the compute
// kernel disagree about the chunks.
constexpr uint32_t COUNT_CAP = 2048;
constexpr uint32_t clamp_count(uint32_t n) { return n > COUNT_CAP ? COUNT_CAP : n; }

#ifdef SM_MASK
// A layer program with a row mask (SM_MASK: the L1 address, the same on every core, of a host-written word; bit r =
// token row r is live this pass): a row that is not live has nothing to attend whatever the table's count row
// holds. Applied wherever the count row is read, so every kernel of the op sees the same counts.
FORCE_INLINE uint32_t live_rows() {
    invalidate_l1_cache();
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_MASK);
}
template <uint32_t USERS>
inline __attribute__((always_inline)) void apply_row_mask(uint32_t* counts) {
    const uint32_t live = live_rows();
    for (uint32_t u = 0; u < USERS; ++u) {
        if (((live >> u) & 1u) == 0) {
            counts[u] = 0;
        }
    }
}

#endif
#ifdef SM_RANGES
// SM_RANGES = the index, in the kernel's common runtime arguments, of three words: the address of the positions page
// (one DRAM page of 16 words: the token rows' own positions in words 0..7, 0xFFFFFFFF an idle row), the address of
// the starts page (16 words: the first position the layer has an entry for, token row u's in word 8 + u: the SECOND
// half of the page, so that both halves are read into one 64-byte scratch at the offset they have in their page; a
// read from DRAM into another offset of the 64-byte word delivered the page's other half: log g50b_rng_one4) and
// this chip's index. The rows a
// token row attends to on this chip are then sm::row_range (sm_common.hpp): nothing is read from the selection
// table. `scratch`: 64 bytes of L1. Every kernel of the op computes the same counts from the same two pages.
template <uint32_t USERS>
inline __attribute__((always_inline)) void read_ranges(uint32_t scratch, uint32_t* counts, uint32_t* firsts) {
    static_assert(USERS <= 8, "the range form reads its two pages of 8 words into 64 bytes");
    volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    noc_async_read(
        get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_RANGES)), scratch, USERS * sizeof(uint32_t));
    noc_async_read(
        get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_RANGES + 1) + 32),
        scratch + 32,
        USERS * sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t chip = get_common_arg_val<uint32_t>(SM_RANGES + 2);
    for (uint32_t u = 0; u < USERS; ++u) {
        const Range r = row_range(page[u], page[8 + u], chip, COUNT_CAP);
        counts[u] = clamp_count(r.n);
        if (firsts != nullptr) {
            firsts[u] = r.first;
        }
    }
#ifdef SM_MASK
    apply_row_mask<USERS>(counts);
#endif
}
#endif
#if defined(SM_SOURCE) && defined(SM_RANGES)
#error "SM_SOURCE and SM_RANGES are two forms of the selection: one at a time"
#endif
#ifdef SM_SOURCE
// SM_SOURCE = the index, in the kernel's common runtime arguments, of four words: the address of the positions page
// (words 0..7: the token rows' own positions, 0xFFFFFFFF an idle row; the appends' page), the address of the starts
// page (words 8..15: the first position of token row u's block, word 8 + u), the address of the source page (words
// 0..7: the row of the selection table whose picks token row u takes; sm_common.hpp SOURCE_NONE: none) and this
// chip's index. The table (sel) is the snapshot of the source pass: row 0 its counts, row 1 + s source row s's
// stripe rows. A token row's list is sm_common.hpp source_list. One read of four pieces into `scratch` (160 bytes,
// 64-byte aligned): each piece lands at its own offset modulo 64 in its page (sm_dm.hpp read_ranges: a DRAM read
// into another offset of the 64-byte word delivers the wrong half). Every kernel of the op computes the same counts
// from the same four pages. hists / firsts / srcs / dropped may be nullptr.
constexpr uint32_t SOURCE_SCRATCH_BYTES = 160;
template <uint32_t USERS, typename Accessor>
inline __attribute__((always_inline)) void read_source(
    const Accessor& sel,
    uint32_t scratch,
    uint32_t* counts,
    uint32_t* hists,
    uint32_t* firsts,
    uint32_t* srcs,
    uint32_t* dropped) {
    static_assert(USERS <= 8, "the source form reads pages of 8 words");
    volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    constexpr uint32_t BYTES = USERS * sizeof(uint32_t);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_SOURCE)), scratch, BYTES);
    noc_async_read(
        get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_SOURCE + 1) + 32), scratch + 32, BYTES);
    noc_async_read(
        get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_SOURCE + 2)), scratch + 64, BYTES);
    noc_async_read(sel.get_noc_addr(0), scratch + 128, BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t chip = get_common_arg_val<uint32_t>(SM_SOURCE + 3);
    uint32_t cut = 0;
    for (uint32_t u = 0; u < USERS; ++u) {
        const uint32_t src = page[16 + u];
        const uint32_t table_count = src < USERS ? page[32 + src] : 0;
        const SourceList l = source_list(table_count, src, USERS, page[u], page[8 + u], chip, COUNT_CAP);
        counts[u] = l.hist + l.own;
        if (hists != nullptr) {
            hists[u] = l.hist;
            firsts[u] = l.first;
            srcs[u] = src;
        }
        cut += l.dropped != 0 ? 1 : 0;
    }
    if (dropped != nullptr) {
        *dropped = cut;
    }
#ifdef SM_MASK
    apply_row_mask<USERS>(counts);
#endif
}
#endif

// The per-user valid counts, row 0 of the selection table, through `scratch_cb` (one page, never pushed).
// (SM_RANGES: the counts of the range form; SM_COUNTS = the index, in the common runtime arguments, of the address
// of a count page of its own, one DRAM page of 16 words, read instead of the table's row 0.)
template <uint32_t USERS, typename Accessor>
inline __attribute__((always_inline)) void read_counts(const Accessor& sel, uint32_t scratch_cb, uint32_t* counts) {
    cb_reserve_back(scratch_cb, 1);
    volatile tt_l1_ptr uint32_t* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(scratch_cb));
#if defined(SM_FWD_COUNTS) && defined(SM_FWD_TAKE)
    // SM_FWD_COUNTS (op.py SparseMla(fwd_counts=) / HY4_SM_FWD_COUNTS=1; the define's value: the L1 address, the same
    // on every reader and attention core, of a persistent page of 16 words): an attention core's kernels do not
    // read the count row from DRAM (two kernels on each of 64 cores asking one DRAM page at the program's start
    // are served one after the other: the last of them had its counts 10 to 18 us after its start, and the K sender
    // waits for every receiver's reservation, which follows the counts). The first K sender of the S-block
    // (sm_mcast.cpp) has its own DRAM read's counts, as clamped and masked, in words 0..7 of its page and writes them
    // with words 8 and 9 = 1 in ONE multicast write to the block's 8 attention cores; a kernel there (SM_FWD_TAKE: 8
    // the io kernel, 9 the K receiver) waits (bounded) for its word, takes the counts and zeroes its word for the
    // next launch. If the word never comes the kernel reads the count row itself, as without the define.
    {
        volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(SM_FWD_COUNTS);
        if (wait_min_bounded(page + SM_FWD_TAKE, 1)) {
            for (uint32_t u = 0; u < USERS; ++u) {
                counts[u] = page[u];
            }
            page[SM_FWD_TAKE] = 0;
            return;
        }
    }
#endif
#ifdef SM_SOURCE
    // (scratch_cb's page is SOURCE_SCRATCH_BYTES or more in this form: op.py)
    read_source<USERS>(sel, reinterpret_cast<uint32_t>(hdr), counts, nullptr, nullptr, nullptr, nullptr);
    return;
#endif
#ifdef SM_RANGES
    (void)sel;
    read_ranges<USERS>(reinterpret_cast<uint32_t>(hdr), counts, nullptr);
    return;
#endif
#ifdef SM_COUNTS
    (void)sel;
    noc_async_read(
        get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(SM_COUNTS)),
        reinterpret_cast<uint32_t>(hdr),
        USERS * sizeof(uint32_t));
#else
    noc_async_read(sel.get_noc_addr(0), reinterpret_cast<uint32_t>(hdr), USERS * sizeof(uint32_t));
#endif
    noc_async_read_barrier();
    for (uint32_t u = 0; u < USERS; ++u) {
        counts[u] = clamp_count(hdr[u]);
    }
#ifdef SM_MASK
    apply_row_mask<USERS>(counts);
#endif
}

// One S-block's entry of the NoC coordinate table that starts at common runtime argument `tbl`.
struct Coords {
    uint32_t reader_x, reader_y, att_x, att_y;
};
inline __attribute__((always_inline)) Coords block_coords(uint32_t tbl, uint32_t b) {
    return Coords{
        get_common_arg_val<uint32_t>(tbl + COORD_WORDS * b),
        get_common_arg_val<uint32_t>(tbl + COORD_WORDS * b + 1),
        get_common_arg_val<uint32_t>(tbl + COORD_WORDS * b + 2),
        get_common_arg_val<uint32_t>(tbl + COORD_WORDS * b + 3)};
}

}  // namespace sm

// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend's in-program top-512 of the block scores (select mode 2): a radix select over 16-bit order keys of the
// bf16 scores, the parts as selectors (part p owns scores [p * slice, (p + 1) * slice)) and the max core as the
// coordinator.  Four rounds, each: every part adds its contribution into the coordinator's L1 (NoC atomic increments
// or writes), raises SEM_SEL_ARRIVE there; the coordinator, after parts x round arrivals, multicasts its answer into
// every part's CB_SELCTL and sets SEM_SEL_GO = round on them.
//   1. histogram of the high byte -> the bin b1 holding the 512th largest key, and the count above that bin;
//   2. histogram of the low byte within b1 -> the threshold key K and the ties at K the list still needs;
//   3. per part (greater than K, equal to K) -> per part the list offsets of its greater keys and of its ties;
//   4. each part writes its ids (greater ones, then its share of the ties, lowest index first) into the coordinator's
//      list -> the 512-id list multicast into every part's CB_LIST.
// The ids are a set: list order only places entries in parts, it does not change which KV rows attention reads.

#pragma once

#include <cstdint>
#include "../../halfprog/kernels/halfprog.h"
#include "qsa_attend.h"

namespace qsa_attend {

constexpr uint32_t TOPK = 512;
constexpr uint32_t BINS = 256;
// CB_SELCTL words (written by the coordinator's multicasts)
constexpr uint32_t CTL_B1 = 0, CTL_ABOVE = 1, CTL_KEY = 2, CTL_TIES = 3, CTL_TOTAL_GREATER = 4, CTL_OFFSETS = 8;
// CB_HIST words on the coordinator: high-byte bins, low-byte bins, then (greater, ties) per part
constexpr uint32_t HIST_HI = 0, HIST_LO = BINS, HIST_COUNTS = 2 * BINS;

FORCE_INLINE uint32_t bf16_key(uint32_t bits) { return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u); }

FORCE_INLINE void round_done(uint32_t cx, uint32_t cy) {
    noc_async_atomic_barrier();
    noc_async_write_barrier();
    halfprog::Flag(SEM_SEL_ARRIVE).post(cx, cy);
}

// Part side.  `scores` = local L1 copy of this part's bf16 slice (`count` valid values), `first` its first block
// index; `scratch` = 1 KB of local L1.  Leaves the 512-id list in CB_LIST.
FORCE_INLINE void select_part(
    uint32_t scores, uint32_t count, uint32_t first, uint32_t part, uint32_t scratch, uint32_t cx, uint32_t cy) {
    const volatile tt_l1_ptr uint16_t* s = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scores);
    volatile tt_l1_ptr uint32_t* hist = halfprog::word(scratch);
    const volatile tt_l1_ptr uint32_t* ctl = halfprog::word(get_write_ptr(CB_SELCTL));
    const uint32_t remote = get_write_ptr(CB_HIST);
    const halfprog::Flag go(SEM_SEL_GO);

    // 1: high byte
    for (uint32_t b = 0; b < BINS; ++b) {
        hist[b] = 0;
    }
    for (uint32_t i = 0; i < count; ++i) {
        hist[bf16_key(s[i]) >> 8]++;
    }
    for (uint32_t b = 0; b < BINS; ++b) {
        if (hist[b] != 0) {
            noc_semaphore_inc(get_noc_addr(cx, cy, remote + (HIST_HI + b) * 4), hist[b]);
        }
    }
    round_done(cx, cy);
    go.wait(1);
    invalidate_l1_cache();
    const uint32_t b1 = ctl[CTL_B1];

    // 2: low byte inside b1
    for (uint32_t b = 0; b < BINS; ++b) {
        hist[b] = 0;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t k = bf16_key(s[i]);
        if ((k >> 8) == b1) {
            hist[k & 0xFFu]++;
        }
    }
    for (uint32_t b = 0; b < BINS; ++b) {
        if (hist[b] != 0) {
            noc_semaphore_inc(get_noc_addr(cx, cy, remote + (HIST_LO + b) * 4), hist[b]);
        }
    }
    round_done(cx, cy);
    go.wait(2);
    invalidate_l1_cache();
    const uint32_t key = ctl[CTL_KEY];

    // 3: this part's (greater, equal) counts
    uint32_t greater = 0, equal = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t k = bf16_key(s[i]);
        greater += k > key;
        equal += k == key;
    }
    noc_inline_dw_write(get_noc_addr(cx, cy, remote + (HIST_COUNTS + 2 * part) * 4), greater);
    noc_inline_dw_write(get_noc_addr(cx, cy, remote + (HIST_COUNTS + 2 * part + 1) * 4), equal);
    round_done(cx, cy);
    go.wait(3);
    invalidate_l1_cache();

    // 4: ids into the coordinator's list: greater ones at their offset, then ties while the list has room
    const uint32_t list = get_write_ptr(CB_LIST);
    uint32_t g = ctl[CTL_OFFSETS + 2 * part];
    uint32_t t = ctl[CTL_OFFSETS + 2 * part + 1];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t k = bf16_key(s[i]);
        if (k > key) {
            noc_inline_dw_write(get_noc_addr(cx, cy, list + 4 * g++), first + i);
        } else if (k == key && t < TOPK) {
            noc_inline_dw_write(get_noc_addr(cx, cy, list + 4 * t++), first + i);
        }
    }
    round_done(cx, cy);
    go.wait(4);
    invalidate_l1_cache();
}

// Coordinator side (the max core): zero the histograms before READY goes out, then answer the four rounds.
FORCE_INLINE void select_zero() { halfprog::zero_l1(get_write_ptr(CB_HIST), (2 * BINS + 2 * 64) * 4); }

FORCE_INLINE void select_cast(const halfprog::Rect& rect, uint32_t round, uint32_t bytes) {
    const uint32_t ctl = get_write_ptr(CB_SELCTL);
    noc_async_write_barrier();
    noc_async_write_multicast(ctl, rect.mcast(ctl), bytes, rect.cores);
    noc_async_write_barrier();
    const halfprog::Flag go(SEM_SEL_GO);
    *halfprog::word(go.addr) = round;
    noc_async_write_barrier();
    noc_semaphore_set_multicast(go.addr, rect.mcast(go.addr), rect.cores);
    noc_async_write_barrier();
}

FORCE_INLINE void select_coordinate(const halfprog::Rect& rect, uint32_t parts) {
    const halfprog::Flag arrive(SEM_SEL_ARRIVE);
    const volatile tt_l1_ptr uint32_t* hist = halfprog::word(get_write_ptr(CB_HIST));
    volatile tt_l1_ptr uint32_t* ctl = halfprog::word(get_write_ptr(CB_SELCTL));

    arrive.wait(parts);
    invalidate_l1_cache();
    uint32_t above = 0, b1 = BINS - 1;
    for (;; --b1) {
        if (above + hist[HIST_HI + b1] >= TOPK || b1 == 0) {
            break;
        }
        above += hist[HIST_HI + b1];
    }
    ctl[CTL_B1] = b1;
    ctl[CTL_ABOVE] = above;
    select_cast(rect, 1, 16);

    arrive.wait(2 * parts);
    invalidate_l1_cache();
    uint32_t greater = above, b2 = BINS - 1;
    for (;; --b2) {
        if (greater + hist[HIST_LO + b2] >= TOPK || b2 == 0) {
            break;
        }
        greater += hist[HIST_LO + b2];
    }
    ctl[CTL_KEY] = (b1 << 8) | b2;
    ctl[CTL_TIES] = TOPK - greater;
    ctl[CTL_TOTAL_GREATER] = greater;
    select_cast(rect, 2, 32);

    arrive.wait(3 * parts);
    invalidate_l1_cache();
    uint32_t g = 0, t = greater;
    for (uint32_t p = 0; p < parts; ++p) {
        ctl[CTL_OFFSETS + 2 * p] = g;
        ctl[CTL_OFFSETS + 2 * p + 1] = t;
        g += hist[HIST_COUNTS + 2 * p];
        t += hist[HIST_COUNTS + 2 * p + 1];
    }
    select_cast(rect, 3, (CTL_OFFSETS + 2 * parts) * 4);

    arrive.wait(4 * parts);
    const uint32_t list = get_write_ptr(CB_LIST);
    noc_async_write_barrier();
    noc_async_write_multicast(list, rect.mcast(list), TOPK * 4, rect.cores);
    noc_async_write_barrier();
    const halfprog::Flag go(SEM_SEL_GO);
    *halfprog::word(go.addr) = 4;
    noc_async_write_barrier();
    noc_semaphore_set_multicast(go.addr, rect.mcast(go.addr), rect.cores);
    noc_async_write_barrier();
}

}  // namespace qsa_attend

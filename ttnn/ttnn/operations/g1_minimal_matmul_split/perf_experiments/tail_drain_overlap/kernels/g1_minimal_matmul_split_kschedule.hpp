// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// K-delivery schedule shared by the reader and the compute K-walk (Perf 2, perf_experiments/kwalk_head_ramp).
//
// Without the ramp the K-walk delivers K as [block_k x (num_k_blocks - 1), last_block_k]: compute idles until a
// whole block_k-wide K-block of BOTH operands has been read and (R1a) multicast -- PERF FOCUS 1: 3.45 MB
// chip-wide, the first K-block lands 15.7 us after kernel start, the K-walk's entire exposed data movement.
// GM_K_RAMP = 1 carves a head ramp off the front of K: deliveries round(block_k * {2, 3, 4, 5} / 6) (block_k 12:
// 4, 6, 8, 10 tiles, stopping before the head would cover all of K), then whole block_k deliveries, then the
// remainder last. Each delivery lands before compute finishes the previous one (delivery time grows faster than
// linearly in its width), so compute starts after a third of the bytes and never waits again. Measured: PERF
// FOCUS 1 418.2 -> 409.6 us, 384x1536x1024 bias 35.6 -> 33.1 us, 8192x4096x64 (R1) 291.2 -> 282.2 us,
// bit-identical on the raw walk. (Moving the ragged block first instead was measured NULL: the next full block
// lands too late behind it.)
//
// Every delivery still occupies one nominal CB slot (block_m x block_k A, block_k x block_n B); push / pop counts
// are nominal. GM_COMPACT_A = 1 (raw K-walk only: compute_kernel_lib::matmul_block strides A rows by block_k) lays
// A out with row stride kv (the delivery's K width), so an R1a line injector multicasts only block_m * kv A tiles.
// B's slot is K-row-major, so the valid tiles of a short delivery are always a prefix (kv * block_n).
// With GM_K_RAMP = 0 the schedule is exactly the legacy [block_k.., last_block_k] (R2 / R3 / R4, R1b, residency,
// one-K-block walks, and the R1a helper walk -- see the host's k_head_ramp()).
#include <cstdint>

#ifndef GM_K_RAMP
#define GM_K_RAMP 0
#endif
#ifndef GM_COMPACT_A
#define GM_COMPACT_A 0
#endif
// perf_experiments/tail_drain_overlap: where the ragged remainder delivery goes under the ramp.
//   0 = last (the current schedule: the block ends on a rem-wide delivery);
//   1 = folded into the head ramp: merged into the last head deliveries (each capped at block_k) when
//       rem < the first head delivery, else inserted as its own delivery in sorted position inside the ramp;
//   2 = always inserted in sorted position inside the ramp (rem < head 0: the first delivery);
//   3 = always merged into the head deliveries from the back.
// K stays walked in increasing order in every mode; only delivery boundaries move. Any part of rem a merge cannot
// place (capacity hn * bk - hs short, only for very short K) stays the last delivery.
#ifndef GM_K_TAIL
#define GM_K_TAIL 0
#endif

namespace gm_ks {

constexpr bool ramp = GM_K_RAMP != 0;
constexpr bool compact_a = GM_COMPACT_A != 0;
static_assert(!compact_a || ramp);

template <uint32_t bk>
constexpr uint32_t head_at(uint32_t i) {
    if (!ramp || i >= 4) {
        return 0;
    }
    const uint32_t h = (bk * (i + 2) + 3) / 6;
    return h == 0 ? 1 : h;
}

template <uint32_t bk, uint32_t nkb, uint32_t last>
struct Sched {
    static constexpr uint32_t tk = (nkb - 1) * bk + last;
    static constexpr uint32_t count_head() {
        uint32_t n = 0, s = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t h = head_at<bk>(i);
            if (h == 0 || s + h >= tk) {
                break;
            }
            s += h;
            ++n;
        }
        return n;
    }
    static constexpr uint32_t hn = count_head();
    static constexpr uint32_t head_prefix(uint32_t i) {
        uint32_t s = 0;
        for (uint32_t j = 0; j < i && j < hn; ++j) {
            s += head_at<bk>(j);
        }
        return s;
    }
    static constexpr uint32_t hs = head_prefix(hn);
    static constexpr uint32_t body = (tk - hs) / bk;
    static constexpr uint32_t rem0 = (tk - hs) % bk;
    // Placement mode of rem0 (GM_K_TAIL): 0 tail, 1 merge-or-insert, 2 insert, 3 merge.
    static constexpr uint32_t mode = !ramp || rem0 == 0 || hn == 0 ? 0
                                     : GM_K_TAIL == 1              ? (rem0 < head_at<bk>(0) ? 3 : 2)
                                                                   : GM_K_TAIL;
    static constexpr bool merge = mode == 3;
    static constexpr bool insert = mode == 2;
    // merge: extra tiles of head i, filled from the last head backwards, each head capped at bk.
    static constexpr uint32_t extra(uint32_t i) {
        uint32_t left = rem0;
        for (uint32_t j = hn; j-- > i;) {
            const uint32_t cap = bk - head_at<bk>(j);
            const uint32_t e = left < cap ? left : cap;
            if (j == i) {
                return e;
            }
            left -= e;
        }
        return 0;
    }
    static constexpr uint32_t extra_total() {
        uint32_t e = 0;
        for (uint32_t i = 0; i < hn; ++i) {
            e += extra(i);
        }
        return e;
    }
    static constexpr uint32_t ex = merge ? extra_total() : 0;
    // what stays a separate tail delivery (all of rem0 in mode 0; the unplaceable rest of a merge)
    static constexpr uint32_t rem = insert ? 0 : rem0 - ex;
    // insert: position of the rem0 delivery = number of heads <= rem0.
    static constexpr uint32_t ins_pos() {
        uint32_t p = 0;
        while (p < hn && head_at<bk>(p) <= rem0) {
            ++p;
        }
        return p;
    }
    static constexpr uint32_t ip = insert ? ins_pos() : 0xFFFFFFFFu;
    static constexpr uint32_t merged_prefix(uint32_t i) {
        uint32_t s = 0;
        for (uint32_t j = 0; j < i && j < hn; ++j) {
            s += head_at<bk>(j) + (merge ? extra(j) : 0);
        }
        return s;
    }
    // Number of K deliveries (== nkb without the ramp).
    static constexpr uint32_t n = hn + body + (rem != 0 ? 1 : 0) + (insert ? 1 : 0);
    static_assert(ramp || n == nkb, "the legacy schedule must be the identity");
    static_assert(head_at<bk>(3) <= bk, "a head delivery must fit one slot");

    // The schedule without an inserted delivery (heads (+ merge extras), body, tail rem).
    static inline __attribute__((always_inline)) uint32_t kv_base(uint32_t i) {
        if (i < hn) {
            return merge ? head_at<bk>(i) + extra(i) : head_at<bk>(i);
        }
        return (i - hn) < body ? bk : rem;
    }
    static inline __attribute__((always_inline)) uint32_t k0_base(uint32_t i) {
        return i < hn ? merged_prefix(i) : hs + ex + (i - hn) * bk;
    }
    // K width of delivery i.
    static inline __attribute__((always_inline)) uint32_t kv(uint32_t i) {
        if constexpr (insert) {
            return i < ip ? kv_base(i) : (i == ip ? rem0 : kv_base(i - 1));
        }
        return kv_base(i);
    }
    // First K tile of delivery i.
    static inline __attribute__((always_inline)) uint32_t k0(uint32_t i) {
        if constexpr (insert) {
            return i <= ip ? k0_base(i) : k0_base(i - 1) + rem0;
        }
        return k0_base(i);
    }
};

}  // namespace gm_ks

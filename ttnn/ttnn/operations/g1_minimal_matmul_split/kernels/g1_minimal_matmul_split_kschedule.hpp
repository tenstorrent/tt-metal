// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// K-delivery schedule shared by the reader and the compute K-walk (Perf 2, perf_experiments/kwalk_head_ramp).
//
// Without the ramp the K-walk delivers K as [block_k x (num_k_blocks - 1), last_block_k]: compute idles until a
// whole block_k-wide K-block of BOTH operands has been read and (R1a) multicast -- PERF FOCUS 1: 3.45 MB
// chip-wide, the first K-block lands 15.7 us after kernel start, the K-walk's entire exposed data movement.
// GM_K_RAMP = 1 carves a head ramp off the front of K: deliveries round(block_k * {2, 3, 4, 5} / 6) (block_k 12:
// 4, 6, 8, 10 tiles, stopping before the head would cover all of K), then whole block_k deliveries; the remainder
// is placed inside the ramp (see Tail placement below). Each delivery lands before compute finishes the previous
// one (delivery time grows faster than linearly in its width), so compute starts after a third of the bytes and
// never waits again. Measured: PERF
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
//
// Tail placement (perf tournament, perf_experiments/tail_drain_overlap): the ramp never ends a block on the ragged
// remainder. The output of a block is final only in its LAST delivery; a remainder-wide last delivery (focus: 1 tile,
// ~2-3 us of math) finalizes all row groups in a burst, so the whole block's output drain (chip-wide DRAM write) is
// exposed at every block end -- and at a non-last block it also gates the next block (cb_output_tiles holds 2 row
// groups). The remainder rem goes into the head ramp instead: merged into the last head deliveries (from the back,
// each capped at block_k) when rem < the first head delivery, else inserted as its own delivery in sorted position
// inside the ramp (a monotone ramp stays monotone). The last delivery is then a whole block_k (~25 us of math on the
// focus), the stream_out copy releases one row group every ~4 us and the drain overlaps it. K stays walked in
// increasing order (only delivery boundaries move). Measured (focus 2304x6144x9216 chunks 3, HiFi2 fp32 DEST):
// 1037.1 / 1037.5 -> 1013.4 / 1012.4 us; QKV img 2048: 938.6 -> 918.5; bias / swiglu / GELU 2304 -0.6 / -0.4 / -0.9 %;
// identical PCC / relative RMS. (Rem first -- a 1-tile delivery at the head -- measured 1023-1024 us: the next
// delivery lands too late behind it; a skewed row-group-major window over the last two deliveries measured 1022-1031
// us: it waits for the last delivery to land.) A merge that cannot place all of rem (capacity hn * block_k - head sum,
// very short K only) leaves the rest as the last delivery.
#include <cstdint>

#ifndef GM_K_RAMP
#define GM_K_RAMP 0
#endif
#ifndef GM_COMPACT_A
#define GM_COMPACT_A 0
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
    static constexpr uint32_t rem0 = (tk - hs) % bk;  // the ragged remainder (placed inside the ramp)
    static constexpr bool merge = ramp && hn != 0 && rem0 != 0 && rem0 < head_at<bk>(0);
    static constexpr bool insert = ramp && hn != 0 && rem0 != 0 && !merge;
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
    // The part of the remainder that stays the last delivery (all of it without the ramp; else only what a merge
    // cannot place).
    static constexpr uint32_t rem = insert ? 0 : rem0 - ex;
    // insert: position of the remainder delivery = number of heads <= rem0.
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

    // The schedule before the insertion (heads (+ merge extras), body, tail rem).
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

// The per-block K schedule (Perf 2 tournament, perf_experiments/warm_block_schedule). The head ramp exists only to cut
// the first delivery's latency on the COLD pipeline: a core's first block walks Sched (the ramp). A warm block's first
// delivery is prefetched during the previous block's last one, so every later block walks K in wide near-uniform
// deliveries: wn = ceil(tk / bk), the LAST a whole bk (tail placement), the other wn - 1 sharing tk - bk balanced
// (widths q, q + 1; q = (tk - bk) / (wn - 1)), the narrow ones first. With the ramp's small deliveries at a warm block
// head, the delivery after a ~7 us one had ~7 us to land while the previous block's output drain competed for DRAM.
// The warm schedule is taken where it is wide (q >= the cold ramp's first delivery), else every block walks the cold
// schedule (short K, where the ramp is the whole walk). Without the ramp Walk is exactly Sched.
// Measured (focus 2304 x 6144 x 9216 chunks 3, HiFi2 fp32 DEST): cold 3 5 6 8 8 | 9 x 18, warm 8 x 6 | 9 x 16;
// warm-head compute waits 21.7 -> ~8 us, whole op 970.1 -> 958.3 us (median of 4); img 2048 -1.3 %, VAE QKV bias -13 %,
// 8192 x 4096 x 2048 bias -2.3 %, bias / swiglu / GELU 2304 -1.3 / -0.4 / -0.5 %, no-ramp shapes byte-identical.
// Not bit-identical to the single schedule (delivery boundaries move the DEST / packer-L1 accumulation split; same
// PCC / relRMS to 7 digits).
// Rounds (the line streams' global delivery sequence) walk blocks in order: block 0 has Cold::n, every later block wn.
template <uint32_t bk, uint32_t nkb, uint32_t last>
struct Walk {
    using Cold = Sched<bk, nkb, last>;
    static constexpr uint32_t tk = Cold::tk;
    static constexpr uint32_t wn_raw = (tk + bk - 1) / bk;
    static constexpr uint32_t span = tk - bk;  // K tiles before the last (whole bk) delivery
    static constexpr uint32_t q = wn_raw >= 2 ? span / (wn_raw - 1) : 0;
    static constexpr uint32_t r = wn_raw >= 2 ? span % (wn_raw - 1) : 0;  // the q + 1 wide deliveries
    static constexpr uint32_t nq = wn_raw >= 2 ? wn_raw - 1 - r : 0;      // the q narrow deliveries
    static constexpr bool warm = ramp && wn_raw >= 2 && q >= head_at<bk>(0);
    static constexpr uint32_t wn = warm ? wn_raw : Cold::n;
    static_assert(!warm || (nq * q + r * (q + 1) + bk == tk && (r == 0 || q + 1 <= bk)));

    // Warm delivery d's first K tile (narrow first: nq of width q, then r of width q + 1, then the whole-bk last).
    static inline __attribute__((always_inline)) uint32_t wk0(uint32_t d) {
        if (d >= wn_raw) {
            return tk;
        }
        if (d == wn_raw - 1) {
            return span;
        }
        return d * q + (d > nq ? d - nq : 0);
    }

    static inline __attribute__((always_inline)) uint32_t n_of(bool w) { return w ? wn : Cold::n; }
    static inline __attribute__((always_inline)) uint32_t kv(bool w, uint32_t d) {
        if constexpr (warm) {
            if (w) {
                return wk0(d + 1) - wk0(d);
            }
        }
        return Cold::kv(d);
    }
    static inline __attribute__((always_inline)) uint32_t k0(bool w, uint32_t d) {
        if constexpr (warm) {
            if (w) {
                return wk0(d);
            }
        }
        return Cold::k0(d);
    }
    // Total rounds of a walk of `blocks` blocks.
    static constexpr uint32_t rounds(uint32_t blocks) { return blocks == 0 ? 0 : Cold::n + (blocks - 1) * wn; }
    // Round -> (block, delivery).
    static inline __attribute__((always_inline)) void locate(uint32_t rd, uint32_t& blk, uint32_t& d) {
        if (rd < Cold::n) {
            blk = 0;
            d = rd;
        } else {
            rd -= Cold::n;
            blk = 1 + rd / wn;
            d = rd % wn;
        }
    }
};

}  // namespace gm_ks

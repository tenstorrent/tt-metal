// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The selective history fetch (deepseek_v41_flash_d_p IX.2, OWNER 2026-12-02): after a KV source's indexer top-k,
// every chip fetches only the history rows its own queries selected, in bulk (the expert exchange's logic: each owner
// knows which rows go to which chip and sends them as full payloads), into a compact table, and the top-k ids are
// remapped to it. One launch a source and chunk, three roles a chip:
//
//   workers (W cores)  P1: a slice of the chip's top-k rows (uint32 history-buffer rows v = q R + l of owner q's local
//                      row l, 0xFFFFFFFF none) -> a partial request bitmap (owner q's bits at words q RW ..); P2 (after
//                      the home's barrier): owners w, w + W, ..: every worker's partial ORed, written to the scratch
//                      page N + o (the requests for owner o) and the rank bases P[word] = o R + (bits of o's slice
//                      before the word) to page 2 N + o; the count of rows to receive (owners != me) added to the
//                      home's expected counter; P3 (after the second barrier): the slice's ids remapped in place:
//                      v -> P[word of v] + popcount(the word's bits below v): the row of v in the compact table.
//   ports              after the second barrier: this chip's requests (page N + d) to owner d's scratch page me, with
//                      a fused increment of d's request counter; after every chip's requests arrived here (the home's
//                      third phase): for each requester d, the rows its request names, ascending, read from the
//                      entry seg(d)'s record buffers (rows < h: A, else B) and sent packed: rank j of d's request
//                      lands at d's history buffer page me R + j, nb K ranks a block (one packet a DRAM bank class: K
//                      rows contiguous in that bank), the last packet carrying the pages sent as a fused increment of
//                      d's data counter. One port (its direction, link d % L) a destination.
//   home               leads the phases (barrier counters, a go word written into every core), copies the chip's own
//                      selected rows locally, waits for every chip's requests (N - 1) and for the rows it expects
//                      (the workers' count), and takes the counters back.
// The compact table keeps owner q's selected rows at [q R, q R + count): the history buffer's own layout, only fewer
// rows a owner. sparse_sdpa then reads the same records in the same order (bit-identical to the gather-all path).
// Every wait is bounded (SPIN polls: a hang guard, not a result).
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"

constexpr uint32_t N = get_compile_time_arg_val(0);        // chips (the group: the whole mesh, owner = chip)
constexpr uint32_t C = get_compile_time_arg_val(1);        // mesh columns
constexpr uint32_t L = get_compile_time_arg_val(2);        // links (ports) a direction
constexpr uint32_t SPIN = get_compile_time_arg_val(3);     // polls of a bounded wait
constexpr uint32_t PAYLOAD = get_compile_time_arg_val(4);  // bytes a packet (<= 6208)
constexpr uint32_t NS = get_compile_time_arg_val(5);       // entries (segments)
constexpr uint32_t W = get_compile_time_arg_val(6);        // worker cores
constexpr uint32_t RB = get_compile_time_arg_val(7);       // bytes a request page (an owner's bitmap, 64 B multiple)
constexpr uint32_t QR = get_compile_time_arg_val(8);       // top-k rows a chip (queries)
constexpr uint32_t KW = get_compile_time_arg_val(9);       // top-k width
constexpr uint32_t SL = get_compile_time_arg_val(10);      // record slots a half buffer (port), a block's ranks at most
constexpr auto t_args = TensorAccessorArgs<11>();          // every io DRAM interleaved: one accessor config
constexpr uint32_t RW = RB / 4;                            // words an owner's bitmap
constexpr uint32_t NONE_ID = 0xFFFFFFFFu;
constexpr uint32_t NW = 8;  // destination-map words (8 chips a word)

// common args (per call)
constexpr uint32_t V_GEN = 0, V_R = 1, V_M = 2, V_MAP = 3, V_ENT = V_MAP + NW;
// the go word: gen * 4 + phase (1: partial bitmaps done, 2: requests built, 3: every request arrived)
FORCE_INLINE uint32_t go_value(uint32_t gen, uint32_t phase) { return ((gen & 0x3FFFFFFFu) << 2) | phase; }

FORCE_INLINE bool wait_min(uint32_t addr, uint32_t v) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < SPIN; ++i) {
        invalidate_l1_cache();
        if (*p >= v) {
            return true;
        }
    }
    return false;
}

// the go word reached ``phase`` of this call (a later phase of the same call counts too)
FORCE_INLINE bool wait_phase(uint32_t addr, uint32_t gen, uint32_t phase) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < SPIN; ++i) {
        invalidate_l1_cache();
        const uint32_t v = *p;
        if ((v >> 2) == (gen & 0x3FFFFFFFu) && (v & 3u) >= phase) {
            return true;
        }
    }
    return false;
}

FORCE_INLINE void take_back(uint32_t addr, uint32_t v) {
    if (v) {
        noc_semaphore_inc(get_noc_addr(addr), 0u - v);
        noc_async_atomic_barrier();
    }
}

FORCE_INLINE uint32_t seg_of(uint32_t d) {
    return (get_common_arg_val<uint32_t>(V_MAP + d / 8) >> (4 * (d % 8))) & 0xFu;
}

// v / R for v < N R (R, M = floor(2^32 / R) + 1 per call): a multiply-high, then one correction each way
FORCE_INLINE uint32_t div_r(uint32_t v, uint32_t R, uint32_t M) {
    uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(v) * M) >> 32);
    if (q * R > v) {
        --q;
    } else if ((q + 1) * R <= v) {
        ++q;
    }
    return q;
}

// (SWAR: no popcount instruction on the data movement cores; __builtin_popcount is a libgcc call)
FORCE_INLINE uint32_t popc(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (x * 0x01010101u) >> 24;
}

// count of trailing zeros of x != 0 (de Bruijn: __builtin_ctz is a libgcc call on these cores)
FORCE_INLINE uint32_t ctz32(uint32_t x) {
    static constexpr uint8_t T[32] = {0,  1,  28, 2,  29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4,  8,
                                      31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6,  11, 5,  10, 9};
    return T[((x & (0u - x)) * 0x077CB531u) >> 27];
}

// V_R: the slab rows R in bits 0-23; bits 24-31 diagnostic phase skips (tests only, timing; outputs then wrong):
// 1 the workers skip the P1 id scan (empty requests), 2 skip the P3 remap, 4 skip the P2 merge of other workers,
// 8 the ports skip the record reads, 16 the ports send only the last packet a destination (its count)
FORCE_INLINE uint32_t rows_r() { return get_common_arg_val<uint32_t>(V_R) & 0xFFFFFFu; }
FORCE_INLINE uint32_t diag_bits() { return get_common_arg_val<uint32_t>(V_R) >> 24; }

// DRAM banks of an interleaved buffer: page j is in the bank of page 0 again at j = banks (probe, <= 64)
template <typename A>
FORCE_INLINE uint32_t banks_of(const A& acc, uint32_t page) {
    const uint64_t a0 = acc.get_noc_addr(0);
    for (uint32_t j = 1; j <= 64; ++j) {
        if (acc.get_noc_addr(j) == a0 + page) {
            return j;
        }
    }
    return 1;
}

// The rows a request bitmap (RW words in L1) names, ascending, in blocks of nb K ranks (rank j of the request -> the
// destination page base + j): for each block, ``read(slot, row)`` for each of its rows (slot = (j % nb) K + (j / nb)
// within the block: a DRAM bank class's K rows contiguous), then ``flush(block's first rank, rows in the block)``.
// ``mine(block index)``: whether this caller handles the block (all: the home; a port: every block, L links split by
// destination).
template <typename R, typename F>
FORCE_INLINE uint32_t walk_bits(volatile tt_l1_ptr uint32_t* bm, uint32_t nbk, R&& read, F&& flush) {
    uint32_t j = 0, in_blk = 0, blk0 = 0;
    for (uint32_t wi = 0; wi < RW; ++wi) {
        uint32_t x = bm[wi];
        while (x) {
            const uint32_t b = ctz32(x);
            x &= x - 1;
            read(in_blk, wi * 32 + b);
            ++j;
            if (++in_blk == nbk) {
                flush(blk0, in_blk);
                blk0 = j;
                in_blk = 0;
            }
        }
    }
    if (in_blk) {
        flush(blk0, in_blk);
    }
    return j;
}

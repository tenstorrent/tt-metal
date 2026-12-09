// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_typecast R2 (`rm_pseudo_tile_stream`) row movers shared by the reader (compact) and the writer (expand).
//
// A block of `rows` interleaved RM rows sits in a staging zone in bank-run order (run j = rows j, j+nb, j+2nb,
// ... at the aligned-page stride `slot_bytes`). The dense side packs the rows back to back (`row_bytes` each) as
// 1024-value pseudo-tiles IN STAGING ORDER (Refinement 5): the conversion is elementwise, and the writer's staging
// zone has the same bank-run layout (same rows per block, same bank count: the output keeps the input's memory
// config), so the dense order is just a permutation that the writer's expansion undoes for free. Both movers are
// linear strided walks with compile-time slot offsets (the old dense-order slot walker cost a branch and a
// multiply per row: F317 compaction 184 us, expansion 95 us).
//
// The movers keep the dense side a contiguous word stream: groups of G rows
// (G * row_bytes a multiple of 4) are funnelled through a 64-bit accumulator with compile-time shifts —
// whole-word loads/stores only, instead of one byte/halfword load+store per byte (Refinement 3: the per-row
// RISC-V copy was the binding stage of F322). Rows whose size is already a multiple of 4 are plain word
// copies; large odd-sized rows (no profitable unroll) and the < G leftover rows of a block use the
// byte/halfword copy. Writer-side slot words may carry bytes of the next row past `row_bytes`: they land in
// the aligned page's padding (don't-care); slots are >= roundup(row_bytes, 4).

#pragma once

#include <cstdint>

#include "internal/risc_attribs.h"  // plain L1 pointer code: also compiled into the compute kernel (TRISC helpers)

namespace gen_rm {

constexpr uint32_t gcd(uint32_t a, uint32_t b) { return b == 0 ? a : gcd(b, a % b); }

// Funnel unroll budget: groups whose total source words exceed this fall back to the per-row copy.
constexpr uint32_t kMaxGroupWords = 16;

template <uint32_t row_bytes>
struct RowGeom {
    static constexpr uint32_t group_rows = 4 / gcd(row_bytes, 4);  // G
    static constexpr uint32_t row_words = (row_bytes + 3) / 4;     // words a row touches in its slot
    static constexpr uint32_t group_dense_words = group_rows * row_bytes / 4;
    static constexpr bool word_rows = (row_bytes % 4) == 0;
    static constexpr bool funnel = !word_rows && group_rows * row_words <= kMaxGroupWords;
};

// Byte/halfword/word copy of one row (unaligned-tolerant fallback, tails).
template <uint32_t row_bytes>
FORCE_INLINE void copy_row(uint32_t src, uint32_t dst) {
    if constexpr (row_bytes % 4 == 0) {
        auto* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src);
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        for (uint32_t i = 0; i < row_bytes / 4; ++i) {
            d[i] = s[i];
        }
    } else if constexpr (row_bytes % 2 == 0) {
        auto* s = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src);
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
        for (uint32_t i = 0; i < row_bytes / 2; ++i) {
            d[i] = s[i];
        }
    } else {
        auto* s = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(src);
        auto* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
        for (uint32_t i = 0; i < row_bytes; ++i) {
            d[i] = s[i];
        }
    }
}

// Bank runs of a block of `rows` rows starting at row `blk`: run j = rows blk+j, blk+j+nb, ... (cnt of them),
// contiguous in one bank, landing at staging slot j*q + min(j, r) (q = rows / nb, r = rows % nb). Runs are issued
// starting at run `rot % runs` (Refinement 5: a per-core rotation so the cores do not all hit the same DRAM bank at
// the same moment); the slot layout does not depend on the issue order.
template <typename Fn>
FORCE_INLINE void for_each_run(uint32_t rows, uint32_t nb, uint32_t rot, Fn&& fn) {
    const uint32_t runs = rows < nb ? rows : nb;
    const uint32_t q = rows / nb;
    const uint32_t r = rows - q * nb;
    uint32_t j = rot % runs;
    for (uint32_t n = 0; n < runs; ++n) {
        fn(j, j * q + (j < r ? j : r), q + (j < r ? 1 : 0));
        if (++j == runs) {
            j = 0;
        }
    }
}

// Reader: staging (`rows` aligned slots of `slot_bytes`, in staging order) -> dense rows at `dense`.
template <uint32_t row_bytes, uint32_t slot_bytes>
FORCE_INLINE void compact_block(uint32_t staging, uint32_t rows, uint32_t dense) {
    using G = RowGeom<row_bytes>;
    uint32_t i = 0;
    uint32_t src_slot = staging;
    if constexpr (G::word_rows) {
        auto* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dense);
        for (; i < rows; ++i) {
            const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_slot);
#pragma GCC unroll 8
            for (uint32_t x = 0; x < G::row_words; ++x) {
                d[x] = s[x];
            }
            d += G::row_words;
            src_slot += slot_bytes;
        }
    } else if constexpr (G::funnel) {
        auto* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dense);
        const uint32_t full = rows - rows % G::group_rows;
        for (; i < full; i += G::group_rows) {
            // Every slot offset of the group is a compile-time constant from src_slot.
            uint64_t acc = 0;
            uint32_t nbits = 0;
            uint32_t o = 0;
#pragma GCC unroll 16
            for (uint32_t g = 0; g < G::group_rows; ++g) {
                const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_slot + g * slot_bytes);
#pragma GCC unroll 16
                for (uint32_t x = 0; x < G::row_words; ++x) {
                    const uint32_t valid = (x + 1 < G::row_words) ? 4 : row_bytes - 4 * x;
                    uint32_t v = s[x];
                    if (valid < 4) {
                        v &= (1u << (8 * valid)) - 1;
                    }
                    acc |= static_cast<uint64_t>(v) << nbits;
                    nbits += 8 * valid;
                    if (nbits >= 32) {
                        d[o++] = static_cast<uint32_t>(acc);
                        acc >>= 32;
                        nbits -= 32;
                    }
                }
            }
            d += G::group_dense_words;
            src_slot += G::group_rows * slot_bytes;
        }
    }
    for (; i < rows; ++i) {
        copy_row<row_bytes>(src_slot, dense + i * row_bytes);
        src_slot += slot_bytes;
    }
}

// Writer: dense rows at `dense` -> staging (`rows` aligned slots of `slot_bytes`, in staging order).
template <uint32_t row_bytes, uint32_t slot_bytes>
FORCE_INLINE void expand_block(uint32_t dense, uint32_t staging, uint32_t rows) {
    using G = RowGeom<row_bytes>;
    uint32_t i = 0;
    uint32_t dst_slot = staging;
    if constexpr (G::word_rows) {
        const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(dense);
        for (; i < rows; ++i) {
            auto* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst_slot);
#pragma GCC unroll 8
            for (uint32_t x = 0; x < G::row_words; ++x) {
                d[x] = s[x];
            }
            s += G::row_words;
            dst_slot += slot_bytes;
        }
    } else if constexpr (G::funnel) {
        const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(dense);
        const uint32_t full = rows - rows % G::group_rows;
        for (; i < full; i += G::group_rows) {
            uint32_t in[G::group_dense_words + 1];
#pragma GCC unroll 16
            for (uint32_t x = 0; x < G::group_dense_words; ++x) {
                in[x] = s[x];
            }
            in[G::group_dense_words] = 0;
            // Bit position p of the group stream = word p/32, bit p%32 (compile-time after unrolling).
#pragma GCC unroll 16
            for (uint32_t g = 0; g < G::group_rows; ++g) {
                auto* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst_slot + g * slot_bytes);
#pragma GCC unroll 16
                for (uint32_t x = 0; x < G::row_words; ++x) {
                    const uint32_t p = g * row_bytes * 8 + x * 32;
                    const uint32_t wi = p / 32;
                    const uint32_t sh = p % 32;
                    d[x] = sh == 0 ? in[wi] : (in[wi] >> sh) | (in[wi + 1] << (32 - sh));
                }
            }
            s += G::group_dense_words;
            dst_slot += G::group_rows * slot_bytes;
        }
    }
    for (; i < rows; ++i) {
        copy_row<row_bytes>(dense + i * row_bytes, dst_slot);
        dst_slot += slot_bytes;
    }
}

// ---- Parallel movers (Perf 2, rm_faster_movers) ---------------------------------------------------------------
// Measured (F322, Blackhole 110 cores): the movers cost the op their per-block LATENCY in the reader -> compute ->
// writer chain, wherever they run (a busy-wait of the compaction's duration on NCRISC or on TRISC0 cost the same as
// the compaction; two blocks of reads in flight and deeper CBs did not hide it). So each block's compaction is split
// over NCRISC + the unpack and math TRISCs, and its expansion over BRISC + the pack TRISC (the TRISCs idle while the
// block is in a mover: compute is ~10 us of F317's 350). Part k of P takes a contiguous row range whose bounds are
// multiples of G (every part's dense start is word aligned); the last part takes the < G tail rows.
// Handshake: the DM kernel writes the block's (rows, src, dst) into the mailbox CB, then bumps a GO counter; each
// helper waits for GO == block sequence, moves its part, fences and sets its DONE counter; the DM kernel waits for
// every DONE before it pushes (reader) / pops (writer). Counters are the tiles_received stream registers of CB ids
// that no CB of the program uses: written by exactly one RISC each, zeroed by the TRISC firmware at every launch.
constexpr uint32_t kCompactParts = 3;  // NCRISC, TRISC0 (unpack), TRISC1 (math)
constexpr uint32_t kExpandParts = 2;   // BRISC, TRISC2 (pack)
constexpr uint32_t kSyncCompactGo = 8;
constexpr uint32_t kSyncCompactDone = 9;  // 9 .. 9 + kCompactParts - 2
constexpr uint32_t kSyncExpandGo = 12;
constexpr uint32_t kSyncExpandDone = 13;  // 13 .. 13 + kExpandParts - 2
constexpr uint32_t kMbCompact = 0;        // mailbox words: rows, staging, dense
constexpr uint32_t kMbExpand = 4;         // mailbox words: rows, dense, staging

FORCE_INLINE void sync_set(uint32_t id, uint32_t seq) { *get_cb_tiles_received_ptr(id) = seq; }
FORCE_INLINE void sync_wait(uint32_t id, uint32_t seq) {
    volatile uint32_t* r = get_cb_tiles_received_ptr(id);
    while (static_cast<uint16_t>(*r) != static_cast<uint16_t>(seq)) {
    }
}

template <uint32_t row_bytes, uint32_t P>
FORCE_INLINE uint32_t part_start(uint32_t k, uint32_t rows) {
    constexpr uint32_t G = RowGeom<row_bytes>::group_rows;
    return k >= P ? rows : ((rows / G) * k / P) * G;
}
template <uint32_t row_bytes, uint32_t slot_bytes, uint32_t P>
FORCE_INLINE void compact_part(uint32_t k, uint32_t staging, uint32_t rows, uint32_t dense) {
    const uint32_t a = part_start<row_bytes, P>(k, rows);
    const uint32_t b = part_start<row_bytes, P>(k + 1, rows);
    if (b > a) {
        compact_block<row_bytes, slot_bytes>(staging + a * slot_bytes, b - a, dense + a * row_bytes);
    }
}
template <uint32_t row_bytes, uint32_t slot_bytes, uint32_t P>
FORCE_INLINE void expand_part(uint32_t k, uint32_t dense, uint32_t staging, uint32_t rows) {
    const uint32_t a = part_start<row_bytes, P>(k, rows);
    const uint32_t b = part_start<row_bytes, P>(k + 1, rows);
    if (b > a) {
        expand_block<row_bytes, slot_bytes>(dense + a * row_bytes, staging + a * slot_bytes, b - a);
    }
}

// DM side of one block: post, move part 0, wait for the helpers.
template <uint32_t P, typename Fn>
FORCE_INLINE void lead_block(
    uint32_t mailbox,
    uint32_t mb,
    uint32_t go,
    uint32_t done,
    uint32_t seq,
    uint32_t rows,
    uint32_t a,
    uint32_t b,
    Fn&& part0) {
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox);
    m[mb + 0] = rows;
    m[mb + 1] = a;
    m[mb + 2] = b;
    asm volatile("fence" ::: "memory");
    sync_set(go, seq);
    part0();
    for (uint32_t k = 1; k < P; ++k) {
        sync_wait(done + k - 1, seq);
    }
}

// TRISC side of one block: wait, move part k, fence, done.
template <typename Fn>
FORCE_INLINE void help_block(uint32_t mailbox, uint32_t mb, uint32_t go, uint32_t done_id, uint32_t seq, Fn&& part) {
    sync_wait(go, seq);
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox);
    part(m[mb + 0], m[mb + 1], m[mb + 2]);
    asm volatile("fence" ::: "memory");
    sync_set(done_id, seq);
}

}  // namespace gen_rm

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared by every sparse-MLA kernel: the selection table, which S-block serves which chunk, the merge tree, and
// where a packed KV row sits in DRAM. Free of host-only and kernel-only dependencies.
//
// Selection table (uint32, row-major, one row per page, `TOPK` entries wide):
//   row 0      : [n_0 .. n_{U-1}]  number of valid ids of each user on THIS chip (0 .. TOPK)
//   row 1 + u  : the ids of user u: rows of this chip's slab of the user's KV slot, entries [0, n_u) valid
// Chunk c of user u is the list entries [c * CHUNK, (c + 1) * CHUNK) and is served by S-block (u + c) % GROUPS, so
// users with at most one chunk each run on different S-blocks at the same time.
#pragma once

#include <cstdint>

namespace sm {

constexpr uint32_t TILE_ROWS = 32;
#ifndef SM_ROWS
constexpr uint32_t MAX_USERS = 8;
#else
constexpr uint32_t MAX_USERS = 16;  // token rows; rows u and u + GROUPS queue on the same S-blocks
#endif
constexpr uint32_t MERGE_STEPS = 3;  // log2(GROUPS), GROUPS == 8

constexpr uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// First chunk of user u that S-block b serves; the following ones are GROUPS apart.
template <uint32_t GROUPS>
constexpr uint32_t first_chunk(uint32_t b, uint32_t u) {
    return (b + GROUPS - (u % GROUPS)) % GROUPS;
}

// f(u, c, valid_rows) for every chunk S-block b serves, users ascending, chunks ascending.
template <uint32_t USERS, uint32_t GROUPS, uint32_t CHUNK, typename F>
inline __attribute__((always_inline)) void for_each_chunk(const uint32_t* n, uint32_t b, F&& f) {
    for (uint32_t u = 0; u < USERS; ++u) {
        const uint32_t nch = ceil_div(n[u], CHUNK);
        for (uint32_t c = first_chunk<GROUPS>(b, u); c < nch; c += GROUPS) {
            const uint32_t left = n[u] - c * CHUNK;
            f(u, c, left < CHUNK ? left : CHUNK);
        }
    }
}

// Number of chunks S-block b serves for user u.
template <uint32_t GROUPS, uint32_t CHUNK>
constexpr uint32_t chunks_here(uint32_t n_u, uint32_t b, uint32_t u) {
    const uint32_t nch = ceil_div(n_u, CHUNK);
    const uint32_t first = first_chunk<GROUPS>(b, u);
    return first < nch ? (nch - first + GROUPS - 1) / GROUPS : 0;
}

// ---- converters of an S-block ----
// An S-block has NCONV row reader / converter cores; converter v takes the slabs v, v + NCONV, ... of every chunk
// of the S-block, so the slabs of a chunk are read and converted side by side.
template <uint32_t NCONV>
constexpr uint32_t own_slabs(uint32_t slabs, uint32_t v) {
    return slabs > v ? (slabs - v + NCONV - 1) / NCONV : 0;
}
constexpr uint32_t CTRL_END = 0xFFFFFFFFu;  // reader -> converter: no more chunks

// ---- which core am I ----
// The layout is fixed (layout.py sblocks): two halves of the worker grid starting at logical columns X0_LEFT and
// X0_RIGHT; in each half 4 S-blocks of 2 rows; column x0 holds the block's two reader / converter cores, columns
// x0 + 1 .. x0 + 4 its 8 attention cores (head group g at column x0 + 1 + g % 4, row 2 * (block % 4) + g / 4).
// Every core finds its role from its own logical position, so the kernels need no per-core runtime arguments
// (per-core arguments are written to each core separately at every launch).
struct Role {
    uint32_t block;
    uint32_t slot;  // converter index on a reader core, head group on an attention core
};
#if defined(KERNEL_BUILD)
template <uint32_t X0_LEFT, uint32_t X0_RIGHT>
inline __attribute__((always_inline)) Role role_from_position() {
    const uint32_t x = get_absolute_logical_x();
    const uint32_t y = get_absolute_logical_y();
    const bool right = x >= X0_RIGHT;
    const uint32_t x0 = right ? X0_RIGHT : X0_LEFT;
    return Role{(right ? 4u : 0u) + y / 2, x == x0 ? y % 2 : (x - x0 - 1) + 4 * (y % 2)};
}
#endif
// NoC coordinates, one entry of 4 words per S-block in the common runtime arguments:
// [reader 0 x, reader 0 y, attention group 0 x, attention group 0 y]. Reader v is at (x, y + v), attention group
// g at (x + g % 4, y + g / 4): the host checks that the device's coordinates are laid out this way.
constexpr uint32_t COORD_WORDS = 4;

// Any receive due on S-block b for any user? If not, the merge slots are not used at all.
template <uint32_t USERS, uint32_t GROUPS, uint32_t CHUNK>
constexpr bool any_receive(const uint32_t* n, uint32_t b);

// ---- merge tree of one user over the S-blocks that hold its chunks ----
// Relative index r = (b - u) mod GROUPS; active S-blocks are r < n_act = min(chunks, GROUPS). r = 0 is the root:
// the user's partial ends on S-block u. Step s merges r + 2^s into r for every r that is a multiple of 2^(s + 1).
template <uint32_t GROUPS>
constexpr uint32_t rel(uint32_t b, uint32_t u) {
    return first_chunk<GROUPS>(b, u);
}
template <uint32_t GROUPS, uint32_t CHUNK>
constexpr uint32_t active_blocks(uint32_t n_u) {
    const uint32_t nch = ceil_div(n_u, CHUNK);
    return nch < GROUPS ? nch : GROUPS;
}
// Does relative block r receive a partial at step s?
constexpr bool receives(uint32_t r, uint32_t n_act, uint32_t s) {
    return r < n_act && (r & ((2u << s) - 1)) == 0 && r + (1u << s) < n_act;
}
// The step at which relative block r (not the root, active) sends its partial: its lowest set bit.
constexpr uint32_t send_step(uint32_t r) {
    uint32_t s = 0;
    while (((r >> s) & 1u) == 0) {
        ++s;
    }
    return s;
}
constexpr uint32_t num_receives(uint32_t r, uint32_t n_act) {
    uint32_t k = 0;
    for (uint32_t s = 0; s < MERGE_STEPS; ++s) {
        k += receives(r, n_act, s) ? 1 : 0;
    }
    return k;
}

template <uint32_t USERS, uint32_t GROUPS, uint32_t CHUNK>
constexpr bool any_receive(const uint32_t* n, uint32_t b) {
    for (uint32_t u = 0; u < USERS; ++u) {
        if (num_receives(rel<GROUPS>(b, u), active_blocks<GROUPS, CHUNK>(n[u])) != 0) {
            return true;
        }
    }
    return false;
}

#ifdef SM_ROWS
// The receive slots of S-block b: the (user, step) pairs in which a merge partial is due there, users ascending,
// steps ascending (at most 7 per 8 users with 8 S-blocks: 3 + 1 + 2 + 1 over the relative indices 0, 2, 4, 6). ONE
// list for the three places that must agree on it: the io kernel publishes the slots in this order (publishable),
// the compute kernel consumes them in this order, and a sender numbers its partner's slot by it (slot).
// tests/test_due_slots.py compiles this header on the host and checks the three against each other.
template <uint32_t USERS, uint32_t GROUPS, uint32_t CHUNK>
struct DueList {
    uint8_t user[MAX_USERS * MERGE_STEPS];
    uint8_t step[MAX_USERS * MERGE_STEPS];
    uint32_t n = 0;

    DueList(const uint32_t* counts, uint32_t b) {
        for (uint32_t u = 0; u < USERS; ++u) {
            const uint32_t r = rel<GROUPS>(b, u);
            const uint32_t n_act = active_blocks<GROUPS, CHUNK>(counts[u]);
            for (uint32_t s = 0; s < MERGE_STEPS; ++s) {
                if (receives(r, n_act, s)) {
                    user[n] = static_cast<uint8_t>(u);
                    step[n] = static_cast<uint8_t>(s);
                    ++n;
                }
            }
        }
    }
    // The slot of (u, s); n when nothing is due in it.
    uint32_t slot(uint32_t u, uint32_t s) const {
        for (uint32_t k = 0; k < n; ++k) {
            if (user[k] == u && step[k] == s) {
                return k;
            }
        }
        return n;
    }
    // May slot k be published now? Its partial has arrived (bit `user` of the step's arrival word), or the io
    // kernel has given up waiting (the slot is then published as it is, so that the compute kernel ends).
    bool publishable(uint32_t k, const uint32_t* arrived, bool gave_up) const {
        return gave_up || ((arrived[step[k]] >> user[k]) & 1u) != 0;
    }
};
#endif

// Counts are handed to the compute kernels two per word (a count is at most TOPK < 65536).
constexpr uint32_t COUNT_WORDS = MAX_USERS / 2;

// ---- the RANGE form of a row's selection (SM_RANGES; op.py attend_program(ranges=)) ----
// A row attends to the newest positions [lo, top] of its conversation, lo = max(start, top + 1 - cap): top is the
// row's own position (the positions page the appends read), start the first position the layer has an entry for.
// The positions a chip holds of a conversation are a prefix-monotone stripe (fused/kv_store: 128 consecutive
// positions a chip a turn of 32 chips), so on a chip they are the stripe rows first .. first + n - 1.
constexpr uint32_t RANGE_BLOCK_LOG2 = 7;  // positions a chip holds a turn
constexpr uint32_t RANGE_CHIPS_LOG2 = 5;
constexpr uint32_t RANGE_IDLE = 1u << 27;  // a position from here on is an idle row (0xFFFFFFFF), as for the appends

// Stripe rows of chip `chip` that hold one of the positions [0, context).
constexpr uint32_t visible_rows(uint32_t context, uint32_t chip) {
    const uint32_t cycle_log2 = RANGE_BLOCK_LOG2 + RANGE_CHIPS_LOG2;
    const uint32_t in_cycle = context & ((1u << cycle_log2) - 1);
    const uint32_t begin = chip << RANGE_BLOCK_LOG2;
    const uint32_t block = 1u << RANGE_BLOCK_LOG2;
    const uint32_t in_block = in_cycle > begin ? (in_cycle - begin < block ? in_cycle - begin : block) : 0;
    return ((context >> cycle_log2) << RANGE_BLOCK_LOG2) + in_block;
}

struct Range {
    uint32_t first;  // the chip's first stripe row of the range
    uint32_t n;      // rows (at most cap)
};

constexpr Range row_range(uint32_t top, uint32_t start, uint32_t chip, uint32_t cap) {
    if (top >= RANGE_IDLE || start > top) {
        return Range{0, 0};
    }
    uint32_t lo = top + 1 > cap ? top + 1 - cap : 0;
    if (start > lo) {
        lo = start;
    }
    const uint32_t first = visible_rows(lo, chip);
    return Range{first, visible_rows(top + 1, chip) - first};
}

#ifdef SM_SOURCE
// ---- the SOURCE form of a row's selection (SM_SOURCE; op.py attend_program(source=)): a DFly2 draft row ----
// Token row u of a draft block (first position `start`, the row's own position `top`) reads, on this chip,
//   list(u) = table row 1 + src[u], entries [0, hist)          the source row's picks on this chip (a snapshot)
//          ++ stripe rows first .. first + own - 1              its block's positions start .. top (the range form)
// src[u] is the row of the preceding decode pass whose picks the block takes (the source page; SOURCE_NONE or any
// value that names no row of the table: no history). A chip's list holds at most `cap` entries; when the two parts
// do not fit, the history's tail is dropped (the table is best first) and the block's own rows are kept: `dropped`
// entries were cut. An idle row (top >= RANGE_IDLE) has nothing.
constexpr uint32_t SOURCE_NONE = 0xFFFFFFFFu;

struct SourceList {
    uint32_t hist;     // entries taken from the source row's table row
    uint32_t first;    // the chip's first stripe row of the block's own positions
    uint32_t own;      // rows of the block's own positions on this chip
    uint32_t dropped;  // history entries cut to keep the list within cap
};

constexpr SourceList source_list(
    uint32_t table_count, uint32_t src, uint32_t users, uint32_t top, uint32_t start, uint32_t chip, uint32_t cap) {
    if (top >= RANGE_IDLE) {
        return SourceList{0, 0, 0, 0};
    }
    const Range block = row_range(top, start, chip, cap);
    uint32_t hist = src < users ? (table_count > cap ? cap : table_count) : 0;
    uint32_t dropped = 0;
    if (hist + block.n > cap) {
        dropped = hist + block.n - cap;
        hist = cap - block.n;
    }
    return SourceList{hist, block.first, block.n, dropped};
}
#endif  // SM_SOURCE (only a draft layer's kernels compile it; tests/host_source.cpp defines it)

// ---- where a packed row is in DRAM ----
// The prefill stack's KV storage is [slots, 1, R, 656] fp8_e4m3 ROW_MAJOR, one row per page, pages padded to
// `stride` bytes, ND-sharded [1, 1, 32, 656] ROUND_ROBIN_1D over the chip's `BANKS` DRAM banks, slot-major
// (tensor_accessor.h get_bank_and_offset: shard = page / 32, bank = shard % BANKS, slot in bank = shard / BANKS).
// `page` = slot * R + row. Returns (bank, byte offset inside the tensor's allocation of that bank).
template <uint32_t BANKS, uint32_t SHARD_ROWS>
constexpr uint32_t kv_row_bank(uint32_t page) {
    return (page / SHARD_ROWS) % BANKS;
}
template <uint32_t BANKS, uint32_t SHARD_ROWS>
constexpr uint32_t kv_row_offset(uint32_t page, uint32_t stride) {
    return (((page / SHARD_ROWS) / BANKS) * SHARD_ROWS + page % SHARD_ROWS) * stride;
}

// Element offset of column 0 of `row` in a 32x32 tile (four 16x16 faces).
constexpr uint32_t tile_col0_offset(uint32_t row) { return (row / 16) * 2 * 256 + (row % 16) * 16; }

}  // namespace sm

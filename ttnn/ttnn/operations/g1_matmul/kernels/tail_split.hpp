// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Tail write split (Perf, tail_writes_both_nocs): split the LAST block's output write stream between the writer
// (BRISC / NoC1) and the reader (NCRISC / NoC0), which is idle once its K-walk is done.
// Scope: the LAST block-batch of the core's last block (Refinement 12). Its output is produced only after the
// reader's final K-block push, so the reader can always serve it; holding an EARLIER batch of a multi-batch
// block (block_batches > 1) for the reader deadlocks (output CB full -> compute stalls -> reader's input
// reserve never returns).
//
// The output CB keeps ONE consumer (the writer: cb_wait_front / cb_pop_front). Per batch of the tail the
// writer posts the batch's L1 address (mailbox) and a sequence number, issues its own share, flushes, then
// waits for the reader's `done` >= seq before popping (the reader's share has left L1). The reader, after
// its walk, waits for each post, issues its share on NoC0, flushes and publishes `done`. Both words are
// program semaphores (zero-initialized by dispatch), used as plain local L1 words.
//
// TAIL_SPLIT_MODE (define; absent = 0) / TAIL_NC_PCT:
//   0 off (baseline: the writer writes everything on NoC1)
//   1 column cut: the reader owns tiles n < blk_cols * TAIL_NC_PCT / 100 of every row, the writer the rest
//
// TAIL_SPLIT_ALL (define; absent = 0; Refinement 3, host OUT_SPLIT_ALL_BLOCKS): the split covers EVERY output batch
// of the walk, not only the last block's. A write-bound walk (PDL H pass: 17.8 MB of interleaved DRAM output) is
// limited by the NoC1 links into the banks' NoC1 endpoints; the reader's share goes out on NoC0 to the banks' NoC0
// endpoints (write-only floor 59.3 -> 49.4 us). The R12 deadlock (writer holds a batch for a reader blocked on an
// input reserve -> compute stalls) is avoided by the reader serving posts WHILE it waits for input space
// (reserve_serving), so it is legal only on walks whose reader blocks nowhere else (host predicate). Each post
// carries its own output region (TAIL_SEM_ROW / _COL / _DIM), so the reader needs no copy of the writer's walk.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef TAIL_SPLIT_MODE
#define TAIL_SPLIT_MODE 0
#endif
#ifndef TAIL_NC_PCT
#define TAIL_NC_PCT 50
#endif
// GM_TAIL_POLICY (Perf 1 of tournament 2, host TAIL_POLICY): the host's per-core tail policy for the bank-local
// split with a DRAM output -- the reader's tile count of every tail row, instead of TAIL_NC_PCT -- arrives as one
// runtime arg right after the output region args, on both RISCs. Each RISC keeps its own NoC's DRAM endpoints.
// Absent (0): TAIL_NC_PCT.
#ifndef GM_TAIL_POLICY
#define GM_TAIL_POLICY 0
#endif
#ifndef TAIL_SPLIT_ALL
#define TAIL_SPLIT_ALL 0
#endif

namespace tail_split {
constexpr uint32_t mode = TAIL_SPLIT_MODE;
constexpr bool active = mode != 0;
constexpr bool all_blocks = active && TAIL_SPLIT_ALL != 0;

// The per-core tail policy (GM_TAIL_POLICY), or the defaults.
struct Policy {
    uint32_t reader_tiles;  // GM_TAIL_POLICY: the reader's tiles of every tail row (else unused)
};

// Reads the policy's runtime arg at `arg` (advanced) under GM_TAIL_POLICY; else the default, nothing read.
FORCE_INLINE Policy read_policy(uint32_t& arg) {
    if constexpr (GM_TAIL_POLICY != 0) {
        return {get_arg_val<uint32_t>(arg++)};
    } else {
        return {0};
    }
}

// Does the reader (NCRISC) own tile n of a row of blk_cols valid tiles?
FORCE_INLINE bool reader_owns(uint32_t n, uint32_t blk_cols, const Policy& p) {
    if constexpr (mode == 1) {
        if constexpr (GM_TAIL_POLICY != 0) {
            return n < p.reader_tiles;
        } else {
            return n < (blk_cols * TAIL_NC_PCT) / 100;
        }
    } else {
        return false;
    }
}

// TAIL_SPLIT_ALL: does the reader own output page p? An even TAIL_NC_PCT % of the pages (a Bresenham pattern) over
// t = p + p / TAIL_BANKS + skew:
//   - the bank-round term gives every DRAM bank (page % banks) the same NoC0 share at any percentage. Unskewed, a
//     period sharing a factor with the bank count lands the reader's whole share on a few banks (H pass write-only:
//     25 % -> 2 of 8 banks 63.6 us, 50 % 65.0 us, 36 % (period 25) 46.0 us), and so does a column cut of a narrow
//     block (3 of 8 columns: 86.6 us);
//   - `skew` (core_skew, per core) staggers the cores: their regions start on rows / columns that are multiples of
//     the block, so with a period dividing that stride every core's reader would hit the same banks at the same
//     moment (full H pass at 25 %: 62.8 us vs 52.6 us at 30 %).
#ifndef TAIL_BANKS
#define TAIL_BANKS 1
#endif
FORCE_INLINE bool reader_owns_page(uint32_t p, uint32_t skew) {
    const uint32_t t = p + p / TAIL_BANKS + skew;
    return ((t + 1) * TAIL_NC_PCT) / 100 != (t * TAIL_NC_PCT) / 100;
}

// The core's skew: its region's index along each split axis (b0, then the row / column region of its extent), from
// the region args the writer and the reader both receive, so both RISCs compute the same ownership.
FORCE_INLINE uint32_t core_skew(uint32_t b0, uint32_t row0, uint32_t col0, uint32_t m_extent, uint32_t n_extent) {
    return b0 + row0 / (m_extent ? m_extent : 1) + col0 / (n_extent ? n_extent : 1);
}

FORCE_INLINE volatile tt_l1_ptr uint32_t* word(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// Writer side: publish batch `seq` (1-based) at L1 address `l1`.
FORCE_INLINE void post(uint32_t mbox_addr, uint32_t seq_addr, uint32_t l1, uint32_t seq) {
    *word(mbox_addr) = l1;
    *word(seq_addr) = seq;
}

// One posted output batch's region (TAIL_SPLIT_ALL): first output tile row, rows, first output column, columns.
struct Region {
    uint32_t trow;
    uint32_t rows;
    uint32_t col;
    uint32_t cols;
};

// Writer side (TAIL_SPLIT_ALL): publish the region, then the batch (the seq word last: the reader polls it).
FORCE_INLINE void post_region(uint32_t row_addr, uint32_t col_addr, uint32_t dim_addr, const Region& g) {
    *word(row_addr) = g.trow;
    *word(col_addr) = g.col;
    *word(dim_addr) = (g.rows << 16) | g.cols;
}

FORCE_INLINE Region read_region(uint32_t row_addr, uint32_t col_addr, uint32_t dim_addr) {
    invalidate_l1_cache();
    const uint32_t dim = *word(dim_addr);
    return {*word(row_addr), dim >> 16, *word(col_addr), dim & 0xFFFFu};
}

FORCE_INLINE void wait_at_least(uint32_t addr, uint32_t v) {
    do {
        invalidate_l1_cache();
    } while (*word(addr) < v);
}

FORCE_INLINE uint32_t read(uint32_t addr) {
    invalidate_l1_cache();
    return *word(addr);
}
}  // namespace tail_split

// Refinement 6 (PERF FOCUS 2, the PDL W pass): consecutive pages of an interleaved L1 tensor without a per-page bank
// division. The interleaved accessor computes page / NUM_L1_BANKS for every page; with a bank count that is not a
// power of two (Blackhole: 110) that is a software divide, ~36 RISC cycles of issue per tile on the W pass's A line
// reads and output writes. The walker divides once and then steps the bank (wrapping onto the next bank row), giving
// exactly the accessor's address: bank_base + (page / banks) * aligned_page + bank offset, at bank page % banks.
// Host defines: GM_A_L1_WALK (A interleaved in L1: the reader's plain A issue loop), GM_OUT_L1_WALK (output
// interleaved in L1: write_row). 0 = the accessor per page.
#ifndef GM_A_L1_WALK
#define GM_A_L1_WALK 0
#endif
#ifndef GM_OUT_L1_WALK
#define GM_OUT_L1_WALK 0
#endif
namespace gm_l1 {
struct PageWalk {
    uint32_t bank;
    uint32_t base;  // the bank-relative address of the current page (bank offset not yet added)
    uint32_t page_bytes;
    FORCE_INLINE PageWalk(uint32_t page, uint32_t base_addr, uint32_t aligned_page_bytes) :
        page_bytes(aligned_page_bytes) {
        const uint32_t row = page / NUM_L1_BANKS;
        bank = page - row * NUM_L1_BANKS;
        base = base_addr + row * aligned_page_bytes;
    }
    FORCE_INLINE uint64_t noc_addr(uint8_t noc = noc_index) const {
        return noc_address_backend::bank_address<false>(
            bank, base + interleaved_addr_gen::get_bank_offset<false>(bank), noc);
    }
    FORCE_INLINE void next() {
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            base += page_bytes;
        }
    }
};
}  // namespace gm_l1

namespace out_rows {
// Write `cols` consecutive block tiles of output tile row `trow` (batch * tensor_m_tiles + row), block column 0 at
// output column `col`, from L1 tiles packed `tile_bytes` apart at `l1`, through the output's TensorAccessor `acc`
// (`row_tiles` = output tiles per tile row). `owns(n)` selects the tiles this RISC writes (n = 0 .. cols-1); the
// others are skipped. `stride` (Refinement 15, the R1b bank-local stream): block column n lands at output column
// col + n * stride. Shared by the writer and the reader's tail share (one source of the output page map).
template <typename Acc, typename Owns>
FORCE_INLINE void write_row(
    const Acc& acc,
    uint32_t row_tiles,
    uint32_t tile_bytes,
    uint32_t l1,
    uint32_t trow,
    uint32_t col,
    uint32_t cols,
    Owns owns,
    uint32_t stride = 1) {
    const uint32_t page = trow * row_tiles + col;
#if GM_OUT_L1_WALK != 0
    if (stride == 1) {
        // (an interleaved L1 output: the accessor's addresses, one bank division per row)
        gm_l1::PageWalk w(page, acc.bank_base_address, acc.get_aligned_page_size());
        for (uint32_t n = 0; n < cols; ++n) {
            if (owns(n)) {
                noc_async_write(l1, w.noc_addr(), tile_bytes);
            }
            w.next();
            l1 += tile_bytes;
        }
        return;
    }
#endif
    for (uint32_t n = 0; n < cols; ++n) {
        if (owns(n)) {
            noc_async_write(l1, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
        l1 += tile_bytes;
    }
}
}  // namespace out_rows

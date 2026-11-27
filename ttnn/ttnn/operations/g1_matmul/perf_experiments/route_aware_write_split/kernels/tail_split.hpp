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
// ---- route_aware_write_split experiment (perf_experiments/route_aware_write_split) ----
// GM_RA_MODE 0: the op's uniform TAIL_NC_PCT Bresenham (baseline).
//            1: per-core share gradient -- the same Bresenham spread, at this core's own percentage
//               GM_RA_PCT[lin] (host table, lin = absolute logical y * GM_RA_GRID_X + x).
//            2: per-(core, bank) share -- page p of bank (p % TAIL_BANKS) owned by the reader at percentage
//               GM_RA_BPCT[lin * TAIL_BANKS + bank] (0 / 100 = a pure per-bank RISC choice, a mask), Bresenham over
//               the bank round p / TAIL_BANKS (+ skew, + bank * GM_RA_BSTAG to stagger banks).
// Both RISCs evaluate the same function from the same region args (core_skew loads the core's entry), so ownership
// stays a partition. Each RISC still writes through its OWN NoC's endpoints (the accessor's noc_index).
#ifndef GM_RA_MODE
#define GM_RA_MODE 0
#endif
#ifndef GM_RA_GRID_X
#define GM_RA_GRID_X 11
#endif
#ifndef GM_RA_BSTAG
#define GM_RA_BSTAG 0
#endif
// GM_RA_MODE 4: phase-aware -- while the reader still runs its K-walk (phase 0) the uniform Bresenham at
// GM_RA_P0_PCT; once its reads are done (phase 1, the reader raises TAIL_SEM_PHASE) the mode-2 per-bank table. The
// writer samples the phase once per post and publishes it with the post (TAIL_SEM_PPH), so both RISCs evaluate
// the same ownership for every batch.
#ifndef GM_RA_P0_PCT
#define GM_RA_P0_PCT TAIL_NC_PCT
#endif
inline uint32_t ra_phase = 0;
#if GM_RA_MODE == 1
inline uint32_t ra_pct = TAIL_NC_PCT;
#elif GM_RA_MODE == 2 || GM_RA_MODE == 4
inline uint32_t ra_bpct[TAIL_BANKS];
#endif
FORCE_INLINE void ra_init() {
#if GM_RA_MODE != 0
    const uint32_t lin = get_absolute_logical_y() * GM_RA_GRID_X + get_absolute_logical_x();
#endif
#if GM_RA_MODE == 1
    constexpr uint8_t table[] = GM_RA_PCT;
    ra_pct = table[lin];
#elif GM_RA_MODE == 2 || GM_RA_MODE == 4
    constexpr uint8_t table[] = GM_RA_BPCT;
    for (uint32_t b = 0; b < TAIL_BANKS; ++b) {
        ra_bpct[b] = table[lin * TAIL_BANKS + b];
    }
#endif
}
FORCE_INLINE bool reader_owns_page(uint32_t p, uint32_t skew) {
#if GM_RA_MODE == 4
    if (ra_phase == 0) {
        const uint32_t t0 = p + p / TAIL_BANKS + skew;
        return ((t0 + 1) * GM_RA_P0_PCT) / 100 != (t0 * GM_RA_P0_PCT) / 100;
    }
#endif
#if GM_RA_MODE == 2 || GM_RA_MODE == 4
    const uint32_t bank = p % TAIL_BANKS;
    const uint32_t pct = ra_bpct[bank];
    const uint32_t t = p / TAIL_BANKS + skew + bank * GM_RA_BSTAG;
    return ((t + 1) * pct) / 100 != (t * pct) / 100;
#else
#if GM_RA_MODE == 1
    const uint32_t pct = ra_pct;
#else
    constexpr uint32_t pct = TAIL_NC_PCT;
#endif
    const uint32_t t = p + p / TAIL_BANKS + skew;
    return ((t + 1) * pct) / 100 != (t * pct) / 100;
#endif
}

// The core's skew: its region's index along each split axis (b0, then the row / column region of its extent), from
// the region args the writer and the reader both receive, so both RISCs compute the same ownership.
FORCE_INLINE uint32_t core_skew(uint32_t b0, uint32_t row0, uint32_t col0, uint32_t m_extent, uint32_t n_extent) {
    ra_init();  // (route_aware_write_split: both RISCs call core_skew once before any ownership query)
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

// Perf tooling (Refinement 7: the R1f-local premise; host ABLATE_DEFINES only, never in a shipped plan). Under
// GM_PROBE_OWN_BANK every output tile a RISC writes is redirected to ONE DRAM bank class of its own: page
// cls + TAIL_BANKS_PROBE * (slot * GM_PROBE_SPAN + n). That is R1f-local's write pattern at the same bytes; the output
// is garbage. Class choice:
//   1: cls = core index % banks (balanced, no placement);
//   2: the bank whose endpoint on this RISC's NoC is nearest, rows first (unbalanced: one bank takes most cores);
//   3: GM_PROBE_TABLE / GM_PROBE_TABLE0 (writer / reader), host-solved balanced nearest-bank assignments indexed by
//      logical y * GM_PROBE_GRID_X + x (agent_logs/r7_premise.sh).
// Measured on the H pass, write-only (reads and math stubbed), Refinement 7: NoC1 only, per tile 61.6 us; mode 1
// 62.7, mode 3 55.1. Both NoCs (30 % reader share): per tile 46.2 us, mode 3 (each RISC its own nearest bank) 47.0
// (20 / 40 %: 49.8 / 47.4). Locality helps a one-NoC stream, but the two-NoC split already reaches the same floor.
#ifndef GM_PROBE_GRID_X
#define GM_PROBE_GRID_X 11  // logical grid columns (Blackhole p300c)
#endif
#ifndef GM_PROBE_SPAN
#define GM_PROBE_SPAN 256  // pages per (class, slot): the H pass's 256 output tiles per core
#endif
#ifdef GM_PROBE_OWN_BANK
namespace gm_probe {
inline uint32_t cls = 0;
inline uint32_t next = 0;
FORCE_INLINE void init(uint32_t banks, uint32_t span, bool reader = false) {
    const uint32_t lin = get_absolute_logical_y() * GM_PROBE_GRID_X + get_absolute_logical_x();
    uint32_t c = lin % banks;
#ifdef GM_PROBE_TABLE
    // 3: a host-solved balanced assignment (indexed by lin), each class's cores numbered by `slot` order.
    constexpr uint8_t table1[] = GM_PROBE_TABLE;
#ifdef GM_PROBE_TABLE0
    constexpr uint8_t table0[] = GM_PROBE_TABLE0;  // (the reader's / NoC0 share: its own balanced assignment)
#else
    constexpr uint8_t table0[] = GM_PROBE_TABLE;
#endif
    const uint8_t* table = reader ? table0 : table1;
    if constexpr (GM_PROBE_OWN_BANK == 3) {
        c = table[lin];
        uint32_t rank = 0;
        for (uint32_t i = 0; i < lin; ++i) {
            rank += table[i] == c;
        }
        cls = c;
        next = (rank % banks) * span;
        return;
    }
#endif
    if constexpr (GM_PROBE_OWN_BANK == 2) {
        uint32_t best = 0xFFFFFFFFu;
        for (uint32_t b = 0; b < banks; ++b) {
            const uint32_t xy = interleaved_addr_gen::get_noc_xy<true>(b, noc_index);
            const int32_t dx = int32_t(xy & 0x3F) - int32_t(my_x[noc_index]);
            const int32_t dy = int32_t((xy >> 6) & 0x3F) - int32_t(my_y[noc_index]);
            const uint32_t d = uint32_t(dy < 0 ? -dy : dy) * 64 + uint32_t(dx < 0 ? -dx : dx);
            if (d < best) {
                best = d;
                c = b;
            }
        }
    }
    cls = c;
    next = ((lin / banks) % banks) * span;
}
FORCE_INLINE uint32_t page(uint32_t banks) { return cls + banks * next++; }
}  // namespace gm_probe
#endif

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
#ifdef GM_PROBE_OWN_BANK
            noc_async_write(l1, acc.get_noc_addr(gm_probe::page(TAIL_BANKS_PROBE)), tile_bytes);
            l1 += tile_bytes;
            continue;
#endif
            noc_async_write(l1, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
        l1 += tile_bytes;
    }
}
}  // namespace out_rows

// ---- route_aware_write_split, GM_RA_MODE 3: adaptive two-ended claim of each posted batch ----
// Instead of a fixed page -> RISC map, both RISCs claim the posted batch's tiles at run time: the writer (NoC1) from
// the front of a rotated order, the reader (NoC0) from the back, until they meet. Each RISC publishes its claim
// frontier in its own L1 word (tagged with the post seq) BEFORE writing the claimed tile, and checks the other's
// frontier before claiming, so a RISC only stops on a tile the other has claimed: no tile is skipped; both may claim
// the meeting tile (an identical write of the same L1 tile to the same page, harmless). A RISC whose NoC back-pressures
// its issue (or that arrives late, e.g. the reader busy with its K-walk) simply claims fewer tiles: the split adapts
// per core to its route congestion. The order is rotated per (post, core) so the meeting point (and with it each
// RISC's bank set) moves across the 8 banks instead of pinning NoC1 to the low columns.
// Words: TAIL_SEM_WHI (writer frontier: tiles [0, whi) claimed), TAIL_SEM_RLO (reader: [rlo, total) claimed);
// value (seq & 0xFFFF) << 16 | frontier; a stale tag reads as "nothing claimed".
#ifndef GM_RA_ROT_A
#define GM_RA_ROT_A 5
#endif
#ifndef GM_RA_ROT_B
#define GM_RA_ROT_B 3
#endif
namespace ra_claim {
FORCE_INLINE uint32_t frontier(uint32_t addr, uint32_t tag, uint32_t none) {
    invalidate_l1_cache();
    const uint32_t v = *tail_split::word(addr);
    return (v & 0xFFFF0000u) == tag ? (v & 0xFFFFu) : none;
}
// Write this RISC's claims of region g (rows of `cols` tiles, row r at l1_base + r * row_l1); returns tiles written.
template <bool kReader, typename Acc>
FORCE_INLINE uint32_t walk(
    const Acc& acc,
    uint32_t row_tiles,
    uint32_t tile_bytes,
    uint32_t l1_base,
    uint32_t row_l1,
    const tail_split::Region& g,
    uint32_t stride,
    uint32_t seq,
    uint32_t skew,
    uint32_t mine,
    uint32_t theirs) {
    const uint32_t total = g.rows * g.cols;
    if (total == 0) {
        return 0;
    }
    const uint32_t tag = (seq & 0xFFFFu) << 16;
    const uint32_t rot = (seq * GM_RA_ROT_A + skew * GM_RA_ROT_B) % total;
    uint32_t done = 0;
    for (uint32_t k = 0; k < total; ++k) {
        const uint32_t pos = kReader ? total - 1 - k : k;
        if constexpr (kReader) {
            if (pos < frontier(theirs, tag, 0)) {
                break;
            }
            *tail_split::word(mine) = tag | pos;
        } else {
            if (pos >= frontier(theirs, tag, total)) {
                break;
            }
            *tail_split::word(mine) = tag | (pos + 1);
        }
        uint32_t t = pos + rot;
        t = t >= total ? t - total : t;
        const uint32_t r = t / g.cols;
        const uint32_t n = t - r * g.cols;
        noc_async_write(
            l1_base + r * row_l1 + n * tile_bytes,
            acc.get_noc_addr((g.trow + r) * row_tiles + g.col + n * stride),
            tile_bytes);
        ++done;
    }
    return done;
}
}  // namespace ra_claim

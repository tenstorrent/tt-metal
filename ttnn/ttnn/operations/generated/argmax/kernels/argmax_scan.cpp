// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// argmax along the last dimension, on the data-movement harts.
//
// One DM kernel with `scan_threads` threads per cluster.
//   ROWS       (segmented = 0) a unit is one row; thread t is the reader, the scanner and the writer of its own
//              contiguous range of units [unit_start[t], unit_start[t] + unit_count[t]) and writes the index of each
//              row it finishes.
//   SEGMENTED  (segmented = 1) a unit is one (row, segment) of `spr` segments per row; a cluster holds the
//              contiguous units [cl_start, cl_start + cl_count), one column span per row it touches (at most
//              MAX_ROWS rows). Where the read binds (CRT `deal`, the host's read_bound), its blocks are dealt at run
//              time inside the cluster: every span is cut into blocks numbered in (row, column) order, big blocks of
//              block_cols and, at the end of a long deal (4 big blocks a thread or more), a tail of small blocks of
//              small_cols, so no thread is left holding a big block when its siblings are done. Thread t takes blocks
//              t, T + t, ... (its first IN_DEPTH) without a claim, then claims the next index from the cluster's
//              counter (RISC-V fetch-and-add on its line of the shared state, seeded by thread 0, which raises
//              `local_arrived` to 1: "state ready"). A thread's blocks increase, so its blocks of one row come in
//              increasing column order and its own fold stays strict `>`. Otherwise (scanner-bound, or a short deal)
//              thread t streams unit cl_start + t, as a static split does. Two-level gather:
//              level 1, in the cluster, with no waiting: the cluster's DM harts share one coherent L2, so every thread
//                folds each row it touched into the row's shared pack with one atomic max (AMOMAXU.D of
//                pack_record(key, index): the larger key, then the lower index; exact whatever thread took
//                whatever block) and counts itself in; the thread that counts last stores the index of every row the
//                cluster holds whole (uncached stores, one NoC write to an address it took under its first reads) and
//                sends the cluster's straddle records;
//              level 2, across clusters, only for a row that straddles clusters: that thread sends one record
//                {key, index, tag, row} per such row (at most two) to the finalizer's compact landing slots
//                [gslot, gslot + n) (host-numbered in unit order, so sorted by (row, column)) and raises the
//                finalizer's `records_arrived`; the finalizer (thread 0 of the cluster holding unit 0) waits for
//                num_records of them, merges runs of equal row in slot order and writes those indices.
//   probe_ids (tests): ROWS writes the scanner id of each row; SEGMENTED the number of blocks folded into each row.
//
// Block schedule (per thread):  (SEGMENTED, read-bound: the first IN_DEPTH reads, from the host, before anything else)
// load_block -> scan_block -> emit_block_results, IN_DEPTH blocks in flight;
// then (SEGMENTED) fold + count, cluster store (the last to count), straddle merge + store (finalizer), release_noc.
//
// No kernel-library helper applies: the library's compute helpers act on tiles in DEST, and this op has no
// compute kernel (Quasar's NEOs have no index-carrying max). Every phase is raw NoC + scalar code. The gather
// is N -> 1 (records into one landing zone, counted on a semaphore); ttnn.Mcast / McastArgs is 1 -> N and
// covers no part of it.
//
// Comparison key: a bf16 word is sign-magnitude; key = sign ? -magnitude : magnitude, as int32.
// The key orders like the float value and maps -0.0 and +0.0 to the same key. A running best is replaced
// only on a strictly greater key, so the lowest index of a tie wins; the cluster's merge is the atomic max of
// pack_record (the larger key, then the lower index), the finalizer's walks segments in column order with the
// strict compare.
//
// Block path (per thread): two cursors, the read side IN_DEPTH blocks ahead of the scan side, walk the same unit
// sequence with adds and compares (one division at the thread's start; no `/` or `%` a block). A split piece's NoC
// address comes from the accessor once per piece; each of its column blocks is read from base + offset (a page of
// an interleaved tensor lies whole in one bank). Raw code: no kernel-library helper covers a DM-side block loop of
// raw NoC reads into scratchpad slots.
//
// DM cache: every slot the NoC fills is invalidated after its read barrier and before it is read (L2
// INVALIDATE64 a line; the CPU never writes an input slot, so nothing is flushed there), and every slot the CPU
// writes is flushed before a NoC write sources it (core_local_mem.h scoped_lock). Slots one thread writes with the CPU
// are aligned to and spaced by a cache line (`line_bytes`), so no flush writes back another thread's bytes.
//
// Transaction ids (all user ids, < 8): reads read_trid_base + slot, output writes write_trid_base + slot,
// records record_trid. The last statements hand the hart's sticky tag back as id 0.

#include <cstdint>

#include "api/alignment.h"
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/scratchpad.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace {

constexpr uint32_t T = get_arg(args::scan_threads);
constexpr uint32_t IN_DEPTH = get_arg(args::in_depth);
constexpr uint32_t OUT_DEPTH = get_arg(args::out_depth);
constexpr uint32_t READ_TRID = get_arg(args::read_trid_base);
constexpr uint32_t WRITE_TRID = get_arg(args::write_trid_base);
constexpr uint32_t RECORD_TRID = get_arg(args::record_trid);
constexpr uint32_t EB = get_arg(args::elem_bytes);
constexpr bool SEGMENTED = get_arg(args::segmented) != 0;
constexpr bool PROBE_IDS = get_arg(args::probe_ids) != 0;
constexpr uint32_t LINE = get_arg(args::line_bytes);
constexpr uint32_t RECORD_BYTES = get_arg(args::record_bytes);
constexpr uint32_t RECORD_WORDS = RECORD_BYTES / sizeof(uint32_t);

static_assert(EB == 2, "the scan handles bfloat16 only");
static_assert(RECORD_WORDS >= 4, "a record holds key, index, tag and blocks");
constexpr uint32_t MAX_ROWS = get_arg(args::max_rows);  // rows one SEGMENTED cluster touches, at most
static_assert(IN_DEPTH >= 1 && OUT_DEPTH >= 1);

FORCE_INLINE int32_t bf16_key(uint32_t bits) {
    const int32_t mag = static_cast<int32_t>(bits & 0x7FFFu);
    return (bits & 0x8000u) ? -mag : mag;
}

// The merge rule of the gather, its only home: a record (key, index) packs into one 64-bit unsigned word whose
// order is the rule, (key ^ 0x80000000) << 32 | ~index. The larger of two packs is the larger key and, on equal
// keys, the lower index (+0.0 and -0.0 have key 0). 0 is below every pack: an empty slot.
FORCE_INLINE uint64_t pack_record(int32_t key, uint32_t idx) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(key) ^ 0x80000000u) << 32) | static_cast<uint32_t>(~idx);
}
FORCE_INLINE int32_t record_key(uint64_t p) { return static_cast<int32_t>(static_cast<uint32_t>(p >> 32) ^ 0x80000000u); }
FORCE_INLINE uint32_t record_idx(uint64_t p) { return ~static_cast<uint32_t>(p); }

// Fold a pack into a slot the cluster's harts share (cached L1: the cluster's coherent L2 keeps it; an AMO on the
// uncached alias fails): AMOMAXU.D, ordered after this hart's older accesses and before its younger ones. Raw: no
// kernel-library helper does an atomic max, and GCC has no __atomic_fetch_max.
FORCE_INLINE void fold_record(uint64_t* slot, uint64_t p) {
    uint64_t old;
    __asm__ __volatile__("amomaxu.d.aqrl %0, %2, (%1)" : "=r"(old) : "r"(slot), "r"(p) : "memory");
    (void)old;
}

FORCE_INLINE uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Running (key, index) of one row piece.
struct Best {
    int32_t key;
    uint32_t idx;
};

// Exact fold of elements [a, e) at `p` (column col0 + i for element i) into `b`, replacing it only on a strictly
// greater key, so the lowest index of a tie stays. It compares raw bits, which orders exactly like the key:
//   best key < 0 (= -m): an element beats it iff its bits, unsigned, are < 0x8000 + m (a positive is < 0x8000);
//   best key >= 0:       an element beats it iff its bits, sign-extended as int16, are > the key (a negative is
//                        negative; a positive's bits are its magnitude, its key). The key only grows.
// The rare path of scan_piece (head, tail, and the groups its filter flags): out of line, so the filter loop
// keeps its registers.
__attribute__((noinline)) Best fold_exact(const uint16_t* p, uint32_t a, uint32_t e, uint32_t col0, Best b) {
    int32_t bk = b.key;
    uint32_t bi = b.idx;
    uint32_t i = a;
    if (bk < 0) {
        uint32_t thr = 0x8000u + static_cast<uint32_t>(-bk);
        for (; i < e; ++i) {
            const uint32_t u = p[i];
            if (u < thr) {
                bk = bf16_key(u);
                bi = col0 + i;
                if (bk >= 0) {
                    ++i;
                    break;
                }
                thr = 0x8000u + static_cast<uint32_t>(-bk);
            }
        }
    }
    const int16_t* s = reinterpret_cast<const int16_t*>(p);
    for (; i < e; ++i) {
        const int32_t v = s[i];
        if (v > bk) {
            bk = v;
            bi = col0 + i;
        }
    }
    return Best{bk, bi};
}

// Filtered scan: four bf16 lanes per 64-bit load, SCAN_G loads per group, one branch per group, taken only when
// some lane of the group may beat the running best; that group is then folded exactly (fold_exact). A lane is a
// raw bf16 word b = sign:15-bit magnitude, key(b) = sign ? -mag : mag (bf16_key).
//   best key >= 0:       b beats it iff sign == 0 and mag > bk. With c = 0x7FFF - bk per lane, t = w + c sets a
//                        lane's bit 15 iff mag (+ a carry from the lane below) > bk; the lane flag is t & ~w.
//   best key < 0 (= -m): b beats it iff sign == 0, or mag < m. With v = ~w, t = v + m per lane, which is
//                        (m * LANES - 1) - w as one 64-bit integer; the lane flag is t | v.
// A carry between lanes adds 1 to the next lane's sum, which can only set its flag (a false positive, at a tie
// with the best), never clear one: no element that beats the best goes unflagged, and every flagged group is
// folded with the exact compare. So the result, ties (lowest index), +-0 (equal) and NaN included, is the key
// compare's. Raw code: no kernel-library helper scans scalars on a DM hart.
constexpr uint32_t SCAN_G = 8;  // 64-bit words per group: 32 elements, one 64-B line
constexpr uint32_t SCAN_GE = 4 * SCAN_G;
constexpr uint64_t LANES = 0x0001000100010001ull;
constexpr uint64_t LANE_SIGNS = 0x8000800080008000ull;

// Fold `n` bf16 elements at `p` (2-B aligned), whose first element is column `col0`, into `best`. With `init`,
// the running pair starts from the first element, and the scan starts at that element too: it cannot replace itself
// (strict compare; a filter flag on it is a false positive the exact fold discards), so an aligned piece has no
// head fold and, being whole groups, no tail fold.
FORCE_INLINE void scan_piece(const uint16_t* p, uint32_t n, uint32_t col0, bool init, Best& best) {
    Best b = best;
    uint32_t j = 0;
    if (init) {
        b.key = bf16_key(p[0]);
        b.idx = col0;
    }
    {  // head: exact, up to an 8-B boundary
        const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 7u;
        uint32_t a = ((8u - mis) & 7u) >> 1;
        a = a < n ? a : n;
        if (a > 0) {
            b = fold_exact(p, 0, a, col0, b);
            j = a;
        }
    }
    const uint32_t j0 = j;
    const uint64_t* const q0 = reinterpret_cast<const uint64_t*>(p + j0);
    const uint64_t* const q_end = q0 + ((n - j0) / SCAN_GE) * SCAN_G;
    const uint64_t* q = q0;
    if (b.key < 0) {
        uint64_t d = static_cast<uint64_t>(static_cast<uint32_t>(-b.key)) * LANES - 1u;
        while (q < q_end) {
            uint64_t acc = 0;
#pragma GCC unroll 8
            for (uint32_t k = 0; k < SCAN_G; ++k) {
                const uint64_t w = q[k];
                acc |= (d - w) | ~w;
            }
            if (__builtin_expect((acc & LANE_SIGNS) != 0, 0)) {
                const uint32_t a = j0 + static_cast<uint32_t>(q - q0) * 4u;
                b = fold_exact(p, a, a + SCAN_GE, col0, b);
                if (b.key >= 0) {
                    q += SCAN_G;
                    break;
                }
                d = static_cast<uint64_t>(static_cast<uint32_t>(-b.key)) * LANES - 1u;
            }
            q += SCAN_G;
        }
    }
    if (q < q_end) {  // here b.key >= 0
        uint64_t c = static_cast<uint64_t>(static_cast<uint32_t>(0x7FFF - b.key)) * LANES;
        do {
            uint64_t acc = 0;
#pragma GCC unroll 8
            for (uint32_t k = 0; k < SCAN_G; ++k) {
                const uint64_t w = q[k];
                acc |= (w + c) & ~w;
            }
            if (__builtin_expect((acc & LANE_SIGNS) != 0, 0)) {
                const uint32_t a = j0 + static_cast<uint32_t>(q - q0) * 4u;
                b = fold_exact(p, a, a + SCAN_GE, col0, b);
                c = static_cast<uint64_t>(static_cast<uint32_t>(0x7FFF - b.key)) * LANES;
            }
            q += SCAN_G;
        } while (q < q_end);
    }
    j = j0 + static_cast<uint32_t>(q - q0) * 4u;  // tail: exact
    if (j < n) {
        b = fold_exact(p, j, n, col0, b);
    }
    best = b;
}

// Drop the DM caches' copies of the lines covering [addr, addr + bytes) (L2 INVALIDATE64, which also drops the L1 D$
// copy: the two are coherent), four lines an iteration. The NoC filled them; the CPU never wrote them, so there is
// nothing to flush. Fences: older accesses before, the drop complete before the scan's loads.
FORCE_INLINE void invalidate_lines(uint32_t addr, uint32_t bytes) {
    uintptr_t a = addr & ~static_cast<uintptr_t>(63);
    const uintptr_t e = static_cast<uintptr_t>(addr) + bytes;
    volatile uint64_t* const reg = reinterpret_cast<volatile uint64_t*>(L2_INVALIDATE_ADDR);
    __asm__ __volatile__("fence" ::: "memory");
    for (; a + 192 < e; a += 256) {
        *reg = a;
        *reg = a + 64;
        *reg = a + 128;
        *reg = a + 192;
    }
    for (; a < e; a += 64) {
        *reg = a;
    }
    __asm__ __volatile__("fence" ::: "memory");
}

// Walks one thread's units [us, us + uc) in order; division-free after construction.
struct Cursor {
    uint32_t i;       // units passed (relative to us)
    uint32_t row;     // the unit's row
    uint32_t seg;     // its segment within the row
    uint32_t col_lo;  // its first column
    uint32_t pcols;   // its width
    uint32_t c;       // next column within the piece (split pieces)
};

}  // namespace

void kernel_main() {
    // ---- the thread's first reads: issued before any other argument is read or any table is built, so the DRAM
    // serves from the kernel's first cycles and everything below runs under their latency. SEGMENTED where the read
    // binds (the host's CallPlan.deal): the host hands each thread its first IN_DEPTH blocks (first_blocks(), the same
    // blocks the deal below gives it), {row, col, n} each; n = 0 (every other call) leaves the read to the takes
    // below. ----
    const uint32_t t = get_my_thread_id();
    Noc noc;
    const uint8_t noc_id = noc.get_noc_id();
    const auto in_acc = TensorAccessor(tensor::input);
    Scratchpad<uint32_t> sp_blocks(scratch::sp_blocks);
    auto line_pad = [](const Scratchpad<uint32_t>& sp) {
        const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&sp[0]));
        return align(base, LINE) - base;
    };
    auto l1_addr = [](const Scratchpad<uint32_t>& sp, uint32_t off) {
        return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&sp[0])) + off;
    };
    // One tagged read, as noc.async_read<TXN_ID> issues it, from a raw NoC address.
    auto read = [noc_id](uint64_t src, uint32_t dst, uint32_t bytes, uint32_t trid) __attribute__((always_inline)) {
        noc_async_read_set_trid(trid, noc_id);
        while (noc_available_transactions(noc_id, trid) < ((NOC_MAX_TRANSACTION_ID_COUNT + 1) / 2)) {
        }
        noc_async_read(src, dst, bytes, noc_id);
    };
    const uint32_t block_bytes = get_arg(args::block_bytes);
    const uint32_t blocks_off = line_pad(sp_blocks) + t * IN_DEPTH * block_bytes;
    const uint32_t blocks_l1 = l1_addr(sp_blocks, blocks_off);  // slot 0 of this thread, absolute
    if constexpr (SEGMENTED) {
        const auto first = get_arg(args::first_blocks);
        for (uint32_t s = 0; s < IN_DEPTH; ++s) {
            const uint32_t e = 3 * (t * IN_DEPTH + s);
            const uint32_t n = first[e + 2];
            if (n != 0) {
                read(in_acc.get_noc_addr(first[e], first[e + 1] * EB, noc_id), blocks_l1 + s * block_bytes, n * EB, READ_TRID + s);
            }
        }
        __asm__ __volatile__("" ::: "memory");  // the reads go out before the loads below
    }

    // ---- arguments ----
    const uint32_t us = get_arg(args::unit_start)[t];
    const uint32_t uc = get_arg(args::unit_count)[t];
    const uint32_t is_finalizer = get_arg(args::is_finalizer);
    const uint32_t cluster_ordinal = get_arg(args::cluster_ordinal);
    const uint32_t cl_start = get_arg(args::cl_start);  // the cluster's first unit
    const uint32_t cl_count = get_arg(args::cl_count);  // its units
    const uint32_t gslot = get_arg(args::gslot);        // its first straddle record's slot at the finalizer

    const uint32_t tensor_w = get_arg(args::tensor_w);
    const uint32_t tensor_rows = get_arg(args::tensor_rows);
    const uint32_t spr = get_arg(args::spr);
    const uint32_t seg_cols = get_arg(args::seg_cols);
    const uint32_t block_cols = get_arg(args::block_cols);
    const uint32_t block_rows = get_arg(args::block_rows);
    const uint32_t row_pitch = get_arg(args::row_pitch);
    const uint32_t stage_bytes = get_arg(args::stage_bytes);
    const uint32_t out_rows_per_page = get_arg(args::out_rows_per_page);
    const uint32_t num_records = get_arg(args::num_records);  // straddle records the finalizer merges
    const uint32_t fin_x = get_arg(args::finalizer_noc_x);
    const uint32_t fin_y = get_arg(args::finalizer_noc_y);
    const uint32_t send_base = get_arg(args::send_base);
    const uint32_t send_stride = get_arg(args::send_stride);
    const uint32_t small_cols = get_arg(args::small_cols);  // SEGMENTED: the tail's block width (0: no tail)
    const uint32_t tail_small = get_arg(args::tail_small);  // SEGMENTED: small blocks ending a one-row deal

    const bool whole_pieces = block_cols >= seg_cols;
    const uint32_t scanner_id = cluster_ordinal * T + t;  // probe tag

    const auto out_acc = TensorAccessor(tensor::output);
    Scratchpad<uint32_t> sp_out(scratch::sp_out_stage);
    Scratchpad<uint32_t> sp_partials(scratch::sp_partials);

    const uint32_t stage_off = line_pad(sp_out) + t * OUT_DEPTH * stage_bytes;
    const uint32_t partials_off = line_pad(sp_partials);
    const uint32_t send_off = partials_off + send_base + t * send_stride;

    // Output: indices of rows [r0, r0 + n) staged at sp_out offset `src_off`; one write per output page.
    auto write_indices = [&](uint32_t src_off, uint32_t r0, uint32_t n, uint32_t trid) {
        while (n > 0) {
            const uint32_t page = r0 / out_rows_per_page;
            const uint32_t in_page = r0 % out_rows_per_page;
            const uint32_t m = (out_rows_per_page - in_page) < n ? (out_rows_per_page - in_page) : n;
            noc.async_write<NocOptions::TXN_ID>(
                sp_out,
                out_acc,
                m * sizeof(uint32_t),
                {.offset_bytes = src_off},
                {.page_id = page, .offset_bytes = in_page * static_cast<uint32_t>(sizeof(uint32_t))},
                {.trid = trid});
            src_off += m * sizeof(uint32_t);
            r0 += m;
            n -= m;
        }
    };

    Semaphore<> records_arrived(sem::records_arrived);  // the finalizer's: straddle records landed
    Semaphore<> local_arrived(sem::local_arrived);      // each cluster's own: level-1 records published

    // send_straddle: one record {key, index, tag, row} from the leader's send line to the finalizer's landing slot
    // g, then the finalizer's semaphore up. The write barrier orders the record before its count.
    auto send_straddle = [&](uint32_t g, int32_t key, uint32_t idx, uint32_t tag, uint32_t row) {
        noc.async_write_barrier<NocOptions::TXN_ID>({.trid = RECORD_TRID});  // send line free again
        {
            CoreLocalMem<uint32_t> rec(l1_addr(sp_partials, send_off));
            auto lock = rec.scoped_lock(RECORD_WORDS);  // flushed on release
            rec[0] = static_cast<uint32_t>(key);
            rec[1] = idx;
            rec[2] = tag;
            rec[3] = row;
        }
        noc.async_write<NocOptions::TXN_ID>(
            sp_partials,
            UnicastEndpoint{},
            RECORD_BYTES,
            {.offset_bytes = send_off},
            {.noc_x = fin_x, .noc_y = fin_y, .addr = l1_addr(sp_partials, partials_off + g * RECORD_BYTES)},
            {.trid = RECORD_TRID});
        noc.async_write_barrier<NocOptions::TXN_ID>({.trid = RECORD_TRID});  // landed before it is counted
        records_arrived.up(noc, fin_x, fin_y, 1);
    };

    if constexpr (!SEGMENTED) {
        // ---- ROWS: the block schedule of the file's header, on the thread's own units ----
        Cursor rd{0, 0, 0, 0, 0, 0};
        if (uc > 0) {
            rd.row = us / spr;
            rd.seg = us - rd.row * spr;
            rd.col_lo = rd.seg * seg_cols;
            rd.pcols = min_u(seg_cols, tensor_w - rd.col_lo);
        }
        Cursor sc = rd;
        auto advance = [spr, seg_cols, tensor_w](Cursor& c) __attribute__((always_inline)) {
            ++c.i;
            c.c = 0;
            if (++c.seg == spr) {
                c.seg = 0;
                ++c.row;
                c.col_lo = 0;
            } else {
                c.col_lo += seg_cols;
            }
            c.pcols = min_u(seg_cols, tensor_w - c.col_lo);
        };
        uint64_t rd_base = 0;  // NoC address of the read cursor's piece (split pieces)
        auto issue = [&](uint32_t s) __attribute__((always_inline)) {
            if (rd.i >= uc) {
                return;
            }
            const uint32_t dst = blocks_l1 + s * block_bytes;
            if (whole_pieces) {
                const uint32_t n = min_u(uc - rd.i, block_rows);
                for (uint32_t j = 0; j < n; ++j) {
                    read(in_acc.get_noc_addr(rd.row, rd.col_lo * EB, noc_id),
                         dst + j * row_pitch,
                         rd.pcols * EB,
                         READ_TRID + s);
                    advance(rd);
                }
            } else {
                if (rd.c == 0) {
                    rd_base = in_acc.get_noc_addr(rd.row, rd.col_lo * EB, noc_id);
                }
                const uint32_t n = min_u(rd.pcols - rd.c, block_cols);
                read(rd_base + rd.c * EB, dst, n * EB, READ_TRID + s);
                rd.c += n;
                if (rd.c >= rd.pcols) {
                    advance(rd);
                }
            }
        };
        for (uint32_t s = 0; s < IN_DEPTH; ++s) {
            issue(s);
        }
        Best running{0, 0};  // carried across the column blocks of a split piece
        uint32_t emits = 0;
        uint32_t s = 0;
        while (sc.i < uc) {
            const uint32_t slot_l1 = blocks_l1 + s * block_bytes;
            uint32_t n, ncols, span;
            if (whole_pieces) {
                n = min_u(uc - sc.i, block_rows);
                ncols = 0;
                span = n * row_pitch;
            } else {
                n = 1;
                ncols = min_u(sc.pcols - sc.c, block_cols);
                span = ncols * EB;
            }
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = READ_TRID + s});
            invalidate_lines(slot_l1, span);
            const uint16_t* slot_p = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(slot_l1));
            const uint32_t o = emits % OUT_DEPTH;
            const uint32_t o_off = stage_off + o * stage_bytes;
            uint32_t n_done = 0;
            uint32_t first_row = 0;
            noc.async_write_barrier<NocOptions::TXN_ID>({.trid = WRITE_TRID + o});  // staging slot free again
            {
                CoreLocalMem<uint32_t> stage(l1_addr(sp_out, o_off));
                auto out_lock = stage.scoped_lock(stage_bytes / sizeof(uint32_t));
                if (whole_pieces) {
                    first_row = sc.row;
                    for (uint32_t j = 0; j < n; ++j) {
                        scan_piece(slot_p + j * (row_pitch / EB), sc.pcols, sc.col_lo, true, running);
                        stage[n_done++] = PROBE_IDS ? scanner_id : running.idx;
                        advance(sc);
                    }
                } else {
                    const bool last = sc.c + ncols >= sc.pcols;
                    scan_piece(slot_p, ncols, sc.col_lo + sc.c, sc.c == 0, running);
                    if (last) {
                        first_row = sc.row;
                        stage[n_done++] = PROBE_IDS ? scanner_id : running.idx;
                        advance(sc);
                    } else {
                        sc.c += ncols;
                    }
                }
            }  // flushes the staging slot
            if (n_done > 0) {
                write_indices(o_off, first_row, n_done, WRITE_TRID + o);
                ++emits;
            }
            issue(s);  // the next block into the slot just scanned
            if (++s == IN_DEPTH) {
                s = 0;
            }
        }
    } else {
        static_assert(!SEGMENTED || OUT_DEPTH >= 2, "the finalizer stages straddle rows in thread 0's slot 1");
        // ---- the cluster's deal: rows [r_first, r_first + nrows), row j's columns [lo, hi), cut into blocks numbered in
        // (row, column) order: row j's blocks are fb[j] .. fb[j + 1] - 1, big blocks of block_cols from lo up to tl, then
        // (the cluster's last row only, and only in a long deal) a tail of small blocks of small_cols up to hi. Thread t
        // takes blocks t, T + t, ... (its first IN_DEPTH) without a claim, then claims the next index from the cluster's
        // counter: a thread's blocks increase, so its blocks of one row come in increasing column order. ----
        const uint32_t r_first = cl_start / spr;
        const uint32_t u_end = cl_start + cl_count;
        const uint32_t r_last = (u_end - 1) / spr;
        const uint32_t nrows = r_last - r_first + 1;  // <= MAX_ROWS (host)
        uint32_t lo[MAX_ROWS], hi[MAX_ROWS], tl[MAX_ROWS], fs[MAX_ROWS], fb[MAX_ROWS + 1];
        uint64_t base[MAX_ROWS];
        uint32_t nb_total = 0;
        for (uint32_t j = 0; j < nrows; ++j) {
            const uint32_t r = r_first + j;
            const uint32_t l = j == 0 ? (cl_start - r_first * spr) * seg_cols : 0;
            const uint32_t h = r == r_last ? min_u((u_end - r_last * spr) * seg_cols, tensor_w) : tensor_w;
            lo[j] = l;
            hi[j] = h;
            tl[j] = h;
            fb[j] = nb_total;
            nb_total += (h - l + block_cols - 1) / block_cols;
            base[j] = in_acc.get_noc_addr(r, 0, noc_id);
        }
        // A long deal (4 big blocks a thread or more) is dealt at run time and ends with the small tail. A short one is
        // not dealt: thread t (t < cl_count) streams its own unit cl_start + t in blocks of block_cols, as the op's
        // static split does (with a few blocks a thread, dealing only adds round trips).
        const bool dealt = get_arg(args::deal) != 0 && nb_total >= 4 * T;  // host: only where the read binds
        if (small_cols > 0 && dealt) {
            const uint32_t j = nrows - 1;
            const uint32_t span = hi[j] - lo[j];
            const uint32_t tail = small_cols * tail_small;
            tl[j] = lo[j] + (span > tail ? (span - tail) / block_cols * block_cols : 0);
            nb_total = fb[j] + (tl[j] - lo[j] + block_cols - 1) / block_cols;
        }
        for (uint32_t j = 0; j < nrows; ++j) {
            fs[j] = fb[j] + (tl[j] - lo[j] + block_cols - 1) / block_cols;
        }
        if (tl[nrows - 1] < hi[nrows - 1]) {
            nb_total += (hi[nrows - 1] - tl[nrows - 1] + small_cols - 1) / small_cols;
        }
        fb[nrows] = nb_total;

        // The cluster's shared state, three lines after the send lines of sp_partials, RISC-V AMOs only (coherent
        // through the cluster's shared L2): line 0 the packs best[MAX_ROWS] (one a local row) and the arrival count,
        // line 1 the probe tags, line 2 the claim counter. The leader zeroes it, seeds the counter with T * IN_DEPTH
        // (the blocks taken without a claim) and raises local_arrived to 1 ("state ready"); the others wait for that
        // before their first claim and before their fold. The thread that counts last puts it back to 0.
        static_assert(8 * MAX_ROWS + 4 <= LINE && 4 * MAX_ROWS <= LINE, "the shared state's lines");
        const uint32_t state_l1 = l1_addr(sp_partials, partials_off + send_base + T * send_stride);
        uint64_t* const g_best = reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(state_l1));
        uint32_t* const g_count = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(state_l1 + 8 * MAX_ROWS));
        uint32_t* const g_tag = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(state_l1 + LINE));
        uint32_t* const ctr = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(state_l1 + 2 * LINE));

        // take: block k of the cluster into slot s (sn[s] = 0, and no more claims, when k is past the deal)
        uint32_t sj[IN_DEPTH], scol[IN_DEPTH], sn[IN_DEPTH];
        bool dry = false;
        auto take = [&](uint32_t s, uint32_t k, bool issue) __attribute__((always_inline)) {
            if (k >= nb_total) {
                sn[s] = 0;
                dry = true;
                return;
            }
            uint32_t j = 0;
            while (k >= fb[j + 1]) {
                ++j;
            }
            uint32_t col, end, w;
            if (k < fs[j]) {
                col = lo[j] + (k - fb[j]) * block_cols;
                end = tl[j];
                w = block_cols;
            } else {
                col = tl[j] + (k - fs[j]) * small_cols;
                end = hi[j];
                w = small_cols;
            }
            const uint32_t n = min_u(w, end - col);
            sj[s] = j;
            scol[s] = col;
            sn[s] = n;
            if (issue) {
                read(base[j] + col * EB, blocks_l1 + s * block_bytes, n * EB, READ_TRID + s);
            }
        };
        // short deal: the thread's own unit (o_col .. o_end of row o_j)
        uint32_t o_col = 0, o_end = 0, o_j = 0;
        if (!dealt && t < cl_count) {
            const uint32_t g = cl_start + t;
            const uint32_t r = g / spr;
            o_col = (g - r * spr) * seg_cols;
            o_end = min_u(o_col + seg_cols, tensor_w);
            o_j = r - r_first;
        }
        auto claim = [&](uint32_t s, bool issue) __attribute__((always_inline)) {
            if (!dealt) {
                if (o_col >= o_end) {
                    sn[s] = 0;
                    return;
                }
                const uint32_t n = min_u(block_cols, o_end - o_col);
                sj[s] = o_j;
                scol[s] = o_col;
                sn[s] = n;
                if (issue) {
                    read(base[o_j] + o_col * EB, blocks_l1 + s * block_bytes, n * EB, READ_TRID + s);
                }
                o_col += n;
                return;
            }
            if (dry) {
                sn[s] = 0;
                return;
            }
            take(s, __atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED), issue);
        };

        Best rb[MAX_ROWS];
        uint32_t nbk[MAX_ROWS];  // blocks this thread folded into rb[j]
        for (uint32_t j = 0; j < MAX_ROWS; ++j) {
            rb[j] = Best{0, 0};
            nbk[j] = 0;
        }
        // the first IN_DEPTH blocks: those the host handed out (first_blocks: the same blocks) are read already, at the
        // top; the others are read here
        const auto first = get_arg(args::first_blocks);
        for (uint32_t s = 0; s < IN_DEPTH; ++s) {
            const bool issue = first[3 * (t * IN_DEPTH + s) + 2] == 0;
            if (!dealt) {
                claim(s, issue);
            } else if (dry) {
                sn[s] = 0;
            } else {
                take(s, s * T + t, issue);
            }
        }
        // ---- the gather's prologue, under the first reads ----
        if (t == 0) {
            for (uint32_t j = 0; j < nrows; ++j) {
                __atomic_store_n(&g_best[j], uint64_t{0}, __ATOMIC_RELAXED);
                if constexpr (PROBE_IDS) {
                    __atomic_store_n(&g_tag[j], 0u, __ATOMIC_RELAXED);
                }
            }
            __atomic_store_n(g_count, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(ctr, T * IN_DEPTH, __ATOMIC_RELAXED);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            local_arrived.set(1);
        }
        // Any thread can count last, so each takes now what the store needs: the rows the cluster holds whole
        // (contiguous), the NoC address of their output page when they lie in one, and no cached copy of the
        // staging lines it will store uncached.
        uint32_t full_lo = 0, n_full = 0;
        for (uint32_t j = 0; j < nrows; ++j) {
            if (lo[j] == 0 && hi[j] == tensor_w) {
                full_lo = n_full == 0 ? r_first + j : full_lo;
                ++n_full;
            }
        }
        uint64_t out_noc = 0;
        bool one_page = false;
        if (n_full > 0) {
            invalidate_lines(l1_addr(sp_out, stage_off + full_lo * 4u), n_full * 4u);
            const uint32_t page = full_lo / out_rows_per_page;
            if ((full_lo + n_full - 1) / out_rows_per_page == page) {
                one_page = true;
                out_noc = out_acc.get_noc_addr(page, (full_lo - page * out_rows_per_page) * 4u, noc_id);
            }
        }
        if (dealt && t != 0 && !dry) {
            local_arrived.wait(1);
        }
        // Takes and scans go in the same order, so the first empty slot ends the thread's deal.
        uint32_t s = 0;
        while (sn[s] != 0) {
            const uint32_t slot_l1 = blocks_l1 + s * block_bytes;
            const uint32_t n = sn[s];
            const uint32_t j = sj[s];
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = READ_TRID + s});
            invalidate_lines(slot_l1, n * EB);
            scan_piece(reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(slot_l1)), n, scol[s], nbk[j] == 0, rb[j]);
            ++nbk[j];
            claim(s, true);  // the next block into the slot just scanned
            if (++s == IN_DEPTH) {
                s = 0;
            }
        }

        // ---- the gather: no thread waits for another. Each folds its rows' records into the shared packs (atomic
        // max: exact whatever thread took whatever block) and counts itself in; the thread that counts last stores
        // the index of every row the cluster holds whole (uncached stores, one NoC write to the address taken in the
        // prologue) and sends one record a straddling row to the finalizer. ----
        if (t != 0) {
            local_arrived.wait(1);  // the state is zeroed (one uncached load: raised long ago)
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        for (uint32_t j = 0; j < nrows; ++j) {
            if (nbk[j] != 0) {
                fold_record(&g_best[j], pack_record(rb[j].key, rb[j].idx));
                if constexpr (PROBE_IDS) {
                    __atomic_fetch_add(&g_tag[j], nbk[j], __ATOMIC_RELAXED);
                }
            }
        }
        if (__atomic_fetch_add(g_count, 1u, __ATOMIC_ACQ_REL) == T - 1) {
            volatile uint32_t* const stage_unc = reinterpret_cast<volatile uint32_t*>(
                static_cast<uintptr_t>(MEM_L1_UNCACHED_BASE + l1_addr(sp_out, stage_off)));
            uint64_t sv[2] = {0, 0};
            uint32_t sr[2] = {0, 0}, stg[2] = {0, 0};
            uint32_t n_str = 0;
            for (uint32_t j = 0; j < nrows; ++j) {
                const uint32_t r = r_first + j;
                const uint64_t v = __atomic_load_n(&g_best[j], __ATOMIC_ACQUIRE);
                const uint32_t tg = PROBE_IDS ? __atomic_load_n(&g_tag[j], __ATOMIC_ACQUIRE) : 0u;
                if (r - full_lo < n_full) {
                    stage_unc[r] = PROBE_IDS ? tg : record_idx(v);
                } else {
                    sv[n_str] = v;
                    sr[n_str] = r;
                    stg[n_str] = tg;
                    ++n_str;
                }
            }
            if (n_full > 0) {
                __asm__ __volatile__("fence" ::: "memory");  // the stores reach L1 before the NoC reads them
                if (one_page) {
                    noc_async_write_one_packet_with_trid(
                        l1_addr(sp_out, stage_off + full_lo * 4u), out_noc, n_full * 4u, WRITE_TRID, write_cmd_buf, noc_id);
                } else {
                    write_indices(stage_off + full_lo * 4u, full_lo, n_full, WRITE_TRID);
                }
            }
            for (uint32_t k = 0; k < n_str; ++k) {
                send_straddle(gslot + k, record_key(sv[k]), record_idx(sv[k]), stg[k], sr[k]);
            }
            flush_l2_cache_range(state_l1, 3 * LINE);  // no dirty copy of the shared state outlives the program
            local_arrived.set(0);                      // ready for the next run of this program
        }

        if (t == 0) {
            // finalizer: the straddle records, in slot order = (row, column) order; a run of equal row is one row
            if (is_finalizer && num_records > 0) {
                records_arrived.wait(num_records);
                records_arrived.set(0);  // ready for the next run of this program
                const uint32_t o2_off = stage_off + stage_bytes;  // thread 0's second staging slot
                CoreLocalMem<uint32_t> zone(l1_addr(sp_partials, partials_off));
                {
                    auto zone_lock = zone.scoped_lock(num_records * RECORD_WORDS);
                    CoreLocalMem<uint32_t> stage(l1_addr(sp_out, o2_off));
                    auto out_lock = stage.scoped_lock(stage_bytes / sizeof(uint32_t));
                    for (uint32_t i = 0; i < num_records;) {
                        const uint32_t row = zone[i * RECORD_WORDS + 3];
                        int32_t bk = static_cast<int32_t>(zone[i * RECORD_WORDS]);
                        uint32_t bi = zone[i * RECORD_WORDS + 1];
                        uint32_t tg = zone[i * RECORD_WORDS + 2];
                        for (++i; i < num_records && zone[i * RECORD_WORDS + 3] == row; ++i) {
                            const int32_t k = static_cast<int32_t>(zone[i * RECORD_WORDS]);
                            if (k > bk) {
                                bk = k;
                                bi = zone[i * RECORD_WORDS + 1];
                            }
                            tg += zone[i * RECORD_WORDS + 2];
                        }
                        stage[row] = PROBE_IDS ? tg : bi;
                    }
                }  // flushes the staged indices; the zone's lines stay valid in this hart's cache
                // one write per run of consecutive rows
                uint32_t run_lo = 0, run_n = 0, prev = 0;
                for (uint32_t i = 0; i < num_records; ++i) {
                    const uint32_t row = zone[i * RECORD_WORDS + 3];
                    if (run_n > 0 && row == prev) {
                        continue;
                    }
                    if (run_n > 0 && row == prev + 1) {
                        ++run_n;
                    } else {
                        if (run_n > 0) {
                            write_indices(o2_off + run_lo * 4u, run_lo, run_n, WRITE_TRID + 1);
                        }
                        run_lo = row;
                        run_n = 1;
                    }
                    prev = row;
                }
                write_indices(o2_off + run_lo * 4u, run_lo, run_n, WRITE_TRID + 1);
            }
        }
    }

    // ---- release_noc ----
    for (uint32_t o = 0; o < OUT_DEPTH; ++o) {
        noc.async_write_barrier<NocOptions::TXN_ID>({.trid = WRITE_TRID + o});
    }
    noc.async_write_barrier<NocOptions::TXN_ID>({.trid = RECORD_TRID});
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}

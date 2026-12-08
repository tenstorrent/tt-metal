// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort dataflow pieces shared by the tile-row writer (aten_sort_writer.cpp) and the long-line writer
// (aten_sort_long_writer.cpp): the NaN payload patcher (nan_patch) and the zeroing of a page's padding rows.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "ckernel.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

#include "aten_sort_common.h"

namespace aten_sort {

// Restores x's word for a value word holding CANON_NAN (the canonical key of every NaN): one 64-B face-row read of x
// per patch into NAN_FETCH_SLOTS 64-B-aligned scratch slots, one barrier per batch.
template <typename XAcc, uint32_t NAN_FETCH_SLOTS>
struct NanPatcher {
    const XAcc& x_acc;
    uint32_t slots_base;  // 64-B aligned L1 base of the fetch slots
    uint32_t pending = 0;
    volatile tt_l1_ptr uint32_t* dst_word[NAN_FETCH_SLOTS];
    uint32_t src_word[NAN_FETCH_SLOTS];

    void flush() {
        if (pending == 0) {
            return;
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < pending; ++i) {
            *dst_word[i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_base)[src_word[i]];
        }
        pending = 0;
    }

    // A value word holds a NaN placeholder: fetch x's word at element (r, c) of x page x_page.
    void patch_at(volatile tt_l1_ptr uint32_t* value_word, uint32_t x_page, uint32_t r, uint32_t c) {
        if (pending == NAN_FETCH_SLOTS) {
            flush();
        }
        const uint32_t face_row_offset_bytes = tile_word_offset(r, c - c % FACE_DIM) * sizeof(uint32_t);
        const uint32_t slot_addr = slots_base + pending * FACE_ROW_BYTES;
        noc_async_read(x_acc.get_noc_addr(x_page, face_row_offset_bytes), slot_addr, FACE_ROW_BYTES);
        dst_word[pending] = value_word;
        src_word[pending] = pending * FACE_ROW_WORDS + c % FACE_DIM;
        ++pending;
    }

    // Value word of line r (a tile row along the last dim) holds a NaN placeholder: fetch x's word at (r, index).
    void patch(volatile tt_l1_ptr uint32_t* value_word, uint32_t x_row_first_page, uint32_t r, uint32_t index) {
        patch_at(value_word, x_row_first_page + index / TILE_DIM, r, index % TILE_DIM);
    }
};

// ---- long lines (long_line_sort, long_line_topk) ----

// bfloat16 values on the long paths (Refinement 7): the dense tiles and the output blocks stay 32-bit (float32 words,
// w16 << 16); the readers widen x's rows once landed and the writers narrow each output row before its write.

// In place: the high halves of words p[0 .. n) (n even) -> n bfloat16 words at p's start (ascending: word j is written
// after words 2j, 2j + 1 >= j were read).
inline void narrow_to_bf16(volatile tt_l1_ptr uint32_t* p, uint32_t n) {
    for (uint32_t j = 0; j < n / 2; ++j) {
        const uint32_t lo = p[2 * j] >> 16;
        const uint32_t hi = p[2 * j + 1] & 0xFFFF0000u;
        p[j] = hi | lo;
    }
}

// In place: the 16 bfloat16 words of a source face row, landed in the first (high_half false) or second 32 B of a 64-B
// face-row slot of a 32-bit tile -> the slot's 16 float32 words (w16 << 16). Descending from the slot's start /
// ascending from its second half, so no word is overwritten before it was read.
inline void widen_bf16_slot(volatile tt_l1_ptr uint32_t* slot, bool high_half) {
    if (high_half) {
        for (uint32_t j = 0; j < FACE_ROW_WORDS / 2; ++j) {
            const uint32_t w = slot[FACE_ROW_WORDS / 2 + j];
            slot[2 * j] = w << 16;
            slot[2 * j + 1] = w & 0xFFFF0000u;
        }
    } else {
        for (uint32_t j = FACE_ROW_WORDS / 2; j-- > 0;) {
            const uint32_t w = slot[j];
            slot[2 * j + 1] = w & 0xFFFF0000u;
            slot[2 * j] = w << 16;
        }
    }
}

// Dense valid-row reads of one slab (2 dense tiles = 64 source tiles) of a core's slice, issued without a barrier:
// source tile first_tile + 32 u + R (u = 0, 1; tiles >= end_tile are left unread: their positions are sentinels in
// canonicalize_dense_slab) -> row R of dense tile u at slab_l1. The valid row of each source tile is two face rows
// (src_row_off: row r's byte offset in face 0 / 2): half 0 = columns 0..15 (face 0 / 2), half 1 = columns 16..31 (face
// 1 / 3). [half_begin, half_end) selects which (both on one RISC, or one per RISC on its own NoC: long_line_topk's
// split reads, Refinement 6), [u_begin, u_end) which dense tiles of the slab. The reads go out on the calling kernel's
// NoC. ELEM_BYTES: x's element size. The dense tiles are always 32-bit: a bfloat16 face row (32 B) lands in the half of
// its 64-B dense slot that keeps the DRAM read alignment (src and dst equal mod 64: the second half for an odd source
// row), and widen_dense_rows turns it into float32 words in place once landed (Refinement 7).
template <uint32_t ELEM_BYTES = 4, typename XAcc>
inline void read_dense_rows(
    const XAcc& x_acc,
    uint32_t slab_l1,
    uint32_t row_first_page,
    uint32_t src_row_off,
    uint32_t first_tile,
    uint32_t end_tile,
    uint32_t half_begin,
    uint32_t half_end,
    uint32_t u_begin = 0,
    uint32_t u_end = 2) {
    constexpr uint32_t TILE_BYTES = TILE_DIM * TILE_DIM * sizeof(uint32_t);
    constexpr uint32_t SRC_FACE_BYTES = FACE_WORDS * ELEM_BYTES;
    constexpr uint32_t SRC_ROW_BYTES = FACE_DIM * ELEM_BYTES;
    const uint32_t dst_phase = src_row_off % FACE_ROW_BYTES;  // 0 for 32-bit x
    for (uint32_t u = u_begin; u < u_end; ++u) {
        for (uint32_t row = 0; row < TILE_DIM; ++row) {
            const uint32_t t = first_tile + TILE_DIM * u + row;
            if (t >= end_tile) {
                return;
            }
            const uint32_t dst = slab_l1 + u * TILE_BYTES + tile_word_offset(row, 0) * sizeof(uint32_t) + dst_phase;
            const uint64_t src = x_acc.get_noc_addr(row_first_page + t, src_row_off);
            for (uint32_t h = half_begin; h < half_end; ++h) {
                noc_async_read(src + h * SRC_FACE_BYTES, dst + h * FACE_BYTES, SRC_ROW_BYTES);
            }
        }
    }
}

// bfloat16 x: the rows read_dense_rows landed in dense tiles [u_begin, u_end) (both halves) -> float32 words in place,
// in L1 before the caller pushes them to compute.
inline void widen_dense_rows(
    uint32_t slab_l1, uint32_t src_row_off, uint32_t first_tile, uint32_t end_tile, uint32_t u_begin, uint32_t u_end) {
    constexpr uint32_t TILE_BYTES = TILE_DIM * TILE_DIM * sizeof(uint32_t);
    const bool high_half = (src_row_off % FACE_ROW_BYTES) != 0;
    invalidate_l1_cache();  // the rows were written by the NoC
    volatile tt_l1_ptr uint32_t* last = nullptr;
    for (uint32_t u = u_begin; u < u_end; ++u) {
        for (uint32_t row = 0; row < TILE_DIM && first_tile + TILE_DIM * u + row < end_tile; ++row) {
            const uint32_t dst = slab_l1 + u * TILE_BYTES + tile_word_offset(row, 0) * sizeof(uint32_t);
            for (uint32_t h = 0; h < 2; ++h) {
                last = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + h * FACE_BYTES);
                widen_bf16_slot(last, high_half);
            }
        }
    }
    if (last != nullptr) {
        (void)ckernel::load_blocking(last + FACE_ROW_WORDS - 1);  // the RISC stores landed
    }
}

// One RISC's half of a slab's valid rows (long_line_topk split reads, Refinement 6), each dense tile's reads tagged
// with its own transaction id so it can be handed on (done(u)) the moment it landed while the next is in flight.
template <uint32_t ELEM_BYTES = 4, typename XAcc, typename Done>
inline void read_half_slab_by_tile(
    const XAcc& x_acc,
    uint32_t slab_l1,
    uint32_t row_first_page,
    uint32_t src_row_off,
    uint32_t first_tile,
    uint32_t end_tile,
    uint32_t half,
    Done done) {
    constexpr uint32_t DENSE_TILES = 2;  // one slab (the compute's SLAB_TILES)
    const Noc noc;
    for (uint32_t u = 0; u < DENSE_TILES; ++u) {
        dataflow_kernel_lib::set_read_trid(noc, u + 1);
        read_dense_rows<ELEM_BYTES>(
            x_acc, slab_l1, row_first_page, src_row_off, first_tile, end_tile, half, half + 1, u, u + 1);
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // later reads on this RISC go untagged
    for (uint32_t u = 0; u < DENSE_TILES; ++u) {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, u + 1);
        done(u);
    }
}

// Dense valid-row load of one slab into cb_x_tiles (both halves on this RISC; bfloat16 x widened before the push).
template <uint32_t ELEM_BYTES = 4, typename XAcc>
inline void load_dense_slab(
    const XAcc& x_acc,
    uint32_t cb_x_tiles,
    uint32_t row_first_page,
    uint32_t src_row_off,
    uint32_t first_tile,
    uint32_t end_tile) {
    constexpr uint32_t DENSE_TILES = 2;
    cb_reserve_back(cb_x_tiles, DENSE_TILES);
    const uint32_t slab_l1 = get_write_ptr(cb_x_tiles);
    read_dense_rows<ELEM_BYTES>(x_acc, slab_l1, row_first_page, src_row_off, first_tile, end_tile, 0, 2);
    noc_async_read_barrier();
    if constexpr (ELEM_BYTES == 2) {
        widen_dense_rows(slab_l1, src_row_off, first_tile, end_tile, 0, DENSE_TILES);
    }
    cb_push_back(cb_x_tiles, DENSE_TILES);
}

// ---- long_line_sort (Refinement 2; Refinement 8: shared by the reader and the writer's RISC, which takes half the
// splitter searches and the positions' bucket pulls) ----

// Word offset of rank j in a block of T tiles sorted as ONE sequence by aten_sort_compute block_sort (column-major
// ranks, transposed out): tile (j % 32 T) / 32, row j / 32 T, column j % 32.
template <uint32_t T>
inline uint32_t block_rank_word(uint32_t j) {
    constexpr uint32_t LINE = TILE_DIM * T;
    return ((j % LINE) / TILE_DIM) * (TILE_DIM * TILE_DIM) + tile_word_offset(j / LINE, j % TILE_DIM);
}

// Perf 2 (hftopp_exchange): the splitter lower bounds, two-level and branch-light, on the rank-linear run copy (below).
// Raw-RISC rationale (no helper covers a RISC search of an L1 run): the old gallop + bisection probed ~8 dependent L1
// words per splitter, each with ~15 ALU ops of rank -> word arithmetic and two mispredicted branches. Here:
//   1. index: the key order of the first pair of every face row (16 consecutive ranks, contiguous in L1) -> the
//      calling RISC's local memory (ceil(m / 16) streaming loads, no dependency between them);
//   2. per splitter, the row: walk the index forward from the previous splitter's row (local words; the position word
//      is read from L1 only on a key tie): g = the face rows whose first pair precedes the splitter;
//   3. in the row: a branch-free 4-step bisection over its 15 other words (contiguous: word = row base + i), the key
//      order computed without a branch (sign mask), the position read only on a key tie.
// Order word of a canonical key without a branch: ~key for a negative key, key | SIGN otherwise.
template <bool DESCENDING>
inline uint32_t key_order_bl(uint32_t key) {
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(key) >> 31) | SIGN_BIT;
    const uint32_t u = key ^ mask;
    return DESCENDING ? ~u : u;
}

// Perf 2 (hftopp_exchange): the run restaged rank-linear (rank j at word j of a keys / positions copy) by local NoC reads
// of its face rows while the reader waits for the sample pool (idle ~20 us), so the search addresses ranks directly
// and every bucket piece is ONE read per array (the block layout splits a piece at every 16-rank face row: ~1.7 reads
// per piece per array). Issued without a barrier on the calling RISC's NoC; ranks [0, 16 ceil(m / 16)).
template <uint32_t T>
inline void linearize_run(uint32_t run_l1, uint32_t lin_l1, uint32_t m) {
    const uint32_t rows = (m + FACE_DIM - 1) / FACE_DIM;
    noc_async_read_set_state(get_noc_addr(run_l1));
    for (uint32_t f = 0; f < rows; ++f) {
        noc_async_read_with_state(
            run_l1 + block_rank_word<T>(FACE_DIM * f) * sizeof(uint32_t), lin_l1 + f * FACE_ROW_BYTES, FACE_ROW_BYTES);
    }
}

template <bool DESCENDING>
inline void build_row_index_lin(uint32_t lin_keys, uint32_t m, uint32_t* idx) {
    volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lin_keys);
    const uint32_t rows = (m + FACE_DIM - 1) / FACE_DIM;
    for (uint32_t f = 0; f < rows; ++f) {
        idx[f] = key_order_bl<DESCENDING>(keys[FACE_DIM * f]);
    }
}

template <bool DESCENDING>
inline void splitter_bounds_lin(
    uint32_t lin_keys,
    uint32_t lin_pos,
    uint32_t m,
    uint32_t split_keys,
    uint32_t split_pos,
    uint32_t b_begin,
    uint32_t b_end,
    uint32_t row,
    const uint32_t* idx) {
    volatile tt_l1_ptr uint32_t* keys = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lin_keys);
    volatile tt_l1_ptr uint32_t* pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lin_pos);
    volatile tt_l1_ptr uint32_t* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(split_keys);
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(split_pos);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row);
    const uint32_t rows = (m + FACE_DIM - 1) / FACE_DIM;
    uint32_t g = 0;
    for (uint32_t b = b_begin; b < b_end; ++b) {
        const uint32_t su = key_order_bl<DESCENDING>(sk[b - 1]);
        const uint32_t spos = sp[b - 1];
        for (; g < rows; ++g) {
            const uint32_t u = idx[g];
            if (u > su || (u == su && pos[FACE_DIM * g] >= spos)) {
                break;
            }
        }
        uint32_t bound = 0;
        if (g > 0) {
            const uint32_t base = FACE_DIM * (g - 1);
            uint32_t c = 1;
            for (uint32_t s = FACE_DIM / 2; s > 0; s >>= 1) {
                const uint32_t i = base + c + s - 1;
                const uint32_t u = key_order_bl<DESCENDING>(keys[i]);
                uint32_t lt = u < su;
                if (u == su) {
                    lt = pos[i] < spos;
                }
                c += s & (0u - lt);
            }
            bound = base + c;
        }
        out[b] = bound;
    }
}

// One piece from a rank-linear run copy: one read per array (any length), stateful.
inline void pull_pair_lin(
    uint32_t xy,
    uint32_t lo,
    uint32_t hi,
    uint32_t dst,
    uint32_t lin_keys,
    uint32_t lin_pos,
    uint32_t land_keys,
    uint32_t land_pos) {
    const uint32_t len = (hi - lo) * sizeof(uint32_t);
    noc_async_read_set_state(get_noc_addr(xy & 0xFFFF, xy >> 16, 0));
    noc_async_read_with_state(lin_keys + lo * sizeof(uint32_t), land_keys + dst * sizeof(uint32_t), len);
    noc_async_read_with_state(lin_pos + lo * sizeof(uint32_t), land_pos + dst * sizeof(uint32_t), len);
}

inline void pull_one_lin(uint32_t xy, uint32_t lo, uint32_t hi, uint32_t dst, uint32_t lin_l1, uint32_t land_l1) {
    noc_async_read_set_state(get_noc_addr(xy & 0xFFFF, xy >> 16, 0));
    noc_async_read_with_state(
        lin_l1 + lo * sizeof(uint32_t), land_l1 + dst * sizeof(uint32_t), (hi - lo) * sizeof(uint32_t));
}

// A bucket's pull plan in L1: per piece {NoC x | y << 16 of its core, lo, hi, dst}: the ranks [lo, hi) of that core's
// run land in slots [dst, dst + hi - lo).
constexpr uint32_t PIECE_WORDS = 4;

// Perf 2 (hftopp_exchange): the plan is published piece by piece (word PUB: pieces placed so far, | PUB_DONE once the
// placement ended) and pulled while it is being placed: TASK_PULLQ = run keys, run pos, land keys, land pos, plan, both. both = 1: the
// two RISCs claim published pieces from one claim word (both arrays each; a piece both claim in a race is pulled twice,
// the same bytes to the same slots); both = 0: this RISC pulls every published piece's positions.
constexpr uint32_t TASK_PULLQ = 5;
constexpr uint32_t PUB_DONE = 0x80000000u;

// Every write this RISC issued has left its NIU: the next write's command is accepted at once (raw NoC status counter:
// no helper answers "would this write block").
inline bool writes_sent() { return ncrisc_noc_nonposted_writes_sent(noc_index); }

// An increment-and-get (noc_fast_atomic_increment<.., program_ret_addr = true>) re-programs the calling RISC's atomic
// command buffer return address. The firmware does not re-program it per kernel (only when the NoC mode changes), so
// the next program's atomics on this RISC would return into this program's L1 scratch (Refinement 6: it corrupted a
// later long_line_sort): put the firmware's return address back once the last increment-and-get has returned.
inline void restore_atomic_ret_addr() {
    const uint32_t noc_id_reg = NOC_CMD_BUF_READ_REG(noc_index, 0, NOC_NODE_ID);
    const uint32_t my_x = noc_id_reg & NOC_NODE_ID_MASK;
    const uint32_t my_y = (noc_id_reg >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK;
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        write_at_cmd_buf,
        NOC_RET_ADDR_LO,
        static_cast<uint32_t>(NOC_XY_ADDR(my_x, my_y, MEM_NOC_ATOMIC_RET_VAL_ADDR) & 0xFFFFFFFF));
}

// Writer assist tasks (reader -> writer cb_task page: kind, then its words; writer -> reader: one cb_task_done page).
constexpr uint32_t TASK_SEARCH = 1;  // run keys, run pos, m, b_begin, b_end, split keys, split pos, row
constexpr uint32_t TASK_INDEX_ROWS =
    3;  // writer -> reader (cb_wtask): indices block, first page, chunks, row off, tiles

// Word offset of local output rank i (chunk i / 32) in long_line_sort's restored bucket block of `tiles` tiles (output
// chunk K at tile K % tiles, row K / tiles).
inline uint32_t out_chunk_word(uint32_t i, uint32_t tiles) {
    const uint32_t chunk = i / TILE_DIM;
    return (chunk % tiles) * (TILE_DIM * TILE_DIM) + tile_word_offset(chunk / tiles, i % TILE_DIM);
}

// Output chunks [0, chunks) of a restored 32-bit block -> row `row_off` (bytes) of pages first_page.. of a tensor:
// two 64-B face rows per page, issued without a barrier.
template <typename Acc>
inline void write_chunk_rows(
    const Acc& acc, uint32_t block_l1, uint32_t first_page, uint32_t chunks, uint32_t row_off, uint32_t tiles) {
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t w0 = out_chunk_word(TILE_DIM * chunk, tiles) * sizeof(uint32_t);
        const uint32_t w1 = out_chunk_word(TILE_DIM * chunk + FACE_DIM, tiles) * sizeof(uint32_t);
        noc_async_write(block_l1 + w0, acc.get_noc_addr(first_page + chunk, row_off), FACE_ROW_BYTES);
        noc_async_write(block_l1 + w1, acc.get_noc_addr(first_page + chunk, row_off + FACE_BYTES), FACE_ROW_BYTES);
    }
}

// The reader searches splitters [1, split), the writer's RISC [split, group) (it starts from bound 0: about log2(m)
// extra probes, so it takes one or two splitters fewer).
constexpr uint32_t long_search_split(uint32_t group, bool assist) { return assist ? (group + 3) / 2 : group; }

// Rows >= hv of one output page (DRAM) as zeros: contiguous spans of a tile of ELEM_BYTES-byte elements (face 0 rows
// hv..15, then face 1 rows hv..15 + faces 2/3 as one span (Refinement 8: 2 writes, not 3); or faces 2/3 rows
// hv-16..15), written from a zeroed L1 tile.
// One of the two spans (part 0 / 1) of a page's zero rows: the zero-row sub-unit the long sort's reader and writer
// RISCs share (Perf 1); both parts = write_zero_rows.
template <uint32_t ELEM_BYTES = 4, typename Acc>
inline void write_zero_span(const Acc& acc, uint32_t page, uint32_t hv, uint32_t zero_l1, uint32_t part) {
    constexpr uint32_t ROW_BYTES = FACE_DIM * ELEM_BYTES;
    constexpr uint32_t FACE_B = FACE_WORDS * ELEM_BYTES;
    if (hv < FACE_DIM) {
        const uint32_t tail = (FACE_DIM - hv) * ROW_BYTES;
        if (part == 0) {
            noc_async_write(zero_l1, acc.get_noc_addr(page, hv * ROW_BYTES), tail);
        } else {
            noc_async_write(zero_l1, acc.get_noc_addr(page, FACE_B + hv * ROW_BYTES), tail + 2 * FACE_B);
        }
    } else {
        const uint32_t tail = (TILE_DIM - hv) * ROW_BYTES;
        noc_async_write(zero_l1, acc.get_noc_addr(page, (2 + part) * FACE_B + (hv - FACE_DIM) * ROW_BYTES), tail);
    }
}

template <uint32_t ELEM_BYTES = 4, typename Acc>
inline void write_zero_rows(const Acc& acc, uint32_t page, uint32_t hv, uint32_t zero_l1) {
    write_zero_span<ELEM_BYTES>(acc, page, hv, zero_l1, 0);
    write_zero_span<ELEM_BYTES>(acc, page, hv, zero_l1, 1);
}

// k-way selection (long_line_topk): the first `count` canonical pairs, in the network's total order, of up to MAX_RUNS
// runs each sorted in that order. A loser tree over the runs' heads (Refinement 6): one comparison per tree level per
// selected pair, every node in the calling RISC's local data memory. The tree is a kernel global (.bss, its size
// checked by the loader against the RISC's local memory), never L1: an L1 word costs a RISC several cycles, a local
// one one. Runs is a type with count(), len(r), key(r, q) and pos(r, q) (rank q of run r; len(r) <= 255),
// and CACHED_HEADS: true when it also has head_order(r) / head_pos(r), every head already read (no L1 word read again).
template <uint32_t MAX_RUNS>
struct SelectTree {
    static constexpr uint32_t LEAVES = MAX_RUNS <= 1 ? 1 : 1u << (32 - __builtin_clz(MAX_RUNS - 1));
    static_assert(LEAVES <= 256, "SelectTree: uint8_t leaf indices");
    static constexpr uint32_t DONE = 0xFFFFFFFFu;  // an exhausted leaf: after every pair (positions are < 2^31)
    uint32_t u[LEAVES];                            // each leaf's head: key_order(key), DONE once its run is exhausted
    uint32_t pos[LEAVES];                          // the head's position word (ties), DONE once exhausted
    uint8_t q[LEAVES];                             // the head's rank in its run
    uint8_t node[LEAVES];                          // node[i], 1 <= i < leaves: the loser of internal match i
    uint8_t win[LEAVES];                           // build: the winner of internal match i
};

// Writes the first min(count, the runs' total length) pairs to out_keys / out_pos.
template <bool DESCENDING, typename Runs, uint32_t MAX_RUNS>
inline void select_first(
    const Runs& runs,
    SelectTree<MAX_RUNS>& t,
    uint32_t count,
    volatile tt_l1_ptr uint32_t* out_keys,
    volatile tt_l1_ptr uint32_t* out_pos) {
    constexpr uint32_t DONE = SelectTree<MAX_RUNS>::DONE;
    const uint32_t n = runs.count();
    uint32_t leaves = 1;
    while (leaves < n) {
        leaves <<= 1;
    }
    for (uint32_t r = 0; r < leaves; ++r) {
        t.q[r] = 0;
        if (r < n && runs.len(r) > 0) {
            if constexpr (Runs::CACHED_HEADS) {
                t.u[r] = runs.head_order(r);
                t.pos[r] = runs.head_pos(r);
            } else {
                t.u[r] = key_order<DESCENDING>(runs.key(r, 0));
                t.pos[r] = runs.pos(r, 0);
            }
        } else {
            t.u[r] = DONE;
            t.pos[r] = DONE;
        }
    }
    // build: internal match i between its children 2i, 2i + 1 (index >= leaves: leaf index - leaves)
    for (uint32_t i = leaves - 1; i >= 1; --i) {
        const uint32_t a = 2 * i >= leaves ? 2 * i - leaves : t.win[2 * i];
        const uint32_t b = 2 * i + 1 >= leaves ? 2 * i + 1 - leaves : t.win[2 * i + 1];
        const bool b_first = t.u[b] < t.u[a] || (t.u[b] == t.u[a] && t.pos[b] < t.pos[a]);
        t.win[i] = b_first ? b : a;
        t.node[i] = b_first ? a : b;
    }
    uint32_t w = leaves > 1 ? t.win[1] : 0;
    for (uint32_t o = 0; o < count; ++o) {
        uint32_t wu = t.u[w];
        uint32_t wp = t.pos[w];
        if (wu == DONE && wp == DONE) {
            break;  // every run exhausted
        }
        out_keys[o] = key_from_order<DESCENDING>(wu);
        out_pos[o] = wp;
        if (o + 1 == count) {
            break;
        }
        // the winner's leaf takes its run's next pair, then replays its path to the root
        const uint32_t q = t.q[w] + 1u;
        t.q[w] = q;
        if (q < runs.len(w)) {
            wu = key_order<DESCENDING>(runs.key(w, q));
            wp = runs.pos(w, q);
        } else {
            wu = DONE;
            wp = DONE;
        }
        t.u[w] = wu;
        t.pos[w] = wp;
        uint32_t cand = w;
        for (uint32_t i = (w + leaves) >> 1; i >= 1; i >>= 1) {
            const uint32_t l = t.node[i];
            const uint32_t lu = t.u[l];
            if (lu < wu || (lu == wu && t.pos[l] < wp)) {
                t.node[i] = cand;
                cand = l;
                wu = lu;
                wp = t.pos[l];
            }
        }
        w = cand;
    }
}

// Candidate runs of a k-way selection (long_line_topk's collector, Refinement 6): a run whose head is not among the
// first k heads cannot hold any of the first k pairs (those k heads precede all of its pairs), so only the runs of the
// first k heads go into the loser tree. The heads are offered one run at a time, as each run lands: a max-heap of the
// k best heads so far (the worst kept head at the root) in the calling RISC's local memory, O(log k) per offer and
// one key word read for a run that loses.
template <uint32_t K_MAX>
struct HeadHeap {
    uint32_t u[K_MAX];    // key_order(head key)
    uint32_t pos[K_MAX];  // the head's position word
    uint8_t run[K_MAX];   // the run it heads
    uint32_t size;
};

inline bool pair_after(uint32_t au, uint32_t ap, uint32_t bu, uint32_t bp) { return au > bu || (au == bu && ap > bp); }

template <bool DESCENDING, typename Runs, uint32_t K_MAX>
inline void offer_head(const Runs& runs, uint32_t r, uint32_t k, HeadHeap<K_MAX>& h) {
    if (runs.len(r) == 0) {
        return;
    }
    const uint32_t vu = key_order<DESCENDING>(runs.key(r, 0));
    uint32_t vp;
    uint32_t i;
    if (h.size < k) {
        vp = runs.pos(r, 0);
        for (i = h.size++; i > 0;) {  // sift up from the new leaf
            const uint32_t parent = (i - 1) / 2;
            if (!pair_after(vu, vp, h.u[parent], h.pos[parent])) {
                break;
            }
            h.u[i] = h.u[parent];
            h.pos[i] = h.pos[parent];
            h.run[i] = h.run[parent];
            i = parent;
        }
    } else {
        if (vu > h.u[0]) {
            return;  // behind every kept head
        }
        vp = runs.pos(r, 0);
        if (vu == h.u[0] && vp >= h.pos[0]) {
            return;
        }
        for (i = 0;;) {  // replaces the worst kept head: sift down from the root
            uint32_t c = 2 * i + 1;
            if (c >= k) {
                break;
            }
            if (c + 1 < k && pair_after(h.u[c + 1], h.pos[c + 1], h.u[c], h.pos[c])) {
                ++c;
            }
            if (!pair_after(h.u[c], h.pos[c], vu, vp)) {
                break;
            }
            h.u[i] = h.u[c];
            h.pos[i] = h.pos[c];
            h.run[i] = h.run[c];
            i = c;
        }
    }
    h.u[i] = vu;
    h.pos[i] = vp;
    h.run[i] = r;
}

// The runs of the kept heads, as a Runs type for select_first (their heads already in the heap).
template <typename Runs, uint32_t K_MAX>
struct CandidateRuns {
    static constexpr bool CACHED_HEADS = true;
    const Runs& runs;
    const HeadHeap<K_MAX>& heads;
    uint32_t head_order(uint32_t i) const { return heads.u[i]; }
    uint32_t head_pos(uint32_t i) const { return heads.pos[i]; }
    uint32_t count() const { return heads.size; }
    uint32_t len(uint32_t i) const { return runs.len(heads.run[i]); }
    uint32_t key(uint32_t i, uint32_t q) const { return runs.key(heads.run[i], q); }
    uint32_t pos(uint32_t i, uint32_t q) const { return runs.pos(heads.run[i], q); }
};

// Zero rows [hv, 32) of a tile page of ELEM_BYTES-byte elements with NoC zero writes (contiguous spans per face pair).
template <uint32_t ELEM_BYTES = 4>
inline void zero_padding_rows(const Noc& noc, uint32_t page_l1, uint32_t hv) {
    constexpr uint32_t ROW_BYTES = FACE_DIM * ELEM_BYTES;
    constexpr uint32_t FACE_B = FACE_WORDS * ELEM_BYTES;
    if (hv < FACE_DIM) {
        // rows hv..15 of faces 0 and 1, then faces 2 and 3 whole.
        const uint32_t tail = (FACE_DIM - hv) * ROW_BYTES;
        noc.async_write_zeros(CoreLocalMem<uint32_t>(page_l1 + hv * ROW_BYTES), tail);
        noc.async_write_zeros(CoreLocalMem<uint32_t>(page_l1 + FACE_B + hv * ROW_BYTES), tail);
        noc.async_write_zeros(CoreLocalMem<uint32_t>(page_l1 + 2 * FACE_B), 2 * FACE_B);
    } else {
        const uint32_t r = hv - FACE_DIM;  // 0 < r < 16 (hv < 32)
        const uint32_t tail = (FACE_DIM - r) * ROW_BYTES;
        noc.async_write_zeros(CoreLocalMem<uint32_t>(page_l1 + 2 * FACE_B + r * ROW_BYTES), tail);
        noc.async_write_zeros(CoreLocalMem<uint32_t>(page_l1 + 3 * FACE_B + r * ROW_BYTES), tail);
    }
}

}  // namespace aten_sort

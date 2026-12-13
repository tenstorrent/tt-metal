// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort long_line_sort writer (op_design.md, long_line_sort; Refinement 2). Also topk with k > 64 on a long line
// (Refinement 4): the same sort, only output ranks < OUT_N = k written (ceil(k/32) tiles per line, columns >= k zero).
//   half reads  : (SPLIT_READS, Refinement 8, as long_line_topk's) half 1 (columns 16..31) of every valid row of this
//                 core's slice, on this RISC's NoC, into the slab the reader names in a cb_half_go page; a cb_half_done
//                 page per dense tile once it landed. Round r + 1's halves are read before round r's output is
//                 waited for, so the reader's next load never waits on this round's writes.
//   zero rows   : after the first round's half reads (the valid-row reads have the DRAM to themselves), in the sort's
//                 shadow (they are known before any value), this core's share of the output pages of partial tile
//                 rows gets its rows >= h_valid written as zeros from a zeroed L1 page.
//   per round   : compute's restored bucket block (values, indices; output chunk K = output ranks [F_b + 32 K, +32) at
//                 tile K % T_C, row K / T_C) and the reader's geometry (cb_wctrl). The chunk holding the right
//                 neighbour's first ranks is pushed into its inbox (by round parity) + one semaphore increment; this
//                 core's own lead (ranks [F_b, g_b), low sentinels in compute's block) comes from the left neighbour's
//                 push. Then nan_patch (NaN is the largest key: the line's NaNs are one run at its end, ascending, or
//                 start, descending) and the owned chunks are written: row r of each output page, two 64-B face rows
//                 per tensor, one barrier per round.
// Perf 2 (hftopp_tail; perf_experiments/hftopp_tail, hf_topp 145.0 -> 129.4 us median, run-to-run spread 18 -> 1.3 us):
// the zero rows alone run at the DRAM write limit (measured: ~116-128 us for hf_topp's 38.9 MB however they are split),
// so the tail was elsewhere:
//   - output first: the zero-row loop yields as soon as compute's output block is ready: the round's final row writes
//     go out at once, the rest of this core's zero rows (pages from the back, the same two-ended frontier) fill every
//     later wait for an output and finish after the last round (W-zero2). A page's row 0 and its rows >= h_valid are
//     disjoint bytes: any order is correct;
//   - in a both-arrays bucket pull this RISC claims pieces only once its own zero rows are finished (else it neither
//     checks in nor claims and the reader pulls every piece on NoC 0): behind zero-row writes its NoC-1 reads stalled
//     up to 36 us, delaying the bucket's block sort on the congested cores.
// dtypes (Refinement 7): compute's blocks are 32-bit for every dtype (bfloat16 values as float32 words); a bfloat16
// chunk is narrowed in place to 32 16-bit words and written as two 32-B face rows of the 2048-B value page. nan_patch
// runs for float32 values only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "ckernel.h"

#include "aten_sort_args.hpp"
#include "aten_sort_common.h"
#include "aten_sort_dataflow_common.h"
#include "aten_sort_perf_zones.h"

namespace {

constexpr uint32_t TENSOR_LINE_TILES = get_compile_time_arg_val(0);
constexpr uint32_t LINE_N = get_compile_time_arg_val(1);
constexpr uint32_t MATRIX_ROWS = get_compile_time_arg_val(2);
constexpr uint32_t MATRIX_TILE_ROWS = get_compile_time_arg_val(3);
constexpr bool DESCENDING = get_compile_time_arg_val(4) != 0;
constexpr uint32_t GROUP_SIZE = get_compile_time_arg_val(5);
constexpr uint32_t NAN_FETCH_SLOTS = get_compile_time_arg_val(6);
constexpr uint32_t LAND_CAP = get_compile_time_arg_val(7);
constexpr uint32_t cb_values_out = get_compile_time_arg_val(8);
constexpr uint32_t cb_indices_out = get_compile_time_arg_val(9);
constexpr uint32_t cb_nan_fetch = get_compile_time_arg_val(10);
constexpr uint32_t cb_wctrl = get_compile_time_arg_val(11);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(12);
constexpr uint32_t INBOX_OFF = get_compile_time_arg_val(13);  // byte offsets in cb_scratch
constexpr uint32_t ZERO_OFF = get_compile_time_arg_val(14);   // one zeroed tile (64-B aligned)
constexpr uint32_t SEM_TAIL = get_compile_time_arg_val(15);
constexpr uint32_t OUT_N = get_compile_time_arg_val(16);         // output line length: n (sort) or k (topk, k > 64)
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(17);    // x's dtype (aten_sort_common.h KIND_*)
constexpr bool SPLIT_READS = get_compile_time_arg_val(18) != 0;  // this RISC reads half 1 of every valid row
constexpr uint32_t cb_half_go = get_compile_time_arg_val(19);    // reader -> this RISC: a slab's L1 address
constexpr uint32_t cb_half_done = get_compile_time_arg_val(20);  // this RISC -> reader: a dense tile's half 1 landed
constexpr uint32_t T_A = get_compile_time_arg_val(21);           // the reader's dense tiles per slice (2 per slab)
// Writer assist (Refinement 8): this RISC, idle between its zero rows and the bucket's output, takes the reader's
// splitter searches [long_search_split, GROUP_SIZE) and the positions' bucket pulls (cb_task pages, one cb_task_done
// page each); polled between the zero-row writes, then served in order every round.
constexpr bool WRITER_ASSIST = get_compile_time_arg_val(22) != 0;
constexpr uint32_t cb_task = get_compile_time_arg_val(23);
constexpr uint32_t cb_task_done = get_compile_time_arg_val(24);
// Zero-row gate (Refinement 8): the zero rows start once the reader's cb_zero_go page says every core of the group
// loaded its slice (round 0); the reader zeroed the source tile and set the frontier words: this RISC takes pages from
// the back of [zero_begin, zero_end) while the reader takes sub-units (4 per page) from the front in its idle windows
// (aten_sort_long_reader.cpp, zero-row help, Perf 1); this RISC stops at a page the reader claimed any sub-unit of
constexpr bool ZERO_GATE = get_compile_time_arg_val(25) != 0;
constexpr uint32_t cb_zero_go = get_compile_time_arg_val(26);
constexpr uint32_t ZFRONT_OFF = get_compile_time_arg_val(27);  // the frontier words in cb_scratch
constexpr uint32_t ZBACK_OFF = ZFRONT_OFF + 16;
// Reader index rows (Refinement 8): in the last round the reader's RISC (idle after its pulls) writes the indices rows
// on its NoC while this RISC writes the values rows (cb_wtask: TASK_INDEX_ROWS, one cb_wtask_done page back)
constexpr bool INDEX_ROWS = get_compile_time_arg_val(28) != 0;
constexpr uint32_t cb_wtask = get_compile_time_arg_val(29);
constexpr uint32_t cb_wtask_done = get_compile_time_arg_val(30);
// The bucket's published plan (Perf 2, TASK_PULLQ): the claim word (CLAIM: the next unclaimed piece) and the
// publication word (PUB, +16: pieces placed so far | PUB_DONE) in cb_scratch.
constexpr uint32_t PULL_OFF = get_compile_time_arg_val(31);
constexpr auto values_args = TensorAccessorArgs<aten_sort_args::long_writer_ct::COUNT>();
constexpr auto indices_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
constexpr auto x_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();

using aten_sort::FACE_BYTES;
using aten_sort::FACE_DIM;
using aten_sort::FACE_ROW_BYTES;
using aten_sort::TILE_DIM;
constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t TILE_WORDS = 1024;
constexpr uint32_t OUT_LINE_TILES = (OUT_N + TILE_DIM - 1) / TILE_DIM;
constexpr uint32_t OUT_RANKS = OUT_LINE_TILES * TILE_DIM;  // output ranks incl. the last tile's padding columns
// topk: ranks [k, OUT_RANKS) are real elements -> zeroed before the write (sort: sentinels, restored to (0, 0))
constexpr bool CUT_COLUMNS = OUT_N < LINE_N && OUT_N % TILE_DIM != 0;
static_assert(OUT_N >= 1 && OUT_N <= LINE_N, "1 <= k <= n");
constexpr uint32_t LAST_TILE_ROW_ROWS = MATRIX_ROWS - TILE_DIM * (MATRIX_TILE_ROWS - 1);
constexpr uint32_t CHUNK_BYTES = TILE_DIM * sizeof(uint32_t);  // one output chunk: two face rows
constexpr uint32_t INBOX_SLOT_BYTES = 2 * CHUNK_BYTES;         // values chunk, indices chunk
constexpr bool PATCH_NANS = aten_sort::patches_nans(VALUE_KIND);
constexpr uint32_t VALUE_BYTES = aten_sort::value_bytes(VALUE_KIND);
constexpr uint32_t VALUE_TILE_BYTES = TILE_WORDS * VALUE_BYTES;
constexpr uint32_t VALUE_ROW_BYTES = FACE_DIM * VALUE_BYTES;  // one face row of a value page

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// Word offset of local output rank i (chunk i / 32) in the restored block of `tiles` tiles.
inline uint32_t chunk_word(uint32_t i, uint32_t tiles) { return aten_sort::out_chunk_word(i, tiles); }
uint32_t row_index[T_A * 64];  // the linear run copy's face-row index (local memory, splitter searches)

}  // namespace

void kernel_main() {
#ifdef DENSE_ROW
    // dense_row: the slice is the whole line, every core's T1 the same (common)
    namespace rt = aten_sort_args::dense_writer_rt;
    namespace common = aten_sort_args::dense_writer_common;
    const uint32_t t1 = get_common_arg_val<uint32_t>(common::T1);
#else
    namespace rt = aten_sort_args::long_writer_rt;
    namespace common = aten_sort_args::long_writer_common;
    const uint32_t t1 = get_arg_val<uint32_t>(rt::T1);
#endif
    const uint32_t values_addr = get_common_arg_val<uint32_t>(common::VALUES_ADDR);
    const uint32_t indices_addr = get_common_arg_val<uint32_t>(common::INDICES_ADDR);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t rank = get_arg_val<uint32_t>(rt::RANK);
    const uint32_t rounds = get_arg_val<uint32_t>(rt::ROUNDS);
    const uint32_t zero_begin = get_arg_val<uint32_t>(rt::ZERO_BEGIN);  // this core's share of the partial rows' pages
    const uint32_t zero_end = get_arg_val<uint32_t>(rt::ZERO_END);
    const uint32_t right_xy = get_arg_val<uint32_t>(rt::RIGHT_XY);  // NoC x | y << 16 of rank + 1 (unused on the last)
    const uint32_t first_line = get_arg_val<uint32_t>(rt::FIRST_LINE);  // split reads: this core's lines and slice
    const uint32_t line_stride = get_common_arg_val<uint32_t>(common::LINE_STRIDE);
    const uint32_t t0 = get_arg_val<uint32_t>(rt::T0);

    const auto values_acc = TensorAccessor(values_args, values_addr, VALUE_TILE_BYTES);
    const auto indices_acc = TensorAccessor(indices_args, indices_addr, TILE_BYTES);
    const auto x_acc = TensorAccessor(x_args, x_addr, VALUE_TILE_BYTES);  // nan_patch (float32 only)
    Noc noc;
    Semaphore<> tail_in(SEM_TAIL);

    const uint32_t scratch = get_write_ptr(cb_scratch);
    const uint32_t inbox = scratch + INBOX_OFF;
    const uint32_t zero_l1 = scratch + ZERO_OFF;
    constexpr uint32_t NAN_FETCH_ALIGN = FACE_ROW_BYTES;
    const uint32_t nan_base = (get_write_ptr(cb_nan_fetch) + NAN_FETCH_ALIGN - 1) & ~(NAN_FETCH_ALIGN - 1);
    aten_sort::NanPatcher<decltype(x_acc), NAN_FETCH_SLOTS> patcher{x_acc, nan_base};

    // ---- half 1 of every valid row of this core's slice, for the line of `round` (split reads) ----
    auto load_half = [&](uint32_t round) {
        if constexpr (SPLIT_READS) {
            const uint32_t line = first_line + round * line_stride;
            const uint32_t h = line % MATRIX_ROWS;
            const uint32_t g = (line / MATRIX_ROWS) * MATRIX_TILE_ROWS + h / TILE_DIM;
            const uint32_t src_row_off = aten_sort::tile_byte_offset<VALUE_BYTES>(h % TILE_DIM, 0);
            for (uint32_t s = 0; s < T_A / 2; ++s) {
                cb_wait_front(cb_half_go, 1);
                const uint32_t slab_l1 = words(get_read_ptr(cb_half_go))[0];
                cb_pop_front(cb_half_go, 1);
                aten_sort::read_half_slab_by_tile<VALUE_BYTES>(
                    x_acc, slab_l1, g * TENSOR_LINE_TILES, src_row_off, t0 + 2 * TILE_DIM * s, t1, 1, [&](uint32_t) {
                        cb_reserve_back(cb_half_done, 1);
                        cb_push_back(cb_half_done, 1);
                    });
            }
        }
    };
    if (rounds > 0) {
        MaybeDeviceZoneScope("W-halfread");  // half 1 of the valid rows (NoC 1)
        load_half(0);
    }

    // ---- writer assist: the reader's tasks (TASK_SEARCH, TASK_PULLQ), in the order the reader posts them ----
    constexpr uint32_t SEARCH_SPLIT = aten_sort::long_search_split(GROUP_SIZE, WRITER_ASSIST);
    constexpr uint32_t TASKS_PER_ROUND = WRITER_ASSIST ? (SEARCH_SPLIT < GROUP_SIZE ? 2 : 1) : 0;
    uint32_t tasks_served = 0;
    bool wzero_done = false;  // this core's own zero rows are finished (the two ends met)
    auto serve_task = [&]() {
        MaybeDeviceZoneScope("W-task");  // a reader task: splitter searches or the positions' pulls (incl. its wait)
        cb_wait_front(cb_task, 1);
        volatile tt_l1_ptr uint32_t* t = words(get_read_ptr(cb_task));
        if (t[0] == aten_sort::TASK_SEARCH) {
            const uint32_t row = t[8];
            const uint32_t b_end = t[5];
            aten_sort::build_row_index_lin<DESCENDING>(t[1], t[3], row_index);
            aten_sort::splitter_bounds_lin<DESCENDING>(t[1], t[2], t[3], t[6], t[7], t[4], b_end, row, row_index);
            (void)ckernel::load_blocking(words(row) + b_end - 1);  // the row's stores landed
        } else if (t[0] == aten_sort::TASK_PULLQ) {
            // Perf 2 (hftopp_exchange): pull the pieces as the reader publishes them (claims shared with the reader
            // while zero rows are pending, both arrays each; else every piece's positions). Check-in: this RISC stores
            // WSTATE, reads it back (landed), then reads CLOSED: a task the reader closed before this RISC checked in
            // is skipped (the reader did not wait for it). Gate: a piece is claimed only once every NoC-1 write of this
            // RISC left the NIU (behind its zero-row writes its reads would land late: the slowest cores' tail).
            volatile tt_l1_ptr uint32_t* claim = words(scratch + PULL_OFF);
            volatile tt_l1_ptr uint32_t* pub = words(scratch + PULL_OFF + 16);
            const uint32_t plan_l1 = t[5];
            bool closed_before = false;
            // with this core's zero rows pending, claim nothing and do not check in (the reader pulls every piece and
            // does not wait): the NoC-1 reads of the zero-row-congested cores are the slow ones
            if (t[6] != 0 && !wzero_done) {
                closed_before = true;
            } else if (t[6] != 0) {
                volatile tt_l1_ptr uint32_t* wstate = words(scratch + LS_CHECKIN_OFF);
                wstate[0] = 1;
                (void)ckernel::load_blocking(wstate);  // checked in (landed) before CLOSED is read
                invalidate_l1_cache();
                closed_before = words(scratch + LS_CHECKIN_OFF + 16)[0] != 0;
            }
            if (closed_before) {
                // the reader pulled every piece itself
            } else if (t[6] != 0) {
                for (;;) {
                    invalidate_l1_cache();  // the reader's words
                    const uint32_t p = pub[0];
                    const uint32_t q = claim[0];
                    if (q < (p & ~aten_sort::PUB_DONE)) {
                        // NoC 1 backed up here (this RISC's zero-row writes not yet sent): its reads would land late
                        // (the slowest cores' tail); leave the piece to the reader (NoC 0)
                        if (!aten_sort::writes_sent()) {
                            continue;
                        }
                        claim[0] = q + 1;
                        volatile tt_l1_ptr uint32_t* qe = words(plan_l1) + aten_sort::PIECE_WORDS * q;
                        aten_sort::pull_pair_lin(qe[0], qe[1], qe[2], qe[3], t[1], t[2], t[3], t[4]);
                    } else if (p & aten_sort::PUB_DONE) {
                        break;
                    }
                }
            } else {
                volatile tt_l1_ptr uint32_t* plan = words(plan_l1);
                for (uint32_t i = 0;;) {
                    invalidate_l1_cache();  // the reader's words
                    const uint32_t p = pub[0];
                    if (i < (p & ~aten_sort::PUB_DONE)) {
                        volatile tt_l1_ptr uint32_t* e = plan + aten_sort::PIECE_WORDS * i;
                        aten_sort::pull_one_lin(e[0], e[1], e[2], e[3], t[2], t[4]);
                        ++i;
                    } else if (p & aten_sort::PUB_DONE) {
                        break;
                    }
                }
            }
            noc_async_read_barrier();
        }
        cb_pop_front(cb_task, 1);
        cb_reserve_back(cb_task_done, 1);
        cb_push_back(cb_task_done, 1);
        ++tasks_served;
    };

    // ---- zero rows of the partial tile rows (the last tile row of every matrix), in the sort's shadow ----
    if (ZERO_GATE && rounds > 0) {
        MaybeDeviceZoneScope("W-gatewait");
        cb_wait_front(cb_zero_go, 1);
        cb_pop_front(cb_zero_go, 1);
    }
    auto zero_unit = [&](uint32_t unit) {
        const uint32_t matrix = unit / OUT_LINE_TILES;
        const uint32_t page =
            (matrix * MATRIX_TILE_ROWS + MATRIX_TILE_ROWS - 1) * OUT_LINE_TILES + unit % OUT_LINE_TILES;
        aten_sort::write_zero_rows<VALUE_BYTES>(values_acc, page, LAST_TILE_ROW_ROWS, zero_l1);
        aten_sort::write_zero_rows(indices_acc, page, LAST_TILE_ROW_ROWS, zero_l1);
    };
    auto poll_task = [&]() {
        if constexpr (WRITER_ASSIST) {
            invalidate_l1_cache();  // the reader's CB counter
            if (cb_pages_available_at_front(cb_task, 1)) {
                serve_task();
            }
        }
    };
    // output first: one page from the back per step (false once the two ends met)
    volatile tt_l1_ptr uint32_t* zero_front = words(scratch + ZFRONT_OFF);
    volatile tt_l1_ptr uint32_t* zero_back = words(scratch + ZBACK_OFF);
    uint32_t zunit = zero_end;
    bool zdone = !(zero_end > zero_begin);
    wzero_done = zdone;
    auto zero_step = [&]() -> bool {
        if (zdone) {
            return false;
        }
        if (!(zunit > zero_begin)) {
            zdone = wzero_done = true;
            return false;
        }
        if constexpr (ZERO_GATE) {
            invalidate_l1_cache();  // the reader's frontier (sub-units)
            if (zero_front[0] > 4 * (zunit - 1)) {
                zdone = wzero_done = true;  // the reader claimed a sub-unit of the next page: the ends met
                return false;
            }
            zero_back[0] = zunit - 1;  // claimed
        }
        --zunit;
        zero_unit(zunit);
        return true;
    };
    auto out_ready = [&]() {
        invalidate_l1_cache();  // compute's CB counter
        return cb_pages_available_at_front(cb_values_out, LAND_CAP);
    };
    {
        MaybeDeviceZoneScope("W-zero");  // the zero rows until the first output is ready (incl. the tasks polled)
        if (!zdone) {
            if constexpr (!ZERO_GATE) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_l1), TILE_BYTES);
                noc.write_zeros_l1_barrier();
            }  // else the reader zeroed the tile before the gate opened
        }
        for (;;) {
            poll_task();
            if (rounds > 0 && out_ready()) {
                break;
            }
            if (!zero_step()) {
                break;
            }
        }
    }

    for (uint32_t round = 0; round < rounds; ++round) {
        while (tasks_served < TASKS_PER_ROUND * (round + 1)) {
            serve_task();
        }
        if (round + 1 < rounds) {
            load_half(round + 1);
        }
        cb_wait_front(cb_wctrl, 1);
        volatile tt_l1_ptr uint32_t* info = words(get_read_ptr(cb_wctrl));
        const uint32_t line = info[0];
        const uint32_t owned_begin = info[1];  // F_b (multiple of 32)
        const uint32_t owned_end = info[2];
        const uint32_t lead = info[3];
        const uint32_t tail = info[4];
        const uint32_t tiles = info[5];
        cb_pop_front(cb_wctrl, 1);

        const uint32_t matrix = line / MATRIX_ROWS;
        const uint32_t h = line % MATRIX_ROWS;
        const uint32_t g = matrix * MATRIX_TILE_ROWS + h / TILE_DIM;
        const uint32_t r = h % TILE_DIM;

        {
            MaybeDeviceZoneScope("W-outwait");  // phase C's restored bucket
            while (!out_ready() && zero_step()) {
            }
            cb_wait_front(cb_values_out, LAND_CAP);
            cb_wait_front(cb_indices_out, LAND_CAP);
        }
        const uint32_t values_l1 = get_read_ptr(cb_values_out);
        const uint32_t indices_l1 = get_read_ptr(cb_indices_out);
        const uint32_t owned = owned_end - owned_begin;  // ranks, a multiple of 32
        const uint32_t slot = inbox + (round % 2) * INBOX_SLOT_BYTES;

        // ---- the right neighbour's lead: the chunk at local rank `owned` ----
        if (rank + 1 < GROUP_SIZE) {
            if (tail > 0) {
                const uint32_t w0 = chunk_word(owned, tiles) * sizeof(uint32_t);
                const uint32_t w1 = chunk_word(owned + FACE_DIM, tiles) * sizeof(uint32_t);
                const uint32_t rx = right_xy & 0xFFFF;
                const uint32_t ry = right_xy >> 16;
                noc_async_write(values_l1 + w0, get_noc_addr(rx, ry, slot), FACE_ROW_BYTES);
                noc_async_write(values_l1 + w1, get_noc_addr(rx, ry, slot + FACE_ROW_BYTES), FACE_ROW_BYTES);
                noc_async_write(indices_l1 + w0, get_noc_addr(rx, ry, slot + CHUNK_BYTES), FACE_ROW_BYTES);
                noc_async_write(
                    indices_l1 + w1, get_noc_addr(rx, ry, slot + CHUNK_BYTES + FACE_ROW_BYTES), FACE_ROW_BYTES);
                noc_async_write_barrier();
            }
            tail_in.up(noc, right_xy & 0xFFFF, right_xy >> 16, 1);
        }
        // ---- this core's lead from the left neighbour ----
        if (rank > 0) {
            {
                MaybeDeviceZoneScope("W-leadwait");
                tail_in.wait_min(round + 1);
            }
            for (uint32_t i = 0; i < lead; ++i) {
                const uint32_t w = chunk_word(i, tiles);
                words(values_l1)[w] = words(slot)[i];
                words(indices_l1)[w] = words(slot + CHUNK_BYTES)[i];
            }
        }

        // ---- topk: ranks [k, OUT_RANKS) of the last output chunk are real elements -> zeros ----
        if constexpr (CUT_COLUMNS) {
            for (uint32_t i = OUT_N; i < OUT_RANKS; ++i) {
                if (i >= owned_begin && i < owned_end) {
                    const uint32_t w = chunk_word(i - owned_begin, tiles);
                    words(values_l1)[w] = 0;
                    words(indices_l1)[w] = 0;
                }
            }
        }

        // ---- the owned chunks of output ranks: row r of each output page, two face rows per tensor ----
        const uint32_t row_off = aten_sort::tile_word_offset(r, 0) * sizeof(uint32_t);
        const uint32_t value_row_off = aten_sort::tile_byte_offset<VALUE_BYTES>(r, 0);
        MaybeDeviceZoneScope("W-write");  // nan_patch + the owned rows of both outputs
        const uint32_t first_page = g * OUT_LINE_TILES + owned_begin / TILE_DIM;
        const uint32_t write_end = owned_end < OUT_RANKS ? owned_end : OUT_RANKS;
        const uint32_t out_chunks = write_end > owned_begin ? (write_end - owned_begin) / TILE_DIM : 0;
        // the indices rows are final here: the reader writes them in the last round, this RISC otherwise
        const bool hand_off = INDEX_ROWS && round + 1 == rounds;
        if (hand_off) {
            cb_reserve_back(cb_wtask, 1);
            volatile tt_l1_ptr uint32_t* task = words(get_write_ptr(cb_wtask));
            task[0] = aten_sort::TASK_INDEX_ROWS;
            task[1] = indices_l1;
            task[2] = first_page;
            task[3] = out_chunks;
            task[4] = row_off;
            task[5] = tiles;
            (void)ckernel::load_blocking(task + 5);
            cb_push_back(cb_wtask, 1);
        } else {
            aten_sort::write_chunk_rows(indices_acc, indices_l1, first_page, out_chunks, row_off, tiles);
        }

        // ---- nan_patch: the NaN run sits at the line's end (ascending) or start (descending); output ranks only ----
        const uint32_t out_end = owned_end < OUT_N ? owned_end : OUT_N;
        const uint32_t real = out_end > owned_begin ? out_end - owned_begin : 0;
        if constexpr (PATCH_NANS) {
            const uint32_t x_row_first_page = g * TENSOR_LINE_TILES;
            for (uint32_t k = 0; k < real; ++k) {
                const uint32_t i = DESCENDING ? k : real - 1 - k;
                const uint32_t w = chunk_word(i, tiles);
                if (words(values_l1)[w] != aten_sort::CANON_NAN) {
                    break;
                }
                patcher.patch(words(values_l1) + w, x_row_first_page, r, words(indices_l1)[w]);
            }
            patcher.flush();
        }

        // ---- the values rows ----
        if constexpr (VALUE_BYTES == 2) {
            // bfloat16: each chunk's two face rows (16 float32 words each) -> 16 bfloat16 words each, in place
            invalidate_l1_cache();
            for (uint32_t chunk = 0; chunk < out_chunks; ++chunk) {
                aten_sort::narrow_to_bf16(words(values_l1) + chunk_word(TILE_DIM * chunk, tiles), FACE_DIM);
                aten_sort::narrow_to_bf16(words(values_l1) + chunk_word(TILE_DIM * chunk + FACE_DIM, tiles), FACE_DIM);
            }
            if (out_chunks > 0) {
                (void)ckernel::load_blocking(
                    words(values_l1) + chunk_word(TILE_DIM * (out_chunks - 1) + FACE_DIM, tiles) + FACE_DIM / 2 - 1);
            }
        }
        for (uint32_t chunk = 0; chunk < out_chunks; ++chunk) {
            const uint32_t w0 = chunk_word(TILE_DIM * chunk, tiles) * sizeof(uint32_t);
            const uint32_t w1 = chunk_word(TILE_DIM * chunk + FACE_DIM, tiles) * sizeof(uint32_t);
            const uint32_t page = first_page + chunk;
            noc_async_write(values_l1 + w0, values_acc.get_noc_addr(page, value_row_off), VALUE_ROW_BYTES);
            noc_async_write(
                values_l1 + w1,
                values_acc.get_noc_addr(page, value_row_off + FACE_DIM * VALUE_ROW_BYTES),
                VALUE_ROW_BYTES);
        }
        noc_async_write_barrier();
        if (hand_off) {
            cb_wait_front(cb_wtask_done, 1);  // the reader wrote the indices rows
            cb_pop_front(cb_wtask_done, 1);
        }
        cb_pop_front(cb_values_out, LAND_CAP);
        cb_pop_front(cb_indices_out, LAND_CAP);
    }
    {
        MaybeDeviceZoneScope("W-zero2");  // the rest of this core's zero rows after its last final writes
        while (zero_step()) {
        }
    }
    noc_async_write_barrier();
    // No NoC atomic of this kernel may still be in flight when it returns: the firmware takes the NoC counters when
    // the next kernel starts, and a late atomic response would leave that kernel's count one short (its
    // noc_async_atomic_barrier would never return). The remote semaphore increments above are non-posted.
    noc.async_atomic_barrier();
}

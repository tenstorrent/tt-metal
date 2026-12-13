// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort long_line_topk writer (op_design.md, long_line_topk; Refinement 4).
//   half reads: (SPLIT_READS, Refinement 6) half 1 (columns 16..31) of every valid row of this core's slice, on this
//               RISC's NoC, into the slab the reader names in a cb_half_go page; a cb_half_done page when it landed.
//   zero rows : after the first round's half reads, in the select's shadow (they are known before any value), this
//               core's share of the output pages of partial tile rows gets its rows >= h_valid written as zeros.
//   collector : (rank 0) per round: every run (a worker slice's first k canonical pairs) offered to the kept k best
//               heads the moment its arrival tag lands (Refinement 6: overlaps the arrivals), then the line's first k
//               merged from the kept heads' runs only (loser tree in local memory), then SEM_FREE on every
//               core of the group when a later round reuses this round's slot parity; restore on this RISC
//               (aten_sort_common.h restore_pair), nan_patch (a NaN comes back as CANON_NAN: x's word refetched), and
//               row r of each of the line's ceil(k/32) output pages, two 64-B face rows per tensor (columns >= k zero).
//               Arrival order: slot (parity, ticket) holds the run with that ticket (its worker's increment-and-get on
//               the parity's ticket counter), and its tag word round + 1 once the run landed (written after the run's
//               write barrier), so the runs are taken in slot order, one tag polled at a time. The collector zeroes the
//               tags and counters before its first SEM_FREE increment, which every worker waits for first.
// dtypes (Refinement 7): int32 keys restore through restore_pair's int path; bfloat16 values restore as float32 words
// and the output row is narrowed to 16-bit words before its write (32-B face rows of the 2048-B value page); nan_patch
// runs for float32 values only. The half reads of a bfloat16 x land as 32-B face rows (the reader widens them).
// Structure note: a separate kernel from aten_sort_long_writer.cpp (long_line_sort's bucket-chunk writer): the
// collector merge shares no per-round stage with it; the zero rows, nan_patch and the k-way merge are shared
// (aten_sort_dataflow_common.h).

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
constexpr uint32_t OUT_N = get_compile_time_arg_val(6);       // k
constexpr uint32_t RUN_STRIDE = get_compile_time_arg_val(7);  // words per array of a run slot
constexpr uint32_t NAN_FETCH_SLOTS = get_compile_time_arg_val(8);
constexpr uint32_t cb_nan_fetch = get_compile_time_arg_val(9);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(10);
constexpr uint32_t LAND_OFF = get_compile_time_arg_val(11);     // byte offsets in cb_scratch (same on every core)
constexpr uint32_t TAGS_OFF = get_compile_time_arg_val(12);     // 2 x GROUP_SIZE arrival tag words
constexpr uint32_t TICKETS_OFF = get_compile_time_arg_val(13);  // 2 ticket counters, one per round parity
constexpr uint32_t OUT_OFF = get_compile_time_arg_val(14);      // the line's output row: values, then indices (64-B)
constexpr uint32_t ZERO_OFF = get_compile_time_arg_val(15);     // one zeroed tile (64-B aligned)
constexpr uint32_t SEM_FREE = get_compile_time_arg_val(16);
constexpr bool SPLIT_READS = get_compile_time_arg_val(17) != 0;  // this RISC reads half 1 of every valid row
constexpr uint32_t cb_half_go = get_compile_time_arg_val(18);    // reader -> this RISC: a slab's L1 address
constexpr uint32_t cb_half_done = get_compile_time_arg_val(19);  // this RISC -> reader: half 1 of the slab landed
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(20);    // x's dtype (aten_sort_common.h KIND_*)
constexpr auto values_args = TensorAccessorArgs<aten_sort_args::topk_writer_ct::COUNT>();
constexpr auto indices_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
constexpr auto x_args = TensorAccessorArgs<indices_args.next_compile_time_args_offset()>();

using aten_sort::FACE_BYTES;
using aten_sort::FACE_DIM;
using aten_sort::FACE_ROW_BYTES;
using aten_sort::TILE_DIM;
constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t OUT_LINE_TILES = (OUT_N + TILE_DIM - 1) / TILE_DIM;
constexpr uint32_t OUT_RANKS = OUT_LINE_TILES * TILE_DIM;  // the output row incl. the last tile's padding columns
constexpr uint32_t LAST_TILE_ROW_ROWS = MATRIX_ROWS - TILE_DIM * (MATRIX_TILE_ROWS - 1);
constexpr uint32_t SLOT_BYTES = 2 * RUN_STRIDE * sizeof(uint32_t);
constexpr uint32_t SLAB_SOURCE_TILES = 2 * TILE_DIM;  // source tiles (dense rows) per slab (the reader's)
constexpr bool PATCH_NANS = aten_sort::patches_nans(VALUE_KIND);
constexpr bool INT_KEYS = VALUE_KIND == aten_sort::KIND_INT32;
constexpr uint32_t VALUE_BYTES = aten_sort::value_bytes(VALUE_KIND);  // x's and the values' element bytes
constexpr uint32_t VALUE_TILE_BYTES = aten_sort::TILE_DIM * aten_sort::TILE_DIM * VALUE_BYTES;
constexpr uint32_t VALUE_ROW_BYTES = FACE_DIM * VALUE_BYTES;  // one face row of a value page / of x

// the co-collector area (TK_CO_OFF, words): [0] published flag, [1] count, [2] consumed flag, then the kept lists, then
// the two collector RISCs' k-th head keys per round parity (shared thresholds: a head behind both is behind k heads)
#define TK_CO_TAU (4 + 3 * OUT_N)

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// The landed runs of one round parity: slot c = the first k (keys, then positions) of the worker with ticket c.
struct LandedRuns {
    uint32_t base;
    uint32_t count() const { return GROUP_SIZE; }
    uint32_t len(uint32_t) const { return OUT_N; }
    uint32_t key(uint32_t c, uint32_t q) const { return words(base + c * SLOT_BYTES)[q]; }
    uint32_t pos(uint32_t c, uint32_t q) const {
        return words(base + c * SLOT_BYTES + RUN_STRIDE * sizeof(uint32_t))[q];
    }
};

static_assert(GROUP_SIZE <= 256, "HeadHeap: uint8_t run indices");
#ifdef TK_WALK
// TK_WALK (Perf 2, hftopk_tail): the k best run heads kept SORTED (order words, positions, run; insertion from the
// bottom) as the runs land; after the last, a threshold walk: every kept head's run offers its next pairs while they
// beat the k-th kept pair (a run's pairs are sorted: its first loser ends its walk; a run whose head was not kept
// cannot place any pair). The kept k are then the line's first k, already in order: no final merge. A run that would
// place more than WALK_INSERT_MAX pairs is 2-way merged into the other buffer instead (bounded cost on sorted inputs).
struct SortedFirstK {
    uint32_t u[2][OUT_N];
    uint32_t p[2][OUT_N];
    uint8_t run[OUT_N];   // the run of each kept head (arrivals phase)
    uint8_t snap[OUT_N];  // the kept heads' runs when the walk starts
};
SortedFirstK best;
constexpr uint32_t WALK_INSERT_MAX = 3;
#else
aten_sort::HeadHeap<OUT_N> heads;         // local memory: the k best run heads landed so far (candidate runs)
aten_sort::SelectTree<OUT_N> merge_tree;  // local memory: the candidate runs' merge
#endif

}  // namespace

void kernel_main() {
    namespace rt = aten_sort_args::topk_writer_rt;
    namespace common = aten_sort_args::topk_writer_common;
    const uint32_t values_addr = get_common_arg_val<uint32_t>(common::VALUES_ADDR);
    const uint32_t indices_addr = get_common_arg_val<uint32_t>(common::INDICES_ADDR);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t rank = get_arg_val<uint32_t>(rt::RANK);
    const uint32_t rounds = get_arg_val<uint32_t>(rt::ROUNDS);
    const uint32_t first_line = get_arg_val<uint32_t>(rt::FIRST_LINE);
    const uint32_t line_stride = get_common_arg_val<uint32_t>(common::LINE_STRIDE);
    const uint32_t zero_begin = get_arg_val<uint32_t>(rt::ZERO_BEGIN);  // this core's share of the partial rows' pages
    const uint32_t zero_end = get_arg_val<uint32_t>(rt::ZERO_END);
    const uint32_t t0 = get_arg_val<uint32_t>(rt::T0);  // this core's slice of source tiles (split reads)
    const uint32_t t1 = get_arg_val<uint32_t>(rt::T1);
    // GROUP_SIZE common words: NoC x | y << 16 of the group's workers (the group's row, first_line its index)
    const uint32_t peers_arg = common::PEERS + first_line * GROUP_SIZE;

    const auto values_acc = TensorAccessor(values_args, values_addr, VALUE_TILE_BYTES);
    const auto indices_acc = TensorAccessor(indices_args, indices_addr, TILE_BYTES);
    const auto x_acc = TensorAccessor(x_args, x_addr, VALUE_TILE_BYTES);
    Noc noc;
    Semaphore<> freed(SEM_FREE);

    const uint32_t scratch = get_write_ptr(cb_scratch);
    const uint32_t zero_l1 = scratch + ZERO_OFF;

    // ---- half 1 of every valid row of this core's slice, for the line of `round` (split reads) ----
    auto load_half = [&](uint32_t round) {
        if constexpr (SPLIT_READS) {
            const uint32_t line = first_line + round * line_stride;
            const uint32_t h = line % MATRIX_ROWS;
            const uint32_t g = (line / MATRIX_ROWS) * MATRIX_TILE_ROWS + h / TILE_DIM;
            const uint32_t src_row_off = aten_sort::tile_byte_offset<VALUE_BYTES>(h % TILE_DIM, 0);
            for (uint32_t first = t0; first < t1; first += SLAB_SOURCE_TILES) {
                cb_wait_front(cb_half_go, 1);
                const uint32_t slab_l1 = words(get_read_ptr(cb_half_go))[0];
                cb_pop_front(cb_half_go, 1);
                aten_sort::read_half_slab_by_tile<VALUE_BYTES>(
                    x_acc, slab_l1, g * TENSOR_LINE_TILES, src_row_off, first, t1, 1, [&](uint32_t) {
                        cb_reserve_back(cb_half_done, 1);
                        cb_push_back(cb_half_done, 1);
                    });
            }
        }
    };

    // ---- zero rows of the partial tile rows (the last tile row of every matrix), in the select's shadow ----
    auto write_zero_units = [&]() {
        if (zero_end > zero_begin) {
            noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_l1), TILE_BYTES);
            noc.write_zeros_l1_barrier();
            for (uint32_t unit = zero_begin; unit < zero_end; ++unit) {
                const uint32_t matrix = unit / OUT_LINE_TILES;
                const uint32_t page =
                    (matrix * MATRIX_TILE_ROWS + MATRIX_TILE_ROWS - 1) * OUT_LINE_TILES + unit % OUT_LINE_TILES;
                aten_sort::write_zero_rows<VALUE_BYTES>(values_acc, page, LAST_TILE_ROW_ROWS, zero_l1);
                aten_sort::write_zero_rows(indices_acc, page, LAST_TILE_ROW_ROWS, zero_l1);
            }
        }
    };

    // collector (rank 0) state
    const uint32_t land = scratch + LAND_OFF;
    volatile tt_l1_ptr uint32_t* tags = words(scratch + TAGS_OFF);
    volatile tt_l1_ptr uint32_t* out_values = words(scratch + OUT_OFF);
    volatile tt_l1_ptr uint32_t* out_indices = out_values + OUT_RANKS;
    constexpr uint32_t NAN_FETCH_ALIGN = FACE_ROW_BYTES;
    const uint32_t nan_base = (get_write_ptr(cb_nan_fetch) + NAN_FETCH_ALIGN - 1) & ~(NAN_FETCH_ALIGN - 1);
    aten_sort::NanPatcher<decltype(x_acc), NAN_FETCH_SLOTS> patcher{x_acc, nan_base};
    auto free_slots = [&]() {
        for (uint32_t c = 0; c < GROUP_SIZE; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(peers_arg + c);
            freed.up(noc, xy & 0xFFFF, xy >> 16, 1);
        }
    };
    if (rank == 0) {
        for (uint32_t i = 0; i < 2 * GROUP_SIZE; ++i) {
            tags[i] = 0;
        }
        volatile tt_l1_ptr uint32_t* tickets = words(scratch + TICKETS_OFF);
        tickets[0] = 0;
        tickets[1] = 0;
#ifdef TK_COLLECTOR_CORE
        {
            volatile tt_l1_ptr uint32_t* co = words(scratch + TK_CO_OFF);
            co[0] = 0;  // the co-collector's flags (published list, consumed list)
            co[2] = 0;
            for (uint32_t i = 0; i < 4; ++i) {
                co[TK_CO_TAU + i] = 0xFFFFFFFFu;  // no k-th head yet (round parities 0 and 1)
            }
        }
#endif
        (void)ckernel::load_blocking(tickets + 1);  // the zeroes landed before any worker's atomic or write
#ifdef TK_COLLECTOR_CORE
        // the dedicated collector's reader RISC polls the tags too: it starts once they are zeroed (this core's
        // SEM_FREE, never incremented by anyone else here: the collector has no slice)
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FREE)) = 1;
#endif
        // columns >= k of the last output tile: never selected into, zero for every round (<= 31 words per tensor)
        for (uint32_t i = OUT_N; i < OUT_RANKS; ++i) {
            out_values[i] = 0;
            out_indices[i] = 0;
        }
    }

    for (uint32_t round = 0; round < rounds; ++round) {
        {
            MaybeDeviceZoneScope("W-halfread");  // half 1 of the valid rows (NoC 1)
            load_half(round);
        }
        if (round == 0) {
            MaybeDeviceZoneScope("W-zero");
            write_zero_units();
            if (rank == 0) {
                free_slots();  // the tags are zeroed: both slot parities free (rounds 0 and 1)
            }
        }
        if (rank != 0) {
            continue;
        }
        {
            const uint32_t line = first_line + round * line_stride;
            const uint32_t matrix = line / MATRIX_ROWS;
            const uint32_t h = line % MATRIX_ROWS;
            const uint32_t g = matrix * MATRIX_TILE_ROWS + h / TILE_DIM;
            const uint32_t r = h % TILE_DIM;

            // ---- the group's runs -> the line's first k (canonical pairs, in the output's order): every run's
            // head offered to the kept k best as its tag lands, then the kept heads' runs merged ----
            {
                const LandedRuns runs{land + (round % 2) * GROUP_SIZE * SLOT_BYTES};
                volatile tt_l1_ptr uint32_t* round_tags = tags + (round % 2) * GROUP_SIZE;
                const uint32_t tag = round + 1;
#ifdef TK_WALK
                {
                    using aten_sort::key_from_order;
                    using aten_sort::key_order;
                    constexpr uint32_t DONE = 0xFFFFFFFFu;
                    uint32_t m = 0;      // pairs kept
                    uint32_t cur = 0;    // the buffer holding them
                    uint32_t tu = DONE;  // the k-th kept pair (once m == k)
                    uint32_t tp = DONE;
                    {
                        MaybeDeviceZoneScope("W-collect");  // every run's head offered to the sorted k best heads
                        uint32_t* bu = best.u[0];
                        uint32_t* bp = best.p[0];
                        uint8_t* br = best.run;
#ifdef TK_COLLECTOR_CORE
                        // the k-th kept head keys of both collector RISCs ([0] co-collector, [1] this RISC), one pair
                        // per round parity: reset here for round + 2 (its pair is not read before round + 2's tickets
                        // land, which follow this round's merge)
                        volatile tt_l1_ptr uint32_t* co_tau = words(scratch + TK_CO_OFF) + TK_CO_TAU + 2 * (round % 2);
                        constexpr uint32_t HALF_K = (OUT_N + 1) / 2;
                        uint32_t h_own = 0xFFFFFFFFu;  // this RISC's H-th kept head key (none yet)
#endif
#ifdef TK_COLLECTOR_CORE
                        const bool split_c = GROUP_SIZE > 1;  // odd tickets: the dedicated collector's reader RISC
                        const uint32_t c_step = split_c ? 2 : 1;
#else
                        constexpr uint32_t c_step = 1;
#endif
                        for (uint32_t c = 0; c < GROUP_SIZE; c += c_step) {  // in landing (ticket) order
                            do {
                                invalidate_l1_cache();
                            } while (round_tags[c] != tag);
                            invalidate_l1_cache();  // no cached line of the run's slot from before its tag landed
                            volatile tt_l1_ptr uint32_t* rk = words(runs.base + c * SLOT_BYTES);
                            const uint32_t vu = key_order<DESCENDING>(rk[0]);
                            if (vu > tu) {
                                continue;
                            }
#ifdef TK_COLLECTOR_CORE
                            // both RISCs keep >= H = ceil(k/2) heads at or before their published H-th key: a head
                            // strictly behind both is behind k heads (one word each: never torn; stale only weaker)
                            if (split_c) {
                                const uint32_t other = co_tau[0];
                                if (vu > (other > h_own ? other : h_own)) {
                                    continue;
                                }
                            }
#endif
                            const uint32_t vp = rk[RUN_STRIDE];
                            if (vu == tu && vp >= tp) {
                                continue;
                            }
                            uint32_t i = m < OUT_N ? m++ : OUT_N - 1;
                            while (i > 0 && (bu[i - 1] > vu || (bu[i - 1] == vu && bp[i - 1] > vp))) {
                                bu[i] = bu[i - 1];
                                bp[i] = bp[i - 1];
                                br[i] = br[i - 1];
                                --i;
                            }
                            bu[i] = vu;
                            bp[i] = vp;
                            br[i] = c;
#ifdef TK_COLLECTOR_CORE
                            if (split_c && m >= HALF_K) {
                                h_own = bu[HALF_K - 1];
                                co_tau[1] = h_own;
                            }
#endif
                            if (m == OUT_N) {
                                tu = bu[OUT_N - 1];
                                tp = bp[OUT_N - 1];
                            }
                        }
                    }
                    MaybeDeviceZoneScope("W-merge");  // the threshold walk of the kept heads' runs
#ifdef TK_COLLECTOR_CORE
                    if (GROUP_SIZE > 1) {
                        // the co-collector's sorted heads (odd tickets) and this RISC's (even) -> the k best heads
                        volatile tt_l1_ptr uint32_t* co = words(scratch + TK_CO_OFF);
                        {
                            MaybeDeviceZoneScope("W-cowait");
                            do {
                                invalidate_l1_cache();
                            } while (co[0] != tag);
                        }
                        invalidate_l1_cache();
                        const uint32_t mn = co[1];
                        const uint32_t total = m + mn < OUT_N ? m + mn : OUT_N;
                        uint32_t* au = best.u[0];
                        uint32_t* ap = best.p[0];
                        uint32_t* ou = best.u[1];
                        uint32_t* op = best.p[1];
                        uint32_t i = 0;
                        uint32_t j = 0;
                        uint32_t cu = mn > 0 ? co[4] : DONE;
                        uint32_t cp = mn > 0 ? co[4 + OUT_N] : DONE;
                        for (uint32_t o = 0; o < total; ++o) {
                            if (i < m && !(cu < au[i] || (cu == au[i] && cp < ap[i]))) {
                                ou[o] = au[i];
                                op[o] = ap[i];
                                best.snap[o] = best.run[i];
                                ++i;
                            } else {
                                ou[o] = cu;
                                op[o] = cp;
                                best.snap[o] = co[4 + 2 * OUT_N + j];
                                if (++j < mn) {
                                    cu = co[4 + j];
                                    cp = co[4 + OUT_N + j];
                                } else {
                                    cu = DONE;
                                    cp = DONE;
                                }
                            }
                        }
                        // this parity's k-th head keys back to "none" for round + 2 (before its slots are freed)
                        co[TK_CO_TAU + 2 * (round % 2)] = 0xFFFFFFFFu;
                        co[TK_CO_TAU + 2 * (round % 2) + 1] = 0xFFFFFFFFu;
                        (void)ckernel::load_blocking(co + TK_CO_TAU + 2 * (round % 2) + 1);
                        co[2] = tag;  // the co-collector may publish the next round's list
                        m = total;
                        cur = 1;
                        if (m == OUT_N) {
                            tu = ou[OUT_N - 1];
                            tp = op[OUT_N - 1];
                        }
                    } else {
                        for (uint32_t j = 0; j < m; ++j) {
                            best.snap[j] = best.run[j];
                        }
                    }
                    const uint32_t heads_kept = m;
#else
                    const uint32_t heads_kept = m;
                    for (uint32_t j = 0; j < heads_kept; ++j) {
                        best.snap[j] = best.run[j];
                    }
#endif
                    for (uint32_t j = 0; j < heads_kept; ++j) {
                        volatile tt_l1_ptr uint32_t* rk = words(runs.base + best.snap[j] * SLOT_BYTES);
                        volatile tt_l1_ptr uint32_t* rp = rk + RUN_STRIDE;
                        // the run's pairs 1.. that beat the k-th kept pair (all of them while fewer than k are kept)
                        uint32_t len = 0;
                        while (1 + len < OUT_N) {
                            if (m == OUT_N) {
                                const uint32_t vu = key_order<DESCENDING>(rk[1 + len]);
                                if (vu > tu || (vu == tu && rp[1 + len] >= tp)) {
                                    break;
                                }
                            }
                            ++len;
                        }
                        if (len == 0) {
                            continue;
                        }
                        uint32_t* bu = best.u[cur];
                        uint32_t* bp = best.p[cur];
                        if (len <= WALK_INSERT_MAX) {
                            for (uint32_t q = 1; q <= len; ++q) {
                                const uint32_t vu = key_order<DESCENDING>(rk[q]);
                                const uint32_t vp = rp[q];
                                if (m == OUT_N && (vu > tu || (vu == tu && vp >= tp))) {
                                    break;  // an earlier insert of this run raised the k-th
                                }
                                uint32_t i = m < OUT_N ? m++ : OUT_N - 1;
                                while (i > 0 && (bu[i - 1] > vu || (bu[i - 1] == vu && bp[i - 1] > vp))) {
                                    bu[i] = bu[i - 1];
                                    bp[i] = bp[i - 1];
                                    --i;
                                }
                                bu[i] = vu;
                                bp[i] = vp;
                                if (m == OUT_N) {
                                    tu = bu[OUT_N - 1];
                                    tp = bp[OUT_N - 1];
                                }
                            }
                            continue;
                        }
                        // kept[0, m) and the run's [1, 1 + len) -> the other buffer's first min(k, m + len)
                        const uint32_t total = m + len < OUT_N ? m + len : OUT_N;
                        uint32_t* ou = best.u[cur ^ 1];
                        uint32_t* op = best.p[cur ^ 1];
                        uint32_t i = 0;
                        uint32_t q = 1;
                        uint32_t ru = key_order<DESCENDING>(rk[1]);
                        uint32_t rpv = rp[1];
                        for (uint32_t o = 0; o < total; ++o) {
                            if (i < m && !(ru < bu[i] || (ru == bu[i] && rpv < bp[i]))) {
                                ou[o] = bu[i];
                                op[o] = bp[i];
                                ++i;
                            } else {
                                ou[o] = ru;
                                op[o] = rpv;
                                if (++q <= len) {
                                    ru = key_order<DESCENDING>(rk[q]);
                                    rpv = rp[q];
                                } else {
                                    ru = DONE;
                                    rpv = DONE;
                                }
                            }
                        }
                        m = total;
                        cur ^= 1;
                        if (m == OUT_N) {
                            tu = best.u[cur][OUT_N - 1];
                            tp = best.p[cur][OUT_N - 1];
                        }
                    }
                    for (uint32_t i = 0; i < OUT_N; ++i) {
                        out_values[i] = key_from_order<DESCENDING>(best.u[cur][i]);
                        out_indices[i] = best.p[cur][i];
                    }
                }
#else
                heads.size = 0;
                {
                    MaybeDeviceZoneScope("W-collect");           // poll every run's tag in ticket order, offer its head
                    for (uint32_t c = 0; c < GROUP_SIZE; ++c) {  // in landing (ticket) order
                        do {
                            invalidate_l1_cache();
                        } while (round_tags[c] != tag);
                        invalidate_l1_cache();  // no cached line of the run's slot from before its tag landed
                        aten_sort::offer_head<DESCENDING>(runs, c, OUT_N, heads);
                    }
                }
                MaybeDeviceZoneScope("W-merge");  // the loser tree over the kept runs
                aten_sort::select_first<DESCENDING>(
                    aten_sort::CandidateRuns<LandedRuns, OUT_N>{runs, heads},
                    merge_tree,
                    OUT_N,
                    out_values,
                    out_indices);
#endif
            }
            if (round + 2 < rounds) {
                free_slots();  // this parity's slots are free for round + 2
            }

            // ---- restore, nan_patch ----
            MaybeDeviceZoneScope("W-write");  // restore + nan_patch + the output rows
            const uint32_t x_row_first_page = g * TENSOR_LINE_TILES;
            for (uint32_t i = 0; i < OUT_N; ++i) {
                const aten_sort::Restored out =
                    aten_sort::restore_pair<DESCENDING, INT_KEYS>(out_values[i], out_indices[i]);
                out_values[i] = out.value;
                out_indices[i] = out.index;
                if (PATCH_NANS && out.value == aten_sort::CANON_NAN) {
                    patcher.patch(out_values + i, x_row_first_page, r, out.index);
                }
            }
            patcher.flush();
            if constexpr (VALUE_BYTES == 2) {
                // bfloat16: the row's float32 words -> 16-bit words in place (columns >= k re-zeroed first: the
                // previous round's narrowing wrote over the first half of the row)
                for (uint32_t i = OUT_N; i < OUT_RANKS; ++i) {
                    out_values[i] = 0;
                }
                aten_sort::narrow_to_bf16(out_values, OUT_RANKS);
            }
            (void)ckernel::load_blocking(out_indices + (OUT_N - 1));  // the RISC stores landed before the NoC reads
            if constexpr (VALUE_BYTES == 2) {
                (void)ckernel::load_blocking(out_values + (OUT_RANKS / 2 - 1));
            }

            // ---- row r of each output page: two face rows per tensor ----
            const uint32_t row_off = aten_sort::tile_word_offset(r, 0) * sizeof(uint32_t);
            const uint32_t value_row_off = aten_sort::tile_byte_offset<VALUE_BYTES>(r, 0);
            const uint32_t values_l1 = scratch + OUT_OFF;
            const uint32_t indices_l1 = values_l1 + OUT_RANKS * sizeof(uint32_t);
            for (uint32_t j = 0; j < OUT_LINE_TILES; ++j) {
                const uint32_t page = g * OUT_LINE_TILES + j;
                const uint32_t w0 = j * TILE_DIM * sizeof(uint32_t);
                const uint32_t w1 = w0 + FACE_ROW_BYTES;
                const uint32_t v0 = j * TILE_DIM * VALUE_BYTES;
                const uint32_t v1 = v0 + VALUE_ROW_BYTES;
                noc_async_write(values_l1 + v0, values_acc.get_noc_addr(page, value_row_off), VALUE_ROW_BYTES);
                noc_async_write(
                    values_l1 + v1,
                    values_acc.get_noc_addr(page, value_row_off + FACE_DIM * VALUE_ROW_BYTES),
                    VALUE_ROW_BYTES);
                noc_async_write(indices_l1 + w0, indices_acc.get_noc_addr(page, row_off), FACE_ROW_BYTES);
                noc_async_write(indices_l1 + w1, indices_acc.get_noc_addr(page, row_off + FACE_BYTES), FACE_ROW_BYTES);
            }
            noc_async_write_barrier();  // the output row is rebuilt next round
        }
    }
    noc_async_write_barrier();
    // No NoC atomic of this kernel may still be in flight when it returns: the firmware takes the NoC counters when
    // the next kernel starts, and a late atomic response would leave that kernel's count one short (its
    // noc_async_atomic_barrier would never return). The remote semaphore increments above are non-posted.
    noc.async_atomic_barrier();
}

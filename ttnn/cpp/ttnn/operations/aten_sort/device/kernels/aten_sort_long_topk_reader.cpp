// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort long_line_topk reader (op_design.md, long_line_topk; Refinement 4): topk (k <= 64) of a line longer than
// one core's L1, split over a group of GROUP_SIZE cores, rank 0 collecting. Per round (one line per group):
//   1. load: this core's contiguous slice of source tiles [t0, t1), VALID ROW ONLY, packed densely slab by slab (64
//      source tiles per slab, aten_sort_dataflow_common.h read_dense_rows). Compute canonicalizes every slab and sorts
//      each of its 32 columns (64 pairs) in the global order into cb_run_*. Split reads (SPLIT_READS, Refinement 6):
//      the scattered 64-B valid-row reads are bound by the DRAM endpoints' request rate per NoC, so this RISC reads
//      half 0 of every row (columns 0..15) on its NoC while the writer's RISC reads half 1 (columns 16..31) on the
//      other: the slab's address goes to the writer in a cb_half_go page, the writer's cb_half_done page says its
//      half landed, and only then is the slab pushed to compute (this RISC stays cb_x_tiles' only producer).
//   2. select: the slice's first k canonical pairs, merged on this RISC from the slab's 32 sorted column runs and the
//      running run of the slice's previous slabs (k-way loser tree in local memory, select_first) into a staging run
//      (ping-pong by slab).
//   3. gather: the staging run (k keys, then k positions) unicast into slot (round parity, ticket) of the collector's
//      landing area, then (after the write barrier) round + 1 into the slot's arrival tag word. The ticket is this
//      run's arrival order (Refinement 6): a NoC atomic increment-and-get on the collector's ticket counter of the
//      round parity, issued before the last select (its round trip hidden behind it), so the collector takes the runs
//      in landing order, polling one tag at a time. Round r's tickets on a parity start at (r / 2) GROUP_SIZE. A slot
//      is reused two rounds later. SEM_FREE (incremented by the collector's writer on every core of the group): once
//      when it has zeroed the tags and counters (every worker waits for it before its first ticket), then after each
//      round it merged that has a successor two rounds on (round r >= 2 takes its ticket after the merge of r - 2,
//      when every ticket of round r - 2 is taken).
// The collector's writer (aten_sort_long_topk_writer.cpp) merges the group's runs, restores and writes the line's k.
// Stability is not required (topk's tie order is free), but every comparison orders (key, position) pairs, the
// network's total order, so the k selected are a valid answer and ties at the k-th place resolve consistently.
//
// Structure note: a separate kernel from aten_sort_long_reader.cpp (long_line_sort): the gather + k-way select protocol
// shares no per-round stage with the splitter exchange; the shared pieces (dense load, pair order) live in
// aten_sort_dataflow_common.h / aten_sort_common.h.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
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
constexpr uint32_t OUT_N = get_compile_time_arg_val(6);       // k: each core's candidate run length
constexpr uint32_t RUN_STRIDE = get_compile_time_arg_val(7);  // words per array of a run slot (k, 16-B granules)
constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(8);
constexpr uint32_t cb_run_keys = get_compile_time_arg_val(9);
constexpr uint32_t cb_run_pos = get_compile_time_arg_val(10);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(11);
constexpr uint32_t LAND_OFF = get_compile_time_arg_val(12);     // byte offsets in cb_scratch (same on every core)
constexpr uint32_t STAGE_OFF = get_compile_time_arg_val(13);    // 2 staging runs (ping-pong)
constexpr uint32_t TAGS_OFF = get_compile_time_arg_val(14);     // 2 x GROUP_SIZE arrival tag words (the collector's)
constexpr uint32_t TICKETS_OFF = get_compile_time_arg_val(15);  // 2 ticket counters (the collector's), one per parity
constexpr uint32_t RET_OFF = get_compile_time_arg_val(16);      // this core's atomic return word (its ticket)
constexpr uint32_t SEM_FREE = get_compile_time_arg_val(17);
constexpr bool SPLIT_READS = get_compile_time_arg_val(18) != 0;  // half 1 of every valid row read by the writer's RISC
constexpr uint32_t cb_half_go = get_compile_time_arg_val(19);    // this RISC -> writer: a slab's L1 address
constexpr uint32_t cb_half_done = get_compile_time_arg_val(20);  // writer -> this RISC: its half of the slab landed
// x's dtype (Refinement 7, aten_sort_common.h KIND_*): a bfloat16 x's rows land as 32-B face rows and are widened to
// float32 words on this RISC before compute gets the dense tile (aten_sort_dataflow_common.h read_dense_rows)
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(21);
constexpr auto x_args = TensorAccessorArgs<aten_sort_args::topk_reader_ct::COUNT>();

using aten_sort::TILE_DIM;
constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t X_ELEM_BYTES = aten_sort::value_bytes(VALUE_KIND);
constexpr uint32_t X_TILE_BYTES = aten_sort::TILE_DIM * aten_sort::TILE_DIM * X_ELEM_BYTES;
constexpr uint32_t TILE_WORDS = 1024;
constexpr uint32_t SLAB_DENSE_TILES = 2;                             // load_dense_slab / the compute's slab
constexpr uint32_t SLAB_SOURCE_TILES = SLAB_DENSE_TILES * TILE_DIM;  // source tiles (dense rows) per slab
constexpr uint32_t COLUMNS = TILE_DIM;                               // sorted column runs per slab
constexpr uint32_t COLUMN_LEN = SLAB_DENSE_TILES * TILE_DIM;         // pairs per column run
constexpr uint32_t RUN_LEN = OUT_N;
constexpr uint32_t SLOT_BYTES = 2 * RUN_STRIDE * sizeof(uint32_t);  // keys, then positions
static_assert(RUN_LEN >= 1 && RUN_LEN <= COLUMN_LEN && RUN_STRIDE >= RUN_LEN, "long_line_topk: k <= 64");
constexpr bool INT_KEYS = VALUE_KIND == aten_sort::KIND_INT32;
// Raw column runs (Perf 1): compute sorts x's raw sign-magnitude words (aten_sort_net.h raw::dense_tile, always
// descending: an ascending topk flipped the signs) with position words 2 p; only a column's first k can win, but an
// int32 column is read whole: the sentinel word 0xFFFFFFFF ties with the bottom int32 class (INT_MIN descending /
// INT_MAX ascending), so a sentinel can precede a real pair of that class (select_first_raw_skip skips it).
constexpr uint32_t COL_LEN = INT_KEYS ? COLUMN_LEN : RUN_LEN;
// Perf 2 (hftopk_tail): compute reduced the slab's 32 column runs to 8 (aten_sort_net.h reduce_top64): columns 0, 2,
// .., 14, each the first k of 4 source columns, in the network order (float / bfloat16; int32 keeps 32 runs: its
// sentinel ties a real class, so a reduction max step could keep a sentinel over a real pair — incorrect). With
// k <= 32 the lane-column levels reduce them to ONE run, tile column 14 (reduce_top32_one).
constexpr bool ONE_RUN = !INT_KEYS && OUT_N <= 32;
constexpr uint32_t RUNS = INT_KEYS ? COLUMNS : (ONE_RUN ? 1 : 8);
constexpr uint32_t RUN_COL_STEP = INT_KEYS ? 1 : 2;
constexpr uint32_t RUN_COL0 = ONE_RUN ? 14 : 0;

// the co-collector area (TK_CO_OFF, words): [0] published flag, [1] count, [2] consumed flag, then the kept lists, then
// the two collector RISCs' k-th head keys per round parity (shared thresholds: a head behind both is behind k heads)
#define TK_CO_TAU (4 + 3 * OUT_N)

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// A RISC store can retire before it lands in L1; read the last one back before the NoC reads it.
inline void stores_landed(uint32_t addr) { (void)ckernel::load_blocking(words(addr)); }

// The runs of one sorted slab: its 32 columns (rank q of column c at tile q / 32, row q % 32, column c of the cb_run
// pages) and, after the slice's first slab, the running run of the previous slabs (contiguous keys / positions).
struct SlabRuns {
    static constexpr bool CACHED_HEADS = false;
    volatile tt_l1_ptr uint32_t* slab_keys;  // cb_run_keys: 2 tiles
    volatile tt_l1_ptr uint32_t* slab_pos;   // cb_run_pos: 2 tiles
    volatile tt_l1_ptr uint32_t* running_keys;
    volatile tt_l1_ptr uint32_t* running_pos;
    uint32_t running;  // 0 (first slab) or RUN_LEN

    static uint32_t word(uint32_t c, uint32_t q) {
        return (q / TILE_DIM) * TILE_WORDS + aten_sort::tile_word_offset(q % TILE_DIM, RUN_COL0 + c * RUN_COL_STEP);
    }
    uint32_t count() const { return RUNS + (running != 0 ? 1 : 0); }
    uint32_t len(uint32_t r) const { return r < RUNS ? COL_LEN : running; }
    uint32_t key(uint32_t r, uint32_t q) const { return r < RUNS ? slab_keys[word(r, q)] : running_keys[q]; }
    uint32_t pos(uint32_t r, uint32_t q) const { return r < RUNS ? slab_pos[word(r, q)] : running_pos[q]; }
};

aten_sort::SelectTree<RUNS + 1> select_tree;  // local memory: the column runs + the running run

#ifdef TK_COLLECTOR_CORE
// TK_COLLECTOR_CORE (Perf 2, hftopk_tail): the collector core's reader RISC takes the odd tickets of every round
// (the collector's writer RISC the even ones): the k best heads among them, sorted (order words, positions, slots),
// published in cb_scratch at TK_CO_OFF (flag = round + 1, count, then the three arrays) for the writer's merge + walk.
struct CoHeads {
    uint32_t u[OUT_N];
    uint32_t p[OUT_N];
    uint8_t run[OUT_N];
};
CoHeads co_heads;
#endif

// A raw (network-order) key and its position word 2 p -> the canonical pair the collector merges (aten_sort_common.h
// encoding; the scalar twin of aten_sort_sfpu.h canonical_pair, undoing the raw canonicalize's sign flip / NaN fold).
inline void raw_to_canonical(uint32_t r, uint32_t p2, uint32_t& key, uint32_t& pos) {
    using namespace aten_sort;
    if (p2 == SENT_POS) {
        key = sent_key(DESCENDING);
        pos = SENT_POS;
        return;
    }
    const uint32_t w = DESCENDING ? r : (r ^ SIGN_BIT);
    const uint32_t sign = w >> 31;
    constexpr uint32_t D = DESCENDING ? 1u : 0u;
    if constexpr (INT_KEYS) {
        key = (((w << 1) >> 2) + KEY_EXP_ONE) | (sign << 31);
        pos = ((((int_to_sm(w) & 1u) ^ D)) << TIE_BIT) | p2;
    } else {
        const uint32_t mag = w & MAG_MASK;
        if (mag == 0) {
            key = 0;
            pos = p2 | sign;
        } else if (mag > INF_MAG) {
            key = NAN_KEY;
            pos = p2;
        } else {
            key = ((mag >> 1) + KEY_EXP_ONE) | (sign << 31);
            pos = ((((w ^ sign) & 1u) ^ D) << TIE_BIT) | p2;
        }
    }
}

// The slice's final select on raw float / bfloat16 runs (the sentinel word is strictly the smallest): select_first's
// tree in the network order (key_order<true>), every output pair converted to the canonical encoding.
template <typename Runs, uint32_t MAX_RUNS>
inline void select_first_raw_final(
    const Runs& runs,
    aten_sort::SelectTree<MAX_RUNS>& t,
    uint32_t count,
    volatile tt_l1_ptr uint32_t* out_keys,
    volatile tt_l1_ptr uint32_t* out_pos) {
    using aten_sort::key_from_order;
    using aten_sort::key_order;
    constexpr uint32_t DONE = aten_sort::SelectTree<MAX_RUNS>::DONE;
    const uint32_t n = runs.count();
    uint32_t leaves = 1;
    while (leaves < n) {
        leaves <<= 1;
    }
    for (uint32_t r = 0; r < leaves; ++r) {
        t.q[r] = 0;
        if (r < n && runs.len(r) > 0) {
            t.u[r] = key_order<true>(runs.key(r, 0));
            t.pos[r] = runs.pos(r, 0);
        } else {
            t.u[r] = DONE;
            t.pos[r] = DONE;
        }
    }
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
            break;
        }
        uint32_t ck;
        uint32_t cp;
        raw_to_canonical(key_from_order<true>(wu), wp, ck, cp);
        out_keys[o] = ck;
        out_pos[o] = cp;
        if (o + 1 == count) {
            break;
        }
        const uint32_t q = t.q[w] + 1u;
        t.q[w] = q;
        if (q < runs.len(w)) {
            wu = key_order<true>(runs.key(w, q));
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

// int32 raw runs: a sentinel pair (position word SENT_POS) is never emitted while a real pair is left — it is skipped
// as its run advances (it ties with the bottom int32 class, above); the output is padded with sentinels when the runs
// hold fewer than count real pairs. FINAL: every output pair converted to the canonical encoding, else raw (the next
// slab's running run).
template <bool FINAL, typename Runs, uint32_t MAX_RUNS>
inline void select_first_raw_skip(
    const Runs& runs,
    aten_sort::SelectTree<MAX_RUNS>& t,
    uint32_t count,
    volatile tt_l1_ptr uint32_t* out_keys,
    volatile tt_l1_ptr uint32_t* out_pos) {
    using aten_sort::key_from_order;
    using aten_sort::key_order;
    using aten_sort::SENT_POS;
    constexpr uint32_t DONE = aten_sort::SelectTree<MAX_RUNS>::DONE;
    const uint32_t n = runs.count();
    uint32_t leaves = 1;
    while (leaves < n) {
        leaves <<= 1;
    }
    for (uint32_t r = 0; r < leaves; ++r) {
        uint32_t q = 0;
        uint32_t p = DONE;
        if (r < n) {
            const uint32_t len = runs.len(r);
            for (; q < len; ++q) {
                p = runs.pos(r, q);
                if (p != SENT_POS) {
                    break;
                }
            }
            if (q == len) {
                p = DONE;
            }
        }
        t.q[r] = q;
        t.pos[r] = p;
        t.u[r] = p == DONE ? DONE : key_order<true>(runs.key(r, q));
    }
    for (uint32_t i = leaves - 1; i >= 1; --i) {
        const uint32_t a = 2 * i >= leaves ? 2 * i - leaves : t.win[2 * i];
        const uint32_t b = 2 * i + 1 >= leaves ? 2 * i + 1 - leaves : t.win[2 * i + 1];
        const bool b_first = t.u[b] < t.u[a] || (t.u[b] == t.u[a] && t.pos[b] < t.pos[a]);
        t.win[i] = b_first ? b : a;
        t.node[i] = b_first ? a : b;
    }
    uint32_t w = leaves > 1 ? t.win[1] : 0;
    uint32_t o = 0;
    for (; o < count; ++o) {
        uint32_t wu = t.u[w];
        uint32_t wp = t.pos[w];
        if (wp == DONE) {
            break;  // every run exhausted
        }
        if constexpr (FINAL) {
            uint32_t ck;
            uint32_t cp;
            raw_to_canonical(key_from_order<true>(wu), wp, ck, cp);
            out_keys[o] = ck;
            out_pos[o] = cp;
        } else {
            out_keys[o] = key_from_order<true>(wu);
            out_pos[o] = wp;
        }
        if (o + 1 == count) {
            ++o;
            break;
        }
        uint32_t q = t.q[w] + 1u;
        const uint32_t len = runs.len(w);
        wp = DONE;
        for (; q < len; ++q) {
            const uint32_t p = runs.pos(w, q);
            if (p != SENT_POS) {
                wp = p;
                break;
            }
        }
        t.q[w] = q;
        wu = wp == DONE ? DONE : key_order<true>(runs.key(w, q));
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
    for (; o < count; ++o) {
        out_keys[o] = FINAL ? aten_sort::sent_key(DESCENDING) : 0xFFFFFFFFu;
        out_pos[o] = SENT_POS;
    }
}

}  // namespace

void kernel_main() {
    namespace rt = aten_sort_args::topk_reader_rt;
    const uint32_t x_addr = get_common_arg_val<uint32_t>(aten_sort_args::topk_reader_common::X_ADDR);
    // rt::RANK: the rank (the slot a run lands in is its ticket, not its rank)
    const uint32_t rounds = get_arg_val<uint32_t>(rt::ROUNDS);
    const uint32_t first_line = get_arg_val<uint32_t>(rt::FIRST_LINE);
    const uint32_t line_stride = get_common_arg_val<uint32_t>(aten_sort_args::topk_reader_common::LINE_STRIDE);
    const uint32_t t0 = get_arg_val<uint32_t>(rt::T0);
    const uint32_t t1 = get_arg_val<uint32_t>(rt::T1);
    // NoC x | y << 16 of the group's collector (rank 0): the group's word, first_line its index
    const uint32_t coord_xy = get_common_arg_val<uint32_t>(aten_sort_args::topk_reader_common::COORDS + first_line);

    const auto x_acc = TensorAccessor(x_args, x_addr, X_TILE_BYTES);
    Noc noc;
    Semaphore<> freed(SEM_FREE);

    const uint32_t scratch = get_write_ptr(cb_scratch);
    const uint32_t land = scratch + LAND_OFF;
    const uint32_t stage = scratch + STAGE_OFF;
    const uint32_t slabs = (t1 - t0 + SLAB_SOURCE_TILES - 1) / SLAB_SOURCE_TILES;
    const uint32_t coord_x = coord_xy & 0xFFFF;
    const uint32_t coord_y = coord_xy >> 16;

    auto stage_keys = [&](uint32_t i) { return words(stage + i * SLOT_BYTES); };
    auto stage_pos = [&](uint32_t i) { return words(stage + i * SLOT_BYTES + RUN_STRIDE * sizeof(uint32_t)); };

    // Slab j's sorted columns (+ the running run in stage (j + 1) % 2) -> the slice's first k so far, in stage j % 2.
    auto select_slab = [&](uint32_t j) {
        cb_wait_front(cb_run_keys, SLAB_DENSE_TILES);
        cb_wait_front(cb_run_pos, SLAB_DENSE_TILES);
        const SlabRuns runs{
            words(get_read_ptr(cb_run_keys)),
            words(get_read_ptr(cb_run_pos)),
            stage_keys((j + 1) % 2),
            stage_pos((j + 1) % 2),
            j > 0 ? RUN_LEN : 0};
        // raw runs (Perf 1): merged in the network order; the slice's last slab converts its run to canonical pairs
        const bool final_run = j + 1 == slabs;
        if constexpr (INT_KEYS) {
            if (final_run) {
                select_first_raw_skip<true>(runs, select_tree, RUN_LEN, stage_keys(j % 2), stage_pos(j % 2));
            } else {
                select_first_raw_skip<false>(runs, select_tree, RUN_LEN, stage_keys(j % 2), stage_pos(j % 2));
            }
        } else if (final_run) {
            select_first_raw_final(runs, select_tree, RUN_LEN, stage_keys(j % 2), stage_pos(j % 2));
        } else {
            aten_sort::select_first<true>(runs, select_tree, RUN_LEN, stage_keys(j % 2), stage_pos(j % 2));
        }
        cb_pop_front(cb_run_keys, SLAB_DENSE_TILES);
        cb_pop_front(cb_run_pos, SLAB_DENSE_TILES);
    };

#ifdef TK_COLLECTOR_CORE
    // the odd tickets of `round`: their heads -> the sorted k best, published at TK_CO_OFF for the writer's merge
    auto co_collect = [&](uint32_t round) {
        MaybeDeviceZoneScope("R-cocollect");
        using aten_sort::key_order;
        constexpr uint32_t DONE = 0xFFFFFFFFu;
        const uint32_t land_r = land + (round % 2) * GROUP_SIZE * SLOT_BYTES;
        volatile tt_l1_ptr uint32_t* tags_r = words(scratch + TAGS_OFF) + (round % 2) * GROUP_SIZE;
        const uint32_t tag = round + 1;
        uint32_t m = 0;
        uint32_t tu = DONE;
        uint32_t tp = DONE;
        uint32_t* bu = co_heads.u;
        uint32_t* bp = co_heads.p;
        uint8_t* br = co_heads.run;
        // [0]: this RISC's k-th kept head key, [1]: the writer RISC's (both reset per round by the writer, see there)
        volatile tt_l1_ptr uint32_t* co_tau = words(scratch + TK_CO_OFF) + TK_CO_TAU + 2 * (round % 2);
        constexpr uint32_t HALF_K = (OUT_N + 1) / 2;
        uint32_t h_own = 0xFFFFFFFFu;
        for (uint32_t c = 1; c < GROUP_SIZE; c += 2) {
            do {
                invalidate_l1_cache();
            } while (tags_r[c] != tag);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* rk = words(land_r + c * SLOT_BYTES);
            const uint32_t vu = key_order<DESCENDING>(rk[0]);
            if (vu > tu) {
                continue;
            }
            {
                const uint32_t other = co_tau[1];  // the writer RISC's H-th kept head key
                if (vu > (other > h_own ? other : h_own)) {
                    continue;
                }
            }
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
            if (m >= HALF_K) {
                h_own = bu[HALF_K - 1];
                co_tau[0] = h_own;
            }
            if (m == OUT_N) {
                tu = bu[OUT_N - 1];
                tp = bp[OUT_N - 1];
            }
        }
        volatile tt_l1_ptr uint32_t* co = words(scratch + TK_CO_OFF);
        // the writer read the previous round's list (co[2] = that round + 1) before this one is written
        while (round > 0) {
            invalidate_l1_cache();
            if (co[2] == round) {
                break;
            }
        }
        for (uint32_t i = 0; i < m; ++i) {
            co[4 + i] = bu[i];
            co[4 + OUT_N + i] = bp[i];
            co[4 + 2 * OUT_N + i] = br[i];
        }
        co[1] = m;
        stores_landed(reinterpret_cast<uint32_t>(co + 1));
        co[0] = tag;
    };
#endif
#ifdef TK_COLLECTOR_CORE
    // TK_COLLECTOR_CORE (Perf 2, hftopk_tail): rank 0 is the group's dedicated collector core (no slice): this RISC
    // takes the odd tickets of every round from the first arrival on, the writer's RISC the even ones
    if (get_arg_val<uint32_t>(rt::RANK) == 0) {
        {
            MaybeDeviceZoneScope("R-cozero");  // the writer zeroed the tags (stale tags of an earlier program)
            freed.wait_min(1);
        }
        for (uint32_t round = 0; round < rounds; ++round) {
            co_collect(round);
        }
        return;
    }
#endif
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t line = first_line + round * line_stride;
        const uint32_t matrix = line / MATRIX_ROWS;
        const uint32_t h = line % MATRIX_ROWS;
        const uint32_t g = matrix * MATRIX_TILE_ROWS + h / TILE_DIM;
        const uint32_t r = h % TILE_DIM;
        const uint32_t row_first_page = g * TENSOR_LINE_TILES;
        const uint32_t src_row_off = aten_sort::tile_byte_offset<X_ELEM_BYTES>(r, 0);  // face 0 / 2, row r % 16

        // ---- 1 + 2: load slab s while compute sorts slab s - 1, then select from it ----
        for (uint32_t s = 0; s <= slabs; ++s) {
            if (s < slabs) {
                MaybeDeviceZoneScope("R-load");  // half 0 of the slab's valid rows (NoC 0) + per-tile handoffs
                const uint32_t first = t0 + SLAB_SOURCE_TILES * s;
                if constexpr (SPLIT_READS) {
                    cb_reserve_back(cb_x_tiles, SLAB_DENSE_TILES);
                    const uint32_t slab_l1 = get_write_ptr(cb_x_tiles);
                    cb_reserve_back(cb_half_go, 1);
                    volatile tt_l1_ptr uint32_t* go = words(get_write_ptr(cb_half_go));
                    go[0] = slab_l1;
                    stores_landed(reinterpret_cast<uint32_t>(go));
                    cb_push_back(cb_half_go, 1);
                    // each dense tile to compute once both halves of it landed (compute canonicalizes tile 0 while
                    // tile 1 is in flight)
                    aten_sort::read_half_slab_by_tile<X_ELEM_BYTES>(
                        x_acc, slab_l1, row_first_page, src_row_off, first, t1, 0, [&](uint32_t u) {
                            cb_wait_front(cb_half_done, 1);
                            cb_pop_front(cb_half_done, 1);
                            if constexpr (X_ELEM_BYTES == 2) {
                                aten_sort::widen_dense_rows(slab_l1, src_row_off, first, t1, u, u + 1);
                            }
                            cb_push_back(cb_x_tiles, 1);
                        });
                } else {
                    aten_sort::load_dense_slab<X_ELEM_BYTES>(x_acc, cb_x_tiles, row_first_page, src_row_off, first, t1);
                }
            }
            if (s > 0) {
                if (s == slabs) {
                    // this run's ticket: the slot is free (round - 2 merged) and every earlier ticket of the parity
                    // taken; the increment-and-get returns the counter into RET_OFF, collected after the select
                    {
                        MaybeDeviceZoneScope("R-slotwait");
                        freed.wait_min(round < 2 ? 1 : round);
                    }
                    {
                        // Perf 2 (hftopk_tail): the ticket once the last slab is sorted (the select's duration is about
                        // the same on every core, the sort's start is not): tickets follow the landing order more
                        // closely
                        MaybeDeviceZoneScope("R-sortwait");
                        cb_wait_front(cb_run_keys, SLAB_DENSE_TILES);
                        cb_wait_front(cb_run_pos, SLAB_DENSE_TILES);
                    }
                    noc_fast_atomic_increment<noc_mode, /*program_ret_addr=*/true>(
                        noc_index,
                        write_at_cmd_buf,
                        get_noc_addr(coord_x, coord_y, scratch + TICKETS_OFF + (round % 2) * sizeof(uint32_t)),
                        NOC_UNICAST_WRITE_VC,
                        1,
                        31,
                        false,
                        false,
                        scratch + RET_OFF);
                }
                MaybeDeviceZoneScope("R-select");  // the slab's column runs (incl. the wait for its sort)
                select_slab(s - 1);
            }
        }

        // ---- 3: the run -> the collector's slot (round parity, ticket), then its arrival tag ----
        MaybeDeviceZoneScope("R-gather");  // ticket return + the run's unicast + its tag
        const uint32_t run = (slabs - 1) % 2;
        stores_landed(reinterpret_cast<uint32_t>(stage_pos(run) + (RUN_LEN - 1)));
        noc_async_atomic_barrier();  // the ticket returned
        aten_sort::restore_atomic_ret_addr();
        const uint32_t ticket = words(scratch + RET_OFF)[0] - (round / 2) * GROUP_SIZE;
        const uint32_t slot = (round % 2) * GROUP_SIZE + ticket;
        noc_async_write(stage + run * SLOT_BYTES, get_noc_addr(coord_x, coord_y, land + slot * SLOT_BYTES), SLOT_BYTES);
        noc_async_write_barrier();  // the run landed before its tag
        noc_inline_dw_write(get_noc_addr(coord_x, coord_y, scratch + TAGS_OFF + slot * sizeof(uint32_t)), round + 1);
    }
    noc_async_write_barrier();
}

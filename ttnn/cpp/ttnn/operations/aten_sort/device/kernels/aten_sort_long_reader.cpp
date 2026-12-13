// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort long_line_sort reader (op_design.md, long_line_sort; Refinement 2): a line longer than one core's L1 is
// sorted by a group of GROUP_SIZE cores with a splitter (sample-sort) exchange. Per round (one line per group):
//   1. load: this core's contiguous slice of source tiles [t0, t1), VALID ROW ONLY (row r of each tile: two 64-B face
//      rows), packed densely (source tile t0 + 32 u + R -> row R of dense tile u) into cb_x_tiles, slab by slab.
//      Compute sorts it into this core's run (cb_run_*: canonical (key, position) pairs, ONE sequence).
//   2. regular samples: SAMPLES pairs at local ranks i m / SAMPLES -> the coordinator's sample block (slot = rank),
//      one semaphore increment. The coordinator fills the rest of the block with sentinels, its compute sorts it, and
//      it multicasts the GROUP_SIZE - 1 splitters (samples at ranks SAMPLES b) with the multicast helper.
//   3. counts: lower bound of every splitter in the run -> the row lo[0..GROUP_SIZE] (lo[b] = elements below splitter
//      b) -> the coordinator's table (one semaphore increment); the coordinator multicasts the table.
//   4. bucket b = this core's rank: from every core c the ranks [lo_c[b], lo_c[b+1]) of c's run, pulled by NoC reads
//      into cb_land (4-word granular: the up-to-3 neighbours at either end are overwritten with sentinels). The
//      bucket's first global rank g_b = sum_c lo_c[b]; delta = g_b mod 32 low sentinels lead it, so after compute's
//      sort the block's rank 0 is global rank g_b - delta, a whole output chunk; the writer takes those delta places
//      from the left neighbour. The block size T_C (power of 2 tiles) goes to compute through cb_ctrl, the bucket
//      geometry to the writer through cb_wctrl.
// Stability: every sample, splitter, bucket and comparison orders (key, position) pairs, never keys alone.
// Ordering of the cross-core buffers: the run is double-buffered by round parity (a core pops round k's run once it
// holds round k+1's table, i.e. after every core finished pulling round k); the sample block, splitters and table
// are single-buffered (each round's writes into them causally follow the previous round's use).

// Perf 2 (hftopp_exchange; perf_experiments/hftopp_exchange, hf_topp 148.8 -> 139.8 us median, the chain alone
// 131.9 -> 119.3 us): the RISC work between the splitters and the bucket's block sort.
//   - linear copy: while this RISC waits for the sample pool / sort (~20 us idle), the run is restaged rank-linear
//     (rank j at word j of a keys / positions copy in cb LS_CB_LIN, double-buffered by round parity) by local NoC
//     reads of its face rows: the search addresses ranks directly and every bucket piece is ONE read per array (the
//     block layout split a piece at every 16-rank face row: ~1.7 reads per piece per array);
//   - search (both RISCs): a face-row index of the copy in local memory + a branch-free in-row bisection
//     (aten_sort_dataflow_common.h splitter_bounds_lin): 12.1 -> 7.3 us per RISC;
//   - plan fused with the pulls: the table's column is read as the greedy placement needs it, each placed piece is
//     published (plan entry, fence, count word) and pulled at once — while zero rows are pending by both RISCs from
//     one claim word (both arrays per piece; this RISC helps only while the writer lags PULL_HELP_AHEAD pieces
//     behind), else keys here and positions on the writer's RISC; the gap / lead sentinels written by the placement;
//   - writer check-in (words at LS_CHECKIN_OFF in cb_scratch): a pull task the writer never started is closed without
//     waiting for it; the writer claims a piece only once its NoC-1 writes are all sent (the slowest cores' tail).
//   - (hftopp_tail) W3 starts once every reader of the group has its last bucket landed (a group barrier: semaphore
//     LS_SEM_PULLED on the coordinator + one 16-B multicast): no NoC-0 zero-row write meets a bucket pull.
// Helper bypass: no kernel_lib helper covers a RISC search of an L1 run or a placed bucket pull (the op hand-writes
// both); the reads use the dataflow API's stateful pair noc_async_read_set_state / noc_async_read_with_state, the gate
// the op's raw status helper aten_sort::writes_sent(). The two cross-RISC handshakes rely on in-order L1 stores + a
// fence (publication) and store / load_blocking / invalidate (check-in), verified on device.

#include <cstdint>
#include <initializer_list>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "ckernel.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

#include "aten_sort_args.hpp"
#include "aten_sort_common.h"
#include "aten_sort_dataflow_common.h"
#include "aten_sort_perf_zones.h"

using namespace dataflow_kernel_lib;

namespace {

constexpr uint32_t TENSOR_LINE_TILES = get_compile_time_arg_val(0);
constexpr uint32_t LINE_N = get_compile_time_arg_val(1);
constexpr uint32_t MATRIX_ROWS = get_compile_time_arg_val(2);
constexpr uint32_t MATRIX_TILE_ROWS = get_compile_time_arg_val(3);
constexpr bool DESCENDING = get_compile_time_arg_val(4) != 0;
constexpr uint32_t GROUP_SIZE = get_compile_time_arg_val(5);
constexpr uint32_t SAMPLES = get_compile_time_arg_val(6);
constexpr uint32_t T_A = get_compile_time_arg_val(7);
constexpr uint32_t T_S = get_compile_time_arg_val(8);
constexpr uint32_t LAND_CAP = get_compile_time_arg_val(9);
constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(10);
constexpr uint32_t cb_run_keys = get_compile_time_arg_val(11);
constexpr uint32_t cb_run_pos = get_compile_time_arg_val(12);
constexpr uint32_t cb_land_keys = get_compile_time_arg_val(13);
constexpr uint32_t cb_land_pos = get_compile_time_arg_val(14);
constexpr uint32_t cb_samp_keys = get_compile_time_arg_val(15);
constexpr uint32_t cb_samp_pos = get_compile_time_arg_val(16);
constexpr uint32_t cb_samp_sorted_keys = get_compile_time_arg_val(17);
constexpr uint32_t cb_samp_sorted_pos = get_compile_time_arg_val(18);
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(19);
constexpr uint32_t cb_wctrl = get_compile_time_arg_val(20);
constexpr uint32_t cb_sentinel = get_compile_time_arg_val(21);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(22);
constexpr uint32_t TABLE_OFF = get_compile_time_arg_val(23);     // byte offsets in cb_scratch (16-B aligned)
constexpr uint32_t TABLE_STRIDE = get_compile_time_arg_val(24);  // words per table row (>= GROUP_SIZE + 1)
constexpr uint32_t SPLIT_OFF = get_compile_time_arg_val(25);     // splitter keys, then positions (SPLIT_STRIDE each)
constexpr uint32_t SPLIT_STRIDE = get_compile_time_arg_val(26);  // words
constexpr uint32_t STAGE_OFF = get_compile_time_arg_val(27);     // sample keys, sample positions, lo row
constexpr uint32_t SEM_SAMPLES = get_compile_time_arg_val(28);
constexpr uint32_t SEM_TABLE = get_compile_time_arg_val(29);
// x's dtype (Refinement 7, aten_sort_common.h KIND_*): a bfloat16 x's rows land as 32-B face rows and are widened to
// float32 words on this RISC before compute gets the dense tiles (aten_sort_dataflow_common.h read_dense_rows)
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(30);
// Split reads (Refinement 8, as long_line_topk's): half 0 of every valid row on this RISC's NoC, half 1 by the writer's
// RISC on its NoC into the slab this RISC names in a cb_half_go page (a cb_half_done page per dense tile once landed).
constexpr bool SPLIT_READS = get_compile_time_arg_val(31) != 0;
constexpr uint32_t cb_half_go = get_compile_time_arg_val(32);
constexpr uint32_t cb_half_done = get_compile_time_arg_val(33);
// Sample pool (Refinement 8): POOL_SORTERS = 1, the coordinator sorts every sample (one T_S block) and picks the
// splitters; 2, ranks [0, HALF) send their samples to rank 0 and ranks [HALF, GROUP_SIZE) to rank HALF, each sorts its
// half (one T_S block each, in parallel), rank 0 multicasts both sorted halves (cb_pool: A keys, B keys, A positions, B
// positions), every rank b >= 1 picks splitter b (pool rank SAMPLES b) by a co-rank search of the two halves and
// writes it into rank 0's splitter array (+ SEM_SPLITTERS), and rank 0 multicasts the splitters.
constexpr uint32_t POOL_SORTERS = get_compile_time_arg_val(34);
constexpr uint32_t HALF = get_compile_time_arg_val(35);
constexpr uint32_t cb_pool = get_compile_time_arg_val(36);
constexpr uint32_t SEM_POOL = get_compile_time_arg_val(37);       // rank 0: the second sorted half landed
constexpr uint32_t SEM_SPLITTERS = get_compile_time_arg_val(38);  // rank 0: splitters written
// Writer assist (Refinement 8): the writer's RISC takes the splitter searches [SEARCH_SPLIT, GROUP_SIZE) and the
// positions' bucket pulls (cb_task pages; one cb_task_done page each), the plan in cb_scratch at PLAN_OFF.
constexpr bool WRITER_ASSIST = get_compile_time_arg_val(39) != 0;
constexpr uint32_t cb_task = get_compile_time_arg_val(40);
constexpr uint32_t cb_task_done = get_compile_time_arg_val(41);
constexpr uint32_t PLAN_OFF = get_compile_time_arg_val(42);
// Zero-row gate (Refinement 8): the writers' zero rows (~38 MB of DRAM writes on hf_topp) start only once every core
// of the group loaded its slice (round 0: SEM_LOADED on the coordinator, a 16-B multicast, a cb_zero_go page to this
// core's writer), so no load competes with them for the DRAM and NoC 1. The readers wait for the sort anyway.
constexpr bool ZERO_GATE = get_compile_time_arg_val(43) != 0;
constexpr uint32_t cb_zero_go = get_compile_time_arg_val(44);
constexpr uint32_t SEM_LOADED = get_compile_time_arg_val(45);
constexpr uint32_t GATE_OFF = get_compile_time_arg_val(46);  // 16 B in cb_scratch (the multicast payload)
constexpr uint32_t SEARCH_SPLIT = aten_sort::long_search_split(GROUP_SIZE, WRITER_ASSIST);  // here: [1, it)
// Zero-row help (Perf 1; Refinement 8's parked page-sharing, now the one path wherever zero rows exist): the core's
// zero rows are shared with the writer's RISC from both ends in sub-units — 4 per page, a tensor's two spans each
// (aten_sort::write_zero_span) — each side claiming by moving its frontier word in cb_scratch (ZFRONT: this RISC's next
// sub-unit; ZBACK: the writer's lowest claimed page). This RISC (NoC 0) writes them in its idle windows: W1 while
// compute sorts the slice (every round, until the run is pushed), issuing a write only once every earlier one left the
// NIU (the run polled meanwhile: it never sits blocked mid-issue when the run lands), and W3 after the last round
// until the two ends meet. The writer (NoC 1) takes pages from the back. A sub-unit both claim in a race is written
// twice (zeros, idempotent); none is skipped. The zeroed tile at ZERO_OFF is zeroed here before the gate opens.
// Measured (hf_topp, perf_experiments/zero_rows_tail): 174.8 -> 152.9 us with the two-ended pulls of Perf 1 (now the
// shared claim word below); the slowest cores' NoC-1 zero-row rate is ~150x the fastest's, so no static split balances
// them.
// PULL_OFF: the bucket's published plan in cb_scratch (CLAIM: the next unclaimed piece; PUB +16: pieces placed so far |
// PUB_DONE). PULL_HELP_AHEAD: this RISC claims a published piece only while the writer lags this many pieces behind
// the placement (measured on hf_topp with the zero rows removed: 2 / 4 / 8 -> 119.9 / 119.0 / 118.5 us).
constexpr uint32_t PULL_OFF = get_compile_time_arg_val(47);
constexpr uint32_t PULL_HELP_AHEAD = 8;
constexpr uint32_t ZERO_OFF = get_compile_time_arg_val(48);
constexpr uint32_t OUT_LINE_TILES = get_compile_time_arg_val(49);
constexpr uint32_t ZFRONT_OFF = GATE_OFF + 16;
constexpr uint32_t ZBACK_OFF = GATE_OFF + 32;
// Reader index rows (Refinement 8): in the last round this RISC (idle after its pulls) writes the bucket's indices rows
// on its NoC while the writer's RISC writes the values rows (cb_wtask: TASK_INDEX_ROWS; one cb_wtask_done page back)
constexpr bool INDEX_ROWS = get_compile_time_arg_val(50) != 0;
constexpr uint32_t cb_wtask = get_compile_time_arg_val(51);
constexpr uint32_t cb_wtask_done = get_compile_time_arg_val(52);
constexpr auto x_args = TensorAccessorArgs<aten_sort_args::long_reader_ct::COUNT>();
constexpr auto values_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto indices_args = TensorAccessorArgs<values_args.next_compile_time_args_offset()>();
static_assert(POOL_SORTERS == 1 || POOL_SORTERS == 2, "one or two sample sorters");
constexpr auto mcast = McastArgs<
    get_named_compile_time_arg_val("mcast_ct_offset"),
    get_named_compile_time_arg_val("mcast_rt_offset")>();  // coordinator -> group: splitters, table

constexpr uint32_t TILE_BYTES = 4096;
constexpr uint32_t X_ELEM_BYTES = aten_sort::value_bytes(VALUE_KIND);
constexpr uint32_t X_TILE_BYTES = aten_sort::TILE_DIM * aten_sort::TILE_DIM * X_ELEM_BYTES;
constexpr uint32_t TILE_WORDS = 1024;
constexpr uint32_t POOL_HALF_WORDS = T_S * TILE_WORDS;  // slots of one sorted half (sentinel-padded)
constexpr uint32_t GRANULE = 4;                         // words per 16-B NoC granule

// The network's total order on canonical pairs (aten_sort_common.h).
inline bool pair_less(uint32_t ka, uint32_t pa, uint32_t kb, uint32_t pb) {
    return aten_sort::pair_less<DESCENDING>(ka, pa, kb, pb);
}

inline volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// A RISC store can retire before it lands in L1; read the last one back before the NoC (or a CB consumer) reads it.
inline void stores_landed(uint32_t addr) { (void)ckernel::load_blocking(words(addr)); }

inline uint64_t peer_noc_addr(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFF, xy >> 16, addr); }

// The pair at rank t of the union of the pool's two sorted halves (A, B: POOL_HALF_WORDS slots each, sentinels last,
// t below the real samples): i = the number of A's pairs among the first t, the first i with !(A[i] < B[t - i - 1]).
inline void pool_pair_at(uint32_t pool, uint32_t t, uint32_t& key, uint32_t& pos) {
    constexpr uint32_t N = POOL_HALF_WORDS;
    volatile tt_l1_ptr uint32_t* a_keys = words(pool);
    volatile tt_l1_ptr uint32_t* b_keys = a_keys + N;
    volatile tt_l1_ptr uint32_t* a_pos = a_keys + 2 * N;
    volatile tt_l1_ptr uint32_t* b_pos = a_keys + 3 * N;
    uint32_t lo = t > N ? t - N : 0;
    uint32_t hi = t < N ? t : N;
    while (lo < hi) {
        const uint32_t i = (lo + hi) / 2;
        const uint32_t wa = aten_sort::block_rank_word<T_S>(i);
        const uint32_t wb = aten_sort::block_rank_word<T_S>(t - i - 1);
        if (pair_less(a_keys[wa], a_pos[wa], b_keys[wb], b_pos[wb])) {
            lo = i + 1;
        } else {
            hi = i;
        }
    }
    const uint32_t wa = aten_sort::block_rank_word<T_S>(lo < N ? lo : N - 1);
    const uint32_t wb = aten_sort::block_rank_word<T_S>(t - lo < N ? t - lo : N - 1);
    const bool from_a = lo < N && (t - lo == N || pair_less(a_keys[wa], a_pos[wa], b_keys[wb], b_pos[wb]));
    key = from_a ? a_keys[wa] : b_keys[wb];
    pos = from_a ? a_pos[wa] : b_pos[wb];
}

// Fill words [from, to) of a block with the sentinel word of sentinel_page (a whole tile of it) by local NoC copies.
inline void fill_from_page(uint32_t block_addr, uint32_t from, uint32_t to, uint32_t sentinel_page) {
    uint32_t w = from;
    while (w < to) {
        const uint32_t in_tile = w % TILE_WORDS;
        const uint32_t len = (to - w) < (TILE_WORDS - in_tile) ? (to - w) : (TILE_WORDS - in_tile);
        // the same offset in the sentinel page: source and destination congruent mod 16 B (NoC alignment)
        noc_async_read(
            get_noc_addr(sentinel_page + in_tile * sizeof(uint32_t)),
            block_addr + w * sizeof(uint32_t),
            len * sizeof(uint32_t));
        w += len;
    }
}

// Bucket assembly (Refinement 8): the pieces of the bucket (one per core with a non-empty range), by the class of their
// first rank mod 4, and the order they are placed in (local memory).
static_assert(GROUP_SIZE <= 256, "uint8_t piece indices");
struct PiecePlan {
    uint8_t by_class[GRANULE][GROUP_SIZE];
    uint32_t n[GRANULE];
    uint32_t lo[GROUP_SIZE];  // this bucket's range [lo, hi) of every core's run (the table's column)
    uint32_t hi[GROUP_SIZE];
    uint32_t peer_xy[GROUP_SIZE];  // the group's NoC x | y << 16 (runtime args, read once)
};
PiecePlan plan;
uint32_t row_index[T_A * 64];  // the linear run copy's face-row index (local memory, splitter searches)

}  // namespace

void kernel_main() {
    namespace rt = aten_sort_args::long_reader_rt;
    namespace common = aten_sort_args::long_reader_common;
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t rank = get_arg_val<uint32_t>(rt::RANK);
    const uint32_t rounds = get_arg_val<uint32_t>(rt::ROUNDS);
    const uint32_t first_line = get_arg_val<uint32_t>(rt::FIRST_LINE);
    const uint32_t line_stride = get_common_arg_val<uint32_t>(common::LINE_STRIDE);
    const uint32_t t0 = get_arg_val<uint32_t>(rt::T0);
    const uint32_t t1 = get_arg_val<uint32_t>(rt::T1);
    const uint32_t values_addr = get_common_arg_val<uint32_t>(common::VALUES_ADDR);
    const uint32_t indices_addr = get_common_arg_val<uint32_t>(common::INDICES_ADDR);
    const uint32_t zero_begin = get_arg_val<uint32_t>(rt::ZERO_BEGIN);  // the core's pages of the partial tile rows
    const uint32_t zero_end = get_arg_val<uint32_t>(rt::ZERO_END);
    // GROUP_SIZE common words: NoC x | y << 16 of the group's cores (the group's row, first_line its index); [0] =
    // coordinator
    const uint32_t peers_arg = common::PEERS + first_line * GROUP_SIZE;
    const uint32_t coord_xy = get_common_arg_val<uint32_t>(peers_arg);
    const bool coordinator = rank == 0;

    const auto x_acc = TensorAccessor(x_args, x_addr, X_TILE_BYTES);
    const auto values_acc = TensorAccessor(values_args, values_addr, X_TILE_BYTES);  // values: x's dtype
    const auto indices_acc = TensorAccessor(indices_args, indices_addr, TILE_BYTES);
    Noc noc;
    Semaphore<> samples_in(SEM_SAMPLES);
    Semaphore<> rows_in(SEM_TABLE);
    Semaphore<> pool_in(SEM_POOL);
    Semaphore<> splitters_in(SEM_SPLITTERS);
    Semaphore<> loaded(SEM_LOADED);
    auto sender = mcast.optional_sender(noc);      // the coordinator
    auto receiver = mcast.optional_receiver(noc);  // every other core of the group

    const uint32_t scratch = get_write_ptr(cb_scratch);
    const uint32_t table = scratch + TABLE_OFF;
    const uint32_t split_keys = scratch + SPLIT_OFF;
    const uint32_t split_pos = split_keys + SPLIT_STRIDE * sizeof(uint32_t);
    constexpr uint32_t SPLIT_BYTES = 2 * SPLIT_STRIDE * sizeof(uint32_t);
    const uint32_t stage_keys = scratch + STAGE_OFF;
    const uint32_t stage_pos = stage_keys + SAMPLES * sizeof(uint32_t);
    const uint32_t stage_row = stage_pos + SAMPLES * sizeof(uint32_t);
    constexpr uint32_t ROW_BYTES = TABLE_STRIDE * sizeof(uint32_t);
    const uint32_t plan_l1 = scratch + PLAN_OFF;

    // writer assist: a task page to the writer's RISC / wait for its completion
    auto post_task = [&](std::initializer_list<uint32_t> task) {
        cb_reserve_back(cb_task, 1);
        volatile tt_l1_ptr uint32_t* page = words(get_write_ptr(cb_task));
        uint32_t i = 0;
        for (const uint32_t v : task) {
            page[i++] = v;
        }
        stores_landed(get_write_ptr(cb_task) + (i - 1) * sizeof(uint32_t));
        cb_push_back(cb_task, 1);
    };
    uint32_t deferred = 0;  // check-in: done pages of tasks the writer never started (consumed later, in order)
    auto task_done = [&]() {
        for (; deferred > 0; --deferred) {
            cb_wait_front(cb_task_done, 1);
            cb_pop_front(cb_task_done, 1);
        }
        cb_wait_front(cb_task_done, 1);
        cb_pop_front(cb_task_done, 1);
    };
    // check-in (both-arrays pulls): the writer checks in (WSTATE) before its first claim, the reader closes the task
    // (CLOSED) once every piece is claimed; each stores its word, reads it back (landed), then reads the other's: if
    // the writer had not checked in, it sees CLOSED and claims nothing, so the reader need not wait for it (on the
    // NoC-1-congested cores the writer notices a task up to ~30 us late, between its zero-row writes)
    volatile tt_l1_ptr uint32_t* wstate = words(scratch + LS_CHECKIN_OFF);
    volatile tt_l1_ptr uint32_t* wclosed = words(scratch + LS_CHECKIN_OFF + 16);

    // zero-row help (above): sub-unit s = page s / 4 of the core's range, tensor (s / 2) % 2, span s % 2
    constexpr uint32_t LAST_TILE_ROW_ROWS = MATRIX_ROWS - aten_sort::TILE_DIM * (MATRIX_TILE_ROWS - 1);
    const uint32_t zero_l1 = scratch + ZERO_OFF;
    volatile tt_l1_ptr uint32_t* zero_front = words(scratch + ZFRONT_OFF);
    volatile tt_l1_ptr uint32_t* zero_back = words(scratch + ZBACK_OFF);
    auto zero_sub = [&](uint32_t s) {
        const uint32_t unit = s / 4;
        const uint32_t matrix = unit / OUT_LINE_TILES;
        const uint32_t page =
            (matrix * MATRIX_TILE_ROWS + MATRIX_TILE_ROWS - 1) * OUT_LINE_TILES + unit % OUT_LINE_TILES;
        if ((s / 2) % 2 == 0) {
            aten_sort::write_zero_span<X_ELEM_BYTES>(values_acc, page, LAST_TILE_ROW_ROWS, zero_l1, s % 2);
        } else {
            aten_sort::write_zero_span(indices_acc, page, LAST_TILE_ROW_ROWS, zero_l1, s % 2);
        }
    };
    // sub-units from the front until stop() or the two ends meet; gated: a write is issued only once every earlier one
    // left the NIU, stop() polled meanwhile
    auto zero_help = [&](auto stop, bool gated) {
        for (;;) {
            if (gated) {
                while (!aten_sort::writes_sent()) {
                    if (stop()) {
                        return;
                    }
                }
            }
            if (stop()) {
                return;
            }
            invalidate_l1_cache();  // the writer's end
            const uint32_t s = zero_front[0];
            if (s >= 4 * zero_back[0]) {
                return;
            }
            zero_front[0] = s + 1;  // claimed
            zero_sub(s);
        }
    };

    // Same L1 layout on every core of the program: the run / sample CBs' bases.
    const uint32_t run_keys_base = get_read_ptr(cb_run_keys);
    const uint32_t run_pos_base = get_read_ptr(cb_run_pos);
    const uint32_t samp_keys_base = get_write_ptr(cb_samp_keys);
    const uint32_t samp_pos_base = get_write_ptr(cb_samp_pos);
    const uint32_t lin_base = get_write_ptr(LS_CB_LIN);  // rank-linear run copies (keys, positions) x parity

    cb_wait_front(cb_sentinel, 2);  // compute's sentinel tiles: keys, positions (resident)
    const uint32_t sent_keys_page = get_read_ptr(cb_sentinel);
    const uint32_t sent_pos_page = sent_keys_page + TILE_BYTES;

    // slice geometry (the same for every line of this core)
    const uint32_t slice_begin = aten_sort::TILE_DIM * t0;
    const uint32_t slice_end = aten_sort::TILE_DIM * t1 < LINE_N ? aten_sort::TILE_DIM * t1 : LINE_N;
    const uint32_t m = slice_end - slice_begin;  // elements of this core's slice

    for (uint32_t c = 0; c < GROUP_SIZE; ++c) {
        plan.peer_xy[c] = get_common_arg_val<uint32_t>(peers_arg + c);
    }

    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t line = first_line + round * line_stride;
        const uint32_t matrix = line / MATRIX_ROWS;
        const uint32_t h = line % MATRIX_ROWS;
        const uint32_t g = matrix * MATRIX_TILE_ROWS + h / aten_sort::TILE_DIM;
        const uint32_t r = h % aten_sort::TILE_DIM;
        const uint32_t row_first_page = g * TENSOR_LINE_TILES;
        const uint32_t src_row_off = aten_sort::tile_byte_offset<X_ELEM_BYTES>(r, 0);  // face 2 (r / 16), row r % 16

        // ---- 1. dense valid-row load, slab by slab (64 source tiles per slab) ----
        {
            MaybeDeviceZoneScope("R-load");
            for (uint32_t s = 0; s < T_A / 2; ++s) {
                const uint32_t first = t0 + 2 * aten_sort::TILE_DIM * s;
                if constexpr (SPLIT_READS) {
                    constexpr uint32_t DENSE_TILES = 2;  // one slab
                    cb_reserve_back(cb_x_tiles, DENSE_TILES);
                    const uint32_t slab_l1 = get_write_ptr(cb_x_tiles);
                    cb_reserve_back(cb_half_go, 1);
                    words(get_write_ptr(cb_half_go))[0] = slab_l1;
                    stores_landed(get_write_ptr(cb_half_go));
                    cb_push_back(cb_half_go, 1);
                    // each dense tile to compute once both halves of it landed (compute canonicalizes tile 0 while tile
                    // 1 is in flight)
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
        }
        if (ZERO_GATE && round == 0) {
            MaybeDeviceZoneScope("R-gate");                                      // every core of the group loaded
            noc.async_write_zeros(CoreLocalMem<uint32_t>(zero_l1), TILE_BYTES);  // the zero rows' source
            noc.write_zeros_l1_barrier();
            zero_front[0] = 4 * zero_begin;  // sub-units
            zero_back[0] = zero_end;
            stores_landed(scratch + ZBACK_OFF);
            loaded.up(noc, coord_xy & 0xFFFF, coord_xy >> 16, 1);
            if (coordinator) {
                loaded.wait_min(GROUP_SIZE);
                sender->send(scratch + GATE_OFF, scratch + GATE_OFF, 16);
            } else {
                receiver->receive();
            }
            cb_reserve_back(cb_zero_go, 1);
            cb_push_back(cb_zero_go, 1);
        }

        // ---- 2. this core's run (double-buffered by round parity) ----
        if constexpr (ZERO_GATE) {
            MaybeDeviceZoneScope("R-zhelp1");  // W1: zero rows while compute sorts the slice
            const uint32_t run_pages = round == 0 ? T_A : 2 * T_A;
            zero_help(
                [&]() {
                    invalidate_l1_cache();  // compute's CB counter
                    return cb_pages_available_at_front(cb_run_keys, run_pages);
                },
                true);
        }
        {
            MaybeDeviceZoneScope("R-runwait");  // phase A's sorted run
            cb_wait_front(cb_run_keys, round == 0 ? T_A : 2 * T_A);
            cb_wait_front(cb_run_pos, round == 0 ? T_A : 2 * T_A);
        }
        const uint32_t run_off = (round % 2) * T_A * TILE_BYTES;
        const uint32_t run_keys = run_keys_base + run_off;
        const uint32_t run_pos = run_pos_base + run_off;
        const uint32_t lin_keys = lin_base + (round % 2) * 2 * T_A * TILE_BYTES;
        const uint32_t lin_pos = lin_keys + T_A * TILE_BYTES;
        const uint32_t srch_keys = lin_keys;
        const uint32_t srch_pos = lin_pos;

        // regular samples -> the sorter's slot: one per SAMPLES-th of the run, the offset inside the chunk staggered
        // by rank (i + rank / GROUP_SIZE chunks), so the pooled samples cover GROUP_SIZE x SAMPLES distinct quantiles
        // and the splitters cut the line evenly (the bucket bound, (SAMPLES + GROUP_SIZE) x ceil(m / SAMPLES), holds
        // for any offset inside the first chunk). Local rank floor((i GROUP_SIZE + rank) m / (SAMPLES GROUP_SIZE)),
        // stepped by quotient and remainder (no division per sample; the host bounds GROUP_SIZE m < 2^32).
        {
            constexpr uint32_t D = SAMPLES * GROUP_SIZE;
            const uint32_t step = GROUP_SIZE * m;
            const uint32_t step_q = step / D;
            const uint32_t step_r = step % D;
            uint32_t q = rank * m / D;
            uint32_t r = rank * m % D;
            for (uint32_t i = 0; i < SAMPLES; ++i) {
                const uint32_t w = aten_sort::block_rank_word<T_A>(q);
                words(stage_keys)[i] = words(run_keys)[w];
                words(stage_pos)[i] = words(run_pos)[w];
                q += step_q;
                r += step_r;
                if (r >= D) {
                    r -= D;
                    ++q;
                }
            }
        }
        stores_landed(stage_pos + (SAMPLES - 1) * sizeof(uint32_t));
        // the samples -> slot `rank - sorter` of the sorter of this rank's half
        const uint32_t sorter = POOL_SORTERS == 2 && rank >= HALF ? HALF : 0;
        const uint32_t sorter_xy = get_common_arg_val<uint32_t>(peers_arg + sorter);
        const uint32_t half_ranks = POOL_SORTERS == 2 ? (sorter == 0 ? HALF : GROUP_SIZE - HALF) : GROUP_SIZE;
        const bool sorts = rank == sorter;
        if (sorts) {
            cb_reserve_back(cb_samp_keys, T_S);
            cb_reserve_back(cb_samp_pos, T_S);
        }
        constexpr uint32_t SAMPLE_BYTES = SAMPLES * sizeof(uint32_t);
        const uint32_t slot_off = (rank - sorter) * SAMPLE_BYTES;
        // zero-row help: tagged, so their barrier does not wait for this RISC's zero-row writes still in flight
        constexpr uint32_t SAMPLE_TRID = 1;
        if constexpr (ZERO_GATE) {
            noc_async_write_set_trid(SAMPLE_TRID);
        }
        noc_async_write(stage_keys, peer_noc_addr(sorter_xy, samp_keys_base + slot_off), SAMPLE_BYTES);
        noc_async_write(stage_pos, peer_noc_addr(sorter_xy, samp_pos_base + slot_off), SAMPLE_BYTES);
        if constexpr (ZERO_GATE) {
            noc_async_write_barrier_with_trid(SAMPLE_TRID);
            noc_async_write_set_trid(0);
        } else {
            noc_async_write_barrier();
        }
        samples_in.up(noc, sorter_xy & 0xFFFF, sorter_xy >> 16, 1);
        if (!sorts) {  // the pool wait: idle
            aten_sort::linearize_run<T_A>(run_keys, lin_keys, m);
            aten_sort::linearize_run<T_A>(run_pos, lin_pos, m);
        }

        // ---- sorters: sort the samples (of a half); one sorter: multicast the splitters ----
        if (sorts) {
            {
                MaybeDeviceZoneScope("R-sampwait");
                samples_in.wait_min((round + 1) * half_ranks);
            }
            fill_from_page(samp_keys_base, half_ranks * SAMPLES, T_S * TILE_WORDS, sent_keys_page);
            fill_from_page(samp_pos_base, half_ranks * SAMPLES, T_S * TILE_WORDS, sent_pos_page);
            noc_async_read_barrier();
            cb_push_back(cb_samp_keys, T_S);
            cb_push_back(cb_samp_pos, T_S);
            aten_sort::linearize_run<T_A>(run_keys, lin_keys, m);  // the sample sort: idle
            aten_sort::linearize_run<T_A>(run_pos, lin_pos, m);
            {
                MaybeDeviceZoneScope("R-sortwait");  // the sample sort
                cb_wait_front(cb_samp_sorted_keys, T_S);
                cb_wait_front(cb_samp_sorted_pos, T_S);
            }
            const uint32_t sorted_keys = get_read_ptr(cb_samp_sorted_keys);
            const uint32_t sorted_pos = get_read_ptr(cb_samp_sorted_pos);
            constexpr uint32_t HALF_BYTES = POOL_HALF_WORDS * sizeof(uint32_t);
            if constexpr (POOL_SORTERS == 1) {
                for (uint32_t b = 1; b < GROUP_SIZE; ++b) {
                    const uint32_t w = aten_sort::block_rank_word<T_S>(b * SAMPLES);
                    words(split_keys)[b - 1] = words(sorted_keys)[w];
                    words(split_pos)[b - 1] = words(sorted_pos)[w];
                }
                stores_landed(split_pos + (GROUP_SIZE - 2) * sizeof(uint32_t));
            } else if (coordinator) {
                // half A -> the pool's A slots (local copies; the multicast source)
                const uint32_t pool = get_write_ptr(cb_pool);
                noc_async_read(get_noc_addr(sorted_keys), pool, HALF_BYTES);
                noc_async_read(get_noc_addr(sorted_pos), pool + 2 * HALF_BYTES, HALF_BYTES);
                noc_async_read_barrier();
            } else {
                // half B -> the coordinator's pool B slots
                const uint32_t pool = get_write_ptr(cb_pool);
                noc_async_write(sorted_keys, peer_noc_addr(coord_xy, pool + HALF_BYTES), HALF_BYTES);
                noc_async_write(sorted_pos, peer_noc_addr(coord_xy, pool + 3 * HALF_BYTES), HALF_BYTES);
                noc_async_write_barrier();
                pool_in.up(noc, coord_xy & 0xFFFF, coord_xy >> 16, 1);
            }
            cb_pop_front(cb_samp_sorted_keys, T_S);
            cb_pop_front(cb_samp_sorted_pos, T_S);
        }
        if constexpr (POOL_SORTERS == 2) {
            // the sorted pool to every core; every rank b >= 1 picks splitter b; the splitters to every core
            const uint32_t pool = get_write_ptr(cb_pool);
            if (coordinator) {
                MaybeDeviceZoneScope("R-poolwait");
                pool_in.wait_min(round + 1);
                sender->send(pool, pool, 4 * POOL_HALF_WORDS * sizeof(uint32_t));
            } else {
                {
                    MaybeDeviceZoneScope("R-poolrecv");
                    receiver->receive();
                }
                uint32_t key;
                uint32_t pos;
                pool_pair_at(pool, rank * SAMPLES, key, pos);
                noc_inline_dw_write(peer_noc_addr(coord_xy, split_keys + (rank - 1) * sizeof(uint32_t)), key);
                noc_inline_dw_write(peer_noc_addr(coord_xy, split_pos + (rank - 1) * sizeof(uint32_t)), pos);
                noc_async_write_barrier();
                splitters_in.up(noc, coord_xy & 0xFFFF, coord_xy >> 16, 1);
            }
        }
        if (coordinator) {
            if constexpr (POOL_SORTERS == 2) {
                splitters_in.wait_min((round + 1) * (GROUP_SIZE - 1));
            }
            sender->send(split_keys, split_keys, SPLIT_BYTES);
        } else {
            MaybeDeviceZoneScope("R-splitrecv");
            receiver->receive();
        }

        // ---- 3. counts: lower bound of every splitter in the run ----
        // The splitters ascend, so each search gallops from the previous bound (steps 1, 2, 4, ..) and then bisects
        // the last step: about log2(m / GROUP_SIZE) probes per splitter instead of log2(m).
        {
            MaybeDeviceZoneScope("R-search");
            if (SEARCH_SPLIT < GROUP_SIZE) {
                noc_async_read_barrier();  // the linear copies landed (long before: the pool wait)
                post_task(
                    {aten_sort::TASK_SEARCH,
                     srch_keys,
                     srch_pos,
                     m,
                     SEARCH_SPLIT,
                     GROUP_SIZE,
                     split_keys,
                     split_pos,
                     stage_row});
            }
            words(stage_row)[0] = 0;
            {
                noc_async_read_barrier();  // the linear copies landed (long before: the pool wait)
                {
                    aten_sort::build_row_index_lin<DESCENDING>(lin_keys, m, row_index);
                }
                aten_sort::splitter_bounds_lin<DESCENDING>(
                    lin_keys, lin_pos, m, split_keys, split_pos, 1, SEARCH_SPLIT, stage_row, row_index);
            }
            if (SEARCH_SPLIT < GROUP_SIZE) {
                task_done();
            }
            words(stage_row)[GROUP_SIZE] = m;
            stores_landed(stage_row + GROUP_SIZE * sizeof(uint32_t));
            noc_async_write(stage_row, peer_noc_addr(coord_xy, table + rank * ROW_BYTES), ROW_BYTES);
            noc_async_write_barrier();
            rows_in.up(noc, coord_xy & 0xFFFF, coord_xy >> 16, 1);
        }
        {
            MaybeDeviceZoneScope("R-table");
            if (coordinator) {
                rows_in.wait_min((round + 1) * GROUP_SIZE);
                sender->send(table, table, GROUP_SIZE * ROW_BYTES);
            } else {
                receiver->receive();
            }
        }
        // Every core sent its round-`round` row, so every core finished pulling round - 1: its run is free.
        if (round > 0) {
            cb_pop_front(cb_run_keys, T_A);
            cb_pop_front(cb_run_pos, T_A);
        }

        // ---- 4. the bucket (Perf 2): column pass, then the placement publishes each piece and the pulls follow it
        // at once (this RISC and the writer's); the lead / gap sentinels written by the placement ----
        uint32_t first_rank = 0;  // g_b: global rank of this bucket's first element
        uint32_t count = 0;
        uint32_t lead = 0;
        uint32_t pieces = 0;
        uint32_t used = 0;
        cb_reserve_back(cb_land_keys, LAND_CAP);
        cb_reserve_back(cb_land_pos, LAND_CAP);
        const uint32_t land_keys = get_write_ptr(cb_land_keys);
        const uint32_t land_pos = get_write_ptr(cb_land_pos);
        volatile tt_l1_ptr uint32_t* land_kw = words(land_keys);
        volatile tt_l1_ptr uint32_t* land_pw = words(land_pos);
        volatile tt_l1_ptr uint32_t* pieces_l1 = words(plan_l1);
        volatile tt_l1_ptr uint32_t* claim = words(scratch + PULL_OFF);
        volatile tt_l1_ptr uint32_t* pub = words(scratch + PULL_OFF + 16);
#define PULL_PIECE_Q(q)                                                                               \
    do {                                                                                              \
        volatile tt_l1_ptr uint32_t* qe = pieces_l1 + aten_sort::PIECE_WORDS * (q);                   \
        aten_sort::pull_pair_lin(qe[0], qe[1], qe[2], qe[3], lin_keys, lin_pos, land_keys, land_pos); \
    } while (0)
        bool pull_both = false;
        // the column read as the placement needs it (the next slot's class queue empty: read on), so the
        // first piece is published after a few columns; the lead's low sentinels after the last piece (the block
        // sort puts them first wherever they are)
        {
            MaybeDeviceZoneScope("R-pull");  // column + placement + pulls (fused)
            bool zero_pending = false;
            if constexpr (ZERO_GATE && WRITER_ASSIST) {
                invalidate_l1_cache();  // the writer's end
                zero_pending = round == 0 || zero_front[0] < 4 * zero_back[0];
            }
            const bool both = zero_pending || !WRITER_ASSIST;
            pull_both = both;
            claim[0] = 0;
            pub[0] = 0;
            stores_landed(scratch + PULL_OFF + 16);
            if constexpr (WRITER_ASSIST) {
                for (; deferred > 0; --deferred) {  // the writer finished every earlier task: the words are free
                    cb_wait_front(cb_task_done, 1);
                    cb_pop_front(cb_task_done, 1);
                }
                wstate[0] = 0;
                wclosed[0] = 0;
                stores_landed(scratch + LS_CHECKIN_OFF + 16);
                post_task({aten_sort::TASK_PULLQ, srch_keys, srch_pos, land_keys, land_pos, plan_l1, both ? 1u : 0u});
            }
            plan.n[0] = plan.n[1] = plan.n[2] = plan.n[3] = 0;
            uint32_t taken[GRANULE] = {0, 0, 0, 0};
            uint32_t next_c = 0;
            volatile tt_l1_ptr uint32_t* col = words(table) + rank;
            {
                for (;;) {
                    const uint32_t need = used % GRANULE;
                    while (taken[need] == plan.n[need] && next_c < GROUP_SIZE) {
                        const uint32_t lo = col[0];
                        const uint32_t hi = col[1];
                        col += TABLE_STRIDE;
                        plan.lo[next_c] = lo;
                        plan.hi[next_c] = hi;
                        first_rank += lo;
                        count += hi - lo;
                        if (hi > lo) {
                            const uint32_t cls = lo % GRANULE;
                            plan.by_class[cls][plan.n[cls]++] = next_c;
                        }
                        ++next_c;
                    }
                    uint32_t cls = GRANULE;
                    for (uint32_t gap = 0; gap < GRANULE; ++gap) {
                        if (taken[(used + gap) % GRANULE] < plan.n[(used + gap) % GRANULE]) {
                            cls = (used + gap) % GRANULE;
                            break;
                        }
                    }
                    if (cls == GRANULE) {
                        break;
                    }
                    const uint32_t c = plan.by_class[cls][taken[cls]++];
                    const uint32_t lo = plan.lo[c];
                    const uint32_t hi = plan.hi[c];
                    const uint32_t xy = plan.peer_xy[c];
                    for (const uint32_t at = used + (cls - used) % GRANULE; used < at; ++used) {
                        land_kw[used] = aten_sort::sent_key(DESCENDING);
                        land_pw[used] = aten_sort::SENT_POS;
                    }
                    volatile tt_l1_ptr uint32_t* e = pieces_l1 + aten_sort::PIECE_WORDS * pieces;
                    e[0] = xy;
                    e[1] = lo;
                    e[2] = hi;
                    e[3] = used;
                    const uint32_t dst = used;
                    used += hi - lo;
                    ++pieces;
                    asm volatile("fence" ::: "memory");  // the entry before its publication (in-order L1 stores)
                    pub[0] = pieces;
                    if (both) {
                        // help only while the writer lags PULL_HELP_AHEAD pieces behind the placement
                        invalidate_l1_cache();
                        const uint32_t q = claim[0];
                        if (q + PULL_HELP_AHEAD <= pieces) {
                            claim[0] = q + 1;
                            PULL_PIECE_Q(q);
                        }
                    } else {
                        aten_sort::pull_one_lin(xy, lo, hi, dst, lin_keys, land_keys);
                    }
                }
            }
            pub[0] = pieces | aten_sort::PUB_DONE;
            lead = first_rank % aten_sort::TILE_DIM;
            {
                const uint32_t low_key = aten_sort::sent_key(!DESCENDING);
                for (uint32_t w = 0; w < lead; ++w, ++used) {
                    land_kw[used] = low_key;
                    land_pw[used] = 0;
                }
            }
            if (both) {
                for (;;) {
                    invalidate_l1_cache();
                    const uint32_t q = claim[0];
                    if (q >= pieces) {
                        break;
                    }
                    claim[0] = q + 1;
                    PULL_PIECE_Q(q);
                }
            }
        }
        uint32_t bucket_tiles = 2;
        while (bucket_tiles * TILE_WORDS < used) {
            bucket_tiles *= 2;
        }
        ASSERT(bucket_tiles <= LAND_CAP);
        {
            MaybeDeviceZoneScope("R-pullend");  // tail sentinels, barrier, the writer's pulls
            fill_from_page(land_keys, used, bucket_tiles * TILE_WORDS, sent_keys_page);
            fill_from_page(land_pos, used, bucket_tiles * TILE_WORDS, sent_pos_page);
            noc_async_read_barrier();
            if constexpr (WRITER_ASSIST) {
                invalidate_l1_cache();
                if (words(scratch + PULL_OFF + 16)[0] & aten_sort::PUB_DONE && pull_both) {
                    wclosed[0] = 1;
                    stores_landed(scratch + LS_CHECKIN_OFF + 16);
                    invalidate_l1_cache();
                    if (wstate[0] == 0) {
                        ++deferred;  // the writer never started: it will see CLOSED and claim nothing
                    } else {
                        task_done();
                    }
                } else {
                    task_done();
                }
            }
            stores_landed(land_pos);
            cb_push_back(cb_land_keys, LAND_CAP);
            cb_push_back(cb_land_pos, LAND_CAP);
        }

        // ---- block size to compute, bucket geometry to the writer ----
        cb_reserve_back(cb_ctrl, 1);
        words(get_write_ptr(cb_ctrl))[0] = bucket_tiles;
        stores_landed(get_write_ptr(cb_ctrl));
        cb_push_back(cb_ctrl, 1);

        const uint32_t next_rank = first_rank + count;
        const bool last = rank + 1 == GROUP_SIZE;
        const uint32_t tail = last ? 0 : next_rank % aten_sort::TILE_DIM;  // ranks the right neighbour owns
        const uint32_t owned_end =
            last ? ((LINE_N + aten_sort::TILE_DIM - 1) & ~(aten_sort::TILE_DIM - 1)) : next_rank - tail;
        cb_reserve_back(cb_wctrl, 1);
        volatile tt_l1_ptr uint32_t* info = words(get_write_ptr(cb_wctrl));
        info[0] = line;
        info[1] = first_rank - lead;  // F_b: first owned output rank (a multiple of 32)
        info[2] = owned_end;          // one past the last owned output rank
        info[3] = lead;               // ranks [F_b, g_b): from the left neighbour
        info[4] = tail;               // the right neighbour's lead
        info[5] = bucket_tiles;
        stores_landed(get_write_ptr(cb_wctrl) + 5 * sizeof(uint32_t));
        cb_push_back(cb_wctrl, 1);
    }
    // Perf 2 (hftopp_tail): W3 only once every reader of the group has its last bucket landed (LS_SEM_PULLED on the
    // coordinator, then a 16-B multicast): no NoC-0 zero-row write meets a bucket pull
    if (ZERO_GATE && rounds > 0) {
        MaybeDeviceZoneScope("R-w3bar");
        Semaphore<> pulled(LS_SEM_PULLED);
        pulled.up(noc, coord_xy & 0xFFFF, coord_xy >> 16, 1);
        if (coordinator) {
            pulled.wait_min(GROUP_SIZE);
            sender->send(scratch + GATE_OFF, scratch + GATE_OFF, 16);
        } else {
            receiver->receive();
        }
    }
    // W3: the rest of this RISC's end of the zero rows, until the two ends meet
    if (ZERO_GATE && rounds > 0) {
        MaybeDeviceZoneScope("R-zhelp3");
        zero_help([]() { return false; }, false);
    }
    if (rounds > 0) {
        cb_pop_front(cb_run_keys, T_A);
        cb_pop_front(cb_run_pos, T_A);
    }
    if (INDEX_ROWS && rounds > 0) {
        cb_wait_front(cb_wtask, 1);
        volatile tt_l1_ptr uint32_t* task = words(get_read_ptr(cb_wtask));
        aten_sort::write_chunk_rows(indices_acc, task[1], task[2], task[3], task[4], task[5]);
        noc_async_write_barrier();
        cb_pop_front(cb_wtask, 1);
        cb_reserve_back(cb_wtask_done, 1);
        cb_push_back(cb_wtask_done, 1);
    }
    for (; deferred > 0; --deferred) {
        cb_wait_front(cb_task_done, 1);
        cb_pop_front(cb_task_done, 1);
    }
    cb_pop_front(cb_sentinel, 2);
    noc_async_write_barrier();
    // No NoC atomic of this kernel may still be in flight when it returns: the firmware takes the NoC counters when
    // the next kernel starts, and a late atomic response would leave that kernel's count one short (its
    // noc_async_atomic_barrier would never return). The remote semaphore increments above are non-posted.
    noc.async_atomic_barrier();
}

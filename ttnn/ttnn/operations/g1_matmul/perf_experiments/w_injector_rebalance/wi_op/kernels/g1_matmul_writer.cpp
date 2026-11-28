// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_matmul writer (BRISC / NoC1) — block operation `store_block` of regime R1.
//
// Drains the output CB in row groups of sb_h x out_block_n tiles (TileRowMajor, matching the
// matmul_block helper's per-row-group push) and writes the valid tiles to the interleaved output
// (DRAM or L1) through TensorAccessor. Padded rows / columns of ragged edge blocks are skipped.
// One flush per `write_batch` row groups (the CB slot may be reused once the writes have left L1), one
// barrier at the end.
//
// Post ring (TAIL_RING, Perf 1 of this run; tail_split.hpp): under the whole-walk write split (except a split streaming
// into DRAM) the writer keeps up to DEPTH_OUT batches in flight with the reader and tags its own share of each batch
// with that ring slot's write trid. RAW-NoC justification: the slot is freed when ITS writes have left L1
// (ncrisc_noc_nonposted_write_with_transaction_id_sent) while a later batch's writes are still issuing; the dataflow
// helpers expose trids for reads only (local_copy_helpers_dataflow set_read_trid / async_read_barrier_with_trid), and a
// whole-RISC noc_async_writes_flushed would wait for the newer batch too. Measured W pass 11.30 -> 10.40 us.
//
// Regime R4 (`out_in_place` = 1): the output CB is backed on this core's own L1 output shard and the
// compute packs straight into it, so the writer only retires the row groups (wait / pop, no NoC).
//
// Regime R4 A rounds (`ds_act` = 1, Refinement 6 DS_ACT_ON_WRITER): this RISC is idle until the block's
// output, so it runs the A broadcast (g1_matmul_ds_act.hpp) on BRISC / NoC1 while the reader streams
// B on NCRISC / NoC0 -- the rounds no longer sit between the B stream's issues and barriers. Per block
// row it produces cb_act_tiles for the K-walk (reserve, round, push), then drains that row's output.
// Cores of the broadcast that are not bank workers (`ds_worker` = 0) send their own rounds and exit.
//
// Regime R1b A stream (`act_mode` = 2, Refinement 9): on a 1-D N split every core needs every A K-block,
// so this RISC produces cb_act_tiles: before each block's output it walks the block's K-blocks, the
// injector (the channel's fixed sender) reading each A K-block from DRAM / L1 into its slot and
// multicasting it to every core's same slot, the others acking and waiting. The reader streams only B.
//
// Regime R1a split lines (`act_mode` = 3, Refinement 16, host R1A_SPLIT_LINES): this RISC runs the A ROW LINE of
// R1a (line_stream.hpp: rotating injectors, each line core reading + multicasting every grid_n-th A K-block of its
// row region) and produces cb_act_tiles; the reader runs the B column line. Per block: its K-walk of A, then its
// output.

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead):
//   wr_wait_out   cb_wait_front on a row-group batch   (starved: compute has not packed it yet)
//   wr_write      the batch's NoC write issue + flush
//   wr_final_barrier  the closing noc_async_write_barrier
//   wr_tail_wait_reader  (Perf 2) last block: wait for the reader's NoC0 share of a batch to leave L1 before pop
// Perf 2 tail write split (tail_split.hpp): on the core's LAST block the writer posts each output batch to the
// reader (idle once its K-walk is done), writes its own share on NoC1 and pops only after the reader's share
// left L1. PERF FOCUS 1 write stream 60 -> 44 us (17.8 MB from 110 cores; all-NoC1 ~300 GB/s, split ~410).
//   wr_ds_round   one R4 A round (reserve + round + push), per K-block
//   wr_a_inject / wr_a_receive   one R1b A K-walk (injector: reads + multicasts; receiver: acks + waits)
//   wr_a_barrier / wr_a_send     (Refinement 15) the fixed injector's per-K-block read barrier / multicast (incl. acks)
//   wr_a_rotate   one R1b A K-walk under rotating injectors (sends on this core's turns, receives otherwise)
//   wr_a_issue    (rotating) an injector's turn reads that were not issued ahead (its slots were busy, or the paced
//                 issue had not finished by the turn); wr_a_wait  a non-injector round's wait for the data flag
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance/wi_op/kernels/g1_matmul_ds_act.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance/wi_op/kernels/tail_split.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance/wi_op/kernels/line_stream.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance/wi_op/kernels/g1_matmul_kschedule.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance/wi_op/kernels/g1_matmul_rx_split.hpp"
#include <type_traits>

// R1b bank-local stream (Refinement 15): output column c of a core's region is col0 + c * GM_OUT_STRIDE (the B
// units' bank stride, in output columns); 1 = adjacent columns.
#ifndef GM_OUT_STRIDE
#define GM_OUT_STRIDE 1
#endif
// R1b rotating injectors (Refinement 15, host ACT_STREAM_INJECTORS): the `act` channel's senders take turns, A
// K-block round r is read and multicast by injector r % GM_ACT_INJECTORS, each injector reading its NEXT turn (round
// r + injectors, the other of two transaction ids) while the others multicast, so the stream runs near the multicast
// rate instead of one core's read + multicast rate. 1 = one fixed injector.
// Tournament 2 (perf_experiments/t2p2_act_stream_rounds): the ack and the wait of a round are split
// (g1_matmul_rx_split.hpp). An injector starts its next turn's reads only AFTER its send and after its ack of
// round r + 1, never in front of the send (HEAD issued it before the send whenever the slots were free: ~3 us in front
// of every first-cycle send), and issues them ONE TILE PER POLL of the data flag while it waits for the other
// injectors' rounds: paced by its own request injection, its read responses take only the multicast's spare NoC
// bandwidth (a burst slowed each overlapped round ~1.3 us). Turn reads still pending at the turn are issued then;
// a turn whose slots never freed in time is issued (blocking) at the turn, never blocking a send on compute.
// Qwen3.8 M = 128 gate_up, bank split, A alone 47.4 -> 41.6 us; FLUX context_embedder whole op 248 -> 231 us.
#ifndef GM_ACT_INJECTORS
#define GM_ACT_INJECTORS 1
#endif
// R1a split lines (Refinement 16): the A line stream's staging buffer (one A K-block; scratch CB owned by this RISC).
#ifndef GM_LINE_STAGE_CB
#define GM_LINE_STAGE_CB 0
#endif
// ... and the rounds ahead over which an injector spreads its turn's reads (host R1A_LINE_WINDOW).
#ifndef GM_LINE_WINDOW
#define GM_LINE_WINDOW 2
#endif
#ifndef GM_LINE_STARTUP
#define GM_LINE_STARTUP 1
#endif

// R1a resident walk, A read here for the line injector (Refinement 6, host R1A_A_WRITER_READS; the reader's
// GM_R1A_A_WR): on an A-line injector core this RISC reads every M-block of the line's A (rows row0 .., all K,
// GM_A_WR_BLOCK_K tiles a row; A's accessor follows the output's in the CT args) into the A ring slot of that M-block
// (cb_act_tiles holds all of them), M-block after M-block, and posts local semaphore GM_A_WR_SEM = M-blocks landed; the
// reader multicasts slot s once s is posted, so the read of s+1 overlaps the multicast of s. Then it drains the output
// as usual. RT (after the tail policy): A's address, Kt, and whether this core is its line's injector.
#ifndef GM_R1A_A_WR
#define GM_R1A_A_WR 0
#endif
#ifndef GM_A_WR_TRID
#define GM_A_WR_TRID 0
#endif
#ifndef GM_A_WR_TRID0
#define GM_A_WR_TRID0 1  // read trids GM_A_WR_TRID0 .. + GM_A_WR_TRIDS - 1 (the post ring's write trids start at 8)
#endif
#ifndef GM_A_WR_TRIDS
#define GM_A_WR_TRIDS 4
#endif

namespace {
// Valid extent of a block starting at `start` inside a region of `valid` tiles (0 when the block lies
// wholly in the padded tail of a ragged edge region: the grid-uniform R1a walk visits such blocks).
FORCE_INLINE uint32_t block_extent(uint32_t valid, uint32_t start, uint32_t nominal) {
    if (valid <= start) {
        return 0;
    }
    return (valid - start) < nominal ? (valid - start) : nominal;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_batches = get_compile_time_arg_val(1);
    constexpr uint32_t block_m_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t out_block_n_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t sb_h = get_compile_time_arg_val(4);
    constexpr uint32_t o_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t o_page_bytes = get_compile_time_arg_val(6);
    constexpr bool out_in_place = get_compile_time_arg_val(7) != 0;
    // A role of this RISC: 0 none, 1 = R4's A rounds (from resident shards), 2 = R1b's A stream (Refinement 9).
    constexpr uint32_t act_mode = get_compile_time_arg_val(8);
    constexpr bool ds_act = act_mode == 1;      // R4: the A rounds run here
    constexpr bool act_stream = act_mode == 2;  // R1b: the A K-block broadcast runs here
    constexpr bool act_line = act_mode == 3;    // R1a split lines: the A row line runs here
    constexpr bool ds_worker = get_compile_time_arg_val(9) != 0;
    constexpr uint32_t cb_act_tiles = get_compile_time_arg_val(10);
    constexpr uint32_t block_k_tiles = get_compile_time_arg_val(11);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(12);
    constexpr uint32_t k_blocks_per_round = get_compile_time_arg_val(13);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t act_cb_blocks = get_compile_time_arg_val(15);
    // Write batching (Refinement 8): row groups drained per wait / flush / pop. The output CB holds
    // DEPTH_OUT batches, so compute fills one while the writer's NoC writes of the other are in flight.
    constexpr uint32_t write_batch = get_compile_time_arg_val(16);
    // R1b A stream (Refinement 9): the K-walk's ragged last K-block, A's page size, A residency.
    constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(17);
    constexpr uint32_t a_page_bytes = get_compile_time_arg_val(18);
    constexpr bool act_resident = get_compile_time_arg_val(19) != 0;
    // R1b injector stall-shadow: A K-blocks the injector keeps in flight (each its own read trid), so the
    // DRAM read of K-block kb+1 overlaps the multicast of kb. 1 = read, barrier, send (no overlap).
    constexpr uint32_t act_ahead = get_compile_time_arg_val(20);
    constexpr auto out_args = TensorAccessorArgs<21>();
    // A's accessor (R1b's injector reads A); every other writer passes the output's args as a stand-in.
    [[maybe_unused]] constexpr auto a_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t row_group_tiles = sb_h * out_block_n_tiles;
    constexpr uint32_t num_row_groups = block_m_tiles / sb_h;
    constexpr uint32_t batch_tiles = write_batch * row_group_tiles;
    constexpr uint32_t batch_rows = write_batch * sb_h;
    static_assert(write_batch >= 1 && num_row_groups % write_batch == 0);

    uint32_t arg = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b0 = get_arg_val<uint32_t>(arg++);
    const uint32_t batches_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t rows_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t col0 = get_arg_val<uint32_t>(arg++);
    const uint32_t cols_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_b = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_m = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_n = get_arg_val<uint32_t>(arg++);
    const uint32_t tensor_m_tiles = get_arg_val<uint32_t>(arg++);
    // Output tiles per tile row (N_out).
    const uint32_t out_n_tiles = get_arg_val<uint32_t>(arg++);
    // R4 A rounds: the A shard's L1 address. R1b: A's buffer address.
    [[maybe_unused]] const uint32_t a_addr = act_mode != 0 ? get_arg_val<uint32_t>(arg++) : 0;
    [[maybe_unused]] const uint32_t tensor_k_tiles =
        (act_stream || act_line) ? get_arg_val<uint32_t>(arg++) : 0;  // R1b / R1a split
    // Perf 1 (tournament 2) tail policy: the host's per-core reader share of the tail (GM_TAIL_POLICY; else
    // TAIL_NC_PCT).
    const tail_split::Policy tail_pol = tail_split::read_policy(arg);
    [[maybe_unused]] const auto a_acc = TensorAccessor(a_args, a_addr, a_page_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, o_page_bytes);
#ifdef GM_PROBE_OWN_BANK
    gm_probe::init(TAIL_BANKS_PROBE, GM_PROBE_SPAN);  // (perf tooling, see tail_split.hpp)
#endif

    constexpr auto mc_act = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    static_assert(mc_act.active == (act_mode != 0));
    static_assert(!(act_stream || act_line) || block_batches == 1);
    static_assert(!act_line || (!act_resident && act_ahead == 1));
    // K deliveries of a block (the Perf 2 head ramp, g1_matmul_kschedule.hpp, on the R1a split A line only; the
    // identity [block_k.., last] everywhere else): an A round is one delivery, laid out with row stride block_k.
    // (Writers without an A stream carry placeholder K args: give them the trivially consistent nominal schedule.)
    using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, (act_line || act_stream) ? last_block_k_tiles : block_k_tiles>;
    static_assert(!gm_ks::ramp || act_line);
    constexpr uint32_t k_deliveries = KS::n;
    static_assert(act_ahead >= 1 && (!act_stream || act_ahead <= act_cb_blocks));
    constexpr uint32_t act_injectors = GM_ACT_INJECTORS;
    // An injector reserves through its next turn r + injectors while compute may still hold round r (packing its
    // output into a CB this RISC has not drained yet), so the ring must hold injectors + 1 K-blocks.
    static_assert(act_injectors == 1 || (act_stream && !act_resident && act_injectors < act_cb_blocks));
    Noc noc;
    [[maybe_unused]] auto a_sender = mc_act.optional_sender(noc);
    [[maybe_unused]] auto a_receiver = mc_act.optional_receiver(noc);
    [[maybe_unused]] const g1_ds::ActKBlocks<block_m_tiles, block_k_tiles, k_blocks_per_round, a_tile_bytes> ds_blocks{
        a_addr};
    constexpr uint32_t act_block_tiles = block_m_tiles * block_k_tiles;
    [[maybe_unused]] constexpr uint32_t act_block_bytes = act_block_tiles * a_tile_bytes;
    [[maybe_unused]] uint32_t act_seq = 0;  // R1b: A K-blocks pushed so far (the write pointer's ring slot)
    // R1b: A K-block j of the block rows starting at `blk_r0` (`blk_rows` valid) into the ring slot at `l1_slot`.
    [[maybe_unused]] auto read_act_kblock = [&](uint32_t l1_slot, uint32_t blk_r0, uint32_t blk_rows, uint32_t j) {
        const uint32_t k_valid = (j == num_k_blocks - 1) ? last_block_k_tiles : block_k_tiles;
        for (uint32_t r = 0; r < blk_rows; ++r) {
            const uint32_t page = (row0 + blk_r0 + r) * tensor_k_tiles + j * block_k_tiles;
            uint32_t l1 = l1_slot + r * block_k_tiles * a_tile_bytes;
            for (uint32_t k = 0; k < k_valid; ++k) {
#ifndef GM_ABLATE_A
                noc_async_read(a_acc.get_noc_addr(page + k), l1, a_tile_bytes);
#endif
                l1 += a_tile_bytes;
            }
        }
    };
    // Rotating injectors: the ring base (the CB is exactly act_cb_blocks K-blocks) and this core's pending turn.
    [[maybe_unused]] const uint32_t act_ring_base = get_write_ptr(cb_act_tiles);
    [[maybe_unused]] const uint32_t act_rounds = nb_b * nb_m * nb_n * k_deliveries;
    // Round r's block rows: rounds walk (mb, nbk, kb) with kb fastest (nb_b = block_batches = 1 under R1b).
    [[maybe_unused]] auto round_rows = [&](uint32_t r, uint32_t& blk_r0, uint32_t& blk_rows) {
        blk_r0 = ((r / k_deliveries) / nb_n % nb_m) * block_m_tiles;
        blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
    };
    // Issue this core's read for its turn `r` (r >= act_seq): reserve through r's slot, read under the turn's trid
    // (alternating, so retiring turn r never waits on the already-issued turn r + injectors).
    [[maybe_unused]] auto turn_trid = [&](uint32_t r) { return (r / act_injectors) % 2 + 1; };
    [[maybe_unused]] auto issue_turn = [&](uint32_t r) {
        cb_reserve_back(cb_act_tiles, (r - act_seq + 1) * act_block_tiles);
        uint32_t blk_r0, blk_rows;
        round_rows(r, blk_r0, blk_rows);
        dataflow_kernel_lib::set_read_trid(noc, turn_trid(r));
        read_act_kblock(act_ring_base + (r % act_cb_blocks) * act_block_bytes, blk_r0, blk_rows, r % num_k_blocks);
        dataflow_kernel_lib::set_read_trid(noc, 0);
    };
    // Rotating injectors: this injector's next turn whose reads are not started yet (>= act_rounds: none), and the
    // read cursor of the turn being issued one tile per poll (cur_left tiles to go; contiguous A only).
    [[maybe_unused]] uint32_t act_pending = act_rounds;
    [[maybe_unused]] uint32_t act_acked = 0;  // rounds below this were acked ahead (an injector's ack after its send)
    [[maybe_unused]] uint32_t cur_turn = 0, cur_left = 0, cur_page = 0, cur_l1 = 0, cur_k = 0, cur_kv = 0;
    if constexpr (act_stream && act_injectors > 1) {
        if (a_sender) {
            for (uint32_t r = 0; r < act_injectors && r < act_rounds; ++r) {
                if (mc_act.should_send(r)) {
                    issue_turn(r);  // this injector's first turn (the ring is empty: no stream traffic yet)
                    act_pending = r + act_injectors;
                    break;
                }
            }
        }
    }
    using ActRx = std::conditional_t<
        act_stream && (act_injectors > 1),
        gm_rx::SplitReceiver<std::remove_cv_t<decltype(mc_act)>, get_named_compile_time_arg_val("act_rt_offset")>,
        gm_rx::NoReceiver>;
    [[maybe_unused]] auto cur_issue = [&](uint32_t n) {
        dataflow_kernel_lib::set_read_trid(noc, turn_trid(cur_turn));
        for (; n && cur_left; --n) {
#ifndef GM_ABLATE_A
            noc_async_read(a_acc.get_noc_addr(cur_page + cur_k), cur_l1, a_tile_bytes);
#endif
            cur_l1 += a_tile_bytes;
            --cur_left;
            if (++cur_k == cur_kv) {  // the K-block's next A row (the slot's row stride is block_k)
                cur_k = 0;
                cur_page += tensor_k_tiles;
                cur_l1 += (block_k_tiles - cur_kv) * a_tile_bytes;
            }
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
    };
    // Start the pending turn when its previous turn is sent (the two trids alternate) and its slots are free.
    [[maybe_unused]] auto try_start_turn = [&]() {
        const uint32_t p = act_pending;
        if (!a_sender || cur_left != 0 || p >= act_rounds || p >= act_seq + act_injectors ||
            !cb_pages_reservable_at_back(cb_act_tiles, (p - act_seq + 1) * act_block_tiles)) {
            return;
        }
        act_pending += act_injectors;
        uint32_t blk_r0, blk_rows;
        round_rows(p, blk_r0, blk_rows);
        const uint32_t j = p % num_k_blocks;
        cur_turn = p;
        cur_kv = (j == num_k_blocks - 1) ? last_block_k_tiles : block_k_tiles;
        cur_left = blk_rows * cur_kv;
        cur_page = (row0 + blk_r0) * tensor_k_tiles + j * block_k_tiles;
        cur_l1 = act_ring_base + (p % act_cb_blocks) * act_block_bytes;
        cur_k = 0;
    };
    // R1a split lines: this core's A row line (rotating injectors); round r = (block, K-block) of the walk.
    constexpr uint32_t a_line_span = act_line ? mc_act.num_senders : 1;
    // K tiles [k_lo, k_hi) of round r's A K-block (its block rows), into the slot-shaped buffer at `l1` (the line
    // stream's staging buffer, so its row stride is the slot's: block_k).
    [[maybe_unused]] auto a_line_read = [&](uint32_t r, uint32_t l1, uint32_t k_lo, uint32_t k_hi) {
        uint32_t blk_r0, blk_rows;
        round_rows(r, blk_r0, blk_rows);
        const uint32_t d = r % k_deliveries;
        const uint32_t kv = KS::kv(d);
        if (k_lo >= kv) {
            return;
        }
        const uint32_t n = (k_hi < kv ? k_hi : kv) - k_lo;
        const uint32_t k0 = KS::k0(d) + k_lo;
        for (uint32_t rr = 0; rr < blk_rows; ++rr) {
            const uint32_t page = (row0 + blk_r0 + rr) * tensor_k_tiles + k0;
            uint32_t dst = l1 + (rr * block_k_tiles + k_lo) * a_tile_bytes;
            for (uint32_t k = 0; k < n; ++k) {
#ifndef GM_ABLATE_A
                noc_async_read(a_acc.get_noc_addr(page + k), dst, a_tile_bytes);
#endif
                dst += a_tile_bytes;
            }
        }
    };
    using ALine = gm_line::Stream<
        cb_act_tiles,
        act_block_tiles,
        act_block_bytes,
        act_cb_blocks,
        a_line_span,
        1,
        block_k_tiles,
        GM_LINE_WINDOW,
        GM_LINE_STARTUP>;
    [[maybe_unused]] ALine a_line(
        act_line ? act_rounds : 0,
        act_line ? gm_line::first_turn<a_line_span>(mc_act) : a_line_span,
        act_line ? get_write_ptr(GM_LINE_STAGE_CB) : 0);
    if constexpr (ds_act && !ds_worker) {
        g1_ds::send_only(ds_blocks, mc_act, a_sender, get_write_ptr(cb_act_tiles), act_cb_blocks, nb_m, num_k_blocks);
        return;
    }

    // tail_writes_both_nocs: the post / done words (semaphores, zero-initialized).
    [[maybe_unused]] uint32_t tail_seq = 0;
    // TAIL_SPLIT_ALL: this core's page-ownership skew (the reader computes the same from the same region args).
    [[maybe_unused]] const uint32_t split_skew =
        tail_split::core_skew(b0, row0, col0, nb_m * block_m_tiles, nb_n * out_block_n_tiles);
    [[maybe_unused]] uint32_t split_pct = TAIL_NC_PCT;  // (GM_INJ_NC_PCT on an A-line injector, set below)
    // w_injector_rebalance option D (GM_INJ_NOSPLIT): an A-line injector's writer writes its whole output itself and
    // never posts to its reader (which multicasts the line's A and would hold the posts between its rounds).
    [[maybe_unused]] bool inj_nosplit = false;
#ifndef GM_INJ_NOSPLIT
#define GM_INJ_NOSPLIT 0
#endif
#if TAIL_SPLIT_MODE != 0
    const uint32_t tail_mbox = get_semaphore(TAIL_SEM_MBOX);
    const uint32_t tail_post = get_semaphore(TAIL_SEM_POST);
    const uint32_t tail_done = get_semaphore(TAIL_SEM_DONE);
#if TAIL_SPLIT_ALL != 0 && TAIL_RING == 0
    const uint32_t tail_row = get_semaphore(TAIL_SEM_ROW);
    const uint32_t tail_col = get_semaphore(TAIL_SEM_COL);
    const uint32_t tail_dim = get_semaphore(TAIL_SEM_DIM);
#endif
#endif
#if GM_R1A_A_WR != 0
    // The line's A M-blocks, read GM_A_WR_AHEAD M-blocks ahead of this core's output drains (the injector's own output
    // is not held behind the whole line's reads): before draining M-block mb, M-blocks [.., mb + GM_A_WR_AHEAD] landed.
    const uint32_t wr_a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t wr_k_tiles = get_arg_val<uint32_t>(arg++);
    const bool wr_injector = get_arg_val<uint32_t>(arg++) != 0;
    if (wr_injector) {
        split_pct = GM_INJ_NOSPLIT ? 0 : GM_INJ_NC_PCT;
        inj_nosplit = GM_INJ_NOSPLIT != 0;
    }
    constexpr uint32_t wr_block_k = GM_A_WR_BLOCK_K;
    constexpr uint32_t wr_tile_bytes = GM_A_WR_TILE_BYTES;
    constexpr uint32_t wr_block_bytes = block_m_tiles * wr_block_k * wr_tile_bytes;
    static_assert(block_batches == 1 && !out_in_place && act_mode == 0 && GM_A_WR_AHEAD >= 1);
    const auto wr_acc = TensorAccessor(a_args, wr_a_addr, a_page_bytes);
    const uint32_t wr_ring = get_write_ptr(cb_act_tiles);  // (this RISC never moves its copy of the pointer)
    volatile tt_l1_ptr uint32_t* wr_posted = tail_split::word(get_semaphore(GM_A_WR_SEM));
    uint32_t wr_read = 0;  // M-blocks read and posted
#if GM_A_WR_TRID != 0
    // w_injector_rebalance option B (GM_A_WR_TRID): each M-block's reads carry their own read trid
    // (GM_A_WR_TRID0 + block % GM_A_WR_TRIDS); the block is posted as soon as ITS trid drained, polled between tile
    // issues and in every wait of this RISC, so a read never holds the output drains behind a whole-RISC barrier.
    // RAW-NoC justification: local_copy_helpers_dataflow set_read_trid / async_read_barrier_with_trid only offer the
    // blocking barrier; the non-blocking probe (ncrisc_noc_read_with_transaction_id_flushed) is what lets the
    // drain loop keep running while a block is in flight.
    constexpr uint32_t wr_trids = GM_A_WR_TRIDS;
    uint32_t wr_issued = 0;  // M-blocks whose reads are issued (>= wr_read)
    auto wr_poll = [&]() {
        while (wr_read < wr_issued) {
            const uint32_t trid = GM_A_WR_TRID0 + wr_read % wr_trids;
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));  // (the NIU took the last issue)
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid)) {
                return;
            }
            invalidate_l1_cache();
            *wr_posted = ++wr_read;
        }
    };
    auto wr_post_oldest = [&]() {  // blocking: the oldest issued block
        noc_async_read_barrier_with_trid(GM_A_WR_TRID0 + wr_read % wr_trids);
        *wr_posted = ++wr_read;
    };
    auto wr_read_through = [&](uint32_t end) {
        if (!wr_injector) {
            return;
        }
        end = end < nb_b * nb_m ? end : nb_b * nb_m;
        for (; wr_issued < end; ++wr_issued) {
            MaybeDeviceZoneScope("wr_a_read");
            if (wr_issued - wr_read == wr_trids) {
                wr_post_oldest();  // (its trid is reused)
            }
            noc_async_read_set_trid(GM_A_WR_TRID0 + wr_issued % wr_trids);
            const uint32_t blk_r0 = (wr_issued % nb_m) * block_m_tiles;
            const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
            for (uint32_t r = 0; r < blk_rows; ++r) {
                const uint32_t page = (row0 + blk_r0 + r) * wr_k_tiles;
                uint32_t l1 = wr_ring + wr_issued * wr_block_bytes + r * wr_block_k * wr_tile_bytes;
                for (uint32_t k = 0; k < wr_k_tiles; ++k) {
#ifndef GM_ABLATE_A_RD
                    noc_async_read(wr_acc.get_noc_addr(page + k), l1, wr_tile_bytes);
#endif
                    l1 += wr_tile_bytes;
                    if (wr_issued != wr_read) {
                        wr_poll();  // an older block may have landed meanwhile (polls the trid counter only)
                    }
                }
            }
            noc_async_read_set_trid(0);
        }
        wr_poll();
    };
#else
    auto wr_poll = [&]() {};
    auto wr_read_through = [&](uint32_t end) {
        if (!wr_injector) {
            return;
        }
        end = end < nb_b * nb_m ? end : nb_b * nb_m;
        for (; wr_read < end; ++wr_read) {
            MaybeDeviceZoneScope("wr_a_read");
            const uint32_t blk_r0 = (wr_read % nb_m) * block_m_tiles;
            const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
            for (uint32_t r = 0; r < blk_rows; ++r) {
                const uint32_t page = (row0 + blk_r0 + r) * wr_k_tiles;
                uint32_t l1 = wr_ring + wr_read * wr_block_bytes + r * wr_block_k * wr_tile_bytes;
                for (uint32_t k = 0; k < wr_k_tiles; ++k) {
#ifndef GM_ABLATE_A_RD
                    noc_async_read(wr_acc.get_noc_addr(page + k), l1, wr_tile_bytes);
#endif
                    l1 += wr_tile_bytes;
                }
            }
            noc_async_read_barrier();
            *wr_posted = wr_read + 1;
        }
    };
#endif
#else
    auto wr_poll = [&]() {};
#endif
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0 && TAIL_RING != 0
    // The post ring (tail_split.hpp TAIL_RING): batches posted / written but not yet popped; the CB front is the
    // oldest.
    static_assert(tail_split::ring >= 1);
    constexpr uint32_t ring_batch_bytes = batch_tiles * o_tile_bytes;
    const uint32_t ring_mb = get_write_ptr(TAIL_RING_CB);
    uint32_t ring_inflight = 0;
    uint32_t ring_oldest = 0;              // core batch index of the oldest in-flight batch
    uint32_t ring_q = 0;                   // core batch index of the next batch
    uint32_t ring_rseq[tail_split::ring];  // per slot: the reader `done` value that frees it
    auto ring_can_retire = [&]() {
        const uint32_t i = ring_oldest % tail_split::ring;
        return tail_split::read(tail_done) >= ring_rseq[i] &&
               ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, TAIL_RING_TRID0 + i);
    };
    auto ring_retire = [&]() {
        const uint32_t i = ring_oldest % tail_split::ring;
        {
            MaybeDeviceZoneScope("wr_tail_wait_reader");
            while (tail_split::read(tail_done) < ring_rseq[i]) {
                wr_poll();
            }
            tail_split::wait_at_least(tail_done, ring_rseq[i]);  // the reader's share left L1
        }
        while (!ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, TAIL_RING_TRID0 + i));
        cb_pop_front(cb_output_tiles, batch_tiles);
        --ring_inflight;
        ++ring_oldest;
    };
#endif

    for (uint32_t bb = 0; bb < nb_b; ++bb) {
        const uint32_t blk_b0 = bb * block_batches;
        const uint32_t blk_b_valid =
            (batches_valid - blk_b0) < block_batches ? (batches_valid - blk_b0) : block_batches;
        for (uint32_t mb = 0; mb < nb_m; ++mb) {
            const uint32_t blk_r0 = mb * block_m_tiles;
            const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
#if GM_R1A_A_WR != 0
            wr_read_through(bb * nb_m + mb + 1 + GM_A_WR_AHEAD);
#endif
            if constexpr (ds_act) {
                // This block row's K-walk of A (R4: nb_b = nb_n = block_batches = 1).
                for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                    MaybeDeviceZoneScope("wr_ds_round");
                    cb_reserve_back(cb_act_tiles, act_block_tiles);
                    g1_ds::worker_round(ds_blocks, mc_act, a_sender, a_receiver, mb, kb, get_write_ptr(cb_act_tiles));
                    cb_push_back(cb_act_tiles, act_block_tiles);
                }
            }
            for (uint32_t nbk = 0; nbk < nb_n; ++nbk) {
                const uint32_t blk_c0 = nbk * out_block_n_tiles;
                const uint32_t blk_cols = block_extent(cols_valid, blk_c0, out_block_n_tiles);
                const uint32_t blk_col = col0 + blk_c0 * GM_OUT_STRIDE;
                if constexpr (act_line) {
                    for (uint32_t d = 0; d < k_deliveries; ++d) {
                        gm_line::round_if<act_line>(
                            a_line, noc, a_sender, a_receiver, a_line_read, act_block_tiles * a_tile_bytes);
                    }
                }
                if constexpr (act_stream) {
                    // R1b: this block's K-walk of A (once per M-block when A is resident across N-blocks).
                    // Every core walks the same nominal sequence, so the cb_act_tiles write pointers are in
                    // lockstep and the injector multicasts its own freshly read slot to the same address.
                    if constexpr (act_injectors > 1) {
                        MaybeDeviceZoneScope("wr_a_rotate");
                        ActRx rx(noc);
                        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                            const uint32_t r = act_seq;
                            if (a_sender && mc_act.should_send(r)) {
                                if (cur_left != 0 && cur_turn == r) {
                                    MaybeDeviceZoneScope("wr_a_issue");
                                    cur_issue(cur_left);  // the paced reads not issued by now
                                }
                                if (act_pending == r) {
                                    MaybeDeviceZoneScope("wr_a_issue");
                                    issue_turn(r);  // its slots were busy until now: blocking
                                    act_pending += act_injectors;
                                }
                                {
                                    MaybeDeviceZoneScope("wr_a_barrier");
                                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, turn_trid(r));
                                }
                                const uint32_t slot = act_ring_base + (r % act_cb_blocks) * act_block_bytes;
                                {
                                    MaybeDeviceZoneScope("wr_a_send");
#ifdef GM_ABLATE_A_SEND
                                    a_sender->send(slot, slot, 32);
#else
                                    a_sender->send(slot, slot, act_block_bytes);
#endif
                                }
                                cb_push_back(cb_act_tiles, act_block_tiles);
                                ++act_seq;
                                // Round r + 1's ack BEFORE this injector starts its next turn (the ack gates r + 1's
                                // send; this core consumed round r - 1's flag before its own turn).
                                if (act_seq < act_rounds && !mc_act.should_send(act_seq) &&
                                    cb_pages_reservable_at_back(cb_act_tiles, act_block_tiles)) {
                                    rx.ack(act_seq);
                                    act_acked = act_seq + 1;
                                }
                                try_start_turn();
                            } else {
                                MaybeDeviceZoneScope("wr_a_recv1");
                                if (act_acked <= r) {
                                    cb_reserve_back(cb_act_tiles, act_block_tiles);
                                    rx.ack(r);
                                }
                                try_start_turn();
                                {
                                    MaybeDeviceZoneScope("wr_a_wait");
                                    while (!rx.ready(r)) {
                                        if (cur_left != 0) {
                                            cur_issue(1);  // one read per poll: paced by the NoC's own injection
                                        }
                                    }
                                    rx.wait(r);
                                }
                                cb_push_back(cb_act_tiles, act_block_tiles);
                                ++act_seq;
                            }
                        }
                    } else if (!act_resident || nbk == 0) {
                        if (a_sender) {
                            MaybeDeviceZoneScope("wr_a_inject");
                            // Injector: K-block j lands (j - kb) slots past the write pointer (the CB is
                            // exactly act_cb_blocks slots); its reads carry trid (j % act_ahead) + 1, freed by
                            // retiring j - act_ahead, so retiring kb leaves kb+1 .. kb+ahead-1 on the wire.
                            const uint32_t slot0 = get_write_ptr(cb_act_tiles);
                            const uint32_t ring_base = slot0 - (act_seq % act_cb_blocks) * act_block_bytes;
                            uint32_t issued_from = 0;  // K-block at the write pointer
                            auto issue = [&](uint32_t j) {
                                cb_reserve_back(cb_act_tiles, (j + 1 - issued_from) * act_block_tiles);
                                const uint32_t l1_slot =
                                    ring_base + ((act_seq + j - issued_from) % act_cb_blocks) * act_block_bytes;
                                const uint32_t k_valid = (j == num_k_blocks - 1) ? last_block_k_tiles : block_k_tiles;
                                dataflow_kernel_lib::set_read_trid(noc, j % act_ahead + 1);
                                for (uint32_t r = 0; r < blk_rows; ++r) {
                                    const uint32_t page = (row0 + blk_r0 + r) * tensor_k_tiles + j * block_k_tiles;
                                    uint32_t l1 = l1_slot + r * block_k_tiles * a_tile_bytes;
                                    for (uint32_t k = 0; k < k_valid; ++k) {
#ifndef GM_ABLATE_A
                                        noc_async_read(a_acc.get_noc_addr(page + k), l1, a_tile_bytes);
#endif
                                        l1 += a_tile_bytes;
                                    }
                                }
                            };
                            for (uint32_t j = 0; j + 1 < act_ahead && j < num_k_blocks; ++j) {
                                issue(j);
                            }
                            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                                if (kb + act_ahead - 1 < num_k_blocks) {
                                    issue(kb + act_ahead - 1);
                                }
                                {
                                    MaybeDeviceZoneScope("wr_a_barrier");
                                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, kb % act_ahead + 1);
                                }
                                const uint32_t slot = get_write_ptr(cb_act_tiles);
                                {
                                    MaybeDeviceZoneScope("wr_a_send");
#ifdef GM_ABLATE_A_SEND
                                    a_sender->send(slot, slot, 32);
#else
                                    a_sender->send(slot, slot, act_block_bytes);
#endif
                                }
                                cb_push_back(cb_act_tiles, act_block_tiles);
                                ++issued_from;
                                ++act_seq;
                            }
                            dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
                        } else {
                            MaybeDeviceZoneScope("wr_a_receive");
                            for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                                cb_reserve_back(cb_act_tiles, act_block_tiles);
                                a_receiver->receive();
                                cb_push_back(cb_act_tiles, act_block_tiles);
                            }
                        }
                    }
                }
                const bool last_block = bb + 1 == nb_b && mb + 1 == nb_m && nbk + 1 == nb_n;
                for (uint32_t bi = 0; bi < block_batches; ++bi) {
                    const bool batch_valid = bi < blk_b_valid;
                    const uint32_t batch = b0 + blk_b0 + bi;
                    // tail_writes_both_nocs: the LAST batch of the core's LAST block is split with the reader.
                    // Its output exists only once the reader has pushed its final K-block, so the reader is
                    // free to serve it. An earlier batch of a multi-batch block (R1d) must NOT be held for the
                    // reader: the reader is still walking the block's later batches, the held output CB stalls
                    // compute, compute stops freeing the input CBs, and the reader never gets there (Refinement
                    // 12: bf16 PDL H pass, block_batches = 32, deadlock).
                    // TAIL_SPLIT_ALL (Refinement 3): every batch of the walk is split (the reader serves posts while
                    // it waits for input space, so holding an earlier batch cannot deadlock).
                    const bool tail = tail_split::active && !out_in_place && !inj_nosplit &&
                                      (tail_split::all_blocks || (last_block && bi + 1 == block_batches));
                    for (uint32_t g = 0; g < num_row_groups; g += write_batch) {
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0 && TAIL_RING != 0
                        if (tail) {
                            if (ring_inflight == tail_split::ring) {
                                ring_retire();  // ring / CB slots full: the oldest goes first
                            }
                            {
                                MaybeDeviceZoneScope("wr_wait_out");
                                while (
                                    !cb_pages_available_at_front(cb_output_tiles, (ring_inflight + 1) * batch_tiles)) {
                                    if (ring_inflight != 0 && ring_can_retire()) {
                                        ring_retire();
                                    }
                                    wr_poll();
                                }
                            }
                            const uint32_t i = ring_q % tail_split::ring;
                            uint32_t l1_base = get_read_ptr(cb_output_tiles) + ring_inflight * ring_batch_bytes;
                            if (l1_base >= get_local_cb_interface(cb_output_tiles).fifo_limit) {
                                l1_base -= get_local_cb_interface(cb_output_tiles).fifo_size;
                            }
                            const uint32_t g_row = g * sb_h;
                            const uint32_t left = blk_rows > g_row ? blk_rows - g_row : 0;
                            const uint32_t rows = batch_valid ? (left < batch_rows ? left : batch_rows) : 0;
                            const uint32_t trow0 = batch * tensor_m_tiles + row0 + blk_r0 + g_row;
                            {
                                volatile tt_l1_ptr tail_split::Slot* sl =
                                    tail_split::slot_at(ring_mb, tail_seq % tail_split::ring);
                                sl->l1 = l1_base;
                                sl->trow = trow0;
                                sl->col = blk_col;
                                sl->dim = (rows << 16) | blk_cols;
                                ++tail_seq;
                                *tail_split::word(tail_post) = tail_seq;  // the seq word last: the reader polls it
                                ring_rseq[i] = tail_seq;
                            }
#ifndef GM_ABLATE_WR  // perf tooling (host ABLATE_DEFINES): the writer's own share is stubbed
                            {
                                MaybeDeviceZoneScope("wr_write");
                                for (uint32_t r = 0; r < rows; ++r) {
                                    const uint32_t trow = trow0 + r;
                                    const uint32_t page0 = trow * out_n_tiles + blk_col;
                                    uint32_t l1 = l1_base + r * out_block_n_tiles * o_tile_bytes;
#if GM_OUT_L1_WALK != 0
                                    gm_l1::PageWalk w(
                                        page0, out_acc.bank_base_address, out_acc.get_aligned_page_size());
#endif
                                    for (uint32_t n = 0; n < blk_cols; ++n) {
                                        const uint32_t page = page0 + n * GM_OUT_STRIDE;
                                        if (!tail_split::reader_owns_page(page, split_skew, split_pct)) {
#if GM_OUT_L1_WALK != 0
                                            noc_async_write_one_packet_with_trid(
                                                l1, w.noc_addr(), o_tile_bytes, TAIL_RING_TRID0 + i);
#else
                                            noc_async_write_one_packet_with_trid(
                                                l1, out_acc.get_noc_addr(page), o_tile_bytes, TAIL_RING_TRID0 + i);
#endif
                                        }
#if GM_OUT_L1_WALK != 0
                                        w.next();
#endif
                                        l1 += o_tile_bytes;
                                    }
                                }
                            }
#endif
                            ++ring_inflight;
                            ++ring_q;
                            while (ring_inflight != 0 && ring_can_retire()) {
                                ring_retire();  // opportunistic: already served and left L1
                            }
                            continue;
                        }
#endif
                        {
                            MaybeDeviceZoneScope("wr_wait_out");
                            while (!cb_pages_available_at_front(cb_output_tiles, batch_tiles)) {
                                wr_poll();
                            }
                            cb_wait_front(cb_output_tiles, batch_tiles);
                        }
#if TAIL_SPLIT_MODE != 0
                        if (tail) {
                            ++tail_seq;
#if TAIL_SPLIT_ALL != 0 && TAIL_RING == 0
                            {
                                const uint32_t g_row = g * sb_h;
                                const uint32_t left = blk_rows > g_row ? blk_rows - g_row : 0;
                                tail_split::post_region(
                                    tail_row,
                                    tail_col,
                                    tail_dim,
                                    {batch * tensor_m_tiles + row0 + blk_r0 + g_row,
                                     batch_valid ? (left < batch_rows ? left : batch_rows) : 0,
                                     blk_col,
                                     blk_cols});
                            }
#endif
                            tail_split::post(tail_mbox, tail_post, get_read_ptr(cb_output_tiles), tail_seq);
                        }
#endif
#ifdef GM_ABLATE_WR
                        // Perf tooling (host ABLATE_DEFINES): the output writes are stubbed (wait / pop only).
                        if (false) {
#else
                        if (!out_in_place && batch_valid) {
#endif
                            MaybeDeviceZoneScope("wr_write");
                            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
                            for (uint32_t r = 0; r < batch_rows; ++r) {
                                const uint32_t blk_row = g * sb_h + r;
                                if (blk_row >= blk_rows) {
                                    break;
                                }
                                const uint32_t trow = batch * tensor_m_tiles + row0 + blk_r0 + blk_row;
                                out_rows::write_row(
                                    out_acc,
                                    out_n_tiles,
                                    o_tile_bytes,
                                    l1_base + r * out_block_n_tiles * o_tile_bytes,
                                    trow,
                                    blk_col,
                                    blk_cols,
                                    [&](uint32_t n) {
                                        if constexpr (tail_split::all_blocks) {
                                            return !tail_split::reader_owns_page(
                                                trow * out_n_tiles + blk_col + n * GM_OUT_STRIDE,
                                                split_skew,
                                                split_pct);
                                        } else {
                                            return !tail || !tail_split::reader_owns(n, blk_cols, tail_pol);
                                        }
                                    },
                                    GM_OUT_STRIDE);
                            }
                            noc_async_writes_flushed();  // slot is free once the writes left L1
                        }
#if TAIL_SPLIT_MODE != 0
                        if (tail) {
                            MaybeDeviceZoneScope("wr_tail_wait_reader");
                            while (tail_split::read(tail_done) < tail_seq) {
                                wr_poll();
                            }
                            tail_split::wait_at_least(tail_done, tail_seq);  // the reader's share left L1
                        }
#endif
                        cb_pop_front(cb_output_tiles, batch_tiles);
                    }
                }
            }
        }
    }
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0 && TAIL_RING != 0
    while (ring_inflight != 0) {
        ring_retire();
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_PACKET_TAG, 0);  // clear the trid tag the ring left
#endif
#if GM_R1A_A_WR != 0 && GM_A_WR_TRID != 0
    while (wr_read < wr_issued) {
        wr_post_oldest();
    }
#endif
    MaybeDeviceZoneScope("wr_final_barrier");
    noc_async_write_barrier();
}

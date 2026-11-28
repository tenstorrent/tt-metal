// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_minimal_matmul writer (BRISC / NoC1) — block operation `store_block` (op_design.md, Block schedule).
//
// Drains the output CB in row groups of sb_h x out_block_n tiles (TileRowMajor, matching the compute's per-row-group
// push) and writes the valid tiles to the interleaved output (DRAM or L1) through TensorAccessor. Padded rows /
// columns of ragged edge blocks are skipped. One flush per `write_batch` row groups (the CB slot may be reused once
// the writes have left L1), one barrier at the end. Every leading dim of A is folded into the output's rows.
//
// Regime R1b A stream (`act_mode` = 1): on a 1-D N split every core needs every A K-block, so this RISC produces
// cb_act_tiles: before each block's output it walks the block's K-blocks, the injector (the channel's fixed sender,
// or rotating senders on the bank-local split) reading each A K-block from DRAM / L1 into its slot and multicasting
// it to every core's same slot, the others acking and waiting. The reader streams only B.
//
// Regime R1a split lines (`act_mode` = 2, host R1A_SPLIT_LINES): this RISC runs the A ROW LINE of R1a
// (line_stream.hpp: rotating injectors, each line core reading + multicasting every grid_n-th A K-block of its row
// region) and produces cb_act_tiles; the reader runs the B column line. Per block: its K-walk of A, then its output.

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead):
//   wr_wait_out   cb_wait_front on a row-group batch   (starved: compute has not packed it yet)
//   wr_write      the batch's NoC write issue + flush
//   wr_final_barrier  the closing noc_async_write_barrier
//   wr_tail_wait_reader  (Perf 2) last block: wait for the reader's NoC0 share of a batch to leave L1 before pop
// Perf 2 tail write split (tail_split.hpp): on the core's LAST block the writer posts each output batch to the
// reader (idle once its K-walk is done), writes its own share on NoC1 and pops only after the reader's share
// left L1. PERF FOCUS 1 write stream 60 -> 44 us (17.8 MB from 110 cores; all-NoC1 ~300 GB/s, split ~410).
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
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/dyn_noc_compat.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/tail_split.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/out_rows.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/a_segments.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/line_stream.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/b_share.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads/gmm/kernels/g1_minimal_matmul_kschedule.hpp"
#include "g1_minimal_matmul_rx_split.hpp"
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
// (g1_minimal_matmul_rx_split.hpp). An injector starts its next turn's reads only AFTER its send and after its ack of
// round r + 1, never in front of the send (HEAD issued it before the send whenever the slots were free: ~3 us in front
// of every first-cycle send), and issues them ONE TILE PER POLL of the data flag while it waits for the other
// injectors' rounds: paced by its own request injection, its read responses take only the multicast's spare NoC
// bandwidth (a burst slowed each overlapped round ~1.3 us). Turn reads still pending at the turn are issued then;
// a turn whose slots never freed in time is issued (blocking) at the turn, never blocking a send on compute.
// Qwen3.8 M = 128 gate_up, bank split, A alone 47.4 -> 41.6 us; FLUX context_embedder whole op 248 -> 231 us.
#ifndef GM_ACT_INJECTORS
#define GM_ACT_INJECTORS 1
#endif
// R1b per-injector channels (Refinement 3, host ACT_STREAM_CHANNELS): the rotating injectors' rounds go out on
// GM_ACT_CHANNELS fixed-sender channels ("act", "act1", "act2": injector c is the sender of channel c, round r on
// channel r % GM_ACT_CHANNELS) instead of one rotating-sender channel. On one channel a core may ack round r + 1 only
// after it consumed round r's data-ready flag (one flag word per core), so every round paid the multicast AND a full
// ack / flag round trip over the whole split in series (PERF FOCUS 1, 110 cores: ~2.25 us per round with the payload
// stubbed). Per channel the flag is reused only every GM_ACT_CHANNELS rounds, so a core acks up to
// GM_ACT_CHANNELS - 1 rounds ahead (as its ring slots free) and the next rounds' handshakes overlap the current
// round's multicast. 1 = the single rotating-sender channel (that protocol).
#ifndef GM_ACT_CHANNELS
#define GM_ACT_CHANNELS 1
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
    constexpr uint32_t block_m_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t out_block_n_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t sb_h = get_compile_time_arg_val(3);
    constexpr uint32_t o_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t o_page_bytes = get_compile_time_arg_val(5);
    // A role of this RISC: 0 none, 1 = R1b's A stream, 2 = R1a's A row line (split lines).
    constexpr uint32_t act_mode = get_compile_time_arg_val(6);
    constexpr bool act_stream = act_mode == 1;  // R1b: the A K-block broadcast runs here
    constexpr bool act_line = act_mode == 2;    // R1a split lines: the A row line runs here
    constexpr uint32_t cb_act_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t block_k_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(9);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t act_cb_blocks = get_compile_time_arg_val(11);  // cb_act_tiles depth in K-blocks
    // Write batching: row groups drained per wait / flush / pop. The output CB holds DEPTH_OUT batches, so compute
    // fills one while the writer's NoC writes of the other are in flight.
    constexpr uint32_t write_batch = get_compile_time_arg_val(12);
    // A stream: the K-walk's ragged last K-block, A's page size, A residency.
    constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(13);
    constexpr uint32_t a_page_bytes = get_compile_time_arg_val(14);
    constexpr bool act_resident = get_compile_time_arg_val(15) != 0;
    // R1b injector stall-shadow: A K-blocks the injector keeps in flight (each its own read trid), so the
    // DRAM read of K-block kb+1 overlaps the multicast of kb. 1 = read, barrier, send (no overlap).
    constexpr uint32_t act_ahead = get_compile_time_arg_val(16);
    constexpr auto out_args = TensorAccessorArgs<17>();
    // A's accessor (the A stream / line reads A); every other writer passes the output's args as a stand-in.
    [[maybe_unused]] constexpr auto a_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t row_group_tiles = sb_h * out_block_n_tiles;
    constexpr uint32_t num_row_groups = block_m_tiles / sb_h;
    constexpr uint32_t batch_tiles = write_batch * row_group_tiles;
    constexpr uint32_t batch_rows = write_batch * sb_h;
    static_assert(write_batch >= 1 && num_row_groups % write_batch == 0);

    uint32_t arg = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t rows_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t col0 = get_arg_val<uint32_t>(arg++);
    const uint32_t cols_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_m = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_n = get_arg_val<uint32_t>(arg++);
    [[maybe_unused]] const uint32_t tensor_m_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t out_n_tiles = get_arg_val<uint32_t>(arg++);  // output tiles per tile row
    // A stream / line: A's buffer address, its K tiles and (A = [prefix, suffix]) the segment table.
    [[maybe_unused]] const uint32_t a_addr = act_mode != 0 ? get_arg_val<uint32_t>(arg++) : 0;
    [[maybe_unused]] const uint32_t tensor_k_tiles = act_mode != 0 ? get_arg_val<uint32_t>(arg++) : 0;
    [[maybe_unused]] a_segments::Table a_tab{};
    if constexpr (act_mode != 0) {
        a_tab = a_segments::read_table(a_addr, tensor_k_tiles, arg);
    }
    const auto out_acc = TensorAccessor(out_args, out_addr, o_page_bytes);
    // Tail policy: the host's per-core reader share of the tail (GM_TAIL_POLICY; else TAIL_NC_PCT).
    const tail_split::Policy tail_pol = tail_split::read_policy(arg);
#ifdef GM_SWX
    // t2p2_swiglu_bank_exchange (host BANK_LOCAL_SWIGLU_XCHG): swiglu on one-column bank units -- a core's block is
    // all gate columns (role 0) or all up columns (role 1). Per block, after its K-walk, each core writes the partner
    // rows of its accumulated block (cb_partials, partials format) into its partners' GM_SWX_CB, which holds only the
    // receiver's live rows (GM_SWX_ROWS rows: sent row r lands at row r - send_lo, same column positions; same L1
    // address on every core: one slot, the write pointer never leaves the base), bumps their DATA
    // by the tiles sent, then waits for its own DATA and fronts GM_SWX_CB to compute. The gate core keeps rows
    // [0, GM_SWX_ROWS) and sends the rest, the up core sends rows [0, GM_SWX_ROWS) and keeps the rest (one-sided:
    // GM_SWX_ROWS == block_m, the up core keeps none: its writer pops the partials and writes no output). READY: a
    // receiver frees GM_SWX_CB (reserve) and signals each partner once per block before the walk.
    // Table: role, expected tiles per block, parts, 5 words per part (noc x, noc y, my col, partner col, cols).
    // The tail write split is off under GM_SWX: this RISC writes every output row of the core.
    constexpr uint32_t swx_cb = GM_SWX_CB;
    constexpr uint32_t swx_pcb = GM_SWX_PARTIALS_CB;
    constexpr uint32_t swx_tile_bytes = GM_SWX_TILE_BYTES;
    constexpr uint32_t swx_block_n = out_block_n_tiles;              // one output column per B column
    constexpr uint32_t swx_blk_tiles = block_m_tiles * swx_block_n;  // cb_partials: the whole block
    constexpr uint32_t swx_live_tiles = GM_SWX_ROWS * swx_block_n;   // GM_SWX_CB: the receiver's kept rows
    constexpr uint32_t swx_rows = GM_SWX_ROWS;
    static_assert(swx_rows == block_m_tiles || 2 * swx_rows == block_m_tiles);
    const uint32_t swx_role = get_arg_val<uint32_t>(arg++);  // 0 gate, 1 up, 2 idle (no columns)
    const bool swx_up = swx_role == 1;
    const uint32_t swx_expect = get_arg_val<uint32_t>(arg++);
    const uint32_t swx_nparts = get_arg_val<uint32_t>(arg++);
    const uint32_t swx_part0 = arg;
    auto swx_part = [&](uint32_t p, uint32_t i) { return get_arg_val<uint32_t>(swx_part0 + 5 * p + i); };
    const uint32_t swx_ready = get_semaphore(GM_SWX_SEM_READY);
    const uint32_t swx_data = get_semaphore(GM_SWX_SEM_DATA);
    // rows this core sends / keeps (output rows of each block: [swx_row0, swx_row0 + swx_out_rows))
    const uint32_t swx_send_lo = swx_up ? 0 : swx_rows;
    const uint32_t swx_send_hi = swx_up ? swx_rows : block_m_tiles;
    const uint32_t swx_row0 = swx_up ? swx_rows : 0;
    const uint32_t swx_out_rows = swx_role == 2 ? 0 : swx_up ? block_m_tiles - swx_rows : swx_rows;
    const bool swx_sends = swx_send_hi > swx_send_lo && swx_nparts != 0;
    uint32_t swx_seq = 0;
#endif

    [[maybe_unused]] const auto a_acc = TensorAccessor(a_args, a_addr, a_page_bytes);

    constexpr auto mc_act = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    static_assert(mc_act.active == (act_mode != 0));
    constexpr auto mc_act1 = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("act1_ct_offset"), get_named_compile_time_arg_val("act1_rt_offset")>();
    constexpr auto mc_act2 = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("act2_ct_offset"), get_named_compile_time_arg_val("act2_rt_offset")>();
    constexpr uint32_t act_channels = GM_ACT_CHANNELS;
    static_assert(act_channels >= 1 && act_channels <= 3);
    static_assert(mc_act1.active == (act_channels > 1) && mc_act2.active == (act_channels > 2));
    static_assert(!act_line || (!act_resident && act_ahead == 1));
    // K deliveries of a block (the Perf 2 head ramp, g1_minimal_matmul_kschedule.hpp, on the R1a split A line only; the
    // identity [block_k.., last] everywhere else): an A round is one delivery, laid out with row stride block_k, or
    // the delivery's width kv under GM_COMPACT_A.
    // (Writers without an A stream carry placeholder K args: give them the trivially consistent nominal schedule.)
    using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, (act_line || act_stream) ? last_block_k_tiles : block_k_tiles>;
    static_assert(!gm_ks::ramp || act_line);
    constexpr uint32_t k_deliveries = KS::n;
    static_assert(act_ahead >= 1 && (!act_stream || act_ahead <= act_cb_blocks));
    constexpr uint32_t act_injectors = GM_ACT_INJECTORS;
    // An injector reserves through its next turn r + injectors while compute may still hold round r (packing its
    // output into a CB this RISC has not drained yet), so the ring must hold injectors + 1 K-blocks.
    static_assert(act_injectors == 1 || (act_stream && !act_resident && act_injectors < act_cb_blocks));
    static_assert(act_channels == 1 || act_channels == act_injectors);
    Noc noc;
    [[maybe_unused]] auto a_sender = mc_act.optional_sender(noc);
    [[maybe_unused]] auto a_receiver = mc_act.optional_receiver(noc);
    [[maybe_unused]] auto a_sender1 = mc_act1.optional_sender(noc);
    [[maybe_unused]] auto a_sender2 = mc_act2.optional_sender(noc);
    // Rotating A stream: does round r belong to this core, and its multicast (on the round's channel).
    [[maybe_unused]] auto act_sends = [&](uint32_t r) -> bool {
        if constexpr (act_channels == 1) {
            return mc_act.should_send(r);
        } else {
            const uint32_t c = r % act_channels;
            return c == 0 ? mc_act.should_send(r) : c == 1 ? mc_act1.should_send(r) : mc_act2.should_send(r);
        }
    };
    [[maybe_unused]] const bool act_injector =
        act_channels == 1 ? a_sender.has_value() : (mc_act.can_send() || mc_act1.can_send() || mc_act2.can_send());
    [[maybe_unused]] auto act_send = [&](uint32_t r, uint32_t slot, uint32_t bytes) {
        const uint32_t c = act_channels == 1 ? 0 : r % act_channels;
        if (c == 0) {
            if constexpr (mc_act.active) {
                a_sender->send(slot, slot, bytes);
            }
        } else if (c == 1) {
            if constexpr (mc_act1.active) {
                a_sender1->send(slot, slot, bytes);
            }
        } else {
            if constexpr (mc_act2.active) {
                a_sender2->send(slot, slot, bytes);
            }
        }
    };
    constexpr uint32_t act_block_tiles = block_m_tiles * block_k_tiles;
    [[maybe_unused]] constexpr uint32_t act_block_bytes = act_block_tiles * a_tile_bytes;
    [[maybe_unused]] uint32_t act_seq = 0;  // R1b: A K-blocks pushed so far (the write pointer's ring slot)
    // R1b: A K-block j of the block rows starting at `blk_r0` (`blk_rows` valid) into the ring slot at `l1_slot`.
    [[maybe_unused]] auto read_act_kblock = [&](uint32_t l1_slot, uint32_t blk_r0, uint32_t blk_rows, uint32_t j) {
        const uint32_t k_valid = (j == num_k_blocks - 1) ? last_block_k_tiles : block_k_tiles;
        if constexpr (a_segments::num > 1) {
            const a_segments::Pos at = a_segments::locate(a_tab, j * block_k_tiles);
            for (uint32_t r = 0; r < blk_rows; ++r) {
                a_segments::read_row(
                    a_args,
                    a_tab,
                    a_page_bytes,
                    a_tile_bytes,
                    l1_slot + r * block_k_tiles * a_tile_bytes,
                    row0 + blk_r0 + r,
                    at,
                    k_valid);
            }
        } else {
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
        }
    };
    // Rotating injectors: the ring base (the CB is exactly act_cb_blocks K-blocks) and this core's pending turn.
    [[maybe_unused]] const uint32_t act_ring_base = get_write_ptr(cb_act_tiles);
    [[maybe_unused]] const uint32_t act_rounds = nb_m * nb_n * k_deliveries;
    // Round r's block rows: rounds walk (mb, nbk, kb) with kb fastest.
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
        if (act_injector) {
            for (uint32_t r = 0; r < act_injectors && r < act_rounds; ++r) {
                if (act_sends(r)) {
                    issue_turn(r);  // this injector's first turn (the ring is empty: no stream traffic yet)
                    act_pending = r + act_injectors;
                    break;
                }
            }
        }
    }
    using ActRx = std::conditional_t<
        act_stream && (act_injectors > 1),
        std::conditional_t<
            act_channels == 1,
            gm_rx::SplitReceiver<std::remove_cv_t<decltype(mc_act)>, get_named_compile_time_arg_val("act_rt_offset")>,
            gm_rx::FixedSplitReceiver<std::remove_cv_t<decltype(mc_act)>>>,
        gm_rx::NoReceiver>;
    using ActRx1 = std::conditional_t<
        act_stream && (act_channels > 1),
        gm_rx::FixedSplitReceiver<std::remove_cv_t<decltype(mc_act1)>>,
        gm_rx::NoReceiver>;
    using ActRx2 = std::conditional_t<
        act_stream && (act_channels > 2),
        gm_rx::FixedSplitReceiver<std::remove_cv_t<decltype(mc_act2)>>,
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
        if (!act_injector || cur_left != 0 || p >= act_rounds || p >= act_seq + act_injectors ||
            !cb_pages_reservable_at_back(cb_act_tiles, (p - act_seq + 1) * act_block_tiles)) {
            return;
        }
        act_pending += act_injectors;
        if constexpr (a_segments::num > 1) {
            MaybeDeviceZoneScope("wr_a_issue");
            issue_turn(p);  // segmented A: one burst
        } else {
            uint32_t blk_r0, blk_rows;
            round_rows(p, blk_r0, blk_rows);
            const uint32_t j = p % num_k_blocks;
            cur_turn = p;
            cur_kv = (j == num_k_blocks - 1) ? last_block_k_tiles : block_k_tiles;
            cur_left = blk_rows * cur_kv;
            cur_page = (row0 + blk_r0) * tensor_k_tiles + j * block_k_tiles;
            cur_l1 = act_ring_base + (p % act_cb_blocks) * act_block_bytes;
            cur_k = 0;
        }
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
        const uint32_t a_stride = gm_ks::compact_a ? kv : block_k_tiles;
        if constexpr (a_segments::num > 1) {
            const a_segments::Pos at = a_segments::locate(a_tab, k0);
            for (uint32_t rr = 0; rr < blk_rows; ++rr) {
                a_segments::read_row(
                    a_args,
                    a_tab,
                    a_page_bytes,
                    a_tile_bytes,
                    l1 + (rr * a_stride + k_lo) * a_tile_bytes,
                    row0 + blk_r0 + rr,
                    at,
                    n);
            }
        } else {
            for (uint32_t rr = 0; rr < blk_rows; ++rr) {
                const uint32_t page = (row0 + blk_r0 + rr) * tensor_k_tiles + k0;
                uint32_t dst = l1 + (rr * a_stride + k_lo) * a_tile_bytes;
                for (uint32_t k = 0; k < n; ++k) {
#ifndef GM_ABLATE_A
                    noc_async_read(a_acc.get_noc_addr(page + k), dst, a_tile_bytes);
#endif
                    dst += a_tile_bytes;
                }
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

#if GM_BSH != 0
    // P2E2 BRISC share (b_share.hpp): this RISC reads the writer rows of each of this core's B turns on NoC1.
    static_assert(act_line);
    constexpr auto bsh_args = TensorAccessorArgs<GM_BSH_CT_OFFSET>();   // appended after the mcast args
    gm_bsh::Issuer<block_k_tiles, GM_BSH_WINDOW, GM_LINE_STARTUP> bsh;  // (GM_BSH_WINDOW: rounds ahead, >= the line's)
    bsh.init(act_rounds);
    const auto bsh_acc = TensorAccessor(bsh_args, bsh.b_addr(), GM_BSH_PAGE_BYTES);
    auto bsh_read = [&](uint32_t r, uint32_t l1, uint32_t k_lo, uint32_t k_hi) {
        const uint32_t d = r % k_deliveries;
        const uint32_t kv = KS::kv(d);
        const uint32_t c0 = ((r / k_deliveries) % nb_n) * GM_BSH_BLOCK_N;
        const uint32_t blk_cols = block_extent(cols_valid, c0, GM_BSH_BLOCK_N);
        const uint32_t hi = k_hi < kv ? k_hi : kv;
        for (uint32_t k = k_lo; k < hi; ++k) {
            const uint32_t kk = KS::k0(d) + k;
            if (!gm_bsh::writer_row(kk)) {
                continue;
            }
            const uint32_t page = col0 + c0 + kk * GM_BSH_NT;
            uint32_t dst = l1 + k * GM_BSH_BLOCK_N * GM_BSH_TILE_BYTES;
            for (uint32_t n = 0; n < blk_cols; ++n) {
                noc_async_read(bsh_acc.get_noc_addr(page + n), dst, GM_BSH_TILE_BYTES);
                dst += GM_BSH_TILE_BYTES;
            }
        }
    };
#endif

    // tail_writes_both_nocs: the post / done words (semaphores, zero-initialized).
    [[maybe_unused]] uint32_t tail_seq = 0;
#if TAIL_SPLIT_MODE != 0
    const uint32_t tail_mbox = get_semaphore(TAIL_SEM_MBOX);
    const uint32_t tail_post = get_semaphore(TAIL_SEM_POST);
    const uint32_t tail_done = get_semaphore(TAIL_SEM_DONE);
#endif

    {
        for (uint32_t mb = 0; mb < nb_m; ++mb) {
            const uint32_t blk_r0 = mb * block_m_tiles;
            const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
            for (uint32_t nbk = 0; nbk < nb_n; ++nbk) {
                const uint32_t blk_c0 = nbk * out_block_n_tiles;
                const uint32_t blk_cols = block_extent(cols_valid, blk_c0, out_block_n_tiles);
                const uint32_t blk_col = col0 + blk_c0 * GM_OUT_STRIDE;
#ifdef GM_SWX
                if (swx_expect != 0) {
                    MaybeDeviceZoneScope("wr_swx_ready");
                    cb_reserve_back(swx_cb, swx_live_tiles);  // compute released the previous block
                    for (uint32_t p = 0; p < swx_nparts; ++p) {
                        noc_semaphore_inc(get_noc_addr(swx_part(p, 0), swx_part(p, 1), swx_ready), 1);
                    }
                }
#endif
                if constexpr (act_line) {
                    for (uint32_t d = 0; d < k_deliveries; ++d) {
                        // Only the delivery's valid A tiles go on the wire under GM_COMPACT_A (else the full slot).
                        const uint32_t bytes =
                            (gm_ks::compact_a ? block_m_tiles * KS::kv(d) : act_block_tiles) * a_tile_bytes;
#if GM_BSH != 0
                        bsh.round(bsh_read);
#endif
                        gm_line::round_if<act_line>(a_line, noc, a_sender, a_receiver, a_line_read, bytes);
                    }
                }
                if constexpr (act_stream) {
                    // R1b: this block's K-walk of A (once per M-block when A is resident across N-blocks).
                    // Every core walks the same nominal sequence, so the cb_act_tiles write pointers are in
                    // lockstep and the injector multicasts its own freshly read slot to the same address.
                    if constexpr (act_injectors > 1) {
                        MaybeDeviceZoneScope("wr_a_rotate");
                        gm_rx::Rotating<ActRx, ActRx1, ActRx2, act_channels> rx(noc, mc_act, mc_act1, mc_act2);
                        // Ack the rounds [act_acked, limit) this core does not send, while their ring slots are free
                        // (round q's slot is free once compute popped round q - ring depth).
                        auto ack_ahead = [&](uint32_t limit) {
                            limit = limit < act_rounds ? limit : act_rounds;
                            while (act_acked < limit) {
                                const uint32_t q = act_acked;
                                if (!act_sends(q)) {
                                    if (!cb_pages_reservable_at_back(
                                            cb_act_tiles, (q - act_seq + 1) * act_block_tiles)) {
                                        return;
                                    }
                                    rx.ack(q);
                                }
                                act_acked = q + 1;
                            }
                        };
                        for (uint32_t kb = 0; kb < num_k_blocks; ++kb) {
                            const uint32_t r = act_seq;
                            if (act_sends(r)) {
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
                                    act_send(r, slot, 32);
#else
                                    act_send(r, slot, act_block_bytes);
#endif
                                }
                                cb_push_back(cb_act_tiles, act_block_tiles);
                                ++act_seq;
                                if (act_acked < act_seq) {
                                    act_acked = act_seq;  // (its own round needs no ack)
                                }
                                // The next rounds' acks BEFORE this injector starts its next turn (an ack gates that
                                // round's send; this core consumed round r - 1's flag before its own turn). One
                                // channel: round r + 1 only; per-injector channels: through r + channels - 1.
                                ack_ahead(act_seq + act_channels - (act_channels == 1 ? 0 : 1));
                                try_start_turn();
                            } else {
                                MaybeDeviceZoneScope("wr_a_recv1");
                                if (act_acked <= r) {
                                    cb_reserve_back(cb_act_tiles, act_block_tiles);
                                    rx.ack(r);
                                    act_acked = r + 1;
                                }
                                // Per-injector channels: rounds r + 1 .. r + channels - 1 (their channels' previous
                                // flags were consumed by now).
                                ack_ahead(r + act_channels);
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
                                if constexpr (a_segments::num > 1) {
                                    const a_segments::Pos at = a_segments::locate(a_tab, j * block_k_tiles);
                                    for (uint32_t r = 0; r < blk_rows; ++r) {
                                        a_segments::read_row(
                                            a_args,
                                            a_tab,
                                            a_page_bytes,
                                            a_tile_bytes,
                                            l1_slot + r * block_k_tiles * a_tile_bytes,
                                            row0 + blk_r0 + r,
                                            at,
                                            k_valid);
                                    }
                                } else {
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
#ifdef GM_SWX
                ++swx_seq;
                {
                    {
                        MaybeDeviceZoneScope("wr_swx_wait_partials");
                        cb_wait_front(swx_pcb, swx_blk_tiles);
                    }
                    if (swx_sends) {
                        {
                            MaybeDeviceZoneScope("wr_swx_wait_ready");
                            noc_semaphore_wait_min(
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(swx_ready), swx_nparts * swx_seq);
                        }
                        MaybeDeviceZoneScope("wr_swx_send");
                        const uint32_t src = get_read_ptr(swx_pcb);
                        const uint32_t dst = get_write_ptr(swx_cb);
                        for (uint32_t p = 0; p < swx_nparts; ++p) {
                            const uint32_t x = swx_part(p, 0), y = swx_part(p, 1), c_me = swx_part(p, 2),
                                           c_peer = swx_part(p, 3), n = swx_part(p, 4);
                            for (uint32_t r = swx_send_lo; r < swx_send_hi; ++r) {
                                noc_async_write(
                                    src + (r * swx_block_n + c_me) * swx_tile_bytes,
                                    get_noc_addr(
                                        x, y, dst + ((r - swx_send_lo) * swx_block_n + c_peer) * swx_tile_bytes),
                                    n * swx_tile_bytes);
                            }
                        }
                        noc_async_write_barrier();
                        for (uint32_t p = 0; p < swx_nparts; ++p) {
                            noc_semaphore_inc(
                                get_noc_addr(swx_part(p, 0), swx_part(p, 1), swx_data),
                                (swx_send_hi - swx_send_lo) * swx_part(p, 4));
                        }
                    }
                    if (swx_out_rows == 0) {
                        cb_pop_front(swx_pcb, swx_blk_tiles);  // one-sided up / idle core: compute runs no epilogue
                    }
                    if (swx_expect != 0) {
                        {
                            MaybeDeviceZoneScope("wr_swx_wait_data");
                            noc_semaphore_wait_min(
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(swx_data), swx_expect * swx_seq);
                        }
                        cb_push_back(swx_cb, swx_live_tiles);
                    }
                    // the core's output rows, one row of out_block_n tiles per compute push
                    for (uint32_t r = 0; r < swx_out_rows; ++r) {
                        {
                            MaybeDeviceZoneScope("wr_wait_out");
                            cb_wait_front(cb_output_tiles, out_block_n_tiles);
                        }
                        const uint32_t blk_row = swx_row0 + r;
                        if (blk_row < blk_rows) {
                            MaybeDeviceZoneScope("wr_write");
                            out_rows::write_row(
                                out_acc,
                                out_n_tiles,
                                o_tile_bytes,
                                get_read_ptr(cb_output_tiles),
                                row0 + blk_r0 + blk_row,
                                blk_col,
                                blk_cols,
                                [&](uint32_t) { return true; },
                                GM_OUT_STRIDE);
                            noc_async_writes_flushed();
                        }
                        cb_pop_front(cb_output_tiles, out_block_n_tiles);
                    }
                    continue;  // (the generic output loop below is the non-exchange path)
                }
#endif
                // tail_writes_both_nocs: the core's LAST block is split with the reader. Its output exists only once
                // the reader has pushed its final K-block, so the reader is free to serve it.
                // (TAIL_SPLIT_BLOCKS = 0, R1g: every block of the core is split.)
                const bool tail = tail_split::active && mb * nb_n + nbk >= tail_split::first_split_block(nb_m * nb_n);
#ifdef GM_CHUNK_FINISH
                // Chunked finish (Perf 1 round 1, kw::matmul_accumulate_chunked): compute pushes the block one output
                // column unit at a time (block_m tiles: column c of every block row), chunk by chunk (gm_ks::NSplit
                // widths). Drained in groups of <= GM_CHUNK_GROUP units of one chunk: one wait / tail post / flush per
                // group; a group may wrap the ring (a unit never does), so each unit's address is taken mod the ring.
                // The tail share splits every group by tile (tail_split::reader_owns_unit_tile).
                {
                    using NS = gm_ks::NSplit<out_block_n_tiles, GM_CHUNK_NSB, GM_CHUNK_SBW, GM_CHUNK_MIXED != 0>;
                    constexpr uint32_t unit_bytes = block_m_tiles * o_tile_bytes;
                    const uint32_t fifo_limit = get_local_cb_interface(cb_output_tiles).fifo_limit;
                    const uint32_t fifo_size = get_local_cb_interface(cb_output_tiles).fifo_size;
                    for (uint32_t n = 0; n < GM_CHUNK_NSB; ++n) {
                        const uint32_t w = NS::width(n);
                        for (uint32_t c0 = 0; c0 < w; c0 += GM_CHUNK_GROUP) {
                            const uint32_t g = w - c0 < GM_CHUNK_GROUP ? w - c0 : GM_CHUNK_GROUP;
                            {
                                MaybeDeviceZoneScope("wr_wait_out");
                                cb_wait_front(cb_output_tiles, g * block_m_tiles);
                            }
                            const uint32_t base = get_read_ptr(cb_output_tiles);
#if TAIL_SPLIT_MODE != 0
                            if (tail) {
                                ++tail_seq;
                                tail_split::post(tail_mbox, tail_post, base, tail_seq);
                            }
#endif
                            {
                                MaybeDeviceZoneScope("wr_write");
                                const uint32_t col0 = NS::offset(n) + c0;
                                const uint32_t units =
                                    col0 >= blk_cols ? 0 : (blk_cols - col0 < g ? blk_cols - col0 : g);
                                out_rows::write_group(
                                    out_acc,
                                    out_n_tiles,
                                    o_tile_bytes,
                                    base,
                                    units,
                                    unit_bytes,
                                    fifo_limit,
                                    fifo_size,
                                    row0 + blk_r0,
                                    blk_rows,
                                    blk_col + col0 * GM_OUT_STRIDE,
                                    GM_OUT_STRIDE,
                                    [&](uint32_t u, uint32_t r) {
                                        return !tail || !tail_split::reader_owns_unit_tile(
                                                            u * block_m_tiles + r,
                                                            g * block_m_tiles,
                                                            col0 + u,
                                                            blk_cols,
                                                            tail_pol);
                                    });
                                noc_async_writes_flushed();  // the units are free once the writes left L1
                            }
#if TAIL_SPLIT_MODE != 0
                            if (tail) {
                                MaybeDeviceZoneScope("wr_tail_wait_reader");
                                tail_split::wait_at_least(tail_done, tail_seq);  // the reader's share left L1
                            }
#endif
                            for (uint32_t c = 0; c < g; ++c) {
                                cb_pop_front(cb_output_tiles, block_m_tiles);
                            }
                        }
                    }
                }
                if constexpr (true) {
                    continue;  // (the row-group loop below is the non-chunked path)
                }
#endif
                for (uint32_t g = 0; g < num_row_groups; g += write_batch) {
                    {
                        MaybeDeviceZoneScope("wr_wait_out");
                        cb_wait_front(cb_output_tiles, batch_tiles);
                    }
#if TAIL_SPLIT_MODE != 0
                    if (tail) {
                        ++tail_seq;
                        tail_split::post(tail_mbox, tail_post, get_read_ptr(cb_output_tiles), tail_seq);
                    }
#endif
                    {
                        MaybeDeviceZoneScope("wr_write");
                        const uint32_t l1_base = get_read_ptr(cb_output_tiles);
                        for (uint32_t r = 0; r < batch_rows; ++r) {
                            const uint32_t blk_row = g * sb_h + r;
                            if (blk_row >= blk_rows) {
                                break;
                            }
                            out_rows::write_row(
                                out_acc,
                                out_n_tiles,
                                o_tile_bytes,
                                l1_base + r * out_block_n_tiles * o_tile_bytes,
                                row0 + blk_r0 + blk_row,
                                blk_col,
                                blk_cols,
                                [&](uint32_t n) { return !tail || !tail_split::reader_owns(n, blk_cols, tail_pol); },
                                GM_OUT_STRIDE);
                        }
                        noc_async_writes_flushed();  // slot is free once the writes left L1
                    }
#if TAIL_SPLIT_MODE != 0
                    if (tail) {
                        MaybeDeviceZoneScope("wr_tail_wait_reader");
                        tail_split::wait_at_least(tail_done, tail_seq);  // the reader's share left L1
                    }
#endif
                    cb_pop_front(cb_output_tiles, batch_tiles);
                }
            }
        }
    }
    MaybeDeviceZoneScope("wr_final_barrier");
    noc_async_write_barrier();
#ifdef GM_SWX
    noc_async_atomic_barrier();  // the READY / DATA increments left
#endif
}

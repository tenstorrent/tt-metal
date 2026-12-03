// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_dit_minimal_matmul_addcmul_fused reader (NCRISC / NoC0) — block operation `load_kblocks` (op_design.md, Block
// schedule).
//
// For every block of this core's region (m-block, n-block; n fastest) and every K delivery, reads
// A[block_m x kv] and B[kv x block_n] from interleaved DRAM / L1 through TensorAccessor, ONE barrier per delivery
// covering both operands, one reserve / push per operand. Only valid pages are read (rows < tensor_m, cols <
// tensor_n, K tiles < the delivery's width) but the NOMINAL page count is always pushed, so the CB rings stay closed
// and the compute kernel runs the nominal block shape (ragged K is excluded in compute by the inner-dim functor).
// Every leading dim of A is folded into its rows (tile row r of the folded A is page row r).
//
// Epilogue operands (op_design.md, block operations prefetch_epilogue_rows / stream_epilogue_rows):
//   - bias row (`cb_bias_row`) and broadcast gate row (`cb_gate_row`): block_n tiles of the one tile row, read ONCE per
//     block in the block's output column order, pushed right after the block's K-walk (so they never stall the K-block
//     prefetch; compute waits for them before the epilogue and pops them after). One N-block per core (nb_n == 1):
//     re-pushed without re-reading.
//   - residual (`cb_residual_tiles`) and full gate (`cb_gate_tiles`, lockstep): one tile row of block_n tiles per
//     push, in the block's output column order (out_rows::read_row: the writer's own slot -> column map), block_m rows
//     per block (nominal: rows / columns past the tensor are pushed unread; the writer discards their outputs). They
//     do not depend on the K-sum, so after each K delivery the reader issues up to PREFETCH_ROWS_PER_DELIVERY rows into
//     FREE slots only (non-blocking: a delivery never waits on residual space; trid GM_RES_TRID, retired at the next
//     delivery); the rest streams after the block's last delivery (blocking reserves). The prefetch schedule
//     (Refinement 4, host RESIDUAL_PREFETCH_FROM / RESIDUAL_PREFETCH_SPREAD -> GM_PREFETCH_FROM / GM_PREFETCH_SPREAD):
//     no row is issued before delivery GM_PREFETCH_FROM (clamped so the prefetchable rows still fit the walk), so the
//     residual stays off DRAM while the operand rings fill; SPREAD paces the rows evenly over the deliveries left.
//     While it waits for residual
//     space this reader serves any posted tail-write batch (tail_split.hpp), so the writer's wait on the reader's
//     share and the reader's wait on residual space can never close a cycle.
//
// Operand residency (R1 / R1a, one K-block): `weight_resident` -- the core's rows are split into M-blocks over its
// whole column range; B is read (or line-delivered) and pushed on the first M-block only and compute keeps it fronted
// across the rest, so only A streams. `act_resident` (the twin) -- the columns are split into N-blocks; each M-block's
// A is read / delivered and pushed on its first N-block only, so only B streams.
//
// Regime R1a `interleaved_2d_mcast` (`operand_mode` = 1): same region, CBs and walk, only the operand SOURCE changes.
// A K-block depends only on the core's row region, B only on its column region, so one injector per line reads it
// from DRAM and multicasts it into the line's cb_act_tiles / cb_weight_tiles (ttnn.Mcast + McastArgs, handshake =
// the receiver's CB slot is reserved). `a_sends` / `b_sends` (CT, per kernel group) mark this core as the A-line /
// B-line injector; every other core of the line receives. All cores of a line walk the same nominal block sequence
// (host passes the grid-uniform nb_m / nb_n), so their CB write pointers stay in lockstep and the multicast lands at
// the sender's own slot address. Per K-block every core delivers A, then B: no core can block in B(kb) before every
// core has passed A(kb), so the two channels cannot deadlock. The bias row stays a per-core read.
// R1a split lines (GM_R1A_SPLIT, line_stream.hpp): the A row line runs on the writer instead and this reader runs
// only the B column line, with rotating injectors staging their turns ahead.
//
// Regime R1b `interleaved_stream_mcast_a` (`operand_mode` = 2): a 1-D N split (every core owns all rows), so A is
// reuse-shared by every core. The writer RISC produces cb_act_tiles (one injector reads each A K-block and broadcasts
// it, gen_dit_minimal_matmul_addcmul_fused_writer.cpp); this reader streams only its own B column slice (+ the bias
// row).
//
// Regime R1e (R1's M-only split, GM_R1_B_MCAST): B is resident (one delivery per core); one injector per B group (a
// rectangle of the split) reads it -- with the walk's bias row in cb_weight_tiles' tail -- and multicasts both in one
// handshake-free delivery, the broadcast gate row after the bias row. Every core copies the rows L1 -> L1 into
// cb_bias_row / cb_gate_row.

// Per-stage device zones (PERMANENT -- free with the profiler off; never remove, extend instead).
// One zone per question, per K delivery (<= 5 executions per delivery; the 125-zone budget covers ~25 deliveries per
// core, beyond which later zones are dropped SILENTLY -- check the span before trusting a breakdown):
//   rd_reserve   cb_reserve_back on the operand slots   (back-pressure: compute not popping)
//   rd_issue     the NoC read issue loop (address gen + command-buffer writes; RISC-serial)
//   rd_barrier   noc_async_read_barrier                 (waiting on DRAM / NoC)
//   rd_mcast_a   R1a A-line delivery (injector: send incl. receivers' slot acks; receiver: wait for data)
//   rd_mcast_b   R1a B-line delivery
//   rd_b_issue / rd_b_round   R1e: the injector's B (+ row) read + multicast / a receiver's wait for it
//   rd_row       the bias / broadcast-gate row reads
//   rd_residual  the block's residual (+ full gate) rows streamed after its K-walk (OCCUPANCY: includes the waits
//                for residual space, i.e. for compute's epilogue, and any tail batches served meanwhile)
//   rd_tail_write  the reader's share of the last block's output writes on NoC0, per output batch
//                  (OCCUPANCY: includes the wait for the writer's post, i.e. for compute's epilogue)
// Head ramp (gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp): the R1 / R1a K loop walks the schedule's deliveries,
// so the per-K-block zones above run once per delivery. Tail write split (tail_split.hpp): after its K-walk this RISC
// writes TAIL_NC_PCT % of every output row of the core's last block on NoC0 (the writer keeps the rest on NoC1 and
// stays the output CB's only consumer).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/walk_delivery_exposure/op_copy/kernels/tail_split.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/walk_delivery_exposure/op_copy/kernels/out_rows.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/walk_delivery_exposure/op_copy/kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/walk_delivery_exposure/op_copy/kernels/line_stream.hpp"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/walk_delivery_exposure/op_copy/kernels/gen_dit_minimal_matmul_addcmul_fused_rx_split.hpp"
#include <type_traits>

// R1a injector stall-shadow (host R1A_INJECTOR_AHEAD): a line injector issues K-block kb+1's DRAM reads (own
// transaction id) before it multicasts kb, so its line's read and multicast overlap instead of alternating. Needs
// operand rings of GM_R1A_DEPTH >= 3 K-blocks (compute holds kb-1 while kb is sent and kb+1 lands). The helper walk
// only (no head ramp, no residency). 1 = read, barrier, send.
#ifndef GM_R1A_AHEAD
#define GM_R1A_AHEAD 1
#endif
// R1b bank-local B stream (host ACT_STREAM_BANK_LOCAL): a core's CB units (B columns) are GM_BANK_STRIDE B columns
// apart instead of adjacent -- with the stride equal to the number of DRAM banks every unit of a core lives in one bank
// (a column's bank is page % banks), and consecutive units are consecutive pages of that bank. GM_BANK_RUNS (host: B's
// aligned page == its tile, stride == banks): those units are one contiguous bank run, so each K row of the core's
// slice is ONE read. 0 = the adjacent-column mapping.
#ifndef GM_BANK_STRIDE
#define GM_BANK_STRIDE 0
#endif
#ifndef GM_BANK_RUNS
#define GM_BANK_RUNS 0
#endif
#ifndef GM_OUT_STRIDE
#define GM_OUT_STRIDE 1
#endif
// R1g B slab read (Refinement 4, host R1G_B_BANK_ORDER): the DRAM banks of B (interleaved, aligned page == tile, Nt a
// multiple of the banks), else 0. The resident slab (K x block_n, ~770 bfp4 tiles on Qwen3.8 out_proj) is one
// injector's walk-start critical path, and the per-tile accessor read is issue-bound (~35 cycles a tile: 20 us). With
// Nt % banks == 0 B column c lives in bank c % banks on every K row, one page further per row; so the slab is read
// one column stripe at a time: one stateful bank setup per stripe class, then address-increment reads.
#ifndef GM_B_BANK_ORDER
#define GM_B_BANK_ORDER 0
#endif
// R1g B bank stagger (Refinement 4, host R1G_READ_STAGGER; the B twin of GM_A_STAGGER): every column line's injector
// reads its slab at the walk start, all at once, K row by K row; with a per-core width that is a multiple of the DRAM
// banks (Nt too) every injector's row starts on the same bank. K row k of the slab goes out starting at column
// (k + col0 / block_n) % width, so the injectors -- and consecutive rows -- start on different banks.
#ifndef GM_B_STAGGER
#define GM_B_STAGGER 0
#endif
#ifndef GM_R1A_DEPTH
#define GM_R1A_DEPTH 2
#endif
// R1a split lines (host R1A_SPLIT_LINES; line_stream.hpp): the A row lines run on the writer RISC (it produces
// cb_act_tiles), this reader runs only the B column line, with rotating injectors (round r of a column is read +
// multicast by its core r % grid_m). 0 = both lines here, one fixed injector per line.
#ifndef GM_R1A_SPLIT
#define GM_R1A_SPLIT 0
#endif
// The line stream's staging buffer (one K-block of the operand; scratch CB owned by this RISC).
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

// R1 A in-flight cap (host R1_A_INFLIGHT_TILES): a plain R1 core's A reads retire every GM_A_INFLIGHT tiles
// (transaction-id ring of two chunks: chunk c goes out under trid GM_A_TRID0 + c % 2 once chunk c - 2 has landed), so
// at most 2 x GM_A_INFLIGHT A tiles of a core are on the NoC at once. A grid-wide burst of block-sized reads (every
// core issuing its whole K-block at once) collapses the NoC. 0 = no cap (one barrier per K-block).
#ifndef GM_A_INFLIGHT
#define GM_A_INFLIGHT 0
#endif
#define GM_A_TRID0 13
#ifndef GM_A_STAGGER
#define GM_A_STAGGER 0
#endif
// R1e B multicast (host R1_B_MCAST): see the header comment. 0 = every core reads its own B.
#ifndef GM_R1_B_MCAST
#define GM_R1_B_MCAST 0
#endif
// The residual / full-gate stream's NoC transaction id (1, 2: R1a prefetch / R1e / the line streams; 13, 14: the A
// in-flight cap).
#define GM_RES_TRID 11
// Refinement 1: materialize the broadcast gate row as replicated tiles (a float32 gate under fp32 DEST; host gate).
#ifndef GM_GATE_ROW_REPLICATE
#define GM_GATE_ROW_REPLICATE 0
#endif

// Valid extent of a block starting at `start` inside a region of `valid` tiles (0 when the block lies
// wholly in the padded tail of a ragged edge region: the grid-uniform R1a walk visits such blocks).
FORCE_INLINE uint32_t block_extent(uint32_t valid, uint32_t start, uint32_t nominal) {
    if (valid <= start) {
        return 0;
    }
    return (valid - start) < nominal ? (valid - start) : nominal;
}

// One line pipe per operand: the sender face on the injector, the receiver face elsewhere, nothing
// when the channel is absent or not a line channel (regime R1: every core reads for itself).
template <bool SENDS, bool LINE, typename Channel>
FORCE_INLINE auto make_line_pipe(const Channel& channel, const Noc& noc) {
    if constexpr (!LINE || !Channel::active) {
        return 0;
    } else if constexpr (SENDS) {
        return channel.sender(noc);
    } else {
        return channel.receiver(noc);
    }
}

// Deliver one K-block over the line: the injector multicasts its freshly read slot to the same
// address on every receiver; a receiver acks its reserved slot and waits for the data.
template <bool ACTIVE, bool SENDS, typename Pipe>
FORCE_INLINE void line_deliver(Pipe& pipe, uint32_t l1, uint32_t bytes) {
    if constexpr (ACTIVE) {
        if constexpr (SENDS) {
            pipe.send(l1, l1, bytes);
        } else {
            pipe.receive();
        }
    }
}

// Optional channel faces (std::nullopt where this core has no such role); 0 when the channel is off for this use, so
// a channel serving another regime never gets a second pipe constructed over it.
template <bool ON, bool SENDER, typename Channel>
FORCE_INLINE auto make_face(const Channel& channel, const Noc& noc) {
    if constexpr (!ON) {
        return 0;
    } else if constexpr (SENDER) {
        return channel.optional_sender(noc);
    } else {
        return channel.optional_receiver(noc);
    }
}

template <bool ON, typename Face>
FORCE_INLINE bool has_face(const Face& face) {
    if constexpr (ON) {
        return face.has_value();
    } else {
        return false;
    }
}

// One B delivery over the group: the injector multicasts its slot range to the same address on every receiver; a
// receiver waits for the data.
template <bool ON, typename Sender, typename Receiver>
FORCE_INLINE void group_deliver(bool injector, Sender& sender, Receiver& receiver, uint32_t l1, uint32_t bytes) {
    if constexpr (ON) {
        if (injector) {
            sender->send(l1, l1, bytes);
        } else {
            receiver->receive();
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_act_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_m_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t block_n_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t block_k_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(5);
    constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t b_tile_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t a_page_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t b_page_bytes = get_compile_time_arg_val(10);
    constexpr bool gate_full = get_compile_time_arg_val(11) != 0;  // the gate streams with the residual
    constexpr bool has_bias = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t cb_bias_row = get_compile_time_arg_val(13);
    constexpr uint32_t sb_h = get_compile_time_arg_val(14);
    constexpr uint32_t row_tile_bytes = get_compile_time_arg_val(15);  // the bias's
    constexpr uint32_t row_page_bytes = get_compile_time_arg_val(16);
    constexpr bool weight_resident = get_compile_time_arg_val(17) != 0;  // B read once per core (R1)
    constexpr bool act_resident = get_compile_time_arg_val(18) != 0;     // A read once per M-block (R1)
    constexpr uint32_t cb_gate_row = get_compile_time_arg_val(19);
    constexpr uint32_t cb_residual_tiles = get_compile_time_arg_val(20);
    constexpr uint32_t cb_gate_tiles = get_compile_time_arg_val(21);
    constexpr uint32_t r_tile_bytes = get_compile_time_arg_val(22);
    constexpr uint32_t r_page_bytes = get_compile_time_arg_val(23);
    constexpr uint32_t g_tile_bytes = get_compile_time_arg_val(24);
    constexpr uint32_t g_page_bytes = get_compile_time_arg_val(25);
    [[maybe_unused]] constexpr uint32_t residual_rows = get_compile_time_arg_val(26);  // cb_residual_tiles rows (S5)
    // Operand source mode: 0 = R1 (every core reads both operands), 1 = R1a (line injectors multicast
    // A and B), 2 = R1b (A K-blocks arrive on the WRITER's broadcast stream; this reader streams B only).
    constexpr uint32_t operand_mode = get_compile_time_arg_val(27);
    constexpr bool a_sends = get_compile_time_arg_val(28) != 0;  // A-line injector (R1a)
    constexpr bool b_sends = get_compile_time_arg_val(29) != 0;  // B-line injector (R1a)
    constexpr auto a_args = TensorAccessorArgs<30>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto row_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto out_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();

    constexpr bool operand_mcast = operand_mode == 1;               // regime R1a
    constexpr bool r1a_split = operand_mcast && GM_R1A_SPLIT != 0;  // R1a split lines (A on the writer)
    constexpr bool act_on_writer = operand_mode == 2;               // regime R1b
    // CB unit -> B column: unit u of a core's region is B column col0 + u * unit_stride.
    constexpr uint32_t unit_cols = 1;
    constexpr uint32_t unit_stride = GM_BANK_STRIDE != 0 ? GM_BANK_STRIDE : unit_cols;
    static_assert(GM_BANK_STRIDE == 0 || GM_BANK_STRIDE == GM_OUT_STRIDE, "B units and output columns share a stride");
    constexpr bool bank_runs = GM_BANK_RUNS != 0;
    static_assert(!bank_runs || GM_BANK_STRIDE != 0);
    static_assert(GM_BANK_STRIDE == 0 || (act_on_writer && !weight_resident && !act_resident));
    static_assert(GM_B_BANK_ORDER == 0 || (weight_resident && GM_BANK_STRIDE == 0));
    static_assert(GM_B_STAGGER == 0 || (weight_resident && GM_BANK_STRIDE == 0));
    // P2E1 bank-run permutation: the plain-column regimes only (no bank-local stride, stagger, slab).
    static_assert(
        !bank_perm::on ||
        (!bank_runs && GM_BANK_STRIDE == 0 && GM_B_STAGGER == 0 && GM_B_BANK_ORDER == 0 && GM_OUT_STRIDE == 1));
    // Row operand tiles per block (cb_bias_row / cb_gate_row pushes) and residual tiles per push: one N-block row.
    constexpr uint32_t bias_row_tiles = block_n_tiles;
    constexpr uint32_t row_tiles = block_n_tiles;
    [[maybe_unused]] constexpr uint32_t num_row_groups = block_m_tiles / sb_h;

    constexpr uint32_t act_block_tiles = block_m_tiles * block_k_tiles;
    constexpr uint32_t weight_block_tiles = block_k_tiles * block_n_tiles;
    // K-delivery schedule (head ramp, gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp; the identity without
    // GM_K_RAMP).
    using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
    static_assert(
        !gm_ks::ramp || (!act_on_writer && !weight_resident && !act_resident),
        "the head ramp runs on the R1 / R1a K-walk only");
    // R1: every core reads both operands. R1a: only the line injectors read from DRAM. R1b: B only (A is
    // produced into cb_act_tiles by the writer).
    constexpr bool reads_act = !act_on_writer && !r1a_split && (!operand_mcast || a_sends);
    constexpr bool reads_weight = !r1a_split && (!operand_mcast || b_sends);
    constexpr bool r1a_prefetch = GM_R1A_AHEAD > 1;
#ifdef GM_ABLATE_DM
    constexpr bool gm_ablate_dm = true;
#else
    constexpr bool gm_ablate_dm = false;
#endif
    constexpr uint32_t r1a_depth = GM_R1A_DEPTH;
    static_assert(
        !r1a_prefetch ||
            (GM_R1A_AHEAD == 2 && r1a_depth >= 3 && operand_mcast && !gm_ks::ramp && !weight_resident && !act_resident),
        "the R1a injector prefetch runs on the plain R1a helper walk only");

    // A rides the A-line channel, B the B-line channel (absent under R1).
    constexpr auto mc_act = dataflow_kernel_lib::
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    constexpr auto mc_weight = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("weight_ct_offset"),
        get_named_compile_time_arg_val("weight_rt_offset")>();
    constexpr bool r1_b_mcast = GM_R1_B_MCAST != 0;
    static_assert(!r1_b_mcast || (operand_mode == 0 && weight_resident));
    static_assert(mc_act.active == (operand_mcast && !r1a_split) && mc_weight.active == (operand_mcast || r1_b_mcast));
    static_assert(operand_mode <= 2);
    static_assert(!(weight_resident || act_resident) || (num_k_blocks == 1 && !(weight_resident && act_resident)));

    uint32_t arg = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t rows_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t col0 = get_arg_val<uint32_t>(arg++);
    const uint32_t cols_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_m = get_arg_val<uint32_t>(arg++);
    const uint32_t nb_n = get_arg_val<uint32_t>(arg++);
    [[maybe_unused]] const uint32_t tensor_m_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t tensor_k_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t tensor_n_tiles = get_arg_val<uint32_t>(arg++);
    [[maybe_unused]] const uint32_t row_addr = get_arg_val<uint32_t>(arg++);  // the bias
    const uint32_t r_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t g_addr = get_arg_val<uint32_t>(arg++);
#if TAIL_SPLIT_MODE != 0
    // tail_writes_both_nocs: the writer's output region (same RT layout as the writer's first 9 args).
    constexpr uint32_t t_out_block_n = TAIL_OUT_BLOCK_N;
    constexpr uint32_t t_write_batch = TAIL_WRITE_BATCH;
    constexpr uint32_t t_o_tile_bytes = TAIL_O_TILE_BYTES;
    constexpr uint32_t t_batch_rows = t_write_batch * sb_h;
    constexpr uint32_t t_groups_per_block = num_row_groups / t_write_batch;  // writer batches per block
    const uint32_t t_out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t_row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_rows_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_col0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_cols_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_m = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_n = get_arg_val<uint32_t>(arg++);
    [[maybe_unused]] const uint32_t t_tensor_m_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t t_out_n_tiles = get_arg_val<uint32_t>(arg++);
    // Tail policy (GM_TAIL_POLICY): this RISC's tiles of every tail row.
    const tail_split::Policy t_pol = tail_split::read_policy(arg);
    const auto t_out_acc = TensorAccessor(out_args, t_out_addr, TAIL_O_PAGE_BYTES);
    const uint32_t tail_mbox = get_semaphore(TAIL_SEM_MBOX);
    const uint32_t tail_post = get_semaphore(TAIL_SEM_POST);
    const uint32_t tail_done = get_semaphore(TAIL_SEM_DONE);
    // The split blocks (TAIL_SPLIT_BLOCKS: the last block, or every block of an R1g walk), writer order.
    const uint32_t t_blocks = t_nb_m * t_nb_n;
    const uint32_t t_first = tail_split::first_split_block(t_blocks);
    // The last block's output follows the reader's final K-block push, so serving it after the walk can never hold
    // the writer while this reader still has reads; an earlier split block is served one block behind (see
    // tail_split.hpp).
    uint32_t tail_served = 0;  // writer batches of the split blocks this reader has served
    // Serve the reader's share of split batch s (0-based, writer order: row-group batches of the split blocks), at
    // the block's coordinates exactly as the writer computes them.
    auto serve_one = [&]() {
        const uint32_t s = tail_served;
        const uint32_t blk = t_first + s / t_groups_per_block;
        const uint32_t g = (s % t_groups_per_block) * t_write_batch;
        const uint32_t t_blk_r0 = (blk / t_nb_n) * block_m_tiles;
        const uint32_t t_blk_rows = block_extent(t_rows_valid, t_blk_r0, block_m_tiles);
        const uint32_t t_blk_c0 = (blk % t_nb_n) * t_out_block_n;
        const uint32_t t_blk_cols = block_extent(t_cols_valid, t_blk_c0, t_out_block_n);
        const uint32_t t_blk_col = t_col0 + t_blk_c0 * GM_OUT_STRIDE;
        tail_split::wait_at_least(tail_post, s + 1);
        const uint32_t l1_base = tail_split::read(tail_mbox);
        for (uint32_t r = 0; r < t_batch_rows; ++r) {
            const uint32_t blk_row = g * sb_h + r;
            if (blk_row >= t_blk_rows) {
                break;
            }
            out_rows::write_row(
                t_out_acc,
                t_out_n_tiles,
                t_o_tile_bytes,
                l1_base + r * t_out_block_n * t_o_tile_bytes,
                t_row0 + t_blk_r0 + blk_row,
                t_blk_col,
                t_blk_cols,
                [&](uint32_t n) {
                    return tail_split::reader_owns(n, t_blk_cols, t_pol, t_blk_col + n * GM_OUT_STRIDE);
                },
                GM_OUT_STRIDE);
        }
        noc_async_writes_flushed();  // the reader's share left L1
        *tail_split::word(tail_done) = s + 1;
        ++tail_served;
    };
    // Serve every split batch of the blocks before `blocks` (writer order).
    auto serve_through = [&](uint32_t blocks) {
        if (blocks <= t_first) {
            return;
        }
        while (tail_served < (blocks - t_first) * t_groups_per_block) {
            serve_one();
        }
    };
    // Serve the next split batch if the writer has posted it (non-blocking; the residual stream's wait loop).
    const uint32_t t_total = (t_blocks - t_first) * t_groups_per_block;
    auto try_serve = [&]() {
        if (tail_served < t_total && tail_split::read(tail_post) >= tail_served + 1) {
            serve_one();
        }
    };
#else
    auto try_serve = [&]() {};
#endif

    const auto a_acc = TensorAccessor(a_args, a_addr, a_page_bytes);
    const auto b_acc = TensorAccessor(b_args, b_addr, b_page_bytes);
    [[maybe_unused]] const auto row_acc = TensorAccessor(row_args, row_addr, row_page_bytes);

    Noc noc;
    [[maybe_unused]] auto act_pipe = make_line_pipe < a_sends, operand_mcast && !r1a_split > (mc_act, noc);
    [[maybe_unused]] auto weight_pipe = make_line_pipe < b_sends, operand_mcast && !r1a_split > (mc_weight, noc);
    // R1e: the B group's injector (sender face) or a receiver of its one-shot multicast.
    [[maybe_unused]] auto b_sender = make_face<r1_b_mcast, true>(mc_weight, noc);
    [[maybe_unused]] auto b_receiver = make_face<r1_b_mcast, false>(mc_weight, noc);
    [[maybe_unused]] const bool b_injector = has_face<r1_b_mcast>(b_sender);
    [[maybe_unused]] constexpr uint32_t row_bytes = bias_row_tiles * row_tile_bytes;
    [[maybe_unused]] constexpr uint32_t gate_row_bytes = row_tiles * g_tile_bytes;
    // R1e: cb_weight_tiles' tail holds the bias row, then the broadcast gate row (raw bytes, never pushed).
    [[maybe_unused]] constexpr uint32_t tail_bias_bytes = has_bias ? row_bytes : 0;
    [[maybe_unused]] constexpr uint32_t tail_bytes = tail_bias_bytes + (gate_full ? 0 : gate_row_bytes);
    [[maybe_unused]] uint32_t row_tail_l1 = 0;  // R1e: the walk's rows in cb_weight_tiles' tail
    // Refinement 1 (GM_GATE_ROW_REPLICATE, a float32 broadcast gate under fp32 DEST): materialize each gate tile of the
    // row in cb_gate_row as row 0 replicated over all 32 rows, so compute copies it to DEST at fp32 (no srcB bcast).
    // Local L1 -> L1 NoC copies, once per block: rows double inside the top faces (0, 1; 4 rounds), then the top half
    // copies onto the bottom (faces 2, 3). Every copy of a round reads only rows earlier rounds completed.
    [[maybe_unused]] auto replicate_gate_rows = [&](uint32_t l1, uint32_t tiles) {
        constexpr uint32_t face_bytes = g_tile_bytes / 4;  // four 16 x 16 faces (float32 only: the host gates it)
        constexpr uint32_t face_row_bytes = face_bytes / 16;
        for (uint32_t rows = 1; rows < 16; rows *= 2) {
            for (uint32_t t = 0; t < tiles; ++t) {
                const uint32_t tile = l1 + t * g_tile_bytes;
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t face = tile + f * face_bytes;
                    noc_async_read(get_noc_addr(face), face + rows * face_row_bytes, rows * face_row_bytes);
                }
            }
            noc_async_read_barrier();
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t tile = l1 + t * g_tile_bytes;
            noc_async_read(get_noc_addr(tile), tile + 2 * face_bytes, 2 * face_bytes);
        }
        noc_async_read_barrier();
    };
    constexpr uint32_t act_block_bytes = act_block_tiles * a_tile_bytes;

    // ---- The epilogue rows: residual (+ full gate) tile rows, in the block's output column order ----
    const auto r_acc = TensorAccessor(r_args, r_addr, r_page_bytes);
    const auto g_acc = TensorAccessor(g_args, g_addr, g_page_bytes);
#ifndef GM_PREFETCH_ROWS
#define GM_PREFETCH_ROWS 1
#endif
#ifndef GM_PREFETCH_FROM
#define GM_PREFETCH_FROM 0
#endif
#ifndef GM_PREFETCH_SPREAD
#define GM_PREFETCH_SPREAD 0
#endif
    // Prefetch schedule: rows due by the end of K delivery kb (one block's deliveries, KS::n). FROM 0 / SPREAD 0 is
    // the plain one-row-per-delivery prefetch (due(kb) = kb + 1 never binds: one row issues per call at most).
    constexpr uint32_t pf_rows = residual_rows < block_m_tiles ? residual_rows : block_m_tiles;
    constexpr uint32_t pf_from_max = KS::n > pf_rows ? KS::n - pf_rows : 0;
    constexpr uint32_t pf_from = GM_PREFETCH_FROM < pf_from_max ? GM_PREFETCH_FROM : pf_from_max;
    constexpr uint32_t pf_span = KS::n - pf_from;
    auto epi_due = [&](uint32_t kb) -> uint32_t {
        if (kb < pf_from) {
            return 0;
        }
        if constexpr (GM_PREFETCH_SPREAD != 0) {
            return ((kb - pf_from + 1) * pf_rows + pf_span - 1) / pf_span;
        }
        return (kb - pf_from + 1) * GM_PREFETCH_ROWS;
    };
    // Refinement 5 (host RESIDUAL_STREAM_INFLIGHT -> GM_RES_INFLIGHT): the rows the stream keeps in flight. Each
    // pending row has its slots reserved (cumulative reserve), its reads under its own trid, and is retired (barrier +
    // push) oldest first. The trailing stream after the walk was one row (block_n tiles) per round trip: per-core
    // latency- bound, a y-gradient over the grid. 1: one row (the Phase 0 stream). Clamped to the CB's rows.
#ifndef GM_RES_EAGER_SERVE
#define GM_RES_EAGER_SERVE 0
#endif
#ifndef GM_RES_INFLIGHT
#define GM_RES_INFLIGHT 1
#endif
    constexpr uint32_t res_inflight =
        GM_RES_INFLIGHT < 1 ? 1 : (GM_RES_INFLIGHT < residual_rows ? GM_RES_INFLIGHT : residual_rows);
    static_assert(res_inflight <= 8, "trids GM_RES_TRID, 3 .. 9");
    auto res_trid = [](uint32_t p) -> uint32_t { return p == 0 ? GM_RES_TRID : 2 + p; };
    uint32_t epi_next = 0;  // rows of the current block pushed or in flight
    uint32_t epi_pend = 0;  // rows in flight: reserved and read (trids), not pushed yet
    uint32_t epi_head = 0;  // trid ring position of the oldest pending row
    // Room for the pending rows plus one more.
    auto epi_room = [&]() {
        const uint32_t pages = (epi_pend + 1) * row_tiles;
        return cb_pages_reservable_at_back(cb_residual_tiles, pages) &&
               (!gate_full || cb_pages_reservable_at_back(cb_gate_tiles, pages));
    };
    // The L1 address of pending row `p` of `cb` (the write pointer is on a row boundary: the CB holds whole rows).
    auto epi_slot = [&](uint32_t cb, uint32_t row_bytes_cb, uint32_t p) {
        uint32_t l1 = get_write_ptr(cb) + p * row_bytes_cb;
        if (l1 >= get_local_cb_interface(cb).fifo_limit) {
            l1 -= get_local_cb_interface(cb).fifo_size;
        }
        return l1;
    };
    // Reserve the next row's slots (the caller checked or waits for room) and issue its reads; a row past the
    // tensor (ragged edge block) is pushed unread.
    auto epi_issue = [&](uint32_t trow0, uint32_t blk_rows, uint32_t out_col, uint32_t blk_cols) {
        const uint32_t pages = (epi_pend + 1) * row_tiles;
        cb_reserve_back(cb_residual_tiles, pages);
        if constexpr (gate_full) {
            cb_reserve_back(cb_gate_tiles, pages);
        }
        if (epi_next < blk_rows) {
            uint32_t ring = epi_head + epi_pend;
            ring = ring < res_inflight ? ring : ring - res_inflight;
            dataflow_kernel_lib::set_read_trid(noc, res_trid(ring));
            out_rows::read_row(
                r_acc,
                tensor_n_tiles,
                r_tile_bytes,
                epi_slot(cb_residual_tiles, row_tiles * r_tile_bytes, epi_pend),
                trow0 + epi_next,
                out_col,
                blk_cols,
                GM_OUT_STRIDE);
            if constexpr (gate_full) {
                out_rows::read_row(
                    g_acc,
                    tensor_n_tiles,
                    g_tile_bytes,
                    epi_slot(cb_gate_tiles, row_tiles * g_tile_bytes, epi_pend),
                    trow0 + epi_next,
                    out_col,
                    blk_cols,
                    GM_OUT_STRIDE);
            }
            dataflow_kernel_lib::set_read_trid(noc, 0);
        }
        ++epi_next;
        ++epi_pend;
    };
    // Retire the oldest pending row: its reads landed, push it.
    auto epi_retire = [&]() {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, res_trid(epi_head));
        cb_push_back(cb_residual_tiles, row_tiles);
        if constexpr (gate_full) {
            cb_push_back(cb_gate_tiles, row_tiles);
        }
        epi_head = epi_head + 1 < res_inflight ? epi_head + 1 : 0;
        --epi_pend;
    };
    auto epi_flush = [&]() {
        while (epi_pend != 0) {
            epi_retire();
        }
    };
    // prefetch_epilogue_rows: after a K delivery, up to GM_PREFETCH_ROWS rows into FREE slots only (never blocks a
    // delivery). The row in flight is retired (pushed) at the next call, so its read overlaps the next delivery.
    auto epi_prefetch = [&](uint32_t kb, uint32_t trow0, uint32_t blk_rows, uint32_t out_col, uint32_t blk_cols) {
        for (uint32_t p = 0; p < GM_PREFETCH_ROWS; ++p) {
            epi_flush();
            if (epi_next >= block_m_tiles || epi_next >= epi_due(kb) || !epi_room()) {
                return;
            }
            epi_issue(trow0, blk_rows, out_col, blk_cols);
        }
    };
    // stream_epilogue_rows: the block's remaining rows, blocking on residual space -- serving any posted tail batch
    // while it waits (the writer may hold the output CB for this reader's share, and compute frees residual space only
    // as it packs output). Up to res_inflight rows in flight: issue into every free slot, then retire the oldest.
    auto epi_stream = [&](uint32_t trow0, uint32_t blk_rows, uint32_t out_col, uint32_t blk_cols) {
        while (epi_next < block_m_tiles || epi_pend != 0) {
            if constexpr (GM_RES_EAGER_SERVE != 0) {
                try_serve();  // a posted tail batch first: the writer (and so compute's output CB) waits on it
            }
            while (epi_next < block_m_tiles && epi_pend < res_inflight && epi_room()) {
                epi_issue(trow0, blk_rows, out_col, blk_cols);
            }
            if (epi_pend != 0) {
                epi_retire();
            } else {
                try_serve();  // no room and nothing in flight: compute frees residual space as it packs output
            }
        }
        epi_next = 0;  // the next block's rows
    };

    // A delivery: CB slot r * a_stride + k  <-  page (a_row_base + r) * Kt + k0 + k.
    // `a_stride`: the slot's A row stride in tiles (block_k; the delivery's K width under GM_COMPACT_A).
    auto read_act =
        [&](uint32_t act_l1, uint32_t a_row_base, uint32_t k0, uint32_t blk_rows, uint32_t k_valid, uint32_t a_stride) {
#ifdef GM_ABLATE_A_RD
            return;
#endif
            {
                for (uint32_t r = 0; r < blk_rows; ++r) {
                    uint32_t page = (a_row_base + r) * tensor_k_tiles + k0;
                    uint32_t l1 = act_l1 + r * a_stride * a_tile_bytes;
                    if constexpr (GM_A_INFLIGHT == 0 && GM_A_STAGGER == 0) {
                        // (the plain issue loop: every regime but the tall M-only split)
                        for (uint32_t k = 0; k < k_valid; ++k) {
                            noc_async_read(a_acc.get_noc_addr(page + k), l1, a_tile_bytes);
                            l1 += a_tile_bytes;
                        }
                    } else {
                        // GM_A_STAGGER: row r's K tiles go out starting at k = (row) % k_valid (wrapping), so rows --
                        // and the cores of an M split -- start on different DRAM banks, not all on K tile 0's.
                        const uint32_t k_rot = GM_A_STAGGER ? (a_row_base + r) % k_valid : 0;
                        for (uint32_t kk = 0; kk < k_valid; ++kk) {
                            const uint32_t k = (kk + k_rot) < k_valid ? kk + k_rot : kk + k_rot - k_valid;
                            if constexpr (GM_A_INFLIGHT != 0) {
                                // The in-flight cap: chunk boundaries retire the chunk two back (same trid).
                                const uint32_t t = r * k_valid + kk;
                                if (t % GM_A_INFLIGHT == 0) {
                                    const uint32_t c = t / GM_A_INFLIGHT;
                                    if (c >= 2) {
                                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, GM_A_TRID0 + c % 2);
                                    }
                                    dataflow_kernel_lib::set_read_trid(noc, GM_A_TRID0 + c % 2);
                                }
                            }
                            noc_async_read(a_acc.get_noc_addr(page + k), l1 + k * a_tile_bytes, a_tile_bytes);
                        }
                    }
                }
                if constexpr (GM_A_INFLIGHT != 0) {
                    dataflow_kernel_lib::set_read_trid(noc, 0);  // (the caller's K-block barrier retires the rest)
                }
            }
        };
    // B delivery: CB slot k * block_n + c  <-  page b_base + (k0 + k) * Nt + col(c).
    auto read_weight = [&](uint32_t weight_l1, uint32_t b_base, uint32_t k0, uint32_t k_valid, uint32_t blk_cols) {
#ifdef GM_ABLATE_B
        return;
#endif
        [[maybe_unused]] const uint32_t perm_salt = bank_perm::block_salt(b_base, blk_cols);
        for (uint32_t k = 0; k < k_valid; ++k) {
            uint32_t page = b_base + (k0 + k) * tensor_n_tiles;
            uint32_t l1 = weight_l1 + k * block_n_tiles * b_tile_bytes;
            if constexpr (bank_runs) {
                // Bank-local stream: the row's units are one run of consecutive pages of one bank.
                if (blk_cols != 0) {
                    noc_async_read(b_acc.get_noc_addr(page), l1, blk_cols * b_tile_bytes);
                }
            } else if constexpr (bank_perm::on) {
                // P2E1 (bank_perm.hpp): the K row's block columns land in bank-run order -- one read per run
                // (up to ceil(blk_cols / NB) consecutive in-bank pages) instead of one read per tile.
                // Bypasses no helper: the plain loop was raw noc_async_read too.
                bank_perm::read_row_runs(
                    b_acc,
                    (k0 + k) * tensor_n_tiles,
                    b_base,
                    blk_cols,
                    bank_perm::first_run(k0 + k, perm_salt),
                    l1,
                    b_tile_bytes);
            } else if constexpr (GM_B_STAGGER != 0) {
                const uint32_t rot = (k0 + k + b_base / block_n_tiles) % blk_cols;
                for (uint32_t i = 0; i < blk_cols; ++i) {
                    const uint32_t n = (i + rot) < blk_cols ? i + rot : i + rot - blk_cols;
                    noc_async_read(b_acc.get_noc_addr(page + unit_stride * n), l1 + n * b_tile_bytes, b_tile_bytes);
                }
            } else {
                for (uint32_t n = 0; n < blk_cols; ++n) {
                    noc_async_read(b_acc.get_noc_addr(page + unit_stride * n), l1, b_tile_bytes);
                    l1 += b_tile_bytes;
                }
            }
        }
    };

    // GM_B_BANK_ORDER: the slab read stripe by stripe (columns j, j + banks, ... of one bank, every K row), stateful.
    // Falls back to read_weight when a stripe's addresses would cross a 32-bit boundary (the stateful read writes
    // only the low address word).
    [[maybe_unused]] auto read_weight_slab =
        [&](uint32_t weight_l1, uint32_t b_base, uint32_t k0, uint32_t k_valid, uint32_t blk_cols) {
#ifdef GM_ABLATE_B
            return;
#endif
            constexpr uint32_t banks = GM_B_BANK_ORDER != 0 ? GM_B_BANK_ORDER : 1;
            const uint32_t row_step = (tensor_n_tiles / banks) * b_page_bytes;  // one K row down: same bank
            constexpr uint32_t row_l1 = block_n_tiles * b_tile_bytes;
            for (uint32_t j = 0; j < banks && j < blk_cols; ++j) {
                const uint64_t a0 = b_acc.get_noc_addr(b_base + k0 * tensor_n_tiles + j);
                const uint32_t lo = static_cast<uint32_t>(a0);
                const uint64_t span =
                    static_cast<uint64_t>(k_valid) * row_step + ((blk_cols - j) / banks + 1) * b_page_bytes;
                if (static_cast<uint64_t>(lo) + span > 0xFFFFFFFFull) {
                    read_weight(weight_l1, b_base, k0, k_valid, blk_cols);  // (re-reads earlier stripes: same bytes)
                    return;
                }
                noc_async_read_one_packet_set_state(a0, b_tile_bytes);
                for (uint32_t n = j; n < blk_cols; n += banks) {
                    uint32_t src = lo + ((n - j) / banks) * b_page_bytes;
                    uint32_t dst = weight_l1 + n * b_tile_bytes;
                    for (uint32_t k = 0; k < k_valid; ++k) {
                        noc_async_read_one_packet_with_state(src, dst);
                        src += row_step;
                        dst += row_l1;
                    }
                }
            }
        };

    constexpr uint32_t weight_block_bytes = weight_block_tiles * b_tile_bytes;
    // R1a prefetch: the operand rings' bases (the CBs are exactly r1a_depth K-blocks) and the K-blocks pushed so
    // far (every R1a K-block pushes both operands, so one sequence addresses both rings).
    [[maybe_unused]] const uint32_t weight_base = get_write_ptr(cb_weight_tiles);
    [[maybe_unused]] const uint32_t act_base = get_write_ptr(cb_act_tiles);
    [[maybe_unused]] uint32_t r1a_seq = 0;

    // R1a split lines: this core's B column line (rotating injectors). Round r = (block, K delivery) of the walk.
    static_assert(!r1a_split || (!weight_resident && !act_resident && !r1a_prefetch && GM_BANK_STRIDE == 0));
    [[maybe_unused]] auto b_line_sender = make_face<r1a_split, true>(mc_weight, noc);
#if GM_LINE_POLL_BACKOFF || GM_LINE_DEFER_START
    using BLazy = std::conditional_t<
        r1a_split,
        gm_line::LazyRx<gm_rx::SplitReceiver<
            std::remove_cv_t<decltype(mc_weight)>,
            get_named_compile_time_arg_val("weight_rt_offset")>>,
        gm_line::NoLazyRx>;
    [[maybe_unused]] BLazy b_line_receiver(noc);
#else
    [[maybe_unused]] auto b_line_receiver = make_face<r1a_split, false>(mc_weight, noc);
#endif
    constexpr uint32_t b_line_span = r1a_split ? mc_weight.num_senders : 1;
    // Round r = delivery r % KS::n of block r / KS::n (the head ramp's deliveries under GM_K_RAMP).
    [[maybe_unused]] auto b_line_read = [&](uint32_t r, uint32_t l1, uint32_t k_lo, uint32_t k_hi) {
        const uint32_t d = r % KS::n;
        const uint32_t kv = KS::kv(d);
        const uint32_t c0 = ((r / KS::n) % nb_n) * block_n_tiles;
        if (k_lo < kv) {
            read_weight(
                l1 + k_lo * block_n_tiles * b_tile_bytes,
                col0 + (c0 / unit_cols) * unit_stride,
                KS::k0(d) + k_lo,
                (k_hi < kv ? k_hi : kv) - k_lo,
                block_extent(cols_valid, c0, block_n_tiles));
        }
    };
    using BLine = gm_line::Stream<
        cb_weight_tiles,
        weight_block_tiles,
        weight_block_bytes,
        GM_R1A_DEPTH,
        b_line_span,
        1,
        block_k_tiles,
        GM_LINE_WINDOW,
        GM_LINE_STARTUP>;
    // Injector stagger (GM_LINE_STAGGER = the core's column-region width in tiles, 0 = off): a B column line's
    // virtual round offset is its column-region index (every core of the line shares col0).
#ifndef GM_LINE_STAGGER
#define GM_LINE_STAGGER 0
#endif
    const uint32_t b_line_off = GM_LINE_STAGGER != 0 ? col0 / (GM_LINE_STAGGER != 0 ? GM_LINE_STAGGER : 1) : 0;
    [[maybe_unused]] BLine b_line(
        r1a_split ? nb_m * nb_n * KS::n : 0,
        r1a_split ? gm_line::first_turn<b_line_span>(mc_weight, b_line_off) : b_line_span,
        r1a_split ? get_write_ptr(GM_LINE_STAGE_CB) : 0,
        b_line_off);

    for (uint32_t mb = 0; mb < nb_m; ++mb) {
        const uint32_t blk_r0 = mb * block_m_tiles;
        const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
        const uint32_t a_row_base = row0 + blk_r0;
        for (uint32_t nbk = 0; nbk < nb_n; ++nbk) {
            const uint32_t blk_c0 = nbk * block_n_tiles;
            const uint32_t blk_cols = block_extent(cols_valid, blk_c0, block_n_tiles);
            const uint32_t b_base = col0 + (blk_c0 / unit_cols) * unit_stride;
            // The block's first output column (the residual / gate / output column map: GM_OUT_STRIDE apart).
            const uint32_t out_col = col0 + blk_c0 * GM_OUT_STRIDE;
            // The block's bias row, in exactly B's column order (read_weight): bias page n = B column n.
            // The broadcast gate row: the same columns, through the output's column map (out_rows::read_row).
            [[maybe_unused]] auto read_gate_row = [&](uint32_t l1) {
#ifdef GM_ABLATE_ROW
                return;
#endif
                out_rows::read_row(g_acc, tensor_n_tiles, g_tile_bytes, l1, 0, out_col, blk_cols, GM_OUT_STRIDE);
            };
            auto read_row = [&](uint32_t l1) {
#ifdef GM_ABLATE_ROW
                return;
#endif
                if constexpr (bank_perm::on) {
                    // P2E1: the bias row in the block's bank-run slot order (bias page = column).
                    bank_perm::read_row_runs(row_acc, 0, b_base, blk_cols, 0, l1, row_tile_bytes);
                } else {
                    for (uint32_t n = 0; n < blk_cols; ++n) {
                        noc_async_read(row_acc.get_noc_addr(b_base + n * unit_stride), l1, row_tile_bytes);
                        l1 += row_tile_bytes;
                    }
                }
            };
            for (uint32_t kb = 0; kb < KS::n; ++kb) {
                const uint32_t k_valid = KS::kv(kb);
                const uint32_t k0 = KS::k0(kb);

                if constexpr (r1a_split) {
                    // R1a split lines: B round of this delivery (A arrives on the writer's row line).
                    // B's valid rows of a short (head ramp) delivery are a prefix of its slot.
                    gm_line::round_if<r1a_split>(
                        b_line,
                        noc,
                        b_line_sender,
                        b_line_receiver,
                        b_line_read,
                        (gm_ks::ramp ? k_valid * block_n_tiles : weight_block_tiles) * b_tile_bytes);
                    epi_prefetch(kb, a_row_base, blk_rows, out_col, blk_cols);
                } else {
                    // B residency: the core's one B block (one K-block, its whole column range)
                    // is read on the first M-block only; compute keeps it fronted for the rest.
                    const bool load_weight = !weight_resident || mb == 0;
                    // A residency (the twin): the M-block's A is read on its first N-block only.
                    // R1b: cb_act_tiles has its own producer (the writer's A stream).
                    const bool load_act = !act_on_writer && (!act_resident || nbk == 0);
                    if constexpr (r1a_prefetch) {
                        // Injector stall-shadow: K-block j of this walk lands in ring slot r1a_seq + j - kb;
                        // its reads carry trid (seq % 2) + 1. kb's reads were issued one K-block ago (at
                        // kb = 0: now), kb+1's go out now, before kb is retired and multicast.
                        auto issue = [&](uint32_t j) {
                            const uint32_t seq = r1a_seq + j - kb;
                            dataflow_kernel_lib::set_read_trid(noc, seq % 2 + 1);
                            if (a_sends) {
                                read_act(
                                    act_base + (seq % r1a_depth) * act_block_bytes,
                                    a_row_base,
                                    KS::k0(j),
                                    blk_rows,
                                    KS::kv(j),
                                    block_k_tiles);
                            }
                            if (b_sends) {
                                read_weight(
                                    weight_base + (seq % r1a_depth) * weight_block_bytes,
                                    b_base,
                                    KS::k0(j),
                                    KS::kv(j),
                                    blk_cols);
                            }
                            dataflow_kernel_lib::set_read_trid(noc, 0);
                        };
                        const bool ahead = kb + 1 < KS::n;
                        MaybeDeviceZoneScope("rd_reserve");
                        cb_reserve_back(cb_act_tiles, (a_sends && ahead ? 2 : 1) * act_block_tiles);
                        cb_reserve_back(cb_weight_tiles, (b_sends && ahead ? 2 : 1) * weight_block_tiles);
                        if constexpr (a_sends || b_sends) {
                            if (kb == 0) {
                                issue(0);
                            }
                            if (ahead) {
                                issue(kb + 1);
                            }
                        }
                    } else {
                        MaybeDeviceZoneScope("rd_reserve");
                        if (load_act) {
                            cb_reserve_back(cb_act_tiles, act_block_tiles);
                        }
                        if (load_weight) {
                            cb_reserve_back(cb_weight_tiles, weight_block_tiles);
                        }
                    }
                    const uint32_t act_l1 = get_write_ptr(cb_act_tiles);
                    const uint32_t weight_l1 = get_write_ptr(cb_weight_tiles);
                    if constexpr (r1a_prefetch) {
                        if constexpr (a_sends || b_sends) {
                            MaybeDeviceZoneScope("rd_barrier");
                            dataflow_kernel_lib::async_read_barrier_with_trid(noc, r1a_seq % 2 + 1);
                        }
                    }
#ifndef GM_ABLATE_DM
                    else if constexpr (reads_act || reads_weight) {
                        if constexpr (r1_b_mcast) {
                            // R1e: the group's injector reads B (+ the walk's bias row in the tail) first, under its
                            // own trid, then the one-shot delivery -- before its own A, so the group's compute waits
                            // on one B read, not on the injector's A block too.
                            if (load_weight && b_injector) {
                                MaybeDeviceZoneScope("rd_b_issue");
                                dataflow_kernel_lib::set_read_trid(noc, 1);
                                read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                                if constexpr (has_bias) {
                                    read_row(weight_l1 + weight_block_bytes);
                                }
                                if constexpr (!gate_full) {
                                    read_gate_row(weight_l1 + weight_block_bytes + tail_bias_bytes);
                                }
                                dataflow_kernel_lib::set_read_trid(noc, 0);
                                dataflow_kernel_lib::async_read_barrier_with_trid(noc, 1);
                                group_deliver<r1_b_mcast>(
                                    true, b_sender, b_receiver, weight_l1, weight_block_bytes + tail_bytes);
                            }
                            if (load_weight) {
                                row_tail_l1 = weight_l1 + weight_block_bytes;
                            }
                        }
                        {
                            MaybeDeviceZoneScope("rd_issue");
                            if (reads_act && load_act) {
                                read_act(
                                    act_l1,
                                    a_row_base,
                                    k0,
                                    blk_rows,
                                    k_valid,
                                    gm_ks::compact_a ? k_valid : block_k_tiles);
                            }
                            if (reads_weight && load_weight && !r1_b_mcast) {
                                if constexpr (GM_B_BANK_ORDER != 0) {
                                    read_weight_slab(weight_l1, b_base, k0, k_valid, blk_cols);  // R1g's slab
                                } else {
                                    read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                                }
                            }
                        }
                        {
                            MaybeDeviceZoneScope("rd_barrier");
                            noc_async_read_barrier();  // one barrier per K-block, both operands
                        }
                        if constexpr (r1_b_mcast) {
                            if (load_weight && !b_injector) {
                                MaybeDeviceZoneScope("rd_b_round");
                                // the group's B (+ row) landed in the slot
                                group_deliver<r1_b_mcast>(false, b_sender, b_receiver, weight_l1, 0);
                            }
                        }
                    }
#endif
                    // R1a: A over its line, then B over its line (fixed order on every core).
                    // GM_ABLATE_DM (perf tooling): the operand reads and line deliveries are stubbed
                    // (reserve / push only), so the walk times compute + the output stream alone.
                    if constexpr (operand_mcast && !gm_ablate_dm) {
                        if (load_act) {
                            MaybeDeviceZoneScope("rd_mcast_a");
                            // Head ramp: only the delivery's valid tiles go on the wire (A compact
                            // under GM_COMPACT_A; B's valid rows are always a prefix of its slot).
                            line_deliver<operand_mcast, a_sends>(
                                act_pipe,
                                act_l1,
                                (gm_ks::compact_a ? block_m_tiles * k_valid : act_block_tiles) * a_tile_bytes);
                        }
                        if (load_weight) {
                            MaybeDeviceZoneScope("rd_mcast_b");
                            line_deliver<operand_mcast, b_sends>(
                                weight_pipe,
                                weight_l1,
                                (gm_ks::ramp ? k_valid * block_n_tiles : weight_block_tiles) * b_tile_bytes);
                        }
                    }
                    if (load_act) {
                        cb_push_back(cb_act_tiles, act_block_tiles);
                    }
                    if (load_weight) {
                        cb_push_back(cb_weight_tiles, weight_block_tiles);
                    }
                    ++r1a_seq;
                    epi_prefetch(kb, a_row_base, blk_rows, out_col, blk_cols);
                }
            }

            if constexpr (has_bias) {
                // Bias row of this N-block: once per block, after its K-walk. A core whose column range is one
                // N-block (nb_n == 1) needs the same row for every block, and cb_bias_row holds exactly one row, so
                // after the first block the slot it re-reserves still holds it (compute only reads it): no re-read.
                const bool row_kept = nb_n == 1 && mb != 0;
                if (row_kept) {
                    cb_reserve_back(cb_bias_row, bias_row_tiles);
                    cb_push_back(cb_bias_row, bias_row_tiles);
                } else if (r1_b_mcast) {
                    // R1e: the row rode in B's delivery (cb_weight_tiles' tail): copy it L1 -> L1.
                    MaybeDeviceZoneScope("rd_row");
                    cb_reserve_back(cb_bias_row, bias_row_tiles);
                    noc_async_read(get_noc_addr(row_tail_l1), get_write_ptr(cb_bias_row), row_bytes);
                    noc_async_read_barrier();
                    cb_push_back(cb_bias_row, bias_row_tiles);
                } else {
                    MaybeDeviceZoneScope("rd_row");
                    cb_reserve_back(cb_bias_row, bias_row_tiles);
                    read_row(get_write_ptr(cb_bias_row));
                    noc_async_read_barrier();
                    cb_push_back(cb_bias_row, bias_row_tiles);
                }
            }
            if constexpr (!gate_full) {
                // The broadcast gate row of this N-block: as the bias row (same timing, same keep rule).
                const bool row_kept = nb_n == 1 && mb != 0;
                if (row_kept) {
                    cb_reserve_back(cb_gate_row, row_tiles);
                    cb_push_back(cb_gate_row, row_tiles);
                } else if (r1_b_mcast) {
                    // R1e: the row rode in B's delivery after the bias row: copy it L1 -> L1.
                    MaybeDeviceZoneScope("rd_row");
                    cb_reserve_back(cb_gate_row, row_tiles);
                    noc_async_read(
                        get_noc_addr(row_tail_l1 + tail_bias_bytes), get_write_ptr(cb_gate_row), gate_row_bytes);
                    noc_async_read_barrier();
                    if constexpr (GM_GATE_ROW_REPLICATE) {
                        replicate_gate_rows(get_write_ptr(cb_gate_row), blk_cols);
                    }
                    cb_push_back(cb_gate_row, row_tiles);
                } else {
                    MaybeDeviceZoneScope("rd_row");
                    cb_reserve_back(cb_gate_row, row_tiles);
                    read_gate_row(get_write_ptr(cb_gate_row));
                    noc_async_read_barrier();
                    if constexpr (GM_GATE_ROW_REPLICATE) {
                        replicate_gate_rows(get_write_ptr(cb_gate_row), blk_cols);
                    }
                    cb_push_back(cb_gate_row, row_tiles);
                }
            }
            {
                // The block's residual (+ full gate) rows not prefetched during its K-walk.
                MaybeDeviceZoneScope("rd_residual");
                epi_stream(a_row_base, blk_rows, out_col, blk_cols);
            }
#if TAIL_SPLIT_MODE != 0
            if constexpr (tail_split::split_blocks != 1) {
                // R1g: block (mb, nbk)'s operands are pushed; serve the previous block's share of the output.
                MaybeDeviceZoneScope("rd_split_write");
                serve_through(mb * nb_n + nbk);
            }
#endif
        }
    }
#if TAIL_SPLIT_MODE != 0
    {
        MaybeDeviceZoneScope("rd_tail_write");
        serve_through(t_blocks);  // the rest of the split blocks (the last block), every writer batch in order
        noc_async_write_barrier();
    }
#endif
}

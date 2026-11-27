// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_minimal_matmul_split reader (NCRISC / NoC0) — block operation `load_kblocks` (+ `load_bias_row`, and the
// reader's share of the last block's `store_block`), op_design.md Block schedule.
//
// For every block of this core's region (m-block, n-block; n fastest) and every K-block, reads A[block_m x block_k]
// and B[block_k x block_n] from interleaved DRAM / L1 through TensorAccessor, ONE barrier per K-block covering both
// operands, one reserve / push per operand. Only valid pages are read (rows < tensor_m, cols < tensor_n, K tiles <
// last_block_k on the last K-block) but the NOMINAL page count is always pushed, so the CB rings stay closed and the
// compute kernel runs the nominal block shape (ragged K is excluded in compute by the inner-dim functor).
//
// Epilogue operands:
//   - swiglu (pair units): within each N-block, CB column c <- B column n0 + (c < h ? 2c : 2(c - h) + 1),
//     h = block_n / 2, so all gate tiles of the block precede all up tiles (the compute epilogue strides over the
//     two halves). Under the partner exchange (GM_SWX) the host passes epilogue none (bias: epilogue bias): one-column
//     units.
//   - bias row (`cb_row`): block_n tiles of tile row 0 of the (..., 1, N) bias in B's own CB column map (the swiglu
//     gate / up permutation, the bank stride), read ONCE per block, pushed right
//     after the block's K-walk (so it never stalls the K-block prefetch; compute waits for it before the epilogue
//     and pops it after the block).
//
// Operand residency (one K-block walks): `weight_resident` -- the core's rows are split into M-blocks over its whole
// column range; B is read (or line-delivered) and pushed on the first M-block only and compute keeps it fronted
// across the rest, so only A streams. `act_resident` (the twin) -- the columns are split into N-blocks; each
// M-block's A is read / delivered and pushed on its first N-block only, so only B streams.
//
// Regime R1a `interleaved_2d_mcast` (`operand_mode` = 1): same region, CBs and walk, only the operand SOURCE
// changes. A K-block depends only on the core's row region, B only on its column region, so one injector per line
// reads it from DRAM and multicasts it into the line's cb_act_tiles / cb_weight_tiles (ttnn.Mcast + McastArgs,
// handshake = the receiver's CB slot is reserved). `a_sends` / `b_sends` (CT, per kernel group) mark this core as the
// A-line / B-line injector. All cores of a line walk the same nominal block sequence, so their CB write pointers stay
// in lockstep and the multicast lands at the sender's own slot address. Per K-block every core delivers A, then B:
// no core can block in B(kb) before every core has passed A(kb), so the two channels cannot deadlock.
// R1a split lines (GM_R1A_SPLIT, line_stream.hpp): the A row line runs on the writer instead and this reader runs only
// the B column line, with rotating injectors staging their turns ahead.
//
// Regime R1b `interleaved_stream_mcast_a` (`operand_mode` = 2): a 1-D N split (every core owns all rows), so A is
// reuse-shared by every core. The writer RISC produces cb_act_tiles (one injector reads each A K-block and broadcasts
// it); this reader streams only its own B column slice (+ the bias row), never waiting on the A handshake. The bank
// placement (GM_BANK_STRIDE / GM_BANK_RUNS) reads each K row of the core's bank-strided units as ONE contiguous run.
//
// Regime R1e (GM_R1_B_MCAST): an M-only split with B resident -- one injector per multicast rectangle reads B (and
// the bias row into cb_weight_tiles' tail) once and multicasts it handshake-free.

// Per-stage device zones (PERMANENT -- free with the profiler off; never remove, extend instead).
// One zone per question, per K-block (<= 5 executions per K-block; the 125-zone budget covers ~25 K-blocks per core,
// beyond which later zones are dropped SILENTLY -- check the span before trusting a breakdown):
//   rd_reserve   cb_reserve_back on the operand slots   (back-pressure: compute not popping)
//   rd_issue     the NoC read issue loop (address gen + command-buffer writes; RISC-serial)
//   rd_barrier   noc_async_read_barrier                 (waiting on DRAM / NoC)
//   rd_mcast_a   R1a A-line delivery (injector: send incl. receivers' slot acks; receiver: wait for data)
//   rd_mcast_b   R1a B-line delivery
//   rd_row       bias row read
//   rd_b_issue / rd_b_round   R1e: the injector's B (+ row) read / a receiver's wait for the delivery
//   rd_tail_write  the reader's share of the last block's output writes on NoC0, per output batch
//                  (OCCUPANCY: includes the wait for the writer's post, i.e. for compute's epilogue)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/drain_noc_balance/kernels/tail_split.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/drain_noc_balance/kernels/out_chunks.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/drain_noc_balance/kernels/g1_minimal_matmul_split_kschedule.hpp"
#include "ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/drain_noc_balance/kernels/line_stream.hpp"

// R1a injector stall-shadow (host R1A_INJECTOR_AHEAD): a line injector issues K-block kb+1's DRAM reads (own
// transaction id) before it multicasts kb, so its line's read and multicast overlap instead of alternating. Needs
// operand rings of GM_R1A_DEPTH >= 3 K-blocks. The helper walk only (no head ramp, no residency). 1 = read, barrier,
// send.
#ifndef GM_R1A_AHEAD
#define GM_R1A_AHEAD 1
#endif
// R1b bank-local B stream (host ACT_STREAM_BANK_LOCAL): a core's CB units (B columns; swiglu pair units: (gate, up)
// column pairs) are GM_BANK_STRIDE B columns apart instead of adjacent -- with the stride equal to the number of DRAM
// banks every unit of a core lives in one bank, and consecutive units are consecutive pages of that bank.
// GM_BANK_RUNS: those units are one contiguous bank run, so each K row of the core's slice is ONE read (two under
// pair-unit swiglu: the gate run and the up run, landing in the CB's gate / up halves). 0 = adjacent columns.
#ifndef GM_BANK_STRIDE
#define GM_BANK_STRIDE 0
#endif
#ifndef GM_BANK_RUNS
#define GM_BANK_RUNS 0
#endif
#ifndef GM_OUT_STRIDE
#define GM_OUT_STRIDE 1
#endif
// R1b B stream ahead (host ACT_STREAM_B_AHEAD, Refinement 4, master.md trid_double_issue): K-blocks of B bank-run
// reads a core keeps in flight. K-block j's reads go out under trid (j % GM_B_AHEAD) + 1 into ring slot j % GM_B_DEPTH
// (cb_weight_tiles is exactly GM_B_DEPTH K-blocks); retiring K-block kb leaves kb + 1 .. kb + GM_B_AHEAD - 1 on the
// wire, so a core's B stream never drains to zero at a K-block boundary. 1 = read, barrier, push (one K-block).
#ifndef GM_B_AHEAD
#define GM_B_AHEAD 1
#endif
#ifndef GM_B_DEPTH
#define GM_B_DEPTH 1
#endif
#ifndef GM_R1A_DEPTH
#define GM_R1A_DEPTH 2
#endif
// R1a split lines (host R1A_SPLIT_LINES; line_stream.hpp): the A row lines run on the writer RISC, this reader runs
// only the B column line, with rotating injectors. 0 = both lines here, one fixed injector per line.
#ifndef GM_R1A_SPLIT
#define GM_R1A_SPLIT 0
#endif
// The line stream's staging buffer (one K-block of the operand; scratch CB owned by this RISC).
#ifndef GM_LINE_STAGE_CB
#define GM_LINE_STAGE_CB 0
#endif
// ... and the rounds ahead over which an injector spreads its turn's reads (host R1A_LINE_WINDOW).
// Single source: the host knobs R1A_LINE_WINDOW / R1A_LINE_STARTUP_SHARE, passed to every reader and writer (the
// stream is instantiated, inactive, on every regime).
#if !defined(GM_LINE_WINDOW) || !defined(GM_LINE_STARTUP)
#error "GM_LINE_WINDOW / GM_LINE_STARTUP must come from the host (R1A_LINE_WINDOW / R1A_LINE_STARTUP_SHARE)"
#endif

namespace {

// R1 A in-flight cap (host R1_A_INFLIGHT_TILES): a plain R1 core's A reads retire every GM_A_INFLIGHT tiles
// (transaction-id ring of two chunks: chunk c goes out under trid GM_A_TRID0 + c % 2 once chunk c - 2 has landed), so
// at most 2 x GM_A_INFLIGHT A tiles of a core are on the NoC at once (a grid-wide burst of block-sized reads collapses
// the NoC on tall M-only splits). 0 = no cap (one barrier per K-block).
#ifndef GM_A_INFLIGHT
#define GM_A_INFLIGHT 0
#endif
#define GM_A_TRID0 13
#ifndef GM_A_STAGGER
#define GM_A_STAGGER 0
#endif
// R1e B multicast (host R1_B_MCAST): on a plain R1 walk whose B is resident (read once, on the first M-block), one
// injector per B group (a rectangle of the split's cores) reads B -- and the walk's bias row into cb_weight_tiles'
// tail, past B -- from DRAM once and multicasts both in ONE handshake-free delivery (the walk's only B delivery lands
// in fresh slots). Every core copies the row L1 -> L1 into cb_row. 0 = every core reads its own B.
#ifndef GM_R1_B_MCAST
#define GM_R1_B_MCAST 0
#endif

// Valid extent of a block starting at `start` inside a region of `valid` tiles (0 when the block lies wholly in the
// padded tail of a ragged edge region: the grid-uniform R1a / R1b walk visits such blocks).
FORCE_INLINE uint32_t block_extent(uint32_t valid, uint32_t start, uint32_t nominal) {
    if (valid <= start) {
        return 0;
    }
    return (valid - start) < nominal ? (valid - start) : nominal;
}

// One line pipe per operand: the sender face on the injector, the receiver face elsewhere, nothing when the channel
// is absent or not a line channel (regime R1: every core reads for itself).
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

// Deliver one K-block over the line: the injector multicasts its freshly read slot to the same address on every
// receiver; a receiver acks its reserved slot and waits for the data.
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

// Optional channel faces (std::nullopt where this core has no such role); 0 when the channel is off, so a channel
// serving another role (R1a's B line) never gets a second pipe constructed over it.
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
FORCE_INLINE void b_deliver(bool injector, Sender& sender, Receiver& receiver, uint32_t l1, uint32_t bytes) {
    if constexpr (ON) {
        if (injector) {
            sender->send(l1, l1, bytes);
        } else {
            receiver->receive();
        }
    }
}

// R1e B multicast, distributed (GM_R1_B_MCAST == 2; parked knob, host R1_B_DISTRIBUTED): up to GM_R1_B_SLICES cores of
// the B group are rotating senders of a handshake-free Counter channel. Sender s reads B's K rows [s * per,
// (s + 1) * per) (the last slice also carries the bias row tail, contiguous past B) and multicasts them at the same
// offset into every group core's slot, in slice order, while the slices' DRAM reads overlap. Returns the number of
// slices (= the deliveries every core counts).
#ifndef GM_R1_B_SLICES
#define GM_R1_B_SLICES 4
#endif
template <bool ON, typename Channel, typename Sender, typename Receiver, typename ReadRows>
FORCE_INLINE uint32_t r1_b_slice_send(
    const Channel& mc,
    Sender& sender,
    Receiver& receiver,
    const Noc& noc,
    uint32_t l1,
    uint32_t k_rows,
    uint32_t b_row_bytes,
    uint32_t tail_bytes,
    ReadRows read_rows) {
    if constexpr (ON) {
        constexpr uint32_t g = Channel::num_senders < GM_R1_B_SLICES ? Channel::num_senders : GM_R1_B_SLICES;
        const uint32_t per = (k_rows + g - 1) / g;
        const uint32_t slices = (k_rows + per - 1) / per;
        uint32_t me = Channel::num_senders;
        for (uint32_t s = 0; s < Channel::num_senders; ++s) {
            if (mc.should_send(s)) {
                me = s;
                break;
            }
        }
        if (me < slices) {
            const uint32_t r0 = me * per;
            const uint32_t nr = (k_rows - r0) < per ? (k_rows - r0) : per;
            const bool last = me + 1 == slices;
            dataflow_kernel_lib::set_read_trid(noc, 1);
            read_rows(r0, nr, last);
            dataflow_kernel_lib::set_read_trid(noc, 0);
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, 1);
            if (me > 0) {
                receiver->receive(me - 1);  // in slice order: slice me - 1 has landed (count >= me)
            }
            sender->send(l1 + r0 * b_row_bytes, l1 + r0 * b_row_bytes, nr * b_row_bytes + (last ? tail_bytes : 0));
        }
        return slices;
    } else {
        return 0;
    }
}

template <bool ON, typename Receiver>
FORCE_INLINE void r1_b_slices_wait(Receiver& receiver, uint32_t slices) {
    if constexpr (ON) {
        receiver->receive(slices - 1);  // count >= slices: every slice (this core's own included) landed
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
    constexpr uint32_t epilogue = get_compile_time_arg_val(11);  // 0 none, 1 bias, 3 swiglu (pair units), 4 both
    constexpr uint32_t cb_row = get_compile_time_arg_val(12);
    constexpr uint32_t sb_h = get_compile_time_arg_val(13);
    constexpr uint32_t row_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t row_page_bytes = get_compile_time_arg_val(15);
    constexpr bool weight_resident = get_compile_time_arg_val(16) != 0;  // B read once per core
    constexpr bool act_resident = get_compile_time_arg_val(17) != 0;     // A read once per M-block
    // Operand source mode: 0 = R1 (every core reads both operands), 1 = R1a (line injectors multicast A and B),
    // 2 = R1b (A K-blocks arrive on the WRITER's broadcast stream; this reader streams B only).
    constexpr uint32_t operand_mode = get_compile_time_arg_val(18);
    constexpr bool operand_mcast = operand_mode == 1;               // regime R1a
    constexpr bool r1a_split = operand_mcast && GM_R1A_SPLIT != 0;  // R1a split lines (A on the writer)
    constexpr bool act_on_writer = operand_mode == 2;               // regime R1b
    constexpr bool a_sends = get_compile_time_arg_val(19) != 0;     // A-line injector (R1a)
    constexpr bool b_sends = get_compile_time_arg_val(20) != 0;     // B-line injector (R1a)
    constexpr auto a_args = TensorAccessorArgs<21>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto row_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto out_args = TensorAccessorArgs<row_args.next_compile_time_args_offset()>();

    constexpr bool is_swiglu = epilogue == 3 || epilogue == 4;
    constexpr bool has_row = epilogue == 1 || epilogue == 4;
    constexpr uint32_t half_n = block_n_tiles / 2;
    // CB unit -> B column: unit u of a core's region is B column col0 + u * unit_stride (+1 for swiglu's up tile).
    constexpr uint32_t unit_cols = is_swiglu ? 2 : 1;
    constexpr uint32_t unit_stride = GM_BANK_STRIDE != 0 ? GM_BANK_STRIDE : unit_cols;
    constexpr bool bank_runs = GM_BANK_RUNS != 0;
    static_assert(!bank_runs || GM_BANK_STRIDE != 0);
    static_assert(GM_BANK_STRIDE == 0 || (act_on_writer && !weight_resident && !act_resident));
    [[maybe_unused]] constexpr uint32_t num_row_groups = block_m_tiles / sb_h;

    constexpr uint32_t act_block_tiles = block_m_tiles * block_k_tiles;
    constexpr uint32_t weight_block_tiles = block_k_tiles * block_n_tiles;
    // K-delivery schedule (head ramp, g1_minimal_matmul_split_kschedule.hpp; the identity without GM_K_RAMP).
    using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
    static_assert(
        !gm_ks::ramp || (!act_on_writer && !weight_resident && !act_resident),
        "the head ramp runs on the R1 / R1a K-walk only");
    // R1: every core reads both operands. R1a: only the line injectors read from DRAM. R1b: B only (A is produced
    // into cb_act_tiles by the writer).
    constexpr bool reads_act = !act_on_writer && !r1a_split && (!operand_mcast || a_sends);
    constexpr bool reads_weight = !r1a_split && (!operand_mcast || b_sends);
    constexpr bool r1a_prefetch = GM_R1A_AHEAD > 1;
    constexpr bool b_ahead = act_on_writer && GM_B_AHEAD > 1;  // R1b: several B K-blocks in flight
    static_assert(!b_ahead || (GM_B_AHEAD <= GM_B_DEPTH && !weight_resident && !r1a_prefetch && !gm_ks::ramp));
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
    constexpr bool r1_b_distributed = GM_R1_B_MCAST == 2;  // the group's B in K-row slices from several senders
    [[maybe_unused]] uint32_t r1_b_slices = 0;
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
    [[maybe_unused]] const uint32_t row_addr = get_arg_val<uint32_t>(arg++);
#if TAIL_SPLIT_MODE != 0
    // The writer's output region (same RT layout as the writer's first 9 args).
    constexpr uint32_t t_out_block_n = TAIL_OUT_BLOCK_N;
    constexpr uint32_t t_write_batch = TAIL_WRITE_BATCH;
    constexpr uint32_t t_o_tile_bytes = TAIL_O_TILE_BYTES;
    constexpr uint32_t t_batch_rows = t_write_batch * sb_h;
    constexpr uint32_t t_batches = num_row_groups / t_write_batch;  // writer batches per block
    const uint32_t t_out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t_row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_rows_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_col0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_cols_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_m = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_n = get_arg_val<uint32_t>(arg++);
    const uint32_t t_tensor_m_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t t_out_n_tiles = get_arg_val<uint32_t>(arg++);  // per output tensor (chunk)
    const out_chunks::Table t_out_tab = out_chunks::read_table(t_out_addr, t_out_n_tiles, arg);
    // Tail policy (GM_TAIL_POLICY): this RISC's tiles of every tail row.
    const tail_split::Policy t_pol = tail_split::read_policy(arg);
#ifdef GM_SWX
    // Swiglu partner exchange: the writer writes every output row of the core (no tail post): serve none.
    [[maybe_unused]] const uint32_t swx_role = get_arg_val<uint32_t>(arg++);
    constexpr bool swx_up = true;
#else
    constexpr bool swx_up = false;
#endif
    const uint32_t tail_mbox = get_semaphore(TAIL_SEM_MBOX);
    const uint32_t tail_post = get_semaphore(TAIL_SEM_POST);
    const uint32_t tail_done = get_semaphore(TAIL_SEM_DONE);
    // The writer's LAST block (the tail): its coordinates exactly as the writer computes them.
    const uint32_t t_blk_r0 = (t_nb_m - 1) * block_m_tiles;
    const uint32_t t_blk_rows = block_extent(t_rows_valid, t_blk_r0, block_m_tiles);
    const uint32_t t_blk_c0 = (t_nb_n - 1) * t_out_block_n;
    const uint32_t t_blk_cols = block_extent(t_cols_valid, t_blk_c0, t_out_block_n);
    const uint32_t t_blk_gcol = t_col0 + t_blk_c0 * GM_OUT_STRIDE;
    uint32_t tail_served = 0;  // writer batches of the tail this reader has served
#ifdef GM_DRAIN_ALL
    // drain_noc_balance (c): the writer posts EVERY block's batches (not only the last block's); post s is batch
    // s % t_batches of block s / t_batches (writer order). The reader serves them whenever it would otherwise wait
    // (operand reserve: compute not popping) and after its walk, so the output drains on both NoCs on every block.
    const uint32_t t_posts = t_nb_m * t_nb_n * t_batches;
#else
    const uint32_t t_posts = t_batches;
#endif
    // Serve the reader's share of tail batch s (0-based, writer order: row-group batches of the last block). The
    // tail's output follows the reader's final K-block push, so serving it after the walk never holds the writer
    // while this reader still has reads.
#ifdef GM_DRAIN_IDLE
    const uint32_t tail_idle = get_semaphore(TAIL_SEM_IDLE);
    uint32_t last_bi = 0xFFFFFFFF;  // batch index of the last post served
#endif
    auto serve_one = [&]() {
        const uint32_t s = tail_served;
#ifdef GM_DRAIN_IDLE
        tail_split::wait_at_least(tail_post, s + 1);
        const uint32_t mbox = tail_split::read(tail_mbox);
        const uint32_t bi = mbox >> 17;
        last_bi = bi;
        const uint32_t blk = bi / t_batches;
        const uint32_t g = (bi - blk * t_batches) * t_write_batch;
        const uint32_t s_mb = blk / t_nb_n;
        const uint32_t s_nbk = blk - s_mb * t_nb_n;
        const uint32_t s_blk_r0 = s_mb * block_m_tiles;
        const uint32_t s_blk_rows = block_extent(t_rows_valid, s_blk_r0, block_m_tiles);
        const uint32_t s_blk_c0 = s_nbk * t_out_block_n;
        const uint32_t s_blk_cols = block_extent(t_cols_valid, s_blk_c0, t_out_block_n);
        const uint32_t s_blk_gcol = t_col0 + s_blk_c0 * GM_OUT_STRIDE;
        const bool s_last = bi + t_batches >= t_posts;
        const uint32_t l1_base = (mbox & 0x1FFFF) << 4;
#elif defined(GM_DRAIN_ALL)
        const uint32_t blk = s / t_batches;
        const uint32_t g = (s - blk * t_batches) * t_write_batch;
        const uint32_t s_mb = blk / t_nb_n;
        const uint32_t s_nbk = blk - s_mb * t_nb_n;
        const uint32_t s_blk_r0 = s_mb * block_m_tiles;
        const uint32_t s_blk_rows = block_extent(t_rows_valid, s_blk_r0, block_m_tiles);
        const uint32_t s_blk_c0 = s_nbk * t_out_block_n;
        const uint32_t s_blk_cols = block_extent(t_cols_valid, s_blk_c0, t_out_block_n);
        const uint32_t s_blk_gcol = t_col0 + s_blk_c0 * GM_OUT_STRIDE;
        const bool s_last = s + t_batches >= t_posts;
#else
        const bool s_last = true;
        const uint32_t g = s * t_write_batch;
        const uint32_t s_blk_r0 = t_blk_r0;
        const uint32_t s_blk_rows = t_blk_rows;
        const uint32_t s_blk_cols = t_blk_cols;
        const uint32_t s_blk_gcol = t_blk_gcol;
#endif
#ifndef GM_DRAIN_IDLE
        tail_split::wait_at_least(tail_post, s + 1);
        const uint32_t l1_base = tail_split::read(tail_mbox);
#endif
        for (uint32_t r = 0; r < t_batch_rows; ++r) {
            const uint32_t blk_row = g * sb_h + r;
            if (blk_row >= s_blk_rows) {
                break;
            }
            out_chunks::write_row(
                out_args,
                t_out_tab,
                TAIL_O_PAGE_BYTES,
                t_o_tile_bytes,
                l1_base + r * t_out_block_n * t_o_tile_bytes,
                t_row0 + s_blk_r0 + blk_row,
                s_blk_gcol,
                s_blk_cols,
                [&](uint32_t n, uint32_t page) { return tail_split::reader_owns(n, s_blk_cols, t_pol, page, s_last); },
                GM_OUT_STRIDE);
        }
        noc_async_writes_flushed();  // the reader's share left L1
        *tail_split::word(tail_done) = s + 1;
        ++tail_served;
    };
#endif
    // drain_noc_balance (c): an operand / row reserve that serves posted output batches while it waits.
    auto reserve = [&](uint32_t cb, uint32_t n) {
#if defined(GM_DRAIN_IDLE) && TAIL_SPLIT_MODE != 0
        if (!cb_pages_reservable_at_back(cb, n)) {
            *tail_split::word(tail_idle) = 1;  // the writer may offer earlier blocks' batches now
            while (!cb_pages_reservable_at_back(cb, n)) {
                if (!swx_up && tail_split::read(tail_post) > tail_served) {
                    serve_one();
                }
            }
            *tail_split::word(tail_idle) = 0;
        }
#elif defined(GM_DRAIN_ALL) && TAIL_SPLIT_MODE != 0
        while (!cb_pages_reservable_at_back(cb, n)) {
            if (!swx_up && tail_served < t_posts && tail_split::read(tail_post) > tail_served) {
                serve_one();
            }
        }
#endif
        cb_reserve_back(cb, n);
    };

    const auto a_acc = TensorAccessor(a_args, a_addr, a_page_bytes);
    const auto b_acc = TensorAccessor(b_args, b_addr, b_page_bytes);
    [[maybe_unused]] const auto row_acc = TensorAccessor(row_args, row_addr, row_page_bytes);

    Noc noc;
    [[maybe_unused]] auto act_pipe = make_line_pipe < a_sends, operand_mcast && !r1a_split > (mc_act, noc);
    [[maybe_unused]] auto weight_pipe = make_line_pipe < b_sends, operand_mcast && !r1a_split > (mc_weight, noc);
    // R1e: the B group's injector (sender face) or a receiver of its multicast.
    [[maybe_unused]] auto b_sender = make_face<r1_b_mcast, true>(mc_weight, noc);
    [[maybe_unused]] auto b_receiver = make_face<r1_b_mcast, false>(mc_weight, noc);
    [[maybe_unused]] const bool b_injector = has_face<r1_b_mcast>(b_sender);
    [[maybe_unused]] constexpr uint32_t row_bytes = block_n_tiles * row_tile_bytes;
    [[maybe_unused]] uint32_t row_tail_l1 = 0;  // R1e: the walk's row in cb_weight_tiles' tail
    constexpr uint32_t act_block_bytes = act_block_tiles * a_tile_bytes;

    // A K-block: CB slot r*a_stride + k  <-  page (a_row_base + r) * Kt + k0 + k.
    // `a_stride`: the slot's A row stride in tiles (block_k; the delivery's K width under GM_COMPACT_A).
    auto read_act =
        [&](uint32_t act_l1, uint32_t a_row_base, uint32_t k0, uint32_t blk_rows, uint32_t k_valid, uint32_t a_stride) {
#ifdef GM_ABLATE_A_RD
            return;
#endif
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
                    // GM_A_STAGGER: row r's K tiles go out starting at k = (row) % k_valid (wrapping), so rows -- and
                    // the cores of an M split -- start on different DRAM banks, not all on K tile 0's.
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
        };
    // B K-block: CB slot k*block_n + c  <-  page b_base + (k0 + k) * Nt + col(c)
    // (col(c) = c * unit_stride, or the swiglu gate / up permutation).
    auto read_weight = [&](uint32_t weight_l1, uint32_t b_base, uint32_t k0, uint32_t k_valid, uint32_t blk_cols) {
#ifdef GM_ABLATE_B
        return;
#endif
        for (uint32_t k = 0; k < k_valid; ++k) {
            uint32_t page = b_base + (k0 + k) * tensor_n_tiles;
            uint32_t l1 = weight_l1 + k * block_n_tiles * b_tile_bytes;
            if constexpr (bank_runs) {
                // Bank-local stream: the row's units are one run of consecutive pages of one bank.
                if (blk_cols != 0) {
                    if constexpr (is_swiglu) {
                        const uint32_t run = (blk_cols / 2) * b_tile_bytes;
                        noc_async_read(b_acc.get_noc_addr(page), l1, run);
                        noc_async_read(b_acc.get_noc_addr(page + 1), l1 + half_n * b_tile_bytes, run);
                    } else {
                        noc_async_read(b_acc.get_noc_addr(page), l1, blk_cols * b_tile_bytes);
                    }
                }
            } else if constexpr (is_swiglu) {
                // blk_cols is even: pair p = (gate, up) at B columns (+p * unit_stride, +1) -> slots p, h + p.
                for (uint32_t p = 0; p < blk_cols / 2; ++p) {
                    noc_async_read(b_acc.get_noc_addr(page + unit_stride * p), l1 + p * b_tile_bytes, b_tile_bytes);
                    noc_async_read(
                        b_acc.get_noc_addr(page + unit_stride * p + 1), l1 + (half_n + p) * b_tile_bytes, b_tile_bytes);
                }
            } else {
                for (uint32_t n = 0; n < blk_cols; ++n) {
                    noc_async_read(b_acc.get_noc_addr(page + unit_stride * n), l1, b_tile_bytes);
                    l1 += b_tile_bytes;
                }
            }
        }
    };

    constexpr uint32_t weight_block_bytes = weight_block_tiles * b_tile_bytes;
    // R1a prefetch: the operand rings' bases (the CBs are exactly r1a_depth K-blocks) and the K-blocks pushed so far
    // (every R1a K-block pushes both operands, so one sequence addresses both rings).
    [[maybe_unused]] const uint32_t weight_base = get_write_ptr(cb_weight_tiles);
    [[maybe_unused]] const uint32_t act_base = get_write_ptr(cb_act_tiles);
    [[maybe_unused]] uint32_t r1a_seq = 0;

    // R1a split lines: this core's B column line (rotating injectors). Round r = (block, K-block) of the walk.
    static_assert(!r1a_split || (!weight_resident && !act_resident && !r1a_prefetch && GM_BANK_STRIDE == 0));
    [[maybe_unused]] auto b_line_sender = make_face<r1a_split, true>(mc_weight, noc);
    [[maybe_unused]] auto b_line_receiver = make_face<r1a_split, false>(mc_weight, noc);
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
    [[maybe_unused]] BLine b_line(
        r1a_split ? nb_m * nb_n * KS::n : 0,
        r1a_split ? gm_line::first_turn<b_line_span>(mc_weight) : b_line_span,
        r1a_split ? get_write_ptr(GM_LINE_STAGE_CB) : 0);

    for (uint32_t mb = 0; mb < nb_m; ++mb) {
        const uint32_t blk_r0 = mb * block_m_tiles;
        const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
        const uint32_t a_row_base = row0 + blk_r0;
        for (uint32_t nbk = 0; nbk < nb_n; ++nbk) {
            const uint32_t blk_c0 = nbk * block_n_tiles;
            const uint32_t blk_cols = block_extent(cols_valid, blk_c0, block_n_tiles);
            const uint32_t b_base = col0 + (blk_c0 / unit_cols) * unit_stride;
            // The bias row in B's CB column map (read_weight's), so row tile c biases CB column c: unit u at bias
            // column b_base + u * unit_stride; swiglu pair units land gate / up in the row's two halves.
            auto read_row = [&](uint32_t l1) {
#ifdef GM_ABLATE_ROW
                return;
#endif
                if constexpr (is_swiglu) {
                    for (uint32_t p = 0; p < blk_cols / 2; ++p) {
                        const uint32_t page = b_base + p * unit_stride;
                        noc_async_read(row_acc.get_noc_addr(page), l1 + p * row_tile_bytes, row_tile_bytes);
                        noc_async_read(
                            row_acc.get_noc_addr(page + 1), l1 + (half_n + p) * row_tile_bytes, row_tile_bytes);
                    }
                } else {
                    for (uint32_t n = 0; n < blk_cols; ++n) {
                        noc_async_read(row_acc.get_noc_addr(b_base + n * unit_stride), l1, row_tile_bytes);
                        l1 += row_tile_bytes;
                    }
                }
            };
            [[maybe_unused]] uint32_t b_issued = 0;  // B ahead: K-blocks of this block whose reads are out
            for (uint32_t kb = 0; kb < KS::n; ++kb) {
                const uint32_t k_valid = KS::kv(kb);
                const uint32_t k0 = KS::k0(kb);

                if constexpr (r1a_split) {
                    // R1a split lines: B round of this K-block (A arrives on the writer's row line). B's valid rows
                    // of a short (head ramp) delivery are a prefix of its slot.
                    gm_line::round_if<r1a_split>(
                        b_line,
                        noc,
                        b_line_sender,
                        b_line_receiver,
                        b_line_read,
                        (gm_ks::ramp ? k_valid * block_n_tiles : weight_block_tiles) * b_tile_bytes);
                } else {
                    // B residency: the core's one B block (one K-block, its whole column range) is read on the first
                    // M-block only; compute keeps it fronted for the rest.
                    const bool load_weight = !weight_resident || mb == 0;
                    // A residency (the twin): the M-block's A is read on its first N-block only.
                    // R1b: cb_act_tiles has its own producer (the writer's A stream).
                    const bool load_act = !act_on_writer && (!act_resident || nbk == 0);
                    if constexpr (r1a_prefetch) {
                        // Injector stall-shadow: K-block j of this walk lands in ring slot r1a_seq + j - kb; its
                        // reads carry trid (seq % 2) + 1. kb's reads were issued one K-block ago (at kb = 0: now),
                        // kb+1's go out now, before kb is retired and multicast.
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
                    } else if constexpr (b_ahead) {
                        // R1b B ahead: K-blocks [b_issued, hi) go out now (kb's own went out one K-block ago,
                        // except at the block's head), each into its ring slot under its own trid; then only kb's
                        // trid is retired, so its successors stay on the wire across the wait.
                        const uint32_t hi = kb + GM_B_AHEAD < KS::n ? kb + GM_B_AHEAD : KS::n;
                        {
                            MaybeDeviceZoneScope("rd_reserve");
                            cb_reserve_back(cb_weight_tiles, (hi - kb) * weight_block_tiles);
                        }
                        if constexpr (!gm_ablate_dm) {
                            {
                                MaybeDeviceZoneScope("rd_issue");
                                for (; b_issued < hi; ++b_issued) {
                                    const uint32_t seq = r1a_seq + b_issued - kb;
                                    dataflow_kernel_lib::set_read_trid(noc, seq % GM_B_AHEAD + 1);
                                    read_weight(
                                        weight_base + (seq % GM_B_DEPTH) * weight_block_bytes,
                                        b_base,
                                        KS::k0(b_issued),
                                        KS::kv(b_issued),
                                        blk_cols);
                                }
                                dataflow_kernel_lib::set_read_trid(noc, 0);
                            }
                            MaybeDeviceZoneScope("rd_barrier");
                            dataflow_kernel_lib::async_read_barrier_with_trid(noc, r1a_seq % GM_B_AHEAD + 1);
                        }
                    } else {
                        MaybeDeviceZoneScope("rd_reserve");
                        if (load_act) {
                            reserve(cb_act_tiles, act_block_tiles);
                        }
                        if (load_weight) {
                            reserve(cb_weight_tiles, weight_block_tiles);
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
                    else if constexpr ((reads_act || reads_weight) && !b_ahead) {
                        if constexpr (r1_b_distributed) {
                            // A slice sender: its K-row slice of B (+ the row tail on the last slice), read and
                            // multicast before its own A.
                            if (load_weight) {
                                MaybeDeviceZoneScope("rd_b_issue");
                                r1_b_slices = r1_b_slice_send<r1_b_distributed>(
                                    mc_weight,
                                    b_sender,
                                    b_receiver,
                                    noc,
                                    weight_l1,
                                    k_valid,
                                    block_n_tiles * b_tile_bytes,
                                    has_row ? row_bytes : 0,
                                    [&](uint32_t r0, uint32_t nr, bool last) {
                                        read_weight(
                                            weight_l1 + r0 * block_n_tiles * b_tile_bytes,
                                            b_base,
                                            k0 + r0,
                                            nr,
                                            blk_cols);
                                        if (has_row && last) {
                                            read_row(weight_l1 + weight_block_bytes);
                                        }
                                    });
                                row_tail_l1 = weight_l1 + weight_block_bytes;
                            }
                        } else if constexpr (r1_b_mcast) {
                            // The group's injector: B (+ the walk's row in the tail) first, under its own trid, then
                            // the one-shot delivery -- before its own A, so the group's compute waits on one B read,
                            // not on the injector's A block too.
                            if (load_weight && b_injector) {
                                MaybeDeviceZoneScope("rd_b_issue");
                                dataflow_kernel_lib::set_read_trid(noc, 1);
                                read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                                if constexpr (has_row) {
                                    read_row(weight_l1 + weight_block_bytes);
                                }
                                dataflow_kernel_lib::set_read_trid(noc, 0);
                                dataflow_kernel_lib::async_read_barrier_with_trid(noc, 1);
                                b_deliver<r1_b_mcast>(
                                    true,
                                    b_sender,
                                    b_receiver,
                                    weight_l1,
                                    weight_block_bytes + (has_row ? row_bytes : 0));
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
                                read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                            }
                        }
                        {
                            MaybeDeviceZoneScope("rd_barrier");
                            noc_async_read_barrier();  // one barrier per K-block, both operands
                        }
                        if constexpr (r1_b_distributed) {
                            if (load_weight) {
                                MaybeDeviceZoneScope("rd_b_round");
                                r1_b_slices_wait<r1_b_distributed>(b_receiver, r1_b_slices);
                            }
                        } else if constexpr (r1_b_mcast) {
                            if (load_weight && !b_injector) {
                                MaybeDeviceZoneScope("rd_b_round");
                                b_deliver<r1_b_mcast>(false, b_sender, b_receiver, weight_l1, 0);  // B (+ row) landed
                            }
                        }
                    }
#endif
                    // R1a: A over its line, then B over its line (fixed order on every core).
                    // GM_ABLATE_DM (perf tooling): the operand reads and line deliveries are stubbed (reserve / push
                    // only), so the walk times compute + the output stream alone.
                    if constexpr (operand_mcast && !gm_ablate_dm) {
                        if (load_act) {
                            MaybeDeviceZoneScope("rd_mcast_a");
                            // Head ramp: only the delivery's valid tiles go on the wire (A compact under
                            // GM_COMPACT_A; B's valid rows are always a prefix of its slot).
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
                }
            }

            if constexpr (has_row) {
                // Bias row of this N-block: once per block, after the block's K-walk. A core whose column range is one
                // N-block (nb_n == 1) needs the same row for every block, and cb_row holds exactly one row, so after
                // the first block the slot it re-reserves still holds it (compute only reads it): no re-read.
                const bool row_kept = nb_n == 1 && mb != 0;
                if (row_kept) {
                    reserve(cb_row, block_n_tiles);
                    cb_push_back(cb_row, block_n_tiles);
                } else if (r1_b_mcast) {
                    // The row rode in B's delivery (cb_weight_tiles' tail): copy it L1 -> L1.
                    MaybeDeviceZoneScope("rd_row");
                    cb_reserve_back(cb_row, block_n_tiles);
                    noc_async_read(get_noc_addr(row_tail_l1), get_write_ptr(cb_row), row_bytes);
                    noc_async_read_barrier();
                    cb_push_back(cb_row, block_n_tiles);
                } else {
                    MaybeDeviceZoneScope("rd_row");
                    reserve(cb_row, block_n_tiles);
                    read_row(get_write_ptr(cb_row));
                    noc_async_read_barrier();
                    cb_push_back(cb_row, block_n_tiles);
                }
            }
        }
    }
#if TAIL_SPLIT_MODE != 0
    {
        MaybeDeviceZoneScope("rd_tail_write");
        if (!swx_up) {
#ifdef GM_DRAIN_IDLE
            *tail_split::word(tail_idle) = 1;
            while (last_bi + 1 != t_posts) {  // the last block's batches are always offered, the last one last
                serve_one();
            }
#else
            while (tail_served < t_posts) {
                serve_one();  // the reader's share of every batch of the core's last block
            }
#endif
        }
        noc_async_write_barrier();
    }
#endif
}

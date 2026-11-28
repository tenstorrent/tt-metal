// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g1_matmul reader (NCRISC / NoC0) — block operation `load_kblocks` of regime R1.
//
// B pair half-exchange (GM_B_PAIR, Perf 1 of this run; perf_experiments/b_mcast_batch_group): on a plain R1 / R1d walk
// with grid_m > 1 the two cores of a pair (logical rows i, i ^ 1 of one (batch, column) region: the same B delivery
// sequence) each read HALF of every B delivery's K rows from B's interleaved pages into their own slot and
// unicast-write that half into the peer's slot (same L1 address: identical CBs and walks keep the weight CB pointers in
// lockstep). Handshake per round, local semaphores only: READY (peer's slot for this round is reserved; atomic inc) and
// LANDED (peer's half has landed in my slot; a 4-byte write of the peer's SRC cell, ordered after the flushed payload
// on the same NoC / VC -- the chain pipe's publish pattern). Every wait serves the writer's whole-walk write-split
// posts. Cores without a matching peer read the whole delivery (has_peer = 0). Measured (device us, medians of 3):
// L1-output H pass 48.6 -> 33.1. Host carve-outs (measured regressions) keep per-core B reads: a whole-walk write split
// streaming into DRAM (the flagged H pass, 49.1 -> 53.9) and a multi-K-block walk (deep-K bf8b 64x8192x256, 37.0
// -> 40.8). RAW-NoC justification: dataflow_kernel_lib McastPipe / ChainPipe deliver ONE sender's payload per round; a
// symmetric two-sender half exchange (both cores send and receive in the same round, into the CB slot) has no helper
// face.
//
// For every block of this core's region (b-block, m-block, n-block; n fastest) and every K-block,
// reads A[block_m x block_k] and B[block_k x block_n] from interleaved DRAM/L1 through
// TensorAccessor, ONE barrier per K-block covering both operands, one reserve/push per operand.
// Only valid pages are read (rows < tensor_m, cols < tensor_n, K tiles < last_block_k on the last
// K-block) but the NOMINAL page count is always pushed, so the CB rings stay closed and the compute
// kernel runs the nominal block shape (ragged K is excluded in compute by the inner-dim functor).
//
// Operand residency (Refinement 8, R1 / R1a, one K-block): `weight_resident` -- the core's rows are split
// into M-blocks over its whole column range; B is read (or line-delivered) and pushed on the first M-block
// only and compute keeps it fronted across the rest, so only A streams. `act_resident` (the twin) -- the
// columns are split into N-blocks; each M-block's A is read / delivered and pushed on its first N-block
// only, so only B streams. Every core of an R1a line walks the same nominal sequence, so the skipped
// deliveries match on injector and receivers.
//
// Regime R1a `interleaved_2d_mcast` (Refinement 3, `operand_mcast` = 1): same region, CBs and walk,
// only the operand SOURCE changes. A K-block depends only on the core's row region, B only on its
// column region, so one injector per line reads it from DRAM and multicasts it into the line's
// cb_act_tiles / cb_weight_tiles (ttnn.Mcast + McastArgs, handshake = the receiver's CB slot is
// reserved). `a_sends` / `b_sends` (CT, per kernel group) mark this core as the A-line / B-line
// injector; every other core of the line receives. All cores of a line walk the same nominal block
// sequence (host passes the grid-uniform nb_m / nb_n), so their CB write pointers stay in lockstep
// and the multicast lands at the sender's own slot address. Per K-block every core delivers A, then
// B: no core can block in B(kb) before every core has passed A(kb), so the two channels cannot
// deadlock.
// R1a split lines (Refinement 16, GM_R1A_SPLIT, line_stream.hpp): the A row line runs on the writer instead and this
// reader runs only the B column line, with rotating injectors staging their turns ahead.
//
// Regime R1b `interleaved_stream_mcast_a` (Refinement 9, `operand_mode` = 2): a 1-D N split (every core
// owns all rows), so A is reuse-shared by every core. The writer RISC produces cb_act_tiles (one injector
// reads each A K-block and broadcasts it, g1_matmul_writer.cpp); this reader streams only its own B
// column slice, never waiting on the A handshake.
//
// Regime R4 `dram_sharded` (Refinement 4, `dram_sharded` = 1): one worker per DRAM bank owns the block
// rows x (its bank's B column shard) and walks K one A shard per round (`k_blocks_per_round` K-blocks
// per shard). Per K-block it (1) issues ONE coalesced read of the K-block's rows from its bank shard
// (the rows of a bank shard are contiguous) -- before waiting on A, since B does not depend on it --
// then (2) runs the A round on the `act` channel: the core owning A shard `round` multicasts the
// K-block from its resident L1 shard into every worker's reserved cb_act_tiles slot (rotating senders,
// ttnn.Mcast + McastArgs); a worker that owns that shard sends instead of receiving. Cores of the
// broadcast that are not workers (`ds_worker` = 0) only send their own rounds (no CB traffic: they
// address the workers' slot as base + (K-block % depth) * slot bytes) or, inside the receiver
// rectangle, just land the payload and exit.
//
// Regime R4w `width_sharded` (Refinement 1) is the R4 walk with the output's width-shard cores as workers and an
// interleaved B (DRAM or L1): `ds_b_read_mode` 2 reads each K row's valid columns tile by tile through B's accessor,
// still under the K-block's transaction id (one barrier per K-block). A batched B walks batch-major: m-block mb
// reads B batch (mb * block_m) / tensor_m_tiles (weight_batch_stride; 0 for a single B, as R4's).
//
// Regime R3 `block_sharded` (Refinement 5, `block_sharded` = 1): A is L1 block-sharded (rows over grid
// rows, K over grid columns), so a core owns the block rows of its grid row x the output columns of its
// grid column (B column slice read from interleaved DRAM, R1's per-tile reads) and walks K one A shard
// per K-block: K-block kb is the shard of grid column kb of its row. On its own turn (kb == own_kb) the
// core pushes its RESIDENT shard rows into cb_act_shard (backed on A's shard: zero-copy, no NoC read);
// compute selects that CB for the block (In0SourceFn). Peer K-slices land in cb_act_tiles:
//   bs_mcast = 0 (R3 stepping stone): unicast reads of the peer's shard tiles through A's (sharded)
//                TensorAccessor; nothing is pushed to cb_act_tiles on the own turn.
//   bs_mcast = 1 (R3a): a rotating-sender row multicast on the `act` channel -- in round kb the core of
//                grid column kb sends its shard rows from L1 to every row peer's reserved cb_act_tiles
//                slot. To keep the row's cb_act_tiles write pointers in lockstep (the multicast lands at
//                the sender's own slot address) the sender also reserves / pushes its slot on its own
//                turn (it receives the loopback copy); compute retires that slot unread.
// B's K-block reads are issued before the A round (they do not depend on it); one barrier per K-block.
//
// Regime R2 `height_sharded` (Refinement 7) is the same walk with ONE K shard (`block_sharded` = 1,
// bs_mcast = 0, own_kb = 0): every K-block is the core's own resident shard (pushed into cb_act_shard,
// which compute reads directly -- no cb_act_tiles exists), B's column range from DRAM.
// Batched B (R2 / R3): the host maps each shard onto (b0, row0) so no block straddles a batch; a shard
// holding whole images walks them as the block's batch slices (block_batches), pushing the resident
// shard image by image, i.e. sequentially.
//
// R2a / R3a weight multicast (Refinement 10, `bs_b_mcast` = 1, single B only): B does not vary along the
// shard rows, so every core of a B group -- R3: a grid column (it owns one output column slice); R2: all of
// A's shard cores -- needs the same B K-blocks. One fixed injector per group (`weight` channel, staggered
// so R3's column injectors sit on different grid rows) reads them from DRAM once and multicasts them into
// every group core's reserved cb_weight_tiles slot (lockstep CB pointers: one uniform walk). A B round
// carries `b_round_kblocks` K-blocks (contiguous K rows; the CB holds whole rounds), reserved together and
// pushed one per K-block; the injector issues the round's reads (trid per chunk) before the A round
// (stall-shadow) and every core runs A round -> B round in that order, so the two channels cannot deadlock.

// Per-stage device zones (Perf 1, PERMANENT -- free with the profiler off; never remove, extend instead).
// One zone per question, per K-block (<= 5 executions per K-block; the 125-zone budget covers ~25 K-blocks
// per core, beyond which later zones are dropped SILENTLY -- check the span before trusting a breakdown):
//   rd_reserve   cb_reserve_back on the operand slots   (back-pressure: compute not popping)
//   rd_issue     the NoC read issue loop (address gen + command-buffer writes; RISC-serial)
//   rd_barrier   noc_async_read_barrier                 (waiting on DRAM / NoC)
//   rd_mcast_a   R1a A-line delivery (injector: send incl. receivers' slot acks; receiver: wait for data)
//   rd_mcast_b   R1a B-line delivery
//   rd_ds_kblock / rd_bs_kblock   one zone per R4 / R3 K-block (B issue + A round + barrier)
//   rd_b_issue     (Refinement 10) R2a / R3a injector: B round read issue
//   rd_b_round     R2a / R3a B round (injector: trid barrier + send incl. the group's acks; receiver: wait)
//   rd_tail_write  (Perf 2) the reader's share of the last block's output writes on NoC0, per output batch
//                  (OCCUPANCY: includes the wait for the writer's post, i.e. for compute's last pack)
// Perf 2 head ramp (g1_matmul_kschedule.hpp): the R1 / R1a K loop walks the schedule's deliveries (one
// more than num_k_blocks on PERF FOCUS 1), so the per-K-block zones above run once per delivery.
// Perf 2 tail write split (tail_split.hpp): after its K-walk this RISC writes TAIL_NC_PCT % of every output row
// of the core's last block on NoC0 (the writer keeps the rest on NoC1 and stays the output CB's only consumer).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/g1_matmul_ds_act.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/tail_split.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/g1_matmul_kschedule.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/line_stream.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/g1_matmul_operand.hpp"
#include "ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp/hwr_op/kernels/g1_matmul_rx_split.hpp"
#include <type_traits>

// R1a injector stall-shadow (Refinement 11, host R1A_INJECTOR_AHEAD): a line injector issues K-block kb+1's
// DRAM reads (own transaction id) before it multicasts kb, so its line's read and multicast overlap instead
// of alternating. Needs operand rings of GM_R1A_DEPTH >= 3 K-blocks (compute holds kb-1 while kb is sent and
// kb+1 lands). The helper walk only (no head ramp, no residency, one batch per block). 1 = read, barrier, send.
#ifndef GM_R1A_AHEAD
#define GM_R1A_AHEAD 1
#endif
// R1b bank-local B stream (Refinement 15, host ACT_STREAM_BANK_LOCAL): a core's CB units (B columns) are
// GM_BANK_STRIDE B columns apart instead of adjacent -- with the stride equal to the
// number of DRAM banks every unit of a core lives in one bank (a column's bank is page % banks), and consecutive
// units are consecutive pages of that bank. GM_BANK_RUNS (host: B's aligned page == its tile, stride == banks):
// those units are one contiguous bank run, so each K row of the core's slice is ONE read. 0 = the adjacent-column
// mapping.
#ifndef GM_BANK_STRIDE
#define GM_BANK_STRIDE 0
#endif
#ifndef GM_BANK_RUNS
#define GM_BANK_RUNS 0
#endif
#ifndef GM_OUT_STRIDE
#define GM_OUT_STRIDE 1
#endif
#ifndef GM_R1A_DEPTH
#define GM_R1A_DEPTH 2
#endif
// R1a resident rotating A line (Refinement 6, host R1A_RESIDENT_ROTATE; PERF FOCUS 2, the PDL W pass): on the
// weight-resident R1a walk (one A K-block per M-block, B delivered once) the A row line runs here as a gm_line::Stream
// with ROTATING injectors -- M-block s's A is read into this core's staging buffer (GM_LINE_STAGE_CB) and multicast
// by row core s % line length -- so the rounds' reads run on different cores at once instead of one fixed injector
// reading, barriering and multicasting every M-block in turn (its tile-read issue alone ~0.85 us per 32-tile round,
// serial with the multicast). B keeps its one fixed-injector delivery. 0 = the fixed A injector.
#ifndef GM_R1A_A_ROTATE
#define GM_R1A_A_ROTATE 0
#endif
// R1a resident walk, A read by the injector's WRITER RISC (Refinement 6, host R1A_A_WRITER_READS; PERF FOCUS 2, the PDL
// W pass). The fixed A-line injector read (NoC issue ~0.85 us for the W pass's 32 L1-interleaved tiles), barriered and
// multicast each M-block in turn on this one RISC, so a round cost read + multicast (operand delivery alone 9.7 us of
// an 11.1 us op; 6.1 us with the reads stubbed). Under GM_R1A_A_WR the injector's BRISC (idle until its first output)
// reads every M-block of the line into the A ring (cb_act_tiles holds all nb_m M-blocks: every slot is
// fresh) and posts local semaphore GM_A_WR_SEM = M-blocks landed; this RISC waits for M-block s's post, then runs the
// unchanged R1a multicast of slot s -- the read of s+1 overlaps the multicast of s. Measured dead ends on the same
// walk: the reads one M-block ahead on this RISC (flat: the issue still serializes with the send), rotating injectors
// (13.9 us: a grid-wide L1-interleaved read burst), every core pushing its own L1 bank's A tiles (multicast straight
// into the lines: 148 us, ~110 concurrent multicasts per row serialize; unicast to the injectors: 14.1 us).
#ifndef GM_R1A_A_WR
#define GM_R1A_A_WR 0
#endif
// R1a split lines (Refinement 16, host R1A_SPLIT_LINES; line_stream.hpp): the A row lines run on the writer RISC
// (it produces cb_act_tiles), this reader runs only the B column line, with rotating injectors (round r of a column
// is read + multicast by its core r % grid_m). 0 = both lines here, one fixed injector per line.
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
// R3 split roles (Refinement 18, host BS_B_ON_WRITER): this kernel runs the R3 walk's A half only (1, NCRISC) or its
// B half only (2, BRISC / NoC1), so the column's B rounds overlap the row's A rounds instead of queueing behind them on
// one RISC. 0 = both halves here.
#ifndef GM_BS_ROLE
#define GM_BS_ROLE 0
#endif
// R3a one-shot A exchange (Refinement 18, host BS_A_ONE_SHOT): a single-block walk whose cb_act_tiles holds every
// K-block (one slot per grid column, all fresh) exchanges the row's shards at once -- every core multicasts its
// shard into its own column's slot on every row peer up front (handshake-free, counter signal) and waits for the
// count to reach the row's column count -- instead of num_k_blocks handshaked rounds in turn.
#ifndef GM_BS_A_ONE_SHOT
#define GM_BS_A_ONE_SHOT 0
#endif
// R2a B-read helper (Refinement 18, host SHARDED_B_READ_HELPER): on a one-shot walk's injector the B round's DRAM
// read issue (RISC-serial, ~27 ns a tile) is split across both RISCs. The injector's BRISC (GM_BS_ROLE 3: no other
// work there, the output is packed in place) reads the round's last floor(K / 2) K rows into the same slot and posts
// local semaphore GM_BS_B_HELPER_SEM; the reader (NCRISC) reads the first ceil(K / 2) rows (+ the row tail) and
// waits for the post before handing the round over and multicasting it. -1 = no helper.
#ifndef GM_BS_B_HELPER_SEM
#define GM_BS_B_HELPER_SEM -1
#endif
// R3 split roles' per-core B path (Refinement 18, host BS_SPLIT_B_DEPTH / BS_SPLIT_B_LOOKAHEAD): cb_weight_tiles holds
// the whole single-block walk, so the B half keeps GM_BS_B_AHEAD K-blocks' reads in flight (K-block j under
// transaction id j + 1: issue kb + GM_BS_B_AHEAD, then retire kb) -- the per-K-block DRAM latency hides under the
// issue of the next ones. 0 = read, barrier, push per K-block.
#ifndef GM_BS_B_AHEAD
#define GM_BS_B_AHEAD 0
#endif

namespace {

// R1 A in-flight cap (Refinement 19, host R1_A_INFLIGHT_TILES): a plain R1 core's A reads retire every GM_A_INFLIGHT
// tiles (transaction-id ring of two chunks: chunk c goes out under trid GM_A_TRID0 + c % 2 once chunk c - 2 has
// landed), so at most 2 x GM_A_INFLIGHT A tiles of a core are on the NoC at once. A grid-wide burst of block-sized
// reads (every core issuing its whole K-block at once) collapses the NoC: PDL decoder res2 (32768x256x32, A in L1
// interleaved, 103 cores) 25.9 -> 16.1 us at 8. 0 = no cap (one barrier per K-block).
#ifndef GM_A_INFLIGHT
#define GM_A_INFLIGHT 0
#endif
#define GM_A_TRID0 13
// h_write_head_ramp (perf experiment, host HWR_ROW_HEAD -> GM_HWR_ROW_HEAD): on an A-resident plain R1 walk, the first
// N-block of an M-block reads A row group by row group -- row group 0 together with B (trid GM_HWR_TRID0), the rest
// under their own trids behind it -- and pushes B + A row group 0 as soon as they land, then each later A row group as
// it lands (serving the writer's split posts meanwhile). Compute consumes A by row group on that N-block (cumulative
// waits), so the first output row group no longer waits for the whole resident A block.
#ifndef GM_HWR_ROW_HEAD
#define GM_HWR_ROW_HEAD 0
#endif
#ifndef GM_HWR_A_WR
#define GM_HWR_A_WR 0
#endif
#define GM_HWR_TRID0 4
#define GM_HWR_TRIDS 7
#ifndef GM_A_STAGGER
#define GM_A_STAGGER 0
#endif
// R1 B multicast (Refinement 19, host R1_B_MCAST): on a plain R1 walk whose B is resident (read once, on the first
// M-block), one injector per B group (a rectangle of the split's cores) reads B from DRAM once and multicasts it in
// ONE handshake-free delivery (the walk's only B delivery lands in fresh slots: the R2a one-shot channel). Without
// it every core of a tall, narrow split reads the same few B pages: bank-serialized DRAM hot spots (PDL res3.0
// conv1 on 103 cores: ~17 us of B reads). 0 = every core reads its own B.
#ifndef GM_R1_B_MCAST
#define GM_R1_B_MCAST 0
#endif
#ifndef GM_B_PAIR
#define GM_B_PAIR 0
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
// when the channel is absent or not a line channel (regime R1: every core reads for itself; R4: the
// act channel is the rotating A broadcast, built separately).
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

// R2a / R3a B channel faces (std::nullopt where this core has no such role); 0 when the channel is off, so
// a channel serving another regime (R1a's B line) never gets a second pipe constructed over it.
template <bool ON, bool SENDER, typename Channel>
FORCE_INLINE auto make_bs_face(const Channel& channel, const Noc& noc) {
    if constexpr (!ON) {
        return 0;
    } else if constexpr (SENDER) {
        return channel.optional_sender(noc);
    } else {
        return channel.optional_receiver(noc);
    }
}

template <bool ON, typename Face>
FORCE_INLINE bool bs_has_face(const Face& face) {
    if constexpr (ON) {
        return face.has_value();
    } else {
        return false;
    }
}

// One B chunk over the group: the injector multicasts its slot range to the same address on every receiver;
// a receiver acks its reserved slot and waits for the data.
template <bool ON, typename Sender, typename Receiver>
FORCE_INLINE void bs_b_deliver(bool injector, Sender& sender, Receiver& receiver, uint32_t l1, uint32_t bytes) {
    if constexpr (ON) {
        if (injector) {
            sender->send(l1, l1, bytes);
        } else {
            receiver->receive();
        }
    }
}

// R1 B multicast, distributed (Refinement 19, GM_R1_B_MCAST == 2; parked): up to GM_R1_B_SLICES cores of the B group
// are rotating senders of a handshake-free Counter channel. Sender s reads B's K rows [s * per, (s + 1) * per) (per =
// ceil(K / slices)) and multicasts them at
// the same offset into every group core's slot, in slice order (slice s waits for the counter to reach s: concurrent
// multicasts into one rectangle serialize badly -- every core of a 64-core group sending at once took res4.0 conv1
// from 20.6 to 57 us), while the slices' DRAM reads overlap. Returns the number of slices (= the deliveries every core
// counts).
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
            dataflow_kernel_lib::set_read_trid(noc, 1);
            read_rows(r0, nr);
            dataflow_kernel_lib::set_read_trid(noc, 0);
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, 1);
            if (me > 0) {
                receiver->receive(me - 1);  // in slice order: slice me - 1 has landed (count >= me)
            }
            sender->send(l1 + r0 * b_row_bytes, l1 + r0 * b_row_bytes, nr * b_row_bytes);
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
    constexpr uint32_t block_batches = get_compile_time_arg_val(2);
    constexpr uint32_t block_m_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t block_n_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t block_k_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t num_k_blocks = get_compile_time_arg_val(6);
    constexpr uint32_t last_block_k_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t b_tile_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t a_page_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t b_page_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t sb_h = get_compile_time_arg_val(12);
    constexpr bool weight_resident = get_compile_time_arg_val(13) != 0;  // B read once per core (R1)
    constexpr bool act_resident = get_compile_time_arg_val(14) != 0;     // A read once per M-block (R1)
    // Operand source mode: 0 = R1 (every core reads both operands), 1 = R1a (line injectors multicast
    // A and B), 2 = R1b (A K-blocks arrive on the WRITER's broadcast stream; this reader streams B only).
    constexpr uint32_t operand_mode = get_compile_time_arg_val(15);
    constexpr bool operand_mcast = operand_mode == 1;                      // regime R1a
    constexpr bool r1a_split = operand_mcast && GM_R1A_SPLIT != 0;         // R1a split lines (A on the writer)
    constexpr bool act_on_writer = operand_mode == 2;                      // regime R1b
    constexpr bool a_sends = get_compile_time_arg_val(16) != 0;            // A-line injector (R1a)
    constexpr bool b_sends = get_compile_time_arg_val(17) != 0;            // B-line injector (R1a)
    constexpr bool dram_sharded = get_compile_time_arg_val(18) != 0;       // regime R4
    constexpr bool ds_worker = get_compile_time_arg_val(19) != 0;          // R4 bank worker (else sender / lander)
    constexpr uint32_t k_blocks_per_round = get_compile_time_arg_val(20);  // R4: K-blocks per A shard
    constexpr uint32_t act_cb_blocks = get_compile_time_arg_val(21);       // cb_act_tiles depth in K-blocks
    // R4 / R4w B source: 0 = one coalesced bank-shard run per K-block (R4, one worker per bank); 1 = one run per K
    // row of a bank shard's column slice (R4, cores_per_bank > 1); 2 = one read per tile through an interleaved B's
    // accessor (R4w, Refinement 1).
    constexpr uint32_t ds_b_read_mode = get_compile_time_arg_val(22);
    static_assert(ds_b_read_mode <= 2);
    constexpr uint32_t ds_weight_depth = get_compile_time_arg_val(23);  // R4: cb_weight_tiles depth in K-blocks
    constexpr uint32_t ds_b_ahead = get_compile_time_arg_val(24);       // R4: B K-blocks in flight (trids)
    constexpr bool ds_reader_act = get_compile_time_arg_val(25) != 0;   // R4: A rounds here (else the writer)
    constexpr bool block_sharded = get_compile_time_arg_val(26) != 0;   // regime R3
    constexpr bool bs_mcast = get_compile_time_arg_val(27) != 0;        // R3a: rotating row multicast
    constexpr uint32_t cb_act_shard = get_compile_time_arg_val(28);     // R3: A's resident shard (zero-copy)
    // R2a / R3a weight multicast (Refinement 10): one injector per B-sharing group (R3: a grid column; R2: all
    // shard cores) reads B once and multicasts it, one B round per `b_round_kblocks` K-blocks (their slots are
    // contiguous K rows), each round in `b_chunks` K-row chunks of `b_chunk_k` rows.
    constexpr bool bs_b_mcast = get_compile_time_arg_val(29) != 0;
    constexpr uint32_t b_chunks = get_compile_time_arg_val(30);
    constexpr uint32_t b_chunk_k = get_compile_time_arg_val(31);
    constexpr uint32_t b_round_kblocks = get_compile_time_arg_val(32);
    constexpr auto a_args = TensorAccessorArgs<33>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    // CB unit -> B column: unit u of a core's region is B column col0 + u * unit_stride.
    constexpr uint32_t unit_stride = GM_BANK_STRIDE != 0 ? GM_BANK_STRIDE : 1;
    constexpr bool bank_runs = GM_BANK_RUNS != 0;
    static_assert(!bank_runs || GM_BANK_STRIDE != 0);
    static_assert(!bank_runs || !gm_op::b_t, "a K row of a transposed B is not one contiguous bank run");
    static_assert(!(dram_sharded || block_sharded) || !(gm_op::a_t || gm_op::b_t || gm_op::a_shared));
    static_assert(GM_BANK_STRIDE == 0 || (act_on_writer && !weight_resident && !act_resident));
    [[maybe_unused]] constexpr uint32_t num_row_groups = block_m_tiles / sb_h;

    constexpr uint32_t act_block_tiles = block_m_tiles * block_k_tiles;
    constexpr uint32_t weight_block_tiles = block_k_tiles * block_n_tiles;
    // h_write_head_ramp: A by row group on the first N-block of an A-resident plain R1 walk.
    constexpr bool row_head = GM_HWR_ROW_HEAD != 0 && act_resident && operand_mode == 0 && !dram_sharded &&
                              !block_sharded && GM_A_INFLIGHT == 0 && GM_R1_B_MCAST == 0 && !gm_op::a_t;
    static_assert(GM_HWR_ROW_HEAD == 0 || row_head, "GM_HWR_ROW_HEAD on a walk it does not cover");
    [[maybe_unused]] constexpr uint32_t rh_group_tiles = sb_h * block_k_tiles;
    [[maybe_unused]] constexpr uint32_t rh_groups = block_m_tiles / sb_h;
    // K-delivery schedule (Perf 2 head ramp, g1_matmul_kschedule.hpp; the identity without GM_K_RAMP).
    using KS = gm_ks::Sched<block_k_tiles, num_k_blocks, last_block_k_tiles>;
    static_assert(
        !gm_ks::ramp || (!dram_sharded && !block_sharded && !act_on_writer && !weight_resident && !act_resident),
        "the head ramp runs on the R1 / R1a K-walk only");
    // R1: every core reads both operands. R1a: only the line injectors read from DRAM. R1b: B only (A is
    // produced into cb_act_tiles by the writer).
    constexpr bool a_rotate = GM_R1A_A_ROTATE != 0;  // the rotating A line (resident R1a walk)
    constexpr bool a_wr = GM_R1A_A_WR != 0;          // the injector's A is read by its writer RISC (resident R1a walk)
    constexpr bool reads_act = !act_on_writer && !r1a_split && !a_rotate && !a_wr && (!operand_mcast || a_sends);
    constexpr bool a_wr_injector = a_wr && a_sends;  // waits for its writer's M-block posts, then multicasts
    constexpr bool reads_weight = !r1a_split && (!operand_mcast || b_sends);
    constexpr bool r1a_prefetch = GM_R1A_AHEAD > 1;
#ifdef GM_ABLATE_DM
    constexpr bool gm_ablate_dm = true;
#else
    constexpr bool gm_ablate_dm = false;
#endif
    constexpr uint32_t r1a_depth = GM_R1A_DEPTH;
    static_assert(
        !a_rotate || (operand_mcast && !r1a_split && !r1a_prefetch && weight_resident && !gm_ks::ramp &&
                      num_k_blocks == 1 && block_batches == 1 && !a_sends),
        "the rotating A line runs on the weight-resident R1a walk only (no fixed A injector)");
    static_assert(
        !a_wr || (operand_mcast && !r1a_split && !r1a_prefetch && !a_rotate && weight_resident && !gm_ks::ramp &&
                  num_k_blocks == 1 && block_batches == 1 && !gm_op::a_t && !gm_op::a_shared),
        "the writer-read A line runs on the weight-resident R1a walk of a plain (untransposed, unshared) A only");
    static_assert(
        !r1a_prefetch || (GM_R1A_AHEAD == 2 && r1a_depth >= 3 && operand_mcast && !gm_ks::ramp && !weight_resident &&
                          !act_resident && block_batches == 1),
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
    static_assert(!r1_b_mcast || (operand_mode == 0 && weight_resident && !dram_sharded && !block_sharded));
    static_assert(
        mc_act.active == ((operand_mcast && !r1a_split) || (dram_sharded && ds_reader_act) || bs_mcast) &&
        mc_weight.active == (operand_mcast || bs_b_mcast || r1_b_mcast));
    static_assert(
        !bs_b_mcast ||
        (block_sharded && b_chunks >= 1 && b_chunks <= 8 && b_round_kblocks >= 1 &&
         num_k_blocks % b_round_kblocks == 0 && b_chunks * b_chunk_k >= b_round_kblocks * block_k_tiles));
    static_assert(bs_b_mcast || b_round_kblocks == 1);
    static_assert(operand_mode <= 2 && int(operand_mode != 0) + int(dram_sharded) + int(block_sharded) <= 1);
    static_assert(!bs_mcast || block_sharded);
    static_assert(ds_b_ahead >= 1 && ds_b_ahead <= ds_weight_depth);
    static_assert(
        !(weight_resident || act_resident) || (num_k_blocks == 1 && block_batches == 1 && !dram_sharded &&
                                               !block_sharded && !(weight_resident && act_resident)));

    uint32_t arg = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b_addr = get_arg_val<uint32_t>(arg++);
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
    const uint32_t tensor_k_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t tensor_n_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t weight_batch_stride = get_arg_val<uint32_t>(arg++);
    [[maybe_unused]] const uint32_t own_kb = get_arg_val<uint32_t>(arg++);  // R3: this core's K shard (grid column)
#if TAIL_SPLIT_MODE != 0
    // tail_writes_both_nocs: the writer's output region (same RT layout as the writer's first 12 args).
    constexpr auto out_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr uint32_t t_out_block_n = TAIL_OUT_BLOCK_N;
    constexpr uint32_t t_write_batch = TAIL_WRITE_BATCH;
    constexpr uint32_t t_o_tile_bytes = TAIL_O_TILE_BYTES;
    constexpr uint32_t t_batch_rows = t_write_batch * sb_h;
    constexpr uint32_t t_groups_per_batch = num_row_groups / t_write_batch;  // writer batches per block batch
    const uint32_t t_out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t_b0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_batches_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_rows_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_col0 = get_arg_val<uint32_t>(arg++);
    const uint32_t t_cols_valid = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_b = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_m = get_arg_val<uint32_t>(arg++);
    const uint32_t t_nb_n = get_arg_val<uint32_t>(arg++);
    const uint32_t t_tensor_m_tiles = get_arg_val<uint32_t>(arg++);
    const uint32_t t_out_n_tiles = get_arg_val<uint32_t>(arg++);  // output tiles per tile row
    const auto t_out_acc = TensorAccessor(out_args, t_out_addr, TAIL_O_PAGE_BYTES);
#ifdef GM_PROBE_OWN_BANK
    gm_probe::init(TAIL_BANKS_PROBE, GM_PROBE_SPAN, true);  // (perf tooling, see tail_split.hpp)
#endif
    // Perf 1 (tournament 2) tail policy (GM_TAIL_POLICY): this RISC's tiles of every tail row.
    const tail_split::Policy t_pol = tail_split::read_policy(arg);
    const uint32_t tail_mbox = get_semaphore(TAIL_SEM_MBOX);
    const uint32_t tail_post = get_semaphore(TAIL_SEM_POST);
    const uint32_t tail_done = get_semaphore(TAIL_SEM_DONE);
    // The writer's LAST block (the tail): its coordinates exactly as the writer computes them.
    const uint32_t t_blk_b0 = (t_nb_b - 1) * block_batches;
    const uint32_t t_blk_b_valid =
        (t_batches_valid - t_blk_b0) < block_batches ? (t_batches_valid - t_blk_b0) : block_batches;
    const uint32_t t_blk_r0 = (t_nb_m - 1) * block_m_tiles;
    const uint32_t t_blk_rows = block_extent(t_rows_valid, t_blk_r0, block_m_tiles);
    const uint32_t t_blk_c0 = (t_nb_n - 1) * t_out_block_n;
    const uint32_t t_blk_cols = block_extent(t_cols_valid, t_blk_c0, t_out_block_n);
    const uint32_t t_blk_col = t_col0 + t_blk_c0 * GM_OUT_STRIDE;
    // The tail is the LAST block-batch of that block only (see the writer): its output follows the reader's final
    // K-block push, so serving it after the walk can never hold the writer while this reader still has reads.
    constexpr uint32_t t_bi = block_batches - 1;
    uint32_t tail_served = 0;  // writer batches of the tail this reader has served
    // Serve the reader's share of tail batch s (0-based, writer order: row-group batches of batch t_bi).
    auto serve_one = [&]() {
        const uint32_t s = tail_served;
        constexpr uint32_t bi = t_bi;
        const uint32_t g = s * t_write_batch;
        tail_split::wait_at_least(tail_post, s + 1);
        const uint32_t l1_base = tail_split::read(tail_mbox);
        if (bi < t_blk_b_valid) {
            const uint32_t batch = t_b0 + t_blk_b0 + bi;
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
                    batch * t_tensor_m_tiles + t_row0 + t_blk_r0 + blk_row,
                    t_blk_col,
                    t_blk_cols,
                    [&](uint32_t n) { return tail_split::reader_owns(n, t_blk_cols, t_pol); },
                    GM_OUT_STRIDE);
            }
            noc_async_writes_flushed();  // the reader's share left L1
        }
        *tail_split::word(tail_done) = s + 1;
        ++tail_served;
    };
    // Serve every tail batch whose last row group (global over the block's batches) is < `rg_end`.
    [[maybe_unused]] auto serve_before = [&](uint32_t rg_end) {
        while (tail_served < t_groups_per_batch) {
            const uint32_t s = tail_served;
            const uint32_t last_rg = t_bi * num_row_groups + s * t_write_batch + t_write_batch - 1;
            if (last_rg >= rg_end) {
                break;
            }
            MaybeDeviceZoneScope("rd_tail_write");
            serve_one();
        }
    };
#endif
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
    // TAIL_SPLIT_ALL (Refinement 3): the reader's share of EVERY writer batch, each post carrying its region. The
    // writer holds one batch at a time (it pops only after `done`), so one mailbox serves the walk.
#if TAIL_RING == 0
    const uint32_t tail_row = get_semaphore(TAIL_SEM_ROW);
    const uint32_t tail_col = get_semaphore(TAIL_SEM_COL);
    const uint32_t tail_dim = get_semaphore(TAIL_SEM_DIM);
#else
    const uint32_t ring_mb = get_write_ptr(TAIL_RING_CB);  // the writer's post ring (tail_split.hpp TAIL_RING)
#endif
    const uint32_t t_posts = t_nb_b * t_nb_m * t_nb_n * block_batches * t_groups_per_batch;
    const uint32_t t_skew = tail_split::core_skew(t_b0, t_row0, t_col0, t_nb_m * block_m_tiles, t_nb_n * t_out_block_n);
    auto serve_posted = [&]() {
        MaybeDeviceZoneScope("rd_split_write");
#if TAIL_RING == 0
        const tail_split::Region g = tail_split::read_region(tail_row, tail_col, tail_dim);
        const uint32_t l1_base = tail_split::read(tail_mbox);
#else
        invalidate_l1_cache();
        volatile tt_l1_ptr tail_split::Slot* sl = tail_split::slot_at(ring_mb, tail_served % tail_split::ring);
        const uint32_t dim = sl->dim;
        const tail_split::Region g = {sl->trow, dim >> 16, sl->col, dim & 0xFFFFu};
        const uint32_t l1_base = sl->l1;
#endif
        for (uint32_t r = 0; r < g.rows; ++r) {
            out_rows::write_row(
                t_out_acc,
                t_out_n_tiles,
                t_o_tile_bytes,
                l1_base + r * t_out_block_n * t_o_tile_bytes,
                g.trow + r,
                g.col,
                g.cols,
                [&](uint32_t n) {
                    return tail_split::reader_owns_page(
                        (g.trow + r) * t_out_n_tiles + g.col + n * GM_OUT_STRIDE, t_skew);
                },
                GM_OUT_STRIDE);
        }
        if (g.rows != 0) {
            noc_async_writes_flushed();  // the reader's share left L1
        }
        *tail_split::word(tail_done) = ++tail_served;
    };
    // Serve the writer's pending post, if any (non-blocking).
    auto try_serve = [&]() {
        if (tail_served < t_posts && tail_split::read(tail_post) > tail_served) {
            serve_posted();
        }
    };
#endif
    // Input-space wait of the plain R1 walk. Under TAIL_SPLIT_ALL the writer may hold an output batch for this RISC
    // while compute waits for that batch's slot and this RISC waits for compute's input pops: serve while waiting.
    [[maybe_unused]] auto reserve_serving = [&](uint32_t cb, uint32_t pages) {
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
        try_serve();
        while (!cb_pages_reservable_at_back(cb, pages)) {
            try_serve();
        }
#endif
        cb_reserve_back(cb, pages);
    };

    const auto a_acc = TensorAccessor(a_args, a_addr, a_page_bytes);
    const auto b_acc = TensorAccessor(b_args, b_addr, b_page_bytes);

    // GM_B_PAIR: [has_peer, peer_x, peer_y, half] at RT arg GM_B_PAIR_ARG.
    constexpr bool b_pair = GM_B_PAIR != 0;
#if GM_B_PAIR != 0
    const bool pair_on = get_arg_val<uint32_t>(GM_B_PAIR_ARG) != 0;
    const uint32_t pair_x = get_arg_val<uint32_t>(GM_B_PAIR_ARG + 1);
    const uint32_t pair_y = get_arg_val<uint32_t>(GM_B_PAIR_ARG + 2);
    const uint32_t pair_half = get_arg_val<uint32_t>(GM_B_PAIR_ARG + 3);
    const uint32_t pair_ready = get_semaphore(GM_B_PAIR_READY);
    const uint32_t pair_landed = get_semaphore(GM_B_PAIR_LANDED);
    const uint32_t pair_src = get_semaphore(GM_B_PAIR_SRC);
    const uint64_t peer_ready_noc = get_noc_addr(pair_x, pair_y, pair_ready);
    const uint64_t peer_landed_noc = get_noc_addr(pair_x, pair_y, pair_landed);
#else
    constexpr bool pair_on = false;
    [[maybe_unused]] constexpr uint32_t pair_x = 0, pair_y = 0, pair_half = 0, pair_ready = 0, pair_landed = 0,
                                        pair_src = 0;
    [[maybe_unused]] constexpr uint64_t peer_ready_noc = 0, peer_landed_noc = 0;
#endif
    [[maybe_unused]] uint32_t pair_round = 0;
    // Wait for a local semaphore word to reach v, serving the writer's posts meanwhile (deadlock rule: every reader
    // wait on another core's progress must serve, Refinement 3 / 12).
    [[maybe_unused]] auto pair_wait = [&](uint32_t addr, uint32_t v) {
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
        while (tail_split::read(addr) < v) {
            try_serve();
        }
#endif
        tail_split::wait_at_least(addr, v);
    };

    Noc noc;
    [[maybe_unused]] auto act_pipe = make_line_pipe < a_sends, operand_mcast && !r1a_split && !a_rotate > (mc_act, noc);
    // The resident R1a walk's A line under the whole-walk write split (Refinement 6): receivers ack / poll / wait the A
    // rounds themselves (g1_matmul_rx_split.hpp), serving the writer's posts while they wait.
    constexpr bool a_wr_serving =
        operand_mcast && weight_resident && !r1a_split && !a_rotate && TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0;
    using ARx = std::conditional_t<
        a_wr_serving && !a_sends,
        gm_rx::SplitReceiver<std::remove_cv_t<decltype(mc_act)>, get_named_compile_time_arg_val("act_rt_offset")>,
        gm_rx::NoReceiver>;
    [[maybe_unused]] ARx a_split_rx(noc);
    [[maybe_unused]] auto weight_pipe = make_line_pipe < b_sends, operand_mcast && !r1a_split > (mc_weight, noc);

    // A broadcast faces (std::nullopt where this core has no such role): R4's rotating A rounds (when
    // they run on the reader) and R3a's rotating row multicast.
    [[maybe_unused]] auto a_sender = mc_act.optional_sender(noc);
    [[maybe_unused]] auto a_receiver = mc_act.optional_receiver(noc);
    // R2a / R3a: the B group's injector (sender face) or a receiver of its multicast.
    // (Refinement 19: also the R1 B group's one-shot channel, GM_R1_B_MCAST.)
    [[maybe_unused]] auto b_sender = make_bs_face < bs_b_mcast || r1_b_mcast, true > (mc_weight, noc);
    [[maybe_unused]] auto b_receiver = make_bs_face < bs_b_mcast || r1_b_mcast, false > (mc_weight, noc);
    [[maybe_unused]] const bool b_injector = bs_has_face < bs_b_mcast || r1_b_mcast > (b_sender);
    // Refinement 18 R3 split roles (GM_BS_ROLE): 0 = this kernel runs the whole R2 / R3 walk; 1 = only its A half
    // (A rounds: NCRISC); 2 = only its B half (B rounds: BRISC / NoC1, the in-place output needing no writer).
    constexpr uint32_t bs_role = GM_BS_ROLE;
    constexpr bool bs_does_a = bs_role != 2;
    constexpr bool bs_does_b = bs_role != 1;
    static_assert(bs_role <= 3 && (bs_role == 0 || block_sharded));  // (3: the R2a B-read helper)
    static_assert(bs_does_b || !bs_b_mcast);
    static_assert(bs_does_a || !bs_mcast);
    constexpr uint32_t b_ahead_n = GM_BS_B_AHEAD;
    constexpr bool b_ahead = b_ahead_n != 0;
    static_assert(!b_ahead || (bs_role == 2 && !bs_b_mcast && b_round_kblocks == 1 && num_k_blocks <= 14));
    constexpr bool a_one_shot = GM_BS_A_ONE_SHOT != 0;
    static_assert(!a_one_shot || bs_mcast);
    constexpr uint32_t act_block_bytes = act_block_tiles * a_tile_bytes;
    [[maybe_unused]] const g1_ds::ActKBlocks<block_m_tiles, block_k_tiles, k_blocks_per_round, a_tile_bytes> ds_act{
        a_addr};
    if constexpr (dram_sharded && !ds_worker) {
        // Non-worker cores of the broadcast run the reader only when the A rounds live here.
        g1_ds::send_only(ds_act, mc_act, a_sender, get_write_ptr(cb_act_tiles), act_cb_blocks, nb_m, num_k_blocks);
        return;
    }

    // A K-block: CB slot r*block_k + k  <-  page (a_row_base + r) * Kt + k0 + k (interleaved A under R1;
    // a peer's shard tiles under the R3 unicast stepping stone -- the accessor resolves the owning core).
    // The slot's A row stride is block_k tiles.
    auto read_act = [&](uint32_t act_l1, uint32_t a_row_base, uint32_t k0, uint32_t blk_rows, uint32_t k_valid) {
#ifdef GM_ABLATE_A_RD
        return;
#endif
        {
            for (uint32_t r = 0; r < blk_rows; ++r) {
                uint32_t page = (a_row_base + r) * tensor_k_tiles + k0;
                uint32_t l1 = act_l1 + r * block_k_tiles * a_tile_bytes;
                if constexpr (gm_op::a_t) {
                    // transpose_a: A stored (K, M) per image; the slot keeps the logical (row, k) order and compute
                    // transposes each tile (transpose_a_kblock).
                    for (uint32_t k = 0; k < k_valid; ++k) {
                        noc_async_read(
                            a_acc.get_noc_addr(gm_op::a_page(a_row_base + r, k0 + k, tensor_k_tiles)),
                            l1,
                            a_tile_bytes);
                        l1 += a_tile_bytes;
                    }
                } else if constexpr (GM_A_INFLIGHT == 0 && GM_A_STAGGER == 0) {
                    // (the plain issue loop: every regime but the tall M-only split)
#if GM_A_L1_WALK != 0
                    gm_l1::PageWalk w(page, a_acc.bank_base_address, a_acc.get_aligned_page_size());
                    for (uint32_t k = 0; k < k_valid; ++k) {
                        noc_async_read(w.noc_addr(), l1, a_tile_bytes);
                        w.next();
                        l1 += a_tile_bytes;
                    }
#else
                    for (uint32_t k = 0; k < k_valid; ++k) {
                        noc_async_read(a_acc.get_noc_addr(page + k), l1, a_tile_bytes);
                        l1 += a_tile_bytes;
                    }
#endif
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
#if defined(GM_EXP_A_LOCAL)
                        // EXPERIMENT (perf tooling): the same reads from this core's own L1 (zero-distance floor)
                        noc_async_read(get_noc_addr(l1 + k * a_tile_bytes), l1 + k * a_tile_bytes, a_tile_bytes);
#else
                        noc_async_read(a_acc.get_noc_addr(page + k), l1 + k * a_tile_bytes, a_tile_bytes);
#endif
                    }
                }
            }
            if constexpr (GM_A_INFLIGHT != 0) {
                dataflow_kernel_lib::set_read_trid(noc, 0);  // (the caller's K-block barrier retires the rest)
            }
        }
    };
    // B K-block: CB slot k*block_n + c  <-  page b_base + (k0 + k) * k_step + c * unit_stride * n_step, b_base =
    // gm_op::b_col_base(batch base, first column) (k_step = Nt, n_step = 1; transpose_b: 1, Kt). This is the one
    // landing of every interleaved B slice (R1 / R1a lines / R1e one-shot / R2 / R3 and their B channels), so the
    // K-tail mask runs here: once the slice's reads land, before any caller pushes or forwards it.
    const uint32_t b_k_step = gm_op::b_k_step(tensor_n_tiles);
    const uint32_t b_n_step = gm_op::b_n_step(tensor_k_tiles) * unit_stride;
    auto read_weight = [&](uint32_t weight_l1, uint32_t b_base, uint32_t k0, uint32_t k_valid, uint32_t blk_cols) {
#ifdef GM_ABLATE_B
        return;
#endif
        for (uint32_t k = 0; k < k_valid; ++k) {
            uint32_t page = b_base + (k0 + k) * b_k_step;
            uint32_t l1 = weight_l1 + k * block_n_tiles * b_tile_bytes;
            if constexpr (bank_runs) {
                // Bank-local stream: the row's units are one run of consecutive pages of one bank.
                if (blk_cols != 0) {
                    noc_async_read(b_acc.get_noc_addr(page), l1, blk_cols * b_tile_bytes);
                }
            } else {
                for (uint32_t n = 0; n < blk_cols; ++n) {
                    noc_async_read(b_acc.get_noc_addr(page + b_n_step * n), l1, b_tile_bytes);
                    l1 += b_tile_bytes;
                }
            }
        }
        gm_op::mask_k_tail_rows(noc, weight_l1, k0, k_valid, tensor_k_tiles, block_n_tiles, blk_cols, b_tile_bytes);
    };

    // R2a B-read helper (GM_BS_ROLE 3, BRISC of a one-shot walk's injector): the second half of the walk's only B
    // round -- its single block's K rows [ceil(K / 2), K) into the same slot -- then the post.
    constexpr bool b_helper = GM_BS_B_HELPER_SEM >= 0;
    [[maybe_unused]] const uint32_t b_split_row = tensor_k_tiles - tensor_k_tiles / 2;
    static_assert(bs_role != 3 || (b_helper && block_sharded && !bs_b_mcast && num_k_blocks == 1));
    if constexpr (bs_role == 3) {
        MaybeDeviceZoneScope("rd_b_helper");
        read_weight(
            get_write_ptr(cb_weight_tiles) + b_split_row * block_n_tiles * b_tile_bytes,
            gm_op::b_col_base(0, col0, tensor_k_tiles),
            b_split_row,
            tensor_k_tiles - b_split_row,
            cols_valid < block_n_tiles ? cols_valid : block_n_tiles);
        noc_async_read_barrier();
        *tail_split::word(get_semaphore(GM_BS_B_HELPER_SEM)) = 1;
        return;
    }

    // R4 B stream (Refinement 6): a ring of `ds_b_ahead` K-blocks in flight, each tagged with its own
    // transaction id, so retiring K-block s waits only its own reads while s+1 .. s+T-1 stay on the wire
    // (a plain read barrier would drain the bank pipe once per K-block). B does not depend on the block
    // row, so the stream runs over the linear K-block sequence s = mb * num_k_blocks + kb. The CB write
    // pointer sits at K-block s's slot until it is pushed, so K-block j >= s lands (j - s) slots past it:
    // reserve (j - s + 1) blocks, address base + (j % depth) * block bytes (the CB is exactly `depth`
    // blocks). The ring needs no counters: K-block j's id (j % T) + 1 was freed by retiring j - T.
    [[maybe_unused]] uint32_t ds_seq = 0;
    [[maybe_unused]] const uint32_t ds_total = nb_m * num_k_blocks;
    constexpr uint32_t weight_block_bytes = weight_block_tiles * b_tile_bytes;
    [[maybe_unused]] const uint32_t weight_base = get_write_ptr(cb_weight_tiles);
    // R1a prefetch: the operand rings' bases (the CBs are exactly r1a_depth K-blocks) and the K-blocks pushed so
    // far (every R1a K-block pushes both operands, so one sequence addresses both rings).
    [[maybe_unused]] const uint32_t act_base = get_write_ptr(cb_act_tiles);
    [[maybe_unused]] uint32_t r1a_seq = 0;
    // R4w batched B (Refinement 1): the walk is batch-major and an m-block never straddles an image, so m-block
    // j / num_k_blocks reads B batch (its first row) / tensor_m_tiles (rows per image); weight_batch_stride is 0 for
    // a single B.
    [[maybe_unused]] auto ds_issue_weight = [&](uint32_t j) {
        cb_reserve_back(cb_weight_tiles, (j - ds_seq + 1) * weight_block_tiles);
        const uint32_t kbj = j % num_k_blocks;
        const uint32_t k0j = kbj * block_k_tiles;
        const uint32_t kvj = (kbj == num_k_blocks - 1) ? last_block_k_tiles : block_k_tiles;
        const uint32_t l1 = weight_base + (j % ds_weight_depth) * weight_block_bytes;
        const uint32_t b_base = ((j / num_k_blocks) * block_m_tiles / tensor_m_tiles) * weight_batch_stride + col0;
        dataflow_kernel_lib::set_read_trid(noc, j % ds_b_ahead + 1);
#ifdef GM_ABLATE_B
        return;
#endif
        if constexpr (ds_b_read_mode == 2) {
            // R4w: interleaved B, this worker's valid columns of each K row tile by tile (adjacent pages sit in
            // different banks); all under the K-block's transaction id, so the K-block still retires on ONE
            // barrier. Columns past cols_valid (the last output shard's padding) keep stale tiles whose output
            // columns are shard padding.
            for (uint32_t k = 0; k < kvj; ++k) {
                const uint32_t page = b_base + (k0j + k) * tensor_n_tiles;
                uint32_t dst = l1 + k * block_n_tiles * b_tile_bytes;
                for (uint32_t n = 0; n < cols_valid; ++n) {
                    noc_async_read(b_acc.get_noc_addr(page + n), dst, b_tile_bytes);
                    dst += b_tile_bytes;
                }
            }
        } else if constexpr (ds_b_read_mode == 1) {
            // cores_per_bank split: this worker's slice of each K row is one run (the rows are not
            // adjacent) of its valid columns only (a bank's narrower last slice, the last bank's padding:
            // the slots past them hold stale tiles whose output columns are never written). A slice wholly
            // in the last bank's padding reads nothing (its page ids would alias the next row).
            if (cols_valid != 0) {
                for (uint32_t k = 0; k < kvj; ++k) {
                    noc_async_read(
                        b_acc.get_noc_addr(b_base + (k0j + k) * tensor_n_tiles),
                        l1 + k * block_n_tiles * b_tile_bytes,
                        cols_valid * b_tile_bytes);
                }
            }
        } else {
            // One worker per bank: rows [k0, k0 + k_valid) of the bank's column shard are one run.
            noc_async_read(b_acc.get_noc_addr(b_base + k0j * tensor_n_tiles), l1, kvj * block_n_tiles * b_tile_bytes);
        }
        // (R4 / R4w B landing: the K-tail mask before the K-block is pushed.)
        gm_op::mask_k_tail_rows(
            noc,
            l1,
            k0j,
            kvj,
            tensor_k_tiles,
            block_n_tiles,
            ds_b_read_mode == 0 ? block_n_tiles : cols_valid,
            b_tile_bytes);
    };

    // R1a split lines: this core's B column line (rotating injectors). Round r = (block, K-block) of the walk.
    static_assert(
        !r1a_split ||
        (block_batches == 1 && !weight_resident && !act_resident && !r1a_prefetch && GM_BANK_STRIDE == 0));
    [[maybe_unused]] auto b_line_sender = make_bs_face<r1a_split, true>(mc_weight, noc);
    [[maybe_unused]] auto b_line_receiver = make_bs_face<r1a_split, false>(mc_weight, noc);
    constexpr uint32_t b_line_span = r1a_split ? mc_weight.num_senders : 1;
    // Round r = delivery r % KS::n of block r / KS::n (the head ramp's deliveries under GM_K_RAMP).
    [[maybe_unused]] auto b_line_read = [&](uint32_t r, uint32_t l1, uint32_t k_lo, uint32_t k_hi) {
        const uint32_t d = r % KS::n;
        const uint32_t kv = KS::kv(d);
        const uint32_t c0 = ((r / KS::n) % nb_n) * block_n_tiles;
        if (k_lo < kv) {
            read_weight(
                l1 + k_lo * block_n_tiles * b_tile_bytes,
                gm_op::b_col_base(0, col0 + c0 * unit_stride, tensor_k_tiles),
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

    // The rotating A row line (GM_R1A_A_ROTATE): round s = A M-block s of the walk (nb_n == 1, one K-block, one batch
    // per block). Its read: K tiles [k_lo, k_hi) of the M-block's rows into the slot-shaped staging buffer at `l1`.
    constexpr uint32_t a_line_span = a_rotate ? mc_act.num_senders : 1;
    [[maybe_unused]] auto a_line_read = [&](uint32_t s, uint32_t l1, uint32_t k_lo, uint32_t k_hi) {
        const uint32_t s_bb = s / nb_m;
        const uint32_t s_r0 = (s % nb_m) * block_m_tiles;
        const uint32_t kv = KS::kv(0);
        if (k_lo >= kv || s_bb * block_batches >= batches_valid) {
            return;
        }
        read_act(
            l1 + k_lo * a_tile_bytes,
            gm_op::a_row(b0 + s_bb * block_batches, row0 + s_r0, tensor_m_tiles),
            KS::k0(0) + k_lo,
            block_extent(rows_valid, s_r0, block_m_tiles),
            (k_hi < kv ? k_hi : kv) - k_lo);
    };
    using ALine = gm_line::Stream<
        cb_act_tiles,
        act_block_tiles,
        act_block_bytes,
        r1a_depth,
        a_line_span,
        1,
        block_k_tiles,
        GM_LINE_WINDOW,
        GM_LINE_STARTUP>;
    [[maybe_unused]] ALine a_line(
        a_rotate ? nb_b * nb_m : 0,
        a_rotate ? gm_line::first_turn<a_line_span>(mc_act) : a_line_span,
        a_rotate ? get_write_ptr(GM_LINE_STAGE_CB) : 0);

    for (uint32_t bb = 0; bb < nb_b; ++bb) {
        const uint32_t blk_b0 = bb * block_batches;
        const uint32_t blk_b_valid =
            (batches_valid - blk_b0) < block_batches ? (batches_valid - blk_b0) : block_batches;
        for (uint32_t mb = 0; mb < nb_m; ++mb) {
            const uint32_t blk_r0 = mb * block_m_tiles;
            const uint32_t blk_rows = block_extent(rows_valid, blk_r0, block_m_tiles);
            for (uint32_t nbk = 0; nbk < nb_n; ++nbk) {
                const uint32_t blk_c0 = nbk * block_n_tiles;
                const uint32_t blk_cols = block_extent(cols_valid, blk_c0, block_n_tiles);
                // The helper's batch loop consumes block_batches whole K-walks in batch order.
                for (uint32_t bi = 0; bi < block_batches; ++bi) {
                    const bool batch_valid = bi < blk_b_valid;
                    const uint32_t batch = b0 + blk_b0 + bi;
                    const uint32_t a_row_base = gm_op::a_row(batch, row0 + blk_r0, tensor_m_tiles);
                    const uint32_t b_base =
                        gm_op::b_col_base(batch * weight_batch_stride, col0 + blk_c0 * unit_stride, tensor_k_tiles);
                    for (uint32_t kb = 0; kb < KS::n; ++kb) {
                        const uint32_t k_valid = KS::kv(kb);
                        const uint32_t k0 = KS::k0(kb);

                        if constexpr (dram_sharded) {
                            MaybeDeviceZoneScope("rd_ds_kblock");
                            // B (stall-shadow: issued before the A round it does not depend on), kept
                            // ds_b_ahead K-blocks ahead (the ring above; nb_b = nb_n = block_batches = 1).
                            if (ds_seq == 0) {
                                for (uint32_t j = 0; j + 1 < ds_b_ahead && j < ds_total; ++j) {
                                    ds_issue_weight(j);
                                }
                            }
                            if (ds_seq + ds_b_ahead - 1 < ds_total) {
                                ds_issue_weight(ds_seq + ds_b_ahead - 1);
                            }
                            // A round (here, or on the writer: DS_ACT_ON_WRITER): the owner of A shard
                            // `round` multicasts this K-block to every worker's reserved slot.
                            if constexpr (ds_reader_act) {
                                cb_reserve_back(cb_act_tiles, act_block_tiles);
                                g1_ds::worker_round(
                                    ds_act, mc_act, a_sender, a_receiver, mb, kb, get_write_ptr(cb_act_tiles));
                            }
                            dataflow_kernel_lib::async_read_barrier_with_trid(noc, ds_seq % ds_b_ahead + 1);
                            if constexpr (ds_reader_act) {
                                cb_push_back(cb_act_tiles, act_block_tiles);
                            }
                            cb_push_back(cb_weight_tiles, weight_block_tiles);
                            ++ds_seq;
                            if (ds_seq == ds_total) {
                                dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
                            }
                        } else if constexpr (block_sharded) {
                            MaybeDeviceZoneScope("rd_bs_kblock");
                            // A B round starts here (always without the multicast: one K-block per round). Its
                            // b_round_kblocks K-block slots are reserved together; they are contiguous K rows
                            // (the CB holds a whole number of rounds and rounds start on a multiple of it).
                            // Refinement 18 (GM_BS_ROLE): the B half (cb_weight_tiles) and the A half
                            // (cb_act_shard / cb_act_tiles) may run on two RISCs.
                            const bool b_round = bs_does_b && (kb % b_round_kblocks) == 0;
                            if (b_round) {
                                // (b_ahead: the whole walk's slots on its first K-block)
                                cb_reserve_back(
                                    cb_weight_tiles,
                                    (b_ahead ? num_k_blocks - kb : b_round_kblocks) * weight_block_tiles);
                            }
                            const uint32_t weight_l1 = get_write_ptr(cb_weight_tiles);
                            constexpr uint32_t chunk_row_bytes = block_n_tiles * b_tile_bytes;
                            constexpr uint32_t round_rows = b_round_kblocks * block_k_tiles;
                            if constexpr (bs_b_mcast) {
                                // R2a / R3a: only the injector reads B, chunk c tagged with trid c + 1 so each
                                // chunk goes on the wire as soon as its own reads land (stall-shadow: issued
                                // before the A round, which does not depend on B).
                                if (b_injector && b_round) {
                                    MaybeDeviceZoneScope("rd_b_issue");
                                    const uint32_t round_valid =
                                        (tensor_k_tiles - k0) < round_rows ? (tensor_k_tiles - k0) : round_rows;
                                    for (uint32_t c = 0; c < b_chunks; ++c) {
                                        const uint32_t r0 = c * b_chunk_k;
                                        if (r0 >= round_valid) {
                                            break;
                                        }
                                        uint32_t rows = (round_valid - r0) < b_chunk_k ? (round_valid - r0) : b_chunk_k;
                                        if constexpr (b_helper) {
                                            rows = b_split_row;  // (one chunk, one round: the helper reads the rest)
                                        }
                                        dataflow_kernel_lib::set_read_trid(noc, c + 1);
                                        read_weight(weight_l1 + r0 * chunk_row_bytes, b_base, k0 + r0, rows, blk_cols);
                                    }
                                    dataflow_kernel_lib::set_read_trid(noc, 0);  // the A round's reads stay untagged
                                }
                            } else if (b_ahead) {
                                // The walk's only block (the ring holds all of it): K-block j at slot j, trid j + 1.
                                MaybeDeviceZoneScope("rd_b_ahead");
                                const uint32_t ring = weight_l1 - kb * weight_block_bytes;
                                auto issue = [&](uint32_t j) {
                                    if (j < num_k_blocks) {
                                        dataflow_kernel_lib::set_read_trid(noc, j + 1);
                                        read_weight(
                                            ring + j * weight_block_bytes, b_base, KS::k0(j), KS::kv(j), blk_cols);
                                        dataflow_kernel_lib::set_read_trid(noc, 0);
                                    }
                                };
                                if (kb == 0) {
                                    for (uint32_t j = 0; j < b_ahead_n; ++j) {
                                        issue(j);
                                    }
                                }
                                issue(kb + b_ahead_n);
                                dataflow_kernel_lib::async_read_barrier_with_trid(noc, kb + 1);
                            } else if (bs_does_b && batch_valid) {  // padded batch slots (batched B) read no weight
                                read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                            }
                            const bool own = bs_does_a && kb == own_kb;
                            if (own) {
                                // The block rows of this core's own shard are resident: hand them over.
                                cb_reserve_back(cb_act_shard, act_block_tiles);
                            }
                            if constexpr (bs_mcast && a_one_shot) {
                                if (kb == 0) {
                                    // Refinement 18: the whole exchange up front (the walk's only block). This
                                    // core's shard (the block) lands in slot own_kb of every row peer.
                                    MaybeDeviceZoneScope("rd_a_exchange");
                                    cb_reserve_back(cb_act_tiles, num_k_blocks * act_block_tiles);
                                    a_sender->send(
                                        get_write_ptr(cb_act_shard),
                                        get_write_ptr(cb_act_tiles) + own_kb * act_block_bytes,
                                        act_block_bytes);
                                    a_receiver->receive(num_k_blocks - 1);  // count >= num_k_blocks: all landed
                                }
                            } else if constexpr (bs_mcast) {
                                // Every core reserves round kb's slot (the sender too: lockstep pointers).
                                cb_reserve_back(cb_act_tiles, act_block_tiles);
                                if (own) {
                                    a_sender->send(
                                        get_write_ptr(cb_act_shard), get_write_ptr(cb_act_tiles), act_block_bytes);
                                } else {
                                    a_receiver->receive(kb);
                                }
                            } else if (bs_does_a && !own) {
                                cb_reserve_back(cb_act_tiles, act_block_tiles);
                                read_act(get_write_ptr(cb_act_tiles), a_row_base, k0, blk_rows, k_valid);
                            }
                            const bool a_pending = bs_does_a && !bs_mcast && !own;  // unicast A reads in flight
                            auto push_act = [&]() {
                                if (own) {
                                    cb_push_back(cb_act_shard, act_block_tiles);
                                }
                                if (bs_mcast || (bs_does_a && !own)) {
                                    cb_push_back(cb_act_tiles, act_block_tiles);
                                }
                            };
                            // Refinement 18: the injector hands its K-block to compute as soon as it has landed
                            // (one-chunk round; its A is resident, already exchanged, or another RISC's) and
                            // multicasts after -- the send only reads the slot, so its own matmul overlaps the
                            // group's delivery instead of trailing it (the injector was the op's last core).
                            const bool early_push = bs_b_mcast && b_injector && b_round && b_chunks == 1 && !a_pending;
                            if (bs_b_mcast && b_round) {
                                MaybeDeviceZoneScope("rd_b_round");
                                // B round after the A round on every core (fixed order: no channel deadlock).
                                for (uint32_t c = 0; c < b_chunks; ++c) {
                                    const uint32_t r0 = c * b_chunk_k;
                                    const uint32_t rows = (round_rows - r0) < b_chunk_k ? (round_rows - r0) : b_chunk_k;
                                    if (b_injector) {
                                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, c + 1);
                                        if constexpr (b_helper) {
                                            tail_split::wait_at_least(get_semaphore(GM_BS_B_HELPER_SEM), 1);
                                        }
                                    }
                                    if (early_push) {
                                        push_act();
                                        cb_push_back(cb_weight_tiles, weight_block_tiles);
                                    }
                                    bs_b_deliver<bs_b_mcast>(
                                        b_injector,
                                        b_sender,
                                        b_receiver,
                                        weight_l1 + r0 * chunk_row_bytes,
                                        rows * chunk_row_bytes);
                                }
                            }
                            // One barrier per K-block, both operands. Under the B multicast B's reads are retired
                            // by their transaction ids, so only the unicast A stepping stone still needs it.
                            if ((bs_does_b && !bs_b_mcast && !b_ahead) || a_pending) {
                                noc_async_read_barrier();
                            }
                            if (!early_push) {
                                push_act();
                                if constexpr (bs_does_b) {
                                    cb_push_back(cb_weight_tiles, weight_block_tiles);
                                }
                            }
                        } else if constexpr (r1a_split) {
                            // R1a split lines: B round of this K-block (A arrives on the writer's row line).
                            // B's valid rows of a short (head ramp) delivery are a prefix of its slot.
                            gm_line::round_if<r1a_split>(
                                b_line,
                                noc,
                                b_line_sender,
                                b_line_receiver,
                                b_line_read,
                                (gm_ks::ramp ? k_valid * block_n_tiles : weight_block_tiles) * b_tile_bytes);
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
                                    if (batch_valid && a_sends) {
                                        read_act(
                                            act_base + (seq % r1a_depth) * act_block_bytes,
                                            a_row_base,
                                            KS::k0(j),
                                            blk_rows,
                                            KS::kv(j));
                                    }
                                    if (batch_valid && b_sends) {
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
                                if (load_act && !a_rotate) {  // (the rotating A line reserves its own slots)
                                    reserve_serving(cb_act_tiles, act_block_tiles);
                                }
                                if (load_weight) {
                                    reserve_serving(cb_weight_tiles, weight_block_tiles);
                                    if constexpr (b_pair) {
                                        if (pair_on && batch_valid) {
                                            noc_semaphore_inc(peer_ready_noc, 1);  // my slot of this round is free
                                        }
                                    }
                                }
                            }
                            const uint32_t act_l1 = get_write_ptr(cb_act_tiles);
                            const uint32_t weight_l1 = get_write_ptr(cb_weight_tiles);
                            if constexpr (r1a_prefetch) {
                                if constexpr (a_sends || b_sends) {
                                    MaybeDeviceZoneScope("rd_barrier");
                                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, r1a_seq % 2 + 1);
                                }
                            } else if constexpr (a_rotate) {
                                // B's one read (injector) goes out under its own id before the A round, which it does
                                // not depend on; the A round (rotating line) reserves, delivers and pushes the slot.
                                if constexpr (b_sends && !gm_ablate_dm) {
                                    if (load_weight && batch_valid) {
                                        MaybeDeviceZoneScope("rd_issue");
                                        dataflow_kernel_lib::set_read_trid(noc, 3);
                                        read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                                        dataflow_kernel_lib::set_read_trid(noc, 0);
                                    }
                                }
                                {
                                    MaybeDeviceZoneScope("rd_mcast_a");
                                    a_line.round(noc, a_sender, a_receiver, a_line_read, act_block_bytes);
                                }
                                if constexpr (b_sends && !gm_ablate_dm) {
                                    if (load_weight) {
                                        MaybeDeviceZoneScope("rd_barrier");
                                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, 3);
                                    }
                                }
                            }
#ifndef GM_ABLATE_DM
                            else if constexpr (reads_act || reads_weight) {
                                if constexpr (r1_b_distributed) {
                                    // A slice sender: its K-row slice of B, read and multicast before its own A.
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
                                            [&](uint32_t r0, uint32_t nr) {
                                                read_weight(
                                                    weight_l1 + r0 * block_n_tiles * b_tile_bytes,
                                                    b_base,
                                                    k0 + r0,
                                                    nr,
                                                    blk_cols);
                                            });
                                    }
                                } else if constexpr (r1_b_mcast) {
                                    // The group's injector: B first, under its own trid, then the one-shot delivery --
                                    // before its own A, so the group's compute waits on one B read, not on the
                                    // injector's A block too.
                                    if (load_weight && b_injector) {
                                        MaybeDeviceZoneScope("rd_b_issue");
                                        dataflow_kernel_lib::set_read_trid(noc, 1);
                                        if (batch_valid) {
                                            read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                                        }
                                        dataflow_kernel_lib::set_read_trid(noc, 0);
                                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, 1);
                                        bs_b_deliver<r1_b_mcast>(
                                            true, b_sender, b_receiver, weight_l1, weight_block_bytes);
                                    }
                                }
                                // HWR_A_WR: the walk's first A block is the writer's (NoC1)
                                [[maybe_unused]] const bool hwr_first =
                                    GM_HWR_A_WR != 0 && bb == 0 && mb == 0 && bi == 0;
                                {
                                    MaybeDeviceZoneScope("rd_issue");
                                    if (batch_valid && reads_act && load_act && !hwr_first) {
                                        if (row_head) {
                                            // row group 0 first, under the head trid (B joins it below)
                                            dataflow_kernel_lib::set_read_trid(noc, GM_HWR_TRID0);
                                            read_act(
                                                act_l1, a_row_base, k0, blk_rows < sb_h ? blk_rows : sb_h, k_valid);
                                        } else {
                                            read_act(act_l1, a_row_base, k0, blk_rows, k_valid);
                                        }
                                    }
                                    if (batch_valid && reads_weight && load_weight && !r1_b_mcast) {
                                        if (pair_on) {
                                            // my half of the delivery's K rows (half 0: the first ceil(kv / 2))
                                            const uint32_t per = (k_valid + 1) / 2;
                                            const uint32_t r0 = pair_half ? per : 0;
                                            const uint32_t nr = pair_half ? k_valid - per : per;
                                            if (nr != 0) {
                                                read_weight(
                                                    weight_l1 + r0 * block_n_tiles * b_tile_bytes,
                                                    b_base,
                                                    k0 + r0,
                                                    nr,
                                                    blk_cols);
                                            }
                                        } else {
                                            read_weight(weight_l1, b_base, k0, k_valid, blk_cols);
                                        }
                                    }
                                    if (row_head && load_act && GM_HWR_ROW_HEAD == 1) {
                                        // the rest of the resident A block, row group by row group, behind the head
                                        if (batch_valid) {
                                            for (uint32_t g = 1; g < rh_groups; ++g) {
                                                const uint32_t r0 = g * sb_h;
                                                if (r0 >= blk_rows) {
                                                    break;
                                                }
                                                dataflow_kernel_lib::set_read_trid(
                                                    noc, GM_HWR_TRID0 + 1 + (g - 1) % GM_HWR_TRIDS);
                                                read_act(
                                                    act_l1 + r0 * block_k_tiles * a_tile_bytes,
                                                    a_row_base + r0,
                                                    k0,
                                                    blk_rows - r0 < sb_h ? blk_rows - r0 : sb_h,
                                                    k_valid);
                                            }
                                        }
                                        dataflow_kernel_lib::set_read_trid(noc, 0);
                                    }
                                }
                                {
                                    MaybeDeviceZoneScope("rd_barrier");
                                    if (row_head && load_act) {
                                        // the head only: A row group 0 + B (the other row groups land behind it)
                                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, GM_HWR_TRID0);
                                        if (GM_HWR_ROW_HEAD == 2 && batch_valid) {  // (mode 3: after the head push)
                                            // mode 2: the rest of A is issued only once the head landed
                                            for (uint32_t g = 1; g < rh_groups; ++g) {
                                                const uint32_t r0 = g * sb_h;
                                                if (r0 >= blk_rows) {
                                                    break;
                                                }
                                                dataflow_kernel_lib::set_read_trid(
                                                    noc, GM_HWR_TRID0 + 1 + (g - 1) % GM_HWR_TRIDS);
                                                read_act(
                                                    act_l1 + r0 * block_k_tiles * a_tile_bytes,
                                                    a_row_base + r0,
                                                    k0,
                                                    blk_rows - r0 < sb_h ? blk_rows - r0 : sb_h,
                                                    k_valid);
                                            }
                                            dataflow_kernel_lib::set_read_trid(noc, 0);
                                        }
                                    } else {
                                        noc_async_read_barrier();  // one barrier per K-block, both operands
                                    }
#if GM_HWR_A_WR != 0
                                    if (hwr_first && load_act) {
                                        // the writer's A block landed (serving its posts meanwhile: none yet)
                                        pair_wait(get_semaphore(GM_HWR_SEM), 1);
                                    }
#endif
                                }
                                if constexpr (b_pair) {
                                    if (pair_on && batch_valid && load_weight) {
                                        MaybeDeviceZoneScope("rd_b_pair");
                                        const uint32_t per = (k_valid + 1) / 2;
                                        const uint32_t r0 = pair_half ? per : 0;
                                        const uint32_t nr = pair_half ? k_valid - per : per;
                                        constexpr uint32_t row_bytes = block_n_tiles * b_tile_bytes;
                                        pair_wait(pair_ready, pair_round + 1);  // the peer's slot is reserved
                                        if (nr != 0) {
                                            const uint32_t l1 = weight_l1 + r0 * row_bytes;
                                            noc_async_write(l1, get_noc_addr(pair_x, pair_y, l1), nr * row_bytes);
                                        }
                                        noc_async_writes_flushed();  // payload departed (and the last signal's source)
                                        *tail_split::word(pair_src) = pair_round + 1;
                                        noc_semaphore_set_remote(pair_src, peer_landed_noc);
                                        pair_wait(pair_landed, pair_round + 1);  // the peer's half landed here
                                        ++pair_round;
                                    }
                                }
                                if constexpr (r1_b_distributed) {
                                    if (load_weight) {
                                        MaybeDeviceZoneScope("rd_b_round");
                                        r1_b_slices_wait<r1_b_distributed>(b_receiver, r1_b_slices);
                                    }
                                } else if constexpr (r1_b_mcast) {
                                    if (load_weight && !b_injector) {
                                        MaybeDeviceZoneScope("rd_b_round");
                                        // the group's B landed in the slot
                                        bs_b_deliver<r1_b_mcast>(false, b_sender, b_receiver, weight_l1, 0);
                                    }
                                }
                            }
#endif
                            // R1a: A over its line, then B over its line (fixed order on every core).
                            // GM_ABLATE_DM (perf tooling): the operand reads and line deliveries are stubbed
                            // (reserve / push only), so the walk times compute + the output stream alone.
                            if constexpr (operand_mcast && !gm_ablate_dm) {
#if GM_R1A_A_WR != 0
                                if (a_wr_injector && load_act) {
                                    // M-block r1a_seq landed in its slot (the writer's post counts M-blocks).
                                    MaybeDeviceZoneScope("rd_a_wr_wait");
                                    volatile tt_l1_ptr uint32_t* landed =
                                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(GM_A_WR_SEM));
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
                                    // (the writer reads A between its output batches: serve them while waiting, or
                                    // it never reaches this M-block's read)
                                    while (tail_split::read(reinterpret_cast<uint32_t>(landed)) < r1a_seq + 1) {
                                        try_serve();
                                    }
#endif
                                    noc_semaphore_wait_min(landed, r1a_seq + 1);
                                }
#endif
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
                                if (a_wr_serving && !a_sends && load_act) {
                                    // A receiver under the whole-walk write split: ack, then serve the writer's posts
                                    // while the round's data is in flight (the blocking receive would hold them).
                                    MaybeDeviceZoneScope("rd_mcast_a");
                                    a_split_rx.ack(r1a_seq);
                                    while (!a_split_rx.ready(r1a_seq)) {
                                        try_serve();
                                    }
                                    a_split_rx.wait(r1a_seq);
                                }
#endif
                                if (load_act && !a_rotate && !(a_wr_serving && !a_sends)) {
                                    MaybeDeviceZoneScope("rd_mcast_a");
                                    // A's slot goes whole (its rows are block_k apart); B's valid rows of a head ramp
                                    // delivery are a prefix of its slot, so only they go on the wire.
                                    line_deliver<operand_mcast && !a_rotate, a_sends>(
                                        act_pipe, act_l1, act_block_tiles * a_tile_bytes);
                                }
                                if (load_weight) {
                                    MaybeDeviceZoneScope("rd_mcast_b");
                                    line_deliver<operand_mcast, b_sends>(
                                        weight_pipe,
                                        weight_l1,
                                        (gm_ks::ramp ? k_valid * block_n_tiles : weight_block_tiles) * b_tile_bytes);
                                }
                            }
                            if (row_head && load_act) {
                                // B + A row group 0 now; each later row group as its reads land (serving the
                                // writer's split posts while waiting: compute is already packing row group 0).
                                if (load_weight) {
                                    cb_push_back(cb_weight_tiles, weight_block_tiles);
                                }
                                cb_push_back(cb_act_tiles, rh_group_tiles);
#ifndef GM_ABLATE_DM
                                if (GM_HWR_ROW_HEAD == 3 && batch_valid) {
                                    // mode 3: the rest of A goes out only after the head is pushed (compute packs row
                                    // group 0 meanwhile), one row group per issue burst, serving posts in between
                                    MaybeDeviceZoneScope("rd_rest_issue");
                                    for (uint32_t g = 1; g < rh_groups; ++g) {
                                        const uint32_t r0 = g * sb_h;
                                        if (r0 >= blk_rows) {
                                            break;
                                        }
                                        dataflow_kernel_lib::set_read_trid(
                                            noc, GM_HWR_TRID0 + 1 + (g - 1) % GM_HWR_TRIDS);
                                        read_act(
                                            act_l1 + r0 * block_k_tiles * a_tile_bytes,
                                            a_row_base + r0,
                                            k0,
                                            blk_rows - r0 < sb_h ? blk_rows - r0 : sb_h,
                                            k_valid);
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
                                        try_serve();
#endif
                                    }
                                    dataflow_kernel_lib::set_read_trid(noc, 0);
                                }
#endif
                                for (uint32_t g = 1; g < rh_groups; ++g) {
                                    if (!gm_ablate_dm && batch_valid && g * sb_h < blk_rows) {
                                        MaybeDeviceZoneScope("rd_row_head");
                                        const uint32_t t = GM_HWR_TRID0 + 1 + (g - 1) % GM_HWR_TRIDS;
                                        while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, t)) {
#if TAIL_SPLIT_MODE != 0 && TAIL_SPLIT_ALL != 0
                                            try_serve();
#endif
                                        }
                                    }
                                    cb_push_back(cb_act_tiles, rh_group_tiles);
                                }
                            } else {
                                if (load_act && !a_rotate) {
                                    cb_push_back(cb_act_tiles, act_block_tiles);
                                }
                                if (load_weight) {
                                    cb_push_back(cb_weight_tiles, weight_block_tiles);
                                }
                            }
                            ++r1a_seq;
                        }
                    }
                }
            }
        }
    }
#if TAIL_SPLIT_MODE != 0
    {
        MaybeDeviceZoneScope("rd_tail_write");
#if TAIL_SPLIT_ALL != 0
        while (tail_served < t_posts) {  // the walk's remaining posts
            tail_split::wait_at_least(tail_post, tail_served + 1);
            serve_posted();
        }
#else
        serve_before(0xFFFFFFFFu);  // the rest of the tail
#endif
        noc_async_write_barrier();
    }
#endif
    if constexpr (b_pair) {
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}

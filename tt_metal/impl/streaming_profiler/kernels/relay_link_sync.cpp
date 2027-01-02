// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This chip's link clock-sync ports when fabric is up, run from ERISC1 of the eth relay's idle tile (and, with the sync
// check on, of the check tile) instead of from each link's fabric router, so the routers carry no sync code.
//
// A port's hardware work happens on the port's active eth tile (PTP timer, TX header row, RX stamp rule, in-frame
// stamping, TX queue 2 sends, RX timestamp FIFO), but this kernel drives it over the NoC with ptp_remote_impl.hpp's
// sequences. The protocol, the dither and the round sums are link_sync.hpp's TransmitterPort and ReceiverPort. Each
// round's sums go to the port's ring in this kernel's L1 and its tail in the port tile's control vector; the eth relay
// drains the ring from here, so the port's tile keeps only the 128 B frame slots the peer's frames land in.
//
// The main loop runs in passes, so one core keeps several ports at 1 ms rounds: a pass issues every due port's reads at
// once and waits on one barrier (phase A), acts and writes L1 with one write barrier (B1), then sends and pops the RX
// timestamp FIFOs of the ports taking a burst in up to four sub-rounds across the ports (B2): in each, every port sends
// its next ready frame and issues the reads of its next FIFO entry and its next TX-busy reads, behind one read barrier.
// A burst's frames go out before its FIFO is popped, so the pops' four round trips are not on the path from one port's
// frames to the other port's answer; a transmitter records the round its take closed after the pops (B3). Register
// reads that follow register writes to the same tile are ordered after them on the NoC (ordered_read), so B2 waits only
// on reads. Every port is due again at the next pass, except a transmitter waiting for its next burst's time and an
// idle receiver, which sleeps until shortly before the next burst is due. A port sends all its ready frames in one
// pass, and a receiver takes every frame that has landed, so a burst needs about five passes. A value that a flag
// guards (a frame's egress stamps) is read in a later pass than the flag, never from the same read: a frame landing
// during a read could otherwise pair a new flag with old words. The frame's round word is the exception: it shares the
// flag's aligned 16-byte unit, which the RX queue writes whole and a NoC read reads whole.
//
// Runtime args: the port count, then per port its tile (NocXy word), its profiler control vector's L1 address, and 1 if
// it is the link's transmitter. The kernel ends once the host has stopped every port.

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/streaming_profiler_common.h"
#include "internal/ethernet/eth_ptp.hpp"
#include "tt_metal/impl/streaming_profiler/kernels/eth_clock.hpp"
#include "tt_metal/impl/streaming_profiler/kernels/ptp_remote_impl.hpp"

namespace {

using kernel_profiler::LinkSyncCtl;
using kernel_profiler::SyncRole;

constexpr uint32_t kLinkSlots = get_named_compile_time_arg_val("link_slots");  // frame slots in every active eth tile
constexpr uint32_t kScratch = get_named_compile_time_arg_val("scratch");  // kRelaySyncScratchBytes of this tile's L1
constexpr bool kSyncCheck = get_named_compile_time_arg_val("sync_check") != 0;
constexpr uint32_t kMaxPorts = kernel_profiler::kRelaySyncMaxPorts;

// As link_sync.hpp.
constexpr uint32_t kTripsPerRound = 128;
constexpr uint32_t kBurstFrames = 4;
constexpr uint32_t kBurstsPerRound = kTripsPerRound / kBurstFrames;
constexpr uint32_t kFrameBytes = remote_ptp::kFrameBytes;
constexpr uint32_t kBurstTicks =
    (kSyncCheck ? kernel_profiler::kLinkSyncCheckRoundTicks : kernel_profiler::kLinkSyncRoundTicks) / kBurstsPerRound;
constexpr uint32_t kMaxLeadTicks = 1u << 20;
// A remote PTP restart takes a dozen NoC writes, each well under a microsecond; 100 us leaves room.
constexpr uint32_t kRestartLeadTicks = 5000;
// A restart that times out or lands late is retried; a port whose timer never restarts cleanly is not served, since its
// stamps would not be refclk x 20 ns.
constexpr uint32_t kRestartAttempts = 3;
// An idle receiver sleeps until this long before the next burst is due: the start of the pass whose reads saw the last
// burst's first frame, plus kBurstTicks. That start is at most one pass after the frame landed (the pass before it read
// no frame), so a quarter of a burst interval, at most 20 us, covers a pass and the transmitter's dither. Waking late
// only delays that burst's take.
constexpr uint32_t kRxWakeLeadTicks = kBurstTicks / 4 < 1000 ? kBurstTicks / 4 : 1000;
static_assert(kBurstFrames * kFrameBytes == kernel_profiler::kLinkSyncSlotBytes);
// A receiver reads a frame's round word from the same read as its arrival flag, so both must sit in one aligned 16-byte
// unit. Frames go out as TT-link L1 write packets (ptp_remote_impl.hpp send(): ETH_TXQ_CMD_START_DATA), whose data the
// RX queue writes to L1 in aligned 16-byte units, and a NoC read of L1 reads each such unit atomically
// (tt-isa-documentation EthernetTile/EthernetTxRx.md "Ordering of TT-link writes", NoC/Ordering.md).
static_assert(kLinkSlots % 16 == 0 && kFrameBytes % 16 == 0);
static_assert(remote_ptp::kFrameRoundWord * 4 / 16 == remote_ptp::kFrameAwaitingEchoWord * 4 / 16);

// A NoC transfer keeps the source address's offset within its aligned block (16 B on Blackhole L1, 64 B for DRAM), so
// every local buffer below is 64 B aligned and each transfer lands at the buffer plus the remote address mod 64.
constexpr uint32_t kNocAlign = 64;
constexpr uint32_t kReadBuf = kScratch;  // 256 B: a burst's frame slots, or one word, at its offset
// Diagnostics the host reads when a port records too few rounds: a global block, then one block per port.
// Global words: magic, phase, loops, ports, passes with work, their refclk ticks summed, the longest pass's ticks.
constexpr uint32_t kDiagGlobal = kScratch + 384;  // 8 words
constexpr uint32_t kDiagPorts = kScratch + 416;   // kMaxPorts x 8 words, up to kScratch + 928
enum GlobalWord : uint32_t { kGMagic, kGPhase, kGLoops, kGPorts, kGPasses, kGPassTicks, kGPassMax };
// Each port's landing slots for one pass's reads: 64 B apart, each read landing at its slot plus the address mod 64.
constexpr uint32_t kPortBufs = kScratch + 1024;
enum Slot : uint32_t { kSCtl, kSTxqCmd, kSTxqStatus, kSFrames, kSFifo = 7, kSPopLo, kSPopHi, kSlots };
constexpr uint32_t kSlotBytes = 64;
constexpr uint32_t kPortBufBytes = kSlots * kSlotBytes;  // kSFrames spans 3 slots: 128 B landing at an offset < 64
// Each port's record ring, which the eth relay drains from this tile.
constexpr uint32_t kRings = kScratch + kernel_profiler::kRelaySyncRingsOffset;
static_assert(kPortBufs + kMaxPorts * kPortBufBytes == kRings && kRings % 32 == 0);
enum DiagWord : uint32_t { kMagic, kStart, kPolls, kBursts, kSent, kBusy, kFifoMismatch, kRecords };
constexpr uint32_t kDiagMagic = 0x5E1A0000u;
static_assert(kScratch % kNocAlign == 0);

FORCE_INLINE volatile tt_l1_ptr uint32_t* l1_words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

FORCE_INLINE void diag_bump(uint32_t port, DiagWord word) { l1_words(kDiagPorts + port * 32)[word]++; }

// One active eth tile, reached over this kernel's NoC. read/write make it a bus for ptp_remote_impl.hpp.
struct NocTile {
    uint32_t x = 0, y = 0;
    uint64_t at(uint32_t addr) const { return get_noc_addr(x, y, addr); }
    // Reads `bytes` from `addr` and returns where they landed locally.
    uint32_t read_block(uint32_t addr, uint32_t bytes) {
        const uint32_t dst = kReadBuf + addr % kNocAlign;
        noc_async_read(at(addr), dst, bytes);
        noc_async_read_barrier();
        invalidate_l1_cache();
        return dst;
    }
    uint32_t read(uint32_t addr) { return l1_words(read_block(addr, sizeof(uint32_t)))[0]; }
    // A register write: an inline write on write_at_cmd_buf, static VC NOC_UNICAST_WRITE_VC (ordered_read's pair).
    void write(uint32_t addr, uint32_t value) {
        noc_inline_dw_write<InlineWriteDst::REG>(at(addr), value, 0xF, noc_index, NOC_UNICAST_WRITE_VC);
    }
    void write_l1(uint32_t addr, uint32_t value) { noc_inline_dw_write<InlineWriteDst::L1>(at(addr), value); }
};

// Register reads that must follow this kernel's register writes to the same tile go out of the command buffer and on
// the static VC that those writes use (noc_inline_dw_write<REG>: write_at_cmd_buf, NOC_UNICAST_WRITE_VC). Requests
// from one initiator to one tile on one NoC and one static VC stay in order in transit and at the target NIU, where a
// write is committed before a later read starts and register writes and reads each stay in order (tt-isa-documentation
// NoC/Ordering.md). So a FIFO pop and the next entry's reads, or a send and the TX-busy reads after it, need no write
// barrier between them. Using one command buffer keeps the order even with Blackhole's NIU request FIFOs enabled, which
// order requests only within one initiator.
// noc_inline_dw_write_impl issues on write_at_cmd_buf; a change there would silently split the initiators.
constexpr uint32_t kOrderedBuf = write_at_cmd_buf;
static_assert(noc_mode == DM_DEDICATED_NOC, "ordered_read counts its reads as a dedicated-NoC kernel does");
uint32_t g_self_coordinate = 0;  // this tile's NoC coordinate field, where an ordered read's data returns
FORCE_INLINE void ordered_read(uint64_t src, uint32_t dst, uint32_t bytes) {
    while (!noc_cmd_buf_ready(noc_index, kOrderedBuf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        kOrderedBuf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC));
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_RET_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_RET_ADDR_COORDINATE, g_self_coordinate);
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_TARG_ADDR_LO, static_cast<uint32_t>(src));
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_TARG_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        kOrderedBuf,
        NOC_TARG_ADDR_COORDINATE,
        static_cast<uint32_t>(src >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_AT_LEN_BE, bytes);
    NOC_CMD_BUF_WRITE_REG(noc_index, kOrderedBuf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    noc_reads_num_issued[noc_index] += 1;
}

// link_sync.hpp's StampSum.
struct StampSum {
    uint32_t count = 0;
    uint64_t first = 0;
    uint64_t sum_from_first = 0;
    void reset() {
        count = 0;
        sum_from_first = 0;
    }
    void add(uint64_t stamp) {
        if (count == 0) {
            first = stamp;
        }
        sum_from_first += stamp - first;
        count++;
    }
};

// link_sync.hpp's UpdatePeriod: AICLK cycles per refclk update, from this tile's own clocks (the refclk drives every
// eth tile's PTP block, so the period is the same as on the port's tile).
struct UpdatePeriod {
    static constexpr uint32_t kRemeasureCycles = 1u << 20;
    static constexpr uint32_t kStartMeasureTicks = 1000;
    static constexpr uint32_t kMaxMeasureCycles = 1u << 31;
    uint64_t reference_wall = 0;
    uint32_t cycles_per_update = 0, reference_refclk = 0;
    void start() {
        const eth_ptp::ClocksLo first = eth_ptp::await_refclk_update();
        while (eth_ptp::kRefclkLo.read() - first.refclk < kStartMeasureTicks) {
        }
        const eth_ptp::ClocksLo edge = eth_ptp::await_refclk_update();
        cycles_per_update = measure(edge.wall - first.wall, edge.refclk - first.refclk);
        take_reference();
    }
    void remeasure_if_due() {
        if (eth_ptp::kWallClockLo.read() - static_cast<uint32_t>(reference_wall) >= kRemeasureCycles) {
            const uint64_t prev_wall = reference_wall;
            const uint32_t prev_refclk = reference_refclk;
            take_reference();
            if (reference_wall - prev_wall < kMaxMeasureCycles) {
                cycles_per_update = measure(reference_wall - prev_wall, reference_refclk - prev_refclk);
            }
        }
    }

private:
    static uint32_t measure(uint32_t cycles, uint32_t refclk_ticks) {
        const uint32_t updates = refclk_ticks / eth_ptp::kRefclkTicksPerUpdate;
        return (cycles + updates / 2) / updates;
    }
    void take_reference() {
        const eth_ptp::Instant now = eth_ptp::read_instant();
        reference_wall = now.wall;
        reference_refclk = static_cast<uint32_t>(now.refclk);
    }
};

UpdatePeriod g_period;
uint32_t g_random_state = 1;
uint32_t g_pass_start = 0;  // this pass's phase A, in refclk ticks

FORCE_INLINE uint32_t refclk_lo() { return eth_ptp::kRefclkLo.read(); }

enum class Pending : uint8_t { None, TxTake, RxTake };

struct Port {
    NocTile tile;
    uint32_t index = 0;
    uint32_t control_vector = 0;
    bool transmitter = false;
    bool stopped = false;
    bool serving = false;  // its PTP timer restarted cleanly, its stamp rule and header are installed
    uint32_t round = 0, ring_tail = 0;
    StampSum egress, ingress;
    uint32_t select_before = 0, no_match_before = 0;
    uint32_t next_poll_refclk = 0;
    // Transmitter
    uint32_t next_burst_refclk = 0, frames_to_send = 0, round_bursts_sent = 0;
    // Receiver
    uint32_t frames_taken = 0, frames_echoed = 0;
    uint32_t last_arrival_refclk = 0;  // the start of the pass whose reads saw the last burst's first frame
    bool arrival_seen = false;
    // This pass
    Pending pending = Pending::None;  // a step that needs reads issued in the next pass's phase A
    bool taking = false;              // B2 pops this port's FIFO
    bool send_frame = false;          // B2 sends this port's ready frames
    bool closes_round = false;        // transmitter: B3 records the round this pass's take closed
    bool frames_read = false;  // phase A read the frames block (transmitter: echo flags; receiver: arrival flags)
    uint64_t egress_ns[kBurstFrames] = {};

    static constexpr uint32_t frame_addr(uint32_t slot) { return kLinkSlots + slot * kFrameBytes; }
    uint32_t cv_addr(uint32_t word) const { return control_vector + word * sizeof(uint32_t); }
    void cv_write(uint32_t word, uint32_t value) { tile.write_l1(cv_addr(word), value); }

    // A pass's reads: each lands in this port's slot `slot` at the address's offset mod 64.
    uint32_t land(Slot slot, uint32_t addr) const {
        return kPortBufs + index * kPortBufBytes + slot * kSlotBytes + addr % kNocAlign;
    }
    void issue(Slot slot, uint32_t addr, uint32_t bytes) { noc_async_read(tile.at(addr), land(slot, addr), bytes); }
    // A register read ordered after this kernel's earlier register writes to the tile (ordered_read).
    void issue_reg(Slot slot, uint32_t addr) { ordered_read(tile.at(addr), land(slot, addr), sizeof(uint32_t)); }
    uint32_t got(Slot slot, uint32_t addr) const { return l1_words(land(slot, addr))[0]; }
    uint32_t txq(uint32_t offset) const { return remote_ptp::impl::txq_addr(offset); }

    // PortBase::start, on the port's tile.
    void start() {
        cv_write(kernel_profiler::SPSC_LINK_SYNC_TAIL, ring_tail);
        // Diag kStart: 0x100, the last attempt's acked (1), landed (2), time_late (4) and tick_increment_late (8) bits,
        // and the attempts made from bit 12.
        uint32_t attempts = 0;
        for (; attempts < kRestartAttempts && !serving; attempts++) {
            const auto restart = remote_ptp::impl::restart_ptp_timer(tile, kRestartLeadTicks, 1u << 20);
            serving = restart.acked && restart.landed && !restart.time_late && !restart.tick_increment_late;
            l1_words(kDiagPorts + index * 32)[kStart] =
                0x100u | (restart.acked ? 1u : 0u) | (restart.landed ? 2u : 0u) | (restart.time_late ? 4u : 0u) |
                (restart.tick_increment_late ? 8u : 0u) | ((attempts + 1) << 12);
        }
        if (!serving) {
            noc_async_write_barrier();
            return;  // the port only answers Stop (act)
        }
        no_match_before = remote_ptp::impl::install_rule(tile, remote_ptp::kDestination);
        select_before = remote_ptp::impl::install_header(tile, remote_ptp::kDestination);
        remote_ptp::impl::arm_in_frame(tile);
        noc_async_write_barrier();
        if (transmitter) {
            next_burst_refclk = refclk_lo() + kBurstTicks;
        }
    }
    // PortBase::stop.
    void stop() {
        if (serving) {
            remote_ptp::impl::disarm(tile);
            remote_ptp::impl::uninstall_header(tile, select_before);
            remote_ptp::impl::uninstall_rule(tile, no_match_before);
        }
        noc_async_write_barrier();  // a transmitter's last ring tail (B3) lands before DONE
        cv_write(kernel_profiler::SPSC_LINK_SYNC_DONE, kernel_profiler::kResidentDoneWord);
        noc_async_write_barrier();
        stopped = true;
    }

    // PortBase::record: one role's sum to the port's ring in this tile, then its tail in the port tile's control
    // vector. The eth relay reads the record after it sees the tail, so the record's stores must reach L1 before the
    // tail's write leaves: Blackhole stores can reach SRAM out of order with the NoC command that follows
    // (relay_common.hpp staged_store_fence), and a bare fence orders both. Nothing waits on the tail's write here: a
    // receiver records in B1, whose barrier covers it; a transmitter records in B3, covered by the next pass's B1 or by
    // stop()'s barrier before DONE.
    void record(const StampSum& sum, SyncRole role) {
        const uint32_t ring_slot = ring_tail % kernel_profiler::kLinkSyncRingRecords;
        const uint32_t src =
            kRings + index * kernel_profiler::kRelaySyncRingBytes + ring_slot * sizeof(kernel_profiler::SyncRecord);
        volatile tt_l1_ptr uint32_t* words = l1_words(src);
        for (uint32_t w = 0; w < kernel_profiler::kSyncRecordWords; w++) {
            words[w] = 0;
        }
        auto& slot = *reinterpret_cast<volatile tt_l1_ptr kernel_profiler::SyncLinkRecord*>(src);
        const_cast<kernel_profiler::SyncLinkRecord&>(slot).meta =
            kernel_profiler::SyncMeta{.role = role, .kind = kernel_profiler::SyncKind::Link};
        slot.round = round;
        slot.first_ns = sum.first;
        slot.sum_from_first_ns = sum.sum_from_first;
        slot.count = sum.count;
        asm volatile("fence" ::: "memory");
        cv_write(kernel_profiler::SPSC_LINK_SYNC_TAIL, ++ring_tail);
        diag_bump(index, kRecords);
    }
    // The ring head comes from this pass's phase A, read with the ctl word: the eth relay only moves it forward, so a
    // value read earlier in the pass can only make the ring look fuller than it is.
    void close_round(SyncRole egress_role, SyncRole ingress_role) {
        if (egress.count != 0 &&
            ring_tail - got(kSCtl, cv_addr(kernel_profiler::SPSC_LINK_SYNC_HEAD)) <=
                kernel_profiler::kLinkSyncRingRecords - kernel_profiler::kLinkSyncRecordsPerRound) {
            record(egress, egress_role);
            record(ingress, ingress_role);
        }
    }
    void open_round(uint32_t next, SyncRole egress_role, SyncRole ingress_role) {
        close_round(egress_role, ingress_role);
        round = next;
        egress.reset();
        ingress.reset();
    }

    bool tx_due() const { return frames_to_send != 0 || next_burst_refclk - refclk_lo() > kMaxLeadTicks; }
    // A word of the frames block read in phase A: the block lands at land(kSFrames, frame_addr(0)).
    uint32_t frames_word(uint32_t frame, uint32_t word) const {
        return l1_words(land(kSFrames, frame_addr(0)))[frame * remote_ptp::kFrameWords + word];
    }

    // Phase A: this pass's reads.
    void issue_reads() {
        frames_read = false;
        // The ctl word and the ring head (close_round) in one read: they are adjacent words of one aligned 8 bytes.
        static_assert(kernel_profiler::SPSC_LINK_SYNC_CTL == kernel_profiler::SPSC_LINK_SYNC_HEAD + 1);
        static_assert(kernel_profiler::SPSC_LINK_SYNC_HEAD % 2 == 0);
        issue(kSCtl, cv_addr(kernel_profiler::SPSC_LINK_SYNC_HEAD), 2 * sizeof(uint32_t));
        if (!serving) {
            return;
        }
        const auto issue_take = [&] {
            issue_reg(kSFifo, eth_ptp::kRxStampStatus.addr);
            issue(kSFrames, frame_addr(0), kBurstFrames * kFrameBytes);
        };
        if (transmitter) {
            if (pending == Pending::TxTake) {
                issue_take();
                issue_txq();  // the burst's frames go out in this pass's B2
            } else if (frames_to_send != 0) {
                issue_txq();
            } else if (tx_due()) {
                issue(kSFrames, frame_addr(0), kBurstFrames * kFrameBytes);  // the echo flags
                frames_read = true;
            }
            return;
        }
        // The frames block carries every frame's arrival flag, and in the flag's 16-byte unit its round word. A flag
        // guards its frame's stamps, which are read in a later pass (RxTake).
        if (pending == Pending::RxTake) {
            issue_take();
            frames_read = true;
        } else if (frames_echoed == frames_taken) {
            issue(kSFrames, frame_addr(0), kBurstFrames * kFrameBytes);
            frames_read = true;
        }
        issue_txq();
    }
    // eth_txq_is_busy on Blackhole reads the command register before the status (BH-55); the two reads go out in that
    // order to the same tile. Only the delay matters: Blackhole always reads the command register as zero. Issued in
    // phase A, and again by B2 between its sub-rounds.
    void issue_txq() {
        issue_reg(kSTxqCmd, txq(ETH_TXQ_CMD));
        issue_reg(kSTxqStatus, txq(ETH_TXQ_STATUS));
    }
    bool txq_busy_seen() const {
        return ((got(kSTxqStatus, txq(ETH_TXQ_STATUS)) >> ETH_TXQ_STATUS_CMD_ONGOING_BIT) & 1u) != 0;
    }

    // B1, a pending take (PortBase::take_burst): whether B2 can pop this port's FIFO, and the burst's egress stamps
    // from the frames read in phase A. The pops come after this pass's sends, which is safe because the FIFO's head
    // holds this burst's entries: the status read in phase A saw exactly four, and any frame that answers this pass's
    // sends is stamped behind them, at most four more (the FIFO holds 16). A receiver's next burst cannot even start
    // before the transmitter has seen this pass's echo of frame 3.
    void start_take() {
        diag_bump(index, kBursts);
        const auto status = __builtin_bit_cast(eth_ptp::RxStampStatus, got(kSFifo, eth_ptp::kRxStampStatus.addr));
        static_assert(sizeof(eth_ptp::RxStampStatus) == sizeof(uint32_t));
        if (status.entries != kBurstFrames) {
            remote_ptp::impl::fifo_flush(tile);
            diag_bump(index, kFifoMismatch);
            return;
        }
        for (uint32_t i = 0; i < kBurstFrames; i++) {
            uint32_t frame[remote_ptp::kFrameWords];
            for (uint32_t w = 0; w < remote_ptp::kFrameWords; w++) {
                frame[w] = frames_word(i, w);
            }
            egress_ns[i] = remote_ptp::impl::frame_stamp_ns(frame);
        }
        taking = true;
    }
    // B2, one FIFO entry: issue its time words' reads, then (after the barrier) add it and pop it (rx_stamp_fifo::pop).
    // The previous entry's pop writes and these reads go out in that order on one command buffer and VC (ordered_read),
    // so the pop takes effect before these reads start.
    void issue_pop() {
        issue_reg(kSPopLo, eth_ptp::kRxStampTimeLo.addr);
        issue_reg(kSPopHi, eth_ptp::kRxStampTimeHi.addr);
    }
    void finish_pop(uint32_t entry) {
        egress.add(egress_ns[entry]);
        ingress.add(eth_ptp::join_words(
            got(kSPopHi, eth_ptp::kRxStampTimeHi.addr), got(kSPopLo, eth_ptp::kRxStampTimeLo.addr)));
        remote_ptp::impl::write_as(tile, eth_ptp::kRxStampCommand, eth_ptp::RxStampCommand{.pop = 1});
        remote_ptp::impl::write_as(tile, eth_ptp::kRxStampCommand, eth_ptp::RxStampCommand{});
    }

    // B1: act on this pass's reads.
    void act() {
        diag_bump(index, kPolls);
        send_frame = false;
        taking = false;
        if (static_cast<LinkSyncCtl>(got(kSCtl, cv_addr(kernel_profiler::SPSC_LINK_SYNC_CTL))) == LinkSyncCtl::Stop) {
            stop();
            return;
        }
        if (!serving) {
            next_poll_refclk = refclk_lo() + kBurstTicks;  // nothing to do until Stop
            return;
        }
        if (pending == Pending::TxTake || pending == Pending::RxTake) {
            start_take();
        }
        if (transmitter) {
            tx_act();
        } else {
            rx_act();
        }
        // Due again at the next pass, except a transmitter waiting for its next burst's time and an idle receiver,
        // which sleeps until shortly before the next burst is due. Pacing every step of a burst by a poll interval
        // (kBurstTicks / 16, about 2 us at 1 ms rounds) kept rounds at 1.29 ms. Polling idle receivers every pass cost
        // a link-bound Galaxy ring 1.2% throughput: the reads reach the router's tile.
        if (transmitter) {
            next_poll_refclk = pending == Pending::None && !tx_due() ? next_burst_refclk : refclk_lo();
        } else if (arrival_seen && pending == Pending::None && frames_taken == 0 && frames_echoed == 0) {
            // Due at once if the wake time has passed: a value kept from long ago could otherwise wrap ahead of now.
            const uint32_t now = refclk_lo();
            const uint32_t wake = last_arrival_refclk + kBurstTicks - kRxWakeLeadTicks;
            next_poll_refclk = wake - now <= kBurstTicks ? wake : now;
        } else {
            next_poll_refclk = refclk_lo();
        }
    }
    // TransmitterPort.
    void tx_act() {
        const bool run =
            static_cast<LinkSyncCtl>(got(kSCtl, cv_addr(kernel_profiler::SPSC_LINK_SYNC_CTL))) == LinkSyncCtl::Run;
        if (pending == Pending::TxTake) {
            pending = Pending::None;
            // TransmitterPort::burst. Its take_burst (start_take) pops the FIFO in B2, after this burst's sends, so a
            // burst that opens a round carries the new round's number now and B3 records the round the take closed.
            const uint32_t now = refclk_lo();
            closes_round = round_bursts_sent == 0;
            const uint32_t burst_round = closes_round ? round + 1 : round;
            if (++round_bursts_sent == kBurstsPerRound) {
                round_bursts_sent = 0;
            }
            for (uint32_t i = 0; i < kBurstFrames; i++) {
                tile.write_l1(frame_addr(i) + remote_ptp::kFrameRoundWord * 4, burst_round);
                tile.write_l1(frame_addr(i) + remote_ptp::kFrameAwaitingEchoWord * 4, 1);
            }
            frames_to_send = kBurstFrames;
            next_burst_refclk += kBurstTicks;
            if (next_burst_refclk - now > kMaxLeadTicks) {
                next_burst_refclk = now;
            }
            send_frame = true;  // B2 sends the frames after this pass's write barrier lands their round and flag words
            return;
        }
        if (frames_to_send != 0) {
            send_frame = true;
            return;
        }
        if (!frames_read) {
            return;  // not due when phase A ran; the next pass reads the flags
        }
        if (!run) {
            round_bursts_sent = 0;
            next_burst_refclk = refclk_lo() + kBurstTicks;
            return;
        }
        for (uint32_t i = 0; i < kBurstFrames; i++) {
            if (frames_word(i, remote_ptp::kFrameAwaitingEchoWord) != 0) {
                return;  // not echoed yet
            }
        }
        pending = Pending::TxTake;  // the stamps are read in the next pass, after these flags
    }
    // ReceiverPort.
    void rx_act() {
        if (pending == Pending::RxTake) {
            pending = Pending::None;  // B2 pops its stamps, after this pass's echo of the frame
            take_frame();
        }
        // Every frame that has landed, in order; frame 3 waits a pass for its stamps. Frame 0's round word is read with
        // its flag, from the same 16-byte unit.
        while (frames_read && pending == Pending::None && frames_taken < kBurstFrames &&
               frames_word(frames_taken, remote_ptp::kFrameAwaitingEchoWord) != 0) {
            if (frames_taken == 0) {
                const uint32_t taken_round = frames_word(0, remote_ptp::kFrameRoundWord);
                if (taken_round != round) {
                    open_round(taken_round, SyncRole::ForwardEgress, SyncRole::ForwardIngress);
                }
                last_arrival_refclk = g_pass_start;
                arrival_seen = true;
            }
            if (frames_taken == kBurstFrames - 1) {
                pending = Pending::RxTake;
            } else {
                take_frame();
            }
        }
        send_frame = frames_echoed != frames_taken;
    }
    // ReceiverPort::take's last step: the frame's flag cleared (B1's write barrier lands it before B2's echo).
    void take_frame() {
        tile.write_l1(frame_addr(frames_taken) + remote_ptp::kFrameAwaitingEchoWord * 4, 0);
        frames_taken++;
    }
    bool frames_ready() const { return transmitter ? frames_to_send != 0 : frames_echoed != frames_taken; }
    // One B2 sub-round: PortBase::send_dithered for this port's next ready frame (the transmitter's burst, or the
    // receiver's next taken frame not yet echoed), against the TX queue's busy bit read before this sub-round (phase A
    // for the first, B2's reissued reads after that). Returns whether the port has another frame for the next
    // sub-round. A busy queue leaves the rest for the next pass.
    bool send_one() {
        if (!frames_ready()) {
            return false;
        }
        g_period.remeasure_if_due();
        const uint32_t cycles = eth_clock::draw(g_random_state, g_period.cycles_per_update);
        const uint32_t start = eth_ptp::kWallClockLo.read();
        while (eth_ptp::kWallClockLo.read() - start < cycles) {
        }
        if (txq_busy_seen()) {
            diag_bump(index, kBusy);
            return false;
        }
        const uint32_t slot = transmitter ? kBurstFrames - frames_to_send : frames_echoed;
        remote_ptp::impl::send(tile, frame_addr(slot), kFrameBytes);
        diag_bump(index, kSent);
        if (transmitter) {
            frames_to_send--;
        } else if (++frames_echoed == kBurstFrames) {
            frames_taken = 0;
            frames_echoed = 0;
            return false;
        }
        return frames_ready();
    }
    // B3: TransmitterPort::burst's open_round, for a burst that opened a round, once B2 has added its take's stamps to
    // the round the take closed. Until here `round` is the closing round, one behind the round word the burst carries.
    void close_taken_round() {
        if (closes_round) {
            closes_round = false;
            open_round(round + 1, SyncRole::ReturnEgress, SyncRole::ReturnIngress);
        }
    }
};

Port g_ports[kMaxPorts];

}  // namespace

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    ASSERT(count <= kMaxPorts);
    g_self_coordinate = static_cast<uint32_t>(NOC_XY_ADDR(my_x[noc_index], my_y[noc_index], 0) >> NOC_ADDR_COORD_SHIFT);
    for (uint32_t w = 0; w < (kDiagPorts + kMaxPorts * 32 - kDiagGlobal) / 4; w++) {
        l1_words(kDiagGlobal)[w] = 0;
    }
    volatile tt_l1_ptr uint32_t* global = l1_words(kDiagGlobal);
    global[kGMagic] = kDiagMagic;
    global[kGPorts] = count;
    for (uint32_t i = 0; i < count && i < kMaxPorts; i++) {
        const auto xy = kernel_profiler::word_as<kernel_profiler::NocXy>(get_arg_val<uint32_t>(1 + 3 * i));
        g_ports[i].tile = NocTile{.x = xy.x, .y = xy.y};
        g_ports[i].index = i;
        l1_words(kDiagPorts + i * 32)[kMagic] = kDiagMagic | (xy.x << 8) | xy.y;
        g_ports[i].control_vector = get_arg_val<uint32_t>(2 + 3 * i);
        g_ports[i].transmitter = get_arg_val<uint32_t>(3 + 3 * i) != 0;
    }
    global[kGPhase] = 1;  // measuring the update period
    g_period.start();
    g_random_state = eth_ptp::kWallClockLo.read() | 1u;
    global[kGPhase] = 2;  // starting ports
    for (uint32_t i = 0; i < count && i < kMaxPorts; i++) {
        g_ports[i].start();
        g_ports[i].next_poll_refclk = refclk_lo();
    }
    global[kGPhase] = 3;  // serving
    uint32_t running = count;
    uint8_t due[kMaxPorts];
    while (running != 0) {
        global[kGLoops]++;
        // Phase A: every due port's reads at once.
        const uint32_t pass_start = refclk_lo();
        g_pass_start = pass_start;
        uint32_t n = 0;
        for (uint32_t i = 0; i < count && i < kMaxPorts; i++) {
            Port& port = g_ports[i];
            if (port.stopped || port.next_poll_refclk - refclk_lo() <= kMaxLeadTicks) {
                continue;
            }
            due[n++] = static_cast<uint8_t>(i);
            port.issue_reads();
        }
        if (n == 0) {
            continue;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        // B1: act, which checks each pending take's FIFO; one barrier lands every port's L1 writes before B2 sends from
        // those frames.
        for (uint32_t k = 0; k < n; k++) {
            g_ports[due[k]].act();
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < n; k++) {
            if (g_ports[due[k]].stopped) {
                running--;
            }
        }
        // B2: sends and FIFO pops, in up to four sub-rounds across the ports. In sub-round `sub`, every ready port
        // sends one frame (against the TX-busy reads before it) and every taking port issues the reads of FIFO entry
        // `sub`; the TX-busy reads of every port with another frame follow, and one read barrier waits on all of them.
        // Each port's reads follow its earlier register writes (the send, the previous entry's pop) in order on the NoC
        // (ordered_read), so no write barrier sits between them.
        for (uint32_t sub = 0; sub < kBurstFrames; sub++) {
            bool waiting = false;
            for (uint32_t k = 0; k < n; k++) {
                Port& port = g_ports[due[k]];
                if (port.send_frame) {
                    port.send_frame = port.send_one();
                }
                if (port.taking) {
                    port.issue_pop();
                    waiting = true;
                }
                if (port.send_frame) {
                    port.issue_txq();
                    waiting = true;
                }
            }
            if (!waiting) {
                break;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t k = 0; k < n; k++) {
                if (g_ports[due[k]].taking) {
                    g_ports[due[k]].finish_pop(sub);
                }
            }
        }
        // B3: a transmitter whose burst opened a round records the round its take closed.
        for (uint32_t k = 0; k < n; k++) {
            g_ports[due[k]].close_taken_round();
        }
        const uint32_t ticks = refclk_lo() - pass_start;
        global[kGPasses]++;
        global[kGPassTicks] += ticks;
        if (ticks > global[kGPassMax]) {
            global[kGPassMax] = ticks;
        }
    }
    // The atomic command buffer's return address, as noc_init left it: idle ERISC firmware sets it only at boot, and
    // ordered_read pointed it at a landing slot. Atomics on this buffer rely on it.
    while (!noc_cmd_buf_ready(noc_index, kOrderedBuf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        kOrderedBuf,
        NOC_RET_ADDR_LO,
        static_cast<uint32_t>(NOC_XY_ADDR(my_x[noc_index], my_y[noc_index], MEM_NOC_ATOMIC_RET_VAL_ADDR)));
    global[kGPhase] = 4;  // done
}

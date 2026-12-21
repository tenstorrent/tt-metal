// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The link clock-sync port's register sequences (internal/ethernet/eth_ptp.hpp, the streaming profiler's
// kernels/link_sync.hpp) as templates over a bus: any type with uint32_t read(uint32_t addr) and
// void write(uint32_t addr, uint32_t value) for one Ethernet tile. relay_link_sync.cpp instantiates it with a NoC bus;
// a host tool can instantiate it with PCIe/NoC access through UMD or Metal.
// Every address and bit layout comes from eth_ptp.hpp. Each sequence keeps the order of writes of the eth_ptp.hpp
// function it mirrors, named in the comment above it.

#pragma once

#ifndef ARCH_BLACKHOLE
#define ARCH_BLACKHOLE
#endif
#include <cstddef>

#include "internal/ethernet/eth_ptp.hpp"

#include "ptp_remote_types.hpp"

namespace remote_ptp::impl {

template <typename B, typename T>
T read_as(B& bus, eth_ptp::Reg<T> reg) {
    return __builtin_bit_cast(T, bus.read(reg.addr));
}
template <typename B, typename T>
void write_as(B& bus, eth_ptp::Reg<T> reg, T value) {
    bus.write(reg.addr, eth_ptp::word_of(value));
}
// Used by install_rule/uninstall_rule before its definition below.
template <typename B>
void fifo_flush(B& bus);

inline uint32_t txq_addr(uint32_t offset) { return ETH_TXQ0_REGS_START + kQueue * ETH_TXQ_REGS_SIZE + offset; }
inline uint32_t header_field(uint32_t row, uint32_t offset) {
    return ETH_TXPKT_CFG_REGS_START + row * ETH_TXPKT_CFG_REGS_SIZE + offset;
}

template <typename B>
Read64 read64(B& bus, eth_ptp::Reg<> lo_reg, eth_ptp::Reg<> hi_reg) {
    for (uint32_t retries = 0;; retries++) {
        const uint32_t lo1 = bus.read(lo_reg.addr);
        const uint32_t hi1 = bus.read(hi_reg.addr);
        const uint32_t lo2 = bus.read(lo_reg.addr);
        const uint32_t hi2 = bus.read(hi_reg.addr);
        if ((hi1 == hi2 && lo2 >= lo1) || retries == 100) {
            return {eth_ptp::join_words(hi1, lo1), retries};
        }
    }
}

// TxHeaderRow::install copies these fields from the queue's current packet row.
constexpr uint32_t kCopiedHeaderFields[] = {
    ETH_TXPKT_CFG_INSERT_CTL,
    ETH_TXPKT_CFG_CUSTOM_HDR,
    ETH_TXPKT_CFG_MAC_SA_LO,
    ETH_TXPKT_CFG_MAC_SA_HI,
    ETH_TXPKT_CFG_ETHERTYPE,
    ETH_TXPKT_CFG_VLAN1,
    ETH_TXPKT_CFG_VLAN2};

// RxStampRule::write_tcam_row.
template <typename B>
void write_tcam_row(B& bus, const eth_ptp::RxTcamNonIpPattern& pattern, bool mask) {
    write_as(bus, eth_ptp::kRxTcamTupleTypeWrite, eth_ptp::RxTcamTupleType::NonIp);
    write_as(bus, eth_ptp::kRxTcamEthertypeWrite, pattern.ethertype);
    write_as(bus, eth_ptp::kRxTcamPriorityWrite, pattern.priority);
    for (uint32_t word = 0; word < 4; word++) {
        bus.write(eth_ptp::rx_tcam_source_write(word).addr, pattern.source[word]);
        bus.write(eth_ptp::rx_tcam_destination_write(word).addr, pattern.destination[word]);
    }
    write_as(bus, eth_ptp::kRxTcamNonIpAddrFlagsWrite, pattern.addr_flags);
    write_as(
        bus,
        eth_ptp::kRxTcamUpdate,
        eth_ptp::RxTcamUpdate{
            .row = kTcamRow,
            .mask = mask,
            .write = 1,
            .non_ip = 1,
            .update_destination = 1,
            .update_source = 1,
            .update_tuple_type = 1,
            .update_ethertype = 1,
            .update_l2_priority = 1,
            .go = 1});
}

// RxStampRule::write_flow.
template <typename B>
void write_flow(B& bus, eth_ptp::RxFlowActions actions, uint32_t label) {
    write_as(bus, eth_ptp::kRxFlowTableActions, actions);
    bus.write(eth_ptp::kRxFlowTableVlan.addr, 0);
    write_as(bus, eth_ptp::kRxFlowTableLabel, eth_ptp::RxFlowTableLabel{.label = label});
    bus.write(eth_ptp::kRxFlowTableSoftwareMetadata.addr, 0);
    write_as(bus, eth_ptp::kRxFlowTableUpdate, eth_ptp::RxFlowTableUpdate{.row = kTcamRow, .write = 1, .go = 1});
}

static_assert(kTcamRow < eth_ptp::kRxTcamRows && kLabel < 32);
static_assert(kHeaderRow >= NUM_ETH_QUEUES && kHeaderRow < eth_ptp::kTxHeaderRows && kQueue < NUM_ETH_QUEUES);
static_assert(kNsPerRefclkTick == eth_ptp::kNsPerRefclkTick);
static_assert(sizeof(eth_ptp::FrameStampSlot) == 16 && kFrameRoundWord == sizeof(eth_ptp::FrameStampSlot) / 4);

template <typename B>
Read64 read_refclk(B& bus) {
    return read64(bus, eth_ptp::kRefclkLo, eth_ptp::kRefclkHi);
}
template <typename B>
Read64 read_ptp_ns(B& bus) {
    return read64(bus, eth_ptp::kPtpNsLo, eth_ptp::kPtpNsHi);
}

inline void split_ns(uint64_t ns, uint32_t& seconds, uint32_t& nanoseconds) {
    seconds = 0;
    uint64_t chunk = uint64_t{1'000'000'000} << 31;
    for (uint32_t bit = 1u << 31; bit != 0; bit >>= 1, chunk >>= 1) {
        if (ns >= chunk) {
            ns -= chunk;
            seconds |= bit;
        }
    }
    nanoseconds = static_cast<uint32_t>(ns);
}

// restart_ptp_timer.
template <typename B>
Restart restart_ptp_timer(B& bus, uint32_t lead_ticks, uint32_t max_polls) {
    Restart out;
    write_as(bus, eth_ptp::kPtpTimerCtrl, eth_ptp::PtpTimerCtrl{.enable = 1});
    out.restart_at = read_refclk(bus).value + lead_ticks;
    const uint64_t landed_at = out.restart_at + 1;
    uint32_t seconds = 0, nanoseconds = 0;
    split_ns(landed_at * kNsPerRefclkTick, seconds, nanoseconds);
    bus.write(eth_ptp::kPtpFutureRefclkLo.addr, static_cast<uint32_t>(out.restart_at));
    bus.write(eth_ptp::kPtpFutureRefclkHi.addr, static_cast<uint32_t>(out.restart_at >> 32));
    write_as(
        bus,
        eth_ptp::kPtpFutureTickIncrement,
        eth_ptp::PtpTickIncrement{.ns_fixed_point = kNsPerRefclkTick << eth_ptp::kPtpTickIncrementFractionBits});
    bus.write(eth_ptp::kPtpFutureTimeNs.addr, nanoseconds);
    bus.write(eth_ptp::kPtpFutureTimeSeconds.addr, seconds);
    write_as(bus, eth_ptp::kPtpUpdateTickIncrement, eth_ptp::PtpUpdateRequest{.request = 1});
    write_as(bus, eth_ptp::kPtpUpdateTime, eth_ptp::PtpUpdateRequest{.request = 1});
    eth_ptp::PtpUpdateStatus status{};
    for (; out.status_polls < max_polls; out.status_polls++) {
        status = read_as(bus, eth_ptp::kPtpUpdateStatus);
        if (status.tick_increment_ack && status.time_ack) {
            out.acked = true;
            break;
        }
    }
    out.tick_increment_late = status.tick_increment_late;
    out.time_late = status.time_late;
    write_as(bus, eth_ptp::kPtpUpdateTickIncrement, eth_ptp::PtpUpdateRequest{});
    write_as(bus, eth_ptp::kPtpUpdateTime, eth_ptp::PtpUpdateRequest{});
    for (uint32_t polls = 0; polls < max_polls; polls++) {
        if (read_refclk(bus).value > landed_at) {
            out.landed = true;
            break;
        }
    }
    return out;
}

// TxHeaderRow::install.
template <typename B>
uint32_t install_header(B& bus, uint64_t destination) {
    const auto select_reg = eth_ptp::txq_header_select(kQueue);
    const auto before = read_as(bus, select_reg);
    for (const uint32_t offset : kCopiedHeaderFields) {
        bus.write(header_field(kHeaderRow, offset), bus.read(header_field(before.packet, offset)));
    }
    bus.write(header_field(kHeaderRow, ETH_TXPKT_CFG_MAC_DA_LO), static_cast<uint32_t>(destination));
    bus.write(header_field(kHeaderRow, ETH_TXPKT_CFG_MAC_DA_HI), static_cast<uint32_t>(destination >> 32));
    write_as(
        bus, select_reg, eth_ptp::TxqHeaderSelect{.raw = kHeaderRow, .reg_write = kHeaderRow, .packet = kHeaderRow});
    return eth_ptp::word_of(before);
}
// TxHeaderRow::uninstall.
template <typename B>
void uninstall_header(B& bus, uint32_t select_before) {
    bus.write(eth_ptp::txq_header_select(kQueue).addr, select_before);
}
template <typename B>
uint32_t header_select(B& bus) {
    return bus.read(eth_ptp::txq_header_select(kQueue).addr);
}
template <typename B>
uint64_t header_destination(B& bus, uint32_t row) {
    return eth_ptp::join_words(
        bus.read(header_field(row, ETH_TXPKT_CFG_MAC_DA_HI)), bus.read(header_field(row, ETH_TXPKT_CFG_MAC_DA_LO)));
}

// RxStampRule::install.
template <typename B>
uint32_t install_rule(B& bus, uint64_t destination) {
    const eth_ptp::RxTcamNonIpMatch match = eth_ptp::rx_tcam_match_destination(destination);
    const auto no_match_before = read_as(bus, eth_ptp::kRxNoMatchActions);
    auto actions = no_match_before;
    actions.record_rx_time = 0;
    write_as(bus, eth_ptp::kRxNoMatchActions, actions);
    fifo_flush(bus);
    write_tcam_row(bus, match.values, false);
    write_tcam_row(bus, match.mask, true);
    write_as(
        bus,
        eth_ptp::rx_tcam_row_mapping(kTcamRow),
        eth_ptp::RxTcamRowMapping{.priority = eth_ptp::kRxTcamTopPriority, .flow_table_row = kTcamRow});
    actions.record_rx_time = 1;
    write_flow(bus, actions, kLabel);
    write_as(
        bus, eth_ptp::kRxTcamRowUpdate, eth_ptp::RxTcamRowUpdate{.row = kTcamRow, .enable = 1, .write = 1, .go = 1});
    return eth_ptp::word_of(no_match_before);
}
// RxStampRule::uninstall.
template <typename B>
void uninstall_rule(B& bus, uint32_t no_match_before) {
    write_as(bus, eth_ptp::kRxTcamRowUpdate, eth_ptp::RxTcamRowUpdate{.row = kTcamRow, .write = 1, .go = 1});
    write_flow(bus, {}, 0);
    fifo_flush(bus);
    bus.write(eth_ptp::kRxNoMatchActions.addr, no_match_before);
}
template <typename B>
uint32_t no_match_actions(B& bus) {
    return bus.read(eth_ptp::kRxNoMatchActions.addr);
}

// txq_arm_in_frame and txq_disarm.
template <typename B>
void arm_in_frame(B& bus) {
    write_as(
        bus,
        eth_ptp::txq_stamp_control(kQueue),
        eth_ptp::TxqStampControl{
            .mode = eth_ptp::StampMode::OneStepInFrame, .in_frame_offset = eth_ptp::kFrameStampOffsetSetting});
}
template <typename B>
void disarm(B& bus) {
    write_as(bus, eth_ptp::txq_stamp_control(kQueue), eth_ptp::TxqStampControl{.mode = eth_ptp::StampMode::None});
}
template <typename B>
uint32_t stamp_control(B& bus) {
    return bus.read(eth_ptp::txq_stamp_control(kQueue).addr);
}
template <typename B>
void set_stamp_control(B& bus, uint32_t word) {
    bus.write(eth_ptp::txq_stamp_control(kQueue).addr, word);
}
template <typename B>
uint32_t ptp_timer_ctrl(B& bus) {
    return bus.read(eth_ptp::kPtpTimerCtrl.addr);
}

// eth_txq_is_busy on Blackhole: a read of the command register first (BH-55), then the status bit.
template <typename B>
bool txq_busy(B& bus) {
    (void)bus.read(txq_addr(ETH_TXQ_CMD));
    return ((bus.read(txq_addr(ETH_TXQ_STATUS)) >> ETH_TXQ_STATUS_CMD_ONGOING_BIT) & 1u) != 0;
}
// eth_send_packet_without_txq_busy_check.
template <typename B>
void send(B& bus, uint32_t addr, uint32_t bytes) {
    bus.write(txq_addr(ETH_TXQ_TRANSFER_START_ADDR), addr);
    bus.write(txq_addr(ETH_TXQ_DEST_ADDR), addr);
    bus.write(txq_addr(ETH_TXQ_TRANSFER_SIZE_BYTES), bytes);
    bus.write(txq_addr(ETH_TXQ_CMD), ETH_TXQ_CMD_START_DATA);
}
template <typename B>
uint32_t txq_register(B& bus, uint32_t offset) {
    return bus.read(txq_addr(offset));
}
template <typename B>
uint32_t txq_words_sent(B& bus, uint32_t queue) {
    return bus.read(eth_ptp::txq_word_count(queue).addr);
}

template <typename B>
FifoStatus fifo_status(B& bus) {
    const auto status = read_as(bus, eth_ptp::kRxStampStatus);
    return {status.entries, status.full != 0, status.empty != 0};
}
template <typename B>
FifoLabel fifo_label(B& bus) {
    const auto label = read_as(bus, eth_ptp::kRxStampLabel);
    return {label.label, label.valid != 0};
}
// rx_stamp_fifo::pop.
template <typename B>
uint64_t fifo_pop(B& bus) {
    const uint32_t lo = bus.read(eth_ptp::kRxStampTimeLo.addr);
    const uint32_t hi = bus.read(eth_ptp::kRxStampTimeHi.addr);
    write_as(bus, eth_ptp::kRxStampCommand, eth_ptp::RxStampCommand{.pop = 1});
    write_as(bus, eth_ptp::kRxStampCommand, eth_ptp::RxStampCommand{});
    return eth_ptp::join_words(hi, lo);
}
// rx_stamp_fifo::flush.
template <typename B>
void fifo_flush(B& bus) {
    write_as(bus, eth_ptp::kRxStampCommand, eth_ptp::RxStampCommand{.flush = 1});
}

// eth_ptp::frame_stamp_ns.
inline uint64_t frame_stamp_ns(const uint32_t (&frame)[kFrameWords]) {
    constexpr uint32_t kTime = offsetof(eth_ptp::FrameStampSlot, time_big_endian) / 4;
    return eth_ptp::join_words(__builtin_bswap32(frame[kTime]), __builtin_bswap32(frame[kTime + 1]));
}

inline uint32_t refclk_lo_addr() { return eth_ptp::kRefclkLo.addr; }
inline uint32_t txq_resend_count_offset() { return ETH_TXQ_RESEND_CNT; }

}  // namespace remote_ptp::impl

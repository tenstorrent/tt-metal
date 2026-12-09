// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Kernel-side NoC and GDDR DMA helpers for the DRISC service kernel, taking abi::NocEndpoint.
//
// NocEndpoint.local_addr goes to NOC_*_ADDR_LO/MID unmasked and noc_xy_addr to NOC_*_ADDR_COORDINATE, so host
// IOVAs wider than 36 bits pass through. A host endpoint's local_addr is the raw IOVA routed to the PCIe tile.

#include <cstdint>

#include "hostdev/drisc_service/abi.hpp"  // shared host<->kernel contract (abi::NocEndpoint)

// clang-format off
#include "internal/tt-1xx/risc_common.h"  // brings in noc_nonblocking_api.h in the order metal expects
#include "internal/dataflow/dataflow_api_common.h"
#include "internal/dataflow/dataflow_cmd_bufs.h"
// clang-format on
#include "experimental/drisc_mode.h"
#include "experimental/gddr_dma.h"
#include "l1_layout.hpp"

namespace abi = tt::tt_metal::internal::drisc_service::abi;

// Metal's NoC API declares these extern and expects firmware to define them; this kernel runs without firmware.
inline uint32_t noc_reads_num_issued[NUM_NOCS];
inline uint32_t noc_nonposted_writes_num_issued[NUM_NOCS];
inline uint32_t noc_nonposted_writes_acked[NUM_NOCS];
inline uint32_t noc_nonposted_atomics_acked[NUM_NOCS];
inline uint32_t noc_posted_writes_num_issued[NUM_NOCS];

// Cached write_cmd_buf state to avoid redundant MMIO writes on steady-state packets.
inline uint32_t last_write_dst_mid = ~0u;
inline uint32_t last_write_len = 0;

inline uint32_t last_pwrite_len = 0;

inline uint32_t last_sent_addr = ~0u;
inline uint32_t last_sent_delta = 0u;

// Readies the NoC for this kernel. Sets both NIU modes to `noc2axi_niu_mask` as tt-metal's DRISC firmware does at its
// boot (experimental/drisc_mode.h, "Who sets the mode"); the seat's NIU is one that layout leaves in stream mode
// (bank_seats). The kernel writes NIU_CFG_0 nowhere else.
inline void noc_boot(uint8_t noc2axi_niu_mask) {
    // Per-trid outstanding counts survive kernel relaunch, and an earlier kernel's multicast (one send, N acks)
    // leaves them nonzero.
    noc_clear_outstanding_req_cnt(noc_index, NOC_CLEAR_OUTSTANDING_REQ_MASK);

    experimental::drisc_init_niu_modes(noc2axi_niu_mask);

    // Off: the D-cache is not coherent with NoC-landed control words.
    set_l1_data_cache<false>();

    // The argument is the atomic-return address; the kernel issues no atomics.
    noc_init(l1::SCRATCH);

    // Non-posted: done_count is published only after the data writes are acked.
    noc_write_init_state<write_cmd_buf, CQ_NOC_mkp>(noc_index, NOC_UNICAST_WRITE_VC);
    last_write_dst_mid = ~0u;
    last_write_len = 0;

    // Posted unicast writer on write_reg_cmd_buf for CMD_STREAM Tensix L1 payloads (same VC as write_at_cmd_buf).
    while (!noc_cmd_buf_ready(noc_index, write_reg_cmd_buf));
    noc_write_init_state<write_reg_cmd_buf, CQ_NOC_mkP>(noc_index, NOC_UNICAST_WRITE_VC);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_RET_ADDR_MID, 0);
    last_pwrite_len = 0;

    // Dedicated 32-bit atomic increment writer on write_at_cmd_buf (no L1 store/readback/fence needed!).
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        write_at_cmd_buf,
        NOC_CTRL,
        NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) | NOC_CMD_RESP_MARKED | NOC_CMD_AT);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, l1::stream_sent_scratch_addr(0, 0));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_MID, 0);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_PACKET_TAG, 0);
    last_sent_addr = ~0u;
    last_sent_delta = 0u;

    noc_local_state_init(noc_index);
}

// Atomically increments a 32-bit SENT credit word on a receiver Tensix L1 by `delta` (zero L1 readback/fence!).
inline void noc_inc_sent_credit(uint16_t dst_noc_xy, uint32_t dst_l1_addr, uint32_t delta) {
    while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
    if (dst_l1_addr != last_sent_addr) {
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_LO, dst_l1_addr);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_AT_LEN_BE,
            NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32((dst_l1_addr >> 2) & 0x3) |
                NOC_AT_IND_32_SRC(0));
        last_sent_addr = dst_l1_addr;
    }
    if (delta != last_sent_delta) {
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_AT_DATA, delta);
        last_sent_delta = delta;
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_COORDINATE, dst_noc_xy);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    ++noc_nonposted_atomics_acked[noc_index];
}

static_assert(
    NOC_ADDR_NODE_ID_BITS == abi::NOC_COORD_BITS,
    "tt-metal's NOC coordinate width no longer matches the host<->kernel contract");

// Transaction-ID tagged transfers, chunked into packets of at most NOC_MAX_BURST_SIZE. The request counts against
// NIU_MST_REQS_OUTSTANDING_ID(trid). IDs are shared across cmd bufs and directions, so streams complete in any order
// only if their IDs differ. The separate-coordinate with_state calls (rather than metal's uint64_t NoC-address APIs)
// let host IOVAs wider than NOC_ADDR_LOCAL_BITS through.
inline void noc_async_read_with_trid(uint32_t dst_l1, abi::NocEndpoint src, uint32_t len_bytes, uint32_t trid) {
    while (len_bytes > 0) {
        const uint32_t n = len_bytes > NOC_MAX_BURST_SIZE ? uint32_t(NOC_MAX_BURST_SIZE) : len_bytes;
        ncrisc_noc_set_transaction_id(noc_index, read_cmd_buf, trid);
        noc_read_with_state<DM_DEDICATED_NOC, read_cmd_buf, CQ_NOC_SNDL>(
            noc_index, src.noc_xy_addr, src.local_addr, dst_l1, n);
        dst_l1 += n;
        src = src.at_offset(n);
        len_bytes -= n;
    }
}

// Issues one packet of at most len_bytes and returns the bytes issued, or 0 if the write cmd buf is busy.
inline uint32_t noc_try_write_packet_with_trid(
    uint32_t src_l1, abi::NocEndpoint dst, uint32_t len_bytes, uint32_t trid) {
    if (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        return 0;
    }
    const uint32_t n = len_bytes > NOC_MAX_BURST_SIZE ? uint32_t(NOC_MAX_BURST_SIZE) : len_bytes;
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_PACKET_TAG, NOC_PACKET_TAG_TRANSACTION_ID(trid));
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, src_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, static_cast<uint32_t>(dst.local_addr));
    const uint32_t dst_mid = static_cast<uint32_t>(dst.local_addr >> 32);
    if (dst_mid != last_write_dst_mid) {
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_MID, dst_mid);
        last_write_dst_mid = dst_mid;
    }
    if (n != last_write_len) {
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_AT_LEN_BE, n);
        last_write_len = n;
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, dst.noc_xy_addr);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    return n;
}

// Issues one posted packet to an on-chip L1 endpoint (RET_ADDR_MID == 0) via write_reg_cmd_buf.
// Returns bytes issued (and increments noc_posted_writes_num_issued[noc_index]), or 0 if cmd buf is busy.
inline uint32_t noc_try_posted_write_packet(uint32_t src_l1, abi::NocEndpoint dst, uint32_t len_bytes) {
    if (!noc_cmd_buf_ready(noc_index, write_reg_cmd_buf)) {
        return 0;
    }
    const uint32_t n = len_bytes > NOC_MAX_BURST_SIZE ? uint32_t(NOC_MAX_BURST_SIZE) : len_bytes;
    NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_TARG_ADDR_LO, src_l1);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_RET_ADDR_LO, static_cast<uint32_t>(dst.local_addr));
    if (n != last_pwrite_len) {
        NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_AT_LEN_BE, n);
        last_pwrite_len = n;
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_RET_ADDR_COORDINATE, dst.noc_xy_addr);
    NOC_CMD_BUF_WRITE_REG(noc_index, write_reg_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
    ++noc_posted_writes_num_issued[noc_index];
    return n;
}

// GDDR DMA: reads go on one TX stream and writes on the other, and a stream completes its requests in issue order.
// Reads poll the engine's ready flag: its read command queue holds 4 and silently drops an issue past that. Writes
// skip the poll, so callers keep fewer than experimental::kMaxOutstandingWrites writes in flight. Lengths must be
// multiples of 16.
constexpr uint8_t dma_read_stream = 0;
constexpr uint8_t dma_write_stream = 1;

// The engine's attributes and in-flight requests survive a kernel relaunch.
inline void dma_boot() {
    experimental::dma_restore_default_transfer_attrs();
    for (uint8_t stream = 0; stream < experimental::kNumStreams; ++stream) {
        experimental::dma_async_read_barrier(stream);
        experimental::dma_async_write_barrier(stream);
    }
}

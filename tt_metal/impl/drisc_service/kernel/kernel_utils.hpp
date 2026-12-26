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
#include "experimental/gddr_mc.h"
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

inline uint32_t last_pwrite_len[NUM_NOCS];

inline uint32_t last_sent_addr[NUM_NOCS];
inline uint32_t last_sent_delta[NUM_NOCS];

FORCE_INLINE volatile uint32_t* noc_cmd_buf_base(uint32_t niu, uint32_t buf) {
    return reinterpret_cast<volatile uint32_t*>(
        (buf << NOC_CMD_BUF_OFFSET_BIT) + (niu << NOC_INSTANCE_OFFSET_BIT) + NOC_REGS_START_ADDR);
}

// VC of the stream payloads and their SENT atomics (one VC, so a credit never passes its payload), per NoC.
#ifndef STREAM_VC0
#define STREAM_VC0 0  // (VC 1 carries the reduce-scatter and the read requests on NoC 0)
#endif
#ifndef STREAM_VC1
#define STREAM_VC1 NOC_UNICAST_WRITE_VC
#endif
constexpr uint32_t stream_vc(uint32_t niu) { return niu == 0 ? STREAM_VC0 : STREAM_VC1; }

// Initializes posted writer (write_reg_cmd_buf) and 32-bit atomic SENT increment writer (write_at_cmd_buf) on `niu`.
__attribute__((noinline)) __attribute__((noinline, optimize("Os"))) inline void noc_init_stream_niu(uint32_t niu) {
    // Posted unicast writer on write_reg_cmd_buf for CMD_STREAM Tensix L1 payloads (same VC as write_at_cmd_buf).
    volatile uint32_t* const wr_cb = noc_cmd_buf_base(niu, write_reg_cmd_buf);
    while (wr_cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
    noc_write_init_state<write_reg_cmd_buf, CQ_NOC_mkP>(niu, stream_vc(niu));
    wr_cb[(NOC_RET_ADDR_MID - NOC_REGS_START_ADDR) >> 2] = 0;
    last_pwrite_len[niu] = 0;

    // Dedicated 32-bit atomic increment writer on write_at_cmd_buf (no L1 store/readback/fence needed!).
    volatile uint32_t* const at_cb = noc_cmd_buf_base(niu, write_at_cmd_buf);
    while (at_cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
    at_cb[(NOC_CTRL - NOC_REGS_START_ADDR) >> 2] =
        NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(stream_vc(niu)) | NOC_CMD_RESP_MARKED | NOC_CMD_AT;
    at_cb[(NOC_TARG_ADDR_MID - NOC_REGS_START_ADDR) >> 2] = 0;
    at_cb[(NOC_RET_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = l1::stream_sent_scratch_addr(0, 0);
    at_cb[(NOC_RET_ADDR_MID - NOC_REGS_START_ADDR) >> 2] = 0;
    at_cb[(NOC_PACKET_TAG - NOC_REGS_START_ADDR) >> 2] = 0;
    last_sent_addr[niu] = ~0u;
    last_sent_delta[niu] = 0u;
}

// Readies the NoC for this kernel. Sets both NIU modes to `noc2axi_niu_mask` as tt-metal's DRISC firmware does at its
// boot (experimental/drisc_mode.h, "Who sets the mode"); the seat's NIU is one that layout leaves in stream mode
// (bank_seats). The kernel writes NIU_CFG_0 nowhere else.
__attribute__((noinline, optimize("Os"))) inline void noc_boot(uint8_t noc2axi_niu_mask) {
    // Per-trid outstanding counts survive kernel relaunch, and an earlier kernel's multicast (one send, N acks)
    // leaves them nonzero.
    noc_clear_outstanding_req_cnt(noc_index, NOC_CLEAR_OUTSTANDING_REQ_MASK);
    if constexpr (noc_index != 0) {
        if ((noc2axi_niu_mask & 1u) == 0u) {
            noc_clear_outstanding_req_cnt(0, NOC_CLEAR_OUTSTANDING_REQ_MASK);
        }
    }

    experimental::drisc_init_niu_modes(noc2axi_niu_mask);

    // Off: the D-cache is not coherent with NoC-landed control words.
    set_l1_data_cache<false>();

    // Initializes TARG/RET coordinate & MID registers on both NIU0 and NIU1.
    noc_init(l1::SCRATCH);

    // Non-posted: done_count is published only after the data writes are acked.
    noc_write_init_state<write_cmd_buf, CQ_NOC_mkp>(noc_index, NOC_UNICAST_WRITE_VC);
    last_write_dst_mid = ~0u;
    last_write_len = 0;

    noc_init_stream_niu(noc_index);
    noc_local_state_init(noc_index);

    // On NOC1 seats where NIU0 is also in stream mode (free_core), ready NIU0's write_reg/write_at cmd bufs
    // so CMD_STREAM can opt into NIU0 (+X-first NOC0 routing) while host CMD_SINGLE/CMD_BATCH stay on NOC1.
    if constexpr (noc_index != 0) {
        if ((noc2axi_niu_mask & 1u) == 0u) {
            noc_init_stream_niu(0);
            noc_local_state_init(0);
        }
    }
}

// Atomically increments a 32-bit SENT credit word on a receiver Tensix L1 by `delta` (zero L1 readback/fence!).
template <uint32_t NIU>
FORCE_INLINE void noc_inc_sent_credit_niu(uint16_t dst_noc_xy, uint32_t dst_l1_addr, uint32_t delta) {
    volatile uint32_t* const cb = noc_cmd_buf_base(NIU, write_at_cmd_buf);
    while (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
    if (dst_l1_addr != last_sent_addr[NIU]) {
        cb[(NOC_TARG_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = dst_l1_addr;
        cb[(NOC_AT_LEN_BE - NOC_REGS_START_ADDR) >> 2] = NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) |
                                                         NOC_AT_IND_32((dst_l1_addr >> 2) & 0x3) | NOC_AT_IND_32_SRC(0);
        last_sent_addr[NIU] = dst_l1_addr;
    }
    if (delta != last_sent_delta[NIU]) {
        cb[(NOC_AT_DATA - NOC_REGS_START_ADDR) >> 2] = delta;
        last_sent_delta[NIU] = delta;
    }
    cb[(NOC_TARG_ADDR_COORDINATE - NOC_REGS_START_ADDR) >> 2] = dst_noc_xy;
    cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] = NOC_CTRL_SEND_REQ;
    ++noc_nonposted_atomics_acked[NIU];
}

// Runtime-NIU wrapper for cold/scatter callers (single copy, avoids duplicating both NIU0 & NIU1 inline).
__attribute__((noinline)) inline void noc_inc_sent_credit(
    uint16_t dst_noc_xy, uint32_t dst_l1_addr, uint32_t delta, uint32_t niu = noc_index) {
    if constexpr (noc_index == 0) {
        noc_inc_sent_credit_niu<0>(dst_noc_xy, dst_l1_addr, delta);
    } else {
        volatile uint32_t* const cb = noc_cmd_buf_base(niu, write_at_cmd_buf);
        while (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY);
        if (dst_l1_addr != last_sent_addr[niu]) {
            cb[(NOC_TARG_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = dst_l1_addr;
            cb[(NOC_AT_LEN_BE - NOC_REGS_START_ADDR) >> 2] = NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) |
                                                             NOC_AT_IND_32((dst_l1_addr >> 2) & 0x3) |
                                                             NOC_AT_IND_32_SRC(0);
            last_sent_addr[niu] = dst_l1_addr;
        }
        if (delta != last_sent_delta[niu]) {
            cb[(NOC_AT_DATA - NOC_REGS_START_ADDR) >> 2] = delta;
            last_sent_delta[niu] = delta;
        }
        cb[(NOC_TARG_ADDR_COORDINATE - NOC_REGS_START_ADDR) >> 2] = dst_noc_xy;
        cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] = NOC_CTRL_SEND_REQ;
        ++noc_nonposted_atomics_acked[niu];
    }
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
// Returns bytes issued (and increments noc_posted_writes_num_issued[NIU]), or 0 if cmd buf is busy.
template <uint32_t NIU>
FORCE_INLINE uint32_t noc_try_posted_write_packet_niu(uint32_t src_l1, abi::NocEndpoint dst, uint32_t len_bytes) {
    volatile uint32_t* const cb = noc_cmd_buf_base(NIU, write_reg_cmd_buf);
    if (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY) {
        return 0;
    }
    const uint32_t n = len_bytes > NOC_MAX_BURST_SIZE ? uint32_t(NOC_MAX_BURST_SIZE) : len_bytes;
    cb[(NOC_TARG_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = src_l1;
    cb[(NOC_RET_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = static_cast<uint32_t>(dst.local_addr);
    if (n != last_pwrite_len[NIU]) {
        cb[(NOC_AT_LEN_BE - NOC_REGS_START_ADDR) >> 2] = n;
        last_pwrite_len[NIU] = n;
    }
    cb[(NOC_RET_ADDR_COORDINATE - NOC_REGS_START_ADDR) >> 2] = dst.noc_xy_addr;
    cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] = NOC_CTRL_SEND_REQ;
    ++noc_posted_writes_num_issued[NIU];
    return n;
}

// Runtime-NIU wrapper for cold/scatter callers (single copy, avoids duplicating both NIU0 & NIU1 inline).
__attribute__((noinline)) inline uint32_t noc_try_posted_write_packet(
    uint32_t src_l1, abi::NocEndpoint dst, uint32_t len_bytes, uint32_t niu = noc_index) {
    if constexpr (noc_index == 0) {
        return noc_try_posted_write_packet_niu<0>(src_l1, dst, len_bytes);
    } else {
        volatile uint32_t* const cb = noc_cmd_buf_base(niu, write_reg_cmd_buf);
        if (cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] != NOC_CTRL_STATUS_READY) {
            return 0;
        }
        const uint32_t n = len_bytes > NOC_MAX_BURST_SIZE ? uint32_t(NOC_MAX_BURST_SIZE) : len_bytes;
        cb[(NOC_TARG_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = src_l1;
        cb[(NOC_RET_ADDR_LO - NOC_REGS_START_ADDR) >> 2] = static_cast<uint32_t>(dst.local_addr);
        if (n != last_pwrite_len[niu]) {
            cb[(NOC_AT_LEN_BE - NOC_REGS_START_ADDR) >> 2] = n;
            last_pwrite_len[niu] = n;
        }
        cb[(NOC_RET_ADDR_COORDINATE - NOC_REGS_START_ADDR) >> 2] = dst.noc_xy_addr;
        cb[(NOC_CMD_CTRL - NOC_REGS_START_ADDR) >> 2] = NOC_CTRL_SEND_REQ;
        ++noc_posted_writes_num_issued[niu];
        return n;
    }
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

inline void noc_set_write_vc_mode(bool dynamic_vc) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
    }
    uint32_t ctrl = NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_RESP_MARKED;
    if (!dynamic_vc) {
        ctrl |= NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC);
    }
    NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CTRL, ctrl);
}

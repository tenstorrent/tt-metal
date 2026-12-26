// SPDX-License-Identifier: Apache-2.0
// Device side of the engram token loop (host side: tt/engram/engram.py, TokenLoop). Data-movement kernels.
//
// Feeds are numbered from 1 without gaps. The core that samples ends a step with publish(seq, tokens); every core that
// takes rows waits for wait_rows(region, layer's seq). A step started by a host reload waits for the reload's number, so
// each kernel keeps its own counter in L1 and advances it by one per publish and by one per reload.
//
// Receive region, one per layer, at the same L1 address on all chips: 64 B (word 0: number of the last complete feed,
// written by the host after the data), then `slots` slots of layer_bytes. One slot is enough when no chip can still be
// using the rows of step s when the token of step s is published.
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace engram {
constexpr uint32_t ABORT = 0xffffffff;  // flag value after TokenLoop.abort()
constexpr uint32_t NONE = 0x1ffff;      // token of a row that is not in use
constexpr uint32_t ROWS = 16;

FORCE_INLINE uint32_t rows_addr(uint32_t region, uint32_t seq, uint32_t slots, uint32_t layer_bytes) {
    return region + 64 + (slots == 1 ? 0 : (seq % slots) * layer_bytes);
}

// true once the rows of feed `seq` are in L1 (host pushes) or in host memory (pull mode); false after an abort
FORCE_INLINE bool wait_rows(uint32_t region, uint32_t seq) {
    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(region);
    while (true) {
        invalidate_l1_cache();
        const uint32_t v = *flag;
        if (v == ABORT) {
            return false;
        }
        if ((int32_t)(v - seq) >= 0) {
            return true;
        }
    }
}

// Sends the sampled tokens to the host: one 64 B line, word b = number (15 bits) | token (17 bits), so that a torn line
// cannot be taken for a complete one. `line`: 64 B of L1 scratch, 64-byte aligned, untouched until the write has left
// (noc_async_writes_flushed). lo / hi: TokenLoop.host_addr(chip). Uses write_cmd_buf and leaves it clean.
FORCE_INLINE void publish(
    uint32_t line, const volatile tt_l1_ptr uint32_t* tokens, uint32_t n, uint32_t seq, uint32_t lo, uint32_t hi) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line);
    const uint32_t tag = seq << 17;
    for (uint32_t b = 0; b < ROWS; b++) {
        w[b] = tag | (b < n ? tokens[b] & NONE : NONE);
    }
    noc_write_init_state<write_cmd_buf>(noc_index, NOC_UNICAST_WRITE_VC);
    noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
        noc_index, line, NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), ((uint64_t)hi << 32) | lo, 64, 1);
    noc_async_write_clear_pcie_state(noc_index, write_cmd_buf);
}

// Pull mode, after wait_rows: reads `bytes` of a layer's rows (offset into its slot) from host memory. Follow with
// noc_async_read_barrier. Uses read_cmd_buf and leaves it clean. off = 4096 + ((seq % slots) * 4 + layer) * layer_bytes
FORCE_INLINE void pull_rows(uint32_t dst, uint32_t bytes, uint32_t off, uint32_t lo, uint32_t hi) {
    uint64_t src = (((uint64_t)hi << 32) | lo) + off;
    while (bytes) {
        const uint32_t n = bytes > NOC_MAX_BURST_SIZE ? NOC_MAX_BURST_SIZE : bytes;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            noc_index, NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), src, dst, n);
        src += n, dst += n, bytes -= n;
    }
    noc_async_read_clear_pcie_state(noc_index);
}
}  // namespace engram

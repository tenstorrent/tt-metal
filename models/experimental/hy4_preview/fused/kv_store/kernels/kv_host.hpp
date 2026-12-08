// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// kv_host: bytes between pinned host memory (through the chip's PCIe core) and a DRAM bank, one lane a core.
// The reader fills a circular buffer, the writer drains it. PULL = 1: host -> DRAM, PULL = 0: DRAM -> host.
//
//   runtime args (per core)   0 bank   1 byte offset of the lane inside the tensor's bytes on that bank
//                             2, 3 the lane's first byte in the host region (low, high word of the PCIe address)
//   common runtime args       0 packets a pass   1 the tensor's address   2 PCIe core XY encoding   3 passes
//
// MODE bit 0: the DRAM side does nothing (the PCIe side alone); bit 1: the PCIe side does nothing.

#pragma once

#include <stdint.h>

namespace kv_host {

constexpr uint32_t MODE_NO_DRAM = 1;
constexpr uint32_t MODE_NO_HOST = 2;

struct Lane {
    uint32_t bank;
    uint32_t dram_offset;
    uint64_t host;
    uint32_t packets;
    uint32_t dram_addr;
    uint32_t pcie_xy_enc;
    uint32_t passes;
};

// One packet between L1 and host memory behind the PCIe core, in bursts of NOC_MAX_BURST_SIZE (the forms of
// tests/tt_metal/tt_metal/test_kernels/misc/socket/pcie_noc_utils.h). Include api/dataflow/dataflow_api.h and
// api/socket_api.h first. The command buffer keeps the PCIe routing afterwards: clear it when the run is over
// (noc_async_read_clear_pcie_state / noc_async_write_clear_pcie_state).
inline void read_host(uint32_t pcie_xy_enc, uint64_t src_pcie, uint32_t dst_l1, uint32_t size) {
    while (size) {
        const uint32_t chunk = size > NOC_MAX_BURST_SIZE ? NOC_MAX_BURST_SIZE : size;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            NOC_INDEX, pcie_xy_enc, src_pcie, dst_l1, chunk);
        src_pcie += chunk;
        dst_l1 += chunk;
        size -= chunk;
    }
}

inline void write_host_begin() { noc_write_init_state<write_cmd_buf>(NOC_INDEX, NOC_UNICAST_WRITE_VC); }

inline void write_host(uint32_t pcie_xy_enc, uint32_t src_l1, uint64_t dst_pcie, uint32_t size) {
    while (size) {
        const uint32_t chunk = size > NOC_MAX_BURST_SIZE ? NOC_MAX_BURST_SIZE : size;
        noc_wwrite_with_state<noc_mode, write_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT, true, false>(
            NOC_INDEX, src_l1, pcie_xy_enc, dst_pcie, chunk, 1);
        src_l1 += chunk;
        dst_pcie += chunk;
        size -= chunk;
    }
}

}  // namespace kv_host

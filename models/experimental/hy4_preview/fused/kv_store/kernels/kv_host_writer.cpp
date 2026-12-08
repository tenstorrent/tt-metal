// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// kv_host, the writing side: drains the circular buffer the reader fills. PULL = 1 writes the lane's bytes of a
// DRAM bank, PULL = 0 writes pinned host memory through the PCIe core.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "kv_host.hpp"

namespace {
constexpr uint32_t cb_data = get_named_compile_time_arg_val("cb_data");
constexpr uint32_t PACKET = get_named_compile_time_arg_val("packet_bytes");
constexpr uint32_t CAPACITY = get_named_compile_time_arg_val("capacity");
constexpr uint32_t PULL = get_named_compile_time_arg_val("pull");
constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
constexpr bool ACTIVE = PULL ? (MODE & kv_host::MODE_NO_DRAM) == 0 : (MODE & kv_host::MODE_NO_HOST) == 0;
}  // namespace

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t dram_offset = get_arg_val<uint32_t>(1);
    const uint64_t host = (static_cast<uint64_t>(get_arg_val<uint32_t>(3)) << 32) | get_arg_val<uint32_t>(2);
    const uint32_t packets = get_common_arg_val<uint32_t>(0);
    const uint32_t dram_addr = get_common_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t pcie_xy_enc = get_common_arg_val<uint32_t>(2);
    const uint32_t passes = get_common_arg_val<uint32_t>(3);

    const uint32_t l1_base = get_read_ptr(cb_data);  // nothing was popped yet: the buffer's start
    const uint32_t l1_end = l1_base + CAPACITY * PACKET;
    uint32_t l1 = l1_base;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        uint64_t dst = host;
        uint32_t dram = dram_addr + dram_offset;
        for (uint32_t p = 0; p < packets; ++p) {
            cb_wait_front(cb_data, 1);
            if constexpr (ACTIVE) {
                if constexpr (PULL) {
                    noc_async_write(l1, get_noc_addr_from_bank_id<true>(bank, dram), PACKET);
                } else {
                    kv_host::write_host_begin();
                    kv_host::write_host(pcie_xy_enc, l1, dst, PACKET);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_data, 1);
            dst += PACKET;
            dram += PACKET;
            l1 += PACKET;
            if (l1 == l1_end) {
                l1 = l1_base;
            }
        }
    }
    if constexpr (ACTIVE && !PULL) {
        // the PCIe writes leave the routing on the write command buffer; nothing resets it before the next kernel
        noc_async_write_clear_pcie_state(NOC_INDEX, write_cmd_buf);
    }
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// kv_host, the reading side: PULL = 1 reads pinned host memory through the PCIe core, PULL = 0 reads the lane's
// bytes of a DRAM bank; either way into the circular buffer the writer drains. DEPTH packets are in flight.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "kv_host.hpp"

namespace {
constexpr uint32_t cb_data = get_named_compile_time_arg_val("cb_data");
constexpr uint32_t PACKET = get_named_compile_time_arg_val("packet_bytes");
constexpr uint32_t CAPACITY = get_named_compile_time_arg_val("capacity");
constexpr uint32_t DEPTH = get_named_compile_time_arg_val("depth");
constexpr uint32_t PULL = get_named_compile_time_arg_val("pull");
constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
static_assert(DEPTH >= 1 && CAPACITY > DEPTH && PACKET % 64 == 0);
constexpr bool ACTIVE = PULL ? (MODE & kv_host::MODE_NO_HOST) == 0 : (MODE & kv_host::MODE_NO_DRAM) == 0;
}  // namespace

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t dram_offset = get_arg_val<uint32_t>(1);
    const uint64_t host = (static_cast<uint64_t>(get_arg_val<uint32_t>(3)) << 32) | get_arg_val<uint32_t>(2);
    const uint32_t packets = get_common_arg_val<uint32_t>(0);
    const uint32_t dram_addr = get_common_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t pcie_xy_enc = get_common_arg_val<uint32_t>(2);
    const uint32_t passes = get_common_arg_val<uint32_t>(3);

    const uint32_t l1_base = get_write_ptr(cb_data);  // nothing was pushed yet: the buffer's start
    const uint32_t l1_end = l1_base + CAPACITY * PACKET;
    uint32_t l1 = l1_base;
    uint32_t issued = 0, landed = 0;
    auto land = [&]() {
        if constexpr (ACTIVE) {
            noc_async_read_barrier();
        }
        cb_push_back(cb_data, issued - landed);
        landed = issued;
    };
    for (uint32_t pass = 0; pass < passes; ++pass) {
        uint64_t src = host;
        uint32_t dram = dram_addr + dram_offset;
        for (uint32_t p = 0; p < packets; ++p) {
            if (issued - landed == DEPTH) {
                land();
            }
            cb_reserve_back(cb_data, issued - landed + 1);
            if constexpr (ACTIVE) {
                if constexpr (PULL) {
                    kv_host::read_host(pcie_xy_enc, src, l1, PACKET);
                } else {
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, dram), l1, PACKET);
                }
            }
            src += PACKET;
            dram += PACKET;
            l1 += PACKET;
            if (l1 == l1_end) {
                l1 = l1_base;
            }
            ++issued;
        }
    }
    if (landed < issued) {
        land();
    }
    if constexpr (ACTIVE && PULL) {
        // the PCIe reads leave the routing on the read command buffer; nothing resets it before the next kernel
        noc_async_read_clear_pcie_state(NOC_INDEX, read_cmd_buf);
    }
}

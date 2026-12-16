// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "noc_nonblocking_api.h"

void kernel_main() {
    // Compile-time arguments
    const uint32_t base_l1_src_address = get_arg(args::base_l1_src_address);
    const uint32_t dst_pcie_lo = get_arg(args::dst_pcie_lo);
    const uint32_t dst_pcie_hi = get_arg(args::dst_pcie_hi);
    const uint32_t num_16b_writes = get_arg(args::num_16b_writes);
    const uint32_t pcie_xy_enc = get_arg(args::pcie_xy_enc);

    // 64-bit PCIe destination address
    uint64_t dst_base = (static_cast<uint64_t>(dst_pcie_hi) << 32) | static_cast<uint64_t>(dst_pcie_lo);

    // Initialize write state on a known command buffer and VC
    // Use NCRISC write cmd buffer index 0 and VC0
    noc_write_init_state<0 /* cmd_buf */>(NOC_0, 0 /* vc */);

    uint32_t l1_src_address = base_l1_src_address;
    uint64_t pcie_dst_address = dst_base;
    for (uint32_t i = 0; i < num_16b_writes; i++) {
        // Stateful write with separate NOC XY coordinate encoding and 64b PCIe address
        noc_wwrite_with_state<
            DM_DEDICATED_NOC,
            0 /* cmd_buf */,
            CQ_NOC_SNDL,
            CQ_NOC_SEND,
            CQ_NOC_WAIT,
            true /* update_counter */,
            false /* posted */>(
            NOC_0, l1_src_address, pcie_xy_enc, pcie_dst_address, 16 /* bytes per write */, 1 /* ndests */);

        l1_src_address += 16;
        pcie_dst_address += 16;
    }

    // Ensure all outstanding transactions are flushed
    noc_async_write_barrier();
    // The loop leaves NOC_RET_ADDR_MID routed to PCIe, and plain writes do not program it.
    noc_async_write_clear_pcie_state(NOC_0, 0 /* cmd_buf */);
}

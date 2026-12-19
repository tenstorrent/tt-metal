// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of stream_reg_read_write.cpp (named runtime args).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t target_noc_x = get_arg(args::target_noc_x);
    uint32_t target_noc_y = get_arg(args::target_noc_y);
    uint32_t stream_id = get_arg(args::stream_id);
    uint32_t stream_reg = get_arg(args::stream_reg);
    uint32_t value_to_write = get_arg(args::value_to_write);
    uint32_t l1_write_addr = get_arg(args::l1_write_addr);

    // Write to stream register at `reg_addr` on core [target_noc_x, target_noc_y]
    uint32_t reg_addr = STREAM_REG_ADDR(stream_id, stream_reg);
    uint64_t dest_addr = NOC_XY_ADDR(target_noc_x, target_noc_y, reg_addr);
    noc_inline_dw_write<InlineWriteDst::REG>(dest_addr, value_to_write);
    noc_async_write_barrier();

    // Read back value that was written, store in L1 of this core for host to validate
    noc_async_read(dest_addr, l1_write_addr, 4);
    noc_async_read_barrier();
}

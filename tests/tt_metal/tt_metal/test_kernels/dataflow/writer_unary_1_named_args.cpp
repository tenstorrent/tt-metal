// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 host-API version of writer_unary_1.cpp. Drains a DataflowBuffer (declared on the host side, bound
// with accessor name "in") to an L1 buffer on the core at NOC coordinates (dst_x, dst_y).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t dst_addr = get_arg(args::dst_addr);
    uint32_t dst_x = get_arg(args::dst_x);
    uint32_t dst_y = get_arg(args::dst_y);
    uint32_t num_tiles = get_arg(args::num_tiles);

    Noc noc;
    UnicastEndpoint dst_endpoint;

    DataflowBuffer dfb(dfb::in);
    // single-tile ublocks
    const uint32_t ublock_size_bytes = dfb.get_entry_size();
    constexpr uint32_t ublock_size_tiles = 1;

    for (uint32_t i = 0; i < num_tiles; i += ublock_size_tiles) {
#ifdef ARCH_QUASAR
        // NocOptions::TXN_ID uses the DFB-integrated trid path on Quasar.
        noc.async_write<NocOptions::TXN_ID>(dfb, dst_endpoint, {}, {.noc_x = dst_x, .noc_y = dst_y, .addr = dst_addr});
#else
        dfb.wait_front(ublock_size_tiles);
        noc.async_write(dfb, dst_endpoint, ublock_size_bytes, {}, {.noc_x = dst_x, .noc_y = dst_y, .addr = dst_addr});
        noc.async_write_barrier();
        dfb.pop_front(ublock_size_tiles);
#endif
        dst_addr += ublock_size_bytes;
    }

#ifdef ARCH_QUASAR
    // write_barrier is required on Quasar to flush transactions enqueued via NocOptions::TXN_ID before the kernel
    // exits.
    dfb.write_barrier(noc);
#endif
    dfb.finish();
}

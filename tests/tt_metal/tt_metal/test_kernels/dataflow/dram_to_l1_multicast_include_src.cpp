// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t src_addr           = get_arg(args::src_addr);
    uint32_t bank_id            = get_arg(args::bank_id);
    uint32_t src_buffer_size    = get_arg(args::src_buffer_size);

    uint32_t local_addr         = get_arg(args::local_addr);

    uint32_t dst_addr           = get_arg(args::dst_addr);
    uint32_t dst_noc_x_start    = get_arg(args::dst_noc_x_start);
    uint32_t dst_noc_y_start    = get_arg(args::dst_noc_y_start);
    uint32_t dst_noc_x_end      = get_arg(args::dst_noc_x_end);
    uint32_t dst_noc_y_end      = get_arg(args::dst_noc_y_end);
    uint32_t num_dests          = get_arg(args::num_dests);

    // Read src buffer into local L1 buffer
    constexpr auto bank_type = AllocatorBankType::DRAM;
    CoreLocalMem<std::uint32_t> local_buffer(local_addr);

    Noc noc;
    noc.async_read(
        AllocatorBank<bank_type>(),
        local_buffer,
        src_buffer_size,
        {.bank_id = bank_id, .addr = src_addr},
        {});
    noc.async_read_barrier();

    // multicast local L1 buffer to all destination cores
    MulticastEndpoint dst_mcast_endpoint;
    noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
        local_buffer,
        dst_mcast_endpoint,
        src_buffer_size,
        num_dests,
        {},
        {.noc_x_start = dst_noc_x_start,
         .noc_y_start = dst_noc_y_start,
         .noc_x_end = dst_noc_x_end,
         .noc_y_end = dst_noc_y_end,
         .addr = dst_addr});
    noc.async_write_barrier();
}

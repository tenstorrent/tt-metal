// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"

/**
 * NOC APIs are prefixed w/ "ncrisc" (legacy name) but there's nothing NCRISC specific, they can be used on NCRISC or
 * other RISCs Any two RISC processors cannot use the same CMD_BUF non_blocking APIs shouldn't be mixed with slow noc.h
 * APIs explicit flushes need to be used since the calls are non-blocking
 * */
void kernel_main() {
    std::uint32_t dram_buffer_dst_addr_base = get_arg(args::dram_buffer_dst_addr_base);
    std::uint32_t dram_bank_id = get_arg(args::dram_bank_id);
    std::uint32_t l1_buffer_src_addr_base = get_arg(args::l1_buffer_src_addr_base);
    std::uint32_t dram_buffer_size = get_arg(args::dram_buffer_size);

    std::uint32_t dram_buffer_dst_addr = dram_buffer_dst_addr_base;

    CoreLocalMem<std::uint32_t> local_buffer(l1_buffer_src_addr_base);
    Noc noc;
    noc.async_write(
        local_buffer,
        AllocatorBank<AllocatorBankType::DRAM>{},
        dram_buffer_size,
        {},
        {.bank_id = dram_bank_id, .addr = dram_buffer_dst_addr});
    noc.async_write_barrier();
}

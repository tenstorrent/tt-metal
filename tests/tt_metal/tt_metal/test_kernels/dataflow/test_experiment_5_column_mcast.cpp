// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "experimental/kernel_args.h"
#include "risc_common.h"

void kernel_main() {
    constexpr std::uint32_t base_addr = get_arg(args::base_addr);
    constexpr std::uint32_t page_bytes = get_arg(args::page_bytes);
    constexpr std::uint32_t num_nodes = get_arg(args::num_nodes);
    constexpr std::uint32_t page_words = page_bytes / sizeof(std::uint32_t);
    const std::uint32_t my_row = get_arg(args::my_row);
    const std::uint32_t column_x = get_arg(args::column_x);
    static_assert(num_nodes == 4, "one row_y argument per node");
    const std::uint32_t row_y[num_nodes] = {
        get_arg(args::row_y0), get_arg(args::row_y1), get_arg(args::row_y2), get_arg(args::row_y3)};

    Noc noc;
    MulticastEndpoint column;
    Semaphore arrived(sem::arrived);

    // Page 0 holds this node's tile; page 1 + r is the slot for row r's tile on every node of the column.
    noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
        CoreLocalMem<std::uint32_t>(base_addr),
        column,
        page_bytes,
        num_nodes,
        {},
        {.noc_x_start = column_x,
         .noc_y_start = row_y[0],
         .noc_x_end = column_x,
         .noc_y_end = row_y[num_nodes - 1],
         .addr = base_addr + (1 + my_row) * page_bytes});
    noc.async_write_barrier();

    // One unicast atomic per node, this one included: craq-sim does not model multicast atomics.
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        arrived.up(noc, column_x, row_y[row], 1);
    }
    noc.async_atomic_barrier();

    arrived.wait(num_nodes);

    // Slots are written by remote NOC writes, which the DM data cache does not see: read through the uncached alias.
    const volatile std::uint32_t* slots =
        reinterpret_cast<const volatile std::uint32_t*>(base_addr + MEM_L1_UNCACHED_BASE + page_bytes);
    volatile std::uint32_t* total =
        reinterpret_cast<volatile std::uint32_t*>(base_addr + MEM_L1_UNCACHED_BASE + (1 + num_nodes) * page_bytes);
    for (std::uint32_t i = 0; i < page_words; ++i) {
        std::uint32_t sum = 0;
        for (std::uint32_t row = 0; row < num_nodes; ++row) {
            sum += slots[row * page_words + i];
        }
        total[i] = sum;
    }
}

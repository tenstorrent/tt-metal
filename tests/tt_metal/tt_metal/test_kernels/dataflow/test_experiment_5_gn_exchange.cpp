// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_nodes = get_arg(args::num_nodes);
    constexpr std::uint32_t num_neos = get_arg(args::num_neos);
    const std::uint32_t my_row = get_arg(args::my_row);
    const std::uint32_t column_x = get_arg(args::column_x);
    static_assert(num_nodes == 4, "one row_y argument per node");
    const std::uint32_t row_y[num_nodes] = {
        get_arg(args::row_y0), get_arg(args::row_y1), get_arg(args::row_y2), get_arg(args::row_y3)};

    DataflowBuffer dfb_group(dfb::group);
    DataflowBuffer dfb_xc(dfb::xc);
    Noc noc;
    Semaphore arrived(sem::arrived);

    // Every node runs the same program, so dfb_xc sits at the same address on all of them: slot r of each
    // node's dfb_xc receives row r's group tile.
    dfb_group.wait_front(1);
    dfb_xc.reserve_back(num_nodes);
    noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
        dfb_group,
        dfb_xc,
        dfb_group.get_entry_size(),
        num_nodes,
        {},
        {.noc_x_start = column_x,
         .noc_y_start = row_y[0],
         .noc_x_end = column_x,
         .noc_y_end = row_y[num_nodes - 1],
         .offset_bytes = my_row * dfb_xc.get_entry_size()});
    noc.async_write_barrier();

    // One unicast atomic per node, this one included: craq-sim does not model multicast atomics.
    for (std::uint32_t row = 0; row < num_nodes; ++row) {
        arrived.up(noc, column_x, row_y[row], 1);
    }
    noc.async_atomic_barrier();
    arrived.wait(num_nodes);
    dfb_xc.push_back(num_nodes);

    // The Neos all folded the same tile; only the first copy is sent.
    dfb_group.pop_front(1);
    for (std::uint32_t neo = 1; neo < num_neos; ++neo) {
        dfb_group.wait_front(1);
        dfb_group.pop_front(1);
    }
}

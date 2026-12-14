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
    constexpr std::uint32_t num_ab_tiles = get_arg(args::num_ab_tiles);
    const std::uint32_t my_row = get_arg(args::my_row);
    const std::uint32_t column_x = get_arg(args::column_x);
    static_assert(num_nodes == 4, "one row_y argument per node");
    const std::uint32_t row_y[num_nodes] = {
        get_arg(args::row_y0), get_arg(args::row_y1), get_arg(args::row_y2), get_arg(args::row_y3)};

    DataflowBuffer dfb_group(dfb::group);
    DataflowBuffer dfb_xc(dfb::xc);
    DataflowBuffer dfb_ab(dfb::ab);
    DataflowBuffer dfb_abx(dfb::abx);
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

    // a and b come back with only row 0 valid. Copy it into every row so the Neos can use plain
    // elementwise ops (Quasar's row-broadcast ops cannot accumulate into Dest). The Neos all computed
    // the same tiles; only the first copy is forwarded.
    constexpr std::uint32_t face_dim = 16;
    constexpr std::uint32_t face_words = face_dim * face_dim;
    constexpr std::uint32_t num_faces = 4;
    for (std::uint32_t t = 0; t < num_ab_tiles; ++t) {
        dfb_ab.wait_front(1);
        dfb_abx.reserve_back(1);
        const volatile std::uint32_t* src = reinterpret_cast<const volatile std::uint32_t*>(dfb_ab.get_read_ptr());
        volatile std::uint32_t* dst = reinterpret_cast<volatile std::uint32_t*>(dfb_abx.get_write_ptr());
        for (std::uint32_t face = 0; face < num_faces; ++face) {
            const std::uint32_t src_face = face % 2;
            for (std::uint32_t r = 0; r < face_dim; ++r) {
                for (std::uint32_t c = 0; c < face_dim; ++c) {
                    dst[face * face_words + r * face_dim + c] = src[src_face * face_words + c];
                }
            }
        }
        // Uncached stores must land before the tile counter update that releases the tile to the Neos.
        __asm__ volatile("fence" ::: "memory");
        dfb_abx.push_back(1);
        dfb_ab.pop_front(1);
        for (std::uint32_t neo = 1; neo < num_neos; ++neo) {
            dfb_ab.wait_front(1);
            dfb_ab.pop_front(1);
        }
    }
}

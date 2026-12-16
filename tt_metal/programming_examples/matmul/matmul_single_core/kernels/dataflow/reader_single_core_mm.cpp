// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Matrix dimensions in tiles (compile-time arguments)
    constexpr uint32_t Mt = get_arg(args::Mt);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t Nt = get_arg(args::Nt);

    // The input matrices (tensors in TILE layout: one tile per page) and the dataflow buffers to read them into.
    TensorAccessor a(tensor::a);
    TensorAccessor b(tensor::b);
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    const uint32_t tile_size_bytes = in0.get_entry_size();

    Noc noc;

    // Loop through the dimensions of the matrices. Read them and push to the dataflow buffers.
    // Dimension names are called M, N and K. `t` in `mt` means tile.
    for (uint32_t mt = 0; mt < Mt; mt++) {
        for (uint32_t nt = 0; nt < Nt; nt++) {
            for (uint32_t kt = 0; kt < Kt; kt++) {
                {                                          // Read A's tile at (mt, kt)
                    uint32_t a_tile_index = mt * Kt + kt;  // A is MK, so we stride by Kt
                    in0.reserve_back(1);
                    noc.async_read(a, in0, tile_size_bytes, {.page_id = a_tile_index}, {});
                    noc.async_read_barrier();
                    in0.push_back(1);
                }

                {                                          // Read B's tile at (kt, nt)
                    uint32_t b_tile_index = kt * Nt + nt;  // B is KN, so we stride by Nt
                    in1.reserve_back(1);
                    noc.async_read(b, in1, tile_size_bytes, {.page_id = b_tile_index}, {});
                    noc.async_read_barrier();
                    in1.push_back(1);
                }
            }  // Kt loop
        }  // Nt loop
    }  // Mt loop
}

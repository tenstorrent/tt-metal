// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include "tile_hash_units.hpp"

// Copies the raw page of every input tile of work units [start_unit, start_unit + num_units) into a 4 KB UInt32 tile
// slot, so the compute kernel unpacks its bytes to Dest unchanged whatever the input dtype. The slot's bytes past the
// page must be zero so they hash the same every time: only this kernel writes the slots and never past the page, so
// each slot is zeroed once, on its first use.
void kernel_main() {
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t C = get_arg(args::C);
    constexpr uint32_t chunks_per_row = get_arg(args::chunks_per_row);
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t num_slots = get_arg(args::num_input_entries);
    constexpr uint32_t slot_bytes = 32 * 32 * sizeof(uint32_t);
    static_assert(tile_bytes <= slot_bytes);
    const uint32_t start_unit = get_arg(args::start_unit);
    const uint32_t num_units = get_arg(args::num_units);

    Noc noc;
    DataflowBuffer dfb_in(dfb::in);
    const auto src = TensorAccessor(tensor::src);

    uint32_t slots_zeroed = 0;
    for (uint32_t u = start_unit; u < start_unit + num_units; ++u) {
        const TileHashUnit unit = tile_hash_unit<Wt, C, chunks_per_row>(u);
        for (uint32_t t = 0; t < unit.num_tiles; ++t) {
            dfb_in.reserve_back(1);
            if constexpr (tile_bytes < slot_bytes) {
                // Slots are handed out in ring order, so the first num_slots reserves cover every slot once.
                if (slots_zeroed < num_slots) {
                    noc.async_write_zeros(dfb_in, slot_bytes - tile_bytes, {.offset_bytes = tile_bytes});
                    noc.write_zeros_l1_barrier();
                    ++slots_zeroed;
                }
            }
            noc.async_read(
                src,
                dfb_in,
                tile_bytes,
                {.page_id = unit.row * Wt + unit.col0 + t, .offset_bytes = 0},
                {.offset_bytes = 0});
            noc.async_read_barrier();
            dfb_in.push_back(1);
        }
    }
}

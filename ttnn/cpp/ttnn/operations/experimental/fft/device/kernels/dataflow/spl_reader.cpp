// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_reader.cpp — BRISC0 reader for the single-pass-large Stockham FFT.
//
// PHASE 3c: IDENTITY PASSTHROUGH.
//   For each batch row in [base_row_idx, base_row_idx + batch_per_core):
//     Read num_tiles_per_row tiles of real + imag from DRAM into state CBs.
//
// Each tile goes into its own CB slot (one reserve_back(1)/push_back(1)
// per tile), using Metal 2.0 TensorAccessor + Noc + DataflowBuffer API.
//
// Phase 5 will also load the full twiddle table on init, and the compute
// kernel will consume state tiles to produce FFT output.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t base_row_idx = get_arg(args::base_row_idx);
    const uint32_t batch_per_core = get_arg(args::batch_per_core);
    constexpr uint32_t N = get_arg(args::N);
    constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);

    const auto in_r_gen = TensorAccessor(tensor::in_r);
    const auto in_i_gen = TensorAccessor(tensor::in_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t base_tile = (base_row_idx + b) * NUM_TILES;

        // Pull NUM_TILES tiles per row, one CB slot each.
        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            cb_state_r.reserve_back(1);
            cb_state_i.reserve_back(1);
            noc.async_read(
                in_r_gen, cb_state_r, in_r_gen.get_aligned_page_size(), {.page_id = base_tile + t}, {});
            noc.async_read(
                in_i_gen, cb_state_i, in_i_gen.get_aligned_page_size(), {.page_id = base_tile + t}, {});
            noc.async_read_barrier();
            cb_state_r.push_back(1);
            cb_state_i.push_back(1);
        }
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_writer.cpp — BRISC1 writer for the single-pass-large Stockham FFT.
//
// PHASE 3c: IDENTITY PASSTHROUGH.
//   For each batch row, wait on NUM_TILES tiles in state CBs and write
//   them straight back to DRAM output.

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

    const auto out_r_gen = TensorAccessor(tensor::out_r);
    const auto out_i_gen = TensorAccessor(tensor::out_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t base_tile = (base_row_idx + b) * NUM_TILES;

        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            cb_state_r.wait_front(1);
            cb_state_i.wait_front(1);
            noc.async_write(
                cb_state_r, out_r_gen, out_r_gen.get_aligned_page_size(), {}, {.page_id = base_tile + t});
            noc.async_write(
                cb_state_i, out_i_gen, out_i_gen.get_aligned_page_size(), {}, {.page_id = base_tile + t});
            noc.async_write_barrier();
            cb_state_r.pop_front(1);
            cb_state_i.pop_front(1);
        }
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_writer.cpp — BRISC1 writer for the single-pass-large Stockham FFT.
//
// PHASE 5b.1: drain the full-row STATE slot per batch row.
//   The reader builds a full (NUM_TILES × 1024) row in one STATE slot and
//   pushes once per row.  The writer waits once and streams NUM_TILES
//   tile-sized writes back to the (row, offset=t*kTileBytes) positions.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;
constexpr uint32_t N = get_arg(args::N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);

void kernel_main() {
    const uint32_t base_row_idx = get_arg(args::base_row_idx);
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    const auto out_r_gen = TensorAccessor(tensor::out_r);
    const auto out_i_gen = TensorAccessor(tensor::out_i);

    Noc noc;
    DataflowBuffer cb_state_r(dfb::state_r);
    DataflowBuffer cb_state_i(dfb::state_i);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        const uint32_t row = base_row_idx + b;

        cb_state_r.wait_front(1);
        cb_state_i.wait_front(1);

        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            const uint32_t src_off = t * kTileBytes;   // inside STATE slot
            const uint32_t dst_off = t * kTileBytes;   // inside DRAM row
            noc.async_write(
                cb_state_r, out_r_gen, kTileBytes,
                {.offset_bytes = src_off}, {.page_id = row, .offset_bytes = dst_off});
            noc.async_write(
                cb_state_i, out_i_gen, kTileBytes,
                {.offset_bytes = src_off}, {.page_id = row, .offset_bytes = dst_off});
        }
        noc.async_write_barrier();

        cb_state_r.pop_front(1);
        cb_state_i.pop_front(1);
    }
}

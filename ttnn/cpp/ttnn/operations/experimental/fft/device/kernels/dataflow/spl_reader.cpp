// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_reader.cpp — BRISC0 reader for the single-pass-large Stockham FFT.
//
// PHASE 3c/3d: IDENTITY PASSTHROUGH with sub-page tile reads.
//   The input tensor is (B, N) ROW_MAJOR, so each DRAM page is one ROW of
//   N × 4 bytes (8 KB for N=2048, 16 KB for N=4096, 32 KB for N=8192).
//   The state CB slot is only kTileBytes (= 4 KB) = one tile.
//   We therefore issue NUM_TILES reads per row, each with a byte offset
//   inside the page, instead of one page-sized read.
//
// Phase 5 will also load the full twiddle table on init, and the compute
// kernel will consume state tiles to produce FFT output.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t kTileBytes = 4096u;  // 1024 fp32 elements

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
        const uint32_t row = base_row_idx + b;

        // Per row, issue NUM_TILES tile-sized reads with increasing byte
        // offset inside the row's DRAM page.  Each CB slot = 1 tile.
        for (uint32_t t = 0; t < NUM_TILES; ++t) {
            const uint32_t off = t * kTileBytes;
            cb_state_r.reserve_back(1);
            cb_state_i.reserve_back(1);
            noc.async_read(
                in_r_gen, cb_state_r, kTileBytes, {.page_id = row, .offset_bytes = off}, {});
            noc.async_read(
                in_i_gen, cb_state_i, kTileBytes, {.page_id = row, .offset_bytes = off}, {});
            noc.async_read_barrier();
            cb_state_r.push_back(1);
            cb_state_i.push_back(1);
        }
    }
}

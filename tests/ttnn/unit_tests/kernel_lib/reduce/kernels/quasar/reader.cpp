// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fills the scaler ring with the reduce scaler tile, then deals the input's units to the compute threads.
//
// A unit is Ht x Wt consecutive pages of the input, row-major. With C compute threads on the STRIDED `in` ring, the
// k-th entry written goes to thread k mod C, so the reads go tile-position by tile-position: in round r, thread j gets
// every tile of unit r*C + j. num_units is a multiple of C (host). One page per ring entry, implicit sync.
//
// The tiles of a unit go in row-major order, or, when col_chunk is not 0, in the order the streaming REDUCE_COL
// policies consume them: col_chunk columns at a time, each chunk row by row.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t col_chunk = get_arg(args::col_chunk);
    constexpr uint32_t tiles_per_unit = Ht * Wt;
    constexpr uint32_t C = get_arg(args::compute_threads);

    DataflowBuffer scaler(dfb::scaler);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<dfb::scaler, REDUCE_OP, REDUCE_DIM>(scaler);

    DataflowBuffer in(dfb::in);
    Noc noc;
    const auto src = TensorAccessor(tensor::src);

    for (uint32_t round = 0; round < num_units / C; ++round) {
        for (uint32_t t = 0; t < tiles_per_unit; ++t) {
            uint32_t tile = t;  // row-major
            if constexpr (col_chunk != 0) {
                // t is the position within the chunks: chunk w0 of width `width` holds Ht * width tiles.
                const uint32_t w0 = (t / (Ht * col_chunk)) * col_chunk;
                const uint32_t width = (Wt - w0 < col_chunk) ? (Wt - w0) : col_chunk;
                const uint32_t in_chunk = t - w0 * Ht;
                tile = (in_chunk / width) * Wt + w0 + in_chunk % width;
            }
            for (uint32_t j = 0; j < C; ++j) {
                noc.async_read<NocOptions::TXN_ID>(src, in, {.page_id = (round * C + j) * tiles_per_unit + tile}, {});
            }
        }
    }
    // Leave the transaction id register at 0: a later program's transfers without an id carry whatever it holds.
    noc_async_read_set_trid(0, noc.get_noc_id());
}

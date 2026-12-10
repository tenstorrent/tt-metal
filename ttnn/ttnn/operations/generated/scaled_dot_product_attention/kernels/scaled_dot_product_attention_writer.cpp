// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention writer (regime `resident`): block operation store_out_block.
//
// Writer hart w of W drains NEOs w, w+W, ... (C/W of them) through the STRIDED ring cb_out_tiles, one tile each
// in strict rotation: the mirror of the reader's Q loop, (row, d, NEO). Every NEO pushes D_t tiles per row, in
// ascending d, for every row of its share (sdpa_deal.hpp); a row a NEO recomputed in a padded round is stored
// again to the same pages with the same bytes.
//
// Implicit sync: one tagged write per ring entry; the hart hands its tag back as its last statement.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "sdpa_deal.hpp"

void kernel_main() {
    const uint32_t first_chunk = get_arg(args::first_chunk);
    const uint32_t num_chunks = get_arg(args::num_chunks);
    constexpr uint32_t W = get_arg(args::writer_threads);
    using namespace sdpa;
    static_assert(C % W == 0, "a writer hart serves a whole number of NEOs");
    constexpr uint32_t neos_per_hart = C / W;
    const uint32_t w = get_my_thread_id();

    DataflowBuffer out_ring(dfb::cb_out_tiles);
    Noc noc;
    const auto out_acc = TensorAccessor(tensor::out);

    for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
        const Chunk ch = chunk_of(ci);
        for (uint32_t r = 0; r < ch.rows_per_neo; ++r) {
            uint32_t q_rows[neos_per_hart];
            for (uint32_t j = 0; j < neos_per_hart; ++j) {
                q_rows[j] = row_of(ch, w + j * W, r).q_row;
            }
            for (uint32_t d = 0; d < D_t; ++d) {
                for (uint32_t j = 0; j < neos_per_hart; ++j) {
                    noc.async_write<NocOptions::TXN_ID>(out_ring, out_acc, {}, {.page_id = q_rows[j] * D_t + d});
                }
            }
        }
    }
    noc_async_write_set_trid(0, noc.get_noc_id());
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention reader of the queries (regime `resident`): block operation load_q_block. The keys and
// the values have a hart each (scaled_dot_product_attention_k_reader.cpp, scaled_dot_product_attention_v_reader.cpp).
// A NEO's first row waits for its segment's K, and its second row for its Q: with the values on this hart that Q
// would be read behind all of the segment's V (a hart issues its reads one after another), and the second row of
// every NEO would wait for it.
//
// One hart per cluster. Per chunk of this cluster (sdpa_deal.hpp):
//   load_q_block      Q tiles of every NEO's rows into the STRIDED ring cb_q_tiles. A STRIDED ring deals its
//                     entries to the NEOs one each in strict rotation, so the k-th read lands with NEO k mod C:
//                     the loop is (row, d, NEO), D_t tiles a row.
//
// Implicit sync: one tagged read per ring entry; the DM0 interrupt handler posts the credits. The hart hands its
// transaction tag back as its last statement.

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
    constexpr uint32_t R = get_arg(args::reader_threads);
    static_assert(R == 1, "one reader hart deals the queries round-robin over the NEOs");

    using namespace sdpa;
    DataflowBuffer q_ring(dfb::cb_q_tiles);
    Noc noc;
    const auto q_acc = TensorAccessor(tensor::q);

    for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
        const Chunk ch = chunk_of(ci);
        for (uint32_t r = 0; r < ch.rows_per_neo; ++r) {
            Row rows[C];
            for (uint32_t t = 0; t < C; ++t) {
                rows[t] = row_of(ch, t, r);
            }
            for (uint32_t d = 0; d < D_t; ++d) {
                for (uint32_t t = 0; t < C; ++t) {
                    noc.async_read<NocOptions::TXN_ID>(q_acc, q_ring, {.page_id = rows[t].q_row * D_t + d}, {});
                }
            }
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}

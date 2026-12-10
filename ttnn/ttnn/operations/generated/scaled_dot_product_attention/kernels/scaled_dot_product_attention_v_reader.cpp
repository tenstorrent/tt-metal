// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention reader of the values (regime `resident`): the values' half of load_kv_segment.
//
// One hart per cluster, and the values are all it reads. When a chunk's segment differs from the previous chunk's
// (sdpa_deal.hpp): all S_t x D_t V tiles into the ALL ring cb_v_resident (one copy, seen by every NEO), entry
// j * D_t + d for the value tile (j, d). The ring holds exactly one segment, so the reads of the next segment wait
// until every NEO has released the previous one.
//
// Why a hart of its own: on the queries' hart the segment's V reads (S_t x D_t of them: 128 for 1,024 tokens and a
// head dimension of 128) would go in front of every row's Q but the first, and a hart issues its reads one after
// another, so each NEO's second row would wait for its Q behind them. Beside the keys' hart and the queries' the
// three are issued side by side, and K and V take as long to issue together as either alone.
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
    constexpr uint32_t R = get_arg(args::v_reader_threads);
    static_assert(R == 1, "one reader hart fills the ALL ring of the values (one region per producer)");

    using namespace sdpa;
    DataflowBuffer v_ring(dfb::cb_v_resident);
    Noc noc;
    const auto v_acc = TensorAccessor(tensor::v);

    uint32_t loaded_seg = 0xFFFFFFFFu;
    for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
        const Chunk ch = chunk_of(ci);
        if (ch.seg != loaded_seg) {  // load_kv_segment, the values
            const uint32_t base = ch.seg * kv_segment_tiles;
            for (uint32_t e = 0; e < kv_segment_tiles; ++e) {
                noc.async_read<NocOptions::TXN_ID>(v_acc, v_ring, {.page_id = base + e}, {});
            }
            loaded_seg = ch.seg;
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}

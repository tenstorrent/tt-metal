// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// scaled_dot_product_attention reader of the keys (regime `resident`): the keys' half of load_kv_segment.
//
// One hart per cluster, and the keys are all it reads. When a chunk's segment differs from the previous chunk's
// (sdpa_deal.hpp): all S_t x D_t K tiles into the ALL ring cb_k_resident (one copy, seen by every NEO), entry
// j * D_t + d for the key tile (j, d). The ring holds exactly one segment, so the reads of the next segment wait
// until every NEO has released the previous one.
//
// Why a hart of its own: a NEO's first row cannot finish its scores before its segment's K is whole, so a cluster's
// start is as late as its last K read is issued. With one reader for all three tensors the first rows' Q reads and
// the set-up of three rings and accessors would go before the first K read. Here K is the hart's first read, behind
// the set-up of one ring and one accessor, and the queries and the values are read beside it, each on a hart of its
// own (scaled_dot_product_attention_reader.cpp, scaled_dot_product_attention_v_reader.cpp).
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
    constexpr uint32_t R = get_arg(args::k_reader_threads);
    static_assert(R == 1, "one reader hart fills the ALL ring of the keys (one region per producer)");

    using namespace sdpa;
    DataflowBuffer k_ring(dfb::cb_k_resident);
    Noc noc;
    const auto k_acc = TensorAccessor(tensor::k);

    uint32_t loaded_seg = 0xFFFFFFFFu;
    for (uint32_t ci = first_chunk; ci < first_chunk + num_chunks; ++ci) {
        const Chunk ch = chunk_of(ci);
        if (ch.seg != loaded_seg) {  // load_kv_segment, the keys
            const uint32_t base = ch.seg * kv_segment_tiles;
            for (uint32_t e = 0; e < kv_segment_tiles; ++e) {
                noc.async_read<NocOptions::TXN_ID>(k_acc, k_ring, {.page_id = base + e}, {});
            }
            loaded_seg = ch.seg;
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}

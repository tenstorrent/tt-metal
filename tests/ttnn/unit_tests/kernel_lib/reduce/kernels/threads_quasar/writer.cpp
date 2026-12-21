// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The mirror of reader.cpp for the results: the k-th entry of the STRIDED `out` ring comes from thread k mod C, so in
// round r thread j's `tiles_per_unit` results are the pages of unit r*C + j. One page per ring entry, implicit sync.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t tiles_per_unit = get_arg(args::tiles_per_unit);
    constexpr uint32_t C = get_arg(args::compute_threads);

    DataflowBuffer out(dfb::out);
    Noc noc;
    const auto dst = TensorAccessor(tensor::dst);

    for (uint32_t round = 0; round < num_units / C; ++round) {
        for (uint32_t t = 0; t < tiles_per_unit; ++t) {
            for (uint32_t j = 0; j < C; ++j) {
                noc.async_write<NocOptions::TXN_ID>(out, dst, {}, {.page_id = (round * C + j) * tiles_per_unit + t});
            }
        }
    }
    // Leave the transaction id register at 0, as reader.cpp does.
    noc_async_write_set_trid(0, noc.get_noc_id());
}

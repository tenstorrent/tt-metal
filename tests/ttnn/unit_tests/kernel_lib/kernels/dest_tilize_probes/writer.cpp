// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe writer: the mirror of reader.cpp. One page per ring entry, implicit sync; write k drains
// NEO k mod C of the STRIDED `out` ring, so NEO j of round r stores every page of unit r*C + j.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t pages_per_unit = get_arg(args::pages_per_unit);
    constexpr uint32_t C = get_arg(args::compute_threads);

    DataflowBuffer out(dfb::out);
    Noc noc;
    const auto dst = TensorAccessor(tensor::dst);

    for (uint32_t round = 0; round < num_units / C; ++round) {
        for (uint32_t w = 0; w < pages_per_unit; ++w) {
            for (uint32_t j = 0; j < C; ++j) {
                noc.async_write<NocOptions::TXN_ID>(out, dst, {}, {.page_id = (round * C + j) * pages_per_unit + w});
            }
        }
    }
    noc_async_write_set_trid(0, noc.get_noc_id());
}

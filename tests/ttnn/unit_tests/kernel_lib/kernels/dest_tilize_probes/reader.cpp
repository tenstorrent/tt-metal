// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Probe reader: one page per ring entry, implicit sync, units dealt to NEOs by rows.
//
// A unit is `pages_per_unit` consecutive pages of the tensor (one tile-row page, or the W tiles of a tile-row).
// With C compute threads on the STRIDED `in` ring, read k lands with NEO k mod C, so the reads go unit-column by
// unit-column: NEO j of round r gets every page of unit r*C + j, in order. num_units is a multiple of C (host).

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

    DataflowBuffer in(dfb::in);
    Noc noc;
    const auto src = TensorAccessor(tensor::src);

    for (uint32_t round = 0; round < num_units / C; ++round) {
        for (uint32_t w = 0; w < pages_per_unit; ++w) {
            for (uint32_t j = 0; j < C; ++j) {
                noc.async_read<NocOptions::TXN_ID>(src, in, {.page_id = (round * C + j) * pages_per_unit + w}, {});
            }
        }
    }
    // Leave the transaction id register at 0: a later program's transfers without an id carry whatever it holds.
    noc_async_read_set_trid(0, noc.get_noc_id());
}

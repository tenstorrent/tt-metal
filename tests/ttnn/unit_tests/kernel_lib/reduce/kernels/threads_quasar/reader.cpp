// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fills the scaler ring with the reduce scaler tile, then deals the input's units to the compute threads.
//
// A unit is `tiles_per_unit` consecutive pages of the input. With C compute threads on the STRIDED `in` ring, the k-th
// entry written goes to thread k mod C, so the reads go tile-position by tile-position: in round r, thread j gets every
// tile of unit r*C + j, in order. num_units is a multiple of C (host). One page per ring entry, implicit sync.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t tiles_per_unit = get_arg(args::tiles_per_unit);
    constexpr uint32_t C = get_arg(args::compute_threads);

    DataflowBuffer scaler(dfb::scaler);
    dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<dfb::scaler, REDUCE_OP, REDUCE_DIM>(scaler);

    DataflowBuffer in(dfb::in);
    Noc noc;
    const auto src = TensorAccessor(tensor::src);

    for (uint32_t round = 0; round < num_units / C; ++round) {
        for (uint32_t t = 0; t < tiles_per_unit; ++t) {
            for (uint32_t j = 0; j < C; ++j) {
                noc.async_read<NocOptions::TXN_ID>(src, in, {.page_id = (round * C + j) * tiles_per_unit + t}, {});
            }
        }
    }
    // Leave the transaction id register at 0: a later program's transfers without an id carry whatever it holds.
    noc_async_read_set_trid(0, noc.get_noc_id());
}

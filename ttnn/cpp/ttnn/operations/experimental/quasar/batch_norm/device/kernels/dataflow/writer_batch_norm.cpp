// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar batch_norm writer: W DM harts drain C compute units through the STRIDED dfb::out ring.
//
// Ring geometry (host, C producers >= W consumers): consumer hart w owns entries w, w+W, ... and its k-th
// pop comes from producer unit (w + (k mod C/W) * W). Hart w therefore drains units w, w+W, ... in strict
// rotation, one tile each (the mirror of the reader's producer-side rotation).
//
// Work split: see batch_norm_common.hpp. In step i unit u produces tile tile_start + u * steps + i.
//
// dfb::out uses implicit sync (noc.async_write<TXN_ID>, DM0 ISR acks credits back to the packer); the drain
// and write flush run in ~DataflowBuffer().
//
// Compile-time args: compute_threads   Runtime args: tile_start, num_tiles

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/batch_norm/device/kernels/batch_norm_common.hpp"

void kernel_main() {
    const uint32_t tile_start = get_arg(args::tile_start);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    constexpr uint32_t C = get_arg(args::compute_threads);

    const uint32_t w = get_my_thread_id();
    const uint32_t W = get_num_threads();
    const uint32_t group = C / W;  // units drained by this hart: w, w+W, ...
    const uint32_t steps = num_tiles / C;

    Noc noc;
    const auto out_acc = TensorAccessor(tensor::output);
    DataflowBuffer out(dfb::out);

    for (uint32_t step = 0; step < steps; ++step) {
        // One tile from each unit of the group, in ring rotation order.
        for (uint32_t j = 0; j < group; ++j) {
            noc.async_write<NocOptions::TXN_ID>(
                out, out_acc, {}, {.page_id = batch_norm::tile_of(tile_start, steps, w + j * W, step)});
        }
    }

    // No finish() / write_barrier() calls: ~DataflowBuffer() drains the ring and flushes the TXN_ID-tagged
    // writes.
}

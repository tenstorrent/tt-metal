// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar batch_norm reader: R DM harts feed C compute units through STRIDED rings.
//
// Ring geometry (host): every reader -> compute ring has R producers and C consumers, so producer hart p
// owns entries p, p+R, ... and its k-th push lands with consumer (p + (k mod C/R) * R). Hart p therefore
// feeds units p, p+R, ... in strict rotation, one entry each, on every ring independently.
//
// Work split: see batch_norm_common.hpp. In step i unit u takes tile tile_start + u * steps + i.
//
// dfb::in     the unit's tiles, one per step. Implicit sync (noc.async_read<TXN_ID>).
// dfb::params per fold of a unit (batch_norm_common.hpp), one entry per parameter in the order the compute
//             consumes them: var, weight, mean, bias of the tile's channel. Only element (0, 0) of an entry
//             is used, so only the head of the parameter's page is read. Explicit sync.
// dfb::eps    one scalar tile per unit, once. RISC-filled, explicit sync.
//
// Compile-time args: HtWt, channels, compute_threads   Runtime args: tile_start, num_tiles, eps
// Defines: FUSE_WEIGHT, FUSE_BIAS

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/batch_norm/device/kernels/batch_norm_common.hpp"
#include "ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"

void kernel_main() {
    const uint32_t tile_start = get_arg(args::tile_start);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t eps_bits = get_arg(args::eps);
    constexpr uint32_t HtWt = get_arg(args::HtWt);
    constexpr uint32_t channels = get_arg(args::channels);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t R = get_arg(args::reader_threads);
    // The parameter value is element (0, 0) of its tile: the first bytes of the page.
    constexpr uint32_t param_read_bytes = 64;

    const uint32_t p = get_my_thread_id();
    constexpr uint32_t group = C / R;  // units fed by this hart: p, p+R, ...
    const uint32_t steps = num_tiles / C;

    Noc noc;
    const auto in_acc = TensorAccessor(tensor::input);
    const auto mean_acc = TensorAccessor(tensor::mean);
    const auto var_acc = TensorAccessor(tensor::var);
#ifdef FUSE_WEIGHT
    const auto weight_acc = TensorAccessor(tensor::weight);
#endif
#ifdef FUSE_BIAS
    const auto bias_acc = TensorAccessor(tensor::bias);
#endif
    // dfb::in is declared last: ~DataflowBuffer() runs in reverse order, so its end-of-stream top-up of a
    // partial credit batch comes first and the compute can finish; the other two rings are empty by then.
    DataflowBuffer eps(dfb::eps);
    DataflowBuffer params(dfb::params);
    DataflowBuffer in(dfb::in);

    // One eps scalar tile per unit of this hart's group, in rotation order.
    for (uint32_t j = 0; j < group; ++j) {
        generate_bcast_unary_scalar(eps, eps_bits);
    }

    // The parameter reads carry a transaction id of this hart's own: the NoC tag is sticky, so an untagged read
    // would go out under the id of the last dfb::in read and the DM0 ISR would credit it to that ring. Ids 1-7
    // are the kernel's (the DFB pool is 8 and up).
    const uint32_t param_trid = 1 + p;

    // One parameter of the channel of every unit's tile, in rotation order. Only the head of the page is read.
    auto push_param = [&](const auto& acc, uint32_t step) __attribute__((always_inline)) {
        for (uint32_t j = 0; j < group; ++j) {
            const uint32_t channel = (batch_norm::tile_of(tile_start, steps, p + j * R, step) / HtWt) % channels;
            params.reserve_back(1);
            noc.async_read<NocOptions::TXN_ID>(
                acc, params, param_read_bytes, {.page_id = channel}, {.offset_bytes = 0}, {.trid = param_trid});
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = param_trid});
            params.push_back(1);
        }
    };

    for (uint32_t step = 0; step < steps; ++step) {
        if (batch_norm::folds_at<HtWt, C, R>(tile_start, steps, p, step)) {
            // In the order the compute consumes them.
            push_param(var_acc, step);
#ifdef FUSE_WEIGHT
            push_param(weight_acc, step);
#endif
            push_param(mean_acc, step);
#ifdef FUSE_BIAS
            push_param(bias_acc, step);
#endif
        }
        for (uint32_t j = 0; j < group; ++j) {
            noc.async_read<NocOptions::TXN_ID>(
                in_acc, in, {.page_id = batch_norm::tile_of(tile_start, steps, p + j * R, step)}, {});
        }
    }

    // No finish() calls: ~DataflowBuffer() tops up a partial ISR batch and drains the ring.
}

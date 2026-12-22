// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/kernels/sparse_dispatch_2d_transport.hpp"

void kernel_main() {
    using namespace sparse_dispatch;
    using namespace compute_kernel_lib;
    constexpr uint32_t cb_input = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kInputCb);
    constexpr uint32_t cb_encoded = get_named_compile_time_arg_val(sparse_dispatch_2d_names::kEncodedCb);
    static_assert(piece_tiles <= DEST_AUTO_LIMIT);

    DataflowBuffer src(cb_input);
    DataflowBuffer dst(cb_encoded);
    compute_kernel_hw_startup(cb_input, cb_encoded);

    // Synchronize one packet piece at a time. The output CB selects native BFP8_b packing.
    constexpr auto in = input(
        cb_input,
        WaitPolicy::PerBlockSize,
        PopPolicy::PerBlockSize,
        InputTileMapping::Block,
        DataFormatReconfig::Disabled);
    constexpr auto out =
        output(cb_encoded, ReservePolicy::PerBlockSize, PushPolicy::PerBlockSize, DataFormatReconfig::Disabled);
    compute_kernel_lib::copy<in, out>(
        IterationShape::tiles(total_waves * pieces * piece_tiles).block_size(piece_tiles), src, dst);
}

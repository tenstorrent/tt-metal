// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/rand.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    using namespace compute_kernel_lib;

    DataflowBuffer intermed_dfb(dfb::intermed);

    compute_kernel_hw_startup(dfb::intermed, dfb::intermed);

    // Every core draws from the same keyed stream: a value depends on the seed and its tile's index in the stream.
    const uint32_t seed = get_arg(args::seed);
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t num_tiles = get_arg(args::num_tiles);

    // rand_keyed_tile's interval is inclusive. Use the largest FP32 value
    // below 1.0 so that Bernoulli's `random < probability` comparison still
    // produces one for every draw when probability is exactly 1.0.
    constexpr std::uint32_t rand_from = 0;
    constexpr std::uint32_t rand_scale = 0x3F7FFFFFU;

    eltwise_chain(
        IterationShape::tiles(num_tiles),
        RandKeyedTile<Dst::D0>{rand_from, rand_scale, seed, start_id},
        PackTile<output(dfb::intermed, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled)>{
            intermed_dfb});
}

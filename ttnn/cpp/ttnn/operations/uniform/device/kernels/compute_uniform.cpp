// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/rand.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    using namespace compute_kernel_lib;

    DataflowBuffer output_dfb(dfb::out);

    // Every core draws from the same keyed stream: a value depends on the seed and its tile's index in the stream.
    const uint32_t seed = get_arg(args::seed);
    union {
        float f;
        uint32_t u;
    } f2u_lower_bound, f2u_upper_bound, f2u_scale;
    f2u_lower_bound.u = get_arg(args::lower_bound);
    f2u_upper_bound.u = get_arg(args::upper_bound);
    // The host supplies inclusive endpoints that are representable in the
    // destination dtype. Choose the largest scale whose rounded endpoint does
    // not exceed the upper bound, avoiding a clamp in the SFPU hot loop.
    f2u_scale.f = f2u_upper_bound.f - f2u_lower_bound.f;
    if (f2u_lower_bound.f + f2u_scale.f > f2u_upper_bound.f && f2u_scale.u != 0) {
        --f2u_scale.u;
    }
    // This core's first tile in the stream: the device's first tile (rand on a sharded mesh) plus the core's.
    const uint32_t start_id = get_arg(args::device_tile_offset) + get_arg(args::start_id);
    const uint32_t num_tiles = get_arg(args::num_tiles);

    compute_kernel_hw_startup(dfb::out, dfb::out);

    eltwise_chain(
        IterationShape::tiles(num_tiles),
        RandKeyedTile<Dst::D0>{f2u_lower_bound.u, f2u_scale.u, seed, start_id},
        PackTile<output(dfb::out, ReservePolicy::PerTile, PushPolicy::PerTile, DataFormatReconfig::Disabled)>{
            output_dfb});
}

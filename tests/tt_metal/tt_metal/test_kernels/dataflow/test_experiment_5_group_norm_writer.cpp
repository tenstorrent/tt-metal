// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_groups = get_arg(args::num_groups);
    constexpr std::uint32_t num_channels = get_arg(args::num_channels);
    constexpr std::uint32_t spatial_size = get_arg(args::spatial_size);
    const std::uint32_t start_spatial_tile = get_arg(args::start_spatial_tile);
    const std::uint32_t num_spatial_tiles = get_arg(args::num_spatial_tiles);
    const std::uint32_t start_channel_tile = get_arg(args::start_channel_tile);
    const std::uint32_t num_channel_tiles = get_arg(args::num_channel_tiles);

    const auto out_accessor = TensorAccessor(tensor::out);
    DataflowBuffer dfb_out(dfb::out);
    Noc noc;

    // TODO: write the normalized block tiles from dfb_out to out

    dfb_out.finish();
    dfb_out.write_barrier(noc);
}

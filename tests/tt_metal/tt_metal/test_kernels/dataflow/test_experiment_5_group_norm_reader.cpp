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
    constexpr std::uint32_t mask_width_tiles = get_arg(args::mask_width_tiles);
    constexpr std::uint32_t use_negative_mask = get_arg(args::use_negative_mask);
    const std::uint32_t start_spatial_tile = get_arg(args::start_spatial_tile);
    const std::uint32_t num_spatial_tiles = get_arg(args::num_spatial_tiles);
    const std::uint32_t start_channel_tile = get_arg(args::start_channel_tile);
    const std::uint32_t num_channel_tiles = get_arg(args::num_channel_tiles);

    const auto in_accessor = TensorAccessor(tensor::in);
    const auto gamma_accessor = TensorAccessor(tensor::gamma);
    const auto beta_accessor = TensorAccessor(tensor::beta);
    const auto input_mask_accessor = TensorAccessor(tensor::input_mask);
    const auto negative_mask_accessor = TensorAccessor(tensor::negative_mask);
    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_gamma(dfb::gamma);
    DataflowBuffer dfb_beta(dfb::beta);
    DataflowBuffer dfb_input_mask(dfb::input_mask);
    DataflowBuffer dfb_negative_mask(dfb::negative_mask);
    Noc noc;

    // TODO: read the input mask tiles (and negative mask tiles when use_negative_mask) into their DFBs
    // TODO: read the input block into dfb_in for the statistics pass (sum, then sum of squares)
    // TODO: read the gamma and beta tiles of the block's channels
    // TODO: read the input block into dfb_in again for the normalize pass

    dfb_in.finish();
    dfb_gamma.finish();
    dfb_beta.finish();
    dfb_input_mask.finish();
    dfb_negative_mask.finish();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_groups = get_arg(args::num_groups);
    constexpr std::uint32_t num_channels = get_arg(args::num_channels);
    constexpr std::uint32_t spatial_size = get_arg(args::spatial_size);
    constexpr std::uint32_t mask_width_tiles = get_arg(args::mask_width_tiles);
    constexpr std::uint32_t use_negative_mask = get_arg(args::use_negative_mask);
    constexpr std::uint32_t epsilon_bits = get_arg(args::epsilon);
    const std::uint32_t start_spatial_tile = get_arg(args::start_spatial_tile);
    const std::uint32_t num_spatial_tiles = get_arg(args::num_spatial_tiles);
    const std::uint32_t start_channel_tile = get_arg(args::start_channel_tile);
    const std::uint32_t num_channel_tiles = get_arg(args::num_channel_tiles);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_gamma(dfb::gamma);
    DataflowBuffer dfb_beta(dfb::beta);
    DataflowBuffer dfb_input_mask(dfb::input_mask);
    DataflowBuffer dfb_negative_mask(dfb::negative_mask);
    DataflowBuffer dfb_out(dfb::out);

    // TODO: per group, mask the input tiles and reduce them to the group mean
    // TODO: per group, reduce the masked squared deviations to the variance, add epsilon, take the inverse sqrt
    // TODO: normalize each input tile with its groups' mean and inverse std, multiply by gamma, add beta, pack to
    // dfb_out

    dfb_in.finish();
    dfb_gamma.finish();
    dfb_beta.finish();
    dfb_input_mask.finish();
    dfb_negative_mask.finish();
    dfb_out.finish();
}

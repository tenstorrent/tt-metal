// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "experimental/kernel_args.h"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    const auto num_tiles = get_arg(args::num_tiles);

    DataflowBuffer cb_x_obj(dfb::x);
    DataflowBuffer cb_clip_coef_clamped_obj(dfb::clip_coef_clamped);
    DataflowBuffer cb_y_obj(dfb::y);

    compute_kernel_hw_startup(dfb::x, dfb::clip_coef_clamped, dfb::y);

    ckl::mul<
        ckl::input(dfb::x, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, ckl::DataFormatReconfig::Disabled),
        ckl::input(
            dfb::clip_coef_clamped,
            ckl::BroadcastDim::Scalar,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::AtEnd,
            ckl::DataFormatReconfig::Disabled),
        ckl::output(dfb::y, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, ckl::DataFormatReconfig::Disabled)>(
        ckl::IterationShape::tiles(num_tiles), cb_x_obj, cb_clip_coef_clamped_obj, cb_y_obj);
}

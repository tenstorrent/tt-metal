// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_hw_startup.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    constexpr auto num_tiles = get_arg(args::num_tiles);
    DataflowBuffer dfb_src_obj(dfb::src);
    DataflowBuffer dfb_dst_obj(dfb::dst);

    compute_kernel_hw_startup(dfb::src, dfb::dst);

    constexpr auto in_spec = compute_kernel_lib::input(
        dfb::src,
        compute_kernel_lib::WaitPolicy::PerTile,
        compute_kernel_lib::PopPolicy::PerTile,
        compute_kernel_lib::DataFormatReconfig::Disabled);
    constexpr auto out_spec = compute_kernel_lib::output(
        dfb::dst,
        compute_kernel_lib::ReservePolicy::PerTile,
        compute_kernel_lib::PushPolicy::PerTile,
        compute_kernel_lib::DataFormatReconfig::Disabled);

#ifdef ROUND_FP32_TO_BF16
    // fp32 -> bf16: round ties to even via the SFPU typecast to match typecast/moreh_arange/host (#70123).
    // High-mantissa NaN payloads (>= 0x7FFF8000) round to signed zero instead of inf here, tracked in #72048.
    compute_kernel_lib::typecast<in_spec, out_spec>(
        compute_kernel_lib::IterationShape::tiles(num_tiles), dfb_src_obj, dfb_dst_obj);
#else
    compute_kernel_lib::copy<in_spec, out_spec>(
        compute_kernel_lib::IterationShape::tiles(num_tiles), dfb_src_obj, dfb_dst_obj);
#endif
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_to_memory_config general path, dtype conversion (dtype= given and different from the input's, TILE layout):
// every tile the reader lands in cb_convert_in (input format) is unpacked and packed into cb_convert_out (target
// format) by the kernel_lib copy chain; the writer drains cb_convert_out. Hardware startup configures the formats of
// the one CB pair, so the chain does no format reconfig.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    constexpr uint32_t cb_convert_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_convert_out = get_compile_time_arg_val(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    DataflowBuffer convert_in(cb_convert_in);
    DataflowBuffer convert_out(cb_convert_out);
    compute_kernel_hw_startup(cb_convert_in, cb_convert_out);

    compute_kernel_lib::copy<
        compute_kernel_lib::input(
            cb_convert_in,
            compute_kernel_lib::WaitPolicy::PerTile,
            compute_kernel_lib::PopPolicy::PerTile,
            compute_kernel_lib::DataFormatReconfig::Disabled),
        compute_kernel_lib::output(
            cb_convert_out,
            compute_kernel_lib::ReservePolicy::PerTile,
            compute_kernel_lib::PushPolicy::PerTile,
            compute_kernel_lib::DataFormatReconfig::Disabled)>(
        compute_kernel_lib::IterationShape::tiles(num_tiles), convert_in, convert_out);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

namespace ckl = compute_kernel_lib;

void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_tiles);
    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::out);

    // Flips the sign bit in Dest, so the result is exact for every format Dest holds exactly.
    ckl::unary<ckl::Negative<>, ckl::input(dfb::in), ckl::output(dfb::out)>(
        ckl::IterationShape::tiles(num_tiles), dfb_in, dfb_out);
}

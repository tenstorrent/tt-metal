// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_clone dtype conversion (clone(x, dtype=...) with a TILE dtype other than x's): each tile is
// unpacked from the input CB's format and packed in the output CB's format. The kernel_lib copy helper
// owns the CB handshakes, the DEST window and the format reconfig; the formats come from the CBs.
// CT args: input CB, output CB. RT arg 0: tiles this core converts (the reader's push count).

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"

void kernel_main() {
    constexpr uint32_t cb_convert_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_convert_out = get_compile_time_arg_val(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    DataflowBuffer dfb_in(cb_convert_in);
    DataflowBuffer dfb_out(cb_convert_out);

    compute_kernel_hw_startup(cb_convert_in, cb_convert_out);
    compute_kernel_lib::copy<compute_kernel_lib::input(cb_convert_in), compute_kernel_lib::output(cb_convert_out)>(
        compute_kernel_lib::IterationShape::tiles(num_tiles), dfb_in, dfb_out);
}

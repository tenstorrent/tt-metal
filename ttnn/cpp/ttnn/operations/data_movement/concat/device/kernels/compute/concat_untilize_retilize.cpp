// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "experimental/kernel_args.h"

// Per band: untilize every input tile into its own row-major 32x32 block (width 1 keeps the
// helper geometry independent of per-input widths -- the writer's assembler does all the
// column math), then retilize the assembled full-width band the writer built in asm_band.
void kernel_main() {
    constexpr uint32_t total_in_wt = get_arg(args::total_in_wt);
    constexpr uint32_t out_wt = get_arg(args::out_wt);
    constexpr bool fp32_lossless = get_arg(args::fp32_lossless) != 0;

    const uint32_t num_bands = get_arg(args::num_bands);

    DataflowBuffer in(dfb::in), rm(dfb::rm), asm_buf(dfb::asm_band), out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::rm);

    for (uint32_t b = 0; b < num_bands; ++b) {
        compute_kernel_lib::untilize<1, dfb::in, dfb::rm>(in, rm, total_in_wt);
        compute_kernel_lib::tilize<
            out_wt,
            dfb::asm_band,
            dfb::out,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
            fp32_lossless ? compute_kernel_lib::tilize_config::Fp32Mode::Lossless
                          : compute_kernel_lib::tilize_config::Fp32Mode::Fast>(asm_buf, out, 1);
    }
}

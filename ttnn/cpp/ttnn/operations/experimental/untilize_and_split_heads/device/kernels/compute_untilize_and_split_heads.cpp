// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Untilizes one page at a time: the D/32 tiles of a (b, h, tile_row) become 32
// rows of D values, which is the page the writer stores as is.

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"

constexpr uint32_t TILES_PER_PAGE = get_arg(args::tiles_per_page);

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::out);
    compute_kernel_lib::untilize<
        TILES_PER_PAGE,
        dfb::in,
        dfb::out,
        compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(in, out, num_pages);
}

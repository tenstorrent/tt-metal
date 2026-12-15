// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Compute kernel of tests/ttnn/unit_tests/kernel_lib/test_eltwise_headers_metal2.py: one eltwise chain that copies
// each input tile into DEST, runs the elements under test and packs D0. Metal 2.0 bindings, those of
// eltwise_sfpu_metal2.cpp: dfb::in, dfb::out, args::num_tiles.
//
// Defines, set by the test:
//   CKL_HEADER         the library header under test, as a quoted include path;
//   CKL_ELEMENTS       the elements between the copy and the pack, e.g. `MulUnary<>{0x40000000u}`;
//   CKL_SECOND_INPUT   when defined, the kernel is also bound to dfb::in_b, whose tile goes to D1;
//   CKL_NO_RECONFIG    when defined, the copies and the pack do not reconfigure data formats (32-bit
//                      operands unpacked to DEST).

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include CKL_HEADER

void kernel_main() {
    using namespace compute_kernel_lib;
#ifdef CKL_NO_RECONFIG
    constexpr auto reconfig = DataFormatReconfig::Disabled;
#else
    constexpr auto reconfig = DataFormatReconfig::Enabled;
#endif
    const uint32_t num_tiles = get_arg(args::num_tiles);
    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);
    constexpr auto in = input(dfb::in, WaitPolicy::PerTile, PopPolicy::PerTile, reconfig);
    constexpr auto out = output(dfb::out, ReservePolicy::PerTile, PushPolicy::PerTile, reconfig);
#ifdef CKL_SECOND_INPUT
    DataflowBuffer dfb_in_b(dfb::in_b);
    constexpr auto in_b = input(dfb::in_b, WaitPolicy::PerTile, PopPolicy::PerTile, reconfig);
    compute_kernel_hw_startup(dfb::in, dfb::in_b, dfb::out);
    eltwise_chain(
        IterationShape::tiles(num_tiles),
        CopyTile<in, Dst::D0>{dfb_in},
        CopyTile<in_b, Dst::D1>{dfb_in_b},
        CKL_ELEMENTS,
        PackTile<out>{dfb_out});
#else
    compute_kernel_hw_startup(dfb::in, dfb::out);
    eltwise_chain(
        IterationShape::tiles(num_tiles), CopyTile<in, Dst::D0>{dfb_in}, CKL_ELEMENTS, PackTile<out>{dfb_out});
#endif
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"  // pack_tile (legacy CB-id API, kept identical to the legacy kernel)
#include "api/compute/experimental/2_0/transpose.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/cb_operand_helpers.h"
#include "api/dataflow/dataflow_buffer.h"

// Id-free (2.0) transpose kernel: per tile, unpack+transpose c_0 directly into DST (via
// ckernel::experimental::transpose_init / ckernel::experimental::transpose_tile), pack -> c_16. IDENTICAL to
// transpose_legacy.cpp except the transpose init/op calls take an LLKOperand instead of a CB id. pack_tile
// stays the legacy CB-id API so the differential isolates transpose_init/transpose_tile. Output must be
// bit-for-bit identical to the legacy kernel.
void kernel_main() {
    std::uint32_t per_core_tile_cnt = get_compile_time_arg_val(0);

    DataflowBuffer cb0(dfb::in0);
    DataflowBuffer cb16(dfb::out);

    constexpr auto in_cb = ckernel::experimental::Cb<dfb::in0>{};
    constexpr auto in_desc = ckernel::experimental::to_llk_mem_descriptor(in_cb);
    using SrcOp = ckernel::experimental::LLKOperand<static_cast<DataFormat>(in_desc.format), in_desc.shape>;

    compute_kernel_hw_startup(dfb::in0, dfb::out);
    ckernel::experimental::transpose_init(SrcOp(in_cb.read_address()));

    for (std::uint32_t b = 0; b < per_core_tile_cnt; ++b) {
        tile_regs_acquire();
        cb0.wait_front(1);
        cb16.reserve_back(1);

        ckernel::experimental::transpose_tile(SrcOp(in_cb.read_address()), 0, 0);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dfb::out);

        cb0.pop_front(1);
        cb16.push_back(1);
        tile_regs_release();
    }
}

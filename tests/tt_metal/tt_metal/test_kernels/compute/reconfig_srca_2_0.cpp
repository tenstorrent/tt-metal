// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"                   // legacy copy_tile OP (the copy-into-DST op stays CB-id)
#include "api/compute/experimental/2_0/tile_move_copy.h"  // id-free copy_init
#include "api/compute/experimental/2_0/reconfig_data_format.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/cb_operand_helpers.h"

// Id-free (2.0) reconfig kernel: IDENTICAL to reconfig_srca_legacy.cpp except the per-tile SrcA reconfig
// uses ckernel::experimental::reconfig_data_format_srca (no CB id) instead of the legacy CB-id call. copy_tile /
// pack_tile stay the legacy CB-id API so the differential isolates reconfig_data_format_srca. The operand
// passed in carries c_0's OWN format/geometry (matched-format reconfig, same as the legacy kernel) -- this
// must reprogram SrcA without corrupting the copy that follows. Output must be bit-for-bit identical to the
// legacy kernel.
void kernel_main() {
    std::uint32_t per_core_tile_cnt = get_compile_time_arg_val(0);

    DataflowBuffer cb0(dfb::in0);
    DataflowBuffer cb16(dfb::out);

    constexpr auto in_cb = ckernel::experimental::Cb<dfb::in0>{};
    constexpr auto in_desc = ckernel::experimental::to_llk_mem_descriptor(in_cb);
    using InOp = ckernel::experimental::LLKOperand<static_cast<DataFormat>(in_desc.format), in_desc.shape>;

    compute_kernel_hw_startup(dfb::in0, dfb::out);
    // Id-free copy-into-DST init from the input CB (c_0); the copy_tile OP below stays the legacy CB-id call.
    ckernel::experimental::copy_init(InOp(in_cb.read_address()));

    for (std::uint32_t b = 0; b < per_core_tile_cnt; ++b) {
        tile_regs_acquire();
        cb0.wait_front(1);
        cb16.reserve_back(1);

        ckernel::experimental::reconfig_data_format_srca(InOp(in_cb.read_address()));
        copy_tile(dfb::in0, 0, 0);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dfb::out);

        cb0.pop_front(1);
        cb16.push_back(1);
        tile_regs_release();
    }
}

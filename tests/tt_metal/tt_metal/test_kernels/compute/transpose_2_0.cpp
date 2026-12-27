// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"  // pack_tile (legacy CB-id API, kept identical to the legacy kernel)
#include "api/compute/transpose_dest.h"
#include "api/compute/experimental/2_0/tile_move_copy.h"
#include "api/compute/experimental/2_0/transpose.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/cb_operand_helpers.h"
#include "api/dataflow/circular_buffer.h"

// Id-free (2.0) transpose kernel, per tile c_0 -> DST -> c_16. pack_tile stays the legacy CB-id API.
// - 16-bit register format: experimental::transpose_init / transpose_tile (unpack + transpose into SrcA, then an FPU
//   copy into DST). Identical to transpose_legacy.cpp except the transpose calls take an LLKOperand; output must be
//   bit-for-bit identical to the legacy kernel.
// - 32-bit register format (Float32 at fp32 Dest): copy_direct_to_dest_block under one Dest borrow, then the legacy
//   Dest-only transpose_dest (as transpose_wh_dest.cpp).
void kernel_main() {
    std::uint32_t per_core_tile_cnt = get_compile_time_arg_val(0);

    CircularBuffer cb0(tt::CBIndex::c_0);
    CircularBuffer cb16(tt::CBIndex::c_16);

    constexpr auto in_cb = experimental::Cb<tt::CBIndex::c_0>{};
    constexpr auto in_desc = experimental::to_llk_mem_descriptor(in_cb);
    constexpr auto format = static_cast<DataFormat>(in_desc.format);
    using SrcOp = experimental::LLKOperand<format, in_desc.shape>;
    constexpr bool direct = experimental::is_unpack_to_dest<format, DST_ACCUM_MODE>();

    compute_kernel_hw_startup(tt::CBIndex::c_0, tt::CBIndex::c_16);
    if constexpr (!direct) {
        experimental::transpose_init(SrcOp(in_cb.read_address()));
    }

    for (std::uint32_t b = 0; b < per_core_tile_cnt; ++b) {
        tile_regs_acquire();
        cb0.wait_front(1);
        cb16.reserve_back(1);

        if constexpr (direct) {
            // Re-init per block: transpose_dest_init reprograms math.
            experimental::copy_direct_to_dest_init(SrcOp(in_cb.read_address()));
            ckernel::experimental::tile_regs_borrow<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
            experimental::copy_direct_to_dest_block<1, 1>(SrcOp(in_cb.read_address()), 0);
            ckernel::experimental::tile_regs_return<ckernel::DstClient::MATH, ckernel::DstClient::UNPACK>();
            transpose_dest_init<true /*is_32bit*/, true /*transpose_of_faces*/>();
            transpose_dest<true /*is_32bit*/, true /*transpose_of_faces*/>(0);
        } else {
            experimental::transpose_tile(SrcOp(in_cb.read_address()), 0, 0);
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, tt::CBIndex::c_16);

        cb0.pop_front(1);
        cb16.push_back(1);
        tile_regs_release();
    }
}

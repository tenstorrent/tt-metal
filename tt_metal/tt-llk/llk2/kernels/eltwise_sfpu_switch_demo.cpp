// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 switch demo ONLY (test-only, drop with its commit): a functional twin of the 1.0 kernel
// ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/compute/eltwise_sfpu.cpp, whose code below is identical.
// It exists so that the example op (ttnn.composite_example) can show the switch selecting a kernel under
// tt_metal/tt-llk/llk2/kernels/. It is not an LLK 2.0 kernel.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rdiv.h"
#include "api/compute/eltwise_unary/rpow.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/mul_int_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main()
{
    std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);

    constexpr auto cb_input  = tt::CBIndex::c_0;
    constexpr auto cb_output = tt::CBIndex::c_2;

    DataflowBuffer dfb_in(cb_input);
    DataflowBuffer dfb_out(cb_output);

    compute_kernel_hw_startup(cb_input, cb_output);
    copy_init(cb_input);
    for (std::uint32_t i = 0; i < num_tiles; ++i)
    {
        tile_regs_acquire();

        dfb_in.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(cb_input, 0, 0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

#ifdef SFPU_OP_CHAIN_0
        SFPU_OP_CHAIN_0
#endif

        tile_regs_commit();
        tile_regs_wait();

        pack_tile(0, cb_output);

        dfb_in.pop_front(1);
        dfb_out.push_back(1);

        tile_regs_release();
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu_scalar.cpp
// (SFPU add / sub / mul of a tensor and a scalar), for the forms BinaryNgDeviceOperation's factory selects (binary_ng.h;
// SCALAR_IS_LHS = 0). The writer fills one tile with the scalar into c_1; it is waited for once and popped at the end.
// Runtime arg 0: num_tiles. Per tile: wait a (c_0), copy it to Dest tile 0 and the scalar tile to Dest tile 1,
// a OP scalar on the SFPU, pack tile 0 into c_2.

#include <cstdint>

#include "tt_metal/tt-llk/llk2/kernels/binary_ng/binary_ng.h"

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    using namespace llk2_binary_ng;

    const std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);
    prepare_sfpu(); // every thread configures its ops up front (spec A1 scope form); the tiles keep it

    CircularBuffer cb_a(tt::CBIndex::c_0);
    CircularBuffer cb_scalar(tt::CBIndex::c_1);
    CircularBuffer cb_out(tt::CBIndex::c_2);

    auto xs = llk::wait_front<b_spec>(cb_scalar);
    for (std::uint32_t t = 0; t < num_tiles; ++t)
    {
        auto xa = llk::wait_front<a_spec>(cb_a);
        sfpu_tile<true>(xa, xs, cb_out);
        llk::release(xa);
    }
    llk::release(xs);
}

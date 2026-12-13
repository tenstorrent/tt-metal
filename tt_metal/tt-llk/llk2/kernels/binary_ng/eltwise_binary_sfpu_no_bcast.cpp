// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu_no_bcast.cpp
// (SFPU add / sub / mul of two equal-shaped tensors; also the reader-broadcast row case), for the forms
// BinaryNgDeviceOperation's factory selects (binary_ng.h).
// Runtime arg 0: num_tiles. Per tile: wait a (c_0) and b (c_1), copy them to Dest tiles 0 and 1, a OP b on the SFPU,
// pack tile 0 into c_2.

#include <cstdint>

#include "tt_metal/tt-llk/llk2/kernels/binary_ng/binary_ng.h"

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    using namespace llk2_binary_ng;

    const std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);
    prepare_sfpu(); // every thread configures its ops up front (spec A1 scope form); the tiles keep it

    CircularBuffer cb_a(tt::CBIndex::c_0);
    CircularBuffer cb_b(tt::CBIndex::c_1);
    CircularBuffer cb_out(tt::CBIndex::c_2);

    for (std::uint32_t t = 0; t < num_tiles; ++t)
    {
        auto xa = llk::wait_front<a_spec>(cb_a);
        auto xb = llk::wait_front<b_spec>(cb_b);
        sfpu_tile<true>(xa, xb, cb_out);
        llk::release(xa);
        llk::release(xb);
    }
}

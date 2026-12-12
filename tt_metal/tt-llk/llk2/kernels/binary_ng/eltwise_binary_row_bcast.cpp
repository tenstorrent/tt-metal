// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels_ng/compute/eltwise_binary_row_bcast.cpp
// (FPU add / sub / mul where one operand is one tile row: the LLK row broadcast), for the forms
// BinaryNgDeviceOperation's factory selects (binary_ng.h). SRC_BCAST_B = 1: b (c_1) is the row, staged in c_6;
// SRC_BCAST = 1: a (c_0) is the row, staged in c_5.
// Runtime arg 0: num_tiles. Per output tile, as 1.0: wait the row operand's tile, copy<{.bcast = Row}> into a Dest
// section (1.0 unary_bcast<ROW>), pack it into the staging CB, push it, release the section, pop the row tile; then
// wait a and b (one of them the staged tile), a OP b by the FPU into one Dest tile, pack into c_2, pop both.

#include <cstdint>

#include "tt_metal/tt-llk/llk2/kernels/binary_ng/binary_ng.h"

#if SRC_BCAST == SRC_BCAST_B
#error "binary_ng 2.0 eltwise_binary_row_bcast: exactly one of SRC_BCAST and SRC_BCAST_B"
#endif

namespace
{

using namespace llk2_binary_ng;

#if SRC_BCAST_B
constexpr llk::DataFormat row_format = b_format;
constexpr tt::CBIndex row_cb         = tt::CBIndex::c_1;
constexpr tt::CBIndex staged_cb      = tt::CBIndex::c_6;
constexpr tt::CBIndex lhs_cb         = tt::CBIndex::c_0;
constexpr tt::CBIndex rhs_cb         = staged_cb;
#else
constexpr llk::DataFormat row_format = a_format;
constexpr tt::CBIndex row_cb         = tt::CBIndex::c_0;
constexpr tt::CBIndex staged_cb      = tt::CBIndex::c_5;
constexpr tt::CBIndex lhs_cb         = staged_cb;
constexpr tt::CBIndex rhs_cb         = tt::CBIndex::c_1;
#endif
constexpr const llk::Spec& row_spec = llk::l1_spec<32, 32, row_format>; // the staging CB has the row operand's format

constexpr llk::copy_modifiers row_bcast   = llk::copy_modifiers {false, llk::Broadcast::Row};
constexpr llk::DataFormat row_dest_format = llk::copy_dest_format(row_spec, row_bcast, llk::kernel_settings);
constexpr const llk::Spec& row_dest_spec  = llk::dst_spec<32, 32, row_dest_format>;
using RowRing                             = llk::DestRing<row_dest_spec>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t num_tiles = get_arg_val<std::uint32_t>(0);

    CircularBuffer cb_row(row_cb);
    CircularBuffer cb_staged(staged_cb);
    CircularBuffer cb_lhs(lhs_cb);
    CircularBuffer cb_rhs(rhs_cb);
    CircularBuffer cb_out(tt::CBIndex::c_2);

    for (std::uint32_t t = 0; t < num_tiles; ++t)
    {
        // The row operand's row 0 spread over the tile, staged.
        {
            auto xr = llk::wait_front<row_spec>(cb_row);
            auto st = llk::reserve_back<row_spec>(cb_staged);
            auto d  = llk::reserve_back<RowRing>();
            llk::pack(llk::copy<row_bcast>(xr, d), st);
            llk::release(d);
            llk::release(st);
            llk::release(xr);
        }

        auto xa = llk::wait_front<a_spec>(cb_lhs);
        auto xb = llk::wait_front<b_spec>(cb_rhs);
        fpu_tile(xa, xb, cb_out);
        llk::release(xa);
        llk::release(xb);
    }
}

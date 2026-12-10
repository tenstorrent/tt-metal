// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add, regime broadcast_resident_operand on the vector unit: the row- and column-broadcast adds of the SFPU, as chain
// elements of the kernel library (DEST-only binary ops on the library's BinaryOp base, like AddBinary), so the chain
// keeps owning the ring handshakes, the DEST section and the init.
//
// Where they are used (add_compute.cpp): every broadcast of float32 operands (ADD_SFPU), and the pair in
// which each operand is the smaller in one dimension (a column operand beside a row operand) for every dtype, which
// the FPU cannot do in one pass (it broadcasts srcB only).
//
// Why new elements and not library ones: the FPU broadcasts (BinaryFpu with BroadcastDim::Row / Col / Scalar) read
// both operands through the 19-bit source registers, which is not exact in float32 (and a float32 sum must be), and
// UnaryBcast broadcasts through the same registers, also with UnpackToDest (its math step moves DEST through srcB:
// tt_llk_quasar/llk_lib/llk_math_unary_broadcast.h). The library has no SFPU broadcast element; the API has the calls
// (api/compute/sfpu_binary_bcast.h): DST[In0][r][c] += DST[In1][0][c] (row) or DST[In1][r][0] (column), in float32.
// What would close the gap: an SfpuBcastBinary<Op, Dim> element in kernel_lib/eltwise/binary/sfpu.

#pragma once

#include "api/compute/sfpu_binary_bcast.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

namespace add_sfpu {

namespace ckl = compute_kernel_lib;

// D[In0] += row 0 of D[In1], over all 32 rows; the result is in place in In0.
template <ckl::Dst In0 = ckl::Dst::D0, ckl::Dst In1 = ckl::Dst::D1>
struct AddRowBroadcast : ckl::BinaryOp<AddRowBroadcast<In0, In1>, In0, In1, In0> {
    static ALWI void init() { ckernel::sfpu_add_bcast_row_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        ckernel::sfpu_add_bcast_row(ckl::to_u32(In0) + slot_offset, ckl::to_u32(In1) + slot_offset);
    }
};

// D[In0] += column 0 of D[In1], over all 32 columns; the result is in place in In0.
template <ckl::Dst In0 = ckl::Dst::D0, ckl::Dst In1 = ckl::Dst::D1>
struct AddColBroadcast : ckl::BinaryOp<AddColBroadcast<In0, In1>, In0, In1, In0> {
    static ALWI void init() { ckernel::sfpu_add_bcast_col_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        ckernel::sfpu_add_bcast_col(ckl::to_u32(In0) + slot_offset, ckl::to_u32(In1) + slot_offset);
    }
};

}  // namespace add_sfpu

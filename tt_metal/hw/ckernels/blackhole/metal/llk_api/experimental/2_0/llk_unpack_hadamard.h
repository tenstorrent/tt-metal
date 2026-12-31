// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "experimental/llk_unpack_hadamard_api.h"  // legacy CB-id API + the _llk_unpack_hadamard_h128 cores
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK HADAMARD H128 -- LLKOperand (id-free, compile-time NTTP) overloads
 *
 * Same function names as the CB-id API, distinguished by taking h16's LLKMemDescriptor as the first NTTP.
 * They take L1 addresses (16-byte words, the cb_read_address convention) in place of CB ids and tile
 * indices, and check h16's contract on its descriptor at compile time.
 *************************************************************************/

// h16's contract, checked by both calls: the cores unpack one full 16x16 bf16 face from h16's address, so a
// partial face would read past the operand.
template <ckernel::experimental::LLKMemDescriptor H16_DESC>
constexpr void llk_unpack_hadamard_h128_check_h16() {
    static_assert(
        H16_DESC.shape.total_num_faces() == 1 && H16_DESC.shape.face_r_dim == FACE_R_DIM &&
            H16_DESC.shape.face_c_dim == FACE_C_DIM,
        "Hadamard H128 unpack requires h16 to be a single full 16x16 face");
    static_assert(H16_DESC.format == DataFormat::Float16_b, "Hadamard H128 math is bf16-only; h16 must be bfloat16");
}

template <ckernel::experimental::LLKMemDescriptor H16_DESC>
inline void llk_unpack_hadamard_h128_init(const std::uint32_t h16_address) {
    SAN_HOOK(unsupported());
    llk_unpack_hadamard_h128_check_h16<H16_DESC>();
    _llk_unpack_hadamard_h128_init_(h16_address);
}

// in_address: where the HADAMARD_H128_INPUT_DATUMS input read starts.
template <ckernel::experimental::LLKMemDescriptor H16_DESC>
inline void llk_unpack_hadamard_h128(const std::uint32_t h16_address, const std::uint32_t in_address) {
    SAN_HOOK(unsupported());
    llk_unpack_hadamard_h128_check_h16<H16_DESC>();
    WAYPOINT("UPHW");
    _llk_unpack_hadamard_h128_(h16_address, in_address, 0, 0, 0, 0);
    WAYPOINT("UPHD");
}

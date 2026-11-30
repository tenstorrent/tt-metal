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
 * indices, and check h16's single-face bf16 contract on its descriptor at compile time.
 *************************************************************************/

template <ckernel::experimental::LLKMemDescriptor H16_DESC>
inline void llk_unpack_hadamard_h128_init(const std::uint32_t h16_address) {
    SAN_HOOK(unsupported());
    static_assert(H16_DESC.shape.total_num_faces() == 1, "Hadamard H128 unpack requires single-face h16 operand");
    static_assert(H16_DESC.format == DataFormat::Float16_b, "Hadamard H128 math is bf16-only; h16 must be bfloat16");
    _llk_unpack_hadamard_h128_init_(h16_address);
}

// in_address: where the HADAMARD_H128_INPUT_DATUMS input read starts.
template <ckernel::experimental::LLKMemDescriptor H16_DESC>
inline void llk_unpack_hadamard_h128(const std::uint32_t h16_address, const std::uint32_t in_address) {
    SAN_HOOK(unsupported());
    WAYPOINT("UPHW");
    _llk_unpack_hadamard_h128_(h16_address, in_address, 0, 0, 0, 0);
    WAYPOINT("UPHD");
}

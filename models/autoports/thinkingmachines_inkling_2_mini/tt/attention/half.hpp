// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/experimental/2_0/reconfig_data_format.h"

namespace ink::attn {
// The TTNN tensors carry opaque 16-bit storage. Both src registers must use
// the same exponent width. Matmul maps RHS to srcA and LHS to srcB.
inline void half_inputs() {
    constexpr ckernel::TensorShape shape{16, 16, 2, 2};
    using Half = ckernel::experimental::LLKOperand<DataFormat::Float16, shape>;
    ckernel::experimental::reconfig_data_format_srca(Half(0));
    ckernel::experimental::reconfig_data_format_srcb(Half(0));
}
}  // namespace ink::attn

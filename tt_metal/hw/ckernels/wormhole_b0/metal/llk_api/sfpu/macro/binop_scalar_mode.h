// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace llk::sfpu {

/// Operation BinopScalar applies between each element x and the scalar s.
enum class BinopScalarMode {
    Add,   ///< x + s
    Sub,   ///< x - s
    Mul,   ///< x * s
    Div,   ///< x * s: the caller passes s = 1 / divisor
    Rsub,  ///< s - x
};

}  // namespace llk::sfpu

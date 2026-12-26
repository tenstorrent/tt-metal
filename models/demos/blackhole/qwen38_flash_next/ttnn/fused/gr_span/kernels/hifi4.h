// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The FPU multiplies of gr_span that need every mantissa bit of both operands, at HiFi4 inside kernels whose other
// matmuls run at the kernel's own fidelity.  Each init programs the math thread for its op, as the stock ones do.

#pragma once

#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"

namespace hifi4 {

ALWI void mul_init(uint32_t a, uint32_t b) {
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(a, b, Transpose::None)));
    MATH((
        llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(a, b, true)));
}

// dst += a[ia] * b[ib]
ALWI void mul(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t dst) {
    UNPACK((llk_unpack_AB(a, b, ia, ib)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::NONE,
          DST_ACCUM_MODE,
          MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

ALWI void mul_col_init(uint32_t a, uint32_t b) {
    UNPACK((llk_unpack_AB_init<BroadcastType::COL>(a, b)));
    MATH(
        (llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi4>(a, b, true)));
}

// dst += a[ia] * column 0 of b[ib]
ALWI void mul_col(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::COL>(a, b, ia, ib)));
    MATH((llk_math_eltwise_binary<
          EltwiseBinaryType::ELWMUL,
          BroadcastType::COL,
          DST_ACCUM_MODE,
          MathFidelity::HiFi4,
          EltwiseBinaryReuseDestType::NONE>(a, b, dst, true)));
}

ALWI void mm_init(uint32_t a, uint32_t b, uint32_t transpose = 0) {
    UNPACK((llk_unpack_AB_matmul_init(a, b, transpose)));
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(a, b, transpose)));
}

// dst += a[ia] x b[ib] (b transposed when mm_init said so)
ALWI void mm(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(a, b, ia, ib)));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(dst)));
}

}  // namespace hifi4

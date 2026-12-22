// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"

// Op headers follow the macros header: they rely on its declarations.
#include "llk_sfpu/ckernel_sfpu_abs.h"
#include "llk_sfpu/ckernel_sfpu_activations.h"
#include "llk_sfpu/ckernel_sfpu_add.h"
#include "llk_sfpu/ckernel_sfpu_add1.h"
#include "llk_sfpu/ckernel_sfpu_atan2.h"
#include "llk_sfpu/ckernel_sfpu_binary.h"
#include "llk_sfpu/ckernel_sfpu_binary_comp.h"
#include "llk_sfpu/ckernel_sfpu_cast_fp32_to_fp16a.h"
#include "llk_sfpu/ckernel_sfpu_cbrt.h"
#include "llk_sfpu/ckernel_sfpu_digamma.h"
#include "llk_sfpu/ckernel_sfpu_erfc.h"
#include "llk_sfpu/ckernel_sfpu_exp2.h"
#include "llk_sfpu/ckernel_sfpu_expm1.h"
#include "llk_sfpu/ckernel_sfpu_i1.h"
#include "llk_sfpu/ckernel_sfpu_identity.h"
#include "llk_sfpu/ckernel_sfpu_lgamma.h"
#include "llk_sfpu/ckernel_sfpu_log.h"
#include "llk_sfpu/ckernel_sfpu_mish.h"
#include "llk_sfpu/ckernel_sfpu_negative.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid.h"
#include "llk_sfpu/ckernel_sfpu_sign.h"
#include "llk_sfpu/ckernel_sfpu_silu.h"
#include "llk_sfpu/ckernel_sfpu_tanh_derivative.h"
#include "llk_sfpu/ckernel_sfpu_tanhshrink.h"
#include "llk_sfpu/ckernel_sfpu_trigonometry.h"
#include "sfpu_srcs_test_helpers.h"

namespace test_utils
{

// Op tag of a unary SfpuType, as srcs_unary_op<OP>::type. To add an op: include its header and add one line below.
template <SfpuType OP>
struct srcs_unary_op;

#define SRCS_UNARY_OP(SFPU_TYPE, ...)          \
    template <>                                \
    struct srcs_unary_op<SfpuType::SFPU_TYPE>  \
    {                                          \
        using type = ckernel::op::__VA_ARGS__; \
    }

SRCS_UNARY_OP(abs, Abs);
SRCS_UNARY_OP(acos, Acos);
SRCS_UNARY_OP(acosh, Acosh);
SRCS_UNARY_OP(add1, Add1);
SRCS_UNARY_OP(asin, Asin);
SRCS_UNARY_OP(asinh, Asinh);
SRCS_UNARY_OP(atan, Atan);
SRCS_UNARY_OP(atanh, Atanh);
SRCS_UNARY_OP(cast_fp32_to_fp16a, CastFp32ToFp16a);
SRCS_UNARY_OP(cbrt, Cbrt);
SRCS_UNARY_OP(cosh, Cosh);
SRCS_UNARY_OP(cosine, Cosine);
SRCS_UNARY_OP(digamma, Digamma);
SRCS_UNARY_OP(erfc, Erfc);
SRCS_UNARY_OP(exp2, Exp2);
SRCS_UNARY_OP(expm1, Expm1);
SRCS_UNARY_OP(hardsigmoid, Hardsigmoid);
SRCS_UNARY_OP(i1, I1<>);
SRCS_UNARY_OP(identity, Identity);
SRCS_UNARY_OP(lgamma, LgammaStirling);
SRCS_UNARY_OP(log, Log<>);
SRCS_UNARY_OP(mish, Mish<>);
SRCS_UNARY_OP(negative, Negative);
SRCS_UNARY_OP(reciprocal, Recip<>);
SRCS_UNARY_OP(rsqrt, Rsqrt<>);
SRCS_UNARY_OP(sigmoid, Sigmoid);
SRCS_UNARY_OP(sign, Sign);
SRCS_UNARY_OP(silu, Silu);
SRCS_UNARY_OP(sine, Sine);
SRCS_UNARY_OP(sinh, Sinh);
SRCS_UNARY_OP(tanh_derivative, TanhDerivative);
SRCS_UNARY_OP(tanhshrink, Tanhshrink);

#undef SRCS_UNARY_OP

// Op tag of a float BinaryOp, as srcs_binary_op<BINOP>::type.
template <ckernel::BinaryOp BINOP>
struct srcs_binary_op;

#define SRCS_BINARY_OP(BINARY_OP, ...)                  \
    template <>                                         \
    struct srcs_binary_op<ckernel::BinaryOp::BINARY_OP> \
    {                                                   \
        using type = ckernel::op::__VA_ARGS__;          \
    }

SRCS_BINARY_OP(ADD, Add<>);
SRCS_BINARY_OP(SUB, Sub);
SRCS_BINARY_OP(RSUB, Rsub);
SRCS_BINARY_OP(MUL, Mul);
SRCS_BINARY_OP(LT, CompFloat<SfpuType::lt>);
SRCS_BINARY_OP(GT, CompFloat<SfpuType::gt>);
SRCS_BINARY_OP(LE, CompFloat<SfpuType::le>);
SRCS_BINARY_OP(GE, CompFloat<SfpuType::ge>);
SRCS_BINARY_OP(ATAN2, Atan2<>);

#undef SRCS_BINARY_OP

// Op tag of an Int32 ordering compare, as srcs_int_compare_op<BINOP>::type.
template <ckernel::BinaryOp BINOP>
struct srcs_int_compare_op;

#define SRCS_INT_COMPARE_OP(BINARY_OP, SFPU_TYPE)                     \
    template <>                                                       \
    struct srcs_int_compare_op<ckernel::BinaryOp::BINARY_OP>          \
    {                                                                 \
        using type = ckernel::op::BinaryCompInt<SfpuType::SFPU_TYPE>; \
    }

SRCS_INT_COMPARE_OP(LT, lt);
SRCS_INT_COMPARE_OP(GT, gt);
SRCS_INT_COMPARE_OP(LE, le);
SRCS_INT_COMPARE_OP(GE, ge);

#undef SRCS_INT_COMPARE_OP

} // namespace test_utils

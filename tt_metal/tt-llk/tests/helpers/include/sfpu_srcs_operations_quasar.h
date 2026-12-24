// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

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
#include "llk_sfpu/ckernel_sfpu_binary_max_min.h"
#include "llk_sfpu/ckernel_sfpu_cast_fp32_to_fp16a.h"
#include "llk_sfpu/ckernel_sfpu_cbrt.h"
#include "llk_sfpu/ckernel_sfpu_digamma.h"
#include "llk_sfpu/ckernel_sfpu_erf.h"
#include "llk_sfpu/ckernel_sfpu_erfc.h"
#include "llk_sfpu/ckernel_sfpu_exp2.h"
#include "llk_sfpu/ckernel_sfpu_expm1.h"
#include "llk_sfpu/ckernel_sfpu_gelu.h"
#include "llk_sfpu/ckernel_sfpu_hardmish.h"
#include "llk_sfpu/ckernel_sfpu_i1.h"
#include "llk_sfpu/ckernel_sfpu_identity.h"
#include "llk_sfpu/ckernel_sfpu_lgamma.h"
#include "llk_sfpu/ckernel_sfpu_log.h"
#include "llk_sfpu/ckernel_sfpu_log1p.h"
#include "llk_sfpu/ckernel_sfpu_mish.h"
#include "llk_sfpu/ckernel_sfpu_negative.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"
#include "llk_sfpu/ckernel_sfpu_relu.h"
#include "llk_sfpu/ckernel_sfpu_rounding_ops.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid.h"
#include "llk_sfpu/ckernel_sfpu_sign.h"
#include "llk_sfpu/ckernel_sfpu_silu.h"
#include "llk_sfpu/ckernel_sfpu_softsign.h"
#include "llk_sfpu/ckernel_sfpu_sqrt.h"
#include "llk_sfpu/ckernel_sfpu_tanh.h"
#include "llk_sfpu/ckernel_sfpu_tanh_derivative.h"
#include "llk_sfpu/ckernel_sfpu_tanhshrink.h"
#include "llk_sfpu/ckernel_sfpu_trigonometry.h"
#include "sfpu_operations_quasar.h" // the other op headers, and the run-time values the Dest dispatch passes
#include "sfpu_srcs_test_helpers.h"

namespace test_utils
{

// Op tag of a unary SfpuType on a float SrcS, as srcs_unary_op<OP>::type; no_op_tag when it has none. To add an op:
// include its header and add one line below.
template <SfpuType OP>
struct srcs_unary_op
{
    using type = no_op_tag;
};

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
SRCS_UNARY_OP(ceil, Ceil);
SRCS_UNARY_OP(celu, Celu);
SRCS_UNARY_OP(clamp, Clamp);
SRCS_UNARY_OP(cosh, Cosh);
SRCS_UNARY_OP(cosine, Cosine);
SRCS_UNARY_OP(digamma, Digamma);
SRCS_UNARY_OP(elu, Elu);
SRCS_UNARY_OP(equal_zero, ZeroComp<SfpuType::equal_zero>);
SRCS_UNARY_OP(erf, Erf<>);
SRCS_UNARY_OP(erfc, Erfc);
SRCS_UNARY_OP(erfinv, Erfinv);
SRCS_UNARY_OP(exp2, Exp2);
SRCS_UNARY_OP(expm1, Expm1);
SRCS_UNARY_OP(floor, Floor);
SRCS_UNARY_OP(fmod, Fmod);
SRCS_UNARY_OP(frac, Frac);
SRCS_UNARY_OP(gelu, Gelu<false /*APPROXIMATION_MODE*/>);
SRCS_UNARY_OP(greater_than_equal_zero, ZeroComp<SfpuType::greater_than_equal_zero>);
SRCS_UNARY_OP(greater_than_zero, ZeroComp<SfpuType::greater_than_zero>);
SRCS_UNARY_OP(hardmish, Hardmish);
SRCS_UNARY_OP(hardshrink, Hardshrink);
SRCS_UNARY_OP(hardsigmoid, Hardsigmoid);
SRCS_UNARY_OP(hardtanh, Clamp);
SRCS_UNARY_OP(heaviside, Heaviside);
SRCS_UNARY_OP(i0, I0);
SRCS_UNARY_OP(i1, I1<>);
SRCS_UNARY_OP(identity, Identity);
SRCS_UNARY_OP(isfinite, IsinfIsnan<SfpuType::isfinite>);
SRCS_UNARY_OP(isinf, IsinfIsnan<SfpuType::isinf>);
SRCS_UNARY_OP(isnan, IsinfIsnan<SfpuType::isnan>);
SRCS_UNARY_OP(isneginf, IsinfIsnan<SfpuType::isneginf>);
SRCS_UNARY_OP(isposinf, IsinfIsnan<SfpuType::isposinf>);
SRCS_UNARY_OP(less_than_equal_zero, ZeroComp<SfpuType::less_than_equal_zero>);
SRCS_UNARY_OP(less_than_zero, ZeroComp<SfpuType::less_than_zero>);
SRCS_UNARY_OP(lgamma, LgammaStirling);
SRCS_UNARY_OP(log, Log<>);
SRCS_UNARY_OP(log10, LogWithBase<>);
SRCS_UNARY_OP(log1p, Log1p);
SRCS_UNARY_OP(log_with_base, Log2<>);
SRCS_UNARY_OP(logical_not_unary, LogicalNot);
SRCS_UNARY_OP(lrelu, LeakyRelu);
SRCS_UNARY_OP(mish, Mish<>);
SRCS_UNARY_OP(negative, Negative);
SRCS_UNARY_OP(not_equal_zero, ZeroComp<SfpuType::not_equal_zero>);
SRCS_UNARY_OP(polygamma, Polygamma<>);
SRCS_UNARY_OP(power, UnaryPower<true /*IS_POSITIVE_EXPONENT*/>);
SRCS_UNARY_OP(power_iterative, UnaryPowerIterative);
SRCS_UNARY_OP(prelu, Prelu);
SRCS_UNARY_OP(rdiv, Rdiv<>);
SRCS_UNARY_OP(reciprocal, Recip<>);
SRCS_UNARY_OP(relu, Relu);
SRCS_UNARY_OP(relu_max, ReluMax);
SRCS_UNARY_OP(relu_min, UnaryMax);
SRCS_UNARY_OP(remainder, Remainder);
SRCS_UNARY_OP(round, Round);
SRCS_UNARY_OP(rpow, Rpow);
SRCS_UNARY_OP(rsqrt, Rsqrt<>);
SRCS_UNARY_OP(selu, Selu);
SRCS_UNARY_OP(sigmoid, Sigmoid);
SRCS_UNARY_OP(sigmoid_appx, SigmoidAppx);
SRCS_UNARY_OP(sign, Sign);
SRCS_UNARY_OP(signbit, Signbit);
SRCS_UNARY_OP(silu, Silu);
SRCS_UNARY_OP(sine, Sine);
SRCS_UNARY_OP(sinh, Sinh);
SRCS_UNARY_OP(softcap, Softcap);
SRCS_UNARY_OP(softplus, Softplus);
SRCS_UNARY_OP(softshrink, Softshrink);
SRCS_UNARY_OP(softsign, Softsign<>);
SRCS_UNARY_OP(sqrt, Sqrt);
SRCS_UNARY_OP(tan, Tangent);
SRCS_UNARY_OP(tanh, Tanh);
SRCS_UNARY_OP(tanh_derivative, TanhDerivative);
SRCS_UNARY_OP(tanhshrink, Tanhshrink);
SRCS_UNARY_OP(threshold, Threshold);
SRCS_UNARY_OP(trunc, Trunc);
SRCS_UNARY_OP(typecast, Typecast<sfpi::DataLayout::I32>); // Float32 to Int32, the one float cast that keeps the SrcS width
SRCS_UNARY_OP(unary_eq, UnaryCompFloat<SfpuType::unary_eq>);
SRCS_UNARY_OP(unary_ge, UnaryCompFloat<SfpuType::unary_ge>);
SRCS_UNARY_OP(unary_gt, UnaryCompFloat<SfpuType::unary_gt>);
SRCS_UNARY_OP(unary_le, UnaryCompFloat<SfpuType::unary_le>);
SRCS_UNARY_OP(unary_lt, UnaryCompFloat<SfpuType::unary_lt>);
SRCS_UNARY_OP(unary_max, UnaryMax);
SRCS_UNARY_OP(unary_min, UnaryMin);
SRCS_UNARY_OP(unary_ne, UnaryCompFloat<SfpuType::unary_ne>);
SRCS_UNARY_OP(xielu, Xielu);

#undef SRCS_UNARY_OP

// Op tag of a unary SfpuType on an Int32 SrcS (two's-complement slices), as srcs_unary_int32_op<OP>::type; it runs
// instead of srcs_unary_op<OP> when the SrcS format is Int32. no_op_tag when the op has none.
template <SfpuType OP>
struct srcs_unary_int32_op
{
    using type = no_op_tag;
};

#define SRCS_UNARY_INT32_OP(SFPU_TYPE, ...)         \
    template <>                                     \
    struct srcs_unary_int32_op<SfpuType::SFPU_TYPE> \
    {                                               \
        using type = ckernel::op::__VA_ARGS__;      \
    }

SRCS_UNARY_INT32_OP(abs_int32, Abs);
SRCS_UNARY_INT32_OP(bitwise_and, UnaryBitwise<ckernel::sfpu::UnaryBitwiseOp::AND>);
SRCS_UNARY_INT32_OP(bitwise_not, BitwiseNot);
SRCS_UNARY_INT32_OP(bitwise_or, UnaryBitwise<ckernel::sfpu::UnaryBitwiseOp::OR>);
SRCS_UNARY_INT32_OP(bitwise_xor, UnaryBitwise<ckernel::sfpu::UnaryBitwiseOp::XOR>);
SRCS_UNARY_INT32_OP(equal_zero, CompIntZero<SfpuType::equal_zero>);
SRCS_UNARY_INT32_OP(greater_than_equal_zero, CompIntZero<SfpuType::greater_than_equal_zero>);
SRCS_UNARY_INT32_OP(greater_than_zero, CompIntZero<SfpuType::greater_than_zero>);
SRCS_UNARY_INT32_OP(identity, CopyDestValue);
SRCS_UNARY_INT32_OP(left_shift, LeftShift);
SRCS_UNARY_INT32_OP(less_than_equal_zero, CompIntZero<SfpuType::less_than_equal_zero>);
SRCS_UNARY_INT32_OP(less_than_zero, CompIntZero<SfpuType::less_than_zero>);
SRCS_UNARY_INT32_OP(negative, Negative);
SRCS_UNARY_INT32_OP(not_equal_zero, CompIntZero<SfpuType::not_equal_zero>);
SRCS_UNARY_INT32_OP(right_shift, RightShift);
SRCS_UNARY_INT32_OP(rsub_scalar_int32, RsubScalarInt);
SRCS_UNARY_INT32_OP(typecast, Typecast<sfpi::DataLayout::F32>);
SRCS_UNARY_INT32_OP(unary_eq, CompUnaryInt<SfpuType::unary_eq>);
SRCS_UNARY_INT32_OP(unary_ne, CompUnaryInt<SfpuType::unary_ne>);

#undef SRCS_UNARY_INT32_OP

// Exponent of the SrcS power_iterative run: the one UnarySFPUGolden models (_unary_power_iterative).
inline constexpr std::uint32_t kSrcsPowerIterativeExponent = 3;

// Scalar of the Int32 unary_eq / unary_ne run; mirrored by SRCS_COMP_UNARY_INT_SCALAR in the Python test.
inline constexpr int kSrcsCompUnaryIntScalar = 5;

/**
 * @brief Run-time values a float SrcS unary op takes, in the order its tag documents: the ones the Dest dispatch
 *        passes (@ref unary_op_values), which the goldens model.
 */
template <SfpuType OP>
constexpr auto srcs_unary_op_values()
{
    if constexpr (OP == SfpuType::power_iterative)
    {
        return std::make_tuple(kSrcsPowerIterativeExponent);
    }
    else
    {
        return unary_op_values<OP>();
    }
}

/** @brief Run-time values an Int32 SrcS unary op takes. The float scalar of unary_eq / unary_ne is not an integer one. */
template <SfpuType OP>
constexpr auto srcs_unary_int32_op_values()
{
    if constexpr (OP == SfpuType::unary_eq || OP == SfpuType::unary_ne)
    {
        return std::make_tuple(kSrcsCompUnaryIntScalar);
    }
    else
    {
        return unary_op_values<OP>();
    }
}

/**
 * @brief Program the math of @p OP with the values it takes once, after the op type's init(). The init of a math does
 *        not depend on the float layout.
 */
template <typename OP, typename... Values>
inline void init_srcs_op_math([[maybe_unused]] const Values... values)
{
    if constexpr (sizeof...(Values) != 0)
    {
        ckernel::sfpu::math_for_t<OP, sfpi::DataLayout::F32>::init(values...);
    }
}

/**
 * @brief Values the math of a unary op is programmed with once, after the op type's init(): fmod and remainder take
 *        the divisor 2.0 and its reciprocal, as @ref init_unary_sfpu_operation_quasar programs them.
 */
template <SfpuType OP>
constexpr auto srcs_unary_op_init_values()
{
    if constexpr (OP == SfpuType::fmod || OP == SfpuType::remainder)
    {
        return std::make_tuple(0x40000000u /* 2.0f */, 0x3f000000u /* 0.5f */);
    }
    else
    {
        return std::make_tuple();
    }
}

// Op tag of a BinaryOp on a float SrcS, as srcs_binary_op<BINOP>::type; no_op_tag when it has none.
template <ckernel::BinaryOp BINOP>
struct srcs_binary_op
{
    using type = no_op_tag;
};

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
SRCS_BINARY_OP(DIV, Div);
SRCS_BINARY_OP(LT, CompFloat<SfpuType::lt>);
SRCS_BINARY_OP(GT, CompFloat<SfpuType::gt>);
SRCS_BINARY_OP(LE, CompFloat<SfpuType::le>);
SRCS_BINARY_OP(GE, CompFloat<SfpuType::ge>);
SRCS_BINARY_OP(ATAN2, Atan2<>);
SRCS_BINARY_OP(MAX, BinaryMax);
SRCS_BINARY_OP(MIN, BinaryMin);
SRCS_BINARY_OP(FMOD, BinaryFmod);
SRCS_BINARY_OP(REMAINDER, BinaryRemainder);
SRCS_BINARY_OP(POW, BinaryPow);
SRCS_BINARY_OP(LOGADDEXP, Logaddexp);
SRCS_BINARY_OP(LOGADDEXP2, Logaddexp2);
SRCS_BINARY_OP(ISCLOSE, Isclose<false /*EQUAL_NAN*/>);
SRCS_BINARY_OP(LOGSIGMOID, Logsigmoid);
SRCS_BINARY_OP(LGAMMA_STIRLING_FP32, LgammaStirlingFp32);
SRCS_BINARY_OP(CLAMPED_SILU_GLU, ClampedSiluGlu<>);
SRCS_BINARY_OP(SITU_GLU, SituGlu<>);
SRCS_BINARY_OP(MASK, Mask);
SRCS_BINARY_OP(MASK_POSINF, MaskPosinf);
SRCS_BINARY_OP(QUANT, Quant<sfpi::DataLayout::I32>); // Float32 operand and scale, Int32 result

#undef SRCS_BINARY_OP

// Op tag of a BinaryOp on an Int32 SrcS (two's-complement slices), as srcs_binary_int32_op<BINOP>::type; it runs
// instead of srcs_binary_op<BINOP> when the SrcS format is Int32. no_op_tag when the op has none.
template <ckernel::BinaryOp BINOP>
struct srcs_binary_int32_op
{
    using type = no_op_tag;
};

#define SRCS_BINARY_INT32_OP(BINARY_OP, ...)                  \
    template <>                                               \
    struct srcs_binary_int32_op<ckernel::BinaryOp::BINARY_OP> \
    {                                                         \
        using type = ckernel::op::__VA_ARGS__;                \
    }

SRCS_BINARY_INT32_OP(ADD, Add<>);
SRCS_BINARY_INT32_OP(MUL, MulInt32);
SRCS_BINARY_INT32_OP(MUL_SM_SHIFT23, MulInt32SmShift23);
SRCS_BINARY_INT32_OP(DIV, DivInt32); // the Float32 quotient; DIV_INT32 is the Int32 one, as on Dest
SRCS_BINARY_INT32_OP(DIV_INT32, DivInt32Trunc);
SRCS_BINARY_INT32_OP(DIV_INT32_FLOOR, DivInt32Floor);
SRCS_BINARY_INT32_OP(RSUB_INT32, RsubInt);
SRCS_BINARY_INT32_OP(GCD, Gcd);
SRCS_BINARY_INT32_OP(LCM, Lcm<LCM_MAX_INPUT_BITS>);
SRCS_BINARY_INT32_OP(BITWISE_AND, BinaryBitwise<ckernel::sfpu::BinaryBitwiseOp::AND>);
SRCS_BINARY_INT32_OP(BITWISE_OR, BinaryBitwise<ckernel::sfpu::BinaryBitwiseOp::OR>);
SRCS_BINARY_INT32_OP(BITWISE_XOR, BinaryBitwise<ckernel::sfpu::BinaryBitwiseOp::XOR>);
SRCS_BINARY_INT32_OP(LSHFT, BinaryLeftShift);
SRCS_BINARY_INT32_OP(RSHFT, BinaryRightShift);
SRCS_BINARY_INT32_OP(LOGICAL_RSHFT, LogicalRightShift);
SRCS_BINARY_INT32_OP(LT, BinaryCompInt<SfpuType::lt>);
SRCS_BINARY_INT32_OP(GT, BinaryCompInt<SfpuType::gt>);
SRCS_BINARY_INT32_OP(LE, BinaryCompInt<SfpuType::le>);
SRCS_BINARY_INT32_OP(GE, BinaryCompInt<SfpuType::ge>);

#undef SRCS_BINARY_INT32_OP

/**
 * @brief Values the math of a float binary op is programmed with once, after the op type's init(): the zero point
 *        of QUANT, 0.0.
 */
template <ckernel::BinaryOp BINOP>
constexpr auto srcs_binary_op_init_values()
{
    if constexpr (BINOP == BinaryOp::QUANT)
    {
        return std::make_tuple(0x00000000u /* zero point = 0.0f */);
    }
    else
    {
        return std::make_tuple();
    }
}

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

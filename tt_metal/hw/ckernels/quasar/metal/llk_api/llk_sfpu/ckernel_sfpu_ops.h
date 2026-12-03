// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"  // before sfpi.h, which uses ckernel::instrn_buffer
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "sfpi.h"

// SFPU op tags: the name of an op and its variants, no code, so this header is included on every TRISC thread.
// The math behind a tag is sfpu::math_for<OP, LAYOUT>, defined next to the op (ckernel_sfpu_<op>.h).

namespace ckernel::sfpu {

// Variants a tag takes as a template argument, here so a kernel can name them on every thread.

// BINOP_MODE of op::BinopWithScalar, as on Blackhole. The Compute API's ADD_UNARY .. RSUB_UNARY have the same values.
enum {
    ADD = 0,
    SUB = 1,
    MUL = 2,
    DIV = 3,  // the host passes 1 / scalar, so DIV multiplies
    RSUB = 4,
};

// BITWISE_OP of op::UnaryBitwise.
enum class UnaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

// BITWISE_OP of op::BinaryBitwise.
enum class BinaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

// Default Config of op::ClampedSiluGlu and op::SituGlu; each is defined in its op header.
struct ClampedSiluGluConfigDsV4;
struct SituGluConfigKimi;

}  // namespace ckernel::sfpu

namespace ckernel::op {

/** @brief exp(x). APPROXIMATION_MODE picks the hardware LUT; otherwise fp32-accurate on a 32-bit register. */
template <bool APPROXIMATION_MODE>
struct Exp {};

/** @brief x * x. */
struct Square {};

/**
 * @brief in0 + in1: float on a float layout, Int32 on an I32 or SM32 layout.
 * @tparam ROUNDING: NearestEven rounds a float result to bf16 on a 16-bit register; Default leaves it to the store.
 */
template <DstRoundingMode ROUNDING = DstRoundingMode::Default>
struct Add {};

// Float arithmetic.

/** @brief in0 - in1, float. */
struct Sub {};

/** @brief in1 - in0, float. */
struct Rsub {};

/** @brief in0 * in1, float. */
struct Mul {};

/** @brief in0 / in1, float; rounded to bf16 nearest-even on a 16-bit layout. */
struct Div {};

/** @brief x BINOP scalar; BINOP_MODE: sfpu::ADD, SUB, MUL, DIV or RSUB (Int32: ADD, SUB). Values: the scalar's bits. */
template <int BINOP_MODE>
struct BinopWithScalar {};

/** @brief x + 1. */
struct Add1 {};

/** @brief -x: float or Int32. */
struct Negative {};

/** @brief |x|: float on a float layout, Int32 on an I32 or SM32 layout. */
struct Abs {};

/** @brief 1 / x. APPROXIMATION_MODE takes it from the hardware LUT alone. */
template <bool APPROXIMATION_MODE = false>
struct Recip {};

/** @brief value / x, optionally truncated or floored. Values: the numerator as an fp32 bit pattern. */
template <bool APPROXIMATION_MODE = false, RoundingMode ROUNDING_MODE = RoundingMode::None>
struct Rdiv {};

/** @brief sqrt(x), the SFPNONLINEAR approximation. */
struct Sqrt {};

/** @brief 1 / sqrt(x). APPROXIMATION_MODE takes it from the hardware LUT alone. */
template <bool APPROXIMATION_MODE = false>
struct Rsqrt {};

/** @brief Cube root of x. */
struct Cbrt {};

/** @brief fmod(x, divisor); init_fmod programs the divisor and its reciprocal. */
struct Fmod {};

/** @brief x mod divisor, with the divisor's sign; init_remainder programs the divisor and its reciprocal. */
struct Remainder {};

/** @brief in0 - trunc(in0 / in1) * in1: float on a float layout, Int32 on an I32 or SM32 layout. */
struct BinaryFmod {};

/** @brief in0 - floor(in0 / in1) * in1: float on a float layout, Int32 on an I32 or SM32 layout. */
struct BinaryRemainder {};

// Int32 arithmetic.

/** @brief The low 32 bits of the Int32 product in0 * in1. */
struct MulInt32 {};

/** @brief Int32 sign * ((|in0| * |in1|) >> 23), in1 a Q0.23 scale. */
struct MulInt32SmShift23 {};

/** @brief float(in0) / float(in1) of Int32 tiles, stored as Float32. */
struct DivInt32 {};

/** @brief Int32 in0 / in1 rounded toward -inf. */
struct DivInt32Floor {};

/** @brief Int32 in0 / in1 rounded toward zero. */
struct DivInt32Trunc {};

/** @brief in1 - in0 on an I32, SM32 or U16 layout. */
struct RsubInt {};

/** @brief scalar - x on an I32 or SM32 layout. Values: the scalar, two's complement. */
struct RsubScalarInt {};

/** @brief Int32 gcd(|in0|, |in1|). */
struct Gcd {};

/** @brief Int32 lcm(|in0|, |in1|); both magnitudes must be below 2^MAX_INPUT_BITS (at most 15). */
template <int MAX_INPUT_BITS = 15>
struct Lcm {};

// Bitwise and shifts.

/** @brief in0 BITWISE_OP in1 (AND, OR, XOR) on an I32, SM32 or U16 layout. */
template <sfpu::BinaryBitwiseOp BITWISE_OP>
struct BinaryBitwise {};

/** @brief x BITWISE_OP scalar (AND, OR, XOR) on an I32, SM32 or U16 layout. Values: the scalar's bits. */
template <sfpu::UnaryBitwiseOp BITWISE_OP>
struct UnaryBitwise {};

/** @brief ~x, Int32. */
struct BitwiseNot {};

/** @brief x << amount on an I32, SM32 or U16 layout; an amount >= 32 gives 0. Values: the shift amount. */
struct LeftShift {};

/** @brief x >> amount, arithmetic on I32 / SM32, logical on U16; >= 32 counts as 31. Values: the shift amount. */
struct RightShift {};

/** @brief in0 << in1 on an I32, SM32 or U16 layout; an amount outside [0, 32) gives 0. */
struct BinaryLeftShift {};

/** @brief in0 >> in1, arithmetic, on an I32, SM32 or U16 layout; an amount outside [0, 32) gives 0. */
struct BinaryRightShift {};

/** @brief in0 >> in1, logical, on an I32, SM32 or U16 layout; an amount outside [0, 32) gives 0. */
struct LogicalRightShift {};

/** @brief in0 >> in1, logical, UInt32 held on an I32 or SM32 layout; an amount outside [0, 32) shifts by 31. */
struct ClampedLogicalRightShift {};

// Comparisons and predicates.

/** @brief (in0 COMP in1) ? 1.0 : 0.0, float. COMP: SfpuType::eq, ne, lt, gt, le or ge. */
template <SfpuType COMP>
struct CompFloat {};

/** @brief (in0 RELATIONAL_OP in1) ? 1 : 0, Int32. RELATIONAL_OP: SfpuType::lt, gt, le, ge, eq or ne. */
template <SfpuType RELATIONAL_OP>
struct BinaryCompInt {};

/** @brief (x COMP_MODE 0) ? 1 : 0, float or Int32. COMP_MODE: SfpuType::equal_zero, less_than_zero, ... */
template <SfpuType COMP_MODE>
struct ZeroComp {};

/** @brief (x COMP_MODE scalar) ? 1 : 0, Int32. COMP_MODE: SfpuType::unary_eq ... unary_le. Values: the scalar (int). */
template <SfpuType COMP_MODE>
struct CompUnaryInt {};

/** @brief op::ZeroComp for Int32 that compares in two's complement on SM32 too (cast first). */
template <SfpuType COMP_MODE>
struct CompIntZero {};

/** @brief (x COMP value) ? 1.0 : 0.0, COMP an SfpuType::unary_eq/ne/gt/lt/ge/le. Values: the scalar as fp32 bits. */
template <SfpuType COMP>
struct UnaryCompFloat {};

/** @brief |in0 - in1| <= atol + rtol * |in1| as 1.0 / 0.0. Values: rtol, atol as fp32 bit patterns. */
template <bool EQUAL_NAN = false>
struct Isclose {};

/** @brief 1.0 where the predicate OPERATION (isinf, isposinf, isneginf, isnan, isfinite) holds, else 0.0. */
template <SfpuType OPERATION>
struct IsinfIsnan {};

/** @brief x == 0 ? 1 : 0 in the type of x: float, Int32 or UInt16. */
struct LogicalNot {};

/** @brief -1, 0 or +1 by the sign of x. */
struct Sign {};

/** @brief 1 where the sign bit of x is set, else 0; float (0.0 / 1.0) or integer layouts. */
struct Signbit {};

/** @brief value at x == 0, 0 for a set sign bit, else 1. Values: value as an fp32 bit pattern. */
struct Heaviside {};

// Min, max, clamp and rounding.

/** @brief max(in0, in1) on a float or SM32 layout. */
struct BinaryMax {};

/** @brief min(in0, in1) on a float or SM32 layout. */
struct BinaryMin {};

/** @brief max(x, value) on a float, I32 or SM32 layout. Values: the scalar, fp32 bits or a two's-complement int32. */
struct UnaryMax {};

/** @brief min(x, value), as op::UnaryMax. */
struct UnaryMin {};

/** @brief min(max(x, min), max). Values: min, max as fp32 bit patterns. */
struct Clamp {};

/** @brief min(max(x, min), max). Values: min, max as fp32 bit patterns. */
struct Hardtanh {};

/** @brief value where x <= threshold, else x. Values: threshold, value as fp32 bit patterns. */
struct Threshold {};

/** @brief floor(x). */
struct Floor {};

/** @brief ceil(x). */
struct Ceil {};

/** @brief x rounded toward zero. */
struct Trunc {};

/** @brief x - trunc(x). */
struct Frac {};

/** @brief x rounded to a number of decimals, ties to even. Values: decimals (int). */
struct Round {};

// Exponential, logarithm and power.

/** @brief 2^x. */
struct Exp2 {};

/** @brief exp(x) - 1. */
struct Expm1 {};

/** @brief ln(x). FAST_APPROX skips the input normalisation. */
template <bool FAST_APPROX = false>
struct Log {};

/** @brief log of x to a run-time base. Values: 1 / ln(base) as an fp32 bit pattern. */
template <bool FAST_APPROX = false>
struct LogWithBase {};

/** @brief log2(x), exact at powers of two. Values: 1 / ln(2) as an fp32 bit pattern. */
template <bool FAST_APPROX = false>
struct Log2 {};

/** @brief ln(1 + x). */
struct Log1p {};

/** @brief ln(exp(in0) + exp(in1)). */
struct Logaddexp {};

/** @brief log2(2^in0 + 2^in1). */
struct Logaddexp2 {};

/** @brief in0 ** in1, float. */
struct BinaryPow {};

/** @brief pow(base, x). Values: base as an fp32 bit pattern. */
struct Rpow {};

/** @brief x ** exponent through log2(x); IS_POSITIVE_EXPONENT: it is >= 0. Values: the exponent as fp32 bits. */
template <bool IS_POSITIVE_EXPONENT>
struct UnaryPower {};

/** @brief x ** exponent by repeated multiplication. Values: the non-negative integer exponent. */
struct UnaryPowerIterative {};

// Trigonometric and hyperbolic.

/** @brief sin(x). */
struct Sine {};

/** @brief cos(x). */
struct Cosine {};

/** @brief tan(x). */
struct Tangent {};

/** @brief asin(x). */
struct Asin {};

/** @brief acos(x). */
struct Acos {};

/** @brief atan(x). */
struct Atan {};

/** @brief atan2(in0, in1). APPROXIMATION_MODE keeps the reciprocal at its LUT seed on a 32-bit layout. */
template <bool APPROXIMATION_MODE = false>
struct Atan2 {};

/** @brief sinh(x). */
struct Sinh {};

/** @brief cosh(x). */
struct Cosh {};

/** @brief tanh(x), the SFPNONLINEAR approximation. */
struct Tanh {};

/** @brief asinh(x). */
struct Asinh {};

/** @brief acosh(x). */
struct Acosh {};

/** @brief atanh(x). */
struct Atanh {};

/** @brief sin(x) by the legacy Maclaurin series; APPROXIMATION_MODE drops its two highest terms. */
template <bool APPROXIMATION_MODE = false>
struct SineMaclaurin {};

/** @brief cos(x) by the legacy Maclaurin series; APPROXIMATION_MODE drops its two highest terms. */
template <bool APPROXIMATION_MODE = false>
struct CosineMaclaurin {};

/** @brief 1 - tanh(x)^2. */
struct TanhDerivative {};

// Activations.

/** @brief max(0, x). */
struct Relu {};

/** @brief x where the sign bit is clear, else x * slope. Values: slope as an fp32 bit pattern. */
struct LeakyRelu {};

/** @brief max(x, threshold). Values: threshold as an fp32 bit pattern. */
struct ReluMin {};

/** @brief max(0, min(x, threshold)). Values: threshold as an fp32 bit pattern. */
struct ReluMax {};

/** @brief x for x >= 0, x * slope below. Values: slope as an fp32 bit pattern. */
struct Prelu {};

/** @brief x for x >= 0, slope * (exp(x) - 1) below. Values: slope as an fp32 bit pattern. */
struct Elu {};

/** @brief x for x >= 0, alpha * (exp(x / alpha) - 1) below. Values: alpha, 1 / alpha as fp32 bit patterns. */
struct Celu {};

/** @brief scale * x for x >= 0, scale * alpha * (exp(x) - 1) below. Values: scale, alpha as fp32 bit patterns. */
struct Selu {};

/** @brief gelu(x). APPROXIMATION_MODE picks the 6-segment hardware LUT. */
template <bool APPROXIMATION_MODE>
struct Gelu {};

/** @brief 1 / (1 + exp(-x)) on the SFPNONLINEAR exp and reciprocal. */
struct Sigmoid {};

/** @brief sigmoid(x) from the 3-segment SFPU LUT. */
struct SigmoidAppx {};

/** @brief clamp(x / 6 + 0.5, 0, 1). */
struct Hardsigmoid {};

/** @brief logsigmoid of in0 = x, with in1 = exp(-x). */
struct Logsigmoid {};

/** @brief x * sigmoid(x). */
struct Silu {};

/** @brief x * tanh(softplus(x)). APPROXIMATION_MODE takes the reciprocal from the hardware LUT alone. */
template <bool APPROXIMATION_MODE = false>
struct Mish {};

/** @brief x * clamp(0.5 * x + 1, 0, 1). */
struct Hardmish {};

/** @brief ln(1 + exp(beta * x)) / beta; x above the threshold. Values: beta, 1 / beta, threshold as fp32 bits. */
struct Softplus {};

/** @brief x / (1 + |x|). APPROXIMATION_MODE takes the reciprocal from the hardware LUT alone. */
template <bool APPROXIMATION_MODE = false>
struct Softsign {};

/** @brief beta * tanh(x / beta). Values: beta, 1 / beta as fp32 bit patterns. */
struct Softcap {};

/** @brief x - lambda above lambda, x + lambda below -lambda, else 0. Values: lambda as an fp32 bit pattern. */
struct Softshrink {};

/** @brief x where |x| > lambda, else 0. Values: lambda as an fp32 bit pattern. */
struct Hardshrink {};

/** @brief x - tanh(x). */
struct Tanhshrink {};

/** @brief xIELU with beta = 0.5. Values: alpha_p, alpha_n as fp32 bit patterns. */
struct Xielu {};

/** @brief silu(min(in0, limit)) * clamp(in1, -limit, limit); Config::limit is the limit. */
template <class Config = sfpu::ClampedSiluGluConfigDsV4>
struct ClampedSiluGlu {};

/** @brief softcap(in0, beta_gate) * sigmoid(in0) * softcap(in1, beta_up); Config holds the two betas. */
template <class Config = sfpu::SituGluConfigKimi>
struct SituGlu {};

// Special functions.

/** @brief erf(x). APPROXIMATION_MODE skips the two Newton steps of the reciprocal. */
template <bool APPROXIMATION_MODE = false>
struct Erf {};

/** @brief erfc(x). */
struct Erfc {};

/** @brief erfinv(x). */
struct Erfinv {};

/** @brief digamma(x). */
struct Digamma {};

/** @brief polygamma of order n >= 1. Values: n, (-1)^(n+1) * n! as fp32 bit patterns. */
template <bool APPROXIMATION_MODE = false>
struct Polygamma {};

/** @brief lgamma(x) by the Stirling series, before the reflection adjustment for x < 0.5. */
struct LgammaStirling {};

/** @brief The fp32 Stirling lgamma of in0 = x, with in1 = log(z), z = x < 0.5 ? 1 - x : x. */
struct LgammaStirlingFp32 {};

/** @brief Modified Bessel function I0(x). */
struct I0 {};

/** @brief Modified Bessel function I1(x). APPROXIMATION_MODE skips the Newton steps of the reciprocal. */
template <bool APPROXIMATION_MODE = false>
struct I1 {};

// Fill, copy, mask and cast.

/** @brief out = value; no input. Values: a float on a float layout, a two's-complement integer on an integer one. */
struct Fill {};

/** @brief out = the float with the given bits; no input. Values: the fp32 bit pattern. */
struct FillBitcast {};

/** @brief out = x, bit-exact, on any layout. */
struct CopyDestValue {};

/** @brief out = x on a float layout. */
struct Identity {};

/** @brief in0 where the mask in1 is not zero, else 0: float or Int32. */
struct Mask {};

/** @brief in0 where the float mask in1 is not zero, else +inf. */
struct MaskPosinf {};

/** @brief Cast the input layout to TO. An Int32 result is I32 (two's complement) or SM32 (sign-magnitude, SrcS). */
template <sfpi::DataLayout TO>
struct Typecast {};

/** @brief Sign-magnitude Int32 to Float32, as op::Typecast<F32> on an SM32 layout. */
struct TypecastInt32ToFp32 {};

/** @brief x rounded to Float16a precision. */
struct CastFp32ToFp16a {};

// Quantization.

/** @brief round(in0 * in1) + zero point, saturated to int8; in0 fp32, in1 the fp32 scale. TO: I32, or SM32 (SrcS). */
template <sfpi::DataLayout TO>
struct Quant {};

/** @brief round(in0 * in1 + zero point) + output zero point, saturated to int8; in0 Int32, in1 the fp32 scale. Dest. */
struct Requant {};

/** @brief (in0 - zero point) * in1 as fp32, in0 Int32, in1 the fp32 scale. Dest. */
struct Dequant {};

}  // namespace ckernel::op

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <tuple>
#include <type_traits>

#include "ckernel.h"
#include "experimental/ckernel_sfpu_csa_index_remap.h"
#include "experimental/llk_sfpu/ckernel_sfpu_add_rsqrt.h"
#include "llk_defs.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"

// To add a new Quasar unary SFPU operation:
// 1. Include its `ckernel_sfpu_<op>.h` below.
// 2. Add the `SfpuType` enumerator to the `if constexpr` chain in
//    call_unary_sfpu_operation_quasar() (and to init_unary_sfpu_operation_quasar()
//    if the op needs an init step).
#include "llk_sfpu/ckernel_sfpu_abs.h"
#include "llk_sfpu/ckernel_sfpu_activations.h"
#include "llk_sfpu/ckernel_sfpu_add1.h"
#include "llk_sfpu/ckernel_sfpu_alt_complex_rotate90.h"
#include "llk_sfpu/ckernel_sfpu_bitwise.h"
#include "llk_sfpu/ckernel_sfpu_bitwise_not.h"
#include "llk_sfpu/ckernel_sfpu_cast_fp32_to_fp16a.h"
#include "llk_sfpu/ckernel_sfpu_cbrt.h"
#include "llk_sfpu/ckernel_sfpu_celu.h"
#include "llk_sfpu/ckernel_sfpu_clamp.h"
#include "llk_sfpu/ckernel_sfpu_comp.h"
#include "llk_sfpu/ckernel_sfpu_cumprod.h"
#include "llk_sfpu/ckernel_sfpu_cumsum.h"
#include "llk_sfpu/ckernel_sfpu_digamma.h"
#include "llk_sfpu/ckernel_sfpu_dropout.h"
#include "llk_sfpu/ckernel_sfpu_elu.h"
#include "llk_sfpu/ckernel_sfpu_ema.h"
#include "llk_sfpu/ckernel_sfpu_erf.h"
#include "llk_sfpu/ckernel_sfpu_erfc.h"
#include "llk_sfpu/ckernel_sfpu_erfinv.h"
#include "llk_sfpu/ckernel_sfpu_exp.h"
#include "llk_sfpu/ckernel_sfpu_exp2.h"
#include "llk_sfpu/ckernel_sfpu_expm1.h"
#include "llk_sfpu/ckernel_sfpu_fill.h"
#include "llk_sfpu/ckernel_sfpu_fmod.h"
#include "llk_sfpu/ckernel_sfpu_gelu.h"
#include "llk_sfpu/ckernel_sfpu_hardmish.h"
#include "llk_sfpu/ckernel_sfpu_hardshrink.h"
#include "llk_sfpu/ckernel_sfpu_hardtanh.h"
#include "llk_sfpu/ckernel_sfpu_heaviside.h"
#include "llk_sfpu/ckernel_sfpu_i0.h"
#include "llk_sfpu/ckernel_sfpu_i1.h"
#include "llk_sfpu/ckernel_sfpu_identity.h"
#include "llk_sfpu/ckernel_sfpu_isinf_isnan.h"
#include "llk_sfpu/ckernel_sfpu_lgamma.h"
#include "llk_sfpu/ckernel_sfpu_log1p.h"
#include "llk_sfpu/ckernel_sfpu_logical_not.h"
#include "llk_sfpu/ckernel_sfpu_mish.h"
#include "llk_sfpu/ckernel_sfpu_negative.h"
#include "llk_sfpu/ckernel_sfpu_polygamma.h"
#include "llk_sfpu/ckernel_sfpu_prelu.h"
#include "llk_sfpu/ckernel_sfpu_quick_gelu.h"
#include "llk_sfpu/ckernel_sfpu_rand.h"
#include "llk_sfpu/ckernel_sfpu_rdiv.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"
#include "llk_sfpu/ckernel_sfpu_relu.h"
#include "llk_sfpu/ckernel_sfpu_remainder.h"
#include "llk_sfpu/ckernel_sfpu_reshuffle_rows.h"
#include "llk_sfpu/ckernel_sfpu_rounding_ops.h"
#include "llk_sfpu/ckernel_sfpu_rpow.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt.h"
#include "llk_sfpu/ckernel_sfpu_rsub_int32.h"
#include "llk_sfpu/ckernel_sfpu_selu.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid_appx.h"
#include "llk_sfpu/ckernel_sfpu_sign.h"
#include "llk_sfpu/ckernel_sfpu_signbit.h"
#include "llk_sfpu/ckernel_sfpu_silu.h"
#include "llk_sfpu/ckernel_sfpu_softcap.h"
#include "llk_sfpu/ckernel_sfpu_softplus.h"
#include "llk_sfpu/ckernel_sfpu_softshrink.h"
#include "llk_sfpu/ckernel_sfpu_softsign.h"
#include "llk_sfpu/ckernel_sfpu_sqrt.h"
#include "llk_sfpu/ckernel_sfpu_square.h"
#include "llk_sfpu/ckernel_sfpu_tanh.h"
#include "llk_sfpu/ckernel_sfpu_tanh_derivative.h"
#include "llk_sfpu/ckernel_sfpu_tanhshrink.h"
#include "llk_sfpu/ckernel_sfpu_threshold.h"
#include "llk_sfpu/ckernel_sfpu_tiled_prod.h"
#include "llk_sfpu/ckernel_sfpu_trigonometry.h"
#include "llk_sfpu/ckernel_sfpu_typecast.h"
#include "llk_sfpu/ckernel_sfpu_typecast_fp32_to_uint16.h"
#include "llk_sfpu/ckernel_sfpu_unary_comp.h"
#include "llk_sfpu/ckernel_sfpu_unary_max_min.h"
#include "llk_sfpu/ckernel_sfpu_unary_power.h"
#include "llk_sfpu/ckernel_sfpu_unary_shift.h"
#include "llk_sfpu/ckernel_sfpu_xielu.h"
#include "llk_sfpu/llk_math_unary_max_min_sfpu_entry.h"

// Binary SFPU op headers (consumed by the binary dispatchers below). The op is
// selected via the LLK ckernel::BinaryOp enum (reused like Blackhole; the
// comparison, max/min, and atan2 enumerators were added to it in ckernel_defs.h).
//
// To add a new Quasar binary SFPU op:
// 1. Include its ckernel header below.
// 2. Add the enumerator to ckernel::BinaryOp (tt_llk_quasar/common/inc/ckernel_defs.h) if it is not there.
// 3. Add the `if constexpr` branch in call_binary_sfpu_operation_quasar()
//    (and init_binary_sfpu_operation_quasar() if it needs an init step).
#include "llk_sfpu/ckernel_sfpu_add.h"                    // calculate_add_int (int add)
#include "llk_sfpu/ckernel_sfpu_add_top_row.h"            // calculate_add_top_row (top four rows of two tiles, Float32/Int32)
#include "llk_sfpu/ckernel_sfpu_atan2.h"                  // calculate_sfpu_atan2 / calculate_sfpu_atan2_init (float atan2)
#include "llk_sfpu/ckernel_sfpu_binary.h"                 // calculate_sfpu_binary / sfpu_binary_init (float mul/div)
#include "llk_sfpu/ckernel_sfpu_binary_bcast.h"           // calculate_binary_bcast / init_binary_bcast (float add/sub/mul, row/col bcast)
#include "llk_sfpu/ckernel_sfpu_binary_bitwise.h"         // calculate_sfpu_binary_bitwise (int32 and/or/xor)
#include "llk_sfpu/ckernel_sfpu_binary_comp.h"            // calculate_binary_comp_int32 (int gt/lt/le/ge)
#include "llk_sfpu/ckernel_sfpu_binary_fmod.h"            // calculate_sfpu_binary_fmod / calculate_fmod_int32
#include "llk_sfpu/ckernel_sfpu_binary_max_min.h"         // calculate_binary_max_min / _init_binary_max_min_
#include "llk_sfpu/ckernel_sfpu_binary_pow.h"             // calculate_sfpu_binary_pow / sfpu_binary_pow_init
#include "llk_sfpu/ckernel_sfpu_binary_remainder.h"       // calculate_sfpu_binary_remainder / calculate_remainder_int32
#include "llk_sfpu/ckernel_sfpu_clamped_silu_glu.h"       // calculate_clamped_silu_glu (silu(min(gate, 10)) * clamp(up, -10, 10))
#include "llk_sfpu/ckernel_sfpu_copy_dest_rows.h"         // copy_dest_band / copy_dest_row (row-granular Dest copies)
#include "llk_sfpu/ckernel_sfpu_copy_dest_values.h"       // copy_dest_value / copy_dest_value_init (Dest-to-Dest copy)
#include "llk_sfpu/ckernel_sfpu_div_int32.h"              // calculate_div_int32 / div_init (int32 / int32 -> fp32)
#include "llk_sfpu/ckernel_sfpu_div_int32_floor.h"        // calculate_div_int32_trunc / calculate_div_int32_floor
#include "llk_sfpu/ckernel_sfpu_gcd.h"                    // calculate_gcd / calculate_gcd_init
#include "llk_sfpu/ckernel_sfpu_geglu_tanh.h"             // calculate_geglu_tanh (gelu_tanh(gate) * up)
#include "llk_sfpu/ckernel_sfpu_int_sum.h"                // add_int (Dest tile += the next tile) / sum_int_init
#include "llk_sfpu/ckernel_sfpu_isclose.h"                // calculate_sfpu_isclose / isclose_init
#include "llk_sfpu/ckernel_sfpu_lcm.h"                    // calculate_lcm / calculate_lcm_init
#include "llk_sfpu/ckernel_sfpu_logaddexp.h"              // calculate_sfpu_logaddexp / calculate_sfpu_logaddexp_init
#include "llk_sfpu/ckernel_sfpu_logaddexp2.h"             // calculate_sfpu_logaddexp2 / calculate_sfpu_logaddexp2_init
#include "llk_sfpu/ckernel_sfpu_logsigmoid.h"             // calculate_logsigmoid (x, exp(-x) -> logsigmoid(x))
#include "llk_sfpu/ckernel_sfpu_mask.h"                   // calculate_mask / calculate_mask_posinf / calculate_int_mask
#include "llk_sfpu/ckernel_sfpu_moe_gate_sqrt_softplus.h" // calculate_moe_gate_sqrt_softplus_add_bias
#include "llk_sfpu/ckernel_sfpu_mul_int32.h"              // _mul_int32_ (int mul)
#include "llk_sfpu/ckernel_sfpu_quant.h"                  // quant_family / quant_family_init (quant/requant/dequant)
#include "llk_sfpu/ckernel_sfpu_shift.h"                  // calculate_binary_left_shift / right / logical right
#include "llk_sfpu/ckernel_sfpu_situ_glu.h"               // calculate_situ_glu (softcapped gate * sigmoid(gate) * softcapped up)
#include "llk_sfpu/llk_math_eltwise_binary_sfpu_macros.h"

// Fused BF16 backward kernels (<op>_bw_tile), dispatched as BinaryOp::<OP>_BW. To add one, include
// its header here and list it in SFPU_BW_BF16_OPS.
#include "llk_sfpu/ckernel_sfpu_abs_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_acos_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_asin_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_asinh_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_atanh_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_cosh_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_elu_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_erf_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_erfinv_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_exp2_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_expm1_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_hardshrink_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_hardsigmoid_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_hardswish_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_hardtanh_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_leaky_relu_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_log10_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_log1p_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_log2_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_log_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_log_sigmoid_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_logit_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_multigammaln_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_reciprocal_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_relu6_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_relu_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_selu_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_silu_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_sinh_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_softplus_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_softshrink_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_sqrt_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_square_bw_bf16.h"
#include "llk_sfpu/ckernel_sfpu_tanh_bw_bf16.h"

// X(BinaryOp enumerator, kernel name): calculate_<name>_bw_bf16.
#define SFPU_BW_BF16_OPS(X)          \
    X(ABS_BW, abs)                   \
    X(ACOS_BW, acos)                 \
    X(ASIN_BW, asin)                 \
    X(ASINH_BW, asinh)               \
    X(ATANH_BW, atanh)               \
    X(COSH_BW, cosh)                 \
    X(ELU_BW, elu)                   \
    X(ERF_BW, erf)                   \
    X(ERFINV_BW, erfinv)             \
    X(EXP2_BW, exp2)                 \
    X(EXPM1_BW, expm1)               \
    X(HARDSHRINK_BW, hardshrink)     \
    X(HARDSIGMOID_BW, hardsigmoid)   \
    X(HARDSWISH_BW, hardswish)       \
    X(HARDTANH_BW, hardtanh)         \
    X(LEAKY_RELU_BW, leaky_relu)     \
    X(LOG_BW, log)                   \
    X(LOG10_BW, log10)               \
    X(LOG1P_BW, log1p)               \
    X(LOG2_BW, log2)                 \
    X(LOG_SIGMOID_BW, log_sigmoid)   \
    X(LOGIT_BW, logit)               \
    X(MULTIGAMMALN_BW, multigammaln) \
    X(RECIPROCAL_BW, reciprocal)     \
    X(RELU_BW, relu)                 \
    X(RELU6_BW, relu6)               \
    X(RSQRT_BW, rsqrt)               \
    X(SELU_BW, selu)                 \
    X(SIGMOID_BW, sigmoid)           \
    X(SILU_BW, silu)                 \
    X(SINH_BW, sinh)                 \
    X(SOFTPLUS_BW, softplus)         \
    X(SOFTSHRINK_BW, softshrink)     \
    X(SQRT_BW, sqrt)                 \
    X(SQUARE_BW, square)             \
    X(TANH_BW, tanh)

// Ternary SFPU op headers (consumed by the ternary dispatchers below).
// To add a new Quasar ternary SFPU op:
// 1. Include its ckernel header below.
// 2. Add the SfpuType enumerator if it is not there.
// 3. Add the `if constexpr` branch in call_ternary_sfpu_operation_quasar()
//    and init_ternary_sfpu_operation_quasar().
#include "llk_sfpu/ckernel_sfpu_addcdiv.h"
#include "llk_sfpu/ckernel_sfpu_addcmul.h"
#include "llk_sfpu/ckernel_sfpu_lerp.h"
#include "llk_sfpu/ckernel_sfpu_mac.h"
#include "llk_sfpu/ckernel_sfpu_snake_beta.h"
#include "llk_sfpu/ckernel_sfpu_where.h"
#include "llk_sfpu/llk_math_eltwise_ternary_sfpu_macros.h"

// rand defaults; the RAND_RANGE / RAND_SEED template parameters override them.
#ifndef RAND_FROM_BITS
#define RAND_FROM_BITS 0x3F800000u // 1.0f
#endif
#ifndef RAND_SCALE_BITS
#define RAND_SCALE_BITS 0x40000000u // 2.0f
#endif
#ifndef RAND_SEED
#define RAND_SEED 0x12345678u
#endif

// Per-face iterations of the unary harness; the SFPU_TEST_ITERATIONS template parameter overrides it.
#ifndef SFPU_TEST_ITERATIONS
#define SFPU_TEST_ITERATIONS SFPU_ITERATIONS
#endif

namespace test_utils
{

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

template <auto>
inline constexpr bool unhandled_op = false;

template <sfpi::DataLayout L>
using layout_c = std::integral_constant<sfpi::DataLayout, L>;

// Calls fn(layout_c<L>{}) with the explicit SFPLOAD/SFPSTORE layout of a float Dest: F32 on a 32-bit Dest, else F16a or
// F16b by the family's exponent width. A family with no explicit layout gets Default (HW-implied).
template <bool EN_32BIT_DEST, typename Fn>
inline void dispatch_dest_float_layout(const DataFormat family, Fn&& fn)
{
    if constexpr (EN_32BIT_DEST)
    {
        fn(layout_c<sfpi::DataLayout::F32> {});
    }
    else
    {
        switch (family)
        {
            case DataFormat::Float16:
            case DataFormat::MxFp4_2x_A:
                fn(layout_c<sfpi::DataLayout::F16a> {});
                break;
            case DataFormat::Float16_b:
            case DataFormat::MxFp4_2x_B:
                fn(layout_c<sfpi::DataLayout::F16b> {});
                break;
            default:
                fn(layout_c<sfpi::DataLayout::Default> {});
                break;
        }
    }
}

// SFPU_COMPUTE_API_KERNELS (set by the test, and by every perf id) sends exp and square through
// calculate_exponential / calculate_square, the kernels exp_tile / square_tile call, which take the HW-implied
// (Default) Dest format. It sends float ADD through SfpuDestOp<BinaryFloatMath<ADD>> (the replay add_binary_tile
// calls), or calculate_sfpu_binary for NearestEven on a 16-bit Dest and for ITERATIONS != 8. Without it exp, square
// and float ADD go through the op types with an explicit layout.
// It also sends sigmoid and silu through the init-function overload of llk_math_eltwise_unary_sfpu_init (sigmoid_init as
// init_func) and calculate_sigmoid / calculate_silu.
#ifdef SFPU_COMPUTE_API_KERNELS
inline constexpr bool kComputeApiKernels = true;
#else
inline constexpr bool kComputeApiKernels = false;
#endif

// SFPU_OP_TYPES sends every op that has an op tag (the *_op_tag maps below) through its Dest op type with an explicit
// layout, in the init step and in the call. It never runs a named kernel in place of an op type: an op with no op tag
// does not build, and an op on a Dest family its op type does not serve stops at an LLK_ASSERT. Not to be defined
// together with SFPU_COMPUTE_API_KERNELS.
#ifdef SFPU_OP_TYPES
inline constexpr bool kOpTypes = true;
#else
inline constexpr bool kOpTypes = false;
#endif
static_assert(!(kOpTypes && kComputeApiKernels), "SFPU_OP_TYPES and SFPU_COMPUTE_API_KERNELS select different kernels for one op: define at most one");

// SFPU_UNARY_SIGN_MAGNITUDE (with SFPU_OP_TYPES) runs the Int32 op types of the unary dispatch on a sign-magnitude Dest
// (SM32). SFPU_UNARY_ZERO_COMP_CASTS picks, of the two op types that compare a sign-magnitude Int32 with zero, the one
// that casts to two's complement first.
#ifdef SFPU_UNARY_SIGN_MAGNITUDE
inline constexpr bool kUnarySignMagnitude = true;
#else
inline constexpr bool kUnarySignMagnitude = false;
#endif
#ifdef SFPU_UNARY_ZERO_COMP_CASTS
inline constexpr bool kUnaryZeroCompCasts = true;
#else
inline constexpr bool kUnaryZeroCompCasts = false;
#endif
static_assert(kOpTypes || !kUnarySignMagnitude, "SFPU_UNARY_SIGN_MAGNITUDE picks the layout of the op types: define it with SFPU_OP_TYPES");
static_assert(
    kUnarySignMagnitude || !kUnaryZeroCompCasts, "SFPU_UNARY_ZERO_COMP_CASTS picks a sign-magnitude op type: define it with SFPU_UNARY_SIGN_MAGNITUDE");

// SFPU_UNARY_MAX_MIN_SIGN_MAGNITUDE runs unary_max_int32 / unary_min_int32 on a sign-magnitude Dest.
#ifdef SFPU_UNARY_MAX_MIN_SIGN_MAGNITUDE
inline constexpr bool kUnaryMaxMinSignMagnitude = true;
#else
inline constexpr bool kUnaryMaxMinSignMagnitude = false;
#endif

/** @brief Layout the Int32 op type of a unary op runs on. */
template <SfpuType OPERATION>
inline constexpr sfpi::DataLayout unary_i32_op_layout =
    kUnarySignMagnitude || (kUnaryMaxMinSignMagnitude && (OPERATION == SfpuType::unary_max_int32 || OPERATION == SfpuType::unary_min_int32))
        ? sfpi::DataLayout::SM32
        : sfpi::DataLayout::I32;

// Threshold of the float relu_min / relu_max dispatch.
inline constexpr std::uint32_t kReluThresholdBits = 0x40A00000u; // 5.0f

// Scalar of the float unary_max / unary_min dispatch; the default matches UnarySFPUGolden UNARY_MAX_MIN_VALUE.
#ifdef SFPU_UNARY_MAX_MIN_SCALAR
inline constexpr std::uint32_t kUnaryMaxMinFloatScalar = SFPU_UNARY_MAX_MIN_SCALAR;
#else
inline constexpr std::uint32_t kUnaryMaxMinFloatScalar = 0x00000000; // 0.0 (fp32)
#endif

// Values of the op types that call_unary_sfpu_operation_quasar's named kernels take from the same defines.
#ifdef SFPU_RELU_MIN_INT_THRESHOLD
inline constexpr std::uint32_t kReluMinIntThreshold = SFPU_RELU_MIN_INT_THRESHOLD;
#else
inline constexpr std::uint32_t kReluMinIntThreshold = 5u;
#endif
#ifdef SFPU_POWER_ITERATIVE_EXPONENT
inline constexpr std::uint32_t kPowerIterativeExponent = SFPU_POWER_ITERATIVE_EXPONENT;
#else
inline constexpr std::uint32_t kPowerIterativeExponent = 3u;
#endif

// Scalar of the unary_max_int32 / unary_min_int32 dispatch, a two's-complement int32; the default matches
// UnarySFPUGolden INT_MAXMIN_SCALAR.
#ifdef SFPU_UNARY_MAX_MIN_SCALAR
inline constexpr std::uint32_t kUnaryMaxMinInt32Scalar = SFPU_UNARY_MAX_MIN_SCALAR;
#else
inline constexpr std::uint32_t kUnaryMaxMinInt32Scalar = 1000;
#endif

// Mirrored by EMA_ALPHA_BITS / EMA_BETA_BITS in helpers/sfpu_dispatch_constants.py.
inline constexpr std::uint32_t kEmaAlphaBits = 0x3F19999Au; // 0.6f
inline constexpr std::uint32_t kEmaBetaBits  = 0x3ECCCCCCu; // 1.0f - 0.6f, as ttnn.ema derives beta

// Dropout defaults (p = 0, so x * 2.0) match sfpu_dispatch_constants.py; SFPU_DROPOUT_PARAMS overrides them.
#ifdef SFPU_DROPOUT_PROBABILITY
constexpr std::uint32_t kDropoutProbability = SFPU_DROPOUT_PROBABILITY;
constexpr std::uint32_t kDropoutSeed        = SFPU_DROPOUT_SEED;
constexpr std::uint32_t kDropoutScaleBits   = SFPU_DROPOUT_SCALE_BITS;
#else
constexpr std::uint32_t kDropoutProbability = 0u;
constexpr std::uint32_t kDropoutSeed        = 0xDEADBEEFu;
constexpr std::uint32_t kDropoutScaleBits   = 0x40000000u; // scale = 2.0f
#endif

// Softplus defaults (beta = 1, threshold = 20) match UnarySFPUGolden._softplus; SFPU_SOFTPLUS_PARAMS overrides them.
#ifdef SOFTPLUS_TEST_BETA
constexpr std::uint32_t kSoftplusBetaBits           = SOFTPLUS_TEST_BETA;
constexpr std::uint32_t kSoftplusBetaReciprocalBits = SOFTPLUS_TEST_BETA_RECIP;
constexpr std::uint32_t kSoftplusThresholdBits      = SOFTPLUS_TEST_THRESHOLD;
#else
constexpr std::uint32_t kSoftplusBetaBits           = 0x3F800000u; // 1.0f
constexpr std::uint32_t kSoftplusBetaReciprocalBits = 0x3F800000u; // 1.0f
constexpr std::uint32_t kSoftplusThresholdBits      = 0x41A00000u; // 20.0f
#endif

/**
 * @brief Seed dropout's hash stream with an explicit seed (fuser path; the dispatcher passes kDropoutSeed).
 *
 * @tparam APPROX Whether to use the approximate path (dropout has none).
 * @param seed Seed handed to dropout_init.
 */
template <bool APPROX = false>
void init_dropout_quasar(std::uint32_t seed)
{
    dropout_init<APPROX>(seed);
}

/**
 * @brief Apply dropout in-place on one Dest tile with explicit parameters (fuser path).
 *
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam APPROX Whether to use the approximate path (dropout has none).
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam TILE_SHAPE Dest footprint used to locate the tile.
 * @param dst_index Destination tile index operated on (already offset by DST_INDEX).
 * @param probability Drop probability as p * INT_MAX.
 * @param scale_bits fp32 bit pattern of the scale applied to kept data.
 * @tparam vector_mode Faces to process.
 * @note Must be preceded by @ref init_dropout_quasar.
 */
template <
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    bool APPROX                             = false,
    int ITERATIONS                          = SFPU_ITERATIONS,
    ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x32,
    VectorMode vector_mode                  = VectorMode::RC>
void call_dropout_quasar(std::uint32_t dst_index, std::uint32_t probability, std::uint32_t scale_bits)
{
    SFPU_UNARY_CALL_TINY_TILE(
        DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_dropout, (APPROX, ITERATIONS), dst_index, vector_mode, probability, scale_bits);
}

/**
 * @brief Whether OPERATION is one of the six comparison-to-zero modes.
 *
 * The comp family needs a runtime format switch (@ref call_zero_comp_operation_quasar)
 * to pick the integer-vs-float compare path, unlike the float-only unary ops, so the
 * dispatcher special-cases it.
 *
 * @param op The SFPU operation type to classify.
 */
inline constexpr bool is_zero_comp_op(SfpuType op)
{
    return op == SfpuType::equal_zero || op == SfpuType::not_equal_zero || op == SfpuType::less_than_zero || op == SfpuType::greater_than_zero ||
           op == SfpuType::less_than_equal_zero || op == SfpuType::greater_than_equal_zero;
}

/**
 * @brief Whether OPERATION is one of the six comparisons with a scalar.
 *
 * @param op The SFPU operation type to classify.
 */
inline constexpr bool is_unary_scalar_comp_op(SfpuType op)
{
    return op == SfpuType::unary_gt || op == SfpuType::unary_lt || op == SfpuType::unary_ge || op == SfpuType::unary_le || op == SfpuType::unary_eq ||
           op == SfpuType::unary_ne;
}

/**
 * @brief Whether OPERATION is one of the trigonometry / inverse-hyperbolic ops.
 *
 * They share one init (@ref init_trigonometry, which programs ADDR_MOD_6 for the
 * auto-incrementing Dest store) since every trig body has the same load/compute/store shape.
 *
 * @param op The SFPU operation type to classify.
 */
inline constexpr bool is_trig_op(SfpuType op)
{
    return op == SfpuType::sine || op == SfpuType::cosine || op == SfpuType::acosh || op == SfpuType::asinh || op == SfpuType::atanh;
}

/**
 * @brief Whether OPERATION is one of the isinf / isnan predicates (one templated kernel).
 *
 * @param op The SFPU operation type to classify.
 */
inline constexpr bool is_isinf_isnan_op(SfpuType op)
{
    return op == SfpuType::isinf || op == SfpuType::isposinf || op == SfpuType::isneginf || op == SfpuType::isnan || op == SfpuType::isfinite;
}

/** @brief What an op tag map returns for an op with no Dest op type on that kind of Dest. */
struct no_op_tag
{
};

template <typename TAG>
inline constexpr bool is_op_tag = !std::is_same_v<TAG, no_op_tag>;

/**
 * @brief Float layout the init step names for a Dest op type. The tile call picks F16a or F16b from the Dest
 *        family at run time; init_op() of an op type depends on the layout through the Dest width only.
 */
template <bool is_fp32_dest_acc_en>
inline constexpr sfpi::DataLayout dest_float_init_layout = is_fp32_dest_acc_en ? sfpi::DataLayout::F32 : sfpi::DataLayout::F16b;

/** @brief Dest families the float op type of an op serves; the named kernel takes the rest. */
enum class FloatOpFamilies
{
    Any,
    NotInt32,  // an Int32 Dest keeps the named kernel: it has no Int32 op type
    FloatOnly, // every integer Dest keeps the named kernel (it takes the narrow integer widths too) or its own Int32 tag
};

/**
 * @brief Op tag (`ckernel::op::<Name>`, ckernel_sfpu_ops.h) of a unary op on a float Dest; no_op_tag when it has none.
 *
 * exp and square are not here: call_unary_sfpu_operation_quasar names their op types itself.
 *
 * @tparam OPERATION The SFPU operation type.
 * @tparam APPROX Whether operations with approximate and accurate paths use the approximate path.
 */
template <SfpuType OPERATION, bool APPROX>
constexpr auto unary_float_op_tag()
{
    namespace op = ckernel::op;
    if constexpr (OPERATION == SfpuType::abs)
    {
        return op::Abs {};
    }
    else if constexpr (OPERATION == SfpuType::fill)
    {
        return op::Fill {};
    }
    else if constexpr (OPERATION == SfpuType::gelu)
    {
        return op::Gelu<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::relu)
    {
        return op::Relu {};
    }
    else if constexpr (OPERATION == SfpuType::lrelu)
    {
        return op::LeakyRelu {};
    }
    else if constexpr (OPERATION == SfpuType::relu_min)
    {
        return op::UnaryMax {};
    }
    else if constexpr (OPERATION == SfpuType::relu_max)
    {
        return op::ReluMax {};
    }
    else if constexpr (OPERATION == SfpuType::reciprocal)
    {
        return op::Recip<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::sqrt)
    {
        return op::Sqrt {};
    }
    else if constexpr (OPERATION == SfpuType::tanh)
    {
        return op::Tanh {};
    }
    else if constexpr (OPERATION == SfpuType::sigmoid)
    {
        return op::Sigmoid {};
    }
    else if constexpr (OPERATION == SfpuType::silu)
    {
        return op::Silu {};
    }
    else if constexpr (OPERATION == SfpuType::rsqrt)
    {
        return op::Rsqrt<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::sine)
    {
        return op::Sine {};
    }
    else if constexpr (OPERATION == SfpuType::cosine)
    {
        return op::Cosine {};
    }
    else if constexpr (OPERATION == SfpuType::acosh)
    {
        return op::Acosh {};
    }
    else if constexpr (OPERATION == SfpuType::asinh)
    {
        return op::Asinh {};
    }
    else if constexpr (OPERATION == SfpuType::atanh)
    {
        return op::Atanh {};
    }
    else if constexpr (OPERATION == SfpuType::tan)
    {
        return op::Tangent {};
    }
    else if constexpr (OPERATION == SfpuType::atan)
    {
        return op::Atan {};
    }
    else if constexpr (OPERATION == SfpuType::sinh)
    {
        return op::Sinh {};
    }
    else if constexpr (OPERATION == SfpuType::cosh)
    {
        return op::Cosh {};
    }
    else if constexpr (OPERATION == SfpuType::asin)
    {
        return op::Asin {};
    }
    else if constexpr (OPERATION == SfpuType::acos)
    {
        return op::Acos {};
    }
    else if constexpr (OPERATION == SfpuType::negative)
    {
        return op::Negative {};
    }
    else if constexpr (OPERATION == SfpuType::log1p)
    {
        return op::Log1p {};
    }
    else if constexpr (OPERATION == SfpuType::softplus)
    {
        return op::Softplus {};
    }
    else if constexpr (OPERATION == SfpuType::clamp)
    {
        return op::Clamp {};
    }
    else if constexpr (OPERATION == SfpuType::unary_max)
    {
        return op::UnaryMax {};
    }
    else if constexpr (OPERATION == SfpuType::unary_min)
    {
        return op::UnaryMin {};
    }
    else if constexpr (is_zero_comp_op(OPERATION))
    {
        return op::ZeroComp<OPERATION> {};
    }
    else if constexpr (OPERATION == SfpuType::signbit)
    {
        return op::Signbit {};
    }
    else if constexpr (OPERATION == SfpuType::floor)
    {
        return op::Floor {};
    }
    else if constexpr (OPERATION == SfpuType::ceil)
    {
        return op::Ceil {};
    }
    else if constexpr (OPERATION == SfpuType::trunc)
    {
        return op::Trunc {};
    }
    else if constexpr (OPERATION == SfpuType::frac)
    {
        return op::Frac {};
    }
    else if constexpr (OPERATION == SfpuType::round)
    {
        return op::Round {};
    }
    else if constexpr (OPERATION == SfpuType::add1)
    {
        return op::Add1 {};
    }
    else if constexpr (OPERATION == SfpuType::hardsigmoid)
    {
        return op::Hardsigmoid {};
    }
    else if constexpr (OPERATION == SfpuType::celu)
    {
        return op::Celu {};
    }
    else if constexpr (OPERATION == SfpuType::elu)
    {
        return op::Elu {};
    }
    else if constexpr (OPERATION == SfpuType::hardmish)
    {
        return op::Hardmish {};
    }
    else if constexpr (OPERATION == SfpuType::mish)
    {
        return op::Mish<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::hardshrink)
    {
        return op::Hardshrink {};
    }
    else if constexpr (OPERATION == SfpuType::hardtanh)
    {
        return op::Clamp {};
    }
    else if constexpr (OPERATION == SfpuType::heaviside)
    {
        return op::Heaviside {};
    }
    else if constexpr (OPERATION == SfpuType::prelu)
    {
        return op::Prelu {};
    }
    else if constexpr (OPERATION == SfpuType::selu)
    {
        return op::Selu {};
    }
    else if constexpr (OPERATION == SfpuType::softshrink)
    {
        return op::Softshrink {};
    }
    else if constexpr (OPERATION == SfpuType::softsign)
    {
        return op::Softsign<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::sigmoid_appx)
    {
        return op::SigmoidAppx {};
    }
    else if constexpr (OPERATION == SfpuType::tanhshrink)
    {
        return op::Tanhshrink {};
    }
    else if constexpr (OPERATION == SfpuType::xielu)
    {
        return op::Xielu {};
    }
    else if constexpr (OPERATION == SfpuType::cbrt)
    {
        return op::Cbrt {};
    }
    else if constexpr (OPERATION == SfpuType::exp2)
    {
        return op::Exp2 {};
    }
    else if constexpr (OPERATION == SfpuType::expm1)
    {
        return op::Expm1 {};
    }
    else if constexpr (OPERATION == SfpuType::rpow)
    {
        return op::Rpow {};
    }
    else if constexpr (OPERATION == SfpuType::sign)
    {
        return op::Sign {};
    }
    else if constexpr (OPERATION == SfpuType::power)
    {
        return op::UnaryPower<true /*IS_POSITIVE_EXPONENT*/> {};
    }
    else if constexpr (OPERATION == SfpuType::log)
    {
        return op::Log<APPROX /*FAST_APPROX*/> {};
    }
    else if constexpr (OPERATION == SfpuType::log_with_base)
    {
        return op::Log2<APPROX /*FAST_APPROX*/> {};
    }
    else if constexpr (OPERATION == SfpuType::log10)
    {
        return op::LogWithBase<APPROX /*FAST_APPROX*/> {};
    }
    else if constexpr (OPERATION == SfpuType::digamma)
    {
        return op::Digamma {};
    }
    else if constexpr (OPERATION == SfpuType::erf)
    {
        return op::Erf<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::erfc)
    {
        return op::Erfc {};
    }
    else if constexpr (OPERATION == SfpuType::erfinv)
    {
        return op::Erfinv {};
    }
    else if constexpr (OPERATION == SfpuType::i0)
    {
        return op::I0 {};
    }
    else if constexpr (OPERATION == SfpuType::i1)
    {
        return op::I1<APPROX> {};
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        return op::LgammaStirling {};
    }
    else if constexpr (OPERATION == SfpuType::polygamma)
    {
        return op::Polygamma<APPROX> {};
    }
    else if constexpr (is_isinf_isnan_op(OPERATION))
    {
        return op::IsinfIsnan<OPERATION> {};
    }
    else if constexpr (OPERATION == SfpuType::logical_not_unary)
    {
        return op::LogicalNot {};
    }
    else if constexpr (
        OPERATION == SfpuType::unary_gt || OPERATION == SfpuType::unary_lt || OPERATION == SfpuType::unary_ge || OPERATION == SfpuType::unary_le ||
        OPERATION == SfpuType::unary_eq || OPERATION == SfpuType::unary_ne)
    {
        return op::UnaryCompFloat<OPERATION> {};
    }
    else if constexpr (OPERATION == SfpuType::threshold)
    {
        return op::Threshold {};
    }
    else if constexpr (OPERATION == SfpuType::fmod)
    {
        return op::Fmod {};
    }
    else if constexpr (OPERATION == SfpuType::remainder)
    {
        return op::Remainder {};
    }
    else if constexpr (OPERATION == SfpuType::rdiv)
    {
        return op::Rdiv<APPROX, ckernel::RoundingMode::None> {};
    }
    else if constexpr (OPERATION == SfpuType::identity)
    {
        return op::Identity {};
    }
    else if constexpr (OPERATION == SfpuType::cast_fp32_to_fp16a)
    {
        return op::CastFp32ToFp16a {};
    }
    else if constexpr (OPERATION == SfpuType::softcap)
    {
        return op::Softcap {};
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative)
    {
        return op::TanhDerivative {};
    }
    else
    {
        return no_op_tag {};
    }
}

/**
 * @brief Op tag of a unary op on an Int32 Dest, which runs on @ref unary_i32_op_layout; no_op_tag when it has none.
 *
 * The comparisons with a scalar have no named Int32 kernel in @ref call_unary_sfpu_operation_quasar: on an Int32 Dest
 * they run in an SFPU_OP_TYPES build only.
 */
template <SfpuType OPERATION>
constexpr auto unary_i32_op_tag()
{
    namespace op = ckernel::op;
    if constexpr (OPERATION == SfpuType::abs_int32)
    {
        return op::Abs {};
    }
    else if constexpr (OPERATION == SfpuType::fill)
    {
        return op::Fill {};
    }
    else if constexpr (OPERATION == SfpuType::negative)
    {
        return op::Negative {};
    }
    else if constexpr (OPERATION == SfpuType::logical_not_unary)
    {
        return op::LogicalNot {};
    }
    else if constexpr (OPERATION == SfpuType::bitwise_not)
    {
        return op::BitwiseNot {};
    }
    else if constexpr (OPERATION == SfpuType::left_shift)
    {
        return op::LeftShift {};
    }
    else if constexpr (OPERATION == SfpuType::right_shift)
    {
        return op::RightShift {};
    }
    else if constexpr (OPERATION == SfpuType::bitwise_and)
    {
        return op::UnaryBitwise<ckernel::sfpu::UnaryBitwiseOp::AND> {};
    }
    else if constexpr (OPERATION == SfpuType::bitwise_or)
    {
        return op::UnaryBitwise<ckernel::sfpu::UnaryBitwiseOp::OR> {};
    }
    else if constexpr (OPERATION == SfpuType::bitwise_xor)
    {
        return op::UnaryBitwise<ckernel::sfpu::UnaryBitwiseOp::XOR> {};
    }
    else if constexpr (OPERATION == SfpuType::rsub_scalar_int32)
    {
        return op::RsubScalarInt {};
    }
    else if constexpr (OPERATION == SfpuType::unary_max_int32)
    {
        return op::UnaryMax {};
    }
    else if constexpr (OPERATION == SfpuType::unary_min_int32)
    {
        return op::UnaryMin {};
    }
    else if constexpr (kUnaryZeroCompCasts && is_zero_comp_op(OPERATION))
    {
        return op::CompIntZero<OPERATION> {};
    }
    else if constexpr (is_zero_comp_op(OPERATION))
    {
        return op::ZeroComp<OPERATION> {};
    }
    else if constexpr (is_unary_scalar_comp_op(OPERATION))
    {
        return op::CompUnaryInt<OPERATION> {};
    }
    else
    {
        return no_op_tag {};
    }
}

/**
 * @brief Whether `dest_op_t<op::Typecast<layout of OUT>, layout of IN>` is the cast calculate_typecast<IN, OUT,
 *        EN_32BIT_DEST> runs. The tag takes the register width from the input layout, so a bf16 end in a 32-bit Dest
 *        (loaded / stored as fp32) and an 8-bit result on a width the input layout does not state have no op type here,
 *        nor do Tf32 and the formats with no SFPU layout. Float32 to UInt16 has none either.
 */
template <DataFormat IN, DataFormat OUT, bool EN_32BIT_DEST>
constexpr bool typecast_has_dest_op_type()
{
    constexpr sfpi::DataLayout in  = _typecast_layout_<IN>();
    constexpr sfpi::DataLayout out = _typecast_layout_<OUT>();
    constexpr bool in_is_32bit     = in == sfpi::DataLayout::F32 || in == sfpi::DataLayout::I32;
    // A bf16 source in a 32-bit Dest is a full fp32; the op type loads what its layout says. A bf16 result is
    // stored as fp32 by the op type itself.
    constexpr bool bf16_as_fp32 = EN_32BIT_DEST && IN == DataFormat::Float16_b;
    return _typecast_format_<in>() == IN && _typecast_format_<out>() == OUT && !(IN == DataFormat::Float32 && OUT == DataFormat::UInt16) && !bf16_as_fp32 &&
           (!_typecast_is_int8_<OUT>() || in_is_32bit == EN_32BIT_DEST);
}

/** @brief Dest families the float op type of a unary op serves. */
constexpr FloatOpFamilies unary_float_op_families(const SfpuType op)
{
    if (op == SfpuType::relu || op == SfpuType::relu_min || op == SfpuType::relu_max || op == SfpuType::clamp || op == SfpuType::identity)
    {
        return FloatOpFamilies::NotInt32;
    }
    if (is_zero_comp_op(op) || op == SfpuType::signbit)
    {
        return FloatOpFamilies::FloatOnly;
    }
    return FloatOpFamilies::Any;
}

/**
 * @brief Run-time values the dispatch passes to a unary op type, in the order its tag documents. The fixed
 *        parameters match the Blackhole harness (sfpu_operations.h) and helpers/sfpu_dispatch_constants.py,
 *        which the goldens read. fill takes its value from the caller.
 */
template <SfpuType OPERATION>
constexpr auto unary_op_values()
{
    if constexpr (OPERATION == SfpuType::lrelu)
    {
        return std::make_tuple(0x3dcccccdu /* slope: 0.1f */);
    }
    else if constexpr (OPERATION == SfpuType::relu_min)
    {
        return std::make_tuple(kReluThresholdBits);
    }
    else if constexpr (OPERATION == SfpuType::relu_max)
    {
        return std::make_tuple(kReluThresholdBits);
    }
    else if constexpr (OPERATION == SfpuType::softplus)
    {
        return std::make_tuple(0x3F800000u /* beta */, 0x3F800000u /* 1 / beta */, 0x41A00000u /* threshold */);
    }
    else if constexpr (OPERATION == SfpuType::clamp)
    {
        return std::make_tuple(0xBF800000u /* min = -1.0f */, 0x3F800000u /* max = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_max)
    {
        return std::make_tuple(kUnaryMaxMinFloatScalar);
    }
    else if constexpr (OPERATION == SfpuType::unary_min)
    {
        return std::make_tuple(kUnaryMaxMinFloatScalar);
    }
    else if constexpr (OPERATION == SfpuType::round)
    {
        return std::make_tuple(0 /* decimals */);
    }
    else if constexpr (OPERATION == SfpuType::celu)
    {
        return std::make_tuple(0x3f800000u /* alpha = 1.0f */, 0x3f800000u /* 1 / alpha = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::elu)
    {
        return std::make_tuple(0x3f800000u /* slope = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::hardshrink)
    {
        return std::make_tuple(0x3f000000u /* lambda = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::hardtanh)
    {
        return std::make_tuple(0xBF800000u /* min = -1.0f */, 0x3F800000u /* max = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::heaviside)
    {
        return std::make_tuple(0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::prelu)
    {
        return std::make_tuple(0x3e800000u /* slope = 0.25f */);
    }
    else if constexpr (OPERATION == SfpuType::selu)
    {
        return std::make_tuple(0x3f867d5fu /* scale ~= 1.0507 */, 0x3fd62d7du /* alpha ~= 1.6733 */);
    }
    else if constexpr (OPERATION == SfpuType::softshrink)
    {
        return std::make_tuple(0x3f000000u /* lambda = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::xielu)
    {
        return std::make_tuple(0x3f800000u /* alpha_p = 1.0f */, 0x3f800000u /* alpha_n = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::rpow)
    {
        return std::make_tuple(0x40000000u /* base = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::power)
    {
        return std::make_tuple(0x40000000u /* exponent = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::log_with_base)
    {
        return std::make_tuple(0x3fb8aa3bu /* 1 / ln(2) */);
    }
    else if constexpr (OPERATION == SfpuType::log10)
    {
        return std::make_tuple(0x3ede5bd9u /* 1 / ln(10) */);
    }
    else if constexpr (OPERATION == SfpuType::polygamma)
    {
        return std::make_tuple(0x3f800000u /* n = 1.0f */, 0x3f800000u /* scale = 1.0f */);
    }
    else if constexpr (
        OPERATION == SfpuType::unary_gt || OPERATION == SfpuType::unary_lt || OPERATION == SfpuType::unary_ge || OPERATION == SfpuType::unary_le ||
        OPERATION == SfpuType::unary_eq || OPERATION == SfpuType::unary_ne)
    {
        return std::make_tuple(0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::threshold)
    {
        return std::make_tuple(0x40A00000u /* threshold = 5.0f */, 0x41200000u /* value = 10.0f */);
    }
    else if constexpr (OPERATION == SfpuType::left_shift)
    {
        return std::make_tuple(3u /* shift */);
    }
    else if constexpr (OPERATION == SfpuType::right_shift)
    {
        return std::make_tuple(3u /* shift */);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_and)
    {
        return std::make_tuple(0x70FF00F5u /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_or)
    {
        return std::make_tuple(0x70FF00F5u /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_xor)
    {
        return std::make_tuple(0x70FF00F5u /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::rsub_scalar_int32)
    {
        return std::make_tuple(0x7FFFFFFFu /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::rdiv)
    {
        return std::make_tuple(0x40000000u /* value = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::softcap)
    {
        return std::make_tuple(0x40A00000u /* beta = 5.0f */, 0x3E4CCCCDu /* 1 / beta = 0.2f */);
    }
    else
    {
        return std::make_tuple();
    }
}

// Comparand of the Int32 comparisons with a scalar (op::CompUnaryInt). Negative: its sign-magnitude word differs from its
// two's-complement one, and sign-magnitude words below zero order the other way round when read as two's complement.
inline constexpr std::int32_t kUnaryCompInt32Scalar = -1000;

/**
 * @brief Run-time values the dispatch passes to the Int32 op type of a unary op: those of @ref unary_op_values, except
 *        for the comparisons with a scalar, whose value there is a float, and for unary_max_int32 / unary_min_int32.
 */
template <SfpuType OPERATION>
constexpr auto unary_i32_op_values()
{
    if constexpr (is_unary_scalar_comp_op(OPERATION))
    {
        return std::make_tuple(static_cast<std::uint32_t>(kUnaryCompInt32Scalar));
    }
    else if constexpr (OPERATION == SfpuType::unary_max_int32 || OPERATION == SfpuType::unary_min_int32)
    {
        return std::make_tuple(kUnaryMaxMinInt32Scalar);
    }
    else
    {
        return unary_op_values<OPERATION>();
    }
}

/**
 * @brief Run init_op() of the Dest op types @ref run_unary_dest_op_type calls for a unary op.
 *
 * Only init_op(): the caller has run the shared SFPU init (_llk_math_eltwise_sfpu_init_) already, as the
 * op type's init() would.
 *
 * @tparam OPERATION The SFPU operation type.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam APPROX Whether operations with approximate and accurate paths use the approximate path.
 */
template <SfpuType OPERATION, bool is_fp32_dest_acc_en, bool APPROX>
inline void init_unary_dest_op_type()
{
    using FloatTag = decltype(unary_float_op_tag<OPERATION, APPROX>());
    using Int32Tag = decltype(unary_i32_op_tag<OPERATION>());
    if constexpr (is_op_tag<FloatTag>)
    {
        ckernel::sfpu::dest_op_t<FloatTag, dest_float_init_layout<is_fp32_dest_acc_en>>::init_op();
    }
    if constexpr (is_op_tag<Int32Tag>)
    {
        ckernel::sfpu::dest_op_t<Int32Tag, unary_i32_op_layout<OPERATION>>::init_op();
    }
}

/**
 * @brief Run the Dest op type of an op tag on the explicit float layout of the Dest family.
 *
 * @tparam OP Op tag (`ckernel::op::<Name>`, ckernel_sfpu_ops.h).
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam TILE_SHAPE Dest footprint used to locate the tiles.
 * @param family Dest family; @ref dispatch_dest_float_layout picks the SFPLOAD/SFPSTORE layout from it.
 * @param run_args Arguments of the op type's run(): the Dest tile indices, the vector mode, then the
 *        run-time values of the op in the order its tag documents.
 */
template <typename OP, DstSync DST_SYNC, bool is_fp32_dest_acc_en, int ITERATIONS, ckernel::trisc::DstTileShape TILE_SHAPE, typename... RunArgs>
inline void run_dest_float_op(const DataFormat family, const RunArgs... run_args)
{
    dispatch_dest_float_layout<is_fp32_dest_acc_en>(
        family,
        [=](auto l) { ckernel::sfpu::dest_op_t<OP, decltype(l)::value, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(run_args...); });
}

/**
 * @brief Run a unary op through its Dest op type (`dest_op_t<op::<Name>, layout>`) with an explicit layout.
 *
 * Float Dest takes the layout of its family; an Int32 Dest is two's complement (I32), as the kernels
 * @ref call_unary_sfpu_operation_quasar calls by name, or sign-magnitude (SM32) under SFPU_UNARY_SIGN_MAGNITUDE.
 *
 * @tparam OPERATION The SFPU operation type (compile-time `SfpuType` constant).
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam APPROX Whether operations with approximate and accurate paths use the approximate path.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam TILE_SHAPE Dest footprint used to locate the tile.
 * @tparam vector_mode Faces to process.
 * @tparam TYPECAST_IN_FORMAT,TYPECAST_OUT_FORMAT Formats of a typecast; other operations ignore them.
 * @param dst_index Destination tile index operated on.
 * @param sfpu_format Dest family.
 * @param fill_const_value Constant written by fill; other operations ignore it.
 * @return false when the op, or the op on this Dest family, has no op type here.
 * @note Must be preceded by @ref init_unary_sfpu_operation_quasar for the same op.
 */
template <
    SfpuType OPERATION,
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    bool APPROX,
    int ITERATIONS,
    ckernel::trisc::DstTileShape TILE_SHAPE,
    VectorMode vector_mode,
    DataFormat TYPECAST_IN_FORMAT,
    DataFormat TYPECAST_OUT_FORMAT>
inline bool run_unary_dest_op_type(const std::uint32_t dst_index, const DataFormat sfpu_format, [[maybe_unused]] const float fill_const_value)
{
    using FloatTag                       = decltype(unary_float_op_tag<OPERATION, APPROX>());
    using Int32Tag                       = decltype(unary_i32_op_tag<OPERATION>());
    [[maybe_unused]] const bool is_int32 = sfpu_format == DataFormat::Int32;
    [[maybe_unused]] const bool is_float = sfpu_format == DataFormat::Float16 || sfpu_format == DataFormat::Float16_b || sfpu_format == DataFormat::Float32;

    if constexpr (OPERATION == SfpuType::fill)
    {
        // The value is an integer on an integer layout and a float on a float one.
        if (is_int32)
        {
            // Negated on a sign-magnitude Dest: only a negative value has a word there that differs from its two's-complement one.
            const std::uint32_t value =
                kUnarySignMagnitude ? static_cast<std::uint32_t>(-static_cast<std::int32_t>(fill_const_value)) : static_cast<std::uint32_t>(fill_const_value);
            ckernel::sfpu::dest_op_t<Int32Tag, unary_i32_op_layout<OPERATION>, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                dst_index, vector_mode, value);
        }
        else
        {
            run_dest_float_op<FloatTag, DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE>(sfpu_format, dst_index, vector_mode, fill_const_value);
        }
        return true;
    }
    else if constexpr (OPERATION == SfpuType::typecast)
    {
        if constexpr (typecast_has_dest_op_type<TYPECAST_IN_FORMAT, TYPECAST_OUT_FORMAT, is_fp32_dest_acc_en>())
        {
            // Int32 is two's complement (I32). init_typecast is init_op() of this op type.
            using Tag = ckernel::op::Typecast<_typecast_layout_<TYPECAST_OUT_FORMAT>()>;
            ckernel::sfpu::dest_op_t<Tag, _typecast_layout_<TYPECAST_IN_FORMAT>(), ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                dst_index, vector_mode);
            return true;
        }
        else
        {
            return false;
        }
    }
    else if constexpr (OPERATION == SfpuType::power_iterative)
    {
#ifdef SFPU_POWER_ITERATIVE_RUNTIME_EXPONENT
        // Read back through a volatile, so the kernel cannot fold the exponent and takes the path a
        // runtime exponent takes.
        volatile std::uint32_t runtime_exponent = kPowerIterativeExponent;
        const std::uint32_t exponent            = runtime_exponent;
#else
        constexpr std::uint32_t exponent = kPowerIterativeExponent;
#endif
        run_dest_float_op<ckernel::op::UnaryPowerIterative, DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE>(
            sfpu_format, dst_index, vector_mode, exponent);
        return true;
    }
    else
    {
        if constexpr (OPERATION == SfpuType::relu_min)
        {
            if (is_int32)
            {
                // An Int32 relu_min is max(x, threshold) on two's complement.
                ckernel::sfpu::dest_op_t<ckernel::op::UnaryMax, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                    dst_index, vector_mode, kReluMinIntThreshold);
                return true;
            }
        }
        if constexpr (OPERATION == SfpuType::logical_not_unary)
        {
            if (sfpu_format == DataFormat::UInt16)
            {
                ckernel::sfpu::dest_op_t<FloatTag, sfpi::DataLayout::U16, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                    dst_index, vector_mode);
                return true;
            }
        }
        if constexpr (is_op_tag<Int32Tag>)
        {
            // An op with no float op type is integer-only and runs as Int32 whatever the family says.
            if (is_int32 || !is_op_tag<FloatTag>)
            {
                std::apply(
                    [&](const auto... values)
                    {
                        ckernel::sfpu::dest_op_t<Int32Tag, unary_i32_op_layout<OPERATION>, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                            dst_index, vector_mode, values...);
                    },
                    unary_i32_op_values<OPERATION>());
                return true;
            }
        }
        if constexpr (is_op_tag<FloatTag>)
        {
            constexpr FloatOpFamilies families = unary_float_op_families(OPERATION);
            if ((families == FloatOpFamilies::NotInt32 && is_int32) || (families == FloatOpFamilies::FloatOnly && !is_float))
            {
                return false;
            }
            std::apply(
                [&](const auto... values)
                { run_dest_float_op<FloatTag, DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE>(sfpu_format, dst_index, vector_mode, values...); },
                unary_op_values<OPERATION>());
            return true;
        }
        return false;
    }
}

/** @brief Whether @ref run_unary_dest_op_type names an op type for OPERATION itself, outside the *_op_tag maps. */
template <SfpuType OPERATION, DataFormat TYPECAST_IN_FORMAT, DataFormat TYPECAST_OUT_FORMAT, bool is_fp32_dest_acc_en>
constexpr bool unary_run_names_op_type()
{
    if constexpr (OPERATION == SfpuType::typecast)
    {
        return typecast_has_dest_op_type<TYPECAST_IN_FORMAT, TYPECAST_OUT_FORMAT, is_fp32_dest_acc_en>();
    }
    else
    {
        return OPERATION == SfpuType::power_iterative;
    }
}

// Ops @ref call_unary_sfpu_operation_quasar itself runs through their Dest op type, in every build but an
// SFPU_COMPUTE_API_KERNELS one.
constexpr bool unary_call_names_op_type(const SfpuType op)
{
    return op == SfpuType::exponential || op == SfpuType::square;
}

// Ops whose init below is the Compute API's whole *_tile_init, which runs _llk_math_eltwise_sfpu_init_ itself.
inline constexpr bool unary_sfpu_init_runs_sfpu_init(SfpuType op)
{
    return is_isinf_isnan_op(op) || op == SfpuType::hardmish || op == SfpuType::hardshrink || op == SfpuType::threshold || op == SfpuType::power_iterative ||
           op == SfpuType::i0 || op == SfpuType::bitwise_and || op == SfpuType::bitwise_or || op == SfpuType::bitwise_xor || op == SfpuType::tiled_prod;
}

/**
 * @brief Run the per-operation init step for a Quasar unary SFPU op.
 *
 * @tparam OPERATION The SFPU operation type (compile-time `SfpuType` constant).
 * @tparam EMA_OUT_TILE_DELTA Ema only: 0 writes in place (the fused path); EMA_OUTPUT_TILE_DELTA is `ema_init`'s.
 * @note Pair with @ref call_unary_sfpu_operation_quasar for the calculate step.
 */
template <SfpuType OPERATION, bool is_fp32_dest_acc_en, bool APPROX = false, std::uint32_t EMA_OUT_TILE_DELTA = 0>
void init_unary_sfpu_operation_quasar()
{
    // An op that runs through its Dest op type takes that op type's init_op() and nothing else. fmod and remainder
    // keep init_fmod / init_remainder below: those program the divisor, which init_op() does not take.
    if constexpr (
        kOpTypes && (is_op_tag<decltype(unary_float_op_tag<OPERATION, APPROX>())> || is_op_tag<decltype(unary_i32_op_tag<OPERATION>())>) &&
        OPERATION != SfpuType::fmod && OPERATION != SfpuType::remainder)
    {
        if constexpr (kUnarySignMagnitude && unary_sfpu_init_runs_sfpu_init(OPERATION))
        {
            // The caller leaves the shared SFPU init of these ops to their named init, which this branch does not run.
            _llk_math_eltwise_sfpu_init_();
        }
        init_unary_dest_op_type<OPERATION, is_fp32_dest_acc_en, APPROX>();
        return;
    }
    if constexpr (kOpTypes && OPERATION == SfpuType::power_iterative)
    {
        ckernel::sfpu::dest_op_t<ckernel::op::UnaryPowerIterative, dest_float_init_layout<is_fp32_dest_acc_en>>::init_op();
        return;
    }
    if constexpr (OPERATION == SfpuType::gelu)
    {
        gelu_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::abs || OPERATION == SfpuType::abs_int32)
    {
        abs_init();
    }
    else if constexpr (OPERATION == SfpuType::square)
    {
        init_square();
    }
    // exp/recip/rsqrt_tile_init run the op's init callback, which re-runs the common SFPU init before its constants.
    else if constexpr (OPERATION == SfpuType::exponential)
    {
        exp_init<APPROX, 0x3F800000, true /* CLAMP_NEGATIVE */, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::rsqrt)
    {
        rsqrt_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::add_rsqrt || OPERATION == SfpuType::add_rsqrt_scaled)
    {
        init_add_rsqrt<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::reciprocal)
    {
        recip_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (is_zero_comp_op(OPERATION))
    {
        init_zero_comp();
    }
    else if constexpr (OPERATION == SfpuType::signbit)
    {
        init_signbit();
    }
    else if constexpr (is_isinf_isnan_op(OPERATION) || OPERATION == SfpuType::sigmoid || OPERATION == SfpuType::silu)
    {
        if constexpr (kComputeApiKernels && (OPERATION == SfpuType::sigmoid || OPERATION == SfpuType::silu))
        {
            // signbit's init overwrites macro sequence 0 with a sequence the sigmoid / silu macro cannot work from (and rewrites the
            // macro control register). The test therefore fails unless the overload init below programs the macro itself, whatever
            // ran before it in the module.
            init_signbit();
            // The init-function overload, with sigmoid_init as init_func: it programs the SFPLOADMACRO sequence (sigmoid_silu_macro_init) before init_func.
            ::ckernel::llk_math_eltwise_unary_sfpu_init<OPERATION>([] { ckernel::sfpu::sigmoid_init<false>(); });
        }
        else
        {
            // What SFPU_UNARY_INIT(<op>) expands to in the Compute API's *_tile_init, so the bare init's dispatch to isinf_isnan_init or
            // sigmoid_silu_macro_init is what runs.
            ::ckernel::llk_math_eltwise_unary_sfpu_init<OPERATION>();
        }
    }
    else if constexpr (OPERATION == SfpuType::typecast)
    {
        init_typecast();
    }
    // The trig *_tile_init calls take the op's own init with the kernel's APPROX.
    else if constexpr (OPERATION == SfpuType::sine)
    {
        sine_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::cosine)
    {
        cosine_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::acosh || OPERATION == SfpuType::asinh)
    {
        init_inverse_hyperbolic<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::atanh)
    {
        init_atanh<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::tan)
    {
        tangent_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::atan)
    {
        atan_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::sinh)
    {
        sinh_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::cosh)
    {
        cosh_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::asin || OPERATION == SfpuType::acos)
    {
        asin_acos_init<is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::cumsum)
    {
        cumsum_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::cumprod)
    {
        cumprod_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::softplus)
    {
        softplus_init<is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::hardsigmoid)
    {
        hardsigmoid_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::celu)
    {
        celu_init();
    }
    else if constexpr (OPERATION == SfpuType::elu)
    {
        elu_init();
    }
    else if constexpr (OPERATION == SfpuType::hardmish)
    {
        // The Compute API's hardmish_tile_init expression, so the bare init's dispatch to hardmish_init is what runs.
        SFPU_UNARY_INIT(hardmish);
    }
    else if constexpr (OPERATION == SfpuType::mish)
    {
        mish_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::hardshrink)
    {
        // The Compute API's hardshrink_tile_init / threshold_tile_init expressions, so the bare init's dispatch is what runs.
        SFPU_UNARY_INIT(hardshrink);
    }
    else if constexpr (OPERATION == SfpuType::threshold)
    {
        SFPU_UNARY_INIT(threshold);
    }
    else if constexpr (OPERATION == SfpuType::hardtanh)
    {
        hardtanh_init();
    }
    else if constexpr (OPERATION == SfpuType::heaviside)
    {
        heaviside_init();
    }
    else if constexpr (OPERATION == SfpuType::prelu)
    {
        prelu_init();
    }
    else if constexpr (OPERATION == SfpuType::selu)
    {
        selu_init();
    }
    else if constexpr (OPERATION == SfpuType::softshrink)
    {
        softshrink_init();
    }
    else if constexpr (OPERATION == SfpuType::softsign)
    {
        init_softsign<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::sigmoid_appx)
    {
        sigmoid_appx_init();
    }
    else if constexpr (OPERATION == SfpuType::tanh)
    {
        // calculate_tanh stores through the ADDR_MOD_6 tanh_init programs, as tanh_tile_init does.
        tanh_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::tanhshrink)
    {
        tanhshrink_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::xielu)
    {
        xielu_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::cbrt)
    {
        cube_root_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::exp2)
    {
        exp2_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::expm1)
    {
        expm1_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::rpow)
    {
        sfpu_binary_pow_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::sign)
    {
        sign_init();
    }
    else if constexpr (OPERATION == SfpuType::power)
    {
        sfpu_unary_pow_init();
    }
    else if constexpr (OPERATION == SfpuType::power_iterative)
    {
        // What SFPU_UNARY_INIT(power) expands to in the Compute API's power_iterative_tile_init, so the bare init's dispatch to power_init is what runs.
        ::ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::power>();
    }
    else if constexpr (OPERATION == SfpuType::log || OPERATION == SfpuType::log_with_base || OPERATION == SfpuType::log10)
    {
        // The test's approximation mode selects log's FAST_APPROX path.
        log_init<APPROX, APPROX /* FAST_APPROX */, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::log1p)
    {
        log1p_init<APPROX, false /* FAST_APPROX */, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::quick_gelu)
    {
        quick_gelu_init();
    }
    else if constexpr (OPERATION == SfpuType::gelu_tanh)
    {
        // APPROX selects gelu_tanh_tile's fast template path.
        if constexpr (APPROX)
        {
            gelu_tanh_fast_init();
        }
        else
        {
            gelu_tanh_init<is_fp32_dest_acc_en>();
        }
    }
    else if constexpr (OPERATION == SfpuType::gelu_derivative)
    {
        gelu_derivative_polynomial_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::digamma)
    {
        digamma_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::erf)
    {
        erf_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::erfc)
    {
        erfc_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::erfinv)
    {
        erfinv_init<APPROX, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::i0)
    {
        // The Compute API's i0_tile_init expression, so the bare init's dispatch to i0_init is what runs.
        SFPU_UNARY_INIT(i0);
    }
    else if constexpr (OPERATION == SfpuType::i1)
    {
        i1_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        lgamma_stirling_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::polygamma)
    {
        polygamma_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::logical_not_unary)
    {
        logical_not_unary_init();
    }
    else if constexpr (OPERATION == SfpuType::unary_gt)
    {
        unary_gt_init();
    }
    else if constexpr (OPERATION == SfpuType::unary_lt)
    {
        unary_lt_init();
    }
    else if constexpr (OPERATION == SfpuType::unary_ge)
    {
        unary_ge_init();
    }
    else if constexpr (OPERATION == SfpuType::unary_le)
    {
        unary_le_init();
    }
    else if constexpr (OPERATION == SfpuType::unary_eq)
    {
        unary_eq_init();
    }
    else if constexpr (OPERATION == SfpuType::unary_ne)
    {
        unary_ne_init();
    }
    else if constexpr (OPERATION == SfpuType::bitwise_not)
    {
        bitwise_not_init();
    }
    else if constexpr (OPERATION == SfpuType::left_shift)
    {
        left_shift_init();
    }
    else if constexpr (OPERATION == SfpuType::right_shift)
    {
        right_shift_init();
    }
    else if constexpr (OPERATION == SfpuType::bitwise_and)
    {
        // The Compute API's bitwise_*_tile_init expression, so the bare init's dispatch is what runs.
        SFPU_UNARY_INIT(bitwise_and);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_or)
    {
        SFPU_UNARY_INIT(bitwise_or);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_xor)
    {
        SFPU_UNARY_INIT(bitwise_xor);
    }
    // fmod / remainder read the divisor and its reciprocal from the programmable constants, set
    // here to 2.0 / 0.5 as in the Blackhole harness.
    else if constexpr (OPERATION == SfpuType::fmod)
    {
        init_fmod<APPROX>(0x40000000u /* 2.0f */, 0x3f000000u /* 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::remainder)
    {
        init_remainder<APPROX>(0x40000000u /* 2.0f */, 0x3f000000u /* 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::remainder_uint32)
    {
        remainder_uint32_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::rdiv)
    {
        rdiv_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::sum_int_col || OPERATION == SfpuType::sum_int_row)
    {
        sum_int_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::tiled_prod)
    {
        // The Compute API's tiled_prod_tile_init expression, so the bare init's dispatch to tiled_prod_init is what runs.
        SFPU_UNARY_INIT(tiled_prod);
    }
    else if constexpr (OPERATION == SfpuType::alt_complex_rotate90)
    {
        alt_complex_rotate90_init();
    }
    else if constexpr (OPERATION == SfpuType::softcap)
    {
        softcap_init();
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative)
    {
        // tanh_derivative_tile's kernel: the accurate sech^2 form, whatever fast_and_approx says.
        tanh_derivative_sech2_init<APPROX>();
    }
    else if constexpr (OPERATION == SfpuType::rand)
    {
#ifndef RAND_NO_INIT
        init_rand<APPROX>(static_cast<std::uint32_t>(RAND_SEED));
#endif
    }
    else if constexpr (OPERATION == SfpuType::ema)
    {
        // ema_init's callback; the caller has already run _llk_math_eltwise_sfpu_init_, the rest of ema_init.
        init_ema<EMA_OUT_TILE_DELTA>();
        ema_load_alpha_beta(kEmaAlphaBits, kEmaBetaBits);
    }
    else if constexpr (OPERATION == SfpuType::dropout)
    {
        init_dropout_quasar<APPROX>(kDropoutSeed);
    }
    // rsub_scalar_int32 is stateless: its compute API init is SFPU_UNARY_INIT(unused).
}

/**
 * @brief Apply a comparison-to-zero SFPU op in-place on one Dest tile.
 *
 * Unlike the float-only unary ops, comp needs the SFPU math format at runtime to
 * pick the integer load/store width and the integer-vs-float compare path (see
 * `ckernel_sfpu_comp.h`). Int32/Int16/Int8/UInt16/UInt8 select their explicit
 * sfpmem width; all float widths share the width-agnostic `Float32` instantiation,
 * whose sfpi compare path resolves the actual width from the HW format config.
 *
 * @tparam OPERATION The comparison-to-zero `SfpuType` (compile-time constant).
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam TILE_SHAPE Dest footprint used to locate the tile.
 * @param dst_index Destination tile index operated on (already offset by DST_INDEX).
 * @param sfpu_format SFPU math format selecting the sfpmem mode / result encoding.
 * @tparam vector_mode Faces to process.
 * @note Must be preceded by @ref init_unary_sfpu_operation_quasar for the same op.
 */
template <
    SfpuType OPERATION,
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    int ITERATIONS                          = SFPU_ITERATIONS,
    ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x32,
    VectorMode vector_mode                  = VectorMode::RC>
void call_zero_comp_operation_quasar(std::uint32_t dst_index, DataFormat sfpu_format)
{
    static_assert(is_zero_comp_op(OPERATION), "call_zero_comp_operation_quasar: OPERATION must be a comparison-to-zero SfpuType");

    switch (sfpu_format)
    {
        case DataFormat::Int32:
            // Two's complement, as the *_tile_int32 compute API calls.
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_comp_int, (false, OPERATION, ITERATIONS), dst_index, vector_mode);
            break;
        case DataFormat::Int16:
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_zero_comp, (false, DataFormat::Int16, OPERATION, ITERATIONS), dst_index, vector_mode);
            break;
        case DataFormat::Int8:
        {
            constexpr DataFormat sfpu_fmt = is_fp32_dest_acc_en ? DataFormat::Int32 : DataFormat::Int8;
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_zero_comp, (false, sfpu_fmt, OPERATION, ITERATIONS), dst_index, vector_mode);
            break;
        }
        case DataFormat::UInt16:
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_zero_comp, (false, DataFormat::UInt16, OPERATION, ITERATIONS), dst_index, vector_mode);
            break;
        case DataFormat::UInt8:
        {
            constexpr DataFormat sfpu_fmt = is_fp32_dest_acc_en ? DataFormat::Int32 : DataFormat::UInt8;
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_zero_comp, (false, sfpu_fmt, OPERATION, ITERATIONS), dst_index, vector_mode);
            break;
        }
        case DataFormat::Float16:
        case DataFormat::Float16_b:
        case DataFormat::Float32:
            // Float widths share the width-agnostic Float32 path: its sfpmem::DEFAULT access mode
            // resolves the actual width from ALU_FORMAT_SPEC_REG / ACC_CTRL.
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_zero_comp, (false, DataFormat::Float32, OPERATION, ITERATIONS), dst_index, vector_mode);
            break;
        default:
            LLK_ASSERT(false, "Unsupported Quasar comp-to-zero SFPU format");
            break;
    }
}

/**
 * @brief Apply signbit in-place on one Dest tile.
 *
 * Signbit needs the SFPU math format at runtime to pick the load/store width and the
 * integer-vs-float result encoding (see `ckernel_sfpu_signbit.h`); the format mapping
 * matches @ref call_zero_comp_operation_quasar.
 *
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam TILE_SHAPE Dest footprint used to locate the tile.
 * @param dst_index Destination tile index operated on (already offset by DST_INDEX).
 * @param sfpu_format SFPU math format selecting the sfpmem mode / result encoding.
 * @tparam vector_mode Faces to process.
 * @note Must be preceded by @ref init_unary_sfpu_operation_quasar for signbit.
 */
template <
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    int ITERATIONS                          = SFPU_ITERATIONS,
    ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x32,
    VectorMode vector_mode                  = VectorMode::RC>
void call_signbit_operation_quasar(std::uint32_t dst_index, DataFormat sfpu_format)
{
    // A sign-bit test is exact, so signbit has no approximate path.
    constexpr bool approx_mode = false;

    switch (sfpu_format)
    {
        case DataFormat::Int32:
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_signbit, (approx_mode, DataFormat::Int32, ITERATIONS), dst_index, vector_mode);
            break;
        case DataFormat::Int16:
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_signbit, (approx_mode, DataFormat::Int16, ITERATIONS), dst_index, vector_mode);
            break;
        case DataFormat::Int8:
        {
            constexpr DataFormat sfpu_fmt = is_fp32_dest_acc_en ? DataFormat::Int32 : DataFormat::Int8;
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_signbit, (approx_mode, sfpu_fmt, ITERATIONS), dst_index, vector_mode);
            break;
        }
        case DataFormat::UInt16:
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_signbit, (approx_mode, DataFormat::UInt16, ITERATIONS), dst_index, vector_mode);
            break;
        case DataFormat::UInt8:
        {
            constexpr DataFormat sfpu_fmt = is_fp32_dest_acc_en ? DataFormat::Int32 : DataFormat::UInt8;
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_signbit, (approx_mode, sfpu_fmt, ITERATIONS), dst_index, vector_mode);
            break;
        }
        case DataFormat::Float16:
        case DataFormat::Float16_b:
        case DataFormat::Float32:
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_signbit, (approx_mode, DataFormat::Float32, ITERATIONS), dst_index, vector_mode);
            break;
        default:
            LLK_ASSERT(false, "Unsupported Quasar signbit SFPU format");
            break;
    }
}

// Fixed row ranges for fill_rows / fill_rows_ct, since the fuser cannot pass them. Between them they cut a band at
// each of its first and last rows (lo = 3 and 1, hi = 1 and 3), fill whole bands and cross the face-pair boundary.
// Keep in sync with FILL_ROWS_FUSER_RANGE / FILL_ROWS_CT_FUSER_RANGE in helpers/golden_generators.py.
inline constexpr std::uint32_t FILL_ROWS_FUSER_BEGIN    = 3;
inline constexpr std::uint32_t FILL_ROWS_FUSER_END      = 21;
inline constexpr std::uint32_t FILL_ROWS_CT_FUSER_BEGIN = 9;
inline constexpr std::uint32_t FILL_ROWS_CT_FUSER_END   = 31;

// add_rsqrt_scaled's INPUT_SCALE (about 1/3) and csa_index_remap_offset's ROW_OFFSET, since the fuser cannot
// pass template arguments. Keep in sync with ADD_RSQRT_INPUT_SCALE_BITS / CSA_INDEX_REMAP_ROW_OFFSET in
// helpers/sfpu_dispatch_constants.py.
inline constexpr std::uint32_t ADD_RSQRT_FUSER_INPUT_SCALE      = 0x3EAAAAABu;
inline constexpr std::uint32_t CSA_INDEX_REMAP_FUSER_ROW_OFFSET = 32773;

/**
 * @brief Apply a Quasar unary SFPU op in-place on one Dest tile.
 *
 * @tparam OPERATION The SFPU operation type (compile-time `SfpuType` constant).
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam APPROX Whether operations with approximate and accurate paths use the approximate path.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam TYPECAST_IN_FORMAT Source format for the typecast op (default Float32).
 * @tparam TYPECAST_OUT_FORMAT Destination format for the typecast op (default Float16_b).
 * @tparam TILE_SHAPE Dest footprint used to locate the tile.
 * @param dst_index Destination tile index operated on (already offset by DST_INDEX).
 * @param sfpu_format SFPU math format used by format-dependent ops such as comp, signbit and fill.
 * @param first Whether this tile starts a fresh top-to-bottom accumulation chain; only cumsum,
 *        cumprod and ema read it. Defaults to true so each tile is independent.
 * @param fill_const_value Constant written by fill, fill_rows and fill_rows_ct, and the addend of add_rsqrt and
 *        add_rsqrt_scaled; other operations ignore it.
 * @param idx_addr reshuffle_rows only: L1 address of the row mask minus its 16-byte header.
 * @tparam vector_mode Which faces of the tile to process. Reductions over the whole tile walk it their own way.
 * @note Must be preceded by @ref init_unary_sfpu_operation_quasar for the same op.
 */
template <
    SfpuType OPERATION,
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    bool APPROX                             = false,
    int ITERATIONS                          = SFPU_ITERATIONS,
    DataFormat TYPECAST_IN_FORMAT           = DataFormat::Float32,
    DataFormat TYPECAST_OUT_FORMAT          = DataFormat::Float16_b,
    ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x32,
    VectorMode vector_mode                  = VectorMode::RC>
void call_unary_sfpu_operation_quasar(
    std::uint32_t dst_index,
    DataFormat sfpu_format                        = DataFormat::Float32,
    [[maybe_unused]] const bool first             = true,
    [[maybe_unused]] const float fill_const_value = 5.0f,
    [[maybe_unused]] const std::uint32_t idx_addr = 0)
{
    static_assert(
        TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32 ||
            (OPERATION != SfpuType::cumsum && OPERATION != SfpuType::cumprod && OPERATION != SfpuType::fill_rows && OPERATION != SfpuType::fill_rows_ct &&
             OPERATION != SfpuType::ema && OPERATION != SfpuType::reshuffle_rows && OPERATION != SfpuType::sum_int_col && OPERATION != SfpuType::sum_int_row &&
             OPERATION != SfpuType::tiled_prod && OPERATION != SfpuType::csa_index_remap && OPERATION != SfpuType::csa_index_remap_offset),
        "This Quasar unary SFPU operation requires 32x32 tiles");
    if constexpr (kOpTypes)
    {
        if (run_unary_dest_op_type<
                OPERATION,
                DST_SYNC,
                is_fp32_dest_acc_en,
                APPROX,
                ITERATIONS,
                TILE_SHAPE,
                vector_mode,
                TYPECAST_IN_FORMAT,
                TYPECAST_OUT_FORMAT>(dst_index, sfpu_format, fill_const_value))
        {
            return;
        }
        if constexpr (!unary_call_names_op_type(OPERATION))
        {
            static_assert(
                is_op_tag<decltype(unary_float_op_tag<OPERATION, APPROX>())> || is_op_tag<decltype(unary_i32_op_tag<OPERATION>())> ||
                    unary_run_names_op_type<OPERATION, TYPECAST_IN_FORMAT, TYPECAST_OUT_FORMAT, is_fp32_dest_acc_en>(),
                "SFPU_OP_TYPES: this op has no op type, the build would run its named kernel");
            LLK_ASSERT(false, "SFPU_OP_TYPES: the op has no op type on this Dest family");
            return;
        }
    }
    constexpr std::uint32_t kReluThresholdBits = 0x40A00000u; // 5.0f
    if constexpr (OPERATION == SfpuType::abs)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_abs, (APPROX, ITERATIONS, is_fp32_dest_acc_en), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::abs_int32)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_abs_int32, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::fill)
    {
        if (sfpu_format == DataFormat::Int32)
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                _calculate_fill_int_,
                (APPROX, ckernel::InstrModLoadStore::INT32, ITERATIONS),
                dst_index,
                vector_mode,
                static_cast<std::uint32_t>(fill_const_value));
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_fill_, (APPROX, ITERATIONS), dst_index, vector_mode, fill_const_value);
        }
    }
    else if constexpr (OPERATION == SfpuType::exponential)
    {
        if constexpr (kComputeApiKernels)
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_exponential,
                (APPROX, is_fp32_dest_acc_en, false /*SCALE_EN*/, ITERATIONS, true /* CLAMP_NEGATIVE */),
                dst_index,
                vector_mode,
                p_sfpu::kCONST_1_FP16B);
        }
        else
        {
            // sfpu_format is the Dest family; pick the explicit SFPLOAD/SFPSTORE layout for it.
            dispatch_dest_float_layout<is_fp32_dest_acc_en>(
                sfpu_format,
                [&](auto l)
                {
                    ckernel::sfpu::dest_op_t<ckernel::op::Exp<APPROX>, decltype(l)::value, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                        dst_index, vector_mode);
                });
        }
    }
    else if constexpr (OPERATION == SfpuType::gelu)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_gelu, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::relu)
    {
        if (sfpu_format == DataFormat::Int32)
        {
            // relu_tile_int32's expression: the vInt branch of _relu_min_ against 0.
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                _relu_min_,
                (sfpi::vInt, APPROX, ITERATIONS, std::uint32_t),
                dst_index,
                vector_mode,
                0u /* threshold */);
        }
        else
        {
            // relu_tile runs relu_min with a zero threshold.
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                _relu_min_,
                (sfpi::vFloat, APPROX, ITERATIONS, std::uint32_t),
                dst_index,
                vector_mode,
                0 /* threshold */);
        }
    }
    else if constexpr (OPERATION == SfpuType::lrelu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_lrelu_, (ITERATIONS), dst_index, vector_mode, 0x3dcccccdu /* slope: 0.1f */);
    }
    else if constexpr (OPERATION == SfpuType::relu_min)
    {
        if (sfpu_format == DataFormat::Int32)
        {
            // relu_min_tile_int32: the threshold comes from SFPU_RELU_MIN_INT_THRESHOLD (two's complement).
#ifdef SFPU_RELU_MIN_INT_THRESHOLD
            constexpr std::uint32_t RELU_MIN_INT_THRESHOLD = SFPU_RELU_MIN_INT_THRESHOLD;
#else
            constexpr std::uint32_t RELU_MIN_INT_THRESHOLD = 5u;
#endif
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                relu_clamp_int,
                (APPROX, true /* IS_LOWER_BOUND */, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MIN_INT_THRESHOLD);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                _relu_min_,
                (sfpi::vFloat, APPROX, ITERATIONS, std::uint32_t),
                dst_index,
                vector_mode,
                kReluThresholdBits /* threshold: 5.0f */);
        }
    }
    else if constexpr (OPERATION == SfpuType::relu_max)
    {
        if (sfpu_format == DataFormat::Int32)
        {
            // relu_max_tile_int32: the threshold comes from SFPU_RELU_MAX_INT_THRESHOLD (two's complement).
#ifdef SFPU_RELU_MAX_INT_THRESHOLD
            constexpr std::uint32_t RELU_MAX_INT_THRESHOLD = SFPU_RELU_MAX_INT_THRESHOLD;
#else
            constexpr std::uint32_t RELU_MAX_INT_THRESHOLD = 5u;
#endif
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                relu_clamp_int,
                (APPROX, false /* IS_LOWER_BOUND */, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MAX_INT_THRESHOLD);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                _relu_max_,
                (sfpi::vFloat, APPROX, ITERATIONS, std::uint32_t),
                dst_index,
                vector_mode,
                kReluThresholdBits /* threshold: 5.0f */);
        }
    }
    else if constexpr (OPERATION == SfpuType::reciprocal)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_reciprocal, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sqrt)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_sqrt,
            (APPROX, ITERATIONS, is_fp32_dest_acc_en, false /* FAST_APPROX */),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::tanh)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_tanh, (ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sigmoid)
    {
        if constexpr (kComputeApiKernels)
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_sigmoid, (ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_sigmoid_, (ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::silu)
    {
        if constexpr (kComputeApiKernels)
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_silu, (ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_silu_, (ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::rsqrt)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_rsqrt,
            (APPROX, ITERATIONS, is_fp32_dest_acc_en, false /* FAST_APPROX */),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::add_rsqrt)
    {
        // rsqrt(x + addend), the Compute API defaults (no input scale, no fast mode, the default store).
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_add_rsqrt,
            (APPROX, ITERATIONS, is_fp32_dest_acc_en, false /*FAST_APPROX*/),
            dst_index,
            vector_mode,
            __builtin_bit_cast(std::uint32_t, fill_const_value));
    }
    else if constexpr (OPERATION == SfpuType::add_rsqrt_scaled)
    {
        // rsqrt(x * ADD_RSQRT_FUSER_INPUT_SCALE + addend) with every other knob non-default too.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_add_rsqrt,
            (APPROX, ITERATIONS, is_fp32_dest_acc_en, true /*FAST_APPROX*/, true /*typed_bf16_store*/, ADD_RSQRT_FUSER_INPUT_SCALE),
            dst_index,
            vector_mode,
            __builtin_bit_cast(std::uint32_t, fill_const_value));
    }
    else if constexpr (OPERATION == SfpuType::csa_index_remap || OPERATION == SfpuType::csa_index_remap_offset)
    {
        // As csa_index_remap<ROW_OFFSET> calls it: one RC_custom pass of 32 iterations over the whole tile.
        constexpr std::uint32_t row_offset = OPERATION == SfpuType::csa_index_remap ? 0 : CSA_INDEX_REMAP_FUSER_ROW_OFFSET;
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, _csa_index_remap_, (32 /*ITERATIONS*/, row_offset), dst_index, VectorMode::RC_custom);
    }
    else if constexpr (OPERATION == SfpuType::square)
    {
        if constexpr (kComputeApiKernels)
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_square, (ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            dispatch_dest_float_layout<is_fp32_dest_acc_en>(
                sfpu_format,
                [&](auto l)
                {
                    ckernel::sfpu::dest_op_t<ckernel::op::Square, decltype(l)::value, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                        dst_index, vector_mode);
                });
        }
    }
    else if constexpr (is_trig_op(OPERATION))
    {
        // One op-templated kernel serves sine/cosine/acosh/asinh/atanh; OPERATION picks the branch
        // at compile time. APPROXIMATION_MODE=false selects the full-polynomial (accurate) path.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_trigonometry,
            (OPERATION, false /* APPROX */, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::tan)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_tangent, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::atan)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_atan, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sinh)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_sinh, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::cosh)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_cosh, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::asin)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_asin, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::acos)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_acos, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::negative)
    {
        if (sfpu_format == DataFormat::Int32)
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_negative_int_, (false, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_negative_, (false, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::log1p)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_log1p,
            (APPROX, false /* FAST_APPROX */, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::quick_gelu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_quick_gelu, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::gelu_tanh)
    {
        // APPROX selects gelu_tanh_tile's fast template path.
        if constexpr (APPROX)
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_gelu_tanh_fast, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_gelu_tanh, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::gelu_derivative)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_gelu_derivative_polynomial, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::softplus)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_softplus,
            (false, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            kSoftplusBetaBits,
            kSoftplusBetaReciprocalBits,
            kSoftplusThresholdBits);
    }
    else if constexpr (OPERATION == SfpuType::clamp)
    {
        if (sfpu_format == DataFormat::Int32)
        {
            // clamp_tile_int32: bounds from SFPU_CLAMP_INT32_MIN / _MAX (two's complement).
#ifdef SFPU_CLAMP_INT32_MIN
            constexpr std::uint32_t CLAMP_INT32_MIN = SFPU_CLAMP_INT32_MIN;
            constexpr std::uint32_t CLAMP_INT32_MAX = SFPU_CLAMP_INT32_MAX;
#else
            constexpr std::uint32_t CLAMP_INT32_MIN = static_cast<std::uint32_t>(-1000);
            constexpr std::uint32_t CLAMP_INT32_MAX = 1000u;
#endif
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_clamp_int32,
                (false, ITERATIONS),
                dst_index,
                vector_mode,
                CLAMP_INT32_MIN,
                CLAMP_INT32_MAX);
        }
        else
        {
            // Clamp bounds fixed to [-1.0, +1.0] as fp32 bit patterns (matching the UnarySFPUGolden._clamp
            // reference). Extra args are forwarded to the per-face functor call.
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_clamp,
                (false, ITERATIONS),
                dst_index,
                vector_mode,
                static_cast<std::uint32_t>(0xBF800000),  // min = -1.0 (fp32)
                static_cast<std::uint32_t>(0x3F800000)); // max = +1.0 (fp32)
        }
    }
    else if constexpr (OPERATION == SfpuType::unary_max || OPERATION == SfpuType::unary_min)
    {
        // Defaults match UnarySFPUGolden UNARY_MAX_MIN_VALUE; Float32 serves every float Dest width.
#ifdef SFPU_UNARY_MAX_MIN_SCALAR
        constexpr std::uint32_t UNARY_MAX_MIN_FLOAT_SCALAR = SFPU_UNARY_MAX_MIN_SCALAR;
#else
        constexpr std::uint32_t UNARY_MAX_MIN_FLOAT_SCALAR = 0x00000000; // 0.0 (fp32)
#endif
        static_assert(ITERATIONS == 8, "unary_max_tile / unary_min_tile run the kernel with its default ITERATIONS");
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_unary_max_min,
            (OPERATION == SfpuType::unary_max /* IS_MAX_OP */, APPROX),
            dst_index,
            vector_mode,
            UNARY_MAX_MIN_FLOAT_SCALAR);
    }
    else if constexpr (OPERATION == SfpuType::unary_max_int32 || OPERATION == SfpuType::unary_min_int32)
    {
        // Defaults match UnarySFPUGolden INT_MAXMIN_SCALAR and a two's-complement Dest.
#ifdef SFPU_UNARY_MAX_MIN_SCALAR
        constexpr std::uint32_t UNARY_MAX_MIN_INT32_SCALAR = SFPU_UNARY_MAX_MIN_SCALAR;
#else
        constexpr std::uint32_t UNARY_MAX_MIN_INT32_SCALAR = 1000;
#endif
#ifdef SFPU_UNARY_MAX_MIN_SIGN_MAGNITUDE
        // A sign-magnitude Int32 Dest has no compute API route.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_unary_max_min,
            (OPERATION == SfpuType::unary_max_int32 /* IS_MAX_OP */, DataFormat::Int32, APPROX, ITERATIONS, true /* SIGN_MAGNITUDE_FORMAT */),
            dst_index,
            vector_mode,
            UNARY_MAX_MIN_INT32_SCALAR);
#else
        static_assert(ITERATIONS == 8, "unary_max_int32_tile / unary_min_int32_tile run the kernel with its default ITERATIONS");
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_unary_max_min_int32,
            (OPERATION == SfpuType::unary_max_int32 /* IS_MAX_OP */, false /* IS_UINT */, APPROX),
            dst_index,
            vector_mode,
            UNARY_MAX_MIN_INT32_SCALAR);
#endif
    }
    else if constexpr (is_zero_comp_op(OPERATION))
    {
        call_zero_comp_operation_quasar<OPERATION, DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE, vector_mode>(dst_index, sfpu_format);
    }
    else if constexpr (OPERATION == SfpuType::signbit)
    {
        call_signbit_operation_quasar<DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE, vector_mode>(dst_index, sfpu_format);
    }
    else if constexpr (OPERATION == SfpuType::typecast)
    {
        // typecast_tile's functor for every pair; it dispatches UInt16 -> Float32 inside calculate_typecast.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_typecast,
            (TYPECAST_IN_FORMAT, TYPECAST_OUT_FORMAT, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::cumsum)
    {
        // Whole-tile op: the accumulation chain spans all 32 tile rows and crosses the face-pair
        // boundary, so it runs once per tile (RC_custom), not once per face.
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_cumsum, (APPROX, ITERATIONS), dst_index, VectorMode::RC_custom, first);
    }
    else if constexpr (OPERATION == SfpuType::cumprod)
    {
        // The cumsum walk with a product step: once per tile (RC_custom), carry seeded 1.0 when first.
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_cumprod, (APPROX), dst_index, VectorMode::RC_custom, first);
    }
    else if constexpr (OPERATION == SfpuType::fill_rows)
    {
        // Once per tile (VectorMode::None), rows FILL_ROWS_FUSER_BEGIN .. FILL_ROWS_FUSER_END - 1.
        SFPU_UNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            _calculate_fill_rows_,
            (APPROX),
            dst_index,
            VectorMode::None,
            FILL_ROWS_FUSER_BEGIN,
            FILL_ROWS_FUSER_END,
            fill_const_value);
    }
    else if constexpr (OPERATION == SfpuType::fill_rows_ct)
    {
        SFPU_UNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            _calculate_fill_rows_ct_,
            (APPROX, FILL_ROWS_CT_FUSER_BEGIN, FILL_ROWS_CT_FUSER_END),
            dst_index,
            VectorMode::None,
            fill_const_value);
    }
    else if constexpr (OPERATION == SfpuType::ema)
    {
        // Once per tile (RC_custom); first = true (the default) starts a new chain every tile.
        if (first)
        {
            ema_clear_previous_output();
        }
        SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC, is_fp32_dest_acc_en, calculate_ema, dst_index, VectorMode::RC_custom);
    }
    else if constexpr (OPERATION == SfpuType::dropout)
    {
        call_dropout_quasar<DST_SYNC, is_fp32_dest_acc_en, APPROX, ITERATIONS, TILE_SHAPE, vector_mode>(dst_index, kDropoutProbability, kDropoutScaleBits);
    }
    else if constexpr (OPERATION == SfpuType::reshuffle_rows)
    {
        // _sfpu_check_ only validates dst_index; the accumulator is dst_index + 1.
        LLK_ASSERT(
            (dst_index + 1 < trisc::get_dest_max_tiles<DST_SYNC, is_fp32_dest_acc_en, trisc::DstTileShape::Tile32x32>()),
            "reshuffle_rows accumulator tile dst_index + 1 exceeds max dest tiles");
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_reshuffle_rows, (APPROX), dst_index, VectorMode::RC_custom, idx_addr);
    }
    else if constexpr (OPERATION == SfpuType::floor)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_floor_, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::ceil)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_ceil_, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::trunc)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_trunc_, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::frac)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_frac_, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::round)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_round_, (APPROX, ITERATIONS), dst_index, vector_mode, 0 /* decimals */);
    }
    else if constexpr (OPERATION == SfpuType::add1)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_add1, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    // Activation family. The fixed parameters match the Blackhole harness (sfpu_operations.h) and
    // helpers/sfpu_dispatch_constants.py, which the goldens read.
    else if constexpr (OPERATION == SfpuType::hardsigmoid)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_activation,
            (APPROX, ckernel::ActivationType::Hardsigmoid, ITERATIONS),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::celu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_celu,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* alpha = 1.0f */,
            0x3f800000u /* 1/alpha = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::elu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_elu,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* alpha = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::hardmish)
    {
        if (sfpu_format == DataFormat::Float16)
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, hardmish, (APPROX, is_fp32_dest_acc_en, DataFormat::Float16, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, hardmish, (APPROX, is_fp32_dest_acc_en, DataFormat::Float16_b, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::mish)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_mish, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::hardshrink)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_hardshrink,
            (APPROX, ITERATIONS, is_fp32_dest_acc_en),
            dst_index,
            vector_mode,
            0x3f000000u /* lambda = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::hardtanh)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_hardtanh,
            (APPROX, ITERATIONS),
            dst_index,
            vector_mode,
            0xBF800000u /* min = -1.0f */,
            0x3F800000u /* max = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::heaviside)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_heaviside, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::prelu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_prelu, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3e800000u /* slope = 0.25f */);
    }
    else if constexpr (OPERATION == SfpuType::selu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_selu,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f867d5fu /* scale ~= 1.0507 */,
            0x3fd62d7du /* alpha ~= 1.6733 */);
    }
    else if constexpr (OPERATION == SfpuType::softshrink)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_softshrink, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* lambda = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::softsign)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_softsign, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sigmoid_appx)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_sigmoid_appx, (ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::tanhshrink)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_tanhshrink, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::xielu)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_xielu,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* alpha_p = 1.0f */,
            0x3f800000u /* alpha_n = 1.0f */);
    }
    // Elementary-math family.
    else if constexpr (OPERATION == SfpuType::cbrt)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_cube_root, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::exp2)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_exp2, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::expm1)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_expm1, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::rpow)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_rpow,
            (APPROX, ITERATIONS, is_fp32_dest_acc_en),
            dst_index,
            vector_mode,
            0x40000000u /* base = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::sign)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_sign, (APPROX, ITERATIONS), dst_index, vector_mode, 0u /* exponent_size_8 */);
    }
    else if constexpr (OPERATION == SfpuType::power)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_unary_power,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x40000000u /* exponent = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::power_iterative)
    {
#ifdef SFPU_POWER_ITERATIVE_EXPONENT
        constexpr std::uint32_t POWER_ITERATIVE_EXPONENT = SFPU_POWER_ITERATIVE_EXPONENT;
#else
        constexpr std::uint32_t POWER_ITERATIVE_EXPONENT = 3u;
#endif
#ifdef SFPU_POWER_ITERATIVE_RUNTIME_EXPONENT
        // Read back through a volatile, so the kernel cannot fold the exponent and takes the path a
        // runtime exponent takes.
        volatile std::uint32_t runtime_exponent = POWER_ITERATIVE_EXPONENT;
        const std::uint32_t exponent            = runtime_exponent;
#else
        constexpr std::uint32_t exponent = POWER_ITERATIVE_EXPONENT;
#endif
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_power_iterative, (APPROX, ITERATIONS), dst_index, vector_mode, exponent);
    }
    else if constexpr (OPERATION == SfpuType::log)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_log,
            (APPROX, APPROX /* FAST_APPROX */, false /* HAS_BASE_SCALING */, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0u /* log_base_scale_factor (unused: HAS_BASE_SCALING = false) */);
    }
    else if constexpr (OPERATION == SfpuType::log_with_base)
    {
        // log2 through the exact base-two path, as ttnn.log2 calls it; the golden is torch.log2.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_log,
            (APPROX, APPROX /* FAST_APPROX */, true /* HAS_BASE_SCALING */, is_fp32_dest_acc_en, ITERATIONS, true /* IS_BASE_TWO */),
            dst_index,
            vector_mode,
            0x3fb8aa3bu /* 1 / ln(2) */);
    }
    else if constexpr (OPERATION == SfpuType::log10)
    {
        // log10 as ttnn.log10 calls it: the generic base-scaling path; the golden is torch.log10.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_log,
            (APPROX, APPROX /* FAST_APPROX */, true /* HAS_BASE_SCALING */, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3ede5bd9u /* 1 / ln(10) */);
    }
    // Special-function family.
    else if constexpr (OPERATION == SfpuType::digamma)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_digamma, (APPROX, ITERATIONS, is_fp32_dest_acc_en), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::erf)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_erf, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::erfc)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_erfc, (ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::erfinv)
    {
        // calculate_erfinv fixes its own per-face ITERATIONS = 8, as on Blackhole.
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_erfinv, (APPROX, is_fp32_dest_acc_en), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::i0)
    {
        static_assert(ITERATIONS == 8, "i0_tile runs calculate_i0 with its default ITERATIONS");
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_i0, (APPROX), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::i1)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_i1, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_lgamma_stirling, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::polygamma)
    {
        // order n = 1 (trigamma); scale = (-1)^(n+1) * n! = 1.0f.
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_polygamma,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* n = 1.0f */,
            0x3f800000u /* scale = 1.0f */);
    }
    // Comparison / logical family.
    else if constexpr (is_isinf_isnan_op(OPERATION))
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, _calculate_sfpu_isinf_isnan_, (OPERATION, APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::logical_not_unary)
    {
        // logical_not(x) = (x == 0) ? 1 : 0; the layout follows the Dest format, as on Blackhole.
        if (sfpu_format == DataFormat::Int32)
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_logical_not,
                (APPROX, ckernel::InstrModLoadStore::INT32, ITERATIONS),
                dst_index,
                vector_mode);
        }
        else if (sfpu_format == DataFormat::UInt16)
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_logical_not,
                (APPROX, ckernel::InstrModLoadStore::UINT16, ITERATIONS),
                dst_index,
                vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_logical_not,
                (APPROX, ckernel::InstrModLoadStore::DEFAULT, ITERATIONS),
                dst_index,
                vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::unary_gt)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_gt, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_lt)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_lt, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_ge)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_ge, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_le)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_le, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_eq)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_eq, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_ne)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_unary_ne, (APPROX, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::threshold)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            _calculate_threshold_,
            (APPROX, ITERATIONS, float),
            dst_index,
            vector_mode,
            5.0f /* threshold */,
            10.0f /* replacement value */);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_not)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_bitwise_not, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    // Integer-only kernels, driven as Int32 like the Blackhole harness: shift by 3 bits, bitwise
    // and/or/xor with 0x70FF00F5 and rsub from INT_MAX (sfpu_dispatch_constants.py holds the golden's
    // copy). Both scalars are non-negative: the harness stores Int32 in L1 as sign-magnitude, so only
    // non-negative results can be compared with these two's-complement kernels.
    else if constexpr (OPERATION == SfpuType::left_shift)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_left_shift, (APPROX, DataFormat::Int32, ITERATIONS), dst_index, vector_mode, 3u /* shift */);
    }
    else if constexpr (OPERATION == SfpuType::right_shift)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_right_shift, (APPROX, DataFormat::Int32, ITERATIONS), dst_index, vector_mode, 3u /* shift */);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_and || OPERATION == SfpuType::bitwise_or || OPERATION == SfpuType::bitwise_xor)
    {
        constexpr UnaryBitwiseOp BW = (OPERATION == SfpuType::bitwise_and)  ? UnaryBitwiseOp::AND
                                      : (OPERATION == SfpuType::bitwise_or) ? UnaryBitwiseOp::OR
                                                                            : UnaryBitwiseOp::XOR;
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_sfpu_unary_bitwise,
            (APPROX, BW, DataFormat::Int32, ITERATIONS),
            dst_index,
            vector_mode,
            0x70FF00F5u /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::rsub_scalar_int32)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_rsub_scalar_int32, (APPROX, ITERATIONS), dst_index, vector_mode, 0x7FFFFFFFu /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::fmod)
    {
        // The divisor comes from init_fmod(), so no runtime argument.
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_fmod, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::remainder)
    {
        // The divisor comes from init_remainder(), so no runtime argument.
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_remainder, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::remainder_uint32)
    {
        // Unsigned x mod 1000 on the 32-bit pattern (Int32 in Dest: Quasar has no UInt32); 1000 takes
        // the general range-reduce branch (sfpu_dispatch_constants.py holds the golden's copy).
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_remainder_uint32_scalar, (APPROX, ITERATIONS), dst_index, vector_mode, 1000u /* divisor */);
    }
    else if constexpr (OPERATION == SfpuType::rdiv)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_rdiv,
            (APPROX, is_fp32_dest_acc_en, ckernel::RoundingMode::None, ITERATIONS),
            dst_index,
            vector_mode,
            0x40000000u /* value = 2.0f */);
    }
    // int_sum's partial reductions read fixed offsets into the faces below / beside, so they run
    // on faces 0, 1 (col, VectorMode::R) and 0, 2 (row, VectorMode::C) only, as the compute API calls them.
    else if constexpr (OPERATION == SfpuType::sum_int_col)
    {
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_sum_int_col, (APPROX), dst_index, VectorMode::R);
    }
    else if constexpr (OPERATION == SfpuType::sum_int_row)
    {
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_sum_int_row, (APPROX), dst_index, VectorMode::C);
    }
    else if constexpr (OPERATION == SfpuType::tiled_prod)
    {
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_tiled_prod, (APPROX, ITERATIONS), dst_index, VectorMode::RC_custom);
    }
    else if constexpr (OPERATION == SfpuType::identity)
    {
        // Integer Dest takes the bit-exact vUInt copy, as the compute API's identity_tile_uint32 does.
        if (sfpu_format == DataFormat::Int32)
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_identity_uint, (APPROX, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_identity, (APPROX, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::cast_fp32_to_fp16a)
    {
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, cast_fp32_to_fp16a, (APPROX, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::alt_complex_rotate90)
    {
        // Each iteration covers both column halves of a 4-row group (dst_reg += 2), so a face takes
        // the kernel's default 4 iterations, as in the compute API; ITERATIONS would run past the face.
        SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_alt_complex_rotate90, (APPROX), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::softcap)
    {
        // beta = 5 and its reciprocal, as fp32 bits (sfpu_dispatch_constants.py holds the golden's copy).
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_softcap,
            (APPROX, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x40A00000u /* beta = 5.0f */,
            0x3E4CCCCDu /* 1 / beta = 0.2f */);
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_tanh_derivative_sech2, (APPROX, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::rand)
    {
        SFPU_UNARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_rand,
            (APPROX, ITERATIONS),
            dst_index,
            vector_mode,
            static_cast<std::uint32_t>(RAND_FROM_BITS),
            static_cast<std::uint32_t>(RAND_SCALE_BITS));
    }
    else
    {
        static_assert(unhandled_op<OPERATION>, "call_unary_sfpu_operation_quasar: unhandled Quasar unary SFPU operation");
    }
}

// Fixed mask for BinaryOp::RESHUFFLE_ROWS, since the fuser cannot pass an L1 buffer.
// Keep in sync with RESHUFFLE_ROWS_FUSER_MASK in helpers/golden_generators.py.
alignas(4) inline constexpr std::uint8_t RESHUFFLE_ROWS_FUSER_MASK[ckernel::sfpu::RESHUFFLE_MASK_HEADER_BYTES + TILE_R_DIM] = {
    0,  0,  0,  0,  0,   0,  0, 0,  0,  0,   0,  0,  0,  0,   0,  0, // header, skipped by the kernel
    31, 30, 16, 15, 255, 32, 0, 0,  0,  47,  5,  5,  48, 254, 17, 3, //
    1,  2,  31, 31, 100, 8,  9, 15, 16, 255, 20, 21, 22, 64,  7,  0,
};

// Fixed band / row pairs for BinaryOp::COPY_DEST_ROWS / COPY_DEST_ROW, since the fuser cannot pass them.
// COPY_DEST_ROWS copies band 1 to band 6 (across the face-pair boundary). COPY_DEST_ROW makes the copies below in
// order: every from_row % 4 and to_row % 4 arm of the SFPTRANSP path, and the same-lane-group path for each of the
// four groups; no pair overwrites a later pair's source.
// Keep in sync with COPY_DEST_ROWS_FUSER_BANDS / COPY_DEST_ROW_FUSER_ROWS in helpers/golden_generators.py.
inline constexpr std::uint32_t COPY_DEST_ROWS_FUSER_IN_BAND  = 1;
inline constexpr std::uint32_t COPY_DEST_ROWS_FUSER_OUT_BAND = 6;
inline constexpr std::uint32_t COPY_DEST_ROW_FUSER_ROWS[][2] = {
    {5, 18},
    {9, 1},
    {0, 15},
    {3, 20},
    {14, 29},
    {28, 6},
    {4, 24},
    {10, 30},
    {7, 27},
};

constexpr bool quasar_binary_op_is_max_min(ckernel::BinaryOp op)
{
    return op == ckernel::BinaryOp::MAX || op == ckernel::BinaryOp::MIN;
}

constexpr bool quasar_binary_op_is_bw_bf16(ckernel::BinaryOp op)
{
#define SFPU_BW_BF16_MATCH(ENUM, NAME) op == ckernel::BinaryOp::ENUM ||
    return SFPU_BW_BF16_OPS(SFPU_BW_BF16_MATCH) false;
#undef SFPU_BW_BF16_MATCH
}

constexpr bool quasar_binary_op_is_quant(ckernel::BinaryOp op)
{
    return op == ckernel::BinaryOp::QUANT || op == ckernel::BinaryOp::REQUANT || op == ckernel::BinaryOp::DEQUANT;
}

/**
 * @brief Op tag of a quant-family op. Quant states the encoding of its Int32 result; Requant and Dequant take it
 *        from the layout of their Int32 operand (@ref quant_op_layout).
 */
template <ckernel::BinaryOp OP, bool SIGN_MAGNITUDE_FORMAT>
constexpr auto quant_op_tag()
{
    namespace op = ckernel::op;
    if constexpr (OP == ckernel::BinaryOp::QUANT)
    {
        return op::Quant<SIGN_MAGNITUDE_FORMAT ? sfpi::DataLayout::SM32 : sfpi::DataLayout::I32> {};
    }
    else if constexpr (OP == ckernel::BinaryOp::REQUANT)
    {
        return op::Requant {};
    }
    else if constexpr (OP == ckernel::BinaryOp::DEQUANT)
    {
        return op::Dequant {};
    }
    else
    {
        static_assert(unhandled_op<OP>, "quant_op_tag: unhandled quant BinaryOp");
    }
}

/** @brief Layout of operand A of a quant-family op type: F32 for Quant, Int32 (I32 or SM32) for Requant and Dequant. */
template <ckernel::BinaryOp OP, bool SIGN_MAGNITUDE_FORMAT>
inline constexpr sfpi::DataLayout quant_op_layout =
    OP == ckernel::BinaryOp::QUANT ? sfpi::DataLayout::F32 : (SIGN_MAGNITUDE_FORMAT ? sfpi::DataLayout::SM32 : sfpi::DataLayout::I32);

/**
 * @brief Op tag (`ckernel::op::<Name>`, ckernel_sfpu_ops.h) of a binary op on a float Dest; no_op_tag when it has none.
 *
 * ADD is not here: call_binary_sfpu_operation_quasar names its op type itself. SUB and RSUB round to bf16 in
 * software only through calculate_sfpu_binary, so they have an op type for Default rounding only.
 *
 * @tparam OP The binary op.
 * @tparam APPROXIMATION_MODE Whether to use the operation's approximate path.
 * @tparam dst_rounding_mode bf16 narrowing.
 */
template <ckernel::BinaryOp OP, bool APPROXIMATION_MODE, ckernel::DstRoundingMode dst_rounding_mode>
constexpr auto binary_float_op_tag()
{
    namespace op = ckernel::op;
    if constexpr (OP == BinaryOp::SUB && dst_rounding_mode == ckernel::DstRoundingMode::Default)
    {
        return op::Sub {};
    }
    else if constexpr (OP == BinaryOp::RSUB && dst_rounding_mode == ckernel::DstRoundingMode::Default)
    {
        return op::Rsub {};
    }
    else if constexpr (OP == BinaryOp::MUL)
    {
        return op::Mul {};
    }
    else if constexpr (OP == BinaryOp::DIV)
    {
        return op::Div {};
    }
    else if constexpr (OP == BinaryOp::ATAN2)
    {
        return op::Atan2<APPROXIMATION_MODE> {};
    }
    else if constexpr (OP == BinaryOp::FMOD)
    {
        return op::BinaryFmod {};
    }
    else if constexpr (OP == BinaryOp::REMAINDER)
    {
        return op::BinaryRemainder {};
    }
    else if constexpr (OP == BinaryOp::POW)
    {
        return op::BinaryPow {};
    }
    else if constexpr (OP == BinaryOp::LGAMMA_STIRLING_FP32)
    {
        return op::LgammaStirlingFp32 {};
    }
    else if constexpr (OP == BinaryOp::CLAMPED_SILU_GLU)
    {
        return op::ClampedSiluGlu<> {};
    }
    else if constexpr (OP == BinaryOp::SITU_GLU)
    {
        return op::SituGlu<> {};
    }
    else if constexpr (OP == BinaryOp::LOGADDEXP)
    {
        return op::Logaddexp {};
    }
    else if constexpr (OP == BinaryOp::LOGADDEXP2)
    {
        return op::Logaddexp2 {};
    }
    else if constexpr (OP == BinaryOp::ISCLOSE)
    {
        return op::Isclose<false /*EQUAL_NAN*/> {};
    }
    else if constexpr (OP == BinaryOp::MASK)
    {
        return op::Mask {};
    }
    else if constexpr (OP == BinaryOp::MASK_POSINF)
    {
        return op::MaskPosinf {};
    }
    else if constexpr (OP == BinaryOp::LOGSIGMOID)
    {
        return op::Logsigmoid {};
    }
    else if constexpr (OP == BinaryOp::MAX)
    {
        return op::BinaryMax {};
    }
    else if constexpr (OP == BinaryOp::MIN)
    {
        return op::BinaryMin {};
    }
    else
    {
        return no_op_tag {};
    }
}

/**
 * @brief Op tag of a binary op on an Int32 Dest; no_op_tag when it has none. The quant family has two input layouts
 *        and its own tags, @ref quant_op_tag.
 *
 * @tparam OP The binary op.
 * @tparam SIGN_MAGNITUDE_FORMAT Int32 Dest holds SMAG32.
 */
template <ckernel::BinaryOp OP, bool SIGN_MAGNITUDE_FORMAT>
constexpr auto binary_int32_op_tag()
{
    namespace op = ckernel::op;
    if constexpr (OP == BinaryOp::GT)
    {
        return op::BinaryCompInt<SfpuType::gt> {};
    }
    else if constexpr (OP == BinaryOp::LT)
    {
        return op::BinaryCompInt<SfpuType::lt> {};
    }
    else if constexpr (OP == BinaryOp::LE)
    {
        return op::BinaryCompInt<SfpuType::le> {};
    }
    else if constexpr (OP == BinaryOp::GE)
    {
        return op::BinaryCompInt<SfpuType::ge> {};
    }
    else if constexpr (OP == BinaryOp::MUL_SM_SHIFT23)
    {
        return op::MulInt32SmShift23 {};
    }
    else if constexpr (OP == BinaryOp::MUL)
    {
        return op::MulInt32 {};
    }
    else if constexpr (OP == BinaryOp::LCM)
    {
        return op::Lcm<LCM_MAX_INPUT_BITS> {};
    }
    else if constexpr (OP == BinaryOp::GCD)
    {
        return op::Gcd {};
    }
    else if constexpr (OP == BinaryOp::BITWISE_AND)
    {
        return op::BinaryBitwise<ckernel::sfpu::BinaryBitwiseOp::AND> {};
    }
    else if constexpr (OP == BinaryOp::BITWISE_OR)
    {
        return op::BinaryBitwise<ckernel::sfpu::BinaryBitwiseOp::OR> {};
    }
    else if constexpr (OP == BinaryOp::BITWISE_XOR)
    {
        return op::BinaryBitwise<ckernel::sfpu::BinaryBitwiseOp::XOR> {};
    }
    else if constexpr (OP == BinaryOp::RSUB_INT32)
    {
        return op::RsubInt {};
    }
    else if constexpr (OP == BinaryOp::DIV_INT32)
    {
        return op::DivInt32Trunc {};
    }
    else if constexpr (OP == BinaryOp::DIV_INT32_FLOOR)
    {
        return op::DivInt32Floor {};
    }
    else if constexpr (OP == BinaryOp::FMOD_INT32)
    {
        return op::BinaryFmod {};
    }
    else if constexpr (OP == BinaryOp::REMAINDER_INT32)
    {
        return op::BinaryRemainder {};
    }
    else if constexpr (OP == BinaryOp::RSHFT)
    {
        return op::BinaryRightShift {};
    }
    else if constexpr (OP == BinaryOp::LSHFT)
    {
        return op::BinaryLeftShift {};
    }
    else if constexpr (OP == BinaryOp::LOGICAL_RSHFT)
    {
        return op::LogicalRightShift {};
    }
    else if constexpr (OP == BinaryOp::INT_MASK)
    {
        return op::Mask {};
    }
    else if constexpr (OP == BinaryOp::MAX)
    {
        return op::BinaryMax {};
    }
    else if constexpr (OP == BinaryOp::MIN)
    {
        return op::BinaryMin {};
    }
    else
    {
        return no_op_tag {};
    }
}

/**
 * @brief Whether the Int32 op type of a binary op stays two's complement (I32) under SIGN_MAGNITUDE_FORMAT: the
 *        tests stage the operands of these ops in two's complement only.
 *
 * @param op The binary op.
 */
constexpr bool binary_int32_op_is_twos_complement_only(const ckernel::BinaryOp op)
{
    return op == BinaryOp::RSUB_INT32 || op == BinaryOp::RSHFT || op == BinaryOp::LSHFT || op == BinaryOp::LOGICAL_RSHFT || op == BinaryOp::INT_MASK;
}

/** @brief Layout the Int32 op type of a binary op runs on. Max / min order sign-magnitude words and have no I32 form. */
template <ckernel::BinaryOp OP, bool SIGN_MAGNITUDE_FORMAT>
inline constexpr sfpi::DataLayout binary_int32_op_layout =
    quasar_binary_op_is_max_min(OP) || (SIGN_MAGNITUDE_FORMAT && !binary_int32_op_is_twos_complement_only(OP)) ? sfpi::DataLayout::SM32 : sfpi::DataLayout::I32;

/** @brief Run-time values the dispatch passes to a binary op type, in the order its tag documents. */
template <ckernel::BinaryOp OP>
constexpr auto binary_op_values()
{
    if constexpr (OP == BinaryOp::ISCLOSE)
    {
        // torch's defaults, as in the Blackhole harness (and the golden).
        return std::make_tuple(0x3727c5acu /* rtol = 1e-5f */, 0x322bcc77u /* atol = 1e-8f */);
    }
    else
    {
        return std::make_tuple();
    }
}

/**
 * @brief Run init_op() of the Dest op types @ref run_binary_dest_op_type calls for a binary op.
 *
 * Only init_op(): the caller has run the shared SFPU init (_llk_math_eltwise_sfpu_init_) already, as the
 * op type's init() would. A quant-family op type has the init of its math in place of init_op().
 *
 * @tparam OP The binary op.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam SIGN_MAGNITUDE_FORMAT Int32 Dest holds SMAG32.
 * @tparam APPROXIMATION_MODE Whether to use the operation's approximate path.
 * @tparam dst_rounding_mode bf16 narrowing.
 * @param zero_point fp32 bit pattern of the zero point of a quant-family op (DEQUANT's caller passes the bits of
 *        -zero_point); the other ops ignore it.
 */
template <ckernel::BinaryOp OP, bool is_fp32_dest_acc_en, bool SIGN_MAGNITUDE_FORMAT, bool APPROXIMATION_MODE, ckernel::DstRoundingMode dst_rounding_mode>
inline void init_binary_dest_op_type([[maybe_unused]] const std::uint32_t zero_point)
{
    using FloatTag = decltype(binary_float_op_tag<OP, APPROXIMATION_MODE, dst_rounding_mode>());
    using Int32Tag = decltype(binary_int32_op_tag<OP, SIGN_MAGNITUDE_FORMAT>());
    if constexpr (quasar_binary_op_is_quant(OP))
    {
        // The op type: its math programs the zero point, init_op() takes no values.
        ckernel::sfpu::math_for_t<decltype(quant_op_tag<OP, SIGN_MAGNITUDE_FORMAT>()), quant_op_layout<OP, SIGN_MAGNITUDE_FORMAT>>::init(zero_point);
    }
    if constexpr (is_op_tag<FloatTag>)
    {
        ckernel::sfpu::dest_op_t<FloatTag, dest_float_init_layout<is_fp32_dest_acc_en>>::init_op();
    }
    // Max / min have one init for every layout; the float op type has run it.
    if constexpr (is_op_tag<Int32Tag> && !quasar_binary_op_is_max_min(OP))
    {
        ckernel::sfpu::dest_op_t<Int32Tag, binary_int32_op_layout<OP, SIGN_MAGNITUDE_FORMAT>>::init_op();
    }
}

/**
 * @brief Run a binary op through its Dest op type (`dest_op_t<op::<Name>, layout>`) with an explicit layout.
 *
 * Float Dest takes the layout of its family; an Int32 Dest takes @ref binary_int32_op_layout. A quant-family op
 * takes its own tag and layout (@ref quant_op_tag, @ref quant_op_layout).
 *
 * @tparam OP The binary op (compile-time `ckernel::BinaryOp` constant).
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam dst_rounding_mode bf16 narrowing.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam SIGN_MAGNITUDE_FORMAT Int32 Dest holds SMAG32.
 * @tparam APPROXIMATION_MODE Whether to use the operation's approximate path.
 * @tparam TILE_SHAPE Dest footprint used for operand offsets.
 * @tparam vector_mode Faces to process.
 * @param src0_tile,src1_tile,dst_tile Operand / result tile indices.
 * @param math_format Dest family.
 * @return false when the op, or the op on this Dest family, has no op type here.
 * @note Must be preceded by @ref init_binary_sfpu_operation_quasar for the same op.
 */
template <
    ckernel::BinaryOp OP,
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    ckernel::DstRoundingMode dst_rounding_mode,
    int ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT,
    bool APPROXIMATION_MODE,
    ckernel::trisc::DstTileShape TILE_SHAPE,
    VectorMode vector_mode>
inline bool run_binary_dest_op_type(const std::uint32_t src0_tile, const std::uint32_t src1_tile, const std::uint32_t dst_tile, const DataFormat math_format)
{
    using FloatTag                       = decltype(binary_float_op_tag<OP, APPROXIMATION_MODE, dst_rounding_mode>());
    using Int32Tag                       = decltype(binary_int32_op_tag<OP, SIGN_MAGNITUDE_FORMAT>());
    [[maybe_unused]] const bool is_int32 = math_format == DataFormat::Int32;

    if constexpr (quasar_binary_op_is_quant(OP))
    {
        ckernel::sfpu::dest_op_t<decltype(quant_op_tag<OP, SIGN_MAGNITUDE_FORMAT>()), quant_op_layout<OP, SIGN_MAGNITUDE_FORMAT>, ITERATIONS, TILE_SHAPE>::
            template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode);
        return true;
    }
    if constexpr (OP == BinaryOp::MUL_SM_SHIFT23)
    {
        LLK_ASSERT(is_int32, "mul_int32 sm_shift23 supports Int32 only");
    }
    if constexpr (OP == BinaryOp::COPY_DEST)
    {
        // The Dest op type of op::CopyDestValue is one tile in place, so it takes the copies of a tile onto itself;
        // a copy between two tiles has no op type.
        if (src0_tile != dst_tile)
        {
            return false;
        }
        if (is_int32)
        {
            ckernel::sfpu::dest_op_t<ckernel::op::CopyDestValue, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                dst_tile, vector_mode);
            return true;
        }
        if (math_format == DataFormat::Float16 || math_format == DataFormat::Float16_b || math_format == DataFormat::Float32)
        {
            run_dest_float_op<ckernel::op::CopyDestValue, DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE>(math_format, dst_tile, vector_mode);
            return true;
        }
        return false;
    }
    if constexpr (is_op_tag<Int32Tag>)
    {
        // An op with no float op type is integer-only and runs as Int32 whatever the family says.
        if (is_int32 || !is_op_tag<FloatTag>)
        {
            std::apply(
                [&](const auto... values)
                {
                    ckernel::sfpu::dest_op_t<Int32Tag, binary_int32_op_layout<OP, SIGN_MAGNITUDE_FORMAT>, ITERATIONS, TILE_SHAPE>::
                        template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode, values...);
                },
                binary_op_values<OP>());
            return true;
        }
    }
    if constexpr (is_op_tag<FloatTag>)
    {
        std::apply(
            [=](const auto... values)
            {
                run_dest_float_op<FloatTag, DST_SYNC, is_fp32_dest_acc_en, ITERATIONS, TILE_SHAPE>(
                    math_format, src0_tile, src1_tile, dst_tile, vector_mode, values...);
            },
            binary_op_values<OP>());
        return true;
    }
    return false;
}

// Map the shared BinaryOp enum onto the quant kernel's op-templated QuantVariant.
template <ckernel::BinaryOp OP>
constexpr ckernel::sfpu::QuantVariant quant_variant_of()
{
    if constexpr (OP == ckernel::BinaryOp::QUANT)
    {
        return ckernel::sfpu::QuantVariant::Quant;
    }
    else if constexpr (OP == ckernel::BinaryOp::REQUANT)
    {
        return ckernel::sfpu::QuantVariant::Requant;
    }
    else if constexpr (OP == ckernel::BinaryOp::DEQUANT)
    {
        return ckernel::sfpu::QuantVariant::Dequant;
    }
    else
    {
        static_assert(unhandled_op<OP>, "quant_variant_of: unhandled quant BinaryOp");
    }
}

/**
 * @brief Run the per-operation init step for a Quasar binary SFPU op.
 *
 * @tparam OP The binary op (compile-time `ckernel::BinaryOp` constant).
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode. Must match the calculate step;
 *         atan2 uses it to select the reciprocal variant its polynomial expects.
 * @tparam SIGN_MAGNITUDE_FORMAT Int32 Dest holds SMAG32 (quant family, ADD/MUL, signed comparisons, GCD and LCM; with
 *         SFPU_OP_TYPES also bitwise, DIV_INT32, DIV_INT32_FLOOR, FMOD_INT32 and REMAINDER_INT32).
 *         Must match the calculate step.
 * @tparam APPROXIMATION_MODE Whether to use the operation's approximate path. Must match the
 *         calculate step; atan2 uses it to select the LUT-only reciprocal path.
 * @tparam BCAST_TYPE NONE, or COL / ROW for the src1-broadcast ADD / SUB / MUL kernel.
 * @param zero_point fp32 bit-pattern of the zero-point loaded once by the quant
 *        family init (DEQUANT expects the bits of -zero_point); ignored by the
 *        other ops, which have no runtime init argument.
 * @note Pair with @ref call_binary_sfpu_operation_quasar for the calculate step.
 */
template <
    ckernel::BinaryOp OP,
    bool is_fp32_dest_acc_en          = false,
    bool SIGN_MAGNITUDE_FORMAT        = false,
    bool APPROXIMATION_MODE           = false,
    ckernel::BroadcastType BCAST_TYPE = ckernel::BroadcastType::NONE>
void init_binary_sfpu_operation_quasar([[maybe_unused]] std::uint32_t zero_point = 0)
{
    // An op that runs through its Dest op type takes that op type's init_op() (a quant-family op: the init of its
    // math) and nothing else. The rounding mode is not known here: SUB and RSUB, the only ops whose op type depends
    // on it, need no init on either path.
    if constexpr (
        kOpTypes && BCAST_TYPE == BroadcastType::NONE &&
        (is_op_tag<decltype(binary_float_op_tag<OP, APPROXIMATION_MODE, ckernel::DstRoundingMode::Default>())> ||
         is_op_tag<decltype(binary_int32_op_tag<OP, SIGN_MAGNITUDE_FORMAT>())> || quasar_binary_op_is_quant(OP)))
    {
        init_binary_dest_op_type<OP, is_fp32_dest_acc_en, SIGN_MAGNITUDE_FORMAT, APPROXIMATION_MODE, ckernel::DstRoundingMode::Default>(zero_point);
        return;
    }
    if constexpr (BCAST_TYPE != BroadcastType::NONE)
    {
        // sfpu_bcast_{col,row}_init programs nothing; each bcast call records its own replay.
        _sfpu_binary_bcast_init_<BCAST_TYPE>();
    }
    else if constexpr (OP == BinaryOp::MUL)
    {
        sfpu_binary_init<APPROXIMATION_MODE, BinaryOp::MUL>(); // no-op for MUL; harmless on the int path
    }
    else if constexpr (OP == BinaryOp::DIV)
    {
        // Forwards APPROXIMATION_MODE to _init_reciprocal_ (LUT-only vs Newton).
        sfpu_binary_init<APPROXIMATION_MODE, BinaryOp::DIV>();
    }
    else if constexpr (OP == BinaryOp::XLOGY)
    {
        // Programs the log constants in vConstFloatPrgm0-2.
        sfpu_binary_init<APPROXIMATION_MODE, BinaryOp::XLOGY>();
    }
    else if constexpr (quasar_binary_op_is_max_min(OP))
    {
        _init_binary_max_min_();
    }
    else if constexpr (quasar_binary_op_is_quant(OP))
    {
        // quant/requant/dequant_tile_init; DEQUANT's caller passes bits of -zero_point.
        constexpr auto variant = quant_variant_of<OP>();
        if constexpr (variant == ckernel::sfpu::QuantVariant::Quant)
        {
            quant_init<APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT>(zero_point);
        }
        else if constexpr (variant == ckernel::sfpu::QuantVariant::Requant)
        {
            requant_init<APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT>(zero_point);
        }
        else
        {
            dequant_init<APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT>(zero_point);
        }
    }
    // The 8-bit quantization.h entry points, through the *_tile_init wrappers' init macro. The function
    // reference drops requant_init's default arguments, so out_zero_point is passed explicitly.
    else if constexpr (OP == BinaryOp::QUANT_UINT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::UInt8), zero_point);
    }
    else if constexpr (OP == BinaryOp::QUANT_INT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int8), zero_point);
    }
    else if constexpr (OP == BinaryOp::REQUANT_UINT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::UInt8), zero_point, 0u /*out_zero_point*/);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int8), zero_point, 0u /*out_zero_point*/);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8_IN)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32,
            sfpu::requant_init,
            (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int32, true /*INT8_INPUT*/),
            zero_point,
            0u /*out_zero_point*/);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8_IN_UINT8_OUT)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32,
            sfpu::requant_init,
            (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::UInt8, true /*INT8_INPUT*/),
            zero_point,
            0u /*out_zero_point*/);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8_IN_INT8_OUT)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32,
            sfpu::requant_init,
            (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int8, true /*INT8_INPUT*/),
            zero_point,
            0u /*out_zero_point*/);
    }
    else if constexpr (OP == BinaryOp::DEQUANT_INT8)
    {
        // dequant_int8_tile_init: the caller passes the bits of -(zero_point + 128).
        SFPU_BINARY_INIT_FN_ARGS(dequant_int32, sfpu::dequant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, true /*INT8_INPUT*/), zero_point);
    }
    else if constexpr (OP == BinaryOp::ATAN2)
    {
        // Programs the Newton-Raphson reciprocal constant. is_fp32_dest_acc_en must be the
        // same value the calculate step uses — it picks both the minimax degree and the
        // reciprocal variant.
        calculate_sfpu_atan2_init<APPROXIMATION_MODE, is_fp32_dest_acc_en>();
    }
    else if constexpr (OP == BinaryOp::ISCLOSE)
    {
        isclose_init();
    }
    else if constexpr (OP == BinaryOp::LCM)
    {
        calculate_lcm_init();
    }
    else if constexpr (OP == BinaryOp::FMOD)
    {
        fmod_binary_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::REMAINDER)
    {
        remainder_binary_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::POW)
    {
        sfpu_binary_pow_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::FMOD_INT32)
    {
        fmod_int32_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::REMAINDER_INT32)
    {
        remainder_int32_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::REMAINDER_UINT32)
    {
        remainder_uint32_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::LGAMMA_STIRLING_FP32)
    {
        lgamma_stirling_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::MASK || OP == BinaryOp::MASK_POSINF || OP == BinaryOp::INT_MASK)
    {
        mask_init();
    }
    else if constexpr (OP == BinaryOp::DIV_INT32)
    {
        div_trunc_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::DIV_INT32_FLOOR)
    {
        div_floor_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::INT_SUM_ADD)
    {
        sum_int_init<APPROXIMATION_MODE>();
    }
    else if constexpr (OP == BinaryOp::CLAMPED_SILU_GLU)
    {
        clamped_silu_glu_init();
    }
    else if constexpr (OP == BinaryOp::SITU_GLU)
    {
        situ_glu_init();
    }
    else if constexpr (OP == BinaryOp::GEGLU_TANH)
    {
        geglu_tanh_init();
    }
    else if constexpr (OP == BinaryOp::MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS)
    {
        moe_gate_sqrt_softplus_init();
    }
    else if constexpr (OP == BinaryOp::ADD_TOP_ROW)
    {
        init_add_top_row();
    }
    else if constexpr (OP == BinaryOp::LOGADDEXP)
    {
        // log1p's coefficients live in the program constant registers and differ by destination
        // precision; the init also programs the ADDR_MOD_6 the store advances through.
        calculate_sfpu_logaddexp_init<is_fp32_dest_acc_en>();
    }
    else if constexpr (OP == BinaryOp::LOGADDEXP2)
    {
        calculate_sfpu_logaddexp2_init<is_fp32_dest_acc_en>();
    }
    else if constexpr (OP == BinaryOp::GCD)
    {
        calculate_gcd_init();
    }
    else if constexpr (OP == BinaryOp::BITWISE_AND || OP == BinaryOp::BITWISE_OR || OP == BinaryOp::BITWISE_XOR)
    {
        // The Compute API's binary_bitwise_tile_init expression (it programs the kernel's ADDR_MOD_6).
        SFPU_BINARY_INIT_FN_NO_ARGS(bitwise_and, sfpu::binary_bitwise_init);
    }
    // RSHFT / LSHFT / LOGICAL_RSHFT need no init beyond the shared SFPU one.
    else if constexpr (OP == BinaryOp::ERF_BW)
    {
        // erf_bw_tile_init's kernel step (the other <op>_bw_tile_init need only the shared SFPU init).
        init_erf_bw_bf16();
    }
    else if constexpr (OP == BinaryOp::LOGSIGMOID)
    {
        // logsigmoid_tile_init: loads the polynomial tail d6..d8 into vConstFloatPrgm0..2.
        logsigmoid_init<APPROXIMATION_MODE>();
    }
    // ADD / SUB / GT / LT / LE / GE / COPY_DEST / RESHUFFLE_ROWS / MUL_SM_SHIFT23 / NEXTAFTER / NEXTAFTER_BF16 /
    // COPY_DEST_ROWS / COPY_DEST_ROW are stateless — no init.
}

/**
 * @brief Apply a Quasar binary SFPU op over Dest operands into a result tile.
 *
 * Most ops read two Dest operands (`src0_tile`, `src1_tile`) into `dst_tile`.
 * COPY_DEST is a Dest-to-Dest copy of `src0_tile` onto `dst_tile`; `src1_tile` is
 * ignored and the kernel ABI is `(in, out, unused)` to match the shared compute API.
 *
 * @tparam OP The binary op (compile-time `ckernel::BinaryOp` constant).
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam dst_rounding_mode bf16 narrowing for ADD/SUB/RSUB: Default truncates, NearestEven rounds in
 *         software. MUL (never narrows) and DIV (always RNE) reject anything else; fp32 Dest ignores it.
 * @tparam ITERATIONS Number of SFPU loop iterations.
 * @tparam SIGN_MAGNITUDE_FORMAT Int32 Dest holds SMAG32 (quant family, ADD/MUL, signed comparisons, GCD and LCM; with
 *         SFPU_OP_TYPES also bitwise, DIV_INT32, DIV_INT32_FLOOR, FMOD_INT32 and REMAINDER_INT32).
 *         Must match the init step.
 * @tparam APPROXIMATION_MODE Whether to use the operation's approximate path. Must match the
 *         init step; atan2 uses it to select the LUT-only reciprocal path.
 * @tparam BCAST_TYPE NONE, or COL / ROW for the src1-broadcast ADD / SUB / MUL kernel (float only,
 *         Default rounding; ignores ITERATIONS and APPROXIMATION_MODE).
 * @tparam TILE_SHAPE Dest footprint used for operand offsets. Ops without tiny tile support fail at compile time.
 * @param src0_tile,src1_tile,dst_tile Operand / result tile indices. COPY_DEST ignores
 *        `src1_tile` and writes `src0_tile` onto `dst_tile`.
 * @param math_format Dest encoding. Int32 vs float path for MUL and max/min; COPY_DEST
 *        forwards it as the `copy_dest_value` template argument so the sfpmem mode
 *        matches Dest (Float16 / Float16_b / Int32 / UInt16 / …, not a Float32 placeholder).
 * @tparam vector_mode Which faces of the tile to process. Only the ops that support tiny tiles use it.
 * @note Must be preceded by @ref init_binary_sfpu_operation_quasar for the same op.
 */
template <
    ckernel::BinaryOp OP,
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    ckernel::DstRoundingMode dst_rounding_mode = ckernel::DstRoundingMode::Default,
    int ITERATIONS                             = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT                 = false,
    bool APPROXIMATION_MODE                    = false,
    ckernel::BroadcastType BCAST_TYPE          = ckernel::BroadcastType::NONE,
    ckernel::trisc::DstTileShape TILE_SHAPE    = ckernel::trisc::DstTileShape::Tile32x32,
    VectorMode vector_mode                     = VectorMode::RC>
__attribute__((always_inline)) inline void call_binary_sfpu_operation_quasar(
    std::uint32_t src0_tile, std::uint32_t src1_tile, std::uint32_t dst_tile, [[maybe_unused]] DataFormat math_format)
{
    static_assert(
        TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32 || OP == BinaryOp::ADD || OP == BinaryOp::SUB || OP == BinaryOp::RSUB || OP == BinaryOp::MUL ||
            OP == BinaryOp::MUL_SM_SHIFT23 || OP == BinaryOp::DIV || OP == BinaryOp::GT || OP == BinaryOp::LT || OP == BinaryOp::LE || OP == BinaryOp::GE ||
            OP == BinaryOp::ATAN2 || OP == BinaryOp::COPY_DEST || OP == BinaryOp::GCD || OP == BinaryOp::LCM || quasar_binary_op_is_quant(OP) ||
            quasar_binary_op_is_max_min(OP),
        "This Quasar binary SFPU operation requires 32x32 tiles");

    if constexpr (kOpTypes && BCAST_TYPE == BroadcastType::NONE)
    {
        if (run_binary_dest_op_type<
                OP,
                DST_SYNC,
                is_fp32_dest_acc_en,
                dst_rounding_mode,
                ITERATIONS,
                SIGN_MAGNITUDE_FORMAT,
                APPROXIMATION_MODE,
                TILE_SHAPE,
                vector_mode>(src0_tile, src1_tile, dst_tile, math_format))
        {
            return;
        }
        // ADD names its op type itself, below. A quant-family op has its own tags (quant_op_tag) and returned above;
        // run_binary_dest_op_type names the op type of COPY_DEST itself.
        if constexpr (OP != BinaryOp::ADD)
        {
            static_assert(
                is_op_tag<decltype(binary_float_op_tag<OP, APPROXIMATION_MODE, dst_rounding_mode>())> ||
                    is_op_tag<decltype(binary_int32_op_tag<OP, SIGN_MAGNITUDE_FORMAT>())> || quasar_binary_op_is_quant(OP) || OP == BinaryOp::COPY_DEST,
                "SFPU_OP_TYPES: this op has no op type, the build would run its named kernel");
            LLK_ASSERT(false, "SFPU_OP_TYPES: the op has no op type on this Dest family");
            return;
        }
    }
    static_assert(!kOpTypes || BCAST_TYPE == BroadcastType::NONE, "SFPU_OP_TYPES: the broadcast kernels have no op type");
    if constexpr (BCAST_TYPE != BroadcastType::NONE)
    {
        static_assert(TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32, "binary_bcast requires 32x32 tiles");
        static_assert(dst_rounding_mode == ckernel::DstRoundingMode::Default, "binary_bcast does not implement NearestEven rounding");
        LLK_ASSERT(math_format != DataFormat::Int32, "binary_bcast supports float formats only");
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, _calculate_sfpu_binary_bcast_full_tile_, (OP, BCAST_TYPE), src0_tile, src1_tile, dst_tile, VectorMode::None);
    }
    else if constexpr (OP == BinaryOp::ADD)
    {
        if (math_format == DataFormat::Int32)
        {
            if constexpr (kComputeApiKernels)
            {
                SFPU_BINARY_CALL_TINY_TILE(
                    DST_SYNC,
                    is_fp32_dest_acc_en,
                    TILE_SHAPE,
                    calculate_add_int,
                    (false /*APPROXIMATION_MODE*/, ITERATIONS, DataFormat::Int32, 0 /*INSTRUCTION_MODE*/, SIGN_MAGNITUDE_FORMAT),
                    src0_tile,
                    src1_tile,
                    dst_tile,
                    vector_mode);
            }
            else
            {
                ckernel::sfpu::dest_op_t<ckernel::op::Add<>, SIGN_MAGNITUDE_FORMAT ? sfpi::DataLayout::SM32 : sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>::
                    template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode);
            }
        }
        else if constexpr (kComputeApiKernels && ITERATIONS == 8 && (is_fp32_dest_acc_en || dst_rounding_mode == ckernel::DstRoundingMode::Default))
        {
            ckernel::sfpu::SfpuDestOp<ckernel::sfpu::BinaryFloatMath<BinaryOp::ADD>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::
                template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode);
        }
        else if constexpr (kComputeApiKernels)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_sfpu_binary,
                (APPROXIMATION_MODE, BinaryOp::ADD, ITERATIONS, is_fp32_dest_acc_en, dst_rounding_mode),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
        else
        {
            dispatch_dest_float_layout<is_fp32_dest_acc_en>(
                math_format,
                [&](auto l)
                {
                    constexpr sfpi::DataLayout layout = decltype(l)::value;
                    // The op tag picks the math from an explicit layout. The HW-implied layout names no register width, so
                    // its bf16 rounding is spelled out here.
                    using Math = std::conditional_t<
                        layout == sfpi::DataLayout::Default,
                        ckernel::sfpu::AddFloatMath<!is_fp32_dest_acc_en && dst_rounding_mode == ckernel::DstRoundingMode::NearestEven>,
                        ckernel::sfpu::math_for_t<ckernel::op::Add<dst_rounding_mode>, layout>>;
                    ckernel::sfpu::SfpuDestOp<Math, layout, ITERATIONS, TILE_SHAPE>::template run<DST_SYNC, is_fp32_dest_acc_en>(
                        src0_tile, src1_tile, dst_tile, vector_mode);
                });
        }
    }
    else if constexpr (OP == BinaryOp::SUB)
    {
        if constexpr (ITERATIONS == 8 && (is_fp32_dest_acc_en || dst_rounding_mode == ckernel::DstRoundingMode::Default))
        {
            ckernel::sfpu::SfpuDestOp<ckernel::sfpu::BinaryFloatMath<BinaryOp::SUB>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::
                template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode);
        }
        else
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_sfpu_binary,
                (APPROXIMATION_MODE, BinaryOp::SUB, ITERATIONS, is_fp32_dest_acc_en, dst_rounding_mode),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
    }
    else if constexpr (OP == BinaryOp::RSUB)
    {
        if constexpr (ITERATIONS == 8 && (is_fp32_dest_acc_en || dst_rounding_mode == ckernel::DstRoundingMode::Default))
        {
            ckernel::sfpu::SfpuDestOp<ckernel::sfpu::BinaryFloatMath<BinaryOp::RSUB>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::
                template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode);
        }
        else
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_sfpu_binary,
                (APPROXIMATION_MODE, BinaryOp::RSUB, ITERATIONS, is_fp32_dest_acc_en, dst_rounding_mode),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
    }
    else if constexpr (OP == BinaryOp::GT)
    {
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_binary_comp_int32,
            (false, ITERATIONS, SfpuType::gt, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::LT)
    {
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_binary_comp_int32,
            (false, ITERATIONS, SfpuType::lt, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::LE)
    {
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_binary_comp_int32,
            (false, ITERATIONS, SfpuType::le, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::GE)
    {
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_binary_comp_int32,
            (false, ITERATIONS, SfpuType::ge, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::MUL_SM_SHIFT23)
    {
        // sign * ((|a| * |b|) >> 23), the requant rescale.
        LLK_ASSERT(math_format == DataFormat::Int32, "mul_int32 sm_shift23 supports Int32 only");
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            _mul_int32_sm_shift23_,
            (false, ITERATIONS, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::MUL)
    {
        if (math_format == DataFormat::Int32)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                _mul_int32_,
                (false, ITERATIONS, SIGN_MAGNITUDE_FORMAT),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
        else
        {
            static_assert(dst_rounding_mode == ckernel::DstRoundingMode::Default, "MUL does not narrow, so it implements Default rounding only");
            if constexpr (ITERATIONS == 8)
            {
                ckernel::sfpu::SfpuDestOp<ckernel::sfpu::BinaryFloatMath<BinaryOp::MUL>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::
                    template run<DST_SYNC, is_fp32_dest_acc_en>(src0_tile, src1_tile, dst_tile, vector_mode);
            }
            else
            {
                SFPU_BINARY_CALL_TINY_TILE(
                    DST_SYNC,
                    is_fp32_dest_acc_en,
                    TILE_SHAPE,
                    calculate_sfpu_binary_mul,
                    (APPROXIMATION_MODE, BinaryOp::MUL, ITERATIONS, is_fp32_dest_acc_en),
                    src0_tile,
                    src1_tile,
                    dst_tile,
                    vector_mode);
            }
        }
    }
    else if constexpr (OP == BinaryOp::DIV)
    {
        // Through the same wrapper div_binary_tile calls, so these tests cover it.
        static_assert(dst_rounding_mode == ckernel::DstRoundingMode::Default, "DIV always rounds RNE on a 16-bit Dest, so it implements Default rounding only");
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_sfpu_binary_div,
            (APPROXIMATION_MODE, BinaryOp::DIV, ITERATIONS, is_fp32_dest_acc_en),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::XLOGY || OP == BinaryOp::NEXTAFTER || OP == BinaryOp::NEXTAFTER_BF16)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_binary,
            (APPROXIMATION_MODE, OP, ITERATIONS, is_fp32_dest_acc_en, dst_rounding_mode),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::ATAN2)
    {
        // atan2(y, x): src0 = y, src1 = x. is_fp32_dest_acc_en must match the init's.
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_sfpu_atan2,
            (APPROXIMATION_MODE, ITERATIONS, is_fp32_dest_acc_en),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::LCM)
    {
        // Compute-API lcm contract: |operand| <= 2^LCM_MAX_INPUT_BITS - 1.
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC,
            is_fp32_dest_acc_en,
            TILE_SHAPE,
            calculate_lcm,
            (SIGN_MAGNITUDE_FORMAT, LCM_MAX_INPUT_BITS, ITERATIONS),
            src0_tile,
            src1_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OP == BinaryOp::COPY_DEST)
    {
        // Dest-to-Dest copy of src0 onto dst. Kernel ABI is (in, out, unused), matching
        // the shared compute API — not the usual binary (in0, in1, out). src1_tile is
        // ignored. math_format is the Dest encoding and must be forwarded so
        // copy_dest_value can pick the matching sfpmem mode via _sfpu_sfpmem_type_
        // (Int32 → INT32 for TEN-4674; UInt16/Int16/Int8/UInt8 keep dedicated modes).
        if (math_format == DataFormat::Int32)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::Int32, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else if (math_format == DataFormat::Float16)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::Float16, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else if (math_format == DataFormat::Float16_b)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::Float16_b, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else if (math_format == DataFormat::UInt16)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::UInt16, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else if (math_format == DataFormat::Int16)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::Int16, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else if (math_format == DataFormat::Int8)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::Int8, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else if (math_format == DataFormat::UInt8)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::UInt8, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
        else
        {
            // Float32 and Tf32 both map to sfpmem::FP32 inside copy_dest_value.
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                copy_dest_value,
                (DataFormat::Float32, false, ITERATIONS),
                src0_tile,
                dst_tile,
                0 /* unused */,
                vector_mode);
        }
    }
    else if constexpr (OP == BinaryOp::GCD)
    {
        SFPU_BINARY_CALL_TINY_TILE(
            DST_SYNC, is_fp32_dest_acc_en, TILE_SHAPE, calculate_gcd, (SIGN_MAGNITUDE_FORMAT, ITERATIONS), src0_tile, src1_tile, dst_tile, vector_mode);
    }
    else if constexpr (quasar_binary_op_is_quant(OP))
    {
        // quant/requant/dequant_tile's functors.
        constexpr auto variant = quant_variant_of<OP>();
        if constexpr (variant == ckernel::sfpu::QuantVariant::Quant)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_quant_int32,
                (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
        else if constexpr (variant == ckernel::sfpu::QuantVariant::Requant)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_requant_int32,
                (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT, false /* INT8_INPUT */),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
        else
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_dequant_int32,
                (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT, false /* INT8_INPUT */),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
    }
    // The 8-bit quantization.h entry points, as each *_tile wrapper calls them. UInt8 output shares
    // the Int32 kernels; OUTPUT_FORMAT only changes the init.
    else if constexpr (OP == BinaryOp::QUANT_UINT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_quant_int32,
            (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::QUANT_INT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_quant_int32_int8_pack, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REQUANT_UINT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_requant_int32,
            (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_requant_int32_int8_pack, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8_IN || OP == BinaryOp::REQUANT_INT8_IN_UINT8_OUT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_requant_int32,
            (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT, true /*INT8_INPUT*/),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REQUANT_INT8_IN_INT8_OUT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_requant_int32_int8_pack,
            (APPROXIMATION_MODE, ITERATIONS, true /*INT8_INPUT*/),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::DEQUANT_INT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_dequant_int32,
            (APPROXIMATION_MODE, ITERATIONS, SIGN_MAGNITUDE_FORMAT, true /*INT8_INPUT*/),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::FMOD)
    {
        // Float fmod (result sign follows the dividend); is_fp32_dest_acc_en selects the store.
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_binary_fmod,
            (APPROXIMATION_MODE, ITERATIONS, is_fp32_dest_acc_en),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REMAINDER)
    {
        // Float remainder (result sign follows the divisor).
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_binary_remainder,
            (APPROXIMATION_MODE, ITERATIONS, is_fp32_dest_acc_en),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::POW)
    {
        // pow(base = src0, exponent = src1), the binary_pow kernel's own entry point.
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_binary_pow,
            (APPROXIMATION_MODE, ITERATIONS, is_fp32_dest_acc_en),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::BITWISE_AND || OP == BinaryOp::BITWISE_OR || OP == BinaryOp::BITWISE_XOR)
    {
        // int32 bitwise AND/OR/XOR on the raw 32-bit patterns (INT32 layout).
        constexpr BinaryBitwiseOp BW = (OP == BinaryOp::BITWISE_AND)  ? BinaryBitwiseOp::AND
                                       : (OP == BinaryOp::BITWISE_OR) ? BinaryBitwiseOp::OR
                                                                      : BinaryBitwiseOp::XOR;
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_binary_bitwise,
            (APPROXIMATION_MODE, BW, ckernel::InstrModLoadStore::INT32, ITERATIONS),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::FMOD_INT32)
    {
        SFPU_BINARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_fmod_int32, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REMAINDER_INT32)
    {
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_remainder_int32, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::REMAINDER_UINT32)
    {
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_remainder_uint32, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::LGAMMA_STIRLING_FP32)
    {
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_lgamma_stirling_fp32, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::RSUB_INT32)
    {
        // out = in1 - in0, two's complement, INT32 layout as in the Blackhole harness.
        if constexpr (ITERATIONS == 8)
        {
            ckernel::sfpu::calculate_rsub_int_tile_replay<ckernel::InstrModLoadStore::INT32, ITERATIONS, TILE_SHAPE>(
                src0_tile, src1_tile, dst_tile, VectorMode::RC);
        }
        else
        {
            SFPU_BINARY_CALL(
                DST_SYNC,
                is_fp32_dest_acc_en,
                calculate_rsub_int,
                (APPROXIMATION_MODE, ckernel::InstrModLoadStore::INT32, ITERATIONS),
                src0_tile,
                src1_tile,
                dst_tile,
                VectorMode::RC);
        }
    }
    else if constexpr (OP == BinaryOp::DIV_INT32)
    {
        // int32 truncating division (rounds toward zero), as in the Blackhole harness.
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_div_int32_trunc, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::DIV_INT32_FLOOR)
    {
        // int32 floor division (rounds toward -inf).
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_div_int32_floor, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::INT_SUM_ADD)
    {
        // add_int reads the tile it is pointed at and the one after it (dst_reg[32]) and writes
        // in place, whatever its dst_offset argument says, so it fits the binary harness only
        // with in1 = in0 + 1 and out = in0 (the compute API's sfpu_add_int(dst0, dst1) contract).
        LLK_ASSERT(src1_tile == src0_tile + 1 && dst_tile == src0_tile, "INT_SUM_ADD needs in1 = in0 + 1 and out = in0");
        SFPU_UNARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, add_int, (APPROXIMATION_MODE, ITERATIONS), src0_tile, VectorMode::RC, src1_tile - src0_tile /* dst_offset */);
    }
    else if constexpr (OP == BinaryOp::CLAMPED_SILU_GLU)
    {
        // gate = src0, up = src1; the clamp limit is the kernel's compile-time DeepSeek-V4 config.
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_clamped_silu_glu, (is_fp32_dest_acc_en, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::SITU_GLU)
    {
        // gate = src0, up = src1; the betas are the kernel's compile-time Kimi config.
        SFPU_BINARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_situ_glu, (is_fp32_dest_acc_en, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::GEGLU_TANH)
    {
        // gate = src0, up = src1; is_fp32_dest_acc_en selects the in-kernel BF16 round.
        SFPU_BINARY_CALL(
            DST_SYNC, is_fp32_dest_acc_en, calculate_geglu_tanh, (is_fp32_dest_acc_en, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS)
    {
        // x = src0, bias = src1: the kernel writes the score over src0 and the key over src1 and ignores
        // dst_tile, so only out = src1 matches the compute API's moe_gate_sqrt_softplus_add_bias_tile.
        LLK_ASSERT(dst_tile == src1_tile, "MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS needs out = in1");
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_moe_gate_sqrt_softplus_add_bias,
            (ITERATIONS, is_fp32_dest_acc_en),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::ADD_TOP_ROW)
    {
        // One call per tile (VectorMode::None, Blackhole's RC_custom): the kernel reaches the top
        // four rows of faces 0 and 1 itself. The format is a template argument, so dispatch on it.
        if (math_format == DataFormat::Int32)
        {
            SFPU_BINARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_add_top_row, (DataFormat::Int32), src0_tile, src1_tile, dst_tile, VectorMode::None);
        }
        else
        {
            LLK_ASSERT(math_format == DataFormat::Float32, "ADD_TOP_ROW supports Float32 and Int32");
            SFPU_BINARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_add_top_row, (DataFormat::Float32), src0_tile, src1_tile, dst_tile, VectorMode::None);
        }
    }
    else if constexpr (OP == BinaryOp::LOGADDEXP)
    {
        // is_fp32_dest_acc_en selects the fp32 or bf16 exponential, the log1p coefficient set the
        // paired init loaded, and the bf16 rounding before the store.
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_logaddexp,
            (APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::LOGADDEXP2)
    {
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_logaddexp2,
            (APPROXIMATION_MODE, is_fp32_dest_acc_en, ITERATIONS),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::COPY_DEST_ROWS)
    {
        // Kernel ABI (in, out, unused, in_band, out_band), as copy_dest_rows passes it; src1_tile is ignored.
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            copy_dest_band,
            (APPROXIMATION_MODE, is_fp32_dest_acc_en),
            src0_tile,
            dst_tile,
            dst_tile,
            VectorMode::None,
            COPY_DEST_ROWS_FUSER_IN_BAND,
            COPY_DEST_ROWS_FUSER_OUT_BAND);
    }
    else if constexpr (OP == BinaryOp::COPY_DEST_ROW)
    {
        // Kernel ABI (in, out, unused, from_row, to_row), as copy_dest_row passes it; src1_tile is ignored.
        for (const auto& rows : COPY_DEST_ROW_FUSER_ROWS)
        {
            SFPU_BINARY_CALL(
                DST_SYNC,
                is_fp32_dest_acc_en,
                copy_dest_row,
                (APPROXIMATION_MODE, is_fp32_dest_acc_en),
                src0_tile,
                dst_tile,
                dst_tile,
                VectorMode::None,
                rows[0],
                rows[1]);
        }
    }
    else if constexpr (OP == BinaryOp::RESHUFFLE_ROWS)
    {
        // The kernel always accumulates into the tile after in0.
        LLK_ASSERT(src1_tile == src0_tile + 1 && dst_tile == src1_tile, "RESHUFFLE_ROWS needs in1 = in0 + 1 and out = in1");
        LLK_ASSERT(
            (dst_tile < trisc::get_dest_max_tiles<DST_SYNC, is_fp32_dest_acc_en, trisc::DstTileShape::Tile32x32>()),
            "RESHUFFLE_ROWS accumulator tile exceeds max dest tiles");
        SFPU_UNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_reshuffle_rows,
            (APPROXIMATION_MODE),
            src0_tile,
            VectorMode::RC_custom,
            static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(RESHUFFLE_ROWS_FUSER_MASK)) /*idx_addr*/);
    }
    else if constexpr (OP == BinaryOp::RSHFT || OP == BinaryOp::LSHFT || OP == BinaryOp::LOGICAL_RSHFT)
    {
        // INT32, not INT32_2S_COMP, as in the Blackhole harness and binary_shift.h: Int32 tiles reach
        // Dest raw, so the shift operates on the bits directly. a = src0, shift amount = src1.
        if constexpr (OP == BinaryOp::RSHFT)
        {
            SFPU_BINARY_CALL(
                DST_SYNC,
                is_fp32_dest_acc_en,
                calculate_binary_right_shift,
                (APPROXIMATION_MODE, ITERATIONS, ckernel::InstrModLoadStore::INT32, false),
                src0_tile,
                src1_tile,
                dst_tile,
                VectorMode::RC);
        }
        else if constexpr (OP == BinaryOp::LSHFT)
        {
            SFPU_BINARY_CALL(
                DST_SYNC,
                is_fp32_dest_acc_en,
                calculate_binary_left_shift,
                (APPROXIMATION_MODE, ITERATIONS, ckernel::InstrModLoadStore::INT32, false),
                src0_tile,
                src1_tile,
                dst_tile,
                VectorMode::RC);
        }
        else
        {
            SFPU_BINARY_CALL(
                DST_SYNC,
                is_fp32_dest_acc_en,
                calculate_logical_right_shift,
                (APPROXIMATION_MODE, ITERATIONS, ckernel::InstrModLoadStore::INT32, false),
                src0_tile,
                src1_tile,
                dst_tile,
                VectorMode::RC);
        }
    }
    else if constexpr (OP == BinaryOp::ISCLOSE)
    {
        // isclose(a, b) = |a - b| <= atol + rtol * |b| with torch's defaults rtol = 1e-5, atol = 1e-8
        // and equal_nan = false, as in the Blackhole harness (and the golden).
        SFPU_BINARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_sfpu_isclose,
            (APPROXIMATION_MODE, ITERATIONS, /*EQUAL_NAN=*/false),
            src0_tile,
            src1_tile,
            dst_tile,
            VectorMode::RC,
            0x3727c5acu /* rtol = 1e-5f */,
            0x322bcc77u /* atol = 1e-8f */);
    }
    else if constexpr (OP == BinaryOp::MASK)
    {
        // The mask kernels read data from the tile they are pointed at and the mask from the one
        // after it (dst_reg[32]), and write in place, so position Dest at src0_tile.
        LLK_ASSERT(dst_tile == src0_tile && src1_tile == src0_tile + 1, "Mask requires adjacent inputs and an in-place output");
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_mask, (APPROXIMATION_MODE, ITERATIONS), src0_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::MASK_POSINF)
    {
        // The mask kernels read data from the tile they are pointed at and the mask from the one
        // after it (dst_reg[32]), and write in place, so position Dest at src0_tile.
        LLK_ASSERT(dst_tile == src0_tile && src1_tile == src0_tile + 1, "Mask requires adjacent inputs and an in-place output");
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_mask_posinf, (APPROXIMATION_MODE, ITERATIONS), src0_tile, VectorMode::RC);
    }
    else if constexpr (OP == BinaryOp::INT_MASK)
    {
        // The mask kernels read data from the tile they are pointed at and the mask from the one
        // after it (dst_reg[32]), and write in place, so position Dest at src0_tile.
        LLK_ASSERT(dst_tile == src0_tile && src1_tile == src0_tile + 1, "Mask requires adjacent inputs and an in-place output");
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_int_mask, (APPROXIMATION_MODE, ITERATIONS), src0_tile, VectorMode::RC);
    }
    else if constexpr (quasar_binary_op_is_bw_bf16(OP))
    {
        // The Compute API's <op>_bw_tile(idst): one call per tile (VectorMode::None) reads x from
        // tile idst and grad from the tile after it (dst_reg[32 + d]) and writes grad * f'(x) over
        // x, so the fuser's ITERATIONS and vector_mode do not apply. <op>_bw_tile_init is the
        // generator's _llk_math_eltwise_sfpu_init_ alone.
        static_assert(!is_fp32_dest_acc_en, "The fused backward kernels evaluate a BF16 Dest");
        LLK_ASSERT(dst_tile == src0_tile && src1_tile == src0_tile + 1, "bw: x at src0, grad at src0 + 1, result in place");
        LLK_ASSERT(
            (src1_tile < trisc::get_dest_max_tiles<DST_SYNC, is_fp32_dest_acc_en, trisc::DstTileShape::Tile32x32>()), "bw: grad tile exceeds max dest tiles");
#define SFPU_BW_BF16_CALL(ENUM, NAME)                                                                                                 \
    if constexpr (OP == BinaryOp::ENUM)                                                                                               \
    {                                                                                                                                 \
        SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_##NAME##_bw_bf16, (32 /*ITERATIONS*/), src0_tile, VectorMode::None); \
    }                                                                                                                                 \
    else
        SFPU_BW_BF16_OPS(SFPU_BW_BF16_CALL)
        {
        }
#undef SFPU_BW_BF16_CALL
    }
    else if constexpr (OP == BinaryOp::LOGSIGMOID)
    {
        // logsigmoid(x) = -softplus(-x): src0 holds x, src1 holds exp(-x), which the caller computes
        // first (the YAML case runs Neg + Exp on a copy of x), as the Blackhole compute path does.
        SFPU_BINARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_logsigmoid, (APPROXIMATION_MODE, ITERATIONS), src0_tile, src1_tile, dst_tile, VectorMode::RC);
    }
    else if constexpr (quasar_binary_op_is_max_min(OP))
    {
        constexpr bool IS_MAX = (OP == BinaryOp::MAX);
        // All integer formats route through the Int32 path; float / MX use Float32.
        if (math_format == DataFormat::Int32)
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_binary_max_min,
                (DataFormat::Int32, IS_MAX, ITERATIONS),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
        else
        {
            SFPU_BINARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_binary_max_min,
                (DataFormat::Float32, IS_MAX, ITERATIONS),
                src0_tile,
                src1_tile,
                dst_tile,
                vector_mode);
        }
    }
    else
    {
        static_assert(unhandled_op<OP>, "call_binary_sfpu_operation_quasar: unhandled Quasar binary SFPU operation");
    }
}

// addcmul, addcdiv, lerp, mac and snake_beta take the Dest float format as a template argument and accept Float32 and
// Float16_b only; the kernels branch on is_fp32_dest_acc_en, so the format follows the Dest precision.
template <bool is_fp32_dest_acc_en>
inline constexpr DataFormat ternary_float_format = is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b;

/**
 * @brief Initialize shared SFPU state and the selected Quasar ternary operation.
 *
 * @tparam OPERATION Ternary SFPU operation to initialize.
 * @tparam is_fp32_dest_acc_en Dest accumulation mode, matching the calculate step.
 * @tparam APPROX Approximation mode, matching the calculate step.
 * @note Pair with @ref call_ternary_sfpu_operation_quasar for the calculate step.
 */
template <SfpuType OPERATION, bool is_fp32_dest_acc_en, bool APPROX = false>
void init_ternary_sfpu_operation_quasar()
{
    if constexpr (OPERATION == SfpuType::where)
    {
        _llk_math_eltwise_ternary_sfpu_init_<OPERATION>();
    }
    else if constexpr (OPERATION == SfpuType::lerp)
    {
        // The Compute API's lerp_tile_init expression.
        SFPU_TERNARY_INIT_FN(lerp, sfpu::lerp_init, (APPROX));
    }
    else if constexpr (OPERATION == SfpuType::mac)
    {
        // The Compute API's mac_tile_init expression. Its recording starts at replay slot 0, which the bank-0 FPU
        // recordings and sfpi's own replay also use, so it must run immediately before the calculate step.
        SFPU_TERNARY_INIT_FN(mac, sfpu::mac_init, (APPROX, is_fp32_dest_acc_en, ternary_float_format<is_fp32_dest_acc_en>));
    }
    else if constexpr (OPERATION == SfpuType::addcmul)
    {
        // The Compute API's addcmul_tile_init expression: no per-op init beyond the shared one.
        SFPU_TERNARY_INIT(addcmul);
    }
    else if constexpr (OPERATION == SfpuType::addcdiv)
    {
        // The Compute API's addcdiv_tile_init expression: programs the reciprocal's Newton constant.
        SFPU_TERNARY_INIT_FN(addcdiv, sfpu::init_addcdiv, (APPROX));
    }
    else if constexpr (OPERATION == SfpuType::snake_beta)
    {
        // The Compute API's snake_beta_tile_init expression: programs the reciprocal's Newton constant.
        SFPU_TERNARY_INIT_FN(snake_beta, sfpu::snake_beta_init, (APPROX));
    }
    else
    {
        static_assert(unhandled_op<OPERATION>, "init_ternary_sfpu_operation_quasar: unhandled Quasar ternary SFPU operation");
    }
}

/**
 * @brief Apply a Quasar ternary SFPU op over three Dest operands into a result tile.
 *
 * @tparam OPERATION Ternary SFPU operation to execute.
 * @tparam DST_SYNC Destination synchronization mode used for bounds checking.
 * @tparam is_fp32_dest_acc_en Whether Dest is in FP32 mode.
 * @tparam APPROX Whether to use the operation's approximate path.
 * @tparam ITERATIONS Number of SFPU row-pair iterations per face.
 * @param src0_tile First operand tile index; the condition for where.
 * @param src1_tile Second operand tile index; the true value for where.
 * @param src2_tile Third operand tile index; the false value for where.
 * @param dst_tile Result tile index, which may alias an input.
 * @param math_format Dest encoding. Int32 makes where load/store Dest as INT32; other formats and ops ignore it.
 * @param value fp32 bit pattern of the scalar addcmul and addcdiv multiply src1 by; other ops ignore it.
 * @tparam vector_mode Faces to process; defaults to the whole tile.
 * @note Call @ref init_ternary_sfpu_operation_quasar for the same op before this function.
 */
template <
    SfpuType OPERATION,
    DstSync DST_SYNC,
    bool is_fp32_dest_acc_en,
    bool APPROX                             = false,
    int ITERATIONS                          = SFPU_ITERATIONS,
    ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x32,
    VectorMode vector_mode                  = VectorMode::RC>
void call_ternary_sfpu_operation_quasar(
    const std::uint32_t src0_tile,
    const std::uint32_t src1_tile,
    const std::uint32_t src2_tile,
    const std::uint32_t dst_tile,
    [[maybe_unused]] DataFormat math_format    = DataFormat::Float32,
    [[maybe_unused]] const std::uint32_t value = 0x40000000u /* 2.0f */)
{
    if constexpr (OPERATION == SfpuType::where)
    {
        if (math_format == DataFormat::Int32)
        {
            SFPU_TERNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_where,
                (DataFormat::Int32, APPROX, ITERATIONS),
                src0_tile,
                src1_tile,
                src2_tile,
                dst_tile,
                vector_mode);
        }
        else
        {
            SFPU_TERNARY_CALL_TINY_TILE(
                DST_SYNC,
                is_fp32_dest_acc_en,
                TILE_SHAPE,
                calculate_where,
                (DataFormat::Float32, APPROX, ITERATIONS),
                src0_tile,
                src1_tile,
                src2_tile,
                dst_tile,
                vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::lerp)
    {
        // The Compute API's lerp_tile expression: out = src0 + src2 * (src1 - src0).
        static_assert(TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32, "lerp addresses Dest in 32x32 tiles");
        SFPU_TERNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_lerp,
            (APPROX, is_fp32_dest_acc_en, ternary_float_format<is_fp32_dest_acc_en>, ITERATIONS),
            src0_tile,
            src1_tile,
            src2_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::mac)
    {
        // The Compute API's mac_tile expression: out = src0 * src1 + src2. The recorded body fixes the tiles to
        // (0, 1, 2) -> 0, so the indices are checked but otherwise ignored by the kernel.
        static_assert(TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32, "mac addresses Dest in 32x32 tiles");
        SFPU_TERNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_mac,
            (APPROX, is_fp32_dest_acc_en, ternary_float_format<is_fp32_dest_acc_en>, ITERATIONS),
            src0_tile,
            src1_tile,
            src2_tile,
            dst_tile,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::addcmul)
    {
        // The Compute API's addcmul_tile expression: out = src0 + value * src1 * src2.
        static_assert(TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32, "addcmul addresses Dest in 32x32 tiles");
        SFPU_TERNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_addcmul,
            (APPROX, is_fp32_dest_acc_en, ternary_float_format<is_fp32_dest_acc_en>, ITERATIONS),
            src0_tile,
            src1_tile,
            src2_tile,
            dst_tile,
            vector_mode,
            value);
    }
    else if constexpr (OPERATION == SfpuType::addcdiv)
    {
        // The Compute API's addcdiv_tile expression: out = src0 + value * src1 / src2.
        static_assert(TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32, "addcdiv addresses Dest in 32x32 tiles");
        SFPU_TERNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_addcdiv,
            (APPROX, is_fp32_dest_acc_en, ternary_float_format<is_fp32_dest_acc_en>, ITERATIONS),
            src0_tile,
            src1_tile,
            src2_tile,
            dst_tile,
            vector_mode,
            value);
    }
    else if constexpr (OPERATION == SfpuType::snake_beta)
    {
        // The Compute API's snake_beta_tile expression: out = x + sin^2(alpha * x) / beta, with x, alpha and beta in
        // src0, src1 and src2.
        static_assert(TILE_SHAPE == ckernel::trisc::DstTileShape::Tile32x32, "snake_beta addresses Dest in 32x32 tiles");
        SFPU_TERNARY_CALL(
            DST_SYNC,
            is_fp32_dest_acc_en,
            calculate_snake_beta,
            (APPROX, is_fp32_dest_acc_en, ternary_float_format<is_fp32_dest_acc_en>, ITERATIONS),
            src0_tile,
            src1_tile,
            src2_tile,
            dst_tile,
            vector_mode);
    }
    else
    {
        static_assert(unhandled_op<OPERATION>, "call_ternary_sfpu_operation_quasar: unhandled Quasar ternary SFPU operation");
    }
}

} // namespace test_utils

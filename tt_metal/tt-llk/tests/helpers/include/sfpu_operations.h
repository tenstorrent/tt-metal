// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>

#include "ckernel_sfpu.h"
#include "llk_sfpu/ckernel_sfpu_add_top_row.h"
#include "llk_sfpu/llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_sfpu/llk_math_eltwise_ternary_sfpu_macros.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"

// To add a new metal SFPU operation:
// 1. Include the metal header below: #include "llk_sfpu/<operation>.h"
// 2. Add the operation enum to SfpuType in llk_sfpu_types.h
// 3. Add the if constexpr branches in call_unary_sfpu_operation_init() and call_unary_sfpu_operation() below
#include "llk_sfpu/ckernel_sfpu_abs.h"
#include "llk_sfpu/ckernel_sfpu_activations.h"
#include "llk_sfpu/ckernel_sfpu_add1.h"
#include "llk_sfpu/ckernel_sfpu_add_int.h"
#include "llk_sfpu/ckernel_sfpu_addcdiv.h"
#include "llk_sfpu/ckernel_sfpu_addcmul.h"
#include "llk_sfpu/ckernel_sfpu_atan2.h"
#include "llk_sfpu/ckernel_sfpu_binary.h"
#include "llk_sfpu/ckernel_sfpu_binary_bitwise.h"
#include "llk_sfpu/ckernel_sfpu_binary_comp.h"
#include "llk_sfpu/ckernel_sfpu_binary_fmod.h"
#include "llk_sfpu/ckernel_sfpu_binary_max_min.h"
#include "llk_sfpu/ckernel_sfpu_binary_remainder.h"
#include "llk_sfpu/ckernel_sfpu_binop_with_unary.h"
#include "llk_sfpu/ckernel_sfpu_bitwise_not.h"
#include "llk_sfpu/ckernel_sfpu_cast_fp32_to_fp16a.h"
#include "llk_sfpu/ckernel_sfpu_cbrt.h"
#include "llk_sfpu/ckernel_sfpu_celu.h"
#include "llk_sfpu/ckernel_sfpu_clamp.h"
#ifdef ARCH_BLACKHOLE
#include "llk_sfpu/ckernel_sfpu_clamped_silu_glu.h"
#endif
#include "llk_sfpu/ckernel_sfpu_comp.h"
#include "llk_sfpu/ckernel_sfpu_copy_dest_values.h"
#include "llk_sfpu/ckernel_sfpu_cumprod.h"
#include "llk_sfpu/ckernel_sfpu_cumsum.h"
#include "llk_sfpu/ckernel_sfpu_digamma.h"
#include "llk_sfpu/ckernel_sfpu_div_int32.h"
#include "llk_sfpu/ckernel_sfpu_div_int32_floor.h"
#include "llk_sfpu/ckernel_sfpu_elu.h"
#include "llk_sfpu/ckernel_sfpu_erf.h"
#include "llk_sfpu/ckernel_sfpu_erfc.h"
#include "llk_sfpu/ckernel_sfpu_erfinv.h"
#include "llk_sfpu/ckernel_sfpu_exp.h"
#include "llk_sfpu/ckernel_sfpu_exp2.h"
#include "llk_sfpu/ckernel_sfpu_expm1.h"
#include "llk_sfpu/ckernel_sfpu_expm1_cw.h"
#include "llk_sfpu/ckernel_sfpu_fill.h"
#include "llk_sfpu/ckernel_sfpu_fmod.h"
#include "llk_sfpu/ckernel_sfpu_gcd.h"
#ifdef ARCH_BLACKHOLE
#include "llk_sfpu/ckernel_sfpu_geglu_tanh.h"
#endif
#include "llk_sfpu/ckernel_sfpu_gelu.h"
#include "llk_sfpu/ckernel_sfpu_hardmish.h"
#include "llk_sfpu/ckernel_sfpu_hardshrink.h"
#include "llk_sfpu/ckernel_sfpu_hardtanh.h"
#include "llk_sfpu/ckernel_sfpu_heaviside.h"
#include "llk_sfpu/ckernel_sfpu_i0.h"
#include "llk_sfpu/ckernel_sfpu_i1.h"
#include "llk_sfpu/ckernel_sfpu_identity.h"
#include "llk_sfpu/ckernel_sfpu_isclose.h"
#include "llk_sfpu/ckernel_sfpu_isinf_isnan.h"
#include "llk_sfpu/ckernel_sfpu_lcm.h"
#include "llk_sfpu/ckernel_sfpu_lerp.h"
#include "llk_sfpu/ckernel_sfpu_lgamma.h"
#include "llk_sfpu/ckernel_sfpu_log.h"
#include "llk_sfpu/ckernel_sfpu_log1p.h"
#include "llk_sfpu/ckernel_sfpu_logaddexp.h"
#include "llk_sfpu/ckernel_sfpu_logaddexp2.h"
#include "llk_sfpu/ckernel_sfpu_logical_not.h"
#include "llk_sfpu/ckernel_sfpu_logsigmoid.h"
#include "llk_sfpu/ckernel_sfpu_mac.h"
#include "llk_sfpu/ckernel_sfpu_mask.h"
#include "llk_sfpu/ckernel_sfpu_mish.h"
#ifdef ARCH_BLACKHOLE
#include "llk_sfpu/ckernel_sfpu_moe_gate_sqrt_softplus.h"
#endif
#include "llk_sfpu/ckernel_sfpu_mul_int32.h"
#include "llk_sfpu/ckernel_sfpu_negative.h"
#include "llk_sfpu/ckernel_sfpu_polygamma.h"
#include "llk_sfpu/ckernel_sfpu_quant.h"
#include "llk_sfpu/ckernel_sfpu_rand.h"
#ifdef ARCH_BLACKHOLE
#include "llk_sfpu/ckernel_sfpu_quick_gelu.h"
#endif
#include "llk_sfpu/ckernel_sfpu_rdiv.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"
#include "llk_sfpu/ckernel_sfpu_relu.h"
#include "llk_sfpu/ckernel_sfpu_remainder.h"
#include "llk_sfpu/ckernel_sfpu_rounding_ops.h"
#include "llk_sfpu/ckernel_sfpu_rpow.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt.h"
#include "llk_sfpu/ckernel_sfpu_rsub_int32.h"
#include "llk_sfpu/ckernel_sfpu_selu.h"
#include "llk_sfpu/ckernel_sfpu_shift.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid_appx.h"
#include "llk_sfpu/ckernel_sfpu_sign.h"
#include "llk_sfpu/ckernel_sfpu_signbit.h"
#include "llk_sfpu/ckernel_sfpu_silu.h"
#ifdef ARCH_BLACKHOLE
#include "llk_sfpu/ckernel_sfpu_silu_glu.h"
#include "llk_sfpu/ckernel_sfpu_situ_glu.h"
#endif
#include "llk_sfpu/ckernel_sfpu_snake_beta.h"
#include "llk_sfpu/ckernel_sfpu_softplus.h"
#ifndef SOFTPLUS_TEST_BETA
#define SOFTPLUS_TEST_BETA       0x3f800000u /* beta = 1.0f */
#define SOFTPLUS_TEST_BETA_RECIP 0x3f800000u /* 1/beta = 1.0f */
#endif
#ifndef SOFTPLUS_TEST_THRESHOLD
#define SOFTPLUS_TEST_THRESHOLD 0x41a00000u /* threshold = 20.0f */
#endif
#include "llk_sfpu/ckernel_sfpu_softshrink.h"
#include "llk_sfpu/ckernel_sfpu_softsign.h"
#include "llk_sfpu/ckernel_sfpu_sqrt.h"
#include "llk_sfpu/ckernel_sfpu_sqrt_custom.h"
#include "llk_sfpu/ckernel_sfpu_square.h"
#include "llk_sfpu/ckernel_sfpu_sub_int.h"
#include "llk_sfpu/ckernel_sfpu_tanh.h"
#include "llk_sfpu/ckernel_sfpu_tanh_derivative.h"
#include "llk_sfpu/ckernel_sfpu_tanhshrink.h"
#include "llk_sfpu/ckernel_sfpu_threshold.h"
#include "llk_sfpu/ckernel_sfpu_topk.h"
#include "llk_sfpu/ckernel_sfpu_trigonometry.h"
#include "llk_sfpu/ckernel_sfpu_typecast.h"
#include "llk_sfpu/ckernel_sfpu_unary_comp.h"
#include "llk_sfpu/ckernel_sfpu_unary_max_min.h"
#include "llk_sfpu/ckernel_sfpu_unary_power.h"
#include "llk_sfpu/ckernel_sfpu_unary_shift.h"
#include "llk_sfpu/ckernel_sfpu_where.h"
#include "llk_sfpu/ckernel_sfpu_xielu.h"
#include "sfpu/macro/prelu.h"
#include "sfpu/macro/relu.h"

// rand defaults (as sfpu_operations_quasar.h); RAND_RANGE / RAND_SEED override them, and
// RAND_FROM / RAND_SCALE in sfpu_dispatch_constants.py mirror the interval.
#ifndef RAND_FROM_BITS
#define RAND_FROM_BITS 0x3F800000u // 1.0f
#endif
#ifndef RAND_SCALE_BITS
#define RAND_SCALE_BITS 0x40000000u // 2.0f
#endif
#ifndef RAND_SEED
#define RAND_SEED 0x12345678u
#endif

// SFPU_INPUT_OFFSET: the Dest tile the op reads, relative to the one it writes. Only the llk::sfpu op
// classes take it; the legacy kernels run in place.
#ifndef SFPU_INPUT_OFFSET
#define SFPU_INPUT_OFFSET 0
#endif

// SFPU_SCAN_CHAIN 1: the tiles of a Dest block form one cumsum / cumprod chain (only block tile 0
// runs first = true), as ttnn's accumulation kernel passes first = (row == 0) down a column of tiles.
// SFPU_CUMSUM_COMPENSATED 1: CumsumMode::Compensated (Kahan), which ttnn.cumsum runs for Float32.
#ifndef SFPU_SCAN_CHAIN
#define SFPU_SCAN_CHAIN 0
#endif
#ifndef SFPU_CUMSUM_COMPENSATED
#define SFPU_CUMSUM_COMPENSATED 0
#endif

#ifdef ARCH_BLACKHOLE
// Fused BF16 backward kernels (<op>_bw_tile). Wormhole has its own copies, which no WH fuser
// config reaches, so they are left out of the Wormhole build.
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
#endif

// Test-only SFPU loop/adapter wrappers (calculate_sqrt_custom, calculate_expm1_cw,
// calculate_mask_binary) used by the dispatch below.
#include "sfpu_test_helpers.h"

namespace ckernel::sfpu
{

// exp_with_base's scale, 0.5 (base b = e^0.5). bf16 for the calculate call's SFPMULI
// immediate; the same bits shifted into fp32 for exp_init, which bakes the scale into the
// approximate clamp path's constants. Mirrored as EXP_WITH_BASE_SCALE in
// sfpu_dispatch_constants.py, which the golden reads.
constexpr std::uint32_t EXP_WITH_BASE_SCALE_BF16 = 0x3F00u;
constexpr std::uint32_t EXP_WITH_BASE_SCALE_FP32 = EXP_WITH_BASE_SCALE_BF16 << 16;

// The approximate clamp path of calculate_exponential is hand-unrolled for 8 rows and
// ignores ITERATIONS (tt-llk#1486), so its callers run it per face over all four faces.
constexpr int EXP_APPROX_CLAMP_ITERATIONS = 8;

template <bool APPROXIMATION_MODE, bool IS_FP32_DEST_ACC_EN, int ITERATIONS, bool CLAMP_NEGATIVE, std::uint32_t EXP_BASE_SCALE_FACTOR>
inline __attribute__((always_inline)) void calculate_exponential_const_scale()
{
    calculate_exponential<APPROXIMATION_MODE, IS_FP32_DEST_ACC_EN, true /* SCALE_EN */, ITERATIONS, CLAMP_NEGATIVE>(EXP_BASE_SCALE_FACTOR);
}

} // namespace ckernel::sfpu

namespace test_utils
{
using namespace ckernel;
using namespace ckernel::sfpu;

// lerp kernel selector, set by the LERP_FAST_INTERPOLATE test parameter.
#ifdef LERP_FAST_INTERPOLATE
inline constexpr bool LERP_FAST_INTERPOLATE_SELECTED = true;
#else
inline constexpr bool LERP_FAST_INTERPOLATE_SELECTED = false;
#endif

//
// SFPU typecast dispatch.
//
// Unlike the other unary SFPU operations (which are keyed by a single SfpuType),
// typecast selects one of ~25 `calculate_typecast_*` primitives based on the
// (input, output) DataFormat pair. The two helpers below are a faithful,
// parametrized mirror of the production compute API `typecast_tile<IN, OUT>` /
// `typecast_tile_init<IN, OUT>` (tt_metal/hw/inc/api/compute/eltwise_unary/typecast.h),
// rewritten to take explicit template parameters instead of the ambient
// compute-kernel macros. They call the *exact same* `init_typecast_*` /
// `calculate_typecast_*` LLK primitives through the same SFPU_UNARY_* macros
// production uses. Pairs realised purely by unpacker/packer format conversion
// issue no SFPU call: they simply match no branch in the calculate helper (the
// init helper still falls through to the bare `SFPU_UNARY_INIT(typecast)`).
//
// These are reached through the shared `call_unary_sfpu_operation[_init]`
// dispatch below via `SfpuType::typecast` (with IN/OUT supplied as the trailing
// template parameters). Keep this dispatch in lockstep with typecast.h.
//
template <DataFormat IN, DataFormat OUT, bool APPROX_MODE, bool DST_ACCUM_MODE>
void call_unary_typecast_operation_init()
{
    if constexpr (IN == DataFormat::Float32 && OUT == DataFormat::Float16_b)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_fp32_to_fp16b, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt16 && (OUT == DataFormat::UInt32 || OUT == DataFormat::Int32))
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint16_to_uint32, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_uint16, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int32_to_uint16, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp32, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int32_to_fp32, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint16_to_fp32, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt16 && (OUT == DataFormat::Float16_b || OUT == DataFormat::Bfp8_b || OUT == DataFormat::Bfp4_b))
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint16_to_fp16b, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::Int32 && (OUT == DataFormat::Float16_b || OUT == DataFormat::Bfp8_b || OUT == DataFormat::Bfp4_b))
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int32_to_fp16b, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt32 && (OUT == DataFormat::Float16_b || OUT == DataFormat::Bfp8_b || OUT == DataFormat::Bfp4_b))
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp16b, (APPROX_MODE));
    }
    else if constexpr (
        (IN == DataFormat::Float32 || IN == DataFormat::Float16_b || IN == DataFormat::Bfp8_b || IN == DataFormat::Bfp4_b) && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_fp32_to_uint16, (APPROX_MODE));
    }
    else if constexpr (
        (IN == DataFormat::Float32 || IN == DataFormat::Float16_b || IN == DataFormat::Bfp8_b || IN == DataFormat::Bfp4_b) && OUT == DataFormat::UInt8)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_fp32_to_uint8, (APPROX_MODE));
    }
    else if constexpr ((IN == DataFormat::Int32 || IN == DataFormat::UInt32 || IN == DataFormat::UInt16) && OUT == DataFormat::UInt8)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint_to_uint8, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt8 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp32, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt8 && (OUT == DataFormat::Float16_b || OUT == DataFormat::Bfp8_b || OUT == DataFormat::Bfp4_b))
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp16b, (APPROX_MODE));
    }
    else if constexpr (IN == DataFormat::UInt8 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_uint16, (APPROX_MODE));
    }
    else
    {
        // Pairs handled purely by unpacker/packer (no SFPU math) or that need
        // no per-op programming still issue the bare init so the SFPU is in a
        // defined state, exactly like the production `else` branch.
        SFPU_UNARY_INIT(typecast);
    }
}

template <DstSync DST_SYNC_MODE, bool DST_ACCUM_MODE, DataFormat IN, DataFormat OUT, bool APPROX_MODE, int ITERATIONS = 8>
void call_unary_typecast_operation(std::uint32_t dst_index)
{
    if constexpr (IN == DataFormat::Float16_b && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint16, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::Float16_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint16_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::Float16_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_int32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Float16_b && OUT == DataFormat::Int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_int32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Float32 && OUT == DataFormat::Float16_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Float32 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint16, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint16_to_fp32, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Float32 && OUT == DataFormat::Int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_int32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_int32_to_fp32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Bfp8_b && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint16, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::Bfp8_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint16_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Bfp8_b && OUT == DataFormat::Int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_int32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::Bfp8_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_int32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Float16_b && OUT == DataFormat::UInt32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::Float16_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Float32 && OUT == DataFormat::UInt32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_fp32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Bfp8_b && OUT == DataFormat::UInt32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::Bfp8_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::UInt32)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint16_to_uint32, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::Int32)
    {
        // Calls same kernel as the UInt32 case.
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint16_to_uint32, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_uint16, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_int32_to_uint16, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Bfp4_b && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint16, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt16 && OUT == DataFormat::Bfp4_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint16_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Bfp4_b && OUT == DataFormat::Int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_int32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Int32 && OUT == DataFormat::Bfp4_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_int32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::Bfp4_b && OUT == DataFormat::UInt32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt32 && OUT == DataFormat::Bfp4_b)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (
        (IN == DataFormat::Float32 || IN == DataFormat::Float16_b || IN == DataFormat::Bfp8_b || IN == DataFormat::Bfp4_b) && OUT == DataFormat::UInt8)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_fp32_to_uint8, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr ((IN == DataFormat::Int32 || IN == DataFormat::UInt32 || IN == DataFormat::UInt16) && OUT == DataFormat::UInt8)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint_to_uint8, (APPROX_MODE, ITERATIONS, (IN == DataFormat::UInt16)), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt8 && OUT == DataFormat::Float32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_fp32, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt8 && (OUT == DataFormat::Float16_b || OUT == DataFormat::Bfp8_b || OUT == DataFormat::Bfp4_b))
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_fp16b, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
    else if constexpr (IN == DataFormat::UInt8 && OUT == DataFormat::UInt16)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_typecast_uint32_to_uint16, (APPROX_MODE, ITERATIONS), dst_index, VectorMode::RC);
    }
}

/**
 * Calls only the init portion of a unary SFPU operation.
 * Must be paired with a subsequent call_unary_sfpu_operation() for the calculate step.
 * Delegates to llk_math_eltwise_unary_sfpu_init: the two-arg overload runs
 * _llk_math_eltwise_unary_sfpu_init_ then the per-operation init lambda;
 * the zero-arg overload runs only _llk_math_eltwise_unary_sfpu_init_.
 *
 * Note: `OPERATION` is a template parameter rather than a literal enumerator,
 * so the SFPU_UNARY_INIT* macros (which token-paste `::SfpuType::OP`) cannot be
 * used here — we call `llk_math_eltwise_unary_sfpu_init<OPERATION>(...)`
 * directly, which is exactly what those macros expand to.
 *
 * @tparam OPERATION The SFPU operation type to initialize
 * @tparam APPROX_MODE Whether to use approximation mode for the SFPU operation
 * @tparam is_fp32_dest_acc_en Whether the destination accumulator is in FP32 mode
 * @tparam ITERATIONS Number of SFPU iterations (typically 32 for full tile)
 * @param math_format Math format of the paired call_unary_sfpu_operation(); pass the same value so a
 *        format-selected body runs under its own init
 */
template <
    SfpuType OPERATION,
    bool APPROX_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS,
    bool FAST_MODE          = false,
    bool STABLE_SORT        = false,
    bool CLAMP_NEGATIVE     = false,
    DataFormat TYPECAST_IN  = DataFormat::Invalid,
    DataFormat TYPECAST_OUT = DataFormat::Invalid,
    bool FUSED_SORT         = false>
void call_unary_sfpu_operation_init(std::uint32_t math_format)
{
    // The standalone LLK harness bypasses metal's full-init entry points, so it runs the
    // once-per-kernel SFPU init (SFPU config reg) itself.
    llk_math_sfpu_init_once();

    if constexpr (OPERATION == SfpuType::acosh || OPERATION == SfpuType::asinh)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(init_inverse_hyperbolic<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::atanh)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(init_atanh<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::cosine)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(cosine_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::cumsum)
    {
        // cumsum_tile_init: records the add chain in the replay buffer (Compensated only resets counters).
        llk_math_eltwise_unary_sfpu_init<OPERATION>(SFPU_CUMSUM_COMPENSATED ? cumsum_compensated_init<APPROX_MODE> : cumsum_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::cumprod)
    {
        // cumprod_tile_init: records the multiply chain in the replay buffer.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(cumprod_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::rand)
    {
        // rand_tile_init: seeds the PRNG once, under SfpuType::unused as production does.
        llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(rand_init<APPROX_MODE>, static_cast<std::uint32_t>(RAND_SEED));
    }
    else if constexpr (OPERATION == SfpuType::tan)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(tangent_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::atan)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(atan_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::asin || OPERATION == SfpuType::acos)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION, is_fp32_dest_acc_en>();
    }
    else if constexpr (OPERATION == SfpuType::sinh)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sinh_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::cosh)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(cosh_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::exp2)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(exp2_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::exponential)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(exp_init<APPROX_MODE, 0x3F800000 /* exp_base_scale_factor */, CLAMP_NEGATIVE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::exp_with_base)
    {
        // "exp with base b" = b^x = exp(x * ln b); implemented as the SCALE_EN path
        // of calculate_exponential (multiplies the input by a bf16 scale before exp).
        // The accurate paths apply the scale in the calculate call. The approximate
        // clamp path does not read it there: it bakes the scale into the constants this
        // init programs, so the init carries the same 0.5 -- with 1.0 here it computed
        // exp(x) against an exp(0.5 * x) golden.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(exp_init<APPROX_MODE, EXP_WITH_BASE_SCALE_FP32, CLAMP_NEGATIVE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::erfinv)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(erfinv_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::erf)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(erf_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::erfc)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(erfc_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::expm1)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(expm1_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::cbrt)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(cube_root_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::i1)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(i1_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::signbit)
    {
        // calculate_signbit_int32 and calculate_signbit each run the SFPLOADMACRO program their own init writes.
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            llk_math_eltwise_unary_sfpu_init<OPERATION>(signbit_int32_init);
        }
        else
        {
            llk_math_eltwise_unary_sfpu_init<OPERATION>(signbit_init);
        }
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(lgamma_stirling_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::digamma)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(digamma_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::fmod)
    {
        // divisor = 2.0f, 1/divisor = 0.5f (fixed dispatch constants).
        llk_math_eltwise_unary_sfpu_init<OPERATION>(init_fmod<APPROX_MODE>, 0x40000000u /* 2.0f */, 0x3f000000u /* 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::remainder)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(init_remainder<APPROX_MODE>, 0x40000000u /* 2.0f */, 0x3f000000u /* 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::rpow)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sfpu_binary_pow_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::power)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sfpu_unary_pow_init);
    }
    else if constexpr (OPERATION == SfpuType::unary_max)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(unary_max_min_init<true>);
    }
    else if constexpr (OPERATION == SfpuType::unary_min)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(unary_max_min_init<false>);
    }
    else if constexpr (OPERATION == SfpuType::unary_max_int32)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(unary_max_min_int32_init<true /* IS_MAX_OP */, false /* IS_UNSIGNED */>);
    }
    else if constexpr (OPERATION == SfpuType::unary_min_int32)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(unary_max_min_int32_init<false /* IS_MAX_OP */, false /* IS_UNSIGNED */>);
    }
    else if constexpr (OPERATION == SfpuType::unary_max_uint32)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(unary_max_min_int32_init<true /* IS_MAX_OP */, true /* IS_UNSIGNED */>);
    }
    else if constexpr (OPERATION == SfpuType::unary_min_uint32)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(unary_max_min_int32_init<false /* IS_MAX_OP */, true /* IS_UNSIGNED */>);
    }
    else if constexpr (OPERATION == SfpuType::polygamma)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(polygamma_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::prelu || OPERATION == SfpuType::lrelu)
    {
        llk::sfpu::Prelu::init();
    }
    else if constexpr (OPERATION == SfpuType::relu_max || OPERATION == SfpuType::relu_min)
    {
        llk::sfpu::Relu::init();
    }
    else if constexpr (OPERATION == SfpuType::xielu)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(xielu_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::sigmoid_appx)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sigmoid_appx_init);
    }
    else if constexpr (OPERATION == SfpuType::sigmoid)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sigmoid_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::mish)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(mish_init<APPROX_MODE>);
    }
#ifdef ARCH_BLACKHOLE
    else if constexpr (OPERATION == SfpuType::quick_gelu)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(ckernel::sfpu::quick_gelu_init);
    }
#endif
    else if constexpr (OPERATION == SfpuType::rdiv)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(rdiv_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::gelu)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(gelu_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::gelu_appx)
    {
        // gelu_appx is the LUT branch of calculate_gelu; its init must load the
        // piecewise-linear LReg table, which only gelu_init<APPROXIMATION_MODE=true>
        // does — so force the approx init regardless of the harness APPROX_MODE.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(gelu_init<true, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::gelu_derivative)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(gelu_derivative_polynomial_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::softsign)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(init_softsign<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::gelu_tanh)
    {
        // APPROX_MODE selects gelu_tanh_tile's fast template path.
        if constexpr (APPROX_MODE)
        {
            llk_math_eltwise_unary_sfpu_init<OPERATION>(gelu_tanh_fast_init);
        }
        else
        {
            llk_math_eltwise_unary_sfpu_init<OPERATION>(gelu_tanh_init<is_fp32_dest_acc_en>);
        }
    }
    else if constexpr (OPERATION == SfpuType::hardsigmoid)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(hardsigmoid_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::log || OPERATION == SfpuType::log_with_base)
    {
        // log_init seeds the vConstFloatPrgm0-2 constants calculate_log reads; the
        // fp32/bf16 sets differ by dest-accum mode, so the flag must be forwarded.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(log_init<APPROX_MODE, FAST_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::silu)
    {
        // silu_init routes to sigmoid_init<false>, seeding the reciprocal's
        // vConstFloatPrgm0 that calculate_silu depends on (and, on Blackhole,
        // vConstFloatPrgm1 = 1/ln2 for its exp).
        llk_math_eltwise_unary_sfpu_init<OPERATION>(silu_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::log1p)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(log1p_init<APPROX_MODE, FAST_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::reciprocal)
    {
#ifdef ARCH_WORMHOLE
        constexpr bool round_to_bf16 = !APPROX_MODE && !is_fp32_dest_acc_en;
        llk_math_eltwise_unary_sfpu_init<OPERATION>(recip_init<APPROX_MODE, is_fp32_dest_acc_en, round_to_bf16>);
#else
        llk_math_eltwise_unary_sfpu_init<OPERATION>(recip_init<APPROX_MODE, is_fp32_dest_acc_en>);
#endif
    }
    else if constexpr (OPERATION == SfpuType::rsqrt)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(rsqrt_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::sine)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sine_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::sqrt)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sqrt_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::tanh)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(tanh_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::tanhshrink)
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sfpu::tanhshrink_init<APPROX_MODE, is_fp32_dest_acc_en>);
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative_lut)
    {
        // Legacy LUT tanh': tanh_derivative_init loads a 6-entry piecewise-linear
        // LUT fitted for sech^2 -- slopes into LReg0/1/2, intercepts into LReg4/5/6 --
        // which _calculate_tanh_derivative_ then consumes as 1 - lut(x)^2. It is no
        // longer tanh's own table; the two are fitted separately and free to diverge.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(tanh_derivative_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative)
    {
        // Accurate sech^2: tanh_derivative_sech2_init programs vConstFloatPrgm0..2 with the
        // exp polynomial's C2..C4, which calculate_tanh_derivative_sech2 reads.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(tanh_derivative_sech2_init<APPROX_MODE>);
    }
    else if constexpr (OPERATION == SfpuType::typecast)
    {
        // Typecast selects its concrete init from the (IN, OUT) format pair.
        call_unary_typecast_operation_init<TYPECAST_IN, TYPECAST_OUT, APPROX_MODE, is_fp32_dest_acc_en>();
    }
    else if constexpr (
        OPERATION == SfpuType::floor || OPERATION == SfpuType::ceil || OPERATION == SfpuType::trunc || OPERATION == SfpuType::frac ||
        OPERATION == SfpuType::round || OPERATION == SfpuType::add1 || OPERATION == SfpuType::hardtanh || OPERATION == SfpuType::clamp ||
        OPERATION == SfpuType::identity || OPERATION == SfpuType::cast_fp32_to_fp16a || OPERATION == SfpuType::sqrt_custom || OPERATION == SfpuType::expm1_cw)
    {
        // These ops need only the generic per-op init (SFPU config reg from
        // llk_math_sfpu_init_once() above, plus a dest RWC counter reset), so route them through
        // the bare `unused` init. The reason each op is safe to route this way varies:
        //   - floor/ceil/trunc/frac/round/hardtanh/clamp: their production/metal
        //     <op>_init() genuinely reduces to math::reset_counters, so the bare init here
        //     matches production behavior.
        //   - add1/identity/cast_fp32_to_fp16a/sqrt_custom/expm1_cw: the
        //     OPERATION-keyed bare init has no delegate branch.
        llk_math_eltwise_unary_sfpu_init<SfpuType::unused, is_fp32_dest_acc_en>();
    }
    else if constexpr (
        OPERATION == SfpuType::equal_zero || OPERATION == SfpuType::not_equal_zero || OPERATION == SfpuType::less_than_zero ||
        OPERATION == SfpuType::greater_than_zero || OPERATION == SfpuType::less_than_equal_zero || OPERATION == SfpuType::greater_than_equal_zero)
    {
        // Comparison-to-zero ops pair the generic per-op init with the matching metal
        // *_init from llk_sfpu/ckernel_sfpu_comp.h, mirroring production SFPU_UNARY_INIT
        // (eqz_tile_init -> equal_zero_init, etc.). All six of those *_init are byte-identical
        // (reset the dest RWC counter), so one representative init covers
        // the whole group; OPERATION is still forwarded so the per-op init tag stays correct.
        llk_math_eltwise_unary_sfpu_init<OPERATION>(sfpu::equal_zero_init);
    }
    else if constexpr (
        OPERATION == SfpuType::topk_local_sort || OPERATION == SfpuType::topk_merge || OPERATION == SfpuType::topk_rebuild ||
        OPERATION == SfpuType::topk_defuse)
    {
        // The topk network needs its own init (replay state, dest-index tracking, constants); the
        // fused engine and the defuse sweep need the fused variant.
        if constexpr (FUSED_SORT || OPERATION == SfpuType::topk_defuse)
        {
            _init_topk_fused_();
        }
        else
        {
            _init_topk();
        }
    }
    else
    {
        llk_math_eltwise_unary_sfpu_init<OPERATION, is_fp32_dest_acc_en>();
    }
}

/**
 * Calls functor with the TensorShape an llk::sfpu op class walks for this test's ITERATIONS and vector_mode.
 * A test that covers the whole tile in one call passes DEST_TILE_SIZE_VECTORS iterations, which for an op class is
 * VectorMode::RC at MAX_FACE_VECTORS per face. Any other count is per face and keeps vector_mode.
 *
 * @tparam ITERATIONS Number of SFPU iterations, as passed to call_unary_sfpu_operation()
 * @param vector_mode Faces to walk; ignored when ITERATIONS covers the whole tile
 * @param functor Reads the shape as decltype(shape)::value
 */
template <int ITERATIONS, typename Functor>
inline __attribute__((always_inline)) void with_op_class_shape(const VectorMode vector_mode, Functor&& functor)
{
    constexpr bool WHOLE_TILE         = ITERATIONS == static_cast<int>(llk::sfpu::DEST_TILE_SIZE_VECTORS);
    constexpr int ITERATIONS_PER_FACE = WHOLE_TILE ? static_cast<int>(llk::sfpu::MAX_FACE_VECTORS) : ITERATIONS;
    llk::sfpu::detail::with_legacy_shape<ITERATIONS_PER_FACE>(WHOLE_TILE ? VectorMode::RC : vector_mode, std::forward<Functor>(functor));
}

/**
 * Calls only the calculate portion of a unary SFPU operation.
 * Must be preceded by a call to call_unary_sfpu_operation_init() for the same operation.
 * Delegates to SFPU_UNARY_CALL from llk_math_eltwise_unary_sfpu_macros.h,
 * which runs the ckernel::_sfpu_check_<DST_SYNC_MODE, DST_ACCUM_MODE>
 * dst-bound LLK_ASSERT and then dispatches directly to
 * _llk_math_eltwise_unary_sfpu_params_. Face-looping versus single-call
 * behavior is selected by the explicit vector_mode parameter;
 * the default/non-face mode preserves the existing single-call full-tile behavior.
 *
 * DST_SYNC_MODE and DST_ACCUM_MODE are the first two template parameters, mirroring
 * the convention of the underlying SFPU macros and helpers (SFPU_UNARY_CALL,
 * _sfpu_check_, etc.) where the dst-sync/accum pair always leads. They are
 * forwarded to _sfpu_check_ so the dst-bound LLK_ASSERT is computed against
 * the kernel's actual sync/accumulation mode.
 *
 * @tparam DST_SYNC_MODE Kernel's DstSync mode (drives the dst-bound assert)
 * @tparam DST_ACCUM_MODE Kernel's dest-accumulation flag (drives the dst-bound assert)
 * @tparam OPERATION The SFPU operation type to execute
 * @tparam APPROX_MODE Whether to use approximation mode for the SFPU operation
 * @tparam is_fp32_dest_acc_en Whether the destination accumulator is in FP32 mode
 * @tparam ITERATIONS Number of SFPU iterations (typically 32 for full tile)
 * @param dst_index Destination tile index in the destination register
 * @param math_format Optional math format for operations that need format-specific behavior
 */
template <
    DstSync DST_SYNC_MODE,
    bool DST_ACCUM_MODE,
    SfpuType OPERATION,
    bool APPROX_MODE,
    bool is_fp32_dest_acc_en,
    int ITERATIONS,
    bool FAST_MODE          = false,
    bool STABLE_SORT        = false,
    bool CLAMP_NEGATIVE     = false,
    DataFormat TYPECAST_IN  = DataFormat::Invalid,
    DataFormat TYPECAST_OUT = DataFormat::Invalid,
    bool FUSED_SORT         = false>
void call_unary_sfpu_operation(std::uint32_t dst_index, std::uint32_t math_format = 0, float fill_const_value = 5.0f, VectorMode vector_mode = VectorMode::None)
{
    // Fixed dispatch constants shared with the golden (golden_generators.py:
    // _int_maxmin_scalar / _int_shift_amount). The two sides must move together, so
    // keep them named on both to avoid a silent golden desync.
    constexpr std::uint32_t MAXMIN_SCALAR = 1000u;
    // Shift amount for the unary shift ops. Overridable from params.h via the SFPU_SHIFT_AMOUNT
    // template parameter so the Python side can sweep it; a test that does not set it keeps the
    // original fixed 3. The golden reads the same value through UnarySFPUGolden's shift_amount
    // argument, so the two sides move together.
#ifdef SFPU_SHIFT_AMOUNT
    constexpr std::uint32_t SHIFT_AMOUNT = SFPU_SHIFT_AMOUNT;
#else
    constexpr std::uint32_t SHIFT_AMOUNT = 3u;
#endif
    // Polygamma order n and its scale (-1)^(n+1) * n!, as the fp32 bit patterns ttnn passes to
    // polygamma_tile. Overridable via the SFPU_POLYGAMMA_ORDER template parameter so the Python
    // side can sweep n = 1..11; a test that does not set it keeps trigamma (n = 1, scale = 1).
    // The golden reads the same order through UnarySFPUGolden's polygamma_order argument.
#ifdef SFPU_POLYGAMMA_N_BITS
    constexpr std::uint32_t POLYGAMMA_N_BITS     = SFPU_POLYGAMMA_N_BITS;
    constexpr std::uint32_t POLYGAMMA_SCALE_BITS = SFPU_POLYGAMMA_SCALE_BITS;
#else
    constexpr std::uint32_t POLYGAMMA_N_BITS     = 0x3f800000u; // n = 1.0f
    constexpr std::uint32_t POLYGAMMA_SCALE_BITS = 0x3f800000u; // scale = 1.0f
#endif
    // relu_min's and relu_max's thresholds on an integer format, as the uint32 bits the tile APIs take.
    // Overridable via the SFPU_RELU_MIN_INT_THRESHOLD and SFPU_RELU_MAX_INT_THRESHOLD template
    // parameters, on the same #ifdef arrangement as SHIFT_AMOUNT. A test that does not set them keeps
    // the fixed 5. The golden reads the same values through UnarySFPUGolden's relu_min_int_threshold
    // and relu_max_int_threshold arguments, so the two sides move together.
#ifdef SFPU_RELU_MIN_INT_THRESHOLD
    constexpr std::uint32_t RELU_MIN_INT_THRESHOLD = SFPU_RELU_MIN_INT_THRESHOLD;
#else
    constexpr std::uint32_t RELU_MIN_INT_THRESHOLD = 5u;
#endif
#ifdef SFPU_RELU_MAX_INT_THRESHOLD
    constexpr std::uint32_t RELU_MAX_INT_THRESHOLD = SFPU_RELU_MAX_INT_THRESHOLD;
#else
    constexpr std::uint32_t RELU_MAX_INT_THRESHOLD = 5u;
#endif
    // Integer scalar that unary_eq/unary_ne (Int32) compare against via metal
    // calculate_comp_unary_int. Shared with the golden (golden_generators.py:
    // _unary_comp_int_scalar); the two sides must move together.
    constexpr int UNARY_COMP_INT_SCALAR = 5;
    // Clamp/Hardtanh fp32-encoded bounds. Shared with the golden
    // (sfpu_dispatch_constants.py: CLAMP_MIN / CLAMP_MAX); the two sides must move together.
    constexpr std::uint32_t CLAMP_MIN_FP32 = 0xBF800000u; // -1.0f
    constexpr std::uint32_t CLAMP_MAX_FP32 = 0x3F800000u; //  1.0f

    if constexpr (OPERATION == SfpuType::abs)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_abs, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::abs_int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_abs_int32, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::add1)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_add1, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::cast_fp32_to_fp16a)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cast_fp32_to_fp16a, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::acosh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_acosh, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::asinh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_asinh, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::atanh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_atanh, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::celu)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_celu,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* alpha = 1.0f */,
            0x3f800000u /* 1/alpha = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::cosine)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_cosine, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::cumsum || OPERATION == SfpuType::cumprod)
    {
        // As cumsum_tile / cumprod_tile: one whole-tile column scan (RC_custom); first restarts the
        // carried column values (and, compensated, the carried compensation).
        const bool first = !SFPU_SCAN_CHAIN || dst_index == 0;
        if constexpr (OPERATION == SfpuType::cumprod)
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_cumprod, (APPROX_MODE), dst_index, VectorMode::RC_custom, first);
        }
        else if constexpr (SFPU_CUMSUM_COMPENSATED)
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_cumsum_compensated, (APPROX_MODE, is_fp32_dest_acc_en), dst_index, VectorMode::RC_custom, first);
        }
        else
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_cumsum, (APPROX_MODE), dst_index, VectorMode::RC_custom, first);
        }
    }
    else if constexpr (OPERATION == SfpuType::rand)
    {
        // As rand_tile: per face (RC), overwriting Dest with draws from [from, from + scale].
        static_assert(is_fp32_dest_acc_en, "rand stores fp32 draws and needs a 32-bit Dest, as the rand op configures it");
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            rand,
            (APPROX_MODE),
            dst_index,
            VectorMode::RC,
            static_cast<std::uint32_t>(RAND_FROM_BITS),
            static_cast<std::uint32_t>(RAND_SCALE_BITS));
    }
    else if constexpr (OPERATION == SfpuType::tan)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_tangent, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::atan)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_atan, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::asin)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_asin, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::acos)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_acos, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sinh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sinh, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::cosh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_cosh, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::elu)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_elu,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* alpha = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::exp2)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_exp2, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    // VectorMode::RC: params drives 4 face iterations with 2×SETRWC between each —
    // the lambda processes 8 rows per face, giving 32 total.
    else if constexpr (OPERATION == SfpuType::exponential && APPROX_MODE && CLAMP_NEGATIVE)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_exponential,
            (APPROX_MODE, is_fp32_dest_acc_en, false /* scale_en */, EXP_APPROX_CLAMP_ITERATIONS, CLAMP_NEGATIVE),
            dst_index,
            VectorMode::RC,
            p_sfpu::kCONST_1_FP16B /* exp_base_scale_factor */);
    }
    // Single call (else branch): calculate_exponential handles 8 or 32 iterations internally.
    else if constexpr (OPERATION == SfpuType::exponential)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_exponential,
            (APPROX_MODE, is_fp32_dest_acc_en, false /* scale_en */, ITERATIONS, CLAMP_NEGATIVE),
            dst_index,
            vector_mode,
            p_sfpu::kCONST_1_FP16B /* exp_base_scale_factor */);
    }
    // exp_with_base, approximate clamp path: run as Exp's is, EXP_APPROX_CLAMP_ITERATIONS
    // per face over all four faces. Through one ITERATIONS call it processed 8 of a
    // tile's 32 rows and left the other 24 holding their input. This path takes its scale
    // from exp_init's constants (above), not from the call; the call's is passed only
    // because the adapter's signature carries it.
    else if constexpr (OPERATION == SfpuType::exp_with_base && APPROX_MODE && CLAMP_NEGATIVE)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_exponential_const_scale,
            (APPROX_MODE, is_fp32_dest_acc_en, EXP_APPROX_CLAMP_ITERATIONS, CLAMP_NEGATIVE, EXP_WITH_BASE_SCALE_BF16),
            dst_index,
            VectorMode::RC);
    }
    // exp_with_base = b^x = exp(x * ln b): the only op that drives calculate_exponential
    // with SCALE_EN=true. The bf16 scale EXP_WITH_BASE_SCALE_BF16 == 0.5 selects base
    // b = e^0.5, so the golden is exp(0.5*x); 0.5 is exact in bf16 so no scale-rounding
    // error is added.
    //
    // The bf16-accurate path (_sfpu_exp_21f_bf16_tti_) lowers the scale via TTI_SFPMULI,
    // whose immediate operand must be a compile-time constant. Pass the scale through the
    // test-only adapter's template arguments so SFPU_UNARY_CALL preserves that constness.
    else if constexpr (OPERATION == SfpuType::exp_with_base)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_exponential_const_scale,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS, CLAMP_NEGATIVE, EXP_WITH_BASE_SCALE_BF16),
            dst_index,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::fill)
    {
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                _calculate_fill_int_,
                (APPROX_MODE, ckernel::InstrModLoadStore::INT32, ITERATIONS),
                dst_index,
                vector_mode,
                static_cast<std::uint32_t>(fill_const_value));
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt16))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                _calculate_fill_int_,
                (APPROX_MODE, ckernel::InstrModLoadStore::UINT16, ITERATIONS),
                dst_index,
                vector_mode,
                static_cast<std::uint32_t>(fill_const_value));
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                _calculate_fill_int_,
                (APPROX_MODE, ckernel::InstrModLoadStore::INT32, ITERATIONS),
                dst_index,
                vector_mode,
                static_cast<std::uint32_t>(fill_const_value));
        }
        else
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_fill_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, fill_const_value);
        }
    }
    else if constexpr (OPERATION == SfpuType::gelu)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::gelu_appx)
    {
        // Directly exercise the LUT approximation kernel (the APPROXIMATION_MODE=true
        // branch of calculate_gelu). Requires the LReg table loaded by gelu_init<true>.
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu_appx, (ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::gelu_derivative)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu_derivative_polynomial, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::gelu_tanh)
    {
        // APPROX_MODE selects gelu_tanh_tile's fast template path.
        if constexpr (APPROX_MODE)
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu_tanh_fast, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gelu_tanh, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::hardsigmoid)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_activation, (APPROX_MODE, ckernel::ActivationType::Hardsigmoid, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::log)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_log,
            (APPROX_MODE, FAST_MODE, false /* HAS_BASE_SCALING */, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0u /* log_base_scale_factor */);
    }
    else if constexpr (OPERATION == SfpuType::log_with_base)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_log,
            (APPROX_MODE, FAST_MODE, true /* HAS_BASE_SCALING */, is_fp32_dest_acc_en, ITERATIONS, true /* IS_BASE_TWO */),
            dst_index,
            vector_mode,
            0x3FB8AA3Bu /* 1/ln(2) in fp32 -> log2(x) */);
    }
    else if constexpr (OPERATION == SfpuType::log1p)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_log1p, (APPROX_MODE, FAST_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::negative)
    {
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_negative_int_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_negative_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::reciprocal)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_reciprocal, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::rsqrt)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX_MODE, ITERATIONS, is_fp32_dest_acc_en, FAST_MODE), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::silu)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::tanhshrink)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_tanhshrink, (is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::floor)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_floor_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::round)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_round_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0 /* decimals */);
    }
    else if constexpr (OPERATION == SfpuType::ceil)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_ceil_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::trunc)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_trunc_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::frac)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_frac_, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sine)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sine, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sqrt)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (APPROX_MODE, ITERATIONS, is_fp32_dest_acc_en, FAST_MODE), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::square)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_square, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::signbit)
    {
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_signbit_int32, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_signbit, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::tanh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_tanh, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::threshold)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _calculate_threshold_,
            (APPROX_MODE, ITERATIONS, float),
            dst_index,
            vector_mode,
            5.0f /* threshold_value */,
            10.0f /* replacement_value */);
    }
    else if constexpr (OPERATION == SfpuType::topk_local_sort)
    {
        if constexpr (FUSED_SORT)
        {
            // A real kernel fuses each freshly loaded pair of tiles right before their local sort,
            // so the fused local-sort row includes the fuse sweep and the re-record it forces.
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _topk_fuse_tile_, (true /* largest */), dst_index, vector_mode);
        }
        if constexpr (STABLE_SORT && is_fp32_dest_acc_en && !TOPK_UINT16_IN_FP32_DEST)
        {
            SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, _topk_canonicalize_negzero_value_tiles_, dst_index, vector_mode);
        }
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _bitonic_topk_phases_steps,
            (APPROX_MODE, is_fp32_dest_acc_en, STABLE_SORT, FUSED_SORT, false /* RANK_STAMPED */, TopkTieOrder::Ascending),
            dst_index,
            vector_mode,
            0 /* idir */,
            5 /* i_end_phase */,
            0 /* i_start_phase */,
            10 /* i_end_step */,
            0 /* i_start_step */);
    }
    else if constexpr (OPERATION == SfpuType::topk_defuse)
    {
        // Runs once per output tile at the end of a fused sort; timed on its own.
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _topk_defuse_tile_,
            (true /* largest */, 9u /* TOPK_SFPSTORE_MODE_PACK_UINT16 */),
            dst_index,
            vector_mode,
            1 /* num_tiles */);
    }
    else if constexpr (OPERATION == SfpuType::topk_merge)
    {
        // _bitonic_topk_merge is <APPROXIMATION_MODE, is_fp32_dest_acc_en, top_min, STABLE_SORT>:
        // the sort direction (top_min/idir) is the 3rd template parameter, so it must be bound
        // explicitly (false, matching the idir=0 used by the sibling topk calls here) for
        // STABLE_SORT to land in the 4th slot instead of silently binding to the direction.
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _bitonic_topk_merge,
            (APPROX_MODE, is_fp32_dest_acc_en, false /* top_min (idir) */, STABLE_SORT, FUSED_SORT, false /* RANK_STAMPED */, TopkTieOrder::Ascending),
            dst_index,
            vector_mode,
            5 /* m_iter */,
            10 /* k */);
    }
    else if constexpr (OPERATION == SfpuType::topk_rebuild)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _bitonic_topk_rebuild,
            (APPROX_MODE, is_fp32_dest_acc_en, STABLE_SORT, FUSED_SORT, false /* RANK_STAMPED */, TopkTieOrder::Ascending),
            dst_index,
            vector_mode,
            false /* idir */,
            5 /* m_iter */,
            10 /* k */,
            3 /* logk */,
            0 /* skip_second */);
    }
    else if constexpr (OPERATION == SfpuType::relu_max)
    {
        // The threshold as fp32 bits, which is the encoding relu_max_tile takes (relu6 passes
        // 0x40c00000u). Overridable through the SFPU_RELU_MAX_THRESHOLD template parameter, on
        // the same #ifdef arrangement as SFPU_RELU_MIN_INT_THRESHOLD, so the relu_max threshold
        // sweep can drive relu6's 6.0, a zero and a negative threshold. A test that does not set
        // it keeps the fixed 5.0; the golden reads the same value through UnarySFPUGolden's
        // relu_max_threshold argument, so the two sides move together.
#ifdef SFPU_RELU_MAX_THRESHOLD
        constexpr std::uint32_t RELU_MAX_THRESHOLD_BITS = SFPU_RELU_MAX_THRESHOLD;
#else
        constexpr std::uint32_t RELU_MAX_THRESHOLD_BITS = 0x40A00000u; // 5.0f
#endif
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                relu_clamp_int,
                (APPROX_MODE, false /* IS_LOWER_BOUND */, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MAX_INT_THRESHOLD);
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                relu_clamp_uint,
                (APPROX_MODE, false /* IS_LOWER_BOUND */, DataFormat::UInt32, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MAX_INT_THRESHOLD);
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt16))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                relu_clamp_uint,
                (APPROX_MODE, false /* IS_LOWER_BOUND */, DataFormat::UInt16, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MAX_INT_THRESHOLD);
        }
        else
        {
            with_op_class_shape<ITERATIONS>(
                vector_mode,
                [&](auto shape) __attribute__((always_inline))
                {
                    llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Max, DataFormat::Float32, DST_SYNC_MODE, decltype(shape)::value>(
                        dst_index, dst_index + SFPU_INPUT_OFFSET, RELU_MAX_THRESHOLD_BITS);
                });
        }
    }
    else if constexpr (OPERATION == SfpuType::relu_min)
    {
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            // A zero threshold is relu_tile_int32, which has a kernel of its own.
            if constexpr (RELU_MIN_INT_THRESHOLD == 0)
            {
                SFPU_UNARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    _relu_min_,
                    (sfpi::vInt, APPROX_MODE, ITERATIONS, std::uint32_t),
                    dst_index,
                    vector_mode,
                    RELU_MIN_INT_THRESHOLD);
            }
            else
            {
                SFPU_UNARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    relu_clamp_int,
                    (APPROX_MODE, true /* IS_LOWER_BOUND */, ITERATIONS),
                    dst_index,
                    vector_mode,
                    RELU_MIN_INT_THRESHOLD);
            }
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                relu_clamp_uint,
                (APPROX_MODE, true /* IS_LOWER_BOUND */, DataFormat::UInt32, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MIN_INT_THRESHOLD);
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt16))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                relu_clamp_uint,
                (APPROX_MODE, true /* IS_LOWER_BOUND */, DataFormat::UInt16, ITERATIONS),
                dst_index,
                vector_mode,
                RELU_MIN_INT_THRESHOLD);
        }
        else
        {
            // As SFPU_RELU_MAX_THRESHOLD, for relu_min; a zero threshold is relu_tile.
#ifdef SFPU_RELU_MIN_THRESHOLD
            constexpr std::uint32_t RELU_MIN_THRESHOLD_BITS = SFPU_RELU_MIN_THRESHOLD;
#else
            constexpr std::uint32_t RELU_MIN_THRESHOLD_BITS = 0x40A00000u; // 5.0f
#endif
            with_op_class_shape<ITERATIONS>(
                vector_mode,
                [&](auto shape) __attribute__((always_inline))
                {
                    llk::sfpu::Relu::execute<llk::sfpu::ReluMode::Min, DataFormat::Float32, DST_SYNC_MODE, decltype(shape)::value>(
                        dst_index, dst_index + SFPU_INPUT_OFFSET, RELU_MIN_THRESHOLD_BITS);
                });
        }
    }
    else if constexpr (OPERATION == SfpuType::add_int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_add_int32, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 5u /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::sub_int32)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sub_int32, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 5u /* scalar */);
    }
    else if constexpr (OPERATION == SfpuType::bitwise_not)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_bitwise_not, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::logical_not_unary)
    {
        // logical_not(x) = (x == 0) ? 1 : 0. Select the layout from the runtime input format,
        if (math_format == ckernel::to_underlying(DataFormat::UInt16))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_logical_not, (APPROX_MODE, ckernel::InstrModLoadStore::UINT16, ITERATIONS), dst_index, vector_mode);
        }
        else if (math_format == ckernel::to_underlying(DataFormat::Int32) || math_format == ckernel::to_underlying(DataFormat::UInt32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_logical_not, (APPROX_MODE, ckernel::InstrModLoadStore::INT32, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_logical_not, (APPROX_MODE, ckernel::InstrModLoadStore::DEFAULT, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::heaviside)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_heaviside, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::softshrink)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_softshrink, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* lambda = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::softsign)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_softsign, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sigmoid)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::mish)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_mish, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::selu)
    {
        // selu constants passed as fp32 bit patterns: scale ~= 1.0507, alpha ~= 1.6733.
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_selu,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f867d5fu /* scale */,
            0x3fd62d7du /* alpha */);
    }
    else if constexpr (OPERATION == SfpuType::i0)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_i0, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
#ifdef ARCH_BLACKHOLE
    else if constexpr (OPERATION == SfpuType::quick_gelu)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_quick_gelu, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
#endif
    else if constexpr (OPERATION == SfpuType::rdiv)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_rdiv,
            (APPROX_MODE, is_fp32_dest_acc_en, ckernel::RoundingMode::None, ITERATIONS),
            dst_index,
            vector_mode,
            0x40000000u /* value = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::clamp)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_clamp, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, CLAMP_MIN_FP32, CLAMP_MAX_FP32);
    }
    else if constexpr (OPERATION == SfpuType::hardtanh)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_hardtanh, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, CLAMP_MIN_FP32, CLAMP_MAX_FP32);
    }
    else if constexpr (
        OPERATION == SfpuType::equal_zero || OPERATION == SfpuType::not_equal_zero || OPERATION == SfpuType::less_than_zero ||
        OPERATION == SfpuType::greater_than_zero || OPERATION == SfpuType::less_than_equal_zero || OPERATION == SfpuType::greater_than_equal_zero)
    {
        // Comparison-to-zero. The production comp.h API selects a format-specific
        // metal kernel by the input data type (eqz_tile / eqz_tile_int32 /
        // eqz_tile_uint16 / eqz_tile_uint32 ...); mirror that dispatch here so the
        // tt-llk harness exercises the same metal functions in
        // llk_sfpu/ckernel_sfpu_comp.h. The input format arrives as the runtime
        // math_format (see the fill/add_int branches for the same pattern).
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_comp_int, (APPROX_MODE, OPERATION, ITERATIONS), dst_index, vector_mode);
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt16))
        {
            // uint16 comparison is only defined for eqz/nez (metal static_asserts this).
            if constexpr (OPERATION == SfpuType::equal_zero || OPERATION == SfpuType::not_equal_zero)
            {
                SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_comp_uint16, (APPROX_MODE, OPERATION, ITERATIONS), dst_index, vector_mode);
            }
        }
        else if (math_format == ckernel::to_underlying(DataFormat::UInt32))
        {
            // uint32 comparison is only defined for eqz/nez (dedicated metal kernels).
            if constexpr (OPERATION == SfpuType::equal_zero)
            {
                SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_eqz_uint32, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
            }
            else if constexpr (OPERATION == SfpuType::not_equal_zero)
            {
                SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_nez_uint32, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
            }
        }
        else
        {
            // Float (bf16 / fp32 / bfp8) comparison-to-zero: NaN-aware metal calculate_comp.
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_comp, (APPROX_MODE, OPERATION, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (
        OPERATION == SfpuType::isinf || OPERATION == SfpuType::isposinf || OPERATION == SfpuType::isneginf || OPERATION == SfpuType::isnan ||
        OPERATION == SfpuType::isfinite)
    {
        // Predicate ops: write 1.0f where the (isinf/isposinf/isneginf/isnan/isfinite)
        // test holds, else 0.0f. The concrete predicate is selected by OPERATION.
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_sfpu_isinf_isnan_, (OPERATION, APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::erfinv)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_erfinv, (APPROX_MODE), dst_index, VectorMode::RC);
    }
    else if constexpr (OPERATION == SfpuType::erf)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_erf, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::erfc)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_erfc, (ITERATIONS, DST_ACCUM_MODE), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::expm1)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_expm1, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::cbrt)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_cube_root, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::i1)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_i1, (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sign)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sign, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0u /* exponent_size_8 */);
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_tanh_derivative_sech2, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::tanh_derivative_lut)
    {
        // Legacy primitive: computes 1 - tanh(x)^2 with tanh from the LUT
        // (WITH_PRECOMPUTED_TANH = 0). Distinct from the accurate sech2 variant above.
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_tanh_derivative_, (APPROX_MODE, 0, ITERATIONS), dst_index, vector_mode, ITERATIONS);
    }
    else if constexpr (OPERATION == SfpuType::hardmish)
    {
        if (math_format == ckernel::to_underlying(DataFormat::Float16))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, hardmish, (APPROX_MODE, is_fp32_dest_acc_en, DataFormat::Float16, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, hardmish, (APPROX_MODE, is_fp32_dest_acc_en, DataFormat::Float16_b, ITERATIONS), dst_index, vector_mode);
        }
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_lgamma_stirling, (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::digamma)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_digamma, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::identity)
    {
#ifdef ARCH_BLACKHOLE
        // No runtime format dispatch: it costs ~3 cycles per call in the perf loop.
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_identity, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
#else
        // Integer Dest takes the bit-exact vUInt copy, as the compute API's identity_tile_uint32 does.
        if (math_format == ckernel::to_underlying(DataFormat::Int32) || math_format == ckernel::to_underlying(DataFormat::UInt32))
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_identity_uint, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
        }
        else
        {
            SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_identity, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
        }
#endif
    }
    else if constexpr (OPERATION == SfpuType::prelu || OPERATION == SfpuType::lrelu)
    {
        // leaky_relu_tile runs on the Prelu op class.
        constexpr std::uint32_t slope = OPERATION == SfpuType::prelu ? 0x3e800000u /* 0.25f */ : 0x3dcccccdu /* 0.1f */;
        with_op_class_shape<ITERATIONS>(
            vector_mode,
            [&](auto shape) __attribute__((always_inline))
            { llk::sfpu::Prelu::execute<DST_SYNC_MODE, decltype(shape)::value>(dst_index, dst_index + SFPU_INPUT_OFFSET, slope); });
    }
    else if constexpr (OPERATION == SfpuType::rpow)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_rpow,
            (APPROX_MODE, ITERATIONS, is_fp32_dest_acc_en),
            dst_index,
            vector_mode,
            0x40000000u /* base = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::power)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_power,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x40000000u /* exponent = 2.0f */);
    }
    else if constexpr (OPERATION == SfpuType::fmod)
    {
        // calculate_fmod() takes no runtime args: it reads vConstFloatPrgm0/1 programmed by
        // init_fmod() (see call_unary_sfpu_operation_init above), so no value/recip is passed.
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_fmod, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::remainder)
    {
        // Unlike calculate_fmod, calculate_remainder() takes no runtime args: it reads vConstFloatPrgm0/1 programmed
        // by init_remainder() (see call_unary_sfpu_operation_init above), so the call must not pass value/recip.
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_remainder, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::unary_gt)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_gt, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_ne)
    {
        // Int32 input compares against the integer scalar via metal calculate_comp_unary_int
        // (== production unary_ne_tile_int32); float input keeps the fp32 0.5 threshold path.
        // UNARY_COMP_INT_SCALAR is shared with the golden (golden_generators.py:
        // _unary_comp_int_scalar) — keep the two in sync.
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_comp_unary_int,
                (APPROX_MODE, SfpuType::unary_ne, ITERATIONS),
                dst_index,
                vector_mode,
                UNARY_COMP_INT_SCALAR);
        }
        else
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_ne, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
        }
    }
    else if constexpr (OPERATION == SfpuType::unary_eq)
    {
        if (math_format == ckernel::to_underlying(DataFormat::Int32))
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_comp_unary_int,
                (APPROX_MODE, SfpuType::unary_eq, ITERATIONS),
                dst_index,
                vector_mode,
                UNARY_COMP_INT_SCALAR);
        }
        else
        {
            SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_eq, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
        }
    }
    else if constexpr (OPERATION == SfpuType::unary_lt)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_lt, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_ge)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_ge, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_le)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_le, (APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0x3f000000u /* value = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_max)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_max_min, (true, APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0u /* value = 0.0f */);
    }
    else if constexpr (OPERATION == SfpuType::unary_min)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_unary_max_min, (false, APPROX_MODE, ITERATIONS), dst_index, vector_mode, 0u /* value = 0.0f */);
    }
    // Integer unary max/min against a fixed scalar (1000). IS_UNSIGNED selects the
    // uint32 vs int32 SFPSWAP handling. The golden compares against the same 1000.
    else if constexpr (OPERATION == SfpuType::unary_max_int32)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (true /* IS_MAX_OP */, false /* IS_UNSIGNED */, APPROX_MODE, ITERATIONS),
            dst_index,
            vector_mode,
            MAXMIN_SCALAR);
    }
    else if constexpr (OPERATION == SfpuType::unary_min_int32)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (false /* IS_MAX_OP */, false /* IS_UNSIGNED */, APPROX_MODE, ITERATIONS),
            dst_index,
            vector_mode,
            MAXMIN_SCALAR);
    }
    else if constexpr (OPERATION == SfpuType::unary_max_uint32)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (true /* IS_MAX_OP */, true /* IS_UNSIGNED */, APPROX_MODE, ITERATIONS),
            dst_index,
            vector_mode,
            MAXMIN_SCALAR);
    }
    else if constexpr (OPERATION == SfpuType::unary_min_uint32)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_unary_max_min_int32,
            (false /* IS_MAX_OP */, true /* IS_UNSIGNED */, APPROX_MODE, ITERATIONS),
            dst_index,
            vector_mode,
            MAXMIN_SCALAR);
    }
    // Unary shift by a fixed immediate (SHIFT_AMOUNT bits). Integer-only kernels run
    // exclusively on the Int32 path here: the only wiring (test_eltwise_unary_sfpu_int)
    // drives shifts as Int32, and the golden (_left_shift/_right_shift) does unbounded
    // Python integer shifts with no 16-bit masking. UInt16/UInt32 shift branches were
    // dropped as dead+untested; re-add them together with a masked golden if needed.
    else if constexpr (OPERATION == SfpuType::left_shift)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_left_shift, (APPROX_MODE, DataFormat::Int32, ITERATIONS), dst_index, vector_mode, SHIFT_AMOUNT);
    }
    else if constexpr (OPERATION == SfpuType::right_shift)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_right_shift, (APPROX_MODE, DataFormat::Int32, ITERATIONS), dst_index, vector_mode, SHIFT_AMOUNT);
    }
    else if constexpr (OPERATION == SfpuType::polygamma)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_polygamma,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            POLYGAMMA_N_BITS,
            POLYGAMMA_SCALE_BITS);
    }
    else if constexpr (OPERATION == SfpuType::xielu)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_xielu,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            0x3f800000u /* alpha_p = 1.0f */,
            0x3f800000u /* alpha_n = 1.0f */);
    }
    else if constexpr (OPERATION == SfpuType::hardshrink)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_hardshrink,
            (APPROX_MODE, ITERATIONS, DST_ACCUM_MODE),
            dst_index,
            vector_mode,
            0x3f000000u /* lambda = 0.5f */);
    }
    else if constexpr (OPERATION == SfpuType::softplus)
    {
        SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_softplus,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index,
            vector_mode,
            SOFTPLUS_TEST_BETA,
            SOFTPLUS_TEST_BETA_RECIP,
            SOFTPLUS_TEST_THRESHOLD);
    }
    else if constexpr (OPERATION == SfpuType::sigmoid_appx)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid_appx, (ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::sqrt_custom)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt_custom, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::expm1_cw)
    {
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_expm1_cw, (APPROX_MODE, ITERATIONS), dst_index, vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::typecast)
    {
        call_unary_typecast_operation<DST_SYNC_MODE, DST_ACCUM_MODE, TYPECAST_IN, TYPECAST_OUT, APPROX_MODE, ITERATIONS>(dst_index);
    }
    else
    {
        LLK_ASSERT(false, "Unsupported operation");
    }
}

// The 8-bit quantization.h entry points. Production instantiates all eight only with
// SIGN_MAGNITUDE_FORMAT = false, and the harness rejects true for all of them to match. For
// REQUANT_INT8_IN / REQUANT_INT8_IN_UINT8_OUT it would also break: requant_init<INT8_INPUT = true>
// with SIGN_MAGNITUDE_FORMAT = true records fewer instructions than the replay it opens.
constexpr bool is_quant_byte_binop(const BinaryOp op)
{
    return op == BinaryOp::QUANT_UINT8 || op == BinaryOp::QUANT_INT8 || op == BinaryOp::REQUANT_UINT8 || op == BinaryOp::REQUANT_INT8 ||
           op == BinaryOp::REQUANT_INT8_IN || op == BinaryOp::REQUANT_INT8_IN_UINT8_OUT || op == BinaryOp::REQUANT_INT8_IN_INT8_OUT ||
           op == BinaryOp::DEQUANT_INT8;
}

#ifdef ARCH_BLACKHOLE
constexpr bool is_bw_bf16_binop(const BinaryOp op)
{
#define SFPU_BW_BF16_MATCH(ENUM, NAME) op == BinaryOp::ENUM ||
    return SFPU_BW_BF16_OPS(SFPU_BW_BF16_MATCH) false;
#undef SFPU_BW_BF16_MATCH
}
#endif

/**
 * Calls only the init portion of a binary SFPU operation.
 * Must be paired with a subsequent call_binary_sfpu_operation() for the calculate step.
 * Uses SFPU_BINARY_INIT* macros from llk_math_eltwise_binary_sfpu_macros.h, which
 * wrap `ckernel::llk_math_eltwise_binary_sfpu_init<::SfpuType::OP>(...)`.
 *
 * DST_ACCUM_MODE (is_fp32_dest_acc_en) must match the value passed to the paired
 * call_binary_sfpu_operation(): ops such as atan2 load an fp32- vs bf16-specific
 * reciprocal polynomial at init time that the calculate step then relies on.
 *
 * SIGN_MAGNITUDE_FORMAT and zero_point are quant-family only (QUANT, REQUANT,
 * DEQUANT). SIGN_MAGNITUDE_FORMAT must match the paired calculate call. zero_point
 * is the fp32 bit pattern of the zero point: +zp for QUANT and REQUANT, -zp for
 * DEQUANT. out_zero_point is the fp32 bit pattern of requant's output zero point.
 */
template <bool APPROXIMATION_MODE, bool DST_ACCUM_MODE, BinaryOp BINOP, int ITERATIONS = 32, std::uint32_t MATH_FORMAT = 0, bool SIGN_MAGNITUDE_FORMAT = false>
void call_binary_sfpu_operation_init([[maybe_unused]] std::uint32_t zero_point = 0, [[maybe_unused]] std::uint32_t out_zero_point = 0)
{
    static_assert(!(is_quant_byte_binop(BINOP) && SIGN_MAGNITUDE_FORMAT), "The 8-bit quant entry points run with SIGN_MAGNITUDE_FORMAT = false");
    if constexpr (
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::MUL || BINOP == BinaryOp::DIV || BINOP == BinaryOp::RSUB ||
        BINOP == BinaryOp::XLOGY || BINOP == BinaryOp::NEXTAFTER || BINOP == BinaryOp::NEXTAFTER_BF16)
    {
        // BinaryOps without a dedicated SfpuType use the baseline binary init
        // (config reg + counter reset).
        SFPU_BINARY_INIT_FN(add1, sfpu_binary_init, (APPROXIMATION_MODE, BINOP));
    }
    else if constexpr (BINOP == BinaryOp::POW)
    {
        // The init power_binary_tile_init() runs: the log2/exp2 constants calculate_sfpu_binary_pow reads.
        SFPU_BINARY_INIT_FN(power, sfpu_binary_pow_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::ADD_TOP_ROW)
    {
        SFPU_BINARY_INIT_FN_NO_ARGS(add1, init_add_top_row);
    }
    else if constexpr (BINOP == BinaryOp::RSHFT || BINOP == BinaryOp::LOGICAL_RSHFT)
    {
        SFPU_BINARY_INIT(right_shift);
    }
    else if constexpr (BINOP == BinaryOp::LSHFT)
    {
        SFPU_BINARY_INIT(left_shift);
    }
    else if constexpr (
        BINOP == BinaryOp::LT || BINOP == BinaryOp::GT || BINOP == BinaryOp::LE || BINOP == BinaryOp::GE || BINOP == BinaryOp::EQ || BINOP == BinaryOp::NE)
    {
        SFPU_BINARY_INIT(lt);
    }
    else if constexpr (BINOP == BinaryOp::MAX)
    {
        // binary_max_min uses SFPLOADMACRO templates programmed by its init. Mirrors binary_max_tile_init.
        SFPU_BINARY_INIT_FN(max, binary_max_min_init, (true /* IS_MAX */));
    }
    else if constexpr (BINOP == BinaryOp::MIN)
    {
        // See MAX above: the min SfpuType drives the required address-mod setup.
        SFPU_BINARY_INIT_FN(min, binary_max_min_init, (false /* IS_MAX */));
    }
    else if constexpr (BINOP == BinaryOp::FMOD)
    {
        // fmod uses the reciprocal path; init loads the reciprocal polynomial.
        SFPU_BINARY_INIT_FN(add1, fmod_binary_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::LOGADDEXP)
    {
        // logaddexp's log1p reads its polynomial coefficients from the program
        // constant registers; the coefficient set differs by destination precision,
        // so the init is templated on DST_ACCUM_MODE. Baseline (add1) init, like
        // fmod/remainder. Mirrors logaddexp_binary_tile_init().
        SFPU_BINARY_INIT_FN(add1, sfpu::calculate_sfpu_logaddexp_init, (DST_ACCUM_MODE));
    }
    else if constexpr (BINOP == BinaryOp::LOGADDEXP2)
    {
        // Same shape as logaddexp: log1p's coefficients live in the program constant
        // registers and differ by destination precision. The base-2 conversion is in the
        // kernel, not here, so this loads exactly the constants log1p expects.
        SFPU_BINARY_INIT_FN(add1, sfpu::calculate_sfpu_logaddexp2_init, (DST_ACCUM_MODE));
    }
    else if constexpr (BINOP == BinaryOp::REMAINDER)
    {
        // remainder_binary_init loads the reciprocal polynomial (Wormhole) or
        // vConstFloatPrgm0 (Blackhole); dest-acc mode is not a parameter.
        SFPU_BINARY_INIT_FN(add1, remainder_binary_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::DIV_INT32)
    {
        // Truncating int32 division writes an int32 quotient (calculate_div_int32_trunc),
        // so it needs the reciprocal-polynomial constants from div_trunc_init (shared with
        // DIV_INT32_FLOOR) rather than div_init's sfpu_reciprocal_init.
        SFPU_BINARY_INIT_FN(add1, div_trunc_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::DIV_INT32_FLOOR)
    {
        SFPU_BINARY_INIT_FN(add1, div_floor_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::ISCLOSE || BINOP == BinaryOp::ISCLOSE_EQNAN)
    {
        // isclose_init programs vConstIntPrgm0 = 0x7FFFFFFF, the sign-clear mask the kernel reads
        // for both the Inf/NaN classification and |b| in the tolerance. Mirrors
        // isclose_binary_tile_init.
        SFPU_BINARY_INIT_FN_NO_ARGS(isclose, isclose_init);
    }
    else if constexpr (BINOP == BinaryOp::GCD)
    {
        // gcd_init records the per-iteration REPLAY buffer used by the binary-GCD loop.
        SFPU_BINARY_INIT_FN_NO_ARGS(add1, sfpu::calculate_sfpu_gcd_init);
    }
#ifdef ARCH_BLACKHOLE
    else if constexpr (BINOP == BinaryOp::GEGLU_TANH)
    {
        SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::geglu_tanh_init);
    }
    else if constexpr (is_bw_bf16_binop(BINOP))
    {
        // The Compute API's <op>_bw_tile_init.
        SFPU_UNARY_INIT(unused);
        if constexpr (BINOP == BinaryOp::ERF_BW)
        {
            init_erf_bw_bf16();
        }
    }
#endif
    else if constexpr (BINOP == BinaryOp::LCM)
    {
        // lcm_init records the binary-GCD REPLAY buffer (shared with gcd) and loads
        // the reciprocal-polynomial constants used to divide by gcd(a, b).
        SFPU_BINARY_INIT_FN_NO_ARGS(lcm, sfpu::calculate_sfpu_lcm_init);
    }
    else if constexpr (BINOP == BinaryOp::ATAN2)
    {
        // atan2 has no dedicated SfpuType, so use the baseline add1 init. Its init
        // just loads the reciprocal polynomial; the is_fp32_dest_acc_en variant selects
        // the fp32 vs bf16 reciprocal (matching the minimax branch in the kernel), so it
        // must match DST_ACCUM_MODE used by the paired call_binary_sfpu_operation().
        SFPU_BINARY_INIT_FN(add1, sfpu::calculate_sfpu_atan2_init, (APPROXIMATION_MODE, DST_ACCUM_MODE));
    }
    else if constexpr (BINOP == BinaryOp::MUL_INT32)
    {
        // The init loads the 11-bit chunk masks
        // and the 2**23 fp32-to-int bias constants into vConst registers.
        SFPU_BINARY_INIT_FN(mul_int32, sfpu::mul_int32_init, (APPROXIMATION_MODE));
    }
    // Integer relational eq/ne: no extra init function.
    else if constexpr (BINOP == BinaryOp::EQ_INT)
    {
        SFPU_BINARY_INIT(eq_int);
    }
    else if constexpr (BINOP == BinaryOp::NE_INT)
    {
        SFPU_BINARY_INIT(ne_int);
    }
    // Integer max/min: binary_max_min_int32_init programs the SFPLOADMACRO templates
    // keyed on the matching {max,min}_{int32,uint32} SfpuType.
    else if constexpr (BINOP == BinaryOp::MAX_INT32)
    {
        SFPU_BINARY_INIT_FN(max_int32, binary_max_min_int32_init, (true /* IS_MAX */, false /* IS_UNSIGNED */));
    }
    else if constexpr (BINOP == BinaryOp::MIN_INT32)
    {
        SFPU_BINARY_INIT_FN(min_int32, binary_max_min_int32_init, (false /* IS_MAX */, false /* IS_UNSIGNED */));
    }
    else if constexpr (BINOP == BinaryOp::MAX_UINT32)
    {
        SFPU_BINARY_INIT_FN(max_uint32, binary_max_min_int32_init, (true /* IS_MAX */, true /* IS_UNSIGNED */));
    }
    else if constexpr (BINOP == BinaryOp::MIN_UINT32)
    {
        SFPU_BINARY_INIT_FN(min_uint32, binary_max_min_int32_init, (false /* IS_MAX */, true /* IS_UNSIGNED */));
    }
    // Integer remainder / fmod: init loads the reciprocal-polynomial constants used by
    // the internal 32-bit remainder kernel (shared uint path).
    else if constexpr (BINOP == BinaryOp::REMAINDER_INT32)
    {
        SFPU_BINARY_INIT_FN(remainder_int32, remainder_int32_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::REMAINDER_UINT32)
    {
        SFPU_BINARY_INIT_FN(remainder_uint32, remainder_uint32_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::FMOD_INT32)
    {
        SFPU_BINARY_INIT_FN(fmod_int32, fmod_int32_init, (APPROXIMATION_MODE));
    }
    else if constexpr (BINOP == BinaryOp::QUANT)
    {
        // Blackhole rejects SIGN_MAGNITUDE_FORMAT here; Wormhole only uses it for the load/store mode.
        SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT), zero_point);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT)
    {
        // Pass both: the macro calls requant_init through a function reference, which ignores default arguments.
        SFPU_BINARY_INIT_FN_ARGS(requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT), zero_point, out_zero_point);
    }
    else if constexpr (BINOP == BinaryOp::DEQUANT)
    {
        // dequant_tile_init. The caller passes the bits of -zero_point.
        SFPU_BINARY_INIT_FN_ARGS(dequant_int32, sfpu::dequant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT), zero_point);
    }
    // The 8-bit quant entry points, each named after its quantization.h *_tile_init wrapper.
    else if constexpr (BINOP == BinaryOp::QUANT_UINT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::UInt8), zero_point);
    }
    else if constexpr (BINOP == BinaryOp::QUANT_INT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int8), zero_point);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_UINT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::UInt8), zero_point, out_zero_point);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int8), zero_point, out_zero_point);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8_IN)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int32, true /*INT8_INPUT*/), zero_point, out_zero_point);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8_IN_UINT8_OUT)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::UInt8, true /*INT8_INPUT*/), zero_point, out_zero_point);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8_IN_INT8_OUT)
    {
        SFPU_BINARY_INIT_FN_ARGS(
            requant_int32, sfpu::requant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, DataFormat::Int8, true /*INT8_INPUT*/), zero_point, out_zero_point);
    }
    else if constexpr (BINOP == BinaryOp::DEQUANT_INT8)
    {
        SFPU_BINARY_INIT_FN_ARGS(dequant_int32, sfpu::dequant_init, (APPROXIMATION_MODE, SIGN_MAGNITUDE_FORMAT, true /*INT8_INPUT*/), zero_point);
    }
    else if constexpr (BINOP == BinaryOp::COPY_DEST)
    {
        // copy_dest_value_init is empty. The baseline init is enough.
        SFPU_BINARY_INIT(add1);
    }
    else if constexpr (BINOP == BinaryOp::LOGSIGMOID)
    {
        // logsigmoid_tile_init: baseline init plus logsigmoid_init, which loads the
        // polynomial coefficients the Wormhole kernel keeps in vConstFloatPrgm0..2.
        SFPU_BINARY_INIT_FN(add1, logsigmoid_init, (APPROXIMATION_MODE));
    }
#ifdef ARCH_BLACKHOLE
    else if constexpr (BINOP == BinaryOp::SILU_GLU)
    {
        SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::silu_glu_init);
    }
    // clamped_silu_glu_tile_init / situ_glu_tile_init / moe_gate_sqrt_softplus_add_bias_tile_init.
    else if constexpr (BINOP == BinaryOp::CLAMPED_SILU_GLU)
    {
        SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::clamped_silu_glu_init);
    }
    else if constexpr (BINOP == BinaryOp::SITU_GLU)
    {
        SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::situ_glu_init);
    }
    else if constexpr (BINOP == BinaryOp::MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS)
    {
        SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::moe_gate_sqrt_softplus_init);
    }
#endif
    else
    {
        // BinaryOps without a dedicated SfpuType use the baseline binary init.
        // BITWISE_AND/OR/XOR, RSUB_INT32 and MASK(_POSINF) land here: those kernels need
        // no per-op init beyond the standard config-reg + counter reset.
        SFPU_BINARY_INIT(add1);
    }
}

template <BinaryOp BINOP>
constexpr SfpuType get_binary_comp_sfpu_type()
{
    if constexpr (BINOP == BinaryOp::LT)
    {
        return SfpuType::lt;
    }
    else if constexpr (BINOP == BinaryOp::GT)
    {
        return SfpuType::gt;
    }
    else if constexpr (BINOP == BinaryOp::LE)
    {
        return SfpuType::le;
    }
    else if constexpr (BINOP == BinaryOp::GE)
    {
        return SfpuType::ge;
    }
    else if constexpr (BINOP == BinaryOp::EQ)
    {
        return SfpuType::eq;
    }
    else
    {
        return SfpuType::ne;
    }
}

// torch.isclose defaults, as the fp32 bit patterns the ISCLOSE / ISCLOSE_EQNAN dispatch below
// forwards as runtime args (the goldens use the same two values).
constexpr std::uint32_t ISCLOSE_RTOL_BITS = 0x3727c5acu; // 1e-5f
constexpr std::uint32_t ISCLOSE_ATOL_BITS = 0x322bcc77u; // 1e-8f

/**
 * Calls only the calculate portion of a binary SFPU operation.
 * Must be preceded by a call to call_binary_sfpu_operation_init() for the same operation.
 * Uses SFPU_BINARY_CALL from llk_math_eltwise_binary_sfpu_macros.h, which
 * runs the ckernel::_sfpu_binary_check_<DST_SYNC_MODE, DST_ACCUM_MODE>
 * dst-bound LLK_ASSERTs and then dispatches directly to
 * _llk_math_eltwise_binary_sfpu_params_. The callable receives
 * (dst_index_in0, dst_index_in1, dst_index_out) forwarded from the params
 * wrapper.
 *
 * DST_SYNC_MODE and DST_ACCUM_MODE are the first two template parameters (matching
 * the SFPU_BINARY_CALL / _sfpu_binary_check_ convention) so the dst-bound
 * LLK_ASSERTs run against the kernel's actual sync/accumulation mode.
 *
 * DST_ROUNDING is forwarded only on the generic float arm (ADD, SUB, RSUB,
 * XLOGY). The ckernel applies NearestEven only for ADD, SUB, and RSUB
 * with a 16-bit Dest. DIV, MUL, the integer arms, and fp32 Dest drop it.
 * MUL uses calculate_sfpu_binary_mul, which applies its own RNE and then
 * stores +0 when either input is 0 on a 16-bit Dest.
 * SIGN_MAGNITUDE_FORMAT selects SMAG32. Int32 ADD/SUB default to true, the path
 * those kernels had before this was a parameter. The quant family passes it
 * explicitly and it must match the paired init. zero_point goes to init.
 */
template <
    DstSync DST_SYNC_MODE,
    bool DST_ACCUM_MODE,
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS                        = 32,
    std::uint32_t MATH_FORMAT             = 0,
    bool SIGN_MAGNITUDE_FORMAT            = true,
    ckernel::DstRoundingMode DST_ROUNDING = ckernel::DstRoundingMode::Default>
void call_binary_sfpu_operation(
    const std::uint32_t dst_index_in0 = 0,
    const std::uint32_t dst_index_in1 = 1,
    const std::uint32_t dst_index_out = 0,
    ckernel::VectorMode vector_mode   = ckernel::VectorMode::RC)
{
    // NOTE: The functions invoked via SFPU_BINARY_CALL below run inside
    // _llk_math_eltwise_binary_sfpu_params_, which already loops over 4 faces
    // (for VectorMode::RC) and emits 2x TTI_SETRWC cr_d 8 between calls to
    // advance the dst-write counter. The per-call inner ITERATIONS must
    // therefore be 8 (one face's worth of SFPU rows), not 32 (a full tile),
    // matching how every production llk_math_eltwise_binary_sfpu_* wrapper
    // dispatches into _calculate_sfpu_binary_ / _calculate_*_shift_.
    static_assert(ITERATIONS == 8 || ITERATIONS == 32, "Binary SFPU tests support legacy 8/32 iteration values; execution uses 8 rows per face.");
    static_assert(
        DST_ROUNDING == ckernel::DstRoundingMode::Default || ((BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB) && !DST_ACCUM_MODE),
        "A non-Default DST_ROUNDING is applied only for ADD/SUB/RSUB with a 16-bit Dest");
    static_assert(!(is_quant_byte_binop(BINOP) && SIGN_MAGNITUDE_FORMAT), "The 8-bit quant entry points run with SIGN_MAGNITUDE_FORMAT = false");
    constexpr int PER_FACE_ITERATIONS = 8;
    if constexpr (BINOP == BinaryOp::DIV)
    {
        // Route DIV to the dedicated production kernel (calculate_sfpu_binary_div),
        // matching what div_binary_tile() dispatches. The generic calculate_sfpu_binary
        // DIV path is a legacy variant that production never uses, so isolating the real
        // kernel here lets the perf/functional harness measure and guard it directly.
        // is_fp32_dest_acc_en = DST_ACCUM_MODE selects the fp32 residual + bf16 rounding.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_div,
            (APPROXIMATION_MODE, BINOP, PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::LOGADDEXP)
    {
        // The fused overflow-safe kernel from ckernel_sfpu_logaddexp.h; DST_ACCUM_MODE
        // (is_fp32_dest_acc_en) selects the fp32 or bf16 exponential, the log1p coefficient
        // set that the paired init loaded, and the bf16 rounding before the store.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_logaddexp,
            (APPROXIMATION_MODE, DST_ACCUM_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::LOGADDEXP2)
    {
        // Same kernel shape in base 2: 2^-|a - b| comes from exp on the fp32 path and from
        // exp2's bf16 body on the bf16 path, and the log1p result is scaled by log2(e), so
        // log1p sees the same (0, 1] argument range and needs no new coefficients. Measured
        // on the fp32 path: a variant with log2(e) folded into its own minimax fit came out
        // at the same 1.45e-06 worst relative error over 262144 pairs.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_logaddexp2,
            (APPROXIMATION_MODE, DST_ACCUM_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::MUL)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_mul,
            (APPROXIMATION_MODE, BINOP, PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::POW)
    {
        // The kernel power_binary_tile() dispatches: _sfpu_binary_power_21f_ on a 16-bit Dest,
        // _sfpu_binary_power_f32_ on fp32 Dest. The generic calculate_sfpu_binary POW arm has no
        // production caller.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_pow,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::XLOGY || BINOP == BinaryOp::NEXTAFTER ||
        BINOP == BinaryOp::NEXTAFTER_BF16)
    {
        if constexpr (BINOP == BinaryOp::ADD && MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Int32))
        {
            SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                _add_int_,
                (APPROXIMATION_MODE, PER_FACE_ITERATIONS, ckernel::InstrModLoadStore::INT32, SIGN_MAGNITUDE_FORMAT),
                dst_index_in0,
                dst_index_in1,
                dst_index_out,
                vector_mode);
        }
        else if constexpr (BINOP == BinaryOp::SUB && MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Int32))
        {
            // Int32 SUB must use the integer path (_sub_int_); otherwise it would
            // fall through to calculate_sfpu_binary and subtract the raw integer
            // bit-patterns as floats. Mirrors the Int32 ADD path above.
            SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                _sub_int_,
                (APPROXIMATION_MODE, PER_FACE_ITERATIONS, ckernel::InstrModLoadStore::INT32, SIGN_MAGNITUDE_FORMAT),
                dst_index_in0,
                dst_index_in1,
                dst_index_out,
                vector_mode);
        }
        else
        {
            SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_sfpu_binary,
                (APPROXIMATION_MODE, BINOP, PER_FACE_ITERATIONS, DST_ACCUM_MODE, DST_ROUNDING),
                dst_index_in0,
                dst_index_in1,
                dst_index_out,
                vector_mode);
        }
    }
    else if constexpr (BINOP == BinaryOp::RSHFT)
    {
        // INT32, not INT32_2S_COMP, to match binary_shift.h: native Int32 tiles hold 2's complement
        // in Dst, so the shift operates on the bits directly. INT32_2S_COMP would ask for a
        // sign-magnitude conversion that no Blackhole caller wants and that the load/store mode
        // does not perform there anyway. Drive these ops with twos_complement=True.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binary_right_shift,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, ckernel::InstrModLoadStore::INT32, false),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::LSHFT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binary_left_shift,
            // See the RSHFT branch above for why this is INT32 rather than INT32_2S_COMP.
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, ckernel::InstrModLoadStore::INT32, false),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::LOGICAL_RSHFT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_logical_right_shift,
            // See the RSHFT branch above for why this is INT32 rather than INT32_2S_COMP.
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, ckernel::InstrModLoadStore::INT32, false),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::ADD_TOP_ROW)
    {
        // Use actual format when compiling for ADD_TOP_ROW tests, otherwise use Float32 as safe default for static assert
        constexpr DataFormat add_top_row_format = (BINOP == BinaryOp::ADD_TOP_ROW) ? static_cast<DataFormat>(MATH_FORMAT) : DataFormat::Float32;
        // Force VectorMode::RC_custom so the params wrapper drives all four faces (4 x 8 = 32 rows) of the tile.
        //  _llk_math_eltwise_binary_sfpu_params_ takes its single-call branch
        //  and does not emit the per-face TTI_SETRWC
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_add_top_row,
            (add_top_row_format),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            ckernel::VectorMode::RC_custom);
    }
    else if constexpr (
        BINOP == BinaryOp::LT || BINOP == BinaryOp::GT || BINOP == BinaryOp::LE || BINOP == BinaryOp::GE || BINOP == BinaryOp::EQ || BINOP == BinaryOp::NE)
    {
        constexpr SfpuType comp_type = get_binary_comp_sfpu_type<BINOP>();
        if constexpr (MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Int32))
        {
            SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_binary_comp_int32,
                (APPROXIMATION_MODE, PER_FACE_ITERATIONS, comp_type),
                dst_index_in0,
                dst_index_in1,
                dst_index_out,
                vector_mode);
        }
        else
        {
            SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_binary_comp_fp32,
                (APPROXIMATION_MODE, PER_FACE_ITERATIONS, comp_type),
                dst_index_in0,
                dst_index_in1,
                dst_index_out,
                vector_mode);
        }
    }
    else if constexpr (BINOP == BinaryOp::MAX || BINOP == BinaryOp::MIN)
    {
        // float elementwise max/min (SFPSWAP min/max). Operands read from two dst tiles.
        constexpr bool IS_MAX = (BINOP == BinaryOp::MAX);
        SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binary_max_min, (IS_MAX, PER_FACE_ITERATIONS), dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::FMOD)
    {
        // float fmod (result sign follows dividend a); DST_ACCUM_MODE selects fp32 vs bf16 store.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_fmod,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REMAINDER)
    {
        // float remainder (result sign follows divisor b); DST_ACCUM_MODE selects fp32 vs bf16 store.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_remainder,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::BITWISE_AND || BINOP == BinaryOp::BITWISE_OR || BINOP == BinaryOp::BITWISE_XOR)
    {
        // int32 bitwise AND/OR/XOR (raw two's-complement bit patterns in dest).
        constexpr BinaryBitwiseOp BW = (BINOP == BinaryOp::BITWISE_AND)  ? BinaryBitwiseOp::AND
                                       : (BINOP == BinaryOp::BITWISE_OR) ? BinaryBitwiseOp::OR
                                                                         : BinaryBitwiseOp::XOR;
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_bitwise,
            (APPROXIMATION_MODE, BW, ckernel::InstrModLoadStore::INT32, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::DIV_INT32)
    {
        // int32 truncating division (rounds toward zero). calculate_div_int32_trunc writes a
        // true int32 quotient; the legacy calculate_div_int32 stored an fp32 result, which the
        // Int32 pack path reinterpreted as garbage bit patterns.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_div_int32_trunc,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::DIV_INT32_FLOOR)
    {
        // int32 floor division (rounds toward -inf).
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_div_int32_floor,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::GCD)
    {
        // int32 gcd via the binary-GCD REPLAY loop recorded in gcd_init.
        SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_gcd, (PER_FACE_ITERATIONS), dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
    }
#ifdef ARCH_BLACKHOLE
    else if constexpr (is_bw_bf16_binop(BINOP))
    {
        // The Compute API's <op>_bw_tile(idst): one call per tile reads x from tile idst and grad
        // from the tile after it, and writes grad * f'(x) over x.
        static_assert(!DST_ACCUM_MODE, "The fused backward kernels evaluate a BF16 Dest");
        LLK_ASSERT(dst_index_in1 == dst_index_in0 + 1 && dst_index_out == dst_index_in0, "bw: x at in0, grad at in0 + 1, result in place");
#define SFPU_BW_BF16_CALL(ENUM, NAME)                                                                                                     \
    if constexpr (BINOP == BinaryOp::ENUM)                                                                                                \
    {                                                                                                                                     \
        SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_##NAME##_bw_bf16, (32 /*ITERATIONS*/), dst_index_in0, VectorMode::None); \
    }                                                                                                                                     \
    else
        SFPU_BW_BF16_OPS(SFPU_BW_BF16_CALL)
        {
        }
#undef SFPU_BW_BF16_CALL
    }
    else if constexpr (BINOP == BinaryOp::GEGLU_TANH)
    {
        // geglu_tanh(gate, up) with gate = in0 and up = in1; DST_ACCUM_MODE selects the in-kernel BF16 round.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_geglu_tanh,
            (DST_ACCUM_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
#endif
    else if constexpr (BINOP == BinaryOp::LCM)
    {
        // int32 lcm = a/gcd(a,b) * b (binary-GCD + reciprocal); operands assumed < 2^15.
        SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_lcm, (PER_FACE_ITERATIONS), dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::RSUB_INT32)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_rsub_int,
            (APPROXIMATION_MODE, ckernel::InstrModLoadStore::INT32, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::FLOAT_TO_INT32_POSITIVE)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_float_to_int32_positive_binary,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::MASK || BINOP == BinaryOp::MASK_POSINF)
    {
        // float mask: out = (mask != 0) ? data : fill, with data at in0 and mask at in1; the
        // fill is 0 for MASK and +inf for MASK_POSINF. Driven through the test-only adapter
        // since calculate_mask / calculate_mask_posinf use fixed dst offsets rather than the
        // forwarded indices.
        constexpr bool POSINF = (BINOP == BinaryOp::MASK_POSINF);
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_mask_binary,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, POSINF),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::ATAN2)
    {
        // atan2(y, x): in0 = y, in1 = x (calculate_sfpu_atan2 forwards them as
        // _sfpu_atan2_(in0, in1)). DST_ACCUM_MODE is is_fp32_dest_acc_en and selects
        // the higher-order fp32 minimax polynomial (vs the bf16 one) plus the final
        // convert-to-bf16 rounding, so it must match the init's variant.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_atan2,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::MUL_INT32)
    {
        // int32 multiply: out = in0 * in1 (low 32 bits). The kernel loads/stores via
        // plain INT32 (two's-complement dest bits), so the sign-magnitude packer only
        // round-trips non-negative results; the test keeps operands positive with a
        // product < 2^31 (see test_eltwise_binary_sfpu_int_uniform).
        SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, mul_int32, (APPROXIMATION_MODE, PER_FACE_ITERATIONS), dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::ISCLOSE || BINOP == BinaryOp::ISCLOSE_EQNAN)
    {
        // isclose: out = (|a - b| <= atol + rtol * |b|) ? 1 : 0, with a=in0, b=in1.
        // rtol/atol are passed as fp32 bit patterns via the params wrapper's runtime-arg
        // forwarding, fixed to torch's defaults. EQUAL_NAN selects torch.isclose(...,
        // equal_nan=True): a NaN in both operands yields 1; without it any NaN operand yields
        // 0. The finite-ramp test uses large-margin stimuli so the exact tolerance (and
        // fp32-vs-bf16 rounding of the tol term) never flips the pass/fail decision.
        constexpr bool EQUAL_NAN = (BINOP == BinaryOp::ISCLOSE_EQNAN);
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_isclose,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, EQUAL_NAN),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode,
            ISCLOSE_RTOL_BITS,
            ISCLOSE_ATOL_BITS);
    }
    else if constexpr (BINOP == BinaryOp::LOGSIGMOID)
    {
        // logsigmoid(x) = -softplus(-x), with x = in0 and exp(-x) = in1 (the compute
        // kernel is expected to supply exp(-x) as the second operand; the test bakes
        // it into the paired stimuli). Init: baseline add1 init + logsigmoid_init.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_logsigmoid,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
#ifdef ARCH_BLACKHOLE
    else if constexpr (BINOP == BinaryOp::SILU_GLU)
    {
        // silu_glu(gate, up) with gate = in0 and up = in1; DST_ACCUM_MODE selects the in-kernel BF16 round.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu_glu, (DST_ACCUM_MODE, PER_FACE_ITERATIONS), dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::CLAMPED_SILU_GLU)
    {
        // clamped_silu_glu_tile: gate = in0, up = in1, the DeepSeek-V4 clamp limit.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_clamped_silu_glu,
            (DST_ACCUM_MODE, PER_FACE_ITERATIONS, sfpu::ClampedSiluGluConfigDsV4),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::SITU_GLU)
    {
        // situ_glu_tile: gate = in0, up = in1, the Kimi gate / up betas.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_situ_glu,
            (DST_ACCUM_MODE, PER_FACE_ITERATIONS, sfpu::SituGluConfigKimi),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS)
    {
        // moe_gate_sqrt_softplus_add_bias_tile: x = in0, bias = in1. The kernel ignores
        // dst_index_out: it writes the score sqrt(softplus(x)) over in0 and the key
        // score + bias over in1, so both operand tiles are results. The kernel
        // static_asserts a 32-bit Dest.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_moe_gate_sqrt_softplus_add_bias,
            (PER_FACE_ITERATIONS, DST_ACCUM_MODE),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
#endif
    // Integer relational eq/ne: XOR-based exact compare over Int32 dest bits.
    else if constexpr (BINOP == BinaryOp::EQ_INT || BINOP == BinaryOp::NE_INT)
    {
        constexpr SfpuType comp_type = (BINOP == BinaryOp::EQ_INT) ? SfpuType::eq : SfpuType::ne;
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binary_eq_int,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, comp_type, DataFormat::Int32),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    // Integer max/min via SFPSWAP. IS_UNSIGNED selects int32 vs uint32 handling; the
    // sign-magnitude dest only round-trips non-negative results, so the tests keep
    // operands non-negative.
    else if constexpr (BINOP == BinaryOp::MAX_INT32 || BINOP == BinaryOp::MIN_INT32 || BINOP == BinaryOp::MAX_UINT32 || BINOP == BinaryOp::MIN_UINT32)
    {
        constexpr bool IS_MAX      = (BINOP == BinaryOp::MAX_INT32 || BINOP == BinaryOp::MAX_UINT32);
        constexpr bool IS_UNSIGNED = (BINOP == BinaryOp::MAX_UINT32 || BINOP == BinaryOp::MIN_UINT32);
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binary_max_min_int32,
            (IS_MAX, IS_UNSIGNED, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REMAINDER_INT32)
    {
        // int32 remainder r = a - b * trunc(a/b) with sign following the dividend a.
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_remainder_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REMAINDER_UINT32)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_remainder_uint32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::FMOD_INT32)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_fmod_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    // QUANT_UINT8 / REQUANT_UINT8 share the default kernels; OUTPUT_FORMAT only changes the init.
    else if constexpr (BINOP == BinaryOp::QUANT || BINOP == BinaryOp::QUANT_UINT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_quant_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, SIGN_MAGNITUDE_FORMAT),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT || BINOP == BinaryOp::REQUANT_UINT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_requant_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, SIGN_MAGNITUDE_FORMAT),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::DEQUANT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_dequant_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, SIGN_MAGNITUDE_FORMAT),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    // The 8-bit quant entry points: the same kernels as quantization.h's *_tile wrappers, with
    // the int8-output ones going through the offset-128 pack kernels.
    else if constexpr (BINOP == BinaryOp::QUANT_INT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_quant_int32_int8_pack,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_requant_int32_int8_pack,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8_IN || BINOP == BinaryOp::REQUANT_INT8_IN_UINT8_OUT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_requant_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, SIGN_MAGNITUDE_FORMAT, true /*INT8_INPUT*/),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::REQUANT_INT8_IN_INT8_OUT)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_requant_int32_int8_pack,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, true /*INT8_INPUT*/),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::DEQUANT_INT8)
    {
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_dequant_int32,
            (APPROXIMATION_MODE, PER_FACE_ITERATIONS, SIGN_MAGNITUDE_FORMAT, true /*INT8_INPUT*/),
            dst_index_in0,
            dst_index_in1,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (BINOP == BinaryOp::COPY_DEST)
    {
        // Copy in1 to out; in0 would copy a tile onto itself. A 32-bit dest uses
        // Float32 unless the math format is Int32.
        constexpr bool copy_full_word = DST_ACCUM_MODE && MATH_FORMAT != static_cast<std::uint32_t>(DataFormat::Int32);
        constexpr bool copy_fp16      = MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Float16);
        constexpr bool copy_bf16      = MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Float16_b) ||
                                   MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Bfp8_b) ||
                                   MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Bfp4_b);
        constexpr bool copy_int32        = MATH_FORMAT == static_cast<std::uint32_t>(DataFormat::Int32);
        constexpr DataFormat copy_format = copy_full_word ? DataFormat::Float32
                                           : copy_fp16    ? DataFormat::Float16
                                           : copy_bf16    ? DataFormat::Float16_b
                                           : copy_int32   ? DataFormat::Int32
                                                          : DataFormat::Float32;
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            copy_dest_value,
            (copy_format, APPROXIMATION_MODE, PER_FACE_ITERATIONS),
            dst_index_in1,
            dst_index_out,
            0 /*unused*/,
            vector_mode);
    }
    else
    {
        LLK_ASSERT(false, "Unsupported operation");
    }
}

// To add a new metal ternary SFPU operation:
// 1. Include the metal header above: #include "llk_sfpu/<operation>.h"
// 2. Add the operation enum to SfpuType in llk_sfpu_types.h
// 3. Add the if constexpr branches in call_ternary_sfpu_operation_init() and
//    call_ternary_sfpu_operation() below.

/**
 * Calls only the init portion of a ternary SFPU operation.
 * Must be paired with a subsequent call_ternary_sfpu_operation() for the calculate step.
 * Delegates to the SFPU_TERNARY_INIT* macros (llk_math_eltwise_ternary_sfpu_macros.h),
 * which run _llk_math_eltwise_ternary_sfpu_init_<OP>() and the optional per-op init.
 */
template <SfpuType OPERATION, bool APPROX_MODE, bool is_fp32_dest_acc_en>
void call_ternary_sfpu_operation_init()
{
    if constexpr (OPERATION == SfpuType::where)
    {
        SFPU_TERNARY_INIT_FN(where, sfpu::_init_where_, (APPROX_MODE));
    }
    else if constexpr (OPERATION == SfpuType::addcmul)
    {
        // addcmul has no per-op init beyond the shared init.
        SFPU_TERNARY_INIT(addcmul);
    }
    else if constexpr (OPERATION == SfpuType::addcdiv)
    {
        // addcdiv uses sfpu_reciprocal_iter internally; init_addcdiv programs its Newton constant in every mode.
        SFPU_TERNARY_INIT_FN(addcdiv, sfpu::init_addcdiv, (APPROX_MODE));
    }
    else if constexpr (OPERATION == SfpuType::lerp)
    {
        // lerp_init programs the dest auto-advance of the Blackhole lerp loop (no-op on Wormhole).
        SFPU_TERNARY_INIT_FN(lerp, sfpu::lerp_init, (APPROX_MODE, LERP_FAST_INTERPOLATE_SELECTED));
    }
    else if constexpr (OPERATION == SfpuType::snake_beta)
    {
        // snake_beta uses sfpu_reciprocal_iter internally; snake_beta_init programs its Newton constant in every mode
        // (BH: Prgm0; WH: Prgm0..2) and, on Blackhole, also programs Prgm1/2 = 1/pi, pi for the range reduction.
        SFPU_TERNARY_INIT_FN(snake_beta, sfpu::snake_beta_init, (APPROX_MODE));
    }
    else if constexpr (OPERATION == SfpuType::mac)
    {
        // mac_init ignores its format argument (is_fp32_dest_acc_en alone picks the Dest layout), and
        // the init helper has no MATH_FORMAT, so pass the format that Dest mode implies.
        constexpr DataFormat MAC_FORMAT = is_fp32_dest_acc_en ? DataFormat::Float32 : DataFormat::Float16_b;
        SFPU_TERNARY_INIT_FN(mac, sfpu::mac_init, (APPROX_MODE, is_fp32_dest_acc_en, MAC_FORMAT));
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        // lgamma_adjusted_tile_init: no per-op init beyond the shared init.
        SFPU_TERNARY_INIT(lgamma);
    }
    else
    {
        // Fail loudly on an unrecognized op instead of silently initializing it
        // as `where` (which would mis-compute). Mirrors call_ternary_sfpu_operation().
        LLK_ASSERT(false, "Unsupported ternary operation init");
    }
}

/**
 * Calls only the calculate portion of a ternary SFPU operation.
 * Must be preceded by a call to call_ternary_sfpu_operation_init() for the same operation.
 */
template <
    DstSync DST_SYNC_MODE,
    bool DST_ACCUM_MODE,
    SfpuType OPERATION,
    bool APPROX_MODE,
    bool is_fp32_dest_acc_en,
    DataFormat MATH_FORMAT,
    int ITERATIONS = 8>
void call_ternary_sfpu_operation(
    const std::uint32_t dst_index_in0 = 0,
    const std::uint32_t dst_index_in1 = 1,
    const std::uint32_t dst_index_in2 = 2,
    const std::uint32_t dst_index_out = 0,
    const std::uint32_t value         = 0x40000000u /* 2.0f */,
    ckernel::VectorMode vector_mode   = ckernel::VectorMode::RC)
{
#if defined(ARCH_BLACKHOLE)
    // Blackhole's where, addcmul, addcdiv, lerp and mac entry points issue a full tile as one 32-row call.
    constexpr bool one_call = ITERATIONS == 8 && (OPERATION == SfpuType::where || OPERATION == SfpuType::addcmul || OPERATION == SfpuType::addcdiv ||
                                                  OPERATION == SfpuType::lerp || OPERATION == SfpuType::mac);
    if constexpr (one_call)
    {
        if (vector_mode == ckernel::VectorMode::RC)
        {
            call_ternary_sfpu_operation<DST_SYNC_MODE, DST_ACCUM_MODE, OPERATION, APPROX_MODE, is_fp32_dest_acc_en, MATH_FORMAT, 32>(
                dst_index_in0, dst_index_in1, dst_index_in2, dst_index_out, value, ckernel::VectorMode::None);
            return;
        }
    }
#endif
    if constexpr (OPERATION == SfpuType::where)
    {
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _calculate_where_,
            (APPROX_MODE, MATH_FORMAT, ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_in2,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::addcmul)
    {
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_addcmul,
            (APPROX_MODE, is_fp32_dest_acc_en, MATH_FORMAT, ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_in2,
            dst_index_out,
            vector_mode,
            value);
    }
    else if constexpr (OPERATION == SfpuType::addcdiv)
    {
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_addcdiv,
            (APPROX_MODE, is_fp32_dest_acc_en, MATH_FORMAT, ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_in2,
            dst_index_out,
            vector_mode,
            value);
    }
    else if constexpr (OPERATION == SfpuType::lerp)
    {
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_lerp,
            (APPROX_MODE, is_fp32_dest_acc_en, MATH_FORMAT, ITERATIONS, LERP_FAST_INTERPOLATE_SELECTED),
            dst_index_in0,
            dst_index_in1,
            dst_index_in2,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::snake_beta)
    {
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_snake_beta,
            (APPROX_MODE, is_fp32_dest_acc_en, MATH_FORMAT, ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_in2,
            dst_index_out,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::mac)
    {
        // mac_init bakes tiles (0, 1, 2) -> 0 into its replay body and calculate_mac ignores the
        // indices, so pin them to the tiles the replay touches whatever the caller passes.
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_mac,
            (APPROX_MODE, is_fp32_dest_acc_en, MATH_FORMAT, ITERATIONS),
            0 /* dst_index_in0 */,
            1 /* dst_index_in1 */,
            2 /* dst_index_in2 */,
            0 /* dst_index_out */,
            vector_mode);
    }
    else if constexpr (OPERATION == SfpuType::lgamma)
    {
        // lgamma_adjusted_tile: in0 = Stirling lgamma, in1 = log|sin(pi * x)|, in2 = x.
        SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_lgamma_adjusted,
            (APPROX_MODE, is_fp32_dest_acc_en, ITERATIONS),
            dst_index_in0,
            dst_index_in1,
            dst_index_in2,
            dst_index_out,
            vector_mode);
    }
    else
    {
        LLK_ASSERT(false, "Unsupported ternary operation");
    }
}

} // namespace test_utils

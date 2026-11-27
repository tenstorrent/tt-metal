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
#include "llk_sfpu/ckernel_sfpu_sign.h"
#include "llk_sfpu/ckernel_sfpu_srcs.h"
#include "llk_sfpu/ckernel_sfpu_tanh_derivative.h"
#include "llk_sfpu/ckernel_sfpu_tanhshrink.h"
#include "llk_sfpu/ckernel_sfpu_trigonometry.h"
#include "sfpi.h"

namespace test_utils
{

// SrcS op type of a unary SfpuType, as srcs_unary_op<OP>::type<LAYOUT>. To add an op: include its header above
// and add one line below.
template <SfpuType OP>
struct srcs_unary_op;

#define SRCS_UNARY_OP(SFPU_TYPE, SRCS_OP)            \
    template <>                                      \
    struct srcs_unary_op<SfpuType::SFPU_TYPE>        \
    {                                                \
        template <sfpi::DataLayout LAYOUT>           \
        using type = ckernel::sfpu::SRCS_OP<LAYOUT>; \
    }

SRCS_UNARY_OP(abs, AbsSrcs);
SRCS_UNARY_OP(acos, AcosSrcs);
SRCS_UNARY_OP(acosh, AcoshSrcs);
SRCS_UNARY_OP(add1, Add1Srcs);
SRCS_UNARY_OP(asin, AsinSrcs);
SRCS_UNARY_OP(asinh, AsinhSrcs);
SRCS_UNARY_OP(atan, AtanSrcs);
SRCS_UNARY_OP(atanh, AtanhSrcs);
SRCS_UNARY_OP(cast_fp32_to_fp16a, CastFp32ToFp16aSrcs);
SRCS_UNARY_OP(cbrt, CbrtSrcs);
SRCS_UNARY_OP(cosh, CoshSrcs);
SRCS_UNARY_OP(cosine, CosineSrcs);
SRCS_UNARY_OP(digamma, DigammaSrcs);
SRCS_UNARY_OP(erfc, ErfcSrcs);
SRCS_UNARY_OP(exp2, Exp2Srcs);
SRCS_UNARY_OP(expm1, Expm1Srcs);
SRCS_UNARY_OP(hardsigmoid, HardsigmoidSrcs);
SRCS_UNARY_OP(i1, I1Srcs);
SRCS_UNARY_OP(identity, IdentitySrcs);
SRCS_UNARY_OP(lgamma, LgammaStirlingSrcs);
SRCS_UNARY_OP(log, LogSrcs);
SRCS_UNARY_OP(mish, MishSrcs);
SRCS_UNARY_OP(negative, NegativeSrcs);
SRCS_UNARY_OP(reciprocal, RecipSrcs);
SRCS_UNARY_OP(rsqrt, RsqrtSrcs);
SRCS_UNARY_OP(sign, SignSrcs);
SRCS_UNARY_OP(sine, SineSrcs);
SRCS_UNARY_OP(sinh, SinhSrcs);
SRCS_UNARY_OP(tanh_derivative, TanhDerivativeSrcs);
SRCS_UNARY_OP(tanhshrink, TanhshrinkSrcs);

#undef SRCS_UNARY_OP

template <sfpi::DataLayout LAYOUT>
using LtSrcs = ckernel::sfpu::CompFloatSrcs<SfpuType::lt, LAYOUT>;
template <sfpi::DataLayout LAYOUT>
using GtSrcs = ckernel::sfpu::CompFloatSrcs<SfpuType::gt, LAYOUT>;
template <sfpi::DataLayout LAYOUT>
using LeSrcs = ckernel::sfpu::CompFloatSrcs<SfpuType::le, LAYOUT>;
template <sfpi::DataLayout LAYOUT>
using GeSrcs = ckernel::sfpu::CompFloatSrcs<SfpuType::ge, LAYOUT>;

// SrcS op type of a float BinaryOp, as srcs_binary_op<BINOP>::type<LAYOUT>.
template <ckernel::BinaryOp BINOP>
struct srcs_binary_op;

#define SRCS_BINARY_OP(BINARY_OP, SRCS_OP)              \
    template <>                                         \
    struct srcs_binary_op<ckernel::BinaryOp::BINARY_OP> \
    {                                                   \
        template <sfpi::DataLayout LAYOUT>              \
        using type = SRCS_OP<LAYOUT>;                   \
    }

SRCS_BINARY_OP(ADD, ckernel::sfpu::AddSrcs);
SRCS_BINARY_OP(SUB, ckernel::sfpu::SubSrcs);
SRCS_BINARY_OP(RSUB, ckernel::sfpu::RsubSrcs);
SRCS_BINARY_OP(MUL, ckernel::sfpu::MulSrcs);
SRCS_BINARY_OP(LT, LtSrcs);
SRCS_BINARY_OP(GT, GtSrcs);
SRCS_BINARY_OP(LE, LeSrcs);
SRCS_BINARY_OP(GE, GeSrcs);
SRCS_BINARY_OP(ATAN2, ckernel::sfpu::Atan2Srcs);

#undef SRCS_BINARY_OP

} // namespace test_utils

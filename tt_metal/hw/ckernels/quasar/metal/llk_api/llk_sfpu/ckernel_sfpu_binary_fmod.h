// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_binary_remainder.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_rounding_ops.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

/**
 * @brief Int32 fmod math policy (inputs: a, b), out = a - trunc(a / b) * b; the result takes the sign of a.
 *
 * Implemented using the 32-bit integer remainder kernel (see ckernel_sfpu_binary_remainder.h).
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: Operands and result are sign-magnitude; cast to 2's complement around the math.
 */
template <bool SIGN_MAGNITUDE_FORMAT>
struct FmodIntMath {
    using value_type = sfpi::vInt;

    // The mantissa alignment factor compute_unsigned_remainder_int32 reads from vConstFloatPrgm0.
    static void init_op() { div_floor_init<false /*APPROXIMATION_MODE*/>(); }

    sfpi_inline static sfpi::vInt apply(sfpi::vInt a_signed, sfpi::vInt b_signed) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a_signed = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a_signed));
            b_signed = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(b_signed));
        }

        // Compute unsigned remainder
        sfpi::vInt r = compute_unsigned_remainder_int32(a_signed, b_signed);

        // FMOD sign handling (result has the same sign as a)
        v_if(a_signed < 0) { r = -r; }
        v_endif;

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            r = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(r));
        }
        return r;
    }
};

// FMOD = a - trunc(a / b) * b
sfpi_inline void calculate_fmod_int32_body(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    calculate_binary_operands<FmodIntMath<false /*SIGN_MAGNITUDE_FORMAT*/>, 1 /*ITERATIONS*/>(
        Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)},
        Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)});
}

template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_binary_fmod_(sfpi::vFloat a, sfpi::vFloat b) {
    // fmod(a, b) = a - trunc(a/b) * b on the magnitudes; the sign of a is applied once at the end.
    sfpi::vFloat a_abs = sfpi::abs(a);
    sfpi::vFloat b_abs = sfpi::abs(b);

    sfpi::vFloat recip = ckernel::sfpu::_sfpu_reciprocal_<2>(b_abs);
    sfpi::vFloat trunc_div = _trunc_body_(a_abs * recip);
    sfpi::vFloat result = a_abs - trunc_div * b_abs;

    // The reciprocal error can leave trunc(a/b) one too low, or up to two too high (quotients above
    // 2^24), so step the remainder back into [0, |b|).
    v_if(result >= b_abs) { result = result - b_abs; }
    v_endif;
    v_if(result < sfpi::vFloat(0.0f)) { result = result + b_abs; }
    v_endif;
    v_if(result < sfpi::vFloat(0.0f)) { result = result + b_abs; }
    v_endif;

    // Handle special cases using conditional assignment (NOT early return!)
    // When a == b, fmod(a, b) = 0
    v_if(a == b) { result = sfpi::vFloat(0.0f); }
    v_endif;

    // fmod takes the sign of a, a zero remainder included (fmod(-6, 3) = -0, as std::fmod).
    result = sfpi::copysgn(result, a);

    // Handle division by zero - return NaN
    v_if(b == sfpi::vFloat(0.0f)) { result = sfpi::vFloat(std::numeric_limits<float>::quiet_NaN()); }
    v_endif;

    if constexpr (!is_fp32_dest_acc_en) {
        result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
    }

    return result;
}

/**
 * @brief Int32 fmod over two Dest operand tiles into a result tile: out = a - trunc(a / b) * b.
 *
 * @param dst_index_in0: Dest tile index of a.
 * @param dst_index_in1: Dest tile index of b.
 * @param dst_index_out: Dest tile index of the result.
 * @note Call @ref fmod_int32_init first. Forced inline so the scheduled reciprocal callbacks do not make SFPI
 *       outline this loop and lose constant tile indices at the caller.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS>
sfpi_inline void calculate_fmod_int32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_fmod_int32_body(dst_index_in0, dst_index_in1, dst_index_out);
        sfpi::dst_reg++;
    }
}

/** @brief SrcS Int32 fmod op type (LAYOUT I32, sign-magnitude as SrcS holds it); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FmodIntSrcs =
    SrcsBinary<FmodIntMath<true /*SIGN_MAGNITUDE_FORMAT*/>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief fmod math policy for two tiles (inputs: a, b), out = a - trunc(a / b) * b; shared by Dest and SrcS.
 *
 * @tparam IS_FP32: 32-bit register; a 16-bit one rounds the result to bf16.
 */
template <bool IS_FP32>
struct BinaryFmodMath {
    using value_type = sfpi::vFloat;

    // The Newton-Raphson constant of the reciprocal.
    static void init_op() { _init_reciprocal_<false>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in0, sfpi::vFloat in1) {
        return _sfpu_binary_fmod_<IS_FP32>(in0, in1);
    }
};

/**
 * @brief fmod over two Dest operand tiles into a result tile; the result takes the sign of the dividend.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param dst_index_in0: Dest tile index of the dividend.
 * @param dst_index_in1: Dest tile index of the divisor.
 * @param dst_index_out: Dest tile index of the result.
 * @note Call @ref fmod_binary_init first.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sfpu_binary_fmod(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Operand in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Operand in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Operand out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<BinaryFmodMath<is_fp32_dest_acc_en>, 1 /*ITERATIONS*/>(in0, in1, out);
        sfpi::dst_reg++;
    }
}

/** @brief SrcS two-tile fmod op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BinaryFmodSrcs = SrcsBinary<
    BinaryFmodMath<SrcsLayout<LAYOUT>::is_32bit>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE>
inline void fmod_int32_init() {
    FmodIntMath<false /*SIGN_MAGNITUDE_FORMAT*/>::init_op();
}

template <bool APPROXIMATION_MODE>
inline void fmod_binary_init() {
    // The constant does not depend on the register width.
    BinaryFmodMath<false /*IS_FP32*/>::init_op();
}

}  // namespace ckernel::sfpu

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Compile-time format classification for the typecast datapath. In the SFPU register file a
// float loads to fp32 and an int loads to sign-magnitude int32, so the conversion sequence is
// picked from these classes, not from individual formats.
template <DataFormat FMT>
inline constexpr bool _typecast_is_fp16_() {
    return FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b;
}

template <DataFormat FMT>
inline constexpr bool _typecast_is_float_() {
    return _typecast_is_fp16_<FMT>() || FMT == DataFormat::Float32 || FMT == DataFormat::Tf32;
}

template <DataFormat FMT>
inline constexpr bool _typecast_is_int8_() {
    return FMT == DataFormat::UInt8 || FMT == DataFormat::Int8;
}

template <DataFormat FMT>
inline constexpr bool _typecast_is_unsigned_int_() {
    return FMT == DataFormat::UInt8 || FMT == DataFormat::UInt16;
}

// SFPLOAD / SFPSTORE layout of a typecast endpoint. A format with no dedicated SFPU mode (fp8, MX block
// formats, 4-bit ints) takes FSrcB, the register-file format the HW implies; no named layout issues that mode.
template <DataFormat FMT>
inline constexpr sfpi::DataLayout _typecast_layout_() {
    if constexpr (FMT == DataFormat::Float16) {
        return sfpi::DataLayout::F16a;
    } else if constexpr (FMT == DataFormat::Float16_b) {
        return sfpi::DataLayout::F16b;
    } else if constexpr (FMT == DataFormat::Float32 || FMT == DataFormat::Tf32) {
        return sfpi::DataLayout::F32;
    } else if constexpr (FMT == DataFormat::Int32) {
        return sfpi::DataLayout::I32;
    } else if constexpr (FMT == DataFormat::Int16) {
        return sfpi::DataLayout::SM16;
    } else if constexpr (FMT == DataFormat::Int8) {
        return sfpi::DataLayout::SM8;
    } else if constexpr (FMT == DataFormat::UInt16) {
        return sfpi::DataLayout::U16;
    } else if constexpr (FMT == DataFormat::UInt8) {
        return sfpi::DataLayout::U8;
    } else {
        return sfpi::DataLayout::FSrcB;
    }
}

// SFPI vector type that layout loads and stores: vFloat for floats and for FSrcB, vInt for Int32, vSMag for the
// narrow signed ints and vUInt for the unsigned ones (an unsigned source zero-extends, so its sign-magnitude
// view stays non-negative).
template <DataFormat FMT>
using _typecast_value_t_ = std::conditional_t<
    FMT == DataFormat::Int32,
    sfpi::vInt,
    std::conditional_t<
        FMT == DataFormat::Int16 || FMT == DataFormat::Int8,
        sfpi::vSMag,
        std::conditional_t<FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8, sfpi::vUInt, sfpi::vFloat>>>;

// fp32 -> fp16 narrow, picking the fp16a/fp16b variant from the destination format. Round-nearest-
// even matches the validated TTI encoding (the immediate-descale path is int-only and unused here).
template <DataFormat DST_FMT>
sfpi_inline sfpi::vFloat _typecast_narrow_to_fp16_(sfpi::vFloat value) {
    using fp16_t = std::conditional_t<DST_FMT == DataFormat::Float16, sfpi::vFloat16a, sfpi::vFloat16b>;
    return sfpi::convert<fp16_t>(value, sfpi::RoundMode::NearestEven);
}

// sign-mag int32 -> 8-bit int round-and-narrow (the proven INT32_TO_(U)INT8 path), picking the
// unsigned/signed variant from the destination format. Round-nearest-even matches the TTI baseline.
template <DataFormat DST_FMT>
sfpi_inline auto _typecast_narrow_to_int8_(sfpi::vInt value) {
    if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
        return sfpi::int32_to_uint8(value, 0u, sfpi::RoundMode::NearestEven);
    } else {
        return sfpi::int32_to_int8(value, 0u, sfpi::RoundMode::NearestEven);
    }
}

// The value loaded with the layout of FMT, as VTYPE. Native Int32 is two's complement in Dest (unpack-to-dest
// copies the L1 bits), so it is cast to sign-magnitude on the way in; a sign-magnitude Int32 is taken as it is.
template <typename VTYPE, DataFormat FMT, bool SIGN_MAGNITUDE_FORMAT>
sfpi_inline VTYPE _typecast_loaded_as_(_typecast_value_t_<FMT> value) {
    if constexpr (FMT == DataFormat::Int32 && !SIGN_MAGNITUDE_FORMAT) {
        return sfpi::as<VTYPE>(sfpi::convert<sfpi::vSMag>(value));
    } else {
        return sfpi::as<VTYPE>(value);
    }
}

// The value the layout of FMT stores. An Int32 result arrives sign-magnitude and is stored as two's complement,
// the native Int32 Dest/L1 encoding, unless the register holds sign-magnitude.
template <DataFormat FMT, bool SIGN_MAGNITUDE_FORMAT, typename TYPE>
sfpi_inline _typecast_value_t_<FMT> _typecast_stored_as_(TYPE value) {
    if constexpr (FMT == DataFormat::Int32 && !SIGN_MAGNITUDE_FORMAT) {
        return sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(value));
    } else {
        return sfpi::as<_typecast_value_t_<FMT>>(value);
    }
}

// Convert one SFPU pass worth of rows from SRC_FMT to DST_FMT. The (src,dst) classes pick the
// sequence (a float is fp32 in the SFPU, an int is sign-mag int32; the store layout sets the output):
//   float->float : narrow via convert<fp16> (-> fp16), else store the loaded fp32 as-is.
//   float->int   : one SFP_STOCH_RND to the narrow int (it rounds the full float and saturates).
//                  Int32 has no such mode. Below 32767.5, SFPCAST keeps only 8 fraction bits, so
//                  that range uses the int16 convert. From 32767.5 up a float32 has no finer bit.
//                  Float16_b already has only those 8 bits, so it stays on SFPCAST.
//   int->float   : convert<vFloat> int32 -> fp32, then narrow via convert<fp16> for an fp16 dst.
//   int->int     : unsigned destinations clamp negatives to 0, then narrow to 8-bit if needed.
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool SIGN_MAGNITUDE_FORMAT>
sfpi_inline _typecast_value_t_<DST_FMT> _typecast_convert_(_typecast_value_t_<SRC_FMT> in) {
    constexpr bool src_float = _typecast_is_float_<SRC_FMT>();
    constexpr bool dst_float = _typecast_is_float_<DST_FMT>();

    if constexpr (src_float && dst_float) {
        sfpi::vFloat value = _typecast_loaded_as_<sfpi::vFloat, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            value = _typecast_narrow_to_fp16_<DST_FMT>(value);
        }
        return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(value);
    } else if constexpr (src_float && !dst_float) {
        // Narrow modes round the whole float and saturate. Unsigned modes drop the sign, so the ReLU stays.
        sfpi::vFloat value = _typecast_loaded_as_<sfpi::vFloat, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);

        if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
            value = sfpi::rectified_linear_unit(value);
        }

        if constexpr (DST_FMT == DataFormat::Int8) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(
                sfpi::convert<sfpi::vSMag8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt8) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(
                sfpi::convert<sfpi::vUInt8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int16) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(
                sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt16) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(
                sfpi::convert<sfpi::vUInt16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int32) {
            // Float16_b (and MX, routed as Float16_b) has at most 8 significant bits, so the int16
            // convert cannot change a non-NaN result. Keep the single SFPCAST.
            if constexpr (SRC_FMT == DataFormat::Float16_b) {
                return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(
                    sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven));
            } else {
                // Only |x| < 32767.5 can have a fraction bit finer than 1/256, and that is the range
                // mode 7 covers. 32767.5 itself rounds to 32768, which mode 7 cannot hold.
                sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
                v_if(sfpi::abs(value) < sfpi::vConstFloatPrgm0) {
                    int_value =
                        sfpi::as<sfpi::vSMag>(sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
                }
                v_endif;
                return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(int_value);
            }
        } else {
            sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(int_value);
        }
    } else if constexpr (!src_float && dst_float) {
        sfpi::vSMag int_value = _typecast_loaded_as_<sfpi::vSMag, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);
        sfpi::vFloat float_value = sfpi::convert<sfpi::vFloat>(int_value, sfpi::RoundMode::NearestEven);
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            float_value = _typecast_narrow_to_fp16_<DST_FMT>(float_value);
        }
        return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(float_value);
    } else {
        // 8-bit dst rounds-and-narrows; a 16-bit dst is narrowed by the store sfpmem mode.
        // int32_to_uint8 and the unsigned store drop the sign. Clamp first, as the float path ReLUs.
        sfpi::vInt value = _typecast_loaded_as_<sfpi::vInt, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);
        if constexpr (_typecast_is_unsigned_int_<DST_FMT>() && !_typecast_is_unsigned_int_<SRC_FMT>()) {
            v_if(value < 0) { value = 0; }
            v_endif;
        }
        if constexpr (_typecast_is_int8_<DST_FMT>()) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(_typecast_narrow_to_int8_<DST_FMT>(value));
        } else {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT>(value);
        }
    }
}

/**
 * @brief Typecast math policy from SRC_FMT to DST_FMT, shared by Dest and SrcS.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: An Int32 endpoint is sign-magnitude in its register (SrcS) and needs no cast.
 *         Otherwise it is two's complement and is cast to sign-magnitude on the way in and back on the way out.
 */
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool SIGN_MAGNITUDE_FORMAT = false>
struct TypecastMath {
    using value_type = _typecast_value_t_<SRC_FMT>;
    using result_type = _typecast_value_t_<DST_FMT>;

    // Only the float -> Int32 sequence reads the bound, and not from Float16_b.
    static constexpr bool reads_int16_bound =
        _typecast_is_float_<SRC_FMT>() && DST_FMT == DataFormat::Int32 && SRC_FMT != DataFormat::Float16_b;

    static void init_op() {
        if constexpr (reads_int16_bound) {
            // Largest |x| whose nearest-even result still fits the int16 convert, which saturates at 32767.
            // 32768 stays on SFPCAST. Loaded once: the immediate does not fit one SFPLOADI.
            sfpi::vConstFloatPrgm0 = 32767.5f;
        }
    }

    sfpi_inline static result_type apply(value_type in) {
        return _typecast_convert_<SRC_FMT, DST_FMT, SIGN_MAGNITUDE_FORMAT>(in);
    }
};

/**
 * @brief Program the address mode the typecast op walks Dest with.
 *
 * Sets ADDR_MOD_6 to post-increment Dest by one SFPU pass (Quasar writes SFP_ROWS = 2 rows per
 * pass), so the per-pass store advances Dest and the execute loop needs no separate increment.
 *
 * @note Call before @ref calculate_typecast, whose store walks Dest through ADDR_MOD_6.
 */
inline void init_typecast() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
    // The bound is the same for every pair that reads it.
    TypecastMath<DataFormat::Float32, DataFormat::Int32>::init_op();
}

// Convert one SFPU pass worth of rows from SRC_FMT to DST_FMT, each side with the layout of its format.
// ADDR_MOD_6 post-increments Dest by one SFPU pass (SFP_ROWS), so the store both writes the result
// and advances to the next pair of rows — replacing the per-iteration _incr_counters_. Requires
// init_typecast to have programmed ADDR_MOD_6.
template <DataFormat SRC_FMT, DataFormat DST_FMT>
sfpi_inline void _calculate_typecast_arith_sfp_rows_() {
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<_typecast_layout_<SRC_FMT>(), _typecast_value_t_<SRC_FMT>>>;
    using Output =
        SfpuOperand<SfpuReg::Dest, SfpiFormat<_typecast_layout_<DST_FMT>(), _typecast_value_t_<DST_FMT>, ADDR_MOD_6>>;
    calculate_unary_operands<TypecastMath<SRC_FMT, DST_FMT>, 1 /*ITERATIONS*/>(Input{}, Output{});
}

/**
 * @brief Cast a Dest tile in place from SRC_FMT to DST_FMT, element by element.
 *
 * Each loop pass converts one SFPU pass worth of rows (SFP_ROWS) and stores the result back to
 * Dest through ADDR_MOD_6, which advances the Dest pointer — so no explicit increment is emitted.
 * MX / block-float typecasts are a pure unpack/pack gasket conversion (a datacopy) and never reach
 * this op; instantiating it with an MX endpoint is unsupported by design.
 *
 * @tparam SRC_FMT: Source data format (the format currently in Dest).
 * @tparam DST_FMT: Destination data format to convert each element to.
 * @tparam ITERATIONS: Number of SFPU passes (each covers SFP_ROWS rows) needed to span the tile.
 * @note Call @ref init_typecast first to program the ADDR_MOD_6 every path stores through,
 *       including the dedicated UInt16 → Float32 kernel.
 */
template <DataFormat SRC_FMT, DataFormat DST_FMT, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_typecast() {
    if constexpr (SRC_FMT == DataFormat::UInt16 && DST_FMT == DataFormat::Float32) {
        // UInt16 in a 32-bit Dest word: load the low 16 bits zero-extended and store fp32.
        _calculate_typecast_uint16_to_fp32_<ITERATIONS>();
        return;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_typecast_arith_sfp_rows_<SRC_FMT, DST_FMT>();
    }
}

/**
 * @brief SrcS typecast op type from the format of LAYOUT to the format of OUT_LAYOUT; Sfpi only.
 *
 * @note Both layouts must have the SrcS width: F16a with F16b, F32 with I32. An I32 slice holds sign-magnitude.
 */
template <sfpi::DataLayout LAYOUT, sfpi::DataLayout OUT_LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using TypecastSrcs = SrcsUnary<
    TypecastMath<SrcsLayout<LAYOUT>::format, SrcsLayout<OUT_LAYOUT>::format, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>(),
    OUT_LAYOUT>;

}  // namespace sfpu
}  // namespace ckernel

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Format classes of the typecast datapath: a float is converted as fp32 and an int as sign-magnitude int32.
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

// SFPLOAD / SFPSTORE layout of a typecast endpoint; FSrcB for a format with no SFPU mode (fp8, MX, 4-bit ints).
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

// SFPI vector type the layout of FMT loads and stores.
template <DataFormat FMT>
using _typecast_value_t_ = layout_value_t<_typecast_layout_<FMT>()>;

// An 8-bit integer result in a 32-bit Dest is a whole Int32 word, sign-magnitude for Int8 and the value for UInt8:
// the packer reads the tile as Int32 and narrows it to the L1 format.
template <DataFormat FMT, bool EN_32BIT_DEST>
inline constexpr bool _typecast_is_word_int8_() {
    return EN_32BIT_DEST && _typecast_is_int8_<FMT>();
}

// SFPSTORE layout of a typecast result: I32 for the whole-word 8-bit result, else the layout of FMT.
template <DataFormat FMT, bool EN_32BIT_DEST>
inline constexpr sfpi::DataLayout _typecast_result_layout_() {
    return _typecast_is_word_int8_<FMT, EN_32BIT_DEST>() ? sfpi::DataLayout::I32 : _typecast_layout_<FMT>();
}

// SFPI vector type the result layout of FMT stores.
template <DataFormat FMT, bool EN_32BIT_DEST>
using _typecast_result_t_ = layout_value_t<_typecast_result_layout_<FMT, EN_32BIT_DEST>()>;

// fp32 -> fp16 narrow to the fp16a/fp16b of the destination format, round to nearest even.
template <DataFormat DST_FMT>
sfpi_inline sfpi::vFloat _typecast_narrow_to_fp16_(sfpi::vFloat value) {
    using fp16_t = std::conditional_t<DST_FMT == DataFormat::Float16, sfpi::vFloat16a, sfpi::vFloat16b>;
    return sfpi::convert<fp16_t>(value, sfpi::RoundMode::NearestEven);
}

// sign-magnitude int32 -> 8-bit int, signed or unsigned by the destination format, round to nearest even.
template <DataFormat DST_FMT>
sfpi_inline auto _typecast_narrow_to_int8_(sfpi::vInt value) {
    if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
        return sfpi::int32_to_uint8(value, 0u, sfpi::RoundMode::NearestEven);
    } else {
        return sfpi::int32_to_int8(value, 0u, sfpi::RoundMode::NearestEven);
    }
}

// The value loaded with the layout of FMT, as VTYPE; a two's-complement Int32 (Dest) is cast to sign-magnitude.
template <typename VTYPE, DataFormat FMT, bool SIGN_MAGNITUDE_FORMAT>
sfpi_inline VTYPE _typecast_loaded_as_(_typecast_value_t_<FMT> value) {
    if constexpr (FMT == DataFormat::Int32 && !SIGN_MAGNITUDE_FORMAT) {
        return sfpi::as<VTYPE>(sfpi::convert<sfpi::vSMag>(value));
    } else {
        return sfpi::as<VTYPE>(value);
    }
}

// The value the result layout stores; an Int32 result is cast to two's complement unless SIGN_MAGNITUDE_FORMAT, a
// whole-word 8-bit result is kept as it is.
template <DataFormat FMT, bool SIGN_MAGNITUDE_FORMAT, bool EN_32BIT_DEST, typename TYPE>
sfpi_inline _typecast_result_t_<FMT, EN_32BIT_DEST> _typecast_stored_as_(TYPE value) {
    if constexpr (FMT == DataFormat::Int32 && !SIGN_MAGNITUDE_FORMAT) {
        return sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(value));
    } else {
        return sfpi::as<_typecast_result_t_<FMT, EN_32BIT_DEST>>(value);
    }
}

// One row from SRC_FMT to DST_FMT; the (src, dst) classes pick the sequence:
//   float->float : narrow via convert<fp16> (-> fp16), else store the loaded fp32 as-is.
//   float->int   : one SFP_STOCH_RND to the narrow int (it rounds the full float and saturates).
//                  Int32 has no such mode. Below 32767.5, SFPCAST keeps only 8 fraction bits, so
//                  that range uses the int16 convert. From 32767.5 up a float32 has no finer bit.
//                  Float16_b already has only those 8 bits, so it stays on SFPCAST.
//   int->float   : convert<vFloat> int32 -> fp32, then narrow via convert<fp16> for an fp16 dst.
//   int->int     : unsigned destinations clamp negatives to 0, then narrow to 8-bit if needed.
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool SIGN_MAGNITUDE_FORMAT, bool EN_32BIT_DEST>
sfpi_inline _typecast_result_t_<DST_FMT, EN_32BIT_DEST> _typecast_convert_(_typecast_value_t_<SRC_FMT> in) {
    constexpr bool src_float = _typecast_is_float_<SRC_FMT>();
    constexpr bool dst_float = _typecast_is_float_<DST_FMT>();

    if constexpr (src_float && dst_float) {
        sfpi::vFloat value = _typecast_loaded_as_<sfpi::vFloat, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            value = _typecast_narrow_to_fp16_<DST_FMT>(value);
        }
        return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(value);
    } else if constexpr (src_float && !dst_float) {
        // Narrow modes round the whole float and saturate. Unsigned modes drop the sign, so the ReLU stays.
        sfpi::vFloat value = _typecast_loaded_as_<sfpi::vFloat, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);

        if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
            value = sfpi::rectified_linear_unit(value);
        }

        if constexpr (DST_FMT == DataFormat::Int8) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(
                sfpi::convert<sfpi::vSMag8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt8) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(
                sfpi::convert<sfpi::vUInt8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int16) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(
                sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt16) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(
                sfpi::convert<sfpi::vUInt16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int32) {
            // Float16_b (and MX, routed as Float16_b) has at most 8 significant bits, so the int16
            // convert cannot change a non-NaN result. Keep the single SFPCAST. This holds in a 32-bit
            // Dest too, where the value is loaded as fp32 but its low mantissa bits are zero.
            if constexpr (SRC_FMT == DataFormat::Float16_b) {
                return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(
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
                return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(int_value);
            }
        } else {
            sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(int_value);
        }
    } else if constexpr (!src_float && dst_float) {
        sfpi::vSMag int_value = _typecast_loaded_as_<sfpi::vSMag, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);
        sfpi::vFloat float_value = sfpi::convert<sfpi::vFloat>(int_value, sfpi::RoundMode::NearestEven);
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            float_value = _typecast_narrow_to_fp16_<DST_FMT>(float_value);
        }
        return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(float_value);
    } else {
        // 8-bit dst rounds-and-narrows; a 16-bit dst is narrowed by the store sfpmem mode.
        // int32_to_uint8 and the unsigned store drop the sign. Clamp first, as the float path ReLUs.
        sfpi::vInt value = _typecast_loaded_as_<sfpi::vInt, SRC_FMT, SIGN_MAGNITUDE_FORMAT>(in);
        if constexpr (_typecast_is_unsigned_int_<DST_FMT>() && !_typecast_is_unsigned_int_<SRC_FMT>()) {
            v_if(value < 0) { value = 0; }
            v_endif;
        }
        if constexpr (_typecast_is_int8_<DST_FMT>()) {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(
                _typecast_narrow_to_int8_<DST_FMT>(value));
        } else {
            return _typecast_stored_as_<DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(value);
        }
    }
}

// Typecast math policy. SIGN_MAGNITUDE_FORMAT: an Int32 endpoint is sign-magnitude (SrcS, or Dest after the FPU).
// EN_32BIT_DEST: the register is 32-bit, so an 8-bit result is a whole word (_typecast_is_word_int8_).
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool SIGN_MAGNITUDE_FORMAT = false, bool EN_32BIT_DEST = false>
struct TypecastMath {
    using value_type = _typecast_value_t_<SRC_FMT>;
    using result_type = _typecast_result_t_<DST_FMT, EN_32BIT_DEST>;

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
        return _typecast_convert_<SRC_FMT, DST_FMT, SIGN_MAGNITUDE_FORMAT, EN_32BIT_DEST>(in);
    }
};

// Program ADDR_MOD_6 (Dest += SFP_ROWS on store) and the float -> Int32 bound; call before calculate_typecast.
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

// One row from SRC_FMT to DST_FMT; the ADDR_MOD_6 store also advances Dest, so the loop issues no increment.
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST>
sfpi_inline void _calculate_typecast_arith_sfp_rows_() {
    using Math = TypecastMath<SRC_FMT, DST_FMT, false /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>;
    // A bf16 tile in a 32-bit Dest is a full fp32: a source came through SrcA and the packer reads a result as
    // fp32. The bf16 load and store modes read and write wrong values there past the first tile.
    constexpr sfpi::DataLayout in_layout =
        EN_32BIT_DEST && SRC_FMT == DataFormat::Float16_b ? sfpi::DataLayout::F32 : _typecast_layout_<SRC_FMT>();
    constexpr sfpi::DataLayout out_layout = EN_32BIT_DEST && DST_FMT == DataFormat::Float16_b
                                                ? sfpi::DataLayout::F32
                                                : _typecast_result_layout_<DST_FMT, EN_32BIT_DEST>();
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<in_layout, _typecast_value_t_<SRC_FMT>>>;
    using Output =
        SfpuOperand<SfpuReg::Dest, SfpiFormat<out_layout, _typecast_result_t_<DST_FMT, EN_32BIT_DEST>, ADDR_MOD_6>>;
    calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Output{}, Input{});
}

// Cast a Dest tile in place from SRC_FMT to DST_FMT; call init_typecast first. MX casts are a datacopy, not this op.
// EN_32BIT_DEST: Dest is in 32-bit mode: a bf16 source is loaded as fp32, a bf16 result is stored as fp32 and an
// 8-bit result as a whole 32-bit word.
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_typecast() {
    if constexpr (SRC_FMT == DataFormat::UInt16 && DST_FMT == DataFormat::Float32) {
        // UInt16 in a 32-bit Dest word: load the low 16 bits zero-extended and store fp32.
        _calculate_typecast_uint16_to_fp32_<ITERATIONS>();
        return;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_typecast_arith_sfp_rows_<SRC_FMT, DST_FMT, EN_32BIT_DEST>();
    }
}

// Data format a typecast layout stands for (the inverse of _typecast_layout_); Invalid for a layout with none.
template <sfpi::DataLayout LAYOUT>
inline constexpr DataFormat _typecast_format_() {
    return LAYOUT == sfpi::DataLayout::F16a                                      ? DataFormat::Float16
           : LAYOUT == sfpi::DataLayout::F16b                                    ? DataFormat::Float16_b
           : LAYOUT == sfpi::DataLayout::F32                                     ? DataFormat::Float32
           : LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32 ? DataFormat::Int32
           : LAYOUT == sfpi::DataLayout::SM16                                    ? DataFormat::Int16
           : LAYOUT == sfpi::DataLayout::SM8                                     ? DataFormat::Int8
           : LAYOUT == sfpi::DataLayout::U16                                     ? DataFormat::UInt16
           : LAYOUT == sfpi::DataLayout::U8                                      ? DataFormat::UInt8
                                                                                 : DataFormat::Invalid;
}

// Math of op::Typecast<TO> on Dest and SrcS: from the format of LAYOUT to the format of TO, stored with TO. SM32 on
// either end marks every Int32 end sign-magnitude, so there is no math between I32 and SM32 (it would be a raw
// copy). A 32-bit input layout (F32, I32, SM32) says the register is 32-bit: TO = SM8 / U8 is then stored as a
// whole I32 word (out_is_word).
template <sfpi::DataLayout TO, sfpi::DataLayout LAYOUT>
struct math_for<op::Typecast<TO>, LAYOUT> {
    static constexpr DataFormat src_format = _typecast_format_<LAYOUT>();
    static constexpr DataFormat dst_format = _typecast_format_<TO>();
    static constexpr bool is_32bit =
        LAYOUT == sfpi::DataLayout::F32 || LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32;
    static constexpr bool is_int32_recode = (LAYOUT == sfpi::DataLayout::I32 && TO == sfpi::DataLayout::SM32) ||
                                            (LAYOUT == sfpi::DataLayout::SM32 && TO == sfpi::DataLayout::I32);
    using type = std::conditional_t<
        src_format == DataFormat::Invalid || dst_format == DataFormat::Invalid || is_int32_recode,
        NoMath,
        TypecastMath<
            src_format,
            dst_format,
            LAYOUT == sfpi::DataLayout::SM32 || TO == sfpi::DataLayout::SM32,
            _typecast_is_word_int8_<dst_format, is_32bit>()>>;
    static constexpr bool out_is_word = _typecast_is_word_int8_<dst_format, is_32bit>();
    static constexpr sfpi::DataLayout out_layout = out_is_word ? sfpi::DataLayout::I32 : TO;
};

/** @brief Dest typecast op type for two's-complement Int32: the ADDR_MOD_6 loop, see @ref calculate_typecast. */
template <
    DataFormat SRC_FMT,
    DataFormat DST_FMT,
    bool EN_32BIT_DEST,
    sfpi::DataLayout LAYOUT,
    int ITERATIONS,
    trisc::DstTileShape TILE_SHAPE,
    sfpi::DataLayout OUT_LAYOUT>
struct SfpuDestOp<
    TypecastMath<SRC_FMT, DST_FMT, false /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>,
    LAYOUT,
    ITERATIONS,
    TILE_SHAPE,
    OUT_LAYOUT>
    : SfpuDestOpBase<
          SfpuDestOp<
              TypecastMath<SRC_FMT, DST_FMT, false /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>,
              LAYOUT,
              ITERATIONS,
              TILE_SHAPE,
              OUT_LAYOUT>,
          1 /*ARITY*/> {
    static_assert(
        LAYOUT == _typecast_layout_<SRC_FMT>() && OUT_LAYOUT == _typecast_result_layout_<DST_FMT, EN_32BIT_DEST>(),
        "the layouts of a Dest typecast are those of its formats");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { init_typecast(); }
    // F32 and I32 tiles say Dest is 32-bit: a bf16 result is stored as fp32 there.
    static constexpr bool bf16_as_fp32 =
        DST_FMT == DataFormat::Float16_b && (LAYOUT == sfpi::DataLayout::F32 || LAYOUT == sfpi::DataLayout::I32);
    static void calculate() {
        if constexpr (SRC_FMT == DataFormat::UInt16 && DST_FMT == DataFormat::Float32) {
            // calculate_typecast has rows of its own for this pair; the op type runs the TypecastMath rows.
            detail::DestLoop<
                1 /*ARITY*/,
                TypecastMath<SRC_FMT, DST_FMT, false /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>,
                LAYOUT,
                OUT_LAYOUT,
                ITERATIONS,
                TILE_SHAPE>::calculate();
        } else {
            calculate_typecast<SRC_FMT, DST_FMT, EN_32BIT_DEST || bf16_as_fp32, ITERATIONS>();
        }
    }
};

/** @brief Dest typecast op type from SM32 tiles to bf16: SM32 tiles say Dest is 32-bit, so the result is stored as
 *         fp32, as above. */
template <bool EN_32BIT_DEST, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<
    TypecastMath<DataFormat::Int32, DataFormat::Float16_b, true /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>,
    sfpi::DataLayout::I32,
    ITERATIONS,
    TILE_SHAPE,
    sfpi::DataLayout::F16b>
    : SfpuDestOp<
          TypecastMath<DataFormat::Int32, DataFormat::Float16_b, true /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>,
          sfpi::DataLayout::I32,
          ITERATIONS,
          TILE_SHAPE,
          sfpi::DataLayout::F32> {};

}  // namespace sfpu
}  // namespace ckernel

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

// SFPSTORE layout of a typecast result: I32 for the whole-word 8-bit result, F32 for a bf16 result in a 32-bit
// register (the packer reads it as fp32; the bf16 store mode writes wrong values there past the first tile), else
// the layout of FMT.
template <DataFormat FMT, bool EN_32BIT_DEST>
inline constexpr sfpi::DataLayout _typecast_result_layout_() {
    return _typecast_is_word_int8_<FMT, EN_32BIT_DEST>()   ? sfpi::DataLayout::I32
           : EN_32BIT_DEST && FMT == DataFormat::Float16_b ? sfpi::DataLayout::F32
                                                           : _typecast_layout_<FMT>();
}

// SFPI vector type the result layout of FMT stores.
template <DataFormat FMT, bool EN_32BIT_DEST>
using _typecast_result_t_ = layout_value_t<_typecast_result_layout_<FMT, EN_32BIT_DEST>()>;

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
    // Largest |x| whose nearest-even result still fits the int16 convert, which saturates at 32767.
    // 32768 stays on SFPCAST. Loaded once: the immediate does not fit one SFPLOADI.
    // Float16_b does not read it.
    sfpi::vConstFloatPrgm0 = 32767.5f;
}

// Load one SFPU pass worth of rows from Dest as VTYPE (vFloat for floats, vSMag/vInt for ints —
// ints load as sign-magnitude int32, and unsigned sources zero-extend so the sign-mag view stays
// non-negative). Native Int32 is two's complement in Dest (unpack-to-dest copies the L1 bits), so
// it is cast to sign-magnitude on the way in.
// A bf16 source in a 32-bit Dest came through SrcA (operand_fits_unpack_to_dest is false for it), so Dest holds
// it as a full fp32: load it as fp32, mirroring the store. The bf16 load mode reads wrong values from a 32-bit
// Dest past its first tile. Float16 is not handled: it is being deprecated.
template <typename VTYPE, DataFormat FMT, bool EN_32BIT_DEST>
inline VTYPE _typecast_load_() {
    if constexpr (EN_32BIT_DEST && FMT == DataFormat::Float16_b) {
        return sfpi::as<VTYPE>(sfpi::vFloat(sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>()));
    } else if constexpr (
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
        FMT == DataFormat::Tf32) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Float16     ? sfpi::DataLayout::F16a
                                            : FMT == DataFormat::Float16_b ? sfpi::DataLayout::F16b
                                            : FMT == DataFormat::Float32 || FMT == DataFormat::Tf32
                                                ? sfpi::DataLayout::F32
                                                : sfpi::DataLayout::None;
        return sfpi::as<VTYPE>(sfpi::vFloat(sfpi::dst_reg[0].mode<layout>()));
    } else if constexpr (FMT == DataFormat::Int32) {
        const sfpi::vInt value = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        return sfpi::as<VTYPE>(sfpi::convert<sfpi::vSMag>(value));
    } else if constexpr (FMT == DataFormat::Int16 || FMT == DataFormat::Int8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Int16 ? sfpi::DataLayout::SM16 : sfpi::DataLayout::SM8;
        return sfpi::as<VTYPE>(sfpi::vSMag(sfpi::dst_reg[0].mode<layout>()));
    } else if constexpr (FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::UInt16  ? sfpi::DataLayout::U16
                                            : FMT == DataFormat::UInt8 ? sfpi::DataLayout::U8
                                                                       : sfpi::DataLayout::None;
        return sfpi::as<VTYPE>(sfpi::vUInt(sfpi::dst_reg[0].mode<layout>()));
    } else {
        // No dedicated SFPU mode (fp8, MX block formats, 4-bit ints): fall back to the implied/
        // default register-file format. Matches the runtime overload's default case.
        return sfpi::as<VTYPE>(sfpi::vFloat(sfpi::dst_reg[0].mode<sfpi::DataLayout::FSrcB>()));
    }
}

// ADDR_MOD_6 post-increments Dest by one SFPU pass (SFP_ROWS), so the store both writes the result
// and advances to the next pair of rows — replacing the per-iteration _incr_counters_. Requires
// init_typecast to have programmed ADDR_MOD_6. An Int32 result arrives sign-magnitude and is stored
// as two's complement, the native Int32 Dest/L1 encoding.
// In a 32-bit Dest an 8-bit result is stored as a whole word, sign-magnitude for Int8, because the
// packer reads it as Int32 and narrows it to the L1 format.
// A 32-bit Dest holds fp32 for the packer, so a bf16 result (already rounded to bf16) is stored as
// fp32 there: the bf16 store mode writes wrong values into a 32-bit Dest past its first tile.
template <DataFormat FMT, bool EN_32BIT_DEST, typename TYPE>
inline void _typecast_store_(TYPE value) {
    if constexpr (EN_32BIT_DEST && FMT == DataFormat::Float16_b) {
        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(value);
    } else if constexpr (
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
        FMT == DataFormat::Tf32) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Float16     ? sfpi::DataLayout::F16a
                                            : FMT == DataFormat::Float16_b ? sfpi::DataLayout::F16b
                                            : FMT == DataFormat::Float32 || FMT == DataFormat::Tf32
                                                ? sfpi::DataLayout::F32
                                                : sfpi::DataLayout::None;
        sfpi::dst_reg[0].mode<layout>(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(value);
    } else if constexpr (FMT == DataFormat::Int32) {
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) =
            sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(value));
    } else if constexpr (EN_32BIT_DEST && (FMT == DataFormat::Int8 || FMT == DataFormat::UInt8)) {
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = sfpi::as<sfpi::vInt>(value);
    } else if constexpr (FMT == DataFormat::Int16 || FMT == DataFormat::Int8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Int16 ? sfpi::DataLayout::SM16 : sfpi::DataLayout::SM8;
        sfpi::dst_reg[0].mode<layout>(ADDR_MOD_6) = sfpi::as<sfpi::vSMag>(value);
    } else if constexpr (FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::UInt16  ? sfpi::DataLayout::U16
                                            : FMT == DataFormat::UInt8 ? sfpi::DataLayout::U8
                                                                       : sfpi::DataLayout::None;
        sfpi::dst_reg[0].mode<layout>(ADDR_MOD_6) = sfpi::as<sfpi::vUInt>(value);
    } else {
        // No dedicated SFPU mode (fp8, MX block formats, 4-bit ints): fall back to the implied/
        // default register-file format. Matches the runtime overload's default case.
        sfpi::dst_reg[0].mode<sfpi::DataLayout::FSrcB>(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(value);
    }
}

// Int8 as two's complement bytes (the ttnn INT8 layout, carried in a UInt8 circular buffer so that the
// unpacker hands the raw byte over zero-extended). The native Int8 load above would read that byte as
// sign-magnitude. Load it as U8 (0..255) and sign-extend, then convert to the sign-magnitude int32 that
// the typecast sequences work on. -128 is exact on this path.
template <typename VTYPE>
inline VTYPE _typecast_load_int8_twos_complement_() {
    sfpi::vInt value = sfpi::as<sfpi::vInt>(sfpi::vUInt(sfpi::dst_reg[0].mode<sfpi::DataLayout::U8>()));
    v_if(value > 127) { value = value - 256; }
    v_endif;
    return sfpi::as<VTYPE>(sfpi::convert<sfpi::vSMag>(value));
}

// _typecast_load_, except that an Int8 source is read as two's complement bytes when INT8_TWOS_COMPLEMENT.
template <typename VTYPE, DataFormat FMT, bool EN_32BIT_DEST, bool INT8_TWOS_COMPLEMENT>
inline VTYPE _typecast_load_src_() {
    if constexpr (INT8_TWOS_COMPLEMENT && FMT == DataFormat::Int8) {
        return _typecast_load_int8_twos_complement_<VTYPE>();
    } else {
        return _typecast_load_<VTYPE, FMT, EN_32BIT_DEST>();
    }
}

// Store a sign-magnitude int32 as a two's complement Int8 byte for a UInt8 circular buffer: the value
// saturates to [-128, 127], and the byte is stored like a UInt8 result (a whole 0..255 word in a 32-bit Dest).
//
// Both clamps are integer compares inside v_if whose value is discarded. sfpi can lower such a compare to
// sfpiadd with a destination of L8 or above, whose condition code never commits: the v_if body would then
// run on every lane and every output would be -128. sfpi 8.5.0, 8.6.0 and 8.7.0 emit SFPGT followed by
// SFPENCC for each clamp, so the body runs only on the lanes that compare true. That lowering belongs to the
// toolchain: after an sfpi upgrade, check the disassembly of this function for SFPGT and SFPENCC.
template <bool EN_32BIT_DEST>
inline void _typecast_store_int8_twos_complement_(sfpi::vSMag value) {
    sfpi::vInt twos = sfpi::convert<sfpi::vInt>(value);
    v_if(twos > 127) { twos = 127; }
    v_endif;
    v_if(twos < -128) { twos = -128; }
    v_endif;
    _typecast_store_<DataFormat::UInt8, EN_32BIT_DEST>(twos & 0xFF);
}

// fp32 -> fp16 narrow, picking the fp16a/fp16b variant from the destination format. Round-nearest-
// even matches the validated TTI encoding (the immediate-descale path is int-only and unused here).
template <DataFormat DST_FMT>
inline sfpi::vFloat _typecast_narrow_to_fp16_(sfpi::vFloat value) {
    using fp16_t = std::conditional_t<DST_FMT == DataFormat::Float16, sfpi::vFloat16a, sfpi::vFloat16b>;
    return sfpi::convert<fp16_t>(value, sfpi::RoundMode::NearestEven);
}

// sign-mag int32 -> 8-bit int round-and-narrow (the proven INT32_TO_(U)INT8 path), picking the
// unsigned/signed variant from the destination format. Round-nearest-even matches the TTI baseline.
template <DataFormat DST_FMT>
inline auto _typecast_narrow_to_int8_(sfpi::vInt value) {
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

// Typecast math policy. SIGN_MAGNITUDE_FORMAT: an Int32 endpoint is sign-magnitude (Dest after the FPU).
// EN_32BIT_DEST: the register is 32-bit, so an 8-bit result is a whole word (_typecast_is_word_int8_) and a bf16
// result is stored as fp32 (_typecast_result_layout_).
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

// Convert one SFPU pass worth of rows from SRC_FMT to DST_FMT. The (src,dst) classes pick the
// sequence (load to fp32 for floats, to sign-mag int32 for ints; store sfpmem mode sets the output):
//   float->float : narrow via convert<fp16> (-> fp16), else store the loaded fp32 as-is.
//   float->int   : one SFP_STOCH_RND to the narrow int (it rounds the full float and saturates).
//                  Int32 has no such mode. Below 32767.5, SFPCAST keeps only 8 fraction bits, so
//                  that range uses the int16 convert. From 32767.5 up a float32 has no finer bit.
//                  Float16_b already has only those 8 bits, so it stays on SFPCAST.
//   int->float   : convert<vFloat> int32 -> fp32, then narrow via convert<fp16> for an fp16 dst.
//   int->int     : unsigned destinations clamp negatives to 0, then narrow to 8-bit if needed.
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST, bool INT8_TWOS_COMPLEMENT>
inline void _calculate_typecast_arith_sfp_rows_() {
    constexpr bool src_float = _typecast_is_float_<SRC_FMT>();
    constexpr bool dst_float = _typecast_is_float_<DST_FMT>();
    constexpr bool dst_int8_twos = INT8_TWOS_COMPLEMENT && DST_FMT == DataFormat::Int8;

    if constexpr (src_float && dst_float) {
        sfpi::vFloat value = _typecast_load_<sfpi::vFloat, SRC_FMT, EN_32BIT_DEST>();
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            value = _typecast_narrow_to_fp16_<DST_FMT>(value);
        }
        _typecast_store_<DST_FMT, EN_32BIT_DEST>(value);
    } else if constexpr (src_float && !dst_float) {
        // Narrow modes round the whole float and saturate. Unsigned modes drop the sign, so the ReLU stays.
        sfpi::vFloat value = _typecast_load_<sfpi::vFloat, SRC_FMT, EN_32BIT_DEST>();

        if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
            value = sfpi::rectified_linear_unit(value);
        }

        if constexpr (dst_int8_twos) {
            // Round the whole float into the int16 range, then saturate to the Int8 range in two's complement.
            _typecast_store_int8_twos_complement_<EN_32BIT_DEST>(
                sfpi::as<sfpi::vSMag>(sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven)));
        } else if constexpr (DST_FMT == DataFormat::Int8) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vSMag8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt8) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vUInt8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int16) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt16) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vUInt16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int32) {
            // Float16_b (and MX, routed as Float16_b) has at most 8 significant bits, so the int16
            // convert cannot change a non-NaN result. Keep the single SFPCAST. This holds in a 32-bit
            // Dest too, where the value is loaded as fp32 but its low mantissa bits are zero.
            if constexpr (SRC_FMT == DataFormat::Float16_b) {
                _typecast_store_<DST_FMT, EN_32BIT_DEST>(
                    sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven));
            } else {
                // Only |x| < 32767.5 can have a fraction bit finer than 1/256, and that is the range
                // mode 7 covers. 32767.5 itself rounds to 32768, which mode 7 cannot hold.
                sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
                v_if(sfpi::abs(value) < sfpi::vConstFloatPrgm0) {
                    int_value =
                        sfpi::as<sfpi::vSMag>(sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
                }
                v_endif
                _typecast_store_<DST_FMT, EN_32BIT_DEST>(int_value);
            }
        } else {
            sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(int_value);
        }
    } else if constexpr (!src_float && dst_float) {
        sfpi::vSMag int_value = _typecast_load_src_<sfpi::vSMag, SRC_FMT, EN_32BIT_DEST, INT8_TWOS_COMPLEMENT>();
        sfpi::vFloat float_value = sfpi::convert<sfpi::vFloat>(int_value, sfpi::RoundMode::NearestEven);
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            float_value = _typecast_narrow_to_fp16_<DST_FMT>(float_value);
        }
        _typecast_store_<DST_FMT, EN_32BIT_DEST>(float_value);
    } else {
        // 8-bit dst rounds-and-narrows; a 16-bit dst is narrowed by the store sfpmem mode.
        // int32_to_uint8 and the unsigned store drop the sign. Clamp first, as the float path ReLUs.
        sfpi::vInt value = _typecast_load_src_<sfpi::vInt, SRC_FMT, EN_32BIT_DEST, INT8_TWOS_COMPLEMENT>();
        if constexpr (_typecast_is_unsigned_int_<DST_FMT>() && !_typecast_is_unsigned_int_<SRC_FMT>()) {
            v_if(value < 0) { value = 0; }
            v_endif
        }
        if constexpr (dst_int8_twos) {
            _typecast_store_int8_twos_complement_<EN_32BIT_DEST>(sfpi::as<sfpi::vSMag>(value));
        } else if constexpr (_typecast_is_int8_<DST_FMT>()) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(_typecast_narrow_to_int8_<DST_FMT>(value));
        } else {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(value);
        }
    }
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
 * @tparam EN_32BIT_DEST: Set when Dest is in 32-bit mode. A bf16 source is then loaded as fp32, and a bf16
 *         result is stored as fp32 and an 8-bit result as a whole 32-bit word.
 * @tparam ITERATIONS: Number of SFPU passes (each covers SFP_ROWS rows) needed to span the tile.
 * @tparam INT8_TWOS_COMPLEMENT: An Int8 endpoint is two's complement bytes held in a UInt8 circular buffer
 *         (the ttnn INT8 layout, and the Wormhole/Blackhole one); the result saturates to [-128, 127]. Pass
 *         false for an Int8 circular buffer, whose bytes are sign-magnitude, the native Int8 Dest format
 *         with range [-127, 127]. Has no effect when neither endpoint is Int8.
 * @note Call @ref init_typecast first to program the ADDR_MOD_6 every path stores through,
 *       including the dedicated UInt16 → Float32 kernel.
 */
template <
    DataFormat SRC_FMT,
    DataFormat DST_FMT,
    bool EN_32BIT_DEST,
    int ITERATIONS = SFPU_ITERATIONS,
    bool INT8_TWOS_COMPLEMENT = true>
inline void calculate_typecast() {
    if constexpr (SRC_FMT == DataFormat::UInt16 && DST_FMT == DataFormat::Float32) {
        // UInt16 in a 32-bit Dest word: load the low 16 bits zero-extended and store fp32.
        _calculate_typecast_uint16_to_fp32_<ITERATIONS>();
        return;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_typecast_arith_sfp_rows_<SRC_FMT, DST_FMT, EN_32BIT_DEST, INT8_TWOS_COMPLEMENT>();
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
// whole I32 word (out_is_word) and TO = F16b, rounded to bf16, as F32.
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
            is_32bit>>;
    static constexpr bool out_is_word = _typecast_is_word_int8_<dst_format, is_32bit>();
    static constexpr sfpi::DataLayout out_layout = out_is_word ? sfpi::DataLayout::I32
                                                   : is_32bit && dst_format == DataFormat::Float16_b
                                                       ? sfpi::DataLayout::F32
                                                       : TO;
};

/** @brief Dest typecast op type for two's-complement Int32, on an ADDR_MOD_6 row loop. */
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

    // Programs ADDR_MOD_6 (Dest += SFP_ROWS on store) and the float -> Int32 bound.
    static void init_op() {
        addr_mod_t{
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = ckernel::math::SFP_ROWS},
        }
            .set(ADDR_MOD_6);
        // The bound is the same for every pair that reads it.
        TypecastMath<DataFormat::Float32, DataFormat::Int32>::init_op();
    }

    // Cast a Dest tile in place from SRC_FMT to DST_FMT. MX casts are a datacopy, not this op.
    // EN_32BIT_DEST: Dest is in 32-bit mode: a bf16 source is loaded as fp32, a bf16 result is stored as fp32 and an
    // 8-bit result as a whole 32-bit word.
    static void calculate() {
        if constexpr (SRC_FMT == DataFormat::UInt16 && DST_FMT == DataFormat::Float32) {
            // This pair runs the TypecastMath rows of the shared Dest loop.
            detail::DestLoop<
                1 /*ARITY*/,
                TypecastMath<SRC_FMT, DST_FMT, false /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>,
                LAYOUT,
                OUT_LAYOUT,
                ITERATIONS,
                TILE_SHAPE>::calculate();
            return;
        }
        using Math = TypecastMath<SRC_FMT, DST_FMT, false /*SIGN_MAGNITUDE_FORMAT*/, EN_32BIT_DEST>;
        // A bf16 tile in a 32-bit Dest is a full fp32: a source came through SrcA and the packer reads a result as
        // fp32. The bf16 load and store modes read and write wrong values there past the first tile.
        constexpr sfpi::DataLayout in_layout =
            EN_32BIT_DEST && SRC_FMT == DataFormat::Float16_b ? sfpi::DataLayout::F32 : _typecast_layout_<SRC_FMT>();
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<in_layout, _typecast_value_t_<SRC_FMT>>>;
        using Output =
            SfpuOperand<SfpuReg::Dest, SfpiFormat<OUT_LAYOUT, _typecast_result_t_<DST_FMT, EN_32BIT_DEST>, ADDR_MOD_6>>;
        // One row per pass; the ADDR_MOD_6 store also advances Dest, so the loop issues no increment.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Output{}, Input{});
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel

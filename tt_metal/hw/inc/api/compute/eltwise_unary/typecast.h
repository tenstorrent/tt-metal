// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#ifndef ARCH_QUASAR
#include "ckernel_sfpu_round_to_bfp.h"
#endif
#include "ckernel_sfpu_typecast.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

#ifdef ARCH_QUASAR
namespace detail {
// Float16_b <-> Float32 does not need an SFPU op. Dest already holds the value as Float32 (widen by
// setting Dest to 32-bit; narrow by letting the packer emit Float16_b from that Float32 Dest).
inline constexpr bool _typecast_is_sfpu_no_op_(DataFormat src, DataFormat dst) {
    return (src == DataFormat::Float16_b && dst == DataFormat::Float32) ||
           (src == DataFormat::Float32 && dst == DataFormat::Float16_b);
}
}  // namespace detail
#endif

// clang-format off
/**
 * Performs an elementwise typecast operation on the input.
 * Supports following typecasts:
 *  Float16_b <-> Float32
 *  Float16_b <-> Int32
 *  Float16_b <-> UInt16
 *  Float16_b <-> UInt32
 *  Float16_b <-> UInt8
 *  Float16_b <-> Int8
 *  Float32 <-> Int32
 *  Float32 <-> UInt16
 *  Float32 <-> UInt32
 *  Float32 <-> UInt8
 *  Float32 <-> Int8
 *  Bfp8_b <-> Int32
 *  Bfp8_b <-> UInt16
 *  Bfp8_b <-> UInt32
 *  Bfp8_b <-> UInt8
 *  Bfp8_b <-> Int8
 *  Bfp8_b <-> Float16_b
 *  Bfp8_b <-> Float32
 *  Bfp4_b <-> Int32
 *  Bfp4_b <-> UInt16
 *  Bfp4_b <-> UInt32
 *  Bfp4_b <-> UInt8
 *  Bfp4_b <-> Int8
 *  Bfp4_b <-> Bfp8_b
 *  Bfp4_b <-> Float16_b
 *  Bfp4_b <-> Float32
 *  UInt16 <-> UInt32
 *  UInt16 <-> Int32
 *  UInt16 <-> UInt8
 *  UInt16 <-> Int8
 *  Int32 <-> Int8
 *  UInt32 <-> Int8
 *  UInt8 <-> Int8
 *
 * For input/output to be UInt32, Int32, or Float32, Dest must be in 32 bit mode.
 *
 * On Quasar, an Int8, Int16, or UInt8 source must be unpacked to Dest. typecast_tile static_asserts
 * UnpackToDestEn for those sources. The SM8 / SM16 / U8 load decodes the datum in place, and an
 * FPU widen first makes that load read the wrong bits.
 *
 * Int8 takes a different circular-buffer convention per architecture, because the two SFPU
 * implementations disagree on how an Int8 byte in L1 is encoded:
 *  - Wormhole/Blackhole: declare the circular buffers as UInt8 instead of Int8, so the raw 2's
 *    complement byte is zero-extended instead of being decoded as sign-magnitude, and put Dest in
 *    32 bit mode, which is enforced by a static_assert. The kernels below do the sign handling
 *    themselves on that raw byte.
 *  - Quasar: declare the circular buffers as UInt8, as on Wormhole/Blackhole, and unpack the source to Dest.
 *    An Int8 endpoint is then raw 2's complement bytes (the ttnn INT8 layout): the source byte is read as
 *    U8 and sign-extended, the result is saturated to [-128, 127] and written as a 2's complement byte.
 *  - Quasar with INT8_TWOS_COMPLEMENT = false: declare the circular buffers as Int8. Int8 is a native Dest
 *    format there and its datums are sign-magnitude, which is what the SM8 load and store decode, so the
 *    byte needs no reinterpretation on that path. Sign-magnitude has no -128, so the range is [-127, 127].
 *    In a 32-bit Dest the datum is a whole word the packer reads as Int32 instead (#67811).
 *  The flag has no effect on Wormhole/Blackhole, which always work as in the first bullet, and none when
 *  neither endpoint is Int8.
 *
 * Return value: None
 *
 * | Argument       | Description                                                                | Type     | Valid Range                                           | Required |
 * |----------------|----------------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | tile_index     | The index of the tile in DST register buffer to perform typecast operation | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | IN_DTYPE       | Input data format                                                          | uint32_t | Must be valid tt::DataFormat                          | True     |
 * | OUT_DTYPE      | Desired output data format                                                 | uint32_t | Must be valid tt::DataFormat                          | True     |
 * | INT8_TWOS_COMPLEMENT | Quasar only: an Int8 endpoint is 2's complement bytes in a UInt8 circular buffer; false for sign-magnitude Int8 in an Int8 circular buffer | bool | true or false (default true)               | False    |
 */
// clang-format on
template <
    uint32_t IN_DTYPE,
    uint32_t OUT_DTYPE,
    bool is_fp32_dest_acc_en = DST_ACCUM_MODE,
    bool INT8_TWOS_COMPLEMENT = true>
ALWI void typecast_tile(uint32_t idst) {
    constexpr DataFormat in_format = static_cast<DataFormat>(IN_DTYPE);
    constexpr DataFormat out_format = static_cast<DataFormat>(OUT_DTYPE);

#ifdef ARCH_QUASAR
    // An MX endpoint is unpacked to / packed from Float16_b by the format, so at the SFPU level an MX
    // format behaves as Float16_b. Route through that effective format: MX <-> Float16_b (and MX <-> MX)
    // collapse to a pure format no-op, and so does MX <-> Float32, which reaches the Float16_b <-> Float32
    // no-op arm. The rest (MX <-> {Int32, ...}) run the Float16_b <-> X SFPU conversion on top of the
    // format (X -> MX runs X -> Float16_b, then the packer emits MX).
    constexpr DataFormat effective_input_format = is_mx_format(in_format) ? DataFormat::Float16_b : in_format;
    constexpr DataFormat effective_output_format = is_mx_format(out_format) ? DataFormat::Float16_b : out_format;
    constexpr bool is_sfpu_no_op = detail::_typecast_is_sfpu_no_op_(effective_input_format, effective_output_format);
    constexpr bool narrow_int_src = effective_input_format == DataFormat::Int8 ||
                                    effective_input_format == DataFormat::Int16 ||
                                    effective_input_format == DataFormat::UInt8;
    // Kernel-wide flag. A chain that typecasts a narrow value an earlier SFPU op already wrote
    // would trip this; no such chain is legal today, because those loads need the L1 encoding.
    static_assert(
        !narrow_int_src || UnpackToDestEn, "Quasar Int8, Int16, and UInt8 typecast sources must unpack to Dest");
    if constexpr (effective_input_format != effective_output_format && !is_sfpu_no_op) {
        // Single unified Quasar typecast kernel, templated on the effective source/destination formats.
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast,
            (effective_input_format,
             effective_output_format,
             is_fp32_dest_acc_en,
             SFPU_ITERATIONS,
             INT8_TWOS_COMPLEMENT),
            idst,
            VectorMode::RC));
    }
#else
    static_assert(
        is_fp32_dest_acc_en || (in_format != DataFormat::Int8 && out_format != DataFormat::Int8),
        "Int8 typecast requires Dest in 32 bit mode");

    if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint16,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Float16_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint16_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Float16_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Int32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_int32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Float32) {
        // no SFPU kernel needed, handled by packer
    } else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Float16_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint16,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint16_to_fp32,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Int32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_int32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int32_to_fp32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint16,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Bfp8_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint16_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Int32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_int32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Bfp8_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::UInt32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Float16_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::UInt32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_fp32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::UInt32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Bfp8_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::UInt32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint16_to_uint32,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Int32) {
        // Calls same kernel as UInt32 case
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint16_to_uint32,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_uint16,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int32_to_uint16,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Float16_b) {
        // no SFPU kernel needed, handled by unpacker
    } else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Bfp8_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_round_to_bfp,
            (APPROX, 8 /* ITERATIONS */, 7 /* MANT_BITS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Float32) {
        // no SFPU kernel needed, handled by unpacker/packer
    } else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Bfp8_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_round_to_bfp,
            (APPROX, 8 /* ITERATIONS */, 7 /* MANT_BITS */, true /* INPUT_FP32 */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint16,
            (APPROX, 8 /* ITERATIONS */, is_fp32_dest_acc_en),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Bfp4_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint16_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Int32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_int32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Bfp4_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::UInt32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Bfp4_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Float16_b) {
        // no SFPU kernel needed, handled by unpacker
    } else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Bfp4_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_round_to_bfp,
            (APPROX, 8 /* ITERATIONS */, 3 /* MANT_BITS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Bfp8_b) {
        // no SFPU kernel needed, handled by unpacker
    } else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Bfp4_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_round_to_bfp,
            (APPROX, 8 /* ITERATIONS */, 3 /* MANT_BITS */),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Float32) {
        // no SFPU kernel needed, handled by unpacker/packer
    } else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Bfp4_b) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_round_to_bfp,
            (APPROX, 8 /* ITERATIONS */, 3 /* MANT_BITS */, true /* INPUT_FP32 */),
            idst,
            VectorMode::RC));
    } else if constexpr (
        (in_format == DataFormat::Float32 || in_format == DataFormat::Float16_b || in_format == DataFormat::Bfp8_b ||
         in_format == DataFormat::Bfp4_b) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8)) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_fp32_to_uint8,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (
        (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8)) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint_to_uint8,
            (APPROX, 8 /* ITERATIONS */, (in_format == DataFormat::UInt16)),
            idst,
            VectorMode::RC));
    } else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_fp32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (
        in_format == DataFormat::UInt8 &&
        (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_fp16b,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (
        in_format == DataFormat::UInt8 && (out_format == DataFormat::Int32 || out_format == DataFormat::UInt32)) {
        // No SFPU kernel needed.
    } else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_uint32_to_uint16,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    } else if constexpr (
        (in_format == DataFormat::UInt8 && out_format == DataFormat::Int8) ||
        (in_format == DataFormat::Int8 && out_format == DataFormat::UInt8)) {
        // No SFPU kernel needed.
    } else if constexpr (
        in_format == DataFormat::Int8 &&
        (out_format == DataFormat::Int32 || out_format == DataFormat::UInt32 || out_format == DataFormat::UInt16)) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int8_to_int32,
            (APPROX, 8 /* ITERATIONS */, (out_format == DataFormat::UInt16) /* CLAMP_TO_UINT16 */),
            idst,
            VectorMode::RC));
    } else if constexpr (
        in_format == DataFormat::Int8 && (out_format == DataFormat::Float32 || out_format == DataFormat::Float16_b ||
                                          out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            calculate_typecast_int8_to_fp32,
            (APPROX, 8 /* ITERATIONS */),
            idst,
            VectorMode::RC));
    }
#endif  // ARCH_QUASAR
}

/**
 * Please refer to documentation for any_init.
 */
template <uint32_t IN_DTYPE, uint32_t OUT_DTYPE>
ALWI void typecast_tile_init() {
    constexpr DataFormat in_format = static_cast<DataFormat>(IN_DTYPE);
    constexpr DataFormat out_format = static_cast<DataFormat>(OUT_DTYPE);

#ifdef ARCH_QUASAR
    // Mirror typecast_tile: an MX endpoint behaves as Float16_b at the SFPU level, so only a pair that
    // dispatches an SFPU op needs the init. The no-op pairs (MX <-> Float16_b, MX <-> MX, and
    // Float16_b/MX <-> Float32) are gated out here too, so init and execute stay in lockstep.
    constexpr DataFormat effective_input_format = is_mx_format(in_format) ? DataFormat::Float16_b : in_format;
    constexpr DataFormat effective_output_format = is_mx_format(out_format) ? DataFormat::Float16_b : out_format;
    constexpr bool is_sfpu_no_op = detail::_typecast_is_sfpu_no_op_(effective_input_format, effective_output_format);
    if constexpr (effective_input_format != effective_output_format && !is_sfpu_no_op) {
        MATH(SFPU_UNARY_INIT(typecast, sfpu::init_typecast));
    }
#else
    if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Float16_b) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_fp32_to_fp16b, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::UInt16 && (out_format == DataFormat::UInt32 || out_format == DataFormat::Int32)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint16_to_uint32, (APPROX)));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_uint16, (APPROX)));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int32_to_uint16, (APPROX)));
    } else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp32, (APPROX)));
    } else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int32_to_fp32, (APPROX)));
    } else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint16_to_fp32, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::UInt16 &&
        (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint16_to_fp16b, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::Int32 &&
        (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int32_to_fp16b, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::UInt32 &&
        (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp16b, (APPROX)));
    } else if constexpr (
        (in_format == DataFormat::Float32 || in_format == DataFormat::Float16_b || in_format == DataFormat::Bfp8_b ||
         in_format == DataFormat::Bfp4_b) &&
        out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_fp32_to_uint16, (APPROX)));
    } else if constexpr (
        (in_format == DataFormat::Float32 || in_format == DataFormat::Float16_b || in_format == DataFormat::Bfp8_b ||
         in_format == DataFormat::Bfp4_b) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_fp32_to_uint8, (APPROX)));
    } else if constexpr (
        (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint_to_uint8, (APPROX)));
    } else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::Float32) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp32, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::UInt8 &&
        (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_fp16b, (APPROX)));
    } else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::UInt16) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_uint32_to_uint16, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::Int8 &&
        (out_format == DataFormat::Int32 || out_format == DataFormat::UInt32 || out_format == DataFormat::UInt16)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int8_input, (APPROX)));
    } else if constexpr (
        in_format == DataFormat::Int8 && (out_format == DataFormat::Float32 || out_format == DataFormat::Float16_b ||
                                          out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b)) {
        MATH(SFPU_UNARY_INIT_FN(typecast, sfpu::init_typecast_int8_to_fp32, (APPROX)));
    } else {
        MATH(SFPU_UNARY_INIT(typecast));
    }
#endif  // ARCH_QUASAR
}

}  // namespace ckernel

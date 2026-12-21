// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel_sfpu_quant.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

namespace ckernel {

// clang-format off
/**
 * Performs an elementwise per-tensor affine quantization operation on the first operand using the scaling factor in the second operand.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void quant_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_quant_int32, (APPROX), idst0, idst1, odst, VectorMode::RC)));
}

// clang-format off
/**
 * Quantize variant writing an int8 output tensor.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void quant_int8_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_quant_int32_int8_pack, (APPROX), idst0, idst1, odst, VectorMode::RC)));
}

// clang-format off
/**
 * Performs an elementwise per-tensor affine re-quantization operation on the first operand using the scaling factor in the second operand.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void requant_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_requant_int32, (APPROX), idst0, idst1, odst, VectorMode::RC)));
}

// clang-format off
/**
 * Re-quantize variant writing an int8 output tensor.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void requant_int8_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_requant_int32_int8_pack,
        (APPROX),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * Re-quantize variant reading an int8 input tensor and writing an int32 output.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void requant_int8_in_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_requant_int32,
        (APPROX, 8, false, true),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * Re-quantize variant reading an int8 input tensor and writing an int8 output tensor.
 * int8-input unbias (see requant_int8_in_tile_init) with int8-output packing into [-128, 127].
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void requant_int8_in_int8_out_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_requant_int32_int8_pack,
        (APPROX, 8, true),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * Performs an elementwise per-tensor affine de-quantization operation on the first operand using the scaling factor in the second operand.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void dequant_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_dequant_int32, (APPROX), idst0, idst1, odst, VectorMode::RC)));
}

// clang-format off
/**
 * De-quantize variant reading an int8 input tensor.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | idst1          | The index of the tile in DST register buffer to use as second operand | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void dequant_int8_tile(uint32_t idst0, uint32_t idst1, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_dequant_int32,
        (APPROX, 8, false, true),
        idst0,
        idst1,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * Initialize the sfpu with the zero point argument of the quantization Op.
 * To be called once at beginning of a kernel.
 *
 * Return value: None
 *
 * | Argument   | Description                            | Data type | Valid range              | Required |
 * |------------|----------------------------------------|-----------|--------------------------|----------|
 * | zero_point | The zero point, as an fp32 bit pattern | uint32_t  | Integer in [-2^24, 2^24] | Yes      |
 * */
// clang-format on
ALWI void quant_tile_init(const uint32_t zero_point) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROX), zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu with the zero point argument of the quantization Op, rounding into the
 * unsigned uint8 range [0, 255]. To be called once at beginning of a kernel.
 *
 * Return value: None
 *
 * | Argument   | Description                            | Data type | Valid range              | Required |
 * |------------|----------------------------------------|-----------|--------------------------|----------|
 * | zero_point | The zero point, as an fp32 bit pattern | uint32_t  | Integer in [-2^24, 2^24] | Yes      |
 * */
// clang-format on
ALWI void quant_uint8_tile_init(const uint32_t zero_point) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROX, false, DataFormat::UInt8), zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for quantize with int8 output.
 *
 * Return value: None
 *
 * | Argument   | Description                            | Data type | Valid range              | Required |
 * |------------|----------------------------------------|-----------|--------------------------|----------|
 * | zero_point | The zero point, as an fp32 bit pattern | uint32_t  | Integer in [-2^24, 2^24] | Yes      |
 * */
// clang-format on
ALWI void quant_int8_tile_init(const uint32_t zero_point) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(quant_int32, sfpu::quant_init, (APPROX, false, DataFormat::Int8), zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu with the zero point argument of the re-quantization Op.
 * To be called once at beginning of a kernel.
 *
 * Both zero points are passed as fp32 bit patterns. zero_point is precomputed by the caller as
 * -z_in * (s_in / s_out), where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument       | Description                                    | Data type | Valid range              | Required |
 * |----------------|------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -z_in * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern  | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_tile_init(const uint32_t zero_point, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(requant_int32, sfpu::requant_init, (APPROX), zero_point, out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu with the zero point argument of the re-quantization Op, rounding into the
 * unsigned uint8 range [0, 255]. To be called once at beginning of a kernel.
 *
 * Both zero points are passed as fp32 bit patterns. zero_point is precomputed by the caller as
 * -z_in * (s_in / s_out), where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument       | Description                                    | Data type | Valid range              | Required |
 * |----------------|------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -z_in * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern  | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_uint8_tile_init(const uint32_t zero_point, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        requant_int32, sfpu::requant_init, (APPROX, false, DataFormat::UInt8), zero_point, out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for requantize with int8 output.
 *
 * Both zero points are passed as fp32 bit patterns. zero_point is precomputed by the caller as
 * -z_in * (s_in / s_out), where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument       | Description                                    | Data type | Valid range              | Required |
 * |----------------|------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -z_in * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern  | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_int8_tile_init(const uint32_t zero_point, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        requant_int32, sfpu::requant_init, (APPROX, false, DataFormat::Int8), zero_point, out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for requantize reading an int8 input tensor. Must be called before using the requant
 * int8-input tile op. Some binary_ng kernels invoke this init inside the per-tile loop. Repeated calls are redundant.
 *
 * Both zero points are passed as fp32 bit patterns. zero_point is precomputed by the caller as
 * -(z_in + 128) * (s_in / s_out), where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument       | Description                                            | Data type | Valid range              | Required |
 * |----------------|--------------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -(z_in + 128) * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern          | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_int8_in_tile_init(const uint32_t zero_point, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        requant_int32, sfpu::requant_init, (APPROX, false, DataFormat::Int32, true), zero_point, out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for requantize reading an int8 input tensor and writing a uint8 output tensor. Shares the
 * int8-input handling of requant_int8_in_tile_init (see that function). Must be called before using the op.
 * Repeated calls are redundant.
 *
 * Both zero points are passed as fp32 bit patterns. zero_point is precomputed by the caller as
 * -(z_in + 128) * (s_in / s_out), where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument       | Description                                            | Data type | Valid range              | Required |
 * |----------------|--------------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -(z_in + 128) * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern          | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_int8_in_uint8_out_tile_init(const uint32_t zero_point, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        requant_int32, sfpu::requant_init, (APPROX, false, DataFormat::UInt8, true), zero_point, out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for requantize reading an int8 input tensor and writing an int8 output tensor. Shares the
 * int8-input handling of requant_int8_in_tile_init and additionally packs the result into the signed int8 range.
 * Must be called before using the op. Repeated calls are redundant.
 *
 * Both zero points are passed as fp32 bit patterns. zero_point is precomputed by the caller as
 * -(z_in + 128) * (s_in / s_out), where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument       | Description                                            | Data type | Valid range              | Required |
 * |----------------|--------------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -(z_in + 128) * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern          | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_int8_in_int8_out_tile_init(const uint32_t zero_point, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        requant_int32, sfpu::requant_init, (APPROX, false, DataFormat::Int8, true), zero_point, out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu with the zero point argument of the de-quantization Op.
 * To be called once at beginning of a kernel.
 *
 * zero_point is passed as an fp32 bit pattern. It is precomputed by the caller as -z_in,
 * where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument   | Description                   | Data type | Valid range | Required |
 * |------------|-------------------------------|-----------|-------------|----------|
 * | zero_point | -z_in, as an fp32 bit pattern | uint32_t  | Any number  | Yes      |
 * */
// clang-format on
ALWI void dequant_tile_init(const uint32_t zero_point) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(dequant_int32, sfpu::dequant_init, (APPROX), zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for dequantize reading an int8 input tensor. Must be called before using the dequant
 * int8-input tile op. Some binary_ng kernels invoke this init inside the per-tile loop. Repeated calls are redundant.
 *
 * zero_point is passed as an fp32 bit pattern. It is precomputed by the caller as -(z_in + 128),
 * where z_in is the input zero point.
 *
 * Return value: None
 *
 * | Argument   | Description                           | Data type | Valid range | Required |
 * |------------|---------------------------------------|-----------|-------------|----------|
 * | zero_point | -(z_in + 128), as an fp32 bit pattern | uint32_t  | Any number  | Yes      |
 * */
// clang-format on
ALWI void dequant_int8_tile_init(const uint32_t zero_point) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(dequant_int32, sfpu::dequant_init, (APPROX, false, true), zero_point)));
}

// The per-tensor scale is the same number for every element, so the init parks it in an LREG and the
// per-row operand-B load disappears from the inner loop. The caller supplies the scale instead of a
// second tile, which also means the tile never has to be built. Use the operand-B forms above
// whenever the scale varies across the tensor, as in per-channel quantization.
//
// No 8-bit output variants: quant and requant write Int32 here, dequant writes fp32.
#ifdef ARCH_QUASAR

// clang-format off
/**
 * Quantize variant taking the scale as a value rather than a tile. Equivalent to quant_tile with a
 * tile full of `scale`, which is what the scale operand holds for per-tensor quantization.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void quant_scalar_tile(uint32_t idst0, uint32_t odst) {
    // idst0 stands in for the unused operand-B index: it is ignored under SCALAR_SCALE, and reusing a
    // live tile index keeps the Dest bounds check meaningful.
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_quant_int32,
        (APPROX, SFPU_ITERATIONS, false /*SIGN_MAGNITUDE_FORMAT*/, true /*SCALAR_SCALE*/),
        idst0,
        idst0,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * Re-quantize variant taking the scale as a value rather than a tile. See quant_scalar_tile.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void requant_scalar_tile(uint32_t idst0, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_requant_int32,
        (APPROX, SFPU_ITERATIONS, false /*SIGN_MAGNITUDE_FORMAT*/, false /*INT8_INPUT*/, true /*SCALAR_SCALE*/),
        idst0,
        idst0,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * De-quantize variant taking the scale as a value rather than a tile. See quant_scalar_tile.
 * Output overwrites odst in DST.
 *
 * Return value: None
 *
 * | Argument       | Description                                                           | Type     | Valid Range                                           | Required |
 * |----------------|-----------------------------------------------------------------------|----------|-------------------------------------------------------|----------|
 * | idst0          | The index of the tile in DST register buffer to use as first operand  | uint32_t | Must be less than the size of the DST register buffer | True     |
 * | odst           | The index of the tile in DST register buffer to use as output         | uint32_t | Must be less than the size of the DST register buffer | True     |
 */
// clang-format on
ALWI void dequant_scalar_tile(uint32_t idst0, uint32_t odst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_dequant_int32,
        (APPROX, SFPU_ITERATIONS, false /*SIGN_MAGNITUDE_FORMAT*/, false /*INT8_INPUT*/, true /*SCALAR_SCALE*/),
        idst0,
        idst0,
        odst,
        VectorMode::RC)));
}

// clang-format off
/**
 * Initialize the sfpu for quantize with a per-tensor scale. Must be called before quant_scalar_tile.
 * To be called once at beginning of a kernel.
 *
 * Both arguments are fp32 bit patterns. scale may be a runtime value.
 *
 * Return value: None
 *
 * | Argument   | Description                              | Data type | Valid range              | Required |
 * |------------|------------------------------------------|-----------|--------------------------|----------|
 * | zero_point | The output zero point, as fp32 bits      | uint32_t  | Integer in [-2^24, 2^24] | Yes      |
 * | scale      | The per-tensor scale, as an fp32 pattern | uint32_t  | Any number               | Yes      |
 * */
// clang-format on
ALWI void quant_scalar_tile_init(const uint32_t zero_point, const uint32_t scale) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        quant_int32,
        sfpu::quant_scalar_init,
        (APPROX, false /*SIGN_MAGNITUDE_FORMAT*/, DataFormat::Int32),
        zero_point,
        scale)));
}

// clang-format off
/**
 * Initialize the sfpu for requantize with a per-tensor scale. Must be called before requant_scalar_tile.
 * To be called once at beginning of a kernel.
 *
 * All arguments are fp32 bit patterns. As with requant_tile_init, zero_point is the folded input
 * offset, precomputed by the caller as -z_in * (s_in / s_out); out_zero_point carries z_out. scale
 * may be a runtime value.
 *
 * Return value: None
 *
 * | Argument       | Description                                    | Data type | Valid range              | Required |
 * |----------------|------------------------------------------------|-----------|--------------------------|----------|
 * | zero_point     | -z_in * (s_in / s_out), as an fp32 bit pattern | uint32_t  | Any number               | Yes      |
 * | scale          | The per-tensor scale, as an fp32 pattern       | uint32_t  | Any number               | Yes      |
 * | out_zero_point | The output zero point, as an fp32 bit pattern  | uint32_t  | Integer in [-2^24, 2^24] | No       |
 * */
// clang-format on
ALWI void requant_scalar_tile_init(const uint32_t zero_point, const uint32_t scale, const uint32_t out_zero_point = 0) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        requant_int32,
        sfpu::requant_scalar_init,
        (APPROX, false /*SIGN_MAGNITUDE_FORMAT*/, DataFormat::Int32, false /*INT8_INPUT*/),
        zero_point,
        scale,
        out_zero_point)));
}

// clang-format off
/**
 * Initialize the sfpu for dequantize with a per-tensor scale. Must be called before dequant_scalar_tile.
 * To be called once at beginning of a kernel.
 *
 * Both arguments are fp32 bit patterns. zero_point is precomputed by the caller as -z_in, where z_in
 * is the input zero point. scale may be a runtime value.
 *
 * Return value: None
 *
 * | Argument   | Description                              | Data type | Valid range | Required |
 * |------------|------------------------------------------|-----------|-------------|----------|
 * | zero_point | -z_in, as an fp32 bit pattern            | uint32_t  | Any number  | Yes      |
 * | scale      | The per-tensor scale, as an fp32 pattern | uint32_t  | Any number  | Yes      |
 * */
// clang-format on
ALWI void dequant_scalar_tile_init(const uint32_t zero_point, const uint32_t scale) {
    MATH((SFPU_BINARY_INIT_FN_ARGS(
        dequant_int32,
        sfpu::dequant_scalar_init,
        (APPROX, false /*SIGN_MAGNITUDE_FORMAT*/, false /*INT8_INPUT*/),
        zero_point,
        scale)));
}

#else
// Blackhole and Wormhole have no parked-scale path in their ckernel_sfpu_quant.h, but the Compute
// API keeps one signature per entry point on every architecture. The wrappers are templates so the
// static_assert fires only when one is called, the same shape as the UInt32 stubs in
// compute_kernel_api.h.

template <bool scalar_scale_unsupported = false>
ALWI void quant_scalar_tile([[maybe_unused]] uint32_t idst0, [[maybe_unused]] uint32_t odst) {
    static_assert(scalar_scale_unsupported, "quant_scalar_tile is only supported on Quasar");
}

template <bool scalar_scale_unsupported = false>
ALWI void requant_scalar_tile([[maybe_unused]] uint32_t idst0, [[maybe_unused]] uint32_t odst) {
    static_assert(scalar_scale_unsupported, "requant_scalar_tile is only supported on Quasar");
}

template <bool scalar_scale_unsupported = false>
ALWI void dequant_scalar_tile([[maybe_unused]] uint32_t idst0, [[maybe_unused]] uint32_t odst) {
    static_assert(scalar_scale_unsupported, "dequant_scalar_tile is only supported on Quasar");
}

template <bool scalar_scale_unsupported = false>
ALWI void quant_scalar_tile_init([[maybe_unused]] const uint32_t zero_point, [[maybe_unused]] const uint32_t scale) {
    static_assert(scalar_scale_unsupported, "quant_scalar_tile_init is only supported on Quasar");
}

template <bool scalar_scale_unsupported = false>
ALWI void requant_scalar_tile_init(
    [[maybe_unused]] const uint32_t zero_point,
    [[maybe_unused]] const uint32_t scale,
    [[maybe_unused]] const uint32_t out_zero_point = 0) {
    static_assert(scalar_scale_unsupported, "requant_scalar_tile_init is only supported on Quasar");
}

template <bool scalar_scale_unsupported = false>
ALWI void dequant_scalar_tile_init([[maybe_unused]] const uint32_t zero_point, [[maybe_unused]] const uint32_t scale) {
    static_assert(scalar_scale_unsupported, "dequant_scalar_tile_init is only supported on Quasar");
}

#endif  // ARCH_QUASAR

}  // namespace ckernel

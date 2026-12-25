// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <span>

#include "binary_op_types.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::binary::dtype_policy {

namespace dtype_sets {

using DT = tt::tt_metal::DataType;

inline constexpr std::array float_only{DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B};

// NEXTAFTER steps by one ULP of the destination format, so it is defined only where the value in
// DST is itself that format. A block-float tile packs against a shared exponent, and a bfloat16
// step is not the next representable BFP8/BFP4 value: it rounds away on pack and the op returns
// its input. Measured on the unrestricted version, BFLOAT4_B was a no-op for every element.
inline constexpr std::array ulp_step_float{DT::BFLOAT16, DT::FLOAT32};

inline constexpr std::array float_and_int32{DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B, DT::INT32};

inline constexpr std::array float_and_int32_uint32{
    DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B, DT::INT32, DT::UINT32};

inline constexpr std::array int32_only{DT::INT32};

// Allowed input (tensor A) dtypes for REQUANT/DEQUANT: an int32 quantized tile, or a
// uint8/int8 quantized tile that reaches DST as a zero-extended byte before the SFPU casts it
// to fp32. int8 is deliberately read through the UInt8 unpacker, so the byte in DST holds raw 2's
// complement. QUANT is intentionally NOT mapped to this set: its input A is the original floating-point
// tensor (float_only), and only its *output* can be uint8/int8. Both round to nearest even and saturate.
// Do not add BinaryOpType::QUANT here - that would wrongly accept integer inputs.
inline constexpr std::array requant_dequant{DT::INT32, DT::UINT8, DT::INT8};

inline constexpr std::array bitwise_shift{DT::UINT32, DT::UINT16, DT::INT32};

inline constexpr std::array logical_right_shift{DT::UINT32, DT::INT32};

// FPU arithmetic and logical ops (ADD, SUB, MUL, LOGICAL_*, etc.).
inline constexpr std::array arithmetic_fpu{
    DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B, DT::UINT32, DT::UINT16, DT::INT32};

// FPU arithmetic that also takes UINT8/INT8 (ADD, SUB, MUL).
inline constexpr std::array arithmetic_fpu_and_int8{
    DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B, DT::UINT32, DT::UINT16, DT::INT32, DT::UINT8, DT::INT8};

inline constexpr std::array relational{
    DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B, DT::UINT32, DT::UINT8, DT::UINT16, DT::INT32};

// SFPU where kernel: explicit Int32/UInt32/Float32; other floats use Float16_b tile path.
inline constexpr std::array where{DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B, DT::UINT32, DT::INT32};

// Floating-point tile dtypes eligible to be paired as mixed operands on the binary_ng
// compute ops that allow it (see supports_mixed_float_inputs; covers both FPU and SFPU
// binary paths). fp32 is included even though it is a full 32-bit tile: the program
// factory turns on fp32 dest accumulation whenever any operand is fp32, so the compute
// path sees a unified dest format regardless of the per-input dtype mix. Membership
// happens to match float_only today, but the two answer different questions (per-operand
// support vs. mix eligibility) and are kept distinct.
inline constexpr std::array mixed_float{DT::BFLOAT16, DT::FLOAT32, DT::BFLOAT8_B, DT::BFLOAT4_B};

// A fused binary activation runs its own SFPU kernel on BF16 data in DEST: BFLOAT16 operands, and
// BFLOAT8_B ones, which unpack to BF16. Every other dtype keeps the path it had.
inline constexpr std::array fused_activation_bf16{DT::BFLOAT16, DT::BFLOAT8_B};

// Enum values that are not dispatched to binary_ng (e.g. ADDALPHA -> ADD).
inline constexpr std::array<DT, 0> unsupported{};

}  // namespace dtype_sets

// Dtypes allowed for tensor A. For symmetric ops both operands must match and use this set.
// For asymmetric quant operand pairs see is_quant_operand_pair_supported.
std::span<const tt::tt_metal::DataType> supported_tensor_a_dtypes(BinaryOpType op);

bool is_supported(BinaryOpType op, tt::tt_metal::DataType dtype);

bool is_mixed_float_dtype(tt::tt_metal::DataType dtype);

bool is_mixed_float_pair(tt::tt_metal::DataType dtype_a, tt::tt_metal::DataType dtype_b);

bool supports_mixed_float_inputs(BinaryOpType op);

// QUANT: float A × float32 scale B; REQUANT/DEQUANT: int32 A × float32 scale B.
bool is_quant_operand_pair_supported(BinaryOpType op, tt::tt_metal::DataType dtype_a, tt::tt_metal::DataType dtype_b);

}  // namespace ttnn::operations::binary::dtype_policy

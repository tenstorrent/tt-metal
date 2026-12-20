// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "tensix_types.h"
#include "tensor_shape.h"

inline std::uint32_t get_operand_id(std::uint32_t operand) { return (operand); }

inline const std::uint32_t get_operand_src_format(const std::uint32_t operand_id) {
    return unpack_src_format[operand_id];
}

// True when an MxFp4 operand runs as the 2x-packed source-register format (MxFp4_2x_B). That format exists on
// base Quasar only; on the 4-row variant an MxFp4 operand keeps the unpack_dst_format[] table format.
inline bool is_operand_mxfp4_2x(const std::uint32_t operand_id) {
    return ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT &&
           static_cast<DataFormat>(get_operand_src_format(operand_id)) == DataFormat::MxFp4;
}

inline const std::uint32_t get_operand_dst_format(const std::uint32_t operand_id) {
    return unpack_dst_format[operand_id];
}

// UNP_DEST does not widen or narrow (see is_quasar_unpack_reconfig_pair_supported), so the operand width must match the
// DEST width, else SrcA / SrcB. Int8 / UInt8 copies keep the dest route on 32-bit DEST (typecast needs it); their
// broadcasts stay on SrcB, since the to-dest broadcast needs the widths to match.
// constexpr so compile-time callers (kernel_lib chain.inl) use this same rule instead of a copy.
template <bool is_broadcast = false>
constexpr bool operand_fits_unpack_to_dest(const std::uint32_t operand_id) {
    const auto fmt = static_cast<DataFormat>(unpack_dst_format[operand_id]);
    const bool is_32bit = (fmt == DataFormat::Float32) || (fmt == DataFormat::Int32);
    const bool is_8bit_int = (fmt == DataFormat::Int8) || (fmt == DataFormat::UInt8);
    return (!is_broadcast && is_8bit_int) || (is_32bit == DST_ACCUM_MODE);
}

inline const std::uint32_t get_operand_num_faces(const std::uint32_t operand_id) {
    return static_cast<std::uint32_t>(unpack_tile_num_faces[operand_id]);
}

inline const std::uint32_t get_operand_face_r_dim(const std::uint32_t operand_id) {
    return static_cast<std::uint32_t>(unpack_tile_face_r_dim[operand_id]);
}

inline const std::uint32_t get_operand_narrow_tile(const std::uint32_t operand_id) {
    return static_cast<std::uint32_t>(unpack_narrow_tile[operand_id]);
}

inline ckernel::TensorShape get_operand_tensor_shape(const std::uint32_t operand_id) {
    return ckernel::TensorShape{
        unpack_tile_face_r_dim[operand_id],
        ckernel::MAX_FACE_C_DIM,
        unpack_num_faces_r_dim[operand_id],
        unpack_num_faces_c_dim[operand_id]};
}

// Compile-time version for future support when operands are passed as compile-time constants.
template <std::uint32_t operand_id>
constexpr ckernel::TensorShape get_operand_tensor_shape() {
    return ckernel::TensorShape{
        unpack_tile_face_r_dim[operand_id],
        ckernel::MAX_FACE_C_DIM,
        unpack_num_faces_r_dim[operand_id],
        unpack_num_faces_c_dim[operand_id]};
}

// The Column SUM/AVG tile bank (one SrcA bank and one data valid per data tile) of llk_unpack_AB_reduce_init and
// llk_math_reduce_init, decided here for both so the two threads always pick the same layout.
//
// Kernel-wide, compile-time half: the Float16, Tf32 or Float32 format in the descriptor table that gives Column more than one
// fidelity phase; a kernel without one compiles the base init code.
constexpr bool kernel_table_has_low_mantissa() {
    for (std::uint32_t i = 0; i < sizeof(unpack_dst_format) / sizeof(unpack_dst_format[0]); i++) {
        if (ckernel::math::has_low_mantissa(static_cast<DataFormat>(unpack_dst_format[i]))) {
            return true;
        }
    }
    return false;
}

// True when the reduce init may take a tile bank at all: Row SUM/AVG always, Column SUM/AVG only when col_tile_bank is set
// (reduce_init, which asks both threads), with a 32-bit Dest at HiFi3 or HiFi4.
template <ckernel::PoolType pool_type, ckernel::ReduceDim reduce_dim, bool col_tile_bank>
constexpr bool reduce_tile_bank_enabled() {
    return (ckernel::reduce_swaps_operands<pool_type, reduce_dim>() ||
            (col_tile_bank && reduce_dim == ckernel::ReduceDim::REDUCE_COL && pool_type != ckernel::PoolType::MAX &&
             kernel_table_has_low_mantissa())) &&
           DST_ACCUM_MODE &&
           (MATH_FIDELITY == ckernel::MathFidelity::HiFi3 || MATH_FIDELITY == ckernel::MathFidelity::HiFi4);
}

// Run-time half, Column SUM/AVG with reduce_tile_bank_enabled(): the SrcA (data) and SrcB (scaler) formats of the two operands run
// more than one fidelity phase at MATH_FIDELITY. One-phase formats keep one bank per face. The LLK adds the tile shape and MxFp4_2x
// checks on each thread, from the same operands, so both threads also agree on them.
inline bool reduce_col_tile_bank(const std::uint32_t operandA_id, const std::uint32_t operandB_id) {
    return ckernel::math::math_fidelity_schedule<MATH_FIDELITY>(
               static_cast<DataFormat>(unpack_dst_format[operandA_id]),
               static_cast<DataFormat>(unpack_dst_format[operandB_id]))
               .phase_count > 1;
}

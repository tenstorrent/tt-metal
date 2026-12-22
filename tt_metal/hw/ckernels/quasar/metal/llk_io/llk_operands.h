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

// Kernel-wide, compile-time half of the Column gate: a Float16, Tf32 or Float32 entry in the descriptor table, which gives Column more
// than one fidelity phase; a kernel without one compiles the base init code.
constexpr bool kernel_table_has_low_mantissa() {
    for (std::uint32_t i = 0; i < sizeof(unpack_dst_format) / sizeof(unpack_dst_format[0]); i++) {
        if (ckernel::math::has_low_mantissa(static_cast<DataFormat>(unpack_dst_format[i]))) {
            return true;
        }
    }
    return false;
}

/**
 * @brief The TILE_BANK of a reduce, the single compile-time decision llk_unpack_AB_reduce_init and llk_math_reduce_init
 * both take: Row SUM/AVG, and Column SUM/AVG when col_tile_bank is set (only reduce_init asks, for both threads) and the
 * kernel's descriptor table holds a low-mantissa format.
 *
 * Keyed on the kernel-wide DST_ACCUM_MODE and MATH_FIDELITY on purpose: the unpack thread has no Dest-width or fidelity
 * parameter, and the dvalid handshake (one data valid per tile, or one per face) only holds while both threads
 * read the same values. Do not replace either call by the EN_32BIT_DEST / math_fidelity template parameters of
 * llk_math_reduce_init.
 */
template <ckernel::PoolType pool_type, ckernel::ReduceDim reduce_dim, bool col_tile_bank = false>
constexpr bool reduce_tile_bank() {
    return ckernel::trisc::reduce_row_tile_bank<pool_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY>() ||
           (col_tile_bank && kernel_table_has_low_mantissa() &&
            ckernel::trisc::reduce_col_tile_bank<pool_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY>());
}

// Run-time half for Column when reduce_tile_bank() holds: the SrcA (data) and SrcB (scaler) formats of the two operands run more than one
// fidelity phase at MATH_FIDELITY; one-phase formats keep one bank per face. Both llk_api inits call it with the same operands. The LLK
// inits add the tile shape and MxFp4_2x rule (reduce_row_tile_bank_tile) on each thread.
inline bool reduce_col_multi_phase(const std::uint32_t operandA_id, const std::uint32_t operandB_id) {
    return ckernel::math::math_fidelity_schedule<MATH_FIDELITY>(
               static_cast<DataFormat>(unpack_dst_format[operandA_id]),
               static_cast<DataFormat>(unpack_dst_format[operandB_id]))
               .phase_count > 1;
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

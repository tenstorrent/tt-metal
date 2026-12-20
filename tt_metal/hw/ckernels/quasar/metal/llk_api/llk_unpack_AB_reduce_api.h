// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_unpack_common_api.h"
#include "llk_unpack_reduce.h"

/*************************************************************************
 * LLK UNPACK AB REDUCE
 *************************************************************************/

/**
 *
 * @brief Initialize unpack for unpack reduce operations, which unpacks one tile for srcA and one face for srcB
 *
 * @tparam pool_type: Type of reduce pool op, values = [MAX, SUM, AVG]
 * @tparam reduce_dim: Sets the reduce dimension, values = [REDUCE_ROW, REDUCE_COL, REDUCE_SCALAR]
 * @param operandA: The srcA operand DFB identifier
 * @param operandB: The srcB operand DFB identifier
 *
 * This function initializes the UNPACKER0 to unpack a single tile from the input DFB to srcA
 * and UNPACKER1 to unpack a single face from the input DFB to srcB, with specified reduce dimension.
 * For REDUCE_ROW SUM/AVG the operands are swapped (see @ref reduce_swaps_operands): operandA (data) goes
 * UNPACKER1 -> SRCB and operandB (scaler) goes UNPACKER0 -> SRCA.
 *
 * Each operand's table entry (operandA on BFD UNP0, operandB on BFD UNP1) is
 * programmed here; the DFB ids are used only to fetch buffer info, never as BFD ids. Each engine
 * has one fixed BFD id (see ckernel_buf_desc.h), so re-init before re-execute whenever the operand
 * changes.
 *
 * @note On base Quasar a column SUM/AVG with both operands MxFp4 unpacks them as MxFp4_2x_B; undo it with
 * @ref llk_unpack_AB_reduce_uninit.
 * @tparam col_tile_bank: True only from reduce_init, which passes the same value to llk_math_reduce_init
 *
 */
template <PoolType pool_type, ReduceDim reduce_dim, bool col_tile_bank = false>
inline void llk_unpack_AB_reduce_init(const std::uint32_t operandA, const std::uint32_t operandB) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operandA_id);

    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operandA_id);
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(operandB_id);
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    // Before the src_2x override below. With swapped operands, unpacker 1 reads the data (operandA), not the scaler
    // on BFD UNP1.
    llk_unpack_set_unp1_format(reduce_swaps_operands<pool_type, reduce_dim>() ? operandA_id : operandB_id);

    // Only column SUM and AVG with MxFp4 data and scaler run on MxFp4_2x_B, like matmul.
    // The 4-row variant has no MxFp4_2x formats: its source registers do not pack FP4.
    const bool src_2x = ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT && pool_type != PoolType::MAX &&
                        reduce_dim == ReduceDim::REDUCE_COL &&
                        get_operand_src_format(operandA_id) == static_cast<std::uint32_t>(DataFormat::MxFp4) &&
                        get_operand_src_format(operandB_id) == static_cast<std::uint32_t>(DataFormat::MxFp4);

    static constexpr auto low_mantissa = [](const std::uint32_t format) {
        return format == static_cast<std::uint32_t>(DataFormat::Float16) ||
               format == static_cast<std::uint32_t>(DataFormat::Tf32) ||
               format == static_cast<std::uint32_t>(DataFormat::Float32);
    };
    // Column needs a low-mantissa format to run more than one phase; a kernel without one keeps the base init code
    constexpr bool col_low_mantissa = [] {
        for (std::uint32_t i = 0; i < sizeof(unpack_dst_format) / sizeof(unpack_dst_format[0]); i++) {
            if (low_mantissa(unpack_dst_format[i])) {
                return true;
            }
        }
        return false;
    }();
    // Must equal the tile_bank of llk_math_reduce_init: both threads read the same kernel-wide descriptors
    constexpr bool tile_bank =
        (reduce_swaps_operands<pool_type, reduce_dim>() ||
         (col_tile_bank && reduce_dim == ReduceDim::REDUCE_COL && pool_type != PoolType::MAX && col_low_mantissa)) &&
        DST_ACCUM_MODE &&
        (MATH_FIDELITY == ckernel::MathFidelity::HiFi3 || MATH_FIDELITY == ckernel::MathFidelity::HiFi4);
    if constexpr (tile_bank) {
        if constexpr (reduce_dim == ReduceDim::REDUCE_COL) {
            // Same rule as _reduce_col_tile_bank_: full tile first, then a low-mantissa source format,
            // in the form that constant-folds on the unpack thread
            const bool full_tile = tensor_shape.total_num_faces() == NUM_FACES &&
                                   tensor_shape.face_r_dim == FACE_R_DIM && FACE_R_DIM == 2 * MATH_ROWS;
            const bool col_bank = full_tile && (low_mantissa(unpack_dst_format[operandA_id]) ||
                                                low_mantissa(unpack_dst_format[operandB_id]));
            if (col_bank) {
                _llk_unpack_reduce_init_<pool_type, reduce_dim, tile_bank>(
                    bfd_a, bfd_b, tensor_shape, ckernel::trisc::NUM_TILES, src_2x /*clear_data_src*/);
            } else {
                _llk_unpack_reduce_init_<pool_type, reduce_dim>(
                    bfd_a, bfd_b, tensor_shape, ckernel::trisc::NUM_TILES, src_2x /*clear_data_src*/);
            }
        } else {
            _llk_unpack_reduce_init_<pool_type, reduce_dim, tile_bank>(
                bfd_a, bfd_b, tensor_shape, ckernel::trisc::NUM_TILES, src_2x /*clear_data_src*/);
        }
    } else {
        _llk_unpack_reduce_init_<pool_type, reduce_dim, tile_bank>(
            bfd_a, bfd_b, tensor_shape, ckernel::trisc::NUM_TILES, src_2x /*clear_data_src*/);
    }

    if (src_2x) {
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false /*EN_32BIT_DEST*/>(
            get_operand_src_format(operandA_id), static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false /*EN_32BIT_DEST*/>(
            get_operand_src_format(operandB_id), static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
    }
}

/**
 * @brief Undo the MxFp4_2x_B unpacker formats set by @ref llk_unpack_AB_reduce_init.
 *
 * @param operandA: The srcA (data) operand circular buffer (same as reduce init)
 *
 * Both reduce operands of an MxFp4 reduce use operandA's table format, so both unpackers are restored from it.
 */
inline void llk_unpack_AB_reduce_uninit(const std::uint32_t operandA) {
    if constexpr (ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT) {
        const std::uint32_t operandA_id = get_operand_id(operandA);
        if (static_cast<DataFormat>(get_operand_src_format(operandA_id)) == DataFormat::MxFp4) {
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false /*EN_32BIT_DEST*/>(
                get_operand_src_format(operandA_id), unpack_dst_format[operandA_id]);
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false /*EN_32BIT_DEST*/>(
                get_operand_src_format(operandA_id), unpack_dst_format[operandA_id]);
        }
    }
}

/**
 *
 * @brief Unpacks binary operands to SrcA & SrcB for reduce kernels
 *
 * @tparam pool_type: Type of reduce pool op, values = [MAX, SUM, AVG]
 * @tparam reduce_dim: Sets the reduce dimension, values = [REDUCE_ROW, REDUCE_COL, REDUCE_SCALAR]
 * @param operandA: The srcA operand circular buffer identifier
 * @param operandB: The srcB operand circular buffer identifier
 * @param tile_index_a: The L1 index in the input DFB to read from, tile_index_a -> UNPACKER0 -> SRCA
 * @param tile_index_b: The L1 index in the input DFB to read from, tile_index_b -> UNPACKER1 -> SRCB
 *        (for REDUCE_ROW SUM/AVG the operands are swapped, see @ref reduce_swaps_operands:
 *        tile_index_a -> UNPACKER1 -> SRCB, tile_index_b -> UNPACKER0 -> SRCA)
 *
 * This function performs unpacking for reduce kernels, the UNPACKER0 unpacks a single tile from the input DFB
 * to srcA and UNPACKER1 unpacks a single face from the input DFB to srcB.
 *
 */
template <PoolType pool_type, ReduceDim reduce_dim>
inline void llk_unpack_AB_reduce(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b) {
    LLK_TDMA_GUARD_NOTE_TDMA(operandA);  // TEN-4746: real unpack (UNPACR) disarms these dfbs
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandA,
        "unpack_AB_reduce operandA DFB differs from the one llk_unpack_AB_reduce_init programmed");
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandB,
        "unpack_AB_reduce operandB DFB differs from the one llk_unpack_AB_reduce_init programmed");

    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(operandA_id);

    const LocalDFBInterface& local_dfb_interface_a = get_local_dfb_interface(operandA_id);
    const LocalDFBInterface& local_dfb_interface_b = get_local_dfb_interface(operandB_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_a, "unpack_AB_reduce operandA");
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_b, "unpack_AB_reduce operandB");

    const std::uint32_t l1_tile_index_a = dfb_ring_entry(
        local_dfb_interface_a,
        local_dfb_interface_a.tc_slots[local_dfb_interface_a.tc_idx].rd_entry_idx + tile_index_a);
    const std::uint32_t l1_tile_index_b = dfb_ring_entry(
        local_dfb_interface_b,
        local_dfb_interface_b.tc_slots[local_dfb_interface_b.tc_idx].rd_entry_idx + tile_index_b);

    WAYPOINT("UABW");
    _llk_unpack_reduce_<pool_type, reduce_dim>(l1_tile_index_a, l1_tile_index_b, tensor_shape);
    WAYPOINT("UABD");
}

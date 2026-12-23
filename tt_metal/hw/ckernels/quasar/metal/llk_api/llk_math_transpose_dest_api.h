// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_transpose_dest.h"
#include "llk_operands.h"

/**
 * @brief Initializes transpose-dest. Configures the ALU state that transpose-dest
 * requires for both 16/32-bit dest (en_int32_dest_format off because MOVD2A/B do not honor INT8 math),
 * programming the srcA/srcB ALU format registers from the operand's dest data format and enabling 32-bit dest
 * when EN_32BIT_DEST is set, then, on the 4-row arch, records the bank0 replay buffer. The bank0 MOP is programmed in
 * the 4-row 16-bit and 32-bit faces-No modes only; 4-row 32-bit faces-Yes records only the F1/F2 swap and programs no MOP.
 *
 * @note On the 8-row arch init writes only ADDR_MOD_2, records no replay and programs no MOP, leaving datacopy's
 * ADDR_MOD_0/1 and bank-0 MOP intact; @ref llk_math_transpose_dest issues the moves from the RISC.
 *
 * @note Programs @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT when EN_32BIT_DEST is set (so a following op reconfigures
 * back to default) and @ref AluCfgType::DEFAULT on 16-bit Dest, where both configs produce identical ALU words.
 *
 * @tparam transpose_of_faces Transpose faces as well.
 * @tparam EN_32BIT_DEST True if dest is in 32-bit mode.
 * @param operand Logical dataflow buffer id whose dest data format programs the transpose ALU config.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
inline void llk_math_transpose_dest_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    const DataFormat operand_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    constexpr AluCfgType alu_cfg_type = EN_32BIT_DEST ? AluCfgType::MOV_OPS_EXPLICIT_FORMAT : AluCfgType::DEFAULT;
    _configure_alu_cfg_<alu_cfg_type, EN_32BIT_DEST>(operand_format, operand_format);
    _llk_math_transpose_dest_init_<transpose_of_faces, EN_32BIT_DEST>();
}

/**
 * @brief Performs an in-place 32x32 transpose on a tile in the destination
 * register at dst_index.
 *
 * @tparam transpose_of_faces Transpose faces as well.
 * @tparam EN_32BIT_DEST True if dest is in 32-bit mode.
 * @param dst_index Index of the tile in the dest register to transpose in place.
 * @note Call @ref llk_math_transpose_dest_init with the same template args first; on the 8-row arch (all modes) and
 * the 4-row 32-bit faces-Yes mode this issues the moves itself and runs no MOP, and on the other 4-row modes it runs
 * the bank0 MOP that init programmed.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
inline void llk_math_transpose_dest(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()),
        "llk_math_transpose_dest: dst_index exceeds dest capacity");
    _llk_math_transpose_dest_<transpose_of_faces, EN_32BIT_DEST>(dst_index);
}

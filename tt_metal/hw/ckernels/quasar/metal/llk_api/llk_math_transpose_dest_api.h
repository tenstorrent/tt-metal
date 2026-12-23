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
 * when EN_32BIT_DEST is set, then, depending on the mode, records the bank0 replay buffer and programs the MOP.
 *
 * @note On the 8-row arch with a 16-bit Dest, or with EN_32BIT_DEST and transpose_of_faces false, init records no
 * replay and programs no MOP: @ref llk_math_transpose_dest issues the moves from the RISC.
 *
 * @note Programs @ref AluCfgType::MOV_OPS_EXPLICIT_FORMAT, so a following op
 * (datacopy/matmul/reduce/binary) sees a different tracked state and reconfigures back to default.
 *
 * @tparam transpose_of_faces Transpose faces as well.
 * @tparam EN_32BIT_DEST True if dest is in 32-bit mode.
 * @param operand Logical dataflow buffer id whose dest data format programs the transpose ALU config.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
inline void llk_math_transpose_dest_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    const DataFormat operand_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, EN_32BIT_DEST>(operand_format, operand_format);
    _llk_math_transpose_dest_init_<transpose_of_faces, EN_32BIT_DEST>();
}

/**
 * @brief Performs an in-place 32x32 transpose on a tile in the destination
 * register at dst_index.
 *
 * @tparam transpose_of_faces Transpose faces as well.
 * @tparam EN_32BIT_DEST True if dest is in 32-bit mode.
 * @param dst_index Index of the tile in the dest register to transpose in place.
 * @note Call @ref llk_math_transpose_dest_init with the same template args first; this runs the MOP it programmed or,
 * for both 8-row 16-bit modes (faces Yes and faces No), the 8-row 32-bit faces-No mode and the 4-row 32-bit faces-Yes
 * mode, issues the moves itself and runs no MOP.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
inline void llk_math_transpose_dest(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>()),
        "llk_math_transpose_dest: dst_index exceeds dest capacity");
    _llk_math_transpose_dest_<transpose_of_faces, EN_32BIT_DEST>(dst_index);
}

/**
 * @brief llk_math_transpose_dest_init without the addr mods and the MOP and replay load, which
 * @ref llk_math_transpose_dest_load_mop writes later (after the lender posts a Dest loan).
 *
 * @tparam transpose_of_faces Transpose faces as well.
 * @tparam EN_32BIT_DEST True if dest is in 32-bit mode.
 * @param operand Logical dataflow buffer id whose dest data format programs the transpose ALU config.
 * @note Kept out of line, one copy per kernel, to save TRISC1 .text space in kernels with several transpose_init calls.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
NOINLINE NOCLONE void llk_math_transpose_dest_init_cfg(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    const DataFormat operand_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, EN_32BIT_DEST>(operand_format, operand_format);
    _llk_math_transpose_dest_init_cfg_<transpose_of_faces, EN_32BIT_DEST>();
}

/**
 * @brief Writes the transpose addr mods and loads the MOP and replay that @ref llk_math_transpose_dest_init_cfg left
 * pending; no-op otherwise.
 *
 * @tparam transpose_of_faces Transpose faces as well; must match @ref llk_math_transpose_dest_init_cfg.
 * @tparam EN_32BIT_DEST True if dest is in 32-bit mode; must match @ref llk_math_transpose_dest_init_cfg.
 */
template <bool transpose_of_faces = true, bool EN_32BIT_DEST = false>
inline void llk_math_transpose_dest_load_mop() {
    _llk_math_transpose_dest_load_mop_<transpose_of_faces, EN_32BIT_DEST>();
}

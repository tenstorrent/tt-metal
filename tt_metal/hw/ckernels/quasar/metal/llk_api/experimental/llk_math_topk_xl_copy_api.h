// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_operands.h"
#include "experimental/llk_math_topk_xl_copy.h"

/**
 * @brief Initializes the math FPU datacopy path for TopK-XL copy on Quasar.
 *
 * @param operand: Logical dataflow buffer / CB id for the input operand (defaults to 0).
 */
inline void llk_math_topk_xl_copy_init(const std::uint32_t operand = 0) {
    const std::uint32_t operand_id = get_operand_id(operand);
    const DataFormat dst_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    ckernel::_llk_math_topk_xl_copy_init_<DST_ACCUM_MODE>(dst_format);
}

/**
 * @brief Copies one TopK-XL tile from SrcA (with -inf padding) into Dest[dst_tile_index].
 *
 * @param operand: Logical dataflow buffer / CB id for the input operand.
 * @param dst_tile_index: Destination tile index in the current Dest section.
 * @param elements_this_tile: Number of active datums in this tile (0 .. 1024).
 */
inline void llk_math_topk_xl_copy_one_tile_math(
    const std::uint32_t operand, const std::uint32_t dst_tile_index, const std::uint32_t elements_this_tile) {
    LLK_ASSERT(
        (dst_tile_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_topk_xl_copy_one_tile_math: dst_tile_index exceeds dest capacity");
    const std::uint32_t operand_id = get_operand_id(operand);
    const DataFormat dst_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
    ckernel::_llk_math_topk_xl_copy_<DST_ACCUM_MODE>(dst_tile_index, dst_format, elements_this_tile);
}

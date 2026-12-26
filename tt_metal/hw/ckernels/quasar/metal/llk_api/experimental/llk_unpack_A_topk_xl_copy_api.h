// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel_buf_desc.h"
#include "llk_unpack_common_api.h"
#include "experimental/llk_unpack_topk_xl_copy.h"

/**
 * @brief Initializes Unpacker 0 for TopK-XL copy on Quasar.
 *
 * Programs BFD_ID_UNP0 for @p operand, aligns Unpacker 1 format for SrcB retagging on 32-bit Dest,
 * and configures the TopK-XL full-tile copy MOP.
 *
 * @param operand: Logical dataflow buffer / CB id for the input operand.
 */
inline void llk_unpack_topk_xl_copy_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operand_id);
    // On a 32-bit Dest, the SrcA-route copy retags SrcB through Unpacker 1, which may hold another
    // operand's 32-bit format (mirrors llk_unpack_A_init_route).
    llk_unpack_set_unp1_format(operand_id);
    const DataFormat dst_format = static_cast<DataFormat>(unpack_dst_format[operand_id]);
    ckernel::_llk_unpack_topk_xl_copy_init_<DST_ACCUM_MODE>(ckernel::trisc::BFD_ID_UNP0, dst_format);
}

/**
 * @brief Unpacks one tile for TopK-XL on Quasar.
 *
 * When @p elements_this_tile == 0, no L1 source tile is read and all 1024 lanes are filled with -inf.
 * For partial tiles (1..1023), the producer pads [elements_this_tile .. 1023] with -inf in L1 and
 * this function unpacks the full tile via the bank0 MOP.
 *
 * @param operand: Logical dataflow buffer / CB id for the input operand.
 * @param in_tile_index: Tile index relative to the current DFB read pointer.
 * @param elements_this_tile: Number of active datums in this tile (0 .. 1024).
 */
inline void llk_unpack_topk_xl_copy_one_tile_unpack(
    const std::uint32_t operand, const std::uint32_t in_tile_index, const std::uint32_t elements_this_tile) {
    LLK_TDMA_GUARD_NOTE_TDMA(operand);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operand,
        "topk_xl_copy operand DFB differs from the one llk_unpack_topk_xl_copy_init programmed");

    WAYPOINT("UPAW");
    const std::uint32_t operand_id = get_operand_id(operand);
    const LocalDFBInterface& local_dfb_interface = get_local_dfb_interface(operand_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface, "topk_xl_copy");

    const std::uint32_t l1_tile_idx = (elements_this_tile == 0)
                                          ? 0U
                                          : dfb_ring_entry(
                                                local_dfb_interface,
                                                local_dfb_interface.tc_slots[local_dfb_interface.tc_idx].rd_entry_idx +
                                                    in_tile_index * local_dfb_interface.stride_size_tiles);

    const DataFormat dst_format = static_cast<DataFormat>(unpack_dst_format[operand_id]);
    ckernel::_llk_unpack_topk_xl_copy_<DST_ACCUM_MODE>(
        ckernel::trisc::BFD_ID_UNP0, l1_tile_idx, elements_this_tile, dst_format);
    WAYPOINT("UPAD");
}

// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "llk_pack_common.h"
#include "llk_unpack_common.h"

using namespace ckernel;

/**
 * @brief Configure the auto loop registers for unpacking srcs
 * @tparam INSTRN_COUNT: The number of instructions to place in the auto-loop, auto-loop will then
 * be looped by INSTRN_LOOP_COUNT set in the hw_config
 * @tparam INSTRN_LOOP_COUNT: The number of times to loop the instructions in the auto-loop
 */
template <std::uint8_t INSTRN_COUNT, std::uint8_t INSTRN_LOOP_COUNT>
inline void _llk_unpack_srcs_config_()
{
    static_assert(INSTRN_LOOP_COUNT <= 256, "INSTRN_LOOP_COUNT maximum is 256");
    static_assert(INSTRN_COUNT <= 4, "INSTRN_COUNT maximum is 4");
    cfg_rmw(THCON_UNPACKER2_REG0_INSTRN_LOOP_COUNT_RMW, INSTRN_LOOP_COUNT - 1);
    cfg_rmw(THCON_UNPACKER2_REG0_INSTRN_COUNT_RMW, INSTRN_COUNT - 1);
}

template <std::uint8_t INSTRN_COUNT, std::uint8_t INSTRN_LOOP_COUNT>
inline void _llk_pack_srcs_config_()
{
    static_assert(INSTRN_LOOP_COUNT <= 256, "INSTRN_LOOP_COUNT maximum is 256");
    static_assert(INSTRN_COUNT <= 4, "INSTRN_COUNT maximum is 4");
    cfg_rmw(THCON_PACKER1_REG0_INSTRN_LOOP_COUNT_RMW, INSTRN_LOOP_COUNT - 1);
    cfg_rmw(THCON_PACKER1_REG0_INSTRN_COUNT_RMW, INSTRN_COUNT - 1);
}

/**
 * @brief Unpacks a single operand to SrcS. Each SrcS slice is only 8*16*16bit.
 * @tparam INSTRN_COUNT: The number of instructions to place in the auto-loop, auto-loop will then
 * be looped by INSTRN_LOOP_COUNT set in the hw_config
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 * stored in the buffer descriptor table, values = 0-31
 * @param start_l1_tile_idx: The tile index into the l1 input buffer
 * that unpacker can start unpacking from
 */
template <std::uint8_t INSTRN_COUNT>
inline void _llk_unpack_srcs_(
    const std::uint8_t buf_desc_id, const std::uint32_t start_l1_tile_idx

)
{
    // Set src (l1 input) counter to face index offset
    // Tile can only be a maximum of 8x16 rows for 16 bit, 4*16 for 32 bit
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_S, start_l1_tile_idx);

    for (std::uint32_t i = 0; i < INSTRN_COUNT; i++)
    {
        TT_UNPACR2_TILE_INC(0b0, 0b1 /*SrcS l1 increment*/, buf_desc_id, 0b1 /*Set dvalid*/);
    }
}

/**
 * @brief Packs tiles from SrcS to L1, Each SrcS slice is only 8*16*16bit
 * @tparam INSTRN_COUNT: The number of instructions to place in the auto-loop, auto-loop will then
 * be looped by INSTRN_LOOP_COUNT set in the hw_config
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 * stored in the buffer descriptor table, values = 0-31
 * @param start_l1_tile_idx: The tile index into the l1 output buffer
 * that packer can start packing to
 */
template <std::uint8_t INSTRN_COUNT>
inline void _llk_pack_srcs_(
    const std::uint8_t buf_desc_id, const std::uint32_t start_l1_tile_idx

)
{
    // Set dst (l1 output) counter to face index offset
    // Tile can only be a maximum of 8x16 rows for 16 bit, 4*16 for 32 bit
    TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK1, start_l1_tile_idx);

    for (std::uint32_t i = 0; i < INSTRN_COUNT; i++)
    {
        TT_PACR1_TILE_INC(0b1 /*DstS l1 increment*/, 0b0 /*SrcS l1 increment*/, buf_desc_id, 0b1 /*Set dvalid*/);
    }
}

// Small wrappers over the SrcS auto-loop config helpers above, used by tests
// that stream a full 32x32 tile through SrcS. They dispatch on a runtime
// srcs_32bit_mode flag and pick INSTRN_LOOP_COUNT = srcs_dims::slice_count(mode)
// so a single _llk_{unpack,pack}_srcs_ call covers one tile.
template <std::uint8_t INSTRN_COUNT>
inline void _llk_unpack_srcs_config_for_tile_(const bool srcs_32bit_mode)
{
    if (srcs_32bit_mode)
    {
        _llk_unpack_srcs_config_<INSTRN_COUNT, srcs_dims::slice_count(true)>();
    }
    else
    {
        _llk_unpack_srcs_config_<INSTRN_COUNT, srcs_dims::slice_count(false)>();
    }
}

template <std::uint8_t INSTRN_COUNT>
inline void _llk_pack_srcs_config_for_tile_(const bool srcs_32bit_mode)
{
    if (srcs_32bit_mode)
    {
        _llk_pack_srcs_config_<INSTRN_COUNT, srcs_dims::slice_count(true)>();
    }
    else
    {
        _llk_pack_srcs_config_<INSTRN_COUNT, srcs_dims::slice_count(false)>();
    }
}

/**
 * @brief Builds the MOP for unpacking two operands to adjacent SrcS slices through UNP_S.
 *
 * One engine, two buffer descriptors: inner loop is UNPACR2(id0) then UNPACR2(id1). Auto-loop
 * cannot alternate descriptors (tt-llk #1635), so UNP_S auto-loop must be 1 iteration and the
 * matching execute runs this MOP once per slice.
 *
 * @param buf_desc_id_0: Buffer descriptor id for L1 input 0 (SrcS slice 0)
 * @param buf_desc_id_1: Buffer descriptor id for L1 input 1 (SrcS slice 1)
 * @note @ref _llk_unpack_srcs_binary_ is the matching execute call on this thread.
 * @note @ref _llk_unpack_srcs_binary_in0_ and @ref _llk_unpack_srcs_binary_in1_ issue the same two instructions with the
 *       ids as template arguments; their BUF_DESC_ID_0/1 must match the ids passed here, because one run() mixes both forms.
 */
inline void _llk_unpack_srcs_binary_mop_config_(const std::uint32_t buf_desc_id_0, const std::uint32_t buf_desc_id_1)
{
    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    constexpr std::uint32_t MOP_INNER_LOOP = 1;

    // Two L1 bases, one UNP_S L1 tile-index. Only instrn1 increments L1 so both operands stay on the same slice.
    std::uint32_t unpack_instrn0 = TT_OP_UNPACR2_TILE_INC(0b1 /*SrcS tile inc*/, 0b0 /*no L1 inc*/, buf_desc_id_0, 0b0 /*no dvalid*/);
    std::uint32_t unpack_instrn1 = TT_OP_UNPACR2_TILE_INC(0b0 /*no SrcS tile inc*/, 0b1 /*L1 inc*/, buf_desc_id_1, 0b1 /*Set dvalid*/);

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_instrn0, unpack_instrn1);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Unpacks one SrcS slice pair (in0 then in1) using the MOP programmed by
 *        @ref _llk_unpack_srcs_binary_mop_config_.
 *
 * Caller sets the UNP_S L1 tile index once per 32x32 tile before the per-slice loop.
 */
inline void _llk_unpack_srcs_binary_()
{
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Issues only the in0 UNPACR2 of the slice pair that @ref _llk_unpack_srcs_binary_ would unpack.
 *
 * Same operands as the MOP's first instruction. Must be followed by @ref _llk_unpack_srcs_binary_in1_ for the
 * same slice before the next in0, so the unpack thread order matches the MOP.
 *
 * @tparam BUF_DESC_ID_0: Buffer descriptor id for L1 input 0; must match buf_desc_id_0 of
 *         @ref _llk_unpack_srcs_binary_mop_config_
 */
template <std::uint32_t BUF_DESC_ID_0>
inline void _llk_unpack_srcs_binary_in0_()
{
    TTI_UNPACR2_TILE_INC(0b1 /*SrcS tile inc*/, 0b0 /*no L1 inc*/, BUF_DESC_ID_0, 0b0 /*no dvalid*/);
}

/**
 * @brief Issues only the in1 UNPACR2 (L1 inc, dvalid) of the slice pair; second half of
 *        @ref _llk_unpack_srcs_binary_in0_.
 *
 * @tparam BUF_DESC_ID_1: Buffer descriptor id for L1 input 1; must match buf_desc_id_1 of
 *         @ref _llk_unpack_srcs_binary_mop_config_
 */
template <std::uint32_t BUF_DESC_ID_1>
inline void _llk_unpack_srcs_binary_in1_()
{
    TTI_UNPACR2_TILE_INC(0b0 /*no SrcS tile inc*/, 0b1 /*L1 inc*/, BUF_DESC_ID_1, 0b1 /*Set dvalid*/);
}

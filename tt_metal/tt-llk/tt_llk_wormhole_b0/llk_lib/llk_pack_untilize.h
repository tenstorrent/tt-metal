// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"
#include "sfpi.h"

using namespace ckernel;
using namespace ckernel::packer;

/**
 * @brief Whether an untilize waits for the packers to drain before moving their L1 destination.
 *
 * An untilized row is one output stream over the block's PACRs, and its tail is still being written after the closing
 * PACR issues. REG2FLOP does not wait for it. A 32-bit output row of more than 512 B (more than 4 tiles) packed from a
 * 16-bit Dest, while math writes the other Dest half, can still be in flight when the next row's or the next call's
 * destination is written, and some of its datums come out wrong. 16-bit output rows of up to 16 tiles and 32-bit ones
 * from a full-sync Dest drain in time, but the Dest width is not known here, so every 32-bit output row of more than
 * 4 tiles pays for the stall, which costs about as much as its pack.
 *
 * @param pack_dst_format: Output data format.
 * @param block_ct_dim: Tiles per block row.
 * @return True for a 32-bit output block row of more than 512 B.
 */
inline bool _llk_pack_untilize_syncs_row_address_(const std::uint32_t pack_dst_format, const std::uint32_t block_ct_dim)
{
    constexpr std::uint32_t max_unsynced_row_bytes = 512;
    const bool is_32_bit_output                    = SCALE_DATUM_SIZE(pack_dst_format, 1) == sizeof(std::uint32_t);
    return is_32_bit_output && SCALE_DATUM_SIZE(pack_dst_format, block_ct_dim * TILE_C_DIM) > max_unsynced_row_bytes;
}

/**
 * @brief Length of the row replay that @ref _llk_pack_untilize_mop_config_ records.
 *
 * @param sync_row_address: Whether the replay waits for the row to drain (see @ref _llk_pack_untilize_syncs_row_address_).
 * @return 11 with the wait, 10 without.
 */
inline std::uint32_t _llk_pack_untilize_row_replay_len_(const bool sync_row_address)
{
    return sync_row_address ? 11 : 10;
}

/**
 * @brief Configure the ADDR_MOD slots used by the untilize pack MOP.
 *
 * Programs the src Y increment/clear patterns the untilize MOP relies on to walk face rows and reset
 * between rows/faces for the selected layout.
 *
 * @tparam diagonal: True to configure for diagonal (per-packer split) untilize packing.
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums.
 */
template <bool diagonal = false, bool narrow_row = false>
inline void _llk_pack_untilize_configure_addrmod_()
{
    if constexpr (diagonal || narrow_row)
    {
        addr_mod_pack_t {
            .y_src = {.incr = 1},
        }
            .set(ADDR_MOD_0);
    }
    else
    {
        addr_mod_pack_t {
            .y_src = {.incr = 15}, // 4-bit value so max is 15. incadcxy will increment it by 1
        }
            .set(ADDR_MOD_0);
    }

    addr_mod_pack_t {
        .y_src = {.incr = 0, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_1);

    addr_mod_pack_t {
        .y_src = {.incr = 0, .clr = 1, .cr = 0},
    }
        .set(ADDR_MOD_2);

    addr_mod_pack_t {
        .y_src = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_3);
}

/**
 * @brief Build and program the packer MOP template for an untilize (tilized -> row-major) pack.
 *
 * Programs a MOP that walks face rows and tiles within the block, packing rows out in row-major
 * order, and (when packing a partial block) records a replay buffer that advances the L1 destination
 * address by the per-row stride.
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks.
 * @tparam diagonal: True to configure for diagonal (per-packer split) untilize packing.
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums (row_num_datums).
 * @tparam row_num_datums: Number of datums per output row; 1 to FACE_C_DIM when narrow_row is set.
 * @param face_r_dim: Number of rows per face.
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param sync_row_address: When packing a partial block, wait for each row to drain before moving the packers' L1
 *        destination (see @ref _llk_pack_untilize_syncs_row_address_).
 * @note @ref _llk_pack_untilize_configure_addrmod_ must have programmed the ADDR_MOD slots.
 */
template <
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim    = block_ct_dim,
    bool diagonal                = false,
    bool narrow_row              = false,
    std::uint32_t row_num_datums = TILE_C_DIM>
inline void _llk_pack_untilize_mop_config_(const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4, const bool sync_row_address = false)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    const std::uint32_t PACKCNT              = diagonal ? (num_faces > 2 ? num_faces / 2 : num_faces) : ((face_r_dim < FACE_R_DIM) ? 1 : num_faces);
    constexpr std::uint32_t MEGAROW          = 1;
    constexpr std::uint32_t ZERO_OUTPUT_FLAG = p_pacr::P_ZERO_OUTPUT_DISABLED;
    constexpr std::uint32_t MOP_INNER_LOOP   = narrow_row ? (TILE_R_DIM / 4) : (diagonal ? FACE_R_DIM - 1 : 1);
    constexpr std::uint32_t MOP_OUTER_LOOP   = narrow_row ? 1 : block_ct_dim;

    if constexpr (diagonal)
    {
        ckernel::ckernel_template tmp(
            MOP_OUTER_LOOP,
            MOP_INNER_LOOP,
            TT_OP_INCADCXY(p_setadc::PAC, 0, 1, 0, 1),
            TT_OP_PACR(ADDR_MOD_0, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, MEGAROW, 0, 0));
        tmp.set_start_op(TT_OP_PACR(ADDR_MOD_0, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, MEGAROW, 0, 0));
        tmp.set_last_inner_loop_instr(TT_OP_PACR(ADDR_MOD_1, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, MEGAROW, 0, 0));
        tmp.set_end_ops(TT_OP_SETADCXX(p_setadc::PAC, 1 - 1, 0x0), TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0)); // w cnt points to the next tile
        tmp.program();
    }
    else
    {
        if constexpr (narrow_row)
        { // always
            ckernel::ckernel_template tmp(MOP_OUTER_LOOP, MOP_INNER_LOOP, TT_OP_PACR(ADDR_MOD_0, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, 0, 0, 0));
            tmp.program();
        }
        else
        {
            if (num_faces > 1)
            {
                // Inc ch0_y+=1 (addr_mod_0 will increment by 15)
                ckernel::ckernel_template tmp(MOP_OUTER_LOOP, MOP_INNER_LOOP, TT_OP_INCADCXY(p_setadc::PAC, 0, 0, 1, 0));
                tmp.set_start_op(TT_OP_PACR(ADDR_MOD_0, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, MEGAROW, 0, 0));
                tmp.set_end_ops(
                    TT_OP_PACR(ADDR_MOD_1, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, MEGAROW, 0, 0),
                    TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0)); // w cnt points to the next tile
                tmp.program();
            }
            else
            {
                ckernel::ckernel_template tmp(MOP_OUTER_LOOP, MOP_INNER_LOOP, TT_OP_PACR(ADDR_MOD_1, ZERO_OUTPUT_FLAG, PACK_SEL(PACKCNT), 0, MEGAROW, 0, 0));
                tmp.set_end_op(TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0)); // w cnt points to the next tile
                tmp.program();
            }
        }

        if (block_ct_dim != full_ct_dim)
        {
            TT_REPLAY(ckernel::packer::replay_buf_offset, _llk_pack_untilize_row_replay_len_(sync_row_address), 0, 1);
            TTI_PACR(ADDR_MOD_3, 0, 0xf, 0, 0, 1, 1); // close block
            // update l1 address
            TTI_ADDDMAREG(0, p_gpr_pack::OUTPUT_ADDR, p_gpr_pack::OUTPUT_ADDR, p_gpr_pack::OUTPUT_ADDR_OFFSET);
            TTI_ADDDMAREG(0, p_gpr_pack::OUTPUT_ADDR + 1, p_gpr_pack::OUTPUT_ADDR + 1, p_gpr_pack::OUTPUT_ADDR_OFFSET);
            TTI_ADDDMAREG(0, p_gpr_pack::OUTPUT_ADDR + 2, p_gpr_pack::OUTPUT_ADDR + 2, p_gpr_pack::OUTPUT_ADDR_OFFSET);
            TTI_ADDDMAREG(0, p_gpr_pack::OUTPUT_ADDR + 3, p_gpr_pack::OUTPUT_ADDR + 3, p_gpr_pack::OUTPUT_ADDR_OFFSET);
            if (sync_row_address)
            {
                TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
            }
            TTI_REG2FLOP(1, 0, 0, 0, THCON_SEC0_REG1_L1_Dest_addr_ADDR32 - THCON_CFGREG_BASE_ADDR32, p_gpr_pack::OUTPUT_ADDR);
            TTI_REG2FLOP(1, 0, 0, 0, THCON_SEC0_REG8_L1_Dest_addr_ADDR32 - THCON_CFGREG_BASE_ADDR32, p_gpr_pack::OUTPUT_ADDR + 1);
            TTI_REG2FLOP(1, 0, 0, 0, THCON_SEC1_REG1_L1_Dest_addr_ADDR32 - THCON_CFGREG_BASE_ADDR32, p_gpr_pack::OUTPUT_ADDR + 2);
            TTI_REG2FLOP(1, 0, 0, 0, THCON_SEC1_REG8_L1_Dest_addr_ADDR32 - THCON_CFGREG_BASE_ADDR32, p_gpr_pack::OUTPUT_ADDR + 3);
            TTI_NOP;
        }
    }
}

/**
 * @brief Initialize the packer for an untilize pack op.
 *
 * Configures ADDR_MODs and the untilize MOP, and (when packing a partial block) stores the per-row L1
 * destination address offset so the MOP can advance the L1 address per row, then programs the packer
 * X counter for the row width.
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks (must be divisible by block_ct_dim).
 * @tparam diagonal: True to configure for diagonal (per-packer split) untilize packing.
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums (row_num_datums), from a single tile
 *         column: block_ct_dim and full_ct_dim must be 1.
 * @tparam row_num_datums: Number of datums per output row; 1 to FACE_C_DIM when narrow_row is set.
 * @param pack_dst_format: Destination (L1) data format.
 * @param face_r_dim: Number of rows per face.
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @note On the math thread, @ref _llk_math_eltwise_unary_datacopy_ (A2D) populates the dest register this packer reads.
 * @note Pair with @ref _llk_pack_untilize_uninit_ after the matching @ref _llk_pack_untilize_ execute calls.
 */
template <
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim    = block_ct_dim,
    bool diagonal                = false,
    bool narrow_row              = false,
    std::uint32_t row_num_datums = TILE_C_DIM>
inline void _llk_pack_untilize_init_(const std::uint32_t pack_dst_format, const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4)
{
    static_assert(full_ct_dim % block_ct_dim == 0, "full_ct_dim must be divisible by block_ct_dim");
    // Each narrow row is read from one face of the dest register, so it holds at most FACE_C_DIM datums.
    static_assert(!narrow_row || (row_num_datums >= 1 && row_num_datums <= FACE_C_DIM), "row_num_datums must be 1 to FACE_C_DIM for narrow_row packing");
    // The narrow-row MOP packs one tile: its outer loop is 1 and it has no INCADCZW, and the packer 1-3 start offsets
    // scale by full_ct_dim, so a wider block would drop tiles and leave gaps between the packers.
    static_assert(!narrow_row || (block_ct_dim == 1 && full_ct_dim == 1), "narrow_row packing needs block_ct_dim == full_ct_dim == 1");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    _llk_pack_untilize_configure_addrmod_<diagonal, narrow_row>();

    _llk_pack_untilize_mop_config_<block_ct_dim, full_ct_dim, diagonal, narrow_row, row_num_datums>(
        face_r_dim, num_faces, _llk_pack_untilize_syncs_row_address_(pack_dst_format, block_ct_dim));

    if (block_ct_dim != full_ct_dim)
    {
        // Match BH: 2 face-cols per tile-row for num_faces>=2; old WH `num_faces/2` gave 1 only at num_faces==2 (#52175).
        const std::uint32_t output_addr_offset = SCALE_DATUM_SIZE(pack_dst_format, full_ct_dim * ((num_faces == 1) ? 1 : 2) * FACE_C_DIM);
        TT_SETDMAREG(0, LOWER_HALFWORD(output_addr_offset / 16), 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET)); // store 16B aligned row offset address
    }

    // Pack row by row
    if constexpr (diagonal)
    {
        TTI_SETADCXX(p_setadc::PAC, 0, 0x0);
    }
    else if constexpr (narrow_row)
    {
        TTI_SETADCXX(p_setadc::PAC, row_num_datums - 1, 0x0);
    }
    else
    {
        TTI_SETADCXX(p_setadc::PAC, FACE_C_DIM - 1, 0x0);
    }
}

/**
 * @brief No-op teardown after an untilize pack op.
 *
 * The packer x-start/x-end is transient and reprogrammed by each operation's init (see tt-llk#1036),
 * so there is nothing to restore here.
 *
 * @note Call @ref _llk_pack_untilize_init_ before this function.
 */
inline void _llk_pack_untilize_uninit_()
{
}

/**
 * @brief Untilize-pack one block of tiles from the destination register to L1.
 *
 * Programs the L1 destination address and the packer counters, then runs the MOP once per face group,
 * advancing counters between face groups and resetting them afterward.
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks.
 * @tparam diagonal: True to configure for diagonal (per-packer split) untilize packing.
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums (row_num_datums), from a single tile
 *         column: block_ct_dim and full_ct_dim must be 1.
 * @tparam row_num_datums: Number of datums per output row; 1 to FACE_C_DIM when narrow_row is set.
 * @tparam tile_dst_ct_offset: Compile-time column-tile offset into the destination register.
 * @param address: L1 destination base address for the block.
 * @param pack_dst_format: Destination (L1) data format.
 * @param face_r_dim: Number of rows per face.
 * @param tile_dst_rt_offset: Runtime row-tile offset into the destination register.
 * @note Call @ref _llk_pack_untilize_init_ with matching template/runtime args before this function, and
 *       @ref _llk_pack_untilize_uninit_ once all untilize-pack calls are complete.
 */
template <
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim        = block_ct_dim,
    bool diagonal                    = false,
    bool narrow_row                  = false,
    std::uint32_t row_num_datums     = TILE_C_DIM,
    std::uint32_t tile_dst_ct_offset = 0>
inline void _llk_pack_untilize_(
    const std::uint32_t address, const std::uint32_t pack_dst_format, const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t tile_dst_rt_offset = 0)
{
    static_assert(full_ct_dim % block_ct_dim == 0, "full_ct_dim must be divisible by block_ct_dim");

    const bool sync_row_address = _llk_pack_untilize_syncs_row_address_(pack_dst_format, block_ct_dim);
    if (sync_row_address)
    {
        // The previous call's last row may still be in flight.
        TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::PACK);
    }
    program_packer_untilized_destination<block_ct_dim, full_ct_dim, diagonal, row_num_datums>(address, pack_dst_format);
    const std::uint32_t row_replay_len = _llk_pack_untilize_row_replay_len_(sync_row_address);

    if constexpr (narrow_row)
    {
        ckernel::ckernel_template::run();
    }
    else
    {
        const std::uint32_t num_rows = (face_r_dim < FACE_R_DIM) ? face_r_dim : TILE_R_DIM / 4;

        for (std::uint32_t row = 0; row < num_rows; row++)
        {
            set_dst_write_addr(tile_dst_ct_offset + tile_dst_rt_offset); // Clear tile counter
            ckernel::ckernel_template::run();
            TTI_ADDRCRXY(p_setadc::PAC, 0, 0, 1, 0, 0b0010); // Read new row in the tile
            if constexpr (block_ct_dim != full_ct_dim)
            {
                TT_REPLAY(ckernel::packer::replay_buf_offset, row_replay_len, 0, 0); // update row address
            }
        }
    }

    if constexpr (block_ct_dim == full_ct_dim)
    {
        TTI_PACR(ADDR_MOD_2, 0, 0xf, 0, 0, 1, 1); // close block
    }
}

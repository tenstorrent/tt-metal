// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "experimental/llk_custom_mm_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

// CUSTOM_MM, Wormhole B0 port of the Blackhole unpack.
// in0 (SrcB): [{1, 2, 4, 8}, 32] tiles, kt_dim of them, contiguous in L1.
// in1 (SrcA): [32, 32] tiles, one per (k-tile, output column), walked with block_increment between the output
//             columns of a k-tile and inner_increment from the last column of one k-tile to the first of the next.
//
// Blackhole steps the SrcA L1 base with CFGSHIFTMASK (base += SCRATCH value), which Wormhole lacks. Here the same
// step is RDCFG / ADDDMAREG / REG2FLOP on the base-address config word (the Wormhole matmul unpack's mechanism),
// with the increments held in unpack GPRs, and the sequence is issued from the unpack thread per tile instead of
// from a MOP (the replay buffer cannot hold Blackhole's 32-instruction layout with 3-instruction steps).
//
// SrcB layout: an 8-row in0 tile is unpacked by one UNPACR of 2 * 8 * 16 datums, so its two faces land at SrcB rows
// [0, 8) and [8, 16) (Blackhole: rows 0 and 16), and the math steps SrcB by 8. A shorter tile (face_r_dim 1, 2 or 4)
// goes face by face (as the Wormhole matmul unpacks partial faces): face 1 at SrcB row 16, the math stepping by 16
// -- a face_r_dim step would point MVMUL at an SrcB row that is not a multiple of 8.

namespace custom_mm_wh
{
// ADDDMAREG takes 3 cycles when both operands sit in one aligned group of four GPRs (4 otherwise), so in1's steps, taken
// every tile, share TMP0's group (12-15).
constexpr std::uint32_t GPR_ADDR_A  = p_gpr_unpack::TMP0;   // running SrcA (in1) L1 base
constexpr std::uint32_t GPR_ADDR_B  = p_gpr_unpack::TMP1;   // running SrcB (in0) L1 base
constexpr std::uint32_t GPR_BLOCK_A = 14;                   // in1 step between output columns (free unpack GPR)
constexpr std::uint32_t GPR_INNER_A = 15;                   // in1 step to the next k-tile (free unpack GPR)
constexpr std::uint32_t GPR_STEP_B  = p_gpr_unpack::TMP_LO; // in0 step to the next k-tile

// in0 unpacked face by face (face_r_dim below 8), set by the init.
inline bool b_face_split = false;

// SrcB rows from in0's first face to its second, for the math's address mods.
constexpr std::uint32_t srcb_face_step(const std::uint32_t face_r_dim)
{
    return face_r_dim < 8 ? 16 : face_r_dim;
}

inline void set_gpr32(const std::uint32_t gpr, const std::uint32_t value)
{
    TT_SETDMAREG(0, LOWER_HALFWORD(value), 0, LO_16(gpr));
    TT_SETDMAREG(0, UPPER_HALFWORD(value), 0, HI_16(gpr));
}

// base(cfg_addr) += gpr_step, through the running copy in gpr_addr.
template <std::uint32_t cfg_addr>
inline void bump_base(const std::uint32_t gpr_addr, const std::uint32_t gpr_step)
{
    TT_ADDDMAREG(0, gpr_addr, gpr_addr, gpr_step);
    TT_REG2FLOP(1, 0, 0, 0, cfg_addr - THCON_CFGREG_BASE_ADDR32, gpr_addr);
    TTI_NOP; // REG2FLOP settles before the next UNPACR reads the base
}

// base(cfg_addr) = gpr_next, the next tile's address computed one step ahead; then gpr_next += gpr_step for the tile
// after it. The add stands in for bump_base's NOP: it holds the thread while REG2FLOP settles.
template <std::uint32_t cfg_addr>
inline void advance_base(const std::uint32_t gpr_next, const std::uint32_t gpr_step)
{
    TT_REG2FLOP(1, 0, 0, 0, cfg_addr - THCON_CFGREG_BASE_ADDR32, gpr_next);
    TT_ADDDMAREG(0, gpr_next, gpr_next, gpr_step);
}
} // namespace custom_mm_wh

// TT_MOP has a 7-bit loop count (kept for API parity with Blackhole).
constexpr std::uint32_t CUSTOM_MM_MAX_MOP_ITERATIONS = 128;

/**
 * @brief Initialize the unpacker for custom_mm (Wormhole).
 *
 * @tparam transpose: Transpose in1 faces (within-face, Haloize) during unpack.
 * @tparam clear_src: Clear SrcB before the first use.
 * @param unpB_face_r_dim: Face rows of in0, one of {1, 2, 4, 8}.
 * @param unpA_dst_format: in1's unpack destination format (unused on Wormhole: no Bfp4 tuning).
 * @param ct_dim: Output column tiles (unused at init on Wormhole).
 * @param unpA_num_faces: in1 face count (4, or 2 for a narrow tile).
 * @note Pair with @ref _llk_math_sdpa_custom_mm_init_ on the math thread.
 */
template <bool transpose = false, bool clear_src = true>
inline void _llk_unpack_AB_custom_mm_init_(
    const std::uint32_t unpB_face_r_dim,
    [[maybe_unused]] const std::uint32_t unpA_dst_format,
    [[maybe_unused]] const std::uint32_t ct_dim = 1,
    const std::uint32_t unpA_num_faces          = TILE_NUM_FACES)
{
    LLK_ASSERT(custom_mm_legal_in1_num_faces(unpA_num_faces), "custom_mm: in1 must have 4 faces, or 2 for a [32, 16] tile");
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(transpose ? 1 : 0);

    // One UNPACR per tile on both sides: all of in1, both faces of in0.
    const std::uint32_t unpA_x_end = unpA_num_faces * FACE_R_DIM * FACE_C_DIM - 1;
    custom_mm_wh::b_face_split     = unpB_face_r_dim < 8;
    const std::uint32_t unpB_x_end = (custom_mm_wh::b_face_split ? 1 : 2) * unpB_face_r_dim * FACE_C_DIM - 1;
    TT_SETADCXX(p_setadc::UNP_A, unpA_x_end, 0x0);
    TT_SETADCXX(p_setadc::UNP_B, unpB_x_end, 0x0);

    if constexpr (clear_src)
    {
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::UNPACK);
        TTI_UNPACR_NOP(p_srcs::SrcB, p_unpacr_nop::UNP_ZEROSRC);
    }

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

/**
 * @brief Issue the unpacks of one custom_mm block: for each k-tile, every in1 tile of its output columns, with the
 * in0 tile after the first. The base addresses of context 0 must already hold the first tiles.
 */
inline void _llk_unpack_AB_custom_mm_run_(
    volatile std::uint32_t* cfg,
    const std::uint32_t address_a,
    const std::uint32_t address_b,
    const std::uint32_t tile_size_b,
    const std::uint32_t block_increment,
    const std::uint32_t inner_increment,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim)
{
    using namespace custom_mm_wh;
    LLK_ASSERT(kt_dim >= 1 && ct_dim >= 1, "custom_mm: kt_dim and ct_dim must be at least 1");

    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = address_b;
    // The address GPRs run one tile ahead of the bases (advance_base).
    set_gpr32(GPR_ADDR_A, address_a + (ct_dim == 1 ? inner_increment : block_increment));
    set_gpr32(GPR_ADDR_B, address_b + tile_size_b);
    set_gpr32(GPR_BLOCK_A, block_increment);
    set_gpr32(GPR_INNER_A, inner_increment);
    set_gpr32(GPR_STEP_B, tile_size_b);

    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

    for (std::uint32_t kt = 0; kt < kt_dim; kt++)
    {
        for (std::uint32_t ct = 0; ct < ct_dim; ct++)
        {
            TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000000, 1); // in1 tile, set dvalid
            if (ct == 0)
            {
                if (b_face_split)
                {
                    // face 0 to SrcB row 0, face 1 to row 16 (the Z counters step a face in L1 and in SrcB)
                    TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00010001, 0);
                    TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00010001, 1);    // set dvalid
                    TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0101); // ch0_z = ch1_z = 0
                }
                else
                {
                    TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00000000, 1); // in0 tile (both faces), set dvalid
                }
                advance_base<THCON_SEC1_REG3_Base_address_ADDR32>(GPR_ADDR_B, GPR_STEP_B);
            }
            // The step out of the next tile: to the next k-tile when that one ends its row of output columns.
            const bool next_ends_row = ct_dim == 1 || ct + 2 == ct_dim;
            advance_base<THCON_SEC0_REG3_Base_address_ADDR32>(GPR_ADDR_A, next_ends_row ? GPR_INNER_A : GPR_BLOCK_A);
        }
    }

    t6_semaphore_get(semaphore::UNPACK_SYNC);
    wait_for_next_context(1);
    reset_config_context();

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

/**
 * @brief Unpack one custom_mm block: in0 tiles [tile_index_b, +kt_dim), in1 tiles from tile_index_a.
 *
 * @tparam read_transposed: in1 is [ct_dim rows of kt_dim tiles] (read column-wise); else [kt_dim rows of ct_dim].
 * @note Call @ref _llk_unpack_AB_custom_mm_init_ first; pair with @ref _llk_math_sdpa_custom_mm_ on math.
 */
template <bool read_transposed = false>
inline void _llk_unpack_AB_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim)
{
    volatile std::uint32_t* cfg = get_cfg_pointer();

    const std::uint32_t block_increment = read_transposed ? kt_dim * tile_size_a : tile_size_a;
    const std::uint32_t inner_increment = read_transposed ? -(((ct_dim - 1) * kt_dim) - 1) * tile_size_a : tile_size_a;

    const std::uint32_t address_a = base_address_a + tile_size_a * tile_index_a;
    const std::uint32_t address_b = base_address_b + tile_size_b * tile_index_b;

    wait_for_next_context(1);
    reset_config_context();

    _llk_unpack_AB_custom_mm_run_(cfg, address_a, address_b, tile_size_b, block_increment, inner_increment, kt_dim, ct_dim);
}

/**
 * @brief Unpacker 0 geometry of an exponents-first run: @p run_tiles block-float in1 tiles stored as all their exponents,
 * then all their mantissas, i.e. one tile of run_tiles 1024-datum faces, so the Z counter alone steps from tile to tile.
 * run_tiles = 0 restores the standard tile (four 256-datum faces).
 * @note Call after @ref _llk_unpack_AB_custom_mm_init_; restore before any other op unpacks to SrcA.
 */
inline void _llk_unpack_AB_custom_mm_set_run_(const std::uint32_t run_tiles)
{
    const std::uint32_t x_dim = run_tiles == 0 ? FACE_R_DIM * FACE_C_DIM : TILE_NUM_FACES * FACE_R_DIM * FACE_C_DIM;
    const std::uint32_t z_dim = run_tiles == 0 ? TILE_NUM_FACES : run_tiles;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(x_dim | (x_dim << 16));
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1, 16, 0xffff0000>(z_dim);
}

/**
 * @brief Unpack one custom_mm block whose in1 is an exponents-first run of kt_dim * ct_dim tiles in [k][n] order.
 *
 * Neither side's base address moves: UNPACR steps in1 a tile and in0 a face (or a tile's two) through its Z counter.
 *
 * @param base_address_a: The run's address (its first exponent), as the THCON base (16-byte words, less one).
 * @param base_address_b: The first in0 tile's.
 * @note Set the run's geometry with @ref _llk_unpack_AB_custom_mm_set_run_ (run_tiles = the stored run's length).
 */
inline void _llk_unpack_AB_custom_mm_run_exps_first_(
    const std::uint32_t base_address_a, const std::uint32_t base_address_b, const std::uint32_t kt_dim, const std::uint32_t ct_dim)
{
    LLK_ASSERT(kt_dim >= 1 && ct_dim >= 1 && kt_dim * ct_dim <= 64 && kt_dim <= 64, "custom_mm: an exponents-first run holds at most 64 tiles");
    volatile std::uint32_t* cfg = get_cfg_pointer();

    wait_for_next_context(1);
    reset_config_context();

    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = base_address_a;
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = base_address_b;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);

    for (std::uint32_t kt = 0; kt < kt_dim; kt++)
    {
        TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000001, 1); // in1 tile, ch0_z += 1, set dvalid
        if (custom_mm_wh::b_face_split)
        {
            TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00010001, 0);    // face 0 to SrcB row 0, then face 1 to row 16
            TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00010001, 1);    // set dvalid
            TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100); // ch1_z = 0; ch0_z stays on the next tile
        }
        else
        {
            TTI_UNPACR_COMMON(p_srcs::SrcB, 0b00000010, 1); // in0 tile (both faces), ch0_z += 2, set dvalid
        }
        for (std::uint32_t ct = 1; ct < ct_dim; ct++)
        {
            TTI_UNPACR_COMMON(p_srcs::SrcA, 0b00000001, 1);
        }
    }

    t6_semaphore_get(semaphore::UNPACK_SYNC);
    wait_for_next_context(1);
    reset_config_context();

    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

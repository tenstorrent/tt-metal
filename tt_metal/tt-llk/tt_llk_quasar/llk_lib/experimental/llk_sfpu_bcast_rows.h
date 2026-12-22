// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_buf_desc.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_dest_tile_chain.h"
#include "llk_srcs.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

/*************************************************************************
 * LLK SFPU ROW BROADCAST INTO DEST, FROM L1 (the SFPU thread writes start values)
 *************************************************************************/

// The SFPU thread copies a row of L1 down every row of a Dest tile, e.g. a bias row as the start value of an
// accumulator, with units no matmul uses: unpacker 2 brings the row into SrcS, the SFPU loads it from there into its
// registers, repeated down their four rows, and stores it into the tile. Neither the FPU, nor SrcA or SrcB, nor
// unpackers 0 and 1 take part, so the math and unpack threads run their products meanwhile; the copy is exact (the
// stores write the 16-bit cells the unpacker made of the L1 datums).
//
// One load serves two row broadcasts: the rows of two tiles, each as the row of its left faces and the row of its right
// faces (the first rows of a tile's two top faces are the tile's first row). A tile's 64 Dest rows take 32 stores: an
// SFPU store writes four rows of the even or of the odd columns.
//
// It is the thread's side of the Dest tile chain (llk_dest_tile_chain.h): it writes a tile once the packer has read the
// tile's last contents (a unit of TILE_FREE), and says that a Dest section's tiles have their start values, written
// (a unit of HALF_READY).

namespace llk_sfpu_bcast_rows_detail
{
// The rows a load holds, and the two halves of a row: the row of a tile's left faces and that of its right faces.
constexpr std::uint32_t rows       = 2;
constexpr std::uint32_t row_halves = 2;
// The SFPU registers after a load: half h of row r is in register 2 r + h (its odd columns) and in the register
// lregs_half above it (its even columns), each holding the half row four times.
constexpr std::uint32_t lregs_half = rows * row_halves;

constexpr std::uint32_t odd_lreg(const std::uint32_t row, const std::uint32_t half)
{
    return row * row_halves + half;
}

constexpr std::uint32_t even_lreg(const std::uint32_t row, const std::uint32_t half)
{
    return lregs_half + odd_lreg(row, half);
}

static_assert(
    lregs_half == 4 && even_lreg(rows - 1, row_halves - 1) == ckernel::p_sfpu::LREG7, "the eight registers hold a load: SFPTRANSP takes four and four");

// An SFPU access covers sfpu_rows rows, and the two column sets are sfpu_column_step apart in its address.
constexpr std::uint32_t sfpu_rows        = 4;
constexpr std::uint32_t sfpu_column_step = 2;
constexpr std::uint32_t face_stores      = (ckernel::trisc::FACE_R_DIM / sfpu_rows) * sfpu_column_step;

// The thread's address modifiers: none, and the Dest counter on by a face behind a face's last store.
constexpr std::uint8_t store_addr_mod     = ckernel::ADDR_MOD_0;
constexpr std::uint8_t next_face_addr_mod = ckernel::ADDR_MOD_1;

// The thread's replay buffer holds the stores of one Dest face for each half of each row.
constexpr std::uint32_t replay_slots = 32;

constexpr std::uint32_t face_replay_start(const std::uint32_t row, const std::uint32_t half)
{
    return odd_lreg(row, half) * face_stores;
}

static_assert(face_replay_start(rows - 1, row_halves - 1) + face_stores <= replay_slots, "the faces' images do not fit the replay buffer");

// The buffer descriptor through which unpacker 2 reads L1 a row of 16 datums at a time.
constexpr std::uint8_t row_buf_desc_id = ckernel::trisc::BFD_ID_UNP2_SLICE0;

// Records the stores of one Dest face from half HALF of row ROW: the face's rows four at a time, the even columns
// and then the odd ones.
template <std::uint32_t ROW, std::uint32_t HALF>
inline void record_face()
{
    ckernel::load_replay_buf<face_replay_start(ROW, HALF), face_stores>(
        []
        {
#pragma GCC unroll 4
            for (std::uint32_t row = 0; row < ckernel::trisc::FACE_R_DIM; row += sfpu_rows)
            {
                const bool face_done = row + sfpu_rows == ckernel::trisc::FACE_R_DIM;
                TTI_SFPSTORE(even_lreg(ROW, HALF), ckernel::p_sfpu::sfpmem::UINT16, store_addr_mod, 0 /*done*/, row);
                TTI_SFPSTORE(
                    odd_lreg(ROW, HALF), ckernel::p_sfpu::sfpmem::UINT16, face_done ? next_face_addr_mod : store_addr_mod, 0 /*done*/, row + sfpu_column_step);
            }
        });
}
} // namespace llk_sfpu_bcast_rows_detail

/**
 * @brief Sets the SFPU thread up to broadcast rows of an L1 buffer into Dest tiles.
 *
 * Programs unpacker 2 to bring single rows of 16 datums of the buffer into SrcS, the thread's address modifiers and
 * its replay buffer (the stores of a Dest face), and makes every SFPU lane take part, with the conditional execution
 * enabled as the firmware leaves it.
 *
 * @param format: The buffer's data format in L1 and the Dest register's format. Float16_b only.
 * @param l1_base_addr_16B: The buffer's address in L1, in units of 16 bytes. The rows that
 *        @ref _llk_sfpu_bcast_rows_load_ names are counted from it.
 * @note Call it once on the SFPU thread (TRISC3). It takes the thread's ADDR_MOD_0 and ADDR_MOD_1, its whole replay
 *       buffer, unpacker 2 with its first buffer descriptor, and all eight SFPU registers, and puts the thread's Dest
 *       section base at the register's start. The thread initializes HALF_READY here, as the thread that posts it.
 */
inline void _llk_sfpu_bcast_rows_init_(const DataFormat format, const std::uint32_t l1_base_addr_16B)
{
    namespace detail = llk_sfpu_bcast_rows_detail;
    LLK_ASSERT(format == DataFormat::Float16_b, "the row broadcast copies 16-bit cells: Float16_b in L1 and in Dest");

    _llk_dest_tile_chain_init_<ckernel::dest_tile_chain::HALF_READY>();

    // The thread names its tiles in the whole of Dest (_llk_sfpu_bcast_rows_start_): its Dest section base goes to the
    // register's start, wherever an earlier SFPU operation on Dest left it.
    ckernel::trisc::_reset_dest_register_offset_();
    ckernel::trisc::_set_dest_section_base_<ckernel::TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());

    // Unpacker 2: one instruction a load, a "tile" of one row of 16 datums.
    _llk_unpack_configure_unary_<ckernel::p_unpacr::UNP_S>(format);
    _llk_unpack_srcs_config_<1 /*INSTRN_COUNT*/, 1 /*INSTRN_LOOP_COUNT*/>();
    ckernel::trisc::program_bfd<detail::row_buf_desc_id>(
        ckernel::make_tensor_shape(1 /*face_r_dim*/, ckernel::MAX_FACE_C_DIM, 1 /*num_faces_r_dim*/, 1 /*num_faces_c_dim*/),
        l1_base_addr_16B,
        static_cast<std::uint32_t>(format));
    TTI_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_S, 0 /*Value*/);
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_FACE_ROW_SEL, ckernel::p_unpacr::UNP_S, 0 /*Value*/);

    // The SFPU: every lane takes part in every instruction. The conditional execution stays enabled, with every lane's
    // result set, as the firmware sets it once at start-up: a later program on the core predicates its SFPU lanes on
    // it (v_if).
    ckernel::math::_init_sfpu_config_reg_();
    TTI_SFPENCC(3 /*imm12_math*/, 10 /*instr_mod1*/);

    ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(detail::store_addr_mod);
    ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::trisc::FACE_R_DIM}}.set(detail::next_face_addr_mod);
    detail::record_face<0, 0>();
    detail::record_face<0, 1>();
    detail::record_face<1, 0>();
    detail::record_face<1, 1>();
    ckernel::math::_reset_counters_<ckernel::p_setrwc::SET_ABD_F>();
}

/**
 * @brief Loads two rows of the L1 buffer into the SFPU's registers, each as two half rows of 16 datums, for the row
 * broadcasts of @ref _llk_sfpu_bcast_rows_tile_.
 *
 * Unpacker 2 brings the four half rows into SrcS one under the other; the SFPU loads their even and their odd columns
 * into four registers each and transposes them, which leaves every register with one half row in all four of its
 * rows. The SrcS bank goes back to the unpacker with the last load.
 *
 * @param row0_left: L1 row (16 datums, counted from the buffer's start) with the left half of row 0.
 * @param row0_right: The same for the right half of row 0.
 * @param row1_left: The same for the left half of row 1.
 * @param row1_right: The same for the right half of row 1.
 * @note Call @ref _llk_sfpu_bcast_rows_init_ first. The rows of a load replace those of the load before for every
 *       @ref _llk_sfpu_bcast_rows_tile_ issued behind it.
 */
inline void _llk_sfpu_bcast_rows_load_(
    const std::uint32_t row0_left, const std::uint32_t row0_right, const std::uint32_t row1_left, const std::uint32_t row1_right)
{
    namespace detail = llk_sfpu_bcast_rows_detail;
    static_assert(detail::rows * detail::row_halves == detail::sfpu_rows, "a load's half rows are the rows of one SFPU access");

    // SrcS rows 0 to 3 <- row 0's halves, row 1's halves: the order of the registers (odd_lreg, even_lreg).
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_S, 0 /*Value*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_S, row0_left);
    TTI_UNPACR2_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, detail::row_buf_desc_id, 0 /*SetDatValid*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_S, row0_right);
    TTI_UNPACR2_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, detail::row_buf_desc_id, 0 /*SetDatValid*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_S, row1_left);
    TTI_UNPACR2_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, detail::row_buf_desc_id, 0 /*SetDatValid*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_S, row1_right);
    TTI_UNPACR2_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, detail::row_buf_desc_id, 1 /*SetDatValid*/);

    // Four registers with the four rows' even columns, four with their odd ones; the transpose of four registers that
    // hold the same four rows leaves register r with row r four times. The loads wait for the SrcS bank.
#pragma GCC unroll 4
    for (std::uint32_t lreg = 0; lreg < detail::lregs_half; ++lreg)
    {
        TTI_SFPLOAD(detail::lregs_half + lreg, ckernel::p_sfpu::sfpmem::UINT16, detail::store_addr_mod, 0 /*done*/, ckernel::math::SFPU_SRCS_BASE_ADDR);
    }
#pragma GCC unroll 4
    for (std::uint32_t lreg = 0; lreg < detail::lregs_half; ++lreg)
    {
        TTI_SFPLOAD(
            lreg,
            ckernel::p_sfpu::sfpmem::UINT16,
            detail::store_addr_mod,
            lreg + 1 == detail::lregs_half ? 1 : 0 /*done*/,
            ckernel::math::SFPU_SRCS_BASE_ADDR + detail::sfpu_column_step);
    }
    TTI_SFPTRANSP;
}

/**
 * @brief Points the SFPU thread's Dest counter at a Dest tile: the first tile that @ref _llk_sfpu_bcast_rows_tile_
 * writes.
 *
 * @param dest_tile_idx: The tile's index in the whole Dest register, values = 0 - 15 with a 16-bit Dest
 */
inline void _llk_sfpu_bcast_rows_start_(const std::uint32_t dest_tile_idx)
{
    TT_SETRWC(ckernel::p_setrwc::CLR_NONE, 0 /*rwc_cr*/, dest_tile_idx * ckernel::trisc::NUM_FACES * ckernel::trisc::FACE_R_DIM, ckernel::p_setrwc::SET_D);
}

/**
 * @brief Copies row `row` of the last load down every row of the Dest tile the thread's Dest counter stands at, and
 * moves the counter on to the next tile.
 *
 * With take_free it first takes a unit of TILE_FREE: the tile holds results that the packer reads, and is written
 * only once the packer has read all of it.
 *
 * @param row: The row of the load to copy, values = 0 - 1. Its left half goes down the tile's two left faces, its
 *        right half down the two right ones.
 * @param take_free: The tile was packed since its last start value, or is being packed.
 * @note Between @ref _llk_sfpu_bcast_rows_start_ and @ref _llk_sfpu_bcast_rows_done_, behind the
 *       @ref _llk_sfpu_bcast_rows_load_ of the row. 32x32 tiles and a 16-bit Dest only.
 */
inline void _llk_sfpu_bcast_rows_tile_(const std::uint32_t row, const bool take_free)
{
    namespace detail = llk_sfpu_bcast_rows_detail;
    LLK_ASSERT(row < detail::rows, "a load holds two rows");
    if (take_free)
    {
        _llk_dest_tile_chain_get_<ckernel::dest_tile_chain::TILE_FREE>();
    }
    // The tile's four faces in Dest order: left, right, left, right.
#pragma GCC unroll 4
    for (std::uint32_t face = 0; face < ckernel::trisc::NUM_FACES; ++face)
    {
        TT_REPLAY(
            detail::face_replay_start(row, face % detail::row_halves),
            detail::face_stores,
            0 /*last*/,
            0 /*set_mutex*/,
            0 /*execute_while_loading*/,
            0 /*load_mode*/);
    }
}

/**
 * @brief Takes a unit of TILE_FREE for a Dest tile that the SFPU thread does not write: a tile that was packed and
 * gets no start value from it.
 *
 * @note The units come in the order the tiles were packed: take one for every packed tile, written or not.
 */
inline void _llk_sfpu_bcast_rows_skip_tile_()
{
    _llk_dest_tile_chain_get_<ckernel::dest_tile_chain::TILE_FREE>();
}

/**
 * @brief Says that a Dest section's tiles have their start values: posts a unit of HALF_READY once the SFPU has
 * written the thread's stores.
 *
 * @note Call it behind the last @ref _llk_sfpu_bcast_rows_tile_ of a section.
 */
inline void _llk_sfpu_bcast_rows_done_()
{
    // The unit promises written values: the post waits until the SFPU has finished the thread's instructions.
    TTI_STALLWAIT(ckernel::p_stall::STALL_SYNC, ckernel::p_stall::NOTHING, ckernel::p_stall::NOTHING, ckernel::p_stall::WAIT_SFPU);
    _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::HALF_READY>();
}

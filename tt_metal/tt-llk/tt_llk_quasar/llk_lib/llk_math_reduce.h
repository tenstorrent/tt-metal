// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

#include "ckernel_ops.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

/**
 * @brief Emit the pool instruction (GMPOOL for MAX, GAPOOL for SUM/AVG) matching the reduce pool type.
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam CLR_SRC: Source-clear mode applied after pooling (p_gpool CLR_* value)
 * @tparam POOL_SIZE: Pool face dimension (p_gpool DIM_* value)
 * @tparam ADDR_MOD: Address-mod slot used by the instruction
 * @tparam MAX_POOL_IDX_EN: Enable max-pool index output (p_gpool INDEX_* value)
 * @tparam DST_ADDR: Destination write address
 */
template <PoolType POOL_TYPE, std::uint8_t CLR_SRC, std::uint8_t POOL_SIZE, std::uint8_t ADDR_MOD, std::uint8_t MAX_POOL_IDX_EN, std::uint8_t DST_ADDR>
void tti_pool_instr_func()
{
    if constexpr (POOL_TYPE == PoolType::MAX)
    {
        TTI_GMPOOL(CLR_SRC, POOL_SIZE, ADDR_MOD, MAX_POOL_IDX_EN, DST_ADDR);
    }
    else
    {
        TTI_GAPOOL(CLR_SRC, POOL_SIZE, ADDR_MOD, MAX_POOL_IDX_EN, DST_ADDR);
    }
}

constexpr std::uint32_t REDUCE_ROW_GROUPS = FACE_R_DIM / ELTWISE_MATH_ROWS;

/**
 * @brief Dest rows one face occupies; faces shorter than MAX_FPU_ROWS are padded to MAX_FPU_ROWS rows.
 *
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
constexpr std::uint32_t _reduce_dest_face_rows_(const TensorShape& tensor_shape)
{
    return std::max<std::uint32_t>(tensor_shape.face_r_dim, MAX_FPU_ROWS);
}

/**
 * @brief Sets up addrmods for REDUCE_ROW SUM/AVG.
 *
 * @tparam DENSE_TILES: Place the face-row results as the faces of the output tile.
 * @tparam TILE_BANK: The data tile is in one SrcB bank (see @ref _llk_math_reduce_init_); false is the one-bank-per-face walk.
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <bool DENSE_TILES, bool TILE_BANK = false>
inline void _llk_math_reduce_row_sum_addrmod_(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    const std::uint32_t dest_row_pitch = DENSE_TILES ? FACE_R_DIM : _reduce_dest_face_rows_(tensor_shape) * tensor_shape.num_faces_c_dim;

    static_assert(!TILE_BANK || FACE_R_DIM == 2 * ELTWISE_MATH_ROWS, "The tile-bank walk steps SrcB over two row groups per face, see reduce_row_tile_bank");
    if constexpr (TILE_BANK)
    {
        // Walk of one SrcB bank (face k at rows 16k) for a face pair: face a rows 0 and 8, face a + 2 rows 0 and 8, once per phase.
        // Only forward SrcB moves: +8 within a face, +24 across to the second face (rows 32 and 40 of the bank). The end of a phase
        // returns to the carriage return, which is 0 for the f0/f2 pass and 16 for the f1/f3 pass.
        addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_0);
        addr_mod_t {.srcb = {.incr = FACE_R_DIM + ELTWISE_MATH_ROWS}}.set(ADDR_MOD_1);
        // Last phase of the f0/f2 pass: carriage return moves to the f1 face (16) and the fidelity phase restarts
        addr_mod_t {.srcb = {.incr = FACE_R_DIM, .cr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);
        // End of a phase that is followed by another phase of the same pass
        addr_mod_t {.srcb = {.incr = 0, .cr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_3);
        // End of the tile
        addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_4);
        return;
    }

    addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_0);
    addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_1);
    addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(dest_row_pitch)}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);
}

/**
 * @brief Sets up mop config for reduce row SUM/AVG operations.
 *
 * For reduce row, in a 32 x 32 tile, faces layout would be the following:
 * --------------------
 * Face 0    | Face 1
 * --------------------
 * Face 2    | Face 3
 * --------------------
 * In order to get 32x1 column output (which means 2 output faces, 16x1 col each), each face is multiplied (MVMUL) by the transposed scaler,
 * Face 0 + Face 1 are accumulated together, and Face 2 & 3 are accumulated together.
 *
 * @tparam TILE_BANK: The data tile is in one SrcB bank (see @ref _llk_math_reduce_init_); false is the one-bank-per-face walk.
 * @tparam DENSE_TILES: Place the face-row results as the faces of the output tile (tile-bank walk only; see @ref _llk_math_reduce_row_sum_addrmod_).
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <bool TILE_BANK = false, bool DENSE_TILES = false>
inline void _llk_math_reduce_row_sum_mop_config_(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    const std::uint32_t row_groups = std::max<std::uint32_t>(tensor_shape.face_r_dim / ELTWISE_MATH_ROWS, 1);
    const std::uint32_t last_row   = (row_groups - 1) * ELTWISE_MATH_ROWS;
    static_assert(
        !TILE_BANK || FACE_R_DIM == 2 * ELTWISE_MATH_ROWS, "The tile-bank MOP hard-codes rows 0/8/32/40 and SrcB steps +24/+16, see reduce_row_tile_bank");
    if constexpr (TILE_BANK)
    {
        // One phase of a face pair is one MVMUL per row group of each of its two faces
        constexpr std::uint32_t mvmuls_per_phase = 2 * REDUCE_ROW_GROUPS;
        static_assert(!TILE_BANK || mvmuls_per_phase == 4, "The replay bodies below issue four MVMULs per phase");
        // One SrcB bank holds the whole tile. Two passes, f0/f2 and then f1/f3, each walking every fidelity phase of its two faces
        // (f0 then f2 within a phase). The faces of one pass write different Dest rows (f0 and f1 rows 0-15, f2 and f3 rows 32-47), so
        // two writes of the same Dest rows are four MVMULs apart (face-major had two), and every Dest lane still accumulates all
        // phases of its first face and then all phases of its second, the order of the one-bank-per-face walk. Only the tile's last
        // MVMUL releases the bank.
        // Dest rows of the f0/f1 pair and of the f2/f3 pair (one output face pair further: 2 faces of FACE_R_DIM rows; one face with DENSE_TILES)
        constexpr std::uint32_t pair1_dest = (DENSE_TILES ? 1 : 2) * FACE_R_DIM;
        constexpr std::uint32_t pair0_row0 = 0;
        constexpr std::uint32_t pair0_row1 = ELTWISE_MATH_ROWS;
        constexpr std::uint32_t pair1_row0 = pair1_dest;
        constexpr std::uint32_t pair1_row1 = pair1_dest + ELTWISE_MATH_ROWS;
        // Slots 0-3 hold a phase that is followed by another phase of its pass, slots 4-7 the last phase of the f0/f2 pass, slots 8-11 the
        // tile's last phase
        load_replay_buf(
            0 /*start_idx*/,
            3 * mvmuls_per_phase /*len*/,
            false,
            0,
            0,
            []
            {
                for (std::uint32_t form = 0; form < 3; form++)
                {
                    const std::uint32_t end_mod = form == 0 ? ADDR_MOD_3 : (form == 1 ? ADDR_MOD_2 : ADDR_MOD_4);
                    const std::uint32_t clear_b = form == 2 ? p_setrwc::CLR_B : p_setrwc::CLR_NONE;
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_0, pair0_row0);
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_1, pair0_row1);
                    TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_0, pair1_row0);
                    TT_MVMUL(clear_b, 0 /*instr_mod19*/, end_mod, pair1_row1);
                }
            });
        constexpr std::uint32_t next_phase =
            TT_OP_REPLAY(0 /*start_idx*/, mvmuls_per_phase /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        constexpr std::uint32_t pass_last_phase =
            TT_OP_REPLAY(mvmuls_per_phase /*start_idx*/, mvmuls_per_phase /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        constexpr std::uint32_t tile_last_phase = TT_OP_REPLAY(
            2 * mvmuls_per_phase /*start_idx*/, mvmuls_per_phase /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        ckernel_template temp(2 /*outer loop: f0/f2 pass, f1/f3 pass*/, fidelity.phase_count /*inner loop: phases*/, next_phase);
        temp.set_last_inner_loop_instr(pass_last_phase);
        temp.set_last_outer_loop_instr(tile_last_phase);
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }
    // Every tiny face is its own SrcB bank, so each face waits for its bank.
    const bool wait_srcb    = tensor_shape.face_r_dim < FACE_R_DIM;
    const std::uint32_t len = fidelity.phase_count * row_groups + (wait_srcb ? 1 : 0);

    load_replay_buf(
        0,
        2 * len,
        false,
        0,
        0,
        [phase_count = fidelity.phase_count, last_row, wait_srcb]
        {
            for (std::uint32_t face = 0; face < 2; face++)
            {
                if (wait_srcb)
                {
                    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
                }
                for (std::uint32_t phase = 1; phase <= phase_count; phase++)
                {
#pragma GCC unroll 4
                    for (const auto row : fpu_row_offsets<FACE_R_DIM>())
                    {
                        if (row < last_row)
                        {
                            TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_0, row);
                        }
                        else if (row == last_row)
                        {
                            if (phase < phase_count)
                            {
                                TTI_MVMUL(p_setrwc::CLR_NONE, 0 /*instr_mod19*/, ADDR_MOD_1, row);
                            }
                            else if (face == 0)
                            {
                                TTI_MVMUL(p_setrwc::CLR_B, 0 /*instr_mod19*/, ADDR_MOD_2, row);
                            }
                            else
                            {
                                TTI_MVMUL(p_setrwc::CLR_B, 0 /*instr_mod19*/, ADDR_MOD_3, row);
                            }
                        }
                    }
                }
            }
        });

    const std::uint32_t face             = TT_OP_REPLAY(0 /*start_idx*/, len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    const std::uint32_t last_face_in_row = TT_OP_REPLAY(len, len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    ckernel_template temp = (tensor_shape.num_faces_c_dim == 1) ? ckernel_template(1 /*outer loop*/, tensor_shape.num_faces_r_dim, last_face_in_row)
                                                                : ckernel_template(1 /*outer loop*/, tensor_shape.num_faces_r_dim, face, last_face_in_row);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up addrmods for REDUCE_ROW MAX.
 *
 * When the tile sits in one SrcA bank (ROW_MAX_TILE_BANK and @ref reduce_row_max_tile_bank), ADDR_MOD_1 to ADDR_MOD_3 step SrcA through its
 * four faces in the order f0, f2, f1, f3; otherwise they step Dest from one face-row to the next. ADDR_MOD_4 and ADDR_MOD_5 step the copy-back.
 *
 * @tparam DENSE_TILES: Place the face-row results as the faces of the output tile.
 * @tparam ROW_MAX_TILE_BANK: see @ref _llk_math_reduce_init_
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <bool DENSE_TILES, bool ROW_MAX_TILE_BANK>
inline void _llk_math_reduce_row_max_addrmod_(const TensorShape& tensor_shape)
{
    const std::uint32_t row_groups     = std::max<std::uint32_t>(tensor_shape.face_r_dim / ELTWISE_MATH_ROWS, 1);
    const std::uint32_t dest_row_pitch = DENSE_TILES ? FACE_R_DIM : _reduce_dest_face_rows_(tensor_shape) * tensor_shape.num_faces_c_dim;

    addr_mod_t {}.set(ADDR_MOD_0);
    if (ROW_MAX_TILE_BANK && reduce_row_max_tile_bank(tensor_shape))
    {
        // Face k sits at SrcA row 16k of one bank: the pools walk f0, f2, f1, f3 and leave SrcA at row 0 for the copy-back
        addr_mod_t {.srca = {.incr = 2 * FACE_R_DIM}}.set(ADDR_MOD_1);
        addr_mod_t {.srca = {.incr = FACE_R_DIM, .cr = 1}}.set(ADDR_MOD_2);
        addr_mod_t {.srca = {.clr = 1}}.set(ADDR_MOD_3);
    }
    else
    {
        addr_mod_t {.dest = {.incr = static_cast<std::uint16_t>(tensor_shape.num_faces_c_dim == 1 ? dest_row_pitch : 0)}}.set(ADDR_MOD_1);
        addr_mod_t {.dest = {.incr = static_cast<std::uint16_t>(dest_row_pitch)}}.set(ADDR_MOD_2);
        addr_mod_t {.dest = {.clr = 1}}.set(ADDR_MOD_3);
    }
    addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_4);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(dest_row_pitch - (row_groups - 1) * ELTWISE_MATH_ROWS)}}.set(ADDR_MOD_5);
}

/**
 * @brief Row Max replay window layout of @ref _llk_math_reduce_row_max_mop_config_. REDUCE_ROW_MAX_MOVE_PAIR_LEN and REDUCE_ROW_GROUPS are
 * the numbers of instructions emitted by @ref _reduce_row_max_move_pair_ and @ref _reduce_row_max_copy_back_.
 * - One-bank full tile (f0, f2, f1, f3) and (32, 16) tile on the 8-row FPU: the GMPOOLs, then REDUCE_ROW_MAX_TWO_FACE_ROWS_LEN slots
 *   (@ref _reduce_row_max_transpose_face_rows_): ZEROSRC, both MOVD2B pairs and both copy-backs, face-row 0 staged at SrcB rows 32-47 and
 *   face-row 1 at rows 48-63. The MOP replays the whole window once per tile.
 * - Full tile with one bank per face and the generic window: NUM_FACES GMPOOLs, one ZEROSRC, one MOVD2B pair and one copy-back
 *   (REDUCE_ROW_MAX_WINDOW_LEN slots, the copy-back at REDUCE_ROW_MAX_COPY_BACK_SLOT); the full-tile window issues the GMPOOL of face 3
 *   after the pair. The MOP replays the pair and the copy-back once per face-row, each time through SrcB rows 32-47.
 */
constexpr std::uint32_t REDUCE_ROW_MAX_MOVE_PAIR_LEN  = 2;
constexpr std::uint32_t REDUCE_ROW_MAX_COPY_BACK_SLOT = NUM_FACES /*GMPOOLs*/ + 1 /*ZEROSRC*/ + REDUCE_ROW_MAX_MOVE_PAIR_LEN;
constexpr std::uint32_t REDUCE_ROW_MAX_WINDOW_LEN     = REDUCE_ROW_MAX_COPY_BACK_SLOT + REDUCE_ROW_GROUPS;
constexpr std::uint32_t REDUCE_ROW_MAX_TWO_FACE_ROWS_LEN =
    1 /*ZEROSRC*/ + MAX_NUM_FACES_R_DIM /*face-rows*/ * (REDUCE_ROW_MAX_MOVE_PAIR_LEN + REDUCE_ROW_GROUPS);
// SrcB rows the MOVD2B pairs and the copy-backs address, one face-aligned box per face.
constexpr std::uint32_t REDUCE_ROW_MAX_SRCB_ROWS = NUM_FACES * FACE_R_DIM;
// The 8-row FPU covers a face in two row groups.
constexpr bool REDUCE_ROW_MAX_EIGHT_ROW_FPU = FACE_R_DIM == 2 * ELTWISE_MATH_ROWS;

/**
 * @brief True if [srcb_row, srcb_row + FACE_R_DIM) is a face-aligned box inside the REDUCE_ROW_MAX_SRCB_ROWS SrcB rows.
 */
constexpr bool _reduce_row_max_srcb_box_(const std::uint32_t srcb_row)
{
    return srcb_row % FACE_R_DIM == 0 && srcb_row + FACE_R_DIM <= REDUCE_ROW_MAX_SRCB_ROWS;
}

/**
 * @brief Clears SrcA of the bank the pooling just read (ZEROSRC), part of the Row Max replay window.
 */
__attribute__((always_inline)) inline void _reduce_row_max_zero_srca_()
{
    TTI_ZEROSRC(0 /*packed_fmt*/, 0 /*int_fmt*/, 0 /*exp_bias*/, 0 /*zero_val*/, p_zerosrc::READ_BANK, p_zerosrc::CURR_BANK, p_zerosrc::CLR_A);
}

/**
 * @brief Issues the MOVD2B pair of Row Max, REDUCE_ROW_MAX_MOVE_PAIR_LEN instructions.
 *
 * @tparam SRCB_ROW: First SrcB row of the face-aligned box the pair writes.
 * @tparam DST: Dest row the pair reads, relative to the Dest counter.
 */
template <std::uint32_t SRCB_ROW = p_movd2b::SRC_ROW32_OFFSET, std::uint32_t DST = 0>
__attribute__((always_inline)) inline void _reduce_row_max_move_pair_()
{
    static_assert(_reduce_row_max_srcb_box_(SRCB_ROW), "MOVD2B needs a face-aligned SrcB box");
    static_assert(REDUCE_ROW_MAX_MOVE_PAIR_LEN == 2, "REDUCE_ROW_MAX_MOVE_PAIR_LEN counts the two MOVD2Bs below");
    // The transpose writes the Dest row as a column of the face-aligned SrcB box [SRCB_ROW, SRCB_ROW + 16)
    TTI_MOVD2B(0 /*dest_32b_lo*/, SRCB_ROW, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, DST);

    // Required for accumulating on multiple tiles at a time, accumulation can only work
    // on row not column
    TTI_MOVD2B(0 /*dest_32b_lo*/, SRCB_ROW, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 0 /*transpose*/, DST);
}

/**
 * @brief Issues the ELWADDDI copy-back of Row Max, REDUCE_ROW_GROUPS instructions.
 *
 * @tparam SRCB_ROW: First SrcB row of the box written by the matching @ref _reduce_row_max_move_pair_.
 */
template <std::uint32_t SRCB_ROW = p_movd2b::SRC_ROW32_OFFSET>
__attribute__((always_inline)) inline void _reduce_row_max_copy_back_()
{
    static_assert(_reduce_row_max_srcb_box_(SRCB_ROW), "ELWADDDI needs a face-aligned SrcB box");
    // Copy the transposed rows in SrcB [SRCB_ROW, SRCB_ROW + 16) to the 16 Dest rows from the Dest counter.
#pragma GCC unroll 4
    for (std::uint32_t row_group = 1; row_group < REDUCE_ROW_GROUPS; row_group++)
    {
        TTI_ELWADDDI(p_elwise::CLR_NONE, 0x0 /*ins_mod*/, SRCB_ROW >> 2 /*srcb_addr*/, 0x0 /*srca_addr*/, ADDR_MOD_4, 0 /*dst*/);
    }
    TTI_ELWADDDI(p_elwise::CLR_NONE, 0x0 /*ins_mod*/, SRCB_ROW >> 2 /*srcb_addr*/, 0x0 /*srca_addr*/, ADDR_MOD_5, 0 /*dst*/);
}

/**
 * @brief Issues the ZEROSRC, transpose and copy-back of both face-rows of a two-face-row tile, after its pools, REDUCE_ROW_MAX_TWO_FACE_ROWS_LEN
 * instructions.
 *
 * The four MOVD2Bs follow the last pool together and the copy-back follows them, so each waits once per tile, not once per face-row.
 * Face-row 1 is staged at SrcB rows 48-63, beside face-row 0 at rows 32-47.
 *
 * @tparam FACE_ROW1_DST: Dest row that holds face-row 1's pooled row.
 */
template <std::uint32_t FACE_ROW1_DST>
__attribute__((always_inline)) inline void _reduce_row_max_transpose_face_rows_()
{
    static_assert(MAX_NUM_FACES_R_DIM == 2, "REDUCE_ROW_MAX_TWO_FACE_ROWS_LEN counts the pair and copy-back of the two face-rows written out below");
    constexpr std::uint32_t srcb_face_row1 = p_movd2b::SRC_ROW32_OFFSET + FACE_R_DIM;
    _reduce_row_max_zero_srca_();
    _reduce_row_max_move_pair_();
    _reduce_row_max_move_pair_<srcb_face_row1, FACE_ROW1_DST>();
    _reduce_row_max_copy_back_();
    _reduce_row_max_copy_back_<srcb_face_row1>();
}

/**
 * @brief Programs the MOP that replays the first WINDOW_LEN slots of the replay buffer once per tile and releases SrcA at the tile end.
 *
 * @tparam WINDOW_LEN: Number of replay slots of the window
 */
template <std::uint32_t WINDOW_LEN>
__attribute__((always_inline)) inline void _reduce_row_max_program_window_once_()
{
    ckernel_template temp(
        1 /*outer loop*/,
        1 /*inner loop*/,
        TT_OP_REPLAY(0 /*start_idx*/, WINDOW_LEN /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
    temp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up mop config for reduce row MAX operations.
 *
 * For reduce row, in a 32 x 32 tile, faces layout would be the following:
 * --------------------
 * Face 0    | Face 1
 * --------------------
 * Face 2    | Face 3
 * --------------------
 * In order to get 32x1 column output (which means 2 output faces, 16x1 col each), then all faces are transposed, Face 0 + Face 1 are pooled together, and
 * Face 2 & 3 are pooled together.
 *
 * When the four faces sit in one SrcA bank (ROW_MAX_TILE_BANK and @ref reduce_row_max_tile_bank) the bank is released once per tile; a full
 * tile with one bank per face, and any other shape, release a bank per face.
 *
 * @tparam DENSE_TILES: Dest row pitch of the face rows, as in @ref _llk_math_reduce_row_max_addrmod_.
 * @tparam ROW_MAX_TILE_BANK: see @ref _llk_math_reduce_init_
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <bool DENSE_TILES, bool ROW_MAX_TILE_BANK>
inline void _llk_math_reduce_row_max_mop_config_(const TensorShape& tensor_shape)
{
    if (ROW_MAX_TILE_BANK && reduce_row_max_tile_bank(tensor_shape))
    {
        // One SrcA bank holds the whole tile: the pools run f0, f2, f1, f3 so no pool follows one into the same Dest row, and the
        // bank is released once, at the tile end, while the other bank takes the next tile.
        constexpr std::uint32_t face_row1_dst = DENSE_TILES ? FACE_R_DIM : 2 * FACE_R_DIM;
        constexpr std::uint32_t window_len    = NUM_FACES /*GMPOOLs*/ + REDUCE_ROW_MAX_TWO_FACE_ROWS_LEN;
        static_assert(NUM_FACES == 4, "window_len counts the four GMPOOLs written out below");
        load_replay_buf<0, window_len>(
            []
            {
                TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0 /*dst*/);
                TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, face_row1_dst);
                TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0 /*dst*/);
                TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, face_row1_dst);
                _reduce_row_max_transpose_face_rows_<face_row1_dst>();
            });

        _reduce_row_max_program_window_once_<window_len>();
        return;
    }
    if (REDUCE_ROW_MAX_EIGHT_ROW_FPU && tensor_shape.num_faces_r_dim == MAX_NUM_FACES_R_DIM && tensor_shape.num_faces_c_dim == 1 &&
        tensor_shape.face_r_dim == FACE_R_DIM)
    {
        // (32, 16) tile on the 8-row FPU, one SrcA bank per face: f0 pools into Dest row 0 and releases its bank, f1 into row 16 and
        // keeps its bank (zeroed) for the copy-back; both face-rows then move and copy back as on the full tile.
        constexpr std::uint32_t window_len = MAX_NUM_FACES_R_DIM /*GMPOOLs*/ + REDUCE_ROW_MAX_TWO_FACE_ROWS_LEN;
        static_assert(MAX_NUM_FACES_R_DIM == 2, "window_len counts the two GMPOOLs written out below");
        load_replay_buf<0, window_len>(
            []
            {
                TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0 /*dst*/);
                TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0 /*dst*/);
                _reduce_row_max_transpose_face_rows_<FACE_R_DIM>();
            });

        _reduce_row_max_program_window_once_<window_len>();
        return;
    }
    if (tensor_shape.total_num_faces() == NUM_FACES && tensor_shape.face_r_dim == FACE_R_DIM)
    {
        // Full tile with one bank per face (the 4-row FPU, or ROW_MAX_TILE_BANK false): the first face-row's moves run while face 3 waits
        // for SrcA; Dest offsets keep the counter at face-row 0.
        constexpr std::uint32_t face_row1_dst = DENSE_TILES ? FACE_R_DIM : 2 * FACE_R_DIM;
        // Slots of the window recorded below: the GMPOOLs of faces 0-2, the move pair, the GMPOOL of face 3, ZEROSRC, the copy-back.
        constexpr std::uint32_t move_pair_slot = NUM_FACES - 1;
        constexpr std::uint32_t copy_back_slot = REDUCE_ROW_MAX_COPY_BACK_SLOT;
        static_assert(NUM_FACES == 4, "move_pair_slot and REDUCE_ROW_MAX_WINDOW_LEN count the four GMPOOLs written out below");
        load_replay_buf<0, REDUCE_ROW_MAX_WINDOW_LEN>(
            []
            {
                TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0 /*dst*/);
                TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0 /*dst*/);
                TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, face_row1_dst);
                _reduce_row_max_move_pair_();
                TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, face_row1_dst);
                _reduce_row_max_zero_srca_();
                _reduce_row_max_copy_back_();
            });

        // The second face-row replays the move pair and the copy-back of the first.
        const std::uint32_t move_pair = TT_OP_REPLAY(
            move_pair_slot /*start_idx*/, REDUCE_ROW_MAX_MOVE_PAIR_LEN /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        const std::uint32_t copy_back =
            TT_OP_REPLAY(copy_back_slot /*start_idx*/, REDUCE_ROW_GROUPS /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        ckernel_template temp(1 /*outer loop*/, 1 /*inner loop*/, move_pair, copy_back);
        temp.set_start_op(
            TT_OP_REPLAY(0 /*start_idx*/, REDUCE_ROW_MAX_WINDOW_LEN /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
        temp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // Slots of the window recorded below: the NUM_FACES GMPOOLs, ZEROSRC, the move pair, the copy-back.
    constexpr std::uint32_t generic_move_pair_slot = NUM_FACES + 1;
    static_assert(NUM_FACES == 4, "generic_move_pair_slot and REDUCE_ROW_MAX_WINDOW_LEN count the four GMPOOLs written out below");
    load_replay_buf<0, REDUCE_ROW_MAX_WINDOW_LEN>(
        []
        {
            TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0 /*dst*/);
            TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0 /*dst*/);
            TTI_GMPOOL(p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0 /*dst*/);
            TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0 /*dst*/);
            _reduce_row_max_zero_srca_();
            _reduce_row_max_move_pair_();
            _reduce_row_max_copy_back_();
        });

    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    const std::uint32_t row_groups = std::max<std::uint32_t>(tensor_shape.face_r_dim / ELTWISE_MATH_ROWS, 1);

    ckernel_template temp(
        1 /*outer loop*/,
        tensor_shape.num_faces_r_dim,
        TT_OP_REPLAY(
            generic_move_pair_slot /*start_idx*/,
            REDUCE_ROW_MAX_MOVE_PAIR_LEN /*len*/,
            0 /*last*/,
            0 /*set_mutex*/,
            0 /*execute_while_loading*/,
            0 /*load_mode*/),
        TT_OP_REPLAY(
            REDUCE_ROW_MAX_WINDOW_LEN - row_groups /*start_idx*/,
            row_groups /*len*/,
            0 /*last*/,
            0 /*set_mutex*/,
            0 /*execute_while_loading*/,
            0 /*load_mode*/));
    temp.set_start_op(TT_OP_REPLAY(NUM_FACES - num_faces, num_faces + 1, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
    temp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up addrmods for REDUCE_COL.
 *
 * @tparam DENSE_TILES: Place the result faces as the faces of the output tile.
 * @tparam TILE_BANK: The data tile is in one SrcA bank (see @ref _llk_math_reduce_init_); false is the one-bank-per-face walk.
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <bool DENSE_TILES, bool TILE_BANK = false>
inline void _llk_math_reduce_col_addrmod_(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    static_assert(!TILE_BANK || FACE_R_DIM == 2 * ELTWISE_MATH_ROWS, "The Column tile-bank walk steps SrcA over two row groups per face, see reduce_col_tile_bank");
    if constexpr (TILE_BANK)
    {
        // Face k sits at SrcA row 16k of one bank; the SrcA carriage return holds the face pair's first face (0, then 32)
        // DENSE_TILES places the second result face 8 Dest rows on, as the one-bank-per-face walk does
        constexpr std::uint16_t dest_face_incr = DENSE_TILES ? MAX_FPU_ROWS : FACE_R_DIM;
        addr_mod_t {.srca = {.incr = FACE_R_DIM}, .srcb = {.incr = 0}, .dest = {.incr = dest_face_incr}, .fidelity = {.incr = 0}}.set(ADDR_MOD_0);
        addr_mod_t {.srca = {.incr = 0, .cr = 1}, .srcb = {.incr = 0}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(
            ADDR_MOD_1);
        addr_mod_t {.srca = {.incr = 2 * FACE_R_DIM, .cr = 1}, .srcb = {.incr = 0}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(
            ADDR_MOD_2);
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.incr = 0}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_3);
        return;
    }

    // For face_r_dim < 8, dest will be sparse with faces placed every 8 rows.
    // For face_r_dim >= 8, dest in a dense manner faces placed every tensor_shape.face_r_dim rows
    // DENSE_TILES always places the result faces every 8 rows, as the 1-row output tile is packed.
    const std::uint16_t dest_face_incr =
        static_cast<std::uint16_t>((DENSE_TILES || tensor_shape.face_r_dim < (FACE_R_DIM >> 1)) ? MAX_FPU_ROWS : tensor_shape.face_r_dim);

    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = dest_face_incr}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_0);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0, .clr = 1}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_1);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
}

/**
 * @brief Sets up mop config for reduce column operations.
 *
 * For reduce Col, in a 32 x 32 tile, faces layout would be the following:
 * --------------------
 * Face 0    | Face 1
 * --------------------
 * Face 2    | Face 3
 * --------------------
 * In order to get 1x32 row output (which means 2 output faces, 1x16 row each), then Face 0 + Face 2 are pooled together, and Face 1 and Face 3 are pooled
 * together.
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam TILE_BANK: The data tile is in one SrcA bank (see @ref _llk_math_reduce_init_); false is the one-bank-per-face walk.
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <PoolType POOL_TYPE, bool TILE_BANK = false>
inline void _llk_math_reduce_col_mop_config_(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    static_assert(!TILE_BANK || FACE_R_DIM == 2 * ELTWISE_MATH_ROWS, "The Column tile-bank MOP issues 16-row face pools on the 8-row FPU, see reduce_col_tile_bank");
    if constexpr (TILE_BANK)
    {
        // Each phase pools both faces of a face pair (f0 then f1, later f2 then f3), so two pools into the same Dest rows are two
        // GAPOOLs apart (face-major had one); only the tile's last pool releases SrcA.
        const std::uint32_t phase_count = fidelity.phase_count;
        // 2 face pairs x 2 GAPOOLs per phase
        const std::uint32_t replay_len  = 4 * phase_count;
        load_replay_buf(
            0,
            replay_len,
            false,
            0,
            0,
            [phase_count]
            {
                for (std::uint32_t pair = 0; pair < 2; pair++)
                {
                    for (std::uint32_t phase = 1; phase <= phase_count; phase++)
                    {
                        tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0x0>();
                        if (phase < phase_count)
                        {
                            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0x0>();
                        }
                        else if (pair == 0)
                        {
                            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0x0>();
                        }
                        else
                        {
                            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0x0>();
                        }
                    }
                }
            });
        const std::uint32_t pool_tile = TT_OP_REPLAY(0 /*start_idx*/, replay_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
        // The 3-argument constructor also sets both last-loop instructions to pool_tile
        ckernel_template temp(1 /*outer loop*/, 1 /*inner loop*/, pool_tile);
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // So Face 0 reduce, dest counter += 16, Face 1 reduce, dest counter reset to 0
    // then Face 2 reduce (which includes Face 0 reduce result in dest), dest counter += 16, Face 3 reduce(which includes Face 1 reduce result in dest at index
    // 16)
    const std::uint32_t MOP_OUTER_LOOP      = 1;
    const std::uint32_t MOP_INNER_LOOP      = (tensor_shape.total_num_faces() >= 2) ? (tensor_shape.total_num_faces() >> 1) : tensor_shape.total_num_faces();
    const std::uint32_t NUM_FIDELITY_PHASES = fidelity.phase_count - 1;
    const std::uint32_t replay_buf_len      = 2 + 2 * NUM_FIDELITY_PHASES;

    load_replay_buf(
        0,
        replay_buf_len,
        false,
        0,
        0,
        [NUM_FIDELITY_PHASES]
        {
            // <<< Starting Point = 0: For num_faces > 1 && num_faces_r_dim <= num_faces_c_dim >>> //
            for (std::uint32_t fid_phase_idx = 0; fid_phase_idx < NUM_FIDELITY_PHASES; fid_phase_idx++)
            {
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0x0>();
            }
            // This increments dest by 8 rows for face_r_dim <= 8, and 16 otherwise
            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0x0>();

            // <<< Starting Point = NUM_FIDELITY_PHASES + 1: For total_num_faces() == 1 || num_faces_c_dim < num_faces_r_dim >>> //
            for (std::uint32_t fid_phase_idx = 0; fid_phase_idx < NUM_FIDELITY_PHASES; fid_phase_idx++)
            {
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0x0>();
            }
            // This resets dest for accumulation
            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0x0>();
        });

    const std::uint32_t pool_one_face_and_reset_dest_adc =
        TT_OP_REPLAY(replay_buf_len >> 1, replay_buf_len >> 1, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    const std::uint32_t pool_two_faces_and_ping_pong_dest_adc =
        TT_OP_REPLAY(0 /*start_idx*/, replay_buf_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);

    if (tensor_shape.total_num_faces() == 1)
    {
        // Ensures only 1 pool instruction is issued for num_faces = 1 case.
        // Calls pool instruction with addr_mod_1 to ensure dest counters are reset at the end of instruction.
        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, pool_one_face_and_reset_dest_adc);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else if (tensor_shape.num_faces_c_dim < tensor_shape.num_faces_r_dim)
    {
        // If the tensor_shape is narrow, then there is only one column of faces. Both faces should be pooled to the same address.
        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, pool_one_face_and_reset_dest_adc, pool_one_face_and_reset_dest_adc);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        // In every other case, we should be incrementing dest_addr for every second face and resetting it for every first.
        // Run the entire MOP to get this functionality.
        ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, pool_two_faces_and_ping_pong_dest_adc);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

/**
 * @brief Sets up addrmods for REDUCE_SCALAR.
 *
 * @param fidelity: Phase schedule for the original source operands.
 * @param final_fidelity: Phase schedule for the final pool, whose SrcA is copied back from dest.
 */
inline void _llk_math_reduce_scalar_addrmod_(const MathFidelitySchedule fidelity, const MathFidelitySchedule final_fidelity)
{
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = 0, .clr = 1}}.set(ADDR_MOD_0);
    addr_mod_t {.fidelity = {.incr = final_fidelity.phase_increment}}.set(ADDR_MOD_1);
    addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
}

/**
 * @brief Sets up mop config for reduce scalar operations.
 *
 * For reduce scalar, in a 32 x 32 tile, faces layout would be the following:
 * --------------------
 * Face 0    | Face 1
 * --------------------
 * Face 2    | Face 3
 * --------------------
 * All 4 faces will be pooled together; result will be a single reduce datum placed in datum 0 of the tile idx.
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam EN_32BIT_DEST: Use the active destination addressing mode when clearing the scratch row.
 * @param fidelity: Phase schedule for the original source operands.
 * @param final_fidelity: Phase schedule for the final pool, whose SrcA is copied back from dest.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <PoolType POOL_TYPE, bool EN_32BIT_DEST>
inline void _llk_math_reduce_scalar_mop_config_(const MathFidelitySchedule fidelity, const MathFidelitySchedule final_fidelity, const TensorShape& tensor_shape)
{
    constexpr std::uint32_t MOP_OUTER_LOOP    = 1;
    constexpr std::uint32_t MOP_INNER_LOOP    = 1;
    const std::uint32_t NUM_FIDELITY_PHASES   = fidelity.phase_count - 1;
    const std::uint32_t FINAL_FIDELITY_PHASES = final_fidelity.phase_count - 1;
    constexpr std::uint32_t b2a_moves         = FACE_R_DIM / ELTWISE_MATH_ROWS;
    const std::uint32_t replay_buf_len =
        4 + b2a_moves + tensor_shape.total_num_faces() - 1 + tensor_shape.total_num_faces() * NUM_FIDELITY_PHASES + FINAL_FIDELITY_PHASES;

    load_replay_buf(
        0,
        replay_buf_len,
        false,
        0,
        0,
        [tensor_shape, NUM_FIDELITY_PHASES, FINAL_FIDELITY_PHASES]
        {
            // Set up a dest addr to output temp results into, has to be less than 16 (to not write into next tile)
            // but also has to be greater than 0 (where results are expected)
            constexpr std::uint32_t scratch_dst_addr = 8;

            // Pool all faces together (default 4 faces), this will generate 1x16 row of result at dst index scratch_dst_addr
            // No src/dest counters are incremented
            for (std::uint32_t face = 0; face < static_cast<std::uint32_t>(tensor_shape.total_num_faces() - 1); face++)
            {
                for (std::uint32_t fid_phase_idx = 0; fid_phase_idx < NUM_FIDELITY_PHASES; fid_phase_idx++)
                {
                    tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, scratch_dst_addr>();
                }
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, scratch_dst_addr>();
            }

            for (std::uint32_t fid_phase_idx = 0; fid_phase_idx < NUM_FIDELITY_PHASES; fid_phase_idx++)
            {
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, scratch_dst_addr>();
            }
            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, scratch_dst_addr>();

            // Only SrcB transpose can be done from Math
            // Rows [16:31] of SrcB are transposed, then written back into rows [32:47] of SrcB
            // Following will move 1x16 pool result to SrcB to be transposed into 16 rows
            TTI_MOVD2B(0 /*dest_32b_lo*/, p_movd2b::SRC_ROW32_OFFSET, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, scratch_dst_addr);

#pragma GCC unroll 4
            for (const auto row : fpu_row_offsets<FACE_R_DIM>())
            {
                TTI_MOVB2A(p_movb2a::SRCA_ZERO_OFFSET + row, ADDR_MOD_0, FPU_MOV_ROWS, p_movb2a::SRCB_ROW32_OFFSET + row);
            }

            // zero out scratch in dest
            TTI_ZEROACC(p_zeroacc::CLR_SPECIFIC, EN_32BIT_DEST, 0 /*clear_zero_flags*/, ADDR_MOD_0, scratch_dst_addr);

            for (std::uint32_t fid_phase_idx = 0; fid_phase_idx < FINAL_FIDELITY_PHASES; fid_phase_idx++)
            {
                // Do final pool of the transposed rows to generate a single pool datum
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0>();
            }
            // Do final pool of the transposed rows to generate a single pool datum
            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
        });

    ckernel_template temp(
        MOP_OUTER_LOOP,
        MOP_INNER_LOOP,
        TT_OP_REPLAY(0 /*start_idx*/, replay_buf_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up addrmods and mop config (initialization) for reduce operations.
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam REDUCE_DIMENSION: Sets the reduce dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam EN_32BIT_DEST: Set to true when destination registers use 32-bit addressing.
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity for SUM/AVG; MAX always runs LoFi, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam DENSE_TILES: Write the result in the compact Dest layout of the tiny output tile,
 *         whatever the shape of the reduced tile. Pack with that output shape.
 * @tparam TILE_BANK: REDUCE_ROW or REDUCE_COL SUM/AVG takes a full 4-face data tile in one source bank (SrcB for Row, SrcA for Column) with one data
 *         valid; take it from @ref reduce_row_tile_bank or @ref reduce_col_tile_bank and pass the same value to @ref _llk_unpack_reduce_init_. A tile that
 *         is not a full 4-face tile of 16-row faces, or MxFp4_2x data, keeps one bank per face (@ref reduce_row_tile_bank_tile). Column follows TILE_BANK
 *         for every format, as the unpack side does (the walk is also correct with one fidelity phase).
 * @tparam ROW_MAX_TILE_BANK: REDUCE_ROW MAX takes one SrcA bank per tile whenever @ref reduce_row_max_tile_bank holds, as
 *         @ref _llk_unpack_reduce_init_ delivers it. Pass false when another unpack init feeds the tile one face per data valid.
 * @param src_a_format: Effective SrcA register format for the data operand (scaler for REDUCE_ROW SUM/AVG).
 * @param src_b_format: Effective SrcB register format for the scaler operand (data for REDUCE_ROW SUM/AVG).
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @note On the unpack thread, pair with @ref _llk_unpack_reduce_init_ (T0); on the pack thread, pair with @ref _llk_pack_reduce_mask_config_ (T2).
 * @note @ref _llk_math_reduce_ runs the configured reduction with matching template args.
 * @note Pass the source register formats: for SUM/AVG, init lowers the fidelity to the highest one they can use and skips phases they
 *       cannot use. Run init again whenever either format changes.
 * @note PoolType::MIN and PoolType::PROD are rejected here. Nothing reduces without this init, so
 *       that closes the whole FPU path to them.
 * @note Int8 scalar SUM/AVG is not supported because the partials saturate in SrcB. Use the SFPU reduce instead.
 * @note With DENSE_TILES, a REDUCE_ROW max on tiles shorter than 8 rows leaves -inf instead of zero in the unused rows.
 */
template <
    PoolType POOL_TYPE,
    ReduceDim REDUCE_DIMENSION,
    bool EN_32BIT_DEST,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    bool DENSE_TILES       = false,
    bool TILE_BANK         = false,
    bool ROW_MAX_TILE_BANK = true>
inline void _llk_math_reduce_init_(const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape tensor_shape)
{
    constexpr MathFidelity FIDELITY = POOL_TYPE == PoolType::MAX ? MathFidelity::LoFi : MATH_FIDELITY_TYPE;
    // There is no min-pool instruction - the FPU has GMPOOL (max) and GAPOOL (average/sum) - so MIN
    // would not fail here, it would quietly average, and the unpacker would pad with zero where a
    // min reduce needs +inf. PoolType::MIN exists for the SFPU reduce, which implements it.
    static_assert(
        POOL_TYPE != PoolType::MIN,
        "The FPU reduce has no MIN: the hardware provides GMPOOL (max) and GAPOOL (average) only. "
        "Use the SFPU reduce instead (ckernel_sfpu_reduce.h::calculate_reduce).");
    static_assert(
        POOL_TYPE != PoolType::PROD,
        "The FPU reduce has no PROD: GAPOOL/GMPOOL have no product variant. "
        "Use the SFPU reduce instead (ckernel_sfpu_reduce.h::calculate_reduce with REDUCE_SCALAR).");

    LLK_ASSERT(validate_tensor_shape_tile_dependent_ops_(tensor_shape), "Invalid tensor shape for tile-dependent op");
    LLK_ASSERT(
        src_a_format != DataFormat::Int8 || REDUCE_DIMENSION != ReduceDim::REDUCE_SCALAR || POOL_TYPE == PoolType::MAX,
        "Int8 scalar SUM is not supported, partials do not fit back into source registers");
    [[maybe_unused]] const auto fidelity = math_fidelity_schedule<FIDELITY>(src_a_format, src_b_format);

    if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW && POOL_TYPE == PoolType::MAX)
    {
        _llk_math_reduce_row_max_addrmod_<DENSE_TILES, ROW_MAX_TILE_BANK>(tensor_shape);
        _llk_math_reduce_row_max_mop_config_<DENSE_TILES, ROW_MAX_TILE_BANK>(tensor_shape);
    }
    else if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW)
    {
        if constexpr (TILE_BANK)
        {
            // MxFp4_2x data keeps one SrcB bank per face; the unpack thread reads the same fact as clear_data_src
            const bool data_is_2x = src_b_format == DataFormat::MxFp4_2x_A || src_b_format == DataFormat::MxFp4_2x_B;
            if (reduce_row_tile_bank_tile(tensor_shape, data_is_2x))
            {
                _llk_math_reduce_row_sum_addrmod_<DENSE_TILES, true>(fidelity, tensor_shape);
                _llk_math_reduce_row_sum_mop_config_<true, DENSE_TILES>(fidelity, tensor_shape);
            }
            else
            {
                _llk_math_reduce_row_sum_addrmod_<DENSE_TILES>(fidelity, tensor_shape);
                _llk_math_reduce_row_sum_mop_config_(fidelity, tensor_shape);
            }
        }
        else
        {
            _llk_math_reduce_row_sum_addrmod_<DENSE_TILES>(fidelity, tensor_shape);
            _llk_math_reduce_row_sum_mop_config_(fidelity, tensor_shape);
        }
    }
    else if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_COL)
    {
        if constexpr (TILE_BANK && POOL_TYPE != PoolType::MAX)
        {
            // MxFp4_2x data keeps one SrcA bank per face; the unpack thread reads the same fact as clear_data_src
            const bool data_is_2x = src_a_format == DataFormat::MxFp4_2x_A || src_a_format == DataFormat::MxFp4_2x_B;
            if (reduce_row_tile_bank_tile(tensor_shape, data_is_2x))
            {
                _llk_math_reduce_col_addrmod_<DENSE_TILES, true>(fidelity, tensor_shape);
                _llk_math_reduce_col_mop_config_<POOL_TYPE, true>(fidelity, tensor_shape);
            }
            else
            {
                _llk_math_reduce_col_addrmod_<DENSE_TILES>(fidelity, tensor_shape);
                _llk_math_reduce_col_mop_config_<POOL_TYPE>(fidelity, tensor_shape);
            }
        }
        else
        {
            _llk_math_reduce_col_addrmod_<DENSE_TILES>(fidelity, tensor_shape);
            _llk_math_reduce_col_mop_config_<POOL_TYPE>(fidelity, tensor_shape);
        }
    }
    else if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_SCALAR)
    {
        const auto final_fidelity = math_fidelity_schedule<FIDELITY>(dest_src_format<EN_32BIT_DEST>(src_a_format), src_b_format);
        _llk_math_reduce_scalar_addrmod_(fidelity, final_fidelity);
        _llk_math_reduce_scalar_mop_config_<POOL_TYPE, EN_32BIT_DEST>(fidelity, final_fidelity, tensor_shape);
    }

    // For face_r_dim >= 8, dest is dense with tiles. For face_r_dim < 8, dest is sparse with tiles and tiles are placed every 8 rows.
    // If num_rows_per_tile is less than that of face_r_dim = 8, replace it to ensure face_r_dim = 8 sparse layout.
    // DENSE_TILES: tiles are the output tiles, 16 rows per face row for REDUCE_ROW and 16 rows otherwise.
    _set_tile_shape_idx_gpr_(
        DENSE_TILES ? FACE_R_DIM * (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW ? tensor_shape.num_faces_r_dim : 1)
                    : find_max(FACE_R_DIM, tensor_shape.face_r_dim * tensor_shape.total_num_faces()));

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform a reduce operation.
 *
 * @tparam POOL_TYPE: Type of reduce pool op, values = <MAX/SUM/AVG>
 * @tparam REDUCE_DIMENSION: Sets the reduce dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @param tile_idx: Tile index into the destination register. If dest reg in 16-bit mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in
 * full mode. If dest reg in 32-bit mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @param tensor_shape: Tile shape.
 * @note Call @ref _llk_math_reduce_init_ with matching template args before this function.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_math_reduce_(const std::uint32_t tile_idx, [[maybe_unused]] const TensorShape& tensor_shape)
{
    _set_dst_write_addr_by_rows_(tile_idx);

    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    constexpr std::uint32_t clear_scaler = reduce_swaps_operands<POOL_TYPE, REDUCE_DIMENSION>() ? p_setrwc::CLR_A : p_setrwc::CLR_B;
    TTI_SETRWC(clear_scaler, 0 /*rwc_cr*/, 0 /*rwc_val*/, p_setrwc::SET_ABD_F);
}

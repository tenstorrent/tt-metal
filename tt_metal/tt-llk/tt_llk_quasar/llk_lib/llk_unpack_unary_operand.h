// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

using namespace ckernel;

/**
 * @brief MOP configuration for unpack of unary operations
 * @details Sets up MOP for unpacking a single operand by tiles
 * Specialized for tiny-tile unpack where each face is a separate tile in HW.
 * @tparam UNP_SEL: Selects which unpacker resource to use,
 * values = p_unpacr::UNP_A/p_unpacr::UNP_B
 * @tparam EN_32BIT_DEST: Set to True to enable using Math destination Register in 32-bit mode
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 * stored in the buffer descriptor table; the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param num_tiles: number of tiles to unpack at a time for a single operand
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
namespace llk_unpack_unary_detail
{
inline std::uint32_t direct_bfd       = 0u;
inline std::uint32_t direct_num_tiles = 1u;
inline bool direct_en_32b_dest        = false;
} // namespace llk_unpack_unary_detail

template <std::uint32_t MOP_BANK>
inline void _llk_unpack_unary_program_mop_(ckernel_template& temp)
{
    static_assert(MOP_BANK == 0u, "Direct mode handles MOP_BANK == 1 without writing MOP bank 1");
    temp.program_bank0_sw_cntl(instrn_buffer);
}

template <std::uint32_t UNP_SEL, bool EN_32BIT_DEST, std::uint32_t MOP_BANK = 0u>
inline void _llk_unpack_unary_operand_variable_tile_size_mop_config_(
    const std::uint32_t buf_desc_id, const std::uint32_t num_tiles, const TensorShape& tensor_shape)
{
    static_assert((UNP_SEL == p_unpacr::UNP_A) || (UNP_SEL == p_unpacr::UNP_B), "UNP_SEL can only be set to p_unpacr::UNP_A/UNP_B");

    const std::uint32_t MOP_OUTER_LOOP = num_tiles;
    const std::uint32_t MOP_INNER_LOOP = tensor_shape.total_num_faces();

    // Dst Tile Idx Inc = 0 so each face overwrites the same SrcA/B tile slot.
    // Dvalid is set per face so math can consume each face before the next one arrives.
    std::uint32_t unpack_tile_instrn;
    std::uint32_t unpack_tile_w_dvalid_instrn;
    std::uint32_t reset_dest_tile_cnt_instrn = TT_OP_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, 0 /*Value*/);

    const std::uint32_t dest_tile_idx_inc = tiny_face_stride(tensor_shape);

    if constexpr (UNP_SEL == p_unpacr::UNP_A)
    {
        unpack_tile_instrn          = TT_OP_UNPACR0_TILE_INC(dest_tile_idx_inc, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
        unpack_tile_w_dvalid_instrn = TT_OP_UNPACR0_TILE_INC(dest_tile_idx_inc, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
    }
    else if constexpr (UNP_SEL == p_unpacr::UNP_B)
    {
        unpack_tile_instrn          = TT_OP_UNPACR1_TILE_INC(dest_tile_idx_inc, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
        unpack_tile_w_dvalid_instrn = TT_OP_UNPACR1_TILE_INC(dest_tile_idx_inc, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
    }

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_tile_instrn);

    // TODO: Figure out why setting unpack_tile_w_dvalid_instrn using set_last_outer_loop_instr did not work
    temp.set_inner_loop_len(MOP_INNER_LOOP - 1); // Inner loop iterates over num_faces-1 where the dvalid unpacking is done as the END_OP
    temp.set_end_ops(unpack_tile_w_dvalid_instrn, reset_dest_tile_cnt_instrn);

    // If EN_32BIT_DEST and UNP_SEL = UNP_A, zero out the SRCB reg
    // The only test in which there is a unary upk to SRCA with 32b DF is the datacopy kernel, which uses ELWADD
    if constexpr (EN_32BIT_DEST)
    {
        const std::uint32_t clr_unused_unpacr_engine = nop_insn_for_unused_unpacker_engine<UNP_SEL>();
        if constexpr (UNP_SEL == p_unpacr::UNP_A)
        {
            const std::uint32_t retag_srcb = retag_insn_for_cleared_srcb(buf_desc_id);
            // The end ops are taken, so the retag and the clear go in through the replay buffer as the start op.
            load_replay_buf<0, 2>(
                [retag_srcb, clr_unused_unpacr_engine]
                {
                    TT_INSN(retag_srcb);
                    TT_INSN(clr_unused_unpacr_engine);
                });
            temp.set_start_op(TT_OP_REPLAY(0 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
        }
        else
        {
            temp.set_start_op(clr_unused_unpacr_engine);
        }
    }

    _llk_unpack_unary_program_mop_<MOP_BANK>(temp);
}

/**
 * @brief MOP configuration for unpack of unary operations
 * @details Sets up MOP for unpacking a single operand by tiles
 * @tparam UNP_SEL: Selects which unpacker resource to use,
 * values = p_unpacr::UNP_A/p_unpacr::UNP_B
 * @tparam EN_32BIT_DEST: Set to True to enable using Math destination Register in 32-bit mode
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 * stored in the buffer descriptor table; the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param num_tiles: number of tiles to unpack at a time for a single operand
 */
template <std::uint32_t UNP_SEL, bool EN_32BIT_DEST, std::uint32_t MOP_BANK = 0u>
inline void _llk_unpack_unary_operand_mop_config_(const std::uint32_t buf_desc_id, const std::uint32_t num_tiles)
{
    static_assert((UNP_SEL == p_unpacr::UNP_A) || (UNP_SEL == p_unpacr::UNP_B), "UNP_SEL can only be set to p_unpacr::UNP_A/UNP_B");

    const std::uint32_t MOP_OUTER_LOOP     = num_tiles;
    constexpr std::uint32_t MOP_INNER_LOOP = 1;

    // RT: Use defines to remove these constexpr, and replace with a single TT_OP_UNPACR_FACE_INC
    std::uint32_t unpack_tile_instrn;
    if constexpr (UNP_SEL == p_unpacr::UNP_A)
    {
        unpack_tile_instrn = TT_OP_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
    }
    else if constexpr (UNP_SEL == p_unpacr::UNP_B)
    {
        unpack_tile_instrn = TT_OP_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
    }

    ckernel_template temp(MOP_OUTER_LOOP, MOP_INNER_LOOP, unpack_tile_instrn);

    // If EN_32BIT_DEST and UNP_SEL = UNP_A, zero out the SRCB reg
    // The only test in which there is a unary upk to SRCA with 32b DF is the datacopy kernel, which uses ELWADD
    if constexpr (EN_32BIT_DEST)
    {
        const std::uint32_t clr_unused_unpacr_engine = nop_insn_for_unused_unpacker_engine<UNP_SEL>();
        if constexpr (UNP_SEL == p_unpacr::UNP_A)
        {
            temp.set_end_ops(retag_insn_for_cleared_srcb(buf_desc_id), clr_unused_unpacr_engine);
        }
        else
        {
            temp.set_end_op(clr_unused_unpacr_engine);
        }
    }

    _llk_unpack_unary_program_mop_<MOP_BANK>(temp);
}

/**
 * @brief Builds the MOP for unpack to SrcA or SrcB with a tile transpose (A -> A^T or B -> B^T).
 *
 * @tparam UNP_SEL: Selects which unpacker resource to use, values = <p_unpacr::UNP_A/UNP_B>
 * @tparam EN_32BIT_DEST: Enables using the math destination register in 32-bit mode, values = <true/false>
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 * stored in the buffer descriptor table; the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param num_tiles: number of tiles to unpack at a time for a single operand
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @note Does NOT support tiny-tiles
 */
template <std::uint32_t UNP_SEL, bool EN_32BIT_DEST>
inline void _llk_unpack_unary_operand_transpose_mop_config_(const std::uint32_t buf_desc_id, const std::uint32_t num_tiles, const TensorShape tensor_shape)
{
    static_assert((UNP_SEL == p_unpacr::UNP_A) || (UNP_SEL == p_unpacr::UNP_B), "UNP_SEL can only be p_unpacr::UNP_A or p_unpacr::UNP_B for unpack transpose");

    LLK_ASSERT(tensor_shape.total_num_faces() == NUM_FACES, "Transpose is only supported for regular tile dimensions with 4 faces");

    const std::uint32_t MOP_OUTER_LOOP = num_tiles;
    const std::uint32_t MOP_INNER_LOOP = 1;

    constexpr std::uint32_t replay_buf_len = NUM_FACES;

    load_replay_buf<0, replay_buf_len>(
        [buf_desc_id]
        {
            if constexpr (UNP_SEL == p_unpacr::UNP_A)
            {
                TT_UNPACR0_FACE(
                    0 /*Dst_Face_Idx*/,
                    0 /*Src_Face_Idx*/,
                    0 /*Dst_Tile_Offset_Idx_Inc*/,
                    0 /*Src_Tile_Offset_Idx_Inc*/,
                    buf_desc_id,
                    0 /*SetDatValid*/); // Unpacks face 0 into dest offset 0
                TT_UNPACR0_FACE(
                    1 /*Dst_Face_Idx*/,
                    2 /*Src_Face_Idx*/,
                    0 /*Dst_Tile_Offset_Idx_Inc*/,
                    0 /*Src_Tile_Offset_Idx_Inc*/,
                    buf_desc_id,
                    0 /*SetDatValid*/); // Unpacks face 2 into dest offset 1
                TT_UNPACR0_FACE(
                    2 /*Dst_Face_Idx*/,
                    1 /*Src_Face_Idx*/,
                    0 /*Dst_Tile_Offset_Idx_Inc*/,
                    0 /*Src_Tile_Offset_Idx_Inc*/,
                    buf_desc_id,
                    0 /*SetDatValid*/); // Unpacks face 1 into dest offset 2
                TT_UNPACR0_FACE(
                    3 /*Dst_Face_Idx*/,
                    3 /*Src_Face_Idx*/,
                    0 /*Dst_Tile_Offset_Idx_Inc*/,
                    0 /*Src_Tile_Offset_Idx_Inc*/,
                    buf_desc_id,
                    1 /*SetDatValid*/); // Unpacks face 3 into dest offset 3
            }
            else if constexpr (UNP_SEL == p_unpacr::UNP_B)
            {
                TT_UNPACR1_FACE(
                    0 /*Dst_Face_Idx*/, 0 /*Src_Face_Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
                TT_UNPACR1_FACE(
                    1 /*Dst_Face_Idx*/, 2 /*Src_Face_Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
                TT_UNPACR1_FACE(
                    2 /*Dst_Face_Idx*/, 1 /*Src_Face_Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
                TT_UNPACR1_FACE(
                    3 /*Dst_Face_Idx*/, 3 /*Src_Face_Idx*/, 0 /*Dst_Tile_Offset_Idx_Inc*/, 0 /*Src_Tile_Offset_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
            }
        });
    ckernel_template temp(
        MOP_OUTER_LOOP,
        MOP_INNER_LOOP,
        TT_OP_REPLAY(0 /*start_idx*/, replay_buf_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/),
        TT_OP_INC_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, 1 /*Value*/)); // Inc Src by 1 tile, because above UNPACR0/1_FACE do not inc counters

    // 32-bit datacopy uses ELWADD, which requires datavalid from both SrcA and SrcB
    if constexpr (EN_32BIT_DEST)
    {
        const std::uint32_t clr_unused_unpacr_engine = nop_insn_for_unused_unpacker_engine<UNP_SEL>();
        if constexpr (UNP_SEL == p_unpacr::UNP_A)
        {
            temp.set_end_ops(retag_insn_for_cleared_srcb(buf_desc_id), clr_unused_unpacr_engine);
        }
        else
        {
            temp.set_end_op(clr_unused_unpacr_engine);
        }
    }

    temp.program_bank0_sw_cntl(instrn_buffer);
}

/// Faces after the last DEST_TO_SRCB reuse-Dest unpack init on this Neo that still run with the retag: 2 for ELWADD on a 16-bit Dest, enough to reach both SrcB
/// banks, and 0 for every other DEST_TO_SRCB init. Execute runs the MOP for a whole call and takes that call's faces off the count, so the first tile
/// after the init (4 faces of a 32x32 tile) is retagged, and the call that uses up the count reloads the replay buffer without the retag. DEST_TO_SRCA inits
/// neither write nor read it. Init writes it and execute counts it down, so it is per Neo like @ref eltwise_binary_reuse_move_free (thread_local in the metal
/// build, zero-initialised kernel thread bss).
#ifdef ENV_LLK_INFRA
static std::uint32_t reuse_srcb_retag_faces_left       = 0;
static std::uint32_t reuse_srcb_retag_dvalids_per_call = 1;
#else
inline thread_local std::uint32_t reuse_srcb_retag_faces_left       = 0;
inline thread_local std::uint32_t reuse_srcb_retag_dvalids_per_call = 1;
#endif

/// The OUT_DATA_FORMAT of Unpacker1 to put back once the retag is done, or REUSE_SRCB_NO_RESTORE. An init sets it when Unpacker1 holds a packed output format
/// (MxFp4_2x_A/B, left by a 2x matmul): the retag takes that format, so it would tag the bank packed again. The init then points Unpacker1 at the output format
/// of Unpacker0, which unpacks the operand, for the retag, and the call that uses up the retag count puts the saved format back. Declared like
/// @ref reuse_srcb_retag_faces_left.
constexpr std::uint32_t REUSE_SRCB_NO_RESTORE = 0xFFFFFFFFu;
#ifdef ENV_LLK_INFRA
static std::uint32_t reuse_srcb_unp1_restore_format = REUSE_SRCB_NO_RESTORE;
#else
inline thread_local std::uint32_t reuse_srcb_unp1_restore_format = REUSE_SRCB_NO_RESTORE;
#endif

/**
 * @brief MOP configuration for unpack when reuse_dest is active for eltwise binary operations.
 * @details Uses UNPACR_FACE_INC with per-face NOP dvalid for the MOVD-filled source register.
 * For DEST_TO_SRCA: SrcA is zeroed with its dvalid set (the zero-clear NOP of the unused unpacker engine) and SrcB is unpacked from CB, whatever the Dest
 * width. The math thread chooses what happens next from its own ALU config: a move-free ELWADD/ELWSUB (16-bit Dest, see
 * _llk_math_eltwise_binary_reuse_dest_move_free_selected_) accumulates SrcB into Dest on that zero SrcA with no move, and every other DEST_TO_SRCA op
 * (ELWMUL, a 32-bit Dest, acc_to_dest) overwrites the zeros with MOVD2A. The clear adds no ordering the move does not already have, so one unpack serves
 * both math paths and the unpack needs no Dest width.
 * For DEST_TO_SRCB with a 16-bit Dest and ELWADD: SrcB is zeroed with its dvalid set and SrcA is unpacked from CB, through Unpacker0 and the SrcA format as for
 * any DEST_TO_SRCB op. ELWADD accumulates SrcA into Dest on that zero SrcB with no move (addition commutes). ELWSUB and ELWMUL keep the dummy dvalid NOP and
 * their move.
 * A one row unpack on Unpacker1 (@ref retag_insn_for_cleared_srcb) comes before the clear of every face of the first tile after the init, which reaches both
 * SrcB banks, so a SrcB last written packed reads as zero once cleared. The per-face op of the MOP is a replay of two instructions, the retag and the clear
 * NOP. Execute reloads the replay buffer with a no-op and the clear NOP after the first call (a 1-face tile uses the first two calls), so every other tile runs
 * the clear alone. For DEST_TO_SRCB with a 32-bit Dest, or with ELWSUB/ELWMUL: SrcB is filled by MOVD2B (gets dummy dvalid NOP), SrcA is unpacked from CB.
 * MOP inner loop iterates over NUM_FACES, END_OP advances the tile counter.
 * @tparam UNP_SEL: The original unpack selector (not used directly for reuse_dest dispatch)
 * @tparam reuse_dest: Which source register is reused from dest (DEST_TO_SRCA or DEST_TO_SRCB)
 * @tparam EN_32BIT_DEST: Dest is in 32-bit mode. The reused source register then keeps the dummy dvalid NOP, because the math thread moves Dest into it with
 *         MOVD2A/B
 * @tparam REUSE_OP: The binary op that follows. Required (a static_assert fires without it) for DEST_TO_SRCB: with a 16-bit Dest only ELWADD zeroes SrcB (and
 *         retags it first), any other op keeps the dummy NOP and the move. Not read for DEST_TO_SRCA
 * @param buf_desc_id: The buffer descriptor ID for the CB source
 * @param num_tiles: number of tiles to unpack
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 */
template <std::uint32_t UNP_SEL, EltwiseBinaryReuseDestType reuse_dest, bool EN_32BIT_DEST, EltwiseBinaryType REUSE_OP = EltwiseBinaryType::UNSET, std::uint32_t MOP_BANK = 0u>
inline void _llk_unpack_unary_operand_reuse_dest_mop_config_(const std::uint32_t buf_desc_id, const std::uint32_t num_tiles, const TensorShape& tensor_shape)
{
    static_assert(reuse_dest != EltwiseBinaryReuseDestType::NONE, "reuse_dest must be DEST_TO_SRCA or DEST_TO_SRCB");
    static_assert(
        reuse_dest != EltwiseBinaryReuseDestType::DEST_TO_SRCB || REUSE_OP != EltwiseBinaryType::UNSET,
        "A DEST_TO_SRCB reuse-Dest unpack init needs the binary op (REUSE_OP): only ELWADD zeroes SrcB for the move-free add, and the math side takes its path "
        "from the op");

    // CB_UNP: the unpacker that reads real data from the Circular Buffer
    // DUMMY_UNP: the unpacker that gets a dummy dvalid (its source register is filled by MOVD2A/B on the math side)
    constexpr std::uint32_t CB_UNP    = (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA) ? p_unpacr::UNP_B : p_unpacr::UNP_A;
    constexpr std::uint32_t DUMMY_UNP = (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA) ? p_unpacr::UNP_A : p_unpacr::UNP_B;

    // DEST_TO_SRCB with a 16-bit Dest clears SrcB with CLRSRC_ZERO only for ELWADD, the one op that adds it as zero (the commuted move-free form). ELWSUB and
    // ELWMUL keep the dummy dvalid NOP and their MOVD2B, as without the clear. A clear only zeroes the data: a Src bank keeps the format of its last
    // write, so after a packed SrcB write (MxFp4_2x_B from a 2x matmul) the cleared bank would decode as packed and read non-zero (TEN-4935, see
    // retag_insn_for_cleared_srcb). The retag is a one row unpack on the idle Unpacker1 that resets the tag to the unpacker 1 output format. SrcB alternates
    // between its two banks face by face and the retag only fixes the bank it runs on, so every face of the first tile after the init, which reaches both
    // banks, runs with a retag in front of the clear (a 1-face tile uses the first two executes). A clear does not change a bank's tag and nothing else writes
    // SrcB between this init and the execute calls that follow it, so the other tiles run without it. That leans on the init-before-execute contract: an unpack
    // of another op, which could write SrcB packed, programs its own MOP, so this op needs its init again before its next execute. A retag on every face would
    // not lean on it and costs one row unpack per face. The retag takes the output format that unpacker 1 holds. After an MxFp4
    // matmul that format is packed unless the caller restored it (llk_unpack_AB_matmul_uninit in the metal API), and the retag would tag the bank packed again,
    // so below the init points unpacker 1 at the output format of unpacker 0 for the retag and execute puts it back. SrcA needs none (DEST_TO_SRCA), and a
    // 32-bit Dest keeps the dummy NOP and the move for DEST_TO_SRCB, which rewrites the register.
    constexpr bool CLEARS_SRCB = !EN_32BIT_DEST && reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB && REUSE_OP == EltwiseBinaryType::ELWADD;
    constexpr bool CLEARS_SRCA = reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA;

    // Dummy dvalid NOP for the source register filled by MOVD2B (DEST_TO_SRCB).
    // DEST_TO_SRCA zeroes SrcA instead, whatever the Dest width: a move-free ELWADD/ELWSUB (16-bit Dest, chosen by the math thread, see
    // _llk_math_eltwise_binary_reuse_dest_move_free_selected_) accumulates SrcB into Dest on the zeros, and every other DEST_TO_SRCA op overwrites them with
    // MOVD2A. DEST_TO_SRCB zeroes SrcB only for ELWADD with a 16-bit Dest, so ELWADD with DEST_TO_SRCB accumulates the CB operand into Dest without a move
    // (the math thread relies on it); ELWSUB and ELWMUL with DEST_TO_SRCB, and a 32-bit Dest, keep the dummy NOP and the move.
    const std::uint32_t nop_op =
        (CLEARS_SRCA || CLEARS_SRCB)
            ? nop_insn_for_unused_unpacker_engine<CB_UNP>()
            : TT_OP_UNPACR_NOP(DUMMY_UNP, 0 /*Set_Dvalid*/, 0 /*Stall_Cntrl*/, 0 /*Bank_Clr_Ctrl*/, 0 /*Src_ClrVal_Ctrl*/, p_unpacr::UNP_SET_DVALID);

    // The per-face source register op: the dummy dvalid NOP, or the zero-clear NOP. For ELWADD with DEST_TO_SRCB it is a replay of two instructions, the retag
    // and the clear NOP. Execute reloads the replay buffer with a no-op and the clear NOP after the first tile, so the other tiles run without the retag (see
    // _llk_unpack_unary_operand_).
    std::uint32_t face_nop_op = nop_op;
    if constexpr (CLEARS_SRCB)
    {
        const std::uint32_t retag_srcb = retag_insn_for_cleared_srcb(buf_desc_id);
        load_replay_buf<0, 2>(
            [retag_srcb, nop_op]
            {
                TT_INSN(retag_srcb);
                TT_INSN(nop_op);
            });
        face_nop_op = TT_OP_REPLAY(0 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    }
    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        // An earlier init whose retag was never executed leaves its Unpacker1 format change pending: put it back first.
        if (reuse_srcb_unp1_restore_format != REUSE_SRCB_NO_RESTORE)
        {
            cfg_rmw(THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_RMW, reuse_srcb_unp1_restore_format);
            reuse_srcb_unp1_restore_format = REUSE_SRCB_NO_RESTORE;
        }
        if constexpr (CLEARS_SRCB)
        {
            // The retag takes the output format Unpacker1 holds. After a 2x matmul that format is packed unless the caller restored it, so use the one of
            // Unpacker0 for the retag.
            const volatile std::uint32_t* const cfg = reinterpret_cast<const volatile std::uint32_t*>(TENSIX_CFG_BASE);
            const std::uint32_t unp1_format =
                (cfg[THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_ADDR32] >> THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_SHAMT) & THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_MASK;
            if (unp1_format == static_cast<std::uint32_t>(DataFormat::MxFp4_2x_A) || unp1_format == static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B))
            {
                const std::uint32_t unp0_format = (cfg[THCON_UNPACKER0_REG0_OUT_DATA_FORMAT_ADDR32] >> THCON_UNPACKER0_REG0_OUT_DATA_FORMAT_SHAMT) &
                                                  THCON_UNPACKER0_REG0_OUT_DATA_FORMAT_MASK;
                reuse_srcb_unp1_restore_format = unp1_format;
                cfg_rmw(THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_RMW, unp0_format);
            }
        }
        reuse_srcb_retag_faces_left       = CLEARS_SRCB ? 2 : 0;
        reuse_srcb_retag_dvalids_per_call = num_tiles * eltwise_binary_reuse_dest_dvalids_per_tile(tensor_shape);
    }

    // Unpack one face from CB with auto-increment of src face index.
    // Dst_Face_Idx_Inc=0: always write to face 0 position (FPU reads from 0 after CLR_AB).
    // Src_Face_Idx_Inc=1: advance through L1 tile faces 0→1→2→3 (wraps back to 0).
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    if (num_faces == NUM_FACES || num_faces == 1)
    {
        const std::uint32_t tile_inc_op = (CB_UNP == p_unpacr::UNP_A)
                                              ? TT_OP_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/)
                                              : TT_OP_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
        ckernel_template temp(num_tiles, 1 /*inner_loop*/, face_nop_op, tile_inc_op);
        _llk_unpack_unary_program_mop_<MOP_BANK>(temp);
    }
    else if (num_faces == 2 && tensor_shape.face_r_dim == 1)
    {
        const std::uint32_t row0_op = (CB_UNP == p_unpacr::UNP_A)
                                          ? TT_OP_UNPACR0_ROW(0 /*Dst_Row_Idx*/, 0, 0, 0, 0, 1 /*Src_Tile_Inc*/, buf_desc_id, 0 /*SetDatValid*/)
                                          : TT_OP_UNPACR1_ROW(0 /*Dst_Row_Idx*/, 0, 0, 0, 0, 1 /*Src_Tile_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
        const std::uint32_t row8_op = (CB_UNP == p_unpacr::UNP_A)
                                          ? TT_OP_UNPACR0_ROW(8 /*Dst_Row_Idx*/, 0, 0, 0, 0, 1 /*Src_Tile_Inc*/, buf_desc_id, 1 /*SetDatValid*/)
                                          : TT_OP_UNPACR1_ROW(8 /*Dst_Row_Idx*/, 0, 0, 0, 0, 1 /*Src_Tile_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
        ckernel_template temp(num_tiles, 1 /*inner_loop*/, face_nop_op, row0_op);
        temp.set_end_op(row8_op);
        _llk_unpack_unary_program_mop_<MOP_BANK>(temp);
    }
    else
    {
        const std::uint32_t dest_inc  = tiny_face_stride(tensor_shape);
        const std::uint32_t reset_dst = TT_OP_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, CB_UNP, 0);
        const std::uint32_t face0_op  = (CB_UNP == p_unpacr::UNP_A)
                                            ? TT_OP_UNPACR0_TILE_INC(dest_inc, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/)
                                            : TT_OP_UNPACR1_TILE_INC(dest_inc, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 0 /*SetDatValid*/);
        const std::uint32_t face1_op  = (CB_UNP == p_unpacr::UNP_A)
                                            ? TT_OP_UNPACR0_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/)
                                            : TT_OP_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, buf_desc_id, 1 /*SetDatValid*/);
        ckernel_template temp(num_tiles, 1 /*inner_loop*/, reset_dst, face0_op);
        temp.set_end_ops(face_nop_op, face1_op);
        _llk_unpack_unary_program_mop_<MOP_BANK>(temp);
    }
}

/**
 * @brief Initializes the unpacker to unpack a single operand by tiles.
 *
 * Programs the transpose config, then dispatches to the reuse_dest, transpose, or plain MOP builder.
 *
 * @tparam UNP_SEL: Selects which unpacker resource to use, values = <p_unpacr::UNP_A/UNP_B>
 * @tparam TRANSPOSE_EN: Enables transpose of a tile, supported for SrcA and SrcB, values = <true/false>
 * @tparam EN_32BIT_DEST: Enables using the math destination register in 32-bit mode, values = <true/false>
 * @tparam reuse_dest: When not NONE, configures per-face unpack that leaves the other source register to the math thread (a zero-clear NOP for DEST_TO_SRCA,
 * a dvalid-only NOP or, for ELWADD with DEST_TO_SRCB and a 16-bit Dest, a zero-clear NOP for DEST_TO_SRCB), values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam REUSE_OP: The binary op that follows a reuse_dest init. Required for DEST_TO_SRCB (ELWADD zeroes SrcB for the move-free add, the other ops keep the
 * move); unused without reuse_dest and for DEST_TO_SRCA
 * @param buf_desc_id: The buffer descriptor ID where the buffer information is
 *        stored in the buffer descriptor table; the fixed per-engine BFD id (ckernel_buf_desc.h)
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @param num_tiles: Number of tiles to unpack at a time for a single operand.
 * @note On the math thread (T1): for the plain datacopy path pair with @ref _llk_math_eltwise_unary_datacopy_init_; for reuse_dest != NONE this is the
 *       unpack half of an eltwise binary op, so pair with @ref _llk_math_eltwise_binary_init_. For DEST_TO_SRCA the NOP here zeroes SrcA and sets its dvalid,
 *       whatever the Dest width; math either overwrites the zeros with MOVD2A or, for a move-free ELWADD/ELWSUB (16-bit Dest), adds SrcB into Dest on them,
 *       which is why this unpack must zero SrcA whenever math may go move-free. For DEST_TO_SRCB the NOP only sets the dvalid of the source register that
 *       math fills with MOVD2B from dest, except for REUSE_OP ELWADD with a 16-bit Dest, where it zeroes SrcB and math ELWADD adds the CB operand into Dest
 *       with no move, so pairing this unpack with a dvalid-only unpack would add a stale register into Dest.
 * @note @ref _llk_unpack_unary_operand_ is the matching execute call on this thread.
 * @note To unpack straight into DEST, use @ref _llk_unpack_unary_operand_to_dest_init_ (llk_unpack_unary_operand_to_dest.h) instead.
 */
template <
    std::uint32_t UNP_SEL,
    bool TRANSPOSE_EN,
    bool EN_32BIT_DEST,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    EltwiseBinaryType REUSE_OP            = EltwiseBinaryType::UNSET,
    std::uint32_t MOP_BANK                = 0u>
inline void _llk_unpack_unary_operand_init_(const std::uint32_t buf_desc_id, const TensorShape& tensor_shape, const std::uint32_t num_tiles)
{
    // The tiny tile strided reduce init leaves these set, clear them so this unpack writes every row.
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_NO_WRITE_RMW, 0);
    cfg_rmw(THCON_UNPACKER0_REG1_UNPACK_STRIDE_ROW_MASK1_RMW, 0);
    static_assert(
        (UNP_SEL == p_unpacr::UNP_A) || (UNP_SEL == p_unpacr::UNP_B),
        "UNP_SEL can only be set to p_unpacr::UNP_A/UNP_B; for unpack to DEST please use _llk_unpack_unary_operand_to_dest_init_");
    static_assert(!(TRANSPOSE_EN && reuse_dest != EltwiseBinaryReuseDestType::NONE), "Transpose is not supported with reuse_dest");

    if constexpr (UNP_SEL == p_unpacr::UNP_A)
    {
        cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, TRANSPOSE_EN);
        cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, 0);
    }
    else if constexpr (UNP_SEL == p_unpacr::UNP_B)
    {
        cfg_rmw(THCON_UNPACKER0_REG0_TRANSPOSE_RMW, 0);
        cfg_rmw(THCON_UNPACKER1_REG0_TRANSPOSE_RMW, TRANSPOSE_EN);
    }

    if constexpr (MOP_BANK == 1u)
    {
        static_assert(reuse_dest == EltwiseBinaryReuseDestType::NONE && !TRANSPOSE_EN, "Direct MOP_BANK==1 mode supports non-transposed unary unpack");
        llk_unpack_unary_detail::direct_bfd         = buf_desc_id;
        llk_unpack_unary_detail::direct_num_tiles   = num_tiles;
        llk_unpack_unary_detail::direct_en_32b_dest = EN_32BIT_DEST;
    }
    else if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        _llk_unpack_unary_operand_reuse_dest_mop_config_<UNP_SEL, reuse_dest, EN_32BIT_DEST, REUSE_OP, 0u>(buf_desc_id, num_tiles, tensor_shape);
    }
    else if constexpr (TRANSPOSE_EN)
    {
        _llk_unpack_unary_operand_transpose_mop_config_<UNP_SEL, EN_32BIT_DEST>(buf_desc_id, num_tiles, tensor_shape);
    }
    else
    {
        if (tensor_shape.total_num_faces() == NUM_FACES || tensor_shape.total_num_faces() == 1) // Using regular tile dimensions
        {
            _llk_unpack_unary_operand_mop_config_<UNP_SEL, EN_32BIT_DEST, 0u>(buf_desc_id, num_tiles);
        }
        else // Using tiny-tiles
        {
            _llk_unpack_unary_operand_variable_tile_size_mop_config_<UNP_SEL, EN_32BIT_DEST, 0u>(buf_desc_id, num_tiles, tensor_shape);
        }
    }
}

/**
 * @brief Unpacks a single operand into SrcA or SrcB.
 *
 * @tparam UNP_SEL: Selects which unpacker resource to use, values = <p_unpacr::UNP_A/UNP_B>
 * @tparam reuse_dest: When not NONE, sets the source counter for the CB unpacker only, values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @param l1_tile_idx: Index into the L1 buffer for a tile.
 * @param tensor_shape: Contains all the information of the tile shape: num faces, face row/col dim, etc
 * @note Call @ref _llk_unpack_unary_operand_init_ with matching template args before this function. For ELWADD with DEST_TO_SRCB on a 16-bit Dest the init sets
 *       how many faces still run with the retag, so every execute call needs the init of this op before it, with no unpack of another op between them.
 */
template <std::uint32_t UNP_SEL, EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE, std::uint32_t MOP_BANK = 0u>
inline void _llk_unpack_unary_operand_(const std::uint32_t l1_tile_idx, const TensorShape& tensor_shape)
{
    static_assert(
        (UNP_SEL == p_unpacr::UNP_A) || (UNP_SEL == p_unpacr::UNP_B),
        "UNP_SEL can only be set to p_unpacr::UNP_A/UNP_B; for unpack to DEST please use _llk_unpack_unary_operand_to_dest_tile_/_block_");

    // RT: for the best performance, setting counters should be placed in a REPLAY buffer
    // in the mop_config, but for back compatibility with APIs, the counter functions must
    // be programmable with users input offset idx

    // DEST_TO_SRCB: the retag count is read first, so that its load overlaps the index writes below. On a 1-face tile the RISC-V side is what bounds the
    // unpack, and a read placed after the writes delays the MOP launch of every tile by the full load latency.
    [[maybe_unused]] std::uint32_t retag_left = 0;
    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        retag_left = reuse_srcb_retag_faces_left;
    }

    if constexpr (reuse_dest != EltwiseBinaryReuseDestType::NONE)
    {
        // For reuse_dest, set source counter for the unpacker that reads from the Circular Buffer.
        // The other source register is zeroed (DEST_TO_SRCA whatever the Dest width, DEST_TO_SRCB with REUSE_OP ELWADD and a 16-bit Dest) or gets a dvalid-only
        // NOP and is filled by MOVD2B (any other DEST_TO_SRCB).
        // For tiny-tiles, each face is considered a separate tile in HW. We need to multiply the tile idx by num_faces to get the correct SW defined tile
        // offset.
        constexpr std::uint32_t CB_UNP = (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA) ? p_unpacr::UNP_B : p_unpacr::UNP_A;
        TT_SET_SRC_TILE_FACE_ROW_IDX(
            p_set_inc_sel::TILE_SEL, CB_UNP, (tensor_shape.total_num_faces() == NUM_FACES) ? l1_tile_idx : l1_tile_idx * tensor_shape.total_num_faces());
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, CB_UNP, 0 /*Value*/);
    }
    else
    {
        // Reset Dest counters for Unpacker to 0
        // Set Source counter to L1 base + offset
        // For tiny-tiles, each face is considered a separate tile in HW. We need to multiply the tile idx by num_faces to get the correct SW defined tile
        // offset.
        TT_SET_SRC_TILE_FACE_ROW_IDX(
            p_set_inc_sel::TILE_SEL, UNP_SEL, (tensor_shape.total_num_faces() == NUM_FACES) ? l1_tile_idx : l1_tile_idx * tensor_shape.total_num_faces());
        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, 0 /*Value*/);
    }

    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB)
    {
        // The first call after an ELWADD init, the whole first tile (the first two calls for 1-face tiles), runs the MOP with the retag in its replay buffer
        // (see _llk_unpack_unary_operand_reuse_dest_mop_config_). The call that uses up the count then reloads the replay buffer, in instruction order after
        // that MOP, with a no-op in the place of the retag, so every other call runs the clear alone.
        if (retag_left != 0)
        {
            const std::uint32_t dvalids = reuse_srcb_retag_dvalids_per_call;
            retag_left                  = retag_left > dvalids ? retag_left - dvalids : 0;
            reuse_srcb_retag_faces_left = retag_left;
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            if (retag_left == 0)
            {
                load_replay_buf<0, 2>(
                    []
                    {
                        TTI_NOP;
                        TT_INSN(nop_insn_for_unused_unpacker_engine<p_unpacr::UNP_A>());
                    });
                if (reuse_srcb_unp1_restore_format != REUSE_SRCB_NO_RESTORE)
                {
                    // The retag has been issued once the MOP is done; only then does Unpacker1 get its own output format back.
                    mop_sync();
                    cfg_rmw(THCON_UNPACKER1_REG0_OUT_DATA_FORMAT_RMW, reuse_srcb_unp1_restore_format);
                    reuse_srcb_unp1_restore_format = REUSE_SRCB_NO_RESTORE;
                }
            }
            return;
        }
    }
    // Runs MOP (or direct RISC loop for MOP_BANK == 1u so MOP bank 0 remains resident without writing bank 1)
    if constexpr (MOP_BANK == 1u)
    {
        const std::uint32_t bfd       = llk_unpack_unary_detail::direct_bfd;
        const std::uint32_t num_tiles = llk_unpack_unary_detail::direct_num_tiles;
        const bool en_32b             = llk_unpack_unary_detail::direct_en_32b_dest;
        const std::uint32_t nf        = tensor_shape.total_num_faces();
        const std::uint32_t stride    = (nf == NUM_FACES || nf == 1u) ? 0u : tiny_face_stride(tensor_shape);
        for (std::uint32_t t = 0; t < num_tiles; ++t)
        {
            if (en_32b)
            {
                if constexpr (UNP_SEL == p_unpacr::UNP_A)
                {
                    TT_INSN(retag_insn_for_cleared_srcb(bfd));
                }
                TT_INSN(nop_insn_for_unused_unpacker_engine<UNP_SEL>());
            }
            if (nf == NUM_FACES || nf == 1u)
            {
                if constexpr (UNP_SEL == p_unpacr::UNP_A)
                {
                    TT_UNPACR0_TILE_INC(0, 1, bfd, 1);
                }
                else
                {
                    TT_UNPACR1_TILE_INC(0, 1, bfd, 1);
                }
            }
            else
            {
                for (std::uint32_t f = 0; f + 1u < nf; ++f)
                {
                    if constexpr (UNP_SEL == p_unpacr::UNP_A)
                    {
                        TT_UNPACR0_TILE_INC(stride, 1, bfd, 0);
                    }
                    else
                    {
                        TT_UNPACR1_TILE_INC(stride, 1, bfd, 0);
                    }
                }
                if constexpr (UNP_SEL == p_unpacr::UNP_A)
                {
                    TT_UNPACR0_TILE_INC(0, 1, bfd, 1);
                }
                else
                {
                    TT_UNPACR1_TILE_INC(0, 1, bfd, 1);
                }
                TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, UNP_SEL, 0);
            }
        }
    }
    else
    {
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
}

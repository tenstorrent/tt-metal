// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"
#include "tensor_shape.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

/**
 * @brief Shape the phase-major gate and schedule see for a broadcast tile.
 *
 * The scalar schedule steps FPU row groups over the whole tile, so for a HiFi multiply it takes the tile as 16-row faces of its padded rows: two tiny
 * faces, one row group each, are one 16-row face. Every other case keeps the tile shape.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline decltype(auto) broadcast_phase_major_shape(const TensorShape& tensor_shape)
{
    if constexpr (
        BROADCAST_TYPE == BroadcastType::SCALAR && ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi)
    {
        // A face shorter than MAX_FPU_ROWS still fills one row group.
        const std::uint32_t padded_rows = tensor_shape.total_num_faces() * std::max<std::uint32_t>(tensor_shape.face_r_dim, MAX_FPU_ROWS);
        return make_tensor_shape(MAX_FACE_R_DIM, MAX_FACE_C_DIM, 1, padded_rows / MAX_FACE_R_DIM);
    }
    else
    {
        return (tensor_shape);
    }
}

/**
 * @brief True when a row broadcast tile of two faces side by side, each within one FPU row group, gets both SrcB faces in one post: face 1 sits
 * MAX_FPU_ROWS rows after face 0.
 *
 * The unpacker's per-face L1 path states the same rule when it counts its SrcB posts.
 *
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <BroadcastType BROADCAST_TYPE>
inline bool broadcast_row_one_post(const TensorShape& tensor_shape)
{
    if constexpr (BROADCAST_TYPE != BroadcastType::ROW)
    {
        return false;
    }
    else
    {
        return tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 2 && tensor_shape.face_r_dim <= MAX_FPU_ROWS;
    }
}

/**
 * @brief Sets up mop config for elementwise binary broadcast operations.
 *
 * Broadcast only operates on the SrcB register.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: Sets the broadcast type (must not be NONE for this op), values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, see @ref _llk_math_eltwise_binary_phase_major_selected_ for the phase-major gate
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 * @param acc_to_dest: When true, accumulate into dest even at LoFi. HiFi partial products still accumulate; without this flag the first phase overwrites.
 * @param phase_major_shape: The shape the phase-major gate and schedule see, from @ref broadcast_phase_major_shape
 * @note Run after @ref _llk_math_eltwise_binary_broadcast_addrmod_ with the same template arguments: the phase-major schedule uses the address mods it
 * programs.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_mop_config_(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, bool acc_to_dest, const TensorShape& phase_major_shape)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");

    if (_llk_math_eltwise_binary_phase_major_selected_<
            ELTWISE_BINARY_TYPE,
            BROADCAST_TYPE,
            EltwiseBinaryReuseDestType::NONE,
            MATH_FIDELITY_TYPE,
            false /*ENABLE_DIRECT_INDEXING*/>(fidelity, phase_major_shape, acc_to_dest))
    {
        // The shared phase-major MOP; the replay buffer holds only the non-accumulating phase 0 (and for scalar the later phases' step ops), as main's HiFi
        // broadcast does.
        _llk_math_eltwise_binary_phase_major_mop_<phase_major_path<BROADCAST_TYPE, EltwiseBinaryReuseDestType::NONE>()>(
            fidelity, phase_major_shape, acc_to_dest);
        return;
    }

    // Same count as non-broadcast math: two ELWs per tiny face on quasar_4row.
    const std::uint32_t num_eltwise_instrn_per_face = padded_face_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);

    constexpr auto SRCB_BROADCAST_TYPE = (BROADCAST_TYPE == BroadcastType::COL)
                                             ? p_elwise::SRCB_BCAST_COL
                                             : ((BROADCAST_TYPE == BroadcastType::ROW) ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_ALL);

    const bool high_fidelity = fidelity.phase_count > 1;
    // The address-advancing op is a later fidelity phase when HiFi, so it accumulates.
    // LoFi accumulates only when the caller asked to fold tiles into dest.
    const std::uint32_t advancing_acc = (high_fidelity || acc_to_dest) ? 1u : 0u;

    const std::uint32_t MOP_OUTER_LOOP = tensor_shape.total_num_faces();
    const std::uint32_t MOP_INNER_LOOP = num_eltwise_instrn_per_face;

    const std::uint32_t eltwise_binary_op = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, SRCB_BROADCAST_TYPE, ADDR_MOD_0>(advancing_acc);
    const std::uint32_t eltwise_binary_op_clr_srcAB_valid =
        eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, SRCB_BROADCAST_TYPE, ADDR_MOD_1>(advancing_acc);

    const std::uint32_t replay_buf_len = fidelity.phase_count - 1;
    LLK_ASSERT(replay_buf_len <= FALLBACK_BROADCAST_REPLAY_LEN_MAX, "The high-fidelity broadcast replay is at most three slots");
    // At the top of replay bank 0, out of the way of the SFPU bodies recorded from slot 0 upwards, like the phase-major schedules.
    constexpr std::uint32_t replay_buf_base = broadcast_replay_base<FALLBACK_BROADCAST_REPLAY_LEN_MAX>();

    if (high_fidelity)
    {
        load_replay_buf(
            replay_buf_base /*start*/,
            replay_buf_len,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            // Lambda function to load reply buffer
            [replay_buf_len, SRCB_BROADCAST_TYPE, acc_to_dest]
            {
                for (std::uint32_t i = 0; i < replay_buf_len; ++i)
                {
                    // First phase overwrites unless this tile folds into the previous dest result.
                    // TTI encodings must be immediates, so the accumulate bit is a literal in each branch.
                    if (acc_to_dest || i > 0)
                    {
                        TTI_ELWMUL(p_elwise::CLR_NONE, 1, SRCB_BROADCAST_TYPE, ADDR_MOD_3, 0);
                    }
                    else
                    {
                        TTI_ELWMUL(p_elwise::CLR_NONE, 0, SRCB_BROADCAST_TYPE, ADDR_MOD_3, 0);
                    }
                }
            });
    }

    /*
    SCALAR -> Unpack only unpacks 1 face: Face 0, SrcB Inc = 0
    ROW -> Unpacker unpacks 4 (default in 32x32 tile) faces: F0, F1, F0, F1, SrcB Inc = 0
    COL -> Unpacker unpacks 4 (default in 32x32 tile) faces: F0, F0, F2, F2, SrcB Inc += ELTWISE_MATH_ROWS
    */
    ckernel_template temp = high_fidelity ? ckernel_template(MOP_OUTER_LOOP, MOP_INNER_LOOP, TT_OP_REPLAY(replay_buf_base, replay_buf_len, 0, 0, 0, 0), eltwise_binary_op)
                                          : ckernel_template(MOP_OUTER_LOOP, MOP_INNER_LOOP, eltwise_binary_op);

    // Only need to clear per face for ROW/COL, since SCALAR only has 1 face from the unpacker.
    // COL clears the SrcB counter (ADDR_MOD_2); ROW keeps the counter (ADDR_MOD_0).
    // The one-post row layout keeps the post for the next face and steps SrcB to it (ADDR_MOD_2).
    if constexpr (BROADCAST_TYPE != BroadcastType::SCALAR)
    {
        constexpr std::uint8_t last_inner_addr_mod = (BROADCAST_TYPE == BroadcastType::COL) ? ADDR_MOD_2 : ADDR_MOD_0;
        const std::uint32_t eltwise_binary_op_clr_srcB =
            broadcast_row_one_post<BROADCAST_TYPE>(tensor_shape)
                ? eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, SRCB_BROADCAST_TYPE, ADDR_MOD_2>(advancing_acc)
                : eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCB_VLD, SRCB_BROADCAST_TYPE, last_inner_addr_mod>(advancing_acc);
        temp.set_last_inner_loop_instr(eltwise_binary_op_clr_srcB);
    }

    temp.set_last_outer_loop_instr(eltwise_binary_op_clr_srcAB_valid);
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up addrmods for elementwise binary broadcast operations.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: Sets the broadcast type (must not be NONE for this op), values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, see @ref _llk_math_eltwise_binary_phase_major_selected_ for the phase-major gate
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_addrmod_(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");

    if (_llk_math_eltwise_binary_phase_major_selected_<
            ELTWISE_BINARY_TYPE,
            BROADCAST_TYPE,
            EltwiseBinaryReuseDestType::NONE,
            MATH_FIDELITY_TYPE,
            false /*ENABLE_DIRECT_INDEXING*/>(fidelity, tensor_shape, false /*acc_to_dest*/))
    {
        _llk_math_eltwise_binary_phase_major_addrmod_<phase_major_path<BROADCAST_TYPE, EltwiseBinaryReuseDestType::NONE>()>(fidelity);
        return;
    }

    constexpr std::uint8_t num_srb_rows_inc = (BROADCAST_TYPE == BroadcastType::COL) ? ELTWISE_MATH_ROWS : 0;
    const bool math_fidelity_enable         = fidelity.phase_count > 1;

    // For ELWADD/SUB/MUL, can increment source and dest registers
    addr_mod_t {
        .srca     = {.incr = ELTWISE_MATH_ROWS},
        .srcb     = {.incr = num_srb_rows_inc},
        .dest     = {.incr = ELTWISE_MATH_ROWS},
        .fidelity = {.incr = 0, .clr = math_fidelity_enable}}
        .set(ADDR_MOD_0);

    // Reset Src counters, inc dest
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = math_fidelity_enable}}.set(
        ADDR_MOD_1);

    if constexpr (BROADCAST_TYPE == BroadcastType::COL)
    {
        // Clear srcB counter for new face, but keep counters for dest & SrcA
        addr_mod_t {
            .srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = math_fidelity_enable}}
            .set(ADDR_MOD_2);
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        if (broadcast_row_one_post<BROADCAST_TYPE>(tensor_shape))
        {
            // Face 1 is MAX_FPU_ROWS below face 0 in the same SrcB post.
            addr_mod_t {
                .srca     = {.incr = ELTWISE_MATH_ROWS},
                .srcb     = {.incr = MAX_FPU_ROWS},
                .dest     = {.incr = ELTWISE_MATH_ROWS},
                .fidelity = {.incr = 0, .clr = math_fidelity_enable}}
                .set(ADDR_MOD_2);
        }
    }

    if (math_fidelity_enable)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
    }
}

/**
 * @brief True when a HiFi3 or HiFi4 column broadcast tile runs @ref _llk_math_eltwise_binary_broadcast_face_pairs_: three or more fidelity phases after
 * the source formats, four faces and two row groups per face.
 *
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline bool broadcast_column_pairs_selected(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    if constexpr (
        BROADCAST_TYPE != BroadcastType::COL || (MATH_FIDELITY_TYPE != ckernel::MathFidelity::HiFi3 && MATH_FIDELITY_TYPE != ckernel::MathFidelity::HiFi4) ||
        MAX_FACE_R_DIM != 2 * ELTWISE_MATH_ROWS)
    {
        return false;
    }
    else
    {
        return fidelity.phase_count > 2 && tensor_shape.total_num_faces() == NUM_FACES;
    }
}

/**
 * @brief True when a HiFi3 or HiFi4 column broadcast tile of two faces side by side that fit one row group each, or a row broadcast tile of the same
 * layout that @ref broadcast_row_one_post covers, runs @ref _llk_math_eltwise_binary_broadcast_face_pairs_ with one row group per face: two or more
 * fidelity phases after the source formats.
 *
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline bool broadcast_tiny_pairs_selected(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    if constexpr (
        (BROADCAST_TYPE != BroadcastType::COL && BROADCAST_TYPE != BroadcastType::ROW) ||
        (MATH_FIDELITY_TYPE != ckernel::MathFidelity::HiFi3 && MATH_FIDELITY_TYPE != ckernel::MathFidelity::HiFi4) || MAX_FACE_R_DIM != 2 * ELTWISE_MATH_ROWS)
    {
        return false;
    }
    else
    {
        return fidelity.phase_count > 1 && tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 2 &&
               padded_face_rows(tensor_shape) == ELTWISE_MATH_ROWS &&
               (BROADCAST_TYPE == BroadcastType::COL || broadcast_row_one_post<BROADCAST_TYPE>(tensor_shape));
    }
}

/**
 * @brief True when a HiFi3 or HiFi4 row broadcast tile runs @ref _llk_math_eltwise_binary_broadcast_face_pairs_ one face column per pass: three or more
 * fidelity phases after the source formats, four faces and two row groups per face.
 *
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline bool broadcast_row_pairs_selected(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    if constexpr (
        BROADCAST_TYPE != BroadcastType::ROW || (MATH_FIDELITY_TYPE != ckernel::MathFidelity::HiFi3 && MATH_FIDELITY_TYPE != ckernel::MathFidelity::HiFi4) ||
        MAX_FACE_R_DIM != 2 * ELTWISE_MATH_ROWS)
    {
        return false;
    }
    else
    {
        return fidelity.phase_count > 2 && tensor_shape.total_num_faces() == NUM_FACES;
    }
}

/**
 * @brief Sets up addrmods and mop config for a HiFi broadcast multiply that runs two faces in one pass, see @ref broadcast_column_pairs_selected,
 * @ref broadcast_tiny_pairs_selected and @ref broadcast_row_pairs_selected.
 *
 * Math runs a pass phase-major over its 2 * GROUPS row groups, so a dependent phase issues 2 * GROUPS instructions behind its producer. The unpacker posts
 * each SrcB face once per face. Column broadcast passes the two faces of a face row: both posts hold the same source face, so a four-phase four-face pass
 * reads the first post through phase 1 and any other column pass through its first face, then releases it and reads the second post. Row broadcast
 * passes the two faces of a face column (0 and 2 on the first post, 1 and 3 on the second), then releases the last two posts, which repeat the first
 * two, unread. A row tile of two tiny faces (GROUPS 1) holds both faces in one post, one row group apart, and the pass steps SrcB from face 0 to face 1.
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, ELWMUL
 * @tparam BROADCAST_TYPE: COL or ROW
 * @tparam GROUPS: Row groups per face: 2 for a four-face tile (two face rows), 1 for two faces side by side that fit one row group each (one face row)
 * @param fidelity: Resolved source-format phase schedule with phase_count > 2, or > 1 when GROUPS is 1.
 * @param acc_to_dest: When true, the first phase accumulates into dest as well.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, std::uint32_t GROUPS>
inline void _llk_math_eltwise_binary_broadcast_face_pairs_(const MathFidelitySchedule fidelity, const bool acc_to_dest)
{
    static_assert(GROUPS == 1 || GROUPS == 2, "A face spans one or two row groups");
    static_assert(BROADCAST_TYPE == BroadcastType::COL || BROADCAST_TYPE == BroadcastType::ROW, "Face passes are for column and row broadcast");
    constexpr bool ROW_PASS       = BROADCAST_TYPE == BroadcastType::ROW;
    constexpr std::uint32_t BCAST = ROW_PASS ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_COL;
    // A four-face row pass has one post per face column and skips the face between the two faces of its face column; a row tile of two tiny faces has both
    // faces in one post.
    constexpr bool ROW_FOUR_FACE      = ROW_PASS && GROUPS == 2;
    constexpr bool ROW_ONE_POST       = ROW_PASS && GROUPS == 1;
    constexpr std::uint32_t face_gap  = ROW_FOUR_FACE ? MAX_FACE_R_DIM : 0;
    constexpr std::uint32_t srcb_step = ROW_PASS ? 0 : ELTWISE_MATH_ROWS;
    // The second face of a column pass switches to the second post.
    constexpr std::uint32_t SWITCH = ROW_PASS ? p_elwise::CLR_NONE : p_elwise::CLR_SRCB_VLD;
    // A four-face column pass records a switching last instruction of phase 1. At four phases it switches there instead, so the second post has two
    // phases to land; at three it keeps the switch above (the later one made Float32-output tiles with acc_to_dest False slower).
    constexpr bool LATE_SLOT = !ROW_PASS && GROUPS == 2;
    const bool late_switch   = LATE_SLOT && fidelity.phase_count > 3;
    // Back to the first row group of the pass: two's complement, val() masks the increment to the field width.
    constexpr std::uint32_t rewind = (2 * GROUPS - 1) * ELTWISE_MATH_ROWS + face_gap;
    // From the last row group of a pass to the first of the next pass.
    constexpr std::uint32_t pass_step = (ROW_FOUR_FACE ? 1 : 2) * GROUPS * ELTWISE_MATH_ROWS - rewind;

    addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = srcb_step}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}.set(
        ADDR_MOD_0);
    // Second face of the pass: SrcB back to the start of the face, or on to the second face of the one post.
    if constexpr (ROW_ONE_POST)
    {
        addr_mod_t {
            .srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}
            .set(ADDR_MOD_1);
    }
    else
    {
        addr_mod_t {
            .srca     = {.incr = ELTWISE_MATH_ROWS + face_gap},
            .srcb     = {.clr = 1},
            .dest     = {.incr = ELTWISE_MATH_ROWS + face_gap},
            .fidelity = {.incr = 0, .clr = 0}}
            .set(ADDR_MOD_1);
    }
    // End of the pass: next pass, first fidelity phase.
    addr_mod_t {
        .srca     = {.incr = static_cast<std::uint8_t>(pass_step)},
        .srcb     = {.clr = 1},
        .dest     = {.incr = static_cast<std::uint16_t>(pass_step)},
        .fidelity = {.incr = 0, .clr = 1}}
        .set(ADDR_MOD_2);
    addr_mod_t {
        .srca     = {.incr = static_cast<std::uint8_t>(-rewind)},
        .srcb     = {.clr = 1},
        .dest     = {.incr = static_cast<std::uint16_t>(-rewind)},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
        .set(ADDR_MOD_3);

    // 2 * GROUPS slots hold phase 0, the rest the steps of a later phase, then for a four-face row pass the end of the tile and for a four-face column pass the
    // switching last instruction of phase 1. TTI encodings must be immediates, so the accumulate bit is a literal in each branch.
    constexpr std::uint32_t PHASE0_LEN  = 2 * GROUPS;
    constexpr std::uint32_t TAIL_LEN    = ROW_FOUR_FACE ? 5 : (LATE_SLOT ? 1 : 0);
    constexpr std::uint32_t REPLAY_LEN  = 2 * PHASE0_LEN - 1 + TAIL_LEN;
    constexpr std::uint32_t REPLAY_BASE = broadcast_replay_base<REPLAY_LEN>();
    load_replay_buf<REPLAY_BASE, REPLAY_LEN>(
        [acc_to_dest, late_switch]
        {
            if (acc_to_dest)
            {
                if constexpr (GROUPS == 2)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                }
                if (late_switch)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
                }
                else
                {
                    TTI_ELWMUL(SWITCH, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
                }
                if constexpr (GROUPS == 2)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                }
                TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
            }
            else
            {
                if constexpr (GROUPS == 2)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                }
                if (late_switch)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
                }
                else
                {
                    TTI_ELWMUL(SWITCH, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
                }
                if constexpr (GROUPS == 2)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                }
                TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
            }
            if constexpr (GROUPS == 2)
            {
                TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
            }
            TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
            if constexpr (GROUPS == 2)
            {
                TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
            }
            if constexpr (ROW_FOUR_FACE)
            {
                // Last row group, then release the two unread posts, each once math is idle and the post has landed.
                TTI_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/);
                TTI_STALLWAIT(p_stall::STALL_MATH, 0, p_stall::MATH, p_stall::SRCB_VLD);
                TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
                TTI_STALLWAIT(p_stall::STALL_MATH, 0, p_stall::MATH, p_stall::SRCB_VLD);
                TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
            }
            else if constexpr (LATE_SLOT)
            {
                TTI_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
            }
        });
    ckernel_template temp(
        GROUPS /*outer loop: passes, as many as the row groups per face*/,
        fidelity.phase_count - (late_switch ? 2 : 1) /*inner loop: later phases*/,
        TT_OP_REPLAY(REPLAY_BASE + PHASE0_LEN /*start_idx*/, PHASE0_LEN - 1, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/),
        TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/));
    temp.set_start_op(
        TT_OP_REPLAY(REPLAY_BASE /*start_idx*/, late_switch ? REPLAY_LEN : PHASE0_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
    temp.set_last_inner_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
    if constexpr (ROW_FOUR_FACE)
    {
        temp.set_last_outer_loop_instr(
            TT_OP_REPLAY(REPLAY_BASE + 2 * PHASE0_LEN - 1 /*start_idx*/, TAIL_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/));
    }
    else
    {
        temp.set_last_outer_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
    }
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Sets up initialization for elementwise binary broadcast operation where Output = SrcA [+, -, *] SrcB.
 *
 * SrcB either has row, col or scalar datums broadcasted to the rest of the tile before elementwise operation.
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in destination register.
 *
 * In a 32 x 32 tile, faces layout would be the following:
 * --------------------
 * Face 0    | Face 1
 * --------------------
 * Face 2    | Face 3
 * --------------------
 * For SCALAR broadcast -> first datum of SrcB tile (datum[0] of SrcB face0)
 * will be used for all the datums of the eltwise binary operation. Result = SrcA [+,-,*] datum[0] of SrcB register
 *
 * For ROW broadcast -> first row of SrcB tile (datums[0:16] of SrcB face0 and face1)
 * will be used broadcasted to the rest of the rows of srcB register.
 * Result face 0 = face 0 SrcA [+,-,*] datums[0:16] of face 0 SrcB register
 * Result face 1 = face 1 SrcA [+,-,*] datums[0:16] of face 1 SrcB register
 * Result face 2 = face 2 SrcA [+,-,*] datums[0:16] of face 0 SrcB register
 * Result face 3 = face 3 SrcA [+,-,*] datums[0:16] of face 1 SrcB register
 *
 ** For COL broadcast -> first column of SrcB tile (datums[0, 16, 32, 48, ...240] of SrcB face0 and face2)
 * will be used broadcasted to the rest of the columns of srcB register.
 * Result face 0 = face 0 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 0 SrcB register
 * Result face 1 = face 1 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 0 SrcB register
 * Result face 2 = face 2 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 2 SrcB register
 * Result face 3 = face 3 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 2 SrcB register
 *
 * @tparam ELTWISE_BINARY_TYPE: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: Sets the broadcast type (must not be NONE for this op), values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, used by ELWMUL only, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param src_a_format: Effective SrcA register format.
 * @param src_b_format: Effective SrcB register format.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 * @param acc_to_dest: When true, accumulate into dest even at LoFi. HiFi partial products still accumulate; without this flag the first phase overwrites.
 * @note On the unpack thread, pair with @ref _llk_unpack_binary_broadcast_operands_init_ (T0) with matching BROADCAST_TYPE; on the pack thread, pair with
 *       @ref _llk_pack_init_ (T2).
 * @note @ref _llk_math_eltwise_binary_broadcast_ runs the configured op with matching template args.
 * @note Pass the source register formats: for ELWMUL, init lowers the fidelity to the highest one they can use and skips phases they
 *       cannot use. Run init again whenever either format changes.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape& tensor_shape, bool acc_to_dest = false)
{
    // Row LoFi/HiFi2 reads the shape through a copy (0.8 % slower kernel without it); Column HiFi3/HiFi4 keeps the reference (up to 1.5 % slower with one).
    constexpr bool ROW_FALLBACK =
        BROADCAST_TYPE == BroadcastType::ROW && (MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || MATH_FIDELITY_TYPE == ckernel::MathFidelity::HiFi2);
    const TensorShape shape_copy = tensor_shape;
    const TensorShape& shape     = ROW_FALLBACK ? shape_copy : tensor_shape;
    LLK_ASSERT(shape.total_num_faces() != NUM_FACES || shape.face_r_dim == MAX_FACE_R_DIM, "Eltwise binary broadcast four-face tiles require 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_broadcast_init_", shape);
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");
    const auto fidelity = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    if (broadcast_column_pairs_selected<BROADCAST_TYPE, MATH_FIDELITY_TYPE>(fidelity, shape))
    {
        _llk_math_eltwise_binary_broadcast_face_pairs_<ELTWISE_BINARY_TYPE, BroadcastType::COL, 2>(fidelity, acc_to_dest);
    }
    else if (broadcast_tiny_pairs_selected<BROADCAST_TYPE, MATH_FIDELITY_TYPE>(fidelity, shape))
    {
        if constexpr (BROADCAST_TYPE == BroadcastType::COL || BROADCAST_TYPE == BroadcastType::ROW)
        {
            _llk_math_eltwise_binary_broadcast_face_pairs_<ELTWISE_BINARY_TYPE, BROADCAST_TYPE, 1>(fidelity, acc_to_dest);
        }
    }
    else if (broadcast_row_pairs_selected<BROADCAST_TYPE, MATH_FIDELITY_TYPE>(fidelity, shape))
    {
        _llk_math_eltwise_binary_broadcast_face_pairs_<ELTWISE_BINARY_TYPE, BroadcastType::ROW, 2>(fidelity, acc_to_dest);
    }
    else
    {
        // The address mods depend on the shape only through the phase-major gate.
        const TensorShape& phase_major_shape = broadcast_phase_major_shape<ELTWISE_BINARY_TYPE, BROADCAST_TYPE, MATH_FIDELITY_TYPE>(shape);
        _llk_math_eltwise_binary_broadcast_addrmod_<ELTWISE_BINARY_TYPE, BROADCAST_TYPE, MATH_FIDELITY_TYPE>(fidelity, phase_major_shape);
        _llk_math_eltwise_binary_broadcast_mop_config_<ELTWISE_BINARY_TYPE, BROADCAST_TYPE, MATH_FIDELITY_TYPE>(
            fidelity, shape, acc_to_dest, phase_major_shape);
    }

    // Each dest tile uses its total face rows, but takes at least one full face.
    _set_tile_shape_idx_gpr_(find_max(FACE_R_DIM, shape.face_r_dim * shape.total_num_faces()));

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform an elementwise binary broadcast operation where Output = SrcA [+, -, *] SrcB.
 *
 * SrcB either has row, col or scalar datums broadcasted to the rest of the tile before elementwise operation.
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in destination register.
 *
 * @param tile_idx: Tile index into the destination register. If dest reg in 16-bit mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in
 * full mode. If dest reg in 32-bit mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @note Call @ref _llk_math_eltwise_binary_broadcast_init_ with matching template args before this function.
 */
inline void _llk_math_eltwise_binary_broadcast_(const std::uint32_t tile_idx)
{
    _set_dst_write_addr_by_rows_(tile_idx);

    // Run MOP
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

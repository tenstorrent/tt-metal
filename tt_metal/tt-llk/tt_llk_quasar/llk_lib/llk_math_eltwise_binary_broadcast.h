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
 * The scalar schedule steps FPU row groups over the whole tile, so for a HiFi multiply it takes the tile as 16-row faces of its padded rows
 * (@ref padded_tile_rows): two tiny faces, one row group each, are one 16-row face, and a tile of 16-row faces keeps its face count. One tiny face does not
 * fill a 16-row face: its shape has 0 faces, which the scalar gate rejects, so that tile runs the per-face fallback. Every other broadcast keeps the tile
 * shape.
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
        return make_tensor_shape(MAX_FACE_R_DIM, MAX_FACE_C_DIM, 1 /*num_faces_r_dim*/, padded_tile_rows(tensor_shape) / MAX_FACE_R_DIM /*num_faces_c_dim*/);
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
 * The unpacker's per-face L1 path states the same rule as unpack_row_one_post when it counts its SrcB posts, and the fuser as _srcb_posts_per_tile in
 * unpack_ab.py; the three must agree.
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
 * @param phase_major_shape: The shape the phase-major gate and schedule see; must be @ref broadcast_phase_major_shape of tensor_shape, and the same shape
 * @ref _llk_math_eltwise_binary_broadcast_addrmod_ got, so both gates take the same schedule
 * @note Run after @ref _llk_math_eltwise_binary_broadcast_addrmod_ with the same template arguments: the phase-major schedule uses the address mods it
 * programs.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_mop_config_(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, bool acc_to_dest, const TensorShape& phase_major_shape)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");
    if constexpr (
        BROADCAST_TYPE == BroadcastType::SCALAR && ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi)
    {
        [[maybe_unused]] const TensorShape expected_shape = broadcast_phase_major_shape<ELTWISE_BINARY_TYPE, BROADCAST_TYPE, MATH_FIDELITY_TYPE>(tensor_shape);
        LLK_ASSERT(phase_major_shape == expected_shape, "The phase-major shape must be the one broadcast_phase_major_shape derives from the tile shape");
    }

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
 * @param phase_major_shape: The shape the phase-major gate sees, from @ref broadcast_phase_major_shape of the operand tile (not the operand tile itself); the
 * same shape @ref _llk_math_eltwise_binary_broadcast_mop_config_ gets
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_addrmod_(const MathFidelitySchedule fidelity, const TensorShape& phase_major_shape)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");

    if (_llk_math_eltwise_binary_phase_major_selected_<
            ELTWISE_BINARY_TYPE,
            BROADCAST_TYPE,
            EltwiseBinaryReuseDestType::NONE,
            MATH_FIDELITY_TYPE,
            false /*ENABLE_DIRECT_INDEXING*/>(fidelity, phase_major_shape, false /*acc_to_dest*/))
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
        if (broadcast_row_one_post<BROADCAST_TYPE>(phase_major_shape))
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
 * @brief Compile-time part of the face pair pass gates: a column or row broadcast above LoFi with 16-row faces of two row groups. Every other build keeps
 * its schedule.
 *
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 */
template <BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
constexpr bool broadcast_face_pairs_possible()
{
    return (BROADCAST_TYPE == BroadcastType::COL || BROADCAST_TYPE == BroadcastType::ROW) &&
           MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi && MAX_FACE_R_DIM == 2 * ELTWISE_MATH_ROWS;
}

/**
 * @brief True when a column or row broadcast tile runs @ref _llk_math_eltwise_binary_broadcast_face_pairs_: three or more fidelity phases after the source
 * formats (two for a row broadcast and a HiFi2 column broadcast), four faces of 16 rows, and two row groups per face. The 16-row check is the one the
 * face-local phase-major gate makes (@ref _llk_math_eltwise_binary_phase_major_selected_), so the pass takes only tiles that schedule takes. Column
 * broadcast passes the two faces of a face row, row broadcast the two faces of a face column.
 *
 * @tparam BROADCAST_TYPE: Sets the broadcast type, values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity
 * @param fidelity: Resolved source-format phase schedule.
 * @param tensor_shape: Face grid and face row/column dimensions for the operand tile
 */
template <BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline bool broadcast_face_pairs_selected(const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    if constexpr (!broadcast_face_pairs_possible<BROADCAST_TYPE, MATH_FIDELITY_TYPE>())
    {
        return false;
    }
    else
    {
        // Row takes the pass from two phases: on HiFi2 four-face row tiles it is 0.3 to 2.1 cy/tile faster than face-local, as its last phase reads the
        // repeat posts.
        constexpr std::uint8_t min_phases = BROADCAST_TYPE == BroadcastType::ROW || MATH_FIDELITY_TYPE == ckernel::MathFidelity::HiFi2 ? 2 : 3;
        return fidelity.phase_count >= min_phases && tensor_shape.total_num_faces() == NUM_FACES && tensor_shape.face_r_dim == MAX_FACE_R_DIM;
    }
}

/**
 * @brief True when a column broadcast tile of two faces side by side that fit one row group each, or a row broadcast tile of the same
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
    if constexpr (!broadcast_face_pairs_possible<BROADCAST_TYPE, MATH_FIDELITY_TYPE>())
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
 * @brief The replay slots of phase 0 of the face pair pass, the last one stepping to the next phase. TTI encodings must be immediates, so the accumulate bit
 * is a template argument.
 *
 * With two row groups per face (GROUPS 2) the second row group releases the SrcB post of the first face, and the rest of the pass reads the second post (a row
 * pass reads it without a release between its faces). With one row group per face (GROUPS 1) both faces of phase 0 read the first post; a column pass
 * releases it with the last instruction of phase 0, and a row pass keeps its single post until the tile end releases it.
 *
 * @tparam BROADCAST_TYPE: COL or ROW
 * @tparam GROUPS: Row groups per face, 1 or 2
 * @tparam ACC: The accumulate bit of phase 0 (1 with acc_to_dest)
 * @tparam LATE_SWITCH: The pass releases the first post later (@ref face_pairs_late_switch_slot), so the switching slot of a four-face column pass does not
 * release
 */
template <BroadcastType BROADCAST_TYPE, std::uint32_t GROUPS, std::uint32_t ACC, bool LATE_SWITCH>
inline void face_pairs_phase0_slots()
{
    constexpr std::uint32_t BCAST  = BROADCAST_TYPE == BroadcastType::ROW ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_COL;
    constexpr std::uint32_t SWITCH = (BROADCAST_TYPE == BroadcastType::ROW || LATE_SWITCH) ? p_elwise::CLR_NONE : p_elwise::CLR_SRCB_VLD;
    if constexpr (GROUPS == 2)
    {
        TTI_ELWMUL(p_elwise::CLR_NONE, ACC /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
        TTI_ELWMUL(SWITCH, ACC /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
        TTI_ELWMUL(p_elwise::CLR_NONE, ACC /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
        TTI_ELWMUL(p_elwise::CLR_NONE, ACC /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
    }
    else
    {
        constexpr std::uint32_t PHASE0_END = BROADCAST_TYPE == BroadcastType::ROW ? p_elwise::CLR_NONE : p_elwise::CLR_SRCB_VLD;
        TTI_ELWMUL(p_elwise::CLR_NONE, ACC /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
        TTI_ELWMUL(PHASE0_END, ACC /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
    }
}

/**
 * @brief The replay slots of a later phase of the face pair pass, without its last row group (the MOP issues that one with the phase step).
 *
 * @tparam BROADCAST_TYPE: COL or ROW
 * @tparam GROUPS: Row groups per face, 1 or 2
 */
template <BroadcastType BROADCAST_TYPE, std::uint32_t GROUPS>
inline void face_pairs_later_phase_slots()
{
    constexpr std::uint32_t BCAST = BROADCAST_TYPE == BroadcastType::ROW ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_COL;
    if constexpr (GROUPS == 2)
    {
        TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
    }
    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
    if constexpr (GROUPS == 2)
    {
        TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
    }
}

/**
 * @brief The extra replay slot of a pass with LATE_SWITCH: the last instruction of phase 1, which releases the first SrcB post and steps to the next phase.
 */
inline void face_pairs_late_switch_slot()
{
    TTI_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, p_elwise::SRCB_BCAST_COL, ADDR_MOD_3, 0 /*dst*/);
}

/// Replay slots of the end of a four-face row pass tile: the last row group of pass A, then the three row groups and the last one of pass B.
/// load_replay_buf does not check this against the instructions @ref row_pass_tile_end_slots emits.
constexpr std::uint32_t ROW_PASS_TILE_END_LEN = 5;

/**
 * @brief The replay slots of the end of a four-face row pass tile, after the three later-phase slots: the rest of the last phase of both passes. The last row
 * group of pass A releases the third SrcB post and steps to pass B, the last of pass B releases the fourth post and SrcA.
 */
inline void row_pass_tile_end_slots()
{
    constexpr std::uint32_t BCAST = p_elwise::SRCB_BCAST_ROW;
    TTI_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_5, 0 /*dst*/);
    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
    TTI_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/);
}

/// Replay slots of phase 0 of the four-face row pass.
constexpr std::uint32_t ROW_PASS_PHASE0_SLOTS = 4;
/// Replay slots of a later phase of the four-face row pass, one fewer than phase 0: the instruction after them issues the last row group.
constexpr std::uint32_t ROW_PASS_LATER_PHASE_SLOTS = ROW_PASS_PHASE0_SLOTS - 1;
/// Replay slots of the last phase of both passes: the later-phase slots and the tile end.
constexpr std::uint32_t ROW_PASS_LAST_PHASE_LEN = ROW_PASS_LATER_PHASE_SLOTS + ROW_PASS_TILE_END_LEN;
/// First replay slot of the last phase, which execute replays after the MOP.
constexpr std::uint32_t ROW_PASS_LAST_PHASE_SLOT = broadcast_replay_base<ROW_PASS_PHASE0_SLOTS + ROW_PASS_LAST_PHASE_LEN>() + ROW_PASS_PHASE0_SLOTS;

/// Whether the last init on this Neo programmed the four-face row pass, whose last phase execute replays after the MOP. Init decides it from the source
/// formats and the tile shape and every broadcast init writes it. Execute only reads it: it has no template or shape arguments to assert it against.
/// Declared like @ref eltwise_binary_reuse_move_free.
#ifdef ENV_LLK_INFRA
static bool eltwise_binary_broadcast_row_last_phase = false;
#else
inline thread_local bool eltwise_binary_broadcast_row_last_phase = false;
#endif

/**
 * @brief Sets up addrmods and mop config for a broadcast multiply above LoFi that runs two faces that broadcast the same source face in one pass, see
 * @ref broadcast_face_pairs_selected and @ref broadcast_tiny_pairs_selected.
 *
 * Math runs a pass phase-major over its 2 * GROUPS row groups, so a dependent phase issues 2 * GROUPS instructions behind its producer. The unpacker posts
 * each SrcB face once per face. Column broadcast passes the two faces of a face row: both posts hold the same source face, so phase 0 releases the first
 * post after the row groups of the first face (the last instruction of phase 0 when GROUPS is 1) and the pass reads the second post from then on. With
 * LATE_SWITCH (a four-face column pass at four phases, which is HiFi4 with both source formats wide) the release comes with the last instruction of phase 1
 * instead, so the second post has two phases to land. At three phases the release comes with phase 0, which is faster than phase 1 for Float32-output tiles
 * with acc_to_dest False. A four-face row broadcast passes the two faces of a face column (0 and 2 on the first post, 1 and 3 on the second); the last
 * phase of each pass runs after them on the last two posts, which repeat the first two (execute replays it, see @ref
 * eltwise_binary_broadcast_row_last_phase). A row tile of two tiny faces (GROUPS 1) holds both faces in one post, one row group apart, and the pass steps SrcB
 * from face 0 to face 1.
 *
 * The pass records its replay body at the top of replay bank 0 (@ref broadcast_replay_base): GROUPS 1 (column, and the tiny row pass) slots 28 to 30, column
 * GROUPS 2 slots 24 to 30 (8 slots, 23 to 30, with LATE_SWITCH), four-face row slots 19 to 30 (4 for phase 0, 3 for a later phase, @ref
 * ROW_PASS_TILE_END_LEN for the end of the tile). An SFPU op that records a body into those slots and the pass overwrite each other: gcd (slots 0 to 28)
 * overlaps every pass, lcm (0 to 27) every pass but the GROUPS 1 ones, and a body that ends below slot 19 (tanh, gelu, mac, the quant family 0 to 18, ...)
 * overlaps none of them. A flow that runs such an op and this multiply with one init each loses whichever recorded first: run the init of the one that ran
 * first again before its next use (the lcm init has the same note).
 *
 * Only ELWMUL has a fidelity above LoFi (init static_asserts it), so the gate that reaches this function is false for ELWADD and ELWSUB.
 *
 * @tparam BROADCAST_TYPE: COL or ROW. The gates select no other broadcast type, which would take the column sequence here.
 * @tparam GROUPS: Row groups per face: 2 for a four-face tile, 1 for two faces side by side that fit one row group each
 * @tparam FPU_ROWS: Rows one FPU instruction covers; the pass is built for the 8-row FPU and does nothing for another value (it is never taken there)
 * @tparam LATE_SWITCH: Release the first SrcB post with the last instruction of phase 1 instead of after phase 0's first face; only for a four-face column
 * pass (GROUPS 2) at four phases
 * @param fidelity: Resolved source-format phase schedule with phase_count > 1 (four phases with LATE_SWITCH).
 * @param acc_to_dest: When true, the first phase accumulates into dest as well.
 */
template <BroadcastType BROADCAST_TYPE, std::uint32_t GROUPS, std::uint32_t FPU_ROWS = ELTWISE_MATH_ROWS, bool LATE_SWITCH = false>
TT_ALWAYS_INLINE void _llk_math_eltwise_binary_broadcast_face_pairs_(const MathFidelitySchedule fidelity, const bool acc_to_dest)
{
    static_assert(GROUPS == 1 || GROUPS == 2, "A face spans one or two row groups");
    static_assert(!LATE_SWITCH || (BROADCAST_TYPE == BroadcastType::COL && GROUPS == 2), "The late switch is for the four-face column pass");
    LLK_ASSERT(!LATE_SWITCH || fidelity.phase_count == 4, "The late switch needs four fidelity phases");
    // The pass spans the two row groups of a face of the 8-row FPU. A four-row build never takes it (the selectors are false at compile time there) but still
    // compiles this function, so its instantiation is empty.
    if constexpr (MAX_FACE_R_DIM == 2 * FPU_ROWS)
    {
        constexpr bool ROW_PASS             = BROADCAST_TYPE == BroadcastType::ROW;
        constexpr bool ROW_FOUR_FACE        = ROW_PASS && GROUPS == 2;
        constexpr bool ROW_ONE_POST         = ROW_PASS && GROUPS == 1;
        constexpr std::uint32_t BCAST       = ROW_PASS ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_COL;
        constexpr std::uint32_t PASS_GROUPS = 2 * GROUPS;
        // A four-face row pass has one post per face column and skips the face between the two faces of its face column; a row tile of two tiny faces has
        // both faces in one post.
        constexpr std::uint32_t face_gap  = ROW_FOUR_FACE ? MAX_FACE_R_DIM : 0;
        constexpr std::uint32_t srcb_step = ROW_PASS ? 0 : FPU_ROWS;
        // Back to the first row group of the pass: two's complement, val() masks the increment to the field width.
        constexpr std::uint32_t rewind = (PASS_GROUPS - 1) * FPU_ROWS + face_gap;
        // From the last row group of a pass to the first of the next pass.
        constexpr std::uint32_t pass_step = (ROW_FOUR_FACE ? 1 : 2) * GROUPS * FPU_ROWS - rewind;

        addr_mod_t {.srca = {.incr = FPU_ROWS}, .srcb = {.incr = srcb_step}, .dest = {.incr = FPU_ROWS}, .fidelity = {.incr = 0, .clr = 0}}.set(ADDR_MOD_0);
        // Second face of the pass: SrcB back to the start of the face, or on to the second face of the one post.
        if constexpr (ROW_ONE_POST)
        {
            addr_mod_t {.srca = {.incr = FPU_ROWS}, .srcb = {.incr = MAX_FPU_ROWS}, .dest = {.incr = FPU_ROWS}, .fidelity = {.incr = 0, .clr = 0}}.set(
                ADDR_MOD_1);
        }
        else
        {
            addr_mod_t {
                .srca     = {.incr = FPU_ROWS + face_gap},
                .srcb     = {.clr = 1},
                .dest     = {.incr = FPU_ROWS + face_gap},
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
        if constexpr (ROW_FOUR_FACE)
        {
            // _llk_math_sub_bcast_cols_reuse_custom_ also sets ADDR_MOD_5: a flow that runs it between this init and the multiply runs this init again.
            // End of pass B of the MOP: back to row 0, next phase.
            addr_mod_t {
                .srca     = {.incr = static_cast<std::uint8_t>(-(rewind + GROUPS * FPU_ROWS))},
                .srcb     = {.clr = 1},
                .dest     = {.incr = static_cast<std::uint16_t>(-(rewind + GROUPS * FPU_ROWS))},
                .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
                .set(ADDR_MOD_4);
            // End of pass A of the last phase: on to pass B, same phase.
            addr_mod_t {
                .srca     = {.incr = static_cast<std::uint8_t>(pass_step)},
                .srcb     = {.clr = 1},
                .dest     = {.incr = static_cast<std::uint16_t>(pass_step)},
                .fidelity = {.incr = 0, .clr = 0}}
                .set(ADDR_MOD_5);
        }

        // PASS_GROUPS slots hold phase 0, one fewer the steps of a later phase, then for a row pass the end of the tile and with LATE_SWITCH the switching
        // last instruction of phase 1.
        constexpr std::uint32_t PHASE0_SLOTS      = PASS_GROUPS;
        constexpr std::uint32_t LATER_PHASE_SLOTS = PASS_GROUPS - 1;
        constexpr std::uint32_t TILE_END_SLOTS    = ROW_FOUR_FACE ? ROW_PASS_TILE_END_LEN : 0;
        constexpr std::uint32_t LATE_SLOTS        = LATE_SWITCH ? 1 : 0;
        constexpr std::uint32_t REPLAY_LEN        = PHASE0_SLOTS + LATER_PHASE_SLOTS + TILE_END_SLOTS + LATE_SLOTS;
        constexpr std::uint32_t REPLAY_BASE       = broadcast_replay_base<REPLAY_LEN>();
        static_assert(
            !ROW_FOUR_FACE || (REPLAY_BASE + PHASE0_SLOTS == ROW_PASS_LAST_PHASE_SLOT && LATER_PHASE_SLOTS + TILE_END_SLOTS == ROW_PASS_LAST_PHASE_LEN),
            "Execute replays the last phase of the four-face row pass from the slots init records");
        load_replay_buf<REPLAY_BASE, REPLAY_LEN>(
            [acc_to_dest]
            {
                if (acc_to_dest)
                {
                    face_pairs_phase0_slots<BROADCAST_TYPE, GROUPS, 1 /*ACC*/, LATE_SWITCH>();
                }
                else
                {
                    face_pairs_phase0_slots<BROADCAST_TYPE, GROUPS, 0 /*ACC*/, LATE_SWITCH>();
                }
                face_pairs_later_phase_slots<BROADCAST_TYPE, GROUPS>();
                if constexpr (ROW_FOUR_FACE)
                {
                    row_pass_tile_end_slots();
                }
                if constexpr (LATE_SWITCH)
                {
                    face_pairs_late_switch_slot();
                }
            });
        if constexpr (ROW_FOUR_FACE)
        {
            // The MOP runs phases 0 to P-2 of pass A on the first post and of pass B on the second; execute replays the last phase of A on the third post and
            // of B on the fourth. At two phases the MOP runs phase 0 alone: it replays the first three row groups and issues the fourth itself, as the
            // instruction that releases the post.
            const bool two               = fidelity.phase_count == 2;
            const std::uint32_t acc_last = (two && !acc_to_dest) ? 0 : 1;
            // At two phases op1 is a NOP, so the loop is one op (the three-argument constructor sets op1 the same way).
            ckernel_template round1(
                GROUPS /*outer loop: passes, as many as the row groups per face*/,
                two ? 1 : fidelity.phase_count - 2 /*inner loop: later phases of round 1*/,
                two ? TT_OP_ELWMUL(p_elwise::CLR_NONE, acc_last /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/)
                    : TT_OP_REPLAY(
                          REPLAY_BASE + PHASE0_SLOTS /*start_idx*/,
                          LATER_PHASE_SLOTS /*len*/,
                          0 /*last*/,
                          0 /*set_mutex*/,
                          0 /*execute_while_loading*/,
                          0 /*load_mode*/),
                two ? TT_OP_NOP : TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/));
            round1.set_start_op(TT_OP_REPLAY(
                REPLAY_BASE /*start_idx*/,
                two ? PHASE0_SLOTS - 1 : PHASE0_SLOTS /*len*/,
                0 /*last*/,
                0 /*set_mutex*/,
                0 /*execute_while_loading*/,
                0 /*load_mode*/));
            round1.set_last_inner_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, acc_last /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            round1.set_last_outer_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, acc_last /*en_dst_acc*/, BCAST, ADDR_MOD_4, 0 /*dst*/));
            round1.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            ckernel_template temp(
                GROUPS /*outer loop: passes, as many as the row groups per face*/,
                fidelity.phase_count - (LATE_SWITCH ? 2 : 1) /*inner loop: later phases*/,
                TT_OP_REPLAY(
                    REPLAY_BASE + PHASE0_SLOTS /*start_idx*/,
                    LATER_PHASE_SLOTS /*len*/,
                    0 /*last*/,
                    0 /*set_mutex*/,
                    0 /*execute_while_loading*/,
                    0 /*load_mode*/),
                TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/));
            // With LATE_SWITCH the start op also replays phase 1 and its switching last instruction.
            temp.set_start_op(TT_OP_REPLAY(
                REPLAY_BASE /*start_idx*/,
                LATE_SWITCH ? PHASE0_SLOTS + LATER_PHASE_SLOTS + LATE_SLOTS : PHASE0_SLOTS /*len*/,
                0 /*last*/,
                0 /*set_mutex*/,
                0 /*execute_while_loading*/,
                0 /*load_mode*/));
            temp.set_last_inner_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.set_last_outer_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }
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
 * @note A four-face row multiply from two fidelity phases records its last phase for execute to replay after the MOP and sets
 *       @ref eltwise_binary_broadcast_row_last_phase; every other config clears it.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape& tensor_shape, bool acc_to_dest = false)
{
    // Row LoFi/HiFi2 reads the shape through a copy: the kernel is slower without it. Column reads it through the reference: a copy stops the compiler
    // inlining its HiFi3/HiFi4 init.
    constexpr bool ROW_FALLBACK =
        BROADCAST_TYPE == BroadcastType::ROW && (MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || MATH_FIDELITY_TYPE == ckernel::MathFidelity::HiFi2);
    const TensorShape shape_copy = tensor_shape;
    const TensorShape& shape     = ROW_FALLBACK ? shape_copy : tensor_shape;
    LLK_ASSERT(shape.total_num_faces() != NUM_FACES || shape.face_r_dim == MAX_FACE_R_DIM, "Eltwise binary broadcast four-face tiles require 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_broadcast_init_", shape);
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");
    const auto fidelity   = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    const bool face_pairs = broadcast_face_pairs_selected<BROADCAST_TYPE, MATH_FIDELITY_TYPE>(fidelity, tensor_shape);

    eltwise_binary_broadcast_row_last_phase = BROADCAST_TYPE == BroadcastType::ROW && face_pairs;
    if (face_pairs)
    {
        _llk_math_eltwise_binary_broadcast_face_pairs_<
            BROADCAST_TYPE,
            2 /*GROUPS*/,
            ELTWISE_MATH_ROWS /*FPU_ROWS*/,
            BROADCAST_TYPE == BroadcastType::COL && MATH_FIDELITY_TYPE == ckernel::MathFidelity::HiFi4 /*LATE_SWITCH*/>(fidelity, acc_to_dest);
    }
    else if (broadcast_tiny_pairs_selected<BROADCAST_TYPE, MATH_FIDELITY_TYPE>(fidelity, shape))
    {
        if constexpr (BROADCAST_TYPE == BroadcastType::COL || BROADCAST_TYPE == BroadcastType::ROW)
        {
            _llk_math_eltwise_binary_broadcast_face_pairs_<BROADCAST_TYPE, 1 /*GROUPS*/>(fidelity, acc_to_dest);
        }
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
 * @note After a four-face row multiply init from two fidelity phases, this function replays the last phase after the MOP
 *       (@ref eltwise_binary_broadcast_row_last_phase).
 */
inline void _llk_math_eltwise_binary_broadcast_(const std::uint32_t tile_idx)
{
    _set_dst_write_addr_by_rows_(tile_idx);

    // Run MOP
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    if (eltwise_binary_broadcast_row_last_phase)
    {
        TTI_REPLAY(ROW_PASS_LAST_PHASE_SLOT, ROW_PASS_LAST_PHASE_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
    }

    // Reset all counters
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

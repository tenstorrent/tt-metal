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
 * @brief Program the address mods of a broadcast tile.
 *
 * ADDR_MOD_0 steps a row group. Row by row, ADDR_MOD_1 ends the face, ADDR_MOD_2 starts the next column-broadcast face and ADDR_MOD_3 steps the fidelity
 * phase on the same rows. With phases_outer, ADDR_MOD_3 steps the fidelity phase back at the start of the pass, ADDR_MOD_2 ends the face and ADDR_MOD_1
 * moves to the second face of a column pair.
 *
 * @tparam BROADCAST_TYPE: values = <COL/ROW/SCALAR>
 * @param fidelity: Source-format phase schedule
 * @param phases_outer: Run each fidelity phase over all row groups of a pass (the tile for SCALAR, a face otherwise) before the next phase
 * @param column_pairs: COL with phases_outer only: a pass covers the two faces of a face row
 */
template <BroadcastType BROADCAST_TYPE>
inline void _llk_math_eltwise_binary_broadcast_addrmod_(const MathFidelitySchedule fidelity, const bool phases_outer, const bool column_pairs)
{
    constexpr bool COL               = BROADCAST_TYPE == BroadcastType::COL;
    constexpr std::uint8_t SRCB_STEP = COL ? ELTWISE_MATH_ROWS : 0;
    const bool high_fidelity         = fidelity.phase_count > 1;

    addr_mod_t {
        .srca     = {.incr = ELTWISE_MATH_ROWS},
        .srcb     = {.incr = SRCB_STEP},
        .dest     = {.incr = ELTWISE_MATH_ROWS},
        .fidelity = {.incr = 0, .clr = high_fidelity && !phases_outer}}
        .set(ADDR_MOD_0);

    if (phases_outer)
    {
        if constexpr (BROADCAST_TYPE == BroadcastType::SCALAR)
        {
            addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
        }
        else
        {
            const std::uint32_t pass_start = ELTWISE_MATH_ROWS - (column_pairs ? 2 * MAX_FACE_R_DIM : MAX_FACE_R_DIM);
            addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 0}}.set(
                ADDR_MOD_1);
            addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.clr = COL}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = 1}}.set(
                ADDR_MOD_2);
            addr_mod_t {
                .srca     = {.incr = static_cast<std::uint8_t>(pass_start)},
                .srcb     = {.clr = COL},
                .dest     = {.incr = static_cast<std::uint16_t>(pass_start)},
                .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
                .set(ADDR_MOD_3);
        }
        return;
    }

    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);
    if constexpr (COL)
    {
        addr_mod_t {.srca = {.incr = ELTWISE_MATH_ROWS}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = high_fidelity}}
            .set(ADDR_MOD_2);
    }
    if (high_fidelity)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
    }
}

/**
 * @brief Program the MOP of a broadcast tile.
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: values = <COL/ROW/SCALAR>
 * @param fidelity: Source-format phase schedule
 * @param tensor_shape: Tile shape
 * @param acc_to_dest: Accumulate into dest
 * @param phases_outer: Same as @ref _llk_math_eltwise_binary_broadcast_addrmod_; ELWMUL only
 * @param column_pairs: Same as @ref _llk_math_eltwise_binary_broadcast_addrmod_; four 16-row faces and at least three phases only
 * @note High fidelity records into replay bank 0 below slot 31, at most slots 16 to 30.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE>
inline void _llk_math_eltwise_binary_broadcast_mop_config_(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, const bool acc_to_dest, const bool phases_outer, const bool column_pairs)
{
    constexpr std::uint32_t BCAST = BROADCAST_TYPE == BroadcastType::COL   ? p_elwise::SRCB_BCAST_COL
                                    : BROADCAST_TYPE == BroadcastType::ROW ? p_elwise::SRCB_BCAST_ROW
                                                                           : p_elwise::SRCB_BCAST_ALL;
    const bool high_fidelity      = fidelity.phase_count > 1;

    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL)
    {
        constexpr std::uint32_t step       = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
        constexpr std::uint32_t next_phase = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);

        if (column_pairs)
        {
            constexpr std::uint32_t PHASE0_LEN  = 4;
            constexpr std::uint32_t PHASE_LEN   = 3;
            constexpr std::uint32_t REPLAY_BASE = 31 - (PHASE0_LEN + PHASE_LEN);
            load_replay_buf<REPLAY_BASE, PHASE0_LEN + PHASE_LEN>(
                [acc_to_dest]
                {
                    TT_ELWMUL(p_elwise::CLR_NONE, acc_to_dest, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TT_ELWMUL(p_elwise::CLR_SRCB_VLD, acc_to_dest, BCAST, ADDR_MOD_1, 0 /*dst*/);
                    TT_ELWMUL(p_elwise::CLR_NONE, acc_to_dest, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TT_ELWMUL(p_elwise::CLR_NONE, acc_to_dest, BCAST, ADDR_MOD_3, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                });
            ckernel_template temp(
                2 /*outer loop: face rows*/,
                fidelity.phase_count - 1 /*inner loop*/,
                TT_OP_REPLAY(REPLAY_BASE + PHASE0_LEN, PHASE_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/),
                next_phase);
            temp.set_start_op(TT_OP_REPLAY(REPLAY_BASE, PHASE0_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/));
            temp.set_last_inner_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.set_last_outer_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }

        if (phases_outer && BROADCAST_TYPE == BroadcastType::SCALAR)
        {
            const std::uint32_t row_groups   = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
            constexpr std::uint32_t tile_end = TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);

            if (acc_to_dest)
            {
                ckernel_template temp(fidelity.phase_count /*outer loop*/, row_groups /*inner loop*/, step);
                temp.set_last_inner_loop_instr(next_phase);
                temp.set_last_outer_loop_instr(tile_end);
                temp.program_bank0_sw_cntl(instrn_buffer);
                return;
            }

            const std::uint32_t replay_base = 31 - (2 * row_groups - 1);
            const std::uint32_t replay_len  = fidelity.phase_count == 2 ? row_groups : 2 * row_groups - 1;
            load_replay_buf(
                replay_base,
                replay_len,
                false /*exec_while_loading*/,
                0 /*set_mutex*/,
                0 /*last*/,
                [row_groups, replay_len]
                {
                    for (std::uint32_t group = 1; group < row_groups; ++group)
                    {
                        TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    }
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
                    for (std::uint32_t slot = row_groups; slot < replay_len; ++slot)
                    {
                        TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    }
                });

            ckernel_template temp =
                fidelity.phase_count == 2
                    ? ckernel_template(1 /*outer loop*/, row_groups /*inner loop*/, step)
                    : ckernel_template(
                          1 /*outer loop*/,
                          fidelity.phase_count - 1 /*inner loop*/,
                          TT_OP_REPLAY(replay_base + row_groups, row_groups - 1, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/),
                          next_phase);
            temp.set_start_op(TT_OP_REPLAY(replay_base, row_groups, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/));
            temp.set_last_inner_loop_instr(tile_end);
            temp.set_last_outer_loop_instr(tile_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }

        if (phases_outer)
        {
            ckernel_template temp(tensor_shape.total_num_faces() /*outer loop*/, fidelity.phase_count /*inner loop*/, step, next_phase);
            if (!acc_to_dest)
            {
                constexpr std::uint32_t REPLAY_LEN  = 2;
                constexpr std::uint32_t REPLAY_BASE = 31 - REPLAY_LEN;
                load_replay_buf<REPLAY_BASE, REPLAY_LEN>(
                    []
                    {
                        TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                        TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
                    });
                temp.set_start_op(TT_OP_REPLAY(REPLAY_BASE, REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/));
                temp.set_inner_loop_len(fidelity.phase_count - 1);
            }
            temp.set_last_inner_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.set_last_outer_loop_instr(TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
    }

    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    const std::uint32_t row_groups = padded_face_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
    const std::uint8_t EN_DST_ACC  = high_fidelity || acc_to_dest;
    const std::uint32_t next_rows  = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_0>(EN_DST_ACC);

    const std::uint32_t replay_len      = fidelity.phase_count - 1;
    constexpr std::uint32_t REPLAY_BASE = 31 - 3;
    LLK_ASSERT(replay_len <= 3, "The high-fidelity broadcast replay is at most three slots");
    if (high_fidelity)
    {
        load_replay_buf(
            REPLAY_BASE,
            replay_len,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [replay_len, acc_to_dest]
            {
                TT_ELWMUL(p_elwise::CLR_NONE, acc_to_dest, BCAST, ADDR_MOD_3, 0 /*dst*/);
                for (std::uint32_t phase = 1; phase < replay_len; ++phase)
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
                }
            });
    }

    ckernel_template temp = high_fidelity ? ckernel_template(
                                                num_faces,
                                                row_groups,
                                                TT_OP_REPLAY(REPLAY_BASE, replay_len, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/),
                                                next_rows)
                                          : ckernel_template(num_faces, row_groups, next_rows);
    if constexpr (BROADCAST_TYPE != BroadcastType::SCALAR)
    {
        constexpr std::uint8_t FACE_END_ADDR_MOD = BROADCAST_TYPE == BroadcastType::COL ? ADDR_MOD_2 : ADDR_MOD_0;
        temp.set_last_inner_loop_instr(eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCB_VLD, BCAST, FACE_END_ADDR_MOD>(EN_DST_ACC));
    }
    temp.set_last_outer_loop_instr(eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, BCAST, ADDR_MOD_1>(EN_DST_ACC));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initialize the FPU for Output = SrcA [+, -, *] SrcB with SrcB broadcast.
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
 * For COL broadcast -> first column of SrcB tile (datums[0, 16, 32, 48, ...240] of SrcB face0 and face2)
 * will be used broadcasted to the rest of the columns of srcB register.
 * Result face 0 = face 0 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 0 SrcB register
 * Result face 1 = face 1 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 0 SrcB register
 * Result face 2 = face 2 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 2 SrcB register
 * Result face 3 = face 3 SrcA [+,-,*] datums[0, 16, 32, 48, ...240] of face 2 SrcB register
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: values = <COL/ROW/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: ELWMUL only, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param src_a_format: SrcA register format
 * @param src_b_format: SrcB register format
 * @param tensor_shape: Tile shape
 * @param acc_to_dest: Accumulate into dest
 * @note Pair with @ref _llk_unpack_binary_broadcast_operands_init_ with matching BROADCAST_TYPE on T0, and @ref _llk_pack_init_ on T2.
 * @note Run init again whenever either source format changes: ELWMUL skips the fidelity phases the formats cannot use.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape& tensor_shape, const bool acc_to_dest = false)
{
    static_assert(BROADCAST_TYPE != BroadcastType::NONE, "Broadcast type cannot be NONE for this operation");
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");
    LLK_ASSERT(
        tensor_shape.total_num_faces() != NUM_FACES || tensor_shape.face_r_dim == MAX_FACE_R_DIM,
        "Eltwise binary broadcast four-face tiles require 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_broadcast_init_", tensor_shape);

    const auto fidelity           = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    const std::uint32_t tile_rows = padded_tile_rows(tensor_shape);
    const bool phases_outer       = ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi &&
                              MAX_FACE_R_DIM == 2 * ELTWISE_MATH_ROWS && fidelity.phase_count > 1 &&
                              (BROADCAST_TYPE == BroadcastType::SCALAR ? tile_rows >= MAX_FACE_R_DIM : tensor_shape.face_r_dim == MAX_FACE_R_DIM);
    const bool column_pairs = BROADCAST_TYPE == BroadcastType::COL && phases_outer && fidelity.phase_count > 2 && tensor_shape.total_num_faces() == NUM_FACES;

    _llk_math_eltwise_binary_broadcast_addrmod_<BROADCAST_TYPE>(fidelity, phases_outer, column_pairs);
    _llk_math_eltwise_binary_broadcast_mop_config_<ELTWISE_BINARY_TYPE, BROADCAST_TYPE>(fidelity, tensor_shape, acc_to_dest, phases_outer, column_pairs);
    _set_tile_shape_idx_gpr_(tile_rows);
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Run Output = SrcA [+, -, *] SrcB with SrcB broadcast on one tile.
 *
 * @param tile_idx: Destination tile index
 * @note Call @ref _llk_math_eltwise_binary_broadcast_init_ first.
 */
inline void _llk_math_eltwise_binary_broadcast_(const std::uint32_t tile_idx)
{
    _set_dst_write_addr_by_rows_(tile_idx);
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

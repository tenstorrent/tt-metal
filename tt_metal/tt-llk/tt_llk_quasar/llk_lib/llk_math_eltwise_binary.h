// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

/**
 * @brief Encoded ELWADD/ELWSUB/ELWMUL instruction word.
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam CLR_SRC: Source-clear mode
 * @tparam SRCB_BROADCAST_TYPE: SrcB broadcast mode
 * @tparam ADDR_MOD: Address-mod slot
 * @param EN_DST_ACC: Accumulate into dest
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, std::uint8_t CLR_SRC, std::uint8_t SRCB_BROADCAST_TYPE, std::uint8_t ADDR_MOD>
inline std::uint32_t eltwise_binary_func(std::uint8_t EN_DST_ACC)
{
    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
    {
        return TT_OP_ELWADD(CLR_SRC, EN_DST_ACC, SRCB_BROADCAST_TYPE, ADDR_MOD, 0);
    }
    else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
    {
        return TT_OP_ELWSUB(CLR_SRC, EN_DST_ACC, SRCB_BROADCAST_TYPE, ADDR_MOD, 0);
    }
    else
    {
        return TT_OP_ELWMUL(CLR_SRC, EN_DST_ACC, SRCB_BROADCAST_TYPE, ADDR_MOD, 0);
    }
}

/**
 * @brief Program the address mods of a two-operand tile.
 *
 * ADDR_MOD_0 steps a row group, ADDR_MOD_1 ends the tile, ADDR_MOD_2 steps the fidelity phase on the same rows, and ADDR_MOD_3 steps the fidelity phase
 * back at the start of the tile.
 *
 * @param fidelity: Source-format phase schedule
 * @param tile_rows: Padded dest rows of the tile
 * @param phases_outer: Run each fidelity phase over all row groups before the next phase
 */
inline void _llk_math_eltwise_binary_addrmod_(const MathFidelitySchedule fidelity, const std::uint32_t tile_rows, const bool phases_outer)
{
    const bool high_fidelity       = fidelity.phase_count > 1;
    const std::uint16_t tile_start = static_cast<std::uint16_t>(ELTWISE_MATH_ROWS - tile_rows);

    addr_mod_t {
        .srca     = {.incr = ELTWISE_MATH_ROWS},
        .srcb     = {.incr = ELTWISE_MATH_ROWS},
        .dest     = {.incr = ELTWISE_MATH_ROWS},
        .fidelity = {.incr = 0, .clr = high_fidelity && !phases_outer}}
        .set(ADDR_MOD_0);
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = tile_start}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);
    if (phases_outer)
    {
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = tile_start}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(
            ADDR_MOD_3);
    }
    else if (high_fidelity)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
    }
}

/**
 * @brief Program the MOP of a two-operand tile.
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @param fidelity: Source-format phase schedule
 * @param tile_rows: Padded dest rows of the tile
 * @param acc_to_dest: Accumulate into dest
 * @param phases_outer: Same as @ref _llk_math_eltwise_binary_addrmod_. ELWMUL over 2, 4 or 8 row groups only; records replay slots 32 - 2 * groups to 30.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE>
inline void _llk_math_eltwise_binary_mop_config_(
    const MathFidelitySchedule fidelity, const std::uint32_t tile_rows, const bool acc_to_dest, const bool phases_outer)
{
    const std::uint32_t row_groups = tile_rows >> rows_log2(ELTWISE_MATH_ROWS);
    LLK_ASSERT(row_groups > 0, "Eltwise binary must consume at least one group of rows");
    const bool high_fidelity = fidelity.phase_count > 1;

    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL)
    {
        if (phases_outer)
        {
            constexpr std::uint32_t BCAST      = p_elwise::SRCB_NO_BCAST;
            constexpr std::uint32_t step       = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
            constexpr std::uint32_t next_phase = TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
            constexpr std::uint32_t tile_end   = TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);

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
    }

    const std::uint8_t EN_DST_ACC = acc_to_dest || high_fidelity;
    const std::uint32_t same_rows = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(EN_DST_ACC);
    const std::uint32_t next_rows = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);
    const std::uint32_t tile_end  = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1>(EN_DST_ACC);
    ckernel_template temp(row_groups /*outer loop*/, fidelity.phase_count /*inner loop*/, high_fidelity ? same_rows : next_rows);
    temp.set_last_inner_loop_instr(next_rows);
    temp.set_last_outer_loop_instr(tile_end);
    if (high_fidelity && !acc_to_dest)
    {
        temp.set_start_op(eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(0 /*EN_DST_ACC*/));
        temp.set_inner_loop_len(fidelity.phase_count - 1);
    }
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Program the address mods of a tile with one operand in dest.
 *
 * The slots of @ref _llk_math_eltwise_binary_addrmod_ over one face, except that ADDR_MOD_1 moves on to the next face, ADDR_MOD_2 also steps the
 * fidelity phase back at the start of the face, and ADDR_MOD_3 belongs to the dest-to-source move.
 *
 * @param fidelity: Source-format phase schedule
 * @param phases_outer: Run each fidelity phase over both row groups of a face before the next phase
 */
inline void _llk_math_eltwise_binary_reuse_dest_addrmod_(const MathFidelitySchedule fidelity, const bool phases_outer)
{
    const bool high_fidelity           = fidelity.phase_count > 1;
    constexpr std::uint32_t FACE_START = ELTWISE_MATH_ROWS - MAX_FACE_R_DIM;

    addr_mod_t {
        .srca     = {.incr = ELTWISE_MATH_ROWS},
        .srcb     = {.incr = ELTWISE_MATH_ROWS},
        .dest     = {.incr = ELTWISE_MATH_ROWS},
        .fidelity = {.incr = 0, .clr = high_fidelity && !phases_outer}}
        .set(ADDR_MOD_0);
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = ELTWISE_MATH_ROWS}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);
    if (phases_outer)
    {
        addr_mod_t {
            .srca     = {.incr = static_cast<std::uint8_t>(FACE_START)},
            .srcb     = {.incr = static_cast<std::uint8_t>(FACE_START)},
            .dest     = {.incr = static_cast<std::uint16_t>(FACE_START)},
            .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
            .set(ADDR_MOD_2);
    }
    else if (high_fidelity)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
    }
    addr_mod_t {}.set(ADDR_MOD_3);
}

/**
 * @brief Program the MOP of a tile with one operand in dest: one face per run, or the whole tile for REUSE_MOVE_FREE.
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam REUSE_MOVE_FREE: Same as @ref _llk_math_eltwise_binary_init_
 * @param fidelity: Source-format phase schedule
 * @param tensor_shape: Tile shape
 * @param acc_to_dest: Accumulate into dest
 * @param phases_outer: Same as @ref _llk_math_eltwise_binary_reuse_dest_addrmod_. ELWMUL with 16-row faces and no acc_to_dest only; records replay slots
 *        29 and 30.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, bool REUSE_MOVE_FREE>
inline void _llk_math_eltwise_binary_reuse_dest_mop_config_(
    const MathFidelitySchedule fidelity, const ckernel::TensorShape& tensor_shape, const bool acc_to_dest, const bool phases_outer)
{
    const std::uint32_t row_groups = padded_face_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
    LLK_ASSERT(row_groups > 0, "Eltwise binary must consume at least one group of rows");
    const bool high_fidelity = fidelity.phase_count > 1;

    if constexpr (REUSE_MOVE_FREE)
    {
        LLK_ASSERT(!acc_to_dest, "Eltwise binary move-free reuse has no acc_to_dest form");
        const std::uint32_t step     = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(1 /*EN_DST_ACC*/);
        const std::uint32_t face_end = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1>(1 /*EN_DST_ACC*/);
        ckernel_template temp(tensor_shape.total_num_faces() /*outer loop*/, row_groups /*inner loop*/, step);
        temp.set_last_inner_loop_instr(face_end);
        temp.set_last_outer_loop_instr(face_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL)
    {
        if (phases_outer)
        {
            constexpr std::uint32_t BCAST       = p_elwise::SRCB_NO_BCAST;
            constexpr std::uint32_t REPLAY_LEN  = 2;
            constexpr std::uint32_t REPLAY_BASE = 31 - REPLAY_LEN;
            load_replay_buf<REPLAY_BASE, REPLAY_LEN>(
                []
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/);
                });

            constexpr std::uint32_t face_end = TT_OP_ELWMUL(p_elwise::CLR_SRCAB_VLD, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_1, 0 /*dst*/);
            ckernel_template temp(
                1 /*outer loop*/,
                fidelity.phase_count - 1 /*inner loop*/,
                TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/),
                TT_OP_ELWMUL(p_elwise::CLR_NONE, 1 /*en_dst_acc*/, BCAST, ADDR_MOD_2, 0 /*dst*/));
            temp.set_start_op(TT_OP_REPLAY(REPLAY_BASE, REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load_mode*/));
            temp.set_last_inner_loop_instr(face_end);
            temp.set_last_outer_loop_instr(face_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
    }

    const std::uint8_t EN_DST_ACC = acc_to_dest || high_fidelity;
    const std::uint32_t same_rows = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(EN_DST_ACC);
    const std::uint32_t next_rows = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_0>(EN_DST_ACC);
    const std::uint32_t face_end  = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, p_elwise::SRCB_NO_BCAST, ADDR_MOD_1>(EN_DST_ACC);
    ckernel_template temp(row_groups /*outer loop*/, fidelity.phase_count /*inner loop*/, high_fidelity ? same_rows : next_rows);
    temp.set_last_inner_loop_instr(next_rows);
    temp.set_last_outer_loop_instr(face_end);
    if (high_fidelity && !acc_to_dest)
    {
        temp.set_start_op(eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2>(0 /*EN_DST_ACC*/));
        temp.set_inner_loop_len(fidelity.phase_count - 1);
    }
    temp.program_bank0_sw_cntl(instrn_buffer);
}

/**
 * @brief Initialize the FPU for Output = SrcA [+, -, *] SrcB.
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam MATH_FIDELITY_TYPE: ELWMUL only, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam reuse_dest: values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam REUSE_MOVE_FREE: Accumulate SrcB into Dest without the Dest->SrcA move. ELWADD/ELWSUB with DEST_TO_SRCA and a 16-bit Dest only.
 * @param src_a_format: SrcA register format, @ref dest_src_format when copied from dest
 * @param src_b_format: SrcB register format, @ref dest_src_format when copied from dest
 * @param tensor_shape: Tile shape
 * @param acc_to_dest: Accumulate into dest
 * @note Pair with @ref _llk_unpack_binary_operands_init_ (reuse_dest NONE) or @ref _llk_unpack_unary_operand_init_ (dest reuse, which zeroes SrcA for
 *       REUSE_MOVE_FREE) on T0, and @ref _llk_pack_init_ on T2.
 * @note HiFi ELWMUL records into replay bank 0 below slot 31: run after any SFPU init that records there (dequant, lcm, gcd).
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool REUSE_MOVE_FREE                  = false>
inline void _llk_math_eltwise_binary_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const ckernel::TensorShape& tensor_shape, const bool acc_to_dest = false)
{
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");
    static_assert(
        !REUSE_MOVE_FREE || (reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA &&
                             (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)),
        "Move-free dest reuse is ELWADD/ELWSUB with DEST_TO_SRCA only");
    LLK_ASSERT(tensor_shape.total_num_faces() != NUM_FACES || tensor_shape.face_r_dim == MAX_FACE_R_DIM, "Eltwise binary four-face tiles require 16-row faces");
    LLK_ASSERT(
        reuse_dest == EltwiseBinaryReuseDestType::NONE || tensor_shape.total_num_faces() != 1 || tensor_shape.face_r_dim == MAX_FACE_R_DIM,
        "Eltwise binary destination reuse requires 16-row faces for single-face tiles");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_init_", tensor_shape);

    const auto fidelity           = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    constexpr bool HIFI_MUL       = ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL && MATH_FIDELITY_TYPE != ckernel::MathFidelity::LoFi;
    const std::uint32_t tile_rows = padded_tile_rows(tensor_shape);
    _set_tile_shape_idx_gpr_(tile_rows);

    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        const std::uint32_t row_groups = tile_rows >> rows_log2(ELTWISE_MATH_ROWS);
        const bool phases_outer        = HIFI_MUL && fidelity.phase_count > 1 && row_groups >= 2 && row_groups <= 8;
        _llk_math_eltwise_binary_addrmod_(fidelity, tile_rows, phases_outer);
        _llk_math_eltwise_binary_mop_config_<ELTWISE_BINARY_TYPE>(fidelity, tile_rows, acc_to_dest, phases_outer);
    }
    else
    {
        const bool phases_outer =
            HIFI_MUL && MAX_FACE_R_DIM == 2 * ELTWISE_MATH_ROWS && fidelity.phase_count > 1 && tensor_shape.face_r_dim == MAX_FACE_R_DIM && !acc_to_dest;
        _llk_math_eltwise_binary_reuse_dest_addrmod_(fidelity, phases_outer);
        _llk_math_eltwise_binary_reuse_dest_mop_config_<ELTWISE_BINARY_TYPE, REUSE_MOVE_FREE>(fidelity, tensor_shape, acc_to_dest, phases_outer);
    }

    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Run Output = SrcA [+, -, *] SrcB on one tile.
 *
 * @tparam ELTWISE_BINARY_TYPE: values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam MATH_FIDELITY_TYPE: values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam reuse_dest: values = <NONE/DEST_TO_SRCA/DEST_TO_SRCB>
 * @tparam REUSE_MOVE_FREE: Same as @ref _llk_math_eltwise_binary_init_
 * @param tile_idx: Destination tile index
 * @param tensor_shape: Tile shape
 * @note Call @ref _llk_math_eltwise_binary_init_ with matching arguments first; nothing checks that they match.
 */
template <
    EltwiseBinaryType ELTWISE_BINARY_TYPE,
    ckernel::MathFidelity MATH_FIDELITY_TYPE,
    EltwiseBinaryReuseDestType reuse_dest = EltwiseBinaryReuseDestType::NONE,
    bool REUSE_MOVE_FREE                  = false>
inline void _llk_math_eltwise_binary_(const std::uint32_t tile_idx, const ckernel::TensorShape& tensor_shape)
{
    if constexpr (reuse_dest == EltwiseBinaryReuseDestType::NONE)
    {
        _llk_stall_cfg_on_<p_stall::MATH>();
        _set_dst_write_addr_by_rows_(tile_idx);
        TTI_SETRWC(0, 0, 0, p_setrwc::SET_D);
        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        _set_dst_write_addr_by_rows_(tile_idx);
        if constexpr (REUSE_MOVE_FREE)
        {
            ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            const std::uint32_t face_rows = padded_face_rows(tensor_shape);
            for (std::uint32_t face = 0; face < tensor_shape.total_num_faces(); face++)
            {
                eltwise_binary_reuse_dest_as_src<reuse_dest>(face_rows);
                ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            }
        }
        _reset_counters_<p_setrwc::SET_ABD_F>();
    }
}

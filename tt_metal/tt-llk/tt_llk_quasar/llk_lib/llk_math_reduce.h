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

template <PoolType POOL_TYPE, std::uint8_t CLR_SRC, std::uint8_t POOL_SIZE, std::uint8_t ADDR_MOD, std::uint8_t MAX_POOL_IDX_EN, std::uint8_t DST_ADDR>
__attribute__((always_inline)) inline void tti_pool_instr_func()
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

constexpr std::uint32_t _reduce_dest_face_rows_(const TensorShape& tensor_shape)
{
    return std::max<std::uint32_t>(tensor_shape.face_r_dim, MAX_FPU_ROWS);
}

template <ReduceDim REDUCE_DIMENSION, bool DENSE_TILES>
constexpr std::uint32_t _reduce_tile_row_stride_(const TensorShape& tensor_shape)
{
    return DENSE_TILES ? (FACE_R_DIM * (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW ? tensor_shape.num_faces_r_dim : 1u)) : padded_tile_rows(tensor_shape);
}



// ============================================================================
// 1. REDUCE_ROW SUM / AVG (MVMUL; data in SrcB, transposed scaler in SrcA)
// ============================================================================

template <bool DENSE_TILES>
inline void _llk_math_reduce_row_sum_full_tile_(
    const MathFidelitySchedule fidelity)
{
    // Full 32x32 tile in a single SrcB bank: f0=[0,8], f1=[16,24], f2=[32,40], f3=[48,56].
    // Two passes over face pairs (f0+f2 with CR=0, then f1+f3 with CR=16) walk all fidelity phases
    // so two writes to the same 8-row Dest slice are separated by 4 MVMULs (maximum possible for
    // 4 distinct Dest targets). Final MVMUL clears both SrcA and SrcB inline.
    constexpr std::uint32_t dest_row_pitch = DENSE_TILES ? FACE_R_DIM : 2 * FACE_R_DIM;
    constexpr std::uint32_t row_groups     = REDUCE_ROW_GROUPS;
    constexpr std::uint32_t stride_to_f2   = 2 * FACE_R_DIM - (row_groups - 1) * ELTWISE_MATH_ROWS; // 24 on 8-row FPU

    addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_0);
    addr_mod_t {.srcb = {.incr = static_cast<std::uint16_t>(stride_to_f2)}}.set(ADDR_MOD_1);
    addr_mod_t {.srcb = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_2);
    addr_mod_t {.srcb = {.incr = FACE_R_DIM, .clr = 0, .cr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(0u)}, .fidelity = {.clr = 1}}.set(ADDR_MOD_4);

    constexpr std::uint32_t phase_len = 2 * row_groups;
    const auto emit_phase             = [](const std::uint8_t last_clr, const std::uint8_t last_am)
    {
        for (std::uint32_t r = 0; r < row_groups; ++r)
        {
            const std::uint8_t am = (r + 1 < row_groups) ? ADDR_MOD_0 : ADDR_MOD_1;
            TT_MVMUL(p_setrwc::CLR_NONE, 0, am, r * ELTWISE_MATH_ROWS);
        }
        for (std::uint32_t r = 0; r < row_groups; ++r)
        {
            const bool is_last    = (r + 1 == row_groups);
            const std::uint8_t am = is_last ? last_am : ADDR_MOD_0;
            const std::uint8_t cl = is_last ? last_clr : p_setrwc::CLR_NONE;
            TT_MVMUL(cl, 0, am, dest_row_pitch + r * ELTWISE_MATH_ROWS);
        }
    };

    if (fidelity.phase_count == 1)
    {
        load_replay_buf(
            0 /*start_idx*/,
            2 * phase_len /*len*/,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [&]
            {
                emit_phase(p_setrwc::CLR_NONE, ADDR_MOD_3);
                emit_phase(p_setrwc::CLR_AB, ADDR_MOD_4);
            });
        ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, 2 * phase_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        load_replay_buf(
            0 /*start_idx*/,
            3 * phase_len /*len*/,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [&]
            {
                emit_phase(p_setrwc::CLR_NONE, ADDR_MOD_2); // mid phase (returns to CR=0 or CR=16)
                emit_phase(p_setrwc::CLR_NONE, ADDR_MOD_3); // last phase of pass 1 (CR: 0 -> 16)
                emit_phase(p_setrwc::CLR_AB, ADDR_MOD_4);   // last phase of pass 2 (CLR_AB + done)
            });
        const std::uint32_t mid_phase   = TT_OP_REPLAY(0 /*start_idx*/, phase_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/);
        const std::uint32_t pass1_end   = TT_OP_REPLAY(phase_len /*start_idx*/, phase_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/);
        const std::uint32_t pass2_end   = TT_OP_REPLAY(2 * phase_len /*start_idx*/, phase_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/);
        ckernel_template temp(2u /*outer loop: passes*/, fidelity.phase_count, mid_phase);
        temp.set_last_inner_loop_instr(pass1_end);
        temp.set_last_outer_loop_instr(pass2_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

template <bool DENSE_TILES>
inline void _llk_math_reduce_row_sum_partial_(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    const std::uint32_t dest_row_pitch = DENSE_TILES ? FACE_R_DIM : _reduce_dest_face_rows_(tensor_shape) * tensor_shape.num_faces_c_dim;
    const std::uint32_t row_groups     = std::max<std::uint32_t>(tensor_shape.face_r_dim / ELTWISE_MATH_ROWS, 1u);
    const std::uint32_t num_faces      = tensor_shape.total_num_faces();
    const bool wait_srcb               = (tensor_shape.face_r_dim < MAX_FACE_R_DIM);

    addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_0);
    addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_1);
    addr_mod_t {.srcb = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(0u)}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);

    const std::uint32_t face_len = fidelity.phase_count * row_groups + (wait_srcb ? 1u : 0u);
    const std::uint32_t total    = num_faces * face_len;

    load_replay_buf(
        0 /*start_idx*/,
        total /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [&]
        {
            for (std::uint32_t f = 0; f < num_faces; ++f)
            {
                const std::uint32_t fr_idx = f / tensor_shape.num_faces_c_dim;
                const std::uint32_t dst_b  = fr_idx * dest_row_pitch;
                const bool is_last_face    = (f + 1 == num_faces);
                if (wait_srcb)
                {
                    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::MATH, p_stall::SRCB_VLD);
                }
                for (std::uint32_t phase = 1; phase <= fidelity.phase_count; ++phase)
                {
                    for (std::uint32_t r = 0; r < row_groups; ++r)
                    {
                        const std::uint32_t row = r * ELTWISE_MATH_ROWS;
                        if (r + 1 < row_groups)
                        {
                            TT_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, dst_b + row);
                        }
                        else if (phase < fidelity.phase_count)
                        {
                            TT_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, dst_b + row);
                        }
                        else if (is_last_face)
                        {
                            TT_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, dst_b + row);
                        }
                        else
                        {
                            TT_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_2, dst_b + row);
                        }
                    }
                }
            }
        });

    ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, total /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

// ============================================================================
// 2. REDUCE_ROW MAX (GMPOOL + batched MOVD2B + ELWADDDI copy-back)
// ============================================================================

template <bool DENSE_TILES>
inline void _llk_math_reduce_row_max_full_tile_()
{
    // Single SrcA bank [f0=0, f1=16, f2=32, f3=48]: pool f0, f2, f1, f3 (alternating Dest row 0 and
    // face_row1_dst), zero SrcA, batch all 4 MOVD2Bs (face-row 0 -> SrcB[32..47], face-row 1 -> SrcB[48..63]),
    // then batch all ELWADDDI copy-backs using direct DST offsets and CLR_AB on the final ELWADDDI.
    constexpr std::uint32_t face_row1_dst = DENSE_TILES ? FACE_R_DIM : 2 * FACE_R_DIM;
    constexpr std::uint32_t srcb_fr0      = p_movd2b::SRC_ROW32_OFFSET;              // 32
    constexpr std::uint32_t srcb_fr1      = p_movd2b::SRC_ROW32_OFFSET + FACE_R_DIM; // 48

    addr_mod_t {}.set(ADDR_MOD_0);
    addr_mod_t {.srca = {.incr = 2 * FACE_R_DIM}}.set(ADDR_MOD_1);                       // f0(0)->f2(32), f1(16)->f3(48)
    addr_mod_t {.srca = {.incr = FACE_R_DIM, .clr = 0, .cr = 1}}.set(ADDR_MOD_2);        // f2(32)->f1(16) via CR=0+16
    addr_mod_t {.srca = {.clr = 1}}.set(ADDR_MOD_3);                                     // f3(48)->0
    addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_4);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(face_row1_dst - (REDUCE_ROW_GROUPS - 1) * ELTWISE_MATH_ROWS)}}.set(ADDR_MOD_5);
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(0u), .clr = 0, .cr = 1}}.set(ADDR_MOD_6);

    constexpr std::uint32_t window_len = 4 /*GMPOOL*/ + 1 /*ZEROSRC*/ + 4 /*MOVD2B*/ + 2 * REDUCE_ROW_GROUPS /*ELWADDDI*/;
    load_replay_buf(
        0 /*start_idx*/,
        window_len /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        []
        {
            TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0);
            TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, face_row1_dst);
            TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, 0);
            TTI_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, face_row1_dst);

            TTI_ZEROSRC(0, 0, 0, 0, p_zerosrc::READ_BANK, p_zerosrc::CURR_BANK, p_zerosrc::CLR_A);

            TTI_MOVD2B(0, srcb_fr0, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, 0);
            TTI_MOVD2B(0, srcb_fr0, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 0 /*transpose*/, 0);
            TTI_MOVD2B(0, srcb_fr1, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, face_row1_dst);
            TTI_MOVD2B(0, srcb_fr1, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 0 /*transpose*/, face_row1_dst);

            for (std::uint32_t r = 0; r < REDUCE_ROW_GROUPS; ++r)
            {
                const std::uint8_t am = (r + 1 < REDUCE_ROW_GROUPS) ? ADDR_MOD_4 : ADDR_MOD_5;
                TT_ELWADDDI(p_elwise::CLR_NONE, 0, srcb_fr0 >> 2, 0, am, 0);
            }
            for (std::uint32_t r = 0; r < REDUCE_ROW_GROUPS; ++r)
            {
                if (r + 1 < REDUCE_ROW_GROUPS)
                {
                    TT_ELWADDDI(p_elwise::CLR_NONE, 0, srcb_fr1 >> 2, 0, ADDR_MOD_4, 0);
                }
                else
                {
                    TT_ELWADDDI(p_elwise::CLR_SRCAB_VLD, 0, srcb_fr1 >> 2, 0, ADDR_MOD_6, 0);
                }
            }
        });

    ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, window_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

template <bool DENSE_TILES>
inline void _llk_math_reduce_row_max_partial_(const TensorShape& tensor_shape)
{
    const std::uint32_t num_faces      = tensor_shape.total_num_faces();
    if (tensor_shape.face_r_dim == 1u && tensor_shape.num_faces_r_dim == 1u)
    {
        // 1-row tile (e.g. 1x32): after transposed unpack, row 0 sits in col 0 of SrcA, so GMPOOL
        // writes the exact scalar row max directly at Dest[0, col 0] with no transpose copy-back.
        addr_mod_t {}.set(ADDR_MOD_0);
        addr_mod_t {.dest = {.incr = static_cast<std::uint16_t>(0u)}}.set(ADDR_MOD_6);
        load_replay_buf(
            0 /*start_idx*/,
            num_faces /*len*/,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [&]
            {
                for (std::uint32_t f = 0; f < num_faces; ++f)
                {
                    const bool is_last    = (f + 1 == num_faces);
                    const std::uint8_t cl = is_last ? (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD) : p_gpool::CLR_SRCA_VLD;
                    const std::uint8_t am = is_last ? ADDR_MOD_6 : ADDR_MOD_0;
                    TT_GMPOOL(cl, p_gpool::DIM_16X16, am, p_gpool::INDEX_DIS, 0);
                }
            });
        ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, num_faces /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }
    const std::uint32_t num_fr         = tensor_shape.num_faces_r_dim;
    const std::uint32_t num_fc         = tensor_shape.num_faces_c_dim;
    const std::uint32_t row_groups     = std::max<std::uint32_t>(tensor_shape.face_r_dim / ELTWISE_MATH_ROWS, 1u);
    const std::uint32_t dest_row_pitch = DENSE_TILES ? FACE_R_DIM : _reduce_dest_face_rows_(tensor_shape) * num_fc;
    constexpr std::uint32_t srcb_fr0   = p_movd2b::SRC_ROW32_OFFSET;
    constexpr std::uint32_t srcb_fr1   = p_movd2b::SRC_ROW32_OFFSET + FACE_R_DIM;

    addr_mod_t {}.set(ADDR_MOD_0);
    addr_mod_t {.srcb = {.incr = ELTWISE_MATH_ROWS}, .dest = {.incr = ELTWISE_MATH_ROWS}}.set(ADDR_MOD_4);
    addr_mod_t {.srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(dest_row_pitch - (row_groups - 1) * ELTWISE_MATH_ROWS)}}.set(ADDR_MOD_5);
    addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(0u), .clr = 0, .cr = 1}}.set(ADDR_MOD_6);

    const std::uint32_t window_len = num_faces + 1 /*ZEROSRC*/ + 2 * num_fr /*MOVD2B*/ + num_fr * row_groups /*ELWADDDI*/;
    load_replay_buf(
        0 /*start_idx*/,
        window_len /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [&]
        {
            for (std::uint32_t f = 0; f < num_faces; ++f)
            {
                const std::uint32_t dst_b = (f / num_fc) * dest_row_pitch;
                const std::uint8_t cl     = (f + 1 < num_faces) ? p_gpool::CLR_SRCA_VLD : p_gpool::CLR_NONE;
                TT_GMPOOL(cl, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, dst_b);
            }
            TTI_ZEROSRC(0, 0, 0, 0, p_zerosrc::READ_BANK, p_zerosrc::CURR_BANK, p_zerosrc::CLR_A);

            // Batch MOVD2B pairs across all face rows (1 or 2) into SrcB[32..47] and SrcB[48..63].
            for (std::uint32_t fr = 0; fr < num_fr; ++fr)
            {
                const std::uint32_t srow  = (fr == 0) ? srcb_fr0 : srcb_fr1;
                const std::uint32_t dst_b = fr * dest_row_pitch;
                TT_MOVD2B(0, srow, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, dst_b);
                TT_MOVD2B(0, srow, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 0 /*transpose*/, dst_b);
            }

            // Batch ELWADDDI copy-backs; final instruction clears SrcA+SrcB inline and optionally advances Dest.
            for (std::uint32_t fr = 0; fr < num_fr; ++fr)
            {
                const std::uint32_t srow = (fr == 0) ? srcb_fr0 : srcb_fr1;
                const bool is_last_fr    = (fr + 1 == num_fr);
                for (std::uint32_t r = 0; r < row_groups; ++r)
                {
                    const bool is_last_rg = (r + 1 == row_groups);
                    if (is_last_fr && is_last_rg)
                    {
                        TT_ELWADDDI(p_elwise::CLR_SRCAB_VLD, 0, srow >> 2, 0, ADDR_MOD_6, 0);
                    }
                    else
                    {
                        const std::uint8_t am = is_last_rg ? ADDR_MOD_5 : ADDR_MOD_4;
                        TT_ELWADDDI(p_elwise::CLR_NONE, 0, srow >> 2, 0, am, 0);
                    }
                }
            }
        });

    ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, window_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

// ============================================================================
// 3. REDUCE_COL SUM / AVG / MAX (GAPOOL / GMPOOL; data in SrcA, scaler in SrcB)
// ============================================================================

template <PoolType POOL_TYPE, bool DENSE_TILES>
inline void _llk_math_reduce_col_full_tile_(
    const MathFidelitySchedule fidelity)
{
    // Full 32x32 tile in a single SrcA bank [f0=0, f1=16, f2=32, f3=48]:
    // Pass 1 walks f0 (dst=0) and f1 (dst=dest_face_incr) through all phases (CR=0);
    // Pass 2 walks f2 (dst=0) and f3 (dst=dest_face_incr) through all phases (CR=32).
    // Alternating dst=0 and dst=dest_face_incr maximizes RAW separation while preserving exact accumulation order.
    constexpr std::uint8_t dest_face_incr = DENSE_TILES ? MAX_FPU_ROWS : FACE_R_DIM;

    addr_mod_t {.srca = {.incr = FACE_R_DIM}}.set(ADDR_MOD_0);                                                    // f0->f1, f2->f3
    addr_mod_t {.srca = {.incr = 0, .clr = 0, .cr = 1}, .fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_1); // next phase (CR=0 or 32)
    addr_mod_t {.srca = {.incr = 2 * FACE_R_DIM, .clr = 0, .cr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);     // end pass 1 (CR: 0 -> 32)
    addr_mod_t {.srca = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(0u)}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);

    if (fidelity.phase_count == 1)
    {
        load_replay_buf(
            0 /*start_idx*/,
            4 /*len*/,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            []
            {
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, dest_face_incr>();
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
                tti_pool_instr_func<POOL_TYPE, (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD), p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, dest_face_incr>();
            });
        ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, 4 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        load_replay_buf(
            0 /*start_idx*/,
            6 /*len*/,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            []
            {
                // Slots 0..1: mid phase
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, dest_face_incr>();
                // Slots 2..3: pass 1 end (CR 0 -> 32)
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, dest_face_incr>();
                // Slots 4..5: pass 2 end (CLR_AB + done)
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
                tti_pool_instr_func<POOL_TYPE, (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD), p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, dest_face_incr>();
            });
        const std::uint32_t mid_phase = TT_OP_REPLAY(0 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/);
        const std::uint32_t pass1_end = TT_OP_REPLAY(2 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/);
        const std::uint32_t pass2_end = TT_OP_REPLAY(4 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/);
        ckernel_template temp(2u /*outer loop: passes*/, fidelity.phase_count, mid_phase);
        temp.set_last_inner_loop_instr(pass1_end);
        temp.set_last_outer_loop_instr(pass2_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

template <PoolType POOL_TYPE, bool DENSE_TILES>
inline void _llk_math_reduce_col_full_tile_2x_()
{
    // Full 32x32 MxFp4_2x tile unpacked into one SrcA bank: rows 0..15 hold f0 (lo) + f2 (hi) and
    // rows 16..31 hold f1 (lo) + f3 (hi). Each 2x GAPOOL reduces 32 rows (2 faces) in one instruction,
    // so the entire 32x32 tile finishes in 2 GAPOOLs (single LoFi phase) with inline SrcA/SrcB clear.
    constexpr std::uint8_t dest_face_incr = DENSE_TILES ? MAX_FPU_ROWS : FACE_R_DIM;

    addr_mod_t {.srca = {.incr = FACE_R_DIM}}.set(ADDR_MOD_0);
    addr_mod_t {.srca = {.clr = 1}, .dest = {.incr = static_cast<std::uint16_t>(0u)}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);

    load_replay_buf(
        0 /*start_idx*/,
        2 /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        []
        {
            tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, 0>();
            tti_pool_instr_func<POOL_TYPE, (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD), p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, dest_face_incr>();
        });
    ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, 2 /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

template <PoolType POOL_TYPE, bool DENSE_TILES>
inline void _llk_math_reduce_col_partial_(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape)
{
    const std::uint32_t num_faces      = tensor_shape.total_num_faces();
    const std::uint32_t num_fc         = tensor_shape.num_faces_c_dim;
    const std::uint32_t dest_face_incr = (DENSE_TILES || tensor_shape.face_r_dim < (FACE_R_DIM >> 1)) ? MAX_FPU_ROWS : tensor_shape.face_r_dim;

    addr_mod_t {.fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_0);
    addr_mod_t {.fidelity = {.clr = 1}}.set(ADDR_MOD_1);
    addr_mod_t {.dest = {.incr = static_cast<std::uint16_t>(0u)}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);

    const std::uint32_t total = num_faces * fidelity.phase_count;
    load_replay_buf(
        0 /*start_idx*/,
        total /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [&]
        {
            for (std::uint32_t f = 0; f < num_faces; ++f)
            {
                const std::uint32_t dst_b = (f % num_fc) * dest_face_incr;
                const bool is_last_face   = (f + 1 == num_faces);
                for (std::uint32_t p = 1; p <= fidelity.phase_count; ++p)
                {
                    const bool is_last_p = (p == fidelity.phase_count);
                    const std::uint8_t cl = !is_last_p ? p_gpool::CLR_NONE : (is_last_face ? (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD) : p_gpool::CLR_SRCA_VLD);
                    const std::uint8_t am = !is_last_p ? ADDR_MOD_0 : (is_last_face ? ADDR_MOD_2 : ADDR_MOD_1);
                    if constexpr (POOL_TYPE == PoolType::MAX)
                    {
                        TT_GMPOOL(cl, p_gpool::DIM_16X16, am, p_gpool::INDEX_DIS, dst_b);
                    }
                    else
                    {
                        TT_GAPOOL(cl, p_gpool::DIM_16X16, am, p_gpool::INDEX_DIS, dst_b);
                    }
                }
            }
        });

    ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, total /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

// ============================================================================
// 4. REDUCE_SCALAR SUM / AVG / MAX
// ============================================================================

template <PoolType POOL_TYPE, bool EN_32BIT_DEST, bool DENSE_TILES>
inline void _llk_math_reduce_scalar_config_(
    const MathFidelitySchedule fidelity,
    const MathFidelitySchedule final_fidelity,
    const TensorShape& tensor_shape,
    const bool single_bank)
{
    const std::uint32_t num_faces              = tensor_shape.total_num_faces();
    const std::uint32_t NUM_FIDELITY_PHASES    = fidelity.phase_count - 1;
    const std::uint32_t FINAL_FIDELITY_PHASES  = final_fidelity.phase_count - 1;
    constexpr std::uint32_t scratch_dst_addr   = MAX_FPU_ROWS;
    constexpr std::uint32_t b2a_moves          = FACE_R_DIM / ELTWISE_MATH_ROWS;

    // GAPOOL/GMPOOL support 3-bit AddrMod (0..7); keep final-pool fidelity increment in ADDR_MOD_4
    // so source pools (ADDR_MOD_1) and final pools never alias distinct fidelity increments.
    addr_mod_t {.srca = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_0);
    addr_mod_t {.fidelity = {.incr = fidelity.phase_increment}}.set(ADDR_MOD_1);
    addr_mod_t {.srca = {.incr = FACE_R_DIM}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);
    addr_mod_t {
        .srca     = {.clr = 1},
        .dest     = {.incr = static_cast<std::uint16_t>(0u), .clr = static_cast<std::uint8_t>(1u)},
        .fidelity = {.clr = 1},
    }
        .set(ADDR_MOD_3);
    addr_mod_t {.fidelity = {.incr = final_fidelity.phase_increment}}.set(ADDR_MOD_4);

    // Dual-scratch interleaved 32x32 scalar schedule (hides MOVD2B->MOVB2A latency) when it fits below the reserved last bank-0 replay slot (31, rewritten by SFPU bank-1 entry).
    // Non-dense only: scratch1 (row 16) overlaps the next tile when DENSE_TILES uses a 16-row tile stride.
    const std::uint32_t dual_len = 4u * fidelity.phase_count + 2u + 2u * b2a_moves + 2u + 2u * final_fidelity.phase_count;
    if (single_bank && !DENSE_TILES && dual_len < 32u)
    {
        constexpr std::uint32_t scratch0 = scratch_dst_addr;
        constexpr std::uint32_t scratch1 = scratch_dst_addr + MAX_FPU_ROWS;
        constexpr std::uint32_t srcb_s0  = p_movd2b::SRC_ROW32_OFFSET;
        constexpr std::uint32_t srcb_s1  = p_movd2b::SRC_ROW32_OFFSET + FACE_R_DIM;

        load_replay_buf(
            0 /*start_idx*/,
            dual_len /*len*/,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [&]
            {
                const auto pool = [](const std::uint32_t addr_mod, const std::uint32_t dst)
                {
                    if constexpr (POOL_TYPE == PoolType::MAX)
                    {
                        TT_GMPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, addr_mod, p_gpool::INDEX_DIS, dst);
                    }
                    else
                    {
                        TT_GAPOOL(p_gpool::CLR_NONE, p_gpool::DIM_16X16, addr_mod, p_gpool::INDEX_DIS, dst);
                    }
                };
                for (std::uint32_t face = 0; face < 4u; ++face)
                {
                    const std::uint32_t dst_row = (face < 2u) ? scratch0 : scratch1;
                    for (std::uint32_t p = 0; p < NUM_FIDELITY_PHASES; ++p)
                    {
                        pool(ADDR_MOD_1, dst_row);
                    }
                    pool((face == 3u) ? ADDR_MOD_0 : ADDR_MOD_2, dst_row);
                }
                TTI_MOVD2B(0 /*dest_32b_lo*/, srcb_s0, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, scratch0);
                TTI_MOVD2B(0 /*dest_32b_lo*/, srcb_s1, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, scratch1);
#pragma GCC unroll 4
                for (const auto row : fpu_row_offsets<FACE_R_DIM>())
                {
                    TTI_MOVB2A(p_movb2a::SRCA_ZERO_OFFSET + row, ADDR_MOD_0, FPU_MOV_ROWS, srcb_s0 + row);
                }
#pragma GCC unroll 4
                for (const auto row : fpu_row_offsets<FACE_R_DIM>())
                {
                    TTI_MOVB2A(p_movb2a::SRCA_ZERO_OFFSET + FACE_R_DIM + row, ADDR_MOD_0, FPU_MOV_ROWS, srcb_s1 + row);
                }
                // Issue scratch ZEROACCs after MOVB2As (which consume MOVD2B output) so ZEROACC cannot race MOVD2B.
                TTI_ZEROACC(p_zeroacc::CLR_SPECIFIC, EN_32BIT_DEST, 0 /*clear_zero_flags*/, ADDR_MOD_0, scratch0);
                TTI_ZEROACC(p_zeroacc::CLR_SPECIFIC, EN_32BIT_DEST, 0 /*clear_zero_flags*/, ADDR_MOD_0, scratch1);
                for (std::uint32_t p = 0; p < FINAL_FIDELITY_PHASES; ++p)
                {
                    tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_4, p_gpool::INDEX_DIS, 0>();
                }
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, 0>();
                for (std::uint32_t p = 0; p < FINAL_FIDELITY_PHASES; ++p)
                {
                    tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_4, p_gpool::INDEX_DIS, 0>();
                }
                tti_pool_instr_func<POOL_TYPE, (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD), p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0>();
            });
        ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, dual_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    const std::uint32_t replay_buf_len =
        2 + b2a_moves + num_faces * fidelity.phase_count + final_fidelity.phase_count;
    LLK_ASSERT(replay_buf_len <= 32u, "Scalar reduce replay schedule must fit in 32 bank-0 replay slots");

    load_replay_buf(
        0 /*start_idx*/,
        replay_buf_len /*len*/,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [&]
        {
            for (std::uint32_t face = 0; face < num_faces; ++face)
            {
                const bool is_last_face = (face + 1 == num_faces);
                for (std::uint32_t p = 0; p < NUM_FIDELITY_PHASES; ++p)
                {
                    tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_1, p_gpool::INDEX_DIS, scratch_dst_addr>();
                }
                if (single_bank)
                {
                    if (is_last_face)
                        tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, scratch_dst_addr>();
                    else
                        tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_2, p_gpool::INDEX_DIS, scratch_dst_addr>();
                }
                else
                {
                    if (is_last_face)
                        tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, scratch_dst_addr>();
                    else
                        tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_SRCA_VLD, p_gpool::DIM_16X16, ADDR_MOD_0, p_gpool::INDEX_DIS, scratch_dst_addr>();
                }
            }

            TTI_MOVD2B(0 /*dest_32b_lo*/, p_movd2b::SRC_ROW32_OFFSET, ADDR_MOD_0, p_movd2b::MOV_1_ROW, 1 /*transpose*/, scratch_dst_addr);

#pragma GCC unroll 4
            for (const auto row : fpu_row_offsets<FACE_R_DIM>())
            {
                TTI_MOVB2A(p_movb2a::SRCA_ZERO_OFFSET + row, ADDR_MOD_0, FPU_MOV_ROWS, p_movb2a::SRCB_ROW32_OFFSET + row);
            }

            TTI_ZEROACC(p_zeroacc::CLR_SPECIFIC, EN_32BIT_DEST, 0 /*clear_zero_flags*/, ADDR_MOD_0, scratch_dst_addr);

            for (std::uint32_t p = 0; p < FINAL_FIDELITY_PHASES; ++p)
            {
                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_4, p_gpool::INDEX_DIS, 0>();
            }
            // Final pool clears both SrcA and SrcB inline and optionally advances Dest.
            tti_pool_instr_func<POOL_TYPE, (p_gpool::CLR_SRCA_VLD | p_gpool::CLR_SRCB_VLD), p_gpool::DIM_16X16, ADDR_MOD_3, p_gpool::INDEX_DIS, 0>();
        });

    ckernel_template temp(1u /*outer loop*/, 1u /*inner loop*/, TT_OP_REPLAY(0 /*start_idx*/, replay_buf_len /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*exec_while_loading*/, 0 /*load*/));
    temp.program_bank0_sw_cntl(instrn_buffer);
}

// ============================================================================
// Public LLK entry points
// ============================================================================

/**
 * @brief Initializes the math thread for FPU reduce (ROW / COL / SCALAR, SUM / AVG / MAX).
 *
 * Programs the address modifiers, replay buffer, and MOP for the selected reduce dimension and shape,
 * records the output Dest tile stride via @ref _set_tile_shape_idx_gpr_, and resets the counters.
 *
 * @tparam POOL_TYPE: Reduce pool type, values = <SUM/AVG/MAX>
 * @tparam REDUCE_DIMENSION: Reduce dimension, values = <REDUCE_ROW/REDUCE_COL/REDUCE_SCALAR>
 * @tparam EN_32BIT_DEST: True when Dest is in 32-bit accumulation mode
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity (MAX ignores fidelity and uses LoFi)
 * @tparam DENSE_TILES: When true, pack reduced outputs densely in Dest
 * @param src_a_format: Effective SrcA register format (swaps with SrcB for REDUCE_ROW SUM/AVG, where data sits in SrcB)
 * @param src_b_format: Effective SrcB register format (swaps with SrcA for REDUCE_ROW SUM/AVG, where data sits in SrcB)
 * @param tensor_shape: Input tile shape
 * @note MIN and PROD are rejected by static_assert; use the SFPU reduce for them.
 * @note Int8 scalar SUM/AVG is not supported (partials do not fit back into source registers); use the SFPU reduce
 *       (ckernel_sfpu_reduce.h::calculate_reduce) instead.
 * @note Pair with @ref _llk_unpack_reduce_init_ on the unpack thread (T0) and @ref _llk_pack_reduce_mask_config_ on the pack thread (T2).
 * @note Re-run init whenever input/scaler formats or tensor_shape change.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION, bool EN_32BIT_DEST, ckernel::MathFidelity MATH_FIDELITY_TYPE, bool DENSE_TILES = false>
inline void _llk_math_reduce_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape tensor_shape)
{
    constexpr MathFidelity FIDELITY = POOL_TYPE == PoolType::MAX ? MathFidelity::LoFi : MATH_FIDELITY_TYPE;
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

    const std::uint32_t tile_row_stride = _reduce_tile_row_stride_<REDUCE_DIMENSION, DENSE_TILES>(tensor_shape);
    _set_tile_shape_idx_gpr_(tile_row_stride);
    const DataFormat data_fmt = (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW && POOL_TYPE != PoolType::MAX) ? src_b_format : src_a_format;
    const bool data_is_2x     = (data_fmt == DataFormat::MxFp4_2x_A || data_fmt == DataFormat::MxFp4_2x_B);
    const bool is_full_tile   = (tensor_shape.total_num_faces() == NUM_FACES && tensor_shape.face_r_dim == MAX_FACE_R_DIM && !data_is_2x);

    if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW && POOL_TYPE == PoolType::MAX)
    {
        if (is_full_tile)
        {
            _llk_math_reduce_row_max_full_tile_<DENSE_TILES>();
        }
        else
        {
            _llk_math_reduce_row_max_partial_<DENSE_TILES>(tensor_shape);
        }
    }
    else if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_ROW)
    {
        if (is_full_tile)
        {
            _llk_math_reduce_row_sum_full_tile_<DENSE_TILES>(fidelity);
        }
        else
        {
            _llk_math_reduce_row_sum_partial_<DENSE_TILES>(fidelity, tensor_shape);
        }
    }
    else if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_COL)
    {
        if (is_full_tile)
        {
            _llk_math_reduce_col_full_tile_<POOL_TYPE, DENSE_TILES>(fidelity);
        }
        else if (data_is_2x && POOL_TYPE != PoolType::MAX && tensor_shape.total_num_faces() == NUM_FACES && tensor_shape.face_r_dim == MAX_FACE_R_DIM)
        {
            _llk_math_reduce_col_full_tile_2x_<POOL_TYPE, DENSE_TILES>();
        }
        else
        {
            _llk_math_reduce_col_partial_<POOL_TYPE, DENSE_TILES>(fidelity, tensor_shape);
        }
    }
    else if constexpr (REDUCE_DIMENSION == ReduceDim::REDUCE_SCALAR)
    {
        const auto final_fidelity = math_fidelity_schedule<FIDELITY>(dest_src_format<EN_32BIT_DEST>(src_a_format), src_b_format);
        _llk_math_reduce_scalar_config_<POOL_TYPE, EN_32BIT_DEST, DENSE_TILES>(fidelity, final_fidelity, tensor_shape, is_full_tile);
    }

    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Executes one tile of FPU reduce into Dest.
 *
 * @tparam POOL_TYPE: Reduce pool type, must match @ref _llk_math_reduce_init_
 * @tparam REDUCE_DIMENSION: Reduce dimension, must match @ref _llk_math_reduce_init_
 * @param tile_idx: Destination tile index within the current Dest section
 * @param tensor_shape: Input tile shape (must match @ref _llk_math_reduce_init_)
 * @note Call @ref _llk_math_reduce_init_ with matching template args and formats before this function.
 */
template <PoolType POOL_TYPE, ReduceDim REDUCE_DIMENSION>
inline void _llk_math_reduce_(const std::uint32_t tile_idx, [[maybe_unused]] const TensorShape& tensor_shape)
{
    // Drain previous tile math before updating Dest base via MMIO.
    _llk_stall_cfg_on_<p_stall::MATH>();
    _set_dst_write_addr_by_rows_(tile_idx);
    TTI_SETRWC(0, 0, 0, p_setrwc::SET_D);

    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

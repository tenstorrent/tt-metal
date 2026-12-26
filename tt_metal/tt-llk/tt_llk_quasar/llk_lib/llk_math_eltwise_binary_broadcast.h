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

namespace llk_math_bcast_detail
{


// Address-mod schedule for one pass over all row groups of a tile (8-row FPU).
// Every broadcast mode receives 1 SrcA bank and 1 SrcB bank per tile:
//   - SCALAR / 32x16 ROW / 1x32..8x32 COL / 16x16 ROW / 1x16..8x16: SrcB stays at 0
//   - 16x16 COL / 32x16 COL / 1x32..8x32 ROW: SrcB steps +8 per group
//   - 16x32 COL: SrcB = 0, 8, 0, 8
//   - 16x32 ROW: SrcB = 0, 0, 16, 16
//   - 32x32 ROW: SrcB = 0, 0, 16, 16, 0, 0, 16, 16
//   - 32x32 COL: SrcB = 0, 8, 0, 8, 16, 24, 16, 24
template <BroadcastType BROADCAST_TYPE>
inline void program_single_bank_addrmods(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, const std::uint32_t groups, const bool auto_inc_dest)
{
    constexpr std::uint8_t R = ELTWISE_MATH_ROWS;
    const std::uint16_t rewind = static_cast<std::uint16_t>((groups - 1u) * R);

    // Determine whether AM0 steps SrcB by +R or +0.
    bool am0_steps_srcb = false;
    if constexpr (BROADCAST_TYPE == BroadcastType::COL)
    {
        // COL steps SrcB by +8 across rows of a face (when face has 2 row groups = 16 rows)
        am0_steps_srcb = (tensor_shape.face_r_dim > R);
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        // 1x32..8x32 ROW has 2 faces of 8 padded rows each: g0 at srcb=0, g1 at srcb=8
        am0_steps_srcb = (tensor_shape.face_r_dim <= R && tensor_shape.num_faces_c_dim > 1u);
    }

    const std::uint8_t am0_srcb_inc = am0_steps_srcb ? R : 0u;

    // ADDR_MOD_0: default step
    addr_mod_t {
        .srca     = {.incr = R},
        .srcb     = {.incr = am0_srcb_inc},
        .dest     = {.incr = R},
        .fidelity = {.incr = 0, .clr = 0}}
        .set(ADDR_MOD_0);

    // ADDR_MOD_1: jump SrcB (ROW: +16 to face 1; COL 32x32: -8 rewind within face 2)
    if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        addr_mod_t {
            .srca     = {.incr = R},
            .srcb     = {.incr = MAX_FACE_R_DIM},
            .dest     = {.incr = R},
            .fidelity = {.incr = 0, .clr = 0}}
            .set(ADDR_MOD_1);
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
    {
        addr_mod_t {
            .srca     = {.incr = R},
            .srcb     = {.incr = static_cast<std::uint8_t>(-static_cast<std::int8_t>(R))},
            .dest     = {.incr = R},
            .fidelity = {.incr = 0, .clr = 0}}
            .set(ADDR_MOD_1);
    }

    // ADDR_MOD_2: wrap SrcB back to 0 while advancing SrcA & Dest
    addr_mod_t {
        .srca     = {.incr = R},
        .srcb     = {.clr = 1},
        .dest     = {.incr = R},
        .fidelity = {.incr = 0, .clr = 0}}
        .set(ADDR_MOD_2);

    // ADDR_MOD_3: phase turn (end of non-final HiFi phase) -> rewind Dest to tile start, clear SrcA/SrcB, step fidelity
    addr_mod_t {
        .srca     = {.clr = 1},
        .srcb     = {.clr = 1},
        .dest     = {.incr = static_cast<std::uint16_t>(-static_cast<std::int16_t>(rewind))},
        .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}
        .set(ADDR_MOD_3);

    // ADDR_MOD_4: end of tile (final row group of final phase) -> clear SrcA/SrcB/fidelity; advance Dest if auto_inc_dest, else clear Dest to 0
    if (auto_inc_dest)
    {
        addr_mod_t {
            .srca     = {.clr = 1},
            .srcb     = {.clr = 1},
            .dest     = {.incr = R},
            .fidelity = {.incr = 0, .clr = 1}}
            .set(ADDR_MOD_4);
    }
    else
    {
        addr_mod_t {
            .srca     = {.clr = 1},
            .srcb     = {.clr = 1},
            .dest     = {.clr = 1},
            .fidelity = {.incr = 0, .clr = 1}}
            .set(ADDR_MOD_4);
    }
}

template <BroadcastType BROADCAST_TYPE>
inline std::uint8_t step_addrmod_for_group(const TensorShape& tensor_shape, const std::uint32_t groups, const std::uint32_t g)
{
    if constexpr (BROADCAST_TYPE == BroadcastType::SCALAR)
    {
        return ADDR_MOD_0;
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        if (groups == 8u)
        {
            // g=0(0->0:AM0), g=1(0->16:AM1), g=2(16->16:AM0), g=3(16->0:AM2), g=4(0->0:AM0), g=5(0->16:AM1), g=6(16->16:AM0)
            if (g == 1u || g == 5u) return ADDR_MOD_1;
            if (g == 3u) return ADDR_MOD_2;
            return ADDR_MOD_0;
        }
        if (groups == 4u && tensor_shape.num_faces_c_dim == 2u)
        {
            // 16x32 ROW: g=0(0->0:AM0), g=1(0->16:AM1), g=2(16->16:AM0)
            return (g == 1u) ? ADDR_MOD_1 : ADDR_MOD_0;
        }
        return ADDR_MOD_0;
    }
    else // COL
    {
        if (groups == 8u)
        {
            // 32x32 COL: g=0(0->8:AM0), g=1(8->0:AM2), g=2(0->8:AM0), g=3(8->16:AM0), g=4(16->24:AM0), g=5(24->16:AM1), g=6(16->24:AM0)
            if (g == 1u) return ADDR_MOD_2;
            if (g == 5u) return ADDR_MOD_1;
            return ADDR_MOD_0;
        }
        if (groups == 4u && tensor_shape.num_faces_c_dim == 2u)
        {
            // 16x32 COL: g=0(0->8:AM0), g=1(8->0:AM2), g=2(0->8:AM0)
            return (g == 1u) ? ADDR_MOD_2 : ADDR_MOD_0;
        }
        // 32x16 COL, 16x16 COL, 1x32..8x32 COL: uniform AM0
        return ADDR_MOD_0;
    }
}

template <EltwiseBinaryType ELTWISE_BINARY_TYPE, std::uint8_t SRCB_BCAST>
inline void emit_elw(const std::uint8_t clr, const std::uint8_t acc, const std::uint8_t am)
{
    if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWADD)
    {
        TT_ELWADD(clr, acc, SRCB_BCAST, am, 0);
    }
    else if constexpr (ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWSUB)
    {
        TT_ELWSUB(clr, acc, SRCB_BCAST, am, 0);
    }
    else
    {
        TT_ELWMUL(clr, acc, SRCB_BCAST, am, 0);
    }
}

template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE>
inline void program_single_bank_mop(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, const bool acc_to_dest, const std::uint32_t groups)
{
    constexpr std::uint8_t BCAST = (BROADCAST_TYPE == BroadcastType::COL)
                                       ? p_elwise::SRCB_BCAST_COL
                                       : ((BROADCAST_TYPE == BroadcastType::ROW) ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_ALL);
    const bool high_fidelity     = fidelity.phase_count > 1u;
    const std::uint8_t end_acc   = (high_fidelity || acc_to_dest) ? 1u : 0u;

    const std::uint32_t op_turn = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_3>(1u);
    const std::uint32_t op_end  = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, BCAST, ADDR_MOD_4>(end_acc);

    if (!high_fidelity)
    {
        // LoFi: 1 pass over `groups` row groups.
        if (groups == 1u)
        {
            ckernel_template temp(1u, 1u, op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }
        // Check if every step g=0..groups-2 uses ADDR_MOD_0 (zero replay needed!).
        bool uniform_am0 = true;
        for (std::uint32_t g = 0; g + 1u < groups; ++g)
        {
            if (step_addrmod_for_group<BROADCAST_TYPE>(tensor_shape, groups, g) != ADDR_MOD_0)
            {
                uniform_am0 = false;
                break;
            }
        }
        if (uniform_am0)
        {
            const std::uint32_t op_step = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_0>(end_acc);
            ckernel_template temp(1u, groups, op_step);
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
            return;
        }

        // Non-uniform step addrmods (32x32 ROW/COL, 16x32 ROW/COL): record g=0..groups-2 in replay bank 0 top.
        const std::uint32_t step_len    = groups - 1u;
        const std::uint32_t replay_base = REPLAY_BANK_SWITCH_SLOT - step_len;
        load_replay_buf(
            replay_base,
            step_len,
            false /*exec_while_loading*/,
            0 /*set_mutex*/,
            0 /*last*/,
            [&]
            {
                for (std::uint32_t g = 0; g < step_len; ++g)
                {
                    emit_elw<ELTWISE_BINARY_TYPE, BCAST>(
                        p_elwise::CLR_NONE, end_acc, step_addrmod_for_group<BROADCAST_TYPE>(tensor_shape, groups, g));
                }
            });
        ckernel_template temp(1u, 1u, TT_OP_REPLAY(replay_base, step_len, 0, 0, 0, 0), op_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
        return;
    }

    // High fidelity (ELWMUL, phase_count >= 2): full-tile phase-major over all `groups` row groups.
    if (groups == 1u)
    {
        if (acc_to_dest)
        {
            ckernel_template temp(1u, fidelity.phase_count, op_turn);
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            const std::uint32_t op_p0 = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_3>(0u);
            ckernel_template temp(1u, fidelity.phase_count - 1u, op_turn);
            temp.set_start_op(op_p0);
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        return;
    }

    if (groups == 2u)
    {
        // g=0 always uses ADDR_MOD_0.
        const std::uint32_t op_g0_acc = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_0>(1u);
        if (acc_to_dest)
        {
            ckernel_template temp(1u, fidelity.phase_count, op_g0_acc, op_turn);
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            constexpr std::uint32_t REPLAY_BASE = broadcast_replay_base<2u>();
            load_replay_buf<REPLAY_BASE, 2u>(
                []
                {
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0, BCAST, ADDR_MOD_0, 0);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0, BCAST, ADDR_MOD_3, 0);
                });
            ckernel_template temp(1u, fidelity.phase_count - 1u, op_g0_acc, op_turn);
            temp.set_start_op(TT_OP_REPLAY(REPLAY_BASE, 2u, 0, 0, 0, 0));
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        return;
    }

    // groups == 4 or 8: record phase 0 (groups slots, if !acc_to_dest) + later-phase steps (groups - 1 slots)
    // at the top of replay bank 0 (slots <= 15, i.e., 16..30 -> zero overlap with SFPU bank-0 slots 0..15).
    const std::uint32_t step_len    = groups - 1u;
    const std::uint32_t total_slots = acc_to_dest ? step_len : (2u * groups - 1u);
    const std::uint32_t replay_base = REPLAY_BANK_SWITCH_SLOT - total_slots;
    load_replay_buf(
        replay_base,
        total_slots,
        false /*exec_while_loading*/,
        0 /*set_mutex*/,
        0 /*last*/,
        [&]
        {
            if (!acc_to_dest)
            {
                for (std::uint32_t g = 0; g < step_len; ++g)
                {
                    emit_elw<ELTWISE_BINARY_TYPE, BCAST>(
                        p_elwise::CLR_NONE, 0u, step_addrmod_for_group<BROADCAST_TYPE>(tensor_shape, groups, g));
                }
                emit_elw<ELTWISE_BINARY_TYPE, BCAST>(p_elwise::CLR_NONE, 0u, ADDR_MOD_3);
            }
            for (std::uint32_t g = 0; g < step_len; ++g)
            {
                emit_elw<ELTWISE_BINARY_TYPE, BCAST>(
                    p_elwise::CLR_NONE, 1u, step_addrmod_for_group<BROADCAST_TYPE>(tensor_shape, groups, g));
            }
        });

    if (acc_to_dest)
    {
        ckernel_template temp(1u, fidelity.phase_count, TT_OP_REPLAY(replay_base, step_len, 0, 0, 0, 0), op_turn);
        temp.set_last_outer_loop_instr(op_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
    else
    {
        ckernel_template temp(1u, fidelity.phase_count - 1u, TT_OP_REPLAY(replay_base + groups, step_len, 0, 0, 0, 0), op_turn);
        temp.set_start_op(TT_OP_REPLAY(replay_base, groups, 0, 0, 0, 0));
        temp.set_last_outer_loop_instr(op_end);
        temp.program_bank0_sw_cntl(instrn_buffer);
    }
}

} // namespace llk_math_bcast_detail

template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape& tensor_shape, bool acc_to_dest = false, bool auto_inc_dest = false)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");
    LLK_ASSERT(
        tensor_shape.total_num_faces() != NUM_FACES || tensor_shape.face_r_dim == MAX_FACE_R_DIM,
        "Eltwise binary broadcast four-face tiles require 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_broadcast_init_", tensor_shape);
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");

    const auto fidelity        = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    const std::uint32_t groups = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);

    if constexpr (MAX_FACE_R_DIM == 2u * ELTWISE_MATH_ROWS)
    {
        llk_math_bcast_detail::program_single_bank_addrmods<BROADCAST_TYPE>(fidelity, tensor_shape, groups, auto_inc_dest);
        llk_math_bcast_detail::program_single_bank_mop<ELTWISE_BINARY_TYPE, BROADCAST_TYPE>(fidelity, tensor_shape, acc_to_dest, groups);
    }
    else
    {
        // 4-row Quasar fallback (16 row groups for 32x32): per-group loop using the same single-bank SrcB layout.
        constexpr std::uint8_t BCAST = (BROADCAST_TYPE == BroadcastType::COL)
                                           ? p_elwise::SRCB_BCAST_COL
                                           : ((BROADCAST_TYPE == BroadcastType::ROW) ? p_elwise::SRCB_BCAST_ROW : p_elwise::SRCB_BCAST_ALL);
        constexpr std::uint8_t R     = ELTWISE_MATH_ROWS;
        const std::uint32_t gpf      = padded_face_rows(tensor_shape) >> rows_log2(R);
        const bool high_fidelity     = fidelity.phase_count > 1u;
        const std::uint8_t adv_acc   = (high_fidelity || acc_to_dest) ? 1u : 0u;
        const bool col_steps_b       = (BROADCAST_TYPE == BroadcastType::COL) && (tensor_shape.face_r_dim > R);

        addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = col_steps_b ? R : 0u}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_0);
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);
        if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
        {
            addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = static_cast<std::uint8_t>(padded_face_rows(tensor_shape))}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_2);
        }
        else
        {
            addr_mod_t {.srca = {.incr = R}, .srcb = {.clr = 1}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_2);
        }
        if (high_fidelity)
        {
            addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
            const std::uint32_t rlen = fidelity.phase_count - 1u;
            constexpr std::uint32_t rbase = broadcast_replay_base<FALLBACK_BROADCAST_REPLAY_LEN_MAX>();
            load_replay_buf(rbase, rlen, false, 0, 0, [&] {
                for (std::uint32_t i = 0; i < rlen; ++i)
                {
                    if (acc_to_dest || i > 0u) TTI_ELWMUL(p_elwise::CLR_NONE, 1, BCAST, ADDR_MOD_3, 0);
                    else TTI_ELWMUL(p_elwise::CLR_NONE, 0, BCAST, ADDR_MOD_3, 0);
                }
            });
            const std::uint32_t op_step = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_0>(adv_acc);
            const std::uint32_t op_end  = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, BCAST, ADDR_MOD_1>(adv_acc);
            ckernel_template temp(tensor_shape.total_num_faces(), gpf, TT_OP_REPLAY(rbase, rlen, 0, 0, 0, 0), op_step);
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        else
        {
            const std::uint32_t op_step = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_0>(adv_acc);
            const std::uint32_t op_end  = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, BCAST, ADDR_MOD_1>(adv_acc);
            ckernel_template temp(tensor_shape.total_num_faces(), gpf, op_step);
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }

    // Keep Dest section base at current bank base (0 in dest-dvalid mode) so per-tile calls use in-order SETRWC instead of WRCFG.
    ckernel::trisc::_set_dest_section_base_<TRISC_ID>(ckernel::trisc::_get_dest_buffer_base_());
    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform an elementwise binary broadcast operation where Output = SrcA [+, -, *] SrcB.
 *
 * Uses in-order FPU SETRWC to position the Dest write counter instead of modifying DEST_REGW_BASE
 * via WRCFG, avoiding both the Dest-base pipeline race and per-tile math drains.
 *
 * @tparam SKIP_DST_ADDR: When true, assumes consecutive tiles (0, 1, 2, ...) within each Dest section
 *         with no intervening op mutating rwc_d, issuing SETRWC(0) only at tile_idx == 0.
 * @param tile_idx: Tile index into the destination register.
 */
template <bool SKIP_DST_ADDR = false>
inline void _llk_math_eltwise_binary_broadcast_(const std::uint32_t tile_idx)
{
    if constexpr (SKIP_DST_ADDR)
    {
        if (tile_idx == 0u)
        {
            TTI_SETRWC(p_setrwc::CLR_NONE, 0 /*rwc_cr*/, 0, p_setrwc::SET_D);
        }
    }
    else
    {
        const std::uint32_t dst_row = tile_idx << ckernel::trisc::dest_tile_shape_idx;
        TT_SETRWC(p_setrwc::CLR_NONE, 0 /*rwc_cr*/, dst_row, p_setrwc::SET_D);
    }

    // Run MOP (final op clears SrcA/SrcB/fidelity counters and optionally advances Dest by one tile)
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

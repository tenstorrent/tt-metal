// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_math_common.h"
#include "llk_sync.h"
#include "llk_math_eltwise_binary.h"
#include "tensor_shape.h"
using namespace ckernel;
using namespace ckernel::trisc;
using namespace ckernel::math;

namespace llk_math_bcast_detail
{



template <BroadcastType BROADCAST_TYPE>
constexpr std::uint8_t bcast_srcb_mode()
{
    if constexpr (BROADCAST_TYPE == BroadcastType::COL) return p_elwise::SRCB_BCAST_COL;
    if constexpr (BROADCAST_TYPE == BroadcastType::ROW) return p_elwise::SRCB_BCAST_ROW;
    return p_elwise::SRCB_BCAST_ALL;
}

// Runtime-selected address-mod values (AM0 may step or hold SrcB), so this writes the CFG words directly instead of addr_mod_t::set().
template <std::uint8_t MOD_INDEX>
__attribute__((always_inline)) inline void write_addrmod_vals(const std::uint32_t src_v, const std::uint32_t dest_v)
{
    auto cfg                                                                          = reinterpret_cast<volatile std::uint32_t*>(TENSIX_CFG_BASE);
    cfg[addr_mod_t::addr_mod_src_reg_addr[MOD_INDEX] + NUM_MATH_ADDR_MODS * TRISC_ID]  = src_v;
    cfg[addr_mod_t::addr_mod_dest_reg_addr[MOD_INDEX] + NUM_MATH_ADDR_MODS * TRISC_ID] = dest_v;
}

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
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, const std::uint32_t groups)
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

    // Evaluate constant addr_mod_t bitfields at compile time so -Os writes immediates instead of .rodata memcpy tables.
    constexpr addr_mod_t am0_step {.srca = {.incr = R}, .srcb = {.incr = R}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = 0}};
    constexpr addr_mod_t am0_hold {.srca = {.incr = R}, .srcb = {.incr = 0}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = 0}};
    constexpr std::uint32_t am0_step_s = am0_step.src_val();
    constexpr std::uint32_t am0_hold_s = am0_hold.src_val();
    constexpr std::uint32_t am0_d      = am0_step.dest_val();
    write_addrmod_vals<ADDR_MOD_0>(am0_steps_srcb ? am0_step_s : am0_hold_s, am0_d);

    // ADDR_MOD_1: jump SrcB (ROW: +16 to face 1; COL 32x32: -8 rewind within face 2)
    if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
    {
        constexpr addr_mod_t am1 {.srca = {.incr = R}, .srcb = {.incr = MAX_FACE_R_DIM}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = 0}};
        constexpr std::uint32_t am1_s = am1.src_val();
        constexpr std::uint32_t am1_d = am1.dest_val();
        write_addrmod_vals<ADDR_MOD_1>(am1_s, am1_d);
    }
    else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
    {
        constexpr addr_mod_t am1 {
            .srca     = {.incr = R},
            .srcb     = {.incr = static_cast<std::uint8_t>(-static_cast<std::int8_t>(R))},
            .dest     = {.incr = R},
            .fidelity = {.incr = 0, .clr = 0}};
        constexpr std::uint32_t am1_s = am1.src_val();
        constexpr std::uint32_t am1_d = am1.dest_val();
        write_addrmod_vals<ADDR_MOD_1>(am1_s, am1_d);
    }

    // ADDR_MOD_2: wrap SrcB back to 0 while advancing SrcA & Dest
    {
        constexpr addr_mod_t am2 {.srca = {.incr = R}, .srcb = {.clr = 1}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = 0}};
        constexpr std::uint32_t am2_s = am2.src_val();
        constexpr std::uint32_t am2_d = am2.dest_val();
        write_addrmod_vals<ADDR_MOD_2>(am2_s, am2_d);
    }

    // ADDR_MOD_3: phase turn (end of non-final HiFi phase) -> rewind Dest to tile start, clear SrcA/SrcB, step fidelity
    {
        const addr_mod_t am3 {
            .srca     = {.clr = 1},
            .srcb     = {.clr = 1},
            .dest     = {.incr = static_cast<std::uint16_t>(-static_cast<std::int16_t>(rewind))},
            .fidelity = {.incr = fidelity.phase_increment, .clr = 0}};
        write_addrmod_vals<ADDR_MOD_3>(am3.src_val(), am3.dest_val());
    }

    // ADDR_MOD_4: end of tile (final row group of final phase) -> clear SrcA/SrcB/Dest/fidelity counters to 0
    {
        constexpr addr_mod_t am4_clr {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}, .fidelity = {.incr = 0, .clr = 1}};
        constexpr std::uint32_t am4_s = am4_clr.src_val();
        constexpr std::uint32_t am4_d = am4_clr.dest_val();
        write_addrmod_vals<ADDR_MOD_4>(am4_s, am4_d);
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

// Emits `count` later-phase ELWMUL ops (ADDR_MOD_3), accumulating unless this is the first op of a non-accumulating tile.
template <std::uint8_t SRCB_BCAST>
inline void emit_phase_steps(const std::uint32_t count, const bool acc_to_dest)
{
    for (std::uint32_t i = 0; i < count; ++i)
    {
        TT_ELWMUL(p_elwise::CLR_NONE, (acc_to_dest || i > 0u) ? 1u : 0u /*en_dst_acc*/, SRCB_BCAST, ADDR_MOD_3, 0 /*dst*/);
    }
}

template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE>
inline void program_single_bank_mop(
    const MathFidelitySchedule fidelity, const TensorShape& tensor_shape, const bool acc_to_dest, const std::uint32_t groups)
{
    constexpr std::uint8_t BCAST = bcast_srcb_mode<BROADCAST_TYPE>();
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
        LLK_ASSERT(step_len <= REPLAY_BANK_SWITCH_SLOT, "broadcast replay schedule exceeds bank 0");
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
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_0, 0 /*dst*/);
                    TTI_ELWMUL(p_elwise::CLR_NONE, 0 /*en_dst_acc*/, BCAST, ADDR_MOD_3, 0 /*dst*/);
                });
            ckernel_template temp(1u, fidelity.phase_count - 1u, op_g0_acc, op_turn);
            temp.set_start_op(TT_OP_REPLAY(REPLAY_BASE, 2u, 0, 0, 0, 0));
            temp.set_last_outer_loop_instr(op_end);
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
        return;
    }

    // groups == 4 or 8: record phase 0 (groups slots, if !acc_to_dest) + later-phase steps (groups - 1 slots)
    // at the top of replay bank 0 (up to 15 slots, 16..30; callers mixing with SFPU ops that use slots 15..28 such as dequant/gcd/lcm must re-init on op switch).
    const std::uint32_t step_len    = groups - 1u;
    const std::uint32_t total_slots = acc_to_dest ? step_len : (2u * groups - 1u);
    LLK_ASSERT(total_slots <= REPLAY_BANK_SWITCH_SLOT, "broadcast replay schedule exceeds bank 0");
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

/**
 * @brief Initializes math for elementwise binary broadcast (single-bank SrcA + SrcB per tile).
 *
 * @tparam ELTWISE_BINARY_TYPE: Binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam BROADCAST_TYPE: Broadcast mode, values = <ROW/COL/SCALAR>
 * @tparam MATH_FIDELITY_TYPE: Multiplication fidelity (ELWADD/ELWSUB require LoFi)
 * @param src_a_format: Format of SrcA operand
 * @param src_b_format: Format of SrcB broadcast operand
 * @param tensor_shape: Shared tile shape
 * @param acc_to_dest: Accumulate into Dest instead of overwriting
 * @note Pair with @ref _llk_unpack_binary_broadcast_operands_init_; re-run init on format or shape change.
 * @note The schedules record into the top of replay bank 0 (LoFi ROW/COL on 16x32 and 32x32 as well as HiFi). Re-run this init after any SFPU op init on the
 *       math thread that records replay slots in 0..30 (e.g. gcd, lcm, dequant), and vice versa.
 */
template <EltwiseBinaryType ELTWISE_BINARY_TYPE, BroadcastType BROADCAST_TYPE, ckernel::MathFidelity MATH_FIDELITY_TYPE>
inline void _llk_math_eltwise_binary_broadcast_init_(
    const DataFormat src_a_format, const DataFormat src_b_format, const TensorShape& tensor_shape, bool acc_to_dest = false)
{
    static_assert((BROADCAST_TYPE != BroadcastType::NONE), "Broadcast type cannot be NONE for this operation");
    LLK_ASSERT(
        tensor_shape.total_num_faces() != NUM_FACES || tensor_shape.face_r_dim == MAX_FACE_R_DIM,
        "Eltwise binary broadcast four-face tiles require 16-row faces");
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_eltwise_binary_broadcast_init_", tensor_shape);
    LLK_ASSERT(
        BROADCAST_TYPE == BroadcastType::SCALAR || tensor_shape.num_faces_r_dim != 2u || tensor_shape.num_faces_c_dim != 1u,
        "32x16 (two faces stacked in rows) ROW/COL broadcast is unsupported: it fails golden checks and is not in the test sweep");
    static_assert(
        MATH_FIDELITY_TYPE == ckernel::MathFidelity::LoFi || ELTWISE_BINARY_TYPE == EltwiseBinaryType::ELWMUL,
        "Math fidelity larger than LoFi only works with Eltwise MUL");

    const auto fidelity        = math_fidelity_schedule<MATH_FIDELITY_TYPE>(src_a_format, src_b_format);
    const std::uint32_t groups = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);

    if constexpr (MAX_FACE_R_DIM == 2u * ELTWISE_MATH_ROWS)
    {
        llk_math_bcast_detail::program_single_bank_addrmods<BROADCAST_TYPE>(fidelity, tensor_shape, groups);
        llk_math_bcast_detail::program_single_bank_mop<ELTWISE_BINARY_TYPE, BROADCAST_TYPE>(fidelity, tensor_shape, acc_to_dest, groups);
    }
    else
    {
        // 4-row Quasar fallback (16 row groups for 32x32): walks the same single-bank SrcB layout with face-boundary SrcB modifiers.
        constexpr std::uint8_t BCAST    = llk_math_bcast_detail::bcast_srcb_mode<BROADCAST_TYPE>();
        constexpr std::uint8_t R        = ELTWISE_MATH_ROWS;
        const std::uint32_t gpf         = padded_face_rows(tensor_shape) >> rows_log2(R);
        const std::uint32_t num_faces   = tensor_shape.total_num_faces();
        const bool high_fidelity        = fidelity.phase_count > 1u;
        const std::uint8_t adv_acc      = (high_fidelity || acc_to_dest) ? 1u : 0u;
        const bool col_steps_b          = (BROADCAST_TYPE == BroadcastType::COL) && (tensor_shape.face_r_dim > R);
        const std::uint8_t am0_srcb_inc = col_steps_b ? R : 0u;
        // AM0: intra-face step. AM1: tile end (clear SrcA/SrcB/Dest/fid counters to 0).
        addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = am0_srcb_inc}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_0);
        addr_mod_t {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_1);
        // AM2: face-boundary jump (ROW: +padded_face_rows to face 1; COL: clear SrcB back to 0).
        // AM4: second face-boundary jump (ROW: clear SrcB back to 0 after face 1; COL 32x32: rewind SrcB by -(FACE_R_DIM-R) to face 2 start).
        if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
        {
            addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = static_cast<std::uint8_t>(padded_face_rows(tensor_shape))}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_2);
            addr_mod_t {.srca = {.incr = R}, .srcb = {.clr = 1}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_4);
        }
        else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
        {
            addr_mod_t {.srca = {.incr = R}, .srcb = {.clr = 1}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_2);
            addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = static_cast<std::uint8_t>(-static_cast<std::int8_t>(MAX_FACE_R_DIM - R))}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_4);
        }
        else
        {
            addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = 0}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_2);
            addr_mod_t {.srca = {.incr = R}, .srcb = {.incr = 0}, .dest = {.incr = R}, .fidelity = {.incr = 0, .clr = high_fidelity}}.set(ADDR_MOD_4);
        }
        const auto face_end_am = [&](const std::uint32_t f) -> std::uint8_t
        {
            if (f + 1u == num_faces) return ADDR_MOD_1;
            if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
            {
                if (tensor_shape.num_faces_c_dim > 1u) return ((f % 2u) == 0u) ? ADDR_MOD_2 : ADDR_MOD_4;
            }
            else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
            {
                if (tensor_shape.num_faces_c_dim > 1u && col_steps_b)
                {
                    if (f == 0u) return ADDR_MOD_2;
                    if (f == 2u) return ADDR_MOD_4;
                }
            }
            return ADDR_MOD_0;
        };
        if (high_fidelity)
        {
            addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}, .fidelity = {.incr = fidelity.phase_increment, .clr = 0}}.set(ADDR_MOD_3);
            const std::uint32_t rlen = fidelity.phase_count - 1u;
            const std::uint32_t total_groups = num_faces * gpf;
            const std::uint32_t replay_len   = total_groups * (rlen + 1u);
            if (replay_len <= REPLAY_BANK_SWITCH_SLOT)
            {
                const std::uint32_t rbase = REPLAY_BANK_SWITCH_SLOT - replay_len;
                load_replay_buf(rbase, replay_len, false, 0, 0, [&] {
                    for (std::uint32_t f = 0; f < num_faces; ++f)
                    {
                        for (std::uint32_t g = 0; g < gpf; ++g)
                        {
                            llk_math_bcast_detail::emit_phase_steps<BCAST>(rlen, acc_to_dest);
                            const bool is_last = (f + 1u == num_faces) && (g + 1u == gpf);
                            const std::uint8_t am = (g + 1u == gpf) ? face_end_am(f) : ADDR_MOD_0;
                            llk_math_bcast_detail::emit_elw<ELTWISE_BINARY_TYPE, BCAST>(is_last ? p_elwise::CLR_SRCAB_VLD : p_elwise::CLR_NONE, adv_acc, am);
                        }
                    }
                });
                ckernel_template temp(1u, 1u, TT_OP_REPLAY(rbase, replay_len, 0, 0, 0, 0));
                temp.program_bank0_sw_cntl(instrn_buffer);
            }
            else
            {
                // 4-row FPU (Trinity) multi-face HiFi schedule when full unroll exceeds 31 replay slots.
                // Each face-row pairs an even face (f0 / f2) with an odd face (f1 / f3):
                //   - For ROW (2 col faces): even face ends with AM2 (+face_rows), odd face ends with AM4 (clear SrcB to 0).
                //   - For COL (2 col faces, col_steps_b): even face ends with AM4 (rewind SrcB by -(FACE_R_DIM-R) to stay
                //     on the same SrcB col-face, identical for f0: 12->0 and f2: 28->16), odd face ends with AM0 (12->16).
                //   - For SCALAR or 1-col-face: every non-final face ends with AM0.
                // Total replay usage: rlen (<=3) + gpf*(rlen+1) (<=16) <= 19 slots <= 31.
                const std::uint8_t even_face_am =
                    (BROADCAST_TYPE == BroadcastType::COL && tensor_shape.num_faces_c_dim > 1u && col_steps_b)
                        ? ADDR_MOD_4
                        : face_end_am(0u);
                const std::uint8_t odd_face_am = (num_faces > 2u) ? face_end_am(1u) : ADDR_MOD_0;
                const std::uint32_t op_step    = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_0>(adv_acc);
                const std::uint32_t op_end     = eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_SRCAB_VLD, BCAST, ADDR_MOD_1>(adv_acc);
                if (num_faces % 2u == 0u && (even_face_am != ADDR_MOD_0 || odd_face_am != ADDR_MOD_0))
                {
                    const std::uint32_t even_len = gpf * (rlen + 1u);
                    const std::uint32_t total_r  = rlen + even_len;
                    LLK_ASSERT(total_r <= REPLAY_BANK_SWITCH_SLOT, "broadcast replay schedule exceeds bank 0");
                    const std::uint32_t rbase    = REPLAY_BANK_SWITCH_SLOT - total_r;
                    load_replay_buf(rbase, total_r, false, 0, 0, [&] {
                        llk_math_bcast_detail::emit_phase_steps<BCAST>(rlen, acc_to_dest);
                        for (std::uint32_t g = 0; g < gpf; ++g)
                        {
                            llk_math_bcast_detail::emit_phase_steps<BCAST>(rlen, acc_to_dest);
                            const std::uint8_t am = (g + 1u == gpf) ? even_face_am : ADDR_MOD_0;
                            llk_math_bcast_detail::emit_elw<ELTWISE_BINARY_TYPE, BCAST>(p_elwise::CLR_NONE, adv_acc, am);
                        }
                    });
                    // odd_face_am is runtime; it can only be ADDR_MOD_4 or ADDR_MOD_0 here (ADDR_MOD_0 matches op_step).
                    const std::uint32_t op_odd_end = (odd_face_am == ADDR_MOD_4)
                                                         ? eltwise_binary_func<ELTWISE_BINARY_TYPE, p_elwise::CLR_NONE, BCAST, ADDR_MOD_4>(adv_acc)
                                                         : op_step;
                    ckernel_template temp(num_faces >> 1u, gpf, TT_OP_REPLAY(rbase, rlen, 0, 0, 0, 0), op_step);
                    temp.set_start_op(TT_OP_REPLAY(rbase + rlen, even_len, 0, 0, 0, 0));
                    if (num_faces > 2u)
                    {
                        temp.set_last_inner_loop_instr(op_odd_end);
                    }
                    temp.set_last_outer_loop_instr(op_end);
                    temp.program_bank0_sw_cntl(instrn_buffer);
                }
                else
                {
                    constexpr std::uint32_t rbase = broadcast_replay_base<FALLBACK_BROADCAST_REPLAY_LEN_MAX>();
                    load_replay_buf(rbase, rlen, false, 0, 0, [&] {
                        llk_math_bcast_detail::emit_phase_steps<BCAST>(rlen, acc_to_dest);
                    });
                    ckernel_template temp(num_faces, gpf, TT_OP_REPLAY(rbase, rlen, 0, 0, 0, 0), op_step);
                    temp.set_last_outer_loop_instr(op_end);
                    temp.program_bank0_sw_cntl(instrn_buffer);
                }
            }
        }
        else
        {
            const std::uint32_t total_groups = num_faces * gpf;
            LLK_ASSERT(total_groups <= REPLAY_BANK_SWITCH_SLOT, "broadcast replay schedule exceeds bank 0");
            const std::uint32_t rbase        = REPLAY_BANK_SWITCH_SLOT - total_groups;
            load_replay_buf(rbase, total_groups, false, 0, 0, [&] {
                for (std::uint32_t f = 0; f < num_faces; ++f)
                {
                    for (std::uint32_t g = 0; g < gpf; ++g)
                    {
                        const bool is_last    = (f + 1u == num_faces) && (g + 1u == gpf);
                        const std::uint8_t am = (g + 1u == gpf) ? face_end_am(f) : ADDR_MOD_0;
                        llk_math_bcast_detail::emit_elw<ELTWISE_BINARY_TYPE, BCAST>(is_last ? p_elwise::CLR_SRCAB_VLD : p_elwise::CLR_NONE, adv_acc, am);
                    }
                }
            });
            ckernel_template temp(1u, 1u, TT_OP_REPLAY(rbase, total_groups, 0, 0, 0, 0));
            temp.program_bank0_sw_cntl(instrn_buffer);
        }
    }

    _set_tile_shape_idx_gpr_(padded_tile_rows(tensor_shape));
    _reset_counters_<p_setrwc::SET_ABD_F>();
}

/**
 * @brief Perform an elementwise binary broadcast operation where Output = SrcA [+, -, *] SrcB.
 *
 * @param tile_idx: Tile index into the destination register (must fit the Dest section the tile shape allows).
 * @note Call @ref _llk_math_eltwise_binary_broadcast_init_ first. The MOP's final address mod clears the SrcA/SrcB/Dest/fidelity counters, and this function
 *       stalls CFG writes on MATH so the Dest base is not moved while the previous tile's MOP is in flight.
 */
inline void _llk_math_eltwise_binary_broadcast_(const std::uint32_t tile_idx)
{
    // The previous tile's MOP may still read the Dest base; drain math before moving it.
    _llk_stall_cfg_on_<p_stall::MATH>();
    _set_dst_write_addr_by_rows_(tile_idx);

    // Run MOP (final op clears SrcA/SrcB/Dest/fidelity counters)
    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
}

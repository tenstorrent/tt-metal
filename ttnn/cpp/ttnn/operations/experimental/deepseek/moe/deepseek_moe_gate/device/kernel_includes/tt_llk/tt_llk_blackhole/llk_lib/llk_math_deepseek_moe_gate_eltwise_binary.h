// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

enum class DeepseekMoeGateEltwiseBinaryMode {
    COPY,
    RELOAD,
};

// local function declarations
template <EltwiseBinaryType eltwise_binary_type>
inline void deepseek_moe_gate_eltwise_binary_configure_addrmod() {
    // Use srcA for data movement
    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL)) {
        addr_mod_t{
            .srca = {.incr = 8},
            .srcb = {.incr = 8},
            .dest = {.incr = 8},
        }
            .set(ADDR_MOD_0);
        addr_mod_t{
            .srca = {.incr = 0},
            .srcb = {.incr = 0},
            .dest = {.incr = 0},
        }
            .set(ADDR_MOD_1);
    }
}

template <EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void deepseek_moe_gate_eltwise_binary_reuse_dest_as_src() {
    if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA) {
        TTI_STALLWAIT(
            p_stall::STALL_MATH,
            p_stall::MATH | p_stall::WAIT_SFPU |
                p_stall::SRCA_VLD);  // MOVD2A for a whole face assumes unpacker will set a dummy
                                     // data_valid, so we want to wait on that. MATH: this sequence replays as the MOP's
                                     // start op right after its end op cleared both banks; the flip must land before
                                     // SRCA_VLD is sampled.
        TTI_MOVD2A(0, p_mova2d::MATH_HALO_ROWS + 0, ADDR_MOD_1, p_movd2a::MOV_4_ROWS, 0);
        TTI_MOVD2A(0, p_mova2d::MATH_HALO_ROWS + 4, ADDR_MOD_1, p_movd2a::MOV_4_ROWS, 4);
        TTI_MOVD2A(0, p_mova2d::MATH_HALO_ROWS + 8, ADDR_MOD_1, p_movd2a::MOV_4_ROWS, 8);
        TTI_MOVD2A(0, p_mova2d::MATH_HALO_ROWS + 12, ADDR_MOD_1, p_movd2a::MOV_4_ROWS, 12);
    } else if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB) {
        TTI_STALLWAIT(
            p_stall::STALL_MATH,
            p_stall::MATH | p_stall::WAIT_SFPU |
                p_stall::SRCB_VLD);  // MOVD2B for a whole face assumes unpacker will set a dummy
                                     // data_valid, so we want to wait on that. MATH: this sequence replays as the MOP's
                                     // start op right after its end op cleared both banks; the flip must land before
                                     // SRCB_VLD is sampled.
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 0, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 8, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 12, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 12);
    }
}

template <EltwiseBinaryType eltwise_binary_type, DstSync Dst, bool is_fp32_dest_acc_en, MathFidelity math_fidelity>
inline void _llk_math_deepseek_moe_gate_eltwise_binary_(
    const std::uint32_t num_faces, std::uint32_t dst_index, const bool clear_fp32_dst_acc) {
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    constexpr std::uint32_t ZERO_ACC_MODE = p_zeroacc::CLR_16;
    static_assert(
        !(eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity),
        "High fidelity is not supported for ELWMUL");

    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL)) {
        ckernel_template::run();
    }
    math::clear_dst_reg_addr();
}

template <EltwiseBinaryType eltwise_binary_type, DeepseekMoeGateEltwiseBinaryMode mode, MathFidelity math_fidelity>
inline void deepseek_moe_gate_eltwise_binary_configure_mop(
    const std::uint32_t acc_to_dest = 0, const std::uint32_t num_faces = 4) {
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    const std::uint32_t addr_mod = ADDR_MOD_0;
    constexpr std::uint32_t innerloop = 16 >> 3;  // 8 rows per eltwise op at a time.
    std::uint32_t outerloop = num_faces;
    const auto broadcast_type = p_elwise::SRCB_NO_BCAST;

    constexpr std::uint32_t dst_tile_offset = 64;  // 1 tile x 64 rows per tile
    constexpr std::uint32_t dst_math_offset = 2 * dst_tile_offset;

    std::uint32_t math_op;

    // Hardcode the math ops in _llk_math_deepseek_moe_gate_eltwise_binary_ since we only have 1 face
    if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWADD) {
        math_op = TT_OP_ELWADD(0, acc_to_dest, broadcast_type, addr_mod, dst_math_offset);

    } else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWSUB) {
        math_op = TT_OP_ELWSUB(0, acc_to_dest, broadcast_type, addr_mod, dst_math_offset);
    } else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL) {
        static_assert(!high_fidelity, "High fidelity is not supported for ELWMUL");
        math_op = TT_OP_ELWMUL(0, 0, broadcast_type, addr_mod, dst_math_offset);
    }
    if constexpr (mode == DeepseekMoeGateEltwiseBinaryMode::RELOAD) {
        load_replay_buf(
            ckernel::math::replay_buf_offset,  // replay buffer offset
            5,
            [] { deepseek_moe_gate_eltwise_binary_reuse_dest_as_src<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(); });
        std::uint32_t replay_instr = TT_OP_REPLAY(math::replay_buf_offset, 5, 0, 0);
        ckernel_template tmp(outerloop, innerloop, math_op);
        tmp.set_start_op(replay_instr);
        tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
        tmp.program();
    } else {
        // Copy the whole face, then drain the FPU before the eltwise op. Without the stall, a copy that follows an fp32
        // DEST op can leave some FPU lanes accumulating too high in 16-bit DEST until the next fp32 DEST op. The stall
        // is an empirical fix, the root cause is unknown.
        load_replay_buf(
            ckernel::math::replay_buf_offset,  // replay buffer offset
            3,
            [] {
                TTI_MOVA2D(0, 0, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 0);
                TTI_MOVA2D(0, 8, ADDR_MOD_1, p_mova2d::MOV_8_ROWS, 8);
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH);
            });
        std::uint32_t replay_instr = TT_OP_REPLAY(math::replay_buf_offset, 3, 0, 0);
        ckernel_template tmp(outerloop, innerloop, math_op);
        tmp.set_start_op(replay_instr);
        tmp.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_AB, p_setrwc::CR_AB, 0, 0, 0, p_setrwc::SET_AB));
        tmp.program();
    }
}

template <EltwiseBinaryType eltwise_binary_type, DeepseekMoeGateEltwiseBinaryMode mode, MathFidelity math_fidelity>
inline void _llk_math_deepseek_moe_gate_eltwise_binary_init_(
    const std::uint32_t num_faces, const std::uint32_t acc_to_dest) {
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    deepseek_moe_gate_eltwise_binary_configure_addrmod<eltwise_binary_type>();

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL)) {
        deepseek_moe_gate_eltwise_binary_configure_mop<eltwise_binary_type, mode, math_fidelity>(
            acc_to_dest, num_faces);
    }

    TTI_SETC16(CLR_DVALID_SrcA_Disable_ADDR32, 0);

    math::reset_counters(p_setrwc::SET_ABD_F);
}

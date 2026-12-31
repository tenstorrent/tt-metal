// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

enum class GeneralizedMoeGateEltwiseBinaryMode
{
    COPY,
    RELOAD,
};

namespace hal_lib
{
namespace generalized_moe_gate
{
// Replay range of the DEST -> SrcA face reload: one stall and four four-row MOVD2A.
inline constexpr hal::replay::BufferRange REPLAY_RELOAD {ckernel::math::replay_buf_offset, 5};

// Replay range of the face copy: two MOVA2D and one stall. Without the stall, a copy that follows an fp32 DEST op can leave
// some FPU lanes accumulating too high in 16-bit DEST until the next fp32 DEST op. The stall is an empirical fix, the root
// cause is unknown: tt-metal#72127.
inline constexpr hal::replay::BufferRange REPLAY_COPY {ckernel::math::replay_buf_offset, 3};

// The two halves of a SrcA face into Dest.
inline constexpr hal::move::Transfer<hal::move::SrcA, hal::move::Dst> SRCA_ROWS_0_7_TO_DEST {
    .from_row = 0, .to_row = 0, .number_of_rows = hal::move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod1};
inline constexpr hal::move::Transfer<hal::move::SrcA, hal::move::Dst> SRCA_ROWS_8_15_TO_DEST {
    .from_row = 8, .to_row = 8, .number_of_rows = hal::move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod1};

inline constexpr std::uint32_t SETRWC_CLR_AB_CR_AB =
    hal::counters::rwc::MathCounter {
        .src_a = hal::counters::rwc::AdvanceAndReset(0),
        .src_b = hal::counters::rwc::AdvanceAndReset(0),
        .flip  = hal::counters::rwc::Src::A | hal::counters::rwc::Src::B}
        .operation();

// Dest face 0 back into SrcA face 0, for reusing Dest as the SrcA operand.
inline constexpr hal::move::Span<hal::move::Dst, hal::move::SrcA> DEST_FACE0_TO_SRCA {
    .from_row         = hal::move::face(0).row(0),
    .to_row           = hal::move::face(0).row(0),
    .rows             = hal::move::rows::Face,
    .address_modifier = hal::AddressModifier::AddrMod1};
} // namespace generalized_moe_gate
} // namespace hal_lib

// local function declarations
template <EltwiseBinaryType eltwise_binary_type>
inline void generalized_moe_gate_eltwise_binary_configure_addrmod()
{
    namespace addr_mod = hal_lib::addr_mod;

    // Use srcA for data movement
    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        constexpr addr_mod::Math step_rows {.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 8}};
        constexpr addr_mod::Math hold {};
        addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();
        addr_mod::set<hal::AddressModifier::AddrMod1, hold>();
    }
}

template <EltwiseBinaryType eltwise_binary_type, DstSync Dst, bool is_fp32_dest_acc_en, MathFidelity math_fidelity>
inline void _llk_math_generalized_moe_gate_eltwise_binary_(const std::uint32_t num_faces, std::uint32_t dst_index)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    // bf16-only gate op (downstream topk static_asserts !is_fp32_dest_acc_en, and the idx|score 16-bit
    // packing needs bf16 DEST), so there is no fp32 dest accumulator to clear — unlike the standard
    // eltwise_binary, this op takes no clear_fp32_dst_acc / ZERO_ACC_MODE.
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    static_assert(!(eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity), "High fidelity is not supported for ELWMUL");

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    hal_lib::clear_dst_reg_addr();
}

template <EltwiseBinaryType eltwise_binary_type, GeneralizedMoeGateEltwiseBinaryMode mode, MathFidelity math_fidelity>
inline void generalized_moe_gate_eltwise_binary_configure_mop(const std::uint32_t acc_to_dest = 0, const std::uint32_t num_faces = 4)
{
    namespace mop                  = hal::mop;
    namespace fpu                  = hal::fpu;
    namespace replay               = hal::replay;
    namespace sync                 = hal::sync;
    namespace generalized_moe_gate = hal_lib::generalized_moe_gate;

    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(acc_to_dest <= 1, "acc_to_dest is the one-bit ELW dest-accumulate field");
    constexpr bool high_fidelity        = is_high_fidelity(math_fidelity);
    const hal::AddressModifier addr_mod = hal::AddressModifier::AddrMod0;
    constexpr std::uint32_t innerloop   = 16 >> 3; // 8 rows per eltwise op at a time.
    std::uint32_t outerloop             = num_faces;

    constexpr std::uint32_t dst_tile_offset = 64; // 1 tile x 64 rows per tile
    constexpr std::uint32_t dst_math_offset = 2 * dst_tile_offset;

    // TODO: Probably not worth it to use a replay buffer/mop for this
    // Just hardcode the math ops in _llk_math_generalized_moe_gate_eltwise_binary_ since we only have 1 face
    // The MOP's math op: ELWADD, ELWSUB or ELWMUL into Dest at dst_math_offset, no SrcB broadcast, sources kept.
    static_assert(
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
            (eltwise_binary_type == EltwiseBinaryType::ELWMUL),
        "eltwise_binary_type must be ELWADD, ELWSUB, or ELWMUL");
    static_assert(!(eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity), "High fidelity is not supported for ELWMUL");
    constexpr fpu::EltwiseOperation operation = (eltwise_binary_type == EltwiseBinaryType::ELWADD)   ? fpu::EltwiseOperation::Add
                                                : (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ? fpu::EltwiseOperation::Subtract
                                                                                                     : fpu::EltwiseOperation::Multiply;
    // acc_to_dest is the one-bit ELW dest-accumulate field (asserted above); ELWMUL always overwrites Dest.
    const fpu::DestWriteMode dest_write =
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL) ? fpu::DestWriteMode::Overwrite : static_cast<fpu::DestWriteMode>(acc_to_dest);
    const hal::Operation math_op = fpu::MatrixUnit.operation().eltwise(fpu::Eltwise {
        .operation        = operation,
        .broadcast        = fpu::SrcBBroadcast::None,
        .dest_write       = dest_write,
        .address_modifier = addr_mod,
        .dest_row_offset  = dst_math_offset,
        .release          = fpu::SourceRelease::None});

    if constexpr (mode == GeneralizedMoeGateEltwiseBinaryMode::RELOAD)
    {
        // Record (without executing) the 5 instructions that move a whole face from DEST to SRCA, then
        // replay them as the mop's start op. The count below must match the 5 instructions recorded here.
        replay::record<generalized_moe_gate::REPLAY_RELOAD>(
            []
            {
                // MOVD2A for a whole face assumes unpacker will set a dummy data_valid, so we want to wait on that.
                // MATH: this sequence replays as the MOP's start op right after its end op cleared both banks; the
                // flip must land before SRCA_VLD is sampled.
                sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle | sync::StallCondition::SrcAValid>();
                hal_lib::move<generalized_moe_gate::DEST_FACE0_TO_SRCA>();
            });
        constexpr std::uint32_t replay_instr = replay::get_operation(generalized_moe_gate::REPLAY_RELOAD);
        mop::program(mop::loop(outerloop, replay_instr, mop::loop(innerloop, math_op), generalized_moe_gate::SETRWC_CLR_AB_CR_AB));
    }
    else
    {
        replay::record<generalized_moe_gate::REPLAY_COPY>(
            []
            {
                fpu::MatrixUnit.transfer<generalized_moe_gate::SRCA_ROWS_0_7_TO_DEST>();
                fpu::MatrixUnit.transfer<generalized_moe_gate::SRCA_ROWS_8_15_TO_DEST>();
                sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle>();
            });
        constexpr std::uint32_t replay_instr = replay::get_operation(generalized_moe_gate::REPLAY_COPY);
        mop::program(mop::loop(outerloop, replay_instr, mop::loop(innerloop, math_op), generalized_moe_gate::SETRWC_CLR_AB_CR_AB));
    }
}

template <EltwiseBinaryType eltwise_binary_type, GeneralizedMoeGateEltwiseBinaryMode mode, MathFidelity math_fidelity>
inline void _llk_math_generalized_moe_gate_eltwise_binary_init_(const std::uint32_t num_faces, const std::uint32_t acc_to_dest)
{
    namespace cfg = hal::cfg;

    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    generalized_moe_gate_eltwise_binary_configure_addrmod<eltwise_binary_type>();

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        generalized_moe_gate_eltwise_binary_configure_mop<eltwise_binary_type, mode, math_fidelity>(acc_to_dest, num_faces);
    }

    hal_lib::enable_src_dvalid_clear();

    hal_lib::reset_counters_abd_f();
}

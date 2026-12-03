// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

namespace hal_lib::rmsnorm
{
namespace cfg = hal::cfg;

// TT_OP_ELW{ADD,SUB,MUL}(clear_dvalid, acc_to_dest, SRCB_BCAST_ALL, addr_mod, 0). acc_to_dest is a runtime argument
// of the MOP config, as in production.
template <EltwiseBinaryType eltwise_binary_type, hal::fpu::SourceRelease release, hal::AddressModifier addr_mod>
inline __attribute__((always_inline)) std::uint32_t elw_bcast_scalar(const std::uint32_t acc_to_dest)
{
    constexpr hal::fpu::EltwiseOperation operation = (eltwise_binary_type == EltwiseBinaryType::ELWADD)   ? hal::fpu::EltwiseOperation::Add
                                                     : (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ? hal::fpu::EltwiseOperation::Subtract
                                                                                                          : hal::fpu::EltwiseOperation::Multiply;
    return hal::fpu::MatrixUnit.operation().eltwise(hal::fpu::Eltwise {
        .operation        = operation,
        .broadcast        = hal::fpu::SrcBBroadcast::Scalar,
        .dest_write       = acc_to_dest ? hal::fpu::DestWriteMode::Accumulate : hal::fpu::DestWriteMode::Overwrite,
        .address_modifier = addr_mod,
        .dest_row_offset  = 0,
        .release          = release});
}

} // namespace hal_lib::rmsnorm

// Clear one reused product slot without touching the cross-chunk accumulator.
// mul_reduce_scalar_init must have configured the non-incrementing ADDR_MOD_1.
template <std::uint32_t dst_capacity, bool is_fp32_dest_acc_en>
inline void _llk_math_rmsnorm_clear_product_tile_(const std::uint32_t dst_index)
{
    static_assert(dst_capacity >= 2 && dst_capacity <= 8);
    LLK_ASSERT(dst_index < dst_capacity - 1, "product clear must preserve the accumulator");

    // Finish the preceding chunk's SFPU read before clearing its product slots.
    namespace sync = hal::sync;
    namespace tr   = hal::tensix_registers;
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle>();
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    constexpr std::uint32_t tiles_per_bank = is_fp32_dest_acc_en ? 4 : 8;
    const std::uint32_t local_tile         = dst_index & (tiles_per_bank - 1);
    // ZEROACC selects the bank from the destination offset. Face indices must
    // stay bank-relative, including slots 4..6 with FP32/full-dest sync.
    // Keep the offset at the tile start: advancing it face-by-face can trigger
    // Blackhole's CLR_16 bank-selection issue (tt-metal#53693).
#pragma GCC unroll 4
    for (std::uint32_t face = 0; face < 4; ++face)
    {
        tr::Dst.mark_invalid(tr::DstMarkInvalid {
            .scope            = tr::ZeroScope::Face,
            .index            = get_dest_index_in_faces(local_tile, face),
            .width            = is_fp32_dest_acc_en ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16,
            .address_modifier = hal::AddressModifier::AddrMod1});
    }
}

template <EltwiseBinaryType eltwise_binary_type, std::uint32_t num_tiles, MathFidelity math_fidelity>
inline void rmsnorm_bcast_scalar_dest_reuse_configure_mop(const std::uint32_t num_faces = 4, const std::uint32_t acc_to_dest = 0)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    // Production also computes innerloop / outerloop / addr_mod locals that no instruction uses.

    // Scalar broadcast should not Clear B within a mop.  This is controlled outside of MOP.
    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        const std::uint32_t last =
            hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod3>(acc_to_dest);
        auto mop = hal::mop::loop(
                       num_tiles,
                       hal::mop::loop(
                           num_faces,
                           hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>(acc_to_dest),
                           hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod2>(acc_to_dest)))
                       .patch(hal::mop::last_outer, last);
        // With one outer iteration the last_inner op is never issued (production still stores it there).
        if constexpr (num_tiles > 1)
        {
            mop = mop.patch(hal::mop::last_inner, last);
        }
        hal::mop::program(mop);
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        if constexpr (high_fidelity)
        {
            auto mop = hal::mop::loop(
                           num_faces,
                           hal::mop::loop(
                               to_underlying(math_fidelity),
                               hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>(0),
                               hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::None, hal::AddressModifier::AddrMod2>(0)))
                           .patch(
                               hal::mop::last_outer,
                               hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod4>(0));
            // With one outer iteration (num_faces == 1) the last_inner op is never issued (production still stores it there).
            if (num_faces > 1)
            {
                mop = mop.patch(
                    hal::mop::last_inner,
                    hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod3>(0));
            }
            hal::mop::program(mop);
        }
        else
        {
            const std::uint32_t last =
                hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod3>(0);
            auto mop = hal::mop::loop(
                           num_tiles,
                           hal::mop::loop(
                               num_faces,
                               hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::None, hal::AddressModifier::AddrMod0>(0),
                               hal_lib::rmsnorm::elw_bcast_scalar<eltwise_binary_type, hal::fpu::SourceRelease::SrcA, hal::AddressModifier::AddrMod2>(0)))
                           .patch(hal::mop::last_outer, last);
            if constexpr (num_tiles > 1)
            {
                mop = mop.patch(hal::mop::last_inner, last);
            }
            hal::mop::program(mop);
        }
    }
}

inline void rmsnorm_bcast_scalar_reuse_dest_as_src()
{
    namespace sync = hal::sync;
    namespace move = hal::move;
    // MOVD2B for a whole face assumes unpacker will set a dummy data_valid, so we want to wait on that
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
    hal::fpu::MatrixUnit.transfer<move::Transfer<move::Dst, move::SrcB> {
        .from_row = 0, .to_row = hal::move::face(0).row(0), .number_of_rows = move::rows::One, .address_modifier = hal::AddressModifier::AddrMod1}>();
}

/**
 * @brief Output[tile] = SrcA[tile] (+, -, *) scalar for num_tiles tiles, the scalar being element [0] of the DEST
 * tile at src_index, moved into SrcB by MOVD2B and broadcast by the FPU op.
 *
 * @tparam eltwise_binary_type: FPU op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam num_tiles: Tiles the MOP walks per call (matches the unpack init).
 * @tparam clear_dest: ZEROACC every tile of the DEST section between the MOVD2B and the MOP. ELWMUL accumulates
 *         into DEST, so set it unless the output tiles are already zero (and no other tile in the section is live).
 * @param src_index: DEST tile holding the scalar.
 * @param dst_index: DEST tile the first output lands in.
 * @note No op that leaves the Src zero-substitution flag at keep (copy_init / datacopy) may run between
 *       @ref _llk_math_rmsnorm_bcast_scalar_dest_reuse_init_ and this call: the MOP would keep denormal
 *       Src operands it should flush. Checked on entry under LLK asserts.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    std::uint32_t num_tiles,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    bool clear_dest = false>
inline void _llk_math_rmsnorm_bcast_scalar_dest_reuse_(std::uint32_t src_index, std::uint32_t dst_index)
{
    namespace tr                  = hal::tensix_registers;
    namespace rwc                 = hal::counters::rwc;
    constexpr bool high_fidelity  = is_high_fidelity(math_fidelity);
    constexpr tr::DestWidth width = is_fp32_dest_acc_en ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;

    // The init re-established the operand-driven flag; an op issued between it and this call must not have
    // left keep behind, or the MOP keeps the denormal Src operands it should flush (fires only under LLK asserts).
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "rmsnorm_bcast_scalar_dest_reuse: Src zero-substitution flag does not hold the operand-driven value; an op between the init "
        "and this call left it at keep");

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(src_index);
    rmsnorm_bcast_scalar_reuse_dest_as_src();
    if constexpr (clear_dest)
    {
        if constexpr (Dst == DstSync::SyncFull)
        {
            tr::Dst.mark_invalid<tr::DstMarkInvalid {
                .scope = tr::ZeroScope::All, .index = 0, .width = width, .address_modifier = hal::AddressModifier::AddrMod1}>();
        }
        else
        {
            static_assert(Dst == DstSync::SyncHalf);
            tr::Dst.mark_invalid(
                tr::DstMarkInvalid {.scope = tr::ZeroScope::Half, .index = dest_offset_id, .width = width, .address_modifier = hal::AddressModifier::AddrMod1});
        }
    }
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        // Row and no broadcasted behaves similarly
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        if constexpr (high_fidelity)
        {
            for (std::uint32_t tile_num = 0; tile_num < num_tiles; tile_num++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
        }
        else
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
    }
    // Manually clear B once mop is done for scaler bcast
    rwc::set<rwc::MathCounter {.dest = rwc::Set(0), .flip = rwc::Src::B}>();
}

template <EltwiseBinaryType eltwise_binary_type, MathFidelity math_fidelity>
inline void rmsnorm_bcast_scalar_dest_reuse_configure_addrmod(const std::uint32_t num_faces)
{
    namespace cfg                              = hal::cfg;
    namespace addr_mod                         = hal_lib::addr_mod;
    constexpr bool high_fidelity               = is_high_fidelity(math_fidelity);
    constexpr std::uint32_t fidelity_increment = high_fidelity ? 1 : 0;
    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        // Use srcA for data movement
        constexpr addr_mod::Math step_rows {.srca = {.incr = 8}, .dest = {.incr = 8}};
        constexpr addr_mod::Math hold {};
        addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();
        addr_mod::set<hal::AddressModifier::AddrMod1, hold>();
        // addr_mod_t truncates the Dest increment (int16) to its 10-bit field.
        const std::uint32_t face_step = static_cast<std::uint32_t>(static_cast<std::int16_t>(8 + (4 - num_faces) * 16)) & 0x3FF;

        if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity)
        {
            constexpr addr_mod::Math rewind_sources_next_fidelity_phase {
                .srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = fidelity_increment}};
            constexpr addr_mod::Math rewind_sources_next_8_rows {
                .srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 8, .c2cr = 1}, .fidelity = {.clr = 1}};
            // Dest increment comes from face_step at runtime.
            constexpr addr_mod::Math rewind_sources_next_face {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.c2cr = 1}, .fidelity = {.clr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod2, rewind_sources_next_fidelity_phase>();
            addr_mod::set<hal::AddressModifier::AddrMod3, rewind_sources_next_8_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod4, rewind_sources_next_face>(face_step);
        }
        else
        {
            constexpr addr_mod::Math rewind_sources_next_8_rows {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 8}};
            // Dest increment comes from face_step at runtime.
            constexpr addr_mod::Math rewind_sources_next_face {.srca = {.clr = 1}, .srcb = {.clr = 1}};
            addr_mod::set<hal::AddressModifier::AddrMod2, rewind_sources_next_8_rows>();
            addr_mod::set<hal::AddressModifier::AddrMod3, rewind_sources_next_face>(face_step);
        }
    }
}

/**
 * @brief Initialize the FPU for @ref _llk_math_rmsnorm_bcast_scalar_dest_reuse_: addr-mods and the num_tiles MOP.
 *
 * @tparam eltwise_binary_type: FPU op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam num_tiles: Tiles the MOP walks per call.
 * @param num_faces: Faces per tile (1, 2 or 4).
 * @param acc_to_dest: Dest-accumulate field of the ELWADD/ELWSUB MOP instructions.
 * @note Establishes the operand-driven default Src zero-substitution state, which the execute asserts under
 *       LLK asserts; an op that leaves it at keep (copy_init / datacopy) must be followed by this init again.
 *       Pairs with @ref _llk_unpack_A_rmsnorm_init_ on the unpack thread.
 */
template <EltwiseBinaryType eltwise_binary_type, std::uint32_t num_tiles, MathFidelity math_fidelity>
inline void _llk_math_rmsnorm_bcast_scalar_dest_reuse_init_(const std::uint32_t num_faces, const std::uint32_t acc_to_dest)
{
    namespace cfg = hal::cfg;
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    rmsnorm_bcast_scalar_dest_reuse_configure_addrmod<eltwise_binary_type, math_fidelity>(num_faces);

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        rmsnorm_bcast_scalar_dest_reuse_configure_mop<eltwise_binary_type, num_tiles, math_fidelity>(num_faces, acc_to_dest);
    }

    // Both fields of the word
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());

    hal_lib::reset_counters_abd_f(); // math::reset_counters(p_setrwc::SET_ABD_F)

    // ELWADD/ELWMUL/ELWSUB read the Src zero-substitution flag and the addr-mod/MOP setup above does not touch
    // it, so re-establish the operand-driven DEFAULT here -- otherwise a preceding copy_init/datacopy op that
    // left PRESERVE leaks into the MOP (denormal Src results differ). Mirrors _llk_math_eltwise_binary_init_.
    ckernel::math::_configure_default_zero_flag_state_();
}

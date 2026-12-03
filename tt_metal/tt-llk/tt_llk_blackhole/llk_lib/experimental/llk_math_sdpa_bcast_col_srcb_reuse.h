// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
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
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

// Helpers shared by the four SDPA math headers. The block is identical in each of them; the guard keeps a translation
// unit that includes several to one definition.
#ifndef HAL_PORT_SDPA_ADDR_MOD_DEFINED_
#define HAL_PORT_SDPA_ADDR_MOD_DEFINED_

namespace hal_lib
{

inline void sdpa_post_fpu_sfpu()
{
    namespace sync = hal::sync;
    static_assert(ckernel::semaphore::FPU_SFPU == 0, "FPU_SFPU is semaphore 0");
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle>();
    sync::semaphore::post<sync::Semaphore::S0>();
}

// The SDPA preambles' optional dest clear.
template <DstSync DST, bool IS_FP32_MATH_DEST_EN>
inline void sdpa_clear_dest()
{
    namespace tr                  = hal::tensix_registers;
    constexpr tr::DestWidth width = IS_FP32_MATH_DEST_EN ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;
    if constexpr (DST == DstSync::SyncFull)
    {
        tr::Dst
            .mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .index = 0, .width = width, .address_modifier = hal::AddressModifier::AddrMod1}>();
    }
    else
    {
        static_assert(DST == DstSync::SyncHalf);
        tr::Dst.mark_invalid(tr::DstMarkInvalid {
            .scope = tr::ZeroScope::Half, .index = ckernel::dest_offset_id, .width = width, .address_modifier = hal::AddressModifier::AddrMod1});
    }
}

} // namespace hal_lib
#endif // HAL_PORT_SDPA_ADDR_MOD_DEFINED_

namespace hal_lib
{
template <EltwiseBinaryType eltwise_binary_type>
constexpr std::uint32_t sdpa_bcast_col_elw(const hal::fpu::SourceRelease release, const hal::fpu::DestWriteMode dest_write, const hal::AddressModifier addr_mod)
{
    constexpr hal::fpu::EltwiseOperation operation = (eltwise_binary_type == EltwiseBinaryType::ELWADD)   ? hal::fpu::EltwiseOperation::Add
                                                     : (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ? hal::fpu::EltwiseOperation::Subtract
                                                                                                          : hal::fpu::EltwiseOperation::Multiply;
    return hal::fpu::MatrixUnit.operation().eltwise(hal::fpu::Eltwise {
        .operation        = operation,
        .broadcast        = hal::fpu::SrcBBroadcast::Column,
        .dest_write       = dest_write,
        .address_modifier = addr_mod,
        .dest_row_offset  = 0,
        .release          = release});
}
} // namespace hal_lib

template <EltwiseBinaryType eltwise_binary_type, std::uint32_t num_tiles, MathFidelity math_fidelity>
inline void sdpa_bcast_col_srcb_reuse_configure_mop(const std::uint32_t num_faces = 4)
{
    LLK_ASSERT(num_faces == 2, "num_faces must be 1, 2, or 4");
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    // Scalar broadcast should not Clear B within a mop.  This is controlled outside of MOP.
    //
    // ADD/SUB: the execute runs this MOP twice over the same dest rows (pass 1 ends on ADDR_MOD_3, which returns dest
    // to row 0 and advances SrcB to the second column source), so the dest-accumulate bit is always set; without it
    // pass 2 would overwrite pass 1. The output tiles must therefore be zero on entry, as for MUL, whose ELWMUL
    // accumulates into dest regardless of that bit (see the init doc).
    //
    // The expander never issues the last_inner op with an outer count of 1, so the HAL does not patch it then (num_tiles == 1).
    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        const std::uint32_t op = hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(
            hal::fpu::SourceRelease::SrcA, hal::fpu::DestWriteMode::Accumulate, hal::AddressModifier::AddrMod0);
        const std::uint32_t op_inner = hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(
            hal::fpu::SourceRelease::SrcA, hal::fpu::DestWriteMode::Accumulate, hal::AddressModifier::AddrMod2);
        const std::uint32_t op_outer = hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(
            hal::fpu::SourceRelease::SrcA, hal::fpu::DestWriteMode::Accumulate, hal::AddressModifier::AddrMod3);
        if constexpr (num_tiles > 1)
        {
            hal::mop::program(
                hal::mop::loop(num_tiles, hal::mop::loop(num_faces, op)).patch(hal::mop::last_outer, op_outer).patch(hal::mop::last_inner, op_inner));
        }
        else
        {
            hal::mop::program(hal::mop::loop(num_tiles, hal::mop::loop(num_faces, op)).patch(hal::mop::last_outer, op_outer));
        }
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        const std::uint32_t op_inner =
            hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(hal::fpu::SourceRelease::SrcA, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod2);
        const std::uint32_t op_outer =
            hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(hal::fpu::SourceRelease::SrcA, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod3);
        if constexpr (high_fidelity)
        {
            // num_faces == 2, so last_inner is issued.
            const std::uint32_t op = hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(
                hal::fpu::SourceRelease::None, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod0);
            hal::mop::program(hal::mop::loop(num_faces, hal::mop::loop(to_underlying(math_fidelity), op))
                                  .patch(hal::mop::last_outer, op_outer)
                                  .patch(hal::mop::last_inner, op_inner));
        }
        else
        {
            const std::uint32_t op = hal_lib::sdpa_bcast_col_elw<eltwise_binary_type>(
                hal::fpu::SourceRelease::SrcA, hal::fpu::DestWriteMode::Overwrite, hal::AddressModifier::AddrMod0);
            if constexpr (num_tiles > 1)
            {
                hal::mop::program(
                    hal::mop::loop(num_tiles, hal::mop::loop(num_faces, op)).patch(hal::mop::last_outer, op_outer).patch(hal::mop::last_inner, op_inner));
            }
            else
            {
                hal::mop::program(hal::mop::loop(num_tiles, hal::mop::loop(num_faces, op)).patch(hal::mop::last_outer, op_outer));
            }
        }
    }
}

template <DstSync DST, bool IS_FP32_MATH_DEST_EN, bool clear_dest = false>
inline void _llk_math_sdpa_bcast_col_srcb_reuse_preamble_()
{
    namespace sync = hal::sync;
    namespace move = hal::move;
    // MOVD2B for a whole face assumes unpacker will set a dummy data_valid, so we want to wait on that
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    // Dst face 0, rows 0..7 -> SrcB face 0, rows 0..7, then Dst face 4, rows 0..7 -> SrcB face 0, rows 8..15: four MOVD2B
    hal_lib::move<move::Span<move::Dst, move::SrcB> {
        .from_row = move::face(0).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod1}>();
    hal_lib::move<move::Span<move::Dst, move::SrcB> {
        .from_row = move::face(4).row(0), .to_row = move::face(0).row(8), .rows = move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod1}>();
    if constexpr (clear_dest)
    {
        hal_lib::sdpa_clear_dest<DST, IS_FP32_MATH_DEST_EN>();
    }
}

inline void _llk_math_sdpa_bcast_col_srcb_reuse_postamble_()
{
    namespace rwc = hal::counters::rwc;
    rwc::set<rwc::MathCounter {.src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
}

template <
    EltwiseBinaryType eltwise_binary_type,
    std::uint32_t num_tiles,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    bool clear_dest = false>
inline void _llk_math_sdpa_bcast_col_srcb_reuse_(std::uint32_t dst_index)
{
    namespace rwc = hal::counters::rwc;

    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    rwc::set<rwc::MathCounter {.src_b = rwc::Set(0), .dest = rwc::Set(0)}>();

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        // Row and no broadcasted behaves similarly
        if constexpr (high_fidelity)
        {
            for (std::uint32_t tile_num = 0; tile_num < num_tiles; tile_num++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
            rwc::set<rwc::MathCounter {.src_b = rwc::Set(8), .dest = rwc::Set(0)}>();
        }
        else
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
    }

    if constexpr ((eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB))
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    else if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL)
    {
        // Row and no broadcasted behaves similarly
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
}

namespace hal_lib
{
// sdpa_bcast_col_srcb_reuse_configure_addrmod for one compile-time num_faces (the ADDR_MOD_3 Dest increment depends on it).
template <EltwiseBinaryType eltwise_binary_type, MathFidelity math_fidelity, bool dense, std::uint32_t num_faces>
inline void sdpa_bcast_col_srcb_reuse_addrmod()
{
    constexpr std::uint32_t FIDELITY_INCREMENT = 1;
    constexpr bool high_fidelity               = is_high_fidelity(math_fidelity);
    constexpr std::uint32_t num_dest_faces     = dense ? 2 : 4;
    constexpr std::uint32_t face_step =
        static_cast<std::uint32_t>(16 + (static_cast<std::int32_t>(num_dest_faces) - static_cast<std::int32_t>(num_faces)) * 16);

    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod1, hold>();

    if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity)
    {
        constexpr addr_mod::Math rewind_dest_next_fidelity {.dest = {.cr = 1}, .fidelity = {.incr = FIDELITY_INCREMENT}};
        addr_mod::set<hal::AddressModifier::AddrMod0, rewind_dest_next_fidelity>();
        constexpr addr_mod::Math next_dest_face_reset_fidelity {.dest = {.incr = 16, .c2cr = 1}, .fidelity = {.clr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod2, next_dest_face_reset_fidelity>();
        constexpr addr_mod::Math next_dest_tile_reset_fidelity {.dest = {.incr = face_step & 0x3FF, .c2cr = 1}, .fidelity = {.clr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod3, next_dest_tile_reset_fidelity>();
    }
    else
    {
        constexpr addr_mod::Math next_dest_face {.dest = {.incr = 16}};
        addr_mod::set<hal::AddressModifier::AddrMod0, next_dest_face>();
        constexpr addr_mod::Math next_dest_tile {.dest = {.incr = face_step & 0x3FF}};
        addr_mod::set<hal::AddressModifier::AddrMod2, next_dest_tile>();
        constexpr addr_mod::Math next_srcb_rows_reset_dest {.srcb = {.incr = 8}, .dest = {.clr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod3, next_srcb_rows_reset_dest>();
    }
}
} // namespace hal_lib

template <EltwiseBinaryType eltwise_binary_type, MathFidelity math_fidelity, bool dense = false>
inline void sdpa_bcast_col_srcb_reuse_configure_addrmod(const std::uint32_t num_faces)
{
    if constexpr (dense)
    {
        LLK_ASSERT(num_faces == 2, "num_faces must be 2 for dense packing");
    }
    // Use srcA for data movement
    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        // One arm per num_faces: every addrmod field must be a compile-time constant for the immediate SETC16, as
        // production's TTI_SETC16 requires (it compiles only where num_faces folds to a constant).
        switch (num_faces)
        {
            case 1:
                hal_lib::sdpa_bcast_col_srcb_reuse_addrmod<eltwise_binary_type, math_fidelity, dense, 1>();
                break;
            case 2:
                hal_lib::sdpa_bcast_col_srcb_reuse_addrmod<eltwise_binary_type, math_fidelity, dense, 2>();
                break;
            default:
                hal_lib::sdpa_bcast_col_srcb_reuse_addrmod<eltwise_binary_type, math_fidelity, dense, 4>();
                break;
        }
    }
}

/**
 * @brief Configure the math thread for the SrcB-reuse column-broadcast op: Dest = A0 op bcast_col(P1) + A1 op bcast_col(P2).
 *
 * Programs the address modifiers and the MOP that the execute runs twice over the same dest rows, once per column
 * source held in SrcB.
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam num_tiles: Number of dest tiles processed per execute call.
 * @tparam math_fidelity: Math fidelity of the ELWMUL path; a high fidelity selects the fidelity-phase MOP.
 * @tparam dense: Place two-face tiles back to back in dest (requires num_faces == 2), values = <true/false>
 * @param num_faces: Faces per operand tile; the MOP currently requires 2.
 * @note Call this before @ref _llk_math_sdpa_bcast_col_srcb_reuse_preamble_ and
 *       @ref _llk_math_sdpa_bcast_col_srcb_reuse_, and run @ref _llk_math_sdpa_bcast_col_srcb_reuse_postamble_ after.
 * @note On the unpack thread, pair with @ref _llk_unpack_A_sdpa_init_ and issue
 *       @ref _llk_unpack_A_sdpa_set_srcb_dummy_valid_ before the operand unpacks.
 * @note The MOP accumulates into DEST for every op, so the output tiles must be zero on entry: a freshly released
 *       dest section, or clear_dest = true on @ref _llk_math_sdpa_bcast_col_srcb_reuse_preamble_ (which zeroes the
 *       whole dest half under SyncHalf, or all of dest under SyncFull, not only the output tiles).
 */
template <EltwiseBinaryType eltwise_binary_type, std::uint32_t num_tiles, MathFidelity math_fidelity, bool dense = false>
inline void _llk_math_sdpa_bcast_col_srcb_reuse_init_(const std::uint32_t num_faces)
{
    namespace cfg = hal::cfg;
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    sdpa_bcast_col_srcb_reuse_configure_addrmod<eltwise_binary_type, math_fidelity, dense>(num_faces);

    if constexpr (
        (eltwise_binary_type == EltwiseBinaryType::ELWADD) || (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ||
        (eltwise_binary_type == EltwiseBinaryType::ELWMUL))
    {
        sdpa_bcast_col_srcb_reuse_configure_mop<eltwise_binary_type, num_tiles, math_fidelity>(num_faces);
    }

    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());

    // math::reset_counters(p_setrwc::SET_ABD_F)
    hal_lib::reset_counters_abd_f();
}

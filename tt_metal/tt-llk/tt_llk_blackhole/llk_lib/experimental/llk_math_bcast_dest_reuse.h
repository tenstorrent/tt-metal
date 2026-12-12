// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

using namespace ckernel;

namespace hal_lib::bcast_dest_reuse
{
// TT_OP_ELW{ADD,SUB,MUL}(clear_dvalid, acc_to_dest, SRCB_BCAST_{ALL,COL}, addr_mod, 0). acc_to_dest is a runtime
// argument of the MOP config, as in production.
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, hal::fpu::SourceRelease release, hal::AddressModifier addr_mod>
inline __attribute__((always_inline)) std::uint32_t elw(const std::uint32_t acc_to_dest)
{
    constexpr hal::fpu::EltwiseOperation operation = (eltwise_binary_type == EltwiseBinaryType::ELWADD)   ? hal::fpu::EltwiseOperation::Add
                                                     : (eltwise_binary_type == EltwiseBinaryType::ELWSUB) ? hal::fpu::EltwiseOperation::Subtract
                                                                                                          : hal::fpu::EltwiseOperation::Multiply;
    return hal::fpu::MatrixUnit.operation().eltwise(hal::fpu::Eltwise {
        .operation        = operation,
        .broadcast        = (bcast_type == BroadcastType::COL) ? hal::fpu::SrcBBroadcast::Column : hal::fpu::SrcBBroadcast::Scalar,
        .dest_write       = acc_to_dest ? hal::fpu::DestWriteMode::Accumulate : hal::fpu::DestWriteMode::Overwrite,
        .address_modifier = addr_mod,
        .dest_row_offset  = 0,
        .release          = release});
}

} // namespace hal_lib::bcast_dest_reuse

inline bool bcast_col_dest_reuse_valid_shape(const ckernel::TensorShape& tensor_shape)
{
    if (tensor_shape.face_r_dim != FACE_R_DIM || tensor_shape.face_c_dim != FACE_C_DIM)
    {
        return false;
    }
    return (tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 1) ||
           (tensor_shape.num_faces_r_dim == 1 && tensor_shape.num_faces_c_dim == 2) || (tensor_shape.num_faces_r_dim == 2 && tensor_shape.num_faces_c_dim == 2);
}

template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, std::uint32_t num_tiles, MathFidelity math_fidelity>
inline void bcast_dest_reuse_configure_mop(const std::uint32_t num_faces = 4, const std::uint32_t acc_to_dest = 0)
{
    static_assert(
        bcast_type == BroadcastType::SCALAR || bcast_type == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    namespace bdr                = hal_lib::bcast_dest_reuse;
    using Release                = hal::fpu::SourceRelease;
    using AddrMod                = hal::AddressModifier;
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    // Broadcast preserves SrcB across all faces and tiles; CLR_B is issued after the MOP.
    if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity)
    {
        constexpr std::uint32_t fidelity_phases = to_underlying(math_fidelity);
        const auto phases                       = hal::mop::loop(
            fidelity_phases,
            bdr::elw<eltwise_binary_type, bcast_type, Release::None, AddrMod::AddrMod0>(0 /*acc_to_dest*/),
            bdr::elw<eltwise_binary_type, bcast_type, Release::None, AddrMod::AddrMod2>(0 /*acc_to_dest*/));
        const std::uint32_t last_face = bdr::elw<eltwise_binary_type, bcast_type, Release::SrcA, AddrMod::AddrMod3>(0 /*acc_to_dest*/);
        if (num_faces == 4)
        {
            // For full 4-face tiles, ADDR_MOD_3 advances cleanly across face and tile boundaries,
            // so a single MOP covers all num_tiles tiles without per-tile host launches.
            hal::mop::program(hal::mop::loop(num_tiles * 4, phases).patch(hal::mop::last_outer, last_face).patch(hal::mop::last_inner, last_face));
        }
        else
        {
            auto mop = hal::mop::loop(num_faces, phases)
                           .patch(hal::mop::last_outer, bdr::elw<eltwise_binary_type, bcast_type, Release::SrcA, AddrMod::AddrMod4>(0 /*acc_to_dest*/));
            // With one outer iteration (num_faces == 1) the last_inner op is never issued (production still stores it there).
            if (num_faces > 1)
            {
                mop = mop.patch(hal::mop::last_inner, last_face);
            }
            hal::mop::program(mop);
        }
    }
    else
    {
        // acc_to_dest is the ELWADD/ELWSUB dest-accumulate field; ELWMUL has none.
        const std::uint32_t acc  = (eltwise_binary_type == EltwiseBinaryType::ELWMUL) ? 0 : acc_to_dest;
        const std::uint32_t last = bdr::elw<eltwise_binary_type, bcast_type, Release::SrcA, AddrMod::AddrMod3>(acc);
        auto mop                 = hal::mop::loop(
                       num_tiles,
                       hal::mop::loop(
                           num_faces,
                           bdr::elw<eltwise_binary_type, bcast_type, Release::None, AddrMod::AddrMod0>(acc),
                           bdr::elw<eltwise_binary_type, bcast_type, Release::SrcA, AddrMod::AddrMod2>(acc)))
                       .patch(hal::mop::last_outer, last);
        // With one outer iteration the last_inner op is never issued (production still stores it there).
        if constexpr (num_tiles > 1)
        {
            mop = mop.patch(hal::mop::last_inner, last);
        }
        hal::mop::program(mop);
    }
}

template <BroadcastType bcast_type>
inline void bcast_dest_reuse_move_dest_to_srcb()
{
    static_assert(
        bcast_type == BroadcastType::SCALAR || bcast_type == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");

    namespace sync = hal::sync;
    namespace move = hal::move;

    // Wait for prior SFPU/MATH writes to DEST and for the unpacker's dummy SRCB_VLD before
    // copying broadcast operands from DEST into SrcB.
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
    if constexpr (bcast_type == BroadcastType::COL)
    {
        // Dest rows 0..15 to SrcB rows 0..15, as four four-row MOVD2B.
        hal::fpu::MatrixUnit.transfer<move::Span<move::Dst, move::SrcB> {
            .from_row = 0, .to_row = move::face(0).row(0), .rows = move::rows::Face, .address_modifier = hal::AddressModifier::AddrMod1}>();
    }
    else
    {
        hal::fpu::MatrixUnit.transfer<move::Transfer<move::Dst, move::SrcB> {
            .from_row = 0, .to_row = move::face(0).row(0), .number_of_rows = move::rows::One, .address_modifier = hal::AddressModifier::AddrMod1}>();
    }
}

/**
 * @brief `DST[dst_index + t] = SrcA[t] (+, -, *) bcast(DST[src_index])` for `num_tiles` tiles.
 * @tparam clear_dest ZEROACC the acquired DEST section after MOVD2B (`ELWMUL` accumulates into DEST).
 * @note Do not run `copy_init` / `datacopy` between @ref _llk_math_bcast_dest_reuse_init_ and this call
 *       (leaves the Src zero-substitution flag at keep; asserted under LLK asserts).
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType bcast_type,
    std::uint32_t num_tiles,
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    bool clear_dest = false>
inline void _llk_math_bcast_dest_reuse_(
    const std::uint32_t src_index, const std::uint32_t dst_index, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    static_assert(
        bcast_type == BroadcastType::SCALAR || bcast_type == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");
    static_assert(
        eltwise_binary_type == EltwiseBinaryType::ELWADD || eltwise_binary_type == EltwiseBinaryType::ELWSUB ||
            eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "bcast_dest_reuse supports ELWADD, ELWSUB, and ELWMUL");

    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_bcast_dest_reuse_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    if constexpr (bcast_type == BroadcastType::COL)
    {
        LLK_ASSERT(bcast_col_dest_reuse_valid_shape(tensor_shape), "bcast_dest_reuse with BroadcastType::COL: unsupported tensor_shape");
    }
    else
    {
        LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    }

    namespace tr                  = hal::tensix_registers;
    namespace rwc                 = hal::counters::rwc;
    constexpr bool high_fidelity  = is_high_fidelity(math_fidelity);
    constexpr tr::DestWidth width = is_fp32_dest_acc_en ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;

    // The init re-established the operand-driven flag; an op issued between it and this call must not have
    // left keep behind, or the MOP keeps the denormal Src operands it should flush (fires only under LLK asserts).
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "bcast_dest_reuse: Src zero-substitution flag does not hold the operand-driven value; an op between the init "
        "and this call left it at keep");

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(src_index);
    bcast_dest_reuse_move_dest_to_srcb<bcast_type>();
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

    if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity)
    {
        if (num_faces == 4)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
        else
        {
            for (std::uint32_t tile_num = 0; tile_num < num_tiles; tile_num++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
        }
    }
    else
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    // Manually clear B once MOP is done for broadcast reuse.
    rwc::set<rwc::MathCounter {.dest = rwc::Set(0), .flip = rwc::Src::B}>();
}

template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, MathFidelity math_fidelity>
inline void bcast_dest_reuse_configure_addrmod(const std::uint32_t num_faces)
{
    static_assert(
        bcast_type == BroadcastType::SCALAR || bcast_type == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");

    namespace addr_mod                         = hal_lib::addr_mod;
    constexpr bool high_fidelity               = is_high_fidelity(math_fidelity);
    constexpr std::uint32_t fidelity_increment = high_fidelity ? 1 : 0;
    // COL walks SrcB rows with SrcA; SCALAR reads SrcB row 0 throughout.
    constexpr std::uint32_t srcb_row_incr = (bcast_type == BroadcastType::COL) ? 8 : 0;

    constexpr addr_mod::Math step_rows {.srca = {.incr = 8}, .srcb = {.incr = srcb_row_incr}, .dest = {.incr = 8}};
    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();
    addr_mod::set<hal::AddressModifier::AddrMod1, hold>();
    // addr_mod_t truncates the Dest increment (int16) to its 10-bit field.
    const std::uint32_t face_step = static_cast<std::uint32_t>(static_cast<std::int16_t>(8 + (4 - num_faces) * 16)) & 0x3FF;

    if constexpr (eltwise_binary_type == EltwiseBinaryType::ELWMUL && high_fidelity)
    {
        constexpr addr_mod::Math rewind_sources_next_fidelity_phase {
            .srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = fidelity_increment}};
        constexpr addr_mod::Math rewind_sources_next_8_rows {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 8, .c2cr = 1}, .fidelity = {.clr = 1}};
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

/**
 * @brief Initialize addr-mods, MOP, and default Src zero-substitution state for @ref _llk_math_bcast_dest_reuse_.
 * @note Pairs with @ref _llk_unpack_A_bcast_dest_reuse_init_ on the unpack thread.
 */
template <EltwiseBinaryType eltwise_binary_type, BroadcastType bcast_type, std::uint32_t num_tiles, MathFidelity math_fidelity>
inline void _llk_math_bcast_dest_reuse_init_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const std::uint32_t acc_to_dest = 0)
{
    static_assert(
        bcast_type == BroadcastType::SCALAR || bcast_type == BroadcastType::COL, "bcast_dest_reuse supports BroadcastType::SCALAR and BroadcastType::COL only");
    static_assert(
        eltwise_binary_type == EltwiseBinaryType::ELWADD || eltwise_binary_type == EltwiseBinaryType::ELWSUB ||
            eltwise_binary_type == EltwiseBinaryType::ELWMUL,
        "bcast_dest_reuse supports ELWADD, ELWSUB, and ELWMUL");

    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_bcast_dest_reuse_init_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    if constexpr (bcast_type == BroadcastType::COL)
    {
        LLK_ASSERT(bcast_col_dest_reuse_valid_shape(tensor_shape), "bcast_dest_reuse with BroadcastType::COL: unsupported tensor_shape");
    }
    else
    {
        LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    }

    bcast_dest_reuse_configure_addrmod<eltwise_binary_type, bcast_type, math_fidelity>(num_faces);
    bcast_dest_reuse_configure_mop<eltwise_binary_type, bcast_type, num_tiles, math_fidelity>(num_faces, acc_to_dest);

    hal_lib::enable_src_dvalid_clear();

    hal_lib::reset_counters_abd_f(); // math::reset_counters(p_setrwc::SET_ABD_F)

    // ELWADD/ELWMUL/ELWSUB read the Src zero-substitution flag and the addr-mod/MOP setup above does not touch
    // it, so re-establish the operand-driven DEFAULT here -- otherwise a preceding copy_init/datacopy op that
    // left PRESERVE leaks into the MOP (denormal Src results differ). Mirrors _llk_math_eltwise_binary_init_.
    ckernel::math::_configure_default_zero_flag_state_();
}

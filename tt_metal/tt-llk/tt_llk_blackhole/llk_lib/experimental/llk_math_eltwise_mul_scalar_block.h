// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "llk_math_reduce.h"
#include "tensor_shape.h"

namespace ckernel
{

inline void _llk_math_eltwise_mul_scalar_block_init_()
{
    namespace cfg = hal::cfg;

    // The whole word, both disable bits
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());
    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Program ADDR_MOD_7 for the scalar-block walk.
 *
 * @note Call before a run of @ref _llk_math_eltwise_mul_scalar_block_ with AddrModScope::CallerScoped, and call
 *       @ref _llk_math_eltwise_mul_scalar_block_addrmod_restore_ after it.
 */
inline void _llk_math_eltwise_mul_scalar_block_addrmod_set_()
{
    // SrcB holds the scalar, so only SrcA and Dest step.
    constexpr hal_lib::addr_mod::Math step_rows {.srca = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod7, step_rows>();
}

/**
 * @brief Restore the ADDR_MOD_7 zero-advance invariant.
 *
 * @note Call after the last CallerScoped @ref _llk_math_eltwise_mul_scalar_block_ of a run, before any other math op.
 */
inline void _llk_math_eltwise_mul_scalar_block_addrmod_restore_()
{
    hal_lib::addr_mod::restore_addr_mod7();
}

/**
 * @brief Multiply a block of tiles by one reused scalar SrcB: Output[i] = SrcA[i] * SrcB.
 *
 * @tparam addrmod_scope PerCall: programs ADDR_MOD_7 for the walk and restores its zero-advance invariant on
 *         return. CallerScoped: leaves ADDR_MOD_7 alone; the caller brackets a run of calls with
 *         @ref _llk_math_eltwise_mul_scalar_block_addrmod_set_ and
 *         @ref _llk_math_eltwise_mul_scalar_block_addrmod_restore_, with no other math op in between.
 */
template <AddrModScope addrmod_scope = AddrModScope::PerCall>
inline void _llk_math_eltwise_mul_scalar_block_(const std::uint32_t dst_index, const std::uint32_t block_size)
{
    namespace rwc = hal::counters::rwc;

    constexpr std::uint32_t kOpsPerTile = 8;
    constexpr hal::fpu::Eltwise mul_bcast_scalar {
        .operation        = hal::fpu::EltwiseOperation::Multiply,
        .broadcast        = hal::fpu::SrcBBroadcast::Scalar,
        .dest_write       = hal::fpu::DestWriteMode::Overwrite,
        .address_modifier = hal::AddressModifier::AddrMod7,
        .dest_row_offset  = 0,
        .release          = hal::fpu::SourceRelease::None};

    if constexpr (addrmod_scope == AddrModScope::PerCall)
    {
        _llk_math_eltwise_mul_scalar_block_addrmod_set_();
    }

    for (std::uint32_t i = 0; i < block_size; ++i)
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + i);
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0)}>();
        for (std::uint32_t op = 0; op < kOpsPerTile; ++op)
        {
            hal::fpu::MatrixUnit.eltwise<mul_bcast_scalar>();
        }
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .flip = rwc::Src::A}>();
    }

    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
    hal_lib::clear_dst_reg_addr();

    if constexpr (addrmod_scope == AddrModScope::PerCall)
    {
        _llk_math_eltwise_mul_scalar_block_addrmod_restore_();
    }
}

} // namespace ckernel

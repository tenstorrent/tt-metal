// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Math-thread HAL helpers shared by the math kernels: semaphores, Dst section and write-address handling,
// format and fp32 config writes, the fixed-face Dst-to-source moves.

#pragma once

#include <array>
#include <cstdint>
#include <utility>

#include "ckernel_defs.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h" // ckernel::math globals (src_zero_flag_*) and pure helpers only
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "hal_lib/addr_mod.h"
#include "hal_lib/move.h"
#include "hal_lib/semaphores.h"

using namespace ckernel::math;

namespace hal_lib
{

namespace cfg  = hal::cfg;
namespace sync = hal::sync;
namespace rwc  = hal::counters::rwc;

inline constexpr sync::Semaphore MATH_PACK_SEM = sync::Semaphore::S1;

// ---------------------------------------------------------------------------------------------
// Src zero-substitution flag: the tracking variables are ckernel::math's (cmath_common.h).
// ---------------------------------------------------------------------------------------------

// The zero-flag state helpers are ckernel::math's (cmath_common.h): they issue no Tensix instruction
// besides the out-of-line writer's one RMWCIB, and tt-metal's copy_tile init calls ckernel::math::_configure_copy_zero_flag_state_
// directly. hal_lib copies would put a second writer (and a second configurator) in every math kernel that also runs
// a HAL init, and would drop the LLK_ZEROFLAG_OUTLINE noinline attribute that code-size-tight kernels (SDPA decode,
// ring SDPA) rely on.

// ---------------------------------------------------------------------------------------------
// cmath_common.h helpers
// ---------------------------------------------------------------------------------------------

// cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(F): one RMWCIB.
template <DataFormat F>
inline void set_srca_format()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluFormatSpecReg0::SrcA, cfg::Sec::S0, static_cast<std::uint32_t>(F)>();
}

// cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(V): one RMWCIB.
template <std::uint32_t V>
inline void set_fp32_enabled()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Fp32_enabled, cfg::Sec::S0, V>();
}

// The field is the whole thread word.
template <std::uint32_t V>
inline void set_disable_implied_srca_fmt()
{
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DisableImpliedFmt[cfg::SrcA], cfg::Sec::S0, V>();
}

// UNPACK_TO_DEST_SEM and MATH_DONE_SEM, shared with the unpack thread, are in hal_lib/semaphores.h.

// MOVD2B writes SrcB, so it is outside the Src auto-wait.
inline void srcb_bank_wait()
{
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
}

// Publish the DEST slot of the next unpack-to-dest tile: the post leaves this thread's stream once every earlier math and SFPU
// instruction has completed, and the unpack thread waits for it before the MOP that writes DEST (wait_for_dest_available).
// The RISC waits for the post to land (thread_idle); in sharded fp32 groupnorm with gamma and beta that wait is faster than none.
inline void math_unpack_to_dest_math_ready()
{
    // t6_semaphore_wait_on_max<STALL_SYNC>(MATH_DONE)
    sync::wait::semaphore<sync::StallTarget::Sync, sync::SemaphoreCondition::WhileMaximum, MATH_DONE_SEM>();
    // t6_semaphore_post<MATH | WAIT_SFPU>(MATH_DONE)
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    sync::semaphore::post<MATH_DONE_SEM>();
    sync::wait::thread_idle();
}

// Pairs with wait_for_dest_available_unpack_to_dest_max: the RISC waits for its own MATH_DONE post to land and takes it back.
inline void math_unpack_to_dest_math_ready_risc_ack()
{
    // t6_semaphore_wait_on_max<STALL_SYNC>(MATH_DONE)
    sync::wait::semaphore<sync::StallTarget::Sync, sync::SemaphoreCondition::WhileMaximum, MATH_DONE_SEM>();
    // t6_semaphore_post<MATH | WAIT_SFPU>(MATH_DONE)
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    sync::semaphore::post<MATH_DONE_SEM>();
    while (sync::semaphore::read<MATH_DONE_SEM>() == 0)
    {
    }
    sync::semaphore::get<sync::Access::MMIO, MATH_DONE_SEM>();
}

inline void math_unpack_to_dest_tile_ready()
{
    // t6_semaphore_wait_on_zero<STALL_SYNC>(UNPACK_TO_DEST)
    sync::wait::semaphore<sync::StallTarget::Sync, sync::SemaphoreCondition::WhileZero, UNPACK_TO_DEST_SEM>();
    // t6_semaphore_get<MATH | WAIT_SFPU>(UNPACK_TO_DEST)
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    sync::semaphore::get<UNPACK_TO_DEST_SEM>();
}

// Let the Matrix Unit clear SrcA and SrcB data-valid when it releases them.
inline void enable_src_dvalid_clear()
{
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());
}

// SET_ABD_F: reset the A, B and D counters and the fidelity phase.
inline void reset_counters_abd_f()
{
    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .clear_fidelity = true}>();
}

// MOVD2A: Dest face 0 -> SrcA face 0, as four four-row moves.
template <hal::AddressModifier addrmod>
inline void move_d2a_fixed_face()
{
    namespace move = hal::move;
    // Drain preceding math instructions so their source-bank release is visible before testing the DVALID of the bank
    // MOVD2A writes (#52256, #55107). Dst reads by MOVD2A are interlocked against earlier Matrix Unit writes (Dst.md).
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle | sync::StallCondition::SrcAValid>();
    hal_lib::move<move::Span<move::Dst, move::SrcA> {
        .from_row = move::face(0).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Face, .address_modifier = addrmod}>();
}

// MOVD2B: Dest face 0 -> SrcB face 0, as four four-row moves.
template <hal::AddressModifier addrmod>
inline void move_d2b_fixed_face()
{
    namespace move = hal::move;
    // Drain preceding math instructions so their source-bank release is visible before testing the DVALID of the bank
    // MOVD2B writes.
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
    hal_lib::move<move::Span<move::Dst, move::SrcB> {
        .from_row = move::face(0).row(0), .to_row = move::face(0).row(0), .rows = move::rows::Face, .address_modifier = addrmod}>();
}

inline void set_math_semaphores()
{
    // Tell packer that it has something to pack: t6_semaphore_post<MATH | WAIT_SFPU>(MATH_PACK)
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    sync::semaphore::post<MATH_PACK_SEM>();
}

template <DstTileShape tile_shape, UnpackDestination unpack_destination>
inline void set_dst_write_addr(std::uint32_t tile_index)
{
    static_assert(
        tile_shape == DstTileShape::Tile32x32 || tile_shape == DstTileShape::Tile32x16 || tile_shape == DstTileShape::Tile16x16, "Invalid tile shape");
    static_assert(to_underlying(DstTileShape::Tile32x32) == 0, "DstTileShape::Tile32x32 must equal 0");
    static_assert(to_underlying(DstTileShape::Tile32x16) == 1, "DstTileShape::Tile32x16 must equal 1");
    static_assert(to_underlying(DstTileShape::Tile16x16) == 2, "DstTileShape::Tile16x16 must equal 2");
    static_assert(DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)] == 6, "DstTileSizeLog2[Tile32x32] must equal 6");
    static_assert(DstTileSizeLog2[to_underlying(DstTileShape::Tile32x16)] == 5, "DstTileSizeLog2[Tile32x16] must equal 5");
    static_assert(DstTileSizeLog2[to_underlying(DstTileShape::Tile16x16)] == 4, "DstTileSizeLog2[Tile16x16] must equal 4");

    std::uint32_t dst_index = tile_index << DstTileSizeLog2[to_underlying(tile_shape)];
    dst_index               = dst_index + ckernel::get_dest_buffer_base();
    if constexpr (unpack_destination == UnpackDestination::DestReg)
    {
        hal::sync::mailbox::write<hal::sync::Riscv::Unpack>(dst_index);
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(dst_index);
    }
}

inline void clear_dst_reg_addr()
{
    rwc::set<rwc::MathCounter {.dest = rwc::Set(0)}>();
}

inline void math_dest_wait()
{
    sync::wait::semaphore<sync::StallTarget::Math | sync::StallTarget::Sfpu | sync::StallTarget::Sync, sync::SemaphoreCondition::WhileMaximum, MATH_PACK_SEM>();
}

// two stall section flip: advance the offset id, wait until math and SFPU1 drained, then write the new DEST base (skipped with next_op_sets_base,
// whose successor writes the offset itself). The caller posts the semaphore before it. Kernels bound by the kernel config buffer keep its code size
template <bool next_op_sets_base = false>
inline void dest_section_flip()
{
    ckernel::update_dest_offset_id();
    if constexpr (next_op_sets_base)
    {
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    }
    else
    {
        std::uint32_t base_addr = ckernel::get_dest_buffer_base();
        sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(base_addr);
    }
}

// Single stall section end: advance the offset id, one stall until math and SFPU1 drained (it holds the config write and the post), write the
// new DEST base (skipped with next_op_sets_base: the successor writes DEST_TARGET_REG_CFG_MATH_Offset itself, set_dst_write_addr: base plus tile
// index), then post. The base write follows the drain, as in the two stall flip, so no section in flight sees the new base.
template <bool next_op_sets_base = false>
inline void dest_section_post_flip()
{
    ckernel::update_dest_offset_id();
    sync::wait::stall<sync::StallTarget::Sync | sync::StallTarget::Config, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    if constexpr (!next_op_sets_base)
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0>(ckernel::get_dest_buffer_base());
    }
    sync::semaphore::post<MATH_PACK_SEM>();
}

template <DstStart Dst>
inline void set_dest_section_base()
{
    if constexpr (Dst == DstStart::StartZero)
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0, 0>();
    }
    else
    {
        cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgMath::Offset, cfg::Sec::S0, DEST_REGISTER_HALF_SIZE>();
    }
}

// Shared body of the three _llk_math_reconfig_data_format*_ functions.
inline __attribute__((always_inline)) void reconfig_int8_math_enabled(const bool int8_math_enabled)
{
    // Only INT8_math_enabled is written here; it is FPU-only (the SFPU never reads it, and on Blackhole SrcB
    // format is inferred rather than rewritten here), so draining the FPU (MATH) suffices -- no WAIT_SFPU.
    // (Wormhole's twin uses WAIT_SFPU because there the reconfig also rewrites the SFPU-read SrcB format.)
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::MathIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::INT8_math_enabled, cfg::Sec::S0>(int8_math_enabled);
}

} // namespace hal_lib

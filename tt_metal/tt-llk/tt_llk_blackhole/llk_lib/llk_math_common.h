// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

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
#include "hal_lib/math_common.h"
#include "hal_lib/move.h"

using namespace ckernel::math;

/**
 * @brief Configure the math (FPU) thread's ALU control registers for the given source data formats.
 *
 * Sets ZEROACC bank auto-detect, enables INT8 math when either source is Int8/Int32, and programs FP32 dest
 * accumulation mode.
 *
 * @tparam is_fp32_dest_acc_en: Enable FP32 accumulation in the destination register.
 * @param srca_data_format: Data format of source A (DataFormat enum underlying value).
 * @param srcb_data_format: Data format of source B (DataFormat enum underlying value).
 * @note The SFPU reads ALU_FORMAT_SPEC_REG1_SrcB (the SrcB ALU format, programmed unpack-side on Blackhole, not here) to
 *       interpret data it loads from DEST. For SFPU work, ensure that format's exponent family (BF16 vs FP16) matches
 *       the data in DEST (tt-llk #951).
 * @note Establishes the ADDR_MOD_6/7 invariants (dest += 2 / zero advance) this thread's SFPU ops assume.
 *       Any op that reprograms either slot must restore its invariant before returning.
 */
template <bool is_fp32_dest_acc_en = false>
inline void _llk_math_hw_configure_(const std::uint32_t srca_data_format, const std::uint32_t srcb_data_format)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    // SFPU_Fp32_enabled (written below) is read by SFPLOAD/SFPSTORE (MOD0_FMT_SRCB), so the SFPU must drain too.
    sync::wait::stall<sync::StallTarget::Config, sync::StallCondition::MathIdle | sync::StallCondition::SfpuIdle>();
    // Configure ZEROACC to auto-detect destination bank (non-legacy mode).
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DestAccessCfg::zeroacc_absolute_tile_mode, cfg::Sec::S0, 0>();
    std::uint32_t int8_math_enabled = is_int8_or_int32_format(srca_data_format) || is_int8_or_int32_format(srcb_data_format);
    // Kept as three RMWs: writing Fp32_enabled and SFPU_Fp32_enabled with one RMW, alone or folded into the INT8 write,
    // costs the math thread 6 cycles on Blackhole (sdpa_weighted_reduce MATH_ISOLATE +2.6%, measured with matched code
    // addresses, so not code placement).
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::INT8_math_enabled, cfg::Sec::S0>(int8_math_enabled);
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::Fp32_enabled, cfg::Sec::S0, is_fp32_dest_acc_en ? 1 : 0>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::AluAccCtrl::SFPU_Fp32_enabled, cfg::Sec::S0, is_fp32_dest_acc_en ? 1 : 0>();
    LLK_ASSERT_BLOCK(llk_assert_fp32_dest_acc_en = is_fp32_dest_acc_en);

    hal_lib::addr_mod::set_invariants();

    // Establish the no-override baseline for the SrcA/SrcB ALU format-select fields (ADDR32=0),
    // consumed by the FPU (SrcA) and SFPU (SrcB) on this thread: clear SrcA_val/override and
    // SrcB_val/override so the base (or Blackhole per-bank implied) SrcA/SrcB formats are used. The
    // Dstacc override fields in the same word are owned by the pack thread (configure_pack); the two
    // writers touch disjoint bits and rely on per-byte RMWCIB atomicity, so no cross-thread mutex is
    // needed.
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AluFormatSpecReg::SrcA_val, cfg::Sec::S0, 0>(),
        cfg::set<cfg::AluFormatSpecReg::SrcA_override, cfg::Sec::S0, 0>(),
        cfg::set<cfg::AluFormatSpecReg::SrcB_val, cfg::Sec::S0, 0>(),
        cfg::set<cfg::AluFormatSpecReg::SrcB_override, cfg::Sec::S0, 0>());

    // Establish the operand-driven baseline for the Src zero-substitution flag. This is a SrcA+SrcB format
    // change, so refresh both format caches before applying (the no-arg configurator and the compute-op
    // asserts read them; refreshing here is what keeps them from ever going stale).
    ckernel::math::src_zero_flag_srca_fmt = srca_data_format;
    ckernel::math::src_zero_flag_srcb_fmt = srcb_data_format;
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Enable or disable the destination read-address remap (stride-of-16) used by untilize mode.
 *
 * Waits for all in-flight DEST accesses and pending packs to finish before toggling the remap_addrs and
 * swizzle_32b config bits, since changing them mid-access would corrupt reads.
 *
 * @param remap_enable: True to enable the stride-of-16 remap (untilize), false to restore linear addressing.
 */
inline void _llk_math_reconfig_remap_(const bool remap_enable)
{
    namespace cfg  = hal::cfg;
    namespace sync = hal::sync;

    // Need to wait for all DEST accesses to be finished before changing
    // remap_addrs and swizzle_32b bits
    sync::wait::thread_idle();
    while (sync::semaphore::read<hal_lib::MATH_PACK_SEM>() > 0)
    {
    } // Wait for previous packs to finish before claiming all dest

    // Untilize mode needs dest read access with a stride of 16
    // remap_addrs and swizzle_32b share DEST_ACCESS_CFG byte 0: one grouped RMW.
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::DestAccessCfg::remap_addrs, cfg::Sec::S0>(remap_enable), cfg::set<cfg::DestAccessCfg::swizzle_32b, cfg::Sec::S0>(remap_enable));
}

/**
 * @brief Block the math thread until the destination register is available for writing.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 */
template <DstSync Dst>
inline void _llk_math_wait_for_dest_available_()
{
    // These lightweight functions for sync with packer imply
    // no mode change - entire epoch is either double buffer or single buffer
    hal_lib::math_dest_wait();
}

/**
 * @brief Signal completion of a destination section by setting the math semaphores, flipping banks in half-sync mode.
 *
 * In SyncHalf mode this resets the per-tile sync index and flips to the other DEST half so the packer can drain
 * the just-finished half while math proceeds in the other.
 *
 * Two sequences, chosen by main_section_end. SyncHalf with main_section_end (the post-first sequence): set the semaphores (post), then flip: update the offset
 * id, wait until math and SFPU drained, write the new DEST base. SyncHalf without it: update the offset id, wait once for math and SFPU
 * (STALLWAIT SYNC|CFG), write the new DEST base (skipped with next_op_sets_base), then post. SyncFull only sets the semaphores.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Whether FP32 accumulation in the destination register is enabled.
 * @tparam next_op_sets_base: Every math op that can follow writes DEST_TARGET_REG_CFG_MATH_Offset itself, so the flip skips that write.
 *         Not for a successor that is the plain 32 bit unpack to DEST datacopy: it never writes the offset (see the offset comment in
 *         llk_math_eltwise_unary_datacopy.h); its ZEROACC bank select is indifferent to a stale offset by that comment, which is not
 *         measured with this flag.
 * @tparam main_section_end: True (the default) is the post-first sequence. False, in SyncHalf, is the single stall end: base write,
 *         one STALLWAIT(SYNC|CFG), post. The compute API gives it only to matmul_block kernels.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en, bool next_op_sets_base = false, bool main_section_end = true>
inline void _llk_math_dest_section_done_()
{
    if constexpr (Dst == DstSync::SyncHalf && main_section_end)
    {
        hal_lib::set_math_semaphores();
        math_sync_tile_dst_index = 0;
        hal_lib::dest_section_flip<next_op_sets_base>();
    }
    else if constexpr (Dst == DstSync::SyncHalf)
    {
        math_sync_tile_dst_index = 0;
        hal_lib::dest_section_post_flip<next_op_sets_base>();
    }
    else
    {
        hal_lib::set_math_semaphores();
    }
}

/**
 * @brief Clear the acquired DST section from MATH instead of clearing it on PACK release.
 *
 * Call immediately after acquiring the section, before any DST writes, and use PACK release without clearing throughout the kernel.
 * DST writes must stay between acquire and commit; commit drains them before the next acquisition.
 * Unpack-to-DST must wait for MATH's ready signal; there must be no independent DST writer.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_math_clear_dest_section_()
{
    namespace tr   = hal::tensix_registers;
    namespace sync = hal::sync;

    constexpr tr::DestWidth width = is_fp32_dest_acc_en ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;
    // Startup or the preceding commit has already drained this thread's DST writes.
    if constexpr (Dst == DstSync::SyncFull)
    {
        tr::Dst
            .mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .index = 0, .width = width, .address_modifier = hal::AddressModifier::AddrMod1}>();
    }
    else
    {
        static_assert(Dst == DstSync::SyncHalf);
        tr::Dst.mark_invalid(
            tr::DstMarkInvalid {.scope = tr::ZeroScope::Half, .index = dest_offset_id % 2, .width = width, .address_modifier = hal::AddressModifier::AddrMod1});
    }
    // Do not let SFPU writes or an unpack-to-DST ready signal overtake the clear.
    sync::wait::stall<sync::StallTarget::Sfpu | sync::StallTarget::Sync, sync::StallCondition::MathIdle>();
}

/**
 * @brief Initialize the math/pack synchronization semaphore and reset the destination section base.
 *
 * Waits for any in-flight packs to finish, then seeds the MATH_PACK semaphore (max count 1 for SyncFull, 2 for
 * SyncHalf double-buffering) and resets the DEST offset and section base.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Whether FP32 accumulation in the destination register is enabled.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_math_pack_sync_init_()
{
    namespace sync = hal::sync;

    sync::wait::thread_idle();
    while (sync::semaphore::read<hal_lib::MATH_PACK_SEM>() > 0)
    {
    } // Wait for previous packs to finish before claiming all dest
    if constexpr (Dst == DstSync::SyncFull)
    {
        sync::semaphore::init<0 /*Initial*/, 1 /*Maximum*/, hal_lib::MATH_PACK_SEM>();
        ckernel::reset_dest_offset_id();
        hal_lib::set_dest_section_base<DstStart::StartZero>();
    }
    else
    {
        static_assert(Dst == DstSync::SyncHalf);
        sync::semaphore::init<0 /*Initial*/, 2 /*Maximum*/, hal_lib::MATH_PACK_SEM>();
        ckernel::reset_dest_offset_id();
        hal_lib::set_dest_section_base<DstStart::StartZero>();
    }
}

// Following functions do not need to program ALU_FORMAT_SPEC_REG0_SrcA/ALU_FORMAT_SPEC_REG1_SrcB
// for blackhole since ALU format is inferred

/**
 * @brief Reconfigure the math thread for a new source A data format.
 *
 * On Blackhole the ALU source format is inferred, so this only re-derives the INT8 math enable bit from the new
 * format. It does so by default so an int8-boundary reconfig cannot leave the bit stale (tt-metal#34499); pass
 * skip_int8 = true (making it a no-op) only when the caller guarantees no Int8/UInt8/Int32 boundary is crossed.
 *
 * @tparam is_fp32_dest_acc_en: Whether FP32 accumulation in the destination register is enabled (required when the new format is Int8/UInt8/Int32).
 * @tparam skip_int8: Skip re-deriving the INT8 math enable bit from the new format.
 * @param srca_data_format: New data format of source A (DataFormat enum underlying value).
 */
template <bool is_fp32_dest_acc_en, bool skip_int8 = false>
inline void _llk_math_reconfig_data_format_srca_(const std::uint32_t srca_data_format)
{
    if constexpr (!skip_int8)
    {
        LLK_ASSERT(
            is_fp32_dest_acc_en || !(is_int8_or_int32_format(srca_data_format)),
            "Reconfiguring math to/from Int8/UInt8/Int32 formats requires FP32 Dest mode enabled");
        hal_lib::reconfig_int8_math_enabled(is_int8_or_int32_format(srca_data_format));
    }

    // Re-establish the operand-driven baseline for the new SrcA format. This reconfig is the only place the
    // SrcA format changes, so refresh its cache here -- unconditionally, even when the flag value is
    // unchanged -- which is what keeps the cache coherent for the no-arg configurator and the compute asserts.
    ckernel::math::src_zero_flag_srca_fmt = srca_data_format;
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Reconfigure the math thread for a new source B data format.
 *
 * On Blackhole the ALU source format is inferred, so this only re-derives the INT8 math enable bit from the new
 * format. It does so by default so an int8-boundary reconfig cannot leave the bit stale (tt-metal#34499); pass
 * skip_int8 = true (making it a no-op) only when the caller guarantees no Int8/UInt8/Int32 boundary is crossed.
 *
 * @tparam is_fp32_dest_acc_en: Whether FP32 accumulation in the destination register is enabled (required when the new format is Int8/UInt8/Int32).
 * @tparam skip_int8: Skip re-deriving the INT8 math enable bit from the new format.
 * @param srcb_data_format: New data format of source B (DataFormat enum underlying value).
 */
template <bool is_fp32_dest_acc_en, bool skip_int8 = false>
inline void _llk_math_reconfig_data_format_srcb_(const std::uint32_t srcb_data_format)
{
    if constexpr (!skip_int8)
    {
        LLK_ASSERT(
            is_fp32_dest_acc_en || !(is_int8_or_int32_format(srcb_data_format)),
            "Reconfiguring math to/from Int8/UInt8/Int32 formats requires FP32 Dest mode enabled");
        hal_lib::reconfig_int8_math_enabled(is_int8_or_int32_format(srcb_data_format));
    }

    // Re-establish the operand-driven baseline for the new SrcB format. This reconfig is the only place the
    // SrcB format changes, so refresh its cache here -- unconditionally, even when the flag value is
    // unchanged -- which is what keeps the cache coherent for the no-arg configurator and the compute asserts.
    ckernel::math::src_zero_flag_srcb_fmt = srcb_data_format;
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Reconfigure the math thread for new source A and source B data formats.
 *
 * On Blackhole the ALU source format is inferred, so this only re-derives the INT8 math enable bit from both new
 * formats. It does so by default so an int8-boundary reconfig cannot leave the bit stale (tt-metal#34499); pass
 * skip_int8 = true (making it a no-op) only when the caller guarantees no Int8/UInt8/Int32 boundary is crossed.
 *
 * @tparam is_fp32_dest_acc_en: Whether FP32 accumulation in the destination register is enabled (required when either new format is Int8/UInt8/Int32).
 * @tparam skip_int8: Skip re-deriving the INT8 math enable bit from the new formats.
 * @param srca_data_format: New data format of source A (DataFormat enum underlying value).
 * @param srcb_data_format: New data format of source B (DataFormat enum underlying value).
 */
template <bool is_fp32_dest_acc_en, bool skip_int8 = false>
inline void _llk_math_reconfig_data_format_(const std::uint32_t srca_data_format, const std::uint32_t srcb_data_format)
{
    if constexpr (!skip_int8)
    {
        LLK_ASSERT(
            is_fp32_dest_acc_en || !(is_int8_or_int32_format(srca_data_format) || is_int8_or_int32_format(srcb_data_format)),
            "Reconfiguring math to/from Int8/UInt8/Int32 formats requires FP32 Dest mode enabled");
        hal_lib::reconfig_int8_math_enabled(is_int8_or_int32_format(srca_data_format) || is_int8_or_int32_format(srcb_data_format));
    }

    // Re-establish the operand-driven baseline for the new formats. This reconfig changes both SrcA and
    // SrcB, so refresh both caches here (unconditionally) to keep them coherent for the no-arg configurator
    // and the compute asserts.
    ckernel::math::src_zero_flag_srca_fmt = srca_data_format;
    ckernel::math::src_zero_flag_srcb_fmt = srcb_data_format;
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Read the FPU sticky special-value flags (e.g. NaN/Inf detection) accumulated since the last clear.
 *
 * @return Raw value of the FPU sticky bits register.
 */
inline std::uint32_t _llk_math_get_compute_special_value_flags_()
{
    return hal::fpu::MatrixUnit.special_value_flags();
}

/**
 * @brief Clear the FPU sticky special-value flags register.
 *
 * @note Read with @ref _llk_math_get_compute_special_value_flags_ to observe flags accumulated after this clear.
 */
inline void _llk_math_clear_compute_special_value_flags_()
{
    hal::fpu::MatrixUnit.clear_special_value_flags();
}

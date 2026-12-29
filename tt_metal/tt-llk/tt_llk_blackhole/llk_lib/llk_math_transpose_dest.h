// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "llk_math_common.h"

using namespace ckernel;

namespace hal_lib
{
namespace transpose_dest
{
namespace move = hal::move;

// Replay buffer ranges of the 32-bit sequence (16 instructions).
inline constexpr hal::replay::BufferRange REPLAY_32B {ckernel::math::replay_buf_offset, 16};
// Low halves of a Dst face into SrcB, transpose, rows 0..11 into SrcA.
inline constexpr hal::replay::BufferRange REPLAY_32B_LO {ckernel::math::replay_buf_offset, 8};
// High halves of a Dst face into SrcB, transpose, rows 0..11 back into Dst.
inline constexpr hal::replay::BufferRange REPLAY_32B_HI {ckernel::math::replay_buf_offset + 8, 8};
// High halves of a Dst face into SrcB and transpose.
inline constexpr hal::replay::BufferRange REPLAY_32B_HI_D2B {ckernel::math::replay_buf_offset + 8, 5};
// Transposed rows 0..11 from SrcB into SrcA.
inline constexpr hal::replay::BufferRange REPLAY_32B_B2A {ckernel::math::replay_buf_offset + 5, 3};

// The replays move transposed rows 0..11 of a face; the caller moves rows 12..15 with the address modifier that ends
// the face.
template <hal::AddressModifier AddrMod>
inline constexpr move::Transfer<move::SrcB, move::Dst> transposed_rows_12_15_to_dest {
    .from_row = move::face(1).row(12), .to_row = move::face(0).row(12), .number_of_rows = move::rows::Four, .address_modifier = AddrMod};

template <hal::AddressModifier AddrMod>
inline constexpr move::Transfer<move::SrcB, move::SrcA> transposed_rows_12_15_to_srca {
    .from_row = move::face(1).row(12), .to_row = move::face(0).row(12), .number_of_rows = move::rows::Four, .address_modifier = AddrMod};

} // namespace transpose_dest
} // namespace hal_lib

// local function declarations
template <bool is_32bit>
inline void transpose_dest_configure_addrmod();
template <bool transpose_of_faces, bool is_32bit>
inline void transpose_dest_configure_mop();

/**
 * @brief Transpose a full 32-bit tile in place at dest index 0 (relative to the current bank) via format switching.
 *
 * Because the FPU transposes 16-bit datums, each 32-bit datum is transposed as two halves: the high 16 bits are
 * transposed and written first, then the cached low 16 bits, so the low bits don't clobber the high bits.
 * transpose_of_faces additionally transposes the face arrangement, not just elements within each face.
 *
 * @tparam transpose_of_faces: Also transpose the arrangement of faces, not just elements within a face.
 * @note Toggles DISABLE_IMPLIED_SRCA_FMT and the SrcA format/FP32/zero-flag config bits, restoring them on exit.
 * @note Sets ALU_ACC_CTRL_INT8_math_enabled around exactly the DEST_32B_LOW MOVA2Ds (Blackhole Dst clock-gating
 *       erratum: with Fp32_enabled = 0 and INT8_math_enabled = 0 they are clocked like Dst16b accesses, and with the
 *       Dst gaters on, their writes to Dst32b rows outside the clocked quarter are lost), restoring the value the
 *       math thread last configured afterwards.
 */
template <bool transpose_of_faces>
inline void transpose_dest_32b()
{
    // Disable implied SrcA format inference so manual SrcA format switches take effect.
    // On Blackhole the ALU format is normally inferred; we must disable this for
    // the SrcA format switching approach to control MOVD2B/MOVB2D behavior.
    hal_lib::set_disable_implied_srca_fmt<1>();

    // Zero-flag PRESERVE for the hi16/lo16 MOV sequence is established by the caller
    // (_llk_math_transpose_dest_), covering both the 32-bit and 16-bit paths.

    // Transpose all the low 16 bit elements of all faces and put them in SrcA.
    // Eventually Dest=0, SrcA=0.
    hal_lib::set_srca_format<DataFormat::Float16_b>();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    if constexpr (!transpose_of_faces)
    {
        // Transpose Face 0 hi bits and put back in Dest register.
        hal_lib::set_srca_format<DataFormat::Tf32>();
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod0>>(); // Dest=16, SrcA=0

        // Transpose Face 1 hi bits and put back in Dest register.
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod0>>(); // Dest=32, SrcA=0

        // Transpose Face 2 hi bits and put back in Dest register.
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod0>>(); // Dest=48, SrcA=0

        // Transpose Face 3 hi bits and put back in Dest register.
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod3>>(); // Dest=0, SrcA=0

        // Since all high bits have been written. We can set the appropriate formats and
        // write all the transposed low bits to Dest register.
        hal_lib::set_fp32_enabled<0>();
        hal_lib::set_srca_format<DataFormat::Float32>();

        // SrcA faces 0..3 -> low halves of Dst faces 0..3: eight MOVA2D, with INT8_math_enabled set so that
        // they are not clocked as Dst16b accesses (Dst clock-gating erratum; see _set_int8_math_for_dst32b_lo_).
        hal_lib::set_int8_math_for_dst32b_lo();
        hal_lib::move<hal::move::Span<hal::move::SrcA, hal::move::Dst> {
            .from_row              = hal::move::face(0).row(0),
            .to_row                = hal::move::face(0).row(0),
            .rows                  = hal::move::rows::faces(4),
            .address_modifier      = hal::AddressModifier::AddrMod1,
            .destination_32bit_low = true}>();
        hal_lib::restore_int8_math_after_dst32b_lo();
    }
    else
    {
        // Transpose Face 0 hi bits and put back in Dest register.
        hal_lib::set_srca_format<DataFormat::Tf32>();
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod1>>(); // Dest=0, SrcA=0

        hal_lib::set_fp32_enabled<0>();
        hal_lib::set_srca_format<DataFormat::Float32>();

        // Write transposed Face 0 low bits to Dest, to make room for Face 1 high bits
        // (INT8_math_enabled bracket: Dst clock-gating erratum, see _set_int8_math_for_dst32b_lo_)
        hal_lib::set_int8_math_for_dst32b_lo();
        hal_lib::move<hal::move::Span<hal::move::SrcA, hal::move::Dst> {
            .from_row               = hal::move::face(0).row(0),
            .to_row                 = hal::move::face(0).row(0),
            .rows                   = hal::move::rows::Face,
            .address_modifier       = hal::AddressModifier::AddrMod1,
            .final_address_modifier = hal::AddressModifier::AddrMod0,
            .destination_32bit_low  = true}>(); // Dest=16, SrcA=0
        hal_lib::restore_int8_math_after_dst32b_lo();

        hal_lib::set_fp32_enabled<1>();

        // Transpose Face 1 hi bits and move to SrcA
        hal_lib::set_srca_format<DataFormat::Tf32>();
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI_D2B>();
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_B2A>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_srca<hal::AddressModifier::AddrMod0>>(); // Dest=32, SrcA=0

        // Transpose Face 2 hi bits and move to Face 1's area in Dest
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI_D2B>();
        // SrcB face 1 -> Dst counter - 16 .. - 1: four MOVB2D
        hal_lib::move<hal::move::Span<hal::move::SrcB, hal::move::Dst> {
            .from_row         = hal::move::face(1).row(0),
            .to_row           = hal::move::relative_row<-16>(),
            .rows             = hal::move::rows::Face,
            .address_modifier = hal::AddressModifier::AddrMod1}>(); // Dest=32, SrcA=0

        // Write transposed Face 1 hi bits and move to Face 2's area in Dest
        hal_lib::move<hal::move::Span<hal::move::SrcA, hal::move::Dst> {
            .from_row               = hal::move::face(0).row(0),
            .to_row                 = hal::move::face(0).row(0),
            .rows                   = hal::move::rows::Face,
            .address_modifier       = hal::AddressModifier::AddrMod1,
            .final_address_modifier = hal::AddressModifier::AddrMod0}>(); // Dest=48, SrcA=0

        // Transpose Face 3 hi bits and put back in Dest register
        hal::replay::run<hal_lib::transpose_dest::REPLAY_32B_HI>();
        hal::fpu::MatrixUnit.transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod3>>();

        // Since all high bits have been written. We can set the appropriate formats and
        // write all the low bits to Dest register.
        hal_lib::set_fp32_enabled<0>();
        hal_lib::set_srca_format<DataFormat::Float32>();

        // The three low-half writes below run with INT8_math_enabled set (Dst clock-gating erratum, see
        // _set_int8_math_for_dst32b_lo_); nothing else runs inside the bracket.
        hal_lib::set_int8_math_for_dst32b_lo();

        // Write transposed Face 1 low bits to Face 2's area in Dest
        hal_lib::move<hal::move::Span<hal::move::SrcA, hal::move::Dst> {
            .from_row              = hal::move::face(1).row(0),
            .to_row                = hal::move::face(2).row(0),
            .rows                  = hal::move::rows::Face,
            .address_modifier      = hal::AddressModifier::AddrMod1,
            .destination_32bit_low = true}>();

        // Write transposed Face 2 low bits to Face 1's area in Dest
        hal_lib::move<hal::move::Span<hal::move::SrcA, hal::move::Dst> {
            .from_row              = hal::move::face(2).row(0),
            .to_row                = hal::move::face(1).row(0),
            .rows                  = hal::move::rows::Face,
            .address_modifier      = hal::AddressModifier::AddrMod1,
            .destination_32bit_low = true}>();

        // Write transposed Face 3 low bits to Face 3's area in Dest
        hal_lib::move<hal::move::Span<hal::move::SrcA, hal::move::Dst> {
            .from_row              = hal::move::face(3).row(0),
            .to_row                = hal::move::face(3).row(0),
            .rows                  = hal::move::rows::Face,
            .address_modifier      = hal::AddressModifier::AddrMod1,
            .destination_32bit_low = true}>();

        hal_lib::restore_int8_math_after_dst32b_lo();
    }

    // Restore config state
    hal_lib::set_disable_implied_srca_fmt<0>();
    hal_lib::set_fp32_enabled<1>();
}

// Notes on these template parameters:
// 1. <transpose_of_faces=false, is_32bit=false>: not supported.
// 2. <transpose_of_faces=false, is_32bit=true>: 4x 16x16 face transpose; can be combined with _llk_unpack_A_ with transpose_of_faces=true.
// 3. <transpose_of_faces=true, is_32bit=false>: the default case (full 32x32 tile transpose, non-32-bit).
// 4. <transpose_of_faces=true, is_32bit=true>: full 32x32 tile transpose for 32-bit.
//
// We may want to revisit these template parameters, and perhaps the
// transpose_dest API generally as it's not currently widely used:
// https://github.com/tenstorrent/tt-llk/issues/290
/**
 * @brief Transpose a tile in place within the destination register.
 *
 * For 32-bit datums uses the format-switching path (low/high 16-bit halves transposed separately to avoid
 * clobbering); otherwise runs the preconfigured transpose MOP. transpose_of_faces controls whether the face
 * arrangement is transposed in addition to the elements within each face.
 *
 * @tparam transpose_of_faces: Also transpose the arrangement of faces, not just elements within a face.
 * @tparam is_32bit: True for 32-bit datums (uses the format-switching transpose path).
 * @param dst_index: Tile index into the destination register.
 * @note Call @ref _llk_math_transpose_dest_init_ with matching template args before this
 *       function, and @ref _llk_math_transpose_dest_uninit_ after it to restore modified state.
 * @note On the unpack thread, the tile must already be in dest (via @ref _llk_unpack_A_ datacopy);
 *       @ref _llk_unpack_set_srcb_dummy_valid_ marks SrcB valid so the MOVB2D/MOVD2B sequence can run.
 * @note <transpose_of_faces=false, is_32bit=false> is not supported.
 */
template <bool transpose_of_faces = true, bool is_32bit = false>
inline void _llk_math_transpose_dest_(const std::uint32_t dst_index)
{
    namespace sync = hal::sync;
    namespace rwc  = hal::counters::rwc;

    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    hal_lib::reset_counters_abd_f();

    // Wait condition SRCA_VLD is required as MOVB2A doesn't automatically wait
    // for SrcA[MatrixUnit.SrcABank].AllowedClient == SrcClient::MatrixUnit.
    // Wait condition SRCB_VLD is required as MOVD2B doesn't automatically wait
    // for SrcB[MatrixUnit.SrcBBank].AllowedClient == SrcClient::MatrixUnit.
    sync::wait::stall<
        sync::StallTarget::Math,
        sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcAValid | sync::StallCondition::SrcBValid>();

    // Both paths run a MOVD2B/MOVB2D/MOVA2D transpose sequence that flushes any datum with a zero low
    // byte (e.g. bf16 0x4400 = 768.0) when the Src zero-substitution flag is at the operand DEFAULT,
    // corrupting ordinary finite values (same hazard as reduce_row_perform_transpose). transpose_dest
    // owns the PRESERVE policy here — asserted in execute (not init) so it survives any
    // llk_math_hw_configure that ran after the init; skip-if-set keeps it cheap.
    ckernel::math::_configure_preserve_zero_flag_state_();

    if constexpr (is_32bit)
    {
        transpose_dest_32b<transpose_of_faces>();
    }
    else
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template0>::configure_mask_high<2>();
        hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<2, 2, hal::mop::MaskHigh::Preset>();
    }

    rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();
}

/**
 * @brief Program the address-mod slots for a destination-register transpose.
 *
 * @tparam is_32bit: True for 32-bit datums (uses SrcA-stepping mods for the format-switching path).
 */
template <bool is_32bit>
inline void transpose_dest_configure_addrmod()
{
    namespace addr_mod = hal_lib::addr_mod;

    if constexpr (is_32bit)
    {
        constexpr addr_mod::Math next_dest_face {.dest = {.incr = 16}};
        constexpr addr_mod::Math hold {};
        constexpr addr_mod::Math next_face {.srca = {.incr = 16}, .dest = {.incr = 16}};
        constexpr addr_mod::Math rewind {.srca = {.clr = 1}, .dest = {.clr = 1}};
        addr_mod::set<hal::AddressModifier::AddrMod0, next_dest_face>();
        addr_mod::set<hal::AddressModifier::AddrMod1, hold>();
        addr_mod::set<hal::AddressModifier::AddrMod2, next_face>();
        addr_mod::set<hal::AddressModifier::AddrMod3, rewind>();
    }
    else
    {
        constexpr addr_mod::Math next_dest_face {.dest = {.incr = 16}};
        constexpr addr_mod::Math hold {};
        constexpr addr_mod::Math prev_dest_face {.dest = {.incr = 0x3ff & -16}};
        constexpr addr_mod::Math skip_dest_face {.dest = {.incr = 32}};
        addr_mod::set<hal::AddressModifier::AddrMod0, next_dest_face>();
        addr_mod::set<hal::AddressModifier::AddrMod1, hold>();
        addr_mod::set<hal::AddressModifier::AddrMod2, prev_dest_face>();
        addr_mod::set<hal::AddressModifier::AddrMod3, skip_dest_face>();
    }
}

/**
 * @brief Build the transpose MOP, recording the per-face MOVD2B/TRNSPSRCB/MOVB2D-MOVB2A sequence into the replay buffer.
 *
 * The 32-bit path records a 16-instruction replay buffer and drives it with a Template 1 MOP (mop::loop); the
 * non-32-bit path records a 15-instruction replay buffer and runs the seven per-face steps with a Template 0 MOP
 * (mop::foreach_mask_bit).
 *
 * @tparam transpose_of_faces: Also transpose the arrangement of faces, not just elements within a face.
 * @tparam is_32bit: True for 32-bit datums (records the format-switching transpose sequence).
 */
template <bool transpose_of_faces, bool is_32bit>
inline void transpose_dest_configure_mop()
{
    namespace mop    = hal::mop;
    namespace replay = hal::replay;

    if constexpr (is_32bit)
    {
        replay::record<hal_lib::transpose_dest::REPLAY_32B>(
            []
            {
                // Low halves of Dst face 0 -> SrcB face 1: four MOVD2B
                hal_lib::move<hal::move::Span<hal::move::Dst, hal::move::SrcB> {
                    .from_row         = hal::move::face(0).row(0),
                    .to_row           = hal::move::face(1).row(0),
                    .rows             = hal::move::rows::Face,
                    .address_modifier = hal::AddressModifier::AddrMod1,
                    .source_32bit_low = true}>();

                hal::tensix_registers::SrcB.transpose();

                // SrcB face 1, rows 0..11 -> SrcA face 0, rows 0..11: three MOVB2A (the MOP issues the fourth)
                hal_lib::move<hal::move::Span<hal::move::SrcB, hal::move::SrcA> {
                    .from_row         = hal::move::face(1).row(0),
                    .to_row           = hal::move::face(0).row(0),
                    .rows             = hal::move::RowCount {12},
                    .address_modifier = hal::AddressModifier::AddrMod1}>();

                // High halves of Dst face 0 -> SrcB face 1: four MOVD2B
                hal_lib::move<hal::move::Span<hal::move::Dst, hal::move::SrcB> {
                    .from_row         = hal::move::face(0).row(0),
                    .to_row           = hal::move::face(1).row(0),
                    .rows             = hal::move::rows::Face,
                    .address_modifier = hal::AddressModifier::AddrMod1}>();

                hal::tensix_registers::SrcB.transpose();

                // SrcB face 1, rows 0..11 -> Dst face 0, rows 0..11: three MOVB2D (REPLAY_32B_HI's caller issues the fourth)
                hal_lib::move<hal::move::Span<hal::move::SrcB, hal::move::Dst> {
                    .from_row         = hal::move::face(1).row(0),
                    .to_row           = hal::move::face(0).row(0),
                    .rows             = hal::move::RowCount {12},
                    .address_modifier = hal::AddressModifier::AddrMod1}>();
            });

        constexpr std::uint32_t loop_op_0 = replay::get_operation<hal_lib::transpose_dest::REPLAY_32B_LO>();
        constexpr std::uint32_t loop_op_1 =
            hal::fpu::MatrixUnit.operation().transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_srca<hal::AddressModifier::AddrMod2>>();
        constexpr std::uint32_t loop_op_last_outer =
            hal::fpu::MatrixUnit.operation().transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_srca<hal::AddressModifier::AddrMod3>>();

        mop::program(mop::loop(4, mop::loop(1, loop_op_0, loop_op_1)).patch(mop::last_outer, loop_op_last_outer));
    }
    else
    {
        replay::record<replay::BufferRange {16, 15}>(
            []
            {
                // ABCD: SrcB face 1 -> SrcA face 0, the last move with dst += 16
                hal_lib::move<hal::move::Span<hal::move::SrcB, hal::move::SrcA> {
                    .from_row               = hal::move::face(1).row(0),
                    .to_row                 = hal::move::face(0).row(0),
                    .rows                   = hal::move::rows::Face,
                    .address_modifier       = hal::AddressModifier::AddrMod1,
                    .final_address_modifier = hal::AddressModifier::AddrMod0}>();

                // EFGHIJKLM
                hal_lib::move<hal::move::Span<hal::move::Dst, hal::move::SrcB> {
                    .from_row         = hal::move::face(0).row(0),
                    .to_row           = hal::move::face(1).row(0),
                    .rows             = hal::move::rows::Face,
                    .address_modifier = hal::AddressModifier::AddrMod1}>();
                hal::tensix_registers::SrcB.transpose();
                hal_lib::move<hal::move::Span<hal::move::SrcB, hal::move::Dst> {
                    .from_row               = hal::move::face(1).row(0),
                    .to_row                 = hal::move::face(0).row(0),
                    .rows                   = hal::move::rows::Face,
                    .address_modifier       = hal::AddressModifier::AddrMod1,
                    .final_address_modifier = hal::AddressModifier::AddrMod0}>(); // dst += 16

                // NO: SrcA face 0 into the Dst face two behind the counter, in two halves; ADDR_MOD_2 steps the counter
                // back 16 after each, so the second half's offset is relative to the stepped counter.
                constexpr hal::move::Transfer<hal::move::SrcA, hal::move::Dst> srca_rows_0_7_to_dest {
                    .from_row         = hal::move::face(0).row(0),
                    .to_row           = hal::move::relative_row<0 - 32>(),
                    .number_of_rows   = hal::move::rows::Eight,
                    .address_modifier = hal::AddressModifier::AddrMod2};
                constexpr hal::move::Transfer<hal::move::SrcA, hal::move::Dst> srca_rows_8_15_to_dest {
                    .from_row         = hal::move::face(0).row(8),
                    .to_row           = hal::move::relative_row<8 - 16>(),
                    .number_of_rows   = hal::move::rows::Eight,
                    .address_modifier = hal::AddressModifier::AddrMod2};
                hal::fpu::MatrixUnit.transfer<srca_rows_0_7_to_dest>();
                hal::fpu::MatrixUnit.transfer<srca_rows_8_15_to_dest>();
            });

        // The next 7 instructions expand as follows:
        // Face 0: 4x MOVD2B, TRNSPSRCB, 4x MOVB2D, dst += 16 (EFGHIJKLM)
        // Face 1: 4x MOVD2B, TRNSPSRCB, 4x MOVB2A, dst += 16 (EFGHI, ABCD..)
        // Face 2: 4x MOVD2B (dst -= 16), TRNSPSRCB, 4x MOVB2D, dst += 32 (..EFG, P, IJKL, Q)
        // Face 3: 4x MOVD2B, TRNSPSRCB, 4x MOVB2D, dst += 16 (EFGHIJKLM..)
        // Face 1: 2x MOVA2D (2x dst -= 16) (..NO)

        constexpr std::uint32_t EFGHIJKLM = replay::get_operation<replay::BufferRange {20, 9}>();
        constexpr std::uint32_t EFGHI     = replay::get_operation<replay::BufferRange {20, 5}>();
        constexpr std::uint32_t ABCDEFG   = replay::get_operation<replay::BufferRange {16, 7}>();
        // Dst face rows 12..15 into SrcB face 1 rows 12..15, dst -= 16
        constexpr hal::move::Transfer<hal::move::Dst, hal::move::SrcB> dest_rows_12_15_to_srcb {
            .from_row         = hal::move::face(0).row(12),
            .to_row           = hal::move::face(1).row(12),
            .number_of_rows   = hal::move::rows::Four,
            .address_modifier = hal::AddressModifier::AddrMod2};
        constexpr std::uint32_t P    = hal::fpu::MatrixUnit.operation().transfer<dest_rows_12_15_to_srcb>();
        constexpr std::uint32_t IJKL = replay::get_operation<replay::BufferRange {24, 4}>();
        constexpr std::uint32_t Q =
            hal::fpu::MatrixUnit.operation().transfer<hal_lib::transpose_dest::transposed_rows_12_15_to_dest<hal::AddressModifier::AddrMod3>>(); // dst += 32
        constexpr std::uint32_t EFGHIJKLMNO = replay::get_operation<replay::BufferRange {20, 11}>();

        // The following MOP config simply runs the above 7 instructions in order (when executed with zmask 0b10).
        // Template 0 slots: A0..A3 = EFGHIJKLM, EFGHI, ABCDEFG, P; B = IJKL; skip A = Q; skip B = EFGHIJKLMNO.
        mop::program(mop::foreach_mask_bit(mop::if_clear(EFGHIJKLM, EFGHI, ABCDEFG, P, IJKL), mop::otherwise(Q, EFGHIJKLMNO)));
    }
}

/**
 * @brief Configure the math thread (address mods and MOP) for a destination-register transpose.
 *
 * @tparam transpose_of_faces: Also transpose the arrangement of faces, not just elements within a face.
 * @tparam is_32bit: True for 32-bit datums (configures the format-switching transpose path).
 * @note @ref _llk_math_transpose_dest_ runs the configured transpose with matching template args.
 */
template <bool transpose_of_faces = true, bool is_32bit = false>
inline void _llk_math_transpose_dest_init_()
{
    transpose_dest_configure_addrmod<is_32bit>();
    transpose_dest_configure_mop<transpose_of_faces, is_32bit>();

    namespace cfg = hal::cfg;
    hal_lib::enable_src_dvalid_clear();
}

/**
 * @brief Uninitialize/cleanup after a destination-register transpose, restoring modified state to defaults.
 *
 * @note Reverses @ref _llk_math_transpose_dest_init_; currently a no-op since all state is transient.
 */
inline void _llk_math_transpose_dest_uninit_()
{
    // No state to restore - all states are transient or default
}

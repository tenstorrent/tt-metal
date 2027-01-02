// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "experimental/llk_custom_mm_common.h"
#include "experimental/llk_math_custom_mm.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

namespace hal_lib
{

// The first Rows rows of in0's two Dest faces into SrcB: face 0 at SrcB row 0, face 1 (Dest row 16) at SrcB row 8.
template <std::uint16_t Rows>
inline __attribute__((always_inline)) void custom_mm_reuse_in0_faces_to_srcb()
{
    namespace move = hal::move;
    constexpr move::Span<move::Dst, move::SrcB> face0 {
        .from_row = 0, .to_row = 0, .rows = move::RowCount {Rows}, .address_modifier = hal::AddressModifier::AddrMod2};
    constexpr move::Span<move::Dst, move::SrcB> face1 {
        .from_row = 16, .to_row = 8, .rows = move::RowCount {Rows}, .address_modifier = hal::AddressModifier::AddrMod2};
    hal::fpu::MatrixUnit.transfer<face0>();
    hal::fpu::MatrixUnit.transfer<face1>();
}

inline __attribute__((always_inline)) void custom_mm_reuse_set_dest_offset(const std::uint32_t offset)
{
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::DestTargetRegCfgMath::Offset, hal::cfg::Sec::S0>(offset);
}

} // namespace hal_lib

// Second matmul of a fused chain.  in0 is *not* unpacked from L1 — it is moved
// straight out of DEST into SrcB with MOVD2B.  Only SrcA (the weights) is unpacked.
//
// Source (in0) tile layout in DEST — what `custom_mm<DenseSplitAcc>`
// produces after its finalization step, for an in0 tile of shape [r, 32]:
//     cols  0..15  ->  rows  base + 0  .. base + (r-1)
//     cols 16..31  ->  rows  base + 16 .. base + 16 + (r-1)
//     next tile at base + src_tile_stride   (32 for a Dense layout, else 64)
//
// Output (accumulator) tile layout in DEST — the dense 2x8-row layout shared
// with the SDPA custom matmuls:
//     cols  0..15  ->  rows base + 0 .. base + 7
//     cols 16..31  ->  rows base + 8 .. base + 15
//     next tile at base + 16
// Half the DEST footprint of a `custom_mm` output tile, which is what lets the
// two matmuls' live ranges coexist in half DEST.  Pack it with Zstride = 8 rows
// and Wstride = 16 rows (see `custom_mm_reuse_dest_srcb_pack_init`).
//
// Constraints:
// - in0 (SrcB) tile shape: [{1, 2, 4, 8}, 32]; in1 (SrcA) tile shape: [32, 32]
// - rt_dim: 1
// - nt_dim: 1 to 16
// - kt_dim: any integer from 1 to 256 (inclusive)
// - fidelity: LoFi only (the producing custom_mm may be HiFi2, see CUSTOM_MM_REUSE_REPLAY_OFFSET)

inline void custom_mm_reuse_dest_srcb_configure_addrmod()
{
    namespace addr_mod = hal_lib::addr_mod;

    // Next face in the output width dim (cols 16..31)
    constexpr addr_mod::Math next_width_face {.srca = {.incr = 16}, .dest = {.incr = 8}};
    addr_mod::set<hal::AddressModifier::AddrMod0, next_width_face>();
    // Next face in the inner (K) dim: SrcB rows 8..15; Dest returns to the tile base
    constexpr addr_mod::Math next_inner_face {.srca = {.incr = 16}, .srcb = {.incr = 8}, .dest = {.cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod1, next_inner_face>();
    // NOP — used by the DEST -> SrcB moves
    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod2, hold>();
    constexpr addr_mod::Math next_output_tile {.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 8, .c2cr = 1}};
    addr_mod::set<hal::AddressModifier::AddrMod3, next_output_tile>();
}

// FPU half of the math replay buffer: [replay_buf_offset, replay_buf_offset + 16).
constexpr std::uint32_t CUSTOM_MM_REUSE_FPU_REPLAY_LEN = 16;
constexpr std::uint32_t CUSTOM_MM_REUSE_REPLAY_LEN     = 4;
// Top-anchored (slots 12..15 of the FPU half) so a LoFi custom_mm program, which sits at the window base (at most 11
// slots: a full in1 tile with 8-row in0 faces), cannot overwrite it.  That is what lets this one load before the first
// matmul instead of between them.
// A HiFi2 custom_mm program takes 13 to 16 slots, so it and this program overwrite each other.  Around a HiFi2
// custom_mm, load this program after the matmul (load_replay = true) and re-run _llk_math_custom_mm_init_ before the
// next custom_mm call; _replay_init_ ahead of the matmul is not supported.  Under LLK asserts both orders are checked:
// this op asserts no custom_mm program load has reached its slots since it loaded, and custom_mm asserts its init ran
// again.
constexpr std::uint32_t CUSTOM_MM_REUSE_REPLAY_OFFSET = ckernel::math::replay_buf_offset + CUSTOM_MM_REUSE_FPU_REPLAY_LEN - CUSTOM_MM_REUSE_REPLAY_LEN;
static_assert(
    CUSTOM_MM_REUSE_REPLAY_OFFSET >= custom_mm_replay_end(ckernel::MathFidelity::LoFi), "replay program overlaps custom_mm's LoFi one at the window base");
static_assert(
    CUSTOM_MM_REUSE_REPLAY_OFFSET + CUSTOM_MM_REUSE_REPLAY_LEN <= ckernel::math::replay_buf_offset + CUSTOM_MM_REUSE_FPU_REPLAY_LEN,
    "replay program runs past the FPU half of the math replay window");
static_assert(
    custom_mm_replay_end(ckernel::MathFidelity::HiFi2) <= ckernel::math::replay_buf_offset + CUSTOM_MM_REUSE_FPU_REPLAY_LEN,
    "custom_mm's HiFi2 program runs past the FPU half of the math replay window");

// Under LLK asserts: this program is about to overwrite the top of the FPU replay half.  A HiFi2 custom_mm, whose
// program reaches there, must run its init again before its next call, and custom_mm program loads count from here.
inline void custom_mm_reuse_dest_srcb_note_replay_load()
{
    const std::uint32_t mode = llk_assert_custom_mm_math_mode;
    const bool hifi2         = (mode & 0xff) == static_cast<std::uint32_t>(ckernel::MathFidelity::HiFi2);
    if (hifi2 && custom_mm_replay_end(ckernel::MathFidelity::HiFi2) > CUSTOM_MM_REUSE_REPLAY_OFFSET)
    {
        llk_assert_custom_mm_math_mode = CUSTOM_MM_MATH_MODE_REPLAY_OVERWRITTEN;
    }
    llk_assert_custom_mm_replay_end = 0;
}

inline void custom_mm_reuse_dest_srcb_configure_mop()
{
    LLK_ASSERT_BLOCK(custom_mm_reuse_dest_srcb_note_replay_load());
    // One output tile = 4 MVMULs (2 SrcA faces along K x 2 along N), all
    // accumulating into the 16 DEST rows of that tile.
    hal::replay::record<hal::replay::BufferRange {CUSTOM_MM_REUSE_REPLAY_OFFSET, CUSTOM_MM_REUSE_REPLAY_LEN}>(
        []
        {
            hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {
                .address_modifier = hal::AddressModifier::AddrMod0, .release = hal::fpu::SourceRelease::None}>(); // K 0..15  x N 0..15
            hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {
                .address_modifier = hal::AddressModifier::AddrMod1, .release = hal::fpu::SourceRelease::None}>(); // K 0..15  x N 16..31
            hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {
                .address_modifier = hal::AddressModifier::AddrMod0, .release = hal::fpu::SourceRelease::None}>(); // K 16..31 x N 0..15
            hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {
                .address_modifier = hal::AddressModifier::AddrMod3, .release = hal::fpu::SourceRelease::SrcA}>(); // K 16..31 x N 16..31
        });
}

// Loads the replay program.  May run before the first matmul only around a LoFi custom_mm; see
// CUSTOM_MM_REUSE_REPLAY_OFFSET for the HiFi2 order.
inline void _llk_math_custom_mm_reuse_dest_srcb_replay_init_()
{
    custom_mm_reuse_dest_srcb_configure_mop();
}

// custom_mm rewrites all eight ADDR_MODs each invocation, so this must follow its last
// math instruction.  Set load_replay = false when _replay_init_ has already run.
template <bool load_replay = true>
inline void _llk_math_custom_mm_reuse_dest_srcb_init_()
{
    custom_mm_reuse_dest_srcb_configure_addrmod();
    if constexpr (load_replay)
    {
        custom_mm_reuse_dest_srcb_configure_mop();
    }
}

// src_index / dst_index are bank-relative DEST *row* offsets (not tile slots).
//
// Preconditions:
// - the unpacker has issued a zero-and-set-dvalid on SrcB
// - DEST at dst_index is zero
// - for in0_tile_r_dim < 4, rows of the producing custom_mm's output above the tile
//   height should be zero (its clear_src=false power optimization can leave stale
//   products there; MOV_4_ROWS drags two such rows into SrcB for in0_tile_r_dim == 2 —
//   benign today because the packer reads only in0_tile_r_dim rows per face, but the
//   cross-op coupling is real)
template <std::uint32_t in0_tile_r_dim>
inline void _llk_math_custom_mm_reuse_dest_srcb_(
    const std::uint32_t src_index, const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t nt_dim, const std::uint32_t src_tile_stride)
{
    static_assert(
        in0_tile_r_dim == 1 || in0_tile_r_dim == 2 || in0_tile_r_dim == 4 || in0_tile_r_dim == 8,
        "custom_mm_reuse_dest_srcb: in0 tile height must be 1, 2, 4 or 8");

    LLK_ASSERT(
        llk_assert_custom_mm_replay_end <= CUSTOM_MM_REUSE_REPLAY_OFFSET,
        "custom_mm_reuse_dest_srcb: a HiFi2 custom_mm init overwrote the replay program; load it after the matmul (load_replay = true)");

    const std::uint32_t dest_buffer_base = get_dest_buffer_base();
    namespace sync                       = hal::sync;
    sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::SfpuIdle | sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();

    for (std::uint32_t i = 0; i < kt_dim; i++)
    {
        hal_lib::custom_mm_reuse_set_dest_offset(src_index + i * src_tile_stride + dest_buffer_base);
        hal_lib::reset_counters_abd_f();

        // DEST -> SrcB.  MVMULs 1/2 read SrcB rows 0..7 (K cols 0..15) and
        // MVMULs 3/4 read rows 8..15 (K cols 16..31), so source face0 lands at
        // SrcB row 0 and source face1 (DEST row +16) at SrcB row 8.
        // r_dim 2 or 4 copy four rows per face: rows r..3 of a custom_mm output face are zero (its in0 unpack clears
        // the SrcB rows above the tile height), so over-copying them is harmless.
        constexpr std::uint16_t rows_per_face = in0_tile_r_dim == 8 ? 8 : (in0_tile_r_dim == 1 ? 1 : 4);
        hal_lib::custom_mm_reuse_in0_faces_to_srcb<rows_per_face>();

        hal_lib::custom_mm_reuse_set_dest_offset(dst_index + dest_buffer_base);
        for (std::uint32_t j = 0; j < nt_dim; j++)
        {
            hal::replay::run<hal::replay::BufferRange {CUSTOM_MM_REUSE_REPLAY_OFFSET, CUSTOM_MM_REUSE_REPLAY_LEN}>();
        }
    }

    namespace rwc = hal::counters::rwc;
    constexpr rwc::MathCounter reset_abd_release_b {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B};
    rwc::set<reset_abd_release_b>();
}

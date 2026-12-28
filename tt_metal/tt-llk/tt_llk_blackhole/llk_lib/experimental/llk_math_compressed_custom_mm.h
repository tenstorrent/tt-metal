// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cmath_common.h"
#include "experimental/llk_custom_mm_common.h"
#include "experimental/llk_math_custom_mm.h"
#include "hal/counters/rwc.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;
using namespace ckernel::math;

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32], or [32, 32] with full_in0
// in1 tile shape: [32, 32]
// rt_dim: any integer of 1 or more, as long as the rt_dim * ct_dim output tiles fit in the DEST sync region
// ct_dim: any integer from 1 to 64, with the same DEST bound (custom_mm_tile_rows of the CustomMmDestLayout per
//         output tile); nothing else bounds it
// kt_dim: even number from 2 to 254 (inclusive), and to COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM with full_in0; the
//         unpack thread asserts both bounds
// fidelity: LoFi only
// throttle: not supported
//
// in0 is [rt_dim, kt_dim] tiles and the output [rt_dim, ct_dim] tiles, both in row-major order. The block is done one
// in0 tile-row at a time, each row a pass over the weight metadata into the output tiles of that row.

// The MVMULs of a weight tile that are replayed. The execute issues the last one itself, as its Src clears differ by
// position: three of the four of a short in0 tile, fifteen of the sixteen of a [32, 32] one.
constexpr std::uint32_t COMPRESSED_CUSTOM_MM_REPLAY_LEN          = 3;
constexpr std::uint32_t COMPRESSED_CUSTOM_MM_FULL_IN0_REPLAY_LEN = 15;

namespace hal_lib
{

// Address mods a [32, 32] in0 tile adds. An MVMUL multiplies 8 SrcB rows by one SrcA face into 8 DEST rows, so a
// [32, 32] x [32, 32] tile pair is 16 of them. With in0 faces (row, k) at SrcB row 16 * (2 * row + k), in1 faces
// (k, col) at SrcA row 16 * (2 * k + col) and output faces (row, col) at DEST row 16 * (2 * row + col), the walk goes
// k face, then output face row, then output face column, then the two 8-row halves of the face:
//
//   k  row col half | SrcA SrcB DEST | then
//   0   0   0   0   |   0    0    0  | next half
//   0   0   0   1   |   0    8    8  | next column
//   0   0   1   0   |  16    0   16  | next half
//   0   0   1   1   |  16    8   24  | next face row
//   0   1   0   0   |   0   32   32  | next half
//   0   1   0   1   |   0   40   40  | next column
//   0   1   1   0   |  16   32   48  | next half
//   0   1   1   1   |  16   40   56  | next k face
//   1   the same eight steps one k face on in both sources: SrcA 32 and 48, SrcB 16 to 56, DEST 0 to 56
//
// The SrcA and SrcB counters wrap at 64 rows and DEST at 1024, so a step back is the complement. Run after
// custom_mm_configure_addrmod: overrides its ADDR_MOD_0, 1, 4 and 5, and keeps ADDR_MOD_2 and 3, which end the tile
// and the k-row as they do for a short in0 tile.
inline void compressed_custom_mm_configure_full_in0_addrmod()
{
    constexpr std::uint32_t mvmul_rows = FACE_R_DIM / 2;              // SrcB rows one MVMUL reads and DEST rows it writes
    constexpr std::uint32_t src_rows   = TILE_NUM_FACES * FACE_R_DIM; // the SrcA and SrcB row counters wrap here
    constexpr std::uint32_t dest_rows  = DEST_REGISTER_FULL_SIZE;     // the DEST row counter wraps here
    // From the bottom half of an in0 face to the top half of the in0 face one face row down
    constexpr std::uint32_t srcb_face_row_step = 2 * FACE_R_DIM - mvmul_rows;
    // From the top of an output tile to its last 8 rows
    constexpr std::uint32_t dest_tile_step = TILE_NUM_FACES * FACE_R_DIM - mvmul_rows;

    // The lower 8 rows of the same in0 and output faces
    constexpr addr_mod::Math next_half {.srcb = {.incr = mvmul_rows}, .dest = {.incr = mvmul_rows}};
    addr_mod::set<hal::AddressModifier::AddrMod0, next_half>();
    // The next in1 and output face, back to the top half of the in0 face
    constexpr addr_mod::Math next_column {.srca = {.incr = FACE_R_DIM}, .srcb = {.incr = src_rows - mvmul_rows}, .dest = {.incr = mvmul_rows}};
    addr_mod::set<hal::AddressModifier::AddrMod1, next_column>();
    // The in0 face of the next face row, back to the first in1 face of this k face
    constexpr addr_mod::Math next_face_row {.srca = {.incr = src_rows - FACE_R_DIM}, .srcb = {.incr = srcb_face_row_step}, .dest = {.incr = mvmul_rows}};
    addr_mod::set<hal::AddressModifier::AddrMod4, next_face_row>();
    // One k face on in SrcA and SrcB, back to the top of the output tile
    constexpr addr_mod::Math next_k_face {
        .srca = {.incr = FACE_R_DIM}, .srcb = {.incr = src_rows - srcb_face_row_step}, .dest = {.incr = dest_rows - dest_tile_step}};
    addr_mod::set<hal::AddressModifier::AddrMod5, next_k_face>();
}

// The first seven MVMULs of one k face of a [32, 32] in0 tile; what follows the eighth depends on the k face.
inline __attribute__((always_inline)) void compressed_custom_mm_full_in0_k_face_mvmuls()
{
    custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // row 0, column 0, top half
    custom_mm_mvmul<hal::AddressModifier::AddrMod1>(); // row 0, column 0, bottom half
    custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // row 0, column 1, top half
    custom_mm_mvmul<hal::AddressModifier::AddrMod4>(); // row 0, column 1, bottom half
    custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // row 1, column 0, top half
    custom_mm_mvmul<hal::AddressModifier::AddrMod1>(); // row 1, column 0, bottom half
    custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // row 1, column 1, top half
}

} // namespace hal_lib

/**
 * @brief Record the replayed MVMULs of one weight tile.
 *
 * @tparam full_in0: The in0 (SrcB) tiles are [32, 32], values = <true/false>.
 */
template <bool full_in0>
inline void _llk_math_compressed_custom_mm_mop_config_()
{
    if constexpr (full_in0)
    {
        hal::replay::record<hal::replay::BufferRange {ckernel::math::replay_buf_offset, COMPRESSED_CUSTOM_MM_FULL_IN0_REPLAY_LEN}>(
            []
            {
                hal_lib::compressed_custom_mm_full_in0_k_face_mvmuls();
                hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod5>(); // row 1, column 1, bottom half of k face 0
                hal_lib::compressed_custom_mm_full_in0_k_face_mvmuls();
            });
    }
    else
    {
        hal::replay::record<hal::replay::BufferRange {ckernel::math::replay_buf_offset, COMPRESSED_CUSTOM_MM_REPLAY_LEN}>(
            []
            {
                hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // F0 @ F0 => 0
                hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod1>(); // F0 @ F1 (F2 if transpose) => 16
                hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod0>(); // F1 @ F2 (F1 if transpose) => 0
            });
    }
}

/**
 * @brief Configure the math thread for compressed custom_mm: programs address mods and the MVMUL replay buffer.
 *
 * @tparam transpose: Transpose in1 faces during the multiply. Not with full_in0.
 * @tparam layout: DEST layout of the output tiles: Default, Dense or Compact, see CustomMmDestLayout. Pack with the
 *                 same layout through @ref _llk_pack_custom_mm_init_. With full_in0 the output tiles are [32, 32]
 *                 and take the 64 rows of Default.
 * @tparam clear_src: Give back the SrcB bank the unpack init's first clear hands over. No default: it must match the
 *                    clear_src of the unpack init.
 * @tparam full_in0: The in0 (SrcB) tiles are [32, 32], values = <true/false>; false is [{1, 2, 4, 8}, 32]. Must
 *                   match the execute and both unpack calls.
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_compressed_custom_mm_init_.
 */
template <bool transpose, CustomMmDestLayout layout, bool clear_src, bool full_in0 = false>
inline void _llk_math_compressed_custom_mm_init_()
{
    // There is no split accumulation: finalizing it after a skipped (bfp0) weight tile waits on a SrcA bank the
    // unpacker never fills, which hangs math.
    static_assert(!custom_mm_split_acc(layout), "compressed_custom_mm: the SplitAcc layouts are not supported");
    static_assert(
        !full_in0 || (!transpose && layout == CustomMmDestLayout::Default),
        "compressed_custom_mm: a [32, 32] in0 tile needs the Default layout and no transpose");
    // The address mods of plain custom_mm, of which a [32, 32] in0 tile overrides four. For a short in0 tile only the
    // per-tile metadata walk in the execute differs from plain custom_mm.
    custom_mm_configure_addrmod<transpose, layout>();
    if constexpr (full_in0)
    {
        hal_lib::compressed_custom_mm_configure_full_in0_addrmod();
    }
    _llk_math_compressed_custom_mm_mop_config_<full_in0>();

    if constexpr (clear_src)
    {
        // Give back the SrcB bank that the unpack init's first clear handed over.
        // MATH first, so the previous op's last SrcB flip has landed before SRCB_VLD is tested.
        hal::sync::wait::stall<hal::sync::StallTarget::Math, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SrcBValid>();
        namespace rwc = hal::counters::rwc;
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B}>();
    }

    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Run compressed custom_mm over one in0 tile-row of kt_dim k-tiles into DEST, skipping the weight tiles the
 *        metadata marks empty.
 *
 * @tparam layout: Must match the init.
 * @tparam full_in0: Must match the init. A template parameter so that the MVMUL replay is a constant in the tile loop.
 * @param base_address_meta: L1 byte address of the per-tile format metadata.
 * @param dst_index: First DEST output tile, counted in custom_mm_tile_rows of the layout.
 * @param kt_dim: Number of k-tiles to accumulate.
 * @param ct_dim: Number of output column tiles, 1 to 64, as long as they fit in the DEST sync region: 32 Compact,
 *                16 Dense or 8 Default tiles in a 16-bit SyncHalf DEST, twice that in SyncFull, half with fp32.
 * @note Call @ref _llk_math_compressed_custom_mm_init_ first.
 * @note Callers that know the DEST sync mode should also assert @ref custom_mm_fits_dest.
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_compressed_custom_mm_.
 */
template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool full_in0 = false>
inline void _llk_math_compressed_custom_mm_(
    const std::uint32_t base_address_meta, const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t ct_dim = 1)
{
    static_assert(!custom_mm_split_acc(layout), "compressed_custom_mm: the SplitAcc layouts are not supported, see the init");
    static_assert(!full_in0 || layout == CustomMmDestLayout::Default, "compressed_custom_mm: a [32, 32] in0 tile needs the Default layout, see the init");
    constexpr std::uint32_t tile_rows     = custom_mm_tile_rows(layout);
    constexpr DstTileShape dst_tile_shape = tile_rows == 16 ? DstTileShape::Tile16x16 : (tile_rows == 32 ? DstTileShape::Tile32x16 : DstTileShape::Tile32x32);
    hal_lib::set_dst_write_addr<dst_tile_shape, UnpackDestination::SrcRegs>(dst_index);

    namespace sync = hal::sync;
    namespace rwc  = hal::counters::rwc;
    constexpr std::uint32_t replay_len = full_in0 ? COMPRESSED_CUSTOM_MM_FULL_IN0_REPLAY_LEN : COMPRESSED_CUSTOM_MM_REPLAY_LEN;
    constexpr hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, replay_len};
    constexpr rwc::MathCounter reset_abd_release_b {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = rwc::Src::B};

    const std::uint32_t* meta_ptr = reinterpret_cast<const std::uint32_t*>(base_address_meta);
    std::uint32_t index           = 0;
    std::uint32_t meta_index      = 0;
    std::uint32_t meta            = meta_ptr[meta_index] >> 3;

    for (std::uint32_t i = 0; i < kt_dim; i++)
    {
        for (std::uint32_t j = 0; j < ct_dim - 1; j++)
        {
            std::uint32_t fmt = meta & 0x3;
            if (fmt != 0)
            {
                hal::replay::run<replay_range>();
                hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod2, hal::fpu::SourceRelease::SrcA>();
            }
            else
            {
                // TTI_ADDRMOD_ONLY is an SFPLOAD, so it stays a raw TTI.
                TTI_ADDRMOD_ONLY(ADDR_MOD_2);
            }
            index++;
            if (index == 10)
            {
                index = 0;
                meta_index++;
                meta = meta_ptr[meta_index] >> 3;
            }
            else
            {
                meta >>= 3;
            }
        }
        std::uint32_t fmt = meta & 0x3;
        if (fmt != 0)
        {
            hal::replay::run<replay_range>();
            hal_lib::custom_mm_mvmul<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>();
        }
        else
        {
            // Wait for math to drain first, so SRCB_VLD is tested on the bank the previous MVMUL's CLR_AB flipped to
            sync::wait::stall<sync::StallTarget::Math, sync::StallCondition::MathIdle | sync::StallCondition::SrcBValid>();
            rwc::set<reset_abd_release_b>();
        }
        index++;
        if (index == 10)
        {
            index = 0;
            meta_index++;
            meta = meta_ptr[meta_index] >> 3;
        }
        else
        {
            meta >>= 3;
        }
    }
}

/**
 * @brief Run compressed custom_mm over rt_dim in0 tile-rows of kt_dim k-tiles into DEST: one pass over the weight
 *        metadata per in0 tile-row, into the ct_dim output tiles of that row.
 *
 * @tparam layout: Must match the init.
 * @tparam full_in0: Must match the init.
 * @param base_address_meta: L1 byte address of the per-tile format metadata.
 * @param dst_index: First DEST output tile, counted in custom_mm_tile_rows of the layout. Output tile (r, c) goes to
 *                   dst_index + r * ct_dim + c.
 * @param kt_dim: Number of k-tiles to accumulate.
 * @param ct_dim: Number of output column tiles, 1 to 64.
 * @param rt_dim: Number of in0 tile-rows, 1 or more. The rt_dim * ct_dim output tiles have to fit in the DEST sync
 *                region: 32 Compact, 16 Dense or 8 Default tiles in a 16-bit SyncHalf DEST, twice that in SyncFull,
 *                half with fp32.
 * @note Call @ref _llk_math_compressed_custom_mm_init_ first.
 * @note Callers that know the DEST sync mode should also assert @ref custom_mm_fits_dest for rt_dim * ct_dim tiles.
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_compressed_custom_mm_ with the same rt_dim.
 */
template <CustomMmDestLayout layout = CustomMmDestLayout::Default, bool full_in0 = false>
inline void _llk_math_compressed_custom_mm_(
    const std::uint32_t base_address_meta, const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    LLK_ASSERT(rt_dim >= 1, "compressed custom_mm: rt_dim must be at least 1");
    for (std::uint32_t r = 0; r < rt_dim; r++)
    {
        _llk_math_compressed_custom_mm_<layout, full_in0>(base_address_meta, dst_index + r * ct_dim /*dst_index*/, kt_dim, ct_dim);
    }
}

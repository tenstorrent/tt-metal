// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// tilize (unpack and math halves): one tile row of row-major L1 -> Dest. Pack reads the result by its layout
// (pack.h: DestRowPairs, DestStrided).
//
//   tilize_params              the plan (exact or fast), formats, straight to Dest, tiles, L1 row length
//   tilize_params_from(Plan)
//   tilize_unpack_configure<P>()  unpacker 0 on top of unpack's configure: exact: tileize mode, one 32x32 window
//                                 per UNPACR (X = 1024), the L1 row length as the shift amount; fast: 32-datum
//                                 tiles, the row length as Y dim, Z = one L1 row, a 32-read mask MOP (SrcA valid
//                                 every 8 reads)
//   tilize_unpack_execute<P>(...) exact: one tile per UNPACR (unpack's per-tile context hand-shake, straight to
//                                 Dest included); fast: the whole chunk, one MOP
//   tilize_math_configure<P>()    exact: copy's configure with a whole-tile MOP (8 moves per SrcA bank); fast: 8-row
//                                 moves 16 Dest rows apart, a 16-bit view of Dest; both: the Dest address remap on
//   tilize_math_execute<P>(...)
//   tilize<On, Pl>(...)           the entry, on the unpack and math threads
//
// Departure from the shape: unpack's configure and per-tile step are reused, then the tilize-only fields written
// over them, rather than a RowMajor branch inside unpack.h (other ops change unpack.h in parallel).
// The Dest address remap: every tilize configure turns it on and nothing turns it off, as in 1.0 (fast_tilize_init
// sets it, no uninit clears it; the exact plan gives the same bytes either way). The fast plan's math needs it, and
// a later strided pack (untilize) needs it on from before math wrote Dest, so clearing it would break that op.
// A per-thread copy makes it cost nothing after the first time; the first time waits until no other Dest
// section is in use, as 1.0's llk_math_reconfig_remap does.

#include <cstdint>

#include "hal/mop.h"
#include "hal/sync.h"
#include "llk_lib/copy.h"
#include "llk_lib/dest.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/limits.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "llk_lib/unpack.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct tilize_params
{
    bool fast                 = false;
    bool straight             = false;
    bool dest_fp32            = false;
    DataFormat reads          = DataFormat::Invalid; // L1
    DataFormat writes         = DataFormat::Invalid; // SrcA or Dest
    std::uint32_t tiles       = 1;                   // tiles of the call (the fast MOP reads all of them per row)
    std::uint32_t row_datums  = 32;                  // datums from one L1 row to the next
    std::uint32_t column_step = 0;                   // L1 bytes from one tile column to the next
};

constexpr tilize_params tilize_params_from(const Plan& p)
{
    return tilize_params {
        p.math.dest_layout == Layout::DestStrided,
        p.math.straight_to_dest,
        p.math.dest_fp32,
        p.in0.reads,
        p.in0.writes,
        p.work.tile_cols,
        p.in0.row_datums,
        p.in0.tile_bytes};
}

namespace tilize_detail
{

using namespace ckernel;

// The one stream unpack's configure and per-tile step see.
template <tilize_params P>
inline constexpr unpack_params stream =
    unpack_params {unpack_stream {P.straight ? Where::Dest : Where::SrcA, P.reads, P.writes, 16, 4, P.column_step}, unpack_stream {}};

constexpr std::uint32_t datum_bytes(const DataFormat f)
{
    return datum_bits(f) / 8;
}

// Unpacker 0's config word 0: the register format, throttle 2, tileize mode, the L1 row length in 16-byte words.
constexpr std::uint32_t tileize_word0(const tilize_params& p)
{
    return platform::format_code(p.writes) | (2u << 4) | (1u << 9) | (((p.row_datums * datum_bytes(p.reads)) >> 4) << 16);
}

// Fast plan: one L1 row per UNPACR (Ch0 Z += 1) into the next 8 SrcA rows (Ch1 Z += 1), SrcA valid every 8th.
constexpr std::uint32_t fast_read       = TT_OP_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
constexpr std::uint32_t fast_read_valid = TT_OP_UNPACR(p_srcs::SrcA, 0b00010001, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
constexpr std::uint32_t fast_rows       = 32;
constexpr std::uint32_t fast_valid_mask = 0x80808080u;
// SrcA rows per read: 4 tile widths of 16-bit datums, whatever the chunk (a narrower chunk leaves gaps).
constexpr std::uint32_t fast_srca_stride = 4 * 32 * 2;

// Whether this math thread already turned the Dest address remap (remap_addrs, swizzle_32b) on.
inline bool dest_remap_on = false;

inline __attribute__((always_inline)) void dest_remap_turn_on()
{
    if (dest_remap_on)
    {
        return;
    }
    // No Dest access may be in flight: math idle, and no section but the one this op holds still unpacked.
    hal::sync::wait::thread_idle();
    while (hal::sync::semaphore::read<sem::dest_ring_sync>() > 1)
    {
    }
    platform::rmw<LLK2_FIELD(DEST_ACCESS_CFG_remap_addrs)>(1);
    platform::rmw<LLK2_FIELD(DEST_ACCESS_CFG_swizzle_32b)>(1);
    dest_remap_on = true;
}

template <tilize_params P>
inline constexpr copy_params math_copy = copy_params {P.straight, P.dest_fp32, P.writes, Broadcast::None, 4, false};

} // namespace tilize_detail

template <tilize_params P>
inline void tilize_unpack_configure()
{
    using namespace tilize_detail;
    static_assert(datum_bytes(P.reads) == 2 || datum_bytes(P.reads) == 4, "tilize: 16- or 32-bit datums (8-bit: not ported)");
    unpack_configure<stream<P>>();

    if constexpr (P.fast)
    {
        static_assert(P.tiles >= 2 && P.tiles <= 4 && P.writes == DataFormat::Float16_b, "tilize: the fast plan reads 2..4 bf16 tiles");
        // 32-datum tile rows; Y dim = the L1 row in tiles, Z dim = 16: Z steps one whole L1 row.
        platform::store_word<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32>(32 | (32 << 16));
        platform::store_word<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1>((P.row_datums / 32) | (16u << 16));
        platform::store_word<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32>(fast_srca_stride << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT);
        platform::issue<TT_OP_SETADCXX(p_setadc::UNP_A, P.tiles * 32 - 1, 0x0)>();
        hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(fast_read), hal::mop::otherwise(fast_read_valid)));
    }
    else
    {
        // Tileize mode: one UNPACR reads a whole 32x32 window (X = 1024, Z = 1), rows shift_amount words apart.
        platform::store_word<THCON_SEC0_REG2_Out_data_format_ADDR32>(tileize_word0(P));
        platform::store_word<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32>(1024 | (1024u << 16));
        platform::store_word<THCON_SEC0_REG0_TileDescriptor_ADDR32>(unpack_detail::tile_descriptor_word0(P.reads, 1024));
        platform::store_word<THCON_SEC0_REG0_TileDescriptor_ADDR32 + 1>(1u | (1u << 16));
        platform::issue<TT_OP_SETADCXY(0b001, 0, 0, 0, 0, 0b1111)>();
        platform::issue<TT_OP_SETADCXX(p_setadc::UNP_A, 1024 - 1, 0x0)>();
        if constexpr (P.straight)
        {
            hal::mop::program(hal::mop::loop(1, hal::mop::loop(1, unpack_detail::unpack_to_dest_op)));
        }
        else
        {
            hal::mop::program(hal::mop::loop(1, unpack_detail::unpack_srca, hal::mop::loop(1, unpack_detail::srcb_zero_valid)));
        }
    }
}

// src_byte: L1 byte address of the call's first datum (row 0, tile column 0).
template <tilize_params P>
inline __attribute__((always_inline)) void tilize_unpack_execute(const std::uint32_t src_byte)
{
    using namespace tilize_detail;
    if constexpr (P.fast)
    {
        while (hal::sync::semaphore::read<sem::unpack_sync>() >= 2)
        {
        }
        if (unpack_context == 0)
        {
            platform::store_word<THCON_SEC0_REG3_Base_address_ADDR32>(platform::l1_word_address(src_byte));
        }
        else
        {
            platform::store_word<THCON_SEC0_REG3_Base_cntx1_address_ADDR32>(platform::l1_word_address(src_byte));
        }
        hal::sync::semaphore::post<hal::sync::Access::MMIO, sem::unpack_sync>();
        hal::sync::wait::stall<hal::sync::StallTarget::Unpack, hal::sync::StallCondition::RiscvAccessProcessed>();
        platform::issue<TT_OP_SETADCXY(p_setadc::UNP_A, 0, 0, 0, 0, 0b0011)>();
        platform::issue<TT_OP_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111)>();
        hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<fast_rows, fast_valid_mask>();
        hal::sync::semaphore::get<sem::unpack_sync>();
        unpack_context ^= 1;
        platform::setc16<UNPACK_MISC_CFG_CfgContextOffset_0_ADDR32>(unpack_context == 0 ? 0x0000 : 0x0101);
    }
    else
    {
        for (std::uint32_t i = 0; i < P.tiles; i++)
        {
            unpack_tile<stream<P>>(src_byte + i * P.column_step, 0);
        }
    }
}

template <tilize_params P>
inline void tilize_math_configure()
{
    using namespace tilize_detail;
    if constexpr (P.fast)
    {
        math_configure_common<P.dest_fp32>();
        // MOVA2D writes a 16-bit view of Dest on this path (1.0 clears Fp32_enabled for it too).
        platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_Fp32_enabled)>(0);
        dest_remap_turn_on();
        platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
        platform::set_math_addr_mod(ckernel::ADDR_MOD_2, 8, 0, 16);
        hal::mop::program(hal::mop::loop(
            4,
            hal::mop::loop(8, TT_OP_MOVA2D(0, 0, ckernel::ADDR_MOD_2, p_mova2d::MOV_8_ROWS, 0)),
            TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_A)));
        platform::issue<TT_OP_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)>();
    }
    else
    {
        dest_remap_turn_on();
        copy_configure<math_copy<P>>();
        if constexpr (!P.straight)
        {
            // The whole tile is one SrcA bank: 8 moves of 8 rows, then release SrcA (and the zeroed SrcB).
            hal::mop::program(
                hal::mop::loop(1, hal::mop::loop(8, copy_detail::a2d_move<math_copy<P>>), TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)));
        }
    }
}

// row: Dest row of the call's first tile (fast: the first row of a section).
template <tilize_params P>
inline __attribute__((always_inline)) void tilize_math_execute(const std::uint32_t row)
{
    if constexpr (P.fast)
    {
        LLK2_ASSERT(row % dest_section_rows == 0, "tilize: the fast plan's acc starts a Dest section");
        math_dest_row(row);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
    }
    else
    {
        copy_execute<tilize_detail::math_copy<P>>(row, (row / dest_section_rows) * dest_section_rows, P.tiles);
    }
}

// The entry: src_byte the row-major view's address, row the Dest tensor's first row.
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void tilize(const std::uint32_t src_byte, const std::uint32_t row)
{
    constexpr tilize_params P = tilize_params_from(Pl);
    if constexpr (runs_on<Thread::Unpack> && (On == Thread::Unpack))
    {
        tilize_unpack_configure<P>();
        tilize_unpack_execute<P>(src_byte);
    }
    if constexpr (runs_on<Thread::Math> && (On == Thread::Math))
    {
        tilize_math_configure<P>();
        tilize_math_execute<P>(row);
    }
}

} // namespace llk::llk_lib

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// copy (math half): SrcA -> Dest (MOVA2D, or ELWADD with a 32-bit Dest), SrcB -> Dest with a broadcast (MOVB2D,
// or ELWADD with a SrcB broadcast), one tile per MOP run; or, when the unpacker wrote Dest itself, the hand-shake
// with it. A transpose needs nothing here: the unpacker delivers the faces transposed and in transposed order.
//
//   copy_params              where the tile comes from, the broadcast, the Dest mode, faces
//   copy_params_from(Plan)
//   copy_configure<P>()      Dest mode, address modifiers, the MOP, Src zero flag, counters reset
//   copy_execute<P>(row, n)  n tiles at Dest rows row, row + 64, ...
//
// Departure from the shape: straight to Dest, the hand-off with the unpacker is inside execute (per tile).

#include <cstdint>

#include "hal/mop.h"
#include "hal/sync.h"
#include "llk_lib/dest.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct copy_params
{
    bool straight           = false;
    bool dest_fp32          = false;
    DataFormat src          = DataFormat::Invalid; // what SrcA / SrcB (or Dest, straight) holds
    Broadcast bcast         = Broadcast::None;     // from SrcB with this broadcast; None: from SrcA
    std::uint32_t num_faces = 4;
    bool srcb_stream        = false; // the unpacker streams SrcB next to SrcA: SrcB steps with SrcA (the base's AB test)
    bool exact_col          = false; // Col by MOVB2D (4 rows per op, keeps -0.0 / NaN) instead of ELWADD; 16-bit Dest
};

constexpr copy_params copy_params_from(const Plan& p)
{
    const bool from_b = p.in0.to == Where::SrcB;
    return copy_params {
        p.math.straight_to_dest,
        p.math.dest_fp32,
        p.in0.writes,
        from_b ? p.in0.broadcast : Broadcast::None,
        p.in0.num_faces,
        p.in1.to == Where::SrcB,
        p.math.exact_col_bcast};
}

inline constexpr std::uint32_t dest_tile_rows = 64; // a 32x32 tile in Dest rows

namespace copy_detail
{

using namespace ckernel;

constexpr bool flushes_zero(const DataFormat f)
{
    const std::uint32_t code = static_cast<std::uint32_t>(f) & 0x1f;
    return code == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3) || code == static_cast<std::uint32_t>(DataFormat::Lf8);
}

// One face is 16 rows: two 8-row moves. A 32-bit Dest takes SrcA through the adder (SrcB is zero), as 1.0 does.
template <copy_params P>
constexpr std::uint32_t a2d_move = (P.dest_fp32 && P.src != DataFormat::UInt16) ? TT_OP_ELWADD(0, 0, p_elwise::SRCB_NO_BCAST, ADDR_MOD_2, 0)
                                                                                : TT_OP_MOVA2D(p_mov::DEST_NORM, 0, ADDR_MOD_2, p_mova2d::MOV_8_ROWS, 0);

template <copy_params P>
inline __attribute__((always_inline)) void program_mop()
{
    constexpr std::uint32_t row_bcast    = TT_OP_MOVB2D(0, 0, ADDR_MOD_2, p_movb2d::MOV_8_ROW_BRCST, 0);
    constexpr std::uint32_t col_bcast    = P.exact_col ? TT_OP_MOVB2D(0, 0, ADDR_MOD_2, p_movb2d::MOV_4_ROWS_D0_BRCST, 0)
                                                       : TT_OP_ELWADD(p_elwise::CLR_NONE, p_elwise::DEST_ACCUM_DIS, p_elwise::SRCB_BCAST_COL, ADDR_MOD_2, 0);
    constexpr std::uint32_t scalar_bcast = P.dest_fp32 ? TT_OP_ELWADD(p_elwise::CLR_NONE, p_elwise::DEST_ACCUM_DIS, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_2, 0)
                                                       : TT_OP_MOVB2D(0, 0, ADDR_MOD_2, p_movb2d::MOV_8_ROW_BRCST_D0_BRCST, 0);
    if constexpr (P.bcast == Broadcast::Row)
    {
        // Each SrcB face's row 0 over a Dest face; the unpacker sends faces 0, 1, 0, 1.
        hal::mop::program(hal::mop::loop(P.num_faces, hal::mop::loop(2, row_bcast), TT_OP_SETRWC(p_setrwc::CLR_B, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B)));
    }
    else if constexpr (P.bcast == Broadcast::Col)
    {
        // One SrcB face's column 0 over two Dest faces (left, right); run once per SrcB face (faces 0 and 2).
        // ELWADD writes 8 rows per op, the exact form's MOVB2D 4.
        hal::mop::program(hal::mop::loop(2, hal::mop::loop(P.exact_col ? 4 : 2, col_bcast), TT_OP_SETRWC(0, p_setrwc::CR_B, 0, 0, 0, p_setrwc::SET_B)));
    }
    else if constexpr (P.bcast == Broadcast::Scalar)
    {
        hal::mop::program(hal::mop::loop(1, hal::mop::loop(P.num_faces * 2, scalar_bcast), TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, 0)));
    }
    else
    {
        hal::mop::program(hal::mop::loop(P.num_faces, hal::mop::loop(2, a2d_move<P>), TT_OP_SETRWC(p_setrwc::CLR_AB, 0, 0, 0, 0, p_setrwc::SET_AB)));
    }
}

} // namespace copy_detail

template <copy_params P, bool Common = true>
inline void copy_configure()
{
    static_assert(P.bcast == Broadcast::None || !P.straight, "copy: a broadcast comes from SrcB, never straight to Dest");
    math_configure_common_or_stall<Common, P.dest_fp32>();

    platform::set_math_addr_mod(ckernel::ADDR_MOD_3, 0, 0, 0);
    if constexpr (P.bcast == Broadcast::None)
    {
        platform::set_math_addr_mod(ckernel::ADDR_MOD_0, 1, 0, 1);
        platform::set_math_addr_mod(ckernel::ADDR_MOD_2, 8, P.srcb_stream ? 8 : 0, 8);
    }
    else if constexpr (P.bcast == Broadcast::Col)
    {
        platform::set_math_addr_mod(ckernel::ADDR_MOD_0, 0, 1, 1);
        platform::set_math_addr_mod(ckernel::ADDR_MOD_2, 0, P.exact_col ? 4 : 8, P.exact_col ? 4 : 8);
    }
    else
    {
        // Row and Scalar read SrcB row 0 every time.
        platform::set_math_addr_mod(ckernel::ADDR_MOD_0, 0, 0, 1);
        platform::set_math_addr_mod(ckernel::ADDR_MOD_2, 0, 0, 8);
    }

    copy_detail::program_mop<P>();

    platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
    platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();

    // Data movement keeps Src zeros as they are (bf16 -0.0, UInt16 values with a zero low byte); Fp8 sources are
    // flushed, as 1.0's copy and unary_bcast inits do.
    math_src_zero_flag(copy_detail::flushes_zero(P.src) ? 0 : 1);
}

namespace copy_detail
{

// Math waits until it is idle itself (Dest free for the unpacker), as 1.0 does before an unpack to Dest.
inline __attribute__((always_inline)) void wait_math_idle()
{
    hal::sync::wait::semaphore<hal::sync::StallTarget::Sync, hal::sync::SemaphoreCondition::WhileMaximum, sem::math_done_sync>();
    hal::sync::wait::stall<hal::sync::StallTarget::Sync, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SfpuIdle>();
    hal::sync::semaphore::post<sem::math_done_sync>();
    while (hal::sync::semaphore::read<sem::math_done_sync>() == 0)
    {
    }
    hal::sync::semaphore::get<hal::sync::Access::MMIO, sem::math_done_sync>();
}

// The unpacker's tile is in Dest.
inline __attribute__((always_inline)) void wait_dest_tile()
{
    hal::sync::wait::semaphore<hal::sync::StallTarget::Sync, hal::sync::SemaphoreCondition::WhileZero, sem::unpack_to_dest_sync>();
    hal::sync::wait::stall<hal::sync::StallTarget::Sync, hal::sync::StallCondition::MathIdle | hal::sync::StallCondition::SfpuIdle>();
    hal::sync::semaphore::get<sem::unpack_to_dest_sync>();
}

} // namespace copy_detail

// One tile at Dest row `row`; section_row is the first row of its Dest section.
template <copy_params P>
inline __attribute__((always_inline)) void copy_one(const std::uint32_t row, const std::uint32_t section_row)
{
    if constexpr (P.straight)
    {
        copy_detail::wait_math_idle();
        hal::sync::mailbox::write<hal::sync::Riscv::Unpack>(row);
        copy_detail::wait_dest_tile();

        // An unpack to Dest and a packer ZEROACC in one cycle drop the zero-flag clear (budabackend#2730): clear
        // the tile's zero flags again, one face at a time. The face index is absolute within the section; the
        // Math offset only selects the section.
        math_dest_row(section_row);
        constexpr std::uint32_t clear_fp32     = P.dest_fp32 ? 1 : 0;
        constexpr std::uint32_t tiles_per_bank = P.dest_fp32 ? 4 : 8;
        const std::uint32_t local_tile         = ((row - section_row) / dest_tile_rows) & (tiles_per_bank - 1);
#pragma GCC unroll 0
        for (std::uint32_t face = 0; face < P.num_faces; face++)
        {
            platform::issue(TT_OP_ZEROACC(ckernel::p_zeroacc::CLR_16, clear_fp32, 1, ckernel::ADDR_MOD_3, (local_tile << 2) + face));
        }
    }
    else if constexpr (P.bcast == Broadcast::Col)
    {
        // Faces 0 and 1 from SrcB face 0, then faces 2 and 3 from SrcB face 2; SrcA (zero) is released at the end.
        math_dest_row(row);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_B, 0, 0, 0, 0, 0)>();
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_AB, 0, 0, 0, 0, 0)>();
        platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
    }
    else
    {
        math_dest_row(row);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
    }
}

template <copy_params P, class Count>
inline __attribute__((always_inline)) void copy_execute(const std::uint32_t row, const std::uint32_t section_row, const Count n)
{
    for (std::uint32_t i = 0; i < value(n); i++)
    {
        copy_one<P>(row + i * dest_tile_rows, section_row);
    }
}

// Configured state (llk_lib/configured.h): one tag per plan; execute leaves the configuration as configure set it.
template <copy_params P>
inline char copy_configured_tag = 0;

// The entry: rows x cols tiles into Dest from row `row` on.
// The configure step of the entry (llk::prepare_copy runs it alone). Kept: the thread holds P's configuration
// (configured.h, compile-time form): only the counter resets.
template <Thread On, Plan Pl, bool Kept = false>
inline __attribute__((always_inline)) void copy_prepare()
{
    if constexpr (runs_on<On>)
    {
        constexpr copy_params P = copy_params_from(Pl);
        if constexpr (Kept)
        {
            configured::check_kept(&copy_configured_tag<P>);
            math_configured_counters_reset();
        }
        else
        {
            configured::configure_or_keep_part<true>(
                &copy_configured_tag<P>,
                &math_common_configured_tag<P.dest_fp32, false>,
                [&]() __attribute__((always_inline)) { copy_configure<P>(); },
                [&]() __attribute__((always_inline)) { copy_configure<P, false>(); },
                [&]() __attribute__((always_inline)) { math_configured_counters_reset(); });
        }
    }
}

template <Thread On, Plan Pl, bool Kept = false, class Counts>
inline __attribute__((always_inline)) void copy(const Counts& counts, const std::uint32_t row)
{
    if constexpr (runs_on<On>)
    {
        constexpr copy_params P = copy_params_from(Pl);
        copy_prepare<On, Pl, Kept>();
        copy_execute<P>(row, (row / dest_section_rows) * dest_section_rows, value(counts.rows) * value(counts.cols));
    }
}

} // namespace llk::llk_lib

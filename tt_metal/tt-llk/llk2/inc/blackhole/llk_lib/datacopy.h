// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// datacopy (math half): SrcA -> Dest, one tile per MOP run; or, when the unpacker wrote Dest itself, the
// hand-shake with it. The minimal copy the base's identity tests run; the full copy op is a later item.
//
//   datacopy_params              straight or through SrcA, the Dest mode, faces
//   datacopy_params_from(Plan)
//   datacopy_configure<P>()      Dest mode, address modifiers, the MOP (ELWADD with a 32-bit Dest, else MOVA2D),
//                                Src zero flag kept (Fp8 flushed), counters reset
//   datacopy_execute<P>(row, n)  n tiles at Dest rows row, row + 64, ...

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

struct datacopy_params
{
    bool straight           = false;
    bool dest_fp32          = false;
    DataFormat src          = DataFormat::Invalid; // what SrcA (or Dest, straight) holds
    std::uint32_t num_faces = 4;
    bool srcb_stream        = false; // the unpacker streams SrcB too: SrcB steps with SrcA (the base's AB test adds them)
};

constexpr datacopy_params datacopy_params_from(const Plan& p)
{
    return datacopy_params {p.math.straight_to_dest, p.math.dest_fp32, p.in0.writes, p.in0.num_faces, p.in1.to == Where::SrcB};
}

inline constexpr std::uint32_t dest_tile_rows = 64; // a 32x32 tile in Dest rows

namespace datacopy_detail
{

constexpr bool flushes_zero(const DataFormat f)
{
    const std::uint32_t code = static_cast<std::uint32_t>(f) & 0x1f;
    return code == static_cast<std::uint32_t>(DataFormat::Fp8_e4m3) || code == static_cast<std::uint32_t>(DataFormat::Lf8);
}

} // namespace datacopy_detail

template <datacopy_params P>
inline void datacopy_configure()
{
    math_configure_common<P.dest_fp32>();

    platform::set_math_addr_mod(ckernel::ADDR_MOD_3, 0, 0, 0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_0, 1, 0, 1);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_2, 8, P.srcb_stream ? 8 : 0, 8);

    // One face is 16 rows: two 8-row moves.
    constexpr std::uint32_t move = P.dest_fp32 ? TT_OP_ELWADD(0, 0, ckernel::p_elwise::SRCB_NO_BCAST, ckernel::ADDR_MOD_2, 0)
                                               : TT_OP_MOVA2D(ckernel::p_mov::DEST_NORM, 0, ckernel::ADDR_MOD_2, ckernel::p_mova2d::MOV_8_ROWS, 0);
    hal::mop::program(hal::mop::loop(P.num_faces, hal::mop::loop(2, move), TT_OP_SETRWC(ckernel::p_setrwc::CLR_AB, 0, 0, 0, 0, ckernel::p_setrwc::SET_AB)));

    platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
    platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();

    math_src_zero_flag(datacopy_detail::flushes_zero(P.src) ? 0 : 1);
}

namespace datacopy_detail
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

} // namespace datacopy_detail

// One tile at Dest row `row`; section_row is the first row of its Dest section.
template <datacopy_params P>
inline __attribute__((always_inline)) void datacopy_tile(const std::uint32_t row, const std::uint32_t section_row)
{
    if constexpr (P.straight)
    {
        datacopy_detail::wait_math_idle();
        hal::sync::mailbox::write<hal::sync::Riscv::Unpack>(row);
        datacopy_detail::wait_dest_tile();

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
    else
    {
        math_dest_row(row);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
    }
}

template <datacopy_params P, class Count>
inline __attribute__((always_inline)) void datacopy_execute(const std::uint32_t row, const std::uint32_t section_row, const Count n)
{
    for (std::uint32_t i = 0; i < value(n); i++)
    {
        datacopy_tile<P>(row + i * dest_tile_rows, section_row);
    }
}

// The entry: rows x cols tiles into Dest from row `row` on.
template <Thread On, Plan Pl, class Counts>
inline __attribute__((always_inline)) void datacopy(const Counts& counts, const std::uint32_t row)
{
    if constexpr (runs_on<On>)
    {
        constexpr datacopy_params P = datacopy_params_from(Pl);
        datacopy_configure<P>();
        datacopy_execute<P>(row, (row / dest_section_rows) * dest_section_rows, value(counts.rows) * value(counts.cols));
    }
}

} // namespace llk::llk_lib

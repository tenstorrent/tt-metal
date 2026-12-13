// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// eltwise_binary (math half): SrcA op SrcB -> Dest with ELWADD / ELWSUB / ELWMUL, 8 rows per instruction, one
// tile per pass, in the unpack walk's order. Unpack (unpack.h) feeds one face at a time to a Src bank; math releases
// the bank after each face (SrcB after each face row for Col, after the tile for Scalar), as 1.0 does.
//
//   eltwise_binary_params              op, broadcast, fidelity phases, faces, Dest mode
//   eltwise_binary_params_from(Plan)   the MathPlan and the Work's tile geometry
//   eltwise_binary_configure<P>()      Dest mode, Src zero flag (substitute: compute), address modifiers 0-3, the MOP
//                                      (one face's phases for a HiFi mul, else every face of a tile, or of a face
//                                      row with Col), counters reset
//   eltwise_binary_execute<P>(row, n)  n tiles into Dest rows row, row + 64, ...
//
// ELWMUL adds its product to Dest (Dst += SrcA * SrcB), so mul overwrites only a zero acc, which every Dest ring
// tensor is when reserved (the release zeroes its section); on a written acc it accumulates (.accumulate). 1.0 does
// the same: its mul relies on tile_regs_acquire's zeroed Dest. ELWADD and ELWSUB overwrite.

#include <cstdint>

#include "hal/mop.h"
#include "llk_lib/dest.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct eltwise_binary_params
{
    BinaryOp op             = BinaryOp::None;
    Broadcast bcast         = Broadcast::None;
    std::uint32_t phases    = 0; // the fidelity: 0 (LoFi, one pass), 2, 3 or 4 phases
    std::uint32_t num_faces = 4;
    bool dest_fp32          = false;
};

constexpr eltwise_binary_params eltwise_binary_params_from(const Plan& p)
{
    return eltwise_binary_params {p.math.binary, p.math.broadcast, p.math.math_fidelity, p.work.num_faces, p.math.dest_fp32};
}

namespace eltwise_binary_detail
{

inline constexpr std::uint32_t fpu_rows      = 8;  // rows one ELW instruction reads and writes
inline constexpr std::uint32_t face_rows     = 16; // a 32x32 tile's face
inline constexpr std::uint32_t tile_rows     = 64; // a 32x32 tile in Dest rows
inline constexpr std::uint32_t faces_per_row = 2;  // faces in a row of faces of a 32x32 tile

constexpr bool high_fidelity(const eltwise_binary_params& p)
{
    return p.phases > 0;
}

constexpr std::uint32_t srcb_mode(const Broadcast b)
{
    switch (b)
    {
        case Broadcast::Row:
            return ckernel::p_elwise::SRCB_BCAST_ROW;
        case Broadcast::Col:
            return ckernel::p_elwise::SRCB_BCAST_COL;
        case Broadcast::Scalar:
            return ckernel::p_elwise::SRCB_BCAST_ALL;
        default:
            return ckernel::p_elwise::SRCB_NO_BCAST;
    }
}

// SrcB is held across faces with Col and Scalar (released outside the MOP), so the MOP releases SrcA only.
constexpr std::uint32_t clear_src(const Broadcast b)
{
    return (b == Broadcast::Col || b == Broadcast::Scalar) ? ckernel::p_setrwc::CLR_A : ckernel::p_setrwc::CLR_AB;
}

// The FPU instruction: clear_dvalid releases Src banks after it, never accumulating into Dest (add, sub).
constexpr std::uint32_t elw(const BinaryOp op, const std::uint32_t clear_dvalid, const Broadcast b, const std::uint32_t addr_mod)
{
    switch (op)
    {
        case BinaryOp::Sub:
            return TT_OP_ELWSUB(clear_dvalid, 0, srcb_mode(b), addr_mod, 0);
        case BinaryOp::Mul:
            return TT_OP_ELWMUL(clear_dvalid, 0, srcb_mode(b), addr_mod, 0);
        default:
            return TT_OP_ELWADD(clear_dvalid, 0, srcb_mode(b), addr_mod, 0);
    }
}

} // namespace eltwise_binary_detail

template <eltwise_binary_params P, bool Common = true>
inline void eltwise_binary_configure()
{
    using namespace eltwise_binary_detail;
    static_assert(P.op == BinaryOp::Add || P.op == BinaryOp::Sub || P.op == BinaryOp::Mul, "eltwise_binary: add, sub or mul");
    static_assert(P.phases == 0 || P.op == BinaryOp::Mul, "eltwise_binary: only mul has fidelity phases");
    static_assert(P.phases == 0 || P.phases == 2 || P.phases == 3 || P.phases == 4, "eltwise_binary: LoFi, HiFi2, HiFi3 or HiFi4");
    static_assert(P.num_faces == 4, "eltwise_binary: 32x32 tiles (4 faces of 16 rows)");

    math_configure_common_or_stall<Common, P.dest_fp32>();

    // 0: the next 8 rows (SrcB stays on its row with Row and Scalar). 1: no step. 2: end of a phase: back to the
    // face's first Src rows and Dest carriage return, next phase. 3: end of the face: next 8 Dest rows becoming
    // the carriage return, Src rows and phase from 0.
    using platform::counter_step;
    using platform::dest_step;
    using platform::math_addr_mod;
    constexpr std::uint8_t srcb_step  = (P.bcast == Broadcast::None || P.bcast == Broadcast::Col) ? fpu_rows : 0;
    constexpr std::uint8_t phase_incr = high_fidelity(P) ? 1 : 0;
    constexpr auto next_rows          = math_addr_mod {counter_step {fpu_rows, 0, 0}, counter_step {srcb_step, 0, 0}, dest_step {fpu_rows, 0, 0, 0}};
    constexpr auto end_of_phase       = math_addr_mod {counter_step {0, 1, 0}, counter_step {0, 1, 0}, dest_step {0, 0, 1, 0}, phase_incr, 0};
    constexpr auto end_of_face        = math_addr_mod {counter_step {0, 1, 0}, counter_step {0, 1, 0}, dest_step {fpu_rows, 0, 0, 1}, 0, 1};
    platform::set_math_addr_mod<ckernel::ADDR_MOD_0, next_rows>();
    platform::set_math_addr_mod<ckernel::ADDR_MOD_1, math_addr_mod {}>();
    platform::set_math_addr_mod<ckernel::ADDR_MOD_2, end_of_phase>();
    platform::set_math_addr_mod<ckernel::ADDR_MOD_3, end_of_face>();

    constexpr std::uint32_t row_ops = face_rows / fpu_rows;
    if constexpr (high_fidelity(P))
    {
        // One face: every phase reads the face again; the face's last instruction releases its Src bank(s).
        hal::mop::program(hal::mop::loop(P.phases, hal::mop::loop(row_ops, elw(P.op, 0, P.bcast, ckernel::ADDR_MOD_0)))
                              .patch(hal::mop::last_inner, elw(P.op, 0, P.bcast, ckernel::ADDR_MOD_2))
                              .patch(hal::mop::last_outer, elw(P.op, clear_src(P.bcast), P.bcast, ckernel::ADDR_MOD_3)));
    }
    else
    {
        // Every face of the tile (of a face row with Col), releasing the Src bank(s) after each face.
        constexpr std::uint32_t faces = P.bcast == Broadcast::Col ? faces_per_row : P.num_faces;
        hal::mop::program(hal::mop::loop(
            faces,
            hal::mop::loop(row_ops, elw(P.op, 0, P.bcast, ckernel::ADDR_MOD_0)),
            TT_OP_SETRWC(clear_src(P.bcast), ckernel::p_setrwc::CR_AB, 0, 0, 0, ckernel::p_setrwc::SET_AB)));
    }

    platform::setc16<CLR_DVALID_SrcA_Disable_ADDR32>(0);
    platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();

    // Compute: Src zeros are substituted (1.0's operand-driven default for float formats).
    math_src_zero_flag(0);
}

// One tile at Dest row `row`.
template <eltwise_binary_params P>
inline __attribute__((always_inline)) void eltwise_binary_tile(const std::uint32_t row)
{
    using namespace eltwise_binary_detail;
    using hal::mop::MopTemplate;
    using Mop = hal::mop::Runner<MopTemplate::Template1>;

    math_dest_row(row);
    if constexpr (P.bcast == Broadcast::Col)
    {
        // A row of faces per SrcB face: SrcB's column 0 spans that face row; release SrcB after it.
        for (std::uint32_t face_row = 0; face_row < P.num_faces / faces_per_row; face_row++)
        {
            for (std::uint32_t f = 0; f < (high_fidelity(P) ? faces_per_row : 1); f++)
            {
                Mop::run();
            }
            platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_B, 0, 0, 0, 0, 0)>();
        }
    }
    else
    {
        for (std::uint32_t f = 0; f < (high_fidelity(P) ? P.num_faces : 1); f++)
        {
            Mop::run();
        }
        if constexpr (P.bcast == Broadcast::Scalar)
        {
            platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_B, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
        }
    }
    platform::issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
}

template <eltwise_binary_params P, class Count>
inline __attribute__((always_inline)) void eltwise_binary_execute(const std::uint32_t row, const Count n)
{
    for (std::uint32_t i = 0; i < value(n); i++)
    {
        eltwise_binary_tile<P>(row + i * eltwise_binary_detail::tile_rows);
    }
}

// Configured state (llk_lib/configured.h): one tag per plan; execute leaves the configuration as configure set it.
template <eltwise_binary_params P>
inline char eltwise_binary_configured_tag = 0;

// The entry: rows x cols tiles into Dest from row `row` on, row-major (the unpack walk's order).
template <Thread On, Plan Pl, bool Kept = false>
inline __attribute__((always_inline)) void eltwise_binary_prepare()
{
    if constexpr (runs_on<On>)
    {
        constexpr eltwise_binary_params P = eltwise_binary_params_from(Pl);
        if constexpr (Kept)
        {
            configured::check_kept(&eltwise_binary_configured_tag<P>);
            math_configured_counters_reset();
        }
        else
        {
            configured::configure_or_keep_part<true>(
                &eltwise_binary_configured_tag<P>,
                &math_common_configured_tag<P.dest_fp32, false>,
                [&]() __attribute__((always_inline)) { eltwise_binary_configure<P>(); },
                [&]() __attribute__((always_inline)) { eltwise_binary_configure<P, false>(); },
                [&]() __attribute__((always_inline)) { math_configured_counters_reset(); });
        }
    }
}

template <Thread On, Plan Pl, bool Kept = false, class Counts>
inline __attribute__((always_inline)) void eltwise_binary(const Counts& counts, const std::uint32_t row)
{
    if constexpr (runs_on<On>)
    {
        constexpr eltwise_binary_params P = eltwise_binary_params_from(Pl);
        eltwise_binary_prepare<On, Pl, Kept>();
        eltwise_binary_execute<P>(row, value(counts.rows) * value(counts.cols));
    }
}

} // namespace llk::llk_lib

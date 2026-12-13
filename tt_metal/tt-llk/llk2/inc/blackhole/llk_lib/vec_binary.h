// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_binary (math or pack): a = a OP b on the SFPU, tile by tile, a and b Dest tensors at any rows.
//
//   vec_binary_params                       operation, broadcast, rounding, Dest mode, faces
//   vec_binary_params_from(Plan)
//   vec_binary_configure<P>()               waits for the SFPU to drain, the SFPU's Dest mode, the address modifier
//                                           the loads and stores use (7: no step), the lane config reset, the row
//                                           counters reset; with .bcast = Col also the column-0 lane mask (LREG6) and
//                                           the broadcast's replay (slots 0..10), as 1.0's sfpu_bcast_col_init
//   vec_binary_execute<P>(a, b, rows, cols) every tile of a (rows x cols, 64 Dest rows apart, from row a) with the
//                                           tile of b at the same place, or (Col) b's tile of the same tile row
//
// Where the operands are. 1.0 addresses both from one Dest base (tile 0 of the section) with the tile indices in the
// load/store immediates. Here a tile's base is the lower of the two tiles' rows (MATH_Offset), and the other tile is
// the difference of the rows ahead of it; the difference is a constant when a and b are views of one tensor (it
// folds), else a run-time immediate (the SFPU instruction is built at run time, as sfpi does for any non-constant
// Dest index). No address wraps around Dest.
//
// The arithmetic is 1.0's, instruction for instruction where it decides a bit:
//   Add, Sub  a + b, a - b (sfpi, as calculate_sfpu_binary); with a 16-bit Dest and NearestEven the result is
//             rounded to bf16 nearest-even (bits + 0x7fff + bit 16, low half cleared) before the store, else the
//             store keeps the high half
//   Mul       a * b (calculate_sfpu_binary_mul); with a 16-bit Dest rounded to bf16 nearest-even, and 0 where
//             either operand is 0 (the FPU's bf16 rule)
//   Max       SFPSWAP min/max (sign-magnitude total order: -NaN < -inf < .. < -0 < +0 < .. < +inf < +NaN), as
//             calculate_binary_max_min; 1.0's SFPLOADMACRO schedule (board) and its plain loop (ttsim) store the
//             same max
//   Col       1.0's sfpu_*_bcast_col sequence per 4-row band: load b's band (column 0 in SFPU column 0), AND with
//             the lane mask, spread to the 8 SFPU columns by three rotate-and-add stages (the zeros added turn a
//             -0 into +0 and flush denormals, exactly as 1.0), then add / subtract (a + (-b)) / multiply
//             (a * b + 0) the band's four slots and store them
//
// The face walk is the vec driver's (1.0's walk_faces): four faces of 8 iterations, the Dest counter re-based from
// the face base after each face and reset after each tile. Col walks absolute addresses (1.0's VectorMode::None).

#include <cstdint>

#include "hal/replay.h"
#include "hal/sync.h"
#include "llk_lib/configured.h"
#include "llk_lib/math_common.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/cfg.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/platform/sfpu.h"
#include "llk_lib/thread.h"
#include "llk_lib/vec/common.h"
#include "resolver/plan.h"
#include "wrapper/wrapper.h"

namespace llk::llk_lib
{

struct vec_binary_params
{
    BinaryOp op             = BinaryOp::None;
    Broadcast bcast         = Broadcast::None;
    bool round_nearest_even = false;
    bool dest_fp32          = false;
    std::uint32_t num_faces = 4;
};

constexpr vec_binary_params vec_binary_params_from(const Plan& p)
{
    return vec_binary_params {p.math.binary, p.math.broadcast, p.math.round_nearest_even, p.math.dest_fp32, p.work.num_faces};
}

namespace vec_binary_detail
{

inline constexpr std::uint32_t tile_rows = 64; // a 32x32 tile in Dest rows, either Dest mode
inline constexpr std::uint32_t face_rows = 16;

// The column broadcast's registers and replay (1.0's LREG_BCAST, LREG_TMP, LREG_MASK, LREG_DATA0..3, slot 0).
inline constexpr std::uint32_t lreg_bcast = 0;
inline constexpr std::uint32_t lreg_tmp   = 2;
inline constexpr std::uint32_t lreg_mask  = 6;
inline constexpr std::uint32_t lreg_data[4] {1, 3, 4, 5};
inline constexpr std::uint32_t lconst_0 = 9;
inline constexpr std::uint32_t lconst_1 = 10;
inline constexpr std::uint32_t ltileid  = 15;

inline constexpr std::uint32_t shfl_ror1 = 3; // SFPSHFT2 mod1: rotate right by 1 within each 8-lane row
inline constexpr std::uint32_t mov_neg   = 1; // SFPMOV mod1: negate
inline constexpr std::uint32_t setcc_eq0 = 6; // SFPSETCC mod1: lanes whose register is 0
inline constexpr std::uint32_t loadi_lo  = 10;
inline constexpr std::uint32_t loadi_hi  = 8;

inline constexpr hal::replay::BufferRange spread_replay {0, 11};

#if LLK2_SFPU_THREAD
// LREG6 = all ones in SFPU column 0 of each 8-lane row, 0 elsewhere (LTILEID holds 2 * lane; << 28 is 0 for column 0
// only), set by a predicated SFPLOADI (1.0's _build_lane_mask_col0_).
inline __attribute__((always_inline)) void build_lane_mask()
{
    TTI_SFPMOV(0, ltileid, lreg_tmp, 0);
    TTI_SFPSHFT(28, 0, lreg_tmp, 1);
    TTI_SFPMOV(0, lconst_0, lreg_mask, 0);
    TTI_SFPSETCC(0, lreg_tmp, 0, setcc_eq0);
    TTI_SFPLOADI(lreg_mask, loadi_lo, 0xFFFF);
    TTI_SFPLOADI(lreg_mask, loadi_hi, 0xFFFF);
    TTI_SFPENCC(0, 0, 0, 0);
}

// The mask and the first two spread stages (rotate 1 + add, rotate 2 + add), 11 instructions with their latency
// NOPs (1.0's _record_broadcast_replay_).
inline __attribute__((always_inline)) void record_spread()
{
    hal::replay::record<spread_replay>(
        []() __attribute__((always_inline))
        {
            TTI_SFPAND(0, lreg_mask, lreg_bcast, 0);
            TTI_SFPSHFT2(0, lreg_bcast, lreg_tmp, shfl_ror1);
            TTI_SFPNOP;
            TTI_SFPADD(lreg_bcast, lconst_1, lreg_tmp, lreg_bcast, 0);
            TTI_SFPNOP;
            TTI_SFPSHFT2(0, lreg_bcast, lreg_tmp, shfl_ror1);
            TTI_SFPNOP;
            TTI_SFPSHFT2(0, lreg_tmp, lreg_tmp, shfl_ror1);
            TTI_SFPNOP;
            TTI_SFPADD(lreg_bcast, lconst_1, lreg_tmp, lreg_bcast, 0);
            TTI_SFPNOP;
        });
}

// Bits of an FP32 result rounded to bf16 nearest-even, the low half cleared (1.0's float32_to_bf16_rne).
sfpi_inline sfpi::vFloat bf16_nearest_even(const sfpi::vFloat x)
{
    sfpi::vUInt bits      = sfpi::as<sfpi::vUInt>(x);
    const sfpi::vUInt lsb = (bits >> 16) & 1;
    bits                  = bits + 0x7fffU + lsb;
    bits                  = bits & 0xFFFF0000U;
    return sfpi::as<sfpi::vFloat>(bits);
}

// One face: 8 iterations of 4 rows x 8 columns, a at dst_reg[ia], b at dst_reg[ib] (sfpi units of 2 rows).
template <vec_binary_params P>
inline __attribute__((always_inline)) void face(const std::uint32_t ia, const std::uint32_t ib)
{
    constexpr std::uint32_t iterations = 8;
#pragma GCC unroll 8
    for (std::uint32_t i = 0; i < iterations; i++)
    {
        const sfpi::vFloat in0 = sfpi::dst_reg[ia];
        const sfpi::vFloat in1 = sfpi::dst_reg[ib];
        sfpi::vFloat result    = 0.0f;
        if constexpr (P.op == BinaryOp::Add)
        {
            result = in0 + in1;
        }
        else if constexpr (P.op == BinaryOp::Sub)
        {
            result = in0 - in1;
        }
        else if constexpr (P.op == BinaryOp::Mul)
        {
            result = in0 * in1;
            if constexpr (!P.dest_fp32)
            {
                result = bf16_nearest_even(result);
                v_if (in0 == 0 || in1 == 0)
                {
                    result = 0.0f;
                }
                v_endif;
            }
        }
        else
        {
            result = sfpi::max(in0, in1);
        }
        if constexpr ((P.op == BinaryOp::Add || P.op == BinaryOp::Sub) && P.round_nearest_even)
        {
            result = bf16_nearest_even(result);
        }
        sfpi::dst_reg[ia] = result;
        sfpi::dst_reg++;
    }
}

// One tile, operands at Dest rows ra (a, the result) and rb (b). Non-broadcast: the four faces with the Dest counter.
template <vec_binary_params P>
inline __attribute__((always_inline)) void tile(const std::uint32_t ra, const std::uint32_t rb)
{
    const std::int32_t d     = static_cast<std::int32_t>(rb - ra); // folds when a and b are views of one tensor
    const std::uint32_t base = d >= 0 ? ra : rb;
    const std::uint32_t ia   = d >= 0 ? 0 : static_cast<std::uint32_t>(-d) / 2;
    const std::uint32_t ib   = d >= 0 ? static_cast<std::uint32_t>(d) / 2 : 0;
    math_dest_row(base);
#pragma GCC unroll 0
    for (std::uint32_t f = 0; f < 4; f++)
    {
        face<P>(ia, ib);
        if (f + 1 < 4)
        {
            platform::sfpu_dest_step_from_base<face_rows>();
        }
    }
    platform::sfpu_dest_counter_reset();
}

// One 4-row band of a column broadcast (1.0's _process_col_bcast_row_band_): b's band at address bb (its even
// slot: column 0 in SFPU column 0), a's four slots (left face even / odd columns, right face even / odd) at s0..s3.
template <BinaryOp Op>
inline __attribute__((always_inline)) void col_band(
    const std::uint32_t bb, const std::uint32_t s0, const std::uint32_t s1, const std::uint32_t s2, const std::uint32_t s3)
{
    constexpr std::uint32_t im = 0; // InstrModLoadStore::DEFAULT
    constexpr std::uint32_t am = ckernel::ADDR_MOD_7;
    TT_SFPLOAD(lreg_bcast, im, am, bb);
    platform::issue<TT_OP_REPLAY(spread_replay.start, spread_replay.count, 0, 0)>();
    // Stage 3 (rotate 4 + add), a's four slots loaded in its latency slots.
    TTI_SFPSHFT2(0, lreg_bcast, lreg_tmp, shfl_ror1);
    TT_SFPLOAD(lreg_data[0], im, am, s0);
    TTI_SFPSHFT2(0, lreg_tmp, lreg_tmp, shfl_ror1);
    TT_SFPLOAD(lreg_data[1], im, am, s1);
    TTI_SFPSHFT2(0, lreg_tmp, lreg_tmp, shfl_ror1);
    TT_SFPLOAD(lreg_data[2], im, am, s2);
    TTI_SFPSHFT2(0, lreg_tmp, lreg_tmp, shfl_ror1);
    TT_SFPLOAD(lreg_data[3], im, am, s3);
    TTI_SFPADD(lreg_bcast, lconst_1, lreg_tmp, lreg_bcast, 0);
    TTI_SFPNOP;
    if constexpr (Op == BinaryOp::Add)
    {
        TTI_SFPADD(lreg_data[0], lconst_1, lreg_bcast, lreg_data[0], 0);
        TTI_SFPADD(lreg_data[1], lconst_1, lreg_bcast, lreg_data[1], 0);
        TTI_SFPADD(lreg_data[2], lconst_1, lreg_bcast, lreg_data[2], 0);
        TTI_SFPADD(lreg_data[3], lconst_1, lreg_bcast, lreg_data[3], 0);
    }
    else if constexpr (Op == BinaryOp::Sub)
    {
        TTI_SFPMOV(0, lreg_bcast, lreg_tmp, mov_neg);
        TTI_SFPADD(lreg_data[0], lconst_1, lreg_tmp, lreg_data[0], 0);
        TTI_SFPADD(lreg_data[1], lconst_1, lreg_tmp, lreg_data[1], 0);
        TTI_SFPADD(lreg_data[2], lconst_1, lreg_tmp, lreg_data[2], 0);
        TTI_SFPADD(lreg_data[3], lconst_1, lreg_tmp, lreg_data[3], 0);
    }
    else
    {
        static_assert(Op == BinaryOp::Mul, "vec_binary Col: Add, Sub or Mul");
        TTI_SFPMUL(lreg_data[0], lreg_bcast, lconst_0, lreg_data[0], 0);
        TTI_SFPMUL(lreg_data[1], lreg_bcast, lconst_0, lreg_data[1], 0);
        TTI_SFPMUL(lreg_data[2], lreg_bcast, lconst_0, lreg_data[2], 0);
        TTI_SFPMUL(lreg_data[3], lreg_bcast, lconst_0, lreg_data[3], 0);
    }
    TT_SFPSTORE(lreg_data[0], im, am, s0);
    TT_SFPSTORE(lreg_data[1], im, am, s1);
    TT_SFPSTORE(lreg_data[2], im, am, s2);
    TT_SFPSTORE(lreg_data[3], im, am, s3);
}

// One tile of a column broadcast, a at Dest row ra, b's column tile at rb: the upper face pair (faces 0, 1) then the
// lower one (2, 3), four bands each; b's band sits in its left face (0 or 2) at the same rows.
template <vec_binary_params P>
inline __attribute__((always_inline)) void col_tile(const std::uint32_t ra, const std::uint32_t rb)
{
    const std::int32_t d     = static_cast<std::int32_t>(rb - ra);
    const std::uint32_t base = d >= 0 ? ra : rb;
    const std::uint32_t oa   = d >= 0 ? 0 : static_cast<std::uint32_t>(-d);
    const std::uint32_t ob   = d >= 0 ? static_cast<std::uint32_t>(d) : 0;
    math_dest_row(base);
#pragma GCC unroll 0
    for (std::uint32_t half = 0; half < 2; half++)
    {
        const std::uint32_t left  = half * 2 * face_rows;
        const std::uint32_t right = left + face_rows;
#pragma GCC unroll 0
        for (std::uint32_t band = 0; band < 4; band++)
        {
            const std::uint32_t off = band * 4;
            col_band<P.op>(ob + left + off, oa + left + off, oa + left + off + 2, oa + right + off, oa + right + off + 2);
        }
    }
}
#endif

} // namespace vec_binary_detail

#if LLK2_SFPU_THREAD
template <vec_binary_params P>
inline __attribute__((always_inline)) void vec_binary_configure()
{
    static_assert(P.op != BinaryOp::None, "vec_binary: no operation");
    static_assert(P.num_faces == 4, "vec_binary: 32x32 tiles of four faces");
    static_assert(P.bcast == Broadcast::None || (P.bcast == Broadcast::Col && P.dest_fp32), "vec_binary: None, or Col with a 32-bit Dest");
    configured::forget_for_sfpu(); // see there

    // No SFPU instruction of an earlier op may still read the config being changed.
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::SfpuIdle>();
    platform::rmw<LLK2_FIELD(ALU_ACC_CTRL_SFPU_Fp32_enabled)>(P.dest_fp32 ? 1 : 0);
    platform::set_math_addr_mod(ckernel::ADDR_MOD_7, 0, 0, 0); // loads and stores: no step
    platform::sfpu_lane_config_reset();
    platform::sfpu_counters_reset();
    if constexpr (P.bcast == Broadcast::Col)
    {
        vec_binary_detail::build_lane_mask();
        vec_binary_detail::record_spread();
    }
}

template <vec_binary_params P, class Rows, class Cols>
inline __attribute__((always_inline)) void vec_binary_execute(const std::uint32_t a, const std::uint32_t b, const Rows rows, const Cols cols)
{
    using vec_binary_detail::tile_rows;
    for (std::uint32_t r = 0; r < value(rows); r++)
    {
        for (std::uint32_t c = 0; c < value(cols); c++)
        {
            const std::uint32_t ra = a + (r * value(cols) + c) * tile_rows;
            if constexpr (P.bcast == Broadcast::Col)
            {
                vec_binary_detail::col_tile<P>(ra, b + r * tile_rows);
            }
            else
            {
                vec_binary_detail::tile<P>(ra, b + (r * value(cols) + c) * tile_rows);
            }
        }
    }
}
#endif

// The entry: a = a OP b over every tile of a (counts.rows x counts.cols) at Dest rows a and b, on thread On.
// Configured state of the SFPU (only for the check of a kept call): one tag per plan.
template <vec_binary_params P>
inline char vec_binary_configured_tag = 0;

// The configure step of the entry (llk::prepare_vec_binary runs it alone). Kept: the thread's SFPU holds P's
// configuration (configured.h, compile-time form): only the SFPU counter reset.
template <Thread On, Plan Pl, bool Kept = false>
inline __attribute__((always_inline)) void vec_binary_prepare()
{
    static_assert(On == Thread::Math || On == Thread::Pack, "the SFPU is driven from the math or the pack thread");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_binary_params P = vec_binary_params_from(Pl);
        if constexpr (Kept)
        {
            static_assert(P.bcast == Broadcast::None, "vec_binary: a kept call has no broadcast (Col records its replay per call)");
            configured::check_kept_sfpu(&vec_binary_configured_tag<P>);
            platform::sfpu_counters_reset();
        }
        else
        {
            vec_binary_configure<P>();
            if constexpr (configured::enabled)
            {
                configured::held_sfpu = &vec_binary_configured_tag<P>;
            }
        }
#endif
    }
}

template <Thread On, Plan Pl, bool Kept = false, class Counts>
inline __attribute__((always_inline)) void vec_binary(const Counts& counts, const std::uint32_t a, const std::uint32_t b)
{
    static_assert(On == Thread::Math || On == Thread::Pack, "the SFPU is driven from the math or the pack thread");
    if constexpr (runs_on<On>)
    {
#if LLK2_SFPU_THREAD
        constexpr vec_binary_params P = vec_binary_params_from(Pl);
        vec_binary_prepare<On, Pl, Kept>();
        vec_binary_execute<P>(a, b, counts.rows, counts.cols);
#endif
    }
}

} // namespace llk::llk_lib

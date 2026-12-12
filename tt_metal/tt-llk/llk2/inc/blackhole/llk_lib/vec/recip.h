// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_recip: 1 / x. 1.0's algorithms and constants, instruction for instruction, so the result is 1.0's bit for bit.
//
//   form   region                    algorithm (1.0 source)
//   Exact  All, LeftFaces            16-bit Dest: SFPARECIP, then one Newton correction on the bf16 LSB
//                                    (_calculate_reciprocal_fast_8b_3c_); 32-bit Dest: SFPARECIP, then
//                                    y * (1 + e + e^2 + e^3), e = 1 - x*y, NaN in e clamped to 1
//                                    (_calculate_reciprocal_fast_24b_5c_). 1.0's recip_tile.
//   Exact  LeftFacesEvenColumns      SFPARECIP and Newton steps in SFPI: two with a 32-bit Dest; one, then round to
//                                    bf16 nearest-even, with a 16-bit Dest (SDPA's recip_tile_first_column,
//                                    calculate_recip_first_column over sfpu_reciprocal_iter).
//   Fast   All, LeftFaces            SFPARECIP alone, about 7 bits (_calculate_reciprocal_fast_7b_; 1.0's
//                                    approximate recip_tile).
//   Fast   LeftFacesEvenColumns      SFPARECIP alone (the first-column helper with APPROX).
// The two Exact rows differ in rounding (a cubic correction against two Newton steps), as in 1.0: the region picks
// the algorithm 1.0's callers of that region use.
//
// The All / LeftFaces forms run SFPLOADMACRO schedules (and, 32-bit Exact, a 6-entry replay in slots 0-5 of the
// driving thread's buffer), programmed in init; with DISABLE_SFPLOADMACRO (ttsim: TT_METAL_DISABLE_SFPLOADMACRO)
// they run 1.0's plain instruction sequences instead, as 1.0 does. Both load with ADDR_MOD_7 (no step) and store with
// ADDR_MOD_6 (Dest += 2), so init sets ADDR_MOD_6. Prgm0 = 2.0 (the Newton constant) in every form, as 1.0's
// recip_init and sfpu_reciprocal_init.
// The instruction words are ckernel's encoders, issued through the HAL's issue path (platform::issue).

#include <cstdint>

#include "hal/replay.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

namespace recip_detail
{

using ckernel::ADDR_MOD_6;
using ckernel::ADDR_MOD_7;
using P_ = ckernel::p_sfpu;

inline constexpr std::uint32_t lreg0 = P_::LREG0, lreg1 = P_::LREG1, lreg2 = P_::LREG2, lreg3 = P_::LREG3, lreg7 = P_::LREG7;
inline constexpr std::uint32_t lconst_0 = P_::LCONST_0, lconst_1 = P_::LCONST_1, lconst_neg1 = P_::LCONST_neg1;

// SFPU encodings (sfpi_constants.h values, named here so the words do not depend on the SFPI header in use).
inline constexpr std::uint32_t loadi_ushort  = 2;  // SFPLOADI_MOD0_USHORT
inline constexpr std::uint32_t loadi_upper   = 8;  // SFPLOADI_MOD0_UPPER
inline constexpr std::uint32_t loadi_lower   = 10; // SFPLOADI_MOD0_LOWER
inline constexpr std::uint32_t arecip_recip  = 0;  // SFPARECIP_MOD1_RECIP
inline constexpr std::uint32_t iadd_cc_none  = 4;  // SFPIADD_MOD1_CC_NONE
inline constexpr std::uint32_t swap_min_max  = 1;  // SFPSWAP_MOD1_VEC_MIN_MAX
inline constexpr std::uint32_t mad_negate_va = 1;  // SFPMAD_MOD1_NEGATE_VA
inline constexpr std::uint32_t mad_indirect  = 8;  // SFPMAD_MOD1_INDIRECT_VD
inline constexpr std::uint32_t ls_default    = 0;  // InstrModLoadStore::DEFAULT

// Word: a TT_OP_* encoding (an int; opcodes >= 0x80 are negative as an int).
template <auto Word>
inline __attribute__((always_inline)) void op()
{
    platform::issue<static_cast<std::uint32_t>(Word)>();
}

inline __attribute__((always_inline)) void nop()
{
    op<TT_OP_SFPNOP>();
}

// One LOADMACRO sequence register: SFPLOADI the low and high halves into LREG0, SFPCONFIG into Macro.
template <std::uint32_t Macro, std::uint32_t Simple, std::uint32_t Mad, std::uint32_t Round, std::uint32_t Store>
inline __attribute__((always_inline)) void macro_sequence()
{
    op<TT_OP_SFPLOADI(0, loadi_lower, (Mad << 8) | Simple)>();
    op<TT_OP_SFPLOADI(0, loadi_upper, (Store << 8) | Round)>();
    op<TT_OP_SFPCONFIG(0, 4 + Macro, 0)>();
}

#ifndef DISABLE_SFPLOADMACRO

// Fast: macro 0 loads x, schedules x = arecip(x) and the store (of the load's address).
inline __attribute__((always_inline)) void init_fast()
{
    op<TT_OP_SFPARECIP(0, 0, 12, arecip_recip)>(); // instruction template 0
    macro_sequence<0, 0x00 | 0x40 | (0 << 3) | (4 + 0), 0, 0, 0x00 | 0x40 | (1 << 3) | 3>();
    op<TT_OP_SFPCONFIG(0x110, 8, 1)>(); // misc: UsesLoadMod0ForStore, WaitForElapsedInstructions for macro 0
}

// Exact, 16-bit Dest: macro 0 loads y, schedules y = arecip(y) and x = y (x through LREG7, SFPMAD indirect VD).
inline __attribute__((always_inline)) void init_bf16()
{
    op<TT_OP_SFPARECIP(0, 0, 12, arecip_recip)>();               // instruction template 0
    op<TT_OP_SFPMAD(lconst_0, lconst_0, 0, 13, mad_indirect)>(); // instruction template 1
    macro_sequence<0, 0x00 | 0x00 | (0 << 3) | (4 + 0), 0x00 | 0x00 | (0 << 3) | (4 + 1), 0, 0>();
    op<TT_OP_SFPCONFIG(0x300, 8, 1)>(); // misc: Simple and MAD wait for elapsed instructions
}

// Exact, 32-bit Dest: four macros and a 6-entry replay (1.0's software pipeline through Dest, see face_fp32).
inline constexpr std::uint32_t fp32_e = P_::LREG0, fp32_t2 = P_::LREG1, fp32_z = P_::LREG2, fp32_y = P_::LREG3;
inline constexpr hal::replay::BufferRange fp32_replay {0, 6};

inline __attribute__((always_inline)) void init_fp32()
{
    op<TT_OP_SFPARECIP(0, 0, 12, arecip_recip)>();                                                                          // template 0
    op<TT_OP_SFPMAD(lreg0, lreg0, 0, 13, 0)>();                                                                             // template 1
    op<TT_OP_SFPMAD(fp32_t2, lreg0, fp32_z, 14, 0)>();                                                                      // template 2
    op<TT_OP_SFPSWAP(0, lconst_1, 15, swap_min_max)>();                                                                     // template 3
    macro_sequence<0, 0x00 | 0x00 | (0 << 3) | (4 + 0), 0, 0, 0x00 | 0x40 | (6 << 3) | 3>();                                // [y]
    macro_sequence<1, 0x00 | 0x40 | (0 << 3) | (4 + 0), 0x00 | 0x00 | (2 << 3) | (4 + 1), 0, 0x00 | 0x00 | (2 << 3) | 3>(); // [e]
    op<TT_OP_SFPCONFIG(((0x00 | 0x00 | (0 << 3) | (4 + 2)) << 8) | (0x80 | 0x00 | (2 << 3) | (4 + 3)), 4 + 2, 1)>();        // [t2]
    macro_sequence<3, 0, 0x80 | 0x00 | (1 << 3) | (4 + 2), 0, 0x00 | 0x00 | (3 << 3) | 3>();                                // [z]
    op<TT_OP_SFPCONFIG(0xff0, 8, 1)>(); // misc: UsesLoadMod0ForStore, WaitForElapsedInstructions, every macro

    constexpr std::uint32_t prev = -2 & 0x3ff; // the previous vector's row
    hal::replay::record<fp32_replay>(
        []() __attribute__((always_inline))
        {
            op<TT_OP_SFPLOADMACRO((0 << 2) | (fp32_y & 3), 0, ADDR_MOD_7, 0 | (fp32_y >> 2))>();
            op<TT_OP_SFPLOADMACRO((2 << 2) | (fp32_t2 & 3), 0, ADDR_MOD_7, prev | (fp32_t2 >> 2))>();
            op<TT_OP_SFPLOADMACRO((1 << 2) | (fp32_e & 3), 0, ADDR_MOD_7, 0 | (fp32_e >> 2))>();
            op<TT_OP_SFPMAD(lreg0, fp32_y, lconst_1, 0, mad_negate_va)>();
            op<TT_OP_SFPLOADMACRO((3 << 2) | (fp32_z & 3), 0, ADDR_MOD_6, prev | (fp32_z >> 2))>();
            op<TT_OP_SFPLOADMACRO((3 << 2) | (fp32_z & 3), 0, ADDR_MOD_7, prev | (fp32_z >> 2))>();
        });
}

#endif

#if LLK2_SFPU_THREAD

#ifdef DISABLE_SFPLOADMACRO

template <std::uint32_t Iterations>
inline __attribute__((always_inline)) void face_fast()
{
#pragma GCC unroll 8
    for (std::uint32_t d = 0; d < Iterations; d++)
    {
        op<TT_OP_SFPLOAD(lreg0, ls_default, ADDR_MOD_7, 0)>();
        op<TT_OP_SFPARECIP(0, lreg0, lreg0, arecip_recip)>();
        op<TT_OP_SFPSTORE(lreg0, ls_default, ADDR_MOD_6, 0)>();
    }
}

// y = arecip(x) with its low 16 bits set to 0x8000, then y += (x*y - 1) >> 16 (integer add).
template <std::uint32_t Iterations>
inline __attribute__((always_inline)) void face_bf16()
{
    op<TT_OP_SFPLOADI(lreg2, loadi_ushort, 0x8000)>();
#pragma GCC unroll 8
    for (std::uint32_t d = 0; d < Iterations; d++)
    {
        op<TT_OP_SFPLOAD(lreg0, ls_default, ADDR_MOD_7, 0)>();
        op<TT_OP_SFPMAD(lconst_0, lconst_0, lreg0, lreg1, 0)>();
        op<TT_OP_SFPARECIP(0, lreg0, lreg0, arecip_recip)>();
        op<TT_OP_SFPOR(0, lreg2, lreg0, 0)>();
        op<TT_OP_SFPMAD(lreg1, lreg0, lconst_neg1, lreg1, 0)>();
        op<TT_OP_SFPSHFT((-16) & 0xFFF, lreg1, lreg1, 5)>();
        op<TT_OP_SFPIADD(0, lreg1, lreg0, iadd_cc_none)>();
        op<TT_OP_SFPSTORE(lreg0, ls_default, ADDR_MOD_6, 0)>();
    }
}

// y = arecip(x); e = 1 - x*y; t = e*e + e; t = t*e + e; t = min(t, 1); y = t*y + y.
template <std::uint32_t Iterations>
inline __attribute__((always_inline)) void face_fp32()
{
#pragma GCC unroll 8
    for (std::uint32_t d = 0; d < Iterations; d++)
    {
        op<TT_OP_SFPLOAD(lreg0, ls_default, ADDR_MOD_7, 0)>();
        op<TT_OP_SFPARECIP(0, lreg0, lreg1, arecip_recip)>();
        op<TT_OP_SFPMAD(lreg0, lreg1, lconst_1, lreg2, mad_negate_va)>();
        op<TT_OP_SFPMAD(lreg2, lreg2, lreg2, lreg3, 0)>();
        op<TT_OP_SFPMAD(lreg3, lreg2, lreg2, lreg3, 0)>();
        op<TT_OP_SFPSWAP(0, lconst_1, lreg3, swap_min_max)>();
        op<TT_OP_SFPMAD(lreg3, lreg1, lreg1, lreg0, 0)>();
        op<TT_OP_SFPSTORE(lreg0, ls_default, ADDR_MOD_6, 0)>();
    }
}

#else

template <std::uint32_t Iterations>
inline __attribute__((always_inline)) void face_fast()
{
#pragma GCC unroll 8
    for (std::uint32_t d = 0; d < Iterations; d++)
    {
        op<TT_OP_SFPLOADMACRO((0 << 2) | 0, 0, ADDR_MOD_6, 0)>();
    }
    nop();
    nop();
}

// Per vector: the macro loads y and schedules y = arecip(y), x = y; y's low half = 0x8000; x = x*y - 1;
// x >>= 16 (arithmetic); y += x (integer); store y.
template <std::uint32_t Iterations>
inline __attribute__((always_inline)) void face_bf16()
{
    constexpr std::uint32_t y = lreg0, x = lreg1;
    op<TT_OP_SFPLOADI(lreg7, loadi_ushort, x)>(); // the macro's indirect VD: x
#pragma GCC unroll 8
    for (std::uint32_t d = 0; d < Iterations; d++)
    {
        op<TT_OP_SFPLOADMACRO((0 << 2) | y, ls_default, ADDR_MOD_7, 0)>();
        nop(); // the scheduled arecip writes y before its low half is set
        op<TT_OP_SFPLOADI(y, loadi_lower, 0x8000)>();
        op<TT_OP_SFPMAD(x, y, lconst_neg1, x, 0)>();
        op<TT_OP_SFPSHFT((-16) & 0xFFF, x, x, 5)>();
        op<TT_OP_SFPIADD(0, x, y, iadd_cc_none)>();
        op<TT_OP_SFPSTORE(y, ls_default, ADDR_MOD_6, 0)>();
    }
    nop();
}

// 1.0's pipeline: each replay of slots 0-4 starts vector i (y = arecip(x) stored to Dest, e = 1 - x*y) and finishes
// vector i - 1 (t2 from Dest, t2 = t2*e + e, min(t2, 1), z = t2*z + z, store), stepping Dest by one vector.
// The replays go through hal::replay::run (TTI_REPLAY: Ivan's compiler sees a replay), not platform::issue: issued
// as an opaque word, Ivan's replay pass recorded them inside a replay of its own (a REPLAY may not be recorded) and
// the kernel hung on the board (LeftFaces, fp32 Dest).
template <std::uint32_t Iterations>
inline __attribute__((always_inline)) void face_fp32()
{
    hal::replay::run<hal::replay::BufferRange {0, 4}>();
    op<TT_OP_SFPLOAD(7, 0, ADDR_MOD_6, 0)>();
#pragma GCC unroll 7
    for (std::uint32_t d = 0; d < Iterations - 1; d++)
    {
        hal::replay::run<hal::replay::BufferRange {0, 5}>();
    }
    nop();
    hal::replay::run<hal::replay::BufferRange {1, 1}>();
    nop();
    hal::replay::run<hal::replay::BufferRange {3, 2}>();
    nop();
    nop();
    nop();
    nop();
}

#endif

// sfpu_reciprocal_iter<Newton> on one vector (1.0's first-column path): y = arecip(x), then Newton steps
// y = y * -(x*y - 2) with a NaN guard (t >= 0 skips the step). Prgm0 holds 2.0.
template <std::uint32_t Newton>
sfpi_inline sfpi::vFloat newton(const sfpi::vFloat x)
{
    sfpi::vFloat y = sfpi::approx_recip(x);
    if constexpr (Newton > 0)
    {
        sfpi::vFloat t = x * y - sfpi::vConstFloatPrgm0;
        if constexpr (Newton > 1)
        {
            sfpi::vFloat y1 = y * -t - 0.0f;
            v_if (t < 0)
            {
                t = x * y1 - sfpi::vConstFloatPrgm0;
                y = y1 * -t - 0.0f;
            }
            v_endif;
        }
        else
        {
            v_if (t < 0)
            {
                y = y * -t - 0.0f;
            }
            v_endif;
        }
    }
    return y;
}

#endif

} // namespace recip_detail

template <>
struct vec_function<VecFunction::Reciprocal>
{
    template <vec_params P>
    static constexpr bool newton_form = P.region == VecRegion::LeftFacesEvenColumns;

    template <vec_params P>
    static void init()
    {
#if LLK2_SFPU_THREAD
        sfpi::vConstFloatPrgm0 = 2.0f;
#endif
        if constexpr (!newton_form<P>)
        {
            platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
#ifndef DISABLE_SFPLOADMACRO
            if constexpr (P.form == VecForm::Fast)
            {
                recip_detail::init_fast();
            }
            else if constexpr (P.dest_fp32)
            {
                recip_detail::init_fp32();
            }
            else
            {
                recip_detail::init_bf16();
            }
#endif
        }
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop)
    {
        if constexpr (newton_form<P>)
        {
            loop(
                []() __attribute__((always_inline))
                {
                    const sfpi::vFloat x = sfpi::dst_reg[0];
                    if constexpr (P.form == VecForm::Fast)
                    {
                        sfpi::dst_reg[0] = recip_detail::newton<0>(x);
                    }
                    else if constexpr (P.dest_fp32)
                    {
                        sfpi::dst_reg[0] = recip_detail::newton<2>(x);
                    }
                    else
                    {
                        sfpi::dst_reg[0] = sfpi::convert<sfpi::vFloat16b>(recip_detail::newton<1>(x), sfpi::RoundMode::Nearest);
                    }
                });
        }
        else
        {
            static_assert(Loop::step == 1, "vec_recip: the LOADMACRO forms walk whole faces");
            if constexpr (P.form == VecForm::Fast)
            {
                recip_detail::face_fast<Loop::iterations>();
            }
            else if constexpr (P.dest_fp32)
            {
                recip_detail::face_fp32<Loop::iterations>();
            }
            else
            {
                recip_detail::face_bf16<Loop::iterations>();
            }
        }
    }
#endif
};

} // namespace llk::llk_lib

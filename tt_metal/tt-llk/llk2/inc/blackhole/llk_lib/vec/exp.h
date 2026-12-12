// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_exp: e^(s x), s the input scale (vec_params.scale, FP32 bits). Three forms, each 1.0's algorithm with 1.0's
// constants and instruction sequence, so the results are 1.0's bit for bit:
//
//   Exact       All or LeftFaces. 32-bit Dest: Juffa's fp32 exp (round(x/ln2), a two-part Cody-Waite reduction, a
//               degree-6 polynomial, the exponent assembled with overflow and underflow lanes; 1.0's
//               _sfpu_exp_fp32_accurate_tti_). 16-bit Dest: Moroz et al.'s exp_21f with a degree-2 refinement,
//               rounded to bf16 before the store (1.0's _sfpu_exp_21f_bf16_tti_). The head of the per-vector body
//               is recorded once into the SFPU's replay slots [0, 16) and replayed per vector. s != 1.0 multiplies
//               the input by bf16(s) first (1.0's scale_en, the scale's high half).
//   Fast        All, 16-bit Dest, no input clamping (1.0's exp_tile<true, false, InputClamping::None, 32>):
//               Schraudolph's exp, i = A s x + (B - C) rounded to int16 and shifted into the exponent; s folds into
//               A when the SFPU is configured. Right for s x in [-88, 0.72]; below that the result is negative
//               (SDPA zeroes it with the packer's ReLU). Run by SFPLOADMACRO: the macro sequence and a 32-slot
//               replay of 16 LOADMACRO + SFPSHFT2 pairs are programmed in init, a tile is two replays and a drain.
//   Polynomial  LeftFacesEvenColumns (SDPA's exp_tile_first_column<false, s>, its row statistics in column 0): k =
//               round(s x / ln2) as int8, a polynomial in s x - k ln2 (degree 2 with a 16-bit Dest, 4 with a 32-bit
//               one), times 2^k; lanes with k + 127 < 0 give 0. bf16(s) as an immediate, every vector.
//
// The Dest walk: Exact and Fast on All walk a whole tile per face call (whole_tile), their stores (or LOADMACROs)
// stepping Dest by ADDR_MOD_6 (+2 rows), which init programs on the driving thread; Exact on LeftFaces does the same
// per face. Polynomial steps Dest by INCRWC +4 rows per vector (the even columns), loads and stores through
// ADDR_MOD_7.
//
// DISABLE_SFPLOADMACRO (the simulator build: ttsim has no SFPLOADMACRO) runs Fast as six plain instructions per
// vector with the same arithmetic, as 1.0 does under that define. Exact never uses SFPLOADMACRO and runs the same
// code on both (1.0 switches its fp32 form to SFPI there; the two are the same instructions, 1.0 says, and the
// ttsim tests check it).
//
// Replays are recorded and played through hal::replay (the TTI_REPLAY builtin). A REPLAY word issued as a plain
// instruction (platform::issue) is, to Ivan's compiler, an ordinary instruction: its replay pass then records a run of
// them into a replay of its own, a REPLAY inside a replay (undefined; ttsim stops on it).
//
// SFPU state this writes: LREG0..7, LREG12..14 (the shared programmable constants), the macro instruction and
// sequence registers (Fast), replay slots [0, 16) (Exact) or [0, 32) (Fast) of the driving thread, ADDR_MOD_6 of
// the driving thread. Every vec_exp call programs what it reads.

#include <cstddef>
#include <cstdint>
#include <utility>

#include "ckernel.h"
#include "hal/replay.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/vec/common.h"

// One SFPU instruction word (opcodes >= 0x80 do not fit an int: cast before the template argument).
#define LLK2_EXP_OP(word) ::llk::platform::issue<static_cast<std::uint32_t>(word)>()

namespace llk::llk_lib
{

namespace vec_exp_detail
{

using ckernel::p_sfpu;

constexpr std::uint32_t bits(const float f)
{
    return __builtin_bit_cast(std::uint32_t, f);
}

// SFPLOAD / SFPSTORE formats, SFPLOADI modes, rounding and cast modes (the ISA's encodings, as sfpi names them).
inline constexpr std::uint32_t ld_default = 0, ld_fp16b = 2, ld_fp32 = 3;
inline constexpr std::uint32_t li_floatb = 0, li_floata = 1, li_upper = 8, li_lower = 10;
inline constexpr std::uint32_t rnd_fp32_to_fp16b = 1, rnd_fp32_to_uint8 = 2, rnd_fp32_to_int8 = 3, rnd_fp32_to_int16 = 7;
inline constexpr std::uint32_t cast_sm32_to_fp32_rne = 0, cast_int32_to_sm32 = 3;

inline constexpr std::uint32_t mod6 = ckernel::ADDR_MOD_6; // Dest += 2 rows (programmed by init)
inline constexpr std::uint32_t mod7 = ckernel::ADDR_MOD_7; // no step (the driver's)

// Replay slots of the SFPU (1.0's [0, replay_buf_offset)); matmul's tile replay is in [16, 32).
inline constexpr std::uint32_t sfpu_replay_slots = 16;

// A programmable constant register (LREG11..14) = value, through LREG0 and SFPCONFIG.
template <std::uint32_t Lreg, std::uint32_t Bits>
inline __attribute__((always_inline)) void load_config(const bool upper_first = false)
{
    if (upper_first)
    {
        LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG0, li_upper, Bits >> 16));
        LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG0, li_lower, Bits & 0xFFFFu));
    }
    else
    {
        LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG0, li_lower, Bits & 0xFFFFu));
        LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG0, li_upper, Bits >> 16));
    }
    LLK2_EXP_OP(TT_OP_SFPCONFIG(0, Lreg, 0));
}

// An LREG0..7 = 32-bit value, lower half first.
template <std::uint32_t Lreg, std::uint32_t Bits>
inline __attribute__((always_inline)) void load_imm32()
{
    LLK2_EXP_OP(TT_OP_SFPLOADI(Lreg, li_lower, Bits & 0xFFFFu));
    LLK2_EXP_OP(TT_OP_SFPLOADI(Lreg, li_upper, Bits >> 16));
}

// ---- Exact, 32-bit Dest (Juffa) ---------------------------------------------------------------------------------

inline constexpr std::uint32_t fp32_log2e      = 0x3FB8AA3B;            // LREG12
inline constexpr std::uint32_t fp32_neg_ln2_hi = bits(-6.93145752e-1f); // LREG13
inline constexpr std::uint32_t fp32_neg_ln2_lo = 0xB5BFBE8E;            // LREG14, -1.42860677e-6
inline constexpr std::uint32_t fp32_p1         = bits(8.37312452e-3f);  // LREG4
inline constexpr std::uint32_t fp32_c2         = 0x3D2AADAD;            // LREG5, 4.16695364e-2
inline constexpr std::uint32_t fp32_c3         = 0x3E2AAA28;            // LREG6, 1.66664720e-1
inline constexpr std::uint32_t fp32_c4         = 0x3EFFFFFB;            // LREG7, 4.99999851e-1
inline constexpr std::uint32_t fp32_r0_fp16a   = 0x15A5;                // p0 = 1.37805939e-3, exact in fp16
inline constexpr std::uint32_t inf_fp16b       = 0x7F80;

constexpr std::uint32_t fp32_head_len(const bool scaled)
{
    return 15 + (scaled ? 1 : 0);
}

template <bool Scaled>
inline constexpr hal::replay::BufferRange fp32_head_range {0, fp32_head_len(Scaled)};

// a = x [* s]; j = round(a / ln2) (sign-magnitude int16, LREG3) and as a float (LREG2); f = a - j ln2 in two parts
// (LREG1); r = Horner(f) (LREG0); i = two's complement of j (LREG3); y = r f + 1 (LREG0), r = y f + 1 (LREG1);
// y *= inf (the overflow lanes' value).
template <bool Scaled, std::uint32_t ScaleBf16>
inline __attribute__((always_inline)) void fp32_head()
{
    LLK2_EXP_OP(TT_OP_SFPLOAD(p_sfpu::LREG1, ld_default, mod7, 0));
    if constexpr (Scaled)
    {
        LLK2_EXP_OP(TT_OP_SFPMULI(ScaleBf16, p_sfpu::LREG1, 0));
    }
    LLK2_EXP_OP(TT_OP_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0));
    LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG0, li_floata, fp32_r0_fp16a));
    LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG3, p_sfpu::LREG3, rnd_fp32_to_int16));
    LLK2_EXP_OP(TT_OP_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, cast_sm32_to_fp32_rne));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, cast_int32_to_sm32));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0));
    LLK2_EXP_OP(TT_OP_SFPMULI(inf_fp16b, p_sfpu::LREG0, 0));
}

// e = exponent(r) + i; lanes with e < 255: y = r with exponent e; lanes with e < 1 as well: y = 0; store, Dest += 2.
inline __attribute__((always_inline)) void fp32_tail()
{
    constexpr std::uint32_t exexp_nodebias = 1, iadd_lreg = 0, iadd_imm = 1, cc_lt0 = 0, cc_none = 4;
    LLK2_EXP_OP(TT_OP_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG2, exexp_nodebias));
    LLK2_EXP_OP(TT_OP_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, iadd_lreg | cc_none));
    LLK2_EXP_OP(TT_OP_SFPIADD(0xF01 /* -255 */, p_sfpu::LREG2, p_sfpu::LREG3, iadd_imm | cc_lt0));
    LLK2_EXP_OP(TT_OP_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPIADD(0xFFF /* -1 */, p_sfpu::LREG2, p_sfpu::LREG2, iadd_imm | cc_lt0));
    LLK2_EXP_OP(TT_OP_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPENCC(3 /* both */, 0, 0, 10 /* EI_RI */));
    LLK2_EXP_OP(TT_OP_SFPSTORE(p_sfpu::LREG0, ld_default, mod6, 0));
}

// ---- Exact, 16-bit Dest (exp_21f) -------------------------------------------------------------------------------

inline constexpr std::uint32_t bf16_one_ln2 = 0x3FB8AA3B; // LREG12
inline constexpr std::uint32_t bf16_c2      = 0x27ACA418; // LREG13, 4.791750143340323e-15

constexpr std::uint32_t bf16_body_len(const bool scaled)
{
    return 16 + (scaled ? 1 : 0); // the last one (the store) is issued per vector when 17 (past the SFPU's slots)
}

constexpr std::uint32_t bf16_head_len(const bool scaled)
{
    return bf16_body_len(scaled) > sfpu_replay_slots ? bf16_body_len(scaled) - 1 : bf16_body_len(scaled);
}

template <bool Scaled>
inline constexpr hal::replay::BufferRange bf16_head_range {0, bf16_head_len(Scaled)};

inline __attribute__((always_inline)) void bf16_store()
{
    LLK2_EXP_OP(TT_OP_SFPSTORE(p_sfpu::LREG0, ld_default, mod6, 0));
}

// xlog2 = a / ln2 + 127, clamped above at 255 (LREG3); its integer part shifted into place (LREG0); the fraction
// (LREG1) refined by c0 + f (c1 + f c2); lanes with xlog2 <= 0 lose the integer part (SFPGT mask, SFPAND); y =
// setexp; rounded to bf16, nearest even.
template <bool Scaled, std::uint32_t ScaleBf16>
inline __attribute__((always_inline)) void bf16_head()
{
    LLK2_EXP_OP(TT_OP_SFPLOAD(p_sfpu::LREG0, ld_default, mod7, 0));
    if constexpr (Scaled)
    {
        LLK2_EXP_OP(TT_OP_SFPMULI(ScaleBf16, p_sfpu::LREG0, 0));
    }
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0));
    LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG1, li_floatb, 0x437F)); // 255
    LLK2_EXP_OP(TT_OP_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, 1 /* VEC_MIN_MAX */));
    LLK2_EXP_OP(TT_OP_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG1, 0));
    LLK2_EXP_OP(TT_OP_SFPEXMAN(0, p_sfpu::LREG3, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, 0));
    LLK2_EXP_OP(TT_OP_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, 1 /* PAD9 */));
    LLK2_EXP_OP(TT_OP_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, cast_sm32_to_fp32_rne));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG2, 0));
    LLK2_EXP_OP(TT_OP_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 8 /* SET_VD */));
    LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0));
    LLK2_EXP_OP(TT_OP_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, 1 /* USE_VB */));
    LLK2_EXP_OP(TT_OP_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 2 /* ARG_EXPONENT */));
    LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, rnd_fp32_to_fp16b));
    if constexpr (bf16_head_len(Scaled) == bf16_body_len(Scaled))
    {
        bf16_store();
    }
}

// ---- Fast (Schraudolph, no clamp) -------------------------------------------------------------------------------

constexpr float fast_a(const std::uint32_t scale)
{
    constexpr float ln2_recip = 1.4426950408889634f;
    constexpr float a         = 256.0f * ln2_recip;
    return a * __builtin_bit_cast(float, scale);
}

inline constexpr float fast_b_minus_c = 32500.818359375f;

inline constexpr hal::replay::BufferRange fast_pairs_range {0, 32};

// Pair I of the Fast replay: LOADMACRO into LREG(I % 4), Dest += 2; SFPSHFT2 of LREG((I + 2) % 4) into LREG4.
template <std::size_t... I>
inline __attribute__((always_inline)) void fast_pairs(std::index_sequence<I...>)
{
    ((LLK2_EXP_OP(TT_OP_SFPLOADMACRO(I % 4, 0, mod6, 0)), LLK2_EXP_OP(TT_OP_SFPSHFT2((I + 2) % 4, p_sfpu::LREG14, p_sfpu::LREG4, 5))), ...);
}

// ---- Polynomial (SDPA's first column) ---------------------------------------------------------------------------

inline constexpr float poly_ln2_recip = 1.44269504088896340736f;
inline constexpr float poly_m_ln2     = -0.69314718055994530942f;

// Coefficients, constant term first (degree 2: 16-bit Dest, degree 4: 32-bit Dest), as 1.0 writes them.
inline constexpr float poly2_c0 = 0.999848792924395313327307061545061386175496934006f;
inline constexpr float poly2_c1 = 1.01508760098521056684783640695492761469306929535975f;
inline constexpr float poly2_c2 = 0.50628367056745568861842335616023694454759126020461f;
inline constexpr float poly4_c0 = 1.0000001510806179002040134468008959160576106495165f;
inline constexpr float poly4_c1 = 0.99996228117047652035114096488703457970402030983204f;
inline constexpr float poly4_c2 = 0.49998365704615426417337683145647067790385638465486f;
inline constexpr float poly4_c3 = 0.16792157982882225102649214918047336097544632172075f;
inline constexpr float poly4_c4 = 4.1959439860014343843000081999668024587178974865521e-2;

// ---- SFPI value forms (e^a of a value in an LReg, for functions built on exp: vec_silu) ------------------------
// 1.0's SFPI exps, the same operations in the same order: exp_fp32_value is _sfpu_exp_fp32_accurate_ (the guarded
// base-e form: +inf -> +inf, -inf -> +0, NaN -> NaN), the same Juffa algorithm and constants as the Exact 32-bit
// form above; exp_21f_value is _sfpu_exp_21f_bf16_<true> (xlog2 clamped to [0, 255], no rounding to bf16). The
// constants a caller keeps in LRegs across its row loop come in as arguments, each a float, an sfpi::vFloat or a
// vConstFloatPrgmN, as 1.0 passes them (the values are the same either way, only where they are loaded differs).

inline constexpr float sfpi_log2e      = 1.4426950216293334961f; // 0x3FB8AA3B: fp32_log2e, bf16_one_ln2
inline constexpr float sfpi_neg_ln2_hi = -6.93145752e-1f;
inline constexpr float sfpi_fp32_p0    = 1.37805939e-3f;
inline constexpr float sfpi_fp32_p1    = 8.37312452e-3f;
inline constexpr float sfpi_21f_c0     = 1.0017248f;
inline constexpr float sfpi_21f_c1     = 7.839635491371155e-08f;
inline constexpr float sfpi_21f_c2     = 4.791750143340323e-15f;
static_assert(bits(sfpi_log2e) == fp32_log2e && bits(sfpi_neg_ln2_hi) == fp32_neg_ln2_hi && bits(sfpi_fp32_p1) == fp32_p1);
static_assert(bits(sfpi_21f_c2) == bf16_c2);

#if LLK2_SFPU_THREAD
template <class K, class H, class P0, class P1>
sfpi_inline sfpi::vFloat exp_fp32_value(sfpi::vFloat a, K log2e, H neg_ln2_hi, P0 p0, P1 p1)
{
    sfpi::vInt i, e;
    sfpi::vFloat f, r, j, y;
    sfpi::vSMag16 sm;

    // j = round(a / ln2), interleaved with the polynomial's first coefficient; f = a - j ln2 (two-part Cody-Waite).
    j  = log2e * a;
    r  = p0;
    sm = sfpi::convert<sfpi::vSMag16>(j, sfpi::RoundMode::Nearest);
    j  = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
    f  = j * neg_ln2_hi + a;
    f  = j * -1.42860677e-6f + f;

    // r = exp(f) on [-ln2/2, ln2/2], interleaved with i = j as two's complement.
    r = r * f + p1;
    r = r * f + 4.16695364e-2f;
    r = r * f + 1.66664720e-1f;
    r = r * f + 4.99999851e-1f;
    i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
    y = r * f + 1.0f;
    i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
    r = y * f + 1.0f;

    // y = 2^i r; infinity (or NaN) where the exponent overflows, 0 where it underflows.
    y *= __builtin_inff();
    e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i;
    v_if (sfpi::nearby(e < 255))
    {
        y = sfpi::setexp(r, e);
        v_if (sfpi::nearby(e < 1))
        {
            y = 0.0f;
        }
        v_endif;
    }
    v_endif;
    return y;
}

template <class K, class C0, class C1, class C2>
sfpi_inline sfpi::vFloat exp_21f_value(sfpi::vFloat val, K one_ln2, C0 c0, C1 c1, C2 c2)
{
    // xlog2 = val / ln2 + 127 clamped to [0, 255]; its integer part shifted into place as an integer (z).
    sfpi::vFloat xlog2            = val * one_ln2 + 127.f;
    xlog2                         = sfpi::clamp(xlog2, 0.0f, 255.0f);
    const sfpi::vInt exp_of_xlog2 = sfpi::exexp(xlog2);
    sfpi::vInt man                = sfpi::exman(xlog2, sfpi::MantissaMode::ImplicitOne);
    man                           = sfpi::shft(man, exp_of_xlog2, sfpi::ShiftMode::Logical);
    const sfpi::vFloat z          = sfpi::as<sfpi::vFloat>(man);

    // 2^integer as the exponent, 2^fraction as c0 + f (c1 + f c2) in the raw fraction bits.
    const sfpi::vInt exponential_part = sfpi::exexp(z, sfpi::ExponentMode::Biased);
    const sfpi::vMag fractional_part  = sfpi::exman(z);
    sfpi::vFloat frac                 = sfpi::convert<sfpi::vFloat>(fractional_part, sfpi::RoundMode::Nearest);
    frac                              = c0 + frac * (c1 + frac * c2);
    return sfpi::setexp(frac, exponential_part);
}
#endif

} // namespace vec_exp_detail

template <>
struct vec_function<VecFunction::Exp>
{
    template <vec_params P>
    static constexpr bool whole_tile()
    {
        return P.region == VecRegion::All && P.form != VecForm::Polynomial;
    }

    template <vec_params P>
    static constexpr bool scaled()
    {
        return P.scale != vec_fp32_one;
    }

    template <vec_params P>
    static constexpr std::uint32_t scale_bf16()
    {
        return P.scale >> 16;
    }

    template <vec_params P>
    static void init()
    {
        using namespace vec_exp_detail;
        static_assert(P.form != VecForm::Fast || (P.region == VecRegion::All && !P.dest_fp32), "vec_exp Fast: All, 16-bit Dest");
        static_assert(P.form != VecForm::Polynomial || P.region == VecRegion::LeftFacesEvenColumns, "vec_exp Polynomial: LeftFacesEvenColumns");
        static_assert(P.form != VecForm::Exact || P.region != VecRegion::LeftFacesEvenColumns, "vec_exp Exact: All or LeftFaces");

        if constexpr (P.form == VecForm::Exact && P.dest_fp32)
        {
            platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
            load_config<p_sfpu::LREG12, fp32_log2e>();
            load_config<p_sfpu::LREG13, fp32_neg_ln2_hi>();
            load_config<p_sfpu::LREG14, fp32_neg_ln2_lo>();
            load_imm32<p_sfpu::LREG4, fp32_p1>();
            load_imm32<p_sfpu::LREG5, fp32_c2>();
            load_imm32<p_sfpu::LREG6, fp32_c3>();
            load_imm32<p_sfpu::LREG7, fp32_c4>();
            static_assert(fp32_head_range<scaled<P>()>.count <= sfpu_replay_slots, "vec_exp: the head stays in the SFPU's replay slots");
            hal::replay::record<fp32_head_range<scaled<P>()>>([] __attribute__((always_inline)) { fp32_head<scaled<P>(), scale_bf16<P>()>(); });
        }
        else if constexpr (P.form == VecForm::Exact)
        {
            platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
            load_config<p_sfpu::LREG12, bf16_one_ln2>(true);
            load_config<p_sfpu::LREG13, bf16_c2>(true);
            LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG5, li_floatb, 0x42FE)); // 127
            LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG6, li_upper, 0x33A8));  // c1 = 7.839635491371155e-08
            LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG6, li_lower, 0x5ADA));
            LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG7, li_floata, 0x3C02)); // c0 = 1.0017248
            hal::replay::record<bf16_head_range<scaled<P>()>>([] __attribute__((always_inline)) { bf16_head<scaled<P>(), scale_bf16<P>()>(); });
        }
        else if constexpr (P.form == VecForm::Fast)
        {
            // LREG12 = A s, LREG13 = B - C, LREG14 = 15 (SFPSHFT2's shift).
            load_config<p_sfpu::LREG12, bits(fast_a(P.scale))>();
            load_config<p_sfpu::LREG13, bits(fast_b_minus_c)>();
            load_config<p_sfpu::LREG14, 15>();
#ifndef DISABLE_SFPLOADMACRO
            platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
            // Macro instructions by their backdoor (lreg_dest 13..15 selects macro instruction 5..7):
            //   5: SFPMAD  LREG12 * x + LREG13     6: SFP_STOCH_RND fp32 -> int16     7: SFPSETSGN (exponent from LREG4)
            LLK2_EXP_OP(TT_OP_SFPMAD(12, 0, 13, 13, 0));
            LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, 0, 0, 14, rnd_fp32_to_int16));
            LLK2_EXP_OP(TT_OP_SFPSETSGN(0, 4, 15, 0));
            // Sequence 0: MAD at 0 (on the loaded value), ROUND at 3, SETSGN at 5 into the staging register, STORE
            // at 6 from it.
            LLK2_EXP_OP(TT_OP_SFPLOADI(0, li_lower, 0x85EF));
            LLK2_EXP_OP(TT_OP_SFPLOADI(0, li_upper, 0x731E));
            LLK2_EXP_OP(TT_OP_SFPCONFIG(0, 4, 0));
            LLK2_EXP_OP(TT_OP_SFPCONFIG(0xF00, 0x8, 0x1)); // every lane's LoadMacroConfig.Misc reset
            // 16 pairs: LOADMACRO into LREG0..3 in turn (Dest += 2 each), SFPSHFT2 of the LREG loaded two pairs
            // earlier into LREG4 (the first two are timing placeholders).
            hal::replay::record<fast_pairs_range>([] __attribute__((always_inline)) { fast_pairs(std::make_index_sequence<16> {}); });
            LLK2_EXP_OP(TT_OP_SFPNOP);
#endif
        }
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop)
    {
        using namespace vec_exp_detail;
        constexpr std::uint32_t n = Loop::iterations;
        if constexpr (P.form == VecForm::Exact && P.dest_fp32)
        {
#pragma GCC unroll 8
            for (std::uint32_t i = 0; i < n; i++)
            {
                hal::replay::run<fp32_head_range<scaled<P>()>>();
                fp32_tail();
            }
        }
        else if constexpr (P.form == VecForm::Exact)
        {
#pragma GCC unroll 8
            for (std::uint32_t i = 0; i < n; i++)
            {
                hal::replay::run<bf16_head_range<scaled<P>()>>();
                if constexpr (bf16_head_len(scaled<P>()) != bf16_body_len(scaled<P>()))
                {
                    bf16_store();
                }
            }
        }
        else if constexpr (P.form == VecForm::Fast)
        {
            static_assert(n == 32, "vec_exp Fast walks a whole tile");
#ifndef DISABLE_SFPLOADMACRO
            // 32 LOADMACROs and 30 real SFPSHFT2s in two replays, then the last two SFPSHFT2s.
            hal::replay::run<fast_pairs_range>();
            hal::replay::run<fast_pairs_range>();
            LLK2_EXP_OP(TT_OP_SFPNOP);
            LLK2_EXP_OP(TT_OP_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG4, 5));
            LLK2_EXP_OP(TT_OP_SFPNOP);
            LLK2_EXP_OP(TT_OP_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG4, 5));
            LLK2_EXP_OP(TT_OP_SFPNOP);
            LLK2_EXP_OP(TT_OP_SFPNOP);
#else
#pragma GCC unroll 8
            for (std::uint32_t i = 0; i < n; i++)
            {
                LLK2_EXP_OP(TT_OP_SFPLOAD(p_sfpu::LREG0, ld_default, mod7, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0));
                LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, rnd_fp32_to_int16));
                LLK2_EXP_OP(TT_OP_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG1, 5)); // LREG1 = LREG0 << 15
                LLK2_EXP_OP(TT_OP_SFPSETSGN(0, p_sfpu::LREG1, p_sfpu::LREG0, 0));             // exponent, mantissa from LREG1
                LLK2_EXP_OP(TT_OP_SFPSTORE(p_sfpu::LREG0, ld_default, mod7, 0));
                LLK2_EXP_OP(TT_OP_INCRWC(0, 2, 0, 0));
            }
#endif
        }
        else
        {
            polynomial_face<P>(n);
        }
    }

private:
    // k = round(s x / ln2) (int8, LREG1 as a float); r = s x - k ln2 (LREG0); p(r) (LREG0); 2^k from k + 127 as the
    // exponent of 1 (LREG2); y = p(r) 2^k, 0 where k + 127 < 0; bf16-rounded with a 16-bit Dest; Dest += 4 rows.
    template <vec_params P>
    __attribute__((always_inline)) static void polynomial_face(const std::uint32_t n)
    {
        using namespace vec_exp_detail;
        constexpr bool deg4             = P.dest_fp32;
        constexpr std::uint32_t ld_mode = P.dest_fp32 ? ld_fp32 : ld_fp16b;
        if constexpr (deg4)
        {
            load_imm32<p_sfpu::LREG3, bits(poly4_c4)>();
            load_imm32<p_sfpu::LREG4, bits(poly4_c3)>();
            load_imm32<p_sfpu::LREG5, bits(poly4_c2)>();
            load_imm32<p_sfpu::LREG6, bits(poly4_c1)>();
            load_imm32<p_sfpu::LREG7, bits(poly4_c0)>();
        }
        else
        {
            load_imm32<p_sfpu::LREG5, bits(poly2_c2)>();
            load_imm32<p_sfpu::LREG6, bits(poly2_c1)>();
            load_imm32<p_sfpu::LREG7, bits(poly2_c0)>();
            load_imm32<p_sfpu::LREG3, bits(poly_ln2_recip)>();
            load_imm32<p_sfpu::LREG4, bits(poly_m_ln2)>();
        }
#pragma GCC unroll 4
        for (std::uint32_t i = 0; i < n; i++)
        {
            LLK2_EXP_OP(TT_OP_SFPLOAD(p_sfpu::LREG2, ld_mode, mod7, 0));
            LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG0, li_floatb, scale_bf16<P>()));
            LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0));
            if constexpr (deg4)
            {
                load_imm32<p_sfpu::LREG1, bits(poly_ln2_recip)>();
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0));
            }
            else
            {
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG0, 0));
            }
            LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG1, rnd_fp32_to_int8));
            LLK2_EXP_OP(TT_OP_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0));
            if constexpr (deg4)
            {
                load_imm32<p_sfpu::LREG0, bits(poly_m_ln2)>();
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG0, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG2, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG2, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpu::LREG2, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG0, 0));
            }
            else
            {
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG2, p_sfpu::LREG0, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG2, 0));
                LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG0, 0));
            }
            LLK2_EXP_OP(TT_OP_SFPADDI(0x42FE /* 127 */, p_sfpu::LREG1, 0));
            LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG1, p_sfpu::LREG2, rnd_fp32_to_uint8));
            LLK2_EXP_OP(TT_OP_SFPSETEXP(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0));
            LLK2_EXP_OP(TT_OP_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 0));
            LLK2_EXP_OP(TT_OP_SFPSETCC(0, p_sfpu::LREG1, 0, 6));
            LLK2_EXP_OP(TT_OP_SFPLOADI(p_sfpu::LREG2, 0, 0));
            LLK2_EXP_OP(TT_OP_SFPENCC(0, 0, 0, 0));
            if constexpr (!P.dest_fp32)
            {
                LLK2_EXP_OP(TT_OP_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG2, p_sfpu::LREG2, rnd_fp32_to_fp16b));
            }
            LLK2_EXP_OP(TT_OP_SFPSTORE(p_sfpu::LREG2, ld_mode, mod7, 0));
            LLK2_EXP_OP(TT_OP_INCRWC(0, 4, 0, 0));
        }
    }
#endif
};

} // namespace llk::llk_lib

#undef LLK2_EXP_OP

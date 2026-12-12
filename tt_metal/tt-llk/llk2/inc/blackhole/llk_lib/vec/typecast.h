// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_typecast's SFPU conversions (the Resolver picks one from the format pair, resolver/vec_typecast.h). Both read
// a float from a 32-bit Dest and write the result back in place; the vec driver walks the four faces (All). The
// instruction sequences and constants are 1.0's (calculate_typecast_fp32_to_fp16b, calculate_typecast_fp32_to_uint8
// in ckernel_sfpu_typecast.h), so the results are 1.0's bit for bit:
//
//   TypecastFp16b  bits + 0x7fff + (bit 16 of bits), then the low half cleared: bf16 nearest even, stored as FP32
//                  (the packer then writes Float16_b from the high half). NaN and inf go through the same integer
//                  add (a NaN's payload may carry into its exponent bits: as 1.0).
//   TypecastUInt8  |x| < 1 (zero, denormals) gives 0; else the integer part of |x| (the mantissa with its implicit
//                  one, shifted by exponent - 23), negated (two's complement) for x < 0, then & 0xFF; exponents
//                  >= 31 (|x| >= 2^31, inf, NaN) give 0. Stored as a 32-bit integer; the packer writes UInt8.
//
// Each body loads through ADDR_MOD_7 (no step) and stores through ADDR_MOD_6 (Dest += 2 rows), as 1.0; init
// programs ADDR_MOD_6 on the driving thread and the programmable constants it reads (LREG12..14: 1.0's
// vConstIntPrgm0..2). Every call programs what it reads.

#include <cstdint>

#include "ckernel.h"
#include "llk_lib/platform/addr_mod.h"
#include "llk_lib/platform/issue.h"
#include "llk_lib/vec/common.h"

// One SFPU instruction word (opcodes >= 0x80 do not fit an int: cast before the template argument).
#define LLK2_TYPECAST_OP(word) ::llk::platform::issue<static_cast<std::uint32_t>(word)>()

namespace llk::llk_lib
{

namespace vec_typecast_detail
{

using ckernel::p_sfpu;

// The ISA's encodings, as 1.0 names them (InstrModLoadStore, sfpi's SFP*_MOD* constants).
// SFPLOAD / SFPSTORE format: the Dest mode's default, FP32, INT32.
inline constexpr std::uint32_t ld_default = 0, st_fp32 = 3, st_int32 = 4;
// SFPLOADI: an unsigned 16-bit immediate.
inline constexpr std::uint32_t li_ushort = 2;
// SFPSHFT: LREG[c] shifted by the immediate.
inline constexpr std::uint32_t shft_imm_from_vc = 5;
// SFPIADD: immediate operand; negate the destination first; set the lane flags where the result < 0, or leave them.
inline constexpr std::uint32_t iadd_imm = 1, iadd_twos_neg_dst = 2, iadd_cc_lt0 = 0, iadd_cc_none = 4;
// SFPEXEXP: keep on the lanes with a non-negative unbiased exponent (|x| >= 1).
inline constexpr std::uint32_t exexp_cc_sign_exp = 2, exexp_cc_comp_exp = 8;
// SFPSETCC: the lanes with x < 0.
inline constexpr std::uint32_t setcc_lt0 = 0;

inline constexpr std::uint32_t mod6 = ckernel::ADDR_MOD_6; // Dest += 2 rows (programmed by init)
inline constexpr std::uint32_t mod7 = ckernel::ADDR_MOD_7; // no step (the driver's)

constexpr std::uint32_t imm12(const std::int32_t v)
{
    return static_cast<std::uint32_t>(v) & 0xFFFu;
}

} // namespace vec_typecast_detail

// A float in a 32-bit Dest -> bf16, nearest even (1.0's Float32 -> Float16_b).
template <>
struct vec_function<VecFunction::TypecastFp16b>
{
    template <vec_params P>
    static void init()
    {
        static_assert(P.dest_fp32 && P.region == VecRegion::All, "vec_typecast: a 32-bit Dest, every datum");
        platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
#if LLK2_SFPU_THREAD
        sfpi::vConstIntPrgm0 = 1;          // LREG12: the round bit's mask
        sfpi::vConstIntPrgm1 = 0x7fff;     // LREG13: half an ulp less one
        sfpi::vConstIntPrgm2 = 0xffff0000; // LREG14: the high half
#endif
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop)
    {
        using namespace vec_typecast_detail;
        static_assert(Loop::step == 1, "vec_typecast: one vector per iteration");
#pragma GCC unroll 0
        for (std::uint32_t i = 0; i < Loop::iterations; i++)
        {
            LLK2_TYPECAST_OP(TT_OP_SFPLOAD(p_sfpu::LREG1, ld_default, mod7, 0));
            LLK2_TYPECAST_OP(TT_OP_SFPSHFT(imm12(-16), p_sfpu::LREG1, p_sfpu::LREG0, shft_imm_from_vc)); // b = x >> 16
            LLK2_TYPECAST_OP(TT_OP_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0));                         // b &= 1
            LLK2_TYPECAST_OP(TT_OP_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG1, iadd_cc_none));             // x += 0x7fff
            LLK2_TYPECAST_OP(TT_OP_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, iadd_cc_none));              // x += b
            LLK2_TYPECAST_OP(TT_OP_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG1, 0));                         // x &= 0xffff0000
            LLK2_TYPECAST_OP(TT_OP_SFPSTORE(p_sfpu::LREG1, st_fp32, mod6, 0));
        }
    }
#endif
};

// A float in a 32-bit Dest -> its integer part mod 256, as a 32-bit integer (1.0's float -> UInt8).
template <>
struct vec_function<VecFunction::TypecastUInt8>
{
    template <vec_params P>
    static void init()
    {
        static_assert(P.dest_fp32 && P.region == VecRegion::All, "vec_typecast: a 32-bit Dest, every datum");
        platform::set_math_addr_mod(ckernel::ADDR_MOD_6, 0, 0, 2);
#if LLK2_SFPU_THREAD
        sfpi::vConstIntPrgm0 = 0xFF; // LREG12: the low byte
#endif
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop)
    {
        using namespace vec_typecast_detail;
        static_assert(Loop::step == 1, "vec_typecast: one vector per iteration");
#pragma GCC unroll 8
        for (std::uint32_t i = 0; i < Loop::iterations; i++)
        {
            LLK2_TYPECAST_OP(TT_OP_SFPLOAD(p_sfpu::LREG0, ld_default, mod7, 0));
            LLK2_TYPECAST_OP(TT_OP_SFPLOADI(p_sfpu::LREG1, li_ushort, 0)); // r = 0 (the masked lanes' result)
            // e = exponent of x; lanes with |x| >= 1 stay on.
            LLK2_TYPECAST_OP(TT_OP_SFPEXEXP(0, p_sfpu::LREG0, p_sfpu::LREG2, exexp_cc_sign_exp | exexp_cc_comp_exp));
            // e -= 31; lanes with e < 31 stay on (larger exponents give 0: their integer part is a multiple of 256).
            LLK2_TYPECAST_OP(TT_OP_SFPIADD(imm12(-31), p_sfpu::LREG2, p_sfpu::LREG2, iadd_imm | iadd_cc_lt0));
            // r = the mantissa with its implicit one; e = exponent - 23; r = floor(|x|).
            LLK2_TYPECAST_OP(TT_OP_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, 0));
            LLK2_TYPECAST_OP(TT_OP_SFPIADD(8, p_sfpu::LREG2, p_sfpu::LREG2, iadd_imm | iadd_cc_none));
            LLK2_TYPECAST_OP(TT_OP_SFPSHFT(0, p_sfpu::LREG2, p_sfpu::LREG1, 0));
            // On the lanes with x < 0: r = -r (two's complement). Then every lane on, r &= 0xFF.
            LLK2_TYPECAST_OP(TT_OP_SFPSETCC(0, p_sfpu::LREG0, 0, setcc_lt0));
            LLK2_TYPECAST_OP(TT_OP_SFPIADD(0, p_sfpu::LCONST_0, p_sfpu::LREG1, iadd_twos_neg_dst | iadd_cc_none));
            LLK2_TYPECAST_OP(TT_OP_SFPENCC(0, 0, 0, 0));
            LLK2_TYPECAST_OP(TT_OP_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG1, 0));
            LLK2_TYPECAST_OP(TT_OP_SFPSTORE(p_sfpu::LREG1, st_int32, mod6, 0));
        }
    }
#endif
};

} // namespace llk::llk_lib

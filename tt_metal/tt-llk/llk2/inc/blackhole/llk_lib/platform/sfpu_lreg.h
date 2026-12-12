// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: SFPU instructions on named LRegs, for hand-scheduled bodies that SFPI's register allocation cannot express:
// SFPTRANSP works on LRegs 0..3 and 4..7 as fixed groups, and a replayed body names its registers in the recorded
// words. ckernel's encoders, so the words are 1.0's; issued through the HAL's issue path (platform/issue.h), except
// a run-time immediate, which goes through ckernel's TT_SFPLOADI as 1.0's does (the visible-issue table cannot
// decode a run-time word on Ivan's compiler).
//
// Every Dest access uses ADDR_MOD_7 (no step: the driver programs it) and the implied format (MOD0 0: FP32 with
// the SFPU's FP32 mode on, else the SrcB format), as 1.0's hand-scheduled SFPU bodies do.

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "llk_lib/platform/issue.h"

namespace llk::platform
{

// SFPU opcodes are 0x70..0x9x: a word past INT_MAX as the int TT_OP_* gives it, so each is cast before use.

namespace lreg
{
inline constexpr std::uint32_t r0     = ckernel::p_sfpu::LREG0;
inline constexpr std::uint32_t r1     = ckernel::p_sfpu::LREG1;
inline constexpr std::uint32_t r2     = ckernel::p_sfpu::LREG2;
inline constexpr std::uint32_t r3     = ckernel::p_sfpu::LREG3;
inline constexpr std::uint32_t r4     = ckernel::p_sfpu::LREG4;
inline constexpr std::uint32_t r5     = ckernel::p_sfpu::LREG5;
inline constexpr std::uint32_t r6     = ckernel::p_sfpu::LREG6;
inline constexpr std::uint32_t r7     = ckernel::p_sfpu::LREG7;
inline constexpr std::uint32_t zero   = ckernel::p_sfpu::LCONST_0;
inline constexpr std::uint32_t neg1   = ckernel::p_sfpu::LCONST_neg1; // LReg 11: -1 (SFPI treats it as a fixed -1 on Blackhole)
inline constexpr std::uint32_t dst_am = ckernel::ADDR_MOD_7;
} // namespace lreg

// The word of SFPMAD d = a * b + c (no modifiers).
template <std::uint32_t A, std::uint32_t B, std::uint32_t C, std::uint32_t D>
inline constexpr std::uint32_t sfpu_mad_word = static_cast<std::uint32_t>(TT_OP_SFPMAD(A, B, C, D, 0));

// The word of SFPMOV d = c.
template <std::uint32_t C, std::uint32_t D>
inline constexpr std::uint32_t sfpu_mov_word = static_cast<std::uint32_t>(TT_OP_SFPMOV(0, C, D, 0));

// LReg L = Dest[Offset] (four rows, even or odd columns, from the Dest offset and row counter).
template <std::uint32_t L, std::uint32_t Offset>
inline __attribute__((always_inline)) void sfpu_load()
{
    issue<static_cast<std::uint32_t>(TT_OP_SFPLOAD(L, 0, lreg::dst_am, Offset))>();
}

// Dest[Offset] = LReg L.
template <std::uint32_t L, std::uint32_t Offset>
inline __attribute__((always_inline)) void sfpu_store()
{
    issue<static_cast<std::uint32_t>(TT_OP_SFPSTORE(L, 0, lreg::dst_am, Offset))>();
}

// LReg L = a 16-bit immediate in mode Mod (0: a BF16 value).
template <std::uint32_t L, std::uint32_t Mod, std::uint32_t Imm>
inline __attribute__((always_inline)) void sfpu_load_imm()
{
    issue<static_cast<std::uint32_t>(TT_OP_SFPLOADI(L, Mod, Imm))>();
}

// LReg L = the FP32 bit pattern `bits`, high half then low half (1.0's _load_recip_of_idx_ order).
template <std::uint32_t L>
inline __attribute__((always_inline)) void sfpu_load_bits(const std::uint32_t bits)
{
    TT_SFPLOADI(L, 8 /* SFPLOADI_MOD0_UPPER */, bits >> 16);
    TT_SFPLOADI(L, 10 /* SFPLOADI_MOD0_LOWER */, bits & 0xFFFF);
}

template <std::uint32_t A, std::uint32_t B, std::uint32_t C, std::uint32_t D>
inline __attribute__((always_inline)) void sfpu_mad()
{
    issue<sfpu_mad_word<A, B, C, D>>();
}

template <std::uint32_t C, std::uint32_t D>
inline __attribute__((always_inline)) void sfpu_mov()
{
    issue<sfpu_mov_word<C, D>>();
}

// SFPTRANSP: LRegs 0..3 (and 4..7) as a 4 x 4 grid of 8-lane groups, transposed.
inline __attribute__((always_inline)) void sfpu_transpose()
{
    issue<static_cast<std::uint32_t>(TT_OP_SFPTRANSP(0, 0, 0, 0))>();
}

} // namespace llk::platform

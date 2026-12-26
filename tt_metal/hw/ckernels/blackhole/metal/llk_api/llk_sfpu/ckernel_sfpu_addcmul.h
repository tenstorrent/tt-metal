// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_defs.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

#ifndef DISABLE_SFPLOADMACRO
// Programming the macros and keeping the slots behind the last row free costs 12 to 16 instructions per call and a
// row saves 2.5 to 4.5, so a call of fewer than 8 rows keeps the sfpi body.
template <int ITERATIONS>
inline constexpr bool addcmul_uses_load_macro = ITERATIONS >= 8;

// out = in0 + (value * in1) * in2 with both multiply-adds and the store scheduled by SFPLOADMACRO.
//
// Notation: [x] means scheduled by SFPLOADMACRO with VD=x. v is the register that holds value, p = value * in1.
//
// The output is in0 or in2 (3 instructions per row). b is that input and a is the other one of in0 and in2:
//
// t | Load  | Simple | MAD                          | Round          | Store   |
// - | ----- | ------ | ---------------------------- | -------------- | ------- |
// 0 | [in1] |        |                              |                |         |
// 1 |  a    |        | [in1] p = v * [in1]          |                |         |
// 2 | [b]   |        |                              |                |         |
// 0 | ...   |        | [b] L16 = p * in2 + in0      |                |         |
// 1 | ...   |        |                              |                |         |
// 2 | ...   |        |                              |                | [b] L16 |
//
// On a 16-bit Dest the second multiply-add writes b instead of L16, the conversion to bf16 follows two slots behind
// it with its result in L16, and the store one slot behind the conversion:
//
// 0 | ...   |        | [b] b = p * in2 + in0        |                |         |
// 1 | ...   |        |                              |                |         |
// 2 | ...   |        |                              | [b] L16 = bf16 |         |
// 0 | ...   |        |                              |                | [b] L16 |
//
// Any other output (4 instructions per row). A fourth SFPLOADMACRO loads the output row into a register nothing
// reads, only because a scheduled store writes to the address of its own SFPLOADMACRO:
//
// t | Load  | Simple | MAD                          | Round          | Store     |
// - | ----- | ------ | ---------------------------- | -------------- | --------- |
// 0 | [in1] |        |                              |                |           |
// 1 |  in2  |        | [in1] p = v * [in1]          |                |           |
// 2 | [in0] |        |                              |                |           |
// 3 | [out] |        | [in0] L16 = p * in2 + in0    |                |           |
// 0 | ...   |        |                              |                |           |
// 1 | ...   |        |                              |                | [out] L16 |
//
// (16-bit Dest: conversion two slots behind the second multiply-add, store one slot later than shown.)
//
// The two multiply-adds and the conversion are the words the sfpi body issues, with the same operand in each of VA,
// VB and VC, so the result is the same for every input. A scheduled instruction takes the loaded register as VB or
// as VC: in1 is VB of the first multiply-add, in2 is VB and in0 is VC of the second.
//
// Every scheduled instruction counts cycles from its own SFPLOADMACRO. The first multiply-add writes p two slots
// behind the SFPLOADMACRO of in1 and the second one reads it two slots behind its own SFPLOADMACRO, which is issued
// at least two slots later; a later issue only adds distance. The registers the second multiply-add reads are not
// loaded again before it has read them, because the next row starts behind its SFPLOADMACRO. The store reads L16
// (and the conversion reads b) before the next row writes it. The body issues only SFPLOAD, SFPLOADMACRO and
// SFPNOP, which no scheduled instruction can displace.
//
// The macros are programmed here, on every call, and not by the init: addcmul_tile_init() programs nothing, and
// callers run it once before their tile loop, some with other SFPU kernels between it and addcmul_tile(). A call leaves
// sequence registers 0, 1 (and 2), instruction templates 0, 1 (and 2), Misc, LReg[0..4], LReg[16] and replay slots
// 0..3 changed: a kernel that uses SFPLOADMACRO or recorded replay slots has to be initialised again after it.
// Loads use ADDR_MOD_7 (no step) and ADDR_MOD_6 (dest += 2) as the hw configure leaves them.
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_addcmul_load_macro(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_in2,
    const std::uint32_t dst_index_out,
    const std::uint32_t value) {
    static_assert(addcmul_uses_load_macro<ITERATIONS>, "SFPLOADMACRO form: at least 8 rows");

    constexpr std::uint32_t reg_in0 = p_sfpu::LREG0;
    constexpr std::uint32_t reg_in1 = p_sfpu::LREG1;  // in1, then value * in1
    constexpr std::uint32_t reg_in2 = p_sfpu::LREG2;
    constexpr std::uint32_t reg_out = p_sfpu::LREG3;  // loaded by the SFPLOADMACRO that only carries the store
    constexpr std::uint32_t reg_value = p_sfpu::LREG4;

    const std::uint32_t offset0 = (dst_index_in0 * 32) << 1;
    const std::uint32_t offset1 = (dst_index_in1 * 32) << 1;
    const std::uint32_t offset2 = (dst_index_in2 * 32) << 1;
    const std::uint32_t offset3 = (dst_index_out * 32) << 1;

    // Sequence bytes: bit 7 = the loaded register is VB (clear: VC), bit 6 = the result goes to LReg[16] (store:
    // the source is LReg[16]), bits 5:3 = delay, bits 2:0 = 4 + template index (store: 3 = SFPSTORE).
    constexpr std::uint32_t mul_bits = 0x80 | 0x00 | (0 << 3) | (4 + 0);
    constexpr std::uint32_t mad_bits_vc = 0x00 | (is_fp32_dest_acc_en ? 0x40 : 0x00) | (0 << 3) | (4 + 1);
    constexpr std::uint32_t mad_bits_vb = 0x80 | mad_bits_vc;
    constexpr std::uint32_t round_bits = is_fp32_dest_acc_en ? 0 : (0x00 | 0x40 | (2 << 3) | (4 + 2));

    // The store of the sfpi body: the default format on an fp32 Dest, bf16 behind the conversion on a 16-bit Dest.
    constexpr InstrModLoadStore store_mod0 =
        is_fp32_dest_acc_en ? InstrModLoadStore::DEFAULT : InstrModLoadStore::FP16B;

    // Macro 0: value * in1 in the slot after the load, result in the loaded register.
    TTI_SFPCONFIG((mul_bits << 8) | 0, 4 + 0, 1);

    // The output is in0 or in2: b is that input and a is the other one. Written without a branch on which of the
    // two it is, so that both cases share one copy of the code below.
    const bool out_is_input = dst_index_out == dst_index_in0 || dst_index_out == dst_index_in2;
    const bool b_is_in2 = dst_index_out != dst_index_in0;

    if (out_is_input) {
        const std::uint32_t mad_bits = b_is_in2 ? mad_bits_vb : mad_bits_vc;

        // Macro 1: second multiply-add in the slot after the load; fp32 Dest: store of LReg[16] two slots later;
        // 16-bit Dest: conversion two slots later, store of LReg[16] three slots later.
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | ((is_fp32_dest_acc_en ? 2 : 3) << 3) | 3;
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    } else {
        // Macro 1: second multiply-add in the slot after the load (16-bit Dest: and the conversion). No store.
        if constexpr (is_fp32_dest_acc_en) {
            TTI_SFPCONFIG((mad_bits_vc << 8) | 0, 4 + 1, 1);
        } else {
            TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits_vc << 8) | 0);
            TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (0 << 8) | round_bits);
            TTI_SFPCONFIG(0, 4 + 1, 0);
        }

        // Macro 2: store of LReg[16] in the second slot behind the load (16-bit Dest: the third).
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | ((is_fp32_dest_acc_en ? 1 : 2) << 3) | 3;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | 0);
        TTI_SFPCONFIG(0, 4 + 2, 0);
    }

    // Misc: {
    //   StoreMod0: store_mod0,
    //   UsesLoadMod0ForStore: {0,0,0,0},
    //   UnitDelayKind: {0,0,0,0}, (every unit counts cycles)
    // }
    TTI_SFPCONFIG(0x000 | store_mod0, 8, 1);

    // The template writes and the two halves of value are the four instructions between the sequence and Misc
    // writes and the first SFPLOADMACRO.

    // InstructionTemplate[0]: value * in1. The scheduled copy takes in1 in place of VB and writes it.
    TTI_SFPMUL(reg_value, 0, p_sfpu::LCONST_0, 12, 0);

    // InstructionTemplate[1]: (value * in1) * in2 + in0. The scheduled copy takes the loaded input in place of VB
    // (in2) or VC (in0), which is the register that input is loaded into.
    TTI_SFPMAD(reg_in1, reg_in2, reg_in0, 13, 0);

    if constexpr (!is_fp32_dest_acc_en) {
        // InstructionTemplate[2]: fp32 to bf16, round to nearest. The scheduled copy takes the loaded register in
        // place of VC.
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST, 0, p_sfpu::LCONST_0, 0, 14, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    }

    TT_SFPLOADI(reg_value, sfpi::SFPLOADI_MOD0_USHORT, value & 0xFFFF);
    TT_SFPLOADI(reg_value, sfpi::SFPLOADI_MOD0_UPPER, value >> 16);

    if (out_is_input) {
        const std::uint32_t offset_a = offset0 + offset2 - offset3;
        const std::uint32_t offset_b = offset3;
        const std::uint32_t reg_a = b_is_in2 ? reg_in0 : reg_in2;
        const std::uint32_t reg_b = b_is_in2 ? reg_in2 : reg_in0;

        load_replay_buf(0, 3, [offset1, offset_a, offset_b, reg_a, reg_b] {
            TT_SFPLOADMACRO((0 << 2) | (reg_in1 & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset1 | (reg_in1 >> 2));
            TT_SFPLOAD(reg_a, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_a);
            TT_SFPLOADMACRO((1 << 2) | (reg_b & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_b | (reg_b >> 2));
        });
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(0, 3, 0, 0);
        }

        // The last scheduled instruction, the store, runs in the third slot behind its SFPLOADMACRO (16-bit Dest:
        // the fourth).
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        if constexpr (!is_fp32_dest_acc_en) {
            TTI_SFPNOP;
        }
    } else {
        load_replay_buf(0, 4, [offset0, offset1, offset2, offset3] {
            TT_SFPLOADMACRO((0 << 2) | (reg_in1 & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset1 | (reg_in1 >> 2));
            TT_SFPLOAD(reg_in2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset2);
            TT_SFPLOADMACRO((1 << 2) | (reg_in0 & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset0 | (reg_in0 >> 2));
            TT_SFPLOADMACRO((2 << 2) | (reg_out & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset3 | (reg_out >> 2));
        });
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(0, 4, 0, 0);
        }

        // The last store runs in the second slot behind its SFPLOADMACRO (16-bit Dest: the third).
        TTI_SFPNOP;
        TTI_SFPNOP;
        if constexpr (!is_fp32_dest_acc_en) {
            TTI_SFPNOP;
        }
    }
}
#endif  // DISABLE_SFPLOADMACRO

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, DataFormat data_format, int ITERATIONS>
inline void calculate_addcmul(
    const std::uint32_t dst_index_in0,  // input_a
    const std::uint32_t dst_index_in1,  // input_b
    const std::uint32_t dst_index_in2,  // input_c
    const std::uint32_t dst_index_out,  // output
    const std::uint32_t value) {        // scalar value to multiply with input_b
    static_assert(
        data_format == DataFormat::Float32 || data_format == DataFormat::Float16_b || data_format == DataFormat::Bfp8_b,
        "Unsupported data format for calculate_addcmul(). Only Float32, Float16_b (BFloat16), and Bfp8_b (BFloat8B) "
        "are allowed.");
    static_assert(ITERATIONS % 2 == 0, "calculate_addcmul() processes dest rows in interleaved pairs.");

#ifndef DISABLE_SFPLOADMACRO
    if constexpr (addcmul_uses_load_macro<ITERATIONS>) {
        // With a compile-time value of 1.0 the sfpi body below has no first multiply, and with -1.0 it has the
        // negate bit of the second multiply-add in its place. Neither is value * in1 for a zero in1 (the multiply
        // adds +0.0), so these two keep the sfpi body. Every other value, known at compile time or not, is the
        // first operand of a multiply-add there as it is in the SFPLOADMACRO form.
        constexpr std::uint32_t one = 0x3F800000u;
        constexpr std::uint32_t minus_one = 0xBF800000u;
        if (!(__builtin_constant_p(value) && (value == one || value == minus_one))) {
            calculate_addcmul_load_macro<is_fp32_dest_acc_en, ITERATIONS>(
                dst_index_in0, dst_index_in1, dst_index_in2, dst_index_out, value);
            return;
        }
    }
#endif

    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    const sfpi::vFloat value_float = Converter::as_float(value);

    const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const std::uint32_t off_in2 = dst_index_in2 * dst_tile_size_sfpi;
    const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d += 2) {
        // Two independent rows (A at +0, B at +1) so the scheduler can overlap
        // their dependent MUL->MAD->round chains and hide the 2-cycle latency.
        sfpi::vFloat a_in0 = sfpi::dst_reg[off_in0];
        sfpi::vFloat a_in1 = sfpi::dst_reg[off_in1];
        sfpi::vFloat a_in2 = sfpi::dst_reg[off_in2];
        sfpi::vFloat b_in0 = sfpi::dst_reg[off_in0 + 1];
        sfpi::vFloat b_in1 = sfpi::dst_reg[off_in1 + 1];
        sfpi::vFloat b_in2 = sfpi::dst_reg[off_in2 + 1];

        // Sequence both products before both MADs so the scheduler can issue
        // MUL_a, MUL_b back-to-back (each hiding the other's latency), then
        // MAD_a, MAD_b, keeping the pipeline NOP-free.
        sfpi::vFloat a_prod = value_float * a_in1;
        sfpi::vFloat b_prod = value_float * b_in1;
        sfpi::vFloat a_res = a_prod * a_in2 + a_in0;
        sfpi::vFloat b_res = b_prod * b_in2 + b_in0;

        if constexpr (!is_fp32_dest_acc_en) {
            sfpi::dst_reg[off_out] = sfpi::convert<sfpi::vFloat16b>(a_res, sfpi::RoundMode::Nearest);
            sfpi::dst_reg[off_out + 1] = sfpi::convert<sfpi::vFloat16b>(b_res, sfpi::RoundMode::Nearest);
        } else {
            sfpi::dst_reg[off_out] = a_res;
            sfpi::dst_reg[off_out + 1] = b_res;
        }
        sfpi::dst_reg += 2;
    }
}
}  // namespace ckernel::sfpu

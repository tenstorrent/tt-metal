// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace ckernel::sfpu {

enum {
    ADD = 0,
    SUB = 1,
    MUL = 2,
    DIV = 3,
    RSUB = 4,
};  // BINOP_MODE

#ifndef DISABLE_SFPLOADMACRO
// The float kernels below as one SFPLOADMACRO per Dest row.
//
// Notation: [x] means scheduled by SFPLOADMACRO with VD=x; s is the scalar.
//
// t | Load | Simple | MAD                  | Round | Store   |
// - | ---- | ------ | -------------------- | ----- | ------- |
// 0 | [x]  |        |                      |       |         |
// 1 | ...  |        | [x] L16 = op([x], s) |       |         |
// 2 | ...  |        |                      |       |         |
// 3 | ...  |        |                      |       | [x] L16 |
//
// The MAD result is written one slot later than a simple result, so the store of LReg[16] runs two slots behind the
// MAD instruction: it reads LReg[16] in the slot in which the next row's result lands. Every row loads LREG0: the
// scheduled MAD instruction reads it in the slot in which the next row's load lands. ADDR_MOD_6 advances Dest by one
// row per SFPLOADMACRO, as dst_reg++ does.
//
// binop_with_scalar_tile_init is shared by the five ops and callers do not all run it directly before the tile call,
// so every call programs macro 0, Misc and instruction template 0 itself. Nothing is read from an earlier init. A
// kernel that keeps its own SFPLOADMACRO program across calls has to be initialised again after this one has run.
template <int BINOP_MODE, int ITERATIONS>
inline void calculate_binop_with_scalar_loadmacro(std::uint32_t param) {
    constexpr std::uint32_t x = p_sfpu::LREG0;   // the row, loaded by SFPLOADMACRO
    constexpr std::uint32_t s = p_sfpu::LREG1;   // the scalar
    constexpr std::uint32_t negate_product = 1;  // SFPMAD_MOD1_NEGATE_VA: -(VA * VB) + VC

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1},
    //   UnitDelayKind: {0}, (every unit counts cycles)
    // }
    TTI_SFPCONFIG(0x010, 8, 1);

    // Macro 0: the MAD sub-unit runs template 0 on the loaded row in the slot after the load and leaves the result
    // in LReg[16]; the store sub-unit stores LReg[16] two slots later. The loaded row takes the place of VB, except
    // for SUB, where it takes the place of VC.
    {
        constexpr std::uint32_t simple_bits = 0;
        constexpr std::uint32_t mad_bits = (BINOP_MODE == SUB ? 0x00 : 0x80) | 0x40 | (0 << 3) | 4;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // InstructionTemplate[0]: the instruction the sfpi form of the op compiles to. ADD, SUB and RSUB keep its operand
    // order. MUL has its two factors exchanged (sfpi: [x] * s), because a scheduled instruction takes VA from the
    // template and the loaded row can only stand in for VB or VC; the product does not depend on the order.
    if constexpr (BINOP_MODE == ADD) {
        TTI_SFPADD(p_sfpu::LCONST_1, x, s, 12, 0);  // 1.0 * [x] + s
    } else if constexpr (BINOP_MODE == SUB) {
        TTI_SFPADD(p_sfpu::LCONST_1, s, x, 12, negate_product);  // -(1.0 * s) + [x]
    } else if constexpr (BINOP_MODE == RSUB) {
        TTI_SFPADD(p_sfpu::LCONST_1, x, s, 12, negate_product);  // -(1.0 * [x]) + s
    } else {
        // MUL, and DIV: the host passes the inverse.
        TTI_SFPMUL(s, x, p_sfpu::LCONST_0, 12, 0);  // s * [x] + 0.0
    }

    // The scalar, loaded as sfpi loads a float it does not know at build time: the low half zero-extended, then the
    // high half.
    TT_SFPLOADI(s, sfpi::SFPLOADI_MOD0_USHORT, param & 0xFFFF);
    TT_SFPLOADI(s, sfpi::SFPLOADI_MOD0_UPPER, param >> 16);
    // With the template write and the two scalar words, this makes four SFPU instructions between the macro 0 write
    // and the first SFPLOADMACRO (seven behind the Misc write), in every call.
    TTI_SFPNOP;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (x & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, x >> 2);
    }
    // Keep the three slots behind the last SFPLOADMACRO free: its MAD instruction and its store execute there, and
    // the next call starts with SFPCONFIG writes.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif

template <bool APPROXIMATION_MODE, int BINOP_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_binop_with_scalar(std::uint32_t param) {
#ifndef DISABLE_SFPLOADMACRO
    // RSUB on a 16-bit Dest rounds the result before the store (see below) and keeps the sfpi form. So do calls of
    // one or two rows: the SFPLOADMACRO form saves four instruction slots per row and spends nine more per call.
    // DISABLE_SFPLOADMACRO keeps the sfpi form everywhere.
    if constexpr (ITERATIONS >= 3 && (BINOP_MODE != RSUB || is_fp32_dest_acc_en)) {
        calculate_binop_with_scalar_loadmacro<BINOP_MODE, ITERATIONS>(param);
        return;
    }
#endif
    const sfpi::vFloat parameter = Converter::as_float(param);

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result = 0.0f;

        if constexpr (BINOP_MODE == ADD) {
            result = val + parameter;
        } else if constexpr (BINOP_MODE == SUB) {
            result = val - parameter;
        } else if constexpr (BINOP_MODE == MUL) {
            result = val * parameter;
        } else if constexpr (BINOP_MODE == DIV) {
            // inversion is carried out on host side and passed down
            result = val * parameter;
        } else if constexpr (BINOP_MODE == RSUB) {
            result = parameter - val;

            // This correction is added for logit(x) = log(x/(1-x)) since bf16 dest stores
            // truncate fp32->bf16 by default, but torch computes rsub result in bf16 with IEEE
            // round-to-nearest-even. The resulting small error is amplified by the log operation.
            if constexpr (!is_fp32_dest_acc_en) {
                result = float32_to_bf16_rne(result);
            }
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_add(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, ADD, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_sub(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, SUB, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_mul(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, MUL, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_div(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, DIV, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_rsub(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, RSUB, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_int32(std::uint32_t scalar) {
    // out = dst + scalar. The scalar is hoisted into a vInt once; the compiler keeps it live across
    // the (unrolled) loop, so there is no per-iteration SFPMOV to re-preserve it as in the raw
    // _sfpu_load_imm32_ + TTI_SFPMOV path. `a + s` lowers to the same single SFPIADD.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a + s;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sub_int32(std::uint32_t scalar) {
    // out = dst - scalar. Scalar hoisted once (see calculate_add_int32); `a - s` lowers to the same
    // single SFPIADD (2's-complement of the scalar operand) the raw path emitted with imod 6.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a - s;
        sfpi::dst_reg++;
    }
}

// Two's-complement add/sub produces the same 32-bit result for signed and unsigned operands, so the uint32
// variants share the int32 kernels.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_uint32(std::uint32_t scalar) {
    calculate_add_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sub_uint32(std::uint32_t scalar) {
    calculate_sub_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

template <bool APPROXIMATION_MODE>
inline void mul_int32_unary_init() {}

// SFPMUL24 reads the low MUL24_OPERAND_BITS bits of each operand.
constexpr std::uint32_t MUL24_OPERAND_BITS = 23;

// dst * scalar modulo 2^32. The low 32 bits of a product are the same for signed and unsigned operands, so this
// serves both int32 and uint32.
//
// With x = (xh << 23) + xl and s = (sh << 23) + sl, the xh*sh term is a multiple of 2^46 and drops out:
//   x * s = xl*sl + ((xh*sl + xl*sh) << 23)  (mod 2^32)
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_mul_int32(std::uint32_t scalar) {
    const sfpi::vUInt s = scalar;
    const sfpi::vUInt s_high = scalar >> MUL24_OPERAND_BITS;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt x_high = x >> MUL24_OPERAND_BITS;
        sfpi::vInt cross = sfpi::fractional_mul(x, s_high);
        sfpi::vInt hi = sfpi::fractional_mul(x, s, sfpi::FractionalHalf::High);
        cross += sfpi::fractional_mul(x_high, s);
        sfpi::vInt lo = sfpi::fractional_mul(x, s);
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = lo + ((hi + cross) << MUL24_OPERAND_BITS);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_mul_uint32(std::uint32_t scalar) {
    calculate_mul_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

}  // namespace ckernel::sfpu

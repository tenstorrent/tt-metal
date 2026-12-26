// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "ckernel_sfpu_load_macro.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Compile-time format classification for the typecast datapath. In the SFPU register file a
// float loads to fp32 and an int loads to sign-magnitude int32, so the conversion sequence is
// picked from these classes, not from individual formats.
template <DataFormat FMT>
inline constexpr bool _typecast_is_fp16_() {
    return FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b;
}

template <DataFormat FMT>
inline constexpr bool _typecast_is_float_() {
    return _typecast_is_fp16_<FMT>() || FMT == DataFormat::Float32 || FMT == DataFormat::Tf32;
}

template <DataFormat FMT>
inline constexpr bool _typecast_is_int8_() {
    return FMT == DataFormat::UInt8 || FMT == DataFormat::Int8;
}

template <DataFormat FMT>
inline constexpr bool _typecast_is_unsigned_int_() {
    return FMT == DataFormat::UInt8 || FMT == DataFormat::UInt16;
}

// Compile-time sfpmem mode selectors matching _typecast_load_ / _typecast_store_ so the
// SFPLOADMACRO fast path uses the exact same Dest encodings as the SFPI fallback.
template <DataFormat FMT, bool EN_32BIT_DEST>
inline constexpr std::uint32_t _typecast_load_sfpmem_() {
    if constexpr (EN_32BIT_DEST && FMT == DataFormat::Float16_b) {
        return p_sfpu::sfpmem::FP32;
    } else if constexpr (FMT == DataFormat::Float16) {
        return p_sfpu::sfpmem::FP16A;
    } else if constexpr (FMT == DataFormat::Float16_b) {
        return p_sfpu::sfpmem::FP16B;
    } else if constexpr (FMT == DataFormat::Float32 || FMT == DataFormat::Tf32) {
        return p_sfpu::sfpmem::FP32;
    } else if constexpr (FMT == DataFormat::Int32) {
        return p_sfpu::sfpmem::INT32;
    } else if constexpr (FMT == DataFormat::Int16) {
        return p_sfpu::sfpmem::SMAG16;
    } else if constexpr (FMT == DataFormat::Int8) {
        return p_sfpu::sfpmem::SMAG8;
    } else if constexpr (FMT == DataFormat::UInt16) {
        return p_sfpu::sfpmem::UINT16;
    } else if constexpr (FMT == DataFormat::UInt8) {
        return p_sfpu::sfpmem::UINT8;
    } else {
        return p_sfpu::sfpmem::DEFAULT;
    }
}

template <DataFormat FMT, bool EN_32BIT_DEST>
inline constexpr std::uint32_t _typecast_store_sfpmem_() {
    if constexpr (EN_32BIT_DEST && FMT == DataFormat::Float16_b) {
        return p_sfpu::sfpmem::FP32;
    } else if constexpr (FMT == DataFormat::Float16) {
        return p_sfpu::sfpmem::FP16A;
    } else if constexpr (FMT == DataFormat::Float16_b) {
        return p_sfpu::sfpmem::FP16B;
    } else if constexpr (FMT == DataFormat::Float32 || FMT == DataFormat::Tf32) {
        return p_sfpu::sfpmem::FP32;
    } else if constexpr (FMT == DataFormat::Int32) {
        return p_sfpu::sfpmem::INT32;
    } else if constexpr (EN_32BIT_DEST && (FMT == DataFormat::Int8 || FMT == DataFormat::UInt8)) {
        return p_sfpu::sfpmem::INT32;
    } else if constexpr (FMT == DataFormat::Int16) {
        return p_sfpu::sfpmem::SMAG16;
    } else if constexpr (FMT == DataFormat::Int8) {
        return p_sfpu::sfpmem::SMAG8;
    } else if constexpr (FMT == DataFormat::UInt16) {
        return p_sfpu::sfpmem::UINT16;
    } else if constexpr (FMT == DataFormat::UInt8) {
        return p_sfpu::sfpmem::UINT8;
    } else {
        return p_sfpu::sfpmem::DEFAULT;
    }
}

#ifndef DISABLE_SFPLOADMACRO
enum class TypecastMacroKind {
    None,        // SFPI fallback (Float32/Tf32 -> Int32: |x| < 32767.5 branch)
    Pipe1Cycle,  // 1 cycle/row: Load + optional Simple + optional Round + Store
    Pipe2Cycle,  // 2 cycles/row: Load + Macro Simple + Thread Simple + optional Round + Store
    Pipe3Cycle,  // 3 cycles/row: Load + Macro Simple + 2x Thread Simple + Round + Store
};

enum class TypecastSimpleOp {
    None,
    CastSm32ToFp32,
    CastFp32ToSm32,
    CastSm32To2sc,
    Cast2scToSm32,
    ReluFp32,
};

enum class TypecastRoundOp {
    None,
    Fp32ToFp16a,
    Fp32ToFp16b,
    Fp32ToInt8,
    Fp32ToUInt8,
    Fp32ToInt16,
    Fp32ToUInt16,
    Int32ToInt8,
    Int32ToUInt8,
};

struct TypecastMacroPlan {
    TypecastMacroKind kind;
    std::uint32_t load_sfpmem;
    std::uint32_t store_sfpmem;
    TypecastSimpleOp macro_simple;
    TypecastSimpleOp thread_simple1;
    TypecastSimpleOp thread_simple2;
    TypecastRoundOp macro_round;
};

template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST>
inline constexpr TypecastMacroPlan _typecast_macro_plan_() {
    constexpr std::uint32_t load_mode = _typecast_load_sfpmem_<SRC_FMT, EN_32BIT_DEST>();
    constexpr std::uint32_t store_mode = _typecast_store_sfpmem_<DST_FMT, EN_32BIT_DEST>();
    constexpr bool src_float = _typecast_is_float_<SRC_FMT>();
    constexpr bool dst_float = _typecast_is_float_<DST_FMT>();
    constexpr TypecastRoundOp fp16_round = (DST_FMT == DataFormat::Float16)     ? TypecastRoundOp::Fp32ToFp16a
                                           : (DST_FMT == DataFormat::Float16_b) ? TypecastRoundOp::Fp32ToFp16b
                                                                                : TypecastRoundOp::None;

    if constexpr (src_float && dst_float) {
        return {
            TypecastMacroKind::Pipe1Cycle,
            load_mode,
            store_mode,
            TypecastSimpleOp::None,
            TypecastSimpleOp::None,
            TypecastSimpleOp::None,
            fp16_round};
    } else if constexpr (src_float && !dst_float) {
        if constexpr (DST_FMT == DataFormat::Int8) {
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastRoundOp::Fp32ToInt8};
        } else if constexpr (DST_FMT == DataFormat::UInt8) {
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::ReluFp32,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastRoundOp::Fp32ToUInt8};
        } else if constexpr (DST_FMT == DataFormat::Int16) {
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastRoundOp::Fp32ToInt16};
        } else if constexpr (DST_FMT == DataFormat::UInt16) {
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::ReluFp32,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastRoundOp::Fp32ToUInt16};
        } else if constexpr (DST_FMT == DataFormat::Int32) {
            if constexpr (SRC_FMT == DataFormat::Float16_b) {
                return {
                    TypecastMacroKind::Pipe2Cycle,
                    load_mode,
                    store_mode,
                    TypecastSimpleOp::CastFp32ToSm32,
                    TypecastSimpleOp::CastSm32To2sc,
                    TypecastSimpleOp::None,
                    TypecastRoundOp::None};
            } else {
                // Float32/Tf32 -> Int32 branches on |x| < 32767.5; stay on the SFPI loop.
                return {
                    TypecastMacroKind::None,
                    load_mode,
                    store_mode,
                    TypecastSimpleOp::None,
                    TypecastSimpleOp::None,
                    TypecastSimpleOp::None,
                    TypecastRoundOp::None};
            }
        } else {
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::CastFp32ToSm32,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastRoundOp::None};
        }
    } else if constexpr (!src_float && dst_float) {
        if constexpr (SRC_FMT == DataFormat::Int32) {
            return {
                TypecastMacroKind::Pipe2Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::Cast2scToSm32,
                TypecastSimpleOp::CastSm32ToFp32,
                TypecastSimpleOp::None,
                fp16_round};
        } else {
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                TypecastSimpleOp::CastSm32ToFp32,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                fp16_round};
        }
    } else {
        constexpr bool needs_clamp = _typecast_is_unsigned_int_<DST_FMT>() && !_typecast_is_unsigned_int_<SRC_FMT>();
        if constexpr (needs_clamp) {
            // Signed int -> unsigned int: cast to fp32, ReLU negatives to 0, then RNE-saturate to
            // the unsigned target. Exact for all Int16/Int8 inputs (<= 2^15 << 2^24) and matches
            // UInt16/UInt8 saturation for Int32.
            constexpr TypecastRoundOp unsigned_round =
                (DST_FMT == DataFormat::UInt8) ? TypecastRoundOp::Fp32ToUInt8 : TypecastRoundOp::Fp32ToUInt16;
            if constexpr (SRC_FMT == DataFormat::Int32) {
                return {
                    TypecastMacroKind::Pipe3Cycle,
                    load_mode,
                    store_mode,
                    TypecastSimpleOp::Cast2scToSm32,
                    TypecastSimpleOp::CastSm32ToFp32,
                    TypecastSimpleOp::ReluFp32,
                    unsigned_round};
            } else {
                return {
                    TypecastMacroKind::Pipe2Cycle,
                    load_mode,
                    store_mode,
                    TypecastSimpleOp::CastSm32ToFp32,
                    TypecastSimpleOp::ReluFp32,
                    TypecastSimpleOp::None,
                    unsigned_round};
            }
        } else if constexpr (DST_FMT == DataFormat::Int32) {
            constexpr TypecastSimpleOp simple_op =
                (SRC_FMT == DataFormat::Int32) ? TypecastSimpleOp::None : TypecastSimpleOp::CastSm32To2sc;
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                simple_op,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                TypecastRoundOp::None};
        } else {
            constexpr TypecastSimpleOp simple_op =
                (SRC_FMT == DataFormat::Int32) ? TypecastSimpleOp::Cast2scToSm32 : TypecastSimpleOp::None;
            constexpr TypecastRoundOp int8_round = (DST_FMT == DataFormat::UInt8)  ? TypecastRoundOp::Int32ToUInt8
                                                   : (DST_FMT == DataFormat::Int8) ? TypecastRoundOp::Int32ToInt8
                                                                                   : TypecastRoundOp::None;
            return {
                TypecastMacroKind::Pipe1Cycle,
                load_mode,
                store_mode,
                simple_op,
                TypecastSimpleOp::None,
                TypecastSimpleOp::None,
                int8_round};
        }
    }
}

template <TypecastSimpleOp OP, std::uint32_t CAPTURE_REG>
inline void _typecast_capture_simple_() {
    if constexpr (OP == TypecastSimpleOp::CastSm32ToFp32) {
        TTI_SFPCAST(0, CAPTURE_REG, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    } else if constexpr (OP == TypecastSimpleOp::CastFp32ToSm32) {
        TTI_SFPCAST(0, CAPTURE_REG, sfpi::SFPCAST_MOD1_FP32_TO_SM32_RNE);
    } else if constexpr (OP == TypecastSimpleOp::CastSm32To2sc) {
        TTI_SFPCAST(0, CAPTURE_REG, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
    } else if constexpr (OP == TypecastSimpleOp::Cast2scToSm32) {
        TTI_SFPCAST(0, CAPTURE_REG, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
    } else if constexpr (OP == TypecastSimpleOp::ReluFp32) {
        TTI_SFPNONLINEAR(0, CAPTURE_REG, p_sfpnonlinear::RELU_MODE);
    }
}

template <TypecastRoundOp OP, std::uint32_t CAPTURE_REG>
inline void _typecast_capture_round_() {
    constexpr std::uint32_t rnd = p_sfpu::sfp_stochrnd_rnd_mod::NearEven;
    if constexpr (OP == TypecastRoundOp::Fp32ToFp16a) {
        TTI_SFP_STOCH_RND(rnd, 0, p_sfpu::LCONST_0, 0, CAPTURE_REG, p_sfpu::sfp_stochrnd_mod::FP32_TO_FP16A);
    } else if constexpr (OP == TypecastRoundOp::Fp32ToFp16b) {
        TTI_SFP_STOCH_RND(rnd, 0, p_sfpu::LCONST_0, 0, CAPTURE_REG, p_sfpu::sfp_stochrnd_mod::FP32_TO_FP16B);
    } else if constexpr (OP == TypecastRoundOp::Fp32ToInt8) {
        TTI_SFP_STOCH_RND(rnd, 0, p_sfpu::LCONST_0, 0, CAPTURE_REG, p_sfpu::sfp_stochrnd_mod::FP32_TO_INT8);
    } else if constexpr (OP == TypecastRoundOp::Fp32ToUInt8) {
        TTI_SFP_STOCH_RND(rnd, 0, p_sfpu::LCONST_0, 0, CAPTURE_REG, p_sfpu::sfp_stochrnd_mod::FP32_TO_UINT8);
    } else if constexpr (OP == TypecastRoundOp::Fp32ToInt16) {
        TTI_SFP_STOCH_RND(rnd, 0, p_sfpu::LCONST_0, 0, CAPTURE_REG, p_sfpu::sfp_stochrnd_mod::FP32_TO_INT16);
    } else if constexpr (OP == TypecastRoundOp::Fp32ToUInt16) {
        TTI_SFP_STOCH_RND(rnd, 0, p_sfpu::LCONST_0, 0, CAPTURE_REG, p_sfpu::sfp_stochrnd_mod::FP32_TO_UINT16);
    } else if constexpr (OP == TypecastRoundOp::Int32ToInt8) {
        TTI_SFP_STOCH_RND(
            rnd, 0, 0, 0, CAPTURE_REG, sfpi::SFPSTOCHRND_MOD1_IMM8 | p_sfpu::sfp_stochrnd_mod::INT32_TO_INT8);
    } else if constexpr (OP == TypecastRoundOp::Int32ToUInt8) {
        TTI_SFP_STOCH_RND(
            rnd, 0, 0, 0, CAPTURE_REG, sfpi::SFPSTOCHRND_MOD1_IMM8 | p_sfpu::sfp_stochrnd_mod::INT32_TO_UINT8);
    }
}

template <TypecastSimpleOp OP>
inline void _typecast_emit_simple_(const std::uint32_t lreg) {
    if constexpr (OP == TypecastSimpleOp::CastSm32ToFp32) {
        TT_SFPCAST(lreg, lreg, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    } else if constexpr (OP == TypecastSimpleOp::CastFp32ToSm32) {
        TT_SFPCAST(lreg, lreg, sfpi::SFPCAST_MOD1_FP32_TO_SM32_RNE);
    } else if constexpr (OP == TypecastSimpleOp::CastSm32To2sc) {
        TT_SFPCAST(lreg, lreg, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
    } else if constexpr (OP == TypecastSimpleOp::Cast2scToSm32) {
        TT_SFPCAST(lreg, lreg, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
    } else if constexpr (OP == TypecastSimpleOp::ReluFp32) {
        TT_SFPNONLINEAR(lreg, lreg, p_sfpnonlinear::RELU_MODE);
    }
}

template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST>
inline void _init_typecast_loadmacro_() {
    constexpr TypecastMacroPlan plan = _typecast_macro_plan_<SRC_FMT, DST_FMT, EN_32BIT_DEST>();
    if constexpr (plan.kind == TypecastMacroKind::None) {
        return;
    }

    constexpr bool has_simple = (plan.macro_simple != TypecastSimpleOp::None);
    constexpr bool has_round = (plan.macro_round != TypecastRoundOp::None);

    // Capture templates into INSTR4 (Simple, or Round if there is no Simple) and INSTR5 (Round when both exist).
    if constexpr (has_simple) {
        _typecast_capture_simple_<plan.macro_simple, p_sfpu::MACRO_CAPTURE_INSTR4>();
        if constexpr (has_round) {
            _typecast_capture_round_<plan.macro_round, p_sfpu::MACRO_CAPTURE_INSTR5>();
        }
    } else if constexpr (has_round) {
        _typecast_capture_round_<plan.macro_round, p_sfpu::MACRO_CAPTURE_INSTR4>();
    }

    std::uint32_t simple_bits = 0;
    std::uint32_t round_bits = 0;
    std::uint32_t store_bits = 0;

    if constexpr (plan.kind == TypecastMacroKind::Pipe1Cycle) {
        if constexpr (!has_simple && !has_round) {
            // Load -> Store directly from VD (delay 0).
            store_bits = loadmacro_slot(0, 0, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
        } else if constexpr (has_simple && !has_round) {
            // Load -> Simple (delay 0, -> STG) -> Store (delay 1, <- STG).
            simple_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 0, 4);
            store_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 1, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
        } else if constexpr (!has_simple && has_round) {
            // Load -> Round (delay 0, -> STG) -> Store (delay 1, <- STG).
            round_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 0, 4);
            store_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 1, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
        } else {
            // Load -> Simple (delay 0, -> VD) -> Round (delay 1, -> STG) -> Store (delay 2, <- STG).
            simple_bits = loadmacro_slot(0, 0, 4);
            round_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 1, 5);
            store_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 2, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
        }
    } else if constexpr (plan.kind == TypecastMacroKind::Pipe2Cycle) {
        // One load every 2 cycles. Even cycles run Load, Macro Simple (delay 1), and Macro Round/Store (delay 3);
        // odd cycles run Thread Simple1 (at t+3) and, when has_round, Macro Store (delay 4, at t+5).
        simple_bits = loadmacro_slot(0, 1, 4);
        if constexpr (has_round) {
            round_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 3, 5);
            store_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 4, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
        } else {
            store_bits = loadmacro_slot(0, 3, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
        }
    } else if constexpr (plan.kind == TypecastMacroKind::Pipe3Cycle) {
        // One load every 3 cycles: Macro Simple (delay 2, at t+3), Thread Simple1 (t+4), Thread Simple2 (t+5),
        // Macro Round (delay 5, at t+6 -> STG), Macro Store (delay 6, at t+7 <- STG).
        simple_bits = loadmacro_slot(0, 2, 4);
        round_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 5, 5);
        store_bits = loadmacro_slot(LOADMACRO_SLOT_STG, 6, LOADMACRO_SLOT_SFPSTORE_TEMPLATE);
    }

    TT_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, simple_bits);
    TT_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPNOP(0, 0, 0);  // TEN-4605: separate SFPLOADI(LREG0) from SFPCONFIG reading LREG0
    TTI_SFPCONFIG(0, p_sfpconfig::MACRO_SEQ0, 0);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG

    // [3:0] StoreMod0 = output sfpmem mode. [4] = 0 so seq 0 uses StoreMod0 rather than load_sfpmem.
    // [8] = 1: WaitForElapsedInstructions on seq 0.
    constexpr std::uint32_t macro_ctrl = (plan.store_sfpmem & 0xFu) | (0x1u << 8);
    TTI_SFPCONFIG(macro_ctrl, p_sfpconfig::MACRO_CTRL, 1);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG
}
#endif

/**
 * @brief Program the address mode the typecast op walks Dest with (untemplated fallback).
 *
 * Sets ADDR_MOD_6 to post-increment Dest by one SFPU pass (Quasar writes SFP_ROWS = 2 rows per
 * pass), so the per-pass store advances Dest and the execute loop needs no separate increment.
 *
 * @note Prefer @ref init_typecast<SRC_FMT, DST_FMT, EN_32BIT_DEST> so SFPLOADMACRO sequences are
 *       also programmed for the active format pair.
 */
inline void init_typecast() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
    // Largest |x| whose nearest-even result still fits the int16 convert, which saturates at 32767.
    // 32768 stays on SFPCAST. Loaded once: the immediate does not fit one SFPLOADI.
    // Float16_b does not read it.
    sfpi::vConstFloatPrgm0 = 32767.5f;
}

/**
 * @brief Program ADDR_MOD_6, constants, and SFPLOADMACRO sequence for a typecast format pair.
 *
 * @tparam SRC_FMT: Source data format (the format currently in Dest).
 * @tparam DST_FMT: Destination data format to convert each element to.
 * @tparam EN_32BIT_DEST: Set when Dest is in 32-bit mode.
 * @note Call before @ref calculate_typecast with the matching template parameters.
 */
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST>
inline void init_typecast() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
    if constexpr (_typecast_is_float_<SRC_FMT>() && SRC_FMT != DataFormat::Float16_b && DST_FMT == DataFormat::Int32) {
        // Largest |x| whose nearest-even result still fits the int16 convert, which saturates at 32767.
        // 32768 stays on SFPCAST. Loaded once: the immediate does not fit one SFPLOADI.
        sfpi::vConstFloatPrgm0 = 32767.5f;
    }
#ifndef DISABLE_SFPLOADMACRO
    _init_typecast_loadmacro_<SRC_FMT, DST_FMT, EN_32BIT_DEST>();
#endif
}

// Load one SFPU pass worth of rows from Dest as VTYPE (vFloat for floats, vSMag/vInt for ints —
// ints load as sign-magnitude int32, and unsigned sources zero-extend so the sign-mag view stays
// non-negative). Native Int32 is two's complement in Dest (unpack-to-dest copies the L1 bits), so
// it is cast to sign-magnitude on the way in.
// A bf16 source in a 32-bit Dest came through SrcA (operand_fits_unpack_to_dest is false for it), so Dest holds
// it as a full fp32: load it as fp32, mirroring the store. The bf16 load mode reads wrong values from a 32-bit
// Dest past its first tile. Float16 is not handled: it is being deprecated.
template <typename VTYPE, DataFormat FMT, bool EN_32BIT_DEST>
inline VTYPE _typecast_load_() {
    if constexpr (EN_32BIT_DEST && FMT == DataFormat::Float16_b) {
        return sfpi::as<VTYPE>(sfpi::vFloat(sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>()));
    } else if constexpr (
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
        FMT == DataFormat::Tf32) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Float16 ? sfpi::DataLayout::F16a
                                    : FMT == DataFormat::Float16_b ? sfpi::DataLayout::F16b
                                    : FMT == DataFormat::Float32 || FMT == DataFormat::Tf32
                                    ? sfpi::DataLayout::F32 : sfpi::DataLayout::None;
        return sfpi::as<VTYPE>(sfpi::vFloat(sfpi::dst_reg[0].mode<layout>()));
    } else if constexpr (FMT == DataFormat::Int32) {
        const sfpi::vInt value = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        return sfpi::as<VTYPE>(sfpi::convert<sfpi::vSMag>(value));
    } else if constexpr (FMT == DataFormat::Int16 || FMT == DataFormat::Int8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Int16 ? sfpi::DataLayout::SM16 : sfpi::DataLayout::SM8;
        return sfpi::as<VTYPE>(sfpi::vSMag(sfpi::dst_reg[0].mode<layout>()));
    } else if constexpr (FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::UInt16 ? sfpi::DataLayout::U16
                                    : FMT == DataFormat::UInt8 ? sfpi::DataLayout::U8
                                    : sfpi::DataLayout::None;
        return sfpi::as<VTYPE>(sfpi::vUInt(sfpi::dst_reg[0].mode<layout>()));
    } else {
        // No dedicated SFPU mode (fp8, MX block formats, 4-bit ints): fall back to the implied/
        // default register-file format. Matches the runtime overload's default case.
        return sfpi::as<VTYPE>(sfpi::vFloat(sfpi::dst_reg[0].mode<sfpi::DataLayout::FSrcB>()));
    }
}

// ADDR_MOD_6 post-increments Dest by one SFPU pass (SFP_ROWS), so the store both writes the result
// and advances to the next pair of rows — replacing the per-iteration _incr_counters_. Requires
// init_typecast to have programmed ADDR_MOD_6. An Int32 result arrives sign-magnitude and is stored
// as two's complement, the native Int32 Dest/L1 encoding.
// In a 32-bit Dest an 8-bit result is stored as a whole word, sign-magnitude for Int8, because the
// packer reads it as Int32 and narrows it to the L1 format.
// A 32-bit Dest holds fp32 for the packer, so a bf16 result (already rounded to bf16) is stored as
// fp32 there: the bf16 store mode writes wrong values into a 32-bit Dest past its first tile.
template <DataFormat FMT, bool EN_32BIT_DEST, typename TYPE>
inline void _typecast_store_(TYPE value) {
    if constexpr (EN_32BIT_DEST && FMT == DataFormat::Float16_b) {
        sfpi::dst_reg[0].mode<sfpi::DataLayout::F32>(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(value);
    } else if constexpr (
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
        FMT == DataFormat::Tf32) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Float16 ? sfpi::DataLayout::F16a
                                    : FMT == DataFormat::Float16_b ? sfpi::DataLayout::F16b
                                    : FMT == DataFormat::Float32 || FMT == DataFormat::Tf32
                                    ? sfpi::DataLayout::F32 : sfpi::DataLayout::None;
        sfpi::dst_reg[0].mode<layout>(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(value);
    } else if constexpr (FMT == DataFormat::Int32) {
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) =
            sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(value));
    } else if constexpr (EN_32BIT_DEST && (FMT == DataFormat::Int8 || FMT == DataFormat::UInt8)) {
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_6) = sfpi::as<sfpi::vInt>(value);
    } else if constexpr (FMT == DataFormat::Int16 || FMT == DataFormat::Int8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::Int16 ? sfpi::DataLayout::SM16 : sfpi::DataLayout::SM8;
        sfpi::dst_reg[0].mode<layout>(ADDR_MOD_6) = sfpi::as<sfpi::vSMag>(value);
    } else if constexpr (FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8) {
        constexpr sfpi::DataLayout layout = FMT == DataFormat::UInt16  ? sfpi::DataLayout::U16
                                    : FMT == DataFormat::UInt8 ? sfpi::DataLayout::U8
                                    : sfpi::DataLayout::None;
        sfpi::dst_reg[0].mode<layout>(ADDR_MOD_6) = sfpi::as<sfpi::vUInt>(value);
    } else {
        // No dedicated SFPU mode (fp8, MX block formats, 4-bit ints): fall back to the implied/
        // default register-file format. Matches the runtime overload's default case.
        sfpi::dst_reg[0].mode<sfpi::DataLayout::FSrcB>(ADDR_MOD_6) = sfpi::as<sfpi::vFloat>(value);
    }
}

// fp32 -> fp16 narrow, picking the fp16a/fp16b variant from the destination format. Round-nearest-
// even matches the validated TTI encoding (the immediate-descale path is int-only and unused here).
template <DataFormat DST_FMT>
inline sfpi::vFloat _typecast_narrow_to_fp16_(sfpi::vFloat value) {
    using fp16_t = std::conditional_t<DST_FMT == DataFormat::Float16, sfpi::vFloat16a, sfpi::vFloat16b>;
    return sfpi::convert<fp16_t>(value, sfpi::RoundMode::NearestEven);
}

// sign-mag int32 -> 8-bit int round-and-narrow (the proven INT32_TO_(U)INT8 path), picking the
// unsigned/signed variant from the destination format. Round-nearest-even matches the TTI baseline.
template <DataFormat DST_FMT>
inline auto _typecast_narrow_to_int8_(sfpi::vInt value) {
    if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
        return sfpi::int32_to_uint8(value, 0u, sfpi::RoundMode::NearestEven);
    } else {
        return sfpi::int32_to_int8(value, 0u, sfpi::RoundMode::NearestEven);
    }
}

// Convert one SFPU pass worth of rows from SRC_FMT to DST_FMT. The (src,dst) classes pick the
// sequence (load to fp32 for floats, to sign-mag int32 for ints; store sfpmem mode sets the output):
//   float->float : narrow via convert<fp16> (-> fp16), else store the loaded fp32 as-is.
//   float->int   : one SFP_STOCH_RND to the narrow int (it rounds the full float and saturates).
//                  Int32 has no such mode. Below 32767.5, SFPCAST keeps only 8 fraction bits, so
//                  that range uses the int16 convert. From 32767.5 up a float32 has no finer bit.
//                  Float16_b already has only those 8 bits, so it stays on SFPCAST.
//   int->float   : convert<vFloat> int32 -> fp32, then narrow via convert<fp16> for an fp16 dst.
//   int->int     : unsigned destinations clamp negatives to 0, then narrow to 8-bit if needed.
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST>
inline void _calculate_typecast_arith_sfp_rows_() {
    constexpr bool src_float = _typecast_is_float_<SRC_FMT>();
    constexpr bool dst_float = _typecast_is_float_<DST_FMT>();

    if constexpr (src_float && dst_float) {
        sfpi::vFloat value = _typecast_load_<sfpi::vFloat, SRC_FMT, EN_32BIT_DEST>();
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            value = _typecast_narrow_to_fp16_<DST_FMT>(value);
        }
        _typecast_store_<DST_FMT, EN_32BIT_DEST>(value);
    } else if constexpr (src_float && !dst_float) {
        // Narrow modes round the whole float and saturate. Unsigned modes drop the sign, so the ReLU stays.
        sfpi::vFloat value = _typecast_load_<sfpi::vFloat, SRC_FMT, EN_32BIT_DEST>();

        if constexpr (_typecast_is_unsigned_int_<DST_FMT>()) {
            value = sfpi::rectified_linear_unit(value);
        }

        if constexpr (DST_FMT == DataFormat::Int8) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vSMag8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt8) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vUInt8>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int16) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::UInt16) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(sfpi::convert<sfpi::vUInt16>(value, sfpi::RoundMode::NearestEven));
        } else if constexpr (DST_FMT == DataFormat::Int32) {
            // Float16_b (and MX, routed as Float16_b) has at most 8 significant bits, so the int16
            // convert cannot change a non-NaN result. Keep the single SFPCAST. This holds in a 32-bit
            // Dest too, where the value is loaded as fp32 but its low mantissa bits are zero.
            if constexpr (SRC_FMT == DataFormat::Float16_b) {
                _typecast_store_<DST_FMT, EN_32BIT_DEST>(
                    sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven));
            } else {
                // Only |x| < 32767.5 can have a fraction bit finer than 1/256, and that is the range
                // mode 7 covers. 32767.5 itself rounds to 32768, which mode 7 cannot hold.
                sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
                v_if(sfpi::abs(value) < sfpi::vConstFloatPrgm0) {
                    int_value =
                        sfpi::as<sfpi::vSMag>(sfpi::convert<sfpi::vSMag16>(value, sfpi::RoundMode::NearestEven));
                }
                v_endif
                _typecast_store_<DST_FMT, EN_32BIT_DEST>(int_value);
            }
        } else {
            sfpi::vSMag int_value = sfpi::convert<sfpi::vSMag>(value, sfpi::RoundMode::NearestEven);
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(int_value);
        }
    } else if constexpr (!src_float && dst_float) {
        sfpi::vSMag int_value = _typecast_load_<sfpi::vSMag, SRC_FMT, EN_32BIT_DEST>();
        sfpi::vFloat float_value = sfpi::convert<sfpi::vFloat>(int_value, sfpi::RoundMode::NearestEven);
        if constexpr (_typecast_is_fp16_<DST_FMT>()) {
            float_value = _typecast_narrow_to_fp16_<DST_FMT>(float_value);
        }
        _typecast_store_<DST_FMT, EN_32BIT_DEST>(float_value);
    } else {
        // 8-bit dst rounds-and-narrows; a 16-bit dst is narrowed by the store sfpmem mode.
        // int32_to_uint8 and the unsigned store drop the sign. Clamp first, as the float path ReLUs.
        sfpi::vInt value = _typecast_load_<sfpi::vInt, SRC_FMT, EN_32BIT_DEST>();
        if constexpr (_typecast_is_unsigned_int_<DST_FMT>() && !_typecast_is_unsigned_int_<SRC_FMT>()) {
            v_if(value < 0) { value = 0; }
            v_endif
        }
        if constexpr (_typecast_is_int8_<DST_FMT>()) {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(_typecast_narrow_to_int8_<DST_FMT>(value));
        } else {
            _typecast_store_<DST_FMT, EN_32BIT_DEST>(value);
        }
    }
}

#ifndef DISABLE_SFPLOADMACRO
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST, int ITERATIONS>
inline void _calculate_typecast_loadmacro_() {
    constexpr TypecastMacroPlan plan = _typecast_macro_plan_<SRC_FMT, DST_FMT, EN_32BIT_DEST>();
    constexpr bool has_simple = (plan.macro_simple != TypecastSimpleOp::None);
    constexpr bool has_round = (plan.macro_round != TypecastRoundOp::None);

    if constexpr (plan.kind == TypecastMacroKind::Pipe1Cycle) {
        constexpr int drain_nops = (has_simple && has_round) ? 3 : (has_simple || has_round) ? 2 : 1;
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TT_SFPLOADMACRO(0, d & 3, plan.load_sfpmem, ADDR_MOD_6, 0, 0, 0);
        }
#pragma GCC unroll 4
        for (int n = 0; n < drain_nops; n++) {
            TTI_SFPNOP(0, 0, 0);
        }
    } else if constexpr (plan.kind == TypecastMacroKind::Pipe2Cycle) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TT_SFPLOADMACRO(0, d & 3, plan.load_sfpmem, ADDR_MOD_6, 0, 0, 0);
            if (d > 0) {
                _typecast_emit_simple_<plan.thread_simple1>((d - 1) & 3);
            } else {
                TTI_SFPNOP(0, 0, 0);
            }
        }
        TTI_SFPNOP(0, 0, 0);
        _typecast_emit_simple_<plan.thread_simple1>((ITERATIONS - 1) & 3);
        TTI_SFPNOP(0, 0, 0);
        if constexpr (has_round) {
            TTI_SFPNOP(0, 0, 0);
        }
    } else if constexpr (plan.kind == TypecastMacroKind::Pipe3Cycle) {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TT_SFPLOADMACRO(0, d & 3, plan.load_sfpmem, ADDR_MOD_6, 0, 0, 0);
            if (d > 0) {
                _typecast_emit_simple_<plan.thread_simple1>((d - 1) & 3);
                _typecast_emit_simple_<plan.thread_simple2>((d - 1) & 3);
            } else {
                TTI_SFPNOP(0, 0, 0);
                TTI_SFPNOP(0, 0, 0);
            }
        }
        TTI_SFPNOP(0, 0, 0);
        _typecast_emit_simple_<plan.thread_simple1>((ITERATIONS - 1) & 3);
        _typecast_emit_simple_<plan.thread_simple2>((ITERATIONS - 1) & 3);
        TTI_SFPNOP(0, 0, 0);
        TTI_SFPNOP(0, 0, 0);
    }
}
#endif

/**
 * @brief Cast a Dest tile in place from SRC_FMT to DST_FMT, element by element.
 *
 * Each loop pass converts one SFPU pass worth of rows (SFP_ROWS) and stores the result back to
 * Dest through ADDR_MOD_6, which advances the Dest pointer — so no explicit increment is emitted.
 * MX / block-float typecasts are a pure unpack/pack gasket conversion (a datacopy) and never reach
 * this op; instantiating it with an MX endpoint is unsupported by design.
 *
 * @tparam SRC_FMT: Source data format (the format currently in Dest).
 * @tparam DST_FMT: Destination data format to convert each element to.
 * @tparam EN_32BIT_DEST: Set when Dest is in 32-bit mode. A bf16 source is then loaded as fp32, and a bf16
 *         result is stored as fp32 and an 8-bit result as a whole 32-bit word.
 * @tparam ITERATIONS: Number of SFPU passes (each covers SFP_ROWS rows) needed to span the tile.
 * @note Call @ref init_typecast<SRC_FMT, DST_FMT, EN_32BIT_DEST> first to program ADDR_MOD_6 and
 *       the SFPLOADMACRO sequence for this format pair.
 */
template <DataFormat SRC_FMT, DataFormat DST_FMT, bool EN_32BIT_DEST, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_typecast() {
#ifndef DISABLE_SFPLOADMACRO
    if constexpr (_typecast_macro_plan_<SRC_FMT, DST_FMT, EN_32BIT_DEST>().kind != TypecastMacroKind::None) {
        _calculate_typecast_loadmacro_<SRC_FMT, DST_FMT, EN_32BIT_DEST, ITERATIONS>();
        return;
    }
#endif
    if constexpr (SRC_FMT == DataFormat::UInt16 && DST_FMT == DataFormat::Float32) {
        // UInt16 in a 32-bit Dest word: load the low 16 bits zero-extended and store fp32.
        _calculate_typecast_uint16_to_fp32_<ITERATIONS>();
        return;
    }
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_typecast_arith_sfp_rows_<SRC_FMT, DST_FMT, EN_32BIT_DEST>();
    }
}

}  // namespace sfpu
}  // namespace ckernel

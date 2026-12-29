// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_log.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

sfpi_inline sfpi::vFloat calculate_sfpu_binary_power(sfpi::vFloat base, sfpi::vFloat pow) {
    sfpi::vFloat original_base = base;

    // Check for integer power
    sfpi::vSMag16 pow_smag = sfpi::convert<sfpi::vSMag16>(
        pow, sfpi::RoundMode::Nearest);  // int16 should be plenty, since large powers will approach 0/Inf
    sfpi::vFloat pow_rounded = sfpi::convert<sfpi::vFloat>(pow_smag, sfpi::RoundMode::Nearest);
    v_if(pow_rounded == pow) {
        // if pow is integer, set base to positive
        base = sfpi::setsgn(base, 0);
    }
    v_endif;

    // Normalize base to calculation range
    sfpi::vFloat x = sfpi::setexp(base, 127);  // set exp to exp bias (put base in range of 1-2)

    // 3rd order polynomial approx - determined using rminimax over [1,2], see LogPolyNoInit
    sfpi::vFloat series_result =
        x * (x * (x * LogPolyNoInit::A - LogPolyNoInit::B) + LogPolyNoInit::C) - LogPolyNoInit::D;

    // Convert exponent to float
    sfpi::vSMag exp = sfpi::convert<sfpi::vSMag>(exexp(base));
    sfpi::vFloat expf = sfpi::convert<sfpi::vFloat>(exp, sfpi::RoundMode::Nearest);

    // De-normalize to original range
    sfpi::vFloat vConstLn2 = LogPolyNoInit::LN2;
    sfpi::vFloat log_result = expf * vConstLn2 + series_result;  // exp correction: ln(1+x) + exp*ln(2)

    // Base case when input is 0. ln(0) = -inf
    v_if(base == 0.0f) {  // Reload for register pressure
        log_result = -std::numeric_limits<float>::infinity();
    }
    v_endif;

    // Take exp(pow * log(base)) to produce base^pow
    sfpi::vFloat val = pow * log_result;

    // Force sign to 0 (make number positive)
    sfpi::vFloat result = _sfpu_exp_(sfpi::setsgn(val, 0));

    v_if(val < 0) { result = sfpu_reciprocal_iter<2>(result); }
    v_endif;

    // Check valid base range
    v_if(original_base < 0.0f) {  // negative base
        // Check for integer power
        v_if(pow_rounded == pow) {
            // if pow is odd integer, set result to negative
            // Check if odd by dividing by 2 and comparing with floor
            sfpi::vFloat half_pow = pow_rounded * 0.5f;
            sfpi::vSMag16 half_pow_int = sfpi::convert<sfpi::vSMag16>(half_pow, sfpi::RoundMode::Nearest);
            sfpi::vFloat half_pow_floored = sfpi::convert<sfpi::vFloat>(half_pow_int, sfpi::RoundMode::Nearest);
            v_if(half_pow != half_pow_floored) { result = sfpi::setsgn(result, 1); }
            v_endif;
        }
        v_else { result = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;
    }
    v_endif;

    // IEEE 754: pow(x, 0) == 1 for every x, including 0, +/-inf and NaN. Without this the
    // composition above forms 0 * ln(0) = 0 * -inf = NaN at base == 0 (SFPMAD), exp(NaN)
    // collapses to +0, and the v_if(val < 0) is then evaluated on a NaN, which the ISA
    // leaves undefined (VectorUnit, SFPSETCC) -- measured on Wormhole as 0**0 = 0 but
    // 0**-0.0 = inf, and on Blackhole as inf for both, the same predicate resolving one way
    // there instead of two.
    // Last, so the negative-base sign flip above cannot turn (-2)**0 into -1. Compared on
    // setsgn(pow, 0) because SFPSETCC's contract excludes negative zero: measured, a bare
    // pow == 0.0f does not fire for pow == -0.0 and leaves 0**-0.0 at inf.
    v_if(sfpi::setsgn(pow, 0) == 0.0f) { result = 1.0f; }
    v_endif;

    return result;
}

template <BinaryOp BINOP, int ITERATIONS>
sfpi_inline void calculate_sfpu_binary_addr_mod(
    const std::uint32_t offset_in0, const std::uint32_t offset_in1, const std::uint32_t offset_out) {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_in0);
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_in1);
        if constexpr (BINOP == BinaryOp::MUL) {
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        } else if constexpr (BINOP == BinaryOp::ADD) {
            TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        } else if constexpr (BINOP == BinaryOp::SUB) {
            TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG0, 2);
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LREG0, 2);
        }
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_out);
    }
}

// SFPLOADMACRO encodings used by the float add/sub/mul/rsub fast path.
namespace binary_macro {
// One 8-bit field per execution unit in a macro's sequence word.
constexpr std::uint32_t VB_FROM_LOADED_VD = 0x80;  // the template's VB is the macro's load register
constexpr std::uint32_t VD_IS_STAGING_REG = 0x40;  // MAD writes, and the store reads, LReg[16]
constexpr std::uint32_t UNIT_STORE = 3;            // the store unit runs SFPSTORE
constexpr std::uint32_t UNIT_TEMPLATE_0 = 4;       // the unit runs InstructionTemplate[0]
constexpr std::uint32_t after(const std::uint32_t slots) { return slots << 3; }  // extra slots after the load

// SFPCONFIG destinations, and the VD that makes an instruction write InstructionTemplate[0] instead of executing.
constexpr std::uint32_t CONFIG_MACRO_0 = 4;
constexpr std::uint32_t CONFIG_MISC = 8;
constexpr std::uint32_t VD_TEMPLATE_0 = 12;

constexpr std::uint32_t IN_PLACE = 0;      // macro index: out is the macro-loaded operand
constexpr std::uint32_t OUT_OF_PLACE = 1;  // macro index: out is neither, or not the macro-loaded one

// Misc for one macro: StoreMod0 = DEFAULT, UsesLoadMod0ForStore = 1, UnitDelayKind = 1 (count instructions, not
// cycles).
constexpr std::uint32_t misc(const std::uint32_t macro) { return (1u << (4 + macro)) | (1u << (8 + macro)); }

// SUB and RSUB compute VD - LREG0, so the macro can only load the minuend.
template <BinaryOp BINOP>
sfpi_inline bool is_in_place(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    return (BINOP != BinaryOp::RSUB && out == in0) || (BINOP != BinaryOp::SUB && out == in1);
}
}  // namespace binary_macro

/**
 * Program InstructionTemplate[0], Misc and the one macro that calculate_sfpu_binary_macro_face uses for these indices.
 *
 * Runs once per *_binary_tile call rather than in the op's init, so that kernels may switch between SFPU ops without
 * calling the binary init again. It overwrites this state for any other SFPLOADMACRO op.
 *
 * Schedules, one slot per issued instruction. [x] is the Dest row of x; (..) belongs to the next row. L16 is LReg[16].
 *
 * IN_PLACE, 2 slots per row:
 * t | Load                      | MAD            | Store
 * - | ------------------------- | -------------- | ---------
 * 0 | L0 = [other]              |                |
 * 1 | L1 = [out] (macro)        |                |
 * 2 | (L0)                      | L16 = L1 op L0 |
 * 3 | (L1)                      |                |
 * 4 | ...                       |                | [out] = L16
 *
 * OUT_OF_PLACE, 3 slots per row. The macro load only gives the store its address; the next load replaces L1:
 * t | Load                      | MAD            | Store
 * - | ------------------------- | -------------- | ---------
 * 0 | L0 = [other]              |                |
 * 1 | L1 = [out] (macro)        |                |
 * 2 | L1 = [vd]                 |                |
 * 3 | (L0)                      | L16 = L1 op L0 |
 * 4 | (L1)                      |                |
 * 5 | ...                       |                | [out] = L16
 */
template <BinaryOp BINOP>
sfpi_inline void program_sfpu_binary_macro(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using namespace binary_macro;
    // VB (written as 0 here) is replaced by the macro's load register.
    if constexpr (BINOP == BinaryOp::MUL) {
        TTI_SFPMUL(p_sfpu::LREG0, 0, p_sfpu::LCONST_0, VD_TEMPLATE_0, 0);
    } else if constexpr (BINOP == BinaryOp::ADD) {
        TTI_SFPADD(p_sfpu::LCONST_1, 0, p_sfpu::LREG0, VD_TEMPLATE_0, 0);
    } else {
        TTI_SFPADD(p_sfpu::LCONST_1, 0, p_sfpu::LREG0, VD_TEMPLATE_0, 2 /* negate VC */);
    }

    constexpr std::uint32_t mad = VB_FROM_LOADED_VD | VD_IS_STAGING_REG | UNIT_TEMPLATE_0;
    constexpr std::uint32_t store = VD_IS_STAGING_REG | UNIT_STORE;
    // The lower half holds {MAD, simple} and the upper half {store, round}; simple and round stay idle.
    if (is_in_place<BINOP>(dst_index_in0, dst_index_in1, dst_index_out)) {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, (mad | after(0)) << 8);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, (store | after(2)) << 8);
        TTI_SFPCONFIG(0, CONFIG_MACRO_0 + IN_PLACE, 0);
        TTI_SFPCONFIG(misc(IN_PLACE), CONFIG_MISC, 1);
    } else {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, (mad | after(1)) << 8);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, (store | after(3)) << 8);
        TTI_SFPCONFIG(0, CONFIG_MACRO_0 + OUT_OF_PLACE, 0);
        TTI_SFPCONFIG(misc(OUT_OF_PLACE), CONFIG_MISC, 1);
    }
}

// One face, with the state from program_sfpu_binary_macro for the same indices.
template <BinaryOp BINOP, int ITERATIONS>
sfpi_inline void calculate_sfpu_binary_macro_face(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using namespace binary_macro;
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t offset_in0 = dst_index_in0 * dst_tile_size;
    const std::uint32_t offset_in1 = dst_index_in1 * dst_tile_size;
    const std::uint32_t offset_out = dst_index_out * dst_tile_size;

    if (is_in_place<BINOP>(dst_index_in0, dst_index_in1, dst_index_out)) {
        const bool out_is_in0 = BINOP != BinaryOp::RSUB && dst_index_out == dst_index_in0;
        const std::uint32_t offset_other = out_is_in0 ? offset_in1 : offset_in0;
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_other);
            TT_SFPLOADMACRO((IN_PLACE << 2) | p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_out);
        }
    } else {
        const std::uint32_t offset_vd = (BINOP == BinaryOp::RSUB) ? offset_in1 : offset_in0;
        const std::uint32_t offset_other = (BINOP == BinaryOp::RSUB) ? offset_in0 : offset_in1;
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_other);
            TT_SFPLOADMACRO((OUT_OF_PLACE << 2) | p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_out);
            TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_vd);
        }
    }
    // Let the last row's MAD and store drain.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

template <
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default>
inline void calculate_sfpu_binary_sfpi(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    // XLOGY: the log body's two polynomial constants are bound here and held in LREGs across the
    // loop; as literals inside the loop they would be re-materialised on every row.
    // Declared for every op but loaded only for XLOGY: sfpi does not drop an unused SFPLOADI.
    // Unassigned for every other op, so do not read them outside the XLOGY branch.
    sfpi::vFloat log_c;
    sfpi::vFloat log_d;
    if constexpr (BINOP == BinaryOp::XLOGY) {
        log_c = LogPoly::C;
        log_d = LogPoly::D;
    }
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
        constexpr std::uint32_t dst_tile_size_sfpi = 32;
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result = 0.0f;

        if constexpr (BINOP == BinaryOp::ADD) {
            result = in0 + in1;
        } else if constexpr (BINOP == BinaryOp::SUB) {
            result = in0 - in1;
        } else if constexpr (BINOP == BinaryOp::MUL) {
            result = in0 * in1;
        } else if constexpr (BINOP == BinaryOp::DIV) {
            result = in0 * sfpu_reciprocal_iter<2>(in1);
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            result = in1 - in0;
        } else if constexpr (BINOP == BinaryOp::POW) {
            result = calculate_sfpu_binary_power(in0, in1);
        } else if constexpr (BINOP == BinaryOp::XLOGY) {
            // ln(in1) is computed on the register instead of through Dest (a store of in1, the
            // in-place log body's load and store, and a reload: four accesses per row).
            sfpi::vFloat log_in1 = _calculate_log_body_on_reg_(in1, log_c, log_d);
            if constexpr (!is_fp32_dest_acc_en) {
                // The Dest round trip used to narrow the log to the 16-bit Dest, whose SFPSTORE
                // keeps the high half; clear the low half so the product is bit-identical. A
                // shift pair rather than `& 0xFFFF0000U`, which would need a materialized mask.
                constexpr std::uint32_t kBf16DroppedBits = 16;
                log_in1 =
                    sfpi::as<sfpi::vFloat>((sfpi::as<sfpi::vUInt>(log_in1) >> kBf16DroppedBits) << kBf16DroppedBits);
            }
            result = log_in1 * in0;
            v_if((in1 < 0.0f) || (in1 == nan)) { result = nan; }
            v_endif;
        } else if constexpr (BINOP == BinaryOp::NEXTAFTER || BINOP == BinaryOp::NEXTAFTER_BF16) {
            // Step in0 one representable value toward in1. Consecutive floats of one sign are
            // consecutive integers when the bit pattern is read as an integer, so the step is taken
            // there: that gives one ULP at in0's own magnitude, which a fixed epsilon cannot.
            // bfloat16 keeps its mantissa in the top 16 bits of the fp32 dest register, so one of
            // its ULPs is 0x10000 there.
            constexpr int kUlpStep = (BINOP == BinaryOp::NEXTAFTER_BF16) ? 0x10000 : 1;
            // Kept flat, with every value declared up front: the sfpi predication pass does not
            // survive a v_if nested inside a v_else here.
            sfpi::vInt bits = sfpi::as<sfpi::vInt>(in0);
            // A step of zero leaves in0 alone, which is what in0 == in1 wants.
            sfpi::vInt step = 0;
            // The bit pattern grows away from zero for either sign, so the direction of the step
            // depends on in0's sign as well as on which side in1 lies.
            v_if(in0 < in1 && in0 >= 0.0f) { step = kUlpStep; }
            v_endif;
            v_if(in0 < in1 && in0 < 0.0f) { step = -kUlpStep; }
            v_endif;
            v_if(in0 > in1 && in0 > 0.0f) { step = -kUlpStep; }
            v_endif;
            v_if(in0 > in1 && in0 <= 0.0f) { step = kUlpStep; }
            v_endif;
            result = sfpi::as<sfpi::vFloat>(bits + step);
            // Zeros need their own path: neither zero reaches its neighbour by stepping its own
            // pattern, and the sign of the answer comes from the target rather than from in0.
            // The guards test the magnitudes, not in0 and in1 directly, because SFPSETCC is
            // specified only for a comparand that is not negative zero (VectorUnit.md), and
            // in0 == 0.0f tests in0 - 0.0f, which is negative zero exactly when in0 is. Clearing
            // the sign first is what brings -0.0 into the guard.
            sfpi::vFloat mag_a = sfpi::setsgn(in0, 0);
            sfpi::vFloat mag_b = sfpi::setsgn(in1, 0);
            sfpi::vFloat tiny = sfpi::as<sfpi::vFloat>(sfpi::vInt(kUlpStep));
            v_if(mag_a == 0.0f && in1 > 0.0f) { result = tiny; }
            v_endif;
            v_if(mag_a == 0.0f && in1 < 0.0f) { result = -tiny; }
            v_endif;
            // Equal operands return the target, so two zeros return in1's zero, which is not
            // always in0's: nextafter(+0, -0) is -0. This runs after the two guards above because
            // they compare in1 against zero, which is itself unspecified when in1 is negative zero.
            v_if(mag_a == 0.0f && mag_b == 0.0f) { result = in1; }
            v_endif;
            // A NaN in either operand has to propagate, and nothing above arranges that: SFPSETCC
            // is specified only for a comparand that is neither negative zero nor NaN, so the
            // direction predicates decide arbitrarily here. Measured on silicon, nextafter(1.0f,
            // NaN) stepped its operand and returned 1.0000001 rather than NaN. Classify on the
            // integer pattern instead -- exponent all ones with a non-zero mantissa -- the same
            // reason ckernel_sfpu_isclose.h reads bit patterns for its own Inf/NaN lanes. A
            // widened bfloat16 NaN has that exponent and a non-zero mantissa too, so this serves
            // both entry points unchanged. Last, so it wins over the direction and zero arms.
            constexpr int32_t kInfBits = 0x7F800000;
            constexpr int32_t kAbsMask = 0x7FFFFFFF;
            v_if((bits & kAbsMask) > kInfBits) { result = nan; }
            v_endif;
            v_if((sfpi::as<sfpi::vInt>(in1) & kAbsMask) > kInfBits) { result = nan; }
            v_endif;
        }

        if constexpr (
            (BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB) && !is_fp32_dest_acc_en &&
            dst_rounding_mode == DstRoundingMode::NearestEven) {
            result = float32_to_bf16_rne(result);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, BinaryOp BINOP, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_sfpu_binary_mul_sfpi(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

        sfpi::vFloat result = in0 * in1;

        if constexpr (!is_fp32_dest_acc_en) {
            // software RNE approach:
            result = float32_to_bf16_rne(result);

            // To match FPU behaviour for bfloat16 multiplication, 0 * x = 0 and x * 0 = 0
            v_if(in0 == 0 || in1 == 0) { result = 0.0f; }
            v_endif;
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

/**
 * Float add/sub/mul/rsub without software rounding, in three forms of the same calculation:
 * a direct call processes one face on its own; setup() once, then face() per face, is what
 * _llk_math_eltwise_binary_sfpu_params_ uses so that the macro is programmed once per tile.
 */
template <BinaryOp BINOP, int ITERATIONS>
struct SfpuBinaryFast {
#ifdef DISABLE_SFPLOADMACRO
    static constexpr bool use_macro = false;
#else
    static constexpr bool use_macro = ITERATIONS >= 4;  // fewer rows do not pay for the setup
#endif

    static sfpi_inline void setup(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
        if constexpr (use_macro) {
            program_sfpu_binary_macro<BINOP>(in0, in1, out);
        }
    }

    static sfpi_inline void face(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
        if constexpr (use_macro) {
            calculate_sfpu_binary_macro_face<BINOP, ITERATIONS>(in0, in1, out);
        } else {
            constexpr std::uint32_t dst_tile_size = 64;
            calculate_sfpu_binary_addr_mod<BINOP, ITERATIONS>(
                in0 * dst_tile_size, in1 * dst_tile_size, out * dst_tile_size);
        }
    }

    sfpi_inline void operator()(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) const {
        setup(in0, in1, out);
        face(in0, in1, out);
    }
};

template <BinaryOp BINOP, bool is_fp32_dest_acc_en, DstRoundingMode dst_rounding_mode>
constexpr bool is_sfpu_binary_fast() {
    constexpr bool is_add_or_sub = BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB;
    return is_fp32_dest_acc_en ? is_add_or_sub || BINOP == BinaryOp::MUL
                               : is_add_or_sub && dst_rounding_mode == DstRoundingMode::Default;
}

template <
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default>
inline constexpr auto calculate_sfpu_binary = [] {
    if constexpr (is_sfpu_binary_fast<BINOP, is_fp32_dest_acc_en, dst_rounding_mode>()) {
        return SfpuBinaryFast<BINOP, ITERATIONS>{};
    } else {
        return &calculate_sfpu_binary_sfpi<
            APPROXIMATION_MODE,
            BINOP,
            ITERATIONS,
            is_fp32_dest_acc_en,
            dst_rounding_mode>;
    }
}();

template <bool APPROXIMATION_MODE, BinaryOp BINOP, int ITERATIONS, bool is_fp32_dest_acc_en>
inline constexpr auto calculate_sfpu_binary_mul = [] {
    if constexpr (is_fp32_dest_acc_en) {
        return SfpuBinaryFast<BinaryOp::MUL, ITERATIONS>{};
    } else {
        return &calculate_sfpu_binary_mul_sfpi<APPROXIMATION_MODE, BINOP, ITERATIONS, is_fp32_dest_acc_en>;
    }
}();

template <bool APPROXIMATION_MODE, BinaryOp BINOP, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_sfpu_binary_div(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

        sfpi::vFloat result;
        if constexpr (is_fp32_dest_acc_en) {
            // Refine signed mantissas with magnitudes in [1, 2), so neither the
            // reciprocal nor the residual underflows, then restore the exponent.
            sfpi::vFloat ma = sfpi::setexp(in0, 127);
            sfpi::vFloat mb = sfpi::setexp(in1, 127);
            // The hardware seed needs one Newton step before quotient refinement.
            sfpi::vFloat r = sfpu_reciprocal_iter<1, true>(mb);
            sfpi::vFloat q = ma * r;
            sfpi::vFloat residual = ma - q * mb;
            q = q + residual * r;

            sfpi::vInt ea = sfpi::exexp(in0, sfpi::ExponentMode::Biased);
            // eb is unbiased, which absorbs the bias in exponent below.
            sfpi::vInt eb = sfpi::exexp(in1);
            // Split exponent restoration between two factors. Their product
            // supplies hardware overflow/underflow handling, while power-of-two
            // scaling is exact for normal results.
            sfpi::vInt exponent = ea - eb + sfpi::exexp(q, sfpi::ExponentMode::Biased);
            sfpi::vInt half = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(exponent) >> 1);
            result = sfpi::setexp(q, half) * sfpi::setexp(sfpi::vFloat(1.0f), exponent - half);

            // For exceptional inputs only the reciprocal's sign and zero/Inf
            // classification matter. Inverting its exponent gives Inf for zero,
            // zero for Inf/NaN, and a finite nonzero scale for every normal divisor.
            // Zero scales would hide NaN divisors, so add an all-ones NaN bit
            // pattern where |in1| > +Inf in sign-magnitude order, and +0 elsewhere.
            // Normal inputs have biased exponents in [1, 254], or unbiased exponents
            // in [-126, 127]; zero/subnormal and Inf/NaN fall outside. Each bound is a
            // sign test on SFPIADD, and the compares narrow lanes without SFPAND.
            v_if(!(ea >= 1 && ea < 255 && eb >= -126 && eb < 128)) {
                sfpi::vFloat scale = sfpi::setman(sfpi::as<sfpi::vFloat>(~sfpi::as<sfpi::vInt>(in1)), 0);
                sfpi::vFloat nan_divisor =
                    sfpi::as<sfpi::vFloat>(sfpi::mask(sfpi::setsgn(in1, 0) > std::numeric_limits<float>::infinity()));
                // Inverting in1 also inverts the scale's sign, so negate the product.
                result = nan_divisor - in0 * scale;
            }
            v_endif;
        } else {
            result = in0 * sfpu_reciprocal_iter<2>(in1);
            v_if(in1 == 0) {
                v_if(in0 == 0) { result = std::numeric_limits<float>::quiet_NaN(); }
                v_else {
                    result = std::numeric_limits<float>::infinity();
                    result = sfpi::copysgn(result, in0);
                }
                v_endif;
            }
            v_endif;
        }

        if constexpr (!is_fp32_dest_acc_en) {
            // software RNE approach:
            result = float32_to_bf16_rne(result);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE /*unused*/, BinaryOp BINOP>
inline void sfpu_binary_init() {
    if constexpr (BINOP == BinaryOp::DIV || BINOP == BinaryOp::POW) {
        // Initialisation for use of sfpu_reciprocal_iter<2> in DIV or POW.
        sfpu_reciprocal_init<false>();
    } else if constexpr (BINOP == BinaryOp::XLOGY) {
        _init_log_<APPROXIMATION_MODE>();
    }
}

}  // namespace sfpu
}  // namespace ckernel

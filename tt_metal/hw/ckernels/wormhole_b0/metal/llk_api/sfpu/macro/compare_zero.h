// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

/// The comparison of each element x against zero that @ref CompareZero makes: 1 where it holds, 0 elsewhere.
enum class CompareZeroMode {
    Eq,  ///< x == 0
    Ne,  ///< x != 0
    Lt,  ///< x < 0
    Gt,  ///< x > 0
    Le,  ///< x <= 0
    Ge,  ///< x >= 0
};

class CompareZero : public Operation {
private:
    static constexpr bool is_floating(::DataFormat format) {
        return format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b || format == ::DataFormat::Bfp8_b ||
               format == ::DataFormat::Bfp4_b;
    }

    static constexpr bool is_unsigned(::DataFormat format) {
        return format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    static constexpr bool is_integral(::DataFormat format) {
        return format == ::DataFormat::Int32 || is_unsigned(format);
    }

    /// False for every @p mode, so a static_assert on it fires only in the branch that is instantiated.
    template <CompareZeroMode>
    static constexpr bool always_false = false;

    template <::DataFormat format>
    using vector_type = std::conditional_t<
        is_unsigned(format),
        sfpi::vUInt,
        std::conditional_t<is_integral(format), sfpi::vInt, sfpi::vFloat>>;

    // Int32 stays in the architecture's default integer layout: sign-magnitude on Wormhole, where INT32_MIN reads
    // as 0 (tt-metal #60989), two's complement on Blackhole.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16   ? sfpi::DataLayout::U16
               : format == ::DataFormat::UInt32 ? sfpi::DataLayout::U32
                                                : sfpi::DataLayout::Default;
    }

    // Raw TTI: sfpi's lz() hardwires SFPLZ to CC_NONE, SFPCOMPC comes only with v_else, and the integer tests need
    // the FP32 image of a DEFAULT load (.mode<I32>() reads 32 bits of Dest, which differs on a 16-bit Dest).
    // SFPIADD sets the flag of enabled lanes only, so two in a row AND. Eq / Ne store the answer for +-0 first and
    // enable |v| != 0: ttsim v1.15.1 rejects SFPLZ NOSGN|CC_EQ0.
    template <CompareZeroMode mode, std::size_t vectors, bool in_place>
    [[gnu::always_inline]] static void compare_float_rows([[maybe_unused]] const std::uint32_t input_rows) {
        using ckernel::InstrModLoadStore;
        using ckernel::p_sfpu;
        constexpr std::uint32_t V = p_sfpu::LREG0;
        constexpr std::uint32_t TMP = p_sfpu::LREG2;
        constexpr std::uint32_t INF = p_sfpu::LREG5;
        constexpr std::uint32_t BFLOAT16_INF = 0x7f80;
        constexpr std::uint32_t BFLOAT16_NEG_INF = 0xff80;
        constexpr std::uint32_t IMM12_ZERO = 0x000;
        constexpr std::uint32_t IMM12_MINUS_ONE = 0xfff;

        if constexpr (mode == CompareZeroMode::Lt || mode == CompareZeroMode::Le) {
            TTI_SFPLOADI(INF, sfpi::SFPLOADI_MOD0_FLOATB, BFLOAT16_NEG_INF);
        } else if constexpr (mode == CompareZeroMode::Gt || mode == CompareZeroMode::Ge) {
            TTI_SFPLOADI(INF, sfpi::SFPLOADI_MOD0_FLOATB, BFLOAT16_INF);
        }

#pragma GCC unroll 8
        for (std::size_t d = 0; d < vectors; d++) {
            if constexpr (in_place) {
                TTI_SFPLOAD(V, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
            } else {
                TT_SFPLOAD(V, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, input_rows);
            }

            if constexpr (mode == CompareZeroMode::Eq) {
                // Default 1, set 0 where |v| != 0.
                TTI_SFPSTORE(p_sfpu::LCONST_1, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
                TTI_SFPLZ(0 /*imm12_math*/, V, TMP, sfpi::SFPLZ_MOD1_NOSGN_CC_NE0);
                TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_2, 0);
                TTI_SFPENCC(0, 0, 0, 0);
            } else if constexpr (mode == CompareZeroMode::Ne) {
                // Default 0, set 1 where |v| != 0.
                TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
                TTI_SFPLZ(0 /*imm12_math*/, V, TMP, sfpi::SFPLZ_MOD1_NOSGN_CC_NE0);
                TTI_SFPSTORE(p_sfpu::LCONST_1, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_2, 0);
                TTI_SFPENCC(0, 0, 0, 0);
            } else if constexpr (mode == CompareZeroMode::Lt) {
                // Default 0; (v - 1 < 0) AND (-inf - v >= 0) -> 1.
                TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
                TTI_SFPIADD(IMM12_MINUS_ONE, V, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
                TTI_SFPIADD(0, INF, V, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
                TTI_SFPSTORE(p_sfpu::LCONST_1, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_2, 0);
                TTI_SFPENCC(0, 0, 0, 0);
            } else if constexpr (mode == CompareZeroMode::Gt) {
                // Default 0; (v - 1 >= 0) AND (+inf - v >= 0) -> 1.
                TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
                TTI_SFPIADD(IMM12_MINUS_ONE, V, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
                TTI_SFPIADD(0, INF, V, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
                TTI_SFPSTORE(p_sfpu::LCONST_1, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_2, 0);
                TTI_SFPENCC(0, 0, 0, 0);
            } else if constexpr (mode == CompareZeroMode::Ge) {
                // Default 1; enable (v >= 0) AND (+inf - v >= 0), invert, drop |V| == 0 -> 0.
                TTI_SFPSTORE(p_sfpu::LCONST_1, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
                TTI_SFPIADD(IMM12_ZERO, V, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
                TTI_SFPIADD(0, INF, V, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
                TTI_SFPCOMPC(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
                TTI_SFPLZ(0 /*imm12_math*/, V, TMP, sfpi::SFPLZ_MOD1_NOSGN_CC_NE0);
                TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_2, 0);
                TTI_SFPENCC(0, 0, 0, 0);
            } else if constexpr (mode == CompareZeroMode::Le) {
                // Default 1; enable (v < 0) AND (-inf - v >= 0), invert, drop |V| == 0 -> 0.
                TTI_SFPSTORE(p_sfpu::LCONST_1, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_3, 0);
                TTI_SFPIADD(IMM12_ZERO, V, TMP, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
                TTI_SFPIADD(0, INF, V, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
                TTI_SFPCOMPC(0 /*imm12_math*/, 0 /*lreg_c*/, 0 /*lreg_dest*/, 0 /*instr_mod1*/);
                TTI_SFPLZ(0 /*imm12_math*/, V, TMP, sfpi::SFPLZ_MOD1_NOSGN_CC_NE0);
                TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ckernel::ADDR_MOD_2, 0);
                TTI_SFPENCC(0, 0, 0, 0);
            } else {
                static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
            }
        }
    }

    /// The hand-scheduled kernel over @p shape: one run when the walk covers every vector of the tile, else per face.
    template <CompareZeroMode mode, ckernel::TensorShape shape, bool in_place>
    [[gnu::always_inline]] static void walk_float(const std::uint32_t output, const std::uint32_t input_rows) {
        if constexpr (vector_count(shape) == DEST_TILE_SIZE_VECTORS) {
            // A tile's faces are contiguous in Dest and the store advances Dest, so one run covers all of them: no
            // per-face step, and the constant loads once.
            CalculationScope scope(output);
            compare_float_rows<mode, DEST_TILE_SIZE_VECTORS, in_place>(input_rows);
        } else {
            constexpr std::size_t vectors = vector_count(shape) / face_count(shape);
            walk_faces<shape>(output, [input_rows]() __attribute__((always_inline)) {
                compare_float_rows<mode, vectors, in_place>(input_rows);
            });
        }
    }

    /// Float formats: the hand-scheduled kernel.
    template <CompareZeroMode mode, ckernel::TensorShape shape>
    [[gnu::always_inline]] static void compare_float(const std::uint32_t output, const std::uint32_t input) {
        // The in-place call keeps its Dest address an immediate; only an out-of-place one builds its load at runtime.
        if (output == input) {
            walk_float<mode, shape, true>(output, 0 /*input_rows*/);
        } else {
            // As eltwise()'s input_offset in sfpu/eltwise.h, in Dest rows.
            walk_float<mode, shape, false>(
                output, (input - output) * DEST_TILE_SIZE_VECTORS % DEST_SIZE_VECTORS * DEST_VECTOR_STRIDE);
        }
    }

    /// Integer formats: a predicated write of 1 or 0.
    template <CompareZeroMode mode, ::DataFormat format, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_predicated(const std::uint32_t output, const std::uint32_t input) {
        using vType = vector_type<format>;

        eltwise_unary<shape, padding>(
            output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const vType x = in.mode<layout(format)>();
                // The default is what the untaken side writes, so only the taken one needs the predicate.
                vType result = mode == CompareZeroMode::Ne ? 1 : 0;
                if constexpr (mode == CompareZeroMode::Eq) {
                    v_if(x == 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    v_if(x == 0) { result = 0; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Lt) {
                    v_if(x < 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Gt) {
                    v_if(x > 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Le) {
                    v_if(x <= 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Ge) {
                    v_if(x >= 0) { result = 1; }
                    v_endif;
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                // Outside the v_if: every lane must be written, and the store is what advances Dest.
                out.mode<layout(format)>() = result;
            });
    }

public:
    /**
     * @brief Reset the SFPU config and the read/write counters for @ref execute.
     *
     * @note Call before @ref execute, and again after an op that changes either.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
    }

    /**
     * @brief output = (input <mode> 0) ? 1 : 0, over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam mode: Comparison against zero
     * @tparam format: Data format of the tiles: Float32, Float16_b, Bfp8_b or Bfp4_b (read from Dest as floats),
     *         Int32, or UInt32 and UInt16 (Eq and Ne only)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @note Call @ref init before this function.
     */
    template <
        CompareZeroMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const std::uint32_t input) {
        static_assert(
            is_floating(format) || is_integral(format),
            "CompareZero: Dest format must be Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16");
        static_assert(
            !is_unsigned(format) || (mode != CompareZeroMode::Lt && mode != CompareZeroMode::Gt &&
                                     mode != CompareZeroMode::Le && mode != CompareZeroMode::Ge),
            "CompareZero: UInt32 and UInt16 support Eq and Ne only");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::CompareZero::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        if constexpr (is_floating(format)) {
            compare_float<mode, shape>(output, input);
        } else {
            compare_predicated<mode, format, shape, padding>(output, input);
        }
    }

    /// @brief No-op: CompareZero leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu

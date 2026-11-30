// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_sfpu_operand.h"
#include "ckernel_trisc_common.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"

// Dest op type, the Dest twin of ckernel_sfpu_srcs.h: SfpuDestOp<MATH, LAYOUT> runs any math policy on Dest tiles.

namespace ckernel {
namespace sfpu {

namespace detail {

// True when @p format is in a DataFormat bit mask (the masks of llk_math_common.h); formats past bit 63 are in none.
constexpr bool format_in(const std::uint64_t format_mask, const DataFormat format) {
    const std::uint32_t bit = static_cast<std::uint32_t>(format);
    return bit < 64 && ((format_mask >> bit) & 1U) != 0;
}

}  // namespace detail

/**
 * @brief SFPLOAD/SFPSTORE layout of float Dest tiles that came from a DFB. A format with no float layout is a compile
 *        error: integer tiles do not say how Dest encodes them (I32 or SM32), so their layout is stated.
 *
 * @tparam FAMILY: Register format of the DFB the tiles came from.
 * @tparam EN_32BIT_DEST: Dest is in 32-bit mode.
 */
template <DataFormat FAMILY, bool EN_32BIT_DEST>
constexpr sfpi::DataLayout dest_layout() {
    if constexpr (EN_32BIT_DEST) {
        static_assert(
            detail::format_in(kFp32DestCompatibleMask, FAMILY),
            "a 32-bit Dest holds Float32 only for a float family; this format has no SFPU layout on Dest");
        return sfpi::DataLayout::F32;
    } else if constexpr (FAMILY == DataFormat::Float16 || FAMILY == DataFormat::MxFp4_2x_A) {
        return sfpi::DataLayout::F16a;
    } else {
        static_assert(
            FAMILY == DataFormat::Float16_b || FAMILY == DataFormat::MxFp4_2x_B,
            "a 16-bit Dest holds Float16 or Float16_b tiles; this format has no SFPU layout on Dest");
        return sfpi::DataLayout::F16b;
    }
}

/**
 * @brief CRTP base of a Dest op with ARITY inputs: init() and run(). Op supplies calculate(), tile_shape and
 *        optionally init_op().
 *
 * @tparam Op: The op type deriving from this base.
 * @tparam ARITY: Number of inputs, values = <1/2>
 */
template <typename Op, int ARITY>
struct SfpuDestOpBase {
    static_assert(ARITY == 1 || ARITY == 2, "Dest has no walk for an SFPU op with this many inputs");
};

/** @brief What every Dest op shares: init(), and an empty init_op() an op overrides. */
template <typename Op>
struct SfpuDestOpCommon {
    static void init_op() {}

    static void init() {
        _llk_math_eltwise_sfpu_init_();
        Op::init_op();
    }
};

template <typename Op>
struct SfpuDestOpBase<Op, 1> : SfpuDestOpCommon<Op> {
    /**
     * @brief Check the Dest index and vector mode, then run Op on one Dest tile, in place; vector_mode selects the
     *        faces.
     *
     * @tparam DST_SYNC: Dest sync mode; with DST_ACCUM it bounds the tile index.
     * @tparam DST_ACCUM: True for a 32-bit Dest.
     */
    template <DstSync DST_SYNC, bool DST_ACCUM>
    static void run(const DstIndex dst_index, const VectorMode vector_mode = VectorMode::RC) {
        const std::uint32_t index = static_cast<std::uint32_t>(dst_index);
        _sfpu_check_<DST_SYNC, DST_ACCUM, Op::tile_shape>(index, vector_mode);
        _llk_math_eltwise_unary_sfpu_params_<Op::tile_shape>(Op::calculate, index, vector_mode);
    }
};

template <typename Op>
struct SfpuDestOpBase<Op, 2> : SfpuDestOpCommon<Op> {
    /**
     * @brief The two-input form of @ref SfpuDestOpBase<Op, 1>::run: two Dest tiles into a third (the output may be
     *        one of the inputs).
     */
    template <DstSync DST_SYNC, bool DST_ACCUM>
    static void run(
        const DstIndex dst_index_in0,
        const DstIndex dst_index_in1,
        const DstIndex dst_index_out,
        const VectorMode vector_mode = VectorMode::RC) {
        const std::uint32_t in0 = static_cast<std::uint32_t>(dst_index_in0);
        const std::uint32_t in1 = static_cast<std::uint32_t>(dst_index_in1);
        const std::uint32_t out = static_cast<std::uint32_t>(dst_index_out);
        _sfpu_binary_check_<DST_SYNC, DST_ACCUM, Op::tile_shape>(in0, in1, out, vector_mode);
        _llk_math_eltwise_binary_sfpu_params_<Op::tile_shape>(Op::calculate, in0, in1, out, vector_mode);
    }
};

namespace detail {

// Row loop of the generic Dest op over one face, per number of inputs.
template <int ARITY, typename MATH, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct DestLoop;

template <typename MATH, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct DestLoop<1, MATH, LAYOUT, ITERATIONS, TILE_SHAPE> {
    static void calculate() {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, layout_value_t<LAYOUT>>>;
        const auto setup = math_setup<MATH>();
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<MATH, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

template <typename MATH, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct DestLoop<2, MATH, LAYOUT, ITERATIONS, TILE_SHAPE> {
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, layout_value_t<LAYOUT>>>;
        // sfpi dst_reg indexes in SFP_ROWS (2) units, so the tile stride is dest-rows / 2
        // (32 for Tile32x32; same as BH/WH 64/SFP_DESTREG_STRIDE).
        constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
        constexpr bool two_rows = ITERATIONS % 2 == 0 && is_single_instruction_math<MATH>;
        if constexpr (two_rows) {
            // The second row's offset is formed before the cast to int: with an unsigned offset GCC reuses the
            // first row's address computation, with a signed one it redoes it for every runtime Dest index.
            const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
            const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
            const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d += 2) {
                calculate_binary_operands_two_rows<MATH>(
                    Operand{static_cast<int>(off_in0)},
                    Operand{static_cast<int>(off_in1)},
                    Operand{static_cast<int>(off_out)},
                    Operand{static_cast<int>(off_in0 + 1)},
                    Operand{static_cast<int>(off_in1 + 1)},
                    Operand{static_cast<int>(off_out + 1)});
                sfpi::dst_reg += 2;
            }
        } else {
            const auto setup = math_setup<MATH>();
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                calculate_operands<MATH, 1 /*ITERATIONS*/>(
                    setup,
                    Operand{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
                    Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
                    Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)});
                sfpi::dst_reg++;
            }
        }
    }
};

}  // namespace detail

/**
 * @brief Dest op type: out = MATH(inputs...) over one face of each tile, for any math policy.
 *
 * One input runs in place: run(dst_index). Two inputs take tile indices: run(in0, in1, out). An op specializes
 * this type next to its math for a tuned loop.
 *
 * @tparam MATH: Math policy; MATH::value_type is the vector type its inputs load into.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format of the tiles.
 * @tparam ITERATIONS: Number of SFPI rows per face.
 * @tparam TILE_SHAPE: Dest tile shape the indices are measured in.
 * @note Call init() once before the first run() or calculate() of the op.
 */
template <
    typename MATH,
    sfpi::DataLayout LAYOUT,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
struct SfpuDestOp : SfpuDestOpBase<SfpuDestOp<MATH, LAYOUT, ITERATIONS, TILE_SHAPE>, math_arity<MATH>>,
                    detail::DestLoop<math_arity<MATH>, MATH, LAYOUT, ITERATIONS, TILE_SHAPE> {
    static_assert(
        std::is_same_v<typename MATH::value_type, layout_value_t<LAYOUT>>,
        "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
};

/**
 * @brief The Dest op type of an op tag on a layout.
 *
 * @tparam OP: Op tag (ckernel::op).
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format of the tiles, see @ref dest_layout.
 * @tparam ITERATIONS: Number of SFPI rows per face.
 * @tparam TILE_SHAPE: Dest tile shape the indices are measured in.
 * @note SM32 tiles are loaded and stored as I32 (raw); their math converts to and from sign-magnitude.
 */
template <
    typename OP,
    sfpi::DataLayout LAYOUT,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
using dest_op_t = SfpuDestOp<
    math_for_t<OP, LAYOUT>,
    LAYOUT == sfpi::DataLayout::SM32 ? sfpi::DataLayout::I32 : LAYOUT,
    ITERATIONS,
    TILE_SHAPE>;

}  // namespace sfpu
}  // namespace ckernel

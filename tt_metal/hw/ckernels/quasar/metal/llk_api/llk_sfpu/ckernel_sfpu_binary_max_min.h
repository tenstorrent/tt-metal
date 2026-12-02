// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// 8-instruction recorded body: 2 SFPLOAD + SFPSWAP + 2 SFPSETCC + SFPMOV + SFPENCC + SFPSTORE. The count is
// what the SFPI compiler emits for one BinaryMaxMinMath row; recheck it on the disassembly after an edit.
constexpr std::uint32_t BINARY_MAX_MIN_REPLAY_LEN = 8;

// Programs ADDR_MOD_6 (dest.incr=2): the SFPSTORE of the replayed body advances Dest by one row pair.
inline void _init_binary_max_min_() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);
}

// Element-wise max / min math policy on float or sign-magnitude Int32 (VALUE vFloat or vInt). SFPSWAP_VEC_MIN_MAX
// with the integer immediate type compares the LReg bits as two's-complement integers, which inverts the order of
// (neg, neg) sign-magnitude pairs (fp32 and Int32 alike); those lanes take the other value.
template <bool IS_MAX_OP, typename VALUE>
struct BinaryMaxMinMath {
    using value_type = VALUE;

    sfpi_inline static VALUE apply(VALUE in0, VALUE in1) {
        // Step 1: integer min / max. Correct for any pair where at least one operand is non-negative.
        auto [lo, hi] = sfpi::min_max(sfpi::as<sfpi::vInt>(in0), sfpi::as<sfpi::vInt>(in1));
        sfpi::vInt result = IS_MAX_OP ? hi : lo;

        // Step 2: correction for (neg, neg) pairs. Successive SFPSETCC AND into the lane mask, so the move
        // runs where lo < 0 AND hi < 0. The builtin names the sign-magnitude immediate type; a v_if sign
        // test lowers to the integer type or to SFPGT.
        v_block {
            __builtin_rvtt_sfpsetcc(lo.get(), sfpi::SFPSETCC_MOD1_LREG_LT0, sfpi::SFPSETCC_IMM_TYPE_SMAG);
            __builtin_rvtt_sfpsetcc(hi.get(), sfpi::SFPSETCC_MOD1_LREG_LT0, sfpi::SFPSETCC_IMM_TYPE_SMAG);
            result = IS_MAX_OP ? lo : hi;
        }
        v_endblock;
        return sfpi::as<VALUE>(result);
    }
};

// Math of op::BinaryMax / op::BinaryMin on Dest and SrcS: float layouts and SM32. Not I32: the math orders
// sign-magnitude words.
template <bool IS_MAX_OP, sfpi::DataLayout LAYOUT>
using _binary_max_min_math_ = std::conditional_t<
    LAYOUT == sfpi::DataLayout::SM32,
    BinaryMaxMinMath<IS_MAX_OP, sfpi::vInt>,
    std::conditional_t<
        std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>,
        BinaryMaxMinMath<IS_MAX_OP, sfpi::vFloat>,
        NoMath>>;
template <sfpi::DataLayout LAYOUT>
struct math_for<op::BinaryMax, LAYOUT> {
    using type = _binary_max_min_math_<true /*IS_MAX_OP*/, LAYOUT>;
};
template <sfpi::DataLayout LAYOUT>
struct math_for<op::BinaryMin, LAYOUT> {
    using type = _binary_max_min_math_<false /*IS_MAX_OP*/, LAYOUT>;
};

// Max / min over two Dest tiles into a third; call _init_binary_max_min_ first. FMT Int32 loads and stores as I32,
// the float formats with LAYOUT. The row body is recorded once and replayed per row; its ADDR_MOD_6 store advances
// Dest, so the recorded offsets stay constant.
template <
    DataFormat FMT,
    bool IS_MAX_OP = true,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_binary_max_min(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
            FMT == DataFormat::Tf32 || FMT == DataFormat::MxFp8R || FMT == DataFormat::MxFp8P ||
            FMT == DataFormat::Int32,
        "Unsupported DataFormat for calculate_binary_max_min().");
    static_assert(FMT != DataFormat::Int32 || LAYOUT == sfpi::DataLayout::Default, "Int32 names its own layout (I32)");

    constexpr bool is_int = FMT == DataFormat::Int32;
    constexpr sfpi::DataLayout layout = is_int ? sfpi::DataLayout::I32 : LAYOUT;
    using Value = std::conditional_t<is_int, sfpi::vInt, sfpi::vFloat>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, Value>>;
    // ADDR_MOD_6 (dest.incr=2) advances the dest counter by one row pair after each store.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, Value, ADDR_MOD_6>>;

    // Tile-base offsets (SFPI steps) relative to the dest counter start set by _llk_math_eltwise_binary_sfpu_params_.
    // Per-row stride comes from ADDR_MOD_6's dest.incr=2 on SFPSTORE, not from these offsets.
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    const Input in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Input in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Output out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};

    TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 1);
    using Math = BinaryMaxMinMath<IS_MAX_OP, Value>;
    calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), out, in0, in1);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 0);
    }
}

/** @brief Dest max / min op type: the replayed ADDR_MOD_6 loop of calculate_binary_max_min. */
template <bool IS_MAX_OP, typename VALUE, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<BinaryMaxMinMath<IS_MAX_OP, VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<BinaryMaxMinMath<IS_MAX_OP, VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>, 2 /*ARITY*/> {
    static_assert(
        std::is_same_v<VALUE, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");
    static constexpr bool is_int = std::is_same_v<VALUE, sfpi::vInt>;
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void init_op() { _init_binary_max_min_(); }
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_binary_max_min<
            is_int ? DataFormat::Int32 : DataFormat::Float32,
            IS_MAX_OP,
            ITERATIONS,
            TILE_SHAPE,
            is_int ? sfpi::DataLayout::Default : LAYOUT>(dst_index_in0, dst_index_in1, dst_index_out);
    }
};

}  // namespace sfpu
}  // namespace ckernel

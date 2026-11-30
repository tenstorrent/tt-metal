// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// 8-instruction recorded body: 2 SFPLOAD + SFPSWAP + 2 SFPSETCC + SFPMOV + SFPENCC + SFPSTORE. The count is
// what the SFPI compiler emits for one @ref BinaryMaxMinMath row; recheck it on the disassembly after an edit.
constexpr std::uint32_t BINARY_MAX_MIN_REPLAY_LEN = 8;

// Programs ADDR_MOD_6 with dest.incr=2 so the SFPSTORE in the replayed body
// auto-advances the dest counter by one SFP-row pair per iteration. Quasar's
// shared SFPU init only programs ADDR_MOD_7 (incr=0); this is additive.
inline void _init_binary_max_min_() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);
}

/**
 * @brief Element-wise max / min math policy (inputs: a, b), shared by Dest and SrcS.
 *
 * SFPSWAP_VEC_MIN_MAX with the integer immediate type compares the LReg bits as two's-complement
 * integers. That orders every pair where at least one operand is non-negative; for (neg, neg) pairs
 * it inverts the ordering for both FP32 sign-magnitude and INT32 sign-magnitude. Those lanes take
 * the other value. The correction is a no-op for unsigned-origin lanes (bit 31 always 0).
 *
 * @tparam IS_MAX_OP: true → max(a, b); false → min(a, b).
 * @tparam VALUE: sfpi::vFloat or sfpi::vInt, the vector type of the layout; the math reads only the LReg bits.
 */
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

/**
 * @brief Element-wise max / min over two Dest operand tiles into a result tile.
 *
 * Records the row body once into replay slots 0..BINARY_MAX_MIN_REPLAY_LEN-1; each REPLAY re-executes
 * it verbatim. ADDR_MOD_6's dest.incr=2 on SFPSTORE (programmed by @ref _init_binary_max_min_)
 * advances the dest counter by one SFP-row pair after each replay so the per-row offsets
 * stay constant in the recorded instructions and the replay buffer can re-issue them
 * unchanged across iterations.
 *
 * @tparam FMT: Math-side DataFormat. Int32 loads and stores as sfpi::DataLayout::I32; Float16 / Float16_b /
 *         Float32 / Tf32 / MxFp8R / MxFp8P take LAYOUT.
 * @tparam IS_MAX_OP: true → store max(in0, in1); false → store min.
 * @tparam ITERATIONS: Number of SFP-row pairs per face (8 for a 32×16 face).
 * @tparam TILE_SHAPE: Destination tile shape used to calculate operand offsets.
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param dst_index_in0: Dest tile index of input 0 (in tile units, relative to DST_INDEX).
 * @param dst_index_in1: Dest tile index of input 1 (in tile units, relative to DST_INDEX).
 * @param dst_index_out: Dest tile index where the result is written (in tile units, relative to DST_INDEX).
 */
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
    calculate_binary_operands<BinaryMaxMinMath<IS_MAX_OP, Value>, 1 /*ITERATIONS*/>(in0, in1, out);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 0);
    }
}

/** @brief SrcS max op type (float layouts, and I32 as SrcS holds it: sign-magnitude); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BinaryMaxSrcs = SrcsBinary<
    BinaryMaxMinMath<true /*IS_MAX_OP*/, typename SrcsLayout<LAYOUT>::value_type>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief SrcS min op type (float layouts, and I32 as SrcS holds it: sign-magnitude); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BinaryMinSrcs = SrcsBinary<
    BinaryMaxMinMath<false /*IS_MAX_OP*/, typename SrcsLayout<LAYOUT>::value_type>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel

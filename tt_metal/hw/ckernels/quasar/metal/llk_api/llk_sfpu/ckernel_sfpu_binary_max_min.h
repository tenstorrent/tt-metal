// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// imm12 bit 11 = 1: SFPSETCC interprets src_c as FP32/SMAG32 (bit 11 = 0 selects two's-complement INT32), per
// SFPSETCC in instructions/assembly.yaml and cc::FP32_SM32_EN in ckernel_instr_params.h. With LT0 this tests the
// sign bit (bit 31) of the word.
constexpr std::uint32_t SFPSETCC_INT32_SIGNBIT = 0x800;

// 9-instruction recorded body: 2 loads + SFPSWAP + SFPNOP + 2 SFPSETCC + SFPSWAP + SFPENCC + SFPSTORE.
constexpr std::uint32_t BINARY_MAX_MIN_REPLAY_LEN = 9;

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

// Max / min math policy on float or sign-magnitude Int32. SFPSWAP_VEC_MIN_MAX with the integer immediate type compares
// as two's complement, which inverts the order of (neg, neg) sign-magnitude pairs; those lanes take the other value.
template <bool IS_MAX_OP, typename VALUE>
struct BinaryMaxMinMath {
    using value_type = VALUE;

    sfpi_inline static VALUE apply(VALUE in0, VALUE in1) {
        // Step 1: integer min / max. Correct for any pair where at least one operand is non-negative.
        auto [lo, hi] = sfpi::min_max(sfpi::as<sfpi::vInt>(in0), sfpi::as<sfpi::vInt>(in1));
        sfpi::vInt result = IS_MAX_OP ? hi : lo;

        // Step 2: (neg, neg) pairs. Successive SFPSETCC AND into the lane mask. The builtin names the sign-magnitude
        // immediate type; a v_if sign test lowers to the integer type or to SFPGT.
        v_block {
            __builtin_rvtt_sfpsetcc(lo.get(), sfpi::SFPSETCC_MOD1_LREG_LT0, sfpi::SFPSETCC_IMM_TYPE_SMAG);
            __builtin_rvtt_sfpsetcc(hi.get(), sfpi::SFPSETCC_MOD1_LREG_LT0, sfpi::SFPSETCC_IMM_TYPE_SMAG);
            result = IS_MAX_OP ? lo : hi;
        }
        v_endblock;
        return sfpi::as<VALUE>(result);
    }
};

// Math of op::BinaryMax / op::BinaryMin: float layouts and SM32, not I32 (the math orders sign-magnitude words).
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

// Unified element-wise max/min over two Dest tile regions.
//
// Records the 9-instruction body once into replay slots 0..8; each REPLAY re-executes
// it verbatim. ADDR_MOD_6's dest.incr=2 on SFPSTORE (programmed by _init_binary_max_min_)
// advances the dest counter by one SFP-row pair after each replay so the per-row offsets
// stay constant in the recorded instructions and the replay buffer can re-issue them
// unchanged across iterations.
//
// FMT controls the SFPLOAD/SFPSTORE sfpmem mode:
//   DataFormat::Int32                                         → sfpmem::INT32
//   Float16 / Float16_b / Float32 / Tf32 / MxFp8R / MxFp8P  → sfpmem::DEFAULT
//
// SFPSWAP_VEC_MIN_MAX on Quasar uses an unsigned 32-bit compare on the LReg bits
// instead of the documented sign-magnitude (SignMagIsSmaller) compare. For (neg, neg)
// pairs that inverts the ordering for both FP32 sign-magnitude and INT32 sign-magnitude.
// The CC-guarded correction swap (SFPSETCC-on-LT0 for both operands, then SFPSWAP) fixes
// those rows. The correction is a no-op for unsigned-origin lanes (bit 31 always 0).
//
// @tparam FMT           Math-side DataFormat.
// @tparam IS_MAX_OP     true → store max(in0, in1); false → store min.
// @tparam ITERATIONS    Number of SFP-row pairs per face (8 for a 32×16 face).
// @tparam TILE_SHAPE    Destination tile shape used to calculate operand offsets.
// @param dst_index_in0  Dest tile index of input 0 (in tile units, relative to DST_INDEX).
// @param dst_index_in1  Dest tile index of input 1 (in tile units, relative to DST_INDEX).
// @param dst_index_out  Dest tile index where the result is written (in tile units, relative to DST_INDEX).
template <
    DataFormat FMT,
    bool IS_MAX_OP = true,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_max_min(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
            FMT == DataFormat::Tf32 || FMT == DataFormat::MxFp8R || FMT == DataFormat::MxFp8P ||
            FMT == DataFormat::Int32,
        "Unsupported DataFormat for calculate_binary_max_min().");

    constexpr std::uint32_t SFPMEM_MODE = trisc::sfpu_dest_sfpmem_mode<FMT>();

    // Tile-base offsets relative to the dest counter start set by _llk_math_eltwise_binary_sfpu_params_.
    // Per-row stride comes from ADDR_MOD_6's dest.incr=2 on SFPSTORE, not from these offsets.
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t offset0 = dst_index_in0 * tile_stride;
    const std::uint32_t offset1 = dst_index_in1 * tile_stride;
    const std::uint32_t offset2 = dst_index_out * tile_stride;

    TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 1);
    TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset0);
    TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset1);

    // Step 1: SM-min/SM-max via SFPSWAP. Correct for any pair where at least one
    // operand is non-negative; inverts ordering for (neg, neg) pairs.
    TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);  // 2-cycle
    TTI_SFPNOP(0 /* srcs_wr_done */, 0 /* srcs_rd_done */, 0 /* dest_done */);  // post-SFPSWAP stall avoidance

    // Step 2: CC-guarded correction swap for (neg, neg) pairs.
    // Successive SFPSETCC calls AND into CC, so after both: CC = (LREG0<0 AND LREG1<0).
    TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG0, sfpi::SFPSETCC_MOD1_LREG_LT0);
    TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG1, sfpi::SFPSETCC_MOD1_LREG_LT0);
    TTI_SFPSWAP(
        0 /* imm12 */, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_SWAP);  // re-swap rows where both negative
    TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: clear CC */);

    // After step 2: LREG0 = min, LREG1 = max for all sign combinations.
    // ADDR_MOD_6 (dest.incr=2) advances the dest counter by one row pair after each store.
    TT_SFPSTORE(IS_MAX_OP ? p_sfpu::LREG1 : p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_6, 0 /* done */, offset2);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 0);
    }
}

/** @brief Dest max / min op type: the row body is recorded once and replayed; its ADDR_MOD_6 store advances Dest. */
template <bool IS_MAX_OP, typename VALUE, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<BinaryMaxMinMath<IS_MAX_OP, VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<BinaryMaxMinMath<IS_MAX_OP, VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>, 2 /*ARITY*/> {
    static_assert(
        std::is_same_v<VALUE, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");
    static constexpr bool is_int = std::is_same_v<VALUE, sfpi::vInt>;
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    // Replayed body: 2 SFPLOAD + SFPSWAP + 2 SFPSETCC + SFPMOV + SFPENCC + SFPSTORE. Recheck the disassembly after
    // an edit.
    static constexpr std::uint32_t replay_len = 8;
    static void init_op() { _init_binary_max_min_(); }
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        row_loop(dst_index_in0, dst_index_in1, dst_index_out);
    }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        // Int32 loads raw I32, whatever LAYOUT names.
        constexpr sfpi::DataLayout layout = is_int ? sfpi::DataLayout::I32 : LAYOUT;
        using Value = std::conditional_t<is_int, sfpi::vInt, sfpi::vFloat>;
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, Value>>;
        // ADDR_MOD_6 (dest.incr=2) advances the dest counter by one row pair after each store.
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, Value, ADDR_MOD_6>>;

        // Tile-base offsets (SFPI steps) relative to the dest counter start set by
        // _llk_math_eltwise_binary_sfpu_params_. Per-row stride comes from ADDR_MOD_6's dest.incr=2 on SFPSTORE, not
        // from these offsets.
        constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
        const Input in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
        const Input in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
        const Output out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};

        TTI_REPLAY(0, replay_len, 0, 0, 0, 1);
        using Math = BinaryMaxMinMath<IS_MAX_OP, Value>;
        calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), out, in0, in1);

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_REPLAY(0, replay_len, 0, 0, 0, 0);
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel

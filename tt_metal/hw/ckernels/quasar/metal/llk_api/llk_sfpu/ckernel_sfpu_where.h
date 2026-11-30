// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// 6-instruction recorded body: 3 loads (false, cond, true) + SFPSETCC + SFPENCC + SFPSTORE.
constexpr std::uint32_t WHERE_REPLAY_LEN = 6;

/** @brief output = condition != 0 ? true_input : false_input. */
template <int ITERATIONS, typename Condition, typename TrueInput, typename FalseInput, typename Output>
sfpi_inline void calculate_where_operands(
    const Condition& condition, const TrueInput& true_input, const FalseInput& false_input, const Output& output) {
    static_assert(ITERATIONS > 0, "WHERE requires at least one SFPI access");
    static_assert(
        std::is_same_v<typename Condition::value_type, sfpi::vFloat> &&
            std::is_same_v<typename TrueInput::value_type, sfpi::vFloat> &&
            std::is_same_v<typename FalseInput::value_type, sfpi::vFloat> &&
            std::is_same_v<typename Output::value_type, sfpi::vFloat>,
        "WHERE requires floating-point operands");
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat cond = condition.load(d);
        sfpi::vFloat true_val = true_input.load(d);
        sfpi::vFloat result = false_input.load(d);

        v_if(cond != 0) { result = true_val; }
        v_endif;

        output.store(d, result);
    }
}

/**
 * @brief Per-lane ternary select: @c out = (cond == 0) ? false_val : true_val.
 *
 * Loads @c false_val directly into the @c result variable so sfpi aliases
 * them to the same LREG. The @c cond==0 branch then becomes implicit — only
 * the @c cond!=0 lanes need a CC-gated move to overwrite the result reg
 * with @c true_val. sfpi emits the same sequence as the explicit
 * @c binary_comp pattern:
 *
 *     SFPLOAD cond
 *     SFPLOAD true_val
 *     SFPLOAD false_val (= result reg)
 *     SFPSETCC (cond == 0)
 *     SFPCOMPC
 *     SFPMOV result <- true_val
 *     SFPENCC
 *     SFPSTORE result
 *     TTINCRWC (from dst_reg++) — advances dest counter by one SFP row pair.
 *
 * @tparam APPROXIMATION_MODE Unused for @c where; kept for API parity with
 *         other SFPU kernels.
 * @tparam ITERATIONS         Inner SFPU row-pair count per face. Defaults
 *         to 8 for the standard 16-row face. The outer per-face loop and
 *         section base setup are owned by
 *         @c _llk_math_eltwise_ternary_sfpu_params_.
 * @tparam TILE_SHAPE         Destination tile shape used to calculate operand
 *         offsets.
 *
 * @param dst_index_in0 DEST tile index holding the condition operand.
 * @param dst_index_in1 DEST tile index holding the true-branch operand.
 * @param dst_index_in2 DEST tile index holding the false-branch operand.
 * @param dst_index_out DEST tile index that receives the per-lane result.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_where(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_in2,
    const std::uint32_t dst_index_out) {
    // Raw SFPU row addressing (Dest rows), as in calculate_binary_max_min: the per-group stride comes from
    // ADDR_MOD_6 (dest.incr = 2) on the SFPSTORE, programmed by _llk_math_eltwise_ternary_sfpu_init_.
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t off_cond = dst_index_in0 * tile_stride;
    const std::uint32_t off_true = dst_index_in1 * tile_stride;
    const std::uint32_t off_false = dst_index_in2 * tile_stride;
    const std::uint32_t off_out = dst_index_out * tile_stride;

    // 6-slot body recorded once, replayed ITERATIONS times. SFPLOAD is CC-predicated, so the false
    // operand is loaded before SFPSETCC (otherwise cond==0 lanes would never receive it).
    TTI_REPLAY(0, WHERE_REPLAY_LEN, 0, 0, 0, 1);
    TT_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, off_false);
    TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, off_cond);
    TTI_SFPSETCC(0 /* imm12 */, p_sfpu::LREG0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TT_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /* done */, off_true);  // CC-masked
    TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: clear CC */);
    TT_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0 /* done */, off_out);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_REPLAY(0, WHERE_REPLAY_LEN, 0, 0, 0, 0);
    }
}

}  // namespace sfpu
}  // namespace ckernel

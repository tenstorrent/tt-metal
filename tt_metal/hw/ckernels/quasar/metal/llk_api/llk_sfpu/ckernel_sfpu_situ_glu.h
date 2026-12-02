// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "cmath_common.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_softcap.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_sfpu_tanh.h"

// SiTU-GLU activation, a fused binary SFPU op:
//
//   situ_a  = beta_gate * tanh(gate / beta_gate) * sigmoid(gate)
//   up_half = beta_up   * tanh(up   / beta_up)
//   result  = situ_a * up_half
//
// gate and up are pinned in dst simultaneously, so the activation runs in one pass with no
// intermediate materialized to L1/DRAM. See api/compute/situ_glu.h for the kernel-facing API.
//
// Init: tanh_init claims all three vConstFloatPrgm registers, so the sigmoid half cannot use
// the stock reciprocal -- see _situ_glu_reciprocal_ below.

namespace ckernel::sfpu {

// Betas are compile-time so the kernel never divides and no LReg holds them.
struct SituGluConfigKimi {
    static constexpr float beta_gate = 4.0f;
    static constexpr float beta_up = 25.0f;
};

// Newton reciprocal with 2.0 as a literal. The stock sfpu_reciprocal_iter reads that
// constant from vConstFloatPrgm0, which tanh_init has loaded with a tanh coefficient.
// Identical to sfpu_reciprocal_iter for MAX_ITER >= 1, the only values instantiated here;
// it drops the stock MAX_ITER == 0 case, which returns the raw estimate. Keep in sync with recip.h.
template <int MAX_ITER>
sfpi_inline sfpi::vFloat _situ_glu_reciprocal_(const sfpi::vFloat x) {
    sfpi::vFloat y = sfpi::approx_recip(x);
    // t is negated so NaN detection is a sign check (comparisons against NaN are all
    // false, keeping the correct seed for x=0/inf). `- 0.0f` is SFPMAD shape and
    // preserves signed zero.
    sfpi::vFloat t = x * y - 2.0f;
    if constexpr (MAX_ITER > 1) {
        sfpi::vFloat y1 = y * -t - 0.0f;
        v_if(t < 0) {
            t = x * y1 - 2.0f;
            y = y1 * -t - 0.0f;
        }
        v_endif;
    } else {
        v_if(t < 0) { y = y * -t - 0.0f; }
        v_endif;
    }
    return y;
}

// sigmoid(x) = 1 / (1 + exp(-x)); both exp variants are free of vConstFloatPrgm.
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _situ_glu_sigmoid_(sfpi::vFloat x) {
    sfpi::vFloat exp_neg_x;
    if constexpr (is_fp32_dest_acc_en) {
        exp_neg_x = _sfpu_exp_accurate_<true>(-x);
    } else {
        exp_neg_x = _sfpu_exp_21f_bf16_<true>(-x);
    }
    return _situ_glu_reciprocal_<is_fp32_dest_acc_en ? 2 : 1>(1.0f + exp_neg_x);
}

/** @brief SiTU-GLU math policy (inputs: gate, up), shared by Dest and SrcS. */
template <bool IS_FP32, class Config = SituGluConfigKimi>
struct SituGluMath {
    using value_type = sfpi::vFloat;

    // One tanh init serves the whole op; the sigmoid half claims no vConstFloatPrgm.
    static void init_op() { tanh_init</*APPROXIMATION_MODE=*/false, /*is_fp32_dest_acc_en=*/false>(); }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat gate, sfpi::vFloat up) {
        constexpr float beta_gate = Config::beta_gate;
        constexpr float inv_beta_gate = 1.0f / Config::beta_gate;
        constexpr float beta_up = Config::beta_up;
        constexpr float inv_beta_up = 1.0f / Config::beta_up;

        // sigmoid takes the raw gate, not the capped value.
        sfpi::vFloat situ_a = _sfpu_softcap_(gate, beta_gate, inv_beta_gate) * _situ_glu_sigmoid_<IS_FP32>(gate);

        sfpi::vFloat result = situ_a * _sfpu_softcap_(up, beta_up, inv_beta_up);
        if constexpr (!IS_FP32) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/** @brief Math of op::SituGlu on Dest and SrcS. */
template <class Config, sfpi::DataLayout LAYOUT>
struct math_for<op::SituGlu<Config>, LAYOUT> {
    using type = SituGluMath<LAYOUT == sfpi::DataLayout::F32, Config>;
};

// SiTU-GLU over the gate and up Dest tiles into a result tile; call situ_glu_init first. Own loop: the row is long
// and the shared Dest loop would unroll it.
template <
    bool is_fp32_dest_acc_en,
    int ITERATIONS = 8,
    class Config = SituGluConfigKimi,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_situ_glu(
    const std::uint32_t gate_tile_idx, const std::uint32_t up_tile_idx, const std::uint32_t out_tile_idx) {
    using Math = SituGluMath<is_fp32_dest_acc_en, Config>;
    constexpr std::uint32_t dst_tile_size = 32;  // 32 rows per tile in SFPU addressing
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Operand gate{static_cast<int>(gate_tile_idx * dst_tile_size)};
    const Operand up{static_cast<int>(up_tile_idx * dst_tile_size)};
    const Operand out{static_cast<int>(out_tile_idx * dst_tile_size)};
    const auto setup = math_setup<Math>();

    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, out, gate, up);
        sfpi::dst_reg++;
    }
}

/** @brief Dest SiTU-GLU op type: the loop of @ref calculate_situ_glu, not unrolled; Tile32x32 only. */
template <bool IS_FP32, class Config, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SituGluMath<IS_FP32, Config>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SituGluMath<IS_FP32, Config>, LAYOUT, ITERATIONS, TILE_SHAPE>, 2 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static_assert(TILE_SHAPE == trisc::DstTileShape::Tile32x32, "calculate_situ_glu addresses 32x32 Dest tiles");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { SituGluMath<IS_FP32, Config>::init_op(); }
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        calculate_situ_glu<IS_FP32, ITERATIONS, Config, LAYOUT>(dst_index_in0, dst_index_in1, dst_index_out);
    }
};

inline void situ_glu_init() {
    // The init does not depend on the register width.
    SituGluMath<true /*IS_FP32*/>::init_op();
}

}  // namespace ckernel::sfpu

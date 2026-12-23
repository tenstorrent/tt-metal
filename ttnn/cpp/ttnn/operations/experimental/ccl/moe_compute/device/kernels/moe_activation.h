// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Expert activation on the packer's SFPU over DEST: dst 0 = act(W0 x) * (W1 x) for the first (W0, W1) pair, dst 2
// for the second (dst 1 and 3 hold W1 x). Shared by the ring kernel (compute.cpp) and the expert rows kernel.
#pragma once

#include "../hostdevcommon/config.hpp"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"

// Need these headers for running SFPU on PACK thread
#ifdef TRISC_PACK
#include "ckernel_sfpu_exp.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/moe_gpt/device/kernels/swiglu_sfpu.h"
#include "ckernel_sfpu_silu.h"
#include "ckernel_sfpu_binary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "ckernel_sfpu_gelu.h"
#endif

namespace moe_activation {

// Note GELU gets init'd at each iteration in its PackActivation specialization
template <ttnn::experimental::prim::detail::MoEActivationFunction activation>
inline void pack_init_activation() {};

template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::SWIGLU>() {
    PACK((llk_math_eltwise_binary_sfpu_swiglu_init()));
};

template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::CLAMPED_SILU>() {
    PACK((llk_math_eltwise_binary_sfpu_swiglu_init()));
};

template <>
inline void pack_init_activation<ttnn::experimental::prim::detail::MoEActivationFunction::SILU>() {
    PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (true /*APPROXIMATE*/)));
};

// kPairs = 1: only the first pair holds data -- the half block-column of a ring core with an odd gate/up column count.
// kBase: first DEST tile of the group (the pass of two row tiles keeps its second row at DEST 4..7).
template <ttnn::experimental::prim::detail::MoEActivationFunction activation, uint32_t kPairs, uint32_t kBase = 0>
struct PackActivation {
    static inline void compute() {}
};

template <uint32_t kPairs, uint32_t kBase>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::SILU, kPairs, kBase> {
    static inline void compute() {
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_silu,
            (DST_ACCUM_MODE, 8 /*ITERATIONS*/),
            kBase + 0 /*DST_IDX*/,
            ::ckernel::VectorMode::RC));
        if constexpr (kPairs == 2) {
            PACK(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_silu,
                (DST_ACCUM_MODE, 8 /*ITERATIONS*/),
                kBase + 2 /*DST_IDX*/,
                ::ckernel::VectorMode::RC));
        }

        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
            kBase + 0 /*DST_IN0*/,
            kBase + 1 /*DST_IN1*/,
            kBase + 0 /*DST_OUT*/,
            ::ckernel::VectorMode::RC)));
        if constexpr (kPairs == 2) {
            PACK((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_sfpu_binary,
                (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
                kBase + 2 /*DST_IN0*/,
                kBase + 3 /*DST_IN1*/,
                kBase + 2 /*DST_OUT*/,
                ::ckernel::VectorMode::RC)));
        }
    }
};

template <uint32_t kPairs, uint32_t kBase>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::SWIGLU, kPairs, kBase> {
    static inline void compute() {
        PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE>(kBase + 0, kBase + 1, kBase + 0)));
        if constexpr (kPairs == 2) {
            PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE>(kBase + 2, kBase + 3, kBase + 2)));
        }
    }
};

// silu(min(gate, limit)) * clamp(up, -limit, limit)
struct ClampedSiluConfig {
    static constexpr float alpha = 1.0f;
    static constexpr float clamp_limit =
        __builtin_bit_cast(float, get_named_compile_time_arg_val("activation_limit_bits"));
};

template <uint32_t kPairs, uint32_t kBase>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::CLAMPED_SILU, kPairs, kBase> {
    static inline void compute() {
        PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE, ClampedSiluConfig, /*AddUpBias=*/false>(
            kBase + 0, kBase + 1, kBase + 0)));
        if constexpr (kPairs == 2) {
            PACK((llk_math_eltwise_binary_sfpu_swiglu<DST_ACCUM_MODE, ClampedSiluConfig, /*AddUpBias=*/false>(
                kBase + 2, kBase + 3, kBase + 2)));
        }
    }
};

template <uint32_t kPairs, uint32_t kBase>
struct PackActivation<ttnn::experimental::prim::detail::MoEActivationFunction::GELU, kPairs, kBase> {
    static inline void compute() {
        // The binary MUL below clobbers the GELU LUT, so re-init it on every call.
        PACK((llk_math_eltwise_unary_sfpu_init<SfpuType::gelu>(ckernel::sfpu::gelu_init<true, DST_ACCUM_MODE>)));
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_gelu,
            (true /*APPROXIMATE*/, DST_ACCUM_MODE, 8 /*ITERATIONS*/),
            kBase + 0 /*DST_IDX*/,
            ::ckernel::VectorMode::RC));
        if constexpr (kPairs == 2) {
            PACK(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_gelu,
                (true /*APPROXIMATE*/, DST_ACCUM_MODE, 8 /*ITERATIONS*/),
                kBase + 2 /*DST_IDX*/,
                ::ckernel::VectorMode::RC));
        }

        PACK((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
            kBase + 0 /*DST_IN0*/,
            kBase + 1 /*DST_IN1*/,
            kBase + 0 /*DST_OUT*/,
            ::ckernel::VectorMode::RC)));
        if constexpr (kPairs == 2) {
            PACK((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_sfpu_binary,
                (true /*APPROXIMATE*/, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
                kBase + 2 /*DST_IN0*/,
                kBase + 3 /*DST_IN1*/,
                kBase + 2 /*DST_OUT*/,
                ::ckernel::VectorMode::RC)));
        }
    }
};

}  // namespace moe_activation

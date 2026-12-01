// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d — fused SFPU activation (compute kernels only). Applied on the MATH thread to the final DEST
// tiles of an output subblock (after the bias K-block, before the final pack), so every output path (TILE
// out, RM out through the partials, rowstream, block2d) runs it at the same point. ReLU stays the packer
// ReLU (no SFPU pass).
// Not the matmul helper's packer-thread Activation slot: SQRT has no KernelActivation kind, and the raw
// rowstream / block2d loops have no helper slot; one mechanism keeps the paths identical. The init only
// programs ADDR_MOD_7 (matmul owns 0..6), so the matmul state survives it.
#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"

namespace gen_conv2d {

// Host: gen_conv2d_program_descriptor.SFPU_ACTIVATIONS.
enum SfpuAct : uint32_t {
    ACT_NONE = 0,
    ACT_SILU = 1,
    ACT_GELU = 2,
    ACT_SIGMOID = 3,
    ACT_TANH = 4,
    ACT_SQRT = 5,
    ACT_RELU6 = 6,
    ACT_HARDSIGMOID = 7,
    ACT_EXP = 8,
    ACT_LOG = 9,
    ACT_ABS = 10,
    ACT_SIGN = 11,
    ACT_RECIP = 12,
    ACT_RSQRT = 13,
    ACT_GELU_TANH = 14,
};

template <uint32_t act>
ALWI void apply_sfpu_activation(uint32_t num_tiles) {
    if constexpr (act == ACT_SILU) {
        silu_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            silu_tile(i);
        }
    } else if constexpr (act == ACT_GELU) {
        gelu_tile_init<false>();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            gelu_tile<false>(i);
        }
    } else if constexpr (act == ACT_SIGMOID) {
        sigmoid_tile_init<false>();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            sigmoid_tile<VectorMode::RC, false>(i);
        }
    } else if constexpr (act == ACT_TANH) {
        tanh_tile_init<false>();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            tanh_tile<false>(i);
        }
    } else if constexpr (act == ACT_SQRT) {
        sqrt_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            sqrt_tile<false>(i);
        }
    } else if constexpr (act == ACT_RELU6) {
        relu_max_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            relu_max_tile(i, 0x40c00000u);  // 6.0f
        }
    } else if constexpr (act == ACT_HARDSIGMOID) {
        hardsigmoid_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            hardsigmoid_tile(i);
        }
    } else if constexpr (act == ACT_EXP) {
        exp_tile_init<false>();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            exp_tile<false>(i);
        }
    } else if constexpr (act == ACT_LOG) {
        log_tile_init<false>();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            log_tile<false>(i);
        }
    } else if constexpr (act == ACT_ABS) {
        abs_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            abs_tile(i);
        }
    } else if constexpr (act == ACT_SIGN) {
        sign_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            sign_tile(i);
        }
    } else if constexpr (act == ACT_RECIP) {
        recip_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            recip_tile(i);
        }
    } else if constexpr (act == ACT_RSQRT) {
        rsqrt_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            rsqrt_tile(i);
        }
    } else if constexpr (act == ACT_GELU_TANH) {
        gelu_tanh_tile_init();
        for (uint32_t i = 0; i < num_tiles; ++i) {
            gelu_tanh_tile(i);
        }
    }
}

}  // namespace gen_conv2d

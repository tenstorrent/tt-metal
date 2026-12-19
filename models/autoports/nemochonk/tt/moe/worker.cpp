// SPDX-License-Identifier: Apache-2.0
// A core runs a fixed role for the program. Shared workers reuse the FPU for
// the expansion from the reduced latent. Latent input workers also accumulate
// ten expert down projections. Gate outputs stay in fp32 through selection.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t shared = 0, gate = 1, latent = 2, expert = 3;
constexpr uint32_t role = get_compile_time_arg_val(0);

#include "decode_projection.hpp"
#include "activation.hpp"
#include "expert_math.hpp"
#ifdef NEMO_FFN_TP
#include "../kernels/ffn_tp.hpp"
#endif
#if NEMO_ROUTED_PRECISION & 4
#include "../kernels/routed_tp.hpp"
#endif
#include "gate_math.hpp"

template <uint32_t x, uint32_t w, uint32_t kt>
void dot() {
    cb_wait_front(w, kt);
    if constexpr (role == expert || (role == latent && x == 2)) {
        expert_stripe<x, w, kt>(0);
    } else {
        for (uint32_t k = 0; k < kt; ++k) {
            matmul_tiles(x, w, k, k, gate_dst(k));
        }
    }
#ifdef NEMO_GATE_CORRECTION
    if constexpr (split_projection && x == 0) {
        for (uint32_t k = 0; k < kt; ++k) {
            matmul_tiles(x, w, k + kt, k, gate_dst(k + kt));
        }
    }
#endif
    cb_pop_front(w, kt);
}

template <uint32_t out>
void emit() {
    tile_regs_commit();
    cb_reserve_back(out, 1);
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
}

#ifndef NEMO_INPUT_GROUPS
#define NEMO_INPUT_GROUPS 0
#endif

void kernel_main() {
    if constexpr (role == expert) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
        cb_wait_front(0, 24);
        for (uint32_t e = 0; e < 10; ++e) {
#ifdef NEMO_SPLIT_EXPERT
            if (e) {
#ifdef NEMO_FAST_DUAL
                reconfig_data_format_srca_skip_int8(1);
#else
                reconfig_data_format<SrcOrder::Reverse>(0, 1);
#endif
            }
#endif
            expert_init(0, 1, NEMO_INPUT_GROUPS);
            tile_regs_acquire();
            dot<0, 1, 24>();
#ifdef NEMO_SPLIT_EXPERT
#ifdef NEMO_FAST_DUAL
            reconfig_data_format_srca_skip_int8(10);
#else
            reconfig_data_format<SrcOrder::Reverse>(0, 10);
            expert_init(0, 10, 1);
#endif
            dot<0, 10, 24>();
#endif
            activate_expert();
            emit<16>();
        }
        cb_pop_front(0, 24);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
        matmul_init(0, 1);
        constexpr uint32_t cols = reader_tiles;
#ifdef NEMO_PRIOR_INPUT
        if constexpr (role != latent) {
#endif
            cb_wait_front(0, cols);
            tile_regs_acquire();
#ifdef NEMO_AHEAD
            static_assert(role == gate || role == latent);
            constexpr uint32_t prefix = NEMO_AHEAD;
            cb_wait_front(8, prefix);
            for (uint32_t k = 0; k < prefix; ++k) {
                matmul_tiles(0, 8, k, k, gate_dst(k));
            }
            cb_wait_front(1, 96 - prefix);
            for (uint32_t k = prefix; k < 96; ++k) {
                matmul_tiles(0, 1, k, k - prefix, gate_dst(k));
            }
#ifdef NEMO_GATE_CORRECTION
            if constexpr (split_projection) {
                for (uint32_t k = 0; k < prefix; ++k) {
                    matmul_tiles(0, 8, k + 96, k, gate_dst(k + 96));
                }
                for (uint32_t k = prefix; k < 96; ++k) {
                    matmul_tiles(0, 1, k + 96, k - prefix, gate_dst(k + 96));
                }
            }
#endif
            cb_pop_front(8, prefix);
            cb_pop_front(1, 96 - prefix);
#else
        dot<0, 1, 96>();
#endif
            if constexpr (role == shared) {
                activate();
            }
            if constexpr (role == gate) {
                gate_sigmoid();
            }
            round_projection();
            emit<16>();
            cb_pop_front(0, cols);
#ifdef NEMO_PRIOR_INPUT
        }
#endif
#ifdef NEMO_PRIOR_OUTPUT
        return;
#endif
        if constexpr (role == shared) {
#ifdef NEMO_WIDE_SHARED
            pack_reconfig_data_format(17);
#endif
#if defined(NEMO_SHARED_W1_BFP) || defined(NEMO_WIDE_SHARED)
            reconfig_data_format<SrcOrder::Reverse>(2, 3);
#endif
            matmul_init(2, 3);
            cb_wait_front(2, 32);
            for (uint32_t c = 0; c < 3; ++c) {
                tile_regs_acquire();
                dot<2, 3, 32>();
#ifdef NEMO_FFN_TP
                ffn_tp::send();
#endif
                emit<17>();
            }
            cb_pop_front(2, 32);
#ifdef NEMO_WIDE_SHARED
            reconfig_data_format<SrcOrder::Reverse>(4, 5);
            matmul_init(4, 5);
#endif
            cb_wait_front(4, 24);
            for (uint32_t c = 0; c < 3; ++c) {
                tile_regs_acquire();
                dot<4, 5, 24>();
                emit<18>();
            }
            cb_pop_front(4, 24);
        }
        if constexpr (role == latent) {
            // W2 and TP partials keep the BF16 page format even when W1 reads TF32.
            if constexpr (latent_bytes == 128) {
                pack_reconfig_data_format(17);
            }
            reconfig_data_format<SrcOrder::Reverse>(2, 3);
            expert_init(2, 3, NEMO_INPUT_GROUPS);
            tile_regs_acquire();
            for (uint32_t e = 0; e < 10; ++e) {
                cb_wait_front(2, 32);
#ifdef NEMO_SPLIT_EXPERT
                if (e) {
#ifdef NEMO_FAST_DUAL
                    reconfig_data_format_srca_skip_int8(3);
#else
                    reconfig_data_format<SrcOrder::Reverse>(2, 3);
                    expert_init(2, 3, 1);
#endif
                }
#endif
                dot<2, 3, 32>();
#ifdef NEMO_SPLIT_EXPERT
#ifdef NEMO_FAST_DUAL
                reconfig_data_format_srca_skip_int8(10);
#else
                reconfig_data_format<SrcOrder::Reverse>(2, 10);
                expert_init(2, 10, 1);
#endif
                dot<2, 10, 32>();
#endif
                cb_pop_front(2, 32);
            }
#if NEMO_ROUTED_PRECISION & 4
            routed_tp::send();
#endif
            emit<17>();
        }
    }
}

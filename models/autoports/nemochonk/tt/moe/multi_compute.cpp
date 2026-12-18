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

#include "multi.hpp"

#include "activation.hpp"
#include "expert_math.hpp"
#ifdef NEMO_PARALLEL_SHORTCUT
#include "../terminal/readout.hpp"
#endif

template <uint32_t x, uint32_t w, uint32_t tiles>
inline void expert_stripe(uint32_t offset) {
#ifdef NEMO_STRIPE_UNPACK
    UNPACK((llk_unpack_AB_custom_mm(x, w, 0, offset, tiles)));
    MATH((llk_math_matmul<dual_math::fidelity<2>, MM_THROTTLE>(0, 1, 1, tiles)));
#else
    for (uint32_t k = 0; k < tiles; ++k) {
        expert_tile(x, w, k, offset + k);
    }
#endif
}

template <uint32_t x, uint32_t w, uint32_t kt>
void dot() {
#if NEMO_REUSE
    cb_wait_front(8, 1);
    uint32_t offset = 0;
    UNPACK(({
        const uint32_t ptr = get_local_cb_interface(8).fifo_rd_ptr << 4;
        offset = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ptr);
    }));
#ifdef NEMO_ONE_K_PROBE
    constexpr uint32_t tiles = 1;
#else
    constexpr uint32_t tiles = kt;
#endif
    expert_stripe<x, w, tiles>(offset);
#ifdef NEMO_SPLIT_EXPERT
    // Both tiles unpack to the same exponent family, transpose and geometry.
#ifdef NEMO_FAST_DUAL
    reconfig_data_format_srca_skip_int8(14);
#else
    reconfig_data_format<SrcOrder::Reverse>(x, 14);
    expert_init(x, 14, 1);
#endif
    expert_stripe<x, 14, tiles>(offset);
#ifdef NEMO_FAST_DUAL
    reconfig_data_format_srca_skip_int8(w);
#else
    reconfig_data_format<SrcOrder::Reverse>(x, w);
    if constexpr (!routed) {
        expert_init(x, w, 1);
    }
#endif
#endif
    cb_pop_front(8, 1);
#else
    cb_wait_front(w, kt);
    for (uint32_t k = 0; k < kt; ++k) {
        expert_tile(x, w, k, k);
    }
    cb_pop_front(w, kt);
#endif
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

template <uint32_t x, uint32_t w, uint32_t kt, uint32_t out, bool transpose = false>
void reused() {
    cb_wait_front(w, kt);
    for (uint32_t u = 0; u < batch; ++u) {
        matmul_init(x, w);
        tile_regs_acquire();
        constexpr uint32_t columns = x == 0 ? reader_tiles : kt;
        for (uint32_t k = 0; k < columns; ++k) {
            matmul_tiles(x, w, transpose ? k * batch + u : u * columns + k, k % kt, 0);
        }
        if constexpr (role == shared && x == 0) {
            activate();
        }
        if constexpr (role == gate && x == 0) {
            sigmoid_tile_init();
            sigmoid_tile(0);
        }
        emit<out>();
    }
    cb_pop_front(w, kt);
}

#ifndef NEMO_INPUT_GROUPS
#define NEMO_INPUT_GROUPS 0
#endif

void kernel_main() {
#ifdef NEMO_PARALLEL_SHORTCUT
    static_assert(role == expert);
    if (get_arg_val<uint32_t>(3) < batch) {
        normalize_residual<1, false, 0, false, 32>();
    }
#endif
    if constexpr (role != expert) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#if NEMO_MOE_STRIPE
        cb_wait_front(0, activation_offset + groups * reader_tiles);
        cb_wait_front(1, 96);
        for (uint32_t g = 0; g < groups; ++g) {
            matmul_init(0, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < reader_tiles; ++k) {
                matmul_tiles(0, 1, activation_offset + g * reader_tiles + k, k % 96, 0);
            }
            if constexpr (role == gate) {
                sigmoid_tile_init();
                sigmoid_tile(0);
            }
            emit<16>();
        }
        cb_pop_front(1, 96);
        cb_pop_front(0, activation_offset + groups * reader_tiles);
#else
        cb_wait_front(0, batch * reader_tiles);
        reused<0, 1, 96, 16>();
        cb_pop_front(0, batch * reader_tiles);
#endif
    }
    if constexpr (role == shared) {
#ifdef NEMO_SHARED_W1_BFP
        reconfig_data_format<SrcOrder::Reverse>(2, 3);
#endif
        cb_wait_front(2, batch * 32);
        for (uint32_t c = 0; c < 3; ++c) {
            reused<2, 3, 32, 17, true>();
        }
        cb_pop_front(2, batch * 32);
#ifdef NEMO_MOE_TILED_OUT
        constexpr uint32_t tiles = batch / 8;
        compute_kernel_hw_startup<SrcOrder::Reverse>(4, 5, 18);
        pack_reconfig_data_format(18);
        matmul_init(4, 5);
        cb_wait_front(4, tiles * 24);
        cb_wait_front(5, 72);
        for (uint32_t c = 0; c < 3; ++c) {
            tile_regs_acquire();
            for (uint32_t g = 0; g < tiles; ++g) {
                for (uint32_t k = 0; k < 24; ++k) {
                    matmul_tiles(4, 5, g * 24 + k, c * 24 + k, g);
                }
            }
            tile_regs_commit();
            cb_reserve_back(18, tiles);
            tile_regs_wait();
            for (uint32_t i = 0; i < tiles; ++i) {
                pack_tile(i, 18);
            }
            tile_regs_release();
            cb_push_back(18, tiles);
        }
        cb_pop_front(5, 72);
        cb_pop_front(4, tiles * 24);
#else
        cb_wait_front(4, batch * 24);
        for (uint32_t c = 0; c < 3; ++c) {
            reused<4, 5, 24, 18>();
        }
        cb_pop_front(4, batch * 24);
#endif
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(2, 3, 17);
        pack_reconfig_data_format(17);
#ifdef NEMO_SKIP_INACTIVE
        const uint32_t idle = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId);
#endif
        if constexpr (routed) {
#ifdef NEMO_STEADY_UP
            // Blackhole tanh operates on ADDR_MOD_7. The row matmul
            // configuration uses only modifiers 0..6 and remains live.
#if NEMO_STEADY_UP == 2
            tanh_tile_init();
#endif
            expert_init(2, 3, NEMO_INPUT_GROUPS);
#endif
            for (uint32_t u = 0; u < batch; ++u) {
                cb_wait_front(2, 24);
                for (uint32_t e = 0; e < 10; ++e) {
#ifdef NEMO_SKIP_INACTIVE
                    if (e && (idle & (1u << u))) {
                        // Preserve the producer's lookahead and slot lifetime.
                        cb_wait_front(8, 1);
                        cb_pop_front(8, 1);
                        continue;
                    }
#endif
#ifndef NEMO_STEADY_UP
                    expert_init(2, 3, NEMO_INPUT_GROUPS);
#endif
                    tile_regs_acquire();
                    dot<2, 3, 24>();
                    activate_expert();
                    emit<17>();
                }
                cb_pop_front(2, 24);
            }
        } else {
            expert_init(2, 3, NEMO_INPUT_GROUPS);
            for (uint32_t u = 0; u < batch; ++u) {
                tile_regs_acquire();
                for (uint32_t e = 0; e < 10; ++e) {
                    cb_wait_front(2, 32);
#ifdef NEMO_SKIP_INACTIVE
                    // The first term has a zero gate on idle rows and
                    // initializes the entire result tile to a finite value.
                    if (e && (idle & (1u << u))) {
                        cb_wait_front(8, 1);
                        cb_pop_front(8, 1);
                    } else
#endif
                    {
                        dot<2, 3, 32>();
                    }
                    cb_pop_front(2, 32);
                }
                emit<17>();
            }
        }
    }
}

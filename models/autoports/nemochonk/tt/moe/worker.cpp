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

void activate() {
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3d800000);
    tanh_tile_init();
    tanh_tile(0);
    relu_tile_init();
    relu_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x43800000);
}

template <uint32_t x, uint32_t w, uint32_t kt>
void dot() {
    cb_wait_front(w, kt);
    for (uint32_t k = 0; k < kt; ++k) {
        matmul_tiles(x, w, k, k, 0);
    }
#ifdef NEMO_GATE_CORRECTION
    if constexpr (role == gate) {
        for (uint32_t k = 0; k < kt; ++k) {
            matmul_tiles(x, w, k + kt, k, 0);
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

void kernel_main() {
    if constexpr (role == expert) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
        cb_wait_front(0, 24);
        for (uint32_t e = 0; e < 10; ++e) {
            matmul_init(0, 1);
            tile_regs_acquire();
            dot<0, 1, 24>();
            activate();
            uint32_t score = 0;
            MATH(score = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
            binop_with_scalar_tile_init();
            mul_unary_tile(0, score);
            emit<16>();
        }
        cb_pop_front(0, 24);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
        matmul_init(0, 1);
#ifdef NEMO_GATE_CORRECTION
        constexpr uint32_t cols = role == gate ? 192 : 96;
#else
        constexpr uint32_t cols = 96;
#endif
        cb_wait_front(0, cols);
        tile_regs_acquire();
        dot<0, 1, 96>();
        if constexpr (role == shared) {
            activate();
        }
        if constexpr (role == gate) {
            sigmoid_tile_init();
            sigmoid_tile(0);
        }
        emit<16>();
        cb_pop_front(0, cols);
        if constexpr (role == shared) {
            matmul_init(2, 3);
            cb_wait_front(2, 32);
            for (uint32_t c = 0; c < 3; ++c) {
                tile_regs_acquire();
                dot<2, 3, 32>();
                emit<17>();
            }
            cb_pop_front(2, 32);
            cb_wait_front(4, 24);
            for (uint32_t c = 0; c < 3; ++c) {
                tile_regs_acquire();
                dot<4, 5, 24>();
                emit<18>();
            }
            cb_pop_front(4, 24);
        }
        if constexpr (role == latent) {
            reconfig_data_format<SrcOrder::Reverse>(2, 3);
            matmul_init(2, 3);
            tile_regs_acquire();
            for (uint32_t e = 0; e < 10; ++e) {
                cb_wait_front(2, 32);
                dot<2, 3, 32>();
                cb_pop_front(2, 32);
            }
            emit<17>();
        }
    }
}

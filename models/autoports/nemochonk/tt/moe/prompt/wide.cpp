// SPDX-License-Identifier: Apache-2.0
// Parallel per-row processing: dual wide readers, weighted expert sum,
// TP4 latent normalization and shared+routed three-stream residual update.
#include "../../gdp/connection/wide.hpp"

namespace {
constexpr uint32_t products = 18, partial = 19, latent = 17, gamma_latent = 16, normed = 15, expanded = 14;

void sum_projections() {
    cb_wait_front(products, 10);
    cb_reserve_back(partial, 1);
    compute_kernel_hw_startup(products, products, partial);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 10; ++i) {
        copy_init(products);
        copy_tile(products, i, i != 0);
        uint32_t weight = 0;
        MATH(weight = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
        binop_with_scalar_tile_init();
        mul_unary_tile(i != 0, weight);
        if (i) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    emit(partial, 1);
    cb_push_back(partial, 1);
    cb_pop_front(products, 10);
}

void normalize_latent(uint32_t row) {
    compute_kernel_hw_startup(received, received, latent);
    cb_reserve_back(latent, 1);
    tile_regs_acquire();
    copy_init(received);
    for (uint32_t r = 0; r < 4; ++r) {
        copy_tile(received, row * 16 + r * 4 + 3, r);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    emit(latent, 1);
    cb_push_back(latent, 1);
    cb_wait_front(latent, 1);
    cb_reserve_back(squares, 1);
    tile_regs_acquire();
    mul_init(latent, latent);
    mul_tiles(latent, latent, 0, 0, 0);
    emit(squares, 1);
    cb_push_back(squares, 1);
    cb_wait_front(squares, 1);
    cb_reserve_back(inv, 1);
    compute_kernel_hw_startup(squares, scaler, inv);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(squares, scaler, inv);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(squares, scaler, 0, 0, 0);
    reduce_uninit(squares);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3aaaaaab);
    add_unary_tile(0, 0x3727c5ac);
    rsqrt_tile_init();
    rsqrt_tile(0);
    emit(inv, 1);
    cb_push_back(inv, 1);
    cb_pop_front(squares, 1);
    cb_wait_front(inv, 1);
    cb_reserve_back(normed, 1);
    compute_kernel_hw_startup(latent, inv, normed);
    tile_regs_acquire();
    mul_bcast_scalar_init(latent, inv);
    mul_tiles_bcast_scalar(latent, inv, 0, 0, 0);
    copy_init(gamma_latent);
    copy_tile(gamma_latent, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    emit(normed, 1);
    cb_push_back(normed, 1);
    cb_pop_front(inv, 1);
    cb_pop_front(latent, 1);
}
}  // namespace
void kernel_main() {
    const auto count = get_arg_val<uint32_t>(9);
    cb_wait_front(scaler, 1);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        cb_wait_front(gamma_w, 3);
        for (uint32_t i = 0; i < count; ++i) {
            if (pass == 0) {
                mix<10>();
            } else {
                mix<>();
            }
        }
        cb_pop_front(gamma_w, 3);
    }
#ifndef NEMO_STREAM_TAIL
    for (uint32_t i = 0; i < count; ++i) {
        sum_projections();
    }
#endif
    cb_wait_front(gamma_latent, 1);
    constexpr uint32_t panel = NEMO_MOE_WINDOW / 16;
    for (uint32_t base = 0; base < count; base += panel) {
        const uint32_t window = count - base < panel ? count - base : panel;
#ifdef NEMO_STREAM_TAIL
        for (uint32_t i = 0; i < window; ++i) {
            sum_projections();
        }
#endif
        cb_wait_front(received, 16 * window);
        for (uint32_t i = 0; i < window; ++i) {
            normalize_latent(i);
        }
        compute_kernel_hw_startup(received, res, out);
        for (uint32_t i = 0; i < window; ++i) {
            cb_wait_front(expanded, 3);
            combine<true>();
            cb_pop_front(expanded, 3);
        }
    }
    cb_pop_front(gamma_latent, 1);
    cb_pop_front(scaler, 1);
}

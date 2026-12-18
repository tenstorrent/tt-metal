// SPDX-License-Identifier: Apache-2.0
// Row-parallel variant of tt/kernels/wide_compute.cpp.
#include "../prefill/common.hpp"

namespace {
constexpr uint32_t res = 3, received = 4, gamma_w = 5, scaler = 6, weighted = 7, squares = 8, inv = 9, x = 10,
                   scaled = 11, out = 12, update = 13;
ALWI void mix() {
    compute_kernel_hw_startup(res, res, weighted);
    cb_wait_front(res, 9);
    cb_reserve_back(weighted, 3);
    copy_init(res);
    for (uint32_t t = 0; t < 3; ++t) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(res, 3 * j + t, j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 3; ++j) {
            mul_unary_tile(j, get_arg_val<uint32_t>(j));
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        emit(weighted, 1);
    }
    cb_push_back(weighted, 3);
    cb_pop_front(res, 9);
    cb_wait_front(weighted, 3);
    cb_reserve_back(scaled, 3);
    tile_regs_acquire();
    mul_init(weighted, gamma_w);
    for (uint32_t t = 0; t < 3; ++t) {
        mul_tiles(weighted, gamma_w, t, t, t);
    }
    emit(scaled, 3);
    cb_push_back(scaled, 3);

    cb_reserve_back(squares, 1);
    tile_regs_acquire();
    mul_init(weighted, weighted);
    for (uint32_t t = 0; t < 3; ++t) {
        mul_tiles(weighted, weighted, t, t, t);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(0, 2, 0);
    emit(squares, 1);
    cb_push_back(squares, 1);
    cb_pop_front(weighted, 3);

    cb_wait_front(squares, 1);
    cb_reserve_back(inv, 1);
    compute_kernel_hw_startup(squares, scaler, inv);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(squares, scaler, inv);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(squares, scaler, 0, 0, 0);
    reduce_uninit(squares);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x39aaaaab);
    add_unary_tile(0, 0x3727c5ac);
    rsqrt_tile_init();
    rsqrt_tile(0);
    emit(inv, 1);
    cb_push_back(inv, 1);
    cb_pop_front(squares, 1);
    cb_wait_front(inv, 1);
    cb_wait_front(scaled, 3);
    cb_reserve_back(x, 3);
    compute_kernel_hw_startup(scaled, inv, x);
    tile_regs_acquire();
    mul_bcast_scalar_init(scaled, inv);
    for (uint32_t t = 0; t < 3; ++t) {
        mul_tiles_bcast_scalar(scaled, inv, t, 0, t);
    }
    emit(x, 3);
    cb_push_back(x, 3);
    cb_pop_front(scaled, 3);
    cb_pop_front(inv, 1);
}

ALWI void combine() {
    cb_wait_front(received, 12);
    cb_reserve_back(update, 3);
    copy_init(received);
    for (uint32_t t = 0; t < 3; ++t) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(received, 3 * j + t, j);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        emit(update, 1);
    }
    cb_push_back(update, 3);
    cb_pop_front(received, 12);

    cb_wait_front(update, 3);
    cb_wait_front(res, 9);
    cb_reserve_back(out, 9);
    for (uint32_t j = 0; j < 3; ++j) {
        tile_regs_acquire();
        copy_init(res);
        for (uint32_t t = 0; t < 3; ++t) {
            copy_tile(res, j * 3 + t, t);
        }
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < 3; ++t) {
            mul_unary_tile(t, get_arg_val<uint32_t>(j + 3));
        }
        for (uint32_t t = 0; t < 3; ++t) {
            copy_init(update);
            copy_tile(update, t, 3);
            binop_with_scalar_tile_init();
            mul_unary_tile(3, get_arg_val<uint32_t>(j + 6));
            add_binary_tile_init();
            add_binary_tile(t, 3, t);
        }
        emit(out, 3);
    }
    cb_push_back(out, 9);
    cb_pop_front(res, 9);
    cb_pop_front(update, 3);
}
}  // namespace

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(9);
    if constexpr (get_compile_time_arg_val(0)) {
        cb_wait_front(gamma_w, 3);
        cb_wait_front(scaler, 1);
        for (uint32_t i = 0; i < count; ++i) {
            mix();
        }
        cb_pop_front(gamma_w, 3);
        cb_pop_front(scaler, 1);
    }
    if constexpr (get_compile_time_arg_val(1)) {
        compute_kernel_hw_startup(received, res, out);
        for (uint32_t i = 0; i < count; ++i) {
            combine();
        }
    }
}

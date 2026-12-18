// SPDX-License-Identifier: Apache-2.0
// One core per local head. State uses separate exact unpack and matmul views as in
// fused_recurrent_gated_delta_rule_exact. Packed QKV convolution uses one flat tile.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

using namespace ckernel;
namespace {
constexpr uint32_t taps = 21, data = 22, activated = 23, vector_exact = 24, logits = 25, factors = 26;
constexpr uint32_t initial = 27, state = 28, exact = 29, final_state = 30, unit = 31, column = 32, delta = 33;
constexpr uint32_t squares = 34, statistic = 35, scaler = 36, gated = 37, output = 38, vectors = 39;

ALWI void emit(uint32_t dest, uint32_t count, uint32_t first = 0) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dest);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(first + i, dest);
    }
    tile_regs_release();
}

ALWI void conv() {
    cb_wait_front(data, 4);
    cb_reserve_back(activated, 1);
    reconfig_data_format(data, taps);
    mul_init(data, taps);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) {
        mul_tiles(data, taps, i, i, i);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    silu_tile_init();
    silu_tile(0);
    emit(activated, 1);
    cb_push_back(activated, 1);
    cb_pop_front(data, 4);
}

ALWI void gates() {
    cb_wait_front(logits, 6);
    cb_reserve_back(factors, 4);
    reconfig_data_format_srca(logits);
    unary_bcast_init<BroadcastType::SCALAR>(logits);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 3; ++i) {
        unary_bcast<BroadcastType::SCALAR>(logits, i, i);
    }
    sigmoid_tile_init<false>();
    for (uint32_t i = 0; i < 3; ++i) {
        sigmoid_tile<VectorMode::RC, false>(i);
    }
    emit(factors, 3);
    tile_regs_acquire();
    unary_bcast<BroadcastType::SCALAR>(logits, 3, 0);
    unary_bcast<BroadcastType::SCALAR>(logits, 4, 1);
    unary_bcast<BroadcastType::SCALAR>(logits, 5, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3f800000, 0x3f800000, 0x41a00000);
    exp_tile_init<false>();
    exp_tile<false>(1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0xbf800000);
    exp_tile_init<false>();
    exp_tile<false>(0);
    emit(factors, 1);
    cb_push_back(factors, 4);
    cb_pop_front(logits, 6);
}

// Compute an inverse norm on row zero, summing across either 128 or 64 values.
template <bool rms>
ALWI void inverse_norm(uint32_t source, uint32_t first) {
    constexpr int count = rms ? 2 : 4;
    cb_reserve_back(squares, 1);
    tile_regs_acquire();
    reconfig_data_format(source, source);
    mul_init(source, source);
    for (uint32_t i = 0; i < count; ++i) {
        mul_tiles(source, source, first + i, first + i, i);
    }
    add_binary_tile_init();
    for (uint32_t i = 1; i < count; ++i) {
        add_binary_tile(0, i, 0);
    }
    emit(squares, 1);
    cb_push_back(squares, 1);
    cb_wait_front(squares, 1);
    cb_reserve_back(statistic, 1);
    reconfig_data_format(scaler, squares);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(squares, scaler, statistic);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(squares, scaler, 0, 0, 0);
    binop_with_scalar_tile_init();
    if constexpr (rms) {
        mul_unary_tile(0, 0x3c800000);  // 1/64
    }
    add_unary_tile(0, rms ? 0x3727c5ac : 0x358637bd);
    rsqrt_tile_init();
    rsqrt_tile(0);
    emit(statistic, 1);
    reduce_uninit(squares);
    cb_pop_front(squares, 1);
    cb_push_back(statistic, 1);
    cb_wait_front(statistic, 1);
}

// Ping-pong the eight [K=128,V=64] tiles. Queue 28 is a matmul view, 29 the exact
// FP32 view. The writer gets the second half of this allocation after update 3.
ALWI void decay_state() {
    cb_wait_front(initial, 8);
    cb_reserve_back(final_state, 16);
    cb_reserve_back(state, 8);
    cb_reserve_back(exact, 8);
    reconfig_data_format_srca(initial);
    copy_init(initial);
    mul_binary_tile_init();
    for (uint32_t i = 0; i < 8; i += 2) {
        tile_regs_acquire();
        copy_tile(initial, i, 0);
        copy_tile(initial, i + 1, 1);
        copy_tile(factors, 3, 2);
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        emit(state, 2);
    }
    cb_pop_front(initial, 8);
    cb_push_back(state, 8);
    cb_push_back(exact, 8);
}

ALWI void normalize(uint32_t first) {
    inverse_norm<false>(vectors, first);
    cb_reserve_back(unit, 4);
    tile_regs_acquire();
    reconfig_data_format(vectors, statistic);
    mul_bcast_scalar_init(vectors, statistic);
    for (uint32_t i = 0; i < 4; ++i) {
        mul_tiles_bcast_scalar(vectors, statistic, first + i, 0, i);
    }
    emit(unit, 4);
    cb_push_back(unit, 4);
    cb_pop_front(statistic, 1);
    cb_wait_front(unit, 4);
}

// Apply a normalized [1,128] vector to the current state. Keep the two
// resulting row tiles in DST for the subsequent subtraction or output gate.
ALWI void read_state() {
    cb_wait_front(state, 8);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(unit, state);
    matmul_init(unit, state);
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            matmul_tiles(unit, state, i, i * 2 + j, j);
        }
    }
}

ALWI void update(uint32_t r) {
    normalize(4 * (r + 1));
    cb_reserve_back(delta, 2);
    read_state();
    reconfig_data_format_srca(vector_exact);
    copy_init(vector_exact);
    copy_tile(vector_exact, 16 + 2 * r, 2);
    copy_tile(vector_exact, 17 + 2 * r, 3);
    sub_binary_tile_init();
    sub_binary_tile(2, 0, 2);
    sub_binary_tile(3, 1, 3);
    copy_tile(factors, r, 0);
    mul_binary_tile_init();
    mul_binary_tile(2, 0, 2);
    mul_binary_tile(3, 0, 3);
    emit(delta, 2, 2);
    cb_push_back(delta, 2);
    cb_reserve_back(column, 4);
    reconfig_data_format_srca(unit);
    transpose_init(unit);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) {
        transpose_tile(unit, i, i);
    }
    emit(column, 4);
    cb_push_back(column, 4);
    cb_pop_front(unit, 4);
    cb_wait_front(exact, 8);
    cb_wait_front(column, 4);
    cb_wait_front(delta, 2);
    cb_reserve_back(state, 8);
    cb_reserve_back(exact, 8);
    for (uint32_t start = 0; start < 8; start += 4) {
        tile_regs_acquire();
        reconfig_data_format_srca(exact);
        copy_init(exact);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(exact, start + i, i);
        }
        reconfig_data_format<SrcOrder::Reverse>(column, delta);
        matmul_init(column, delta);
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_tiles(column, delta, (start + i) / 2, i % 2, i);
        }
        emit(state, 4);
    }
    cb_pop_front(state, 8);
    cb_pop_front(exact, 8);
    cb_push_back(state, 8);
    cb_push_back(exact, 8);
    cb_pop_front(column, 4);
    cb_pop_front(delta, 2);
}

ALWI void finish() {
    normalize(0);
    cb_reserve_back(gated, 2);
    read_state();
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < 2; ++i) {
        mul_unary_tile(i, 0x3db504f3);  // 1/sqrt(128)
    }
    reconfig_data_format_srca(vector_exact);
    copy_init(vector_exact);
    for (uint32_t i = 0; i < 2; ++i) {
        copy_tile(vector_exact, 22 + i, 2 + i);
    }
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 3, 1);
    emit(gated, 2);
    cb_push_back(gated, 2);
    cb_pop_front(unit, 4);
    cb_pop_front(state, 8);
    cb_wait_front(exact, 8);
    cb_pop_front(exact, 8);
    cb_push_back(final_state, 16);

    cb_wait_front(gated, 2);
    inverse_norm<true>(gated, 0);
    cb_reserve_back(output, 2);
    tile_regs_acquire();
    reconfig_data_format(gated, statistic);
    mul_bcast_scalar_init(gated, statistic);
    for (uint32_t i = 0; i < 2; ++i) {
        mul_tiles_bcast_scalar(gated, statistic, i, 0, i);
    }
    reconfig_data_format_srca(vector_exact);
    copy_init(vector_exact);
    for (uint32_t i = 0; i < 2; ++i) {
        copy_tile(vector_exact, 24 + i, 2 + i);
    }
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 3, 1);
    emit(output, 2);
    cb_push_back(output, 2);
    cb_pop_front(gated, 2);
    cb_pop_front(statistic, 1);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(data, taps, activated);
    cb_wait_front(taps, 4);
    cb_wait_front(scaler, 1);
    for (uint32_t u = 0; u < get_compile_time_arg_val(0); ++u) {
        conv();
        gates();
        cb_wait_front(factors, 4);
        decay_state();
        cb_wait_front(vectors, 26);
        cb_wait_front(vector_exact, 26);
        for (uint32_t r = 0; r < 3; ++r) {
            update(r);
        }
        finish();
        cb_pop_front(vector_exact, 26);
        cb_pop_front(vectors, 26);
        cb_pop_front(factors, 4);
    }
    cb_pop_front(taps, 4);
    cb_pop_front(scaler, 1);
}

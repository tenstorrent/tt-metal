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
#include "round_source.hpp"
#ifdef NEMO_GDP_CONTROL
#include "control.hpp"
#endif
#ifdef NEMO_EARLY_QK
#include "../kernels/four_sum.hpp"
#endif

namespace {
// Four active rows [K0, K1, K2, Q] on each upper face.
#ifndef NEMO_READOUT_MODE
#define NEMO_READOUT_MODE 0
#endif
#ifdef NEMO_PAIRED_SOLVE
constexpr int active_steps = 4;
constexpr VectorMode active_mode = VectorMode::R;
#elif defined(NEMO_SHORT_ROWS) || (NEMO_READOUT_MODE & 1)
constexpr int active_steps = 2;
constexpr VectorMode active_mode = VectorMode::R;
#else
constexpr int active_steps = 8;
constexpr VectorMode active_mode = VectorMode::RC;
#endif

constexpr uint32_t taps = 21, data = 22, activated = 23, vector_exact = 24, logits = 25, factors = 26;
constexpr uint32_t initial = 27, unit = 31, column = 32, delta = 33;
#ifdef NEMO_PAIRED_CONV
// Preserve the masked innovations while the next user reuses delta.
constexpr uint32_t innovations = 61;
#else
constexpr uint32_t innovations = delta;
#endif
constexpr uint32_t squares = 34, statistic = 35, scaler = 36, gated = 37, output = 38, vectors = 39;

template <bool source = false, bool wide = false>
ALWI void emit(uint32_t dest, uint32_t count, uint32_t first = 0) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dest);
    if constexpr (source) {
        round_pack_source();
    }
    if constexpr (wide) {
        round_pack_mantissa();
    }
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(first + i, dest);
    }
    tile_regs_release();
}

#ifdef NEMO_EARLY_QK
// Hold the history tiles for both passes. The first current tile carries Q,K
// only, the second has the full W1 result, including V and the readout gate.
template <bool second = false>
ALWI void conv() {
    constexpr uint32_t current = second ? 4 : 3;
#else
ALWI void conv() {
    constexpr uint32_t current = 3;
#endif
#ifdef NEMO_EARLY_QK
    if constexpr (!second) {
        cb_wait_front(data, 3);
    }
#elif defined(NEMO_PIPELINED)
    cb_wait_front(data, 3);
#else
    cb_wait_front(data, 4);
#endif
    cb_reserve_back(activated, 1);
#if NEMO_GDP_HALF == 3
    // HiFi4 truncates the first operand. BF16 taps, unlike the
    // binary16 projected heads, fit exactly on that side.
    reconfig_data_format(taps, data);
    mul_init(taps, data);
#else
    reconfig_data_format(data, taps);
    mul_init(data, taps);
#endif
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) {
#ifdef NEMO_PIPELINED
        if (i == 3) {
            cb_wait_front(data, current + 1);
        }
#endif
#if NEMO_GDP_HALF == 3
        mul_tiles(taps, data, i, i == 3 ? current : i, i);
#else
        mul_tiles(data, taps, i == 3 ? current : i, i, i);
#endif
    }
#ifdef NEMO_EARLY_QK
    four_sum();
#ifdef NEMO_GDP_HALF
    // Input projection 2^6, taps 2^15. Undo both before the nonlinearity.
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x35000000);
#endif
    silu_tile_init();
    if constexpr (second) {
        silu_tile(0);
    } else {
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), 0, VectorMode::R));
    }
#else
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
#ifdef NEMO_GDP_HALF
    // Input projection 2^6, taps 2^15. Undo both before the nonlinearity.
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x35000000);
#endif
    silu_tile_init();
    silu_tile(0);
#endif
    // SFPU mode rounds only Q and K. Packer mode also rounds the gate
    // and V on the lower faces before the FP32 innovation subtraction.
    round_source(0, true);
    emit<true>(activated, 1);
    cb_push_back(activated, 1);
#ifdef NEMO_EARLY_QK
    if constexpr (second) {
        cb_pop_front(data, 5);
    }
#else
    cb_pop_front(data, 4);
#endif
}

ALWI void gates(uint32_t base = 0) {
    cb_wait_front(logits, base + 6);
    cb_reserve_back(factors, 2);
#ifdef NEMO_GDP_HALF
    // Convolution uses binary16 for both operands. The sigmoid copy uses
    // SrcA but the scalar decay broadcasts below use SrcB. Restore both,
    // including the first early gate immediately after hardware startup.
    reconfig_data_format(logits, logits);
#else
    reconfig_data_format_srca(logits);
#endif
    tile_regs_acquire();
    copy_init(logits);
    copy_tile(logits, base, 0);
#ifdef NEMO_GDP_CONTROL
    gdp_control::restore<active_steps>(0, active_mode);
#endif
    sigmoid_tile_init<false>();
    sigmoid_tile<active_mode, false, DST_ACCUM_MODE, active_steps>(0);
    round_source<active_steps>(0, true);
    emit(factors, 1);
    tile_regs_acquire();
    unary_bcast_init<BroadcastType::SCALAR>(logits);
    unary_bcast<BroadcastType::SCALAR>(logits, base + 1, 0);
    unary_bcast<BroadcastType::SCALAR>(logits, base + 2, 1);
    unary_bcast<BroadcastType::SCALAR>(logits, base + 3, 2);
#ifdef NEMO_GDP_CONTROL
    gdp_control::restore(0);
#endif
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
    cb_push_back(factors, 2);
}

// Four rows per user, two rows per SFPU step.
#ifdef NEMO_PAIRED_SOLVE
constexpr int read_steps = active_steps;
constexpr VectorMode read_mode = active_mode;
#ifdef TRISC_MATH
inline void second_user_rows() {
    // Replace rows 4..7 in DST 0 and 1 with the same rows from DST 2 and 3.
    // Keep both products in fp32 through the subsequent subtraction.
    for (uint32_t i = 0; i < 2; ++i) {
        sfpi::dst_reg[2] = sfpi::vFloat(sfpi::dst_reg[66]);
        sfpi::dst_reg[34] = sfpi::vFloat(sfpi::dst_reg[98]);
        sfpi::dst_reg++;
    }
}
#endif
#else
constexpr int read_steps = (NEMO_READOUT_MODE & 1) ? 2 : 8;
constexpr VectorMode read_mode = (NEMO_READOUT_MODE & 1) ? VectorMode::R : VectorMode::RC;
#endif

template <int op>
ALWI void row_scalar(uint32_t dst, uint32_t bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, op, read_steps, DST_ACCUM_MODE),
        dst,
        read_mode,
        bits));
}

ALWI void row_add(uint32_t a, uint32_t b, uint32_t dst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::ADD, read_steps, DST_ACCUM_MODE),
        a,
        b,
        dst,
        read_mode)));
}

ALWI void row_sub(uint32_t a, uint32_t b, uint32_t dst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (APPROX, ckernel::BinaryOp::SUB, read_steps, DST_ACCUM_MODE),
        a,
        b,
        dst,
        read_mode)));
}

ALWI void row_mul(uint32_t a, uint32_t b, uint32_t dst) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, read_steps, DST_ACCUM_MODE),
        a,
        b,
        dst,
        read_mode)));
}

// Compute an inverse norm per row, summing across either 128 or 64 values.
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
        row_add(0, i, 0);
    }
    emit<true>(squares, 1);
    cb_push_back(squares, 1);
    cb_wait_front(squares, 1);
    cb_reserve_back(statistic, 1);
    reconfig_data_format(scaler, squares);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(squares, scaler, statistic);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(squares, scaler, 0, 0, 0);
    binop_with_scalar_tile_init();
    if constexpr (rms) {
        row_scalar<MUL_UNARY>(0, 0x3c800000);  // 1/64
    }
    row_scalar<ADD_UNARY>(0, rms ? 0x3727c5ac : 0x358637bd);
    rsqrt_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, active_steps, DST_ACCUM_MODE, false), 0, active_mode));
    round_source<active_steps>(0, true);
    emit<true>(statistic, 1);
    reduce_uninit(squares);
    cb_pop_front(squares, 1);
    cb_push_back(statistic, 1);
    cb_wait_front(statistic, 1);
}

// Ping-pong the eight [K=128,V=64] tiles. Queue 28 is a matmul view, 29 the exact
// FP32 view. The writer gets the second half of this allocation after the combined update.
ALWI void decay_state(uint32_t state = 28, uint32_t index = 0) {
    const uint32_t exact = state + 1, final_state = state + 2;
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
        copy_tile(factors, index + 1, 2);
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        emit(state, 2);
    }
    cb_pop_front(initial, 8);
    cb_push_back(state, 8);
    cb_push_back(exact, 8);
}

ALWI void transpose_unit() {
    cb_reserve_back(column, 4);
    reconfig_data_format_srca(unit);
    transpose_init(unit);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; ++i) {
        transpose_tile(unit, i, i);
    }
    emit(column, 4);
    cb_push_back(column, 4);
    cb_wait_front(column, 4);
}

// A = [k0;k1;k2;q], each normalized independently. The triangular correction
// matrix C is strictly lower triangular, so the solve needs three iterations.
ALWI void system_matrices(uint32_t state) {
    inverse_norm<false>(vectors, 0);
    cb_reserve_back(unit, 4);
    tile_regs_acquire();
    reconfig_data_format(vectors, statistic);
    mul_bcast_cols_init(vectors, statistic);
    for (uint32_t i = 0; i < 4; ++i) {
        mul_tiles_bcast_cols(vectors, statistic, i, 0, i);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        round_source<active_steps>(i, true);
    }
    emit<true>(unit, 4);
    cb_push_back(unit, 4);
    cb_pop_front(statistic, 1);
    cb_wait_front(unit, 4);
#ifndef NEMO_PIPELINED
    transpose_unit();
#endif

#if NEMO_EARLY_QK == 2
    conv<true>();
#endif
    // C = -B tril(A A^T, -1), B = diag(beta0,beta1,beta2,1).
    cb_reserve_back(squares, 1);
    tile_regs_acquire();
#ifdef NEMO_PIPELINED
    constexpr uint32_t rhs = unit;
    constexpr uint32_t transpose = 1;
#else
    constexpr uint32_t rhs = column;
    constexpr uint32_t transpose = 0;
#endif
    reconfig_data_format<SrcOrder::Reverse>(unit, rhs);
    matmul_init(unit, rhs, transpose);
    for (uint32_t i = 0; i < 4; ++i) {
        matmul_tiles(unit, rhs, i, i, 0);
    }
    reconfig_data_format_srca(logits);
    copy_init(logits);
    copy_tile(logits, 4, 1);
    reconfig_data_format_srca(factors);
    copy_init(factors);
    copy_tile(factors, 0, 2);
    mul_binary_tile_init();
    row_mul(0, 1, 0);
    row_mul(0, 2, 0);
    round_source<active_steps>(0, true);
    emit<true>(squares, 1);
    cb_push_back(squares, 1);

#if NEMO_EARLY_QK == 1
    conv<true>();
#endif
    // R = B ([V;0] - A S), where S has already decayed.
    cb_wait_front(state, 8);
    cb_reserve_back(delta, 2);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(unit, state);
    matmul_init(unit, state);
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            matmul_tiles(unit, state, i, 2 * i + j, j);
        }
    }
#ifdef NEMO_PAIRED_SOLVE
    cb_wait_front(58, 8);
    reconfig_data_format<SrcOrder::Reverse>(unit, 58);
    matmul_init(unit, 58);
    for (uint32_t i = 0; i < 4; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            matmul_tiles(unit, 58, i, 2 * i + j, 2 + j);
        }
    }
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(second_user_rows, 0, VectorMode::R)));
    cb_pop_front(58, 8);
#endif
#ifdef NEMO_EARLY_QK
    // The value scatter overlaps the state read.
    cb_wait_front(vectors, 10);
    cb_wait_front(vector_exact, 10);
#endif
    reconfig_data_format_srca(vector_exact);
    copy_init(vector_exact);
    copy_tile(vector_exact, 4, 2);
    copy_tile(vector_exact, 5, 3);
    sub_binary_tile_init();
    row_sub(2, 0, 2);
    row_sub(3, 1, 3);
    copy_tile(factors, 0, 0);
    mul_binary_tile_init();
    row_mul(2, 0, 2);
    row_mul(3, 0, 3);
    round_source<active_steps>(2, true);
    round_source<active_steps>(3, true);
    emit<true>(delta, 2, 2);
    cb_push_back(delta, 2);
#ifndef NEMO_PIPELINED
    cb_pop_front(unit, 4);
#endif
    cb_pop_front(state, 8);
}

ALWI void mask_innovations() {
#ifdef NEMO_PAIRED_SOLVE
    constexpr uint32_t count = 4;
#else
    constexpr uint32_t count = 2;
#endif
    cb_reserve_back(innovations, count);
    tile_regs_acquire();
    reconfig_data_format(gated, logits);
    mul_init(gated, logits);
    for (uint32_t j = 0; j < count; ++j) {
        mul_tiles(gated, logits, j % 2, 5 + 6 * (j / 2), j);
    }
    emit(innovations, count);
    cb_push_back(innovations, count);
}

#if NEMO_READOUT_MODE & 4
// Three DST tiles start with the same truncated R. Unpack both sources
// normally for each product so every source bank observes the usual
// release protocol. For products two and three, replace rows 0..3 of
// the two upper faces with the previous iterate. Only those rows can
// contribute because the correction matrix is strictly lower triangular.
template <uint32_t prior>
ALWI void feedback(uint32_t j) {
    UNPACK((llk_unpack_AB_matmul(squares, delta, 0, j)));
#ifdef TRISC_MATH
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(prior);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD);
    TTI_MOVD2A(0, 0, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 0);
    TTI_MOVD2A(0, 16, ADDR_MOD_7, p_movd2a::MOV_4_ROWS, 16);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH);
    llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(prior + 1);
#endif
}

ALWI void feedback_solve() {
    static_assert(active_steps == 2 && NEMO_READOUT_MODE == 7);
    cb_reserve_back(gated, 2);
    for (uint32_t j = 0; j < 2; ++j) {
        tile_regs_acquire();
        reconfig_data_format_srca(delta);
        copy_init(delta);
        for (uint32_t i = 0; i < 3; ++i) {
            copy_tile(delta, j, i);
        }
        reconfig_data_format<SrcOrder::Reverse>(squares, delta);
        matmul_init(squares, delta);
#ifdef TRISC_MATH
        addr_mod_t{}.set(ADDR_MOD_7);
#endif
        matmul_tiles(squares, delta, 0, j, 0);
        feedback<0>(j);
        feedback<1>(j);
        emit<true>(gated, 1, 2);
    }
    cb_push_back(gated, 2);
    cb_wait_front(gated, 2);
}
#endif

// U = R + C(R + C(R + C R)). Rows 0..2 are the three ordered innovations.
// Row 3 is the negative readout; it is masked out of the state update.
ALWI void solve() {
    cb_wait_front(delta, 2);
    cb_wait_front(squares, 1);
#if NEMO_READOUT_MODE & 4
    feedback_solve();
#else
    for (uint32_t step = 0; step < 3; ++step) {
        uint32_t src = step ? gated : delta;
        cb_reserve_back(gated, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(delta);
        copy_init(delta);
        copy_tile(delta, 0, 0);
        copy_tile(delta, 1, 1);
        reconfig_data_format<SrcOrder::Reverse>(squares, src);
        matmul_init(squares, src);
        for (uint32_t j = 0; j < 2; ++j) {
            matmul_tiles(squares, src, 0, j, j);
        }
        round_source<active_steps>(0, true);
        round_source<active_steps>(1, true);
        emit<true>(gated, 2);
        if (step) {
            cb_pop_front(gated, 2);
        }
        cb_push_back(gated, 2);
        cb_wait_front(gated, 2);
    }
#endif
    cb_pop_front(delta, 2);
    cb_pop_front(squares, 1);

#if !(NEMO_READOUT_MODE & 2)
    mask_innovations();
#endif

    cb_reserve_back(gated, 2);
    tile_regs_acquire();
    reconfig_data_format(gated, vectors);
    mul_init(gated, vectors);
    for (uint32_t j = 0; j < 2; ++j) {
        mul_tiles(gated, vectors, j, 8 + j, j);
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < 2; ++j) {
        row_scalar<MUL_UNARY>(j, 0xbdb504f3);
    }
    round_source<active_steps>(0, true);
    round_source<active_steps>(1, true);
    emit<true>(gated, 2);
#if !(NEMO_READOUT_MODE & 2)
    cb_pop_front(gated, 2);
#endif
    cb_push_back(gated, 2);
}

ALWI void update(uint32_t state) {
    const uint32_t exact = state + 1, final_state = state + 2;
    cb_wait_front(exact, 8);
    cb_wait_front(innovations, 2);
    cb_reserve_back(state, 8);
    cb_reserve_back(exact, 8);
    for (uint32_t start = 0; start < 8; start += 4) {
        tile_regs_acquire();
        reconfig_data_format_srca(exact);
        copy_init(exact);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(exact, start + i, i);
        }
        reconfig_data_format<SrcOrder::Reverse>(column, innovations);
        matmul_init(column, innovations);
        for (uint32_t i = 0; i < 4; ++i) {
            matmul_tiles(column, innovations, (start + i) / 2, i % 2, i);
        }
        emit(state, 4);
    }
    cb_pop_front(exact, 8);
    cb_push_back(state, 8);
    cb_push_back(exact, 8);
#ifdef NEMO_PAIRED_SOLVE
    if (state == 58)
#endif
    {
        cb_pop_front(column, 4);
    }
    cb_pop_front(innovations, 2);
    cb_wait_front(state, 8);
    cb_wait_front(exact, 8);
    cb_pop_front(state, 8);
    cb_pop_front(exact, 8);
    cb_push_back(final_state, 16);
}

ALWI void finish() {
    // In delayed mode CB37 holds the two unmasked innovations followed
    // by the two gated readout tiles, all contiguous in a single ring.
    constexpr uint32_t first = (NEMO_READOUT_MODE & 2) ? 2 : 0;
    cb_wait_front(gated, first + 2);
    inverse_norm<true>(gated, first);
    cb_reserve_back(output, 2);
    tile_regs_acquire();
    reconfig_data_format(gated, statistic);
    mul_bcast_cols_init(gated, statistic);
    for (uint32_t i = 0; i < 2; ++i) {
        mul_tiles_bcast_cols(gated, statistic, first + i, 0, i);
    }
    reconfig_data_format_srca(vector_exact);
    copy_init(vector_exact);
    for (uint32_t i = 0; i < 2; ++i) {
        copy_tile(vector_exact, 6 + i, 2 + i);
    }
    mul_binary_tile_init();
    row_mul(0, 2, 0);
    row_mul(1, 3, 1);
#ifdef NEMO_GDP_WIDE_GATE
    emit<false, true>(output, 2);
#else
    emit(output, 2);
#endif
    cb_push_back(output, 2);
#if NEMO_READOUT_MODE & 2
    mask_innovations();
#endif
    cb_pop_front(gated, first + 2);
    cb_pop_front(statistic, 1);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(data, taps, activated);
#ifndef NEMO_HEAD_WAVES
    cb_wait_front(taps, 4);
#endif
    cb_wait_front(scaler, 1);
#ifdef NEMO_BOTH_GATES
    // Both scalar columns arrive on the first projection release. Keep
    // factors and state ordered by user until each innovation solve.
    gates();
    cb_wait_front(factors, 2);
    decay_state();
    gates(6);
    cb_wait_front(factors, 4);
    decay_state(58, 2);
#ifdef NEMO_PAIRED_CONV
    conv();
    conv();
#endif
#endif
#ifdef NEMO_PAIRED_SOLVE
    constexpr uint32_t systems = 1;
#else
    const uint32_t systems = get_arg_val<uint32_t>(2);
#endif
    for (uint32_t u = 0; u < systems; ++u) {
#ifdef NEMO_BOTH_GATES
        const uint32_t state = u ? 58 : 28;
#ifndef NEMO_PAIRED_CONV
        conv();
#endif
#else
        constexpr uint32_t state = 28;
#ifdef NEMO_EARLY_GATE
        // Only the first wave overlaps with the input projection.
        const bool early = get_compile_time_arg_val(0) == 1 || u == 0;
#else
        constexpr bool early = false;
#endif
#ifdef NEMO_HEAD_WAVES
        cb_wait_front(taps, 4);
#endif
        if (!early) {
            conv();
        }
#ifdef NEMO_HEAD_WAVES
        cb_pop_front(taps, 4);
#endif
        gates();
        cb_wait_front(factors, 2);
        decay_state();
        if (early) {
            conv();
        }
#endif
#ifdef NEMO_EARLY_QK
        static_assert(get_compile_time_arg_val(0) == 1 && NEMO_READOUT_MODE == 3);
        cb_wait_front(vectors, 4);
#else
        cb_wait_front(vectors, 10);
        cb_wait_front(vector_exact, 10);
#endif
        system_matrices(state);
        solve();
        finish();
#ifdef NEMO_PAIRED_CONV
        // Free the shared scatter target before transposing this key.
        cb_pop_front(vector_exact, 10);
        cb_pop_front(vectors, 10);
#endif
#ifdef NEMO_PIPELINED
        // The readout is now available to the output projection. Prepare
        // the explicit transpose for the K^T delta state update only now.
        transpose_unit();
        cb_pop_front(unit, 4);
#endif
#ifndef NEMO_PAIRED_CONV
        update(state);
        cb_pop_front(vector_exact, 10);
        cb_pop_front(vectors, 10);
#endif
#ifdef NEMO_PAIRED_SOLVE
        cb_pop_front(factors, 4);
        cb_pop_front(logits, 12);
#else
        cb_pop_front(factors, 2);
        cb_pop_front(logits, 6);
#endif
    }
#ifdef NEMO_PAIRED_CONV
#ifndef NEMO_PAIRED_SOLVE
    cb_wait_front(column, 8);
#endif
    update(28);
    update(58);
#endif
#ifndef NEMO_HEAD_WAVES
    cb_pop_front(taps, 4);
#endif
    cb_pop_front(scaler, 1);
}

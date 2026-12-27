// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mamba_lanes.hpp"
#include "face_split.hpp"
#include "fixed_row_sum.hpp"
#include "api/compute/bcast.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#ifdef MAMBA_WIDE
#include "api/compute/eltwise_unary/fill.h"
#endif
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"

#if defined(TRISC_MATH)
namespace ckernel::sfpu {
#ifdef MAMBA_WIDE
// Split a normalized mixer row for the BF16 FPU input.
template <int iterations>
inline void split_mamba_row() {
#pragma GCC unroll 2
    for (int i = 0; i < iterations; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat hi = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = hi;
        sfpi::dst_reg[32] = x - hi;
        sfpi::dst_reg++;
    }
}
#endif
// Reduce the number of SFPU dispatches in the grouped RMS accumulation.
// Tile 0 carries the sum and tile 1 the next input.
template <int iterations>
inline void cascade_add_square() {
#pragma GCC unroll 8
    for (int i = 0; i < iterations; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[32];
        sfpi::vFloat sum = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sum + x * x;
        sfpi::dst_reg++;
    }
}
#ifdef SCAN_NORM_GROUP
// Load three successive columns once per SFPU invocation, in the
// baseline accumulation order. Each intermediate remains FP32.
template <int iterations>
inline void cascade_add_three_squares() {
#pragma GCC unroll 4
    for (int i = 0; i < iterations; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[32];
        const sfpi::vFloat y = sfpi::dst_reg[64];
        const sfpi::vFloat z = sfpi::dst_reg[96];
        const sfpi::vFloat sum = sfpi::dst_reg[0];
        const sfpi::vFloat a = sum + x * x;
        const sfpi::vFloat b = a + y * y;
        sfpi::dst_reg[0] = b + z * z;
        sfpi::dst_reg++;
    }
}
#endif

#if MAMBA_PROBE & (1 << 23)
// Preserve independent product rounding without staging intermediate
// products in Dst. A plain sum lets the SFPI compiler contract a
// preceding multiply. Pin the second operation to 1*a+b instead.
inline sfpi::vFloat cascade_add_products(sfpi::vFloat a, sfpi::vFloat b) {
    const sfpi::vFloat one = 1.0f;
    return __builtin_rvtt_sfpmad(a.get(), one.get(), b.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}
#endif

// Tiles 0..3 hold S, x, B and C. Keep the rounded products
// separate from the sum to preserve the same FP32 rounding points.
template <int iterations>
inline void cascade_state_terms(uint32_t dt, uint32_t decay) {
    const sfpi::vFloat step = Converter::as_float(dt);
    const sfpi::vFloat keep = Converter::as_float(decay);
#pragma GCC unroll 2
    for (int i = 0; i < iterations; ++i) {
        const sfpi::vFloat old = sfpi::dst_reg[0];
        const sfpi::vFloat x = sfpi::dst_reg[32];
        const sfpi::vFloat b = sfpi::dst_reg[64];
        const sfpi::vFloat dx = x * step;
#if MAMBA_PROBE & (1 << 23)
        const sfpi::vFloat c = sfpi::dst_reg[96];
        const sfpi::vFloat next = cascade_add_products(old * keep, dx * b);
        sfpi::dst_reg[0] = next;
        sfpi::dst_reg[96] = next * c;
#else
        sfpi::dst_reg[0] = old * keep;
        sfpi::dst_reg[64] = dx * b;
#endif
        sfpi::dst_reg++;
    }
}

template <int iterations>
inline void cascade_state_output() {
#pragma GCC unroll 2
    for (int i = 0; i < iterations; ++i) {
        const sfpi::vFloat old = sfpi::dst_reg[0];
        const sfpi::vFloat update = sfpi::dst_reg[64];
        const sfpi::vFloat c = sfpi::dst_reg[96];
        const sfpi::vFloat next = old + update;
        sfpi::dst_reg[0] = next;
        sfpi::dst_reg[96] = next * c;
        sfpi::dst_reg++;
    }
}
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 256)
#if WIDE_PIPE & 4
// Each transpose places the four 32-channel rows of the two matrices
// in L0..3 and L4..7. Repeat row zero in both groups, then store in
// the original layout for every band. The FPU row broadcast would
// discard significant bits of these recurrent inputs.
template <int base>
__attribute__((noinline, noclone)) void cascade_expand_bc() {
    constexpr auto fmt = InstrModLoadStore::DEFAULT;
    constexpr int b = base * 64, c = (base + 1) * 64;
    TTI_SFPLOAD(0, fmt, ADDR_MOD_7, b);
    TTI_SFPLOAD(1, fmt, ADDR_MOD_7, b + 2);
    TTI_SFPLOAD(2, fmt, ADDR_MOD_7, b + 16);
    TTI_SFPLOAD(3, fmt, ADDR_MOD_7, b + 18);
    TTI_SFPLOAD(4, fmt, ADDR_MOD_7, c);
    TTI_SFPLOAD(5, fmt, ADDR_MOD_7, c + 2);
    TTI_SFPLOAD(6, fmt, ADDR_MOD_7, c + 16);
    TTI_SFPLOAD(7, fmt, ADDR_MOD_7, c + 18);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPMOV(0, 0, 1, 0);
    TTI_SFPMOV(0, 0, 2, 0);
    TTI_SFPMOV(0, 0, 3, 0);
    TTI_SFPMOV(0, 4, 5, 0);
    TTI_SFPMOV(0, 4, 6, 0);
    TTI_SFPMOV(0, 4, 7, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const int off = (i / 4) * 32 + (i % 4) * 4;
        TTI_SFPSTORE(0, fmt, ADDR_MOD_7, b + off);
        TTI_SFPSTORE(1, fmt, ADDR_MOD_7, b + off + 2);
        TTI_SFPSTORE(2, fmt, ADDR_MOD_7, b + off + 16);
        TTI_SFPSTORE(3, fmt, ADDR_MOD_7, b + off + 18);
        TTI_SFPSTORE(4, fmt, ADDR_MOD_7, c + off);
        TTI_SFPSTORE(5, fmt, ADDR_MOD_7, c + off + 2);
        TTI_SFPSTORE(6, fmt, ADDR_MOD_7, c + off + 16);
        TTI_SFPSTORE(7, fmt, ADDR_MOD_7, c + off + 18);
    }
}
#endif
// Four carried tiles, one accumulated output, one dx vector, B and C.
// Explicit product stores keep the FP32 multiply and add rounding points.
template <int tile>
inline void cascade_accumulate_state(uint32_t decay) {
    constexpr int offset = 32 * tile;
    const sfpi::vFloat keep = Converter::as_float(decay);
#pragma GCC unroll 2
    for (int i = 0; i < 8; ++i) {
        const sfpi::vFloat old = sfpi::dst_reg[offset];
        const sfpi::vFloat dx = sfpi::dst_reg[160];
        const sfpi::vFloat b = sfpi::dst_reg[192];
        const sfpi::vFloat c = sfpi::dst_reg[224];
#if MAMBA_PROBE & (1 << 23)
        const sfpi::vFloat next = cascade_add_products(old * keep, dx * b);
        sfpi::dst_reg[offset] = next;
        const sfpi::vFloat term = next * c;
#else
        sfpi::dst_reg[offset] = old * keep;
        sfpi::dst_reg[192] = dx * b;
        const sfpi::vFloat retained = sfpi::dst_reg[offset];
        const sfpi::vFloat added = sfpi::dst_reg[192];
        const sfpi::vFloat next = retained + added;
        sfpi::dst_reg[offset] = next;
        sfpi::dst_reg[224] = next * c;
        const sfpi::vFloat term = sfpi::dst_reg[224];
#endif
        if constexpr (tile == 1) {
            sfpi::dst_reg[0] = term;
        } else {
            const sfpi::vFloat sum = sfpi::dst_reg[0];
#if MAMBA_PROBE & (1 << 23)
            sfpi::dst_reg[0] = cascade_add_products(sum, term);
#else
            sfpi::dst_reg[0] = sum + term;
#endif
        }
        sfpi::dst_reg++;
    }
}
#endif
}  // namespace ckernel::sfpu
#endif

namespace cascade_ssm {
#ifdef MAMBA
constexpr int live_rows = BATCH_SIZE;
#else
constexpr int live_rows = 32;
#endif
constexpr int bands = live_rows <= 4 ? 2 : live_rows <= 8 ? 4 : 8;
constexpr auto vectors = live_rows <= 16 ? VectorMode::R : VectorMode::RC;
inline void mul_weight() {
    if constexpr (live_rows == 1) {
        mul_binary_tile_init();
        mul_binary_tile<true, bands>(1, 2, 1, vectors);
    } else {
        sfpu_bcast_row_init();
        sfpu_mul_bcast_row(1, 2);
    }
}

inline void copy_from(uint32_t cb, uint32_t index, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, index, dst);
}

inline void output(uint32_t cb, uint32_t count = 1) {
    tile_regs_commit();
    cb_reserve_back(cb, count);
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(i, cb);
    }
    tile_regs_release();
    cb_push_back(cb, count);
}

inline void conv(uint32_t core) {
    cb_wait_front(12, 3);
    cb_wait_front(13, 7);
    tile_regs_acquire();
    reconfig_data_format_srca(13);
    if constexpr (live_rows == 1) {
        copy_init(13);
        copy_tile(13, 4, 0);
    } else {
        unary_bcast_init<BroadcastType::ROW>(13);
        unary_bcast<BroadcastType::ROW>(13, 4, 0);
        unary_bcast_uninit<BroadcastType::ROW>(13);
    }
    copy_init(12);
    for (uint32_t t = 0; t < 4; ++t) {
#ifdef MAMBA_WIDE
        copy_from(t < 3 ? 12 : 4, t < 3 ? t : 1, 1);
        copy_from(13, t, 2);
#else
        if (t < 3) {
            copy_tile(12, t, 1);
        } else {
#if defined(MAMBA) || defined(COMPACT_SCAN)
            copy_tile(4, 1, 1);
#else
            copy_tile(4, 32 + core, 1);
#endif
        }
        copy_tile(13, t, 2);
#endif
        mul_weight();
        add_binary_tile_init();
        add_binary_tile<ckernel::DstRoundingMode::Default, true, bands>(0, 1, 0, vectors);
    }
    silu_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, bands), 0, vectors));
    output(14);
    cb_pop_front(12, 3);
}

// One fp32 tile each for dt and exp(-exp(A_log)*dt). Timestep min/max
// initialize weights and are not clamps in Cascade's inference recurrence.
inline void timestep() {
    cb_wait_front(25, 2);
    tile_regs_acquire();
    copy_from(4, 1, 0);
    copy_from(25, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        true,
        calculate_softplus,
        (APPROX, true, bands),
        0,
        vectors,
        0x3f800000,
        0x3f800000,
        0x41a00000));
    copy_tile(25, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 1);
    exp_tile_init<false>();
    exp_tile<false, false, InputClamping::ClampToNegative, bands>(1, vectors);
    output(16, 2);
    cb_pop_front(25, 2);
}

inline void reduce_row() {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
}

#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 256)
#ifdef MAMBA_WIDE
// Keep the FP32 update in registers. The SFPU loads row zero of the
// multiplier once before the first output store. Use the spare tile as
// the destination to preserve the other input for the next product.
inline void wide_row_product(uint32_t x, uint32_t row, uint32_t dest) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        true,
        _calculate_sfpu_binary_bcast_full_tile_,
        (ckernel::BinaryOp::MUL, ckernel::BroadcastType::ROW),
        x,
        row,
        dest,
        VectorMode::None)));
}
#endif
#if WIDE_PIPE & 4
template <int tile>
inline void wide_update(uint32_t decay) {
    copy_tile(18, 1 + tile, 6);
    copy_tile(18, 5 + tile, 7);
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_expand_bc, (6), 0, VectorMode::None));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_accumulate_state, (tile), 0, VectorMode::RC, decay));
}
#endif
template <int tile>
inline void add_state_column(uint32_t decay) {
    unary_bcast<BroadcastType::ROW>(18, 1 + tile, 6);
    unary_bcast<BroadcastType::ROW>(18, 5 + tile, 7);
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_accumulate_state, (tile), 0, VectorMode::RC, decay));
}
#endif

inline void step(uint32_t core, uint32_t user) {
    // Each worker owns [32 channels,128 states] from a single head.
    // Tile 0 = x column, tile 1 = gate column, tiles 2..5 = B rows, 6..9 = C rows.
    cb_wait_front(18, mamba_vectors);
    cb_wait_front(10, 4);
    const uint32_t offset = user * 16 + core / 2;
    const uint32_t dt = read_tile_value(17, 0, offset);
    const uint32_t decay = read_tile_value(17, 1, offset);
    const uint32_t skip = read_tile_value(13, 6, 0) << 16;
    cb_reserve_back(11, 4);
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 256)
    // Full Dst holds eight FP32 tiles. Accumulate S*C in tile zero
    // instead of writing four intermediates to L1 and rereading them.
    tile_regs_acquire();
    copy_from(10, 0, 1);
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(10, i, i + 1);
    }
#ifdef MAMBA_WIDE
    fill_tile_init();
    fill_tile(5, 0.0f);
    copy_from(18, 0, 6);
    sfpu_bcast_col_init();
    sfpu_add_bcast_col(5, 6);
    binop_with_scalar_tile_init();
    mul_unary_tile(5, dt);
#if WIDE_PIPE & 4
    wide_update<1>(decay);
    wide_update<2>(decay);
    wide_update<3>(decay);
    wide_update<4>(decay);
#else
    for (uint32_t i = 0; i < 4; ++i) {
        copy_tile(18, 2 + i, 6);
        sfpu_bcast_row_init();
        wide_row_product(5, 6, 7);
        binop_with_scalar_tile_init();
        mul_unary_tile(1 + i, decay);
        add_binary_tile_init();
        add_binary_tile(1 + i, 7, 1 + i);
        copy_tile(18, 6 + i, 6);
        sfpu_bcast_row_init();
        wide_row_product(1 + i, 6, i ? 7 : 0);
        if (i) {
            add_binary_tile_init();
            add_binary_tile(0, 7, 0);
        }
    }
#endif
#else
    reconfig_data_format_srca(18);
    unary_bcast_init<BroadcastType::COL>(18);
    unary_bcast<BroadcastType::COL>(18, 0, 5);
    unary_bcast_uninit<BroadcastType::COL>(18);
    binop_with_scalar_tile_init();
    mul_unary_tile(5, dt);
    unary_bcast_init<BroadcastType::ROW>(18);
    add_state_column<1>(decay);
    add_state_column<2>(decay);
    add_state_column<3>(decay);
    add_state_column<4>(decay);
    unary_bcast_uninit<BroadcastType::ROW>(18);
#endif
    reduce_row();
    copy_from(18, 0, 5);
    copy_tile(18, 1, 6);
    binop_with_scalar_tile_init();
    mul_unary_tile(5, skip, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(0, 5, 0, VectorMode::C);
    silu_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, 8), 6, VectorMode::C));
    mul_binary_tile_init();
    mul_binary_tile(0, 6, 0, VectorMode::C);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(11);
    for (uint32_t i = 0; i < 4; ++i) {
        pack_tile(i + 1, 11);
    }
    cb_push_back(11, 4);
    cb_reserve_back(20, 1);
    pack_reconfig_data_format(20);
    pack_tile(0, 20);
    tile_regs_release();
    cb_push_back(20, 1);
    cb_pop_front(10, 4);
#else
    cb_reserve_back(19, 4);
    pack_reconfig_data_format(11);
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
        copy_from(10, i, 0);
#if defined(MAMBA_PROBE) && (MAMBA_PROBE & 1)
#ifdef MAMBA_WIDE
        // Ordinary FPU row broadcasts can truncate FP32. Keep all
        // operands in Dst and form the three broadcasts in SFPU.
        fill_tile_init();
        fill_tile(1, 0.0f);
        fill_tile(2, 0.0f);
        fill_tile(3, 0.0f);
        copy_from(18, 0, 4);
        sfpu_bcast_col_init();
        sfpu_add_bcast_col(1, 4);
        copy_tile(18, 2 + i, 4);
        sfpu_bcast_row_init();
        sfpu_add_bcast_row(2, 4);
        copy_tile(18, 6 + i, 4);
        sfpu_add_bcast_row(3, 4);
#else
        reconfig_data_format_srca(18);
        unary_bcast_init<BroadcastType::COL>(18);
        unary_bcast<BroadcastType::COL>(18, 0, 1);
        unary_bcast_uninit<BroadcastType::COL>(18);
        unary_bcast_init<BroadcastType::ROW>(18);
        unary_bcast<BroadcastType::ROW>(18, 2 + i, 2);
        unary_bcast<BroadcastType::ROW>(18, 6 + i, 3);
        unary_bcast_uninit<BroadcastType::ROW>(18);
#endif
        binop_with_scalar_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_state_terms, (8), 0, VectorMode::RC, dt, decay));
#if !(MAMBA_PROBE & (1 << 23))
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_state_output, (8), 0, VectorMode::RC));
#endif
#else
        copy_from(18, 0, 1);
        unary_bcast_init<BroadcastType::ROW>(18);
        unary_bcast<BroadcastType::ROW>(18, 2 + i, 2);
        unary_bcast<BroadcastType::ROW>(18, 6 + i, 3);
        unary_bcast_uninit<BroadcastType::ROW>(18);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, decay);
        mul_unary_tile(1, dt, VectorMode::C);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 3, 3);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 11);
        pack_tile(3, 19);
        tile_regs_release();
    }
    cb_push_back(11, 4);
    cb_push_back(19, 4);
    cb_pop_front(10, 4);
    cb_wait_front(19, 4);
    tile_regs_acquire();
    copy_from(19, 0, 0);
    add_binary_tile_init();
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(19, i, 1);
        add_binary_tile(0, 1, 0);
    }
    reduce_row();
    copy_from(18, 0, 1);
    copy_tile(18, 1, 2);
    binop_with_scalar_tile_init();
    mul_unary_tile(1, skip, VectorMode::C);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0, VectorMode::C);
    silu_tile_init();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, 8), 2, VectorMode::C));
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0, VectorMode::C);
    output(20);
    cb_pop_front(19, 4);
#endif
    cb_pop_front(18, mamba_vectors);
}

inline void group_norm(uint32_t core) {
    const uint32_t base = (core / 16) * 16;
    tile_regs_acquire();
    copy_from(21, base, 0);
    mul_binary_tile_init();
    mul_binary_tile<true, bands>(0, 0, 0, vectors);
    binop_with_scalar_tile_init();
#ifdef SCAN_NORM_GROUP
    for (uint32_t i = 1; i < 16; i += 3) {
        copy_tile(21, base + i, 1);
        copy_tile(21, base + i + 1, 2);
        copy_tile(21, base + i + 2, 3);
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_add_three_squares, (bands), 0, vectors));
    }
#else
    for (uint32_t i = 1; i < 16; ++i) {
        copy_tile(21, base + i, 1);
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_add_square, (bands), 0, vectors));
    }
#endif
    fixed_row_sum<live_rows>();
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3b000000, VectorMode::C);  // 1/512
    add_unary_tile(0, 0x3727c5ac, VectorMode::C);  // 1e-5
    rsqrt_tile_init();
    rsqrt_tile(0, VectorMode::C);
    copy_tile(21, core, 1);
#ifdef MAMBA_WIDE
    copy_from(13, 5, 2);
#else
    copy_tile(13, 5, 2);
#endif
    sfpu_bcast_col_init();
    sfpu_mul_bcast_col(1, 0, vectors);
    mul_weight();
#ifdef MAMBA_WIDE
#ifdef DECODE_PAIR_DOWN
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (bands, 6), 1, vectors));
#elif defined(SCAN_OUTPUT_BITS)
    // With a second post-projection weight plane, use the matching K8
    // grid here and preserve the separate causal W grid inside SSD.
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (bands, SCAN_OUTPUT_BITS), 1, vectors));
#elif defined(FACE_SPLIT_BITS)
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_face_row, (bands), 1, vectors));
#else
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_mamba_row, (bands), 1, vectors));
#endif
    tile_regs_commit();
    cb_reserve_back(27, 2);
    tile_regs_wait();
    pack_reconfig_data_format(27);
    pack_tile(1, 27);
    pack_tile(2, 27);
    tile_regs_release();
    cb_push_back(27, 2);
#else
    tile_regs_commit();
    cb_reserve_back(27, 1);
    tile_regs_wait();
    pack_reconfig_data_format(27);
    pack_tile(1, 27);
    tile_regs_release();
    cb_push_back(27, 1);
#endif
}
}  // namespace cascade_ssm

inline void mixer(uint32_t core) {
    cb_wait_front(4, 2);
    if (core < 48) {
        cascade_ssm::conv(core);
    }
    if (core == 48) {
        cascade_ssm::timestep();
    }
    cb_wait_front(17, 2);
    if (core < ssm_workers) {
        cb_wait_front(13, 7);
        for (uint32_t j = mamba_first_user(core); j < BATCH_SIZE; j += ssm_slices) {
            cascade_ssm::step(core % 32, j);
        }
    }
    cb_pop_front(17, 2);
    cb_pop_front(4, 2);
    cb_wait_front(21, 32);
    if (core < 32) {
        cascade_ssm::group_norm(core);
    }
    cb_pop_front(21, 32);
    if (core < 48 || core < ssm_workers) {
        cb_pop_front(13, 7);
    }
}

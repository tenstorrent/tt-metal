// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

namespace stats_sfpu {
using namespace sfpi;
constexpr int N = mhcn::n, CF = mhcn::cf, T = 32;

template <int V>
sfpi_inline void store_update(const vFloat (&acc)[N]) {
    vFloat s = acc[0] * acc[0];
#pragma GCC unroll 4
    for (int k = 1; k < N; ++k) {
        s = acc[k] * acc[k] + s;
    }
#pragma GCC unroll 4
    for (int k = 0; k < N; ++k) {
        if constexpr (get_named_compile_time_arg_val("bf16_streams")) {
            // Collapse consumes the same BF16 streams as the projection. The stream
            // sum of squares above uses the FP32 FMA results, as in the stats kernel.
            dst_reg[T * (CF + k) + V] = as<vFloat>((as<vInt>(acc[k]) + 0x8000) & 0xffff0000);
        } else {
            dst_reg[T * (CF + k) + V] = acc[k];
        }
    }
    dst_reg[T * (CF + N) + V] = s;
}

// Mix sixteen rows at a time. The three coefficient tiles leave five
// FP32 DEST slots for h and the four streams, overwritten by X' and sum(X'^2).
template <int V>
sfpi_inline void mix_vector() {
    constexpr int q4 = (V >> 1) & 3;  // row block within the half
    vFloat acc[N];
    {
        const vFloat d = dst_reg[T * CF + V];  // F
#pragma GCC unroll 4
        for (int k = 0; k < N; ++k) {
            acc[k] = d * vFloat(dst_reg[4 * (k * (N + 1)) + q4]);
        }
    }
#pragma GCC unroll 4
    for (int j = 0; j < N; ++j) {
        const vFloat d = dst_reg[T * (CF + 1 + j) + V];  // X_j
#pragma GCC unroll 4
        for (int k = 0; k < N; ++k) {
            acc[k] = d * vFloat(dst_reg[4 * (k * (N + 1) + 1 + j) + q4]) + acc[k];
        }
    }
    store_update<V>(acc);
}

template <int V0, int... Vs>
sfpi_inline void mix_vectors(std::integer_sequence<int, Vs...>) {
    (mix_vector<V0 + Vs>(), ...);
}

template <int H>
void mix_half() {
    mix_vectors<16 * H>(std::make_integer_sequence<int, 16>{});
}
// With identity mixing, apply each stream's own gate to the same value.
// Tile 0 holds the broadcast gates, in the same lane order as the incoming pre.
template <int V>
sfpi_inline void gated_vector() {
    constexpr int block = 4 * (V >> 4) + ((V >> 1) & 3);
    const vFloat value = dst_reg[T * CF + V];
    vFloat acc[N];
#pragma GCC unroll 4
    for (int k = 0; k < N; ++k) {
        acc[k] = value * vFloat(dst_reg[8 * k + block]) + vFloat(dst_reg[T * (CF + 1 + k) + V]);
    }
    store_update<V>(acc);
}

template <int... Vs>
sfpi_inline void gated_vectors(std::integer_sequence<int, Vs...>) {
    (gated_vector<Vs>(), ...);
}

void gated_update() { gated_vectors(std::make_integer_sequence<int, T>{}); }

// DEST tile A += DEST tile B, lane-wise (fp32).
template <int A, int B>
void add_tiles() {
#pragma GCC unroll 8
    for (int v = 0; v < T; ++v) {
        dst_reg[T * A + v] = vFloat(dst_reg[T * A + v]) + vFloat(dst_reg[T * B + v]);
    }
}

// Mask one column and rotate within the eight lanes of its row to
// replicate a coefficient exactly, including FP32 low bits.
template <int J>
sfpi_inline vInt lane_mask() {
    vInt m = 0;
    v_if((vConstTileId & 0xE) == 2 * J) { m = -1; }
    v_endif;
    return m;
}

template <int SRC, int DST>
sfpi_inline void bcast_lane(vInt mask) {
    vInt x = as<vInt>(vFloat(dst_reg[SRC])) & mask;
    x = x | vInt(subvec_shflror1(x));
    vInt y = vInt(subvec_shflror1(x));
    x = x | vInt(subvec_shflror1(y));
    y = vInt(subvec_shflror1(x));
    y = vInt(subvec_shflror1(y));
    y = vInt(subvec_shflror1(y));
    x = x | vInt(subvec_shflror1(y));
    dst_reg[DST] = as<vFloat>(x);
}

// coefficient tiles: DEST 0 = the raw post row tile, DEST 1 = the raw comb row tile; half h's tiles at DEST 2 + h CF ..
// term TERM (output k = TERM / (N + 1), input m = TERM % (N + 1)) of row block BLK -> vector q = 4 TERM + (BLK & 3)
template <int TERM, int BLK>
sfpi_inline void cf_block(vInt mask) {
    constexpr int k = TERM / (N + 1), m = TERM % (N + 1);
    constexpr int col = m == 0 ? k : (m - 1) * N + k;
    constexpr int src_tile = m == 0 ? 0 : 1;
    constexpr int h = BLK >> 2, q4 = BLK & 3;
    constexpr int q = 4 * TERM + q4;
    constexpr int src = T * src_tile + 16 * h + 2 * q4 + (col & 1) + 8 * ((col >> 4) & 1);
    constexpr int dst = T * (2 + h * CF + (q >> 5)) + (q & 31);
    bcast_lane<src, dst>(mask);
}

template <int TERM>
sfpi_inline void cf_term() {
    constexpr int k = TERM / (N + 1), m = TERM % (N + 1);
    constexpr int col = m == 0 ? k : (m - 1) * N + k;
    const vInt mask = lane_mask<((col & 15) >> 1)>();
    cf_block<TERM, 0>(mask);
    cf_block<TERM, 1>(mask);
    cf_block<TERM, 2>(mask);
    cf_block<TERM, 3>(mask);
    cf_block<TERM, 4>(mask);
    cf_block<TERM, 5>(mask);
    cf_block<TERM, 6>(mask);
    cf_block<TERM, 7>(mask);
}

template <int... Ts>
sfpi_inline void cf_terms(std::integer_sequence<int, Ts...>) {
    (cf_term<Ts>(), ...);
}

void build_cf() {
    static_assert(2 + 2 * CF <= 8, "fast: the raw rows and both halves' coefficient tiles in the 8 fp32 DEST tiles");
    cf_terms(std::make_integer_sequence<int, N*(N + 1)>{});
}

// pre-block tile: DEST 0 = the raw pre row tile -> DEST 1, slot 8 i + b, lane l = pre_i (column i) of row 4 b + l / 8
template <int I, int B>
sfpi_inline void pb_block(vInt mask) {
    constexpr int src = 16 * (B >> 2) + 2 * (B & 3) + (I & 1) + 8 * ((I >> 4) & 1);
    bcast_lane<src, T + 8 * I + B>(mask);
}

template <int I>
sfpi_inline void pb_col() {
    const vInt mask = lane_mask<((I & 15) >> 1)>();
    pb_block<I, 0>(mask);
    pb_block<I, 1>(mask);
    pb_block<I, 2>(mask);
    pb_block<I, 3>(mask);
    pb_block<I, 4>(mask);
    pb_block<I, 5>(mask);
    pb_block<I, 6>(mask);
    pb_block<I, 7>(mask);
}

template <int... Is>
sfpi_inline void pb_cols(std::integer_sequence<int, Is...>) {
    (pb_col<Is>(), ...);
}

void build_pb() { pb_cols(std::make_integer_sequence<int, N>{}); }

// Collapse X' directly in DEST before packing only the collapse to BF16.
template <int V>
sfpi_inline void ymix_vector() {
    constexpr int b0 = 4 * (V >> 4) + ((V >> 1) & 3);
    vFloat acc = vFloat(dst_reg[T * CF + V]) * dst_reg[b0];
#pragma GCC unroll 4
    for (int i = 1; i < N; ++i) {
        acc = vFloat(dst_reg[T * (CF + i) + V]) * dst_reg[8 * i + b0] + acc;
    }
    dst_reg[T + V] = acc;
}
template <int... Vs>
sfpi_inline void ymix_vectors(std::integer_sequence<int, Vs...>) {
    (ymix_vector<Vs>(), ...);
}
void collapse() { ymix_vectors(std::make_integer_sequence<int, T>{}); }

// Sum one row of a partial square tile. Each lane owns four columns.
template <int Base>
sfpi_inline vFloat row_sum() {
    vFloat x = vFloat(dst_reg[Base]) + vFloat(dst_reg[Base + 1]);
    x += vFloat(dst_reg[Base + 8]) + vFloat(dst_reg[Base + 9]);
    vInt y = as<vInt>(x);
#pragma GCC unroll 0
    for (int i = 1; i < 8; ++i) {
        y = vInt(subvec_shflror1(y));
        x += as<vFloat>(y);
    }
    return x;
}
// Piggyback both row reductions in columns 24 and 25 of the projection.
template <int B>
sfpi_inline void store_stats() {
    vFloat xs = row_sum<T + B>(), ys = row_sum<2 * T + B>();
    v_if((vConstTileId & 0xE) == 8) {
        dst_reg[B + 8] = xs;
        dst_reg[B + 9] = ys;
    }
    v_endif;
}
template <int... I>
void store_stats_all(std::integer_sequence<int, I...>) {
    (store_stats<16 * (I / 4) + 2 * (I % 4)>(), ...);
}
void store_partials() { store_stats_all(std::make_integer_sequence<int, 8>{}); }
// 1/sqrt(x) for x > 0 finite: bit-trick seed + four Newton steps (mhc_pre_xing_compute.cpp rsqrt_pos).
static sfpi_inline vFloat rsqrt_pos(vFloat x) {
    vInt i = as<vInt>(as<vUInt>(x) >> 1);
    vInt magic = 0x5f3759df;
    vFloat y = as<vFloat>(magic - i);
    vFloat half_x = x * 0.5f;
#pragma GCC unroll 0
    for (int it = 0; it < 4; ++it) {
        y = y * (1.5f - half_x * y * y);
    }
    return y;
}

template <int I>
sfpi_inline void finalize_rows() {
    constexpr int B = 16 * (I / 4) + 2 * (I % 4);
    constexpr float width = 32.0f * get_compile_time_arg_val(0);
    const float eps = __builtin_bit_cast(float, static_cast<uint32_t>(get_compile_time_arg_val(2)));
    bcast_lane<B + 8, 2 * T>(lane_mask<4>());
    bcast_lane<B + 9, 2 * T + 1>(lane_mask<4>());
    const vFloat xr = rsqrt_pos(vFloat(dst_reg[2 * T]) * (1.f / (4 * width)) + eps);
    dst_reg[T + I] = rsqrt_pos(vFloat(dst_reg[2 * T + 1]) * (1.f / width) + eps);
    dst_reg[B] = vFloat(dst_reg[B]) * xr;
    dst_reg[B + 1] = vFloat(dst_reg[B + 1]) * xr;
    dst_reg[B + 8] = vFloat(dst_reg[B + 8]) * xr;
    dst_reg[B + 9] = vFloat(dst_reg[B + 9]) * xr;
}
template <int... I>
void finalize_all(std::integer_sequence<int, I...>) {
    (finalize_rows<I>(), ...);
}
void finalize() { finalize_all(std::make_integer_sequence<int, 8>{}); }
void sq_first() {
#pragma GCC unroll 8
    for (int v = 0; v < T; ++v) {
        const vFloat a = dst_reg[2 * T + v];
        dst_reg[2 * T + v] = a * a;
    }
}

// Accumulate squares of the BF16 collapse into DEST tile 2.
void sq_acc() {
#pragma GCC unroll 8
    for (int v = 0; v < T; ++v) {
        const vFloat b = dst_reg[3 * T + v];
        dst_reg[2 * T + v] = b * b + vFloat(dst_reg[2 * T + v]);
    }
}
template <int C, int V>
sfpi_inline void norm_vector() {
    constexpr int D = 2 + C % 6;  // y's DEST tile: columns 0..5 in the first window, 6..7 in the second
    constexpr int blk = 4 * (V >> 4) + ((V >> 1) & 3);
    constexpr int g = (V & 1) | (((V >> 3) & 1) << 1);
    const vFloat y = dst_reg[D * T + V];
    const vFloat r = dst_reg[blk];
    const vFloat w = dst_reg[T + 4 * C + g];
    dst_reg[D * T + V] = (y * r) * w;
}

template <int C, int... Vs>
sfpi_inline void norm_vectors(std::integer_sequence<int, Vs...>) {
    (norm_vector<C, Vs>(), ...);
}

template <int C>
void norm_apply() {
    norm_vectors<C>(std::make_integer_sequence<int, T>{});
}

}  // namespace stats_sfpu

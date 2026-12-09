// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// row_scope_sfpu.hpp — Perf 1 (row_padded_sfpu_scope): run a per-tile SFPU pass only on the SFPU vectors that hold
// the VALID rows of a row-padded tile. When x.shape[-2] % 32 = H != 0, an image's last tile row holds rows 0..H-1 only
// (decode shapes: H = 1, every tile row); everywhere else H = 32, the stock full-tile call.
//
// Mechanism (catalog examples/sfpu_tile_scope): an SFPU vector op covers 4 rows x 8 stride-2 columns; a face's walk is
// [rg0-even, rg0-odd, rg1-even, rg1-odd, ...] (rg = 4 rows), so ITERATIONS = 2 * ceil(rows / 4) covers a face's first
// `rows` rows whole. The per-face advance (_llk_math_eltwise_sfpu_inc_dst_face_addr_: SETRWC from the CR register) is
// independent of how far the body walked, so a truncated body composes with the face loop unchanged.
//   H <= 16       faces 0, 1 at ITERATIONS = 2 * ceil(H / 4)          (= VectorMode::R + ITERATIONS)
//   16 < H < 29   faces 0, 1 at 8, faces 2, 3 at 2 * ceil((H-16)/4)    (own face loop: no VectorMode expresses it)
//   H >= 29       all four faces at 8 = the stock VectorMode::RC call  (no saving: the stock call is made)
// Rows are independent through the whole op (lane-wise max / exp / sum folds, REDUCE_ROW finalizes, REDUCE_COL
// combines across members, the writer zeroes the output's padding rows), so rows >= H are don't-care: they keep
// whatever DEST held. The valid rows are bit-identical to the full-tile pass.
// Measured (perf_experiments/row_padded_sfpu_scope, Blackhole, math thread per tile, full -> H = 1): resident exp
// window 710.9 -> 92.6 ns, emit scale 107.1 -> 15.5, single shifted exp 671.8 -> 97.0, binary max 102.3 -> 21.5,
// add 131.8 -> 23.0, mul 131.8 -> 23.0; whole op (1,16,1,32768) safe f32 ~629 -> ~503 us, (1,151936) f32 176.6 ->
// 145.2 us (before Perf 1's reads / exp changes).
//
// Raw-LLK justification (helper-first policy): the stock calls cannot take an iteration count — add_binary_tile /
// mul_binary_tile / clamp_tile hardcode (VectorMode::RC, ITERATIONS = 8), binary_max_tile exposes a VectorMode but
// not ITERATIONS, the eltwise_chain MulBinary element has no row scope, and no VectorMode expresses "faces 0, 1 whole
// + the top rows of faces 2, 3". So this header calls the same ckernel::sfpu bodies (calculate_binary_max_min,
// calculate_sfpu_binary[_mul], calculate_clamp and the op's own calculate_aten_softmax_*) through its own face loop
// over _llk_math_eltwise_sfpu_start_ / _inc_dst_face_addr_ / _done_ (the body of
// _llk_math_eltwise_{unary,binary}_sfpu_params_). H = 32 always takes the stock call.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/clamp.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

namespace aten_softmax::row_scope {

constexpr uint32_t TILE_ROWS = 32;

// Vectors per face covering a face's first `rows` rows (a face has 16 rows, 4 row groups x 2 parities = 8 vectors).
constexpr int face_iters(uint32_t rows) { return rows >= 16 ? 8 : static_cast<int>(2 * ((rows + 3) / 4)); }
constexpr int top_iters(uint32_t h) { return face_iters(h); }                        // faces 0, 1 (rows 0..15)
constexpr int bottom_iters(uint32_t h) { return h <= 16 ? 0 : face_iters(h - 16); }  // faces 2, 3 (rows 16..31)
// H whose scope is the whole tile (H >= 29): callers take the stock call.
constexpr bool is_full(uint32_t h) { return top_iters(h) == 8 && bottom_iters(h) == 8; }

#ifdef TRISC_MATH
// body.operator()<IT>() runs IT vectors of the current face; the face loop advances face by face (CR-based).
template <uint32_t H, class Body>
inline __attribute__((always_inline)) void apply(Body&& body) {
    static_assert(H >= 1 && H <= TILE_ROWS, "row_scope: 1 <= H <= 32");
    constexpr int top = top_iters(H);
    constexpr int bot = bottom_iters(H);
#pragma GCC unroll 0
    for (int face = 0; face < 2; face++) {
        body.template operator()<top>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    if constexpr (bot > 0) {
#pragma GCC unroll 0
        for (int face = 0; face < 2; face++) {
            body.template operator()<bot>();
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        }
    }
}

// == _llk_math_eltwise_unary_sfpu_params_ with a row scope (bodies address DEST relative to dst_index).
template <uint32_t H, class Body>
inline __attribute__((always_inline)) void unary(uint32_t dst_index, Body&& body) {
    _llk_math_eltwise_sfpu_start_(dst_index);
    apply<H>(body);
    _llk_math_eltwise_sfpu_done_();
}

// == _llk_math_eltwise_binary_sfpu_params_ with a row scope (bodies take absolute DEST tile indices).
template <uint32_t H, class Body>
inline __attribute__((always_inline)) void binary(Body&& body) {
    _llk_math_eltwise_sfpu_start_(0);
    apply<H>(body);
    _llk_math_eltwise_sfpu_done_();
}
#endif

// Runs body<H>() for a padded row and body<32>() for a full one. H = 32 (an aligned x) compiles to body<32>() alone;
// a predicate the compiler folds to true (every tile row an image's last) to body<H>() alone.
template <uint32_t H, class Body>
ALWI void dispatch(bool padded, Body&& body) {
    if constexpr (is_full(H)) {
        body.template operator()<TILE_ROWS>();
    } else {
        if (padded) {
            body.template operator()<H>();
        } else {
            body.template operator()<TILE_ROWS>();
        }
    }
}

// Every row full (the column family, the stats tiles): the default row predicate of the scoped block operations.
struct NoPaddedRows {
    constexpr bool operator()(uint32_t) const { return false; }
};

// ---- Library SFPU calls, row-scoped (H = 32: the stock call) ----

template <uint32_t H>
ALWI void binary_max_tile(uint32_t a, uint32_t b, uint32_t o) {
    if constexpr (is_full(H)) {
        ::binary_max_tile(a, b, o);
    } else {
#ifdef TRISC_MATH
        binary<H>([=]<int IT>() { ckernel::sfpu::calculate_binary_max_min<true, IT>(a, b, o); });
#endif
    }
}

template <uint32_t H>
ALWI void add_binary_tile(uint32_t a, uint32_t b, uint32_t o) {
    if constexpr (is_full(H)) {
        ::add_binary_tile(a, b, o);
    } else {
#ifdef TRISC_MATH
        binary<H>([=]<int IT>() {
            ckernel::sfpu::calculate_sfpu_binary<
                APPROX,
                ckernel::BinaryOp::ADD,
                IT,
                DST_ACCUM_MODE,
                ckernel::DstRoundingMode::Default>(a, b, o);
        });
#endif
    }
}

template <uint32_t H>
ALWI void mul_binary_tile(uint32_t a, uint32_t b, uint32_t o) {
    if constexpr (is_full(H)) {
        ::mul_binary_tile(a, b, o);
    } else {
#ifdef TRISC_MATH
        binary<H>([=]<int IT>() {
            ckernel::sfpu::calculate_sfpu_binary_mul<APPROX, ckernel::BinaryOp::MUL, IT, DST_ACCUM_MODE>(a, b, o);
        });
#endif
    }
}

template <uint32_t H>
ALWI void clamp_tile(uint32_t idst, uint32_t lo_bits, uint32_t hi_bits) {
    if constexpr (is_full(H)) {
        ::clamp_tile(idst, lo_bits, hi_bits);
    } else {
#ifdef TRISC_MATH
        unary<H>(idst, [=]<int IT>() { ckernel::sfpu::calculate_clamp<APPROX, IT>(lo_bits, hi_bits); });
#endif
    }
}

}  // namespace aten_softmax::row_scope

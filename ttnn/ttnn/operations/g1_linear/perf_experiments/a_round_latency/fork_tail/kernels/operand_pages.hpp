// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// g1_linear operand page maps (op_design.md, Tile geometry: "logical -> page maps"). Refinement 1: transposes.
//
// Every A / B reader and injector (R1 / R1d reader, R1a line injectors incl. the split lines, R1b / R1b-bank writer
// injectors, R1e B multicast) addresses the stored operand through these, so a transposed operand is read in
// transposed TILE ORDER in-kernel (the in-tile transpose is compute's: transpose_act_kblock for A, the matmul's
// in1 unpack transpose for B). Host defines (absent = untransposed, the byte-identical Phase 0 code path: every
// pitch below folds to the old constant):
//   GM_TRANSPOSE_A    1: A is stored (..., K, M) per image
//   GM_A_IMG_M_TILES  the per-image M tile count of a transposed A (the stored image's row pitch in pages)
//   GM_TRANSPOSE_B    1: B is stored (..., N, K)
//
// A, logical tile (row R, K tile k), R = the global logical row tile (batch * tensor_m_tiles + row; image
// i = R / img_m, m = R % img_m):
//   untransposed  R * Kt + k
//   transposed    (i * Kt + k) * img_m + m  =  a_row_page(R) + k * a_k_pitch
// B, logical tile (k, column c) of batch b:
//   untransposed  b * stride + k * Nt + c
//   transposed    b * stride + c * Kt + k   =  b * stride + c * b_n_pitch + k * b_k_pitch

#include <cstdint>

#ifndef GM_TRANSPOSE_A
#define GM_TRANSPOSE_A 0
#endif
#ifndef GM_TRANSPOSE_B
#define GM_TRANSPOSE_B 0
#endif
#ifndef GM_A_IMG_M_TILES
#define GM_A_IMG_M_TILES 1
#endif

namespace gm_pg {

constexpr bool transpose_a = GM_TRANSPOSE_A != 0;
constexpr bool transpose_b = GM_TRANSPOSE_B != 0;
constexpr uint32_t a_img_m = GM_A_IMG_M_TILES;
static_assert(a_img_m >= 1);

// The A page step between consecutive K tiles of one logical row.
constexpr uint32_t a_k_pitch = transpose_a ? a_img_m : 1;

// The A page of logical (row R, K tile 0).
inline __attribute__((always_inline)) uint32_t a_row_page(uint32_t row, uint32_t tensor_k_tiles) {
    if constexpr (transpose_a) {
        return (row / a_img_m) * tensor_k_tiles * a_img_m + row % a_img_m;
    } else {
        return row * tensor_k_tiles;
    }
}

// The B page step between consecutive K rows / logical columns.
inline __attribute__((always_inline)) uint32_t b_k_pitch(uint32_t tensor_n_tiles) {
    return transpose_b ? 1 : tensor_n_tiles;
}
inline __attribute__((always_inline)) uint32_t b_n_pitch(uint32_t tensor_k_tiles) {
    return transpose_b ? tensor_k_tiles : 1;
}

}  // namespace gm_pg

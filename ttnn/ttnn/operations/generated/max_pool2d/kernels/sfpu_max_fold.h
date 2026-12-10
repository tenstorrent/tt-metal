// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d's SFPU fold: the elementwise maximum of N = 2..4 DEST tiles, written to one DEST tile, for a float
// DEST (bfloat16 or float32 operands held as fp32 in DEST).
//
// Raw LLK instead of binary_max_tile (api/compute/binary_max_min.h): Quasar's calculate_binary_max_min compares with
// SFPSWAP's int32 mode (imm12 = 0), which orders two negative floats backwards, and repairs those rows with a
// CC-guarded second swap: 9 instructions per row pair (2 SFPLOAD, SFPSWAP, SFPNOP, 2 SFPSETCC, SFPSWAP, SFPENCC,
// SFPSTORE). SFPSWAP has an fp32 compare (imm12 bit 0 = 1, tt-llk-quasar assembly.yaml; the mode Quasar's reduce,
// topk and max_pool_with_indices kernels use), which orders every pair of floats as floats: one swap is the whole
// max, 4 instructions per row pair (2 SFPLOAD, SFPSWAP, SFPSTORE; SFPSWAP stalls the next instruction by itself,
// TEN-4581). An N-operand fold loads each operand once and stores once: N loads, N - 1 swaps, 1 store, where a
// chain of N - 1 binary maxima takes 2(N - 1) loads and N - 1 stores. The library has no N-operand max at all.
//
// Exactness: a swap moves an operand, it never computes one, so the result is an input element bit for bit. The
// fp32 compare sees -0 and +0 as equal (either may be returned, they are equal values), and its handling of a
// denormal operand is the hardware's (the op's tests draw none). The result for a NaN operand is not defined by the op.
//
// Addressing is binary_max_tile's: ADDR_MOD_7 (dest.incr = 0) on the loads, ADDR_MOD_6 (dest.incr = 2, programmed by
// binary_max_tile_init) on the store, 8 row pairs per face, the face advanced by SETRWC carriage return. The body is
// recorded once per tile (not once per face) and replayed 32 times.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_max_min.h"
#endif

namespace ckernel {
#ifdef TRISC_MATH
namespace sfpu {

constexpr std::uint32_t FOLD_SWAP_IMM12_FP32 = 0x1;  // SFPSWAP imm12 bit 0: compare the registers as fp32

// N-operand max of DEST tiles in[0..N-1] into DEST tile out. Registers: operand j is loaded into LREG j; after the
// swap with operand j, LREG j holds the running max (lreg_c receives the larger, lreg_dest the smaller).
template <std::uint32_t N>
inline void fold_max_tile_(const std::uint32_t (&in)[N], const std::uint32_t out, const std::uint32_t rows) {
    static_assert(N >= 2 && N <= 4, "LREG0..3 hold the operands");
    constexpr std::uint32_t LEN = 2 * N;  // N loads + (N - 1) swaps + 1 store
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
    _llk_math_eltwise_sfpu_start_<trisc::DstTileShape::Tile32x32>(0);
    TTI_REPLAY(0, LEN, 0, 0, 0, 1);  // record the next LEN instructions
    TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, in[0] * tile_stride);
#pragma GCC unroll 4
    for (std::uint32_t j = 1; j < N; ++j) {
        TT_SFPLOAD(j, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0, in[j] * tile_stride);
        TT_SFPSWAP(FOLD_SWAP_IMM12_FP32, j, j - 1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);  // LREG j = max so far
    }
    TT_SFPSTORE(N - 1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0, out * tile_stride);
    if (rows >= 32) {
        // The whole tile: four faces of SFPU_ITERATIONS unrolled replays. A counted loop here (the partial form below
        // for every fold) cost the fold-band calls a branch per iteration, which measured slower.
#pragma GCC unroll 0
        for (std::uint32_t face = 0; face < 4; ++face) {
#pragma GCC unroll 8
            for (std::uint32_t d = 0; d < SFPU_ITERATIONS; ++d) {
                TTI_REPLAY(0, LEN, 0, 0, 0, 0);
            }
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        }
    } else {
        // Real-row folds: faces 0-1 hold the tile's rows 0-15, faces 2-3 rows 16-31, and a pair of SFPU
        // iterations covers four rows of a face (one iteration each half of its columns: with 7 of 8 iterations a
        // 30-row fold left rows 28-29's odd columns unfolded), so only the pairs that hold one of the first `rows` rows
        // run. The face step is relative to the face's start (SETRWC with CR_D), so a partial face needs nothing else.
        const std::uint32_t top = rows >= 16 ? SFPU_ITERATIONS : 2 * ((rows + 3) / 4);
        const std::uint32_t bottom = rows <= 16 ? 0 : 2 * ((rows - 13) / 4);
#pragma GCC unroll 0
        for (std::uint32_t face = 0; face < 4; ++face) {
            const std::uint32_t iterations = face < 2 ? top : bottom;
            if (iterations == 0) {
                break;
            }
#pragma GCC unroll 0
            for (std::uint32_t d = 0; d < iterations; ++d) {
                TTI_REPLAY(0, LEN, 0, 0, 0, 0);
            }
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace sfpu
#endif
}  // namespace ckernel

// `rows`: the tile's rows to fold, from row 0. FOLD_ALL_ROWS is the whole tile; a tile whose later rows are never read
// for a real output (a V-row slot past the image row, the last tile group past W_out) folds only its first rows (knob
// VFIRST_REAL_ROW_FOLDS).
constexpr uint32_t FOLD_ALL_ROWS = 32;

// out = max(a, b), elementwise, exact for float DEST. Init: binary_max_tile_init().
ALWI void fold_max_tile(uint32_t a, uint32_t b, uint32_t out, uint32_t rows = FOLD_ALL_ROWS) {
    MATH((ckernel::sfpu::fold_max_tile_<2>({a, b}, out, rows)));
}

// out = max(a, b, c).
ALWI void fold_max3_tile(uint32_t a, uint32_t b, uint32_t c, uint32_t out, uint32_t rows = FOLD_ALL_ROWS) {
    MATH((ckernel::sfpu::fold_max_tile_<3>({a, b, c}, out, rows)));
}

// out = max(a, b, c, d).
ALWI void fold_max4_tile(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t out, uint32_t rows = FOLD_ALL_ROWS) {
    MATH((ckernel::sfpu::fold_max_tile_<4>({a, b, c, d}, out, rows)));
}

// acc = max(acc, first, ..., first + n - 1), n = 1..3: one SFPU pass.
ALWI void fold_max_n_tile(uint32_t acc, uint32_t first, uint32_t n, uint32_t rows = FOLD_ALL_ROWS) {
    if (n == 1) {
        fold_max_tile(acc, first, acc, rows);
    } else if (n == 2) {
        fold_max3_tile(acc, first, first + 1, acc, rows);
    } else {
        fold_max4_tile(acc, first, first + 1, first + 2, acc, rows);
    }
}

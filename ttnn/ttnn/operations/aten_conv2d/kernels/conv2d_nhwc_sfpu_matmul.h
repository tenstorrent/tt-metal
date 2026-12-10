// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_conv2d float32 (Refinement 4): the K-block matmul of the conv on the SFPU, float32 end to end.
//
// Why not the matrix unit: SrcA / SrcB hold 19 bits (TF32), so any float32 product through the FPU (matmul, tilize)
// keeps ~2^-11 relative: the golden float32 bound is 2^-20 T. The vector unit multiplies and adds float32 in its
// LREGs, and DEST holds float32 (fp32_dest_acc_en), so every value below stays 32 bits wide:
//   - A (the im2col operand): read by the MATH RISC from the resident R1 window in L1 (the same slots the bfloat16
//     path tilizes from, tilize_from_window), one float32 word per (pixel, k), splatted across the 32 lanes with two
//     SFPLOADI (upper / lower half): never staged through SrcA, never tilized.
//   - B (the weight K-tile): unpacked straight into DEST (cb_weight_tiles is UnpackToDestFp32), then turned
//     row-oriented in place (stash_transpose): each 32-lane SFPU register holds one weight row k (32 output
//     channels).
//   - C (the output tile, pixel rows x 32 output channels): row-oriented in DEST, one row per register while it is
//     live: C[p, :] += A[p, k] * B[k, :] is one SFPMAD (a rank-1 update, 32 MACs). Spilled / reloaded between
//     K-blocks through cb_matmul_partials (Float32, UnpackToDestFp32: lossless), still row-oriented; turned back to
//     standard tile layout (the same involution) only before the final pack.
// Raw LLK: kernel_lib has no SFPU matmul (no helper takes A from L1 or keeps a rank-1 accumulator in DEST), so this
// is a custom block operation; it follows tt-llk's ckernel_sfpu_triangle_solve.h (the in-tree rank-1 SFPU pattern:
// L1 scalars splatted with SFPLOADI, rows made row-oriented with SFPTRANSP, the same DEST block addressing).
//
// DEST addressing (32-bit accumulation): a 32x32 tile is 64 DEST rows of 16 datums (faces at rows 0 / 16 / 32 / 48).
// One SFPLOAD / SFPSTORE moves 32 lanes: four rows x eight columns of a face, the even columns at an even address,
// the odd ones at address + 2. The four blocks of tile rows 4g..4g+3 sit at group_base(g) + {0, 2, 16, 18}; after
// SFPTRANSP register i holds all 32 columns of row 4g + i. Stored back to the same four blocks, row r sits at
// row_slot(r). The transform is an involution and is applied identically to B and (at the end) to C, so the
// lane <-> column order never needs to be known: C_row(p)[lane] += A[p, k] * B_row(k)[lane] holds lane by lane.
//
// Register blocking (measured; changelog.md Refinement 4): the MATH RISC's instruction issue binds, not the SFPU. A
// splat is two dynamic SFPLOADI words (~6.5 cycles with the RISC ops that build them) and the dominant cost, so each
// splat feeds as many SFPMADs as the registers allow: P pixel rows x Q output-channel tiles per step, P * Q <= 4
// accumulators in LREG0..3 (2 x 1, 2 x 2: the weight rows stay in LREG4 / LREG5 for both pixels; 1 x 3, 1 x 4: one
// splat, each weight row loaded right before its SFPMAD).

#pragma once

#include <cstdint>
#include <utility>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_ops.h"
#include "sfpi.h"
#include "internal/tt-1xx/cache.h"
#include "internal/tt-1xx/risc_common.h"
#include "llk_math_eltwise_binary_sfpu_init.h"
#include "llk_math_eltwise_sfpu_common.h"
#endif

namespace conv2d_sfpu {

constexpr uint32_t TILE_DIM = 32;
// DEST rows of one 32x32 float32 tile.
constexpr uint32_t DEST_TILE_ROWS = 64;
// The four block slots of a row group: face 0 even / odd columns, face 1 even / odd columns.
constexpr uint32_t BLOCK_OFF[4] = {0, 2, 16, 18};
constexpr uint32_t group_base(uint32_t g) { return (g % 4) * 4 + (g / 4) * 32; }
// Slot address (within a tile) of row r once the tile is row-oriented.
constexpr uint32_t row_slot(uint32_t r) { return group_base(r / 4) + BLOCK_OFF[r % 4]; }
static_assert(row_slot(1) == 2 && row_slot(2) == 16 && row_slot(4) == 4 && row_slot(31) == 62, "row slots");

// Output-channel tiles of one subblock: C at DEST [0, q), the K-tile's weight tiles at [q, 2q); q <= MAX_Q (4: the 4
// accumulator registers at one pixel row per step; the kernel caps it at half its DEST capacity).
constexpr uint32_t MAX_Q = 4;
// Pixel rows per rank-1 step for a q-tile subblock: two while their 2q accumulators fit LREG0..3.
constexpr uint32_t pixels_per_step(uint32_t q) { return q <= 2 ? 2 : 1; }

#ifdef TRISC_MATH
using namespace ckernel;

// The MATH RISC reads A through its L1 data cache (4 x 16 B lines on Blackhole, off at boot unless
// ENABLE_L1_DATA_CACHE): a pixel's A words are read in k order, so 3 of every 4 reads hit. Switched on for the block's
// reads and back after, invalidated (a fence) before them: the window is rewritten by the packer / NoC between blocks.
// Measured unet_l0_3x3 float32 46.2 -> 40.7 ms.
#if defined(ENABLE_L1_DATA_CACHE)
constexpr bool kDataCacheAtBoot = true;
#else
constexpr bool kDataCacheAtBoot = false;
#endif
constexpr bool kDataCacheForA = true;

constexpr uint32_t FP32_LD = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t FP32_ST = sfpi::SFPSTORE_MOD0_FMT_FP32;

// Accumulator register of (pixel p of the step, output-channel tile n): LREG0..3.
template <uint32_t P>
constexpr uint32_t c_reg(uint32_t p, uint32_t n) {
    return n * P + p;
}

// Program the SFPU (ADDR_MOD_7 with zero increments, the default config register). Call after any FPU / datacopy init
// and before the first SFPU instruction of a block.
inline void sfpu_init() { llk_math_eltwise_binary_sfpu_init<SfpuType::unused>(); }

// Splat a raw float32 word across the 32 lanes of LREG: two immediates (upper half, lower half; each leaves the other
// half alone), exact.
template <uint32_t LREG>
inline void splat(uint32_t bits) {
    constexpr uint32_t OP_HI = TT_OP_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, 0);
    constexpr uint32_t OP_LO = TT_OP_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, 0);
    TT_INSN(OP_HI | (bits >> 16));
    TT_INSN(OP_LO | (bits & 0xFFFFu));
}

// Standard tile layout <-> row-oriented, in place, for DEST tile `tile` (an involution). Clobbers LREG0..7.
inline void stash_transpose(uint32_t tile) {
    const uint32_t base = tile * DEST_TILE_ROWS;
#pragma GCC unroll 1
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t a = base + group_base(g);
        TT_SFPLOAD(p_sfpu::LREG0, FP32_LD, ADDR_MOD_7, a + BLOCK_OFF[0]);
        TT_SFPLOAD(p_sfpu::LREG1, FP32_LD, ADDR_MOD_7, a + BLOCK_OFF[1]);
        TT_SFPLOAD(p_sfpu::LREG2, FP32_LD, ADDR_MOD_7, a + BLOCK_OFF[2]);
        TT_SFPLOAD(p_sfpu::LREG3, FP32_LD, ADDR_MOD_7, a + BLOCK_OFF[3]);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TT_SFPSTORE(p_sfpu::LREG0, FP32_ST, ADDR_MOD_7, a + BLOCK_OFF[0]);
        TT_SFPSTORE(p_sfpu::LREG1, FP32_ST, ADDR_MOD_7, a + BLOCK_OFF[1]);
        TT_SFPSTORE(p_sfpu::LREG2, FP32_ST, ADDR_MOD_7, a + BLOCK_OFF[2]);
        TT_SFPSTORE(p_sfpu::LREG3, FP32_ST, ADDR_MOD_7, a + BLOCK_OFF[3]);
    }
}

// Weight row K of the subblock's weight tile N (DEST tile Q + N) into LREG.
template <uint32_t Q, uint32_t K, uint32_t N, uint32_t LREG>
inline void load_b_row() {
    TTI_SFPLOAD(LREG, FP32_LD, ADDR_MOD_7, (Q + N) * DEST_TILE_ROWS + row_slot(K));
}

// C(PX, N) += SPLAT * BREG.
template <uint32_t P, uint32_t N, uint32_t SPLAT, uint32_t BREG, uint32_t PX>
inline void mad() {
    TTI_SFPMAD(SPLAT, BREG, c_reg<P>(PX, N), c_reg<P>(PX, N), sfpi::SFPMAD_MOD1_OFFSET_NONE);
}

// One pixel row's MADs over the Q weight tiles, the splat in LREG6; each weight row loaded into LREG4 / LREG5
// (alternately) right before its MAD.
template <uint32_t Q, uint32_t K, uint32_t... N>
inline void one_pixel_mads(std::integer_sequence<uint32_t, N...>) {
    ((load_b_row<Q, K, N, p_sfpu::LREG4 + (N & 1)>(), mad<1, N, p_sfpu::LREG6, p_sfpu::LREG4 + (N & 1), 0>()), ...);
}

// One step of the rank-1 loop, k = K (steps run k = 0, 1, ..., 31: a weight row's stash slot row_slot(K) is a
// compile-time address in any order, and sequential k keeps the A reads sequential): C(p, n) += A[p, K] * B(K, n)
// for the step's P pixel rows and the subblock's Q tiles. Software-pipelined: x0 / x1 hold this step's A words
// (loaded one step earlier) and the step issues the next step's L1 reads before using them, so a read's latency
// hides behind the step's SFPU issue (measured unet_l0_3x3 float32 58.4 -> 45.3 ms). Steps with K >= kn (channel
// positions past the band's channels: A and the weight rows are both zero there) do nothing; kn > 0, so they are a
// suffix.
template <uint32_t P, uint32_t Q, uint32_t K>
inline void rank1_step(
    uint32_t& x0, uint32_t& x1, const volatile uint32_t* a0, const volatile uint32_t* a1, uint32_t kn) {
    if (K >= kn) {
        return;
    }
    const uint32_t c0 = x0;
    [[maybe_unused]] const uint32_t c1 = x1;
    if constexpr (K + 1 < TILE_DIM) {
        x0 = a0[K + 1];
        if constexpr (P == 2) {
            x1 = a1[K + 1];
        }
    }
    if constexpr (P == 2) {
        static_assert(Q <= 2, "two pixel rows: 2 x Q accumulators in LREG0..3");
        // Both weight rows stay in LREG4 / LREG5 for the two pixels.
        load_b_row<Q, K, 0, p_sfpu::LREG4>();
        if constexpr (Q == 2) {
            load_b_row<Q, K, 1, p_sfpu::LREG5>();
        }
        splat<p_sfpu::LREG6>(c0);
        mad<P, 0, p_sfpu::LREG6, p_sfpu::LREG4, 0>();
        if constexpr (Q == 2) {
            mad<P, 1, p_sfpu::LREG6, p_sfpu::LREG5, 0>();
        }
        splat<p_sfpu::LREG7>(c1);
        mad<P, 0, p_sfpu::LREG7, p_sfpu::LREG4, 1>();
        if constexpr (Q == 2) {
            mad<P, 1, p_sfpu::LREG7, p_sfpu::LREG5, 1>();
        }
    } else {
        splat<p_sfpu::LREG6>(c0);
        one_pixel_mads<Q, K>(std::make_integer_sequence<uint32_t, Q>{});
    }
}

template <uint32_t P, uint32_t Q, uint32_t... K>
inline void rank1_steps(
    const volatile uint32_t* a0, const volatile uint32_t* a1, uint32_t kn, std::integer_sequence<uint32_t, K...>) {
    uint32_t x0 = a0[0];
    uint32_t x1 = 0;
    if constexpr (P == 2) {
        x1 = a1[0];
    }
    (rank1_step<P, Q, K>(x0, x1, a0, a1, kn), ...);
}

// The step's accumulators C(p, n), p < P pixel rows from row p0, n < Q: loaded from DEST, or zero.
template <uint32_t P, uint32_t Q>
inline void load_c_rows(uint32_t p0, bool zero) {
    for (uint32_t n = 0; n < Q; ++n) {
        for (uint32_t p = 0; p < P; ++p) {
            const uint32_t reg = c_reg<P>(p, n);
            if (zero) {
                TT_SFPLOADI(reg, sfpi::SFPLOADI_MOD0_FLOATB, 0);
            } else {
                TT_SFPLOAD(reg, FP32_LD, ADDR_MOD_7, n * DEST_TILE_ROWS + row_slot(p0 + p));
            }
        }
    }
}

template <uint32_t P, uint32_t Q>
inline void store_c_rows(uint32_t p0) {
    for (uint32_t n = 0; n < Q; ++n) {
        for (uint32_t p = 0; p < P; ++p) {
            TT_SFPSTORE(c_reg<P>(p, n), FP32_ST, ADDR_MOD_7, n * DEST_TILE_ROWS + row_slot(p0 + p));
        }
    }
}

// P pixel rows from p0 through the 32 k steps.
template <uint32_t P, uint32_t Q>
inline void rank1_rows(const volatile uint32_t* a0, uint32_t px_stride, uint32_t p0, uint32_t kn, bool zero) {
    load_c_rows<P, Q>(p0, zero);
    rank1_steps<P, Q>(a0, a0 + px_stride, kn, std::make_integer_sequence<uint32_t, TILE_DIM>{});
    store_c_rows<P, Q>(p0);
}

// One weight K-tile into the subblock: C[p, n] += sum_{k < kn} A[p, k] * B[k, n] for the n_px valid pixel rows.
// A[p, k] = a_px0[p * px_stride + k] (words). The Q weight tiles are row-oriented at DEST [Q, 2Q); C at [0, Q).
template <uint32_t Q>
inline void rank1_ktile(const volatile uint32_t* a_px0, uint32_t px_stride, uint32_t n_px, uint32_t kn, bool zero) {
    constexpr uint32_t P = pixels_per_step(Q);
    uint32_t p = 0;
#pragma GCC unroll 1
    for (; p + P <= n_px; p += P) {
        rank1_rows<P, Q>(a_px0 + p * px_stride, px_stride, p, kn, zero);
    }
    if constexpr (P == 2) {
        if (p < n_px) {
            rank1_rows<1, Q>(a_px0 + p * px_stride, px_stride, p, kn, zero);  // the odd last pixel row
        }
    }
}

// The bias K-block: A is the ones column (A[p, 0] = 1, else 0), the weight K-tile's row 0 the bias row: C[p, :] +=
// B[0, :] for the n_px valid rows (an exact add: 1 * b is b).
template <uint32_t Q>
inline void bias_rows(uint32_t n_px, bool zero) {
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F80);  // 1.0
#pragma GCC unroll 1
    for (uint32_t p = 0; p < n_px; ++p) {
        load_c_rows<1, Q>(p, zero);
        one_pixel_mads<Q, 0>(std::make_integer_sequence<uint32_t, Q>{});
        store_c_rows<1, Q>(p);
    }
}

// The MATH-thread body of one (subblock, weight K-tile): weight tiles row-oriented, then the rank-1 updates (or the
// bias add). The weight tiles were just unpacked into DEST [Q, 2Q). DEST is addressed absolutely from the section
// base (tile index * 64 rows), as tt-llk's triangle solve does.
template <uint32_t Q>
inline void ktile(
    const volatile uint32_t* a_px0, uint32_t px_stride, uint32_t n_px, uint32_t kn, bool zero, bool bias) {
    sfpu_init();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t n = 0; n < Q; ++n) {
        stash_transpose(Q + n);
    }
    if (bias) {
        bias_rows<Q>(n_px, zero);
    } else {
        if constexpr (kDataCacheForA != kDataCacheAtBoot) {
            set_l1_data_cache<kDataCacheForA>();
        }
        invalidate_l1_cache();
        rank1_ktile<Q>(a_px0, px_stride, n_px, kn, zero);
        if constexpr (kDataCacheForA != kDataCacheAtBoot) {
            set_l1_data_cache<kDataCacheAtBoot>();
            invalidate_l1_cache();
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// C tiles [0, q) back to standard tile layout (before the final pack).
inline void finish_c(uint32_t q) {
    sfpu_init();
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t n = 0; n < q; ++n) {
        stash_transpose(n);
    }
    _llk_math_eltwise_sfpu_done_();
}

#endif  // TRISC_MATH

}  // namespace conv2d_sfpu

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-row RMSNorm and LayerNorm SFPU kernels for packed (M, 32), stacked (16/32, 32), and
// 1-face (16, 16) tiles (M in {1, 2, 4, 8}, TILE_H in {M, 16, 32}). Faces sit at offset f * 8
// SFPU vectors regardless of face_r_dim; stacked M in {1, 2} folds subvectors via subvec_transp.
// Wide-row LayerNorm and K-chunk RMSNorm share a 1-tile stats layout: Face 0 holds mean and
// Face 1 holds sum-of-squares / inv_std (hi+lo double-BF16 when !STATS_IS_FP32).
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_row_common.h"
#include "ckernel_sfpu_rsqrt.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu::row_norm {

using row_common::kFaceVecs;
using row_common::kTileVecs;
using row_common::round_for_dest;
using row_common::store;
using row_common::subvec_sum;
using row_common::valid_num_rows;

constexpr std::uint32_t kMaxUnrollTiles = 8;

// Hardware full-DEST ceiling; SFPU bodies are sync-mode-agnostic, and the Compute API enforces
// the tighter DST_SYNC_MODE bound (SyncHalf: 4 FP32 / 8 BF16; SyncFull: 8 FP32 / 16 BF16).
template <bool is_fp32_dest_acc_en>
constexpr std::uint32_t kMaxFullDestTiles =
    get_dest_max_tiles<DstSync::SyncFull, is_fp32_dest_acc_en, DstTileShape::Tile32x32>();

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H>
constexpr bool valid_tile_h =
    valid_num_rows<NUM_ROWS> &&
    (TILE_H == 1 || TILE_H == 2 || TILE_H == 4 || TILE_H == 8 || TILE_H == 16 || TILE_H == 32) && (TILE_H >= NUM_ROWS);

template <std::uint32_t NUM_TILES>
constexpr bool valid_num_tiles = (NUM_TILES >= 1u && NUM_TILES <= kMaxUnrollTiles);

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H, std::uint32_t TILE_W = 32>
constexpr bool valid_tile_shape =
    valid_tile_h<NUM_ROWS, TILE_H> && (TILE_W == 32 || (TILE_W == 16 && TILE_H == 16 && NUM_ROWS == 1));

template <std::uint32_t TILE_H>
constexpr int kFacesR = (TILE_H == 32) ? 2 : 1;

template <std::uint32_t TILE_W>
constexpr int kFacesC = (TILE_W == 32) ? 2 : 1;

template <std::uint32_t TILE_H, std::uint32_t TILE_W = 32>
constexpr int kFaces = kFacesR<TILE_H> * kFacesC<TILE_W>;

template <std::uint32_t TILE_H>
constexpr int kRowGroups = (TILE_H >= 16) ? 4 : (TILE_H == 8 ? 2 : 1);

// Unrolled tile/face/row-group loop drivers keeping dst_reg indices compile-time constant.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, std::uint32_t TILE_W = 32, typename Fn>
sfpi_inline void for_each_row_group(Fn&& fn) {
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(TILE_W == 16 || TILE_W == 32, "row_norm: TILE_W must be 16 or 32");
#pragma GCC unroll 8
    for (std::uint32_t t = 0; t < NUM_TILES; ++t) {
#pragma GCC unroll 2
        for (int fr = 0; fr < kFacesR<TILE_H>; ++fr) {
#pragma GCC unroll 2
            for (int fc = 0; fc < kFacesC<TILE_W>; ++fc) {
                const int f = fr * 2 + fc;
#pragma GCC unroll 4
                for (int g = 0; g < kRowGroups<TILE_H>; ++g) {
                    fn(static_cast<int>(t) * kTileVecs + f * kFaceVecs + 2 * g);
                }
            }
        }
    }
}

// Walks even/odd row-group pairs (step 2) for M == 8: v+0..v+1 hold rows 0..3, v+2..v+3 hold rows 4..7.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, typename Fn>
sfpi_inline void for_each_row_group_pair(Fn&& fn) {
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
#pragma GCC unroll 8
    for (std::uint32_t t = 0; t < NUM_TILES; ++t) {
#pragma GCC unroll 4
        for (int f = 0; f < kFaces<TILE_H>; ++f) {
#pragma GCC unroll 2
            for (int g = 0; g < kRowGroups<TILE_H>; g += 2) {
                fn(static_cast<int>(t) * kTileVecs + f * kFaceVecs + 2 * g);
            }
        }
    }
}

// Walks one half-band (HALF == 0 for rows 0..3, HALF == 1 for rows 4..7) for single-pass M == 8 LayerNorm/RMSNorm.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF, typename Fn>
sfpi_inline void for_each_half_row_group(Fn&& fn) {
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(HALF == 0 || HALF == 1, "row_norm: HALF must be 0 or 1");
#pragma GCC unroll 8
    for (std::uint32_t t = 0; t < NUM_TILES; ++t) {
#pragma GCC unroll 4
        for (int f = 0; f < kFaces<TILE_H>; ++f) {
#pragma GCC unroll 2
            for (int g = HALF; g < kRowGroups<TILE_H>; g += 2) {
                fn(static_cast<int>(t) * kTileVecs + f * kFaceVecs + 2 * g);
            }
        }
    }
}

// Walks the vectors for_each_row_group visits, four at a time: two row groups of a face, or, with one
// row group per face (TILE_H < 8), the row group of both faces.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, typename Fn>
sfpi_inline void for_each_row_group_quad(Fn&& fn) {
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
#pragma GCC unroll 8
    for (std::uint32_t t = 0; t < NUM_TILES; ++t) {
        const int base = static_cast<int>(t) * kTileVecs;
        if constexpr (kRowGroups<TILE_H> == 1) {
            static_assert(kFaces<TILE_H> == 2, "row_norm: one row group per face means two faces");
            fn(base, base + 1, base + kFaceVecs, base + kFaceVecs + 1);
        } else {
#pragma GCC unroll 4
            for (int f = 0; f < kFaces<TILE_H>; ++f) {
#pragma GCC unroll 2
                for (int g = 0; g < kRowGroups<TILE_H>; g += 2) {
                    const int v = base + f * kFaceVecs + 2 * g;
                    fn(v, v + 1, v + 2, v + 3);
                }
            }
        }
    }
}

// Walks the vectors for_each_half_row_group visits, four at a time: the half's two row groups of a
// face, or, with one per face (TILE_H == 8), its row group of both faces.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF, typename Fn>
sfpi_inline void for_each_half_row_group_quad(Fn&& fn) {
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(HALF == 0 || HALF == 1, "row_norm: HALF must be 0 or 1");
    static_assert(kRowGroups<TILE_H> >= 2, "row_norm: half bands need two row groups per face");
#pragma GCC unroll 8
    for (std::uint32_t t = 0; t < NUM_TILES; ++t) {
        const int base = static_cast<int>(t) * kTileVecs + 2 * HALF;
        if constexpr (kRowGroups<TILE_H> == 2) {
            static_assert(kFaces<TILE_H> == 2, "row_norm: two row groups per face means two faces");
            fn(base, base + 1, base + kFaceVecs, base + kFaceVecs + 1);
        } else {
#pragma GCC unroll 4
            for (int f = 0; f < kFaces<TILE_H>; ++f) {
                const int v = base + f * kFaceVecs;
                fn(v, v + 1, v + 4, v + 5);
            }
        }
    }
}

// Four-wide DST rewrites: each step (load, arithmetic, round, store) runs across four vectors
// to avoid back-to-back register stalls and enable GCC's replay buffer.
template <bool is_fp32_dest_acc_en>
sfpi_inline void store4(
    int v0, int v1, int v2, int v3, sfpi::vFloat x0, sfpi::vFloat x1, sfpi::vFloat x2, sfpi::vFloat x3) {
    x0 = round_for_dest<is_fp32_dest_acc_en>(x0);
    x1 = round_for_dest<is_fp32_dest_acc_en>(x1);
    x2 = round_for_dest<is_fp32_dest_acc_en>(x2);
    x3 = round_for_dest<is_fp32_dest_acc_en>(x3);
    sfpi::dst_reg[v0] = x0;
    sfpi::dst_reg[v1] = x1;
    sfpi::dst_reg[v2] = x2;
    sfpi::dst_reg[v3] = x3;
}

template <bool is_fp32_dest_acc_en>
sfpi_inline void scale4(int v0, int v1, int v2, int v3, sfpi::vFloat s01, sfpi::vFloat s23) {
    sfpi::vFloat x0 = sfpi::dst_reg[v0];
    sfpi::vFloat x1 = sfpi::dst_reg[v1];
    sfpi::vFloat x2 = sfpi::dst_reg[v2];
    sfpi::vFloat x3 = sfpi::dst_reg[v3];
    x0 *= s01;
    x1 *= s01;
    x2 *= s23;
    x3 *= s23;
    store4<is_fp32_dest_acc_en>(v0, v1, v2, v3, x0, x1, x2, x3);
}

template <bool is_fp32_dest_acc_en>
sfpi_inline void mul_add4(int v0, int v1, int v2, int v3, sfpi::vFloat a, sfpi::vFloat b) {
    sfpi::vFloat x0 = sfpi::dst_reg[v0];
    sfpi::vFloat x1 = sfpi::dst_reg[v1];
    sfpi::vFloat x2 = sfpi::dst_reg[v2];
    sfpi::vFloat x3 = sfpi::dst_reg[v3];
    x0 = x0 * a + b;
    x1 = x1 * a + b;
    x2 = x2 * a + b;
    x3 = x3 * a + b;
    store4<is_fp32_dest_acc_en>(v0, v1, v2, v3, x0, x1, x2, x3);
}

template <bool is_fp32_dest_acc_en>
sfpi_inline void sub_mul4(int v0, int v1, int v2, int v3, sfpi::vFloat m, sfpi::vFloat a) {
    sfpi::vFloat x0 = sfpi::dst_reg[v0];
    sfpi::vFloat x1 = sfpi::dst_reg[v1];
    sfpi::vFloat x2 = sfpi::dst_reg[v2];
    sfpi::vFloat x3 = sfpi::dst_reg[v3];
    x0 -= m;
    x1 -= m;
    x2 -= m;
    x3 -= m;
    x0 *= a;
    x1 *= a;
    x2 *= a;
    x3 *= a;
    store4<is_fp32_dest_acc_en>(v0, v1, v2, v3, x0, x1, x2, x3);
}

// Horizontal column reduction + subvector folding whenever TILE_H > NUM_ROWS for M in {1, 2}.
template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H>
sfpi_inline sfpi::vFloat reduce_row_lanes(sfpi::vFloat v) {
    v = subvec_sum(v);
    if constexpr (NUM_ROWS == 1 && TILE_H == 2) {
        sfpi::vFloat a = v, b = v, c = v, d = v;
        sfpi::vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        sfpi::subvec_transp(a, b, c, d, z0, z1, z2, z3);
        a = a + b;
        return a;
    } else if constexpr (NUM_ROWS == 1 && TILE_H >= 4) {
        sfpi::vFloat a = v, b = v, c = v, d = v;
        sfpi::vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        sfpi::subvec_transp(a, b, c, d, z0, z1, z2, z3);
        a = (a + b) + (c + d);
        return a;
    } else if constexpr (NUM_ROWS == 2 && TILE_H >= 4) {
        sfpi::vFloat a = v, b = v, c = v, d = v;
        sfpi::vFloat z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        sfpi::subvec_transp(a, b, c, d, z0, z1, z2, z3);
        a = a + c;
        b = b + d;
        c = a;
        d = b;
        sfpi::subvec_transp(a, b, c, d, z0, z1, z2, z3);
        return a;
    } else {
        return v;
    }
}

// Compact per-row statistic load/store inside one face (FACE in {0, 1}) of TILE.
// When STATS_IS_FP32 is false (BF16 DEST or a BF16 L1 stats CB), stores hi + lo double-BF16 across
// even/odd column vectors of the same row-group (~15-bit mantissa preserved across chunks and through
// BF16 L1 pack/copy_tile for every M in {1, 2, 4, 8}, even when DEST itself runs in FP32).
template <std::uint32_t TILE, int FACE, std::uint32_t NUM_ROWS, bool STATS_IS_FP32>
sfpi_inline void load_packed_stat(sfpi::vFloat& top, sfpi::vFloat& bot) {
    constexpr int base = static_cast<int>(TILE) * kTileVecs + FACE * kFaceVecs;
    if constexpr (STATS_IS_FP32) {
        top = sfpi::dst_reg[base + 0];
        if constexpr (NUM_ROWS == 8) {
            bot = sfpi::dst_reg[base + 2];
        }
    } else {
        sfpi::vFloat hi = sfpi::dst_reg[base + 0];
        sfpi::vFloat lo = sfpi::dst_reg[base + 1];
        top = hi + lo;
        if constexpr (NUM_ROWS == 8) {
            sfpi::vFloat bhi = sfpi::dst_reg[base + 2];
            sfpi::vFloat blo = sfpi::dst_reg[base + 3];
            bot = bhi + blo;
        }
    }
}

template <std::uint32_t TILE, int FACE, std::uint32_t NUM_ROWS, bool STATS_IS_FP32>
sfpi_inline void store_packed_stat(sfpi::vFloat top, sfpi::vFloat bot) {
    constexpr int base = static_cast<int>(TILE) * kTileVecs + FACE * kFaceVecs;
    if constexpr (STATS_IS_FP32) {
        sfpi::dst_reg[base + 0] = top;
        if constexpr (NUM_ROWS == 8) {
            sfpi::dst_reg[base + 2] = bot;
        }
    } else {
        sfpi::vFloat hi = round_for_dest<false>(top);
        sfpi::vFloat lo = round_for_dest<false>(top - hi);
        sfpi::dst_reg[base + 0] = hi;
        sfpi::dst_reg[base + 1] = lo;
        if constexpr (NUM_ROWS == 8) {
            sfpi::vFloat bhi = round_for_dest<false>(bot);
            sfpi::vFloat blo = round_for_dest<false>(bot - bhi);
            sfpi::dst_reg[base + 2] = bhi;
            sfpi::dst_reg[base + 3] = blo;
        }
    }
}

// Replicate a row vector across the footprint of a ROW_H-row tile in slot TILE so FPU
// bcast_dest_reuse (face 0, BroadcastType::COL) or mul_tiles_bcast_cols (all faces) can consume column 0 directly.
template <
    std::uint32_t TILE,
    std::uint32_t NUM_ROWS,
    bool is_fp32_dest_acc_en,
    std::uint32_t ROW_H = NUM_ROWS,
    bool FACE0_ONLY = false,
    std::uint32_t TILE_W = 32>
sfpi_inline void store_row_vector(sfpi::vFloat top, sfpi::vFloat bot) {
    static_assert(valid_tile_shape<NUM_ROWS, ROW_H, TILE_W>, "row_norm: invalid (NUM_ROWS, ROW_H, TILE_W)");
    static_assert(TILE < kMaxFullDestTiles<is_fp32_dest_acc_en>, "row_norm: TILE exceeds DEST capacity");
    constexpr int nfaces = FACE0_ONLY ? 1 : kFaces<ROW_H, TILE_W>;
    if constexpr (NUM_ROWS == 8) {
#pragma GCC unroll 4
        for (int f = 0; f < nfaces; ++f) {
#pragma GCC unroll 2
            for (int g = 0; g < kRowGroups<ROW_H>; g += 2) {
                const int v = static_cast<int>(TILE) * kTileVecs + f * kFaceVecs + 2 * g;
                store<is_fp32_dest_acc_en>(v + 0, top);
                store<is_fp32_dest_acc_en>(v + 1, top);
                store<is_fp32_dest_acc_en>(v + 2, bot);
                store<is_fp32_dest_acc_en>(v + 3, bot);
            }
        }
    } else {
        (void)bot;
#pragma GCC unroll 4
        for (int f = 0; f < nfaces; ++f) {
#pragma GCC unroll 4
            for (int g = 0; g < kRowGroups<ROW_H>; ++g) {
                const int v = static_cast<int>(TILE) * kTileVecs + f * kFaceVecs + 2 * g;
                store<is_fp32_dest_acc_en>(v + 0, top);
                store<is_fp32_dest_acc_en>(v + 1, top);
            }
        }
    }
}

// Half-band helpers for single-pass M == 8 LayerNorm: processing rows 0..3 (HALF=0) then
// rows 4..7 (HALF=1) keeps peak live LRegs across rsqrt at 2 (mean + var) instead of 4.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF>
sfpi_inline sfpi::vFloat sum_values_half() {
    sfpi::vFloat acc0 = 0.0f;
    sfpi::vFloat acc1 = 0.0f;
    for_each_half_row_group<TILE_H, NUM_TILES, HALF>([&](int v) __attribute__((always_inline)) {
        acc0 += sfpi::dst_reg[v + 0];
        acc1 += sfpi::dst_reg[v + 1];
    });
    return subvec_sum(acc0 + acc1);
}

template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF>
sfpi_inline sfpi::vFloat sum_centered_squares_half(sfpi::vFloat mean) {
    sfpi::vFloat acc0 = 0.0f;
    sfpi::vFloat acc1 = 0.0f;
    for_each_half_row_group<TILE_H, NUM_TILES, HALF>([&](int v) __attribute__((always_inline)) {
        sfpi::vFloat d0 = sfpi::dst_reg[v + 0] - mean;
        sfpi::vFloat d1 = sfpi::dst_reg[v + 1] - mean;
        acc0 += d0 * d0;
        acc1 += d1 * d1;
    });
    return subvec_sum(acc0 + acc1);
}

template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF, bool is_fp32_dest_acc_en>
sfpi_inline void center_scale_half(sfpi::vFloat mean, sfpi::vFloat inv_std) {
    if constexpr (!is_fp32_dest_acc_en) {
        const sfpi::vFloat neg_mean_inv = -(mean * inv_std);
        for_each_half_row_group_quad<TILE_H, NUM_TILES, HALF>(
            [&](int v0, int v1, int v2, int v3)
                __attribute__((always_inline)) { mul_add4<false>(v0, v1, v2, v3, inv_std, neg_mean_inv); });
    } else {
        for_each_half_row_group_quad<TILE_H, NUM_TILES, HALF>(
            [&](int v0, int v1, int v2, int v3)
                __attribute__((always_inline)) { sub_mul4<true>(v0, v1, v2, v3, mean, inv_std); });
    }
}

// Half-band helpers for single-pass M == 8 RMSNorm: even and odd columns accumulate apart and add
// at the end (same order as M == 1) so each packed row equals the row normalized alone bit for bit.
template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF>
sfpi_inline sfpi::vFloat sum_squares_half() {
    sfpi::vFloat acc0 = 0.0f;
    sfpi::vFloat acc1 = 0.0f;
    for_each_half_row_group<TILE_H, NUM_TILES, HALF>([&](int v) __attribute__((always_inline)) {
        sfpi::vFloat x0 = sfpi::dst_reg[v + 0];
        sfpi::vFloat x1 = sfpi::dst_reg[v + 1];
        acc0 += x0 * x0;
        acc1 += x1 * x1;
    });
    return subvec_sum(acc0 + acc1);
}

template <std::uint32_t TILE_H, std::uint32_t NUM_TILES, int HALF, bool is_fp32_dest_acc_en>
sfpi_inline void scale_half(sfpi::vFloat inv_rms) {
    for_each_half_row_group_quad<TILE_H, NUM_TILES, HALF>(
        [&](int v0, int v1, int v2, int v3)
            __attribute__((always_inline)) { scale4<is_fp32_dest_acc_en>(v0, v1, v2, v3, inv_rms, inv_rms); });
}

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H, std::uint32_t NUM_TILES, std::uint32_t TILE_W = 32>
sfpi_inline void sum_values(sfpi::vFloat& top, sfpi::vFloat& bot) {
    static_assert(valid_tile_shape<NUM_ROWS, TILE_H, TILE_W>, "row_norm: invalid (NUM_ROWS, TILE_H, TILE_W)");
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    if constexpr (NUM_ROWS == 8) {
        sfpi::vFloat acc_top = 0.0f;
        sfpi::vFloat acc_bot = 0.0f;
        for_each_row_group_pair<TILE_H, NUM_TILES>([&](int v) __attribute__((always_inline)) {
            acc_top += sfpi::dst_reg[v + 0];
            acc_bot += sfpi::dst_reg[v + 2];
            acc_top += sfpi::dst_reg[v + 1];
            acc_bot += sfpi::dst_reg[v + 3];
        });
        top = subvec_sum(acc_top);
        bot = subvec_sum(acc_bot);
    } else {
        sfpi::vFloat acc0 = 0.0f;
        sfpi::vFloat acc1 = 0.0f;
        for_each_row_group<TILE_H, NUM_TILES, TILE_W>([&](int v) __attribute__((always_inline)) {
            acc0 += sfpi::dst_reg[v + 0];
            acc1 += sfpi::dst_reg[v + 1];
        });
        top = reduce_row_lanes<NUM_ROWS, TILE_H>(acc0 + acc1);
    }
}

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H, std::uint32_t NUM_TILES>
sfpi_inline void sum_squares(sfpi::vFloat& top, sfpi::vFloat& bot) {
    static_assert(valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    if constexpr (NUM_ROWS == 8) {
        sfpi::vFloat acc_top = 0.0f;
        sfpi::vFloat acc_bot = 0.0f;
        for_each_row_group_pair<TILE_H, NUM_TILES>([&](int v) __attribute__((always_inline)) {
            sfpi::vFloat x0 = sfpi::dst_reg[v + 0];
            sfpi::vFloat x2 = sfpi::dst_reg[v + 2];
            acc_top += x0 * x0;
            acc_bot += x2 * x2;
            sfpi::vFloat x1 = sfpi::dst_reg[v + 1];
            sfpi::vFloat x3 = sfpi::dst_reg[v + 3];
            acc_top += x1 * x1;
            acc_bot += x3 * x3;
        });
        top = subvec_sum(acc_top);
        bot = subvec_sum(acc_bot);
    } else {
        sfpi::vFloat acc0 = 0.0f;
        sfpi::vFloat acc1 = 0.0f;
        for_each_row_group<TILE_H, NUM_TILES>([&](int v) __attribute__((always_inline)) {
            sfpi::vFloat x0 = sfpi::dst_reg[v + 0];
            sfpi::vFloat x1 = sfpi::dst_reg[v + 1];
            acc0 += x0 * x0;
            acc1 += x1 * x1;
        });
        top = reduce_row_lanes<NUM_ROWS, TILE_H>(acc0 + acc1);
    }
}

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H, std::uint32_t NUM_TILES>
sfpi_inline void sum_centered_squares(
    sfpi::vFloat mean_top, sfpi::vFloat mean_bot, sfpi::vFloat& var_top, sfpi::vFloat& var_bot) {
    static_assert(valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    if constexpr (NUM_ROWS == 8) {
        sfpi::vFloat acc_top = 0.0f;
        sfpi::vFloat acc_bot = 0.0f;
        for_each_row_group_pair<TILE_H, NUM_TILES>([&](int v) __attribute__((always_inline)) {
            sfpi::vFloat d0 = sfpi::dst_reg[v + 0] - mean_top;
            sfpi::vFloat d2 = sfpi::dst_reg[v + 2] - mean_bot;
            acc_top += d0 * d0;
            acc_bot += d2 * d2;
            sfpi::vFloat d1 = sfpi::dst_reg[v + 1] - mean_top;
            sfpi::vFloat d3 = sfpi::dst_reg[v + 3] - mean_bot;
            acc_top += d1 * d1;
            acc_bot += d3 * d3;
        });
        var_top = subvec_sum(acc_top);
        var_bot = subvec_sum(acc_bot);
    } else {
        (void)mean_bot;
        sfpi::vFloat acc0 = 0.0f;
        sfpi::vFloat acc1 = 0.0f;
        for_each_row_group<TILE_H, NUM_TILES>([&](int v) __attribute__((always_inline)) {
            sfpi::vFloat d0 = sfpi::dst_reg[v + 0] - mean_top;
            sfpi::vFloat d1 = sfpi::dst_reg[v + 1] - mean_top;
            acc0 += d0 * d0;
            acc1 += d1 * d1;
        });
        var_top = reduce_row_lanes<NUM_ROWS, TILE_H>(acc0 + acc1);
    }
}

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H, std::uint32_t NUM_TILES, bool is_fp32_dest_acc_en>
sfpi_inline void scale_tiles(sfpi::vFloat top, sfpi::vFloat bot) {
    static_assert(valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    if constexpr (NUM_ROWS == 8) {
        for_each_row_group_pair<TILE_H, NUM_TILES>([&](int v) __attribute__((always_inline)) {
            scale4<is_fp32_dest_acc_en>(v + 0, v + 1, v + 2, v + 3, top, bot);
        });
    } else {
        (void)bot;
        for_each_row_group_quad<TILE_H, NUM_TILES>([&](int v0, int v1, int v2, int v3) __attribute__((always_inline)) {
            scale4<is_fp32_dest_acc_en>(v0, v1, v2, v3, top, top);
        });
    }
}

template <std::uint32_t NUM_ROWS, std::uint32_t TILE_H, std::uint32_t NUM_TILES, bool is_fp32_dest_acc_en>
sfpi_inline void center_scale_tiles(
    sfpi::vFloat mean_top, sfpi::vFloat mean_bot, sfpi::vFloat inv_top, sfpi::vFloat inv_bot) {
    static_assert(valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    // M == 8 walks rows 0..3, then rows 4..7, keeping six live LRegs instead of eight.
    if constexpr (!is_fp32_dest_acc_en) {
        const sfpi::vFloat neg_top = -(mean_top * inv_top);
        if constexpr (NUM_ROWS == 8) {
            for_each_half_row_group_quad<TILE_H, NUM_TILES, 0>(
                [&](int v0, int v1, int v2, int v3)
                    __attribute__((always_inline)) { mul_add4<false>(v0, v1, v2, v3, inv_top, neg_top); });
            const sfpi::vFloat neg_bot = -(mean_bot * inv_bot);
            for_each_half_row_group_quad<TILE_H, NUM_TILES, 1>(
                [&](int v0, int v1, int v2, int v3)
                    __attribute__((always_inline)) { mul_add4<false>(v0, v1, v2, v3, inv_bot, neg_bot); });
        } else {
            (void)mean_bot;
            (void)inv_bot;
            for_each_row_group_quad<TILE_H, NUM_TILES>(
                [&](int v0, int v1, int v2, int v3)
                    __attribute__((always_inline)) { mul_add4<false>(v0, v1, v2, v3, inv_top, neg_top); });
        }
    } else if constexpr (NUM_ROWS == 8) {
        for_each_half_row_group_quad<TILE_H, NUM_TILES, 0>(
            [&](int v0, int v1, int v2, int v3)
                __attribute__((always_inline)) { sub_mul4<true>(v0, v1, v2, v3, mean_top, inv_top); });
        for_each_half_row_group_quad<TILE_H, NUM_TILES, 1>(
            [&](int v0, int v1, int v2, int v3)
                __attribute__((always_inline)) { sub_mul4<true>(v0, v1, v2, v3, mean_bot, inv_bot); });
    } else {
        (void)mean_bot;
        (void)inv_bot;
        for_each_row_group_quad<TILE_H, NUM_TILES>([&](int v0, int v1, int v2, int v3) __attribute__((always_inline)) {
            sub_mul4<true>(v0, v1, v2, v3, mean_top, inv_top);
        });
    }
}

// Compute rsqrt(v * inv_width + eps) keeping constants dead before _calculate_sqrt_body_.
template <std::uint32_t NUM_ROWS, bool APPROXIMATION_MODE, bool FAST_APPROX, bool SCALE_SUM>
sfpi_inline void scale_add_rsqrt(
    sfpi::vFloat& top, sfpi::vFloat& bot, const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    {
        const sfpi::vFloat eps = Converter::as_float(epsilon_bits);
        if constexpr (SCALE_SUM) {
            const sfpi::vFloat inv_w = Converter::as_float(inv_width_bits);
            top = top * inv_w + eps;
            if constexpr (NUM_ROWS == 8) {
                bot = bot * inv_w + eps;
            }
        } else {
            (void)inv_width_bits;
            top = top + eps;
            if constexpr (NUM_ROWS == 8) {
                bot = bot + eps;
            }
        }
    }
    top = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(top);
    if constexpr (NUM_ROWS == 8) {
        bot = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(bot);
    }
}

// Adds the packed statistic in Face 1 of tiles [FIRST, NUM_STATS) to top/bot, in FP32.
template <std::uint32_t FIRST, std::uint32_t NUM_STATS, std::uint32_t NUM_ROWS, bool STATS_IS_FP32>
sfpi_inline void add_packed_stats(sfpi::vFloat& top, sfpi::vFloat& bot) {
    if constexpr (FIRST < NUM_STATS) {
        sfpi::vFloat t, b;
        load_packed_stat<FIRST, 1, NUM_ROWS, STATS_IS_FP32>(t, b);
        top += t;
        if constexpr (NUM_ROWS == 8) {
            bot += b;
        }
        add_packed_stats<FIRST + 1, NUM_STATS, NUM_ROWS, STATS_IS_FP32>(top, bot);
    }
}

}  // namespace ckernel::sfpu::row_norm

namespace ckernel::sfpu {

template <bool APPROXIMATION_MODE>
inline void _row_norm_init_() {
    sqrt_init<APPROXIMATION_MODE>();
}

// Entry points are noinline to scope GCC's rvtt_replay buffer per leaf, and end with WAIT_SFPU
// so follow-on FPU ops see completed DEST writes.

// Single-pass in-DST per-row RMSNorm across NUM_TILES tiles starting at dst_reg[0].
template <
    bool APPROXIMATION_MODE,
    bool FAST_APPROX,
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    bool SCALE_SUM = true>
__attribute__((noinline)) inline void _calculate_row_rmsnorm_(
    const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    sfpi::vFloat top, bot;
    row_norm::sum_squares<NUM_ROWS, TILE_H, NUM_TILES>(top, bot);
    row_norm::scale_add_rsqrt<NUM_ROWS, APPROXIMATION_MODE, FAST_APPROX, SCALE_SUM>(
        top, bot, inv_width_bits, epsilon_bits);
    row_norm::scale_tiles<NUM_ROWS, TILE_H, NUM_TILES, is_fp32_dest_acc_en>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// Single-pass in-DST per-row RMSNorm of M == 8 rows, rows 0..3 then rows 4..7, each row summed and scaled in
// the M == 1 order so native-tile outputs equal each row normalized alone bit for bit.
template <
    bool APPROXIMATION_MODE,
    bool FAST_APPROX,
    bool is_fp32_dest_acc_en,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    bool SCALE_SUM = true>
__attribute__((noinline)) inline void _calculate_row_rmsnorm_halves_(
    const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    static_assert(row_norm::valid_tile_h<8, TILE_H>, "row_norm: invalid (8, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    {
        sfpi::vFloat inv_rms = row_norm::sum_squares_half<TILE_H, NUM_TILES, 0>();
        sfpi::vFloat unused;
        row_norm::scale_add_rsqrt<1, APPROXIMATION_MODE, FAST_APPROX, SCALE_SUM>(
            inv_rms, unused, inv_width_bits, epsilon_bits);
        row_norm::scale_half<TILE_H, NUM_TILES, 0, is_fp32_dest_acc_en>(inv_rms);
    }
    {
        sfpi::vFloat inv_rms = row_norm::sum_squares_half<TILE_H, NUM_TILES, 1>();
        sfpi::vFloat unused;
        row_norm::scale_add_rsqrt<1, APPROXIMATION_MODE, FAST_APPROX, SCALE_SUM>(
            inv_rms, unused, inv_width_bits, epsilon_bits);
        row_norm::scale_half<TILE_H, NUM_TILES, 1, is_fp32_dest_acc_en>(inv_rms);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// FPU-assisted RMSNorm tail: sums NUM_TILES pre-squared tiles [0, NUM_TILES) in FP32, computes
// inv_rms = rsqrt(sum * inv_width + eps), and replicates inv_rms into tile 0 (face 0 only when
// FACE0_ONLY is true for bcast_dest_reuse BroadcastType::COL, or all faces for L1 pack + mul_tiles_bcast_cols).
template <
    bool APPROXIMATION_MODE,
    bool FAST_APPROX,
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    bool SCALE_SUM = true,
    bool FACE0_ONLY = false,
    std::uint32_t TILE_W = 32>
__attribute__((noinline)) inline void _calculate_row_reduce_scale_add_rsqrt_(
    const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    static_assert(row_norm::valid_tile_shape<NUM_ROWS, TILE_H, TILE_W>, "row_norm: invalid (NUM_ROWS, TILE_H, TILE_W)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    sfpi::vFloat top, bot;
    row_norm::sum_values<NUM_ROWS, TILE_H, NUM_TILES, TILE_W>(top, bot);
    row_norm::scale_add_rsqrt<NUM_ROWS, APPROXIMATION_MODE, FAST_APPROX, SCALE_SUM>(
        top, bot, inv_width_bits, epsilon_bits);
    row_norm::store_row_vector<0, NUM_ROWS, is_fp32_dest_acc_en, TILE_H, FACE0_ONLY, TILE_W>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// Single-pass in-DST per-row LayerNorm across NUM_TILES tiles starting at dst_reg[0].
// Keeps mean, centered differences, and variance in FP32 registers (no BF16 centered scratch).
// For stacked M in {1, 2} (TILE_H in {16, 32}), SCRATCH_TILE (default NUM_TILES) holds mean across
// subvec_transp (using hi+lo double-BF16 when !is_fp32_dest_acc_en to preserve ~15-bit mantissa).
template <
    bool APPROXIMATION_MODE,
    bool FAST_APPROX,
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    std::uint32_t SCRATCH_TILE = NUM_TILES>
__attribute__((noinline)) inline void _calculate_row_layernorm_(
    const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    if constexpr (NUM_ROWS == 8) {
        {
            sfpi::vFloat mean = row_norm::sum_values_half<TILE_H, NUM_TILES, 0>();
            mean *= Converter::as_float(inv_width_bits);
            sfpi::vFloat var = row_norm::sum_centered_squares_half<TILE_H, NUM_TILES, 0>(mean);
            var = var * Converter::as_float(inv_width_bits) + Converter::as_float(epsilon_bits);
            sfpi::vFloat inv_std = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(var);
            row_norm::center_scale_half<TILE_H, NUM_TILES, 0, is_fp32_dest_acc_en>(mean, inv_std);
        }
        {
            sfpi::vFloat mean = row_norm::sum_values_half<TILE_H, NUM_TILES, 1>();
            mean *= Converter::as_float(inv_width_bits);
            sfpi::vFloat var = row_norm::sum_centered_squares_half<TILE_H, NUM_TILES, 1>(mean);
            var = var * Converter::as_float(inv_width_bits) + Converter::as_float(epsilon_bits);
            sfpi::vFloat inv_std = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(var);
            row_norm::center_scale_half<TILE_H, NUM_TILES, 1, is_fp32_dest_acc_en>(mean, inv_std);
        }
    } else if constexpr (NUM_ROWS <= 2 && TILE_H > NUM_ROWS) {
        static_assert(
            SCRATCH_TILE >= NUM_TILES && SCRATCH_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>,
            "row_norm: SCRATCH_TILE must lie in [NUM_TILES, DEST capacity)");
        // subvec_transp clobbers all LRegs on Blackhole, so stash mean in SCRATCH_TILE across it.
        sfpi::vFloat var;
        {
            sfpi::vFloat mean, unused;
            row_norm::sum_values<NUM_ROWS, TILE_H, NUM_TILES>(mean, unused);
            mean *= Converter::as_float(inv_width_bits);
            row_norm::store_packed_stat<SCRATCH_TILE, 0, NUM_ROWS, is_fp32_dest_acc_en>(mean, unused);
            row_norm::sum_centered_squares<NUM_ROWS, TILE_H, NUM_TILES>(mean, unused, var, unused);
        }
        var = var * Converter::as_float(inv_width_bits) + Converter::as_float(epsilon_bits);
        sfpi::vFloat inv_std = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(var);
        sfpi::vFloat mean, unused;
        row_norm::load_packed_stat<SCRATCH_TILE, 0, NUM_ROWS, is_fp32_dest_acc_en>(mean, unused);
        row_norm::center_scale_tiles<NUM_ROWS, TILE_H, NUM_TILES, is_fp32_dest_acc_en>(mean, unused, inv_std, unused);
    } else {
        sfpi::vFloat mean, unused;
        row_norm::sum_values<NUM_ROWS, TILE_H, NUM_TILES>(mean, unused);
        mean *= Converter::as_float(inv_width_bits);

        sfpi::vFloat var;
        row_norm::sum_centered_squares<NUM_ROWS, TILE_H, NUM_TILES>(mean, unused, var, unused);
        var = var * Converter::as_float(inv_width_bits) + Converter::as_float(epsilon_bits);
        sfpi::vFloat inv_std = _calculate_sqrt_body_<APPROXIMATION_MODE, true, FAST_APPROX>(var);
        row_norm::center_scale_tiles<NUM_ROWS, TILE_H, NUM_TILES, is_fp32_dest_acc_en>(mean, unused, inv_std, unused);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// Wide-row LayerNorm Pass 1a tail: sums NUM_TILES FPU-accumulated tiles [0, NUM_TILES), scales by
// inv_width, and stores mean compactly in Face 0 of STATS_TILE.
template <
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    std::uint32_t STATS_TILE,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_reduce_mean_(const std::uint32_t inv_width_bits) {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(
        STATS_TILE >= NUM_TILES && STATS_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>,
        "row_norm: STATS_TILE must lie in [NUM_TILES, DEST capacity)");
    sfpi::vFloat top, bot;
    row_norm::sum_values<NUM_ROWS, TILE_H, NUM_TILES>(top, bot);
    const sfpi::vFloat inv_w = Converter::as_float(inv_width_bits);
    top *= inv_w;
    if constexpr (NUM_ROWS == 8) {
        bot *= inv_w;
    }
    row_norm::store_packed_stat<STATS_TILE, 0, NUM_ROWS, STATS_IS_FP32>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// Wide-row LayerNorm Pass 1b chunk: reads mean from Face 0 of STATS_TILE (unless ZERO_MEAN is
// true) and accumulates sum((x - mean)^2) over tiles [0, NUM_TILES) into Face 1 of STATS_TILE.
template <
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    std::uint32_t STATS_TILE,
    bool ACCUMULATE,
    bool ZERO_MEAN = false,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_sum_centered_squares_() {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(
        STATS_TILE >= NUM_TILES && STATS_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>,
        "row_norm: STATS_TILE must lie in [NUM_TILES, DEST capacity)");
    sfpi::vFloat var_top, var_bot;
    if constexpr (ZERO_MEAN) {
        row_norm::sum_squares<NUM_ROWS, TILE_H, NUM_TILES>(var_top, var_bot);
    } else {
        sfpi::vFloat mean_top, mean_bot;
        row_norm::load_packed_stat<STATS_TILE, 0, NUM_ROWS, STATS_IS_FP32>(mean_top, mean_bot);
        row_norm::sum_centered_squares<NUM_ROWS, TILE_H, NUM_TILES>(mean_top, mean_bot, var_top, var_bot);
    }
    if constexpr (ACCUMULATE) {
        sfpi::vFloat prev_top, prev_bot;
        row_norm::load_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(prev_top, prev_bot);
        var_top += prev_top;
        if constexpr (NUM_ROWS == 8) {
            var_bot += prev_bot;
        }
    }
    row_norm::store_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(var_top, var_bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// Wide-row LayerNorm Pass 1b finalizer: converts the accumulated sum of squared deviations in
// Face 1 of STATS_TILE into inv_std = rsqrt(sum * inv_width + eps) in place.
template <
    bool APPROXIMATION_MODE,
    bool FAST_APPROX,
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t STATS_TILE,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_finalize_inv_std_(
    const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    static_assert(row_norm::valid_num_rows<NUM_ROWS>, "row_norm: NUM_ROWS must be 1, 2, 4, or 8");
    static_assert(
        STATS_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>, "row_norm: STATS_TILE exceeds DEST capacity");
    sfpi::vFloat var_top, var_bot;
    row_norm::load_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(var_top, var_bot);
    row_norm::scale_add_rsqrt<NUM_ROWS, APPROXIMATION_MODE, FAST_APPROX, true>(
        var_top, var_bot, inv_width_bits, epsilon_bits);
    row_norm::store_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(var_top, var_bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// K-chunk RMSNorm reduce tail: sums NUM_TILES FPU-accumulated x^2 tiles [0, NUM_TILES) per row in FP32
// and stores the raw sum (no 1/width, epsilon, or rsqrt) as a packed statistic in Face 1 of STATS_TILE.
// Every load completes before the store, so STATS_TILE may be one of the summed tiles.
template <
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    std::uint32_t STATS_TILE,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_sum_to_stat_() {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(
        STATS_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>, "row_norm: STATS_TILE exceeds DEST capacity");
    sfpi::vFloat top, bot;
    row_norm::sum_values<NUM_ROWS, TILE_H, NUM_TILES>(top, bot);
    row_norm::store_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// K-chunk RMSNorm apply, step 1: sums the packed per-row statistics in Face 1 of tiles [0, NUM_STATS)
// in FP32, adds OUT_TILE's own when ACCUMULATE is true, and stores the total in Face 1 of OUT_TILE.
// Every load completes before the store, so OUT_TILE may be one of the summed tiles when !ACCUMULATE.
template <
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t NUM_STATS,
    std::uint32_t OUT_TILE,
    bool ACCUMULATE,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_sum_stats_() {
    static_assert(row_norm::valid_num_rows<NUM_ROWS>, "row_norm: NUM_ROWS must be 1, 2, 4, or 8");
    static_assert(
        NUM_STATS >= 1 && NUM_STATS <= row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>,
        "row_norm: NUM_STATS must fit in DEST");
    static_assert(
        OUT_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>, "row_norm: OUT_TILE exceeds DEST capacity");
    static_assert(!ACCUMULATE || OUT_TILE >= NUM_STATS, "row_norm: an accumulated OUT_TILE would be summed twice");
    sfpi::vFloat top, bot;
    row_norm::load_packed_stat<0, 1, NUM_ROWS, STATS_IS_FP32>(top, bot);
    row_norm::add_packed_stats<1, NUM_STATS, NUM_ROWS, STATS_IS_FP32>(top, bot);
    if constexpr (ACCUMULATE) {
        row_norm::add_packed_stats<OUT_TILE, OUT_TILE + 1, NUM_ROWS, STATS_IS_FP32>(top, bot);
    }
    row_norm::store_packed_stat<OUT_TILE, 1, NUM_ROWS, STATS_IS_FP32>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// K-chunk RMSNorm apply, step 2: computes inv_rms = rsqrt(sum * inv_width + eps) (or rsqrt(sum + eps)
// when !SCALE_SUM) from Face 1 of STATS_TILE and replicates it into tile 0 as a row vector over ROW_H
// rows (Face 0 only when FACE0_ONLY is true for bcast_dest_reuse BroadcastType::COL, or all faces).
template <
    bool APPROXIMATION_MODE,
    bool FAST_APPROX,
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t ROW_H,
    std::uint32_t STATS_TILE,
    bool SCALE_SUM = true,
    bool FACE0_ONLY = false,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_stat_to_rsqrt_row_(
    const std::uint32_t inv_width_bits, const std::uint32_t epsilon_bits) {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, ROW_H>, "row_norm: invalid (NUM_ROWS, ROW_H)");
    static_assert(
        STATS_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>, "row_norm: STATS_TILE exceeds DEST capacity");
    sfpi::vFloat top, bot;
    row_norm::load_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(top, bot);
    row_norm::scale_add_rsqrt<NUM_ROWS, APPROXIMATION_MODE, FAST_APPROX, SCALE_SUM>(
        top, bot, inv_width_bits, epsilon_bits);
    row_norm::store_row_vector<0, NUM_ROWS, is_fp32_dest_acc_en, ROW_H, FACE0_ONLY>(top, bot);
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

// Wide-row LayerNorm Pass 2 chunk normalize: reads mean (Face 0, unless ZERO_MEAN is true) and
// inv_std (Face 1) from STATS_TILE and applies (x - mean) * inv_std across tiles [0, NUM_TILES).
template <
    bool is_fp32_dest_acc_en,
    std::uint32_t NUM_ROWS,
    std::uint32_t TILE_H,
    std::uint32_t NUM_TILES,
    std::uint32_t STATS_TILE,
    bool ZERO_MEAN = false,
    bool STATS_IS_FP32 = is_fp32_dest_acc_en>
__attribute__((noinline)) inline void _calculate_row_center_scale_() {
    static_assert(row_norm::valid_tile_h<NUM_ROWS, TILE_H>, "row_norm: invalid (NUM_ROWS, TILE_H)");
    static_assert(row_norm::valid_num_tiles<NUM_TILES>, "row_norm: NUM_TILES must be in [1, 8]");
    static_assert(
        STATS_TILE >= NUM_TILES && STATS_TILE < row_norm::kMaxFullDestTiles<is_fp32_dest_acc_en>,
        "row_norm: STATS_TILE must lie in [NUM_TILES, DEST capacity)");
    sfpi::vFloat inv_top, inv_bot;
    row_norm::load_packed_stat<STATS_TILE, 1, NUM_ROWS, STATS_IS_FP32>(inv_top, inv_bot);
    if constexpr (ZERO_MEAN) {
        row_norm::scale_tiles<NUM_ROWS, TILE_H, NUM_TILES, is_fp32_dest_acc_en>(inv_top, inv_bot);
    } else {
        sfpi::vFloat mean_top, mean_bot;
        row_norm::load_packed_stat<STATS_TILE, 0, NUM_ROWS, STATS_IS_FP32>(mean_top, mean_bot);
        row_norm::center_scale_tiles<NUM_ROWS, TILE_H, NUM_TILES, is_fp32_dest_acc_en>(
            mean_top, mean_bot, inv_top, inv_bot);
    }
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
}

}  // namespace ckernel::sfpu

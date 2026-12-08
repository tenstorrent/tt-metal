// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce: the SFPU block operations of the GENERAL-DIMS sum / mean (Perf 1): the batched unit fold and the group
// root's row-scoped / compacted combine. Compute kernel only (TRISC_MATH). Each body runs once per call under
// _llk_math_eltwise_unary_sfpu_params_(..., dst 0, VectorMode::RC_custom) on fp32 DEST (32 sfpi vectors per tile;
// tile t starts at vector 32 t).
//
// RAW-LLK STEP 8 (measured helper bypass, Perf 1). Helper bypassed: compute_kernel_lib::reduce's float32 / Int32 SFPU
// path (its sfpu fold: copy_tile + add_binary_tile / add_int_tile per tile, then sfpu_reduce). Mechanism: copy_tile's
// unpack-to-dest handshake (math_unpack_to_dest_math_ready, WAIT_SFPU) drains the SFPU before EVERY unpack, so the
// helper's fold is unpack -> drain -> one 32-vector add per tile. fold_full_body unpacks up to 3 tiles back to back
// into DEST[1..3] (no SFPU between them) and folds them in ONE pass that loads the accumulator once per vector:
// ((acc + t1) + t2) + t3, the same SFPADD (float32) / SFPIADD (int32, wrapping) sequence as three add_binary_tile /
// add_int_tile calls, so every partial sum rounds identically (bit-exact with the helper). The helper has no
// multi-tile unpack-then-fold mode (and no float32 skip-collapse on its SFPU path, RAW-LLK STEP 3).
// The root's combine folds only the DEST vectors that hold the output tile's valid rows (sfpu_tile_scope): per 4-row
// group the vectors {0, 1, 8, 9} of the face pair (even / odd parity, left / right face), 4 per group instead of the
// tile's 32. Measured (BH p150b, device ns, perf_experiments/general_sum_fold_combine): (4,33,1000) mean keepdim=False
// 9221 -> 6608 (batched fold + row-scoped, flag-streamed, compacted combine), pool (2,128,1024) d1 5981 -> 5347,
// (1,128,3072) dims None 12374 -> 7928; member fold, ~12 tiles: 3508 -> 2624 unpack-thread cycles.
// A sum's padding along a reduced, non-aligned W / H is masked HERE, in DEST (mask_padding_body), not by the reader:
// measured ~870 reader cycles per column-masked tile (NoC zero reads + a second barrier) on the critical path vs a
// few dozen SFPU instructions; BN mean (4,16,30,30) 3812 -> 3390 ns, (3,50,200) mean 3413 -> 2874.

#pragma once

#include <cstdint>

#ifdef TRISC_MATH
#include "sfpi.h"

namespace aten_reduce_sum {

// ACC (DEST tile 0, vector O of the walk) <- ((ACC + NEW1) + NEW2) + NEW3 (tiles 1..K at +32 / +64 / +96).
template <int K, bool INT, int O>
sfpi_inline void fold_vec() {
    if constexpr (INT) {
        sfpi::vInt a = sfpi::dst_reg[O].mode<sfpi::DataLayout::I32>();
        sfpi::vInt b1 = sfpi::dst_reg[32 + O].mode<sfpi::DataLayout::I32>();
        a = a + b1;
        if constexpr (K > 1) {
            sfpi::vInt b2 = sfpi::dst_reg[64 + O].mode<sfpi::DataLayout::I32>();
            a = a + b2;
        }
        if constexpr (K > 2) {
            sfpi::vInt b3 = sfpi::dst_reg[96 + O].mode<sfpi::DataLayout::I32>();
            a = a + b3;
        }
        sfpi::dst_reg[O].mode<sfpi::DataLayout::I32>() = a;
    } else {
        sfpi::vFloat a = sfpi::dst_reg[O];
        sfpi::vFloat b1 = sfpi::dst_reg[32 + O];
        a = a + b1;
        if constexpr (K > 1) {
            sfpi::vFloat b2 = sfpi::dst_reg[64 + O];
            a = a + b2;
        }
        if constexpr (K > 2) {
            sfpi::vFloat b3 = sfpi::dst_reg[96 + O];
            a = a + b3;
        }
        sfpi::dst_reg[O] = a;
    }
}

// The whole tile (a unit's stream tiles): DEST[0] += DEST[1..K], every vector.
template <int K, bool INT>
inline void fold_full_body() {
#pragma GCC unroll 4
    for (int i = 0; i < 32; ++i) {
        fold_vec<K, INT, 0>();
        sfpi::dst_reg++;
    }
}

// Rows [0, 4 * groups) only: per 4-row group the even / odd parity vectors of the face pair's left and right face.
template <int K, bool INT>
inline void fold_rows_body(const uint32_t groups) {
    const uint32_t top = groups < 4 ? groups : 4;
#pragma GCC unroll 0
    for (uint32_t g = 0; g < top; ++g) {
        fold_vec<K, INT, 0>();
        fold_vec<K, INT, 1>();
        fold_vec<K, INT, 8>();
        fold_vec<K, INT, 9>();
        sfpi::dst_reg += 2;
    }
    if (groups > 4) {
        sfpi::dst_reg += 3;  // rg 4 of face 0 -> face 2 (+8 vectors; one TTINCRWC encodes at most 3)
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
#pragma GCC unroll 0
        for (uint32_t g = 4; g < groups; ++g) {
            fold_vec<K, INT, 0>();
            fold_vec<K, INT, 1>();
            fold_vec<K, INT, 8>();
            fold_vec<K, INT, 9>();
            sfpi::dst_reg += 2;
        }
    }
}

template <int O>
sfpi_inline void scale_vec(const sfpi::vFloat inv_n) {
    sfpi::dst_reg[O] = sfpi::dst_reg[O] * inv_n;
}

// x float32(1/n) on rows [0, 4 * groups) (the SFPU multiply mul_unary_tile does, on the valid rows only).
inline void scale_rows_body(const uint32_t groups, const uint32_t inv_n_bits) {
    const sfpi::vFloat inv_n = __builtin_bit_cast(float, inv_n_bits);
    const uint32_t top = groups < 4 ? groups : 4;
#pragma GCC unroll 0
    for (uint32_t g = 0; g < top; ++g) {
        scale_vec<0>(inv_n);
        scale_vec<1>(inv_n);
        scale_vec<8>(inv_n);
        scale_vec<9>(inv_n);
        sfpi::dst_reg += 2;
    }
    if (groups > 4) {
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
#pragma GCC unroll 0
        for (uint32_t g = 4; g < groups; ++g) {
            scale_vec<0>(inv_n);
            scale_vec<1>(inv_n);
            scale_vec<8>(inv_n);
            scale_vec<9>(inv_n);
            sfpi::dst_reg += 2;
        }
    }
}

// Compacted gather pages (the writer's send_partial): member m's rows [0, R) sit in block m % P of gather page m / P
// (R-row blocks, 16 / R per face pair). On the root, ACC = rows [0, R) of DEST tile 0 (page 0, block 0: the root's
// own); a block of a page in DEST slot s is folded into it from vector offset O = 32 s + 16 fp + 2 rg0 (its face pair
// and first row group): per 4-row group the 4 vectors {0, 1, 8, 9} of ACC and of the block, group by group, so the base
// steps by 2 for both. O is a compile-time immediate: a switch over the 32 possible offsets.
template <bool INT, int O, int K>
sfpi_inline void add_at() {
    if constexpr (INT) {
        sfpi::vInt a = sfpi::dst_reg[K].mode<sfpi::DataLayout::I32>();
        sfpi::vInt b = sfpi::dst_reg[O + K].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[K].mode<sfpi::DataLayout::I32>() = a + b;
    } else {
        sfpi::vFloat a = sfpi::dst_reg[K];
        sfpi::vFloat b = sfpi::dst_reg[O + K];
        sfpi::dst_reg[K] = a + b;
    }
}

template <bool INT, int O>
inline void fold_block_at(const uint32_t groups) {
#pragma GCC unroll 0
    for (uint32_t g = 0; g < groups; ++g) {
        add_at<INT, O, 0>();
        add_at<INT, O, 1>();
        add_at<INT, O, 8>();
        add_at<INT, O, 9>();
        sfpi::dst_reg += 2;
    }
}

template <bool INT>
inline void fold_block_body(const uint32_t o, const uint32_t groups) {
    // clang-format off
    switch (o) {
#define ARS_SUM_CASE(S, F, G) \
    case 32 * S + 16 * F + 2 * G: fold_block_at<INT, 32 * S + 16 * F + 2 * G>(groups); break;
#define ARS_SUM_CASES_S(S) \
    ARS_SUM_CASE(S, 0, 0) ARS_SUM_CASE(S, 0, 1) ARS_SUM_CASE(S, 0, 2) ARS_SUM_CASE(S, 0, 3) \
    ARS_SUM_CASE(S, 1, 0) ARS_SUM_CASE(S, 1, 1) ARS_SUM_CASE(S, 1, 2) ARS_SUM_CASE(S, 1, 3)
        ARS_SUM_CASES_S(0)
        ARS_SUM_CASES_S(1)
        ARS_SUM_CASES_S(2)
        ARS_SUM_CASES_S(3)
#undef ARS_SUM_CASES_S
#undef ARS_SUM_CASE
        default: break;
    }
    // clang-format on
}

// Rows [4 * first_group, 32) of DEST tile 0 <- 0 (other members' blocks of page 0; the combined OT's padding is zero).
inline void zero_rows_from_body(const uint32_t first_group) {
#pragma GCC unroll 0
    for (uint32_t g = 0; g < 8; ++g) {
        if (g >= first_group) {
            sfpi::dst_reg[0] = 0.0f;
            sfpi::dst_reg[1] = 0.0f;
            sfpi::dst_reg[8] = 0.0f;
            sfpi::dst_reg[9] = 0.0f;
        }
        if (g == 3) {
            sfpi::dst_reg += 3;  // rg 3 of face 0 -> rg 0 of face 2 (+10: 2 for the group, 8 to skip face 1)
            sfpi::dst_reg += 3;
            sfpi::dst_reg += 3;
            sfpi::dst_reg += 1;
        } else {
            sfpi::dst_reg += 2;
        }
    }
}

// ---- mask x's tile padding along a reduced dim in DEST (Perf 1, perf_experiments/sum_mask_cost) ----
// RAW-LLK STEP 8 (cont.): no helper masks a tile's padded lanes in DEST (the reader's mask_tile_columns /
// mask_tile_rows are dataflow-side; the reduce helper's partial-scaler / 0-1 mask-tile mechanisms multiply, and NaN * 0
// = NaN). Mechanism: the tile is already in DEST (copy_tile, lossless), so its padding is overwritten with +0 BY
// SELECTION (SFPU predicated SFPSTORE of 0 on the padded lanes only): the same +0 the reader's NoC / RISC fill writes,
// so every fold that follows adds the same bits (bit-identical, NaN in the padding never leaks, NaN in valid lanes is
// untouched). Lane map (DEST tile = 32 SFPU vectors, aten_reduce_select.hpp): vector i = 8 f + 2 rg + p (face f, 4-row
// group rg, column parity p); its lane e (vConstTileId = 2 e): row 16 (f >> 1) + 4 rg + (e >> 3), column 16 (f & 1) + p
// + 2 (e & 7). Every predicate is compile-time per (face column half, parity) class / (face row half, row group):
// vectors whose lanes are all padding take an unconditional store, partial ones one v_if around their stores, untouched
// ones nothing.
template <bool INT, int V>
sfpi_inline void zero_vec() {
    if constexpr (INT) {
        sfpi::dst_reg[V].mode<sfpi::DataLayout::I32>() = sfpi::vInt(0);
    } else {
        sfpi::dst_reg[V] = 0.0f;
    }
}

// the 8 vectors of column class (face column half CH, parity P): faces CH and 2 + CH, row groups 0..3
template <bool INT, int CH, int P>
sfpi_inline void zero_col_class() {
    zero_vec<INT, 8 * CH + 0 + P>();
    zero_vec<INT, 8 * CH + 2 + P>();
    zero_vec<INT, 8 * CH + 4 + P>();
    zero_vec<INT, 8 * CH + 6 + P>();
    zero_vec<INT, 8 * (2 + CH) + 0 + P>();
    zero_vec<INT, 8 * (2 + CH) + 2 + P>();
    zero_vec<INT, 8 * (2 + CH) + 4 + P>();
    zero_vec<INT, 8 * (2 + CH) + 6 + P>();
}

template <bool INT, int C, int CH, int P>
sfpi_inline void mask_col_class() {
    constexpr int thr = C - 16 * CH - P;  // lane masked iff 2 (e & 7) >= thr
    if constexpr (thr <= 0) {
        zero_col_class<INT, CH, P>();
    } else if constexpr (thr <= 14) {
        v_if((sfpi::vConstTileId & 14) >= thr) { zero_col_class<INT, CH, P>(); }
        v_endif;
    }
}

// the 4 vectors of row group RG in face row half FR (faces 2 FR, 2 FR + 1; both parities)
template <bool INT, int FR, int RG>
sfpi_inline void zero_row_group() {
    zero_vec<INT, 8 * (2 * FR) + 2 * RG>();
    zero_vec<INT, 8 * (2 * FR) + 2 * RG + 1>();
    zero_vec<INT, 8 * (2 * FR + 1) + 2 * RG>();
    zero_vec<INT, 8 * (2 * FR + 1) + 2 * RG + 1>();
}

template <bool INT, int R, int FR, int RG>
sfpi_inline void mask_row_group() {
    constexpr int thr = R - 16 * FR - 4 * RG;  // lane masked iff (e >> 3) >= thr
    if constexpr (thr <= 0) {
        zero_row_group<INT, FR, RG>();
    } else if constexpr (thr <= 3) {
        v_if((sfpi::vConstTileId >> 4) >= thr) { zero_row_group<INT, FR, RG>(); }
        v_endif;
    }
}

// Columns [C, 32) of the DEST tile <- 0 (C = W mod 32, 0: none).
template <bool INT, int C>
sfpi_inline void mask_cols() {
    if constexpr (C > 0) {
        mask_col_class<INT, C, 0, 0>();
        mask_col_class<INT, C, 0, 1>();
        mask_col_class<INT, C, 1, 0>();
        mask_col_class<INT, C, 1, 1>();
    }
}

// Rows [R, 32) of the DEST tile <- 0 (R = H mod 32, 0: none).
template <bool INT, int R>
sfpi_inline void mask_rows() {
    if constexpr (R > 0) {
        mask_row_group<INT, R, 0, 0>();
        mask_row_group<INT, R, 0, 1>();
        mask_row_group<INT, R, 0, 2>();
        mask_row_group<INT, R, 0, 3>();
        mask_row_group<INT, R, 1, 0>();
        mask_row_group<INT, R, 1, 1>();
        mask_row_group<INT, R, 1, 2>();
        mask_row_group<INT, R, 1, 3>();
    }
}

constexpr uint32_t PAD_MASK_COLS = 1;
constexpr uint32_t PAD_MASK_ROWS = 2;

// The DEST tile at the call's dst index: its padded columns (flags & PAD_MASK_COLS) / rows (flags & PAD_MASK_ROWS) <-
// 0.
template <bool INT, int C, int R>
inline void mask_padding_body(const uint32_t flags) {
    if constexpr (C > 0) {
        if (flags & PAD_MASK_COLS) {
            mask_cols<INT, C>();
        }
    }
    if constexpr (R > 0) {
        if (flags & PAD_MASK_ROWS) {
            mask_rows<INT, R>();
        }
    }
}

}  // namespace aten_reduce_sum
#endif

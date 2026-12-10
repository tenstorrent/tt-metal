// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm, lanes path (Refinement 4): compute kernel. One source for every core; runtime args
// (unit_first, unit_count): the core's run of units (aten_group_norm_lanes.py). Compile-time `mode`:
//   ROWS (0) rank 3 (N, C, L): a channel is a tile row of a sample's (C, L) matrix
//   COLS (1) channels_last (N, 1, HxW, C): a channel is a tile column of a sample's (HxW, C) matrix
//   GRID (2) rank 2 (N, C): a sample is a tile row, a group C / G consecutive columns of it
//
// Block schedule per unit (resident: the unit's x tiles are in cb_x, every unit takes all of its pages; streamed,
// ROWS / COLS only: cb_x is a ring the reader fills twice in window order, each tile popped once used):
//   moments_block   per window (ROWS: a tile row, COLS: a tile column, GRID: a group): the window's pivot table
//                   (float32, broadcast into DEST without loss) and, per tile, d = x - p accumulated lane-wise into
//                   S1, S2 (fp32 DEST), padded / out-of-group lanes selected to 0; then the SFPU row sum (ROWS,
//                   GRID: per-row sums in column 0) or column sum (COLS: per-column sums in row 0).
//                   ROWS / COLS: the two partial tiles go to the reader (it sums them per group and solves).
//                   GRID: the SFPU solves every sample lane (e = S1 / L, var = max(S2 / L - e^2, 0),
//                   rstd = 1 / sqrt(var + eps), mean = p + e) and keeps the (mean, rstd) tiles per group.
//   normalize_block in fp32, rounded once by the packer, padding stored as 0.
//                   ROWS / COLS: y = (x - mean) * a + b (a = rstd * w), one eltwise chain per window over its
//                   tiles, the three coefficient tables broadcast per tile row (COL) / per tile column (ROW).
//                   GRID: y = ((x - mean) * rstd) * w + b: per tile, one pass per group crossing it (that group's
//                   mean / rstd into the output slot on its columns only), then the per-column w, b.
//
// RAW LLK (helper limitations), documented where used:
// - moments_block's DEST window: S1 / S2 are SFPU accumulators that must stay in DEST across a window's tiles,
//   beside the pivot table broadcast once per window (the chain owns its dst-sync window per iteration and keeps
//   DEST across iterations for FPU binaries only).
// - GRID's normalize window: a variable number of group passes into one output tile inside one DEST window (the
//   chain applies a fixed element list per tile).
// - Raw SFPI routines (one SFPU pass per tile each): the padded moment update, the centring (x - mean) * rstd on
//   a column range, the per-lane affine with zeroed padding, and GRID's solve. kernel_lib has no element that
//   accumulates into DEST, selects lanes by position, or applies per-lane coefficients held in other DEST slots.

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"

namespace ckl = compute_kernel_lib;

namespace {
constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr bool rows_mode = mode == 0;
constexpr bool cols_mode = mode == 1;
constexpr bool grid_mode = mode == 2;
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_pivots = get_named_compile_time_arg_val("cb_pivots");
constexpr uint32_t cb_partials = get_named_compile_time_arg_val("cb_partials");
constexpr uint32_t cb_coefs = get_named_compile_time_arg_val("cb_coefs");
constexpr uint32_t cb_gstats = get_named_compile_time_arg_val("cb_gstats");
constexpr uint32_t cb_gstats_out = get_named_compile_time_arg_val("cb_gstats_out");
constexpr uint32_t num_groups = get_named_compile_time_arg_val("num_groups");
constexpr uint32_t group_channels = get_named_compile_time_arg_val("group_channels");
constexpr uint32_t channels = get_named_compile_time_arg_val("channels");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t col_tiles = get_named_compile_time_arg_val("col_tiles");
constexpr uint32_t last_rows = get_named_compile_time_arg_val("last_rows");
constexpr uint32_t last_cols = get_named_compile_time_arg_val("last_cols");
constexpr uint32_t block_rows = get_named_compile_time_arg_val("block_rows");
constexpr uint32_t units_per_mat = get_named_compile_time_arg_val("units_per_mat");
constexpr uint32_t unit_tiles = get_named_compile_time_arg_val("unit_tiles");
constexpr bool streamed = get_named_compile_time_arg_val("streamed") != 0;
constexpr uint32_t coefs_per_window = get_named_compile_time_arg_val("coefs_per_window");  // mean, a, b
constexpr bool write_stats = get_named_compile_time_arg_val("write_stats") != 0;
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t inv_group_elems_bits = get_named_compile_time_arg_val("inv_group_elems_bits");

constexpr uint32_t TILE_DIM = 32;

// DEST slots (fp32 DEST, half sync: 4 tiles)
constexpr uint32_t DST_X = 0;   // x tile
constexpr uint32_t DST_P = 1;   // pivot table / first coefficient
constexpr uint32_t DST_S1 = 2;  // sum d / second coefficient
constexpr uint32_t DST_S2 = 3;  // sum d^2 / GRID's output tile

// Tile geometry of a tile row / column of the matrix: its valid rows / columns.
ALWI uint32_t valid_rows_of(uint32_t tile_row) { return tile_row == row_tiles - 1 ? last_rows : TILE_DIM; }
ALWI uint32_t valid_cols_of(uint32_t tile_col) { return tile_col == col_tiles - 1 ? last_cols : TILE_DIM; }
}  // namespace

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
// A tile in DEST is 32 SFPU rows of 32 lanes (dst_reg[slot * 32 + k]): SFPU row k covers tile rows
// (f / 2) * 16 + (q / 2) * 4 .. + 3 (f = k / 8, q = k % 8) and tile columns (f % 2) * 16 + (q % 2) + 2 m, m = 0..7;
// the lane id vConstTileId is 16 * (row - first row) + 2 m.
constexpr uint32_t DST_TILE_SFPI_ROWS = 32;

inline int32_t sfpu_row_first_row(uint32_t k) {
    return static_cast<int32_t>(((k >> 3) >> 1) * 16 + ((k & 7) >> 1) * 4);
}
inline int32_t sfpu_row_first_col(uint32_t k) { return static_cast<int32_t>(((k >> 3) & 1) * 16 + (k & 1)); }

// Selection of the lanes of one SFPU row inside [rows < rows_left] x [col_lo <= 2 m < col_hi] (offsets relative to
// the SFPU row's first row / column): v = 0 elsewhere. Selection, so a NaN in the padding never survives.
inline void keep_lanes(sfpi::vFloat& v, int32_t rows_left, int32_t col_lo, int32_t col_hi) {
    if (rows_left < 4) {
        v_if(sfpi::vConstTileId >= 16 * rows_left) { v = 0.0f; }
        v_endif;
    }
    if (col_hi < 15 || col_lo > 0) {  // 2 m <= 14: col_hi >= 15 keeps every lane
        const sfpi::vInt col2 = sfpi::vConstTileId & 0xE;
        if (col_hi < 15) {
            v_if(col2 >= col_hi) { v = 0.0f; }
            v_endif;
        }
        if (col_lo > 0) {
            v_if(col2 < col_lo) { v = 0.0f; }
            v_endif;
        }
    }
}

// S1 += d, S2 += d^2 with d = x - p (p: a per-lane pivot tile) on the lanes of rows < valid_rows and columns in
// [col_lo, col_hi), 0 elsewhere. FIRST stores instead of accumulating (zeros on the SFPU rows without such lanes).
template <bool APPROXIMATION_MODE, bool FIRST>
inline void calculate_lanes_moments(
    const uint32_t dst_x,
    const uint32_t dst_p,
    const uint32_t dst_s1,
    const uint32_t dst_s2,
    const uint32_t valid_rows,
    const uint32_t col_lo,
    const uint32_t col_hi) {
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t op = dst_p * DST_TILE_SFPI_ROWS;
    const uint32_t o1 = dst_s1 * DST_TILE_SFPI_ROWS;
    const uint32_t o2 = dst_s2 * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const int32_t rows_left = static_cast<int32_t>(valid_rows) - sfpu_row_first_row(k);
        const int32_t lo = static_cast<int32_t>(col_lo) - sfpu_row_first_col(k);
        const int32_t hi = static_cast<int32_t>(col_hi) - sfpu_row_first_col(k);
        if (rows_left > 0 && hi > 0 && lo < 15) {
            const sfpi::vFloat x = sfpi::dst_reg[ox];
            const sfpi::vFloat p = sfpi::dst_reg[op];
            sfpi::vFloat d = x - p;
            keep_lanes(d, rows_left, lo, hi);
            if constexpr (FIRST) {
                sfpi::dst_reg[o1] = d;
                sfpi::dst_reg[o2] = d * d;
            } else {
                sfpi::dst_reg[o1] = sfpi::dst_reg[o1] + d;
                sfpi::dst_reg[o2] = d * d + sfpi::dst_reg[o2];
            }
        } else if constexpr (FIRST) {
            sfpi::dst_reg[o1] = 0.0f;
            sfpi::dst_reg[o2] = 0.0f;
        }
        sfpi::dst_reg++;
    }
}

// out = (x - m) * r on the lanes of columns [col_lo, col_hi) (the rest of out untouched); m, r per-lane tiles.
template <bool APPROXIMATION_MODE>
inline void calculate_lanes_centre(
    const uint32_t dst_x,
    const uint32_t dst_m,
    const uint32_t dst_r,
    const uint32_t dst_out,
    const uint32_t col_lo,
    const uint32_t col_hi) {
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t om = dst_m * DST_TILE_SFPI_ROWS;
    const uint32_t orr = dst_r * DST_TILE_SFPI_ROWS;
    const uint32_t oo = dst_out * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const int32_t lo = static_cast<int32_t>(col_lo) - sfpu_row_first_col(k);
        const int32_t hi = static_cast<int32_t>(col_hi) - sfpu_row_first_col(k);
        if (hi > 0 && lo < 15) {
            const sfpi::vFloat x = sfpi::dst_reg[ox];
            const sfpi::vFloat m = sfpi::dst_reg[om];
            const sfpi::vFloat r = sfpi::dst_reg[orr];
            const sfpi::vFloat v = (x - m) * r;
            if (lo <= 0 && hi >= 15) {
                sfpi::dst_reg[oo] = v;
            } else {
                const sfpi::vInt col2 = sfpi::vConstTileId & 0xE;
                v_if(col2 >= lo) {
                    v_if(col2 < hi) { sfpi::dst_reg[oo] = v; }
                    v_endif;
                }
                v_endif;
            }
        }
        sfpi::dst_reg++;
    }
}

// out = y * w + b on the lanes of rows < valid_rows and columns < valid_cols, 0 elsewhere; w, b per-lane tiles.
template <bool APPROXIMATION_MODE>
inline void calculate_lanes_affine(
    const uint32_t dst_y,
    const uint32_t dst_w,
    const uint32_t dst_b,
    const uint32_t dst_out,
    const uint32_t valid_rows,
    const uint32_t valid_cols) {
    const uint32_t oy = dst_y * DST_TILE_SFPI_ROWS;
    const uint32_t ow = dst_w * DST_TILE_SFPI_ROWS;
    const uint32_t ob = dst_b * DST_TILE_SFPI_ROWS;
    const uint32_t oo = dst_out * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const int32_t rows_left = static_cast<int32_t>(valid_rows) - sfpu_row_first_row(k);
        const int32_t hi = static_cast<int32_t>(valid_cols) - sfpu_row_first_col(k);
        if (rows_left > 0 && hi > 0) {
            const sfpi::vFloat y = sfpi::dst_reg[oy];
            const sfpi::vFloat w = sfpi::dst_reg[ow];
            const sfpi::vFloat b = sfpi::dst_reg[ob];
            sfpi::vFloat v = y * w + b;
            keep_lanes(v, rows_left, 0, hi);
            sfpi::dst_reg[oo] = v;
        } else {
            sfpi::dst_reg[oo] = 0.0f;
        }
        sfpi::dst_reg++;
    }
}

// ROWS / COLS normalize, in place: x <- (x - m) * a + b on the lanes of rows < valid_rows and columns <
// valid_cols, 0 elsewhere; m, a, b per-lane tiles.
template <bool APPROXIMATION_MODE>
inline void calculate_lanes_normalize(
    const uint32_t dst_x,
    const uint32_t dst_m,
    const uint32_t dst_a,
    const uint32_t dst_b,
    const uint32_t valid_rows,
    const uint32_t valid_cols) {
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t om = dst_m * DST_TILE_SFPI_ROWS;
    const uint32_t oa = dst_a * DST_TILE_SFPI_ROWS;
    const uint32_t ob = dst_b * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const int32_t rows_left = static_cast<int32_t>(valid_rows) - sfpu_row_first_row(k);
        const int32_t hi = static_cast<int32_t>(valid_cols) - sfpu_row_first_col(k);
        if (rows_left > 0 && hi > 0) {
            const sfpi::vFloat x = sfpi::dst_reg[ox];
            const sfpi::vFloat m = sfpi::dst_reg[om];
            const sfpi::vFloat a = sfpi::dst_reg[oa];
            const sfpi::vFloat b = sfpi::dst_reg[ob];
            sfpi::vFloat v = (x - m) * a + b;
            keep_lanes(v, rows_left, 0, hi);
            sfpi::dst_reg[ox] = v;
        } else {
            sfpi::dst_reg[ox] = 0.0f;
        }
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void calculate_lanes_normalize_full(
    const uint32_t dst_x, const uint32_t dst_m, const uint32_t dst_a, const uint32_t dst_b) {
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t om = dst_m * DST_TILE_SFPI_ROWS;
    const uint32_t oa = dst_a * DST_TILE_SFPI_ROWS;
    const uint32_t ob = dst_b * DST_TILE_SFPI_ROWS;
#pragma GCC unroll 8
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const sfpi::vFloat x = sfpi::dst_reg[ox];
        const sfpi::vFloat m = sfpi::dst_reg[om];
        const sfpi::vFloat a = sfpi::dst_reg[oa];
        const sfpi::vFloat b = sfpi::dst_reg[ob];
        sfpi::dst_reg[ox] = (x - m) * a + b;
        sfpi::dst_reg++;
    }
}

// Full-tile forms (every lane valid / in range): no lane logic, unrolled (most tiles of a large matrix).
template <bool APPROXIMATION_MODE, bool FIRST>
inline void calculate_lanes_moments_full(
    const uint32_t dst_x, const uint32_t dst_p, const uint32_t dst_s1, const uint32_t dst_s2) {
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t op = dst_p * DST_TILE_SFPI_ROWS;
    const uint32_t o1 = dst_s1 * DST_TILE_SFPI_ROWS;
    const uint32_t o2 = dst_s2 * DST_TILE_SFPI_ROWS;
#pragma GCC unroll 8
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const sfpi::vFloat x = sfpi::dst_reg[ox];
        const sfpi::vFloat p = sfpi::dst_reg[op];
        const sfpi::vFloat d = x - p;
        if constexpr (FIRST) {
            sfpi::dst_reg[o1] = d;
            sfpi::dst_reg[o2] = d * d;
        } else {
            sfpi::dst_reg[o1] = sfpi::dst_reg[o1] + d;
            sfpi::dst_reg[o2] = d * d + sfpi::dst_reg[o2];
        }
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void calculate_lanes_centre_full(
    const uint32_t dst_x, const uint32_t dst_m, const uint32_t dst_r, const uint32_t dst_out) {
    const uint32_t ox = dst_x * DST_TILE_SFPI_ROWS;
    const uint32_t om = dst_m * DST_TILE_SFPI_ROWS;
    const uint32_t orr = dst_r * DST_TILE_SFPI_ROWS;
    const uint32_t oo = dst_out * DST_TILE_SFPI_ROWS;
#pragma GCC unroll 8
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const sfpi::vFloat x = sfpi::dst_reg[ox];
        const sfpi::vFloat m = sfpi::dst_reg[om];
        const sfpi::vFloat r = sfpi::dst_reg[orr];
        sfpi::dst_reg[oo] = (x - m) * r;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
inline void calculate_lanes_affine_full(
    const uint32_t dst_y, const uint32_t dst_w, const uint32_t dst_b, const uint32_t dst_out) {
    const uint32_t oy = dst_y * DST_TILE_SFPI_ROWS;
    const uint32_t ow = dst_w * DST_TILE_SFPI_ROWS;
    const uint32_t ob = dst_b * DST_TILE_SFPI_ROWS;
    const uint32_t oo = dst_out * DST_TILE_SFPI_ROWS;
#pragma GCC unroll 8
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        const sfpi::vFloat y = sfpi::dst_reg[oy];
        const sfpi::vFloat w = sfpi::dst_reg[ow];
        const sfpi::vFloat b = sfpi::dst_reg[ob];
        sfpi::dst_reg[oo] = y * w + b;
        sfpi::dst_reg++;
    }
}

// 1 / sqrt(v) in fp32 for v > 0: the bit-trick seed and three Newton steps (~1 ulp). (The special cases are the
// caller's: few SFPU registers.)
inline sfpi::vFloat rsqrt_newton(const sfpi::vFloat v) {
    sfpi::vFloat y =
        sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5F375A86) - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(v) >> 1));
    const sfpi::vFloat half_v = 0.5f * v;
#pragma GCC unroll 3
    for (int i = 0; i < 3; ++i) {
        y = y * (1.5f - half_v * y * y);
    }
    return y;
}

// GRID's solve on the per-sample sums (column 0 of s1, s2 after the row sum; p the per-row pivot tile):
// s1 <- mean = p + e, s2 <- rstd, with e = S1 / L, var = max(S2 / L - e^2, 0), rstd = 1 / sqrt(var + eps) (NaN when
// var + eps < 0, +inf when 0). Only the SFPU rows holding column 0 are visited (8 of 32).
template <bool APPROXIMATION_MODE>
inline void calculate_lanes_solve(
    const uint32_t dst_s1,
    const uint32_t dst_s2,
    const uint32_t dst_p,
    const uint32_t /*dst_out*/,
    const uint32_t inv_l_bits,
    const uint32_t eps_bits_) {
    const uint32_t o1 = dst_s1 * DST_TILE_SFPI_ROWS;
    const uint32_t o2 = dst_s2 * DST_TILE_SFPI_ROWS;
    const uint32_t op = dst_p * DST_TILE_SFPI_ROWS;
    for (uint32_t k = 0; k < DST_TILE_SFPI_ROWS; ++k) {
        if (sfpu_row_first_col(k) == 0) {
            const sfpi::vFloat inv_l = Converter::as_float(inv_l_bits);
            const sfpi::vFloat s1 = sfpi::dst_reg[o1];
            const sfpi::vFloat e = s1 * inv_l;
            const sfpi::vFloat s2 = sfpi::dst_reg[o2];
            sfpi::vFloat var = s2 * inv_l - e * e;
            const sfpi::vFloat p = sfpi::dst_reg[op];
            sfpi::dst_reg[o1] = p + e;
            v_if(var < 0.0f) { var = 0.0f; }
            v_endif;
            const sfpi::vFloat v = var + Converter::as_float(eps_bits_);
            sfpi::dst_reg[o2] = v;
            sfpi::vFloat y = rsqrt_newton(v);
            const sfpi::vFloat v_again = sfpi::dst_reg[o2];
            v_if(v_again < 0.0f) { y = Converter::as_float(0x7FC00000u); }
            v_endif;
            v_if(v_again == 0.0f) { y = Converter::as_float(0x7F800000u); }
            v_endif;
            sfpi::dst_reg[o2] = y;
        }
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
template <bool FIRST>
ALWI void moments_tile(uint32_t valid_rows, uint32_t col_lo, uint32_t col_hi) {
    if (valid_rows == TILE_DIM && col_lo == 0 && col_hi == TILE_DIM) {
        MATH((SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_lanes_moments_full,
            (APPROX, FIRST),
            DST_X,
            DST_P,
            DST_S1,
            DST_S2,
            VectorMode::None)));
        return;
    }
    MATH((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_lanes_moments,
        (APPROX, FIRST),
        DST_X,
        DST_P,
        DST_S1,
        DST_S2,
        VectorMode::None,
        valid_rows,
        col_lo,
        col_hi)));
}

ALWI void centre_tile(uint32_t dst_out, uint32_t col_lo, uint32_t col_hi) {
    if (col_lo == 0 && col_hi == TILE_DIM) {
        MATH((SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_lanes_centre_full,
            (APPROX),
            DST_X,
            DST_P,
            DST_S1,
            dst_out,
            VectorMode::None)));
        return;
    }
    MATH((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_lanes_centre,
        (APPROX),
        DST_X,
        DST_P,
        DST_S1,
        dst_out,
        VectorMode::None,
        col_lo,
        col_hi)));
}

ALWI void affine_tile(uint32_t dst_y, uint32_t valid_rows, uint32_t valid_cols) {
    if (valid_rows == TILE_DIM && valid_cols == TILE_DIM) {
        MATH((SFPU_TERNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_lanes_affine_full,
            (APPROX),
            dst_y,
            DST_P,
            DST_S1,
            dst_y,
            VectorMode::None)));
        return;
    }
    MATH((SFPU_TERNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_lanes_affine,
        (APPROX),
        dst_y,
        DST_P,
        DST_S1,
        dst_y,
        VectorMode::None,
        valid_rows,
        valid_cols)));
}

// The chain element of the ROWS / COLS normalize (the three coefficient tables are broadcast into D1..D3 ahead of
// it): x <- (x - mean) * a + b with the tile's padding zeroed. A tile of the walk is
// (row_first + i * row_step, col_first + i * col_step) for the chain's iteration index i.
struct LanesNormalize : ckl::UnaryOp<LanesNormalize, ckl::Dst::D0> {
    static constexpr uint32_t lane_width = 4;  // reads D0..D3
    uint32_t row_first, row_step, col_first, col_step;
    constexpr LanesNormalize(uint32_t rf, uint32_t rs, uint32_t cf, uint32_t cs) noexcept :
        row_first(rf), row_step(rs), col_first(cf), col_step(cs) {}
    static ALWI void init() { addcmul_tile_init(); }  // the plain ternary SFPU address mode
    ALWI void exec(uint32_t i, uint32_t /*slot_offset*/) const {
        const uint32_t valid_rows = valid_rows_of(row_first + i * row_step);
        const uint32_t valid_cols = valid_cols_of(col_first + i * col_step);
        if (valid_rows == TILE_DIM && valid_cols == TILE_DIM) {
            MATH((SFPU_TERNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_lanes_normalize_full,
                (APPROX),
                DST_X,
                DST_P,
                DST_S1,
                DST_S2,
                VectorMode::None)));
        } else {
            MATH((SFPU_TERNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_lanes_normalize,
                (APPROX),
                DST_X,
                DST_P,
                DST_S1,
                DST_S2,
                VectorMode::None,
                valid_rows,
                valid_cols)));
        }
    }
};

// The unit's geometry (the reader and the writer derive the same).
struct Unit {
    uint32_t row0;   // first tile row of the unit in its matrix
    uint32_t nrows;  // tile rows of the unit
};
ALWI Unit unit_of(uint32_t u) {
    if constexpr (rows_mode) {
        const uint32_t row0 = (u % units_per_mat) * block_rows;
        return {row0, row_tiles - row0 < block_rows ? row_tiles - row0 : block_rows};
    } else if constexpr (cols_mode) {
        return {0, row_tiles};
    } else {
        return {u, 1};
    }
}

// One moment window: the pivot table (front of cb_pivots) into DST_P, then `count` tiles of the unit; tile_of(s)
// gives the s-th tile's (local index, valid rows, col_lo, col_hi). Ends with the row / column sums in S1, S2.
template <ckernel::BroadcastType BT, ReduceDim RD, typename TileOf>
ALWI void moments_window(uint32_t count, TileOf tile_of) {
    cb_wait_front(cb_pivots, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_x, cb_pivots);
    unary_bcast_init<BT>(cb_pivots);
    unary_bcast<BT>(cb_pivots, 0, DST_P);
    unary_bcast_uninit<BT>(cb_pivots);
    reconfig_data_format_srca(cb_pivots, cb_x);
    copy_init(cb_x);
    addcmul_tile_init();
    for (uint32_t s = 0; s < count; ++s) {
        uint32_t local, valid_rows, col_lo, col_hi;
        tile_of(s, local, valid_rows, col_lo, col_hi);
        if constexpr (streamed) {
            cb_wait_front(cb_x, 1);
            copy_tile(cb_x, 0, DST_X);
            cb_pop_front(cb_x, 1);
        } else {
            copy_tile(cb_x, local, DST_X);
        }
        if (s == 0) {
            moments_tile<true>(valid_rows, col_lo, col_hi);
        } else {
            moments_tile<false>(valid_rows, col_lo, col_hi);
        }
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, RD>(DST_S1);
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, RD>(DST_S2);
}

// Pack S1, S2 into `cb` (two float32 pages) and close the window.
ALWI void pack_pair(uint32_t cb) {
    cb_reserve_back(cb, 2);
    pack_tile(DST_S1, cb);
    pack_tile(DST_S2, cb);
    cb_push_back(cb, 2);
}
}  // namespace

void kernel_main() {
    const uint32_t unit_first = get_arg_val<uint32_t>(::aten_group_norm::lanes::compute_rt::UNIT_FIRST);
    const uint32_t unit_count = get_arg_val<uint32_t>(::aten_group_norm::lanes::compute_rt::UNIT_COUNT);

    compute_kernel_hw_startup(cb_x, cb_out);
    DataflowBuffer x_tiles(cb_x);
    DataflowBuffer out_tiles(cb_out);
    DataflowBuffer coefs(cb_coefs);

    for (uint32_t u = unit_first; u < unit_first + unit_count; ++u) {
        const Unit unit = unit_of(u);
        if constexpr (!streamed) {
            cb_wait_front(cb_x, unit_tiles);
        }

        // ---------------- moments_block ----------------
        if constexpr (rows_mode) {
            for (uint32_t w = 0; w < unit.nrows; ++w) {
                const uint32_t valid_rows = valid_rows_of(unit.row0 + w);
                moments_window<ckernel::BroadcastType::COL, ReduceDim::REDUCE_ROW>(
                    col_tiles, [&](uint32_t s, uint32_t& local, uint32_t& vr, uint32_t& lo, uint32_t& hi) {
                        local = w * col_tiles + s;
                        vr = valid_rows;
                        lo = 0;
                        hi = valid_cols_of(s);
                    });
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_partials);
                pack_pair(cb_partials);
                tile_regs_release();
                cb_pop_front(cb_pivots, 1);
            }
        } else if constexpr (cols_mode) {
            for (uint32_t w = 0; w < col_tiles; ++w) {
                const uint32_t valid_cols = valid_cols_of(w);
                moments_window<ckernel::BroadcastType::ROW, ReduceDim::REDUCE_COL>(
                    row_tiles, [&](uint32_t s, uint32_t& local, uint32_t& vr, uint32_t& lo, uint32_t& hi) {
                        local = s * col_tiles + w;
                        vr = valid_rows_of(s);
                        lo = 0;
                        hi = valid_cols;
                    });
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_partials);
                pack_pair(cb_partials);
                tile_regs_release();
                cb_pop_front(cb_pivots, 1);
            }
        } else {
            const uint32_t valid_rows = valid_rows_of(unit.row0);
            for (uint32_t g = 0; g < num_groups; ++g) {
                const uint32_t c0 = g * group_channels;
                const uint32_t c1 = c0 + group_channels;
                const uint32_t j0 = c0 / TILE_DIM;
                const uint32_t j1 = (c1 - 1) / TILE_DIM;
                moments_window<ckernel::BroadcastType::COL, ReduceDim::REDUCE_ROW>(
                    j1 - j0 + 1, [&](uint32_t s, uint32_t& local, uint32_t& vr, uint32_t& lo, uint32_t& hi) {
                        const uint32_t j = j0 + s;
                        const uint32_t base = j * TILE_DIM;
                        local = j;
                        vr = valid_rows;
                        lo = c0 > base ? c0 - base : 0;
                        const uint32_t end = c1 - base < TILE_DIM ? c1 - base : TILE_DIM;
                        const uint32_t vc = valid_cols_of(j);
                        hi = end < vc ? end : vc;
                    });
                addcmul_tile_init();
                MATH((SFPU_TERNARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    calculate_lanes_solve,
                    (APPROX),
                    DST_S1,
                    DST_S2,
                    DST_P,
                    DST_S1,
                    VectorMode::None,
                    inv_group_elems_bits,
                    eps_bits)));
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_gstats);
                pack_pair(cb_gstats);
                if constexpr (write_stats) {
                    pack_pair(cb_gstats_out);
                }
                tile_regs_release();
                cb_pop_front(cb_pivots, 1);
            }
        }

        // ---------------- normalize_block ----------------
        if constexpr (rows_mode || cols_mode) {
            constexpr auto bdim = rows_mode ? ckl::BroadcastDim::Col : ckl::BroadcastDim::Row;
            constexpr auto table = ckl::input(
                cb_coefs,
                ckl::WaitPolicy::None,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Scalar,
                ckl::DataFormatReconfig::Enabled,
                ckl::TileAddressing::Offset);
            const uint32_t windows = rows_mode ? unit.nrows : col_tiles;
            for (uint32_t w = 0; w < windows; ++w) {
                cb_wait_front(cb_coefs, coefs_per_window);
                const ckl::UnaryBcast<bdim, table, ckl::Dst::D1> mean_table{coefs, 0};
                const ckl::UnaryBcast<bdim, table, ckl::Dst::D2> scale_table{coefs, 1};
                const ckl::UnaryBcast<bdim, table, ckl::Dst::D3> bias_table{coefs, 2};
                if constexpr (streamed) {
                    // The window's tiles once more from the ring's front, in the same order as pass 1.
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(rows_mode ? col_tiles : row_tiles),
                        ckl::CopyTile<ckl::input(cb_x, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile)>{x_tiles},
                        mean_table,
                        scale_table,
                        bias_table,
                        rows_mode ? LanesNormalize{unit.row0 + w, 0, 0, 1} : LanesNormalize{0, 1, w, 0},
                        ckl::PackTile<ckl::output(cb_out)>{out_tiles});
                } else if constexpr (rows_mode) {
                    // A tile row of the unit: tiles w * col_tiles + j, j = 0..col_tiles - 1.
                    ckl::eltwise_chain(
                        ckl::IterationShape::tiles(col_tiles),
                        ckl::CopyTile<ckl::input(
                            cb_x,
                            ckl::WaitPolicy::None,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Offset)>{x_tiles, w * col_tiles},
                        mean_table,
                        scale_table,
                        bias_table,
                        LanesNormalize{unit.row0 + w, 0, 0, 1},
                        ckl::PackTile<ckl::output(cb_out)>{out_tiles});
                } else {
                    // A tile column of the sample: tiles i * col_tiles + w, i = 0..row_tiles - 1 (the writer stores
                    // in the same column-major order).
                    ckl::eltwise_chain(
                        ckl::IterationShape::grid(row_tiles, 1),
                        ckl::CopyTile<ckl::input(
                            cb_x,
                            ckl::WaitPolicy::None,
                            ckl::PopPolicy::None,
                            ckl::InputTileMapping::Block,
                            ckl::DataFormatReconfig::Enabled,
                            ckl::TileAddressing::Strided)>{x_tiles, ckl::StridedTileRange{w, col_tiles}},
                        mean_table,
                        scale_table,
                        bias_table,
                        LanesNormalize{0, 1, w, 0},
                        ckl::PackTile<ckl::output(cb_out)>{out_tiles});
                }
                cb_pop_front(cb_coefs, coefs_per_window);
            }
        } else {
            // GRID: per tile j, one DEST window: x, then a centring pass per group crossing the tile (its mean /
            // rstd tiles broadcast per sample row) into DST_S2 on the group's columns, then the per-column w, b.
            const uint32_t valid_rows = valid_rows_of(unit.row0);
            cb_wait_front(cb_gstats, 2 * num_groups);
            pack_reconfig_data_format(cb_out);
            for (uint32_t j = 0; j < col_tiles; ++j) {
                const uint32_t base = j * TILE_DIM;
                const uint32_t end = base + TILE_DIM < channels ? base + TILE_DIM : channels;
                cb_wait_front(cb_coefs, 2);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gstats, cb_x);
                copy_init(cb_x);
                copy_tile(cb_x, j, DST_X);
                reconfig_data_format_srca(cb_x, cb_gstats);
                for (uint32_t g = base / group_channels; g * group_channels < end; ++g) {
                    const uint32_t c0 = g * group_channels;
                    const uint32_t c1 = c0 + group_channels;
                    unary_bcast_init<ckernel::BroadcastType::COL>(cb_gstats);
                    unary_bcast<ckernel::BroadcastType::COL>(cb_gstats, 2 * g, DST_P);
                    unary_bcast<ckernel::BroadcastType::COL>(cb_gstats, 2 * g + 1, DST_S1);
                    unary_bcast_uninit<ckernel::BroadcastType::COL>(cb_gstats);
                    addcmul_tile_init();
                    centre_tile(DST_S2, c0 > base ? c0 - base : 0, c1 - base < TILE_DIM ? c1 - base : TILE_DIM);
                }
                unary_bcast_init<ckernel::BroadcastType::ROW>(cb_coefs);
                unary_bcast<ckernel::BroadcastType::ROW>(cb_coefs, 0, DST_P);
                unary_bcast<ckernel::BroadcastType::ROW>(cb_coefs, 1, DST_S1);
                unary_bcast_uninit<ckernel::BroadcastType::ROW>(cb_coefs);
                addcmul_tile_init();
                affine_tile(DST_S2, valid_rows, valid_cols_of(j));
                tile_regs_commit();
                cb_reserve_back(cb_out, 1);
                tile_regs_wait();
                pack_tile(DST_S2, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
                cb_pop_front(cb_coefs, 2);
            }
            cb_pop_front(cb_gstats, 2 * num_groups);
        }
        if constexpr (!streamed) {
            cb_pop_front(cb_x, unit_tiles);
        }
    }
}

// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm: the exact-statistics path (kernel `exact_statistics`; aten_layer_norm Refinement 1).
//
// Why: the matrix unit cannot carry a float32 intermediate. Its source registers keep 11 significant bits, and its
// adder aligns both operands on the larger one and drops what the smaller one has below that operand's precision
// (measured on Blackhole, probes/probe_001.py: 1 + 2^-12 -> 1, a matmul-with-ones row sum of 640 randn bfloat16
// values 6.5e-3 relative off). The engine's statistics pass through it (FPU reduce, centre, square, normalize), so a
// bfloat16 output was the float32 result rounded once for only ~77% of its elements. Here every operation on a
// float32 value runs on the vector unit at full fp32 in DEST; the matrix unit only moves bfloat16 tiles into DEST
// (exact: bfloat16 fits its source registers) -- x by a copy, weight / bias by a row broadcast.
// A float32 x (aten_layer_norm Refinement 4) does not fit them (11 significant bits): its CBs are unpack-to-DEST --
// x and the packed affine tiles copied, weight / bias row-broadcast by the unpacker straight into DEST (pack_affine)
// -- so the same schedule below sees every value at 32 bits, and out is packed float32 with no rounding.
//
// Per tile-row (block operation layer_norm_rows_exact, one row at a time so the output streams from the first
// row on and the reader may refill the row's pages behind it):
//
//   statistics   one DEST acquisition:  sum(x) over the row's tiles (band-major SFPU adds: one register per
//                                       4-row band over its 4 column sets and a window of up to 3 tiles)
//                                       -> mean in every element of the row (band_row_mean: lane butterfly)
//                                       -> sum((x - mean)^2) (band-major, the same windows)
//                                       -> rstd = rsqrt(var + eps) (23-bit SFPU rsqrt, band_row_rstd)
//                one stats tile (float32): mean in the left face, rstd in the right face, every element of a row
//                [emit_statistics: + the mean / rstd output tiles (column 0, zeros elsewhere), same acquisition]
//   normalize    per output tile:        y = ((x - mean) * rstd) * w + b, one SFPU pass; rounded once by the pack
//
// Tile padding (aten_layer_norm Refinement 3): x's padding (columns past W, rows past H; NaN in the golden inputs) is
// dropped by selection in DEST -- zeros selected into the padding columns of the last width tile before the sum, its
// squared deviations selected to 0 -- and every output tile on an edge (last width tile, an image's last tile-row,
// the mean / rstd tiles of that row) gets zeros selected into its padding before the pack (zero_tile_padding).
// Compile-time off for aligned shapes.
//
// Helper gaps (raw SFPU / LLK below, each stated where it is defined):
// - The kernel_lib reduce runs a bfloat16 SUM on the FPU (is_sfpu_reduce_path: Accurate is a Float32 opt-in) and
//   leaves the result in column 0; a column broadcast of a float32 statistic back into DEST goes through srcB (11
//   bits). band_row_mean / band_row_rstd collapse the 32 columns on the SFPU and keep the result in every lane of the
//   row, so no float32 value ever re-enters the matrix unit. What would close it: an Accurate SFPU row reduce for
//   16-bit inputs with an "expanded" (all-columns) result.
// - eltwise_chain's SFPU elements take one DEST tile pair per pass: the normalize would be four passes (sub, mul,
//   mul, add) each reloading full tiles of mean / rstd / w / b. normalize_tile is one pass that reads the row
//   statistics and the affine operands by 4-row band / column set (one SFPLOAD moves 4 rows x 8 columns of a
//   face: even columns at address a, odd at a + 2), so w and b are loaded once per column set and the statistics
//   are a single tile. What would close it: a chain element with per-row / per-column operand addressing.
// - band_sum_window / band_squares_window (aten_layer_norm Perf 1): several operand tiles and the four column sets of
//   a band per SFPU pass with the running sum in a register, the mean loaded once per band -- add_binary_tile and the
//   reduce helpers take one DEST tile pair per pass and keep no accumulator across operand tiles (a capability gap).
//   Measured against the per-unit passes they replace (Blackhole p150b, (2, 1024, 1280) bf16 weight + bias stats):
//   36.7 -> 34.4 us alone, 35.2 -> 34.3 us on top of normalize_window_lm; identical results.
// - normalize_window_lm (Blackhole): the normalize body in raw TTI instead of sfpi -- a capability gap, not
//   ergonomics: neither sfpi nor any kernel_lib element can issue SFPLOADMACRO, which folds the load of x, its first
//   MAD (x - mean) and the store of y into one issue slot and schedules the store behind the last MAD without the
//   MAD -> SFPSTORE auto-stall: 8 issue slots per two vectors instead of sfpi's 12 + 2 stalls, the same three
//   roundings (bit for bit the sfpi body's result). What would close it: an SFPU chain element with per-row /
//   per-column operand addressing and a load-macro schedule.
// - row_normalize's stats tile stays in DEST for a row (Blackhole): the packer releases a half without its ZEROACC
//   (the LLK's _llk_pack_dest_section_done_<..., clear_dest = false>, which api/compute/experimental/reg_api.h also
//   uses) except for the row's last two windows. An ergonomics gap: the stable reg_api has no "release, keep DEST".

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

#include "gen_layer_norm_streamed_mean.hpp"
#include "aten_layer_norm_args.hpp"

// Profiling ablations (development defines through the plan override "kernel_defines"; never set by the op).
// Payload only -- every copy into DEST, pack and CB handshake stays, so trip counts are unchanged:
//   GLN_EXACT_ABLATE_STATS_SFPU     the statistics' SFPU passes do not run
//   GLN_EXACT_ABLATE_NORM_SFPU      the normalize SFPU pass does not run
//   GLN_EXACT_ABLATE_NORM_OPERANDS  the normalize does not load the stats tile / w / b (x still loads)
// Per-stage device-profiler zones inside the statistics (MaybeDeviceZoneScope: PERMANENT, free when the profiler
// is off; see perf_instrumentation.hpp).
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#ifdef GLN_EXACT_ABLATE_STATS_SFPU
#define GLN_EXACT_STATS_SFPU(call)
#else
#define GLN_EXACT_STATS_SFPU(call) MATH(call)
#endif
#ifdef GLN_EXACT_ABLATE_NORM_SFPU
#define GLN_EXACT_NORM_SFPU(call)
#else
#define GLN_EXACT_NORM_SFPU(call) MATH(call)
#endif

namespace gen_layer_norm::exact {

#ifdef TRISC_MATH
// sfpi dst_reg units: a DEST tile is 32 units; unit u holds 4 rows x 8 columns of one face. The 4-row band b
// (rows 4b .. 4b + 3) is, in its tile: left face even columns at band_unit(b), odd columns + 1, right face + 8.
constexpr uint32_t tile_units = 32;
constexpr uint32_t odd_columns = 1;
constexpr uint32_t right_face = 8;
constexpr uint32_t bands = 8;
constexpr uint32_t band_unit(uint32_t band) { return (band >> 2) * 16 + (band & 3) * 2; }
constexpr uint32_t column_set_unit(uint32_t column_set) {
    return (column_set & 1) * odd_columns + (column_set >> 1) * right_face;
}
// Element column of lane 0 of a column set (0: left face even columns, 1: left odd, 2: right even, 3: right odd).
// Lane l of a band vector holds row l / 8 of the band and column first + 2 (l % 8) of the set; vConstTileId = 2 l,
// so (vConstTileId & 14) is the column's offset from the set's first column and (vConstTileId >> 4) its row.
constexpr int column_set_first_column(uint32_t column_set) { return (column_set >> 1) * 16 + (column_set & 1); }
constexpr int band_rows = 4;
constexpr int row_tile_id = 16;         // vConstTileId step from one row of a band to the next
constexpr int last_column_offset = 14;  // the largest (vConstTileId & 14)

// Tile padding (aten_layer_norm Refinement 3): zeros in element rows [ROWS, 32) and columns [COLUMNS, 32) of the
// DEST tile at the SFPU base (unary params; 0 = no padding of that kind). By selection -- stores of zero, under the
// lane's row / column where a vector straddles the edge -- so the padding is 0 whatever the computation left there
// (NaN read from NaN padding, inf). Whole tile, one call (VectorMode::RC_custom); every address is a constant.
template <uint32_t ROWS, uint32_t COLUMNS>
inline void zero_padding() {
    static_assert(ROWS < 32 && COLUMNS < 32 && (ROWS != 0 || COLUMNS != 0));
    const sfpi::vFloat zero = 0.0f;
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
#pragma GCC unroll 4
        for (uint32_t column_set = 0; column_set < 4; ++column_set) {
            const uint32_t unit = band_unit(band) + column_set_unit(column_set);
            const int rows_left = ROWS == 0 ? band_rows : static_cast<int>(ROWS) - band_rows * static_cast<int>(band);
            const int columns_left =
                COLUMNS == 0 ? last_column_offset + 1 : static_cast<int>(COLUMNS) - column_set_first_column(column_set);
            if (rows_left <= 0 || columns_left <= 0) {
                sfpi::dst_reg[unit] = zero;  // the whole vector is padding
                continue;
            }
            if (rows_left < band_rows) {
                v_if(sfpi::vConstTileId >= row_tile_id * rows_left) { sfpi::dst_reg[unit] = zero; }
                v_endif;
            }
            if (columns_left <= last_column_offset) {
                v_if((sfpi::vConstTileId & last_column_offset) >= columns_left) { sfpi::dst_reg[unit] = zero; }
                v_endif;
            }
        }
    }
}

// Sum of the 8 lanes of each row of a vector (4 rows x 8 columns), in every lane of the row: butterfly over the
// lane rotation. Every lane adds the same values in the same pairing, so the result is identical across a row.
sfpi_inline sfpi::vFloat lanes_sum(sfpi::vFloat value) {
    sfpi::vFloat rotated = sfpi::subvec_shflror1(value);
    rotated = sfpi::subvec_shflror1(rotated);
    rotated = sfpi::subvec_shflror1(rotated);
    rotated = sfpi::subvec_shflror1(rotated);
    value = value + rotated;
    rotated = sfpi::subvec_shflror1(value);
    rotated = sfpi::subvec_shflror1(rotated);
    value = value + rotated;
    rotated = sfpi::subvec_shflror1(value);
    return value + rotated;
}

// The 32 columns of the rows of band unit `unit` summed: (even + odd) of each face, then the 8 lanes.
sfpi_inline sfpi::vFloat row_sum(const uint32_t unit) {
    const sfpi::vFloat left_even = sfpi::dst_reg[unit];
    const sfpi::vFloat left_odd = sfpi::dst_reg[unit + odd_columns];
    const sfpi::vFloat right_even = sfpi::dst_reg[unit + right_face];
    const sfpi::vFloat right_odd = sfpi::dst_reg[unit + right_face + odd_columns];
    return lanes_sum((left_even + left_odd) + (right_even + right_odd));
}

// ---- band-major statistics passes (aten_layer_norm Perf 1, perf_experiments/stats_sfpu) ----
// The four column-set units of a 4-row band (left even / odd, right even / odd) hold the same rows, so one register
// can accumulate all of them, over every operand tile of a window: per band and window, the mean is loaded once and
// the running sum is loaded / stored once (the per-unit passes above load the mean and the accumulator for every
// unit and store the accumulator for every unit). DEST[S] (the stats slot) carries the band accumulators:
//   left-even unit of band b   running sum(x)  -> (band_row_mean / band_group_mean) the mean, also into left-odd
//   right-even unit of band b  running sum((x - mean)^2) -> (band_row_rstd / band_group_rstd) rstd, also right-odd
// so the operand windows take all three other slots (1 .. 3) in both passes, and the final stats tile has the
// layout row_statistics always leaves (mean in the left face, rstd in the right face, every element of a row).
// Same fp32 SFPU adds / MADs on the same values, in another order (two interleaved chains per band): two-pass exact.
constexpr uint32_t band_left_even = 0;
constexpr uint32_t band_left_odd = odd_columns;
constexpr uint32_t band_right_even = right_face;
constexpr uint32_t band_right_odd = right_face + odd_columns;

// DEST[S] band b left-even (+)= the sum of the 4 column sets of band b of COUNT operand tiles from X0.
template <uint32_t S, uint32_t X0, uint32_t COUNT, bool FIRST>
inline void band_sum_window(const uint32_t, const uint32_t, const uint32_t) {
    static_assert(COUNT >= 1 && COUNT <= 3);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t b = band_unit(band);
        sfpi::vFloat s0 = sfpi::dst_reg[X0 * tile_units + b + band_left_even];
        sfpi::vFloat s1 = sfpi::dst_reg[X0 * tile_units + b + band_left_odd];
        {
            const sfpi::vFloat a = sfpi::dst_reg[X0 * tile_units + b + band_right_even];
            const sfpi::vFloat c = sfpi::dst_reg[X0 * tile_units + b + band_right_odd];
            s0 = s0 + a;
            s1 = s1 + c;
        }
#pragma GCC unroll 2
        for (uint32_t k = 1; k < COUNT; ++k) {
            const uint32_t u = (X0 + k) * tile_units + b;
            const sfpi::vFloat a0 = sfpi::dst_reg[u + band_left_even];
            const sfpi::vFloat a1 = sfpi::dst_reg[u + band_left_odd];
            s0 = s0 + a0;
            s1 = s1 + a1;
            const sfpi::vFloat a2 = sfpi::dst_reg[u + band_right_even];
            const sfpi::vFloat a3 = sfpi::dst_reg[u + band_right_odd];
            s0 = s0 + a2;
            s1 = s1 + a3;
        }
        if constexpr (!FIRST) {
            const sfpi::vFloat acc = sfpi::dst_reg[S * tile_units + b + band_left_even];
            s0 = s0 + acc;
        }
        sfpi::dst_reg[S * tile_units + b + band_left_even] = s0 + s1;
    }
}

// DEST[S] band b right-even (+)= sum over the 4 column sets of band b of COUNT operand tiles from X0 of (x - mean)^2,
// mean = DEST[S] band b left-even (loaded once per band).
template <uint32_t S, uint32_t X0, uint32_t COUNT, bool FIRST>
inline void band_squares_window(const uint32_t, const uint32_t, const uint32_t) {
    static_assert(COUNT >= 1 && COUNT <= 3);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t b = band_unit(band);
        const sfpi::vFloat mu = sfpi::dst_reg[S * tile_units + b + band_left_even];
        sfpi::vFloat q0, q1;
        {
            const sfpi::vFloat d0 = sfpi::dst_reg[X0 * tile_units + b + band_left_even] - mu;
            const sfpi::vFloat d1 = sfpi::dst_reg[X0 * tile_units + b + band_left_odd] - mu;
            q0 = d0 * d0;
            q1 = d1 * d1;
            const sfpi::vFloat d2 = sfpi::dst_reg[X0 * tile_units + b + band_right_even] - mu;
            const sfpi::vFloat d3 = sfpi::dst_reg[X0 * tile_units + b + band_right_odd] - mu;
            q0 = d2 * d2 + q0;
            q1 = d3 * d3 + q1;
        }
#pragma GCC unroll 2
        for (uint32_t k = 1; k < COUNT; ++k) {
            const uint32_t u = (X0 + k) * tile_units + b;
            const sfpi::vFloat d0 = sfpi::dst_reg[u + band_left_even] - mu;
            const sfpi::vFloat d1 = sfpi::dst_reg[u + band_left_odd] - mu;
            q0 = d0 * d0 + q0;
            q1 = d1 * d1 + q1;
            const sfpi::vFloat d2 = sfpi::dst_reg[u + band_right_even] - mu;
            const sfpi::vFloat d3 = sfpi::dst_reg[u + band_right_odd] - mu;
            q0 = d2 * d2 + q0;
            q1 = d3 * d3 + q1;
        }
        if constexpr (!FIRST) {
            const sfpi::vFloat acc = sfpi::dst_reg[S * tile_units + b + band_right_even];
            q0 = q0 + acc;
        }
        sfpi::dst_reg[S * tile_units + b + band_right_even] = q0 + q1;
    }
}

// Padding of an edge operand tile (DEST[X]: element rows from ROWS, columns from COLUMNS; 0 = none) <- its band's mean
// (DEST[S] left-even), by selection: the padding's deviation is then exactly 0 whatever it held (NaN, inf), so the
// tile joins band_squares_window as any other. Whole tile, one call (VectorMode::RC_custom).
template <uint32_t X, uint32_t S, uint32_t ROWS, uint32_t COLUMNS>
inline void band_fill_padding(const uint32_t, const uint32_t, const uint32_t) {
    static_assert(ROWS < 32 && COLUMNS < 32 && (ROWS != 0 || COLUMNS != 0));
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const int rows_left = ROWS == 0 ? band_rows : static_cast<int>(ROWS) - band_rows * static_cast<int>(band);
        const sfpi::vFloat mu = sfpi::dst_reg[S * tile_units + band_unit(band)];
#pragma GCC unroll 4
        for (uint32_t column_set = 0; column_set < 4; ++column_set) {
            const uint32_t unit = X * tile_units + band_unit(band) + column_set_unit(column_set);
            const int columns_left =
                COLUMNS == 0 ? last_column_offset + 1 : static_cast<int>(COLUMNS) - column_set_first_column(column_set);
            if (rows_left <= 0 || columns_left <= 0) {
                sfpi::dst_reg[unit] = mu;
                continue;
            }
            if (rows_left < band_rows) {
                v_if(sfpi::vConstTileId >= row_tile_id * rows_left) { sfpi::dst_reg[unit] = mu; }
                v_endif;
            }
            if (columns_left <= last_column_offset) {
                v_if((sfpi::vConstTileId & last_column_offset) >= columns_left) { sfpi::dst_reg[unit] = mu; }
                v_endif;
            }
        }
    }
}

// k = 1: the band sums -> the row mean (left-even and left-odd of every band). Whole tile, one call.
template <uint32_t S>
inline void band_row_mean(const uint32_t, const uint32_t, const uint32_t, const uint32_t inv_width_bits) {
    const sfpi::vFloat inv_width = ckernel::sfpu::Converter::as_float(inv_width_bits);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t unit = S * tile_units + band_unit(band);
        const sfpi::vFloat sum = sfpi::dst_reg[unit + band_left_even];
        const sfpi::vFloat mean = lanes_sum(sum) * inv_width;
        sfpi::dst_reg[unit + band_left_even] = mean;
        sfpi::dst_reg[unit + band_left_odd] = mean;
    }
}

// k = 1: the band sums of squared deviations -> rstd = rsqrt(sum / W + eps) (right-even and right-odd). Whole tile.
// Needs the rsqrt constants (rsqrt_tile_init).
template <uint32_t S>
inline void band_row_rstd(
    const uint32_t, const uint32_t, const uint32_t, const uint32_t inv_width_bits, const uint32_t epsilon_bits) {
    const sfpi::vFloat inv_width = ckernel::sfpu::Converter::as_float(inv_width_bits);
    const sfpi::vFloat epsilon = ckernel::sfpu::Converter::as_float(epsilon_bits);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t unit = S * tile_units + band_unit(band);
        const sfpi::vFloat sum = sfpi::dst_reg[unit + band_right_even];
        const sfpi::vFloat variance = lanes_sum(sum) * inv_width + epsilon;
        const sfpi::vFloat rstd = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(variance);
        sfpi::dst_reg[unit + band_right_even] = rstd;
        sfpi::dst_reg[unit + band_right_odd] = rstd;
    }
}

// The 8 band accumulators at units base + band_unit(b) summed, then their 8 lanes and 4 rows: the total in every lane
// (the lanes / rows collapsed by the butterfly and a transpose of four copies).
sfpi_inline sfpi::vFloat bands_total(const uint32_t base) {
    const sfpi::vFloat a0 = sfpi::dst_reg[base + band_unit(0)];
    const sfpi::vFloat a1 = sfpi::dst_reg[base + band_unit(1)];
    const sfpi::vFloat a2 = sfpi::dst_reg[base + band_unit(2)];
    const sfpi::vFloat a3 = sfpi::dst_reg[base + band_unit(3)];
    const sfpi::vFloat lo = (a0 + a1) + (a2 + a3);
    const sfpi::vFloat a4 = sfpi::dst_reg[base + band_unit(4)];
    const sfpi::vFloat a5 = sfpi::dst_reg[base + band_unit(5)];
    const sfpi::vFloat a6 = sfpi::dst_reg[base + band_unit(6)];
    const sfpi::vFloat a7 = sfpi::dst_reg[base + band_unit(7)];
    const sfpi::vFloat hi = (a4 + a5) + (a6 + a7);
    const sfpi::vFloat rows = lanes_sum(lo + hi);
    sfpi::vFloat row0 = rows, row1 = rows, row2 = rows, row3 = rows;
    sfpi::vFloat unused0 = 0.0f, unused1 = 0.0f, unused2 = 0.0f, unused3 = 0.0f;
    sfpi::subvec_transp(row0, row1, row2, row3, unused0, unused1, unused2, unused3);
    return (row0 + row1) + (row2 + row3);
}

// k >= 2: the band sums -> the group mean (left-even and left-odd of every band). Whole tile, one call.
template <uint32_t S>
inline void band_group_mean(const uint32_t, const uint32_t, const uint32_t, const uint32_t inv_count_bits) {
    const sfpi::vFloat mean =
        bands_total(S * tile_units + band_left_even) * ckernel::sfpu::Converter::as_float(inv_count_bits);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        sfpi::dst_reg[S * tile_units + band_unit(band) + band_left_even] = mean;
        sfpi::dst_reg[S * tile_units + band_unit(band) + band_left_odd] = mean;
    }
}

// k >= 2: the band sums of squared deviations -> the group's rstd (right-even and right-odd of every band).
template <uint32_t S>
inline void band_group_rstd(
    const uint32_t, const uint32_t, const uint32_t, const uint32_t inv_count_bits, const uint32_t epsilon_bits) {
    const sfpi::vFloat variance =
        bands_total(S * tile_units + band_right_even) * ckernel::sfpu::Converter::as_float(inv_count_bits) +
        ckernel::sfpu::Converter::as_float(epsilon_bits);
    const sfpi::vFloat rstd = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(variance);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        sfpi::dst_reg[S * tile_units + band_unit(band) + band_right_even] = rstd;
        sfpi::dst_reg[S * tile_units + band_unit(band) + band_right_odd] = rstd;
    }
}

// The exact width split: the slice's band accumulators -> its partial in DEST[S] (combine_statistics' partial layout:
// mean in the even-column vectors of both faces, M2 in the odd ones). Whole tile, one call.
template <uint32_t S>
inline void band_local_partial(const uint32_t, const uint32_t, const uint32_t) {
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t unit = S * tile_units + band_unit(band);
        const sfpi::vFloat squares = sfpi::dst_reg[unit + band_right_even];
        const sfpi::vFloat m2 = lanes_sum(squares);
        const sfpi::vFloat mean = sfpi::dst_reg[unit + band_left_even];
        sfpi::dst_reg[unit + band_right_even] = mean;
        sfpi::dst_reg[unit + band_left_odd] = m2;
        sfpi::dst_reg[unit + band_right_odd] = m2;
    }
}

// DEST[STATS] (the row's mean in the left face, its rstd in the right face, every element of a row) -> DEST[MEAN]
// and DEST[RSTD]: the row's mean / rstd in column 0, zeros in columns 1 .. 31 -- the tiles of the mean and rstd
// outputs (shape (..., H, 1): row r of x is element (r % 32, 0) of its tile), padding zeroed by selection. Column 0 is
// lane 0 of a band's even-column vector of the left face (vConstTileId = 2 x lane, lane = 8 x row + column / 2).
// Whole tiles, one call (VectorMode::RC_custom); every unit of both tiles is written.
// SCALAR (a group of k >= 2 dims, aten_layer_norm Refinement 5): the outputs have shape (..., 1, 1) -- one value per
// group, element (0, 0) of its tile (lane 0 of band 0: vConstTileId 0); every other element is padding, zero.
template <uint32_t STATS, uint32_t MEAN, uint32_t RSTD, bool SCALAR>
inline void split_statistics(const uint32_t, const uint32_t, const uint32_t) {
    const sfpi::vFloat zero = 0.0f;
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t stat_unit = STATS * tile_units + band_unit(band);
        const uint32_t mean_unit = MEAN * tile_units + band_unit(band);
        const uint32_t rstd_unit = RSTD * tile_units + band_unit(band);
        sfpi::vFloat mean = zero;
        sfpi::vFloat rstd = zero;
        if (!SCALAR || band == 0) {
            mean = sfpi::dst_reg[stat_unit];
            rstd = sfpi::dst_reg[stat_unit + right_face];
            if constexpr (SCALAR) {
                v_if(sfpi::vConstTileId != 0) {
                    mean = zero;
                    rstd = zero;
                }
                v_endif;
            } else {
                v_if((sfpi::vConstTileId & 14) != 0) {
                    mean = zero;
                    rstd = zero;
                }
                v_endif;
            }
        }
        sfpi::dst_reg[mean_unit] = mean;
        sfpi::dst_reg[mean_unit + odd_columns] = zero;
        sfpi::dst_reg[mean_unit + right_face] = zero;
        sfpi::dst_reg[mean_unit + right_face + odd_columns] = zero;
        sfpi::dst_reg[rstd_unit] = rstd;
        sfpi::dst_reg[rstd_unit + odd_columns] = zero;
        sfpi::dst_reg[rstd_unit + right_face] = zero;
        sfpi::dst_reg[rstd_unit + right_face + odd_columns] = zero;
    }
}

// ---- the exact width split (aten_layer_norm Refinement 6) ----
// A tile-row's width is cut across a group of cores (a slice each). Every core reduces its slice to a partial -- per
// row the slice's mean and M2, its sum of squared deviations from that mean (the same two passes as a whole row) --
// the group exchanges them (every core receives all of them: gen_layer_norm_writer.cpp) and each core merges them by
// Chan's parallel update in member order, so the whole group normalizes with the same statistics. No E[x^2] - E[x]^2:
// a merge adds only non-negative terms, M2 = M2_a + M2_b + d^2 n_a n_b / n with d the difference of the two means.
// Partial tile: in every face the even-column vectors of a band hold the mean, the odd-column ones M2 (every lane of
// a row alike). Member 2t ships the left faces (0, 2) of its tile into gather page t, member 2t + 1 the right faces.

// Chan's update of the running partial (mean, M2: the even / odd-column vectors of the LEFT face of DEST[ACC]) by the
// partial of one member held in face half HALF (0: the left faces, right_face: the right ones) of DEST[SRC]:
// d = mean_m - mean; mean += d a; M2 += M2_m + d^2 b, with a = n_m / n', b = n n_m / n' (n the elements merged so far,
// n' = n + n_m: the caller's weights). One member per call: the two weights and the running pair fill the LREGs.
// Whole tile, one call (VectorMode::RC_custom).
template <uint32_t ACC, uint32_t SRC, uint32_t HALF>
inline void merge_partial(
    const uint32_t, const uint32_t, const uint32_t, const uint32_t a_bits, const uint32_t b_bits) {
    const sfpi::vFloat a = ckernel::sfpu::Converter::as_float(a_bits);
    const sfpi::vFloat b = ckernel::sfpu::Converter::as_float(b_bits);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t acc = ACC * tile_units + band_unit(band);
        const uint32_t src = SRC * tile_units + band_unit(band) + HALF;
        const sfpi::vFloat mean = sfpi::dst_reg[acc];
        const sfpi::vFloat d = sfpi::dst_reg[src] - mean;
        const sfpi::vFloat m2_acc = sfpi::dst_reg[acc + odd_columns];  // (dst_reg + dst_reg is ambiguous in sfpi)
        const sfpi::vFloat m2 = m2_acc + sfpi::dst_reg[src + odd_columns];
        sfpi::dst_reg[acc] = d * a + mean;
        sfpi::dst_reg[acc + odd_columns] = (d * d) * b + m2;
    }
}

// The merged partial in the left face of DEST[STATS] (mean even, M2 odd) -> the row's stats tile in DEST[STATS] as
// row_statistics leaves it: the mean in the left face, rstd = rsqrt(M2 / N + eps) in the right face. Whole tile, one
// call. Needs the rsqrt constants (rsqrt_tile_init).
template <uint32_t STATS>
inline void combined_statistics(
    const uint32_t, const uint32_t, const uint32_t, const uint32_t inv_count_bits, const uint32_t epsilon_bits) {
    const sfpi::vFloat inv_count = ckernel::sfpu::Converter::as_float(inv_count_bits);
    const sfpi::vFloat epsilon = ckernel::sfpu::Converter::as_float(epsilon_bits);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t unit = STATS * tile_units + band_unit(band);
        const sfpi::vFloat variance = sfpi::dst_reg[unit + odd_columns] * inv_count + epsilon;
        {
            const sfpi::vFloat mean = sfpi::dst_reg[unit];  // stored before the rsqrt: its body needs the LREGs
            sfpi::dst_reg[unit + odd_columns] = mean;
        }
        const sfpi::vFloat rstd = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(variance);
        sfpi::dst_reg[unit + right_face] = rstd;
        sfpi::dst_reg[unit + right_face + odd_columns] = rstd;
    }
}

// ---- one-pass shifted statistics (aten_layer_norm Refinement 6; k = 1, whole width tiles: knob ONE_PASS_STATISTICS)
// Every lane (one element column of a row: one element per width tile) accumulates its elements shifted by its first
// one, K: S1 = sum(x - K), S2 = sum((x - K)^2), as the tiles arrive -- the variance needs no second pass over x, so a
// row's statistics are done when its reads are. Per lane, mean_l = K + S1 / n and M2_l = S2 - S1^2 / n (n = width
// tiles; K is one of the lane's own values, so the subtraction loses at most ~n ulps, and only to an outlier K); the
// 32 lanes of a row (equal counts) are merged by Chan's update: mean = sum(mean_l) / 32, M2 = sum(M2_l) + n
// sum((mean_l - mean)^2). Never E[x^2] - E[x]^2: a constant row has S1 = S2 = 0 exactly.

// DEST[S1] (+)= DEST[X] - DEST[K] and DEST[S1 + 1] (S2) (+)= its square, per face (VectorMode::RC). FIRST: they start
// here (no load).
template <int ITERATIONS, bool FIRST>
inline void shifted_accumulate(const uint32_t s1, const uint32_t k, const uint32_t x) {
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat shift = sfpi::dst_reg[k * tile_units];
        const sfpi::vFloat value = sfpi::dst_reg[x * tile_units];
        const sfpi::vFloat deviation = value - shift;
        if constexpr (FIRST) {
            sfpi::dst_reg[s1 * tile_units] = deviation;
            sfpi::dst_reg[(s1 + 1) * tile_units] = deviation * deviation;
        } else {
            const sfpi::vFloat sum = sfpi::dst_reg[s1 * tile_units];
            sfpi::dst_reg[s1 * tile_units] = sum + deviation;
            const sfpi::vFloat squares = sfpi::dst_reg[(s1 + 1) * tile_units];
            sfpi::dst_reg[(s1 + 1) * tile_units] = deviation * deviation + squares;
        }
        sfpi::dst_reg++;
    }
}

// Per lane: DEST[K] <- mean_l = K + S1 / n, DEST[S1 + 1] <- M2_l = S2 - S1 (S1 / n). Whole tiles, one call.
template <uint32_t S1, uint32_t K>
inline void shifted_lane_statistics(const uint32_t, const uint32_t, const uint32_t, const uint32_t inv_count_bits) {
    const sfpi::vFloat inv_count = ckernel::sfpu::Converter::as_float(inv_count_bits);
#pragma GCC unroll 8
    for (uint32_t unit = 0; unit < tile_units; ++unit) {
        const sfpi::vFloat sum = sfpi::dst_reg[S1 * tile_units + unit];
        const sfpi::vFloat offset = sum * inv_count;
        const sfpi::vFloat shift = sfpi::dst_reg[K * tile_units + unit];
        sfpi::dst_reg[K * tile_units + unit] = shift + offset;
        const sfpi::vFloat squares = sfpi::dst_reg[(S1 + 1) * tile_units + unit];
        sfpi::dst_reg[(S1 + 1) * tile_units + unit] = squares - sum * offset;
    }
}

// The lane statistics (means in DEST[MEANS], M2 in DEST[M2S]) of every row merged -> DEST[OUT] in the partial layout:
// the row's mean in the even-column vectors of both faces, its M2 in the odd ones (combined_statistics finishes a whole
// row from it; a split slice ships it as its partial). Whole tile, one call.
template <uint32_t OUT, uint32_t MEANS, uint32_t M2S>
inline void shifted_row_merge(const uint32_t, const uint32_t, const uint32_t, const uint32_t count_bits) {
    const sfpi::vFloat count = ckernel::sfpu::Converter::as_float(count_bits);
#pragma GCC unroll 8
    for (uint32_t band = 0; band < bands; ++band) {
        const uint32_t means = MEANS * tile_units + band_unit(band);
        const uint32_t m2s = M2S * tile_units + band_unit(band);
        const sfpi::vFloat mean = row_sum(means) * 0.03125f;  // the 32 lane means' average (equal counts)
        sfpi::vFloat merged = 0.0f;
#pragma GCC unroll 4
        for (uint32_t column_set = 0; column_set < 4; ++column_set) {
            const uint32_t offset = column_set_unit(column_set);
            const sfpi::vFloat lane_mean = sfpi::dst_reg[means + offset];
            const sfpi::vFloat deviation = lane_mean - mean;
            const sfpi::vFloat lane_m2 = sfpi::dst_reg[m2s + offset];
            merged = (deviation * deviation) * count + (merged + lane_m2);
        }
        const sfpi::vFloat m2 = lanes_sum(merged);
        const uint32_t out = OUT * tile_units + band_unit(band);
        sfpi::dst_reg[out] = mean;
        sfpi::dst_reg[out + right_face] = mean;
        sfpi::dst_reg[out + odd_columns] = m2;
        sfpi::dst_reg[out + right_face + odd_columns] = m2;
    }
}

// y = (x - mean) * rstd, then * w + b (or the one of them present).
template <bool HAS_W, bool HAS_B>
sfpi_inline sfpi::vFloat affine(const sfpi::vFloat scaled, const sfpi::vFloat weight, const sfpi::vFloat bias) {
    if constexpr (HAS_W && HAS_B) {
        return scaled * weight + bias;
    } else if constexpr (HAS_W) {
        return scaled * weight;
    } else if constexpr (HAS_B) {
        return scaled + bias;
    } else {
        return scaled;
    }
}

// DEST[X0 + k] = ((DEST[X0 + k] - mean) * rstd) * w_k + b_k for k < COUNT. Whole tiles, one call. mean / rstd:
// DEST[STATS] (left / right face, read at the even columns of a band). w_k / b_k: DEST[AB], the packed affine tile
// (pack_affine): bands AB_BAND + 2k / AB_BAND + 2k + 1 hold w / b of the k-th tile's columns, every row of a band
// alike. Two column sets of a band at a time: they share the band's mean and rstd (one load each for two vectors)
// and their two dependency chains interleave, so no operation waits on the one in front of it; with w / b of both
// column sets held in registers that is all 8 LREGs.
template <uint32_t X0, uint32_t COUNT, uint32_t STATS, uint32_t AB, uint32_t AB_BAND, bool HAS_W, bool HAS_B>
inline void normalize_window(const uint32_t, const uint32_t, const uint32_t) {
#pragma GCC unroll 3
    for (uint32_t k = 0; k < COUNT; ++k) {
#pragma GCC unroll 2
        for (uint32_t pair = 0; pair < 2; ++pair) {
            const uint32_t columns0 = column_set_unit(2 * pair);  // even columns of the face
            const uint32_t columns1 = columns0 + odd_columns;     // odd columns of the face
            sfpi::vFloat weight0 = 1.0f, weight1 = 1.0f, bias0 = 0.0f, bias1 = 0.0f;
            if constexpr (HAS_W) {
                weight0 = sfpi::dst_reg[AB * tile_units + band_unit(AB_BAND + 2 * k) + columns0];
                weight1 = sfpi::dst_reg[AB * tile_units + band_unit(AB_BAND + 2 * k) + columns1];
            }
            if constexpr (HAS_B) {
                bias0 = sfpi::dst_reg[AB * tile_units + band_unit(AB_BAND + 2 * k + 1) + columns0];
                bias1 = sfpi::dst_reg[AB * tile_units + band_unit(AB_BAND + 2 * k + 1) + columns1];
            }
#pragma GCC unroll 8
            for (uint32_t band = 0; band < bands; ++band) {
                const uint32_t stat_unit = STATS * tile_units + band_unit(band);
                const uint32_t unit = (X0 + k) * tile_units + band_unit(band);
                const sfpi::vFloat x0 = sfpi::dst_reg[unit + columns0];
                const sfpi::vFloat x1 = sfpi::dst_reg[unit + columns1];
                const sfpi::vFloat mean = sfpi::dst_reg[stat_unit];
                const sfpi::vFloat rstd = sfpi::dst_reg[stat_unit + right_face];
                const sfpi::vFloat centred0 = x0 - mean;
                const sfpi::vFloat centred1 = x1 - mean;
                const sfpi::vFloat scaled0 = centred0 * rstd;
                const sfpi::vFloat scaled1 = centred1 * rstd;
                sfpi::dst_reg[unit + columns0] = affine<HAS_W, HAS_B>(scaled0, weight0, bias0);
                sfpi::dst_reg[unit + columns1] = affine<HAS_W, HAS_B>(scaled1, weight1, bias1);
            }
        }
    }
}

// ---- normalize_window_lm (aten_layer_norm Perf 1, perf_experiments/normalize_sfpu) ----
// normalize_window_lm: the same arithmetic as normalize_window (x - mean, * rstd, * w + b: three MAD-unit operations,
// each rounded once, in the same order and with the same operands -- bit for bit the same result), issued through
// SFPLOADMACRO so that the load of x, its first operation (x - mean) and the store of y take one issue slot instead
// of three, and no instruction waits on the one in front of it.
// Why raw LLK (bypasses the sfpi body, i.e. no kernel_lib helper at all -- the kernel_lib has no normalize element,
// see the header's "Helper gaps"): sfpi cannot express SFPLOADMACRO, and its schedule of the body costs 12 issue slots
// + 2 auto-stalls (MAD -> SFPSTORE) per two vectors (measured from the trisc1 disassembly); this is 8 slots, no stall.
//
// Per band of a column pair (two vectors x0 / x1 of one 4-row band, the even and odd columns of a face), 8 SFPU
// instructions, each on the cycle after the one in front of it:
//   I0  SFPLOAD       L2 = mean(band)
//   I1  SFPLOADMACRO  L0 = x0   -> [MAD, next cycle]   L0 = -(1 * L2) + L0        (x0 - mean)
//                               -> [STORE, after 6 more SFPU instructions] DEST[x0] = L0
//   I2  SFPLOADMACRO  L1 = x1   -> the same for x1 (its MAD runs on I3's cycle: a load, the MAD unit is free)
//   I3  SFPLOAD       L3 = rstd(band)
//   I4  SFPMUL        L0 = L0 * L3            (2 cycles after its MAD: no stall; scheduled MADs do not stall)
//   I5  SFPMUL        L1 = L1 * L3
//   I6  SFPMAD        L0 = L0 * L4 + L5       (w0, b0 of the column pair, loaded once per 8 bands)
//   I7  SFPMAD        L1 = L1 * L6 + L7
// The store of L0 runs on the cycle after I7 (y0 ready: I6 + 2), that of L1 one SFPU instruction later (before the
// next band's I2 reloads L1). The delays count issued SFPU instructions (UnitDelayKind = WaitForElapsedInstructions),
// so a stall of the issuing thread cannot move a store in front of its MAD. Weight alone: I6 / I7 are SFPMULs. Bias
// alone or neither (I6 / I7 absent; bias alone: I4 / I5 are SFPMAD L * L3 + b, the contraction sfpi makes of
// (c * rstd) + b): the stores come 2 instructions earlier. Blackhole only (SFPMAD_MOD1_NEGATE_VA, Blackhole's
// SFPLOADMACRO semantics and MAD auto-stall); other architectures keep the sfpi body.
// Measured (Blackhole p150b, bf16 weight + bias, normalize SFPU only): ~136 cycles per output tile vs ~236.
#ifdef ARCH_BLACKHOLE
namespace lm {
constexpr uint32_t addr(uint32_t unit) { return unit * 2; }  // SFPLOAD / SFPSTORE Imm10 of dst_reg unit `unit`
constexpr uint32_t x0_reg = 0, x1_reg = 1, mean_reg = 2, rstd_reg = 3, w0_reg = 4, b0_reg = 5, w1_reg = 6, b1_reg = 7;

// Bias alone: the baseline's sfpi body contracts (c * rstd) + b into one SFPMAD (-ffast-math: fp-contract), so the
// body here does the same (I4 / I5 are that MAD, no I6 / I7) -- bit for bit the sfpi body again.
template <bool HAS_W, bool HAS_B>
constexpr uint32_t band_instructions() {
    return 6 + (HAS_W ? 2 : 0);
}

// LoadMacroConfig (every lane): InstructionTemplate[0] = SFPADD VD = -(1.0 * L2) + VD (the baseline's x - mean:
// SFPADD, NEGATE_VA, mean as VB); Sequence[0] = the template on the MAD sub-unit at delay 0 (VC = VD = the loaded x),
// SFPSTORE of VD at delay STORE_DELAY. Misc: StoreMod0 = 0, macro 0 stores with its load's Mod0 (0: DEST's format),
// every sub-unit counts elapsed SFPU instructions.
template <uint32_t STORE_DELAY>
inline void configure() {
    TTI_SFPADD(p_sfpu::LCONST_1, mean_reg, 0, 12, 1 /* SFPMAD_MOD1_NEGATE_VA */);  // VD = 12: InstructionTemplate[0]
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = (0 << 3) | 4;  // template 0, delay 0, VC = VD
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = (STORE_DELAY << 3) | 3;  // SFPSTORE of VD
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4 + 0, 0);  // Sequence[0] = LReg[0]
    TTI_SFPCONFIG(0xF10, 8, 1);  // Misc
    TTI_SFPNOP;
}

template <uint32_t X_UNIT, uint32_t STAT_UNIT, bool HAS_W, bool HAS_B>
inline void band() {
    TTI_SFPLOAD(mean_reg, 0, ADDR_MOD_7, addr(STAT_UNIT));
    TTI_SFPLOADMACRO((0 << 2) | x0_reg, 0, ADDR_MOD_7, addr(X_UNIT));
    TTI_SFPLOADMACRO((0 << 2) | x1_reg, 0, ADDR_MOD_7, addr(X_UNIT + odd_columns));
    TTI_SFPLOAD(rstd_reg, 0, ADDR_MOD_7, addr(STAT_UNIT + right_face));
    if constexpr (HAS_B && !HAS_W) {
        TTI_SFPMAD(x0_reg, rstd_reg, b0_reg, x0_reg, 0);
        TTI_SFPMAD(x1_reg, rstd_reg, b1_reg, x1_reg, 0);
        return;
    }
    TTI_SFPMUL(x0_reg, rstd_reg, p_sfpu::LCONST_0, x0_reg, 0);
    TTI_SFPMUL(x1_reg, rstd_reg, p_sfpu::LCONST_0, x1_reg, 0);
    if constexpr (HAS_W && HAS_B) {
        TTI_SFPMAD(x0_reg, w0_reg, b0_reg, x0_reg, 0);
        TTI_SFPMAD(x1_reg, w1_reg, b1_reg, x1_reg, 0);
    } else if constexpr (HAS_W) {
        TTI_SFPMUL(x0_reg, w0_reg, p_sfpu::LCONST_0, x0_reg, 0);
        TTI_SFPMUL(x1_reg, w1_reg, p_sfpu::LCONST_0, x1_reg, 0);
    }
}

template <uint32_t X, uint32_t STATS, uint32_t AB, uint32_t AB_BAND, bool HAS_W, bool HAS_B, uint32_t K, uint32_t PAIR>
inline void column_pair() {
    constexpr uint32_t columns0 = column_set_unit(2 * PAIR);
    if constexpr (HAS_W) {
        TTI_SFPLOAD(w0_reg, 0, ADDR_MOD_7, addr(AB * tile_units + band_unit(AB_BAND + 2 * K) + columns0));
        TTI_SFPLOAD(w1_reg, 0, ADDR_MOD_7, addr(AB * tile_units + band_unit(AB_BAND + 2 * K) + columns0 + 1));
    }
    if constexpr (HAS_B) {
        TTI_SFPLOAD(b0_reg, 0, ADDR_MOD_7, addr(AB * tile_units + band_unit(AB_BAND + 2 * K + 1) + columns0));
        TTI_SFPLOAD(b1_reg, 0, ADDR_MOD_7, addr(AB * tile_units + band_unit(AB_BAND + 2 * K + 1) + columns0 + 1));
    }
    band<X * tile_units + band_unit(0) + columns0, STATS * tile_units + band_unit(0), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(1) + columns0, STATS * tile_units + band_unit(1), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(2) + columns0, STATS * tile_units + band_unit(2), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(3) + columns0, STATS * tile_units + band_unit(3), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(4) + columns0, STATS * tile_units + band_unit(4), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(5) + columns0, STATS * tile_units + band_unit(5), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(6) + columns0, STATS * tile_units + band_unit(6), HAS_W, HAS_B>();
    band<X * tile_units + band_unit(7) + columns0, STATS * tile_units + band_unit(7), HAS_W, HAS_B>();
}

template <uint32_t X0, uint32_t STATS, uint32_t AB, uint32_t AB_BAND, bool HAS_W, bool HAS_B, uint32_t K>
inline void tile() {
    column_pair<X0 + K, STATS, AB, AB_BAND, HAS_W, HAS_B, K, 0>();
    column_pair<X0 + K, STATS, AB, AB_BAND, HAS_W, HAS_B, K, 1>();
}
}  // namespace lm

template <uint32_t X0, uint32_t COUNT, uint32_t STATS, uint32_t AB, uint32_t AB_BAND, bool HAS_W, bool HAS_B>
inline void normalize_window_lm(const uint32_t, const uint32_t, const uint32_t) {
    static_assert(COUNT >= 1 && COUNT <= 3);
    lm::configure<lm::band_instructions<HAS_W, HAS_B>() - 2>();
    lm::tile<X0, STATS, AB, AB_BAND, HAS_W, HAS_B, 0>();
    if constexpr (COUNT >= 2) {
        lm::tile<X0, STATS, AB, AB_BAND, HAS_W, HAS_B, 1>();
    }
    if constexpr (COUNT >= 3) {
        lm::tile<X0, STATS, AB, AB_BAND, HAS_W, HAS_B, 2>();
    }
    TTI_SFPNOP;  // the last scheduled stores count these
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif  // ARCH_BLACKHOLE
// ---- end normalize_window_lm -----------------------------------------------------------------------------------

// DEST[X] = ((DEST[X] - mean) * rstd) * DEST[W] + DEST[B], element by element (aten_layer_norm Refinement 5: over a
// group of k >= 2 dims weight / bias have the group's shape, so each output tile has a tile of each, not a row
// broadcast). mean / rstd: DEST[STATS], one value per group (every element of its left / right face alike), loaded
// once. Two units per step: their dependency chains interleave. Whole tile, one call (VectorMode::RC_custom).
template <uint32_t X, uint32_t STATS, uint32_t W, uint32_t B, bool HAS_W, bool HAS_B>
inline void normalize_elementwise(const uint32_t, const uint32_t, const uint32_t) {
    const sfpi::vFloat mean = sfpi::dst_reg[STATS * tile_units];
    const sfpi::vFloat rstd = sfpi::dst_reg[STATS * tile_units + right_face];
#pragma GCC unroll 4
    for (uint32_t unit = 0; unit < tile_units; unit += 2) {
        sfpi::vFloat weight0 = 1.0f, weight1 = 1.0f, bias0 = 0.0f, bias1 = 0.0f;
        if constexpr (HAS_W) {
            weight0 = sfpi::dst_reg[W * tile_units + unit];
            weight1 = sfpi::dst_reg[W * tile_units + unit + 1];
        }
        if constexpr (HAS_B) {
            bias0 = sfpi::dst_reg[B * tile_units + unit];
            bias1 = sfpi::dst_reg[B * tile_units + unit + 1];
        }
        const sfpi::vFloat scaled0 = (sfpi::dst_reg[X * tile_units + unit] - mean) * rstd;
        const sfpi::vFloat scaled1 = (sfpi::dst_reg[X * tile_units + unit + 1] - mean) * rstd;
        sfpi::dst_reg[X * tile_units + unit] = affine<HAS_W, HAS_B>(scaled0, weight0, bias0);
        sfpi::dst_reg[X * tile_units + unit + 1] = affine<HAS_W, HAS_B>(scaled1, weight1, bias1);
    }
}

// The packed affine tile in DEST[0]: band 0 of DEST[0] already holds w_j0 (a row broadcast); bands 1 / 2 / 3 take
// band 0 of DEST[1] (b_j0), DEST[2] (w_j1), DEST[3] (b_j1). PAIR: a second column tile j1 exists. Whole tile.
template <bool HAS_W, bool HAS_B, bool PAIR>
inline void gather_affine(const uint32_t, const uint32_t, const uint32_t) {
#pragma GCC unroll 4
    for (uint32_t column_set = 0; column_set < 4; ++column_set) {
        const uint32_t columns = column_set_unit(column_set);
        if constexpr (HAS_B) {
            const sfpi::vFloat bias0 = sfpi::dst_reg[1 * tile_units + columns];
            sfpi::dst_reg[band_unit(1) + columns] = bias0;
        }
        if constexpr (PAIR && HAS_W) {
            const sfpi::vFloat weight1 = sfpi::dst_reg[2 * tile_units + columns];
            sfpi::dst_reg[band_unit(2) + columns] = weight1;
        }
        if constexpr (PAIR && HAS_B) {
            const sfpi::vFloat bias1 = sfpi::dst_reg[3 * tile_units + columns];
            sfpi::dst_reg[band_unit(3) + columns] = bias1;
        }
    }
}
#endif

constexpr uint32_t tile_height = 32;  // element rows of a tile (the tile padding of H)

// DEST slots. Statistics: the sum / expanded mean / stats tile, the squared-deviation sum, and the operand window
// behind them. Normalize: x (packed as y), the stats tile, w, b.
constexpr uint32_t stats_slot = 0;
// One-pass shifted statistics: S1 in stats_slot, S2 in the slot behind it, the shift K (the row's first tile) and one
// operand tile behind them.
constexpr uint32_t shift_slot = 2;
constexpr uint32_t one_pass_operand_slot = 3;
// The mean / rstd output tiles (emit_statistics), behind rstd: the squared-deviation sum and its operands are dead.
constexpr uint32_t mean_out_slot = 1;
constexpr uint32_t rstd_out_slot = 2;
// pages of cb_statistics_out per tile-row: mean, then rstd
constexpr uint32_t statistics_out_tiles = ::aten_layer_norm::STATISTICS_OUT_TILES;
// Normalize: x tiles in 0 .. window - 1, then the stats tile, then the packed affine tile.
// Packed affine: w / b of affine_tiles_per_packed consecutive column tiles per tile (bands 2k / 2k + 1).
constexpr uint32_t affine_tiles_per_packed = ::aten_layer_norm::AFFINE_TILES_PER_PACKED;
constexpr uint32_t packed_affine_tiles(uint32_t width_tiles) {
    return (width_tiles + affine_tiles_per_packed - 1) / affine_tiles_per_packed;
}

// Zeros in the tile padding of the output tile in DEST slot `slot` (aten_layer_norm Refinement 3), before its pack:
// element rows from `last_tile_rows` when pad_rows (the tile is in an image's last tile-row), columns from
// `last_tile_columns` when pad_columns (the row's last width tile). Each is the valid count of that edge, 0 = the
// dimension is tile-aligned: compiled out.
template <uint32_t last_tile_rows, uint32_t last_tile_columns>
ALWI void zero_tile_padding(
    [[maybe_unused]] const uint32_t slot,
    [[maybe_unused]] const bool pad_rows,
    [[maybe_unused]] const bool pad_columns) {
    if constexpr (last_tile_columns != 0) {
        if (pad_columns) {
            if constexpr (last_tile_rows != 0) {
                if (pad_rows) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        zero_padding<last_tile_rows, last_tile_columns>, slot, VectorMode::RC_custom)));
                    return;
                }
            }
            MATH((
                _llk_math_eltwise_unary_sfpu_params_(zero_padding<0, last_tile_columns>, slot, VectorMode::RC_custom)));
            return;
        }
    }
    if constexpr (last_tile_rows != 0) {
        if (pad_rows) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(zero_padding<last_tile_rows, 0>, slot, VectorMode::RC_custom)));
        }
    }
}

// Where the tiles of a group carry tile padding (aten_layer_norm Refinement 5). A group is `width_tiles` consecutive
// tiles of the tensor (one "tile-row" of the plan). k = 1 (group_width_tiles == 0): one row of a tile-row -- only its
// last tile has padding columns, and its padding rows are rows of their own (their statistics only reach the
// outputs' padding: the caller's pad_rows), so the sums never mask rows. k >= 2: whole matrices of
// group_width_tiles x group_height_tiles tiles, one after the other -- the last tile of every matrix row has padding
// columns and every tile of a matrix's last tile-row padding rows, all of them out of the group's sums.
template <uint32_t group_width_tiles, uint32_t group_height_tiles>
struct GroupTiles {
    static constexpr bool matrices = group_width_tiles != 0;
    static ALWI bool last_column(const uint32_t tile, [[maybe_unused]] const uint32_t width_tiles) {
        if constexpr (matrices) {
            return tile % group_width_tiles == group_width_tiles - 1;
        } else {
            return tile + 1 == width_tiles;
        }
    }
    static ALWI bool last_row([[maybe_unused]] const uint32_t tile) {
        if constexpr (matrices) {
            return (tile / group_width_tiles) % group_height_tiles == group_height_tiles - 1;
        } else {
            return false;
        }
    }
};

// ---- dispatch of the band-major statistics passes ----
template <uint32_t x0, bool first>
ALWI void band_sum_call(const uint32_t tiles) {
    if (tiles == 3) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_sum_window<stats_slot, x0, 3, first>, stats_slot, x0, stats_slot, VectorMode::RC_custom)));
    } else if (tiles == 2) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_sum_window<stats_slot, x0, 2, first>, stats_slot, x0, stats_slot, VectorMode::RC_custom)));
    } else {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_sum_window<stats_slot, x0, 1, first>, stats_slot, x0, stats_slot, VectorMode::RC_custom)));
    }
}
template <uint32_t x0>
ALWI void band_sum_dispatch(const uint32_t tiles, const bool first) {
    if (first) {
        band_sum_call<x0, true>(tiles);
    } else {
        band_sum_call<x0, false>(tiles);
    }
}
template <uint32_t x0, bool first>
ALWI void band_squares_call(const uint32_t tiles) {
    if (tiles == 3) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_squares_window<stats_slot, x0, 3, first>, stats_slot, x0, stats_slot, VectorMode::RC_custom)));
    } else if (tiles == 2) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_squares_window<stats_slot, x0, 2, first>, stats_slot, x0, stats_slot, VectorMode::RC_custom)));
    } else {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_squares_window<stats_slot, x0, 1, first>, stats_slot, x0, stats_slot, VectorMode::RC_custom)));
    }
}
template <uint32_t x0>
ALWI void band_squares_dispatch(const uint32_t tiles, const bool first) {
    if (first) {
        band_squares_call<x0, true>(tiles);
    } else {
        band_squares_call<x0, false>(tiles);
    }
}
template <uint32_t x, uint32_t rows, uint32_t columns>
ALWI void band_fill_slot([[maybe_unused]] const bool pad_rows, [[maybe_unused]] const bool pad_columns) {
    if constexpr (rows != 0 && columns != 0) {
        if (pad_rows && pad_columns) {
            GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                band_fill_padding<x, stats_slot, rows, columns>, stats_slot, x, stats_slot, VectorMode::RC_custom)));
            return;
        }
    }
    if constexpr (columns != 0) {
        if (pad_columns) {
            GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                band_fill_padding<x, stats_slot, 0, columns>, stats_slot, x, stats_slot, VectorMode::RC_custom)));
            return;
        }
    }
    if constexpr (rows != 0) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_fill_padding<x, stats_slot, rows, 0>, stats_slot, x, stats_slot, VectorMode::RC_custom)));
    }
}
// The padding of the edge operand tile in DEST slot `slot` (1 .. 3) <- its band's mean (band_fill_padding).
template <uint32_t rows, uint32_t columns>
ALWI void band_fill_edge(const uint32_t slot, const bool pad_rows, const bool pad_columns) {
    if constexpr (rows != 0 || columns != 0) {
        if (slot == 1) {
            band_fill_slot<1, rows, columns>(pad_rows, pad_columns);
        } else if (slot == 2) {
            band_fill_slot<2, rows, columns>(pad_rows, pad_columns);
        } else {
            band_fill_slot<3, rows, columns>(pad_rows, pad_columns);
        }
    }
}

// One tile-row's statistics -> one float32 tile of cb_stats (unpack-to-DEST): mean (left face), rstd (right face),
// each in every element of its row. Reads the row's `width_tiles` input tiles at the front of cb_input (waits for
// each when it is reached, so it runs under the reader's stream); pops nothing.
// emit_statistics (the mean / rstd outputs, aten_layer_norm Refinement 2): the same DEST acquisition also packs the
// row's mean tile and rstd tile (column 0, zeros elsewhere: split_statistics) into cb_statistics_out, float32 like
// cb_stats (one pack format for the three tiles), for the writer.
// Tile padding (aten_layer_norm Refinement 3). last_tile_columns: valid columns of the last width tile (0 = whole
// tiles). The padding holds anything (NaN in the golden inputs), so it is dropped by selection in DEST, never by
// arithmetic: zeros selected into the tile's padding columns before it joins sum(x), and the squared deviations of
// columns filled with the band's mean (band_fill_padding: deviation exactly 0); 1 / W is the logical width's. (Zeroing
// them in L1 instead -- the reader's SANITIZE_PADDING stores -- raced with the unpack on rows of one tile: 2-6 of 10
// calls read NaN, test_aten_layer_norm_debug.py::test_padding_repeat.) Padding rows have statistics of their own (rows
// never mix) that only the padding of the outputs holds. pad_rows: this is an image's last tile-row, whose rows
// from last_tile_rows on are padding -- zeros in them of the mean / rstd tiles.
// A group of k >= 2 dims (aten_layer_norm Refinement 5; group_width_tiles != 0, GroupTiles): the "row" is the
// group's width_tiles tiles -- whole matrices, image after image. Every tile of it with padding (GroupTiles) has its
// padding rows and columns selected out of both sums; the 32 x 32 lanes are then summed to one value
// (band_group_mean, band_group_rstd), 1 / N is the group's; the stats tile has a row's layout with every row alike, and
// the mean / rstd output tiles hold it in element (0, 0) (split_statistics SCALAR). pad_rows is unused (false).
// The exact width split (aten_layer_norm Refinement 6; split): the "row" is this core's slice of the tile-row and
// inv_width_bits 1 / its valid elements; behind the squared deviations the slice's partial (band_local_partial: mean |
// M2) is packed into cb_partial for the group's exchange instead of the stats tile (combine_statistics finishes the
// row). Nothing goes to cb_stats or cb_statistics_out here.
template <
    uint32_t cb_input,
    uint32_t cb_stats,
    bool emit_statistics,
    uint32_t cb_statistics_out,
    uint32_t last_tile_columns,
    uint32_t last_tile_rows,
    uint32_t group_width_tiles,
    uint32_t group_height_tiles,
    bool split,
    uint32_t cb_partial,
    bool one_pass,
    typename InputBuffer,
    typename StatsBuffer,
    typename StatisticsOutBuffer,
    typename PartialBuffer>
ALWI void row_statistics(
    InputBuffer& input,
    StatsBuffer& stats,
    [[maybe_unused]] StatisticsOutBuffer& statistics_out,
    [[maybe_unused]] PartialBuffer& partial,
    const uint32_t width_tiles,
    const uint32_t inv_width_bits,
    [[maybe_unused]] const uint32_t epsilon_bits,
    [[maybe_unused]] const bool pad_rows,
    [[maybe_unused]] const uint32_t lane_count_bits = 0,
    [[maybe_unused]] const uint32_t inv_lane_count_bits = 0) {
    using Group = GroupTiles<group_width_tiles, group_height_tiles>;
    static_assert(!split || (!Group::matrices && !emit_statistics), "a split row: k = 1, statistics from the combine");
    static_assert(!one_pass || (!Group::matrices && last_tile_columns == 0), "one pass: k = 1, whole width tiles");
    // Padding rows inside the sums: a group of whole matrices only.
    constexpr uint32_t sum_rows = Group::matrices ? last_tile_rows : 0;
    constexpr bool masked = sum_rows != 0 || last_tile_columns != 0;
    // Zeros selected into the padding of input tile `tile` of the group, in DEST slot `slot` (compiled out when the
    // group has no padding)
    const auto zero_sum_padding = [&](const uint32_t slot, const uint32_t tile) {
        zero_tile_padding<sum_rows, last_tile_columns>(
            slot, Group::last_row(tile), Group::last_column(tile, width_tiles));
    };
    // The tile has padding to mask out of the squared deviations
    const auto edge = [&](const uint32_t tile) {
        return masked && ((sum_rows != 0 && Group::last_row(tile)) ||
                          (last_tile_columns != 0 && Group::last_column(tile, width_tiles)));
    };
    reconfig_data_format_srca(cb_input);
    copy_init(cb_input);
    add_binary_tile_init();  // SFPU address mode of the passes below
    tile_regs_acquire();
    if constexpr (one_pass) {
        MaybeDeviceZoneScope("C-x-one-pass");
        // The row's first tile is every lane's shift K (its own deviations are 0); each later tile joins S1 / S2 when
        // it is reached (under the reader's stream). A row of one tile: S1 = S2 = 0.
        input.wait_front(1);
        copy_tile(cb_input, 0, shift_slot);
        if (width_tiles == 1) {
            copy_tile(cb_input, 0, one_pass_operand_slot);
            GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                shifted_accumulate<8, true>, stats_slot, shift_slot, one_pass_operand_slot, VectorMode::RC)));
        }
        for (uint32_t column = 1; column < width_tiles; ++column) {
            input.wait_front(column + 1);
            copy_tile(cb_input, column, one_pass_operand_slot);
            if (column == 1) {
                GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                    shifted_accumulate<8, true>, stats_slot, shift_slot, one_pass_operand_slot, VectorMode::RC)));
            } else {
                GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                    shifted_accumulate<8, false>, stats_slot, shift_slot, one_pass_operand_slot, VectorMode::RC)));
            }
        }
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            shifted_lane_statistics<stats_slot, shift_slot>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom,
            inv_lane_count_bits)));
        // -> the row's (mean, M2) in the partial layout in stats_slot
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            shifted_row_merge<stats_slot, shift_slot, stats_slot + 1>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom,
            lane_count_bits)));
    } else {
        // Band-major passes. Operand windows of up to 3 tiles in slots 1 .. 3 (the band
        // accumulators live in the stats slot), every window one SFPU call per pass.
        constexpr uint32_t window_slot = 1;
        constexpr uint32_t window_tiles = 3;
        {
            MaybeDeviceZoneScope("C-x-sum");
            for (uint32_t column = 0; column < width_tiles;) {
                const uint32_t left = width_tiles - column;
                const uint32_t tiles = left < window_tiles ? left : window_tiles;
                input.wait_front(column + tiles);
                for (uint32_t k = 0; k < tiles; ++k) {
                    copy_tile(cb_input, column + k, window_slot + k);
                }
                for (uint32_t k = 0; k < tiles; ++k) {
                    zero_sum_padding(window_slot + k, column + k);
                }
                band_sum_dispatch<window_slot>(tiles, column == 0);
                column += tiles;
            }
        }
        {
            MaybeDeviceZoneScope("C-x-mean");
            if constexpr (Group::matrices) {
                GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                    band_group_mean<stats_slot>,
                    stats_slot,
                    stats_slot,
                    stats_slot,
                    VectorMode::RC_custom,
                    inv_width_bits)));
            } else {
                GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                    band_row_mean<stats_slot>,
                    stats_slot,
                    stats_slot,
                    stats_slot,
                    VectorMode::RC_custom,
                    inv_width_bits)));
            }
        }
        {
            MaybeDeviceZoneScope("C-x-var");
            for (uint32_t column = 0; column < width_tiles;) {
                const uint32_t left = width_tiles - column;
                const uint32_t tiles = left < window_tiles ? left : window_tiles;
                for (uint32_t k = 0; k < tiles; ++k) {
                    copy_tile(cb_input, column + k, window_slot + k);
                }
                if constexpr (masked) {
                    for (uint32_t k = 0; k < tiles; ++k) {
                        if (edge(column + k)) {
                            band_fill_edge<sum_rows, last_tile_columns>(
                                window_slot + k,
                                Group::last_row(column + k),
                                Group::last_column(column + k, width_tiles));
                        }
                    }
                }
                band_squares_dispatch<window_slot>(tiles, column == 0);
                column += tiles;
            }
        }
    }  // (the two-pass statistics)
    if constexpr (split) {
        if constexpr (!one_pass) {
            GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                band_local_partial<stats_slot>, stats_slot, stats_slot, stats_slot, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        partial.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_partial);
        pack_tile(stats_slot, cb_partial);
        tile_regs_release();
        partial.push_back(1);
        return;
    }
    MaybeDeviceZoneScope("C-x-rstd");
    rsqrt_tile_init();
    if constexpr (one_pass) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            combined_statistics<stats_slot>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom,
            inv_width_bits,
            epsilon_bits)));
    } else if constexpr (Group::matrices) {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_group_rstd<stats_slot>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom,
            inv_width_bits,
            epsilon_bits)));
    } else {
        GLN_EXACT_STATS_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            band_row_rstd<stats_slot>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom,
            inv_width_bits,
            epsilon_bits)));
    }
    if constexpr (emit_statistics) {
        MaybeDeviceZoneScope("C-x-split");
        MATH((_llk_math_eltwise_binary_sfpu_params_(
            split_statistics<stats_slot, mean_out_slot, rstd_out_slot, Group::matrices>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom)));
        if constexpr (last_tile_rows != 0 && !Group::matrices) {
            if (pad_rows) {
                zero_tile_padding<last_tile_rows, 0>(mean_out_slot, true, false);
                zero_tile_padding<last_tile_rows, 0>(rstd_out_slot, true, false);
            }
        }
    }
    tile_regs_commit();
    stats.reserve_back(1);
    if constexpr (emit_statistics) {
        statistics_out.reserve_back(statistics_out_tiles);
    }
    tile_regs_wait();
    pack_reconfig_data_format(cb_stats);
    pack_tile(stats_slot, cb_stats);
    if constexpr (emit_statistics) {
        pack_tile(mean_out_slot, cb_statistics_out);  // cb_stats' format (float32): no reconfig
        pack_tile(rstd_out_slot, cb_statistics_out);
    }
    tile_regs_release();
    stats.push_back(1);
    if constexpr (emit_statistics) {
        statistics_out.push_back(statistics_out_tiles);
    }
}

// Merge weights of the exact width split (aten_layer_norm Refinement 6): member m's (a, b) of merge_partials, the
// members merged in order 0, 1, .., group_size - 1; every member counts body_count elements, the last last_count.
// Compile-time (a division per weight on the RISC would be soft-float). Sized by the group (aten_layer_norm
// Refinement 7: groups up to the host's EXACT_SPLIT_MAX_GROUP for rows wider than one core's L1; 8 bytes per member of
// TRISC local data), at least 2 (a whole-row build instantiates it with group 1).
template <uint32_t group_size>
struct MergeWeights {
    static constexpr uint32_t members = group_size < 2 ? 2 : group_size;
    uint32_t a[members];
    uint32_t b[members];
};
template <uint32_t group_size>
constexpr MergeWeights<group_size> merge_weights(uint32_t body_count, uint32_t last_count) {
    MergeWeights<group_size> weights{};
    float merged = static_cast<float>(body_count);  // member 0 seeds the running partial
    for (uint32_t m = 1; m < group_size; ++m) {
        const float count = static_cast<float>(m + 1 == group_size ? last_count : body_count);
        const float total = merged + count;
        weights.a[m] = __builtin_bit_cast(uint32_t, count / total);
        weights.b[m] = __builtin_bit_cast(uint32_t, merged* count / total);
        merged = total;
    }
    return weights;
}

// merge_partial of gather page `page` (member 2 page from its left faces, then 2 page + 1 from its right faces when
// it exists) from DEST slot SRC into the running partial in DEST[stats_slot].
template <uint32_t SRC, uint32_t group_size>
ALWI void merge_gather_page(const MergeWeights<group_size>& weights, const uint32_t page) {
    const uint32_t left = 2 * page;
    const uint32_t right = left + 1;
    MATH((_llk_math_eltwise_binary_sfpu_params_(
        merge_partial<stats_slot, SRC, 0>,
        stats_slot,
        SRC,
        stats_slot,
        VectorMode::RC_custom,
        weights.a[left],
        weights.b[left])));
    if (right < group_size) {
        MATH((_llk_math_eltwise_binary_sfpu_params_(
            merge_partial<stats_slot, SRC, right_face>,
            stats_slot,
            SRC,
            stats_slot,
            VectorMode::RC_custom,
            weights.a[right],
            weights.b[right])));
    }
}

// The group's partials of one tile-row (the exact width split, aten_layer_norm Refinement 6) -> the row's stats tile
// in cb_stats (mean | rstd, as row_statistics leaves it for row_normalize) and, emit_statistics (the group's first
// member), the mean / rstd output tiles in cb_statistics_out. cb_gather holds (group_size + 1) / 2 float32 pages per
// tile-row, written by the group's exchange (gather page t: member 2t's partial in its left faces, 2t + 1's in its
// right faces; unpack-to-DEST). One DEST acquisition: page 0 seeds the running partial in slot 0 (member 0) and member
// 1 joins from its right half; the other pages are merged up to three at a time from slots 1 .. 3, in member order --
// the same operations in the same order on every core of the group. pad_rows: as row_statistics (zeros in the
// padding rows of the mean / rstd tiles).
template <
    uint32_t cb_gather,
    uint32_t cb_stats,
    bool emit_statistics,
    uint32_t cb_statistics_out,
    uint32_t last_tile_rows,
    uint32_t group_size,
    typename GatherBuffer,
    typename StatsBuffer,
    typename StatisticsOutBuffer>
ALWI void combine_statistics(
    GatherBuffer& gather,
    StatsBuffer& stats,
    [[maybe_unused]] StatisticsOutBuffer& statistics_out,
    const MergeWeights<group_size>& weights,
    const uint32_t inv_count_bits,
    const uint32_t epsilon_bits,
    [[maybe_unused]] const bool pad_rows) {
    // (instantiated by every build of the compute kernel; only a split one, group_size >= 2, calls it)
    constexpr uint32_t pages = (group_size + 1) / 2;
    constexpr uint32_t staging_slots = 3;  // DEST slots 1 .. 3 (fp32 DEST, half sync: 4 tiles)
    gather.wait_front(pages);
    MaybeDeviceZoneScope("C-x-merge");
    reconfig_data_format_srca(cb_gather);
    copy_init(cb_gather);
    add_binary_tile_init();  // SFPU address mode of the merges
    tile_regs_acquire();
    copy_tile(cb_gather, 0, stats_slot);  // member 0 (left faces) is the running partial; member 1 joins it
    MATH((_llk_math_eltwise_binary_sfpu_params_(
        merge_partial<stats_slot, stats_slot, right_face>,
        stats_slot,
        stats_slot,
        stats_slot,
        VectorMode::RC_custom,
        weights.a[1],
        weights.b[1])));
    for (uint32_t page = 1; page < pages; page += staging_slots) {
        const uint32_t left = pages - page;
        const uint32_t count = left < staging_slots ? left : staging_slots;
        for (uint32_t k = 0; k < count; ++k) {
            copy_tile(cb_gather, page + k, 1 + k);
        }
        merge_gather_page<1, group_size>(weights, page);
        if (count > 1) {
            merge_gather_page<2, group_size>(weights, page + 1);
        }
        if (count > 2) {
            merge_gather_page<3, group_size>(weights, page + 2);
        }
    }
    rsqrt_tile_init();
    MATH((_llk_math_eltwise_binary_sfpu_params_(
        combined_statistics<stats_slot>,
        stats_slot,
        stats_slot,
        stats_slot,
        VectorMode::RC_custom,
        inv_count_bits,
        epsilon_bits)));
    if constexpr (emit_statistics) {
        MATH((_llk_math_eltwise_binary_sfpu_params_(
            split_statistics<stats_slot, mean_out_slot, rstd_out_slot, false>,
            stats_slot,
            stats_slot,
            stats_slot,
            VectorMode::RC_custom)));
        if constexpr (last_tile_rows != 0) {
            if (pad_rows) {
                zero_tile_padding<last_tile_rows, 0>(mean_out_slot, true, false);
                zero_tile_padding<last_tile_rows, 0>(rstd_out_slot, true, false);
            }
        }
    }
    tile_regs_commit();
    stats.reserve_back(1);
    if constexpr (emit_statistics) {
        statistics_out.reserve_back(statistics_out_tiles);
    }
    tile_regs_wait();
    pack_reconfig_data_format(cb_stats);
    pack_tile(stats_slot, cb_stats);
    if constexpr (emit_statistics) {
        pack_tile(mean_out_slot, cb_statistics_out);  // cb_stats' format (float32): no reconfig
        pack_tile(rstd_out_slot, cb_statistics_out);
    }
    tile_regs_release();
    stats.push_back(1);
    if constexpr (emit_statistics) {
        statistics_out.push_back(statistics_out_tiles);
    }
    gather.pop_front(pages);
}

// w / b (row 0 of the pages of cb_weight / cb_bias, resident: the caller waited for them) -> the packed affine
// tiles in cb_affine, once per kernel: tile p holds w / b of column tiles 2p and 2p + 1 in bands 0 .. 3, every row
// of a band alike (row broadcasts by the unpacker; an SFPU gather of the bands). One copy then brings both operands
// of two output tiles into DEST (row_normalize) instead of two broadcasts per output tile.
// The row broadcast is exact for both formats: a 16-bit w / b goes through srcB (it fits), a float32 one
// (unpack_to_dest: aten_layer_norm Refinement 4, its CBs unpack-to-DEST) through unary_bcast's unpack-to-DEST path,
// which writes the row's 32 bits into DEST by unpacker A (Blackhole: MOVD2B / MOVB2D of the hi and lo halves).
template <
    uint32_t cb_weight,
    uint32_t cb_bias,
    uint32_t cb_affine,
    bool has_weight,
    bool has_bias,
    bool unpack_to_dest,
    typename AffineBuffer>
ALWI void pack_affine(AffineBuffer& affine, const uint32_t width_tiles) {
    static_assert(has_weight || has_bias);
    constexpr uint32_t cb_first = has_weight ? cb_weight : cb_bias;
    if constexpr (unpack_to_dest) {
        reconfig_data_format_srca(cb_first);  // the unpack-to-DEST broadcast reads by unpacker A
    } else {
        reconfig_data_format_srcb(cb_first);
    }
    pack_reconfig_data_format(cb_affine);
    unary_bcast_init<BroadcastType::ROW>(cb_first);  // w and b: one format (the plan's gate)
    add_binary_tile_init();                          // SFPU address mode of the gather
    for (uint32_t first = 0; first < width_tiles; first += affine_tiles_per_packed) {
        const bool pair = first + 1 < width_tiles;
        tile_regs_acquire();
        if constexpr (has_weight) {
            unary_bcast<BroadcastType::ROW>(cb_weight, first, 0);
        }
        if constexpr (has_bias) {
            unary_bcast<BroadcastType::ROW>(cb_bias, first, 1);
        }
        if (pair) {
            if constexpr (has_weight) {
                unary_bcast<BroadcastType::ROW>(cb_weight, first + 1, 2);
            }
            if constexpr (has_bias) {
                unary_bcast<BroadcastType::ROW>(cb_bias, first + 1, 3);
            }
            MATH((_llk_math_eltwise_binary_sfpu_params_(
                gather_affine<has_weight, has_bias, true>, 0, 0, 0, VectorMode::RC_custom)));
        } else {
            MATH((_llk_math_eltwise_binary_sfpu_params_(
                gather_affine<has_weight, has_bias, false>, 0, 0, 0, VectorMode::RC_custom)));
        }
        tile_regs_commit();
        affine.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_affine);
        tile_regs_release();
        affine.push_back(1);
    }
}

// The normalize SFPU pass of a window of `tiles` (1 .. window) x tiles from slot 0; the stats tile in slot `window`,
// the packed affine tile in slot window + 1, the window's first column tile at bands `ab_band` of it.
template <uint32_t window, bool has_weight, bool has_bias>
ALWI void normalize_window_sfpu_base([[maybe_unused]] const uint32_t tiles, [[maybe_unused]] const uint32_t ab_band) {
    constexpr uint32_t stats = window;
    constexpr uint32_t ab = window + 1;
    if (ab_band != 0) {  // a single tile at an odd column (window 1 with an affine operand: see row_normalize)
        GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            normalize_window<0, 1, stats, ab, 2, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
    } else if (tiles == 1) {
        GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            normalize_window<0, 1, stats, ab, 0, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
    } else if constexpr (window >= 2) {
        if (tiles == 2) {
            GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                normalize_window<0, 2, stats, ab, 0, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
        } else if constexpr (window >= 3) {
            GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                normalize_window<0, 3, stats, ab, 0, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
        }
    }
}

#ifdef ARCH_BLACKHOLE
template <uint32_t window, bool has_weight, bool has_bias>
ALWI void normalize_window_sfpu_lm([[maybe_unused]] const uint32_t tiles, [[maybe_unused]] const uint32_t ab_band) {
    constexpr uint32_t stats = window;
    constexpr uint32_t ab = window + 1;
    if (ab_band != 0) {  // a single tile at an odd column (window 1 with an affine operand: see row_normalize)
        GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            normalize_window_lm<0, 1, stats, ab, 2, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
    } else if (tiles == 1) {
        GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
            normalize_window_lm<0, 1, stats, ab, 0, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
    } else if constexpr (window >= 2) {
        if (tiles == 2) {
            GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                normalize_window_lm<0, 2, stats, ab, 0, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
        } else if constexpr (window >= 3) {
            GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                normalize_window_lm<0, 3, stats, ab, 0, has_weight, has_bias>, 0, 0, 0, VectorMode::RC_custom)));
        }
    }
}
#endif

template <uint32_t window, bool has_weight, bool has_bias>
ALWI void normalize_window_sfpu(const uint32_t tiles, const uint32_t ab_band) {
#ifdef ARCH_BLACKHOLE
    normalize_window_sfpu_lm<window, has_weight, has_bias>(tiles, ab_band);
#else
    normalize_window_sfpu_base<window, has_weight, has_bias>(tiles, ab_band);
#endif
}

// One tile-row of output from its statistics: y = ((x - mean) * rstd) * w + b, `window` output tiles per DEST
// acquisition (the stats tile and one packed affine tile per window) -> cb_output, pushed tile by tile (wrap-safe
// on any ring). Pops the row's input tiles and its stats tile; the packed affine tiles stay (the caller pops them at
// the end of the kernel).
// Tile padding (aten_layer_norm Refinement 3): zeros in the padding of the edge tiles, selected in DEST before the
// pack -- columns from last_tile_columns of the row's last width tile, rows from last_tile_rows of every tile of an
// image's last tile-row (pad_rows). 0 = aligned: compiled out.
// A group of k >= 2 dims (aten_layer_norm Refinement 5; group_width_tiles != 0): the edge tiles are GroupTiles' (every
// matrix row's last tile, every tile of a matrix's last tile-row; pad_rows unused), and weight / bias have the group's
// shape: output tile j takes tile j of cb_weight / cb_bias (resident: the caller waited for the group's tiles), copied
// into the DEST slots behind the stats tile, one output tile per window (normalize_elementwise). No packed affine.
template <
    uint32_t cb_input,
    uint32_t cb_stats,
    uint32_t cb_affine,
    uint32_t cb_output,
    uint32_t window,
    bool has_weight,
    bool has_bias,
    uint32_t last_tile_columns,
    uint32_t last_tile_rows,
    uint32_t group_width_tiles,
    uint32_t group_height_tiles,
    uint32_t cb_weight,
    uint32_t cb_bias,
    typename InputBuffer,
    typename StatsBuffer,
    typename OutputBuffer>
ALWI void row_normalize(
    InputBuffer& input,
    StatsBuffer& stats,
    OutputBuffer& output,
    const uint32_t width_tiles,
    [[maybe_unused]] const bool pad_rows) {
    using Group = GroupTiles<group_width_tiles, group_height_tiles>;
    constexpr bool has_affine = has_weight || has_bias;
    constexpr bool elementwise_affine = Group::matrices && has_affine;  // a tile of w / b per output tile
    constexpr uint32_t affine_slots =
        elementwise_affine ? (has_weight ? 1 : 0) + (has_bias ? 1 : 0) : (has_affine ? 1 : 0);
    static_assert(window >= 1 && window + 1 + affine_slots <= 4, "x tiles + stats + affine in 4 DEST slots");
    static_assert(!has_affine || window <= affine_tiles_per_packed, "a window covers one packed affine tile");
    static_assert(!elementwise_affine || window == 1, "one output tile per window with its own w / b tiles");
    stats.wait_front(1);
    pack_reconfig_data_format(cb_output);
    // The stats tile stays in DEST. Each DEST half gets it once per row (the
    // row's first two windows: one per half), and the packer releases a half without clearing it (the LLK's
    // clear_dest = false: every slot a window reads is rewritten by its copies, so nothing relies on the zeros),
    // except for the row's last two windows, which clear both halves as usual. From the third window on, a window is
    // x copies + the affine copy + the SFPU pass: no srcA reconfig, no copy_init, no stats copy.
#ifdef ARCH_BLACKHOLE
    constexpr bool stats_resident = true;
#else
    constexpr bool stats_resident = false;  // Wormhole's LLK has no release without the clear
#endif
    const uint32_t windows = (width_tiles + window - 1) / window;
    uint32_t window_index = 0;
    for (uint32_t column = 0; column < width_tiles; column += window) {
        const uint32_t left = width_tiles - column;
        const uint32_t tiles = left < window ? left : window;
        tile_regs_acquire();
        const bool load_stats = !stats_resident || window_index < 2;
        const bool keep_dest = stats_resident && window_index + 2 < windows;
        ++window_index;
        if (load_stats) {
#ifndef GLN_EXACT_ABLATE_NORM_OPERANDS
            reconfig_data_format_srca(cb_stats);
            copy_init(cb_stats);
            copy_tile(cb_stats, 0, window);
#endif
            reconfig_data_format_srca(cb_input);
            copy_init(cb_input);
        }
        for (uint32_t k = 0; k < tiles; ++k) {
            copy_tile(cb_input, column + k, k);
        }
        if constexpr (elementwise_affine) {
            constexpr uint32_t weight_slot = window + 1;
            constexpr uint32_t bias_slot = window + 1 + (has_weight ? 1 : 0);
#ifndef GLN_EXACT_ABLATE_NORM_OPERANDS
            // tile `column` of the group's weight / bias: the input's format (plan gate), its unpack-to-DEST tag too
            if constexpr (has_weight) {
                copy_tile(cb_weight, column, weight_slot);
            }
            if constexpr (has_bias) {
                copy_tile(cb_bias, column, bias_slot);
            }
#endif
            GLN_EXACT_NORM_SFPU((_llk_math_eltwise_binary_sfpu_params_(
                normalize_elementwise<0, window, weight_slot, bias_slot, has_weight, has_bias>,
                0,
                0,
                0,
                VectorMode::RC_custom)));
        } else {
#ifndef GLN_EXACT_ABLATE_NORM_OPERANDS
            if constexpr (has_affine) {
                copy_tile(cb_affine, column / affine_tiles_per_packed, window + 1);  // the input's format (plan gate)
            }
#endif
            // The window's bands in the packed affine tile: windows of 2 start at even columns (band 0); a window
            // of 1 at an odd column takes the second pair (band 2). Without an affine operand there are none.
            const uint32_t ab_band = has_affine ? (column % affine_tiles_per_packed) * 2 : 0;
            normalize_window_sfpu<window, has_weight, has_bias>(tiles, ab_band);
        }
        if constexpr (last_tile_columns != 0 || last_tile_rows != 0) {
            for (uint32_t k = 0; k < tiles; ++k) {
                // k = 1: rows of the image's last tile-row (pad_rows), columns of the row's last tile
                const bool edge_rows = Group::matrices ? Group::last_row(column + k) : pad_rows;
                zero_tile_padding<last_tile_rows, last_tile_columns>(
                    k, edge_rows, Group::last_column(column + k, width_tiles));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < tiles; ++k) {
            output.reserve_back(1);
            pack_tile(k, cb_output);
            output.push_back(1);
        }
        if (keep_dest) {
#ifdef ARCH_BLACKHOLE
            PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false /* clear_dest */>()));
#endif
        } else {
            tile_regs_release();
        }
    }
    input.pop_front(width_tiles);
    stats.pop_front(1);
}

}  // namespace gen_layer_norm::exact

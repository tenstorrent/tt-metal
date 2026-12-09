// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// emit_lines / emit_rows — the resident emit_block as ONE block operation (op_design.md → Block Operation Realization,
// emit_block):
//   softmax / safe_softmax:  out = e * bcast(norm)               e from cb_in (exp tiles), norm = 1/sum or f_j
//   log_softmax:             out = (x - bcast(max)) - bcast(ls)  x from cb_in, ls = log sum (x - max first: exact for
//                                                                nearby values, the reference's order)
// per line r of the block (tile t of line r at r * line_stride + t * elem_stride of cb_in, the line's stats at tile r
// of each stats CB). A line is a tile row (dim_kind last), a tile column (second_last) or a tile position (outer); the
// stats are loaded by load_stats_tile<bcast> (stats_tile.hpp): broadcast along rows, down columns, or copied whole.
//
// DEST window: up to `lanes` input tiles in slots 0..lanes-1 and the row's col-broadcast stats tile(s) after them, so
// each stats tile is unpacked once per window (the eltwise_chain emit unpacked it once per tile); ONE SFPU pass with
// compile-time DEST offsets (an immediate SFPLOAD / SFPSTORE per row, the stats row loaded once for all the window's
// tiles) instead of a runtime-indexed SFPU binary op per tile (whose loads the RISC-V assembles row by row).
// Raw-LLK justification (helper-first policy): the chain broadcasts per lane, so a stats tile cannot be shared by a
// lane group, and its SFPU binary elements take runtime DEST indices.
// Output: one reserve / pack / push per tile, so no push straddles the cb_output_tiles ring (its capacity is a
// multiple of the writer batch, not of `lanes`). The caller has waited for the inputs and pops them afterwards.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/stats_tile.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/row_scope_sfpu.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

inline void aten_softmax_emit_init() {}

// DEST[0..N) *= DEST[NORM_REL] (relative to the dispatch base), the norm row loaded once per row.
template <std::uint32_t N, std::uint32_t NORM_REL, int ITERATIONS = 8>
inline void calculate_aten_softmax_scale_rows() {
    constexpr std::uint32_t rows = 32;  // SFPU rows per DEST tile
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat norm = sfpi::dst_reg[NORM_REL * rows];
#pragma GCC unroll 4
        for (std::uint32_t t = 0; t < N; ++t) {
            const sfpi::vFloat e = sfpi::dst_reg[t * rows];
            sfpi::dst_reg[t * rows] = e * norm;
        }
        sfpi::dst_reg++;
    }
}

// DEST[0..N) = (DEST[0..N) - DEST[MAX_REL]) - DEST[LS_REL], the two stats rows loaded once per row.
template <std::uint32_t N, std::uint32_t MAX_REL, std::uint32_t LS_REL, int ITERATIONS = 8>
inline void calculate_aten_softmax_log_rows() {
    constexpr std::uint32_t rows = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat m = sfpi::dst_reg[MAX_REL * rows];
        const sfpi::vFloat ls = sfpi::dst_reg[LS_REL * rows];
#pragma GCC unroll 4
        for (std::uint32_t t = 0; t < N; ++t) {
            const sfpi::vFloat x = sfpi::dst_reg[t * rows];
            sfpi::dst_reg[t * rows] = (x - m) - ls;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

ALWI void aten_softmax_emit_tile_init() {
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(ckernel::sfpu::aten_softmax_emit_init)));
}

// H < 32 (Perf 1, row_scope_sfpu.hpp): only the SFPU vectors of rows 0..H-1.
template <uint32_t N, uint32_t norm_slot, uint32_t H = 32>
ALWI void aten_softmax_scale_tiles() {
    if constexpr (aten_softmax::row_scope::is_full(H)) {
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_aten_softmax_scale_rows, (N, norm_slot, 8), 0, VectorMode::RC)));
    } else {
#ifdef TRISC_MATH
        aten_softmax::row_scope::unary<H>(
            0, []<int IT>() { ckernel::sfpu::calculate_aten_softmax_scale_rows<N, norm_slot, IT>(); });
#endif
    }
}

template <uint32_t N, uint32_t max_slot, uint32_t ls_slot, uint32_t H = 32>
ALWI void aten_softmax_log_tiles() {
    if constexpr (aten_softmax::row_scope::is_full(H)) {
        MATH((SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_aten_softmax_log_rows,
            (N, max_slot, ls_slot, 8),
            0,
            VectorMode::RC)));
    } else {
#ifdef TRISC_MATH
        aten_softmax::row_scope::unary<H>(
            0, []<int IT>() { ckernel::sfpu::calculate_aten_softmax_log_rows<N, max_slot, ls_slot, IT>(); });
#endif
    }
}

namespace aten_softmax {

// Runtime window size n in [1, lanes] -> the compile-time SFPU instantiation (lanes <= 3).
template <uint32_t lanes, class F>
ALWI void dispatch_window(uint32_t n, F&& f) {
    static_assert(lanes >= 1 && lanes <= 3, "aten_softmax: up to 3 tiles per DEST window");
    if (n == lanes) {
        f.template operator()<lanes>();
    } else if constexpr (lanes >= 2) {
        if (n == 1) {
            f.template operator()<1>();
        } else if constexpr (lanes >= 3) {
            f.template operator()<2>();
        }
    }
}

// is_log == false: out = in * bcast(cb_norm). is_log == true: out = (in - bcast(cb_max)) - bcast(cb_norm).
// lanes + (is_log ? 2 : 1) <= 4 (fp32 half-sync DEST). Output tiles in line order (line 0's tiles, then line 1's, ...).
// Row scope (Perf 1, row_scope_sfpu.hpp): line r with rows_padded(r) runs its SFPU pass on rows 0..H-1 only.
template <
    uint32_t cb_in,
    uint32_t cb_max,
    uint32_t cb_norm,
    uint32_t cb_out,
    uint32_t lanes,
    bool is_log,
    BroadcastType bcast,
    uint32_t H = 32,
    class DfbT,
    class RowsPadded = row_scope::NoPaddedRows>
ALWI void emit_lines(
    uint32_t extent,
    uint32_t tiles,
    uint32_t line_stride,
    uint32_t elem_stride,
    DfbT& dfb_out,
    RowsPadded rows_padded = {}) {
    constexpr uint32_t stats = is_log ? 2 : 1;
    static_assert(lanes >= 1 && lanes + stats <= 4, "aten_softmax: emit lanes + stats tiles must fit fp32 DEST");
    constexpr uint32_t max_slot = lanes;                        // log only
    constexpr uint32_t norm_slot = is_log ? lanes + 1 : lanes;  // 1/sum, f_j or log sum
    pack_reconfig_data_format(cb_out);
    for (uint32_t r = 0; r < extent; ++r) {
        const bool padded = rows_padded(r);
        for (uint32_t t0 = 0; t0 < tiles; t0 += lanes) {
            const uint32_t n = (tiles - t0) < lanes ? (tiles - t0) : lanes;
            tile_regs_acquire();
            reconfig_data_format_srca(cb_in);
            copy_init(cb_in);
            for (uint32_t i = 0; i < n; ++i) {
                copy_tile(cb_in, r * line_stride + (t0 + i) * elem_stride, i);
            }
            row_scope::dispatch<H>(padded, [&]<uint32_t HH>() {
                if constexpr (is_log) {
                    load_stats_tile_rows<bcast, cb_max, HH>(r, max_slot);
                }
                load_stats_tile_rows<bcast, cb_norm, HH>(r, norm_slot);
            });
            aten_softmax_emit_tile_init();
            row_scope::dispatch<H>(padded, [&]<uint32_t HH>() {
                dispatch_window<lanes>(n, []<uint32_t N>() {
                    if constexpr (is_log) {
                        aten_softmax_log_tiles<N, max_slot, norm_slot, HH>();
                    } else {
                        aten_softmax_scale_tiles<N, norm_slot, HH>();
                    }
                });
            });
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                dfb_out.reserve_back(1);
                pack_tile(i, cb_out);
                dfb_out.push_back(1);
            }
            tile_regs_release();
        }
    }
}

// emit_rows — dim_kind last: lines are tile rows of `tiles` contiguous tiles, the stats broadcast along rows.
template <
    uint32_t cb_in,
    uint32_t cb_max,
    uint32_t cb_norm,
    uint32_t cb_out,
    uint32_t lanes,
    bool is_log,
    uint32_t H = 32,
    class DfbT,
    class RowsPadded = row_scope::NoPaddedRows>
ALWI void emit_rows(uint32_t extent, uint32_t tiles, DfbT& dfb_out, RowsPadded rows_padded = {}) {
    emit_lines<cb_in, cb_max, cb_norm, cb_out, lanes, is_log, BroadcastType::COL, H>(
        extent, tiles, tiles, 1, dfb_out, rows_padded);
}

}  // namespace aten_softmax

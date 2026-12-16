// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// conv2d, base design, regime TAPS with spans (the host's Geometry::spans_regime; CONV2D_SPANS in the kernels): which
// units are gathered as spans and where a span's K tiles lie in an entry. One definition for the host (the plan rule,
// conv2d_codegen_plan.cpp) and for the cluster's kernels (conv2d_reader.cpp, conv2d_compute.cpp), which must agree on
// every unit.
//
// A span is what one window row reads for a whole tile-row: where the tile-row's 32 positions are consecutive
// positions of one output row (unit stride, no padding, no dilation along the row), window row a of position q is the
// kernel_w input sticks from stick q of the span on, so the 32 positions' window rows are 32 + kernel_w - 1 consecutive
// sticks of one input row. The gather reader copies each of the kernel_h spans once, and the compute kernel unpacks
// the window row's K tiles from it at the stick's pitch: tile row q of K tile j of the window row is the 32 values
// from value 32 j of stick q on. With kernel_w * C_in a multiple of 32 a window row is whole K tiles, which hold
// values (b * C_in + c) of the window row in order: the rows of a weight prepared tap-major without padding.
//
// A tile-row that crosses from one output row to the next (or holds the output's last positions) has no such span:
// its positions are gathered tap by tap, as TAPS gathers them, and multiplied with the weight's padded taps. A unit is
// gathered as spans where all its tile-rows have one (the fused unit's products of a K tile share the weight tile
// across the unit's tile-rows).
//
// In a unit that is not gathered as spans, a tile-row that lies in one output row is gathered as shared runs: the
// padded taps' K tiles need tap (a, b)'s 32 sticks in order with a whole number of 32-value rows before them, and the
// taps of a window row whose b have the same parity read the same sticks an even number of sticks apart. So the taps
// of one parity share one run of sticks, tap b's K tiles starting b - b % 2 sticks into it, where gathering tap by tap
// copies 32 sticks for every tap. The runs lie back to back and end where the taps' blocks end, so the values a tap's
// last K tile reads behind the tap's own (against zero weight) are the next run's, or the entry's slack.

#include <cstdint>

namespace conv2d_spans {

constexpr uint32_t TILE = 32;  // positions of a tile-row, values of a tile's row

// The K tiles of one window row.
constexpr uint32_t row_tiles(uint32_t kernel_w, uint32_t in_c) { return kernel_w * in_c / TILE; }

// The sticks of a span.
constexpr uint32_t span_sticks(uint32_t kernel_w) { return TILE - 1 + kernel_w; }

// From one window row's span to the next in an entry, in L1 rows one tile wide (32 values): the span, up to a whole
// row.
constexpr uint32_t span_rows(uint32_t kernel_w, uint32_t in_c) {
    return (span_sticks(kernel_w) * in_c + TILE - 1) / TILE;
}

// Whether a regime can have spans at all: a window row is whole K tiles and a stick is whole face rows of 16 values.
constexpr bool window_rows_are_tiles(uint32_t kernel_w, uint32_t in_c) {
    return in_c % (TILE / 2) == 0 && (kernel_w * in_c) % TILE == 0;
}

// The first tile-row of the unit thread `thread` of `threads` takes in round `round`, as the gather reader gathers it:
// a thread without a unit in the last round takes the round's first unit again.
constexpr uint32_t unit_first_tile_row(
    uint32_t round, uint32_t thread, uint32_t threads, uint32_t unit_tile_rows, uint32_t m_tiles) {
    const uint32_t unit = round * threads + thread;
    return (unit * unit_tile_rows >= m_tiles ? round * threads : unit) * unit_tile_rows;
}

// The output column of tile-row `row`'s first position.
constexpr uint32_t tile_row_column(uint32_t row, uint32_t out_w) { return row * TILE % out_w; }

// The output column `step` columns (fewer than out_w) after `column`: a later tile-row's column from an earlier one's
// without a division, which a kernel that classes every unit would otherwise run for each of them.
constexpr uint32_t column_after(uint32_t column, uint32_t step, uint32_t out_w) {
    const uint32_t next = column + step;
    return next >= out_w ? next - out_w : next;
}

// Whether tile-row `row`, whose first position is at output column `column`, is 32 consecutive positions of one
// output row.
constexpr bool tile_row_in_output_row(uint32_t row, uint32_t column, uint32_t positions, uint32_t out_w) {
    return row * TILE + TILE <= positions && column + TILE <= out_w;
}

constexpr bool tile_row_in_output_row(uint32_t row, uint32_t positions, uint32_t out_w) {
    return tile_row_in_output_row(row, tile_row_column(row, out_w), positions, out_w);
}

// Whether the unit of `unit_tile_rows` tile-rows from `first_tile_row` on is gathered as spans: each of its tile-rows
// (a tile-row past the output's last is the last one again) is 32 consecutive positions of one output row.
constexpr bool unit_as_spans(
    uint32_t first_tile_row, uint32_t unit_tile_rows, uint32_t m_tiles, uint32_t positions, uint32_t out_w) {
    for (uint32_t i = 0; i < unit_tile_rows; ++i) {
        const uint32_t row = first_tile_row + i < m_tiles ? first_tile_row + i : m_tiles - 1;
        if (!tile_row_in_output_row(row, positions, out_w)) {
            return false;
        }
    }
    return true;
}

// Shared runs. The parities of b that a window row's taps have.
constexpr uint32_t shared_runs(uint32_t kernel_w) { return kernel_w < 2 ? kernel_w : 2; }

// The sticks of the run that the taps of parity `parity` share: the 32 positions' sticks of the first of them, and two
// more for each further one.
constexpr uint32_t shared_run_sticks(uint32_t kernel_w, uint32_t parity) {
    return TILE + 2 * ((kernel_w - 1 - parity) / 2);
}

// The sticks of one window row's runs.
constexpr uint32_t shared_row_sticks(uint32_t kernel_w) {
    uint32_t sticks = 0;
    for (uint32_t parity = 0; parity < shared_runs(kernel_w); ++parity) {
        sticks += shared_run_sticks(kernel_w, parity);
    }
    return sticks;
}

// Where window row a's run of parity `parity` starts in an entry, in sticks: the window rows' runs end with the
// taps' blocks of 32 sticks.
constexpr uint32_t shared_run_first_stick(uint32_t kernel_h, uint32_t kernel_w, uint32_t a, uint32_t parity) {
    return kernel_h * kernel_w * TILE - (kernel_h - a) * shared_row_sticks(kernel_w) +
           (parity != 0 ? shared_run_sticks(kernel_w, 0) : 0);
}

// Where tap (a, b)'s 32 sticks start in an entry gathered as shared runs, in sticks. Every term is even, so with a
// stick of a multiple of 16 values it is whole rows of 32 values.
constexpr uint32_t shared_tap_first_stick(uint32_t kernel_h, uint32_t kernel_w, uint32_t a, uint32_t b) {
    return shared_run_first_stick(kernel_h, kernel_w, a, b % 2) + (b - b % 2);
}

}  // namespace conv2d_spans

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// conv2d, base design, regime TAPS with spans (the host's Geometry::spans_regime; CONV2D_SPANS in the kernels): which
// units are read as spans and where a span's K tiles lie in the cluster's band. One definition for the host (the plan
// rule, conv2d_codegen_plan.cpp) and for the cluster's kernels (conv2d_reader.cpp, conv2d_compute.cpp,
// conv2d_writer.cpp), which must agree on every unit.
//
// A span is what one window row reads for a whole tile-row: where the tile-row's 32 positions are consecutive
// positions of one output row (unit stride, no padding, no dilation along the row), window row a of position q is the
// kernel_w input sticks from stick q of the span on, so the 32 positions' window rows are 32 + kernel_w - 1 consecutive
// sticks of one input row. Nothing copies a span: the cluster's band holds the input rows its tile-rows read, and the
// compute kernel unpacks the window row's K tiles where the span lies in it, at the stick's pitch: tile row q of K
// tile j of the window row is the 32 values from value 32 j of stick q on. With kernel_w * C_in a multiple of 32 a
// window row is whole K tiles, which hold values (b * C_in + c) of the window row in order: the rows of a weight
// prepared tap-major without padding. The unpack addresses L1 rows of 32 values, so a span must start on one: the
// band's input rows lie a whole number of them apart (band_stick), and every tile-row's first output column is one
// (the host takes spans only then).
//
// A tile-row that crosses from one output row to the next (or holds the output's last positions) has no such span:
// its positions are gathered tap by tap, as TAPS gathers them, and multiplied with the weight's padded taps. A unit is
// read as spans where all its tile-rows have one (the fused unit's products of a K tile share the weight tile across
// the unit's tile-rows). A cluster's tile-rows are dealt to its threads in runs, and a run's tile-rows are paired by
// kind (Run below), so most tile-rows with a span meet another one in their unit. A NEO takes its run's units as
// spans first and the others, which its gather reader thread gathers meanwhile, after them, each kind in the run's
// order: the fused unit is set up for one source of window tiles at a time, the band or the gathered ring.
//
// In a unit that is not read as spans, a tile-row that lies in one output row is gathered as shared runs: the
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

// Whether a regime can have spans at all: a window row is whole K tiles and a stick is whole face rows of 16 values.
constexpr bool window_rows_are_tiles(uint32_t kernel_w, uint32_t in_c) {
    return in_c % (TILE / 2) == 0 && (kernel_w * in_c) % TILE == 0;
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

// A run: the consecutive tile-rows one thread takes (a gather reader thread and the NEO it feeds). Its units are pairs
// of tile-rows of one kind, taken in the order in which the pairs complete as the run is walked: two tile-rows that
// each lie in one output row (a unit read as spans), or two that do not. So the tile-rows that cross to the next
// output row meet in units of their own instead of each taking a tile-row with a span into a unit over the padded
// taps. What is left at the run's end is one unit: a tile-row of each kind, or a single tile-row taken twice.
struct Run {
    uint32_t next = 0, end = 0;  // the tile-rows not yet walked
    uint32_t column = 0;         // the output column of tile-row `next`'s first position
    uint32_t held[2] = {0, 0};   // the tile-row of each kind that waits for its partner ([1]: in one output row)
    bool holds[2] = {false, false};
};

// A unit: its two tile-rows, and whether each lies in one output row.
struct Unit {
    uint32_t row[2] = {0, 0};
    bool in_output_row[2] = {false, false};
};

// Whether a unit is read as spans: each of its tile-rows lies in one output row.
constexpr bool unit_as_spans(const Unit& unit) { return unit.in_output_row[0] && unit.in_output_row[1]; }

// The band (cb_band) is laid out by thread: a thread's rows are the input rows its run's tile-rows read, and row i of
// thread t's rows lies in the band's row i * threads + t (a round of the band: one row of each thread). So the rows
// every thread's first units read come first in the ring, which is staged and pushed round by round, and a thread's
// consecutive input rows lie a fixed number of band rows apart. An input row that two threads' runs read is in the
// band once for each.

// Where stick `column` of the band's row `row` lies in the band, in sticks: the rows are band_row_sticks apart.
constexpr uint32_t band_stick(uint32_t row, uint32_t column, uint32_t band_row_sticks) {
    return row * band_row_sticks + column;
}

// The band's row that holds row `own_row` of thread `thread`'s rows.
constexpr uint32_t band_row(uint32_t own_row, uint32_t thread, uint32_t threads) { return own_row * threads + thread; }

// The input row (counted over the whole input, image after image) that window row 0 of output position `position`
// reads: no padding above the image.
constexpr uint32_t position_input_row(
    uint32_t position, uint32_t out_h, uint32_t out_w, uint32_t in_h, uint32_t stride_h) {
    const uint32_t image_positions = out_h * out_w;
    return position / image_positions * in_h + position % image_positions / out_w * stride_h;
}

// Consecutive input rows.
struct InputRows {
    uint32_t first = 0, count = 0;
};

// The input rows that the run of `rows` tile-rows from `first` on reads: from window row 0 of its first position
// through the last window row (reach = dil_h * (kernel_h - 1) rows further) of the last position the output has.
constexpr InputRows run_input_rows(
    uint32_t first,
    uint32_t rows,
    uint32_t positions,
    uint32_t out_h,
    uint32_t out_w,
    uint32_t in_h,
    uint32_t stride_h,
    uint32_t reach) {
    InputRows input;
    const uint32_t end = (first + rows) * TILE < positions ? (first + rows) * TILE : positions;
    if (rows != 0 && first * TILE < end) {
        input.first = position_input_row(first * TILE, out_h, out_w, in_h, stride_h);
        input.count = position_input_row(end - 1, out_h, out_w, in_h, stride_h) + reach + 1 - input.first;
    }
    return input;
}

// The tiles of a round of the band. Whole tiles (the host's Geometry::band_row_sticks makes it so): the ring is
// pushed and waited for in rounds.
constexpr bool band_rounds_are_tiles(uint32_t threads, uint32_t band_row_sticks, uint32_t in_c) {
    return threads * band_row_sticks * in_c % (TILE * TILE) == 0;
}
constexpr uint32_t band_round_tiles(uint32_t threads, uint32_t band_row_sticks, uint32_t in_c) {
    return threads * band_row_sticks * in_c / (TILE * TILE);
}

// The run of `rows` tile-rows from `first` on.
constexpr Run run_of(uint32_t first, uint32_t rows, uint32_t out_w) {
    Run run;
    run.next = first;
    run.end = first + rows;
    run.column = tile_row_column(first, out_w);
    return run;
}

// The units of a run of `rows` tile-rows.
constexpr uint32_t run_units(uint32_t rows) { return (rows + 1) / 2; }

// The run's next unit (run_units of them; no division: a kernel calls this for every unit).
constexpr Unit next_unit(Run& run, uint32_t positions, uint32_t out_w) {
    Unit unit;
    while (run.next != run.end) {
        const uint32_t row = run.next++;
        const bool in_row = tile_row_in_output_row(row, run.column, positions, out_w);
        run.column = column_after(run.column, TILE % out_w, out_w);
        if (run.holds[in_row]) {
            run.holds[in_row] = false;
            unit.row[0] = run.held[in_row];
            unit.row[1] = row;
            unit.in_output_row[0] = unit.in_output_row[1] = in_row;
            return unit;
        }
        run.held[in_row] = row;
        run.holds[in_row] = true;
    }
    // The run's end: the tile-rows still held, the one in an output row second (a single one twice).
    const uint32_t first = run.holds[0] ? 0 : 1;
    const uint32_t second = run.holds[1] ? 1 : 0;
    unit.row[0] = run.held[first];
    unit.row[1] = run.held[second];
    unit.in_output_row[0] = first == 1;
    unit.in_output_row[1] = second == 1;
    run.holds[0] = run.holds[1] = false;
    return unit;
}

// A thread's run in a cluster whose tile-rows start at `cluster_first`, `cluster_rows` of them: thread t takes
// tile-rows [t * thread_rows, (t + 1) * thread_rows) of the cluster, as far as the cluster has them.
constexpr uint32_t thread_run_rows(uint32_t thread, uint32_t thread_rows, uint32_t cluster_rows) {
    const uint32_t first = thread * thread_rows;
    const uint32_t left = cluster_rows > first ? cluster_rows - first : 0;
    return left < thread_rows ? left : thread_rows;
}

// The tile-rows of the cluster that computes `rounds` rounds of `threads` units of `unit_tile_rows` tile-rows from
// round `round_start` on: those the output has.
constexpr uint32_t cluster_tile_rows(
    uint32_t round_start, uint32_t rounds, uint32_t threads, uint32_t unit_tile_rows, uint32_t m_tiles) {
    const uint32_t first = round_start * threads * unit_tile_rows;
    const uint32_t left = m_tiles > first ? m_tiles - first : 0;
    const uint32_t rows = rounds * threads * unit_tile_rows;
    return left < rows ? left : rows;
}

// The rounds of the band of the cluster whose tile-rows start at `cluster_first`, `cluster_rows` of them: the most
// input rows that the run of one of its `threads` threads reads.
constexpr uint32_t band_rounds(
    uint32_t cluster_first,
    uint32_t cluster_rows,
    uint32_t threads,
    uint32_t thread_rows,
    uint32_t positions,
    uint32_t out_h,
    uint32_t out_w,
    uint32_t in_h,
    uint32_t stride_h,
    uint32_t reach) {
    uint32_t rounds = 0;
    for (uint32_t t = 0; t < threads; ++t) {
        const uint32_t count = run_input_rows(
                                   cluster_first + t * thread_rows,
                                   thread_run_rows(t, thread_rows, cluster_rows),
                                   positions,
                                   out_h,
                                   out_w,
                                   in_h,
                                   stride_h,
                                   reach)
                                   .count;
        rounds = count > rounds ? count : rounds;
    }
    return rounds;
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

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm, lanes path (Refinement 4): reader kernel. One source for every core (aten_group_norm_lanes.py).
//
// Runtime args: unit_first, unit_count (the core's units), stats_x / stats_y (core 0: the statistics inbox).
//
// Schedule:
//   0. the weight / bias face rows of every channel (one aligned 64-byte read per 16 channels)
//   per unit:
//   1. resident: load the unit's tiles into cb_x (all of its pages are taken: the unit starts at the ring's base);
//      streamed (ROWS / COLS): read each group's pivot element (one aligned 64-byte read), the tiles come later,
//      window by window, through the cb_x ring (pass 1 behind the pivot tables, pass 2 behind the tables)
//   2. a float32 pivot table per moment window, from the resident tiles (a group's pivot is its first element,
//      so x - p is exact and a constant group gives d = 0): ROWS per row (column 0), COLS per column (row 0),
//      GRID per sample row of each group (column 0)
//   3. ROWS / COLS: take each window's partial tiles (row sums in column 0 / column sums in row 0), sum them per
//      group in float64, solve (e = S1 / L, var = max(S2 / L - e^2, 0), rstd = 1 / sqrt(var + eps): NaN when
//      var + eps < 0, mean = p + e), send the unit's (mean, rstd) records to core 0, and write the three
//      coefficient tables (mean, a = rstd * w as a float32 product, b) per window
//      GRID: the weight / bias tables per tile column (the statistics are solved by compute)
//
// Raw dataflow by design: page reads through a TensorAccessor, element copies into table tiles (32 values each),
// and 16-byte statistics records with a semaphore (no kernel_lib helper describes these). The solve runs in
// software float on this RISC (a handful of operations per group, off the tile path).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"

namespace {
constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr bool rows_mode = mode == 0;
constexpr bool cols_mode = mode == 1;
constexpr bool grid_mode = mode == 2;
constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
constexpr uint32_t cb_pivots = get_named_compile_time_arg_val("cb_pivots");
constexpr uint32_t cb_partials = get_named_compile_time_arg_val("cb_partials");
constexpr uint32_t cb_coefs = get_named_compile_time_arg_val("cb_coefs");
constexpr uint32_t cb_stage = get_named_compile_time_arg_val("cb_stage");
constexpr uint32_t cb_stats_inbox = get_named_compile_time_arg_val("cb_stats_inbox");
constexpr uint32_t sem_stats = get_named_compile_time_arg_val("sem_stats");
constexpr uint32_t n_samples = get_named_compile_time_arg_val("n_samples");
constexpr uint32_t channels = get_named_compile_time_arg_val("channels");
constexpr uint32_t num_groups = get_named_compile_time_arg_val("num_groups");
constexpr uint32_t group_channels = get_named_compile_time_arg_val("group_channels");
constexpr uint32_t group_elems = get_named_compile_time_arg_val("group_elems");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t col_tiles = get_named_compile_time_arg_val("col_tiles");
constexpr uint32_t block_rows = get_named_compile_time_arg_val("block_rows");
constexpr uint32_t units_per_mat = get_named_compile_time_arg_val("units_per_mat");
constexpr uint32_t unit_tiles = get_named_compile_time_arg_val("unit_tiles");
constexpr bool streamed = get_named_compile_time_arg_val("streamed") != 0;
constexpr uint32_t coefs_per_window = get_named_compile_time_arg_val("coefs_per_window");
static_assert(coefs_per_window == 3, "ROWS / COLS tables: mean, rstd * w, b");
constexpr uint32_t unit_groups = get_named_compile_time_arg_val("unit_groups");
constexpr uint32_t wb_rows = get_named_compile_time_arg_val("wb_rows");
constexpr bool has_weight = get_named_compile_time_arg_val("has_weight") != 0;
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr bool write_stats = get_named_compile_time_arg_val("write_stats") != 0;
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
constexpr uint32_t elem_bytes = get_named_compile_time_arg_val("elem_bytes");
constexpr uint32_t load_batch_tiles = get_named_compile_time_arg_val("load_batch_tiles");
constexpr uint32_t row_read_bytes = get_named_compile_time_arg_val("row_read_bytes");
constexpr uint32_t slot_bytes = get_named_compile_time_arg_val("slot_bytes");
constexpr uint32_t seg_words = get_named_compile_time_arg_val("seg_words");

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t FP32_TILE_WORDS = 1024;  // words of one float32 table / partial page
constexpr uint32_t ONE_BITS = 0x3F800000u;
constexpr uint32_t INF_BITS = 0x7F800000u;
constexpr uint32_t NAN_BITS = 0x7FC00000u;
// Words of a statistics record: [pivot, e, rstd, mean] (the writer's REC_RSTD / REC_MEAN).
constexpr uint32_t REC_P = 0;
constexpr uint32_t REC_E = 1;
constexpr uint32_t REC_RSTD = 2;
constexpr uint32_t REC_MEAN = 3;
static_assert(slot_bytes == seg_words * sizeof(uint32_t), "a record is one 16-byte slot");

union FloatBits {
    uint32_t u;
    float f;
};
FORCE_INLINE float as_float(uint32_t u) {
    FloatBits b;
    b.u = u;
    return b.f;
}
FORCE_INLINE uint32_t as_bits(float f) {
    FloatBits b;
    b.f = f;
    return b.u;
}

// Element (r, c) of a 32 x 32 tile at `tile_addr` in x's dtype, as float32 bits.
FORCE_INLINE uint32_t tile_element_bits(uint32_t tile_addr, uint32_t r, uint32_t c) {
    const uint32_t index = ((r / FACE_DIM) * 2 + c / FACE_DIM) * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM + c % FACE_DIM;
    if constexpr (elem_bytes == 4) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr)[index];
    } else {
        return uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_addr)[index]) << 16;
    }
}

// Word of a float32 table tile holding row r's value for a COL broadcast (column 0) / column c's for a ROW one
// (row 0).
FORCE_INLINE uint32_t col_table_word(uint32_t r) { return (r / FACE_DIM) * 2 * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM; }
FORCE_INLINE uint32_t row_table_word(uint32_t c) { return (c / FACE_DIM) * FACE_ELEMS + c % FACE_DIM; }

// 1 / sqrt(a): NaN for a < 0 (or NaN), +inf for 0; three float64 Newton steps from the float bit-trick estimate.
float rsqrt_of(double a) {
    if (!(a > 0.0)) {
        return as_float(a == 0.0 ? INF_BITS : NAN_BITS);
    }
    const uint32_t guess = 0x5F375A86u - (as_bits(static_cast<float>(a)) >> 1);
    double y = as_float(guess);
    const double half_a = 0.5 * a;
    for (uint32_t i = 0; i < 3; ++i) {
        y = y * (1.5 - half_a * y * y);
    }
    return static_cast<float>(y);
}

struct Unit {
    uint32_t mat;    // matrix (ROWS / COLS: the sample)
    uint32_t row0;   // first tile row of the unit in its matrix
    uint32_t nrows;  // tile rows of the unit
    uint32_t first;  // first tile of the unit in x's flat tile order
    uint32_t count;  // tiles of the unit
    uint32_t g_lo;   // groups [g_lo, g_hi) of the matrix the unit holds (GRID: every group)
    uint32_t g_hi;
};
Unit unit_of(uint32_t u) {
    Unit unit{};
    if constexpr (rows_mode) {
        unit.mat = u / units_per_mat;
        unit.row0 = (u % units_per_mat) * block_rows;
        unit.nrows = row_tiles - unit.row0 < block_rows ? row_tiles - unit.row0 : block_rows;
        const uint32_t ch_lo = unit.row0 * TILE_DIM;
        const uint32_t ch_end =
            (unit.row0 + unit.nrows) * TILE_DIM < channels ? (unit.row0 + unit.nrows) * TILE_DIM : channels;
        unit.g_lo = ch_lo / group_channels;
        unit.g_hi = (ch_end + group_channels - 1) / group_channels;
    } else if constexpr (cols_mode) {
        unit.mat = u;
        unit.row0 = 0;
        unit.nrows = row_tiles;
        unit.g_lo = 0;
        unit.g_hi = num_groups;
    } else {
        unit.mat = 0;
        unit.row0 = u;
        unit.nrows = 1;
        unit.g_lo = 0;
        unit.g_hi = num_groups;
    }
    unit.first = (unit.mat * row_tiles + unit.row0) * col_tiles;
    unit.count = unit.nrows * col_tiles;
    return unit;
}
}  // namespace

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    namespace args = ::aten_group_norm::lanes;
    const uint32_t x_addr = get_common_arg_val<uint32_t>(args::reader_common::X_ADDR);
    [[maybe_unused]] const uint32_t w_addr = get_common_arg_val<uint32_t>(args::reader_common::WEIGHT_ADDR);
    [[maybe_unused]] const uint32_t b_addr = get_common_arg_val<uint32_t>(args::reader_common::BIAS_ADDR);
    [[maybe_unused]] const uint32_t stats_x = get_common_arg_val<uint32_t>(args::reader_common::STATS_X);
    [[maybe_unused]] const uint32_t stats_y = get_common_arg_val<uint32_t>(args::reader_common::STATS_Y);
    const uint32_t unit_first = get_arg_val<uint32_t>(args::reader_rt::UNIT_FIRST);
    const uint32_t unit_count = get_arg_val<uint32_t>(args::reader_rt::UNIT_COUNT);

    Noc noc;
    const auto x_accessor = TensorAccessor(x_args, x_addr);
    const uint32_t tile_bytes = CircularBuffer(cb_x).get_tile_size();

    // Scratch (never pushed): [weight row][bias row] per 16 channels, then float64 sums per group, then records.
    const uint32_t stage_base = CircularBuffer(cb_stage).get_write_ptr();
    const uint32_t sums_base = stage_base + wb_rows * 2 * row_read_bytes;
    const uint32_t records_base = sums_base + unit_groups * 2 * sizeof(double);
    [[maybe_unused]] const uint32_t pivot_rows_base = records_base + unit_groups * slot_bytes;  // streamed only
    auto* sums = reinterpret_cast<double*>(sums_base);
    auto record = [&](uint32_t gi) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(records_base + gi * slot_bytes);
    };

    // ---------------- 0. weight / bias face rows ----------------
    if constexpr (has_weight || has_bias) {
        [[maybe_unused]] const auto w_accessor = TensorAccessor(w_args, w_addr);
        [[maybe_unused]] const auto b_accessor = TensorAccessor(b_args, b_addr);
        for (uint32_t r = 0; r < wb_rows; ++r) {
            const uint32_t c = r * FACE_DIM;
            // The face row of channels c..c+15: row 0 of face (c % 32) / 16 of tile c / 32 of the (C,) TILE tensor.
            const uint32_t offset = ((c % TILE_DIM) / FACE_DIM) * FACE_ELEMS * elem_bytes;
            const uint32_t dst = stage_base + r * 2 * row_read_bytes;
            if constexpr (has_weight) {
                noc_async_read(w_accessor.get_noc_addr(c / TILE_DIM, offset), dst, row_read_bytes);
            }
            if constexpr (has_bias) {
                noc_async_read(b_accessor.get_noc_addr(c / TILE_DIM, offset), dst + row_read_bytes, row_read_bytes);
            }
        }
    }
    auto weight_bits = [&](uint32_t c) -> uint32_t {
        if constexpr (has_weight) {
            const uint32_t row = stage_base + (c / FACE_DIM) * 2 * row_read_bytes;
            if constexpr (elem_bytes == 4) {
                return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row)[c % FACE_DIM];
            } else {
                return uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row)[c % FACE_DIM]) << 16;
            }
        } else {
            return ONE_BITS;
        }
    };
    auto bias_bits = [&](uint32_t c) -> uint32_t {
        if constexpr (has_bias) {
            const uint32_t row = stage_base + (c / FACE_DIM) * 2 * row_read_bytes + row_read_bytes;
            if constexpr (elem_bytes == 4) {
                return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row)[c % FACE_DIM];
            } else {
                return uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row)[c % FACE_DIM]) << 16;
            }
        } else {
            return 0u;
        }
    };

    CircularBuffer x_tiles(cb_x);
    CircularBuffer pivots(cb_pivots);
    CircularBuffer coefs(cb_coefs);
    for (uint32_t u = unit_first; u < unit_first + unit_count; ++u) {
        const Unit unit = unit_of(u);

        // A group's pivot: its first element (ROWS: channel row g * C/G, column 0 of the unit's tile row; COLS:
        // column g * C/G of the sample's first row; GRID: column g * C/G of each sample row), as (local tile, r, c).
        auto pivot_site = [&](uint32_t g, uint32_t& t, uint32_t& r, uint32_t& c) {
            const uint32_t c0 = g * group_channels;
            if constexpr (rows_mode) {
                t = (c0 / TILE_DIM - unit.row0) * col_tiles;
                r = c0 % TILE_DIM;
                c = 0;
            } else {
                t = c0 / TILE_DIM;
                r = 0;
                c = c0 % TILE_DIM;
            }
        };
        // The window's tiles (ROWS: tile row w of the unit; COLS: tile column w), as local tile indices.
        const uint32_t windows = rows_mode ? unit.nrows : (cols_mode ? col_tiles : num_groups);
        const uint32_t window_tiles = rows_mode ? col_tiles : unit.nrows;
        auto window_tile = [&](uint32_t w, uint32_t s) { return rows_mode ? w * col_tiles + s : s * col_tiles + w; };

        // ---------------- 1. the unit's tiles (resident) or its pivot elements (streamed) ----------------
        uint32_t x_base = 0;
        if constexpr (!streamed) {
            x_tiles.reserve_back(unit_tiles);
            x_base = x_tiles.get_write_ptr();
            for (uint32_t done = 0; done < unit.count; done += load_batch_tiles) {
                const uint32_t batch = unit.count - done < load_batch_tiles ? unit.count - done : load_batch_tiles;
                for (uint32_t i = 0; i < batch; ++i) {
                    noc_async_read(
                        x_accessor.get_noc_addr(unit.first + done + i), x_base + (done + i) * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
            }
            x_tiles.push_back(unit_tiles);
        } else {
            // One aligned 64-byte read around each group's first element.
            for (uint32_t gi = 0; gi < unit.g_hi - unit.g_lo; ++gi) {
                uint32_t t, r, c;
                pivot_site(unit.g_lo + gi, t, r, c);
                const uint32_t offset =
                    (((r / FACE_DIM) * 2 + c / FACE_DIM) * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM + c % FACE_DIM) *
                    elem_bytes;
                noc_async_read(
                    x_accessor.get_noc_addr(unit.first + t, offset & ~(row_read_bytes - 1)),
                    pivot_rows_base + gi * row_read_bytes,
                    row_read_bytes);
            }
            noc_async_read_barrier();
            for (uint32_t gi = 0; gi < unit.g_hi - unit.g_lo; ++gi) {
                uint32_t t, r, c;
                pivot_site(unit.g_lo + gi, t, r, c);
                const uint32_t offset =
                    (((r / FACE_DIM) * 2 + c / FACE_DIM) * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM + c % FACE_DIM) *
                    elem_bytes;
                const uint32_t addr = pivot_rows_base + gi * row_read_bytes + (offset & (row_read_bytes - 1));
                record(gi)[REC_P] = elem_bytes == 4
                                        ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr)[0]
                                        : uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)[0]) << 16;
            }
        }
        // Element (r, c) of the unit's local tile t, as float32 bits (resident).
        auto x_bits = [&](uint32_t t, uint32_t r, uint32_t c) {
            return tile_element_bits(x_base + t * tile_bytes, r, c);
        };
        // Streamed: window w's tiles through the cb_x ring, one page pushed at a time (the pointer wraps exactly at
        // the ring's end), LOAD_BATCH tiles per barrier.
        auto stream_window = [&](uint32_t w) {
            const uint32_t ring_limit = get_local_cb_interface(cb_x).fifo_limit;
            const uint32_t ring_bytes = get_local_cb_interface(cb_x).fifo_size;
            for (uint32_t done = 0; done < window_tiles; done += load_batch_tiles) {
                const uint32_t batch = window_tiles - done < load_batch_tiles ? window_tiles - done : load_batch_tiles;
                x_tiles.reserve_back(batch);
                uint32_t dst = x_tiles.get_write_ptr();
                for (uint32_t i = 0; i < batch; ++i) {
                    if (dst >= ring_limit) {
                        dst -= ring_bytes;
                    }
                    noc_async_read(x_accessor.get_noc_addr(unit.first + window_tile(w, done + i)), dst, tile_bytes);
                    dst += tile_bytes;
                }
                noc_async_read_barrier();
                for (uint32_t i = 0; i < batch; ++i) {
                    x_tiles.push_back(1);
                }
            }
        };

        // ---------------- 2. pivot tables ----------------
        auto group_pivot_bits = [&](uint32_t g) -> uint32_t {
            if constexpr (streamed) {
                return record(g - unit.g_lo)[REC_P];
            } else {
                uint32_t t, r, c;
                pivot_site(g, t, r, c);
                return x_bits(t, r, c);
            }
        };
        auto push_pivot_table = [&](uint32_t w) {
            pivots.reserve_back(1);
            auto* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pivots.get_write_ptr());
            for (uint32_t k = 0; k < TILE_DIM; ++k) {
                if constexpr (rows_mode) {
                    const uint32_t ch = (unit.row0 + w) * TILE_DIM + k;
                    table[col_table_word(k)] = ch < channels ? group_pivot_bits(ch / group_channels) : 0u;
                } else if constexpr (cols_mode) {
                    const uint32_t ch = w * TILE_DIM + k;
                    table[row_table_word(k)] = ch < channels ? group_pivot_bits(ch / group_channels) : 0u;
                } else {
                    const uint32_t c0 = w * group_channels;
                    const bool valid = unit.row0 * TILE_DIM + k < n_samples;
                    table[col_table_word(k)] = valid ? x_bits(c0 / TILE_DIM, k, c0 % TILE_DIM) : 0u;
                }
            }
            pivots.push_back(1);
        };

        if constexpr (grid_mode) {
            for (uint32_t g = 0; g < num_groups; ++g) {
                push_pivot_table(g);
            }
            // The normalize's per-column weight / bias tables, in its tile order.
            for (uint32_t j = 0; j < col_tiles; ++j) {
                coefs.reserve_back(2);
                auto* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefs.get_write_ptr());
                auto* bt = wt + FP32_TILE_WORDS;  // the second float32 page
                for (uint32_t k = 0; k < TILE_DIM; ++k) {
                    const uint32_t ch = j * TILE_DIM + k;
                    wt[row_table_word(k)] = ch < channels ? weight_bits(ch) : 0u;
                    bt[row_table_word(k)] = ch < channels ? bias_bits(ch) : 0u;
                }
                coefs.push_back(2);
            }
            continue;
        }

        // ---------------- 3. ROWS / COLS: partials, solve, tables ----------------
        const uint32_t ngroups = unit.g_hi - unit.g_lo;
        for (uint32_t gi = 0; gi < 2 * ngroups; ++gi) {
            sums[gi] = 0.0;
        }
        CircularBuffer partials(cb_partials);
        push_pivot_table(0);
        for (uint32_t w = 0; w < windows; ++w) {
            if constexpr (streamed) {
                stream_window(w);  // pass 1
            }
            if (w + 1 < windows) {
                push_pivot_table(w + 1);
            }
            partials.wait_front(2);
            auto* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(partials.get_read_ptr());
            auto* s2 = s1 + FP32_TILE_WORDS;  // the second float32 page
            for (uint32_t k = 0; k < TILE_DIM; ++k) {
                const uint32_t ch = rows_mode ? (unit.row0 + w) * TILE_DIM + k : w * TILE_DIM + k;
                if (ch >= channels) {
                    break;
                }
                const uint32_t word = rows_mode ? col_table_word(k) : row_table_word(k);
                const uint32_t gi = ch / group_channels - unit.g_lo;
                sums[2 * gi] += as_float(s1[word]);
                sums[2 * gi + 1] += as_float(s2[word]);
            }
            partials.pop_front(2);
        }

        const double group_size = static_cast<double>(group_elems);
        const double eps = static_cast<double>(as_float(eps_bits));
        for (uint32_t gi = 0; gi < ngroups; ++gi) {
            const double e = sums[2 * gi] / group_size;
            double var = sums[2 * gi + 1] / group_size - e * e;
            if (var < 0.0) {
                var = 0.0;
            }
            const uint32_t p_bits = group_pivot_bits(unit.g_lo + gi);
            auto* rec = record(gi);
            rec[REC_P] = p_bits;
            rec[REC_E] = as_bits(static_cast<float>(e));
            rec[REC_RSTD] = as_bits(rsqrt_of(var + eps));
            rec[REC_MEAN] = as_bits(static_cast<float>(static_cast<double>(as_float(p_bits)) + e));
        }
        if constexpr (write_stats) {
            const uint32_t inbox = CircularBuffer(cb_stats_inbox).get_write_ptr();
            noc_async_write(
                records_base,
                get_noc_addr(stats_x, stats_y, inbox + (unit.mat * num_groups + unit.g_lo) * slot_bytes),
                ngroups * slot_bytes);
            noc_async_write_barrier();
            Semaphore<> arrived(sem_stats);
            arrived.up(noc, stats_x, stats_y, ngroups);
            noc_async_atomic_barrier();
        }

        // The normalize tables of each window: mean, a = rstd * w (float32 product, as the SFPU would form it), b of
        // its rows (ROWS) / columns (COLS).
        for (uint32_t w = 0; w < windows; ++w) {
            coefs.reserve_back(coefs_per_window);
            auto* mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coefs.get_write_ptr());
            auto* at = mt + FP32_TILE_WORDS;
            auto* bt = mt + 2 * FP32_TILE_WORDS;
            for (uint32_t k = 0; k < TILE_DIM; ++k) {
                const uint32_t ch = rows_mode ? (unit.row0 + w) * TILE_DIM + k : w * TILE_DIM + k;
                const uint32_t word = rows_mode ? col_table_word(k) : row_table_word(k);
                if (ch < channels) {
                    auto* rec = record(ch / group_channels - unit.g_lo);
                    mt[word] = rec[REC_MEAN];
                    at[word] =
                        has_weight ? as_bits(as_float(rec[REC_RSTD]) * as_float(weight_bits(ch))) : rec[REC_RSTD];
                    bt[word] = bias_bits(ch);
                } else {
                    mt[word] = 0u;
                    at[word] = 0u;
                    bt[word] = 0u;
                }
            }
            coefs.push_back(coefs_per_window);
            if constexpr (streamed) {
                stream_window(w);  // pass 2
            }
        }
    }
    noc.async_full_barrier();
}

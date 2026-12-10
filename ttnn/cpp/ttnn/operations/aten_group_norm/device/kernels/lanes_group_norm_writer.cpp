// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm, lanes path (Refinement 4): writer kernel. One source for every core (aten_group_norm_lanes.py).
//
// Runtime args: unit_first, unit_count (the core's units), is_stats_core (core 0).
//
//   store_block  per unit, the normalized tiles in compute's order (ROWS / GRID: the unit's flat tile order; COLS:
//                column-major over the sample), STORE_BATCH tiles per barrier
//   stats        GRID: per unit (32 samples), the per-group (mean, rstd) tiles from compute (per-sample values in
//                column 0) placed into the unit's tile row of the (N, G) tiles (zero padding), written whole.
//                ROWS / COLS: core 0 waits for every (sample, group) record in its inbox and assembles the (N, G)
//                tiles (the NCHW path's assembly).
//
// Raw dataflow by design: page streaming through a TensorAccessor and tile images built element by element.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"

namespace {
constexpr uint32_t mode = get_named_compile_time_arg_val("mode");
constexpr bool cols_mode = mode == 1;
constexpr bool grid_mode = mode == 2;
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t cb_gstats_out = get_named_compile_time_arg_val("cb_gstats_out");
constexpr uint32_t cb_stats_inbox = get_named_compile_time_arg_val("cb_stats_inbox");
constexpr uint32_t cb_stats_tiles = get_named_compile_time_arg_val("cb_stats_tiles");
constexpr uint32_t sem_stats = get_named_compile_time_arg_val("sem_stats");
constexpr uint32_t n_samples = get_named_compile_time_arg_val("n_samples");
constexpr uint32_t num_groups = get_named_compile_time_arg_val("num_groups");
constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
constexpr uint32_t col_tiles = get_named_compile_time_arg_val("col_tiles");
constexpr uint32_t block_rows = get_named_compile_time_arg_val("block_rows");
constexpr uint32_t units_per_mat = get_named_compile_time_arg_val("units_per_mat");
constexpr uint32_t stat_tiles = get_named_compile_time_arg_val("stat_tiles");
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr bool write_stats = get_named_compile_time_arg_val("write_stats") != 0;
constexpr uint32_t elem_bytes = get_named_compile_time_arg_val("elem_bytes");
constexpr uint32_t store_batch_tiles = get_named_compile_time_arg_val("store_batch_tiles");
constexpr uint32_t seg_words = get_named_compile_time_arg_val("seg_words");

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t FP32_TILE_WORDS = 1024;
// Words of an inbox record: [pivot, e, rstd, mean].
constexpr uint32_t REC_RSTD = 2;
constexpr uint32_t REC_MEAN = 3;

// float32 bits -> bfloat16 bits, rounded to nearest even (a NaN stays a NaN): mean / rstd are rounded once.
FORCE_INLINE uint32_t float32_to_bfloat16_rne(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return (bits >> 16) | 0x0040u;
    }
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}

FORCE_INLINE void put_element(uint32_t tile_addr, uint32_t r, uint32_t c, uint32_t bits) {
    const uint32_t elem = ((r / FACE_DIM) * 2 + c / FACE_DIM) * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM + c % FACE_DIM;
    if constexpr (elem_bytes == 4) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr)[elem] = bits;
    } else {
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_addr)[elem] = float32_to_bfloat16_rne(bits);
    }
}

// Word of a float32 tile holding row r's value in column 0 (GRID's per-sample statistics).
FORCE_INLINE uint32_t col_table_word(uint32_t r) { return (r / FACE_DIM) * 2 * FACE_ELEMS + (r % FACE_DIM) * FACE_DIM; }
}  // namespace

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto mean_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto rstd_args = TensorAccessorArgs<mean_args.next_compile_time_args_offset()>();
    namespace args = ::aten_group_norm::lanes;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(args::writer_common::OUT_ADDR);
    [[maybe_unused]] const uint32_t mean_addr = get_common_arg_val<uint32_t>(args::writer_common::MEAN_ADDR);
    [[maybe_unused]] const uint32_t rstd_addr = get_common_arg_val<uint32_t>(args::writer_common::RSTD_ADDR);
    const uint32_t unit_first = get_arg_val<uint32_t>(args::writer_rt::UNIT_FIRST);
    const uint32_t unit_count = get_arg_val<uint32_t>(args::writer_rt::UNIT_COUNT);
    [[maybe_unused]] const uint32_t is_stats_core = get_arg_val<uint32_t>(args::writer_rt::IS_STATS_CORE);

    Noc noc;
    const auto out_accessor = TensorAccessor(out_args, out_addr);
    CircularBuffer out_tiles(cb_out);
    const uint32_t tile_bytes = out_tiles.get_tile_size();
    const uint32_t ring_limit = get_local_cb_interface(cb_out).fifo_limit;
    const uint32_t ring_bytes = get_local_cb_interface(cb_out).fifo_size;

    for (uint32_t u = unit_first; u < unit_first + unit_count; ++u) {
        // The unit's tiles (the reader and compute derive the same).
        uint32_t mat, row0, nrows;
        if constexpr (mode == 0) {
            mat = u / units_per_mat;
            row0 = (u % units_per_mat) * block_rows;
            nrows = row_tiles - row0 < block_rows ? row_tiles - row0 : block_rows;
        } else if constexpr (cols_mode) {
            mat = u;
            row0 = 0;
            nrows = row_tiles;
        } else {
            mat = 0;
            row0 = u;
            nrows = 1;
        }
        const uint32_t first = (mat * row_tiles + row0) * col_tiles;
        const uint32_t count = nrows * col_tiles;
        // The s-th tile compute produces: row-major over the unit, or (COLS) column-major over the sample.
        auto tile_of = [&](uint32_t s) -> uint32_t {
            if constexpr (cols_mode) {
                return first + (s % nrows) * col_tiles + s / nrows;
            } else {
                return first + s;
            }
        };

        // ---------------- GRID statistics: the per-group tiles (produced before the normalized tiles) ----------------
        [[maybe_unused]] uint32_t image_base = 0;
        if constexpr (grid_mode && write_stats) {
            CircularBuffer images(cb_stats_tiles);  // never pushed: [mean tiles][rstd tiles] of this tile row
            image_base = images.get_write_ptr();
            noc.async_write_zeros(images, 2 * group_tiles * tile_bytes);
            noc.write_zeros_l1_barrier();
            CircularBuffer gstats(cb_gstats_out);
            for (uint32_t g = 0; g < num_groups; ++g) {
                gstats.wait_front(2);
                auto* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gstats.get_read_ptr());
                auto* r = m + FP32_TILE_WORDS;
                for (uint32_t k = 0; k < TILE_DIM && row0 * TILE_DIM + k < n_samples; ++k) {
                    const uint32_t word = col_table_word(k);
                    put_element(image_base + (g / TILE_DIM) * tile_bytes, k, g % TILE_DIM, m[word]);
                    put_element(image_base + (group_tiles + g / TILE_DIM) * tile_bytes, k, g % TILE_DIM, r[word]);
                }
                gstats.pop_front(2);
            }
        }

        // ---------------- store_block ----------------
        for (uint32_t done = 0; done < count; done += store_batch_tiles) {
            const uint32_t batch = count - done < store_batch_tiles ? count - done : store_batch_tiles;
            out_tiles.wait_front(batch);
            uint32_t src = out_tiles.get_read_ptr();
            for (uint32_t i = 0; i < batch; ++i) {
                if (src >= ring_limit) {
                    src -= ring_bytes;
                }
                noc_async_write(src, out_accessor.get_noc_addr(tile_of(done + i)), tile_bytes);
                src += tile_bytes;
            }
            noc_async_write_barrier();
            // One page at a time: the read pointer wraps exactly at the ring's end.
            for (uint32_t i = 0; i < batch; ++i) {
                out_tiles.pop_front(1);
            }
        }

        if constexpr (grid_mode && write_stats) {
            const auto mean_accessor = TensorAccessor(mean_args, mean_addr);
            const auto rstd_accessor = TensorAccessor(rstd_args, rstd_addr);
            for (uint32_t t = 0; t < group_tiles; ++t) {
                noc_async_write(
                    image_base + t * tile_bytes, mean_accessor.get_noc_addr(row0 * group_tiles + t), tile_bytes);
                noc_async_write(
                    image_base + (group_tiles + t) * tile_bytes,
                    rstd_accessor.get_noc_addr(row0 * group_tiles + t),
                    tile_bytes);
            }
            noc_async_write_barrier();
        }
    }

    // ---------------- ROWS / COLS statistics (core 0) ----------------
    if constexpr (!grid_mode && write_stats) {
        if (is_stats_core) {
            const auto mean_accessor = TensorAccessor(mean_args, mean_addr);
            const auto rstd_accessor = TensorAccessor(rstd_args, rstd_addr);
            CircularBuffer images(cb_stats_tiles);  // never pushed: [mean tiles][rstd tiles]
            const uint32_t image_base = images.get_write_ptr();
            noc.async_write_zeros(images, 2 * stat_tiles * tile_bytes);
            noc.write_zeros_l1_barrier();
            Semaphore<> arrived(sem_stats);
            arrived.wait_min(n_samples * num_groups);
            auto* inbox =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_stats_inbox).get_write_ptr());
            constexpr uint32_t group_cols_tiles = (num_groups + TILE_DIM - 1) / TILE_DIM;
            for (uint32_t gg = 0; gg < n_samples * num_groups; ++gg) {
                const uint32_t n = gg / num_groups;
                const uint32_t g = gg % num_groups;
                const uint32_t tile = (n / TILE_DIM) * group_cols_tiles + g / TILE_DIM;
                put_element(
                    image_base + tile * tile_bytes, n % TILE_DIM, g % TILE_DIM, inbox[gg * seg_words + REC_MEAN]);
                put_element(
                    image_base + (stat_tiles + tile) * tile_bytes,
                    n % TILE_DIM,
                    g % TILE_DIM,
                    inbox[gg * seg_words + REC_RSTD]);
            }
            for (uint32_t t = 0; t < stat_tiles; ++t) {
                noc_async_write(image_base + t * tile_bytes, mean_accessor.get_noc_addr(t), tile_bytes);
                noc_async_write(image_base + (stat_tiles + t) * tile_bytes, rstd_accessor.get_noc_addr(t), tile_bytes);
            }
            noc_async_write_barrier();
        }
    }
    noc.async_full_barrier();
}

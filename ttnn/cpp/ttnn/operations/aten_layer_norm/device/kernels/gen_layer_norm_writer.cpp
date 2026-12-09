// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm writer (BRISC / NoC1), regime `row_resident`.
//
// store_block: a pure stream consumer of cb_output_tiles. It drains write_batch_tiles tiles at a time (the
// core's short tail last), issues their writes back to back and releases the CB slots as soon as the data has
// left L1, so compute packs the next batch while this one is on the wire (cb_output_tiles holds output_depth
// batches). One final barrier before the kernel returns (BB-03). GLN_ABLATE_WRITE (a profiling build define,
// never set by the op) drops the output writes; GLN_ABLATE_STATS_WRITE only the mean / rstd stores.
//
// load_affine (affine_broadcast or affine_early; has_weight / has_bias are 0 otherwise and the reader owns it):
// before the first output exists this RISC is idle, so it delivers weight and bias -- affine_broadcast: the
// injector core reads them once and multicasts, every other core receives; affine_early (no channel): every
// core reads its own copy at kernel start (gen_layer_norm_affine.hpp).
//
// ROW_MAJOR output (row_major): compute untilizes into cb_output_sticks, one tile-row (block_width_tiles
// tile-sized pages = 32 sticks) at a time; store_block is the kernel-lib stick writer, one call per run of
// tile-rows inside an image (gen_layer_norm_sticks.hpp) -- it writes the valid sticks of a short last tile-row
// only. cb_output_tiles does not exist then.
//
// emit_statistics (the exact path's mean / rstd outputs, aten_layer_norm Refinement 2): compute packs one float32
// mean tile and one rstd tile per tile-row into cb_statistics_out ahead of that row's output tiles. store_block
// writes them (page r of mean and of rstd for tile-row r) when it reaches the batch holding the row's first output
// tile, before waiting for that batch -- they are already there -- and releases them behind their own flush, so the
// CB needs no more than one pair whatever the row width and the write batch (no deadlock).
//
// The exact width split (aten_layer_norm Refinement 6; split_group > 1): the cores of a group share their tile-rows,
// each holding a slice of block_width_tiles tiles of every row (pages first_width_tile .. of each row: store_block
// steps from row to row by the tensor's width). Per tile-row this RISC runs the group's exchange of the row's partial
// statistics: compute packs the slice's partial (mean | M2, one float32 tile) into cb_partial; it is written into
// this member's half of its gather page on EVERY member of the group (itself included: member 2t ships the left faces
// 0 / 2 of the tile to page t, 2t + 1 the right faces 1 / 3), then the exchange counter (a semaphore) of every member
// is raised -- behind the data on the same NoC and virtual channel, so it cannot overtake it. When this core's counter
// has counted the whole group for the row, the row's (split_group + 1) / 2 pages are pushed to compute
// (combine_statistics). cb_gather holds split_depth rows of pages: a member writes row r's partial only after it has
// received row r - 1's from every member, so nobody is more than one row ahead and two row sets suffice (the slot
// of row r - 2 has been consumed by then: its owner's compute merged it before producing row r - 1's partial). The
// exchange of a row runs when store_block reaches that row (before waiting for its output, which needs it); the
// group's first member also stores the row's mean / rstd behind it.
//
// Raw NoC writes: no kernel-lib helper writes tile pages of a CB to an interleaved tensor (op_design.md).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"

#include "gen_layer_norm_affine.hpp"
#include "gen_layer_norm_sticks.hpp"
#include "aten_layer_norm_args.hpp"

// Per-stage device-profiler zones (MaybeDeviceZoneScope: PERMANENT, free when the profiler is off; see
// perf_instrumentation.hpp). Zones per tile-row stay bounded by the core's tile-rows.
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {

namespace ct = aten_layer_norm::writer_ct;

constexpr uint32_t cb_output_tiles = aten_layer_norm::cb::OUTPUT_TILES;
constexpr uint32_t cb_statistics_out =
    aten_layer_norm::cb::STATISTICS_OUT;  // emit_statistics: mean, rstd of a tile-row (float32 tiles)
constexpr uint32_t statistics_out_tiles = aten_layer_norm::STATISTICS_OUT_TILES;

constexpr uint32_t block_width_tiles = get_compile_time_arg_val(ct::BLOCK_WIDTH_TILES);
constexpr uint32_t write_batch_tiles = get_compile_time_arg_val(ct::WRITE_BATCH_TILES);
constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;  // operands THIS kernel loads (broadcast)
constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
constexpr bool row_major = get_compile_time_arg_val(ct::ROW_MAJOR) != 0;          // the output tensor is ROW_MAJOR
constexpr uint32_t image_height = get_compile_time_arg_val(ct::IMAGE_HEIGHT);     // H: rows per image
constexpr bool affine_sticks = get_compile_time_arg_val(ct::AFFINE_STICKS) != 0;  // weight / bias are ROW_MAJOR sticks
// != 0: zero the bias lanes past them
constexpr uint32_t bias_valid_columns = get_compile_time_arg_val(ct::BIAS_VALID_COLUMNS);
// the mean / rstd outputs (TILE only)
constexpr bool emit_statistics = get_compile_time_arg_val(ct::EMIT_STATISTICS) != 0;
static_assert(!emit_statistics || !row_major);
// weight / bias have the shape of a group of k >= 2 dims (aten_layer_norm Refinement 5): whole tiles (load_affine).
// A group's mean / rstd: one tile per group, page g for group g -- the same indexing as tile-row r -> page r.
constexpr bool affine_whole_tiles = get_compile_time_arg_val(ct::AFFINE_WHOLE_TILES) != 0;
// The exact width split (aten_layer_norm Refinement 6): cores per group (<= 1: whole rows), the row sets of
// cb_gather, the exchange counter's semaphore id, the tensor's width in tiles (the page pitch of a tile-row).
constexpr uint32_t split_group = get_compile_time_arg_val(ct::SPLIT_GROUP);
constexpr bool split_rows = split_group > 1;
constexpr uint32_t split_depth = get_compile_time_arg_val(ct::SPLIT_DEPTH);
constexpr uint32_t split_semaphore_id = get_compile_time_arg_val(ct::SPLIT_SEMAPHORE_ID);
constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(ct::TENSOR_WIDTH_TILES);
// The mean / rstd pair of a row is released behind the flush of the write batch it precedes, instead of behind a flush
// of its own (aten_layer_norm Refinement 6, Plan knob DEFERRED_STATISTICS_POP): the batch's writes are issued straight
// behind the pair's. At most one pair is held (an earlier row start of the same batch is released before the next pair
// is waited for), so one pair of pages stays deadlock-free.
constexpr bool deferred_statistics_pop = get_compile_time_arg_val(ct::DEFERRED_STATISTICS_POP) != 0;
// The packed affine broadcast (aten_layer_norm Perf 1; gen_layer_norm_affine.hpp, load_affine_packed): the injector's
// compute packs the affine, its writer multicasts the packed tiles into every core's cb_affine_packed.
constexpr bool packed_affine_broadcast = get_compile_time_arg_val(ct::PACKED_AFFINE_BROADCAST) != 0;
static_assert(!packed_affine_broadcast || (!affine_whole_tiles && !affine_sticks), "k = 1 TILE affine only");
static_assert(!split_rows || (!row_major && split_depth >= 2));
constexpr uint32_t cb_partial = aten_layer_norm::cb::PARTIAL;  // split: this slice's partial (compute -> this RISC)
constexpr uint32_t cb_gather =
    aten_layer_norm::cb::GATHER;  // split: the group's partials of a row (every member -> compute)
constexpr uint32_t split_pages_per_row = (split_group + 1) / 2;
constexpr uint32_t cb_output = row_major ? gen_layer_norm::cb_output_sticks : cb_output_tiles;
constexpr auto output_args = TensorAccessorArgs<ct::COUNT>();
[[maybe_unused]] constexpr auto weight_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
[[maybe_unused]] constexpr auto bias_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
// mean and rstd: one placement (the host allocates both alike), so one set of accessor arguments.
[[maybe_unused]] constexpr auto statistics_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();

// affine_broadcast channel (absent unless the host attached it).
constexpr auto affine_mcast = dataflow_kernel_lib::McastArgs<
    get_named_compile_time_arg_val("affine_mcast_ct_offset"),
    get_named_compile_time_arg_val("affine_mcast_rt_offset")>();

}  // namespace

void kernel_main() {
    using namespace aten_layer_norm;
    const uint32_t core_first_tile_row = get_arg_val<uint32_t>(writer_rt::FIRST_TILE_ROW);
    const uint32_t core_tile_rows = get_arg_val<uint32_t>(writer_rt::TILE_ROWS);
    // Bank stagger of the affine pages when every core reads its own copy here (affine_early); 0 otherwise.
    [[maybe_unused]] const uint32_t affine_rotation = get_arg_val<uint32_t>(writer_rt::AFFINE_ROTATION);
    // This core's slice of every tile-row (0: whole rows), its member index in its group, then the group's cores
    // (x, y), member order (split only).
    const uint32_t first_width_tile = get_arg_val<uint32_t>(writer_rt::FIRST_WIDTH_TILE);
    [[maybe_unused]] const uint32_t member = get_arg_val<uint32_t>(writer_rt::MEMBER);
    constexpr uint32_t peers_arg = writer_rt::PEERS;
    const uint32_t output_addr = get_common_arg_val<uint32_t>(writer_common::OUTPUT_ADDR);
    [[maybe_unused]] const uint32_t weight_addr = get_common_arg_val<uint32_t>(writer_common::WEIGHT_ADDR);
    [[maybe_unused]] const uint32_t bias_addr = get_common_arg_val<uint32_t>(writer_common::BIAS_ADDR);
    [[maybe_unused]] const uint32_t mean_addr = get_common_arg_val<uint32_t>(writer_common::MEAN_ADDR);
    [[maybe_unused]] const uint32_t rstd_addr = get_common_arg_val<uint32_t>(writer_common::RSTD_ADDR);

    // ---- load_affine (affine_broadcast): once per kernel, before any output exists ----
    {
        MaybeDeviceZoneScope("W-affine");
        if constexpr (packed_affine_broadcast) {
            gen_layer_norm::load_affine_packed<has_weight, has_bias, affine_sticks, bias_valid_columns>(
                affine_mcast, weight_args, weight_addr, bias_args, bias_addr, block_width_tiles);
        } else {
            gen_layer_norm::load_affine<has_weight, has_bias, affine_sticks, bias_valid_columns, affine_whole_tiles>(
                affine_mcast, weight_args, weight_addr, bias_args, bias_addr, block_width_tiles, affine_rotation, 0);
        }
    }

    constexpr uint32_t tile_bytes = get_tile_size(cb_output);
    if constexpr (row_major) {
        // ---- store_block, ROW_MAJOR: sticks of block_width_tiles tile-widths ----
        constexpr uint32_t stick_bytes = block_width_tiles * (tile_bytes / gen_layer_norm::sticks_per_tile_row);
        const auto output_accessor = TensorAccessor(output_args, output_addr, stick_bytes);
        gen_layer_norm::for_each_stick_run(
            image_height, core_first_tile_row, core_tile_rows, [&](uint32_t first_stick, uint32_t num_sticks) {
                dataflow_kernel_lib::write_sticks_after_untilize<cb_output>(
                    output_accessor, num_sticks, stick_bytes, first_stick);
            });
        return;  // the helper ends every tile-row with a write barrier (BB-03)
    }
    const auto output_accessor = TensorAccessor(output_args, output_addr, tile_bytes);
    constexpr uint32_t statistics_tile_bytes = get_tile_size(cb_statistics_out);
    [[maybe_unused]] const auto mean_accessor = TensorAccessor(statistics_args, mean_addr, statistics_tile_bytes);
    [[maybe_unused]] const auto rstd_accessor = TensorAccessor(statistics_args, rstd_addr, statistics_tile_bytes);

    // ---- the group's exchange of tile-row `row`'s partials (split) ----
    [[maybe_unused]] const uint32_t gather_base = get_write_ptr(cb_gather);
    [[maybe_unused]] const uint32_t exchange_counter = get_semaphore(split_semaphore_id);
    const auto exchange = [&]([[maybe_unused]] uint32_t row) {
        if constexpr (split_rows) {
            constexpr uint32_t partial_bytes = get_tile_size(cb_partial);
            constexpr uint32_t face_bytes = partial_bytes / 4;
            const uint32_t half = (member & 1) * face_bytes;  // faces 1 / 3 for an odd member
            const uint32_t slot =
                gather_base + ((row % split_depth) * split_pages_per_row + member / 2) * partial_bytes + half;
            cb_wait_front(cb_partial, 1);
            const uint32_t partial_l1 = get_read_ptr(cb_partial) + half;
            {
                MaybeDeviceZoneScope("W-xchg-send");
                for (uint32_t peer = 0; peer < split_group; ++peer) {
                    const uint64_t landing = get_noc_addr(
                        get_arg_val<uint32_t>(peers_arg + 2 * peer),
                        get_arg_val<uint32_t>(peers_arg + 2 * peer + 1),
                        slot);
                    noc_async_write(partial_l1, landing, face_bytes);
                    noc_async_write(partial_l1 + 2 * face_bytes, landing + 2 * face_bytes, face_bytes);
                }
                for (uint32_t peer = 0; peer < split_group; ++peer) {
                    noc_semaphore_inc(
                        get_noc_addr(
                            get_arg_val<uint32_t>(peers_arg + 2 * peer),
                            get_arg_val<uint32_t>(peers_arg + 2 * peer + 1),
                            exchange_counter),
                        1);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_partial, 1);
            cb_reserve_back(cb_gather, split_pages_per_row);
            {
                MaybeDeviceZoneScope("W-xchg-wait");
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(exchange_counter), split_group * (row + 1));
            }
            cb_push_back(cb_gather, split_pages_per_row);
        }
    };

    // Next output tile: page row_page + column (column within this core's slice of the row).
    uint32_t row_page = core_first_tile_row * tensor_width_tiles + first_width_tile;
    uint32_t column = 0;
    uint32_t tiles_left = core_tile_rows * block_width_tiles;
    uint32_t tiles_done = 0;
    [[maybe_unused]] uint32_t statistics_row = 0;   // this core's tile-rows whose exchange / statistics are done
    [[maybe_unused]] uint32_t next_row_tile = 0;    // index of the first output tile of row statistics_row
    [[maybe_unused]] bool statistics_held = false;  // deferred_statistics_pop: a stored pair not yet released
    MaybeDeviceZoneScope("W-store");
    while (tiles_left != 0) {
        const uint32_t batch = tiles_left < write_batch_tiles ? tiles_left : write_batch_tiles;
        if constexpr (emit_statistics || split_rows) {
            // every tile-row that starts in this batch: its exchange (compute needs it for the row's output), then
            // its mean / rstd (compute packs them before the row's output)
            for (; next_row_tile < tiles_done + batch; next_row_tile += block_width_tiles, ++statistics_row) {
                exchange(statistics_row);
                if constexpr (emit_statistics) {
                    const uint32_t statistics_page = core_first_tile_row + statistics_row;  // tile-row r -> page r
                    if constexpr (deferred_statistics_pop) {
                        if (statistics_held) {  // an earlier row start of this batch: release its pair first
                            noc_async_writes_flushed();
                            cb_pop_front(cb_statistics_out, statistics_out_tiles);
                        }
                    }
                    {
                        MaybeDeviceZoneScope("W-stats-wait");  // compute packs a row's pair before its output
                        cb_wait_front(cb_statistics_out, statistics_out_tiles);
                    }
                    MaybeDeviceZoneScope("W-stats-store");  // the pair's stores (and, popped here, their flush)
                    const uint32_t statistics_l1 = get_read_ptr(cb_statistics_out);
#if !defined(GLN_ABLATE_WRITE) && !defined(GLN_ABLATE_STATS_WRITE)
                    noc_async_write(statistics_l1, mean_accessor.get_noc_addr(statistics_page), statistics_tile_bytes);
                    noc_async_write(
                        statistics_l1 + statistics_tile_bytes,
                        rstd_accessor.get_noc_addr(statistics_page),
                        statistics_tile_bytes);
#endif
                    if constexpr (deferred_statistics_pop) {
                        statistics_held = true;  // released behind the batch's own flush
                    } else {
                        noc_async_writes_flushed();
                        cb_pop_front(cb_statistics_out, statistics_out_tiles);
                    }
                }
            }
        }
        if (tiles_done == 0) {
            MaybeDeviceZoneScope("W-wait-first");  // the core's first output batch (the wait below then passes)
            cb_wait_front(cb_output_tiles, batch);
        }
        cb_wait_front(cb_output_tiles, batch);
        const uint32_t l1_addr = get_read_ptr(cb_output_tiles);
        for (uint32_t k = 0; k < batch; ++k) {
#ifndef GLN_ABLATE_WRITE
            noc_async_write(l1_addr + k * tile_bytes, output_accessor.get_noc_addr(row_page + column), tile_bytes);
#endif
            if (++column == block_width_tiles) {  // next tile-row of this core's slice
                column = 0;
                row_page += tensor_width_tiles;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_output_tiles, batch);
        if constexpr (deferred_statistics_pop) {
            if (statistics_held) {
                cb_pop_front(cb_statistics_out, statistics_out_tiles);
                statistics_held = false;
            }
        }
        tiles_done += batch;
        tiles_left -= batch;
    }
    if constexpr (split_rows) {
        noc_async_atomic_barrier();  // the exchange counters raised on the group
    }
    // The multicast sender's send() returns after its own write and atomic barriers (BB-03).
    noc_async_write_barrier();
}

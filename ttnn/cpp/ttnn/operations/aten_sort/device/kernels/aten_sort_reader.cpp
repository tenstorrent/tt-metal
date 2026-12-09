// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort reader (load_block, op_design.md): for each work unit of this core (a tile row along the last dim, a tile
// column down the second-last dim, a tile-position set across an outer dim), X_PUSH_TILES tiles along the line at a
// time (a slab, or topk_select's chunk). Line tile t of unit g is x page
// (g / UNIT_STRIDE * TENSOR_LINE_TILES + t) * UNIT_STRIDE + g % UNIT_STRIDE (host sort_geometry; UNIT_STRIDE 1 on the
// last dim):
//   x      : whole-tile TensorAccessor reads of the real tiles (t < TENSOR_LINE_TILES) into cb_x_tiles, one barrier
//            per push; sentinel tiles (t >= TENSOR_LINE_TILES) are pushed unread (canonicalize overwrites them).
//   position: ONE base tile, generate_index_tile<uint32_t>(cb_pos_base, 0) (kernel_lib): element (r, c) = c, pushed
//             once and kept resident by compute, which adds 32 t per slab in canonicalize (positions are a function
//             of t alone, so regenerating 1024 words per tile per tile row would be pure reader work). topk_select
//             generates its positions in registers, the second-last / outer dims' canonicalize from the lane's row /
//             the tile index (GEN_POS_BASE = 0: no base tile).
//   long_merge_split (SPLIT, Refinement 5b): a long line down a column / across tiles is split into contiguous ranges
//   of
//             LINE_TILES_PADDED line tiles over a group of cores; this core reads line tiles [tile_base, + range) of
//             units first_unit + i * unit_step. Then, per cross-core step of the whole line's network (tile distance
//             D >= the range, the same schedule as the compute's network_block), the exchange with the partner rank ^
//             (D / range): wait for compute's token (this core's work area is final for the step), "ready" -> the
//             partner, wait for the partner's "ready", pull its whole range (keys, positions) from its work area into
//             cb_split_land_* (the same L1 address on every core), "pulled" -> the partner, wait for its "pulled" (it
//             holds this core's range: compute may overwrite it), push the landing pages to compute. One semaphore per
//             partner (rank bit b), counting that partner's events: 2 per exchange, so ">= 2 e + 1" is its "ready" and
//             ">= 2 e + 2" its "pulled" of the e-th exchange with it, whatever the arrival order.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/index_tile_dataflow.hpp"
#include "aten_sort_args.hpp"
#include "aten_sort_perf_zones.h"

void kernel_main() {
    constexpr uint32_t TENSOR_LINE_TILES = get_compile_time_arg_val(0);
    constexpr uint32_t LINE_TILES_PADDED = get_compile_time_arg_val(1);  // tiles of a unit's line on this core
    constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t cb_pos_base = get_compile_time_arg_val(3);
    constexpr uint32_t X_PUSH_TILES = get_compile_time_arg_val(4);  // push quantum of cb_x_tiles (host single source)
    constexpr bool GEN_POS_BASE = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t UNIT_STRIDE = get_compile_time_arg_val(6);  // x pages between consecutive line tiles
    constexpr bool SPLIT = get_compile_time_arg_val(7) != 0;       // long_merge_split
    constexpr uint32_t LOG2_LINE = get_compile_time_arg_val(8);    // the whole line's network: log2(32 x its tiles)
    constexpr uint32_t cb_land_keys = get_compile_time_arg_val(9);
    constexpr uint32_t cb_land_pos = get_compile_time_arg_val(10);
    constexpr uint32_t cb_sync = get_compile_time_arg_val(11);
    constexpr uint32_t cb_work_keys = get_compile_time_arg_val(12);
    constexpr uint32_t cb_work_pos = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_PARTNER_BASE = get_compile_time_arg_val(14);
    constexpr uint32_t SPLIT_TOPK_TILES = get_compile_time_arg_val(15);  // topk tournament run tiles (0: the sort)
    constexpr auto x_args = TensorAccessorArgs<aten_sort_args::reader_ct::COUNT>();
    constexpr uint32_t SLAB_LOG2 = 6;  // the network's first cross-tile phase (64-position slab runs)
    constexpr uint32_t TILE_LOG2 = 5;
    constexpr uint32_t MAX_PARTNERS = 16;  // rank bits (groups of up to 2^16 cores)

    const uint32_t x_addr = get_common_arg_val<uint32_t>(aten_sort_args::reader_common::X_ADDR);
    const uint32_t first_unit = get_arg_val<uint32_t>(aten_sort_args::reader_rt::FIRST_UNIT);
    const uint32_t core_units = get_arg_val<uint32_t>(aten_sort_args::reader_rt::CORE_UNITS);
    const uint32_t unit_step = get_arg_val<uint32_t>(aten_sort_args::reader_rt::UNIT_STEP);
    const uint32_t tile_base = get_arg_val<uint32_t>(aten_sort_args::reader_rt::TILE_BASE);
    constexpr uint32_t PARTNERS_ARG =
        aten_sort_args::reader_rt::PARTNERS;  // long_merge_split: NoC x | y << 16 of the partner rank ^ (1 << b)

    const uint32_t x_page_bytes = get_tile_size(cb_x_tiles);
    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    Noc noc;
    // long_merge_split: this core's work area (and so every partner's: one CB layout per program) and the number of
    // exchanges done with each partner
    const uint32_t work_keys = SPLIT ? get_write_ptr(cb_work_keys) : 0;
    const uint32_t work_pos = SPLIT ? get_write_ptr(cb_work_pos) : 0;
    const uint32_t range_bytes = SPLIT ? LINE_TILES_PADDED * get_tile_size(cb_land_keys) : 0;
    uint32_t exchanges[MAX_PARTNERS] = {};

#ifdef FACE_SPLIT
    // topk_select (Perf 2, moe_face_split; FACE_SPLIT / FS_PERIOD / FS_LAST_VALID / FS_DOWN: host defines of every
    // topk_select program): unit u = half h = u % 2 of tile row u / 2 (lines 16 h .. 16 h + 15 = rows of x faces 2 h,
    // 2 h + 1: one contiguous half page). X_PUSH_TILES counts cb_x_tiles pages, each holding two x tiles' halves (x
    // tile t of the chunk at byte HALF * t of the chunk's pages). A matrix's last tile row of <= 16 rows has no half 1
    // (skipped; its half 0 writes the whole output page). Measured: moe_routing_1024 6727 -> 4821 ns.
    {
        constexpr uint32_t X_PER_CHUNK = 2 * X_PUSH_TILES;
        const uint32_t half_bytes = x_page_bytes / 2;
        for (uint32_t i = 0; i < core_units; ++i) {
            const uint32_t u = first_unit + i;
            const uint32_t g = u >> 1;
            const uint32_t h = u & 1;
            if (FS_LAST_VALID <= 16 && h == 1 && g % FS_PERIOD == FS_PERIOD - 1) {
                continue;
            }
            const uint32_t row_first_page = (g / UNIT_STRIDE) * TENSOR_LINE_TILES * UNIT_STRIDE + g % UNIT_STRIDE;
            MaybeDeviceZoneScope("R-read");
            for (uint32_t t0 = 0; t0 < TENSOR_LINE_TILES; t0 += X_PER_CHUNK) {
                cb_reserve_back(cb_x_tiles, X_PUSH_TILES);
                const uint32_t l1_addr = get_write_ptr(cb_x_tiles);
                for (uint32_t k = 0; k < X_PER_CHUNK && t0 + k < TENSOR_LINE_TILES; ++k) {
#ifdef FS_DOWN
                    // second_last: the half's lines are columns 16 h .. + 15 = faces h and 2 + h of each x tile; x tile
                    // k of the chunk -> faces (k % 2) and 2 + (k % 2) of page k / 2 (so after the copy, no transpose,
                    // DEST holds the last dim's dense layout: column c = line c, column 16 + c = the same line's next
                    // tile)
                    const uint32_t face_bytes = x_page_bytes / 4;
                    const uint32_t slot = l1_addr + (k / 2) * x_page_bytes + (k % 2) * face_bytes;
                    const uint64_t src = x_acc.get_noc_addr(row_first_page + (t0 + k) * UNIT_STRIDE, h * face_bytes);
                    noc_async_read(src, slot, face_bytes);
                    noc_async_read(src + 2 * face_bytes, slot + 2 * face_bytes, face_bytes);
#else
                    noc_async_read(
                        x_acc.get_noc_addr(row_first_page + t0 + k, h * half_bytes),
                        l1_addr + k * half_bytes,
                        half_bytes);
#endif
                }
                noc_async_read_barrier();
                cb_push_back(cb_x_tiles, X_PUSH_TILES);
            }
        }
        return;
    }
#endif
    bool pos_base_pending = GEN_POS_BASE;  // generated once, while the first push's x reads are in flight
    for (uint32_t i = 0; i < core_units; ++i) {
        const uint32_t g = first_unit + i * unit_step;
        const uint32_t row_first_page = (g / UNIT_STRIDE) * TENSOR_LINE_TILES * UNIT_STRIDE + g % UNIT_STRIDE;
        {
            MaybeDeviceZoneScope("R-read");  // the unit's x tiles (incl. back-pressure from compute)
            for (uint32_t t0 = tile_base; t0 < tile_base + LINE_TILES_PADDED; t0 += X_PUSH_TILES) {
                cb_reserve_back(cb_x_tiles, X_PUSH_TILES);
                const uint32_t l1_addr = get_write_ptr(cb_x_tiles);
                for (uint32_t k = 0; k < X_PUSH_TILES; ++k) {
                    const uint32_t t = t0 + k;
                    if (t < TENSOR_LINE_TILES) {
                        noc_async_read(
                            x_acc.get_noc_addr(row_first_page + t * UNIT_STRIDE),
                            l1_addr + k * x_page_bytes,
                            x_page_bytes);
                    }
                }
                if (pos_base_pending) {
                    dataflow_kernel_lib::generate_index_tile<uint32_t>(cb_pos_base, 0);
                    pos_base_pending = false;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x_tiles, X_PUSH_TILES);
            }
        }

        if constexpr (SPLIT && SPLIT_TOPK_TILES == 0) {
            for (uint32_t phase = SLAB_LOG2; phase < LOG2_LINE; ++phase) {
                for (uint32_t dist = 1u << (phase - TILE_LOG2); dist >= LINE_TILES_PADDED; dist >>= 1) {
                    const uint32_t bit = 31 - __builtin_clz(dist / LINE_TILES_PADDED);
                    const uint32_t partner = get_arg_val<uint32_t>(PARTNERS_ARG + bit);
                    const uint32_t px = partner & 0xFFFF;
                    const uint32_t py = partner >> 16;
                    Semaphore<> events(SEM_PARTNER_BASE + bit);
                    cb_wait_front(cb_sync, 1);  // this core's work area is final for the step
                    cb_pop_front(cb_sync, 1);
                    events.up(noc, px, py, 1);  // ready
                    events.wait_min(2 * exchanges[bit] + 1);
                    cb_reserve_back(cb_land_keys, LINE_TILES_PADDED);
                    cb_reserve_back(cb_land_pos, LINE_TILES_PADDED);
                    noc_async_read(get_noc_addr(px, py, work_keys), get_write_ptr(cb_land_keys), range_bytes);
                    noc_async_read(get_noc_addr(px, py, work_pos), get_write_ptr(cb_land_pos), range_bytes);
                    noc_async_read_barrier();
                    events.up(noc, px, py, 1);  // pulled
                    events.wait_min(2 * exchanges[bit] + 2);
                    ++exchanges[bit];
                    cb_push_back(cb_land_keys, LINE_TILES_PADDED);
                    cb_push_back(cb_land_pos, LINE_TILES_PADDED);
                }
            }
        } else if constexpr (SPLIT) {
            // topk tournament (aten_sort_compute.cpp split_tournament): level j pairs rank r (bit j-1 clear, a
            // survivor) with r + 2^(j-1). The lower waits for the upper's "ready", pulls its SPLIT_TOPK_TILES candidate
            // tiles (level 1: the last ones of its range; later: its run's first) into the landing pages and acks
            // "pulled"; the upper (its work area published by compute) signals "ready", waits for "pulled" and pushes
            // the landing keys pages without data (compute's go-ahead to reuse its work area), then drops out. One
            // event each way per level and unit: ">= e + 1" is the e-th.
            const uint32_t rank = tile_base / LINE_TILES_PADDED;
            constexpr uint32_t LEVELS = LOG2_LINE - TILE_LOG2 - (31 - __builtin_clz(LINE_TILES_PADDED));
            for (uint32_t level = 1; level <= LEVELS; ++level) {
                const uint32_t bit = level - 1;
                const uint32_t partner = get_arg_val<uint32_t>(PARTNERS_ARG + bit);
                const uint32_t px = partner & 0xFFFF;
                const uint32_t py = partner >> 16;
                Semaphore<> events(SEM_PARTNER_BASE + bit);
                if (rank & (1u << bit)) {
                    cb_wait_front(cb_sync, 1);  // the candidates are final
                    cb_pop_front(cb_sync, 1);
                    events.up(noc, px, py, 1);  // ready
                    events.wait_min(++exchanges[bit]);
                    cb_reserve_back(cb_land_keys, LINE_TILES_PADDED);
                    cb_push_back(cb_land_keys, LINE_TILES_PADDED);
                    break;
                }
                events.wait_min(++exchanges[bit]);
                const uint32_t tile_bytes = range_bytes / LINE_TILES_PADDED;
                const uint32_t first = level == 1 ? (LINE_TILES_PADDED - SPLIT_TOPK_TILES) * tile_bytes : 0;
                const uint32_t bytes = SPLIT_TOPK_TILES * tile_bytes;
                cb_reserve_back(cb_land_keys, LINE_TILES_PADDED);
                cb_reserve_back(cb_land_pos, LINE_TILES_PADDED);
                noc_async_read(get_noc_addr(px, py, work_keys + first), get_write_ptr(cb_land_keys), bytes);
                noc_async_read(get_noc_addr(px, py, work_pos + first), get_write_ptr(cb_land_pos), bytes);
                noc_async_read_barrier();
                events.up(noc, px, py, 1);  // pulled
                cb_push_back(cb_land_keys, LINE_TILES_PADDED);
                cb_push_back(cb_land_pos, LINE_TILES_PADDED);
            }
        }
    }
    if constexpr (SPLIT) {
        noc.async_atomic_barrier();  // the last semaphore increments are acked before the kernel ends
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy writer, regime `row_gather` — block operations `gather_tile_block` (its half) and
// `store_tile_block`. Runs on BRISC / NoC1 (WriterConfigDescriptor).
//
// Why not the tile_copy writer: besides storing, this RISC gathers half of every block (catalog `split_reader`).
// Per block:
//   cb_wait_front(cb_gather_plan, 1)       the reader's band plan for the block (row_gather_common.hpp)
//   gather_rows(odd rows)                  when the plan is split: stage the odd rows' bands from DRAM and move their
//                                          pieces into the block's cb_tile_block slots (which the reader reserved and
//                                          fills only with the even rows and the padding) on NoC1;
//   noc_async_read_barrier                 its moves have landed
//   cb_pop_front(cb_gather_plan, 1)        cb_src_staging is free for the reader's next block
//   cb_wait_front(cb_tile_block, block_tiles)   the reader's rows and padding have landed too
//   one whole-tile write per tile, one noc_async_writes_flushed, cb_pop_front
// ZERO_FILL_IN_WRITER = 1 (zero-fill placement, partial_tile_common.hpp): before anything else of block k, this RISC
// zeroes the class zero runs of block k's partial tiles straight into their slots, while the reader walks, plans and
// stages the block; its read barrier before the plan pop covers the fill.
//
// Shared staging (GATHER_SHARE_STAGING, row_gather_common.hpp): the odd rows go through
// row_gather::gather_rows_shared (this core's owner rows of every group band staged once, the pieces moved from the
// owners' staging), then share_done after the read barrier; at the very end this RISC waits until every core of the
// share group has released its staging reads (share_wait_released), so no peer still reads this core's staging when it
// exits, then waits for its own signals' atomic acks (share_signals_acked; the reader does the same after its last
// block): the firmware requires no NoC atomic outstanding when a kernel returns.
//
// One noc_async_write_barrier per core at the end.
//
// Dst pages follow the reader's walk, which may put a gather dim innermost, so each tile's page comes from an
// odometer over the same walk dims with per-dim dst page strides (a step adds the stride, a carry rewinds the dim).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "partial_tile_common.hpp"
#include "row_gather_common.hpp"
#include "work_split_common.hpp"
#include "aten_strided_copy_args.hpp"

void kernel_main() {
    namespace ct = aten_strided_copy::row_gather_writer_ct;
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_IN);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t cb_src_staging = get_compile_time_arg_val(ct::CB_STAGING);
    constexpr uint32_t cb_gather_plan = get_compile_time_arg_val(ct::CB_PLAN);
    constexpr uint32_t gather_chunk_rows = get_compile_time_arg_val(ct::GATHER_CHUNK_ROWS);
    constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);
    constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
    constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);  // partial-class table layout
    constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
    constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
    constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
    constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;  // no per-core args
    constexpr bool share_staging = get_compile_time_arg_val(ct::SHARE_STAGING) != 0;  // group bands staged once
    constexpr uint32_t plan_tiles = get_compile_time_arg_val(ct::PLAN_TILES);         // plan capacity (the reader's)
    constexpr uint32_t share_sem_id = get_compile_time_arg_val(ct::SHARE_SEM_ID);     // the group semaphore
    constexpr uint32_t share_stagers = get_compile_time_arg_val(ct::SHARE_STAGERS);   // 2 = this RISC stages too
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto src_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    using G = row_gather::Geometry<tile_bytes>;
    using Plan = row_gather::GatherPlan<plan_tiles>;
    using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
    namespace common_rt = aten_strided_copy::row_gather_writer_common;  // common runtime-arg slots
    // the common-arg offsets (aten_strided_copy_args.hpp) count the full walk slots and the class-table words
    static_assert(MAX_WALK_RANK == aten_strided_copy::MAX_WALK_RANK);
    static_assert(aten_strided_copy::NUM_PARTIAL_CLASSES * ClassRuns::WORDS == aten_strided_copy::CLASS_TABLES_WORDS);

    // ---- common runtime args ----
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(common_rt::DST_ADDR);
    const uint32_t src_addr = get_common_arg_val<uint32_t>(common_rt::SRC_ADDR);
    const uint32_t last_tile_valid_cols = get_common_arg_val<uint32_t>(common_rt::VALID_COLS);
    constexpr uint32_t walk_extent_arg = common_rt::WALK_EXTENT;
    constexpr uint32_t walk_stride_arg = common_rt::WALK_STRIDE;
    const tt_l1_ptr uint32_t* walk_extent =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_extent_arg));
    const tt_l1_ptr uint32_t* walk_stride =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_stride_arg));

    // ---- this core's range: tile count, first dst page, walk digits (per-core runtime args, or, with
    // CORE_START_FROM_INDEX, from its logical core index and the common [work_split::SPLIT_ARGS] after the class
    // tables) ----
    constexpr uint32_t zero_common_arg = common_rt::FILL;
    constexpr uint32_t start_arg = common_rt::split_offset(zero_fill_in_writer);
    // shared staging: [share group cores n, tiles per core c, core-set row width, NoC xy of every busy core]
    constexpr uint32_t share_arg = common_rt::share_offset(zero_fill_in_writer, start_from_core_index);
    uint32_t num_tiles;
    uint32_t dst_page = 0;
    uint32_t walk_idx[MAX_WALK_RANK];
    if constexpr (start_from_core_index) {
        const work_split::CoreShare share =
            work_split::core_share(reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(start_arg)));
        num_tiles = share.count;
        work_split::walk_digits<MAX_WALK_RANK>(share.first, walk_extent, share.live_rank, walk_idx);
        for (uint32_t d = 0; d < share.live_rank; ++d) {
            dst_page += walk_idx[d] * walk_stride[d];
        }
    } else {
        num_tiles = get_arg_val<uint32_t>(0);
        dst_page = get_arg_val<uint32_t>(1);
        for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
            walk_idx[d] = get_arg_val<uint32_t>(2 + d);
        }
    }

    // ---- shared staging: the share group of this core (its slice of the gather group = walk dim 0 digits) ----
    row_gather::ShareGroup group{};
    if constexpr (share_staging) {
        const tt_l1_ptr uint32_t* share = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(share_arg));
        group.n = share[0];
        group.member = walk_idx[0] / share[1];
        group.stagers = 1;  // until a split plan says this RISC moves (and, with share_stagers 2, stages) too
        group.movers = 1;
        group.sem_addr = get_semaphore(share_sem_id);
        const uint32_t core_idx = get_relative_logical_y() * share[2] + get_relative_logical_x();
        group.coords = share + 3 + (core_idx - group.member);
    }

    const auto out_accessor = TensorAccessor(out_args, dst_addr, tile_bytes);
    const auto src_accessor = TensorAccessor(src_args, src_addr, tile_bytes);
    const uint32_t stage_base = get_write_ptr(cb_src_staging);  // never pushed: the window's base on every RISC
    const uint32_t col_left_bytes =
        (last_tile_valid_cols < row_gather::FACE_DIM ? last_tile_valid_cols : row_gather::FACE_DIM) * G::elem_bytes;
    const uint32_t col_right_bytes =
        (last_tile_valid_cols > row_gather::FACE_DIM ? last_tile_valid_cols - row_gather::FACE_DIM : 0) * G::elem_bytes;

    // ---- zero-fill placement (ZERO_FILL_IN_WRITER): common [valid rows, walk dim of the tile column, class tables]
    // after the walk; the class follows the walk's (gather group, tile column, tile row) indices ----
    partial_tile::ClassWalk<ROW_PARTIAL, COL_PARTIAL> class_walk;
    bool fill_padding = false;
    if constexpr (zero_fill_in_writer) {
        // 1: a gather dim is innermost
        const uint32_t col_dim = get_common_arg_val<uint32_t>(zero_common_arg + common_rt::FILL_COL_DIM);
        class_walk.init(
            col_dim == 1 ? walk_idx[0] : 0,
            walk_idx[col_dim],
            walk_idx[col_dim + 1],
            col_dim == 1 ? walk_extent[0] : 1,
            walk_extent[col_dim],
            walk_extent[col_dim + 1],
            get_common_arg_val<uint32_t>(zero_common_arg + common_rt::FILL_VALID_ROWS),
            last_tile_valid_cols);
        fill_padding = class_walk.any_partial();
    }
    constexpr uint32_t class_table_arg = zero_common_arg + common_rt::FILL_CLASS_TABLES;
    const tt_l1_ptr ClassRuns* class_runs =
        reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(class_table_arg));

    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = (block_idx == num_blocks - 1) ? num_tiles - block_idx * block_tiles : block_tiles;

        // ===== gather_tile_block: the padding fill, then the odd rows =====
        bool read_barrier = false;
        if constexpr (zero_fill_in_writer) {
            if (fill_padding) {
                MaybeDeviceZoneScope("wr_fill");  // writer zero fill of the slots' class zero runs (issue only)
                read_barrier = partial_tile::zero_block_padding(
                    class_walk, class_runs, get_read_ptr(cb_tile_block), block_extent, tile_bytes);
            }
        }
        {
            MaybeDeviceZoneScope("wr_plan_wait");  // starved: the reader has not published the block's plan
            cb_wait_front(cb_gather_plan, 1);
        }
        invalidate_l1_cache();  // the page is rewritten by the reader every block, at the same address
        const Plan& plan = *reinterpret_cast<const Plan*>(get_read_ptr(cb_gather_plan));
        if (plan.split) {
            MaybeDeviceZoneScope("wr_gather");  // stage + move the odd rows (issued, not landed)
            if constexpr (share_staging) {
                group.stagers = share_stagers;
                group.movers = 2;
                // the odd owner rows when both RISCs stage; always the odd rows' moves
                row_gather::gather_rows_shared<tile_bytes, plan_tiles>(
                    plan,
                    src_accessor,
                    stage_base,
                    share_stagers == 2,
                    1,
                    1,
                    1,
                    1,
                    col_left_bytes,
                    col_right_bytes,
                    group);
            } else {
                row_gather::gather_rows<tile_bytes, plan_tiles, gather_chunk_rows>(
                    plan, src_accessor, stage_base, 1, 1, col_left_bytes, col_right_bytes);
            }
            read_barrier = true;
        }
        if (read_barrier) {
            MaybeDeviceZoneScope("wr_move_barrier");
            noc_async_read_barrier();  // this RISC's moves (and padding fill) have landed
        }
        if constexpr (share_staging) {
            if (plan.split) {
                MaybeDeviceZoneScope("wr_share_done");
                row_gather::share_done(group);  // this RISC's moves out of the owners' staging have landed
            }
        }
        cb_pop_front(cb_gather_plan, 1);

        // ===== store_tile_block =====
        {
            MaybeDeviceZoneScope("wr_wait");            // starved: the reader has not pushed the block
            cb_wait_front(cb_tile_block, block_tiles);  // nominal count (CB ring-wrap invariant)
        }
        const uint32_t block_base = get_read_ptr(cb_tile_block);
        {
            MaybeDeviceZoneScope("wr_issue");  // every write issued
            for (uint32_t t = 0; t < block_extent; ++t) {
                noc_async_write<tile_bytes>(
                    block_base + t * tile_bytes, out_accessor.get_noc_addr(dst_page), tile_bytes);
                for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
                    const uint32_t stride_d = walk_stride[d];
                    dst_page += stride_d;
                    const uint32_t extent_d = walk_extent[d];
                    if (++walk_idx[d] < extent_d) {
                        break;
                    }
                    walk_idx[d] = 0;
                    dst_page -= extent_d * stride_d;
                }
            }
        }
        {
            MaybeDeviceZoneScope("wr_flush");  // the block's writes have left L1
            noc_async_writes_flushed();        // slot bytes have left L1: safe to hand the slots back
        }
        cb_pop_front(cb_tile_block, block_tiles);
    }
    {
        MaybeDeviceZoneScope("wr_barrier");  // the last writes' acks
        noc_async_write_barrier();
    }
    if constexpr (share_staging) {
        MaybeDeviceZoneScope("wr_release_wait");  // every peer's moves out of this core's staging have landed
        row_gather::share_wait_released(group);   // no peer still reads this core's staging
        row_gather::share_signals_acked();        // no NoC atomic outstanding when the kernel returns
    }
}

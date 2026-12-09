// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy writer, regimes `tile_copy` and `tile_copy_repeat` — block operation `store_tile_block`.
// Runs on BRISC / NoC1 (WriterConfigDescriptor).
//
// Raw dataflow (no kernel_lib helper covers a whole-tile page write from a CB; see op_design.md -> API Mapping).
//
// REPEAT_WALK = 0 (`tile_copy`): per block, cb_wait_front(block_tiles) -> one whole-tile single-packet write per
// finished output tile (contiguous dst pages: the dst-major split gives each core a contiguous page range) -> one
// noc_async_writes_flushed -> cb_pop_front.
//
// REPEAT_WALK = 1 (`tile_copy_repeat`): a slot holds one DISTINCT source tile (the reader walks only the non-repeat
// dims); this writer walks every output page of the core's range over per-dim dst page strides, with the repeat dims
// innermost, and writes the slot to each page of its repeat group the core owns. A step that carries out of the repeat
// dims (lands in dim >= num_repeat_dims) starts the next distinct source tile, i.e. the next slot. Per block: same
// handshake and still ONE noc_async_writes_flushed, now after up to block_tiles x repeat_extent writes.
//
// ZERO_FILL_IN_WRITER = 1 (zero-fill placement, partial_tile_common.hpp): before waiting on block k, this RISC zeroes
// the class zero runs of block k's partial tiles straight into their slots (its read pointer already sits on them;
// it flushed and popped their previous contents), so the fill runs while the reader is still issuing the block's data
// reads instead of after them. One read barrier after the wait, before the block's tile writes. The class of a slot
// follows the reader's walk (tile column, tile row innermost), tracked from this core's start indices.
//
// The core's range (tile / slot counts, first dst page, walk digits, first slot's class indices) comes from per-core
// runtime args, or, with CORE_START_FROM_INDEX, is derived here from its logical core index and common args
// (work_split_common.hpp).
//
// BANK_STAGGER (host knob, the reader's twin; REPEAT_WALK = 0 only): a core's pages are contiguous and its range
// starts on a multiple of its tile count, so every core would write the same bank at the same step; with the knob on,
// each block's writes start at slot (core index mod block extent) and wrap.
//
// One noc_async_write_barrier per core at the end.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "partial_tile_common.hpp"
#include "work_split_common.hpp"
#include "aten_strided_copy_args.hpp"

void kernel_main() {
    namespace ct = aten_strided_copy::tile_writer_ct;
    constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_IN);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr bool repeat_walk = get_compile_time_arg_val(ct::REPEAT_WALK) != 0;
    constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);  // walk-descriptor slots
    constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
    constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);  // partial-class table layout
    constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
    constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
    constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
    constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;  // no per-core args
    constexpr uint32_t stagger_width = get_compile_time_arg_val(ct::STAGGER_WIDTH);  // BANK_STAGGER (0 = off)
    // STREAMING push (host knob STREAM_PUSH_TILES): the producer pushes a block in sub-blocks of push_tiles slots; this
    // RISC waits for them cumulatively (cb_wait_front(t + push_tiles) before slot t of a new sub-block) and still pops
    // the whole block after one flush. = block_tiles: one wait per block.
    constexpr uint32_t push_tiles = get_compile_time_arg_val(ct::PUSH_TILES);
    constexpr bool stream = push_tiles < block_tiles;
    static_assert(push_tiles >= 1 && block_tiles % push_tiles == 0);
    static_assert(!stream || stagger_width == 0, "streaming waits use the in-order write loop");
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
    namespace common_rt = aten_strided_copy::tile_writer_common;  // common runtime-arg slots
    // the common-arg offsets (aten_strided_copy_args.hpp) count the full walk slots and the class-table words
    static_assert(MAX_WALK_RANK == aten_strided_copy::MAX_WALK_RANK);
    static_assert(aten_strided_copy::NUM_PARTIAL_CLASSES * ClassRuns::WORDS == aten_strided_copy::CLASS_TABLES_WORDS);

    const uint32_t dst_addr = get_common_arg_val<uint32_t>(common_rt::DST_ADDR);
    const auto out_accessor = TensorAccessor(out_args, dst_addr, tile_bytes);

    // ---- common runtime args. REPEAT_WALK: [num repeat dims, the dst-page walk (repeat dims first)]. Then
    // (ZERO_FILL_IN_ WRITER) the zero-fill placement's [valid rows, valid cols, tile cols, tile rows of the reader's
    // walk, class tables], then (CORE_START_FROM_INDEX) [work_split::SPLIT_ARGS, repeat extent] ----
    constexpr uint32_t walk_extent_arg = common_rt::WALK_EXTENT;  // REPEAT_WALK only
    constexpr uint32_t walk_stride_arg = common_rt::WALK_STRIDE;
    const tt_l1_ptr uint32_t* walk_extent =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_extent_arg));
    const tt_l1_ptr uint32_t* walk_stride =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_stride_arg));
    constexpr uint32_t zero_common_arg = common_rt::fill_offset(repeat_walk);
    constexpr uint32_t start_arg = common_rt::start_offset(repeat_walk, zero_fill_in_writer);
    // the reader walk's tile columns / rows: the slot classes (writer fill) and the first slot's indices (derived
    // start)
    constexpr bool need_classes = zero_fill_in_writer;
    const uint32_t n_col = need_classes ? get_common_arg_val<uint32_t>(zero_common_arg + common_rt::FILL_TILE_COLS) : 1;
    const uint32_t n_row = need_classes ? get_common_arg_val<uint32_t>(zero_common_arg + common_rt::FILL_TILE_ROWS) : 1;

    // ---- this core's range: output tiles, distinct source tiles (slots; = output tiles without REPEAT_WALK), first
    // dst page, (REPEAT_WALK) dst-walk digits, and the first slot's tile column / row in the reader's walk ----
    uint32_t num_tiles;
    uint32_t num_slots;
    uint32_t dst_page = 0;
    uint32_t walk_idx[MAX_WALK_RANK];
    uint32_t col0 = 0;
    uint32_t row0 = 0;
    if constexpr (start_from_core_index) {
        const tt_l1_ptr uint32_t* start = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(start_arg));
        const work_split::CoreShare share = work_split::core_share(start);
        const uint32_t repeat_extent = start[work_split::SPLIT_ARGS];
        num_tiles = share.count;
        num_slots = share.count;
        uint32_t slot0 = share.first;  // the first slot's position in the reader's walk
        if constexpr (repeat_walk) {
            slot0 = share.first / repeat_extent;
            num_slots = share.count != 0 ? (share.first + share.count - 1) / repeat_extent - slot0 + 1 : 0;
            work_split::walk_digits<MAX_WALK_RANK>(share.first, walk_extent, share.live_rank, walk_idx);
            for (uint32_t d = 0; d < share.live_rank; ++d) {
                dst_page += walk_idx[d] * walk_stride[d];
            }
        } else {
            dst_page = share.first;  // walk order = dst page order
        }
        if constexpr (need_classes) {
            const uint32_t q = slot0 / n_col;
            col0 = slot0 - q * n_col;
            row0 = q % n_row;
        }
    } else {
        constexpr uint32_t zero_core_arg = repeat_walk ? 3 + MAX_WALK_RANK : 2;
        if constexpr (repeat_walk) {
            num_slots = get_arg_val<uint32_t>(0);
            num_tiles = get_arg_val<uint32_t>(1);
            dst_page = get_arg_val<uint32_t>(2);
            for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
                walk_idx[d] = get_arg_val<uint32_t>(3 + d);
            }
        } else {
            num_tiles = get_arg_val<uint32_t>(0);
            num_slots = num_tiles;
            dst_page = get_arg_val<uint32_t>(1);
        }
        if constexpr (zero_fill_in_writer) {  // per-core [first tile column, first tile row] only with the writer fill
            col0 = get_arg_val<uint32_t>(zero_core_arg);
            row0 = get_arg_val<uint32_t>(zero_core_arg + 1);
        }
    }

    // ---- zero-fill placement: the class of each slot follows the reader's walk from (col0, row0) ----
    partial_tile::ClassWalk<ROW_PARTIAL, COL_PARTIAL> class_walk;
    bool fill_padding = false;
    if constexpr (zero_fill_in_writer) {
        class_walk.init(
            0,
            col0,
            row0,
            1,
            n_col,
            n_row,
            get_common_arg_val<uint32_t>(zero_common_arg + common_rt::FILL_VALID_ROWS),
            get_common_arg_val<uint32_t>(zero_common_arg + common_rt::FILL_VALID_COLS));
        fill_padding = class_walk.any_partial();
    }
    constexpr uint32_t class_table_arg = zero_common_arg + common_rt::FILL_CLASS_TABLES;
    const tt_l1_ptr ClassRuns* class_runs =
        reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(class_table_arg));
    // zero the class zero runs of the next block's slots (before the wait); true when a fill was issued
    auto fill_block_padding = [&](uint32_t block_extent) -> bool {
        if constexpr (zero_fill_in_writer) {
            if (fill_padding) {
                return partial_tile::zero_block_padding(
                    class_walk, class_runs, get_read_ptr(cb_tile_block), block_extent, tile_bytes);
            }
        }
        return false;
    };

    if constexpr (!repeat_walk) {
        const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t block_extent =
                (block_idx == num_blocks - 1) ? num_tiles - block_idx * block_tiles : block_tiles;

            // ===== store_tile_block =====
            bool filled;
            {
                MaybeDeviceZoneScope("wr_fill");  // writer zero fill of the slots' class zero runs (issue only)
                filled = fill_block_padding(block_extent);
            }
            // the block's slots and its first page's NoC address are known before the data: off the critical path
            const uint32_t block_base = get_read_ptr(cb_tile_block);
            uint64_t dst_noc_addr = out_accessor.get_noc_addr(dst_page);
            {
                MaybeDeviceZoneScope("wr_wait");  // starved: the producer has not pushed the (first sub-)block
                cb_wait_front(
                    cb_tile_block, push_tiles);  // nominal count (CB ring-wrap invariant); the first sub-block
                if (filled) {
                    noc_async_read_barrier();  // this RISC's padding fill has landed
                }
            }
            {
                MaybeDeviceZoneScope("wr_issue");  // every write issued (streaming: includes the later sub-block waits)
                if constexpr (stagger_width != 0) {
                    // from slot (core index mod extent), wrapping; slot t is page dst_page + t
                    const uint32_t core_idx = get_relative_logical_y() * stagger_width + get_relative_logical_x();
                    uint32_t t = core_idx % block_extent;
                    for (uint32_t i = 0; i < block_extent; ++i) {
                        noc_async_write<tile_bytes>(
                            block_base + t * tile_bytes, out_accessor.get_noc_addr(dst_page + t), tile_bytes);
                        t = t + 1 == block_extent ? 0 : t + 1;
                    }
                    dst_page += block_extent;
                } else {
                    uint32_t waited = push_tiles;
                    for (uint32_t t = 0; t < block_extent; ++t) {
                        if constexpr (stream) {
                            if (t == waited) {
                                waited += push_tiles;
                                cb_wait_front(cb_tile_block, waited);  // cumulative: sub-block t / push_tiles
                            }
                        }
                        noc_async_write<tile_bytes>(block_base + t * tile_bytes, dst_noc_addr, tile_bytes);
                        dst_noc_addr = out_accessor.get_noc_addr(++dst_page);  // the next page, while this write is out
                    }
                }
            }
            if constexpr (stream) {
                cb_wait_front(
                    cb_tile_block, block_tiles);  // a ragged block's trailing (empty) sub-blocks, before the pop
            }
            {
                MaybeDeviceZoneScope("wr_flush");  // the block's writes have left L1
                noc_async_writes_flushed();        // slot bytes have left L1: safe to hand the slots back
            }
            cb_pop_front(cb_tile_block, block_tiles);
        }
    } else {
        const uint32_t num_repeat_dims = get_common_arg_val<uint32_t>(common_rt::NUM_REPEAT_DIMS);
        uint32_t remaining = num_tiles;  // output tiles of this core

        const uint32_t num_blocks = (num_slots + block_tiles - 1) / block_tiles;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t block_extent =
                (block_idx == num_blocks - 1) ? num_slots - block_idx * block_tiles : block_tiles;

            // ===== store_tile_block (repeat) =====
            bool filled;
            {
                MaybeDeviceZoneScope("wr_fill");  // writer zero fill of the slots' class zero runs (issue only)
                filled = fill_block_padding(block_extent);
            }
            // the block's slots and its first page's NoC address are known before the data: off the critical path
            const uint32_t block_base = get_read_ptr(cb_tile_block);
            uint64_t dst_noc_addr = out_accessor.get_noc_addr(dst_page);
            {
                MaybeDeviceZoneScope("wr_wait");  // starved: the producer has not pushed the (first sub-)block
                cb_wait_front(
                    cb_tile_block, push_tiles);  // nominal count (CB ring-wrap invariant); the first sub-block
                if (filled) {
                    noc_async_read_barrier();  // this RISC's padding fill has landed
                }
            }
            {
                MaybeDeviceZoneScope("wr_issue");  // every write issued (streaming: includes the later sub-block waits)
                uint32_t waited = push_tiles;
                for (uint32_t s = 0; s < block_extent; ++s) {
                    if constexpr (stream) {
                        if (s == waited) {
                            waited += push_tiles;
                            cb_wait_front(cb_tile_block, waited);  // cumulative: sub-block s / push_tiles
                        }
                    }
                    const uint32_t slot_addr = block_base + s * tile_bytes;
                    // every page of the slot's repeat group that this core owns
                    while (true) {
                        noc_async_write<tile_bytes>(slot_addr, dst_noc_addr, tile_bytes);
                        if (--remaining == 0) {
                            break;
                        }
                        // advance the odometer: a step adds the dim's stride; a carry rewinds the dim and steps the
                        // next
                        uint32_t d = 0;
                        for (; d < MAX_WALK_RANK; ++d) {
                            const uint32_t stride_d = walk_stride[d];
                            dst_page += stride_d;
                            const uint32_t extent_d = walk_extent[d];
                            if (++walk_idx[d] < extent_d) {
                                break;
                            }
                            walk_idx[d] = 0;
                            dst_page -= extent_d * stride_d;
                        }
                        dst_noc_addr = out_accessor.get_noc_addr(dst_page);  // the next page, while this write is out
                        if (d >= num_repeat_dims) {
                            break;  // the step left the repeat dims: the next page belongs to the next source tile
                        }
                    }
                }
            }
            if constexpr (stream) {
                cb_wait_front(
                    cb_tile_block, block_tiles);  // a ragged block's trailing (empty) sub-blocks, before the pop
            }
            {
                MaybeDeviceZoneScope("wr_flush");  // the block's writes have left L1
                noc_async_writes_flushed();        // slot bytes have left L1: safe to hand the slots back
            }
            cb_pop_front(cb_tile_block, block_tiles);
        }
    }
    {
        MaybeDeviceZoneScope("wr_barrier");  // the last writes' acks
        noc_async_write_barrier();
    }
}

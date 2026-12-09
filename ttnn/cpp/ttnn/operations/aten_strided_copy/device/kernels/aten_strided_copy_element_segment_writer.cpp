// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy writer, element gather SEGMENT mechanism with halves = 2: the tile_copy writer (store_tile_block,
// REPEAT_WALK = 0) that also GATHERS rows [split, rows) of every output tile (element_segment_common.hpp), on BRISC /
// NoC1, while the reader (aten_strided_copy_element_segment_reader.cpp) gathers rows [0, split). It is otherwise idle
// until the reader's push (Perf 1: nhwc_to_nchw int32 5.1 -> 4.2 us from the split alone).
//
// Per block:
//   walk_block + gather(half 1) straight into the block's slots (its read pointer sits on them: it flushed and popped
//   their previous contents; the reader writes other rows of the same slots), its own staging half of cb_src_staging.
//   The class zero fill (ZERO_FILL_IN_WRITER) of the slots rides the gather's pre-barrier hook: issued after this
//   RISC's first staging reads, landed by their barrier (Perf 2: it no longer delays the reads). The slot classes and
//   the first page come from the gather's own walk (no class walk, no divisions of its own).
//   On a one-tile core, a class whose last zero run ends the page (e.g. 3.5 KiB of an 8 x 8 int32 tile) has that
//   suffix written straight to the output page from MEM_ZEROS in the same hook, under the staging latency, and the
//   slot write stops before it: the end-of-kernel write burst shrinks to the data part. Carve-out (measured): cores of
//   more than one tile keep whole-page writes — there the early DRAM writes stall this RISC on write back-pressure in
//   the middle of its gather (nhwc_to_nchw with 256 channels, int32: +4-5 %).
//   cb_wait_front(block_tiles): the reader's rows + tails have landed
//   one write per tile, one noc_async_writes_flushed, cb_pop_front
//
// Compile-time args: the op's writer args (REPEAT_WALK must be 0, no stagger, one push per block) + [index of the
// element gather reader's common args inside this kernel's common args, cb_src_staging, stage_tiles per RISC, src
// accessor args]. Common args: the op writer's (only dst_addr is read; the class tables come from the reader's copy),
// then the reader's.
//
// Raw dataflow, no kernel_lib helper (op_design.md -> API Mapping; the gather is the reader's mechanism). The zero
// suffix is a noc_async_write from MEM_ZEROS to a runtime offset inside the output page: no helper writes a
// runtime-sized zero range to a page offset.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "element_segment_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::tile_writer_ct;
namespace tail_ct = aten_strided_copy::segment_writer_tail_ct;
constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_IN);
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
static_assert(get_compile_time_arg_val(ct::REPEAT_WALK) == 0, "REPEAT_WALK writers keep the op's writer");
constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);
constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;
static_assert(start_from_core_index, "the gather half derives its start on the core");
static_assert(get_compile_time_arg_val(ct::STAGGER_WIDTH) == 0, "no bank stagger");
static_assert(get_compile_time_arg_val(ct::PUSH_TILES) == block_tiles, "one push per block");
constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
constexpr uint32_t X = out_args.next_compile_time_args_offset();
constexpr uint32_t reader_arg0 = get_compile_time_arg_val(X + tail_ct::READER_ARG0);
constexpr uint32_t cb_src_staging = get_compile_time_arg_val(X + tail_ct::CB_STAGING);
constexpr uint32_t stage_tiles = get_compile_time_arg_val(X + tail_ct::STAGE_TILES);
constexpr auto src_args = TensorAccessorArgs<X + tail_ct::COUNT>();

struct Cfg {
    static constexpr uint32_t tile_bytes = ::tile_bytes;
    static constexpr uint32_t block_tiles = ::block_tiles;
    static constexpr uint32_t MAX_WALK_RANK = ::MAX_WALK_RANK;
    static constexpr uint32_t MAX_DATA_RUNS = ::MAX_DATA_RUNS;
    static constexpr uint32_t MAX_ZERO_RUNS = ::MAX_ZERO_RUNS;
    static constexpr uint32_t ROW_PARTIAL = ::ROW_PARTIAL;
    static constexpr uint32_t COL_PARTIAL = ::COL_PARTIAL;
    static constexpr bool start_from_core_index = true;
    static constexpr uint32_t num_slots = stage_tiles < 64 ? stage_tiles : 64;
    static constexpr uint32_t plan_cap = 128;
    static constexpr uint32_t halves = 2;
};
}  // namespace

void kernel_main() {
    // a page-suffix zero write ahead of the data, only on cores of at most this many tiles (see the head comment)
    constexpr uint32_t EARLY_PAD_MAX_TILES = 1;
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(aten_strided_copy::tile_writer_common::DST_ADDR);
    const auto out_accessor = TensorAccessor(out_args, dst_addr, tile_bytes);

    // the gather half: the reader's common args, this RISC's own staging half
    const uint32_t src_addr =
        get_common_arg_val<uint32_t>(reader_arg0 + aten_strided_copy::element_reader_common::SRC_ADDR);
    const auto src_accessor = TensorAccessor(src_args, src_addr, tile_bytes);
    element_segment::Gather<Cfg, decltype(src_accessor)> g;
    {
        MaybeDeviceZoneScope("wr_init");
        g.template init<reader_arg0>(&src_accessor, get_write_ptr(cb_src_staging) + stage_tiles * tile_bytes);
    }
    const uint32_t num_tiles = g.num_tiles;
    uint32_t dst_page = g.first_tile;  // walk order = dst page order
    const bool early_pad = zero_fill_in_writer && num_tiles <= EARLY_PAD_MAX_TILES;

    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = (block_idx == num_blocks - 1) ? num_tiles - block_idx * block_tiles : block_tiles;
        const uint32_t block_base = get_read_ptr(cb_tile_block);
        {
            MaybeDeviceZoneScope("wr_gather");  // this RISC's rows: stage, (fill / suffix in the hook), copy
            g.walk_block(block_extent);
            const bool pending = g.gather(block_base, block_extent, 1, [&]() {
                if constexpr (zero_fill_in_writer) {
                    MaybeDeviceZoneScope("wr_fill");  // the slots' class zero runs (+ page suffixes): issue only
                    bool zeros_state = false;
                    for (uint32_t t = 0; t < block_extent; ++t) {
                        const uint32_t cls = g.tile_class[t];
                        if (cls == 0) {
                            continue;
                        }
                        const auto& runs = g.class_runs[cls - 1];
                        uint32_t n_fill = runs.n_zero;
                        if (early_pad) {
                            const uint32_t sfx = g.pad_suffix(cls);
                            if (sfx != tile_bytes) {
                                --n_fill;  // the suffix goes to the page, not the slot
                                g.write_pad_suffix(out_accessor.get_noc_addr(dst_page + t), sfx);
                            }
                        }
                        if (n_fill != 0 && !zeros_state) {
                            noc_async_read_set_state(get_noc_addr(MEM_ZEROS_BASE));
                            zeros_state = true;
                        }
                        const uint32_t slot = block_base + t * tile_bytes;
                        for (uint32_t i = 0; i < n_fill; ++i) {
                            uint32_t d = slot + partial_tile::run_start(runs.zero[i]);
                            uint32_t remaining = partial_tile::run_length(runs.zero[i]);
                            while (remaining > MEM_ZEROS_SIZE) {
                                noc_async_read_with_state(MEM_ZEROS_BASE, d, MEM_ZEROS_SIZE);
                                d += MEM_ZEROS_SIZE;
                                remaining -= MEM_ZEROS_SIZE;
                            }
                            noc_async_read_with_state(MEM_ZEROS_BASE, d, remaining);
                        }
                    }
                }
            });
            if (pending) {
                noc_async_read_barrier();  // no epoch on this RISC: the fill has not landed yet
            }
        }
        uint64_t dst_noc_addr = out_accessor.get_noc_addr(dst_page);
        {
            MaybeDeviceZoneScope("wr_wait");
            cb_wait_front(cb_tile_block, block_tiles);
        }
        {
            MaybeDeviceZoneScope("wr_issue");
            for (uint32_t t = 0; t < block_extent; ++t) {
                const uint32_t cls = g.tile_class[t];
                const uint32_t bytes = early_pad && cls != 0 ? g.pad_suffix(cls) : tile_bytes;  // suffix already out
                noc_async_write<tile_bytes>(block_base + t * tile_bytes, dst_noc_addr, bytes);
                dst_noc_addr = out_accessor.get_noc_addr(++dst_page);
            }
        }
        {
            MaybeDeviceZoneScope("wr_flush");
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_tile_block, block_tiles);
    }
    {
        MaybeDeviceZoneScope("wr_barrier");
        noc_async_write_barrier();
    }
}

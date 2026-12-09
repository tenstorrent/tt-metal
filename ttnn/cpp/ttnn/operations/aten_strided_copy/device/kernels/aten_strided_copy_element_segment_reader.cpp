// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy reader, element gather SEGMENT mechanism (element_gather_tile at a shift that is not a multiple of
// 16; element_gather_general always) — block operation `gather_tile_block`, on element_segment_common.hpp. Runs on
// NCRISC / NoC0 (ReaderConfigDescriptor). halves = 2: this RISC gathers rows [0, split) of every output tile and the
// writer (aten_strided_copy_element_segment_writer.cpp) the rest; halves = 1: this RISC gathers everything and the
// writer is the tile_copy writer (a transpose stage or a repeat walk sits behind it).
//
// Per block: cb_reserve_back(block_tiles); walk the block; gather (this half's column tails, then epochs of
// stage / barrier / replayed RISC copies); the class zero runs unless the writer fills them; cb_push_back(block_tiles).
//
// Compile-time args: the element gather FACE reader's layout (aten_strided_copy_program_descriptor.py), then the src
// accessor args, then halves. Common args: the same as the FACE reader's.
//
// Raw dataflow, no kernel_lib helper: RISC element copies have no helper (an element shift below 16 B is not NoC-legal)
// and the staging reads are runtime-sized face bands, while the local-copy / read helpers fix the size at compile time.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "element_segment_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::element_reader_ct;
constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_OUT);  // tile_transpose: cb_src_tiles
constexpr uint32_t cb_src_staging = get_compile_time_arg_val(ct::CB_STAGING);
constexpr uint32_t stage_tiles = get_compile_time_arg_val(ct::STAGE_TILES);  // staged-tile slots of this RISC
constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
static_assert(get_compile_time_arg_val(ct::FACE_MODE) == 0, "SEGMENT mechanism only (FACE: the gather reader)");
constexpr auto src_args = TensorAccessorArgs<ct::COUNT>();
constexpr uint32_t halves = get_compile_time_arg_val(src_args.next_compile_time_args_offset());

struct Cfg {
    static constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    static constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    static constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);
    static constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);
    static constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
    static constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
    static constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
    static constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;
    static constexpr uint32_t num_slots = stage_tiles < 64 ? stage_tiles : 64;
    static constexpr uint32_t plan_cap = 128;
    static constexpr uint32_t halves = ::halves;
};
}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(aten_strided_copy::element_reader_common::SRC_ADDR);
    const auto src_accessor = TensorAccessor(src_args, src_addr, Cfg::tile_bytes);
    element_segment::Gather<Cfg, decltype(src_accessor)> g;
    {
        MaybeDeviceZoneScope("rd_init");                                   // common args, start derivation
        g.template init<0>(&src_accessor, get_write_ptr(cb_src_staging));  // staging [0, stage_tiles) tiles
    }
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t num_blocks = (g.num_tiles + Cfg::block_tiles - 1) / Cfg::block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent =
            (block_idx == num_blocks - 1) ? g.num_tiles - block_idx * Cfg::block_tiles : Cfg::block_tiles;
        {
            MaybeDeviceZoneScope("rd_reserve");                // back-pressure: the consumer has not freed the slots
            cb_reserve_back(cb_tile_block, Cfg::block_tiles);  // nominal count (CB ring-wrap invariant)
        }
        const uint32_t block_base = get_write_ptr(cb_tile_block);
        {
            MaybeDeviceZoneScope("rd_walk");  // the block's tiles: start positions + classes
            g.walk_block(block_extent);
        }
        bool pending = false;
        {
            MaybeDeviceZoneScope("rd_segment");  // this half: tails, then epochs of stage + barrier + RISC copies
            pending = g.gather(block_base, block_extent, 0);
        }
        const bool reader_zero_runs = !zero_fill_in_writer && g.partial_tiles != 0;
        if (reader_zero_runs || pending) {
            MaybeDeviceZoneScope("rd_pad");  // the class zero runs (no writer fill): issue + barrier
            if (reader_zero_runs) {
                noc_async_read_set_state(zeros_noc_addr);
                for (uint32_t t = 0; t < block_extent; ++t) {
                    if (g.tile_class[t] != 0) {
                        partial_tile::zero_class_runs(
                            block_base + t * Cfg::tile_bytes, g.class_runs[g.tile_class[t] - 1]);
                    }
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(
            cb_tile_block, Cfg::block_tiles);  // nominal count; unused pages of a ragged block are never written
    }
}

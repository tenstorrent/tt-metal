// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Row reader (NCRISC / NoC0) of the ROW_MAJOR -> TILE regimes: load_rows_block.
//
// A block's tile-rows land in cb_row_stage as 32-row tile-rows (block_cols_tiles tile pages each),
// the tilize input of the compute kernel: one read per live row carrying the block's live bytes of
// that row. Per block: one reserve of the nominal block, one read barrier, one push.
// condition_for_bfp8 (packer_tilize): before the push the live rows are conditioned for the bfp8
// packer (condition_block_for_bfp8). A bf16 output (row_major_to_tile) is a byte copy: the reader
// never touches the bytes, so its RISC needs no cache maintenance either.
//
// Zones (G6_STAGE_ZONES builds only): per block, the reserve wait and the load each have a zone; the read
// barrier is a sum zone (TT_METAL_PROFILER_SUM).

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_row_issue.hpp"
#include "g6_to_layout_bfp8_condition.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

using namespace g6_to_layout;
namespace dkl = dataflow_kernel_lib;

namespace {

constexpr uint32_t cb_row_stage = get_compile_time_arg_val(Geometry::next_ct_arg + 0);
constexpr bool condition_for_bfp8 = get_compile_time_arg_val(Geometry::next_ct_arg + 1) != 0;
// Minimum cycles between two row reads (row_issue::ReadPacer); the host sets it for an L1 source.
constexpr uint32_t row_read_gap = get_compile_time_arg_val(Geometry::next_ct_arg + 2);
// Blocks whose reads are on the wire at once (1: issue, full barrier, push; 2: each
// block's reads carry a transaction id and block k + 1 is issued before block k is waited).
constexpr uint32_t blocks_in_flight = get_compile_time_arg_val(Geometry::next_ct_arg + 3);
// Reads the pacer lets through unpaced after idle time.
constexpr uint32_t burst_rows = get_compile_time_arg_val(Geometry::next_ct_arg + 4);
// 1: the gap scales with each block's row segment (a partial block's shorter rows are paced by their
// bytes, not as full rows).
constexpr bool pace_by_bytes = get_compile_time_arg_val(Geometry::next_ct_arg + 5) != 0;
constexpr uint32_t input_args_offset = Geometry::next_ct_arg + 6;
// The row the host's gap is computed for: the live bytes of a full block row.
constexpr uint32_t full_row_bytes = (Geometry::width * DATUM_BYTES < Geometry::stage_row_bytes)
                                        ? Geometry::width * DATUM_BYTES
                                        : Geometry::stage_row_bytes;
using Pacer = row_issue::ReadPacer<row_read_gap, burst_rows>;

constexpr uint32_t block_tiles = Geometry::block_rows_tiles * Geometry::block_cols_tiles;
constexpr bool zero_group_tails = condition_for_bfp8 && Geometry::width % FACE_HW != 0;

// Live rows of block tile-row i -> stage rows 0.., one read each (g6_to_layout_row_issue.hpp).
template <typename Accessor>
FORCE_INLINE void load_tile_row(const Block& block, uint32_t i, uint32_t stage, const Accessor& input, Pacer& pacer) {
    const uint32_t g = block.tile_row + i;
    row_issue::read_rows(
        input,
        first_row_page_of(g),
        live_rows_of(g),
        block.col * TILE_ROW_BYTES,
        row_segment_bytes(block),
        stage,
        Geometry::stage_row_bytes,
        pacer);
}

// The conditioning itself lives in g6_to_layout_bfp8_condition.hpp (shared with the writer, which takes
// part of the rows under BFP8DM_SPLIT).
// Conditions block `blk` (the reader's running block count, from 1) at `stage`; the NoC has written the
// stage (read barrier done). Under BFP8DM_SPLIT the writer conditions live rows [mid, live) meanwhile.
FORCE_INLINE void condition_block_for_bfp8(const Block& block, uint32_t stage, uint32_t blk) {
    // The NoC wrote the stage; this RISC may hold lines of an earlier block at these addresses.
    invalidate_l1_cache();
    const uint32_t live = bfp8::block_live_rows(block);
#if defined(BFP8DM_SPLIT)
    if (bfp8::split_block(live)) {
        const uint32_t mid = bfp8::split_mid(live);
        *bfp8::sem_ptr(bfp8::SEM_STAGE) = stage;
        bfp8::fence();
        *bfp8::sem_ptr(bfp8::SEM_GO) = blk;
        {
            G6_ZONE("condition_block_for_bfp8");
            bfp8::condition_rows<zero_group_tails>(block, stage, 0, mid);
        }
        {
            G6_ZONE("wait_writer_condition");
            while (*bfp8::sem_ptr(bfp8::SEM_DONE) != blk) {
            }
        }
        invalidate_l1_cache();
        return;
    }
#endif
    {
        G6_ZONE("condition_block_for_bfp8");
        bfp8::condition_rows<zero_group_tails>(block, stage, 0, live);
    }
    // Drain the stores before the unpacker reads the stage.
    invalidate_l1_cache();
}

template <typename Accessor>
FORCE_INLINE void load_for_tilize(uint32_t tile_begin, uint32_t num_tiles, const Accessor& input) {
    BlockWalk blocks{tile_begin, tile_begin + num_tiles};
    Block block;
    Pacer pacer;
    uint32_t blk = 0;
    while (blocks.next(block)) {
        ++blk;
        {
            G6_ZONE("reserve_row_stage");
            cb_reserve_back(cb_row_stage, block_tiles);
        }
        const uint32_t stage = get_write_ptr(cb_row_stage);
        {
            G6_ZONE("load_rows_block");
            if constexpr (pace_by_bytes) {
                pacer.set_segment(row_segment_bytes(block), full_row_bytes);
            }
            for (uint32_t i = 0; i < block.rows; ++i) {
                load_tile_row(block, i, stage + i * Geometry::stage_tile_row_bytes, input, pacer);
            }
            {
                G6_ZONE_SUM1("row_stage_read_barrier");
                noc_async_read_barrier();
            }
            if constexpr (condition_for_bfp8) {
                condition_block_for_bfp8(block, stage, blk);
            }
        }
        // The nominal block every time: the compute kernel and the ring stay block-aligned.
        cb_push_back(cb_row_stage, block_tiles);
    }
}

// Two blocks on the wire (L1 sources whose row reads need both NoCs, see to_tile_reads on the host).
// Block k's reads are tagged with transaction id 1 or 2 (alternating); block k + 1 is reserved and
// issued before block k is waited (dkl::async_read_barrier_with_trid), so block k's read latency (the
// tail of its 32 row reads) overlaps block k + 1's issue instead of stalling the reader once per block.
// The two in-flight blocks sit at the write pointer and the slot after it (cb_row_stage holds >= 3
// blocks, so the compute can hold a third); a block is pushed when its own id has drained. The rows go
// through row_issue::read_rows, whose stateful command leaves the id register alone. Measured with the
// host's fair-share pacing (Perf 2, device kernel ns, same process): c38 29,083 -> 23,644, c30 8,659 ->
// 8,281.
template <typename Accessor>
FORCE_INLINE void load_for_tilize_pipelined(uint32_t tile_begin, uint32_t num_tiles, const Accessor& input) {
    constexpr uint32_t block_bytes = block_tiles * TILE_BYTES;
    BlockWalk blocks{tile_begin, tile_begin + num_tiles};
    Block block;
    Block prev{};
    uint32_t prev_stage = 0;
    uint32_t prev_trid = 0;
    uint32_t trid = 1;
    bool have_prev = false;
    uint32_t blk = 0;
    Pacer pacer;
    Noc noc;
    while (blocks.next(block)) {
        uint32_t stage;
        {
            G6_ZONE("reserve_row_stage");
            // The in-flight block (at the write pointer) and this one.
            cb_reserve_back(cb_row_stage, have_prev ? 2 * block_tiles : block_tiles);
            stage = get_write_ptr(cb_row_stage);
            if (have_prev) {
                stage += block_bytes;
                const auto& cb = get_local_cb_interface(cb_row_stage);
                if (stage >= cb.fifo_limit) {
                    stage -= cb.fifo_size;
                }
            }
        }
        {
            G6_ZONE("load_rows_block");
            if constexpr (pace_by_bytes) {
                pacer.set_segment(row_segment_bytes(block), full_row_bytes);
            }
            dkl::set_read_trid(noc, trid);
            for (uint32_t i = 0; i < block.rows; ++i) {
                load_tile_row(block, i, stage + i * Geometry::stage_tile_row_bytes, input, pacer);
            }
        }
        if (have_prev) {
            {
                G6_ZONE("wait_prev_block");
                dkl::async_read_barrier_with_trid(noc, prev_trid);
            }
            if constexpr (condition_for_bfp8) {
                condition_block_for_bfp8(prev, prev_stage, ++blk);
            }
            cb_push_back(cb_row_stage, block_tiles);
        }
        prev = block;
        prev_stage = stage;
        prev_trid = trid;
        trid = 3 - trid;
        have_prev = true;
    }
    if (have_prev) {
        dkl::async_read_barrier_with_trid(noc, prev_trid);
        if constexpr (condition_for_bfp8) {
            condition_block_for_bfp8(prev, prev_stage, ++blk);
        }
        cb_push_back(cb_row_stage, block_tiles);
    }
    // Leave the read command buffer untagged for whatever runs next on this core.
    dkl::set_read_trid(noc, 0);
    noc_async_read_barrier();
}

#if defined(BFP8DM_HELPERS)
// packer_tilize with row helpers (the core's one block; g6_to_layout_row_helper.cpp): this core reads and
// conditions live rows [0, own_rows) itself; n_parts helper RISCs write the rest into the stage and count
// on SEM_PARTS. Runtime args after (tile_begin, num_tiles): own_rows, n_parts, n_helper_cores, then the
// NoC x, y of each helper core, which may write into the stage once this kernel runs (SEM_READY).
template <typename Accessor>
FORCE_INLINE void load_for_tilize_helped(uint32_t tile_begin, uint32_t num_tiles, const Accessor& input) {
    const uint32_t own_rows = get_arg_val<uint32_t>(2);
    const uint32_t n_parts = get_arg_val<uint32_t>(3);
    const uint32_t n_helpers = get_arg_val<uint32_t>(4);
    BlockWalk blocks{tile_begin, tile_begin + num_tiles};
    Block block;
    if (!blocks.next(block)) {
        return;
    }
    Pacer pacer;
    cb_reserve_back(cb_row_stage, block_tiles);
    const uint32_t stage = get_write_ptr(cb_row_stage);
#if defined(BFP8DM_PART_FLAGS)
    const uint32_t flags = get_write_ptr(bfp8::CB_PART_FLAGS);
    for (uint32_t k = 0; k < n_parts; ++k) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags + k * bfp8::FLAG_SLOT_BYTES) = 0;
    }
    bfp8::fence();
#endif
    {
        G6_ZONE("load_own_rows");
        uint32_t f = 0;
        for (uint32_t i = 0; i < block.rows && f < own_rows; ++i) {
            const uint32_t g = block.tile_row + i;
            const uint32_t live = live_rows_of(g);
            const uint32_t b = own_rows < f + live ? own_rows - f : live;
            row_issue::read_rows(
                input,
                first_row_page_of(g),
                b,
                block.col * TILE_ROW_BYTES,
                row_segment_bytes(block),
                stage + i * Geometry::stage_tile_row_bytes,
                Geometry::stage_row_bytes,
                pacer);
            f += live;
        }
    }
    {
        // While the own rows are on the wire: the helpers may now write into the stage.
        G6_ZONE("signal_helpers");
        const uint32_t ready = get_semaphore(bfp8::SEM_READY);
        for (uint32_t h = 0; h < n_helpers; ++h) {
            noc_semaphore_inc(
                get_noc_addr(get_arg_val<uint32_t>(5 + 2 * h), get_arg_val<uint32_t>(6 + 2 * h), ready), 1);
        }
    }
    {
        G6_ZONE("own_rows_barrier");
        noc_async_read_barrier();
    }
    invalidate_l1_cache();
    {
        G6_ZONE("condition_block_for_bfp8");
        bfp8::condition_rows<zero_group_tails>(block, stage, 0, own_rows);
    }
    {
        G6_ZONE("wait_helper_parts");
#if defined(BFP8DM_PART_FLAGS)
        for (uint32_t k = 0; k < n_parts; ++k) {
            while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags + k * bfp8::FLAG_SLOT_BYTES) != 1) {
            }
        }
#else
        while (*bfp8::sem_ptr(bfp8::SEM_PARTS) != n_parts) {
        }
#endif
    }
    invalidate_l1_cache();
    cb_push_back(cb_row_stage, block_tiles);
    noc_async_atomic_barrier();
}
#endif

}  // namespace

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<input_args_offset>();
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const auto input = TensorAccessor(input_args, input_addr);

    G6_ZONE("g6_row_reader");
#if defined(BFP8DM_HELPERS)
    if constexpr (condition_for_bfp8) {
        load_for_tilize_helped(tile_begin, num_tiles, input);
        return;
    }
#endif
    if constexpr (blocks_in_flight > 1) {
        load_for_tilize_pipelined(tile_begin, num_tiles, input);
    } else {
        load_for_tilize(tile_begin, num_tiles, input);
    }
}

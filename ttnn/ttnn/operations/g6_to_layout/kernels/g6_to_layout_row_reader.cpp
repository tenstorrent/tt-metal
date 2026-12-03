// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Row reader (NCRISC / NoC0) of the ROW_MAJOR -> TILE regimes: load_rows_block.
//
// A block's tile-rows land in cb_row_stage as 32-row tile-rows (block_cols_tiles tile pages each),
// the tilize input of the compute kernel: one read per live row carrying the block's live bytes of
// that row. Per block: one reserve of the nominal block, one read barrier, one push.
// condition_for_bfp8 (packer_tilize, and row_major_to_tile with H or W not a multiple of 32 unless
// TO_TILE_PADDING_UNWRITTEN: the output's tile padding is stock's zeros either way): when W % 16 != 0, before the push
// the group tails after each row's last value are zeroed, and with W % 32 != 0 or H % 32 != 0 the rest of the tile
// padding too (condition_block_for_bfp8), so the groups and the padding are those of stock's zero-padded tilize.
// Otherwise (W % 16 == 0, and a bf16 output, row_major_to_tile) the reader
// never touches the bytes, so its RISC needs no cache maintenance either.
//
// Zones (G6_STAGE_ZONES builds only): per block, the reserve wait and the load each have a zone; the read
// barrier is a sum zone (TT_METAL_PROFILER_SUM).

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "g6_to_layout_zones.hpp"
#include "g6_to_layout_block_walk.hpp"
#include "g6_to_layout_row_issue.hpp"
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
// A bfp8 exponent group: the 16 values of one face row.
constexpr uint32_t GROUP_BYTES = FACE_ROW_BYTES;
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

// packer_tilize with W % 16 != 0: the CPU zeroes the bytes after each live row's last value up to the
// end of its 16-value exponent group, so a group's shared exponent is set by live values only. Only the
// block holding the tensor's last tile column has such a tail.
// packer_tilize with W % 32 != 0 or H % 32 != 0: the rest of the tile padding (the groups past a row's
// last value, and the rows past a tile-row's live rows) is zeroed over the NoC, so the padding of every
// output tile is bfp8 zero like stock's zero-padded tilize (the stage holds stale bytes of earlier
// blocks there). Only real tile-rows are zeroed: the nominal block's filler tile-rows are never written.
constexpr bool zero_padding = condition_for_bfp8 && (Geometry::width % TILE_HW != 0 || Geometry::height % TILE_HW != 0);
constexpr bool reader_conditions = zero_group_tails || zero_padding;

// Issued right after the block's reserve, before its row reads (disjoint bytes of the stage).
FORCE_INLINE void issue_padding_zeros(const Block& block, uint32_t stage) {
    Noc noc;
    const uint32_t live_bytes = row_segment_bytes(block);
    // Past the CPU-zeroed group tail; GROUP_BYTES-aligned, so the NoC alignment holds.
    const uint32_t tail_begin = (live_bytes + GROUP_BYTES - 1) / GROUP_BYTES * GROUP_BYTES;
    const uint32_t tiles_bytes = block.cols * TILE_ROW_BYTES;
    for (uint32_t i = 0; i < block.rows; ++i) {
        const uint32_t live_rows = live_rows_of(block.tile_row + i);
        const uint32_t tile_row = stage + i * Geometry::stage_tile_row_bytes;
        if (tail_begin < tiles_bytes) {
            for (uint32_t r = 0; r < live_rows; ++r) {
                noc.async_write_zeros(
                    CoreLocalMem<uint32_t>(tile_row + r * Geometry::stage_row_bytes + tail_begin),
                    tiles_bytes - tail_begin);
            }
        }
        if (live_rows < TILE_HW) {
            noc.async_write_zeros(
                CoreLocalMem<uint32_t>(tile_row + live_rows * Geometry::stage_row_bytes),
                (TILE_HW - live_rows) * Geometry::stage_row_bytes);
        }
    }
}

// After the block's read barrier: the padding zeros have landed (issued with the reads, so they overlap
// the read latency) and the CPU group tails are zeroed. On BH a zero is a NoC loopback read, so the
// pipelined path issues a block's zeros under the block's transaction id and its trid barrier covers
// them (zeros_barrier = false); write_zeros_l1_barrier would wait for the next block's reads too.
template <bool zeros_barrier = true>
FORCE_INLINE void condition_block_for_bfp8(const Block& block, uint32_t stage) {
    if constexpr (zero_padding && zeros_barrier) {
        Noc noc;
        noc.write_zeros_l1_barrier();
    }
    if constexpr (!zero_group_tails) {
        return;
    }
    if (block.col + block.cols != Geometry::tensor_cols_tiles) {
        return;
    }
    const uint32_t segment_bytes = row_segment_bytes(block);
    const uint32_t group_end = (segment_bytes + GROUP_BYTES - 1) / GROUP_BYTES * GROUP_BYTES;
    for (uint32_t i = 0; i < block.rows; ++i) {
        const uint32_t live_rows = live_rows_of(block.tile_row + i);
        uint32_t row = stage + i * Geometry::stage_tile_row_bytes;
        for (uint32_t r = 0; r < live_rows; ++r) {
            tt_l1_ptr uint16_t* datums = reinterpret_cast<tt_l1_ptr uint16_t*>(row);
            for (uint32_t b = segment_bytes; b < group_end; b += DATUM_BYTES) {
                datums[b / DATUM_BYTES] = 0;
            }
            row += Geometry::stage_row_bytes;
        }
    }
}

template <typename Accessor>
FORCE_INLINE void load_for_tilize(uint32_t tile_begin, uint32_t num_tiles, const Accessor& input) {
    BlockWalk blocks{tile_begin, tile_begin + num_tiles};
    Block block;
    Pacer pacer;
    while (blocks.next(block)) {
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
            if constexpr (zero_padding) {
                issue_padding_zeros(block, stage);
            }
            for (uint32_t i = 0; i < block.rows; ++i) {
                load_tile_row(block, i, stage + i * Geometry::stage_tile_row_bytes, input, pacer);
            }
            {
                G6_ZONE_SUM1("row_stage_read_barrier");
                noc_async_read_barrier();
            }
            if constexpr (reader_conditions) {
                // The NoC wrote the stage; this RISC may hold lines of an earlier block at these addresses.
                invalidate_l1_cache();
                {
                    G6_ZONE("condition_block_for_bfp8");
                    condition_block_for_bfp8(block, stage);
                }
                // Drain the stores before the unpacker reads the stage.
                invalidate_l1_cache();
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
            if constexpr (zero_padding) {
                issue_padding_zeros(block, stage);
            }
            for (uint32_t i = 0; i < block.rows; ++i) {
                load_tile_row(block, i, stage + i * Geometry::stage_tile_row_bytes, input, pacer);
            }
        }
        if (have_prev) {
            {
                G6_ZONE("wait_prev_block");
                dkl::async_read_barrier_with_trid(noc, prev_trid);
            }
            if constexpr (reader_conditions) {
                invalidate_l1_cache();
                condition_block_for_bfp8<false>(prev, prev_stage);
                invalidate_l1_cache();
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
        if constexpr (reader_conditions) {
            invalidate_l1_cache();
            condition_block_for_bfp8<false>(prev, prev_stage);
            invalidate_l1_cache();
        }
        cb_push_back(cb_row_stage, block_tiles);
    }
    // Leave the read command buffer untagged for whatever runs next on this core.
    dkl::set_read_trid(noc, 0);
    noc_async_read_barrier();
}

}  // namespace

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<input_args_offset>();
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const auto input = TensorAccessor(input_args, input_addr);

    G6_ZONE("g6_row_reader");
    if constexpr (blocks_in_flight > 1) {
        load_for_tilize_pipelined(tile_begin, num_tiles, input);
    } else {
        load_for_tilize(tile_begin, num_tiles, input);
    }
}

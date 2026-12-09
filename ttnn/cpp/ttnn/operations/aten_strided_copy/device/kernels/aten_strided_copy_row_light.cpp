// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy, the light row_gather path (Perf 2; row_light_common.hpp): one data-movement kernel for the
// row_gather views whose output tiles each have ONE valid row, its row 0 = one 32-element piece = the face-0 row and
// the face-1 row of one source tile row (decode head splits, last-token slices, single-row selects). Runs ALONE on
// BRISC / NoC1 (WriterConfigDescriptor): no NCRISC kernel, no circular-buffer handshake.
//
// Per block of a core's tiles (one block for <= BLOCK_TILES_CAP tiles per core):
//   walk: each tile's source tile + in-tile row; its slot address shifted (< 64 B) so that row 0 is congruent to the
//         source row mod NOC_DRAM_READ_ALIGNMENT_BYTES -> both face-row reads go straight from DRAM into the tile
//         (Blackhole 64-B DRAM read rule; with 4-byte dtypes every shift is 0);
//   reads issued first, then the tile's class zero runs filled from MEM_ZEROS (local reads, disjoint from the row-0
//         bytes, overlapping the DRAM latency) and the output page addresses computed;
//   one read barrier (column-partial tiles: their padding columns zeroed after it, + a second barrier);
//   one whole-tile write per tile from slot + shift; one write barrier at the end.
//
// Helper bypass / why this path exists (measured, perf_experiments/decode_lean, Blackhole p150b): the row_gather reader
// + writer (and row_gather::gather_rows with its dataflow_kernel_lib::set_read_state / read_with_state local moves)
// cost the Qwen3 decode head split bf16 2.81 us; this kernel 1.52 us. With one row per tile there is no band to share
// and no second row for the writer to gather, so the band plan, its cb_gather_plan handoff, the transaction-id chunks
// and the staging -> local-move chain were pure bookkeeping on the critical path; the slot shift removes the staging
// (and with it the local-copy helper calls). The slot shift needs the tile at a per-tile L1 address, so it cannot feed
// a compute stage that reads CB pages at fixed addresses: transposed light views keep row_gather. Measured and
// rejected: a reader
// -> writer split with the handoff (+0.1-0.2 us), the same single kernel on NCRISC / NoC0 (write acks 276-420 ns vs
// ~210-264 on NoC1), assembling the output in DRAM by disjoint writes (every core's zero writes contend with the reads:
// read latency 0.2 -> 0.65 us), early zero writes of faces 2-3 (flat).
//
// Compile-time args: [tile_bytes, MAX_WALK_RANK, cb_slots (L1 scratch, never pushed), block_tiles, pitch (tile_bytes +
// 64: room for the shift), ROW_PARTIAL, COL_PARTIAL, MAX_DATA_RUNS, MAX_ZERO_RUNS, src accessor args, dst accessor
// args]. Common args: row_light_common.hpp.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "partial_tile_common.hpp"
#include "row_light_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::light_ct;
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
constexpr uint32_t R = get_compile_time_arg_val(ct::MAX_WALK_RANK);
constexpr uint32_t cb_slots = get_compile_time_arg_val(ct::CB_SLOTS);  // L1 scratch for the slots (never pushed)
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t pitch = get_compile_time_arg_val(ct::PITCH);  // tile_bytes + 64: room for the shift
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
constexpr uint32_t SRC_CT = ct::COUNT;

constexpr uint32_t face_bytes = tile_bytes / (tt::constants::TILE_HW / tt::constants::FACE_HW);
constexpr uint32_t face_row_bytes = face_bytes / row_light::FACE_DIM;
constexpr uint32_t elem_bytes = face_row_bytes / row_light::FACE_DIM;
constexpr uint32_t A = row_light::DRAM_ALIGN;
static_assert(
    pitch >= tile_bytes + A - NOC_L1_READ_ALIGNMENT_BYTES,
    "a slot holds the tile at any L1-aligned shift below the DRAM read alignment");
using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
}  // namespace

void kernel_main() {
    using Args = row_light::Args<R, ClassRuns::WORDS>;
    constexpr auto src_args = TensorAccessorArgs<SRC_CT>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

    row_light::Walk<R, ClassRuns::WORDS> walk;
    uint32_t first = 0;
    uint32_t num_tiles;
    {
        MaybeDeviceZoneScope("lt_init");  // common args + this core's start (table; digits only on multi-tile cores)
        num_tiles = walk.init(&first);
    }
    if (num_tiles == 0) {
        return;  // an idle core of the kernel's core set (whole grid rows)
    }
    const uint32_t src_tile_cols = get_common_arg_val<uint32_t>(Args::STC);
    const uint32_t src_tiles_per_matrix = get_common_arg_val<uint32_t>(Args::STPM);
    const uint32_t valid_cols = get_common_arg_val<uint32_t>(Args::VALID_COLS);
    const uint32_t last_tc = get_common_arg_val<uint32_t>(Args::NTC) - 1;
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(Args::SRC_ADDR), tile_bytes);
    const auto dst = TensorAccessor(dst_args, get_common_arg_val<uint32_t>(Args::DST_ADDR), tile_bytes);
    const tt_l1_ptr ClassRuns* class_runs =
        reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(Args::CLASS));

    // column-partial tiles (the last tile column, cols < 32): the face-1 row is read only when cols > 16 (else it is a
    // class zero run); the padding columns of the valid row ("tail") are zeroed after the read barrier
    const bool col_view = valid_cols < row_light::TILE_DIM;
    const bool partial_right = valid_cols > row_light::FACE_DIM;
    const bool has_tail = col_view && valid_cols != row_light::FACE_DIM;
    const uint32_t tail_col = valid_cols & (row_light::FACE_DIM - 1);
    const uint32_t tail_offset = (partial_right ? face_bytes : 0) + tail_col * elem_bytes;
    const uint32_t tail_bytes = (row_light::FACE_DIM - tail_col) * elem_bytes;
    const uint64_t zeros_noc = get_noc_addr(MEM_ZEROS_BASE);

    uint32_t tile_addr[block_tiles];  // slot + shift: the tile's L1 address
    uint64_t dst_noc[block_tiles];
    uint8_t col_part[block_tiles];

    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    uint32_t page = first;  // output order: walk index = dst page
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t extent = b + 1 == num_blocks ? num_tiles - b * block_tiles : block_tiles;
        if (b != 0) {
            noc_async_writes_flushed();  // the previous block's tile writes have left the slots
        }
        const uint32_t base = get_write_ptr(cb_slots);
        uint32_t tails = 0;
        {
            MaybeDeviceZoneScope("lt_issue");  // walk + face-row reads + zero fill issued, write addresses
            for (uint32_t t = 0; t < extent; ++t) {
                const row_light::Pos& p = walk.p;
                const uint32_t tile = p.m * src_tiles_per_matrix + (p.row / row_light::TILE_DIM) * src_tile_cols +
                                      (p.col / row_light::TILE_DIM);
                const uint32_t srow = p.row & (row_light::TILE_DIM - 1);
                const uint32_t src_off =
                    (srow / row_light::FACE_DIM) * 2 * face_bytes + (srow % row_light::FACE_DIM) * face_row_bytes;
                const uint32_t slot = base + t * pitch;
                const uint32_t a = slot + ((src_off - slot) & (A - 1));  // row 0 congruent to the source mod 64
                tile_addr[t] = a;
                const bool cp = col_view && walk.idx[0] == last_tc;
                col_part[t] = cp;
                tails += cp;
                const uint64_t src_noc = src.get_noc_addr(tile, src_off);
                noc_async_read<face_bytes>(src_noc, a, face_row_bytes);
                if (!cp || partial_right) {
                    noc_async_read<face_bytes>(src_noc + face_bytes, a + face_bytes, face_row_bytes);
                }
                walk.step();
            }
            // the class zero runs of each tile (rows 1.., and face column 1 when cols <= 16), from MEM_ZEROS
            noc_async_read_set_state(zeros_noc);
            for (uint32_t t = 0; t < extent; ++t) {
                const uint32_t cls = ROW_PARTIAL | (col_part[t] ? COL_PARTIAL : 0);
                partial_tile::zero_class_runs(tile_addr[t], class_runs[cls - 1]);
                dst_noc[t] = dst.get_noc_addr(page + t);
            }
        }
        {
            MaybeDeviceZoneScope("lt_read_barrier");
            noc_async_read_barrier();
        }
        if (has_tail && tails != 0) {
            MaybeDeviceZoneScope("lt_tails");  // padding columns of the valid row, zeroed in L1, + barrier
            noc_async_read_set_state(zeros_noc);
            for (uint32_t t = 0; t < extent; ++t) {
                if (col_part[t]) {
                    const uint32_t d = tile_addr[t] + tail_offset;
                    noc_async_read_with_state(MEM_ZEROS_BASE + (d & (NOC_L1_READ_ALIGNMENT_BYTES - 1)), d, tail_bytes);
                }
            }
            noc_async_read_barrier();
        }
        {
            MaybeDeviceZoneScope("lt_write");  // whole tiles from slot + shift
            for (uint32_t t = 0; t < extent; ++t) {
                noc_async_write<tile_bytes>(tile_addr[t], dst_noc[t], tile_bytes);
            }
        }
        page += extent;
    }
    {
        MaybeDeviceZoneScope("lt_write_barrier");
        noc_async_write_barrier();
    }
}

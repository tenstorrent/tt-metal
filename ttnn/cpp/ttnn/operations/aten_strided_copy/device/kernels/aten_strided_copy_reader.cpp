// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy reader, regime `tile_copy` — block operation `assemble_tile_block`.
// Runs on NCRISC / NoC0 (ReaderConfigDescriptor).
//
// Raw dataflow, no kernel_lib helper (op_design.md -> API Mapping -> Helpers considered and rejected):
// zero_tile/prepare_zero_tile zero a whole entry with a barrier per tile, while this op zeroes partial byte
// ranges batched with the data reads under one barrier per block; set_read_state/read_with_state need a
// compile-time transfer size, while the band, padding and column-tail sizes are per-view runtime values.
// The zero source is the firmware MEM_ZEROS region (the primitive behind Noc::async_write_zeros), read through
// the raw stateful loopback read: the zero pass programs the source once per block and then issues each
// MEM_ZEROS_SIZE-bounded piece with only its destination and size, instead of re-deriving the source per call.
//
// Per block of `block_tiles` output tiles (a ragged last block narrows only its transfers):
//   cb_reserve_back(block_tiles)
//   pass 1 — data: per tile, one whole-page DRAM read (full tile) or the valid face-row bands of its class
//            (partial tile), each at the SAME in-tile offset it occupies in the slot (Blackhole 64-B DRAM rule)
//   pass 2 — padding: zero every other byte of the partial tiles from MEM_ZEROS (disjoint from pass 1's bytes,
//            so both passes share one barrier). Only when ZERO_FILL_IN_WRITER = 0: otherwise the writer fills the
//            class zero runs into the block's slots before it waits on the block (partial_tile_common.hpp)
//   noc_async_read_barrier
//   column tails (padding columns inside the valid rows of column-partial tiles: they overlap pass 1's bytes, so
//   they follow the barrier) + a second barrier, only for a block that holds such tiles
//   cb_push_back(block_tiles)
//
// BANK_STAGGER (host knob; catalog `bank_stagger`): every core's range starts on a page multiple of its tile count,
// so all cores would issue the same bank at the same step; with the knob on, pass 1 first walks the block into a
// small table (source tile, class per slot), then issues the reads starting at slot (core index mod block extent) and
// wrapping, so at any step the grid's requests are spread over the banks. Same transactions, same L1 addresses.
//
// The tile walk: an odometer over MAX_WALK_RANK dims (dim 0 = output tile column, dim 1 = output tile row,
// dims 2.. = outer dims), each with a source-tile stride. A step only adds; a carry (once per dim extent)
// rewinds with one multiply. No per-tile division.
// Partial-tile byte runs come from a host-built table per class (no per-tile face arithmetic on the RISC).
// The core's range of the walk (tile count, source tile, walk digits) comes from per-core runtime args, or, with
// CORE_START_FROM_INDEX, from the host's per-core start table in the common args (Perf 2): a one-slot core reads its
// entry, a multi-slot core derives its other digits from its first walk position (one division per live walk dim).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "partial_tile_common.hpp"
#include "work_split_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::tile_reader_ct;
namespace common_rt = aten_strided_copy::tile_reader_common;  // common runtime-arg slots
// ---- compile-time: kernel-shape constants (host: the program factory, slots in aten_strided_copy_args.hpp) ----
constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_OUT);
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);  // walk-descriptor slots
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);  // data runs per partial-class table
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);  // zero runs per partial-class table
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);      // class bit: on the last tile row
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);      // class bit: on the last tile column
constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;  // no per-core args
constexpr uint32_t stagger_width = get_compile_time_arg_val(ct::STAGGER_WIDTH);  // BANK_STAGGER row width (0 = off)
constexpr uint32_t push_tiles = get_compile_time_arg_val(ct::PUSH_TILES);        // tiles per push (= block_tiles: off)
constexpr uint32_t SRC_ACCESSOR_CT_ARG = ct::COUNT;

// Streaming push (host knob STREAM_PUSH_TILES): the block's reads are still issued back to back, but sub-block s (its
// push_tiles slots) is tagged with transaction id 1 + s mod MAX_TRIDS and pushed as soon as its own reads land, so the
// consumer (transpose / writer, cumulative cb_wait_front) works on sub-block s while s + 1.. are still in flight. The
// host enables it only for blocks with no padding work on this RISC (no reader zero fill, no column tails).
constexpr bool stream = push_tiles < block_tiles;
constexpr uint32_t MAX_TRIDS = NOC_MAX_TRANSACTION_ID;  // ids 1..15 (0 = untagged)
static_assert(push_tiles >= 1 && block_tiles % push_tiles == 0);
static_assert(!stream || stagger_width == 0, "streaming push uses the in-order issue loop");

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;  // validate() refuses any other tile shape
constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
constexpr uint32_t NUM_FACES = tt::constants::TILE_HW / tt::constants::FACE_HW;
using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
static_assert(sizeof(ClassRuns) == ClassRuns::WORDS * sizeof(uint32_t));
// the common-arg offsets (aten_strided_copy_args.hpp) count the full walk slots and the class-table words
static_assert(MAX_WALK_RANK == aten_strided_copy::MAX_WALK_RANK);
static_assert(aten_strided_copy::NUM_PARTIAL_CLASSES * ClassRuns::WORDS == aten_strided_copy::CLASS_TABLES_WORDS);
}  // namespace

void kernel_main() {
    constexpr auto src_args = TensorAccessorArgs<SRC_ACCESSOR_CT_ARG>();

    constexpr uint32_t face_bytes = tile_bytes / NUM_FACES;
    constexpr uint32_t face_row_bytes = face_bytes / FACE_DIM;
    constexpr uint32_t elem_bytes = face_row_bytes / FACE_DIM;

    // ---- common runtime args: view geometry shared by every core ----
    const uint32_t src_addr = get_common_arg_val<uint32_t>(common_rt::SRC_ADDR);
    const uint32_t last_tile_valid_rows = get_common_arg_val<uint32_t>(common_rt::VALID_ROWS);
    const uint32_t last_tile_valid_cols = get_common_arg_val<uint32_t>(common_rt::VALID_COLS);
    constexpr uint32_t walk_extent_arg = common_rt::WALK_EXTENT;
    constexpr uint32_t walk_stride_arg = common_rt::WALK_STRIDE;
    constexpr uint32_t class_table_arg = common_rt::CLASS_TABLES;
    // CORE_START_FROM_INDEX: at common_rt::START [first source tile of the walk, repeat extent, SPLIT_ARGS], then the
    // start table

    // Walk extents / strides are read in place from the common-arg region: the odometer touches dim 0 per tile and
    // an outer dim only on a carry, so copying all MAX_WALK_RANK slots in the prologue costs more than it saves.
    const tt_l1_ptr uint32_t* walk_extent =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_extent_arg));
    const tt_l1_ptr uint32_t* walk_stride =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_stride_arg));
    // class_runs[c - 1] is the table of partial class c (1..3); full tiles (class 0) take the whole-page path.
    const tt_l1_ptr ClassRuns* class_runs =
        reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(class_table_arg));

    // ---- this core's contiguous range of the walk: its distinct source tiles (tile_copy_repeat: one per repeat
    // group touched; else one per output tile), the first one's source tile and walk digits ----
    uint32_t num_tiles;
    uint32_t src_tile;
    uint32_t walk_idx[MAX_WALK_RANK];
    if constexpr (start_from_core_index) {
        // Perf 2: the host's per-core start table (_reader_start_table, after the start args): entry (5 words) [slots,
        // source tile, digit 0, digit 1, first walk position]. A one-slot core runs no division and no split-arg load
        // (Blackhole's RISC data cache is off: every common-arg read is an uncached L1 load); K^T bf16 1999 -> 1835 ns.
        constexpr uint32_t ENT = aten_strided_copy::TILE_START_ENTRY;
        constexpr uint32_t table_arg = common_rt::START_TABLE;
        const tt_l1_ptr uint32_t* tab = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(table_arg));
        const tt_l1_ptr uint32_t* ent = tab + 1 + (get_relative_logical_y() * tab[0] + get_relative_logical_x()) * ENT;
        // the one-slot prefix first, unconditionally (independent loads issue back to back, not behind ent[0])
        num_tiles = ent[0];
        src_tile = ent[1];
        walk_idx[0] = ent[2];
        walk_idx[1] = ent[3];
        for (uint32_t d = 2; d < MAX_WALK_RANK; ++d) {
            walk_idx[d] = 0;
        }
        if (num_tiles > 1) {
            const uint32_t live = get_common_arg_val<uint32_t>(common_rt::LIVE_RANK);
            work_split::walk_digits<MAX_WALK_RANK>(ent[4], walk_extent, live, walk_idx);
        }
    } else {
        num_tiles = get_arg_val<uint32_t>(0);
        src_tile = get_arg_val<uint32_t>(1);
        for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
            walk_idx[d] = get_arg_val<uint32_t>(2 + d);
        }
    }

    const auto src_accessor = TensorAccessor(src_args, src_addr, tile_bytes);

    // Tile classes are fixed per view: a tile on the last tile column / row is partial when the view ends
    // mid-tile there.
    const uint32_t last_col_idx = walk_extent[0] - 1;
    const uint32_t last_row_idx = walk_extent[1] - 1;
    const uint32_t col_partial_flag = last_tile_valid_cols < TILE_DIM ? COL_PARTIAL : 0;
    const uint32_t row_partial_flag = last_tile_valid_rows < TILE_DIM ? ROW_PARTIAL : 0;
    // Column tails: none when cols == 16 (faces 1, 3 are zeroed whole by the class table, faces 0, 2 fully valid).
    const bool has_col_tails = col_partial_flag != 0 && last_tile_valid_cols != FACE_DIM;
    const uint32_t tail_face_col = last_tile_valid_cols & (FACE_DIM - 1);  // first padding column in its face
    const uint32_t tail_face_q = last_tile_valid_cols > FACE_DIM ? 1 : 0;  // face column holding the tail
    const uint32_t tail_bytes = (FACE_DIM - tail_face_col) * elem_bytes;
    const uint32_t tail_in_row_offset = tail_face_q * face_bytes + tail_face_col * elem_bytes;
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);

    uint8_t tile_class[block_tiles];  // class of each tile of the current block, for passes 2 and 3

    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = (block_idx == num_blocks - 1) ? num_tiles - block_idx * block_tiles : block_tiles;

        // ===== assemble_tile_block =====
        {
            MaybeDeviceZoneScope("rd_reserve");           // back-pressure: the consumer has not freed the slots
            cb_reserve_back(cb_tile_block, block_tiles);  // nominal count (CB ring-wrap invariant)
        }
        const uint32_t block_base = get_write_ptr(cb_tile_block);
        uint32_t partial_tiles = 0;
        uint32_t tail_tiles = 0;

        {
            MaybeDeviceZoneScope("rd_issue");  // walk + every read issued (data bands, reader zero fill)
            if constexpr (stagger_width != 0) {
                // BANK_STAGGER: walk the block into a table (source tile per slot), then issue from slot (core index
                // mod extent), wrapping
                uint32_t slot_tile[block_tiles];
                for (uint32_t t = 0; t < block_extent; ++t) {
                    const uint32_t cls = ((walk_idx[0] == last_col_idx) ? col_partial_flag : 0) |
                                         ((walk_idx[1] == last_row_idx) ? row_partial_flag : 0);
                    tile_class[t] = cls;
                    slot_tile[t] = src_tile;
                    if (cls != 0) {
                        ++partial_tiles;
                        tail_tiles += (cls & COL_PARTIAL) ? 1 : 0;
                    }
                    for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
                        const uint32_t stride_d = walk_stride[d];
                        src_tile += stride_d;
                        const uint32_t extent_d = walk_extent[d];
                        if (++walk_idx[d] < extent_d) {
                            break;
                        }
                        walk_idx[d] = 0;
                        src_tile -= extent_d * stride_d;
                    }
                }
                const uint32_t core_idx = get_relative_logical_y() * stagger_width + get_relative_logical_x();
                uint32_t t = core_idx % block_extent;
                for (uint32_t i = 0; i < block_extent; ++i) {
                    const uint32_t slot_addr = block_base + t * tile_bytes;
                    const uint64_t src_noc_addr = src_accessor.get_noc_addr(slot_tile[t]);
                    const uint32_t cls = tile_class[t];
                    if (cls == 0) {
                        noc_async_read<tile_bytes>(src_noc_addr, slot_addr, tile_bytes);
                    } else {
                        const tt_l1_ptr ClassRuns& runs = class_runs[cls - 1];
                        for (uint32_t k = 0; k < runs.n_data; ++k) {
                            const uint32_t start = partial_tile::run_start(runs.data[k]);
                            const uint32_t len = partial_tile::run_length(runs.data[k]);
                            noc_async_read<tile_bytes>(src_noc_addr + start, slot_addr + start, len);
                        }
                    }
                    t = t + 1 == block_extent ? 0 : t + 1;
                }
            } else {
                // pass 1: data (streaming: sub-block s under transaction id 1 + s mod MAX_TRIDS)
                uint32_t sub_left = 0;
                uint32_t trid = 0;
                for (uint32_t t = 0; t < block_extent; ++t) {
                    if constexpr (stream) {
                        if (sub_left == 0) {
                            trid = trid == MAX_TRIDS ? 1 : trid + 1;
                            noc_async_read_set_trid(trid);
                            sub_left = push_tiles;
                        }
                        --sub_left;
                    }
                    const uint32_t slot_addr = block_base + t * tile_bytes;
                    const uint64_t src_noc_addr = src_accessor.get_noc_addr(src_tile);
                    const uint32_t cls = ((walk_idx[0] == last_col_idx) ? col_partial_flag : 0) |
                                         ((walk_idx[1] == last_row_idx) ? row_partial_flag : 0);
                    tile_class[t] = cls;
                    if (cls == 0) {
                        noc_async_read<tile_bytes>(src_noc_addr, slot_addr, tile_bytes);
                    } else {
                        ++partial_tiles;
                        tail_tiles += (cls & COL_PARTIAL) ? 1 : 0;
                        const tt_l1_ptr ClassRuns& runs = class_runs[cls - 1];
                        for (uint32_t i = 0; i < runs.n_data; ++i) {
                            const uint32_t start = partial_tile::run_start(runs.data[i]);
                            const uint32_t len = partial_tile::run_length(runs.data[i]);
                            noc_async_read<tile_bytes>(src_noc_addr + start, slot_addr + start, len);
                        }
                    }

                    // advance the walk odometer: a step adds the dim's stride; a carry rewinds the dim (extent *
                    // stride, mod 2^32) and steps the next one
                    for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
                        const uint32_t stride_d = walk_stride[d];
                        src_tile += stride_d;
                        const uint32_t extent_d = walk_extent[d];
                        if (++walk_idx[d] < extent_d) {
                            break;
                        }
                        walk_idx[d] = 0;
                        src_tile -= extent_d * stride_d;
                    }
                }
            }

            // pass 2: padding bands of the partial tiles, from MEM_ZEROS (source programmed once per block), unless
            // the writer fills them
            if constexpr (!zero_fill_in_writer) {
                if (partial_tiles != 0) {
                    noc_async_read_set_state(zeros_noc_addr);
                    for (uint32_t t = 0; t < block_extent; ++t) {
                        const uint32_t cls = tile_class[t];
                        if (cls != 0) {
                            partial_tile::zero_class_runs(block_base + t * tile_bytes, class_runs[cls - 1]);
                        }
                    }
                }
            }
        }
        if constexpr (stream) {
            // push each sub-block once its own reads have landed (a ragged block's trailing sub-blocks carry no reads:
            // their barrier returns at once; the push stays nominal)
            MaybeDeviceZoneScope("rd_barrier");  // streaming: every sub-block's barrier + push
            noc_async_read_set_trid(0);
            for (uint32_t s = 0; s < block_tiles / push_tiles; ++s) {
                noc_async_read_barrier_with_trid(1 + s % MAX_TRIDS);
                cb_push_back(cb_tile_block, push_tiles);
            }
            continue;
        }
        {
            MaybeDeviceZoneScope("rd_barrier");
            noc_async_read_barrier();  // data + padding bands of the whole block
        }

        // pass 3: column tails. They overwrite bytes pass 1 wrote, so they follow the barrier. The source offset
        // matches the destination offset mod 16 (L1 loopback alignment rule). Without the writer fill, the read state
        // still points at MEM_ZEROS: pass 2 ran (a column-partial tile is a partial tile) and no read was issued since.
        if (has_col_tails && tail_tiles != 0) {
            MaybeDeviceZoneScope("rd_tails");  // column tails: issue + their barrier
            if constexpr (zero_fill_in_writer) {
                noc_async_read_set_state(zeros_noc_addr);
            }
            for (uint32_t t = 0; t < block_extent; ++t) {
                const uint32_t cls = tile_class[t];
                if ((cls & COL_PARTIAL) == 0) {
                    continue;
                }
                const uint32_t rows = (cls & ROW_PARTIAL) ? last_tile_valid_rows : TILE_DIM;
                const uint32_t row0_addr = block_base + t * tile_bytes + tail_in_row_offset;
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t dst =
                        row0_addr + (r / FACE_DIM) * 2 * face_bytes + (r & (FACE_DIM - 1)) * face_row_bytes;
                    noc_async_read_with_state(
                        MEM_ZEROS_BASE + (dst & (NOC_L1_READ_ALIGNMENT_BYTES - 1)), dst, tail_bytes);
                }
            }
            noc_async_read_barrier();
        }

        cb_push_back(cb_tile_block, block_tiles);  // nominal count; unused pages of a ragged block are never written
    }
}

// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm reader (NCRISC / NoC0), regimes `row_resident` and `width_split_combine`.
//
// width_split_combine (shard_input): the input is this core's own shard, already resident in L1 and backing
// cb_input_tiles -- nothing is read; the shard's tile-rows are handed to compute with one push. The affine
// operands stay interleaved: this core reads only its own width slice (core_first_width_tile onwards).
// width_split_combine on an interleaved input (a logical width split): load_block as in row_resident, of this
// core's width slice only -- tile-row r of the slice is the pages r * tensor_width_tiles +
// core_first_width_tile + [0, block_width_tiles) of the tensor. A slice narrower than the group's pitch (the
// last one) leaves the tail of each row of the resident block unused (input_row_stride > block_width_tiles).
//
// Block schedule (op_design.md):
//   load_block(b)  : this_block_height x block_width_tiles input tiles -> cb_input_tiles. The reads of one
//                    tile-row are issued back to back, one barrier per read_batch_tiles (= one tile-row by
//                    default), one push per tile-row, so a block always starts on a ring block boundary.
//                    read_trid_depth > 1: the tile-rows of a block carry rolling transaction ids instead, so
//                    that many rows are on the wire at once (still one push per tile-row, in order).
//                    GLN_ABLATE_READ (a profiling build define, never set by the op) drops the input reads.
//   load_affine()  : once per kernel, issued AFTER block 0's reads (they gate compute; the affine operands are
//                    needed only by normalize_block, so their reads run in the shadow of the statistics).
//                    One barrier and one push of block_width_tiles per operand; the issue order is rotated per
//                    core (affine_rotation) because every core reads the same pages. Under affine_broadcast
//                    the writer kernel owns load_affine and has_weight / has_bias are 0 here
//                    (gen_layer_norm_affine.hpp).
//   mask           : the 0/1 row-0 mask of the last width tile, once per kernel (reduce_mask_valid columns
//                    valid; 0 = no mask tile). A float32 input with an aligned width still gets a tile: its
//                    SFPU reduce waits for the scaler operand without reading it.
//
//   ROW_MAJOR input (row_major): load_block delivers sticks instead -- the kernel-lib stick reader fills
//                    cb_input_sticks one tile-row (block_width_tiles tile-sized pages = 32 sticks, one barrier)
//                    at a time, one call per run of tile-rows inside an image (gen_layer_norm_sticks.hpp);
//                    compute tilizes them into the resident block. cb_input_tiles is compute's own then.
//   ROW_MAJOR weight / bias (affine_sticks): gen_layer_norm_affine.hpp.
//   bfloat8_b input: the mask tile is written in the input's block format (below).
//   ROW_MAJOR input in width_split_combine (a logical width split): the same, of this core's width slice of
//                    every stick (the helper's byte offset inside a page).
//   Residual (has_residual): compute owns cb_input_tiles (the sum s = x + r is the resident block) and this
//                    kernel streams x and r to it instead -- one continuous stream of the core's tiles in
//                    page order, residual_batch_tiles of each per read barrier into cb_input_stream /
//                    cb_residual_stream (only the core's last batch is short, so a batch never wraps its
//                    ring). On resident shards both streams ARE the shards: one push each, no read.
//                    ROW_MAJOR input: x arrives as sticks; behind a block's sticks this kernel streams the
//                    block's tiles of r (a TILE tensor) into cb_residual_stream.
//
// Raw NoC reads: no kernel-lib helper reads tile pages of an interleaved tensor into a CB (op_design.md,
// "Helpers considered and rejected"); the TensorAccessor loop is the documented mechanism.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "adopt_compat_dataflow.hpp"  // adopt-eval shim
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp"

#include "gen_layer_norm_affine.hpp"
#include "gen_layer_norm_padding.hpp"
#include "gen_layer_norm_sticks.hpp"
#include "aten_layer_norm_args.hpp"

// Per-stage device-profiler zones around the block operations (MaybeDeviceZoneScope: PERMANENT, free when the
// profiler is off; see perf_instrumentation.hpp). Zones per tile-row stay bounded by the core's tile-rows.
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {

namespace ct = aten_layer_norm::reader_ct;

constexpr uint32_t cb_input_tiles = aten_layer_norm::cb::INPUT_TILES;
constexpr uint32_t cb_reduce_mask = aten_layer_norm::cb::REDUCE_MASK;
constexpr uint32_t cb_input_stream = aten_layer_norm::cb::INPUT_STREAM;  // residual pre-add: x on its way to the add
// residual pre-add: r on its way to the add
constexpr uint32_t cb_residual_stream = aten_layer_norm::cb::RESIDUAL_STREAM;

constexpr uint32_t block_height = get_compile_time_arg_val(ct::BLOCK_HEIGHT);
constexpr uint32_t block_width_tiles = get_compile_time_arg_val(ct::BLOCK_WIDTH_TILES);
constexpr uint32_t read_batch_tiles = get_compile_time_arg_val(ct::READ_BATCH_TILES);
constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;  // operands THIS kernel loads
constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
constexpr uint32_t reduce_mask_valid = get_compile_time_arg_val(ct::REDUCE_MASK_VALID);
constexpr bool shard_input = get_compile_time_arg_val(ct::SHARD_INPUT) != 0;
// tile pitch of a tile-row in cb_input_tiles
constexpr uint32_t input_row_stride = get_compile_time_arg_val(ct::INPUT_ROW_STRIDE);
constexpr bool row_major = get_compile_time_arg_val(ct::ROW_MAJOR) != 0;          // the input tensor is ROW_MAJOR
constexpr uint32_t image_height = get_compile_time_arg_val(ct::IMAGE_HEIGHT);     // H: rows per image
constexpr bool affine_sticks = get_compile_time_arg_val(ct::AFFINE_STICKS) != 0;  // weight / bias are ROW_MAJOR sticks
// != 0: zero the bias lanes past them
constexpr uint32_t bias_valid_columns = get_compile_time_arg_val(ct::BIAS_VALID_COLUMNS);
// page pitch of a tile-row in the tensor
constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(ct::TENSOR_WIDTH_TILES);
constexpr bool has_residual = get_compile_time_arg_val(ct::HAS_RESIDUAL) != 0;
// tiles of x and of r per barrier
constexpr uint32_t residual_batch_tiles = get_compile_time_arg_val(ct::RESIDUAL_BATCH_TILES);
// load_block, TILE input: tile-rows of a block kept on the wire at once (rolling transaction ids). 1 = one
// drain-everything barrier per tile-row.
constexpr uint32_t read_trid_depth = get_compile_time_arg_val(ct::READ_TRID_DEPTH);
// load_block, TILE input (Plan.input_push_tiles): a tile-row's reads are still issued back to back, but tagged
// in batches of this many tiles (one transaction id per batch) and each batch is pushed as soon as it has
// landed, so compute's row_mean_block runs under the read instead of behind it. 0 = one barrier and one push
// per tile-row. The host keeps the batches of a row within the transaction ids there are.
constexpr uint32_t input_push_tiles = get_compile_time_arg_val(ct::INPUT_PUSH_TILES);
static_assert(input_push_tiles == 0 || read_trid_depth == 1, "one use of the transaction ids at a time");
static_assert(
    input_push_tiles == 0 || (block_width_tiles + input_push_tiles - 1) / input_push_tiles <= NOC_MAX_TRANSACTION_ID,
    "a tile-row has more push batches than there are transaction ids");
static_assert(input_push_tiles == 0 || input_row_stride == block_width_tiles, "batches cover the whole row pitch");
// Read waves (Plan.read_waves): the cores take turns at the input's first block instead of issuing every read at
// once -- a core of wave w waits for a semaphore that the core in front of it (wave w - 1, its neighbour in the
// work split) raises when its own block 0 has landed. The memory serves the same bytes in the same total time,
// but wave after wave, so the waves compute and write one behind the other instead of landing their writes on
// it all together. Self-timed: no delay constant. Wave 0 starts at once.
constexpr bool read_waves = get_compile_time_arg_val(ct::READ_WAVES) != 0;
constexpr uint32_t read_wave_sem_id = get_compile_time_arg_val(ct::READ_WAVE_SEM_ID);
// Tiles of block 0 that have landed when the turn is handed on (Plan knob WAVE_RELEASE_TILES; streamed pushes
// only): the next wave's reads then overlap the tail of this one's instead of starting behind it. 0 = the whole
// block (the turn is handed on behind it).
constexpr uint32_t wave_release_tiles = get_compile_time_arg_val(ct::WAVE_RELEASE_TILES);

// Valid columns of the last width tile of this core's slice when the padding columns behind them are zeroed as
// the tiles land (Plan knob SANITIZE_PADDING, gen_layer_norm_padding.hpp; 0 = nothing to zero: an aligned
// width, a slice without the tensor's last width tile, or the exact path, which selects around the padding in DEST
// itself: aten_layer_norm Refinement 3). On a resident shard the combine kernel zeroes them
// in the shard and hands the shard to compute (its RISC is idle while this one prepares the mask).
constexpr uint32_t sanitize_columns = get_compile_time_arg_val(ct::SANITIZE_COLUMNS);
static_assert(sanitize_columns == 0 || reduce_mask_valid != 0, "a partial width has a mask tile");

// weight / bias have the shape of a group of k >= 2 dims (aten_layer_norm Refinement 5): load_affine reads whole
// tiles instead of row 0 of each page.
constexpr bool affine_whole_tiles = get_compile_time_arg_val(ct::AFFINE_WHOLE_TILES) != 0;

constexpr auto input_args = TensorAccessorArgs<ct::COUNT>();
[[maybe_unused]] constexpr auto weight_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
[[maybe_unused]] constexpr auto bias_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
[[maybe_unused]] constexpr auto residual_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();

// The 0/1 row-0 mask of the partial-width mean for a bfloat8_b input. The reduce helper folds the last width
// tile as input x mask under ONE data-format configuration, so the mask carries the input's format, and
// prepare_reduce_mask writes Float16_b / Float32 only (helper gap; closing it = a Bfp8_b branch there). Same
// pattern as that helper, in the block format: the tile is zeroed over the NoC, then only row 0 of each face
// is written -- its shared exponent and the mantissas of the valid columns.
//   Bfp8_b tile: one exponent byte per face row (faces x 16 rows), then one byte per value, face after face;
//   a value is sign (1 bit) + mantissa (7 bits, hidden bit explicit); 1.0 = exponent 127, mantissa 0x40.
template <uint32_t cb_mask>
FORCE_INLINE void prepare_block_float_reduce_mask(uint32_t valid_columns) {
    constexpr uint32_t faces = 4;
    constexpr uint32_t faces_per_tile_row = 2;
    constexpr uint32_t face_rows = 16;
    constexpr uint32_t face_columns = 16;
    constexpr uint32_t exponent_bytes = faces * face_rows;
    constexpr uint8_t exponent_of_one = 127;
    constexpr uint8_t mantissa_of_one = 0x40;

    DataflowBuffer mask(cb_mask);
    mask.reserve_back(1);
    volatile tt_l1_ptr uint8_t* tile = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(mask.get_write_ptr());
    Noc noc;
    noc.async_write_zeros(mask, get_tile_size(cb_mask));
    noc.write_zeros_l1_barrier();
    for (uint32_t face = 0; face < faces; ++face) {
        const uint32_t first_column = (face % faces_per_tile_row) * face_columns;
        if (valid_columns <= first_column) {
            continue;
        }
        const uint32_t columns =
            valid_columns - first_column < face_columns ? valid_columns - first_column : face_columns;
        tile[face * face_rows] = exponent_of_one;
        volatile tt_l1_ptr uint8_t* row0 = tile + exponent_bytes + face * face_rows * face_columns;
        for (uint32_t column = 0; column < columns; ++column) {
            row0[column] = mantissa_of_one;
        }
    }
    mask.push_back(1);
}

// The last width tile of a tile-row that has landed at `row_l1` (block_width_tiles pages of `cb`).
template <uint32_t cb>
FORCE_INLINE void sanitize_row_tail([[maybe_unused]] uint32_t row_l1) {
    if constexpr (sanitize_columns != 0) {
        gen_layer_norm::zero_padding_columns<cb>(
            row_l1 + (block_width_tiles - 1) * get_tile_size(cb), sanitize_columns);
    }
}

}  // namespace

void kernel_main() {
    using namespace aten_layer_norm;
    const uint32_t core_first_tile_row = get_arg_val<uint32_t>(reader_rt::FIRST_TILE_ROW);
    const uint32_t core_tile_rows = get_arg_val<uint32_t>(reader_rt::TILE_ROWS);
    [[maybe_unused]] const uint32_t affine_rotation = get_arg_val<uint32_t>(reader_rt::AFFINE_ROTATION);
    // First width tile of this core's slice (0 when the core holds whole rows): input pages and affine pages.
    [[maybe_unused]] const uint32_t core_first_width_tile = get_arg_val<uint32_t>(reader_rt::FIRST_WIDTH_TILE);
    // Read waves: this core waits for its turn / hands the turn to the core at (wave_next_x, wave_next_y).
    [[maybe_unused]] const bool wave_waits = read_waves && get_arg_val<uint32_t>(reader_rt::WAVE_WAITS) != 0;
    [[maybe_unused]] const bool wave_signals = read_waves && get_arg_val<uint32_t>(reader_rt::WAVE_SIGNALS) != 0;
    [[maybe_unused]] const uint32_t wave_next_x = read_waves ? get_arg_val<uint32_t>(reader_rt::WAVE_NEXT_X) : 0;
    [[maybe_unused]] const uint32_t wave_next_y = read_waves ? get_arg_val<uint32_t>(reader_rt::WAVE_NEXT_Y) : 0;

    [[maybe_unused]] const uint32_t input_addr = get_common_arg_val<uint32_t>(reader_common::INPUT_ADDR);
    [[maybe_unused]] const uint32_t weight_addr = get_common_arg_val<uint32_t>(reader_common::WEIGHT_ADDR);
    [[maybe_unused]] const uint32_t bias_addr = get_common_arg_val<uint32_t>(reader_common::BIAS_ADDR);
    [[maybe_unused]] const uint32_t residual_addr = get_common_arg_val<uint32_t>(reader_common::RESIDUAL_ADDR);

    if constexpr (shard_input && sanitize_columns != 0 && !has_residual) {
        // This RISC's share of the padding of a resident shard (the lower half of every last width tile; the
        // combine kernel zeroes the rest and hands the shard to compute). In front of the mask: the reduce
        // that reads those tiles first waits for the mask tile.
        const uint32_t shard_l1 = get_write_ptr(cb_input_tiles);  // the shard's base: nothing is pushed here
        for (uint32_t r = 0; r < core_tile_rows; ++r) {
            gen_layer_norm::zero_padding_rows<cb_input_tiles>(
                shard_l1 + (r * input_row_stride + block_width_tiles - 1) * get_tile_size(cb_input_tiles),
                sanitize_columns,
                gen_layer_norm::padding_lower_half);
        }
    }
    if constexpr (reduce_mask_valid != 0) {
        if constexpr (get_dataformat(cb_reduce_mask) == DataFormat::Bfp8_b) {
            prepare_block_float_reduce_mask<cb_reduce_mask>(reduce_mask_valid);
        } else {
            dataflow_kernel_lib::prepare_reduce_mask<cb_reduce_mask, ckernel::ReduceDim::REDUCE_ROW>(reduce_mask_valid);
        }
    }

    const auto load_affine = [&]() {
        gen_layer_norm::load_affine<has_weight, has_bias, affine_sticks, bias_valid_columns, affine_whole_tiles>(
            gen_layer_norm::NoAffineMcast{},
            weight_args,
            weight_addr,
            bias_args,
            bias_addr,
            block_width_tiles,
            affine_rotation,
            core_first_width_tile);
    };

    if constexpr (shard_input) {
        // ---- load_block: the shard is resident; hand every tile-row of it to compute, then the affine slice.
        // sanitize_columns: the combine kernel zeroes the padding columns in the shard and makes the pushes.
        if constexpr (sanitize_columns == 0) {
            const uint32_t shard_pages = core_tile_rows * input_row_stride;
            if constexpr (has_residual) {
                // x and r are both resident shards; compute adds them into the resident block.
                cb_reserve_back(cb_input_stream, shard_pages);
                cb_push_back(cb_input_stream, shard_pages);
                cb_reserve_back(cb_residual_stream, shard_pages);
                cb_push_back(cb_residual_stream, shard_pages);
            } else {
                cb_reserve_back(cb_input_tiles, shard_pages);
                cb_push_back(cb_input_tiles, shard_pages);
            }
        }
        load_affine();
        return;
    }

    const uint32_t num_blocks_this_core = (core_tile_rows + block_height - 1) / block_height;
    if constexpr (row_major) {
        // ---- load_block, ROW_MAJOR: the sticks of the block's tile-rows; load_affine behind block 0 ----
        // A page of the tensor is a whole stick; this core reads its width slice of it (the whole stick in
        // row_resident: block_width_tiles == tensor_width_tiles, core_first_width_tile == 0).
        constexpr uint32_t stick_bytes_per_tile =
            get_tile_size(gen_layer_norm::cb_input_sticks) / gen_layer_norm::sticks_per_tile_row;
        constexpr uint32_t stick_bytes = block_width_tiles * stick_bytes_per_tile;
        const auto input_accessor = TensorAccessor(input_args, input_addr, tensor_width_tiles * stick_bytes_per_tile);
        const uint32_t slice_offset = core_first_width_tile * stick_bytes_per_tile;
        // Residual (a TILE tensor): behind a block's sticks, the tiles of r for the block, residual_batch_tiles
        // per barrier; compute adds them to the tilized block in place. A batch ends at the block's end and at
        // the ring's end, so it is always one linear run of pages.
        [[maybe_unused]] constexpr uint32_t residual_tile_bytes = get_tile_size(cb_residual_stream);
        [[maybe_unused]] const auto residual_accessor =
            TensorAccessor(residual_args, residual_addr, residual_tile_bytes);
        [[maybe_unused]] uint32_t residual_ring_position = 0;
        uint32_t tile_row = core_first_tile_row;
        uint32_t rows_left = core_tile_rows;
        for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
            const uint32_t this_block_height = rows_left < block_height ? rows_left : block_height;
            gen_layer_norm::for_each_stick_run(
                image_height, tile_row, this_block_height, [&](uint32_t first_stick, uint32_t num_sticks) {
                    dataflow_kernel_lib::read_sticks_for_tilize<gen_layer_norm::cb_input_sticks>(
                        input_accessor, num_sticks, stick_bytes, first_stick, slice_offset);
                });
            if constexpr (has_residual) {
                const uint32_t ring_pages = get_local_cb_interface(cb_residual_stream).fifo_num_pages;
                uint32_t page = tile_row * tensor_width_tiles + core_first_width_tile;
                uint32_t column = 0;  // within this core's slice of the row
                uint32_t tiles_left = this_block_height * block_width_tiles;
                while (tiles_left != 0) {
                    uint32_t batch = tiles_left < residual_batch_tiles ? tiles_left : residual_batch_tiles;
                    if (batch > ring_pages - residual_ring_position) {
                        batch = ring_pages - residual_ring_position;
                    }
                    cb_reserve_back(cb_residual_stream, batch);
                    uint32_t residual_l1 = get_write_ptr(cb_residual_stream);
                    for (uint32_t k = 0; k < batch; ++k) {
                        noc_async_read(residual_accessor.get_noc_addr(page), residual_l1, residual_tile_bytes);
                        residual_l1 += residual_tile_bytes;
                        ++page;
                        if (++column == block_width_tiles) {  // next tile-row of the slice
                            column = 0;
                            page += tensor_width_tiles - block_width_tiles;
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_residual_stream, batch);
                    tiles_left -= batch;
                    residual_ring_position += batch;
                    if (residual_ring_position == ring_pages) {
                        residual_ring_position = 0;
                    }
                }
            }
            tile_row += this_block_height;
            rows_left -= this_block_height;
            if (block_idx == 0) {
                load_affine();
            }
        }
        return;  // the helper ends every tile-row with a read barrier (BB-03)
    }

    if constexpr (has_residual) {
        // ---- load_block, residual: x and r as one stream of batches; load_affine behind block 0's tiles ----
        // x and r each in its own format (the residual may have another float dtype than the input).
        constexpr uint32_t tile_bytes = get_tile_size(cb_input_stream);
        constexpr uint32_t residual_tile_bytes = get_tile_size(cb_residual_stream);
        const auto input_accessor = TensorAccessor(input_args, input_addr, tile_bytes);
        const auto residual_accessor = TensorAccessor(residual_args, residual_addr, residual_tile_bytes);
        const uint32_t block_0_tiles =
            (core_tile_rows < block_height ? core_tile_rows : block_height) * block_width_tiles;
        uint32_t page = core_first_tile_row * tensor_width_tiles + core_first_width_tile;
        uint32_t column = 0;  // within this core's slice of the row
        uint32_t tiles_left = core_tile_rows * block_width_tiles;
        uint32_t tiles_issued = 0;
        bool affine_loaded = false;
        while (tiles_left != 0) {
            const uint32_t batch = tiles_left < residual_batch_tiles ? tiles_left : residual_batch_tiles;
            cb_reserve_back(cb_input_stream, batch);
            cb_reserve_back(cb_residual_stream, batch);
            uint32_t input_l1 = get_write_ptr(cb_input_stream);
            uint32_t residual_l1 = get_write_ptr(cb_residual_stream);
            [[maybe_unused]] const uint32_t batch_first_column = column;
            for (uint32_t k = 0; k < batch; ++k) {
                noc_async_read(input_accessor.get_noc_addr(page), input_l1, tile_bytes);
                noc_async_read(residual_accessor.get_noc_addr(page), residual_l1, residual_tile_bytes);
                input_l1 += tile_bytes;
                residual_l1 += residual_tile_bytes;
                ++page;
                if (++column == block_width_tiles) {  // next tile-row of the slice
                    column = 0;
                    page += tensor_width_tiles - block_width_tiles;
                }
            }
            noc_async_read_barrier();
            if constexpr (sanitize_columns != 0) {
                // The last width tiles of the batch (x and r): tile k is column (batch_first_column + k) of its row.
                for (uint32_t k = block_width_tiles - 1 - batch_first_column; k < batch; k += block_width_tiles) {
                    gen_layer_norm::zero_padding_columns<cb_input_stream>(
                        get_write_ptr(cb_input_stream) + k * tile_bytes, sanitize_columns);
                    gen_layer_norm::zero_padding_columns<cb_residual_stream>(
                        get_write_ptr(cb_residual_stream) + k * residual_tile_bytes, sanitize_columns);
                }
            }
            cb_push_back(cb_input_stream, batch);
            cb_push_back(cb_residual_stream, batch);
            tiles_left -= batch;
            tiles_issued += batch;
            if (!affine_loaded && tiles_issued >= block_0_tiles) {
                load_affine();
                affine_loaded = true;
            }
        }
        return;  // every read was followed by a barrier (BB-03)
    }

    const uint32_t input_tile_bytes = get_tile_size(cb_input_tiles);
    const auto input_accessor = TensorAccessor(input_args, input_addr, input_tile_bytes);

    // ---- read waves: wait for the core in front of this one in its chain ----
    [[maybe_unused]] Noc wave_noc;
    [[maybe_unused]] Semaphore<> wave_turn(read_wave_sem_id);
    if constexpr (read_waves) {
        if (wave_waits) {
            MaybeDeviceZoneScope("R-wave");
            wave_turn.wait_min(1);
        }
    }
    [[maybe_unused]] bool wave_turn_handed = false;
    const auto hand_wave_turn = [&] {
        if constexpr (read_waves) {
            if (wave_signals && !wave_turn_handed) {
                wave_turn.up(wave_noc, wave_next_x, wave_next_y, 1);
                wave_turn_handed = true;
            }
        }
    };

    uint32_t tile_row = core_first_tile_row;
    uint32_t rows_left = core_tile_rows;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        // ---- load_block ----
        const uint32_t this_block_height = rows_left < block_height ? rows_left : block_height;
        if constexpr (read_trid_depth > 1) {
            // Rolling transaction ids (`trid_double_issue`): tile-row r of the block carries id r % depth; its
            // reads stay on the wire while the row `depth` before it -- the same id -- is retired and pushed.
            // A block is contiguous in the ring, so a row issued ahead lands `in_flight` rows past the write
            // pointer (which only moves on a push); the window never crosses a block.
            Noc noc;
            const uint32_t row_bytes = input_row_stride * input_tile_bytes;
            for (uint32_t r = 0; r < this_block_height; ++r, ++tile_row) {
                const uint32_t trid = r % read_trid_depth + 1;
                if (r >= read_trid_depth) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                    sanitize_row_tail<cb_input_tiles>(get_write_ptr(cb_input_tiles));
                    cb_push_back(cb_input_tiles, input_row_stride);
                }
                const uint32_t in_flight = r < read_trid_depth ? r : read_trid_depth - 1;
                cb_reserve_back(cb_input_tiles, (in_flight + 1) * input_row_stride);
                const uint32_t l1_addr = get_write_ptr(cb_input_tiles) + in_flight * row_bytes;
                const uint32_t first_page = tile_row * tensor_width_tiles + core_first_width_tile;
                dataflow_kernel_lib::set_read_trid(noc, trid);
                for (uint32_t j = 0; j < block_width_tiles; ++j) {
                    noc_async_read(
                        input_accessor.get_noc_addr(first_page + j), l1_addr + j * input_tile_bytes, input_tile_bytes);
                }
            }
            const uint32_t first_pending =
                this_block_height > read_trid_depth ? this_block_height - read_trid_depth : 0;
            for (uint32_t r = first_pending; r < this_block_height; ++r) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, r % read_trid_depth + 1);
                sanitize_row_tail<cb_input_tiles>(get_write_ptr(cb_input_tiles));
                cb_push_back(cb_input_tiles, input_row_stride);
            }
            dataflow_kernel_lib::set_read_trid(noc, 0);  // the affine reads and their barrier are untagged
        } else if constexpr (input_push_tiles != 0) {
            MaybeDeviceZoneScope("R-input");
            Noc noc;
            for (uint32_t r = 0; r < this_block_height; ++r, ++tile_row) {
                cb_reserve_back(cb_input_tiles, block_width_tiles);
                const uint32_t l1_addr = get_write_ptr(cb_input_tiles);  // moves with every push below
                const uint32_t first_page = tile_row * tensor_width_tiles + core_first_width_tile;
                {
                    MaybeDeviceZoneScope("R-issue");  // the row's reads issued (RISC-serial)
                    for (uint32_t j = 0; j < block_width_tiles; ++j) {
                        if (j % input_push_tiles == 0) {
                            dataflow_kernel_lib::set_read_trid(noc, j / input_push_tiles + 1);
                        }
#ifndef GLN_ABLATE_READ
                        noc_async_read(
                            input_accessor.get_noc_addr(first_page + j),
                            l1_addr + j * input_tile_bytes,
                            input_tile_bytes);
#endif
                    }
                }
                MaybeDeviceZoneScope("R-land");  // the row's batches landed and pushed (barriers + pushes)
                for (uint32_t j = 0; j < block_width_tiles; j += input_push_tiles) {
                    const uint32_t tiles_left = block_width_tiles - j;
                    if (tiles_left <= input_push_tiles) {
                        // The row's last batch: the plain barrier (reads issued vs responses received). A transaction
                        // id's outstanding count is polled from the NIU, which may not have counted a read issued
                        // just before -- a row of one batch then passed its barrier at once and compute read the
                        // tile's previous contents (aten_layer_norm Refinement 3,
                        // test_aten_layer_norm_debug.py::test_padding_fresh_inputs). Every earlier batch of the
                        // row has landed by now, so this waits for this batch alone.
                        noc_async_read_barrier();
                    } else {
                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, j / input_push_tiles + 1);
                    }
                    if (tiles_left <= input_push_tiles) {
                        sanitize_row_tail<cb_input_tiles>(l1_addr);  // the row's last batch holds its last tile
                    }
                    cb_push_back(cb_input_tiles, tiles_left < input_push_tiles ? tiles_left : input_push_tiles);
                    if constexpr (wave_release_tiles != 0) {
                        if (j + input_push_tiles >= wave_release_tiles) {
                            hand_wave_turn();  // (once: the first block's first row reaches the count first)
                        }
                    }
                }
            }
            dataflow_kernel_lib::set_read_trid(noc, 0);  // the affine reads and their barrier are untagged
        } else {
            MaybeDeviceZoneScope("R-input");
            for (uint32_t r = 0; r < this_block_height; ++r, ++tile_row) {
                // A row of the resident block is input_row_stride pages; this core fills block_width_tiles of them.
                cb_reserve_back(cb_input_tiles, input_row_stride);
                const uint32_t l1_addr = get_write_ptr(cb_input_tiles);
                const uint32_t first_page = tile_row * tensor_width_tiles + core_first_width_tile;
                if constexpr (sanitize_columns != 0 && block_width_tiles > 1) {
                    // The row's last tile is issued first, on a transaction id of its own, so its padding
                    // columns are zeroed while the rest of the row is still on the wire (one barrier per id).
                    constexpr uint32_t tail_trid = 1;
                    constexpr uint32_t body_trid = 2;
                    constexpr uint32_t last = block_width_tiles - 1;
                    Noc noc;
                    dataflow_kernel_lib::set_read_trid(noc, tail_trid);
                    noc_async_read(
                        input_accessor.get_noc_addr(first_page + last),
                        l1_addr + last * input_tile_bytes,
                        input_tile_bytes);
                    dataflow_kernel_lib::set_read_trid(noc, body_trid);
                    for (uint32_t j = 0; j < last; ++j) {
                        noc_async_read(
                            input_accessor.get_noc_addr(first_page + j),
                            l1_addr + j * input_tile_bytes,
                            input_tile_bytes);
                    }
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, tail_trid);
                    sanitize_row_tail<cb_input_tiles>(l1_addr);
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, body_trid);
                    dataflow_kernel_lib::set_read_trid(noc, 0);  // the affine reads and their barrier are untagged
                    cb_push_back(cb_input_tiles, input_row_stride);
                    continue;
                }
                uint32_t in_flight = 0;
                for (uint32_t j = 0; j < block_width_tiles; ++j) {
#ifndef GLN_ABLATE_READ
                    noc_async_read(
                        input_accessor.get_noc_addr(first_page + j), l1_addr + j * input_tile_bytes, input_tile_bytes);
#endif
                    if (++in_flight == read_batch_tiles) {
                        noc_async_read_barrier();
                        in_flight = 0;
                    }
                }
                if (in_flight != 0) {
                    noc_async_read_barrier();
                }
                sanitize_row_tail<cb_input_tiles>(l1_addr);
                cb_push_back(cb_input_tiles, input_row_stride);
            }
        }
        rows_left -= this_block_height;

        // ---- load_affine: once per kernel, behind block 0 ----
        if (block_idx == 0) {
            hand_wave_turn();  // block 0 has landed: the next core of the chain takes its turn
            MaybeDeviceZoneScope("R-affine");
            load_affine();
        }
    }
    // Every read was followed by a barrier: no NoC transaction is in flight at return (BB-03).
    if constexpr (read_waves) {
        noc_async_atomic_barrier();  // the turn handed to the next core
    }
}

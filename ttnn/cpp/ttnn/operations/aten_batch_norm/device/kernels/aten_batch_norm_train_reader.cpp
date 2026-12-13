// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm training reader (NCRISC / NoC0), regimes train_outer_resident / train_outer_stream /
// train_split_combine (op_design.md). Whole-channel regimes: a core owns whole channels [c_lo, c_lo + c_count); a
// channel's tiles are its N planes of plane_tiles pages at stride C * plane_tiles pages. train_split_combine
// (split_mode): a core owns a unit of the channel-major tile axis — slices (c, i_lo, i_count) of one or more channels,
// read once into a resident x ring sized to the unit (ragged slice blocks never wrap) — and the channels it roots,
// [c_lo, c_lo + c_count), whose parameter rows it stages; each slice's shift sample (element 0 of one fixed tile of its
// channel) goes to compute through cb_samples.
//
// Why a separate kernel from the eval reader: the work unit is a channel (the statistics are a reduction
// over n, d, ht, wt), not a contiguous run of flattened tiles, and the stream regime reads a channel
// twice. The shared block operations (parameter row reads, tile read runs, the
// channel-window rule) come from channel_window.hpp / bn_dataflow.hpp, as in the eval reader.
//
// train_rowcol (layout last / second_last): the same kernel with the channel replaced by the 32-channel block (a
// tile column of (N, C): one plane of Nt tiles strided by Ct pages; a tile row of (N, C, L): N runs of Lt tiles);
// a window stages one
// row-0 / column-0 page per block and parameter (stage_param_vecs).
// No mask pages in any layout: the training compute selects the padding positionally (Refinement 5 for outer).
//
// Block operations owned here:
//   load_param_rows   — the given parameters' row-0 chunks of every channel window (window rule of
//                       channel_window.hpp over this core's channels). Channels outer: issued under their own
//                       transaction id before the window's first channel's x reads and pushed after that channel's
//                       first pass (compute needs them only to derive the channel's scalars), so the small reads —
//                       every core of the grid reads the same few parameter pages: a DRAM hot spot — stay off the
//                       x stream's critical path (cb_param_rows holds two windows: the next one is staged while
//                       compute still reads the current one). BatchNorm1d layouts: staged and pushed before the
//                       window's first block (the column move of stage_param_vecs needs the landed rows).
//   load_channel_block — block_tiles tiles of the channel (block_tiles divides channel_tiles: every block
//                       is full, so the CB never sees a ragged quantum; split: at most block_tiles of a slice,
//                       ragged at its end — the x ring holds the whole unit): whole-tile reads of interior
//                       tiles, valid face-row runs of edge tiles (READ_VALID_ROWS), one barrier + one push.
//                       Resident regime: the channel is read once (the stats passes and the normalize
//                       pass all consume the resident tiles). Stream regime: read twice (stats, normalize).
//   staggered start   — (Refinement 5; host knob TRAIN_READ_GROUPS, one resident unit per core only) the cores
//                       form groups; a core of group g > 0 starts its x reads only when its partner in group g - 1
//                       has finished its own (semaphore), and then signals its partner in group g + 1. A core owns
//                       one channel and writes nothing before its statistics are complete, so without it every
//                       core reads, then every core writes: DRAM serves the whole read volume, then the whole
//                       write volume. Staggered, a group's reads overlap the previous group's normalize / writes.
//                       No core waits on a later group: deadlock-free.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "channel_window.hpp"
#include "bn_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py, _train_reader_ct) ----
    namespace ct = ::aten_batch_norm::train_reader_ct;
    namespace rt = ::aten_batch_norm::train_reader_rt;
    namespace common = ::aten_batch_norm::train_reader_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);
    constexpr uint32_t num_channels = get_compile_time_arg_val(ct::NUM_UNITS);
    constexpr uint32_t ht_tiles = get_compile_time_arg_val(ct::HT_TILES);
    constexpr uint32_t wt_tiles = get_compile_time_arg_val(ct::WT_TILES);
    constexpr uint32_t h_valid_last = get_compile_time_arg_val(ct::H_VALID_LAST);
    constexpr uint32_t w_valid_last = get_compile_time_arg_val(ct::W_VALID_LAST);
    constexpr bool has_row_pad = get_compile_time_arg_val(ct::HAS_ROW_PAD) != 0;
    constexpr bool has_col_pad = get_compile_time_arg_val(ct::HAS_COL_PAD) != 0;
    constexpr uint32_t table_tiles = get_compile_time_arg_val(ct::TABLE_TILES);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(ct::SLOT_BYTES);
    constexpr uint32_t window_channels_max = get_compile_time_arg_val(ct::WINDOW_UNITS_MAX);
    constexpr uint32_t num_params = get_compile_time_arg_val(ct::NUM_PARAMS);
    constexpr uint32_t weight_slot = get_compile_time_arg_val(ct::WEIGHT_SLOT);
    constexpr uint32_t bias_slot = get_compile_time_arg_val(ct::BIAS_SLOT);
    constexpr uint32_t rmean_slot = get_compile_time_arg_val(ct::RMEAN_SLOT);
    constexpr uint32_t rvar_slot = get_compile_time_arg_val(ct::RVAR_SLOT);
    constexpr bool read_valid_rows = get_compile_time_arg_val(ct::READ_VALID_ROWS) != 0;
    constexpr uint32_t x_elem_bytes = get_compile_time_arg_val(ct::X_ELEM_BYTES);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t param_elem_bytes = get_compile_time_arg_val(ct::PARAM_ELEM_BYTES);
    constexpr uint32_t param_page_bytes = get_compile_time_arg_val(ct::PARAM_PAGE_BYTES);
    constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;
    constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
    constexpr bool has_stats = get_compile_time_arg_val(ct::HAS_STATS) != 0;
    constexpr uint32_t channel_tiles = get_compile_time_arg_val(ct::CHANNEL_TILES);
    constexpr bool resident = get_compile_time_arg_val(ct::RESIDENT) != 0;
    constexpr uint32_t layout = get_compile_time_arg_val(ct::LAYOUT);  // bn::LAYOUT_*
    constexpr uint32_t reads_done_sem_id = get_compile_time_arg_val(ct::READS_DONE_SEM_ID);
    constexpr uint32_t x_ring_tiles = get_compile_time_arg_val(ct::X_RING_TILES);  // cb_x_tiles capacity in tiles
    constexpr uint32_t read_depth = get_compile_time_arg_val(ct::READ_DEPTH);      // x blocks in flight
    constexpr bool split_mode = get_compile_time_arg_val(ct::SPLIT_MODE) != 0;     // train_split_combine
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    [[maybe_unused]] constexpr auto weight_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto bias_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rmean_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rvar_args = TensorAccessorArgs<rmean_args.next_compile_time_args_offset()>();

    constexpr uint32_t rows_pages = num_params * table_tiles;  // nominal cb_param_rows quantum
    constexpr uint32_t stage_bytes = table_tiles * param_page_bytes;
    constexpr uint32_t row_bytes = bn::CHANNELS_PER_SLOT * param_elem_bytes;
    constexpr uint32_t param_face_bytes = bn::FACE_ELEMS * param_elem_bytes;
    constexpr uint32_t num_blocks = channel_tiles / block_tiles;
    constexpr uint32_t passes = resident ? 1 : 2;
    static_assert(split_mode || num_blocks * block_tiles == channel_tiles, "block_tiles must divide channel_tiles");
    static_assert(read_depth >= 1 && read_depth * block_tiles <= x_ring_tiles && read_depth <= 4, "x blocks in flight");

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    [[maybe_unused]] const uint32_t weight_addr = get_common_arg_val<uint32_t>(common::WEIGHT_ADDR);
    [[maybe_unused]] const uint32_t bias_addr = get_common_arg_val<uint32_t>(common::BIAS_ADDR);
    [[maybe_unused]] const uint32_t rmean_addr = get_common_arg_val<uint32_t>(common::RMEAN_ADDR);
    [[maybe_unused]] const uint32_t rvar_addr = get_common_arg_val<uint32_t>(common::RVAR_ADDR);
    const uint32_t c_lo = get_arg_val<uint32_t>(rt::C_LO);
    const uint32_t c_count = get_arg_val<uint32_t>(rt::C_COUNT);
    const bool wait_for_predecessor = get_arg_val<uint32_t>(rt::WAIT_FOR_PREDECESSOR) != 0;  // staggered start
    const bool signal_successor = get_arg_val<uint32_t>(rt::SIGNAL_SUCCESSOR) != 0;
    const uint32_t successor_x = get_arg_val<uint32_t>(rt::SUCCESSOR_X);
    const uint32_t successor_y = get_arg_val<uint32_t>(rt::SUCCESSOR_Y);

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    [[maybe_unused]] const auto weight_acc = TensorAccessor(weight_args, weight_addr, param_page_bytes);
    [[maybe_unused]] const auto bias_acc = TensorAccessor(bias_args, bias_addr, param_page_bytes);
    [[maybe_unused]] const auto rmean_acc = TensorAccessor(rmean_args, rmean_addr, param_page_bytes);
    [[maybe_unused]] const auto rvar_acc = TensorAccessor(rvar_args, rvar_addr, param_page_bytes);

    // ---- per-class read runs (CT-derived) ----
    bn::ReadRuns class_runs[4];
    for (uint32_t cls = 0; cls < 4; ++cls) {
        class_runs[cls] = bn::tile_read_runs(cls, h_valid_last, w_valid_last, x_elem_bytes, read_valid_rows);
    }

    Noc noc;
    Semaphore<> reads_done(reads_done_sem_id);
    bool started = false;
    // The (outer) parameter row reads and every x block carry their own transaction id: an x block's barrier never
    // waits on the parameter hot spot, and read_depth blocks stay in flight (trid_double_issue): block k is pushed
    // once block k + read_depth - 1 has been issued, its landing slot computed in the x ring (the CB write pointer
    // lags the in-flight blocks).
    constexpr uint32_t PARAM_TRID = 1;
    constexpr uint32_t X_TRID_BASE = 2;  // .. X_TRID_BASE + read_depth - 1
    constexpr uint32_t SAMPLE_TRID = 6;
    constexpr uint32_t SAMPLE_BYTES = 64;  // the first DRAM-aligned chunk of a tile holds its element 0
    const uint32_t x_ring_base = get_write_ptr(bn::cb_x_tiles);  // nothing reserved yet: the ring's start
    uint32_t ring_pos = 0;                                       // next tile's slot in the ring
    uint32_t tiles_in_flight = 0;                                // issued, not yet pushed
    uint32_t blocks_issued = 0;
    uint32_t blocks_pushed = 0;
    uint32_t block_sizes[read_depth];
    bool samples_pending = false;  // split: the slices' samples issued, not yet pushed
    [[maybe_unused]] uint32_t num_parts = 0;
    auto push_oldest_block = [&]() {
        if constexpr (split_mode) {
            if (samples_pending) {  // compute reads the samples before the first slice's statistics
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, SAMPLE_TRID);
                cb_push_back(bn::cb_samples, num_parts);
                samples_pending = false;
            }
        }
        {
            MaybeDeviceZoneScope("reader_x_barrier");
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, X_TRID_BASE + blocks_pushed % read_depth);
        }
        const uint32_t n = block_sizes[blocks_pushed % read_depth];
        cb_push_back(bn::cb_x_tiles, n);
        tiles_in_flight -= n;
        ++blocks_pushed;
    };
    // n tiles of unit c following the cursor, into the next ring slots (wrapping per tile), under the block's trid.
    auto issue_block = [&](uint32_t c, bn::TileCursor& cur, uint32_t n) {
        {
            MaybeDeviceZoneScope("reader_x_reserve");
            cb_reserve_back(bn::cb_x_tiles, tiles_in_flight + n);
        }
        dataflow_kernel_lib::set_read_trid(noc, X_TRID_BASE + blocks_issued % read_depth);
        for (uint32_t i = 0; i < n; ++i) {
            const bn::ReadRuns& runs = class_runs[bn::layout_tile_class<layout>(cur, c, num_channels)];
            const uint64_t page = x_acc.get_noc_addr(bn::x_page<layout>(cur.p, c, cur.l, num_channels, plane_tiles));
            const uint32_t slot_l1 = x_ring_base + ring_pos * x_page_bytes;
#ifndef BN_ABLATE_X_READS  // perf ablation (program descriptor ABLATE): the x payload stubbed, the sync kept
            for (uint32_t r = 0; r < runs.count; ++r) {
                noc_async_read(page + runs.offset[r], slot_l1 + runs.offset[r], runs.size[r]);
            }
#endif
            cur.advance();
            if (++ring_pos == x_ring_tiles) {
                ring_pos = 0;
            }
        }
        block_sizes[blocks_issued % read_depth] = n;
        tiles_in_flight += n;
        ++blocks_issued;
        if (blocks_issued - blocks_pushed == read_depth) {
            push_oldest_block();
        }
    };
    // The window's parameter rows (channels outer): issued under PARAM_TRID now, pushed after the x reads they
    // must not delay.
    bn::ChannelWindow window{};
    auto issue_param_rows = [&]() {
        cb_reserve_back(bn::cb_param_rows, rows_pages);
        const uint32_t rows_l1 = get_write_ptr(bn::cb_param_rows);
        dataflow_kernel_lib::set_read_trid(noc, PARAM_TRID);  // x blocks re-tag their own
        if constexpr (has_weight) {
            bn::issue_param_row_reads(
                weight_acc,
                rows_l1 + weight_slot * stage_bytes,
                window.pt_lo,
                window.pt_count,
                slot_bytes,
                row_bytes,
                param_face_bytes);
        }
        if constexpr (has_bias) {
            bn::issue_param_row_reads(
                bias_acc,
                rows_l1 + bias_slot * stage_bytes,
                window.pt_lo,
                window.pt_count,
                slot_bytes,
                row_bytes,
                param_face_bytes);
        }
        if constexpr (has_stats) {
            bn::issue_param_row_reads(
                rmean_acc,
                rows_l1 + rmean_slot * stage_bytes,
                window.pt_lo,
                window.pt_count,
                slot_bytes,
                row_bytes,
                param_face_bytes);
            bn::issue_param_row_reads(
                rvar_acc,
                rows_l1 + rvar_slot * stage_bytes,
                window.pt_lo,
                window.pt_count,
                slot_bytes,
                row_bytes,
                param_face_bytes);
        }
    };
    auto push_param_rows = [&]() {
        MaybeDeviceZoneScope("reader_param_barrier");
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, PARAM_TRID);
        cb_push_back(bn::cb_param_rows, rows_pages);
    };
    bool rows_pending = false;  // outer: a window's rows issued, not yet pushed

    if constexpr (split_mode) {
        // ---- train_split_combine: the rooted channels' rows, the slices' samples, then the unit's slices ----
        MaybeDeviceZoneScope("reader_split_total");
        num_parts = get_arg_val<uint32_t>(rt::NUM_PARTS);
        constexpr uint32_t parts_args = rt::PARTS;  // (c, i_lo, i_count) per slice
        static_assert(rt::PART_WORDS == 3, "slice args are (c, i_lo, i_count)");
        if constexpr (num_params > 0) {
            if (c_count > 0) {
                window = bn::open_window<layout>(c_lo, c_count, num_channels, window_channels_max);
                issue_param_rows();
                rows_pending = true;
            }
        }
        cb_reserve_back(bn::cb_samples, num_parts);
        const uint32_t samples_l1 = get_write_ptr(bn::cb_samples);
        dataflow_kernel_lib::set_read_trid(noc, SAMPLE_TRID);
        for (uint32_t j = 0; j < num_parts; ++j) {
            // Element 0 of channel c's tile (image c % N, tile c % plane_tiles): valid in every tile, the same for
            // every slice of c, and spread over the DRAM banks across channels (element 0 of every channel's first
            // tile would put every core's sample read on the same one or two banks).
            const uint32_t c = get_arg_val<uint32_t>(parts_args + 3 * j);
            constexpr uint32_t images = channel_tiles / plane_tiles;
            const uint64_t sample_tile =
                x_acc.get_noc_addr(bn::x_page<layout>(c % images, c, c % plane_tiles, num_channels, plane_tiles));
            noc_async_read(sample_tile, samples_l1 + j * x_page_bytes, SAMPLE_BYTES);
        }
        samples_pending = true;
        for (uint32_t j = 0; j < num_parts; ++j) {
            const uint32_t c = get_arg_val<uint32_t>(parts_args + 3 * j);
            const uint32_t i_lo = get_arg_val<uint32_t>(parts_args + 3 * j + 1);
            const uint32_t i_count = get_arg_val<uint32_t>(parts_args + 3 * j + 2);
            bn::TileCursor cur;  // the slice's tiles: p = image, l = tile in the plane
            cur.init(plane_tiles, 1, ht_tiles, wt_tiles, has_row_pad, has_col_pad, i_lo);
            for (uint32_t done = 0; done < i_count;) {
                const uint32_t n = i_count - done < block_tiles ? i_count - done : block_tiles;
                issue_block(c, cur, n);
                done += n;
            }
        }
        while (blocks_pushed < blocks_issued) {
            push_oldest_block();
        }
        if (samples_pending) {  // a core whose unit pushed no block (never: units hold >= 1 tile)
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, SAMPLE_TRID);
            cb_push_back(bn::cb_samples, num_parts);
        }
        if (rows_pending) {
            push_param_rows();  // compute needs them only after every slice's statistics
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
        return;
    }

    const uint32_t c_end = c_lo + c_count;
    bool have_window = false;
    bool rowcol_rows_pending = false;  // BatchNorm1d: a block's parameter vectors issued, not yet landed
    uint32_t rowcol_rows_l1 = 0;
    for (uint32_t c = c_lo; c < c_end; ++c) {
        // load_param_rows: a new window before its first channel (compute pops the previous one first).
        if constexpr (num_params > 0) {
            if (!have_window || c > window.hi) {
                window = bn::open_window<layout>(c, c_end - c, num_channels, window_channels_max);
                have_window = true;
                if constexpr (layout != bn::LAYOUT_OUTER) {
                    // Perf 1 (rowcol_vector_chains, x-first): the block's parameter vectors are issued now under
                    // PARAM_TRID and landed (+ the column move) after the block's first x block is issued, so the first
                    // x tile (the sample the statistics wait for) does not queue behind the staging (a blocking
                    // staging barrier of 2.7 us at (8, 64, 100)); compute waits for them only at its derive.
                    MaybeDeviceZoneScope("reader_rowcol_params_issue");
                    cb_reserve_back(bn::cb_param_rows, rows_pages);
                    rowcol_rows_l1 = get_write_ptr(bn::cb_param_rows);
                    dataflow_kernel_lib::set_read_trid(noc, PARAM_TRID);
                    auto issue = [&](const auto& acc, uint32_t slot) {
                        bn::issue_param_vec_reads(
                            acc,
                            rowcol_rows_l1 + slot * stage_bytes,
                            window.pt_lo,
                            window.pt_count,
                            param_page_bytes,
                            row_bytes,
                            param_face_bytes);
                    };
                    if constexpr (has_weight) {
                        issue(weight_acc, weight_slot);
                    }
                    if constexpr (has_bias) {
                        issue(bias_acc, bias_slot);
                    }
                    if constexpr (has_stats) {
                        issue(rmean_acc, rmean_slot);
                        issue(rvar_acc, rvar_slot);
                    }
                    rowcol_rows_pending = true;
                } else {
                    issue_param_rows();
                    rows_pending = true;
                }
            }
        }

        // staggered start: the predecessor group's x reads have completed (this core's parameter rows are issued).
        if (!started) {
            started = true;
            if (wait_for_predecessor) {
                MaybeDeviceZoneScope("reader_wait_predecessor");
                reads_done.wait_min(1);
            }
        }

        // load_channel_block over the channel, once (resident) or twice (stream: stats, normalize).
        MaybeDeviceZoneScope("reader_channel_x");
        for (uint32_t pass = 0; pass < passes; ++pass) {
            bn::TileCursor cur;  // one-channel cursor: p = image (n, d-run) index, l = tile in the plane
            cur.init(plane_tiles, 1, ht_tiles, wt_tiles, has_row_pad, has_col_pad, 0);
            for (uint32_t b = 0; b < num_blocks; ++b) {
                issue_block(c, cur, block_tiles);
                if (rowcol_rows_pending) {  // land the block's parameter vectors after its first x block
                    MaybeDeviceZoneScope("reader_rowcol_params_land");
                    rowcol_rows_pending = false;
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, PARAM_TRID);
                    if constexpr (layout == bn::LAYOUT_SECOND_LAST) {
                        for (uint32_t k = 0; k < num_params; ++k) {
                            for (uint32_t j = 0; j < window.pt_count; ++j) {
                                bn::row0_to_col0<param_elem_bytes>(
                                    rowcol_rows_l1 + k * stage_bytes + j * param_page_bytes);
                            }
                        }
                    }
                    cb_push_back(bn::cb_param_rows, rows_pages);
                }
            }
            if (rows_pending) {
                push_param_rows();  // before compute derives this channel's scalars (stream: before pass 1)
                rows_pending = false;
            }
        }
    }

    while (blocks_pushed < blocks_issued) {
        push_oldest_block();
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);

    if (signal_successor) {
        reads_done.up(noc, successor_x, successor_y, 1);  // every x read above has landed (block barriers)
    }
    // No NoC atomic of this kernel may still be in flight when it returns: the firmware takes the NoC counters when
    // the next kernel starts, and a late atomic response would leave that kernel's count one short (its
    // noc_async_atomic_barrier would never return). The remote semaphore increments above are non-posted.
    noc.async_atomic_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm writer (BRISC / NoC1), regime eval_outer_stream (op_design.md).
//
// Block operations owned here:
//   store_save_tiles — save-owner cores only: for each owned save page j, row 0 of a zeroed fp32
//                      scratch tile gets the 16 + 16 values of channels 32j..32j+31 from the slot layout
//                      of cb_save_mean_values / cb_save_invstd_values (face 0 row 0, face 1 row 0), lanes
//                      >= C are zeroed on the last page, and both tiles are written whole (one owner per
//                      page, so no two cores ever write the same TILE page).
//   store_out_block  — block_tiles whole out tiles (pages tile_start + i; for (N, C) the walk is column-major and
//                      the page is mapped back, bn::x_page): async writes and one pop per block, after a flush (writes
//                      departed L1; one write barrier for the DRAM acks at the end of the run) or, with
//                      WRITE_FLUSH_PER_BLOCK off, a write barrier per block.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "channel_window.hpp"
#include "bn_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {
constexpr uint32_t SAVE_ELEM_BYTES = bn::SAVE_ELEM_BYTES;
constexpr uint32_t SAVE_FACE_BYTES = bn::SAVE_FACE_BYTES;
using bn::copy_face_row;
using bn::zero_row0_lanes_from;
}  // namespace

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py) ----
    namespace ct = ::aten_batch_norm::eval_writer_ct;
    namespace rt = ::aten_batch_norm::eval_writer_rt;
    namespace common = ::aten_batch_norm::eval_writer_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t table_tiles = get_compile_time_arg_val(ct::TABLE_TILES);
    constexpr uint32_t slot_elems = get_compile_time_arg_val(ct::SLOT_ELEMS);
    constexpr uint32_t window_param_tiles_max = get_compile_time_arg_val(ct::WINDOW_PARAM_TILES_MAX);
    constexpr uint32_t num_channels = get_compile_time_arg_val(ct::CHANNELS);
    constexpr uint32_t param_tiles = get_compile_time_arg_val(ct::PARAM_TILES);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(ct::OUT_PAGE_BYTES);
    constexpr uint32_t save_page_bytes = get_compile_time_arg_val(ct::SAVE_PAGE_BYTES);
    constexpr bool flush_per_block = get_compile_time_arg_val(ct::FLUSH_PER_BLOCK) != 0;
    constexpr uint32_t layout = get_compile_time_arg_val(ct::LAYOUT);            // bn::LAYOUT_*
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);  // last: tiles of a block column
    constexpr uint32_t num_units = get_compile_time_arg_val(ct::NUM_UNITS);      // last: blocks (Ct)
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto save_mean_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto save_invstd_args = TensorAccessorArgs<save_mean_args.next_compile_time_args_offset()>();

    // ---- runtime args ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const uint32_t save_mean_addr = get_common_arg_val<uint32_t>(common::SAVE_MEAN_ADDR);
    const uint32_t save_invstd_addr = get_common_arg_val<uint32_t>(common::SAVE_INVSTD_ADDR);
    const uint32_t tile_start = get_arg_val<uint32_t>(rt::TILE_START);
    const uint32_t core_tiles = get_arg_val<uint32_t>(rt::CORE_TILES);
    const uint32_t save_lo = get_arg_val<uint32_t>(rt::SAVE_LO);
    const uint32_t save_count = get_arg_val<uint32_t>(rt::SAVE_COUNT);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const auto save_mean_acc = TensorAccessor(save_mean_args, save_mean_addr, save_page_bytes);
    const auto save_invstd_acc = TensorAccessor(save_invstd_args, save_invstd_addr, save_page_bytes);

    // ---- store_save_tiles (owner cores) ----
    if (save_count > 0) {
        MaybeDeviceZoneScope("writer_save");
        // Writer-private scratch: page 0 = save_mean tile, page 1 = save_invstd tile; rows 1-31 stay zero.
        cb_reserve_back(bn::cb_save_tiles, bn::SAVE_SCRATCH_PAGES);
        const uint32_t mean_tile_l1 = get_write_ptr(bn::cb_save_tiles);
        const uint32_t invstd_tile_l1 = mean_tile_l1 + save_page_bytes;
        {
            Noc noc;
            CircularBuffer scratch(bn::cb_save_tiles);
            noc.async_write_zeros(scratch, bn::SAVE_SCRATCH_PAGES * save_page_bytes);
            noc.write_zeros_l1_barrier();
        }
        constexpr uint32_t last_page_lanes = num_channels - (param_tiles - 1) * bn::CHANNELS_PER_PAGE;

        const uint32_t save_windows = bn::num_save_windows(save_count, window_param_tiles_max);
        for (uint32_t sw = 0; sw < save_windows; ++sw) {
            const uint32_t pt_lo = bn::save_window_pt_lo(save_lo, sw, window_param_tiles_max);
            const uint32_t pt_count = bn::save_window_pt_count(save_count, sw, window_param_tiles_max);
            cb_wait_front(bn::cb_save_mean_values, table_tiles);
            cb_wait_front(bn::cb_save_invstd_values, table_tiles);
            const uint32_t mean_values_l1 = get_read_ptr(bn::cb_save_mean_values);
            const uint32_t invstd_values_l1 = get_read_ptr(bn::cb_save_invstd_values);
            for (uint32_t j = 0; j < pt_count; ++j) {
                const uint32_t page = pt_lo + j;
                const uint32_t c0 = page * bn::CHANNELS_PER_PAGE;
                const uint32_t e_lo = bn::window_element(pt_lo, c0, slot_elems);
                const uint32_t e_hi = bn::window_element(pt_lo, c0 + bn::CHANNELS_PER_SLOT, slot_elems);
                copy_face_row(mean_tile_l1, mean_values_l1 + e_lo * SAVE_ELEM_BYTES);
                copy_face_row(mean_tile_l1 + SAVE_FACE_BYTES, mean_values_l1 + e_hi * SAVE_ELEM_BYTES);
                copy_face_row(invstd_tile_l1, invstd_values_l1 + e_lo * SAVE_ELEM_BYTES);
                copy_face_row(invstd_tile_l1 + SAVE_FACE_BYTES, invstd_values_l1 + e_hi * SAVE_ELEM_BYTES);
                if (page == param_tiles - 1 && last_page_lanes < bn::CHANNELS_PER_PAGE) {
                    zero_row0_lanes_from(mean_tile_l1, last_page_lanes);
                    zero_row0_lanes_from(invstd_tile_l1, last_page_lanes);
                }
                noc_async_write(mean_tile_l1, save_mean_acc.get_noc_addr(page), save_page_bytes);
                noc_async_write(invstd_tile_l1, save_invstd_acc.get_noc_addr(page), save_page_bytes);
                noc_async_write_barrier();  // the scratch is rewritten for the next page
            }
            cb_pop_front(bn::cb_save_mean_values, table_tiles);
            cb_pop_front(bn::cb_save_invstd_values, table_tiles);
        }
    }

    // ---- store_out_block ----
    // Zones (permanent): writer_out_total = the whole out stream; per block writer_wait_out (starved on compute)
    // and writer_flush (the block's writes leaving L1); writer_final_barrier = the DRAM acks. Issue time = the rest.
    {
        MaybeDeviceZoneScope("writer_out_total");
        const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const uint32_t block_start = b * block_tiles;
            const uint32_t n = (core_tiles - block_start) < block_tiles ? (core_tiles - block_start) : block_tiles;
            {
                MaybeDeviceZoneScope("writer_wait_out");
                cb_wait_front(bn::cb_out_tiles, n);
            }
            const uint32_t out_l1 = get_read_ptr(bn::cb_out_tiles);
            const uint32_t first_page = tile_start + block_start;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t page = first_page + i;
                if constexpr (layout == bn::LAYOUT_LAST) {
                    // column-major walk: tile t is tile row t % Nt of block t / Nt
                    const uint32_t unit = page / plane_tiles;
                    page = bn::x_page<layout>(0, unit, page - unit * plane_tiles, num_units, plane_tiles);
                }
#ifndef BN_ABLATE_OUT_WRITES  // perf ablation (program descriptor ABLATE): the out payload stubbed, the sync kept
                noc_async_write(out_l1 + i * out_page_bytes, out_acc.get_noc_addr(page), out_page_bytes);
#endif
            }
            {
                MaybeDeviceZoneScope("writer_flush");
                if constexpr (flush_per_block) {
                    // The slots are free once the writes have left L1; their DRAM acks are awaited once, at the end.
                    noc_async_writes_flushed();
                } else {
                    noc_async_write_barrier();
                }
            }
            cb_pop_front(bn::cb_out_tiles, n);
        }
    }
    if constexpr (flush_per_block) {
        MaybeDeviceZoneScope("writer_final_barrier");
        noc_async_write_barrier();
    }
}

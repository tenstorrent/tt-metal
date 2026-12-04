// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_sharded_to_interleaved — owner-writes store kernel (one write lane).
//
// Regime "owner_writes": the core holding shard k writes every tile of its resident shard
// straight from L1 to the tile's interleaved output page. Each tile crosses the NoC exactly once.
// The shard sits in cb_input_shard, a CB globally allocated on the input's shard buffer
// (zero-copy) — it is never read through a TensorAccessor, only via its read pointer.
//
// No kernel_lib helper applies: every kernel_lib helper is a compute helper (unpack -> DEST -> pack);
// this op has no compute phase and must copy bfloat8_b bytes (shared exponents) verbatim. The
// store is the raw dataflow NoC API (noc_async_write_page + TensorAccessor), per the design.
//
// Lane (sub-rectangle) of the shard handled by this kernel instance:
//   rows [0, total_rows) x cols [0, block_cols), source byte origin src_offset, page origin first_page.
// The lane is walked in num_blocks blocks of up to block_rows rows each (Phase 0: one block = the
// whole lane). Slot (r, c) -> page first_page + r * tensor_col_tiles + c; the slot row stride is
// the FULL shard width (shard_col_tiles), even for a short last width shard (padding slots).
//
// bank_stagger: the lane's row-major slot walk starts at linear slot start_slot (host-derived so
// lanes whose first pages share an output bank start on different banks) and wraps; every slot is
// still written exactly once. start_slot = 0 is the plain in-order walk.
//
// dual_noc (CT): the kernel runs in DM_DYNAMIC_NOC mode and alternates its writes between its own
// NoC and the other one, so one RISC injects into both NoCs' links; both NoCs are drained at the end.
// dual_noc = 0 issues every write on noc_index (the kernel's configured NoC).
//
// derive_core_args (CT): the kernel takes NO per-core RT args (per-call dispatch cost scales with
// unique RT args x cores). It finds its shard index k from its own logical coordinate and the shard
// grid's ranges (common RT args, multicast once), then derives the lane geometry the host would
// have sent: the shard rectangle (ragged last shard clamped), first_page, start_slot and the block
// split; with writer_lanes = 2 each instance (CT lane) takes its _lane_rects half. The host asserts the
// coordinate -> k formula reproduces the allocator's shard -> core order before choosing this mode.
//
// Refinement 4 — one walk for every layout and scheme. A *unit* is the input's page grain:
//   TILE      : a tile; the shard (i, j) rectangle (row0, col0, rows, cols) in tiles; one full output
//               page per unit, page (row0 + r) * tensor_cols + col0 + c.
//   ROW_MAJOR : rows are sticks, cols are elements; each shard row is ONE input page that lands as
//               one contiguous segment (cols * elem_bytes at byte offset col0 * elem_bytes) of output
//               page row0 + r (an output page is one logical row; the width padding is dropped).
//               walk_cols = 1.
// Height / width / block sharding only change how a core finds its shard (i, j): k-th core of the
// grid walk -> (k, 0) / (0, k); block -> offset in the grid's bounding box (row i along y for a
// row-major orientation, along x for column-major).
//
// convert (CT, TILE only): the output dtype differs; the convert compute kernel repacks the shard
// into src_cb (cb_converted, densely in the output format). This kernel is cb_input_shard's
// producer (one push of every resident slot at launch, on every grid core, so compute never
// starves) and cb_converted's consumer (waits per slot, so stores overlap the conversion).
//
// CT args: src_cb, shard_col_units, tensor_col_units, out_aligned_page_size, in_slot_bytes,
//          dual_noc, TensorAccessorArgs(output),
//          derive_core_args, scheme, shard_row_units, tensor_row_units, num_shards, num_banks,
//          blocks_per_shard, bank_stagger, row_wise, rm, elem_bytes, src_row_bytes, out_page_size,
//          n_shard_rows, n_shard_cols, convert, cb_input_shard, shard_slots, writer_lanes, lane
// Common RT args: out_addr [, num_ranges, (x0, y0, x1, y1, k_base) * num_ranges   (derive_core_args)]
// RT args (per core, !derive_core_args only):
//          num_blocks, block_rows, walk_cols, total_rows, first_page, src_offset_bytes, start_slot,
//          dst_offset, seg_bytes

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t src_cb = get_compile_time_arg_val(0);
    constexpr uint32_t shard_col_units = get_compile_time_arg_val(1);
    constexpr uint32_t tensor_col_units = get_compile_time_arg_val(2);  // TILE: page row stride
    constexpr uint32_t out_aligned_page_size = get_compile_time_arg_val(3);
    constexpr uint32_t in_slot_bytes = get_compile_time_arg_val(4);  // source slot stride
    constexpr bool dual_noc = get_compile_time_arg_val(5) != 0;
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr uint32_t derived_base = out_args.next_compile_time_args_offset();
    constexpr bool derive_core_args = get_compile_time_arg_val(derived_base + 0) != 0;
    constexpr uint32_t scheme = get_compile_time_arg_val(derived_base + 1);  // 0 height, 1 width, 2 block
    constexpr uint32_t shard_row_units = get_compile_time_arg_val(derived_base + 2);
    constexpr uint32_t tensor_row_units = get_compile_time_arg_val(derived_base + 3);
    constexpr uint32_t num_shards = get_compile_time_arg_val(derived_base + 4);
    constexpr uint32_t num_banks = get_compile_time_arg_val(derived_base + 5);
    constexpr uint32_t blocks_per_shard = get_compile_time_arg_val(derived_base + 6);
    constexpr bool bank_stagger = get_compile_time_arg_val(derived_base + 7) != 0;
    constexpr bool row_wise = get_compile_time_arg_val(derived_base + 8) != 0;
    constexpr bool rm = get_compile_time_arg_val(derived_base + 9) != 0;
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(derived_base + 10);
    constexpr uint32_t src_row_bytes = get_compile_time_arg_val(derived_base + 11);
    constexpr uint32_t out_page_size = get_compile_time_arg_val(derived_base + 12);
    constexpr uint32_t n_shard_rows = get_compile_time_arg_val(derived_base + 13);
    constexpr uint32_t n_shard_cols = get_compile_time_arg_val(derived_base + 14);
    constexpr bool convert = get_compile_time_arg_val(derived_base + 15) != 0;
    constexpr uint32_t cb_input_shard = get_compile_time_arg_val(derived_base + 16);
    constexpr uint32_t shard_slots = get_compile_time_arg_val(derived_base + 17);
    constexpr uint32_t writer_lanes = get_compile_time_arg_val(derived_base + 18);
    constexpr uint32_t lane = get_compile_time_arg_val(derived_base + 19);

    if constexpr (convert) {
        cb_push_back(cb_input_shard, shard_slots);  // the resident shard is the convert kernel's input
    }

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);

    uint32_t num_blocks, block_rows, block_cols, total_rows, first_page, src_offset, start_slot, dst_offset, seg_bytes;
    if constexpr (derive_core_args) {
        const uint32_t x = get_absolute_logical_x();
        const uint32_t y = get_absolute_logical_y();
        uint32_t i = n_shard_rows, j = 0;  // not a shard owner -> idle
        if constexpr (scheme == 2) {
            // Block: (i, j) from the offset in the (single) grid range.
            const uint32_t dx = x - get_common_arg_val<uint32_t>(2);
            const uint32_t dy = y - get_common_arg_val<uint32_t>(3);
            i = row_wise ? dy : dx;
            j = row_wise ? dx : dy;
            if (j >= n_shard_cols) {
                i = n_shard_rows;
            }
        } else {
            // Height / width: shard index k of this core: ranges in set order, each walked row- or column-wise.
            const uint32_t num_ranges = get_common_arg_val<uint32_t>(1);
            uint32_t k = num_shards;
            for (uint32_t n = 0; n < num_ranges; ++n) {
                const uint32_t x0 = get_common_arg_val<uint32_t>(2 + 5 * n);
                const uint32_t y0 = get_common_arg_val<uint32_t>(3 + 5 * n);
                const uint32_t x1 = get_common_arg_val<uint32_t>(4 + 5 * n);
                const uint32_t y1 = get_common_arg_val<uint32_t>(5 + 5 * n);
                if (x >= x0 && x <= x1 && y >= y0 && y <= y1) {
                    const uint32_t k_base = get_common_arg_val<uint32_t>(6 + 5 * n);
                    k = row_wise ? k_base + (y - y0) * (x1 - x0 + 1) + (x - x0)
                                 : k_base + (x - x0) * (y1 - y0 + 1) + (y - y0);
                    break;
                }
            }
            if (k < num_shards) {
                i = scheme == 0 ? k : 0;
                j = scheme == 0 ? 0 : k;
            }
        }
        if (i >= n_shard_rows) {
            return;  // grid core with no shard
        }
        const uint32_t row0 = i * shard_row_units;
        const uint32_t col0 = j * shard_col_units;
        if (row0 >= tensor_row_units || col0 >= tensor_col_units) {
            return;  // a shard made only of padding
        }
        const uint32_t rows_left = tensor_row_units - row0;
        const uint32_t cols_left = tensor_col_units - col0;
        total_rows = rows_left < shard_row_units ? rows_left : shard_row_units;
        const uint32_t cols = cols_left < shard_col_units ? cols_left : shard_col_units;
        if constexpr (rm) {
            first_page = row0;
            block_cols = 1;
            dst_offset = col0 * elem_bytes;
            seg_bytes = cols * elem_bytes;
        } else {
            first_page = row0 * tensor_col_units + col0;
            block_cols = cols;
            dst_offset = 0;
            seg_bytes = out_page_size;
        }
        src_offset = 0;
        if constexpr (writer_lanes > 1) {
            // This lane's disjoint sub-rectangle of the walk (host _lane_rects): split the rows when
            // there are enough, else the columns; a lane left empty returns.
            const bool by_rows = total_rows >= writer_lanes;
            const uint32_t n = by_rows ? total_rows : block_cols;
            const uint32_t base = n / writer_lanes;
            const uint32_t rem = n - base * writer_lanes;
            const uint32_t off = lane * base + (lane < rem ? lane : rem);
            const uint32_t len = base + (lane < rem ? 1 : 0);
            if (len == 0) {
                return;
            }
            if (by_rows) {
                first_page += off * (rm ? 1 : tensor_col_units);
                src_offset = off * src_row_bytes;
                total_rows = len;
            } else {
                first_page += off;
                src_offset = off * in_slot_bytes;
                block_cols = len;
            }
        }
        block_rows = (total_rows + blocks_per_shard - 1) / blocks_per_shard;
        num_blocks = (total_rows + block_rows - 1) / block_rows;
        start_slot = bank_stagger ? (first_page / num_banks) % (total_rows * block_cols) : 0;
    } else {
        num_blocks = get_arg_val<uint32_t>(0);
        block_rows = get_arg_val<uint32_t>(1);
        block_cols = get_arg_val<uint32_t>(2);
        total_rows = get_arg_val<uint32_t>(3);
        first_page = get_arg_val<uint32_t>(4);
        src_offset = get_arg_val<uint32_t>(5);
        start_slot = get_arg_val<uint32_t>(6);
        dst_offset = get_arg_val<uint32_t>(7);
        seg_bytes = get_arg_val<uint32_t>(8);
        if (num_blocks == 0) {
            return;  // grid core with no shard or an empty lane
        }
    }

    if constexpr (convert) {
        cb_wait_front(src_cb, 1);  // first converted tile (the read pointer is stable from here on)
    }

    constexpr uint32_t page_row_stride = rm ? 1 : tensor_col_units;
    const auto out_accessor = TensorAccessor(out_args, out_addr, out_aligned_page_size);
    const uint32_t shard_base = get_read_ptr(src_cb) + src_offset;

    // Rotated walk position (r, c); one division per lane, not per slot.
    uint32_t r = start_slot / block_cols;
    uint32_t c = start_slot - r * block_cols;
    uint32_t src_row = shard_base + r * src_row_bytes;
    uint32_t page_row = first_page + r * page_row_stride;
    uint8_t noc = noc_index;

    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        DeviceZoneScopedN("S2I_STORE_BLOCK");
        // store_block: the next `rows` rows' worth of units of the (rotated) lane walk.
        const uint32_t rows_left = total_rows - block_idx * block_rows;
        const uint32_t rows = rows_left < block_rows ? rows_left : block_rows;
        for (uint32_t n = rows * block_cols; n > 0; --n) {
            if constexpr (convert) {
                // Stream behind the convert kernel: slot (r, c) is ready once r * shard_cols + c + 1
                // tiles are packed (the convert path walks in slot order: no stagger, one lane).
                cb_wait_front(src_cb, r * shard_col_units + c + 1);
            }
            noc_async_write_page(page_row + c, out_accessor, src_row + c * in_slot_bytes, seg_bytes, dst_offset, noc);
            if constexpr (dual_noc) {
                noc ^= 1;
            }
            if (++c == block_cols) {
                c = 0;
                if (++r == total_rows) {
                    r = 0;
                    src_row = shard_base;
                    page_row = first_page;
                } else {
                    src_row += src_row_bytes;
                    page_row += page_row_stride;
                }
            }
        }
    }

    {
        DeviceZoneScopedN("S2I_DRAIN");
        noc_async_write_barrier(noc_index);  // BB-03: every write acked before return
        if constexpr (dual_noc) {
            noc_async_write_barrier(1 - noc_index);
        }
    }
    if constexpr (convert) {
        cb_pop_front(src_cb, shard_slots);
    }
}

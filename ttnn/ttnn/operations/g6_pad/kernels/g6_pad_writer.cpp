// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_pad new_storage_tiles writer (RISCV_0 / NOC1).
// Block operations (op_design.md, Block schedule / new_storage_tiles):
//   N1 make_fill_page   -- one tile of c into cb_fill_tile, once per kernel
//   N3 write_fill_tiles -- fill-only output tiles of the block written from cb_fill_tile BEFORE the
//                          wait on cb_input_tiles (they do not depend on the input: stall shadow);
//                          fill_upfront hoists it to one pass over the whole range before block 0
//   N4 patch_block      -- wait block_tiles; in each edge slot write c into rows [edge_row, 32) (last input
//                          tile row) and/or cols [edge_col, 32) (last input tile col), face-aware, in place
//                          (bit-exact, no unpack/pack; bfloat8_b re-quantises the partly padded face rows)
//   N5 store_block      -- write each source-bearing slot to its output page; writes_flushed; pop
//   N6 drain_writes     -- noc_async_write_barrier (BB-03)
// Every output page is written exactly once. The output may be interleaved or sharded (TensorAccessor).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "g6_pad_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_fill_tile = get_compile_time_arg_val(0);
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(2);  // fill store granule (bfp8: unused)
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(3);  // CB page: one tile
    constexpr uint32_t block_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t edge_row = get_compile_time_arg_val(5);
    constexpr uint32_t edge_col = get_compile_time_arg_val(6);
    constexpr uint32_t dst_page_bytes = get_compile_time_arg_val(7);   // aligned output page size
    constexpr uint32_t fill_seed_bytes = get_compile_time_arg_val(8);  // RISC-filled prefix of the fill page
    constexpr bool fill_upfront = get_compile_time_arg_val(9) != 0;    // N3 for the whole range before N4
    constexpr bool two_segments = get_compile_time_arg_val(10) != 0;   // split_mode 2, same as reader
    constexpr bool bfp8 = get_compile_time_arg_val(11) != 0;           // bfloat8_b tiles
    // Source of the edge patches: cb_fill_tile itself, or (ttnn.pad's single-core float32 quirk, where the patch
    // value differs from the fill-tile value) a second page of patch_bits.
    constexpr uint32_t cb_patch_tile = get_compile_time_arg_val(12);
    constexpr uint32_t geom = 13;
    constexpr auto dst_args = TensorAccessorArgs<geom + g6_pad::G6_GEOM_ARGS>();

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles_a = get_arg_val<uint32_t>(2);
    const uint32_t fill_bits = get_arg_val<uint32_t>(3);
    const uint32_t rot = get_arg_val<uint32_t>(4);  // bank_stagger rotation (0 = in-order), same as reader
    const uint32_t patch_bits = get_arg_val<uint32_t>(5);  // c of the edge patches (== fill_bits by default)
    const uint32_t start_b = two_segments ? get_arg_val<uint32_t>(6) : 0;
    const uint32_t num_tiles_b = two_segments ? get_arg_val<uint32_t>(7) : 0;
    const uint32_t rot_b = two_segments ? get_arg_val<uint32_t>(8) : 0;

    const uint32_t num_tiles = num_tiles_a + num_tiles_b;
    if (num_tiles == 0) {
        return;
    }

    const auto dst = TensorAccessor(dst_args, dst_addr, dst_page_bytes);
    using Walker = g6_pad::NdWalker<geom>;

    // N1: fill page (scratch owned by this kernel only; never pushed).
    const uint32_t fill_base = get_write_ptr(cb_fill_tile);
    {
        DeviceZoneScopedN("make_fill_page");
        g6_pad::make_fill_page<elem_bytes, bfp8, slot_bytes, fill_seed_bytes>(fill_base, fill_bits);
    }
    uint32_t patch_base = fill_base;
    if constexpr (cb_patch_tile != cb_fill_tile) {
        patch_base = get_write_ptr(cb_patch_tile);
        g6_pad::make_fill_page<elem_bytes, bfp8, slot_bytes, fill_seed_bytes>(patch_base, patch_bits);
    }

    using Cursor = g6_pad::SegmentCursor<Walker, two_segments>;
    Cursor cur(start_tile, num_tiles_a, rot, start_b, num_tiles_b, rot_b);
    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    uint32_t remaining = num_tiles;
    auto write_fill_units = [&](const Cursor& from, uint32_t count) {
        DeviceZoneScopedN("write_fill_tiles");
        Cursor c = from;
        for (uint32_t k = 0; k < count; ++k) {
            if (!c.w.source_bearing()) {
                noc_async_write(fill_base, dst.get_noc_addr(c.t), slot_bytes);
            }
            c.advance();
        }
    };
    if constexpr (fill_upfront) {
        write_fill_units(cur, num_tiles);
    }
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;

        // N3: fill-only tiles of this block, issued before the input wait.
        if constexpr (!fill_upfront) {
            write_fill_units(cur, extent);
        }

        // N4: patch edge slots in place (zone includes the wait).
        {
            DeviceZoneScopedN("patch_block");
            cb_wait_front(cb_input_tiles, block_tiles);
            if constexpr (edge_row != 0 || edge_col != 0) {
                const uint32_t slot_base = get_read_ptr(cb_input_tiles);
                bool noc_patched = false;
                Cursor c = cur;
                for (uint32_t k = 0; k < extent; ++k) {
                    const Walker& w = c.w;
                    if (w.source_bearing()) {
                        noc_patched |= g6_pad::patch_tile<elem_bytes, bfp8, edge_row, edge_col>(
                            slot_base + k * slot_bytes,
                            patch_base,
                            patch_bits,
                            w.last_input_tile_row(),
                            w.last_input_tile_col());
                    }
                    c.advance();
                }
                if (noc_patched) {
                    // Local patch writes must land before the slot is sourced by store_block.
                    noc_async_write_barrier();
                }
            }
        }

        // N5: store source-bearing slots.
        {
            DeviceZoneScopedN("store_block");
            const uint32_t slot_base = get_read_ptr(cb_input_tiles);
            for (uint32_t k = 0; k < extent; ++k) {
                if (cur.w.source_bearing()) {
                    noc_async_write(slot_base + k * slot_bytes, dst.get_noc_addr(cur.t), slot_bytes);
                }
                cur.advance();
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_input_tiles, block_tiles);
        }
        remaining -= extent;
    }

    {
        DeviceZoneScopedN("drain_writes");
        noc_async_write_barrier();
    }
}

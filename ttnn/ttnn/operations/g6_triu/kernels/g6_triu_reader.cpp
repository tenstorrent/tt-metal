// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu reader (NCRISC / NoC0).
//
// Block operations (op_design.md Block schedule):
//   load_nonzero_tiles_block : one cb_reserve_back(block_tiles), a DRAM read for every keep/edge
//                              slot of the block issued back to back, ONE read barrier
//   mask_edge_tiles_block    : for each edge slot, RISC-V stores of 0x0000 into the leading z(r)
//                              elements of every in-tile row (kept bits never touched => bit copy)
//   then one cb_push_back(block_tiles).
// Zero tiles are never read.
//
// R2 cross-RISC rebalance (host knobs, defaults chosen on device; see changelog.md):
//   reader_zero_num / share_den : the reader writes this share of the block's zero tiles itself on NoC0,
//                                 from its own core-local zero page (cb_zero_tile_reader), issued while
//                                 its reads are in flight
//   reader_nz_num / share_den   : the reader writes this share of the keep/edge tiles itself, straight
//                                 from their CB slots after the read barrier (no hand-off to the writer)
//   edge_mask                   : Reader = mask every edge tile here before the push; Owner = mask only
//                                 the edge tiles this RISC writes (the writer masks its own); Split = mask
//                                 and write the first half page (rows 0-15) of every edge tile here, the
//                                 writer does the second half
// BB-03: every reader write is retired (writes_flushed before a slot is refilled, write barrier at end).
//
// R4 (every ttnn.triu call): the tile format is a CT pair (elem_bits, data_offset) so float32 / int32 / uint32 /
// bfloat8_b / bfloat4_b tiles mask their data bits in place; a ROW_MAJOR input is tilized here by reads
// (rm_mode Direct: every 16-element face-row segment read straight into its tile position when the source and
// destination keep the NoC read alignment; Staged: one read per row of each run of consecutive tiles into a
// row-major staging area, then RISC-V word copies into face order); row_split selects stock's int32-wrap mask.
//
// Raw dataflow for the DRAM page loop: no kernel_lib helper reads interleaved pages by a computed
// page list with a per-tile class skip (op_design.md "Helpers considered and rejected").

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "g6_triu_tile_class.hpp"

void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_zero_tile_reader = get_compile_time_arg_val(1);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_w_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_h_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tile_stride = get_compile_time_arg_val(5);  // list stride: num_cores (cyclic) or 1 (contiguous)
    constexpr uint32_t page_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t reader_zero_num = get_compile_time_arg_val(7);
    constexpr uint32_t reader_nz_num = get_compile_time_arg_val(8);
    constexpr uint32_t share_den = get_compile_time_arg_val(9);
    constexpr auto edge_mask = static_cast<g6_triu::EdgeMask>(get_compile_time_arg_val(10));
    constexpr uint32_t elem_bits = get_compile_time_arg_val(11);
    constexpr uint32_t data_offset = get_compile_time_arg_val(12);
    constexpr bool row_split = get_compile_time_arg_val(13) != 0;
    constexpr auto rm_mode = static_cast<g6_triu::RmMode>(get_compile_time_arg_val(14));
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(15);  // tile page (TILE) or row page (ROW_MAJOR)
    constexpr uint32_t in_pages_per_row = get_compile_time_arg_val(16);
    constexpr uint32_t cb_rm_staging = get_compile_time_arg_val(17);
    constexpr auto input_args = TensorAccessorArgs<18>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    using Fmt = g6_triu::TileFmt<elem_bits, data_offset>;
    static_assert(Fmt::page_bytes == page_bytes, "tile format does not match the page size");
    constexpr bool writes_zero = reader_zero_num > 0;
    constexpr bool split_edges = edge_mask == g6_triu::EdgeMask::Split;
    constexpr bool writes_nz = reader_nz_num > 0 || split_edges;
    constexpr bool staged = rm_mode == g6_triu::RmMode::Staged;
    // Compute: the reader fills tile-local row-major pages of cb_rm_rows (32 row reads per tile), masks them in
    // row-major form, and the compute kernel tilizes them into cb_input_tiles (the writer writes every tile).
    constexpr bool via_compute = rm_mode == g6_triu::RmMode::Compute;
    constexpr uint32_t cb_fill = via_compute ? cb_rm_staging : cb_input_tiles;
    constexpr uint32_t rm_tile_row_bytes = 2 * Fmt::face_row_bytes;      // one tile's row (32 elements)
    constexpr uint32_t rm_row_stride = block_tiles * rm_tile_row_bytes;  // one row of the row-major block
    static_assert(
        !via_compute || (!writes_zero && !writes_nz && edge_mask == g6_triu::EdgeMask::Reader),
        "the compute-tilize path hands every write to the writer");

    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    const int32_t d = static_cast<int32_t>(get_common_arg_val<uint32_t>(1));
    const uint32_t output_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t split = get_common_arg_val<uint32_t>(3);  // row-split threshold (row_split plans only)
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);
    const uint32_t walk_rot = get_arg_val<uint32_t>(2);  // R3 bank-stagger start (host: BANK_STAGGER)

    const auto input_accessor = TensorAccessor(input_args, input_addr, in_page_bytes);
    [[maybe_unused]] const auto output_accessor = TensorAccessor(output_args, output_addr, page_bytes);

    // prepare_zero_page (reader's own; only when it owns zero writes or split edge halves — BB-06: complete
    // before first use)
    uint32_t zero_page_addr = 0;
    if constexpr (writes_zero || split_edges) {
        dataflow_kernel_lib::prepare_zero_tile<cb_zero_tile_reader>();
        cb_wait_front(cb_zero_tile_reader, 1);
        zero_page_addr = get_read_ptr(cb_zero_tile_reader);
    }

    [[maybe_unused]] uint32_t staging_addr = 0;
    if constexpr (staged) {
        staging_addr = get_write_ptr(cb_rm_staging);  // reader-private scratch, never pushed
    }

    g6_triu::Walk cursor =
        g6_triu::make_walk<tensor_w_tiles, tensor_h_tiles, tile_stride>(first_tile, walk_rot, core_tiles);
    uint32_t zero_idx = 0;  // per-class ownership counters (same walk as the writer)
    uint32_t nz_idx = 0;

    for (uint32_t m0 = 0; m0 < core_tiles; m0 += block_tiles) {
        const uint32_t n = (core_tiles - m0) < block_tiles ? (core_tiles - m0) : block_tiles;  // ragged in work only
        if constexpr (writes_nz) {
            if (m0 != 0) {
                noc_async_writes_flushed();  // slots this RISC wrote from may be refilled below
            }
        }
        cb_reserve_back(cb_fill, block_tiles);
        const uint32_t block_addr = get_write_ptr(cb_fill);

        // load_nonzero_tiles_block
        const g6_triu::Walk block_start = cursor;
        const uint32_t block_nz_idx = nz_idx;
        bool any_edge = false;
        for (uint32_t s = 0; s < n; ++s) {
            const g6_triu::TileClass cls = g6_triu::classify(g6_triu::tile_delta<row_split>(cursor, d, split));
            if (cls != g6_triu::TileClass::Zero) {
                if constexpr (rm_mode == g6_triu::RmMode::Tile) {
                    noc_async_read_tile(cursor.t, input_accessor, block_addr + s * page_bytes);
                } else if constexpr (rm_mode == g6_triu::RmMode::Direct) {
                    g6_triu::read_tile_rm<Fmt, rm_mode, in_page_bytes, in_pages_per_row, tensor_w_tiles>(
                        input_accessor, cursor, block_addr + s * page_bytes);
                }
                any_edge |= (cls == g6_triu::TileClass::Edge);
            }
            g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(cursor);
        }

        if constexpr (via_compute) {
            g6_triu::read_block_rm_rows<
                Fmt,
                row_split,
                in_page_bytes,
                in_pages_per_row,
                tensor_w_tiles,
                tensor_h_tiles,
                tile_stride>(input_accessor, block_start, n, d, split, block_addr, rm_row_stride);
        }
        if constexpr (staged) {
            g6_triu::stage_block_rm<
                Fmt,
                row_split,
                in_page_bytes,
                in_pages_per_row,
                tensor_w_tiles,
                tensor_h_tiles,
                tile_stride>(input_accessor, block_start, n, d, split, staging_addr);
        }

        // store_zero_tiles_block (reader share), issued while the reads are in flight
        if constexpr (writes_zero) {
            g6_triu::Walk c = block_start;
            for (uint32_t s = 0; s < n; ++s) {
                if (g6_triu::classify(g6_triu::tile_delta<row_split>(c, d, split)) == g6_triu::TileClass::Zero) {
                    if (g6_triu::reader_owns<reader_zero_num, share_den>(zero_idx++)) {
                        noc_async_write_tile(c.t, output_accessor, zero_page_addr);
                    }
                }
                g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(c);
            }
        }
        noc_async_read_barrier();

        // Staged ROW_MAJOR tilize: each nonzero tile from its row-major staging run into face order.
        if constexpr (staged) {
            g6_triu::unstage_block_rm<Fmt, row_split, tensor_w_tiles, tensor_h_tiles, tile_stride>(
                block_start, n, d, split, staging_addr, block_addr);
        }

        // mask_edge_tiles_block (Reader placement: every edge tile, before the writer sees the block)
        if constexpr (edge_mask == g6_triu::EdgeMask::Reader) {
            if (any_edge) {
                g6_triu::Walk c = block_start;
                for (uint32_t s = 0; s < n; ++s) {
                    const int32_t delta = g6_triu::tile_delta<row_split>(c, d, split);
                    if (g6_triu::classify(delta) == g6_triu::TileClass::Edge) {
                        if constexpr (via_compute) {
                            g6_triu::mask_rm_tile<Fmt, row_split>(
                                block_addr + s * rm_tile_row_bytes, rm_row_stride, c, delta, split);
                        } else {
                            g6_triu::mask_tile<Fmt, row_split>(block_addr + s * page_bytes, c, delta, split);
                        }
                    }
                    g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(c);
                }
            }
        }

        cb_push_back(cb_fill, block_tiles);  // nominal quantum (ring-wrap invariant)

        // store_nonzero_tiles_block (reader share): the writer skips these slots
        if constexpr (writes_nz) {
            g6_triu::Walk c = block_start;
            uint32_t i = block_nz_idx;
            for (uint32_t s = 0; s < n; ++s) {
                const int32_t delta = g6_triu::tile_delta<row_split>(c, d, split);
                const g6_triu::TileClass cls = g6_triu::classify(delta);
                const uint32_t slot = block_addr + s * page_bytes;
                if (split_edges && cls == g6_triu::TileClass::Edge) {
                    g6_triu::store_edge_half<Fmt, 0>(slot, delta, zero_page_addr, output_accessor, c.t);
                } else if (g6_triu::in_nz_share<edge_mask>(cls)) {
                    if (g6_triu::reader_owns<reader_nz_num, share_den>(i++)) {
                        if constexpr (edge_mask == g6_triu::EdgeMask::Owner) {
                            if (cls == g6_triu::TileClass::Edge) {
                                g6_triu::mask_tile<Fmt, row_split>(slot, c, delta, split);
                            }
                        }
                        noc_async_write_tile(c.t, output_accessor, slot);
                    }
                }
                g6_triu::advance<tensor_w_tiles, tensor_h_tiles, tile_stride>(c);
            }
            nz_idx = i;
        }
    }
    if constexpr (writes_zero || writes_nz) {
        noc_async_write_barrier();  // BB-03
    }
}

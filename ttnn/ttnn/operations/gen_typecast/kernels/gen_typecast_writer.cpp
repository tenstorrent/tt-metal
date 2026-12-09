// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_typecast writer (BRISC / NoC1) — block operation `store_block` (op_design.md, Block schedule).
// Drains cb_output_tiles in blocks of `block_tiles` (a ragged last block waits/pops its actual
// extent, matching reader and compute), writes the tiles of each block to [start_tile, start_tile + core_tiles),
// flushes before releasing the slot, and ends with one write barrier so no transaction is in flight at exit (BB-03).
// Perf 1: each tile writes only its LIVE faces (gen_typecast_tile_faces.hpp, the reader's twin); the output
// padding faces are left untouched (padding-in-ttnn §1: output padding is not the op's contract). Writes are
// single-packet (a tile <= 4 KB < NOC_MAX_BURST_SIZE).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_typecast_zones.hpp"
#include "gen_typecast_dram_endpoint.hpp"
#include "gen_typecast_rm_rows.hpp"
#include "gen_typecast_tile_faces.hpp"

// rm_mode (regime R2 `rm_pseudo_tile_stream`): mirror of the reader. Per block of `rows_per_block` rows:
// wait the block's ceil(rows * W / 1024) dense pseudo-tile pages, expand the rows into bank-run order in
// the 64B-aligned staging zone (aligned-page stride), release the CB slot, then ONE NoC write per bank run
// (rows r, r+nb, ... are adjacent in their bank). The staging zone is reused only after the previous
// block's writes are flushed. Padding bytes of each aligned page slot are don't-care.

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t rm_mode = get_compile_time_arg_val(3);
    constexpr uint32_t cb_output_staging = get_compile_time_arg_val(4);
    constexpr uint32_t rows_per_block = get_compile_time_arg_val(5);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t values_per_row = get_compile_time_arg_val(7);
    constexpr uint32_t staging_align = get_compile_time_arg_val(8);
    constexpr uint32_t staging_depth = get_compile_time_arg_val(9);
    // TILE only: tile grid per batch slice, W % 32, H % 32 and the output tile's byte geometry (face skip).
    constexpr uint32_t tensor_tile_cols = get_compile_time_arg_val(10);
    constexpr uint32_t w_tail = get_compile_time_arg_val(11);
    constexpr uint32_t tensor_tile_rows = get_compile_time_arg_val(12);
    constexpr uint32_t h_tail = get_compile_time_arg_val(13);
    constexpr uint32_t tile_hdr_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(15);
    // RM only: bytes written per row (0 = one write per bank run of whole aligned slots; > 0 = one stateful
    // single-packet write of the row's leading granule per row; the rest of the slot is padding, untouched).
    constexpr uint32_t wr_granule = get_compile_time_arg_val(16);
    constexpr uint32_t cb_rm_mailbox = get_compile_time_arg_val(17);  // RM only (TILE: inert)
    // TILE only: 1 = alternate DRAM endpoints (Perf 2 split, gen_typecast_dram_endpoint.hpp), 0 = plain writes. The
    // host sets it from the program's DRAM write transfers per bank (EP_SPLIT_MIN_WRITES_PER_BANK, Perf 3); RM:
    // always 1.
    constexpr uint32_t ep_split = get_compile_time_arg_val(18);
    constexpr auto output_args = TensorAccessorArgs<19>();

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t core_tiles = get_arg_val<uint32_t>(1);

    // out_page_bytes is the aligned page size (TILE: the tile; RM: the aligned row slot).
    const auto output_accessor = TensorAccessor(output_args, output_addr, out_page_bytes);
    // Perf 2: each DRAM bank's NoC1 writes alternate between two of its NoC endpoints (raw address rewrite,
    // justification in gen_typecast_dram_endpoint.hpp). RM: always. TILE: only with ep_split (Perf 3,
    // perf_experiments/lean_tile_dataflow): on a small cast the init loop and the per-write rewrite sit on the serial
    // chain (Q2198 955 -> 884 ns without), and the split pays only when many writes queue at each bank.
    gen_ep::WriteEndpointSplit ep;
    if constexpr (rm_mode || ep_split) {
        ep.init();
    }
    auto tile_dst = [&](uint64_t a) {
        if constexpr (ep_split) {
            return ep.apply(a);
        } else {
            return a;
        }
    };

    if constexpr (rm_mode) {
        // start_tile / core_tiles carry start_row / core_rows here.
        // staging_depth >= 2: block b is expanded into its own staging slot while block b-1's writes are
        // still leaving the other slot; the flush after the expansion retires b-1 (the only block in flight),
        // which also frees slot (b+1) % depth before the next expansion.
        constexpr uint32_t pseudo_tile_values = 1024;
        const uint32_t nb = output_accessor.contiguous_page_stride();
        const uint32_t run_rot = get_arg_val<uint32_t>(2);  // first bank run this core issues (bank stagger)
        const uint32_t staging0 = (get_write_ptr(cb_output_staging) + staging_align - 1) & ~(staging_align - 1);
        const uint32_t staging_bytes = rows_per_block * out_page_bytes;
        const uint32_t end_row = start_tile + core_tiles;
        const uint32_t mailbox = get_write_ptr(cb_rm_mailbox);  // Perf 2: parallel expansion (gen_typecast_rm_rows.hpp)
        uint32_t seq = 0;
        uint32_t stage = 0;
        for (uint32_t blk = start_tile; blk < end_row; blk += rows_per_block) {
            G6_ZONE("WRITE_BLOCK");
            const uint32_t rows = (end_row - blk < rows_per_block) ? (end_row - blk) : rows_per_block;
            const uint32_t block_pages = (rows * values_per_row + pseudo_tile_values - 1) / pseudo_tile_values;
            const uint32_t staging = staging0 + stage * staging_bytes;
            {
                G6_ZONE("WRITE_WAIT_DATA");
                cb_wait_front(cb_output_tiles, block_pages);
            }
            if constexpr (staging_depth == 1) {
                noc_async_writes_flushed();  // previous block's writes have left the (single) staging zone
            }
            {
                const uint32_t dense = get_read_ptr(cb_output_tiles);
                constexpr uint32_t P = gen_rm::kExpandParts;
                gen_rm::lead_block<P>(
                    mailbox,
                    gen_rm::kMbExpand,
                    gen_rm::kSyncExpandGo,
                    gen_rm::kSyncExpandDone,
                    ++seq,
                    rows,
                    dense,
                    staging,
                    [&] { gen_rm::expand_part<row_bytes, out_page_bytes, P>(0, dense, staging, rows); });
            }
            cb_pop_front(cb_output_tiles, block_pages);
            if constexpr (staging_depth > 1) {
                noc_async_writes_flushed();  // block blk-1 left its slot (overlapped with the expansion above)
            }
            gen_rm::for_each_run(rows, nb, run_rot, [&](uint32_t j, uint32_t slot, uint32_t cnt) {
                const uint64_t run_addr = ep.apply(output_accessor.get_noc_addr(blk + j));
                if constexpr (wr_granule == 0) {
                    noc_async_write(staging + slot * out_page_bytes, run_addr, cnt * out_page_bytes);
                } else {
                    noc_async_write_one_packet_set_state(run_addr, wr_granule);
                    uint32_t src = staging + slot * out_page_bytes;
                    uint32_t dst = static_cast<uint32_t>(run_addr);
                    for (uint32_t k = 0; k < cnt; ++k) {
                        noc_async_write_one_packet_with_state(src, dst);
                        src += out_page_bytes;
                        dst += out_page_bytes;
                    }
                }
            });
            stage = (stage + 1 == staging_depth) ? 0 : stage + 1;
        }
        noc_async_write_barrier();
    } else {
        constexpr uint32_t Wt = tensor_tile_cols;
        constexpr uint32_t Ht = tensor_tile_rows;
        constexpr bool skip_r = w_tail >= 1 && w_tail <= 16;
        constexpr bool skip_b = h_tail >= 1 && h_tail <= 16;
        const uint32_t end_tile = start_tile + core_tiles;
        gen_faces::TilePos tp = gen_faces::tile_pos<Wt, Ht>(start_tile);
        for (uint32_t block_start = start_tile; block_start < end_tile; block_start += block_tiles) {
            const uint32_t extent = (end_tile - block_start < block_tiles) ? (end_tile - block_start) : block_tiles;
            {
                G6_ZONE("WRITE_WAIT_DATA");
                cb_wait_front(cb_output_tiles, extent);
            }
            G6_ZONE("WRITE_BLOCK");
            uint32_t l1 = get_read_ptr(cb_output_tiles);
            for (uint32_t t = 0; t < extent; ++t) {
                const uint32_t page = block_start + t;
                gen_faces::for_live_segments<out_page_bytes, tile_hdr_bytes, face_bytes, skip_r, skip_b, Wt, Ht>(
                    tp, [&](uint32_t off, uint32_t bytes) {
                        noc_async_write_one_packet(l1 + off, tile_dst(output_accessor.get_noc_addr(page, off)), bytes);
                    });
                gen_faces::advance<Wt, Ht>(tp);
                l1 += out_page_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_output_tiles, extent);
        }
        noc_async_write_barrier();
    }
}

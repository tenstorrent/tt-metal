// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MoE decode weighted sum over k (tt/fused/moe_ksum.py), reader.
//
// The combine output [k, 1, N, H] (ROW_MAJOR, one page per (slot j, token t) row, page j * N + t) is read as the
// flat matrix F [k * N, H]: row r = j * N + t is page r. The k-sum out[t, :] = sum_j w[t, j] * F[j * N + t, :] is the
// matmul S @ F with the selector S [N, k * N], S[t, j * N + t] = w[t, j] (as tt/moe.py weighted_sum_over_k builds it
// from the routing weights, the expand and the mask constants).
//
// Per block of `block` output columns c0 .. c0 + block - 1 (32 elements of H each): row_tiles row-major blocks of
// 32 rows x block * 64 bytes into cb_rm, block b holding rows 32 b .. 32 b + 31 of F[:, 32 c0 : 32 (c0 + block)] (rows
// past k * N are zero), one contiguous read per row and one barrier per column block, which the compute tilizes and
// multiplies by S_b column by column. The routing weights tile [N, k] (TILE) comes into cb_w (scratch) with the first
// block's reads; the row_tiles selector tiles S_b = S[:, 32 b : 32 b + 32] go into cb_sel once per core, built while
// the compute tilizes the first block.
//
// Named compile-time args: cb_rm, cb_sel, cb_w, tokens (N), top_k (k), row_tiles, block (columns per block).
// Compile-time args: TensorAccessorArgs of combined, weights, chained from 0.
// Runtime args: 0 combined addr, 1 weights addr, 2 first column, 3 columns (a multiple of block).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t ROW_BYTES = 64;  // 32 bf16 values: one tile-wide slice of a row

// bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15).
inline uint32_t tile_word(uint32_t r, uint32_t c) { return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15); }

inline void zero_words(uint32_t addr, uint32_t bytes) {
    const CoreLocalMem<volatile uint32_t> words(addr);
    for (uint32_t i = 0; i < bytes / 4; ++i) {
        words[i] = 0;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t combined_addr = get_arg_val<uint32_t>(0);
    const uint32_t weights_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_column = get_arg_val<uint32_t>(2);
    const uint32_t columns = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_rm = get_named_compile_time_arg_val("cb_rm");
    constexpr uint32_t cb_sel = get_named_compile_time_arg_val("cb_sel");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t block = get_named_compile_time_arg_val("block");
    constexpr uint32_t rows = tokens * top_k;
    constexpr uint32_t block_row_bytes = block * ROW_BYTES;
    static_assert(rows <= row_tiles * 32, "row_tiles must cover k * N rows");
    constexpr auto combined_args = TensorAccessorArgs<0>();
    constexpr auto weights_args = TensorAccessorArgs<combined_args.next_compile_time_args_offset()>();

    const auto combined = TensorAccessor(combined_args, combined_addr);
    const auto weights = TensorAccessor(weights_args, weights_addr);
    const uint32_t tile_bytes = get_tile_size(cb_sel);
    const Noc noc;
    DataflowBuffer w_tile(cb_w);
    DataflowBuffer sel(cb_sel);
    DataflowBuffer rm(cb_rm);

    // One column block's slice of F, all row_tiles tile rows at once: one contiguous block * 64-byte read per row
    // (rows past k * N are zeroed), every read of the block in flight before a single barrier.
    constexpr uint32_t chunk_pages = row_tiles * block;
    auto issue_chunk = [&](uint32_t c0) {
        rm.reserve_back(chunk_pages);
        const uint32_t base = rm.get_write_ptr();
        for (uint32_t r = 0; r < row_tiles * 32; ++r) {
            if (r < rows) {
                noc.async_read(
                    combined,
                    rm,
                    block_row_bytes,
                    {.page_id = r, .offset_bytes = c0 * ROW_BYTES},
                    {.offset_bytes = r * block_row_bytes});
            } else {
                zero_words(base + r * block_row_bytes, block_row_bytes);
            }
        }
    };

    // The routing weights tile (scratch, never pushed) and the first column block share one barrier.
    w_tile.reserve_back(1);
    noc.async_read(weights, w_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
    issue_chunk(first_column);
    noc.async_read_barrier();
    rm.push_back(chunk_pages);
    const CoreLocalMem<volatile uint16_t> w(w_tile.get_write_ptr());

    // Selector tiles S_b: S[t, r] = w[t, j] for the flattened rows r = j * N + t of tile b only. Built while the
    // compute tilizes the first block.
    for (uint32_t b = 0; b < row_tiles; ++b) {
        sel.reserve_back(1);
        zero_words(sel.get_write_ptr(), tile_bytes);
        const CoreLocalMem<volatile uint16_t> s(sel.get_write_ptr());
        const uint32_t last = (b + 1) * 32 < rows ? (b + 1) * 32 : rows;
        for (uint32_t r = b * 32; r < last; ++r) {
            const uint32_t j = r / tokens, t = r % tokens;
            s[tile_word(t, r % 32)] = w[tile_word(t, j)];
        }
        sel.push_back(1);
    }

    // Any further column blocks of this core.
    for (uint32_t c0 = first_column + block; c0 < first_column + columns; c0 += block) {
        issue_chunk(c0);
        noc.async_read_barrier();
        rm.push_back(chunk_pages);
    }
}

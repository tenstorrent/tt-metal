// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// MoE decode weighted sum over k (tt/fused/moe_ksum.py), reader.
//
// The combine output [k, 1, N, H] (ROW_MAJOR, one page per (slot j, token t) row, page j * N + t) is read as the
// matrix F [k * 32, H] with each slot in a tile row of its own: row j * 32 + t is page j * N + t for t < N, and zero
// for t >= N. The k-sum out[t, :] = sum_j w[t, j] * F[j * 32 + t, :] is the matmul S @ F with the selector
// S [N, k * 32], S[t, j * 32 + t] = w[t, j]: tile j of S is diagonal. A token's k terms are then one per K tile, at
// its own row, for any N, so a row rounds the same at every N (plain decode and the verify step).
//
// Per block of `block` output columns c0 .. c0 + block - 1 (32 elements of H each): k row-major blocks of
// 32 rows x block * 64 bytes into cb_rm, block j holding slot j's N rows of F[:, 32 c0 : 32 (c0 + block)] and zero
// rows below them (explicit zeros: S's zeros times a non-finite value would not be 0), one contiguous read per row and
// the zero rows read from the core's zero region, all before one barrier per column block. The compute tilizes them
// and multiplies by S_j column by column. The routing weights tile [N, k] (TILE) comes into cb_w (scratch) with the
// first block's reads, and the k selector tiles are zeroed in the same wave; their diagonals are written after it,
// while the compute tilizes the first block.
//
// weights_rm = 1: the routing weights come ROW_MAJOR [1, 1, N, k] (the fused router tail's output, one page of k bf16
// per token) instead of TILE: token t's page lands at byte t * W_RM_STRIDE of cb_w and w[t, j] is word
// t * W_RM_STRIDE / 2 + j there, instead of tile_word(t, j). The same bf16 values (a tilize moves them unchanged), so
// the selector and the sum are bitwise the same, without the tilize of the weights before the program.
//
// Named compile-time args: cb_rm, cb_sel, cb_w, tokens (N), top_k (k), row_tiles (= k), block (columns per block),
// weights_rm (0 / 1), w_row_bytes (k * 2: one ROW_MAJOR weights page).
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
// Bytes between two tokens' ROW_MAJOR weight rows in cb_w (weights_rm): 32 rows of 64 bytes fill the one-tile cb_w, and
// 64 keeps every row's destination aligned for the NoC read.
constexpr uint32_t W_RM_STRIDE = 64;

// bf16 tile element (r, c) is 16-bit word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15).
inline uint32_t tile_word(uint32_t r, uint32_t c) { return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15); }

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
    constexpr bool weights_rm = get_named_compile_time_arg_val("weights_rm") != 0;
    constexpr uint32_t w_row_bytes = get_named_compile_time_arg_val("w_row_bytes");
    static_assert(tokens <= 32 && row_tiles == top_k, "one tile row per slot, N <= 32");
    static_assert(!weights_rm || (w_row_bytes == top_k * 2 && w_row_bytes <= W_RM_STRIDE), "k bf16 weights per row");
    constexpr uint32_t block_row_bytes = block * ROW_BYTES;
    constexpr auto combined_args = TensorAccessorArgs<0>();
    constexpr auto weights_args = TensorAccessorArgs<combined_args.next_compile_time_args_offset()>();

    const auto combined = TensorAccessor(combined_args, combined_addr);
    const auto weights = TensorAccessor(weights_args, weights_addr);
    const uint32_t tile_bytes = get_tile_size(cb_sel);
    const Noc noc;
    DataflowBuffer w_tile(cb_w);
    DataflowBuffer sel(cb_sel);
    DataflowBuffer rm(cb_rm);

    // One column block's slice of F, the k slot tile rows at once: one contiguous block * 64-byte read per token row
    // and the 32 - N padding rows of each slot zeroed from the zero region, every transfer in flight before one
    // barrier.
    constexpr uint32_t chunk_pages = row_tiles * block;
    auto issue_chunk = [&](uint32_t c0) {
        rm.reserve_back(chunk_pages);
        for (uint32_t j = 0; j < top_k; ++j) {
            for (uint32_t t = 0; t < tokens; ++t) {
                noc.async_read(
                    combined,
                    rm,
                    block_row_bytes,
                    {.page_id = j * tokens + t, .offset_bytes = c0 * ROW_BYTES},
                    {.offset_bytes = (j * 32 + t) * block_row_bytes});
            }
            if constexpr (tokens < 32) {
                noc.async_write_zeros(
                    rm, (32 - tokens) * block_row_bytes, {.offset_bytes = (j * 32 + tokens) * block_row_bytes});
            }
        }
    };

    // The routing weights tile (scratch, never pushed), the zeroed selector tiles and the first column block share one
    // barrier.
    w_tile.reserve_back(1);
    if constexpr (weights_rm) {
        for (uint32_t t = 0; t < tokens; ++t) {
            noc.async_read(weights, w_tile, w_row_bytes, {.page_id = t}, {.offset_bytes = t * W_RM_STRIDE});
        }
    } else {
        noc.async_read(weights, w_tile, tile_bytes, {.page_id = 0}, {.offset_bytes = 0});
    }
    sel.reserve_back(row_tiles);
    noc.async_write_zeros(sel, row_tiles * tile_bytes, {.offset_bytes = 0});
    issue_chunk(first_column);
    noc.async_read_barrier();
    rm.push_back(chunk_pages);
    const CoreLocalMem<volatile uint16_t> w(w_tile.get_write_ptr());

    // Selector tile j is diagonal: S_j[t, t] = w[t, j]. Written while the compute tilizes the first block.
    const CoreLocalMem<volatile uint16_t> s(sel.get_write_ptr());
    for (uint32_t j = 0; j < top_k; ++j) {
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t w_word = weights_rm ? t * (W_RM_STRIDE / 2) + j : tile_word(t, j);
            s[j * (tile_bytes / 2) + tile_word(t, t)] = w[w_word];
        }
    }
    sel.push_back(row_tiles);

    // Any further column blocks of this core.
    for (uint32_t c0 = first_column + block; c0 < first_column + columns; c0 += block) {
        issue_chunk(c0);
        noc.async_read_barrier();
        rm.push_back(chunk_pages);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_embedding writer (BRISC / NoC1): store_tiles_block.
//
// Per unit: wait for its block_width_tiles tiles, write them to their output tile ids
// (tile_row * tensor_width_tiles + chunk * block_width_tiles + j), flush (the CB slot can
// be recycled once the data left L1), pop. One write barrier at kernel end.
// No kernel_lib helper writes whole tiles to an interleaved tensor (write_sticks_after_untilize
// writes RM sticks), so the writes are raw NoC writes through TensorAccessor.
// Perf 1: with token_split > 1 this core owns one face-row band of every tile and writes only it
// (two band writes per tile, one 1 KB write at 16 rows): no helper writes a partial tile.
// Perf 2: store_tiles_block is one templated phase, run for the whole units and then for the remainder
// tail pieces (tail_width_tiles wide, a unit of the virtual split width_chunks * tail_split), in the
// reader's order.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
constexpr uint32_t main_width_tiles = get_compile_time_arg_val(1);
constexpr uint32_t main_width_chunks = get_compile_time_arg_val(2);
constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(3);
constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
constexpr uint32_t main_token_split = get_compile_time_arg_val(5);  // cores sharing one unit's 32 tokens
constexpr bool any_dual_noc = get_compile_time_arg_val(6) != 0;     // the reader also reads on this RISC's NoC
constexpr uint32_t tail_width_tiles = get_compile_time_arg_val(7);
constexpr uint32_t tail_width_chunks = get_compile_time_arg_val(8);
// Refinement 4: a ROW_MAJOR result. There is no compute kernel; this writer consumes the reader's gathered
// rows (cb_output_tiles is then cb_gathered_rows) and writes each valid token's row chunk to its result
// page (one page per token) at the chunk's column offset. out_page_bytes is the result's aligned page.
constexpr bool rm_output = get_compile_time_arg_val(9) != 0;
constexpr uint32_t ct_rows_per_image = get_compile_time_arg_val(10);
constexpr uint32_t ct_tokens_per_image = get_compile_time_arg_val(11);
constexpr auto out_args = TensorAccessorArgs<12>();

template <uint32_t block_width_tiles, uint32_t width_chunks, uint32_t token_split, typename OutAcc>
void store_rows_phase(
    const OutAcc& out_acc,
    uint32_t unit_begin,
    uint32_t num_units,
    const uint32_t rows_per_image,
    const uint32_t tokens_per_image) {
    constexpr uint32_t chunk_bytes = block_width_tiles * 32 * 2;
    constexpr uint32_t sub_rows = 32 / token_split;
    for (uint32_t j = 0; j < num_units; ++j) {
        const uint32_t u = unit_begin + j;
        const uint32_t wu = u / token_split;
        const uint32_t tile_row = wu / width_chunks;
        const uint32_t chunk = wu % width_chunks;
        const uint32_t b = tile_row / rows_per_image;
        const uint32_t r = tile_row % rows_per_image;
        const uint32_t left = tokens_per_image - r * 32;
        const uint32_t valid = left < 32 ? left : 32;
        const uint32_t t0 = (u % token_split) * sub_rows;
        const uint32_t t1 = (t0 + sub_rows) < valid ? (t0 + sub_rows) : valid;
        const uint32_t col = chunk * chunk_bytes;
        const uint32_t room = out_page_bytes - col;
        const uint32_t bytes = room < chunk_bytes ? room : chunk_bytes;
        const uint32_t first_page = b * tokens_per_image + r * 32;
        {
            G6_ZONE("store_wait_front");
            cb_wait_front(cb_output_tiles, block_width_tiles);
        }
        {
            G6_ZONE("store_rows_block");
            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
            for (uint32_t t = t0; t < t1; ++t) {
                noc_async_write(l1_base + t * chunk_bytes, out_acc.get_noc_addr(first_page + t, col), bytes);
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_output_tiles, block_width_tiles);
    }
}

template <uint32_t block_width_tiles, uint32_t width_chunks, uint32_t token_split, typename OutAcc>
void store_phase(const OutAcc& out_acc, uint32_t unit_begin, uint32_t num_units, uint32_t stagger) {
    const uint32_t tile_bytes = get_tile_size(cb_output_tiles);
    stagger %= block_width_tiles;
    for (uint32_t j = 0; j < num_units; ++j) {
        const uint32_t u = unit_begin + j;
        const uint32_t wu = u / token_split;
        const uint32_t tile_row = wu / width_chunks;
        const uint32_t chunk = wu % width_chunks;
        const uint32_t base_tile = tile_row * tensor_width_tiles + chunk * block_width_tiles;

        {
            G6_ZONE("store_wait_front");
            cb_wait_front(cb_output_tiles, block_width_tiles);
        }
        {
            G6_ZONE("store_tiles_block");
            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
            if constexpr (token_split == 1) {
                uint32_t k = stagger;
                for (uint32_t i = 0; i < block_width_tiles; ++i) {
                    noc_async_write(l1_base + k * tile_bytes, out_acc.get_noc_addr(base_tile + k), tile_bytes);
                    if (++k == block_width_tiles) {
                        k = 0;
                    }
                }
            } else {
                // This core owns tile rows [t0, t0 + sub_rows) of every tile of the unit: in the face
                // layout that is one face-row band of the left face and the same band of the right face
                // (contiguous when sub_rows == 16). sub_rows <= 16 and a power of two: no face crossing.
                constexpr uint32_t sub_rows = 32 / token_split;
                constexpr uint32_t face_row_bytes = 16 * 2;  // 16 bf16
                constexpr uint32_t face_bytes = 16 * face_row_bytes;
                constexpr uint32_t band_bytes = sub_rows * face_row_bytes;
                const uint32_t t0 = (u % token_split) * sub_rows;
                const uint32_t off = (t0 >= 16 ? 2 * face_bytes : 0) + (t0 % 16) * face_row_bytes;
                for (uint32_t k = 0; k < block_width_tiles; ++k) {
                    const uint32_t src = l1_base + k * tile_bytes + off;
                    if constexpr (sub_rows == 16) {
                        noc_async_write(src, out_acc.get_noc_addr(base_tile + k, off), 2 * face_bytes);
                    } else {
                        noc_async_write(src, out_acc.get_noc_addr(base_tile + k, off), band_bytes);
                        noc_async_write(
                            src + face_bytes, out_acc.get_noc_addr(base_tile + k, off + face_bytes), band_bytes);
                    }
                }
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_output_tiles, block_width_tiles);
    }
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    // bank_stagger: first tile-column of each unit's walk (wraps); 0 = in-order walk.
    const uint32_t stagger = get_arg_val<uint32_t>(3);
    const uint32_t tail_begin = get_arg_val<uint32_t>(4);  // first tail piece (virtual unit index)
    const uint32_t tail_pieces = get_arg_val<uint32_t>(5);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    if constexpr (rm_output) {
        const uint32_t tokens_per_image = ct_tokens_per_image;
        const uint32_t rows_per_image = ct_rows_per_image;
        store_rows_phase<main_width_tiles, main_width_chunks, main_token_split>(
            out_acc, unit_begin, num_units, rows_per_image, tokens_per_image);
        store_rows_phase<tail_width_tiles, tail_width_chunks, 1>(
            out_acc, tail_begin, tail_pieces, rows_per_image, tokens_per_image);
    } else {
        store_phase<main_width_tiles, main_width_chunks, main_token_split>(out_acc, unit_begin, num_units, stagger);
        {
            G6_ZONE("store_tail_phase");
            store_phase<tail_width_tiles, tail_width_chunks, 1>(out_acc, tail_begin, tail_pieces, stagger);
        }
    }
    {
        G6_ZONE("store_final_barrier");
        noc_async_write_barrier();
    }
    if constexpr (any_dual_noc) {
        // dual_noc: the reader (NCRISC) issued row reads on this RISC's NoC, which advanced the NIU's
        // read-response counter behind this RISC's software counter (dedicated NoC mode). All of them
        // have landed: the reader barriers both NoCs before every push, and these tiles were tilized from
        // its last push. Adopt the hardware count so the firmware's end-of-kernel "reads flushed" check
        // (and any later read barrier on this RISC) sees a consistent counter.
        noc_reads_num_issued[noc_index] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
    }
}

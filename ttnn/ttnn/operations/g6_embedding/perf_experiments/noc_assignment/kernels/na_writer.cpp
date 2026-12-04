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

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_embedding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t width_chunks = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_width_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t token_split = get_compile_time_arg_val(5);  // cores sharing one unit's 32 tokens
    constexpr bool dual_noc = get_compile_time_arg_val(6) != 0;    // the reader also reads on this RISC's NoC
    // noc_assignment experiment: write_split_period (CT 7) = P > 0 spreads the tile writes over both
    // NoCs: tile k goes on the other NoC when k % P == P - 1 (P = 2: alternate). Raw writes, as in the op.
    constexpr uint32_t write_split_period = get_compile_time_arg_val(7);
    constexpr bool write_split = write_split_period != 0;
    constexpr auto out_args = TensorAccessorArgs<8>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_begin = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);
    // bank_stagger: first tile-column of each unit's walk (wraps); 0 = in-order walk.
    const uint32_t stagger = get_arg_val<uint32_t>(3);

    const auto out_acc = TensorAccessor(out_args, out_addr, out_page_bytes);
    const uint32_t tile_bytes = get_tile_size(cb_output_tiles);
    const uint8_t noc_b = 1 - noc_index;
    if constexpr (write_split) {
        // The other NoC is the reader's in dedicated mode; it issues no writes there, so this RISC's
        // software write counters for it are seeded from the NIU here.
        noc_local_state_init(noc_b);
    }
    auto noc_of = [&](uint32_t k) -> uint8_t {
        if constexpr (write_split) {
            return (k % write_split_period == write_split_period - 1) ? noc_b : noc_index;
        } else {
            return noc_index;
        }
    };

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
                    const uint8_t nc = noc_of(k);
                    noc_async_write(
                        l1_base + k * tile_bytes, out_acc.get_noc_addr(base_tile + k, 0, nc), tile_bytes, nc);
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
                    const uint8_t nc = noc_of(k);
                    if constexpr (sub_rows == 16) {
                        noc_async_write(src, out_acc.get_noc_addr(base_tile + k, off, nc), 2 * face_bytes, nc);
                    } else {
                        noc_async_write(src, out_acc.get_noc_addr(base_tile + k, off, nc), band_bytes, nc);
                        noc_async_write(
                            src + face_bytes,
                            out_acc.get_noc_addr(base_tile + k, off + face_bytes, nc),
                            band_bytes,
                            nc);
                    }
                }
            }
            noc_async_writes_flushed();
            if constexpr (write_split) {
                noc_async_writes_flushed(noc_b);
            }
        }
        cb_pop_front(cb_output_tiles, block_width_tiles);
    }
    {
        G6_ZONE("store_final_barrier");
        noc_async_write_barrier();
        if constexpr (write_split) {
            noc_async_write_barrier(noc_b);
        }
    }
    if constexpr (dual_noc) {
        // dual_noc: the reader (NCRISC) issued row reads on this RISC's NoC, which advanced the NIU's
        // read-response counter behind this RISC's software counter (dedicated NoC mode). All of them
        // have landed: the reader barriers both NoCs before every push, and these tiles were tilized from
        // its last push. Adopt the hardware count so the firmware's end-of-kernel "reads flushed" check
        // (and any later read barrier on this RISC) sees a consistent counter.
        noc_reads_num_issued[noc_index] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
    }
}

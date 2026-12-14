// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

constexpr uint32_t NUM_TILES_IN_TILIZED_CHUNK = 32;

void kernel_main() {
    constexpr uint32_t input_tile_size = get_arg(args::input_tile_size);
    constexpr uint32_t h_page_size = get_arg(args::h_page_size);

    const uint32_t total_tiles_per_row = get_arg(args::total_tiles_per_row);
    const uint32_t total_tiles_per_col = get_arg(args::total_tiles_per_col);

    DataflowBuffer cb_in(dfb::staging);
    DataflowBuffer cb_h_in(dfb::h_in);
    Noc noc;
    // The shards are this core's L1: they are read as loopback NoC endpoints.
    const LocalTensorAccessor<uint32_t> a_shard(tensor::a);
    const LocalTensorAccessor<uint32_t> bx_shard(tensor::bx);
    const LocalTensorAccessor<uint32_t> h_shard(tensor::h_prev);

    const uint32_t num_chunks_per_row =
        (total_tiles_per_row + NUM_TILES_IN_TILIZED_CHUNK - 1) / NUM_TILES_IN_TILIZED_CHUNK;

    const uint32_t chunk_bytes = NUM_TILES_IN_TILIZED_CHUNK * input_tile_size;

    // Copy h_prev data from shard to staging CB via NOC read.
    // cb_h_in is non-shard-backed to keep it at a low L1 address, avoiding unpacker OOB
    // when the h_prev shard is near the L1 boundary.
    const uint32_t h_total_bytes = total_tiles_per_row * h_page_size;
    cb_h_in.reserve_back(num_chunks_per_row);
    noc.async_read(h_shard, cb_h_in, h_total_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    cb_h_in.push_back(num_chunks_per_row);

    // Copy tiles from shard to staging CB chunk by chunk via NOC read.
    // A single staging CB is shared between a and bx: the reader pushes a's chunk, compute
    // consumes it (untilize), then the reader pushes bx's chunk and compute consumes that.
    // Each staging chunk always contains 32 tiles. For row tails shorter than 32 tiles,
    // read only the remaining tiles from the current row and zero-pad the rest so the
    // consumer never observes data from the next row.
    for (uint32_t row = 0; row < total_tiles_per_col; row++) {
        for (uint32_t chunk = 0; chunk < num_chunks_per_row; chunk++) {
            const uint32_t tile_offset_in_row = chunk * NUM_TILES_IN_TILIZED_CHUNK;
            const uint32_t tile_offset = row * total_tiles_per_row + tile_offset_in_row;
            const uint32_t byte_offset = tile_offset * input_tile_size;
            const uint32_t tiles_remaining_in_row =
                tile_offset_in_row < total_tiles_per_row ? (total_tiles_per_row - tile_offset_in_row) : 0;
            const uint32_t tiles_to_read = tiles_remaining_in_row >= NUM_TILES_IN_TILIZED_CHUNK
                                               ? NUM_TILES_IN_TILIZED_CHUNK
                                               : tiles_remaining_in_row;
            const uint32_t bytes_to_copy = tiles_to_read * input_tile_size;

            // Copy a chunk to shared staging CB
            cb_in.reserve_back(NUM_TILES_IN_TILIZED_CHUNK);
            noc.async_read(a_shard, cb_in, bytes_to_copy, {.offset_bytes = byte_offset}, {.offset_bytes = 0});
            noc.async_read_barrier();
            if (bytes_to_copy < chunk_bytes) {
                CoreLocalMem<volatile uint32_t> pad(cb_in.get_write_ptr() + bytes_to_copy);
                const uint32_t padding_words = (chunk_bytes - bytes_to_copy) / sizeof(uint32_t);
                for (uint32_t w = 0; w < padding_words; w++) {
                    pad[w] = 0;
                }
            }
            cb_in.push_back(NUM_TILES_IN_TILIZED_CHUNK);

            // Copy bx chunk to the same shared staging CB (compute pops a first, freeing space)
            cb_in.reserve_back(NUM_TILES_IN_TILIZED_CHUNK);
            noc.async_read(bx_shard, cb_in, bytes_to_copy, {.offset_bytes = byte_offset}, {.offset_bytes = 0});
            noc.async_read_barrier();
            if (bytes_to_copy < chunk_bytes) {
                CoreLocalMem<volatile uint32_t> pad(cb_in.get_write_ptr() + bytes_to_copy);
                const uint32_t padding_words = (chunk_bytes - bytes_to_copy) / sizeof(uint32_t);
                for (uint32_t w = 0; w < padding_words; w++) {
                    pad[w] = 0;
                }
            }
            cb_in.push_back(NUM_TILES_IN_TILIZED_CHUNK);
        }
    }
}

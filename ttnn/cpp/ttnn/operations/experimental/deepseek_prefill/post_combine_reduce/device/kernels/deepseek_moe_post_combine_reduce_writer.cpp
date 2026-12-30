// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"

constexpr uint32_t cb_weights_id = tt::CBIndex::c_1;
constexpr uint32_t cb_output_id = tt::CBIndex::c_16;

constexpr uint32_t num_experts = get_compile_time_arg_val(0);
constexpr uint32_t emb_dim_cb_tiles = get_compile_time_arg_val(1);
constexpr uint32_t emb_dim_out_tiles = get_compile_time_arg_val(2);

constexpr auto weight_accessor_args = TensorAccessorArgs<3>();
constexpr auto output_accessor_args = TensorAccessorArgs<weight_accessor_args.next_compile_time_args_offset()>();
// Per-token weights ([..., num_experts]): a page holds one token's weights; a chunk's 32 pages are read once into
// cb_wtok and each weight is copied into its cb_weights tile by this RISC, instead of one DRAM read per weight.
constexpr bool weights_per_token = get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset()) != 0;
constexpr uint32_t weights_aligned_page_size =
    get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset() + 1);
constexpr uint32_t cb_wtok_id = tt::CBIndex::c_4;
// Weights read per NoC barrier: num_experts (all of a token's weights at once) when the factory sized
// c_1 for two tokens of them, else 1 (c_1 holds a single tile). Always divides num_experts.
constexpr uint32_t weights_per_batch =
    get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset() + 2);
// Output tiles this core writes per 32-token block: its emb slice. emb_dim_out_tiles is the output row stride.
constexpr uint32_t slice_out_tiles = get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset() + 3);
// This core's chunks repeat in every row batch.
constexpr uint32_t num_row_batches = get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset() + 4);
constexpr uint32_t batch_tokens = get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset() + 5);
// Signal the fused reduce-scatter after each row batch.
constexpr bool signal_row_batches =
    get_compile_time_arg_val(output_accessor_args.next_compile_time_args_offset() + 6) != 0;

constexpr uint32_t TOKENS_PER_CHUNK = 32;

void kernel_main() {
    uint32_t weight_addr = get_arg_val<uint32_t>(0);
    uint32_t output_addr = get_arg_val<uint32_t>(1);
    const uint32_t first_token = get_arg_val<uint32_t>(2);
    uint32_t num_chunks = get_arg_val<uint32_t>(3);
    uint32_t out_col_tile_offset = get_arg_val<uint32_t>(4);

    Noc noc;
    CircularBuffer cb_weights(cb_weights_id);
    CircularBuffer cb_output(cb_output_id);

    const uint32_t weight_tile_size = cb_weights.get_tile_size();
    const uint32_t output_tile_size = cb_output.get_tile_size();

    const auto weight_addrg = TensorAccessor(weight_accessor_args, weight_addr);
    const auto weight_tok_addrg = TensorAccessor(weight_accessor_args, weight_addr, weights_aligned_page_size);
    uint32_t wtok_l1 = 0;
    if constexpr (weights_per_token) {
        CircularBuffer cb_wtok(cb_wtok_id);
        wtok_l1 = cb_wtok.get_write_ptr();
    }
    const auto output_addrg = TensorAccessor(output_accessor_args, output_addr);

    constexpr uint32_t cb_output_tiles = emb_dim_cb_tiles * TOKENS_PER_CHUNK;

    OpSignaler row_batch_signaler;
    if constexpr (signal_row_batches) {
        uint32_t signaler_arg_idx = 5;
        row_batch_signaler = OpSignaler(signaler_arg_idx);
    }

    for (uint32_t row_batch = 0; row_batch < num_row_batches; ++row_batch) {
        uint32_t token_start_idx = first_token + row_batch * batch_tokens;
        for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
            if constexpr (weights_per_token) {
                for (uint32_t i = 0; i < TOKENS_PER_CHUNK; ++i) {
                    noc.async_read(
                        weight_tok_addrg,
                        CoreLocalMem<uint32_t>(wtok_l1 + i * weights_aligned_page_size),
                        weights_aligned_page_size,
                        {.page_id = token_start_idx + i},
                        {});
                }
                noc.async_read_barrier();
            }

            // Phase 1: Stream one weight per expert per token for this chunk
            for (uint32_t token_idx = 0; token_idx < TOKENS_PER_CHUNK; ++token_idx) {
                uint32_t global_token_idx = token_start_idx + token_idx;

                // weights_per_batch weights under one barrier. With all of a token's weights per batch, c_1
                // holds two tokens so this runs ahead of compute instead of alternating with it one tile at
                // a time; with one per batch it is the original single-tile stream.
                for (uint32_t expert_base = 0; expert_base < num_experts; expert_base += weights_per_batch) {
                    cb_weights.reserve_back(weights_per_batch);
                    for (uint32_t e = 0; e < weights_per_batch; ++e) {
                        const uint32_t expert_idx = expert_base + e;
                        const uint32_t slot_offset = e * weight_tile_size;
                        if constexpr (weights_per_token) {
                            // The compute kernel reads element 0 (scalar broadcast; the zero test reads elements 0-1).
                            volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                                cb_weights.get_write_ptr() + slot_offset);
                            const volatile tt_l1_ptr uint16_t* src =
                                reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(
                                    wtok_l1 + token_idx * weights_aligned_page_size);
                            dst[0] = src[expert_idx];
                            dst[1] = 0;
                            continue;
                        }
                        uint32_t weight_page_idx = global_token_idx * num_experts + expert_idx;
                        noc.async_read(
                            weight_addrg,
                            cb_weights,
                            weight_tile_size,
                            {.page_id = weight_page_idx},
                            {.offset_bytes = slot_offset});
                    }
                    noc.async_read_barrier();
                    cb_weights.push_back(weights_per_batch);
                }
            }

            // Phase 2: Write output tiles after compute finishes this chunk.
            // The output CB holds TOKENS_PER_CHUNK * emb_dim_cb_tiles tile-sized pages of this core's emb slice
            // (including padding when emb_dim is not 1024-aligned); only the first
            // slice_out_tiles of them hold real data for this 32-token block.
            cb_output.wait_front(cb_output_tiles);

            uint32_t tile_row = token_start_idx / TOKENS_PER_CHUNK;
            uint32_t start_tile_idx = tile_row * emb_dim_out_tiles + out_col_tile_offset;

            for (uint32_t tile_idx = 0; tile_idx < slice_out_tiles; ++tile_idx) {
                noc.async_write(
                    cb_output,
                    output_addrg,
                    output_tile_size,
                    {.offset_bytes = tile_idx * output_tile_size},
                    {.page_id = start_tile_idx + tile_idx});
            }

            noc.async_write_barrier();

            cb_output.pop_front(cb_output_tiles);

            token_start_idx += TOKENS_PER_CHUNK;
        }
        if constexpr (signal_row_batches) {
            // Writes are acked: rows are in DRAM.
            row_batch_signaler.synchronize_workers_and_signal_op(0);
        }
    }
    // Signal responses land before the next kernel starts.
    noc.async_atomic_barrier();
}

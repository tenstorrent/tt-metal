// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the combine fused with the ring reduce-scatter (../fused_rs.py).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/semaphore.h"

constexpr uint32_t cb_weights_id = tt::CBIndex::c_1;
constexpr uint32_t cb_dispatch_table_id = tt::CBIndex::c_2;
constexpr uint32_t cb_indices_id = tt::CBIndex::c_3;
constexpr uint32_t cb_output_id = tt::CBIndex::c_16;

// Fixed CT arg layout for both paths. The dispatch_table / indices metadata
// and accessor args are always emitted by the program factory; when the
// GPT-OSS (weight==0) path is selected, the metadata values are zero and
// the corresponding TensorAccessorArgs reuse the weight tensor's layout so
// the CT arg vector has a deterministic size. use_dispatch_table_skip is
// appended last to guard the runtime code paths that would consult the
// unused slots.
constexpr uint32_t num_experts = get_compile_time_arg_val(0);
constexpr uint32_t emb_dim_cb_tiles = get_compile_time_arg_val(1);
constexpr uint32_t emb_dim_out_tiles = get_compile_time_arg_val(2);
constexpr uint32_t dispatch_table_num_pages = get_compile_time_arg_val(3);
constexpr uint32_t dispatch_table_page_size = get_compile_time_arg_val(4);
constexpr uint32_t dispatch_table_aligned_page_size = get_compile_time_arg_val(5);
constexpr uint32_t indices_page_size = get_compile_time_arg_val(6);
constexpr uint32_t indices_aligned_page_size = get_compile_time_arg_val(7);

constexpr auto weight_accessor_args = TensorAccessorArgs<8>();
constexpr auto output_accessor_args = TensorAccessorArgs<weight_accessor_args.next_compile_time_args_offset()>();
constexpr auto dispatch_table_accessor_args =
    TensorAccessorArgs<output_accessor_args.next_compile_time_args_offset()>();
constexpr auto indices_accessor_args =
    TensorAccessorArgs<dispatch_table_accessor_args.next_compile_time_args_offset()>();
constexpr bool use_dispatch_table_skip =
    get_compile_time_arg_val(indices_accessor_args.next_compile_time_args_offset()) != 0;
// Per-token weights ([..., num_experts]): a page holds one token's weights; a chunk's 32 pages are read once into
// cb_wtok and each weight is copied into its cb_weights tile by this RISC, instead of one DRAM read per weight.
constexpr bool weights_per_token =
    get_compile_time_arg_val(indices_accessor_args.next_compile_time_args_offset() + 1) != 0;
constexpr uint32_t weights_aligned_page_size =
    get_compile_time_arg_val(indices_accessor_args.next_compile_time_args_offset() + 2);
constexpr uint32_t cb_wtok_id = tt::CBIndex::c_4;
// Weights read per NoC barrier: num_experts (all of a token's weights at once) when the factory sized
// c_1 for two tokens of them, else 1 (c_1 holds a single tile). Always divides num_experts.
constexpr uint32_t weights_per_batch =
    get_compile_time_arg_val(indices_accessor_args.next_compile_time_args_offset() + 3);
// Output tiles this core writes per 32-token block: its emb slice. emb_dim_out_tiles is the output row stride.
constexpr uint32_t slice_out_tiles =
    get_compile_time_arg_val(indices_accessor_args.next_compile_time_args_offset() + 4);

constexpr uint32_t TOKENS_PER_CHUNK = 32;

// FUSE_RS: chunks in num_parts parts (see the reader). After each part (every chunk already ends with a
// write barrier, so the part's output tiles are in DRAM): +1 on the fused reduce-scatter's receiver semaphore of every
// RS reader core, on this RISC's own NoC. RT args after the stock ones: num_parts, stride_tokens, (token_start,
// nchunks) x num_parts, sem_id x num_parts, num_receivers, (noc_x, noc_y) x num_receivers. Every core signals once per
// part, even a part with no chunks.
void kernel_main() {
    // Runtime arg layout: weight_addr, output_addr,
    //   (if dispatch_table_skip: dispatch_table_addr, indices_addr),
    //   token_start_idx, num_chunks, out_col_tile_offset.
    uint32_t weight_addr = get_arg_val<uint32_t>(0);
    uint32_t output_addr = get_arg_val<uint32_t>(1);
    uint32_t dispatch_table_addr;
    uint32_t indices_addr;
    uint32_t token_start_idx;
    uint32_t num_chunks;
    uint32_t out_col_tile_offset;
    if constexpr (use_dispatch_table_skip) {
        dispatch_table_addr = get_arg_val<uint32_t>(2);
        indices_addr = get_arg_val<uint32_t>(3);
        token_start_idx = get_arg_val<uint32_t>(4);
        num_chunks = get_arg_val<uint32_t>(5);
        out_col_tile_offset = get_arg_val<uint32_t>(6);
    } else {
        dispatch_table_addr = 0;
        indices_addr = 0;
        token_start_idx = get_arg_val<uint32_t>(2);
        num_chunks = get_arg_val<uint32_t>(3);
        out_col_tile_offset = get_arg_val<uint32_t>(4);
    }

    uint32_t fa = use_dispatch_table_skip ? 7 : 5;
    const uint32_t num_parts = get_arg_val<uint32_t>(fa++);
    const uint32_t stride_tokens = get_arg_val<uint32_t>(fa++);
    const uint32_t parts_arg = fa;
    fa += 2 * num_parts;
    const uint32_t sems_arg = fa;  // one semaphore id per part
    fa += num_parts;
    const uint32_t num_receivers = get_arg_val<uint32_t>(fa++);
    const uint32_t receivers_arg = fa;
    (void)num_chunks;

    Noc noc;
    CircularBuffer cb_weights(cb_weights_id);
    CircularBuffer cb_dispatch_table(cb_dispatch_table_id);
    CircularBuffer cb_indices(cb_indices_id);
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

    uint32_t dispatch_table_write_addr = 0;

    if constexpr (use_dispatch_table_skip) {
        const auto dispatch_table_addrg =
            TensorAccessor(dispatch_table_accessor_args, dispatch_table_addr, dispatch_table_page_size);

        // Pre-load dispatch table into CB (c_2) — read once, used by compute for all chunks
        cb_dispatch_table.reserve_back(dispatch_table_num_pages);
        dispatch_table_write_addr = cb_dispatch_table.get_write_ptr();
        for (uint32_t i = 0; i < dispatch_table_num_pages; i++) {
            noc.async_read(
                dispatch_table_addrg,
                cb_dispatch_table,
                dispatch_table_aligned_page_size,
                {.page_id = i},
                {.offset_bytes = i * dispatch_table_aligned_page_size});
        }
        noc.async_read_barrier();
        cb_dispatch_table.push_back(dispatch_table_num_pages);
    }

    constexpr uint32_t cb_output_tiles = emb_dim_cb_tiles * TOKENS_PER_CHUNK;

    for (uint32_t part = 0; part < num_parts; ++part) {
        token_start_idx = get_arg_val<uint32_t>(parts_arg + 2 * part);
        const uint32_t part_chunks = get_arg_val<uint32_t>(parts_arg + 2 * part + 1);
        for (uint32_t chunk = 0; chunk < part_chunks; ++chunk) {
            // Load indices for this chunk into CB (c_3) — one chunk at a time to save L1
            uint32_t indices_write_addr = 0;
            if constexpr (use_dispatch_table_skip) {
                const auto indices_addrg = TensorAccessor(indices_accessor_args, indices_addr, indices_page_size);
                cb_indices.reserve_back(TOKENS_PER_CHUNK);
                indices_write_addr = cb_indices.get_write_ptr();
                for (uint32_t i = 0; i < TOKENS_PER_CHUNK; i++) {
                    noc.async_read(
                        indices_addrg,
                        cb_indices,
                        indices_aligned_page_size,
                        {.page_id = token_start_idx + i},
                        {.offset_bytes = i * indices_aligned_page_size});
                }
                noc.async_read_barrier();
                // Indices stay as uint16 in the CB — the compute kernel reads them
                // directly via read_tile_value_uint16.
                cb_indices.push_back(TOKENS_PER_CHUNK);
            }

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

                bool has_local = true;
                if constexpr (use_dispatch_table_skip) {
                    tt_l1_ptr int32_t* dispatch_table = reinterpret_cast<tt_l1_ptr int32_t*>(dispatch_table_write_addr);
                    // Indices stay as uint16 in the CB — no in-place expansion.
                    tt_l1_ptr uint16_t* token_indices = reinterpret_cast<tt_l1_ptr uint16_t*>(
                        indices_write_addr + token_idx * indices_aligned_page_size);
                    has_local = false;
                    for (uint32_t k = 0; k < num_experts; ++k) {
                        if (dispatch_table[token_indices[k]] != -1) {
                            has_local = true;
                            break;
                        }
                    }
                }

                // weights_per_batch weights under one barrier. With all of a token's weights per batch, c_1
                // holds two tokens so this runs ahead of compute instead of alternating with it one tile at
                // a time; with one per batch it is the original single-tile stream.
                for (uint32_t expert_base = 0; expert_base < num_experts; expert_base += weights_per_batch) {
                    cb_weights.reserve_back(weights_per_batch);
                    for (uint32_t e = 0; e < weights_per_batch; ++e) {
                        const uint32_t expert_idx = expert_base + e;
                        const uint32_t slot_offset = e * weight_tile_size;
                        if constexpr (use_dispatch_table_skip) {
                            bool is_last = (expert_idx == num_experts - 1);
                            if (!has_local && is_last) {
                                // No local experts for this token — zero the weight tile so compute's
                                // must_zero_init multiply produces zeros regardless of combine_output.
                                volatile tt_l1_ptr uint32_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                    cb_weights.get_write_ptr() + slot_offset);
                                for (uint32_t w = 0; w < weight_tile_size / sizeof(uint32_t); w++) {
                                    ptr[w] = 0;
                                }
                                continue;
                            }
                        }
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

            token_start_idx += stride_tokens;
        }
        // Part done (each chunk above ended with a write barrier): signal every RS reader core.
        Semaphore<> rs_sem(get_arg_val<uint32_t>(sems_arg + part));
        for (uint32_t r = 0; r < num_receivers; ++r) {
            rs_sem.up(
                noc, get_arg_val<uint32_t>(receivers_arg + 2 * r), get_arg_val<uint32_t>(receivers_arg + 2 * r + 1), 1);
        }
    }  // parts
    noc.async_atomic_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_weights_id = tt::CBIndex::c_1;
constexpr uint32_t cb_dispatch_table_id = tt::CBIndex::c_2;
constexpr uint32_t cb_indices_id = tt::CBIndex::c_3;
constexpr uint32_t cb_valid_slots_id = tt::CBIndex::c_4;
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
constexpr bool valid_slots_only =
    get_compile_time_arg_val(indices_accessor_args.next_compile_time_args_offset() + 1) != 0;

constexpr uint32_t TOKENS_PER_CHUNK = 32;

void kernel_main() {
    // Runtime arg layout: weight_addr, output_addr,
    //   (if dispatch_table_skip: dispatch_table_addr, indices_addr),
    //   token_start_idx, num_chunks.
    uint32_t weight_addr = get_arg_val<uint32_t>(0);
    uint32_t output_addr = get_arg_val<uint32_t>(1);
    uint32_t dispatch_table_addr;
    uint32_t indices_addr;
    uint32_t token_start_idx;
    uint32_t num_chunks;
    if constexpr (use_dispatch_table_skip) {
        dispatch_table_addr = get_arg_val<uint32_t>(2);
        indices_addr = get_arg_val<uint32_t>(3);
        token_start_idx = get_arg_val<uint32_t>(4);
        num_chunks = get_arg_val<uint32_t>(5);
    } else {
        dispatch_table_addr = 0;
        indices_addr = 0;
        token_start_idx = get_arg_val<uint32_t>(2);
        num_chunks = get_arg_val<uint32_t>(3);
    }

    Noc noc;
    CircularBuffer cb_weights(cb_weights_id);
    CircularBuffer cb_dispatch_table(cb_dispatch_table_id);
    CircularBuffer cb_indices(cb_indices_id);
    CircularBuffer cb_output(cb_output_id);

    const uint32_t weight_tile_size = cb_weights.get_tile_size();
    const uint32_t output_tile_size = cb_output.get_tile_size();

    const auto weight_addrg = TensorAccessor(weight_accessor_args, weight_addr);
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

    for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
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

        // Phase 1: Stream one weight per expert per token for this chunk
        for (uint32_t token_idx = 0; token_idx < TOKENS_PER_CHUNK; ++token_idx) {
            uint32_t global_token_idx = token_start_idx + token_idx;

            bool has_local = true;
            const tt_l1_ptr int32_t* dispatch_table = nullptr;
            const tt_l1_ptr uint16_t* token_indices = nullptr;

            if constexpr (use_dispatch_table_skip) {
                dispatch_table = reinterpret_cast<tt_l1_ptr int32_t*>(dispatch_table_write_addr);
                // Indices stay as uint16 in the CB — no in-place expansion.
                token_indices =
                    reinterpret_cast<tt_l1_ptr uint16_t*>(indices_write_addr + token_idx * indices_aligned_page_size);
                has_local = false;

                if constexpr (valid_slots_only) {
                    CircularBuffer cb_valid_slots(cb_valid_slots_id);
                    cb_valid_slots.reserve_back(1);

                    volatile tt_l1_ptr uint32_t* valid_slots =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_valid_slots.get_write_ptr());

                    for (uint32_t k = 0; k < num_experts; ++k) {
                        const bool is_local = dispatch_table[token_indices[k]] != -1;

                        valid_slots[k] = is_local ? 1u : 0u;
                        has_local |= is_local;
                    }

                    // Preserve the original zero-weight initialization
                    // path when this token has no local experts.
                    if (!has_local) {
                        valid_slots[num_experts - 1] = 1u;
                    }

                    // Publish before streaming weights to avoid a
                    // circular dependency between reader and compute.
                    cb_valid_slots.push_back(1);
                } else {
                    for (uint32_t k = 0; k < num_experts; ++k) {
                        if (dispatch_table[token_indices[k]] != -1) {
                            has_local = true;
                            break;
                        }
                    }
                }
            }

            if constexpr (valid_slots_only) {
                // Preserve logical weight slots, but fetch only local weights.
                cb_weights.reserve_back(num_experts);

                for (uint32_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
                    const bool zero_init = !has_local && expert_idx == num_experts - 1;
                    const bool is_local = dispatch_table[token_indices[expert_idx]] != -1;

                    // Compute consumes the logical slot but never reads its
                    // contents when the expert is non-local.
                    if (!is_local && !zero_init) {
                        continue;
                    }

                    if (zero_init) {
                        volatile tt_l1_ptr uint32_t* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            cb_weights.get_write_ptr() + expert_idx * weight_tile_size);

                        for (uint32_t i = 0; i < weight_tile_size / sizeof(uint32_t); ++i) {
                            ptr[i] = 0;
                        }
                    } else {
                        const uint32_t weight_page_idx = global_token_idx * num_experts + expert_idx;

                        noc.async_read(
                            weight_addrg,
                            cb_weights,
                            weight_tile_size,
                            {.page_id = weight_page_idx},
                            {.offset_bytes = expert_idx * weight_tile_size});
                    }
                }

                noc.async_read_barrier();
                cb_weights.push_back(num_experts);
                continue;
            }

            for (uint32_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
                cb_weights.reserve_back(1);

                if constexpr (use_dispatch_table_skip) {
                    bool is_last = (expert_idx == num_experts - 1);
                    if (!has_local && is_last) {
                        // No local experts for this token — zero the weight tile so compute's
                        // must_zero_init multiply produces zeros regardless of combine_output.
                        volatile tt_l1_ptr uint32_t* ptr =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_weights.get_write_ptr());
                        for (uint32_t w = 0; w < weight_tile_size / sizeof(uint32_t); w++) {
                            ptr[w] = 0;
                        }
                    } else {
                        uint32_t weight_page_idx = global_token_idx * num_experts + expert_idx;
                        noc.async_read(
                            weight_addrg,
                            cb_weights,
                            weight_tile_size,
                            {.page_id = weight_page_idx},
                            {.offset_bytes = 0});
                        noc.async_read_barrier();
                    }
                } else {
                    uint32_t weight_page_idx = global_token_idx * num_experts + expert_idx;
                    noc.async_read(
                        weight_addrg, cb_weights, weight_tile_size, {.page_id = weight_page_idx}, {.offset_bytes = 0});
                    noc.async_read_barrier();
                }
                cb_weights.push_back(1);
            }
        }

        // Phase 2: Write output tiles after compute finishes this chunk.
        // The output CB holds TOKENS_PER_CHUNK * emb_dim_cb_tiles tile-sized pages
        // (including padding when emb_dim is not 1024-aligned); only the first
        // emb_dim_out_tiles of them hold real data for this 32-token block.
        cb_output.wait_front(cb_output_tiles);

        uint32_t tile_row = token_start_idx / TOKENS_PER_CHUNK;
        uint32_t start_tile_idx = tile_row * emb_dim_out_tiles;

        for (uint32_t tile_idx = 0; tile_idx < emb_dim_out_tiles; ++tile_idx) {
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
}

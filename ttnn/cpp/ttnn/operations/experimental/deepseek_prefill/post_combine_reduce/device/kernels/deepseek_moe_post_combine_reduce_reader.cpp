// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_combine_input_id = tt::CBIndex::c_0;
constexpr uint32_t cb_valid_slots_id = tt::CBIndex::c_4;

constexpr uint32_t num_experts = get_compile_time_arg_val(0);
// Number of tile-sized CB pages needed to hold one row of emb_dim elements
// (ceil(emb_dim / 1024) when emb_dim is a multiple of 32 but not 1024).
constexpr uint32_t emb_dim_cb_tiles = get_compile_time_arg_val(1);
// Raw byte count of one emb_dim row — used for the NoC read so we transfer
// exactly emb_dim bytes and tolerate non-1024-aligned embedding dims.
constexpr uint32_t emb_dim_bytes = get_compile_time_arg_val(2);
constexpr bool batch_reader = get_compile_time_arg_val(3) != 0;
constexpr bool valid_slots_only = get_compile_time_arg_val(4) != 0;
constexpr auto combine_accessor_args = TensorAccessorArgs<5>();

constexpr uint32_t TOKENS_PER_CHUNK = 32;

void kernel_main() {
    uint32_t combine_addr = get_arg_val<uint32_t>(0);
    uint32_t token_start_idx = get_arg_val<uint32_t>(1);
    uint32_t num_chunks = get_arg_val<uint32_t>(2);

    Noc noc;
    CircularBuffer cb_combine_input(cb_combine_input_id);

    const auto combine_addrg = TensorAccessor(combine_accessor_args, combine_addr);

    for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
        for (uint32_t token_idx = 0; token_idx < TOKENS_PER_CHUNK; ++token_idx) {
            uint32_t global_token_idx = token_start_idx + token_idx;

            if constexpr (batch_reader) {
                constexpr uint32_t batch_pages = num_experts * emb_dim_cb_tiles;

                cb_combine_input.reserve_back(batch_pages);

                volatile tt_l1_ptr uint32_t* valid_slots = nullptr;

                if constexpr (valid_slots_only) {
                    CircularBuffer cb_valid_slots(cb_valid_slots_id);
                    cb_valid_slots.wait_front(1);
                    valid_slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_valid_slots.get_read_ptr());
                }

                const uint32_t slot_stride = emb_dim_cb_tiles * cb_combine_input.get_tile_size();

                for (uint32_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
                    if constexpr (valid_slots_only) {
                        if (valid_slots[expert_idx] == 0) {
                            continue;
                        }
                    }

                    const uint32_t expert_page_idx = global_token_idx * num_experts + expert_idx;

                    noc.async_read(
                        combine_addrg,
                        cb_combine_input,
                        emb_dim_bytes,
                        {.page_id = expert_page_idx},
                        {.offset_bytes = expert_idx * slot_stride});
                }

                noc.async_read_barrier();

                if constexpr (valid_slots_only) {
                    CircularBuffer cb_valid_slots(cb_valid_slots_id);
                    cb_valid_slots.pop_front(1);
                }

                // Preserve all logical slots and accumulation order.
                // With valid_slots_only, skipped pages are uninitialized.
                // Compute receives the same compile-time flag and must
                // pop non-local slots without reading their contents.
                // The final no-local fallback slot is always fetched.
                cb_combine_input.push_back(batch_pages);
            } else {
                for (uint32_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
                    cb_combine_input.reserve_back(emb_dim_cb_tiles);

                    uint32_t expert_page_idx = global_token_idx * num_experts + expert_idx;

                    noc.async_read(
                        combine_addrg,
                        cb_combine_input,
                        emb_dim_bytes,
                        {.page_id = expert_page_idx},
                        {.offset_bytes = 0});

                    noc.async_read_barrier();
                    cb_combine_input.push_back(emb_dim_cb_tiles);
                }
            }
        }
        token_start_idx += TOKENS_PER_CHUNK;
    }
}

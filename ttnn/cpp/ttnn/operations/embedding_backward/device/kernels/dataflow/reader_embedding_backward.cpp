// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "internal/local_mem/address_access.h"
#include "experimental/kernel_args.h"

constexpr uint32_t INPUT_SIZE = 32;

FORCE_INLINE uint32_t get_index(uint32_t input_l1_addr, uint32_t idx) {
    constexpr bool is_index_bfloat16 = get_arg(args::is_index_bfloat16) == 1;
    if constexpr (is_index_bfloat16) {
        auto input_l1_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(input_l1_addr);
        union {
            float f;
            uint32_t u;
        } u;
        u.u = (uint32_t)input_l1_ptr[idx] << 16;
        return static_cast<uint32_t>(u.f);
    } else {
        auto input_l1_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_l1_addr);
        return input_l1_ptr[idx];
    }
}

// TODO: Helper for printing mask (can remove this)
FORCE_INLINE uint32_t get_mask(uint32_t input_l1_addr, uint32_t idx) {
    auto input_l1_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(input_l1_addr);
    return input_l1_ptr[idx];
}

FORCE_INLINE uint32_t process_index_chunk(uint32_t index_l1_addr, uint32_t chunk_indexes[INPUT_SIZE]) {
    uint32_t chunk_count = 0;

    for (uint32_t i = 0; i < INPUT_SIZE; ++i) {
        uint32_t idx = get_index(index_l1_addr, i);
        uint32_t chunk_id = idx >> 5;  // equivalent to idx / 32

        bool is_new_chunk = true;
        for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
            if (chunk_indexes[chunk] == chunk_id) {
                is_new_chunk = false;
                break;
            }
        }

        if (is_new_chunk) {
            chunk_indexes[chunk_count++] = chunk_id;
        }
    }

    return chunk_count;
}

FORCE_INLINE void generate_mask(uint32_t index_l1_addr, uint32_t chunk_id, uint32_t mask_l1_addr) {
    auto mask_l1_ptr = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(mask_l1_addr);

    uint32_t x_min = chunk_id << 5;  // equivalent to chunk_id * 32
    uint32_t x_max = x_min + INPUT_SIZE;

    for (uint32_t i = 0; i < INPUT_SIZE; ++i) {
        uint32_t idx = get_index(index_l1_addr, i);
        uint8_t mask = ~static_cast<uint8_t>(0);  // equivalent to numeric_limits<uint8_t>::max()
        if (idx >= x_min && idx < x_max) {
            mask = idx & (INPUT_SIZE - 1);  // equivalent to idx % INPUT_SIZE
        }
        mask_l1_ptr[i] = mask;
    }
}

FORCE_INLINE void generate_zeros_dfb(uint32_t input_l1_addr) {
    constexpr bool is_output_bfloat16 = get_arg(args::is_output_bfloat16) == 1;
    auto input_l1_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_l1_addr);

    if constexpr (is_output_bfloat16) {
        // 512 * 4 = 2048 bytes = single tile of bfloat16
        for (uint32_t i = 0; i < 512; ++i) {
            input_l1_ptr[i] = 0;
        }
    } else {
        // 272 * 4 = 1088 bytes = single tile of bfloat8_b
        for (uint32_t i = 0; i < 272; ++i) {
            input_l1_ptr[i] = 0;
        }
    }
}

void kernel_main() {
    const uint32_t tiles_per_hidden = get_arg(args::tiles_per_hidden);
    const uint32_t hidden_offset = get_arg(args::hidden_offset);
    const uint32_t tiles_per_core = get_arg(args::tiles_per_core);

    constexpr uint32_t max_tiles_per_core = get_arg(args::max_tiles_per_core);
    constexpr uint32_t batch_size = get_arg(args::batch_size);
    constexpr uint32_t seq_len_tiles = get_arg(args::seq_len_tiles);
    constexpr uint32_t num_embeddings = get_arg(args::num_embeddings);

    constexpr uint32_t grad_page_size = get_tile_size(dfb::grad);
    constexpr uint32_t out_page_size = get_tile_size(dfb::out);

    const auto grad_s = TensorAccessor(tensor::grad);
    const auto index_s = TensorAccessor(tensor::index);
    const auto out_s = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer dfb_grad(dfb::grad);
    Scratchpad<uint8_t> scratch_index(scratch::index);
    DataflowBuffer dfb_out_intermed(dfb::out_intermed);
    DataflowBuffer dfb_mask(dfb::mask);
    DataflowBuffer dfb_chunk_count_scratch(dfb::chunk_count_scratch);
    DataflowBuffer dfb_id_out0(dfb::out);

    uint32_t index_block_size = scratch_index.size_in_bytes();  // we only need 32 elements
    uint32_t index_l1_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(scratch_index.local_mem()));  // static

    uint32_t chunk_indexes[INPUT_SIZE];

    // ZERO out output this core is responsible for
    uint32_t out_read_ptr = dfb_out_intermed.get_read_ptr();
    // Fill one tile with zeros
    generate_zeros_dfb(out_read_ptr);
    // Fill all of output (for this core) to zeros
    uint32_t out_tile_idx = hidden_offset;
    for (uint32_t i = 0; i < num_embeddings; ++i) {
        for (uint32_t hidden_dim = 0; hidden_dim < tiles_per_core; hidden_dim++) {
            noc.async_write(
                CoreLocalMem<uint32_t>(out_read_ptr), out_s, out_page_size, {}, {.page_id = out_tile_idx + hidden_dim});
        }
        out_tile_idx += tiles_per_hidden;
    }
    noc.async_write_barrier();

    uint32_t chunk_count_l1_addr = dfb_chunk_count_scratch.get_read_ptr();
    auto chunk_count_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_count_l1_addr);

    uint32_t grad_tile_idx = hidden_offset;
    for (uint32_t b = 0; b < batch_size; ++b) {
        uint32_t index_seq_offset = 0;
        for (uint32_t s = 0; s < seq_len_tiles; ++s) {
            noc.async_read(
                index_s,
                CoreLocalMem<uint32_t>(index_l1_addr),
                index_block_size,
                {.page_id = b, .offset_bytes = index_seq_offset},
                {});
            noc.async_read_barrier();

            index_seq_offset += index_block_size;

            // maps the next chunk of indexes to the corresponding output masks
            uint32_t chunk_count = process_index_chunk(index_l1_addr, chunk_indexes);

            // Pass chunk_count to compute UNPACK
            chunk_count_ptr[0] = chunk_count;

            dfb_grad.reserve_back(max_tiles_per_core);
            uint32_t grad_write_ptr = dfb_grad.get_write_ptr();
            for (uint32_t hidden_dim = 0; hidden_dim < tiles_per_core; hidden_dim++) {
                noc.async_read(
                    grad_s,
                    CoreLocalMem<uint32_t>(grad_write_ptr),
                    grad_page_size,
                    {.page_id = grad_tile_idx + hidden_dim},
                    {});
                grad_write_ptr += grad_page_size;
            }
            noc.async_read_barrier();
            dfb_grad.push_back(max_tiles_per_core);
            grad_tile_idx += tiles_per_hidden;

            for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
                uint32_t chunk_idx = chunk_indexes[chunk];

                dfb_mask.reserve_back(1);
                uint32_t mask_l1_addr = dfb_mask.get_write_ptr();
                generate_mask(index_l1_addr, chunk_idx, mask_l1_addr);

// TODO: Remove debug prints
#if 0
                for (uint32_t i = 0; i < INPUT_SIZE; ++i) {
                    uint32_t idx = get_index(index_l1_addr, i);
                    uint32_t msk = get_mask(mask_l1_addr, i);
                    DPRINT("{}: {} -> {}\n", chunk, idx, msk);
                }
#endif
                dfb_mask.push_back(1);

                dfb_out_intermed.reserve_back(max_tiles_per_core);
                uint32_t out_write_ptr = dfb_out_intermed.get_write_ptr();
                out_tile_idx = chunk_idx * tiles_per_hidden + hidden_offset;
                for (uint32_t hidden_dim = 0; hidden_dim < tiles_per_core; hidden_dim++) {
                    noc.async_read(
                        out_s,
                        CoreLocalMem<uint32_t>(out_write_ptr),
                        out_page_size,
                        {.page_id = out_tile_idx + hidden_dim},
                        {});
                    out_write_ptr += out_page_size;
                }
                noc.async_read_barrier();
                dfb_out_intermed.push_back(max_tiles_per_core);

                dfb_id_out0.wait_front(max_tiles_per_core);
                uint32_t out0_read_ptr = dfb_id_out0.get_read_ptr();
                for (uint32_t hidden_dim = 0; hidden_dim < tiles_per_core; hidden_dim++) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(out0_read_ptr),
                        out_s,
                        out_page_size,
                        {},
                        {.page_id = out_tile_idx + hidden_dim});
                    out0_read_ptr += out_page_size;
                }
                noc.async_write_barrier();
                dfb_id_out0.pop_front(max_tiles_per_core);
            }  // chunk_count
        }  // seq_len_tiles
    }  // batch_size
}

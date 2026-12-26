// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Bucket grad tile rows by output tile row and stream matching one-hot and gradient tiles.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "internal/local_mem/address_access.h"
#include "experimental/kernel_args.h"

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t NOT_SEEN = 0xFFFFFFFF;

void kernel_main() {
    const uint32_t first_unit = get_arg(args::first_unit);
    const uint32_t unit_stride = get_arg(args::unit_stride);
    const uint32_t total_units = get_arg(args::total_units);

    constexpr uint32_t hidden_tiles = get_arg(args::hidden_tiles);
    constexpr uint32_t tiles = get_arg(args::chunk_tiles);
    constexpr uint32_t num_chunks = get_arg(args::num_chunks);
    constexpr uint32_t num_index_pages = get_arg(args::num_index_pages);
    constexpr uint32_t index_page_len = get_arg(args::index_page_len);
    constexpr bool index_is_bf16 = get_arg(args::index_is_bf16) == 1;
    constexpr uint32_t PAIR_BATCH = get_arg(args::pair_batch);
    constexpr uint32_t P_SLOTS = get_arg(args::pair_slots);
    constexpr uint32_t num_tokens = num_index_pages * index_page_len;
    constexpr uint32_t num_grad_rows = num_tokens / TILE_DIM;

    const auto grad_s = TensorAccessor(tensor::grad);
    const auto index_s = TensorAccessor(tensor::index);

    Noc noc;
    DataflowBuffer dfb_grad(dfb::grad);
    DataflowBuffer dfb_onehot(dfb::onehot);
    DataflowBuffer dfb_count(dfb::count);
    Scratchpad<uint8_t> buckets(scratch::buckets);

    const uint32_t num_rows = total_units / num_chunks;

    // Scratch layout: indices (uint32 x num_tokens), pair list (uint16 x num_tokens), then three uint32 arrays of
    // num_rows: count, offset and last seen grad row.
    const uint32_t scratch_base = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(buckets.local_mem()));
    auto* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_base);
    const uint32_t list_addr = scratch_base + num_tokens * sizeof(uint32_t);
    auto* list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list_addr);
    const uint32_t arrays_addr = (list_addr + num_tokens * sizeof(uint16_t) + 15) & ~15u;
    auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrays_addr);
    auto* offset = count + num_rows;
    auto* last = offset + num_rows;

    // Stage BFLOAT16 indices in the pair-list area before decoding them to uint32.
    constexpr uint32_t index_elem_bytes = index_is_bf16 ? 2 : 4;
    const uint32_t load_addr = index_is_bf16 ? list_addr : scratch_base;
    for (uint32_t b = 0; b < num_index_pages; ++b) {
        noc.async_read(
            index_s,
            CoreLocalMem<uint32_t>(load_addr + b * index_page_len * index_elem_bytes),
            index_page_len * index_elem_bytes,
            {.page_id = b},
            {});
    }
    noc.async_read_barrier();
    if constexpr (index_is_bf16) {
        for (uint32_t t = 0; t < num_tokens; ++t) {
            union {
                float f;
                uint32_t u;
            } v;
            v.u = static_cast<uint32_t>(list[t]) << 16;
            idx[t] = static_cast<uint32_t>(v.f);
        }
    }

    // Count, per output tile row, the distinct grad tile rows that hit it.
    for (uint32_t k = 0; k < num_rows; ++k) {
        count[k] = 0;
        last[k] = NOT_SEEN;
    }
    for (uint32_t g = 0; g < num_grad_rows; ++g) {
        for (uint32_t j = 0; j < TILE_DIM; ++j) {
            const uint32_t k = idx[g * TILE_DIM + j] / TILE_DIM;
            if (k < num_rows && last[k] != g) {
                last[k] = g;
                ++count[k];
            }
        }
    }
    uint32_t running = 0;
    for (uint32_t k = 0; k < num_rows; ++k) {
        offset[k] = running;
        running += count[k];
        count[k] = 0;
        last[k] = NOT_SEEN;
    }
    for (uint32_t g = 0; g < num_grad_rows; ++g) {
        for (uint32_t j = 0; j < TILE_DIM; ++j) {
            const uint32_t k = idx[g * TILE_DIM + j] / TILE_DIM;
            if (k < num_rows && last[k] != g) {
                last[k] = g;
                list[offset[k] + count[k]] = g;
                ++count[k];
            }
        }
    }

    // Batch reads under one barrier. Each one-hot slot remembers which entries to clear on reuse.
    const uint32_t onehot_tile_bytes = get_tile_size(dfb::onehot);
    const uint32_t grad_tile_bytes = get_tile_size(dfb::grad);
    const uint32_t onehot_base = dfb_onehot.get_write_ptr();
    const uint32_t grad_base = dfb_grad.get_write_ptr();
    uint16_t set_pos[P_SLOTS][TILE_DIM];
    uint32_t set_count[P_SLOTS] = {0};
    bool slot_clean[P_SLOTS] = {false};
    uint32_t slot = 0;

    for (uint32_t u = first_unit; u < total_units; u += unit_stride) {
        const uint32_t r = u / num_chunks;
        const uint32_t c = u % num_chunks;
        const uint32_t first_tile = c * tiles;
        const uint32_t n = count[r];

        dfb_count.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb_count.get_write_ptr())[0] = n;
        dfb_count.push_back(1);

        for (uint32_t m0 = 0; m0 < n; m0 += PAIR_BATCH) {
            const uint32_t batch = (n - m0 < PAIR_BATCH) ? n - m0 : PAIR_BATCH;
            dfb_onehot.reserve_back(batch);
            dfb_grad.reserve_back(batch * tiles);
            for (uint32_t q = 0; q < batch; ++q) {
                const uint32_t g = list[offset[r] + m0 + q];
                const uint32_t sl = (slot + q) % P_SLOTS;

                auto* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(onehot_base + sl * onehot_tile_bytes);
                if (!slot_clean[sl]) {
                    auto* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p);
                    for (uint32_t z = 0; z < onehot_tile_bytes / sizeof(uint32_t); ++z) {
                        w[z] = 0;
                    }
                    slot_clean[sl] = true;
                } else {
                    for (uint32_t z = 0; z < set_count[sl]; ++z) {
                        p[set_pos[sl][z]] = 0;
                    }
                }
                set_count[sl] = 0;
                for (uint32_t j = 0; j < TILE_DIM; ++j) {
                    const uint32_t index = idx[g * TILE_DIM + j];
                    if (index / TILE_DIM == r) {
                        const uint32_t i = index % TILE_DIM;
                        const uint32_t pos = (((i / FACE_DIM) * 2 + (j / FACE_DIM)) * FACE_DIM * FACE_DIM) +
                                             ((i % FACE_DIM) * FACE_DIM) + (j % FACE_DIM);
                        p[pos] = 0x3F80;  // bfloat16 1.0
                        set_pos[sl][set_count[sl]++] = pos;
                    }
                }

                uint32_t grad_l1 = grad_base + sl * tiles * grad_tile_bytes;
                for (uint32_t t = 0; t < tiles; ++t) {
                    noc.async_read(
                        grad_s,
                        CoreLocalMem<uint32_t>(grad_l1),
                        grad_tile_bytes,
                        {.page_id = g * hidden_tiles + first_tile + t},
                        {});
                    grad_l1 += grad_tile_bytes;
                }
            }
            noc.async_read_barrier();
            for (uint32_t q = 0; q < batch; ++q) {
                dfb_onehot.push_back(1);
                dfb_grad.push_back(tiles);
            }
            slot = (slot + batch) % P_SLOTS;
        }
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/dataflow/multi_update_rows.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/work_batches.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

namespace kda_prep::multi_update {

template <typename Token>
constexpr bool has_staging(const Token* token) {
    return token != nullptr;
}
constexpr bool enabled = has_staging(scratch::get_token_if_present<"multi_update">());

// A source group spans one chunk per update. Compute can batch chunks across groups.
// Each field keeps its own last group, including across a batch boundary.
template <Field field, Layout layout>
struct Input {
    uint32_t cached = UINT32_MAX;

    template <uint32_t batch, typename Accessor, typename Buffer>
    void publish(
        Noc& noc,
        const Accessor& accessor,
        Buffer& buffer,
        const Batches<batch>& work,
        uint32_t partial_chunk,
        uint32_t partial_rows) {
        constexpr bool scalar = field == Field::gate || field == Field::beta;
        constexpr uint32_t dst_tiles = scalar ? 1 : layout.key_tiles;
        constexpr uint32_t src_tiles = field == Field::gate   ? 1
                                       : field == Field::beta ? layout.updates
                                       : field == Field::q    ? layout.key_tiles
                                       : field == Field::v    ? layout.updates * layout.value_tiles
                                                              : layout.updates * layout.key_tiles;
        constexpr uint32_t base = field == Field::beta ? 1
                                  : field == Field::q  ? layout.q_start()
                                  : field == Field::v  ? layout.v_start()
                                                       : 0;
        Scratchpad<volatile uint32_t> staging(*scratch::get_token_if_present<"multi_update">());
        constexpr uint32_t words = tile_bytes / sizeof(uint32_t);
        buffer.reserve_back(work.size * dst_tiles);
        auto* out = dataflow_kernel_lib::addr_to_l1_ptr(buffer.get_write_ptr());
        for (uint32_t i = 0; i < work.size; ++i) {
            const uint32_t item = work.items[i];
            const uint32_t head = item / work.num_chunks;
            const uint32_t chunk = item % work.num_chunks;
            const uint32_t valid = partial_rows && chunk == partial_chunk ? partial_rows : 32;
            // Clear before copying, so even NaN padding has no effect on valid states.
            const bool clear = field != Field::gate && (field != Field::k || valid < 32);
            if (clear) {
                const uint32_t skip = field == Field::v && valid == 32 ? layout.value_tiles : 0;
                noc.async_write_zeros(
                    buffer, (dst_tiles - skip) * tile_bytes, {.offset_bytes = (i * dst_tiles + skip) * tile_bytes});
            }
            if (cached != item / layout.updates) {
                cached = item / layout.updates;
                for (uint32_t j = 0; j < src_tiles; ++j) {
                    const uint32_t page = source_page<field, layout>(chunk / layout.updates, head, j);
                    noc.async_read(
                        accessor, staging, tile_bytes, {.page_id = page}, {.offset_bytes = (base + j) * tile_bytes});
                }
                noc.async_read_barrier();
            }
            if (clear) {
                noc.write_zeros_l1_barrier();
            }
            expand<field, layout>(out + i * dst_tiles * words, &staging[base * words], head, chunk, valid);
        }
        buffer.push_back(work.size * dst_tiles);
    }
};

}  // namespace kda_prep::multi_update

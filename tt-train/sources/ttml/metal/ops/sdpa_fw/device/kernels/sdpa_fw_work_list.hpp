// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "tt-train/sources/ttml/metal/common/sdpa_item_math.hpp"

// The core's work list sits in the runtime args after the kernel's own arguments: num_units, then three
// words per unit (sdpa_item_math.hpp has the layout and the unit kinds). Row r of an item is head
// head0 + r / Sq_chunk_t, tile row first_row_tile + r % Sq_chunk_t. All three kernels walk the same list.
using sdpa_items::WorkUnitFields;
constexpr sdpa_items::UnitRole kUnitWhole = sdpa_items::UnitRole::Whole;
constexpr sdpa_items::UnitRole kUnitSender = sdpa_items::UnitRole::Sender;
constexpr sdpa_items::UnitRole kUnitMerger = sdpa_items::UnitRole::Merger;

template <typename Fn>
inline void for_each_work_unit(uint32_t arg_idx, Fn&& fn) {
    const uint32_t num_units = get_arg_val<uint32_t>(arg_idx++);
    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t w0 = get_arg_val<uint32_t>(arg_idx++);
        const uint32_t w1 = get_arg_val<uint32_t>(arg_idx++);
        const uint32_t w2 = get_arg_val<uint32_t>(arg_idx++);
        fn(sdpa_items::decode_unit(w0, w1, w2));
    }
}

using WorkItemCoords = sdpa_items::ItemCoords;

template <uint32_t q_num_chunks, uint32_t Sq_chunk_t, uint32_t q_heads, uint32_t heads_per_item>
inline WorkItemCoords decode_work_item(uint32_t item) {
    return sdpa_items::decode_item(item, q_num_chunks, Sq_chunk_t, q_heads, heads_per_item);
}

template <uint32_t Kt, uint32_t Sq_chunk_t, uint32_t Sk_chunk_t>
inline uint32_t num_kv_steps_of_chunk(uint32_t first_row_tile) {
#ifdef CAUSAL_MASK
    constexpr bool causal = true;
#else
    constexpr bool causal = false;
#endif
    return sdpa_items::num_kv_steps_of_chunk(causal, Kt, Sq_chunk_t, Sk_chunk_t, first_row_tile);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab PLE: tile streams. A unit is (branch b, tile row t), u = b * tile_rows + t.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                   tile_rows = get_named_compile_time_arg_val("tile_rows"),
                   devices = get_named_compile_time_arg_val("devices"),
                   branches = get_named_compile_time_arg_val("branches"), taps = get_named_compile_time_arg_val("taps");

// Reserves `count` tiles of `cb` and issues the reads of pages first, first + 1, ...; the caller barriers and pushes.
template <typename Accessor>
FORCE_INLINE void fetch(const Accessor& tensor, uint32_t cb, uint32_t first, uint32_t count) {
    cb_reserve_back(cb, count);
    uint32_t l1 = get_write_ptr(cb);
    const uint32_t bytes = get_tile_size(cb);
    for (uint32_t i = 0; i < count; ++i, l1 += bytes) {
        noc_async_read(tensor.get_noc_addr(first + i), l1, bytes);
    }
}

// `tiles` zero bf16 tiles at l1; one(tile, row, column) sets an element to 1.
struct Selectors {
    volatile tt_l1_ptr uint16_t* base;
    Selectors(uint32_t cb, uint32_t tiles) {
        cb_reserve_back(cb, tiles);
        base = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb));
        for (uint32_t i = 0; i < tiles * 1024; ++i) {
            base[i] = 0;
        }
    }
    void one(uint32_t tile, uint32_t row, uint32_t column) const {
        base[tile * 1024 + (row >> 4) * 512 + (column >> 4) * 256 + (row & 15) * 16 + (column & 15)] = 0x3F80;
    }
};

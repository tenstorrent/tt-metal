// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// index_verify's data-movement helpers: the block indices and the compressed-cache row writes.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "index_verify_cbs.h"

namespace index_verify {
// Stage row b of the `tiles` tiles at `src` at row (index_b & 31) of the tiles at `stage` and write each staged row to
// cache row index_b (columns of tiles first_tile ..), keeping the L1 and DRAM addresses equal mod 64; -0.0 -> +0.0.
template <typename Cache>
FORCE_INLINE void write_cache_rows(
    const Noc& noc,
    const Cache& cache,
    uint32_t src,
    uint32_t stage,
    uint32_t tiles,
    uint32_t first_tile,
    uint32_t index_l1,
    uint32_t blocks) {
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint32_t row = CoreLocalMem<volatile uint32_t>(index_l1 + b * index_stride)[0];
        const uint32_t r = row & 31;
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t staged = stage + t * tile_bytes;
            copy_tile_row(src + t * tile_bytes, b, staged, r, true);
            for (uint32_t half = 0; half < 2; ++half) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(staged + chunk_offset(r, half)),
                    cache,
                    half_row_bytes,
                    {},
                    {.page_id = (row >> 5) * head_tiles + first_tile + t, .offset_bytes = chunk_offset(r, half)});
            }
        }
        noc.async_write_barrier();
    }
}

// The one or two int32 block indices into cb_idx (64 B apart); returns their L1 address.
template <typename Index0, typename Index1>
FORCE_INLINE uint32_t read_block_indices(const Noc& noc, const Index0& index0, const Index1& index1, uint32_t blocks) {
    CircularBuffer(cb_idx).reserve_back(1);  // scratch: reserved once and never pushed
    const uint32_t index_l1 = (CircularBuffer(cb_idx).get_write_ptr() + 63) & ~uint32_t{63};
    noc.async_read(index0, CoreLocalMem<uint32_t>(index_l1), 4, {.page_id = 0}, {});
    if (blocks > 1) {
        noc.async_read(index1, CoreLocalMem<uint32_t>(index_l1 + index_stride), 4, {.page_id = 0}, {});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();
    return index_l1;
}
}  // namespace index_verify

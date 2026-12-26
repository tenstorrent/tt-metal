// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes index program: index_verify's circular buffers (its rope core's reader and compute run unchanged) with the
// lanes' raw windows.  cb_win: the lanes' raw history tiles, then the raw key tile row; cb_sel: one select tile per
// window tile row, rows 2 u + i = lane u's block i.
#pragma once
#include "../../qsa_block/kernels/index_verify_cbs.h"

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"

namespace index_lanes {
constexpr uint32_t history_rows = 3, block_tokens = 4;

// The lanes' positions and active flags (two uint32 rows) into cb_idx; returns their L1 address.
template <typename Positions, typename Active>
FORCE_INLINE const uint32_t* read_scalars(const Positions& positions, const Active& active) {
    const uint32_t at = (get_write_ptr(index_verify::cb_idx) + 63) & ~uint32_t{63};
    noc_async_read(positions.get_noc_addr(0), at, 128);
    noc_async_read(active.get_noc_addr(0), at + 128, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return reinterpret_cast<const uint32_t*>(at);
}

// Rows 2 u + i of the `tiles` tiles at `src` to row P_u / 4 + i of lane u's region of the compressed cache (columns of
// tiles first_tile ..), for the active lanes and the blocks their rows reach.
template <typename Cache>
FORCE_INLINE void write_blocks(
    const Cache& cache,
    const uint32_t* scalars,
    uint32_t lanes,
    uint32_t rows,
    uint32_t lane_blocks,
    uint32_t src,
    uint32_t tiles,
    uint32_t first_tile) {
    using namespace index_verify;
    for (uint32_t u = 0; u < lanes; ++u) {
        if (scalars[32 + u] == 0) {
            continue;
        }
        const uint32_t reached = (scalars[u] & (block_tokens - 1)) + rows > block_tokens ? 2 : 1;
        for (uint32_t i = 0; i < reached; ++i) {
            const uint32_t row = u * lane_blocks + scalars[u] / block_tokens + i;
            for (uint32_t t = 0; t < tiles; ++t) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_write(
                        src + t * tile_bytes + chunk_offset(2 * u + i, half),
                        cache.get_noc_addr((row >> 5) * head_tiles + first_tile + t, chunk_offset(row & 31, half)),
                        half_row_bytes);
                }
            }
        }
    }
}
}  // namespace index_lanes
#endif

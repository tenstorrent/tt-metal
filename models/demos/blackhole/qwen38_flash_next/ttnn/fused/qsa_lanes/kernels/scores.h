// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes block scores: the circular buffers, the compile-time arguments the two data-movement kernels share and the
// live test of a work item.
#pragma once
#include <cstdint>

constexpr uint32_t CB_Q = 0, CB_K = 1, CB_COUNT = 2, CB_FILL = 3, CB_OUT = 16;
constexpr uint32_t KEY_TILES = 4, TILE_BYTES = 2048, BLOCK_TOKENS = 4;
#if defined(OWN_QUERIES)
// The queries are this device's, up to OWN_QUERIES (8 or 16) rows: the program gathers them itself (queries_hub.cpp,
// queries_land.cpp) and the scoring cores read their first keys meanwhile. The rows travel and multiply as tiles of so
// many rows.
constexpr uint32_t SHORT_ROWS = OWN_QUERIES, SHORT_BYTES = SHORT_ROWS * 64, QUERY_BYTES = KEY_TILES * SHORT_BYTES;
constexpr uint32_t FACE_ROWS = SHORT_ROWS;
constexpr uint32_t SEM_QUERIES = 0, SEM_READ = 1;
#else
constexpr uint32_t FACE_ROWS = 16;
#endif

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#if defined(OWN_QUERIES)
template <typename Tensor>
FORCE_INLINE void read_live_rows(const Tensor& queries, uint32_t to) {  // the caller barriers
    for (uint32_t c = 0; c < KEY_TILES; ++c) {
        for (uint32_t half = 0; half < 2; ++half) {
            noc_async_read(
                queries.get_noc_addr(c, half * 512), to + c * SHORT_BYTES + half * SHORT_BYTES / 2, SHORT_BYTES / 2);
        }
    }
}
#endif
#if !defined(QUERIES_ONLY)
constexpr uint32_t cores = get_compile_time_arg_val(0), lanes = get_compile_time_arg_val(1);
constexpr uint32_t rows = get_compile_time_arg_val(2), tile_rows = get_compile_time_arg_val(3);
constexpr uint32_t devices = get_compile_time_arg_val(4), lane_tile_rows = get_compile_time_arg_val(5);

// The last of the lane's rows (at position + rows - 1) sees (position + rows) / 4 complete blocks.
FORCE_INLINE bool item_live(uint32_t position, uint32_t g) { return (position + rows) / BLOCK_TOKENS > g * 32; }
#endif
#endif

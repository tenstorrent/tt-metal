// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Qwen4 (B2-QSA): the position of every tile row from ONE uint32 ROW_MAJOR row P[0 .. rows) (one 128 B read) instead of
// main's kv_block_start + 32 one-hot kv_row_hit tiles (33 reads and a 32 x rows scalar scan, repeated by three kernels
// of index_tail). Data-movement kernels only. Result in positions[0 .. rows); reads are issued and waited here. scratch
// >= 128 bytes.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

namespace tile_rows {
template <typename PositionAccessor>
inline void read_positions_u32(
    CoreLocalMem<volatile uint32_t> positions, const PositionAccessor& vec, uint32_t rows, uint32_t scratch) {
    const Noc noc;
    const CoreLocalMem<uint32_t> scratch_l1(scratch);
    noc.async_read(vec, scratch_l1, vec.get_aligned_page_size(), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    const CoreLocalMem<const volatile uint32_t> values(scratch);
    for (uint32_t u = 0; u < rows; ++u) {
        positions[u] = values[u];
    }
}
}  // namespace tile_rows

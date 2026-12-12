// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The Q reader's wq_b read: per K-block, this core's kb_q x C block of wq_b from DRAM (one barrier per block).
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace indexer_fused {

// col_stride 1: columns n0 .. n0 + C - 1. col_stride = the DRAM bank count: columns n0 + j * col_stride sit in one bank
// at adjacent slots, read as one C-tile request per k-row.
template <uint32_t kb_q, uint32_t C, uint32_t Nq_t, uint32_t tile_bytes, uint32_t col_stride, typename Accessor>
FORCE_INLINE void issue_wqb_block(const Accessor& wqb, uint32_t n0, uint32_t kb, uint32_t wdst) {
    for (uint32_t kk = 0; kk < kb_q; ++kk) {
        const uint32_t row = (kb * kb_q + kk) * Nq_t + n0;
        if constexpr (col_stride == 1) {
            for (uint32_t j = 0; j < C; ++j) {
                noc_async_read_tile(row + j, wqb, wdst + (kk * C + j) * tile_bytes);
            }
        } else {
            noc_async_read(wqb.get_noc_addr(row), wdst + kk * C * tile_bytes, C * tile_bytes);
        }
    }
}

}  // namespace indexer_fused

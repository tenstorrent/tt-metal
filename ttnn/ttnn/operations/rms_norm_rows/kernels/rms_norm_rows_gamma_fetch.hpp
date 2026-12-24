// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// load_gamma block operation, shared by the reader and the writer. The host knob GAMMA_FETCH_RISC selects which
// data-movement kernel calls it, so cb_gamma keeps a single producer in every configuration.
#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// Fetch only row 0 of each gamma tile (first row of face 0 and face 1); the ROW broadcast reads nothing else.
template <typename GammaAccessor>
FORCE_INLINE void load_gamma_row0(
    uint32_t cb_gamma,
    const GammaAccessor& gamma_acc,
    uint32_t col_start,
    uint32_t block_cols,
    uint32_t face_bytes,
    uint32_t face_row_bytes,
    uint8_t noc = noc_index) {
    const uint32_t gamma_tile_bytes = get_tile_size(cb_gamma);
    cb_reserve_back(cb_gamma, block_cols);
    const uint32_t l1 = get_write_ptr(cb_gamma);
    for (uint32_t c = 0; c < block_cols; ++c) {
        const uint32_t dst = l1 + c * gamma_tile_bytes;
        noc_async_read(gamma_acc.get_noc_addr(col_start + c, 0, noc), dst, face_row_bytes, noc);
        noc_async_read(gamma_acc.get_noc_addr(col_start + c, face_bytes, noc), dst + face_bytes, face_row_bytes, noc);
    }
    noc_async_read_barrier(noc);
    cb_push_back(cb_gamma, block_cols);
}

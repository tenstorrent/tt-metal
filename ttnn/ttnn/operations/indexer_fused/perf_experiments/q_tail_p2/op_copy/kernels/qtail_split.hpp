// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// q tile (r, c) of the Rb x C block goes to the NoC0 consumer (the Q reader, NCRISC) when on_noc0, else to the Q
// writer (BRISC, NoC1). den == 0: everything on the writer.
#pragma once

#include <cstdint>

namespace qtail {

template <uint32_t C, uint32_t num0, uint32_t den>
constexpr bool on_noc0(uint32_t r, uint32_t c) {
    return den != 0 && ((r * C + c) * num0) % den < num0;
}

template <uint32_t C, uint32_t num0, uint32_t den>
constexpr uint32_t count(bool noc0, uint32_t r0, uint32_t r1) {
    uint32_t n = 0;
    for (uint32_t r = r0; r < r1; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            n += on_noc0<C, num0, den>(r, c) == noc0;
        }
    }
    return n;
}

}  // namespace qtail

#ifdef QTAIL_DATAFLOW
#include "api/dataflow/dataflow_api.h"

namespace qtail {

// Drain this consumer's share of the block, one output row group of sb_h rows at a time.
template <
    uint32_t Rb,
    uint32_t C,
    uint32_t sb_h,
    uint32_t num0,
    uint32_t den,
    bool noc0,
    uint32_t col_stride,
    uint32_t tile_bytes,
    typename Accessor>
FORCE_INLINE void write_share(uint32_t cb, const Accessor& q, uint32_t n0) {
    for (uint32_t r0 = 0; r0 < Rb; r0 += sb_h) {
        const uint32_t n = count<C, num0, den>(noc0, r0, r0 + sb_h);
        if (n == 0) {
            continue;
        }
        cb_wait_front(cb, n);
        uint32_t src = get_read_ptr(cb);
        for (uint32_t i = r0; i < r0 + sb_h; ++i) {
            for (uint32_t j = 0; j < C; ++j) {
                if (on_noc0<C, num0, den>(i, j) != noc0) {
                    continue;
                }
                const uint32_t col = n0 + j * col_stride;
                noc_async_write_tile(((col / 4) * Rb + i) * 4 + col % 4, q, src);
                src += tile_bytes;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb, n);
    }
    noc_async_write_barrier();
}

}  // namespace qtail
#endif

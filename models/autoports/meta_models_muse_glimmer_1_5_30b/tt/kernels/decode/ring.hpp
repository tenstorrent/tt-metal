// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Consumer side of the weight ring (stream_w.hpp) in a compute kernel: `front` waits for the next group and points the
// typed alias CB (bfp8 / bfp4 tiles over the same L1) at it, `pop` frees it.
#pragma once
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"

namespace ring {
constexpr uint32_t UNIT = 64;

template <uint32_t RING>
FORCE_INLINE void front(uint32_t alias, uint32_t units) {
    uint32_t skip = 0;
    UNPACK(({
        LocalCBInterface& r = get_local_cb_interface(RING);  // addresses in 16-B words
        const uint32_t left = (r.fifo_limit - r.fifo_rd_ptr) / (UNIT / 16);
        skip = left < units ? left : 0;
    }));
    UNPACK(({
        if (skip) {
            llk_wait_tiles(RING, skip);
            llk_pop_tiles(RING, skip);
        }
        llk_wait_tiles(RING, units);
        get_local_cb_interface(alias).fifo_rd_ptr = get_local_cb_interface(RING).fifo_rd_ptr;
    }));
}
template <uint32_t RING>
FORCE_INLINE void pop(uint32_t units) {
    UNPACK((llk_pop_tiles(RING, units)));
}
}  // namespace ring

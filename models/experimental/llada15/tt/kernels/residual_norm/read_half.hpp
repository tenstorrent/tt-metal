// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "layout.hpp"

// Reads one half of this core's tiles of the update and pushes it, once all outstanding reads are done.
template <typename Accessor>
void read_half(uint32_t cb, uint32_t half, const Accessor& update, uint32_t first) {
    using namespace residual_norm;
    const uint32_t bytes = get_tile_size(cb);
    cb_reserve_back(cb, HALF);
    for (uint32_t i = 0; i < HALF; ++i) {
        noc_async_read(update.get_noc_addr(first + tile_of(half, i)), get_write_ptr(cb) + i * bytes, bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb, HALF);
}

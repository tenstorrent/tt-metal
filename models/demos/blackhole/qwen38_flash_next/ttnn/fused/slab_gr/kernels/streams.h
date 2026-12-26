// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Page streams of the slab GR programs: every kernel reads or writes runs of consecutive tiles of interleaved tensors.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

// `count` pages from `first` (stride `stride`) into cb, pushed by the caller.
template <typename Accessor>
FORCE_INLINE uint32_t
read_pages(const Accessor& tensor, uint32_t first, uint32_t count, uint32_t l1, uint32_t bytes, uint32_t stride = 1) {
    for (uint32_t i = 0; i < count; ++i, l1 += bytes) {
        noc_async_read(tensor.get_noc_addr(first + i * stride), l1, bytes);
    }
    return l1;
}

template <typename Accessor>
FORCE_INLINE void write_front(
    const Accessor& tensor, uint32_t cb, uint32_t first, uint32_t count, uint32_t stride = 1) {
    cb_wait_front(cb, count);
    const uint32_t bytes = get_tile_size(cb);
    uint32_t l1 = get_read_ptr(cb);
    for (uint32_t i = 0; i < count; ++i, l1 += bytes) {
        noc_async_write(l1, tensor.get_noc_addr(first + i * stride), bytes);
    }
    noc_async_writes_flushed();
    cb_pop_front(cb, count);
}

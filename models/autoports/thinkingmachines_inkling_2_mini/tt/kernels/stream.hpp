// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

namespace ink {
template <uint32_t Id, uint32_t K, uint32_t Block, typename Tensor>
inline void stream(const Tensor& src, uint32_t base) {
    static_assert(K % Block == 0);
    DataflowBuffer buf(Id);
    const Noc noc;
    for (uint32_t k = 0; k < K; k += Block) {
        buf.reserve_back(Block);
        for (uint32_t j = 0; j < Block; ++j) {
            noc.async_read(src, buf, 2048, {.page_id = base + k + j}, {.offset_bytes = j * 2048});
        }
        noc.async_read_barrier();
        buf.push_back(Block);
    }
}
}  // namespace ink

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace index_norm {
template <uint32_t Base, uint32_t Tiles, typename Params>
inline void load(const Params& params, uint32_t first) {
    constexpr uint32_t one = Base, gamma = Base + 1, beta = Base + 2;
    cb_reserve_back(one, 1);
    cb_reserve_back(gamma, Tiles);
    cb_reserve_back(beta, Tiles);
    noc_async_read(params.get_noc_addr(first), get_write_ptr(gamma), Tiles * 2048);
    noc_async_read(params.get_noc_addr(first + 1), get_write_ptr(beta), Tiles * 2048);
    auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(one));
    for (uint32_t i = 0; i < 512; ++i) {
        p[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(one, 1);
    noc_async_read_barrier();
    cb_push_back(gamma, Tiles);
    cb_push_back(beta, Tiles);
}
}  // namespace index_norm

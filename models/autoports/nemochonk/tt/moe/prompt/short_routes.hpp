// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "route_slice.hpp"
#include "../topk.hpp"

namespace short_routes {
// The first 56 actors select one or two rows. Projection writers can
// take their second row, and shortcut helpers take the final 16.
static_assert(NEMO_SHORT_ROUTE >= 1 && NEMO_SHORT_ROUTE <= 5);
static_assert(route_slice::slots == 4 && route_slice::digits == 8);

template <uint32_t wave, uint32_t accessor, uint32_t bias_arg>
inline void select(uint32_t index, uint32_t planner, uint32_t scratch) {
    static_assert(wave == 1 || wave == 2);
    constexpr auto a = TensorAccessorArgs<accessor>();
    const auto bias = TensorAccessor(a, get_arg_val<uint32_t>(bias_arg), 2048);
    const auto scores = TensorAccessor(a, get_arg_val<uint32_t>(bias_arg + 1), 2048);
    const auto selected = TensorAccessor(a, get_arg_val<uint32_t>(bias_arg + 2), 128);
    noc_async_read(bias.get_noc_addr(0), scratch, 2048);
    auto record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 4096);
    for (uint32_t i = 0; i < 32; ++i) {
        record[i] = 0;
    }
    // The 56 original recipients keep the prefix counter. Each of
    // the 16 additional recipients gets a single increment per gate.
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_wait_min(ready, wave == 1 ? 16u * route_slice::prefix(1) : 16u);
    const uint32_t row = 56 * wave + index;
#ifdef NEMO_SCORE_L1
    // The selector mirrors its immutable row for the diagnostic comparison.
    noc_async_write(scratch + 2048, scores.get_noc_addr(row), 2048);
#else
    noc_async_read(scores.get_noc_addr(row), scratch + 2048, 2048);
#endif
    noc_async_read_barrier();
    select_experts(scratch);
    noc_async_write(scratch + 4096, selected.get_noc_addr(row), 128);
#ifdef NEMO_ROUTE_L1
    route_slice::deliver(planner, row, scratch + 4096);
#endif
    noc_async_write_barrier();
#if NEMO_SCORE_L1 == 2
    noc_semaphore_inc(
        get_noc_addr(planner >> 16, planner & 65535, get_semaphore(8)), 1u << route_slice::shift(row / 32));
#else
    noc_semaphore_inc(get_noc_addr(planner >> 16, planner & 65535, get_semaphore(8)), 1u << route_slice::shift(wave));
#endif
    noc_async_atomic_barrier();
}
}  // namespace short_routes

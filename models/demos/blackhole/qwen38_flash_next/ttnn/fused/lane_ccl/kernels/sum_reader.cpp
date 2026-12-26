// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl reduce-scatter, a summing core, reader: its group of the device's own slice from the partial and of the
// three peers' from the landing buffer, in rank order. Compile-time args: TensorAccessorArgs partial.
// Runtime args: 0 rank, 1 group, 2 partial, 3 landing addresses, 4-6 the counters.
#include "lane_ccl.h"

void kernel_main() {
    const uint32_t rank = get_arg_val<uint32_t>(0), group = get_arg_val<uint32_t>(1), tiles = group_size(group);
    constexpr auto partial_args = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(partial_args, get_arg_val<uint32_t>(2));
    Counters counters;
    counters.load(4);
    const uint32_t call = counters.call();
    cb_reserve_back(cb_in, devices * group_tiles);
    const uint32_t in = get_write_ptr(cb_in);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_read(
            partial.get_noc_addr(rank * slice_tiles + group_first(group) + t),
            in + (rank * group_tiles + t) * half_bytes,
            half_bytes);
    }
    counters.wait(call, devices - 1);
    for (uint32_t q = 0; q < devices; ++q) {
        if (q != rank) {
            const uint32_t from = landing_slot(get_arg_val<uint32_t>(3), call, q);
            noc_async_read(get_noc_addr(from), in + q * group_tiles * half_bytes, tiles * half_bytes);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, devices * group_tiles);
}

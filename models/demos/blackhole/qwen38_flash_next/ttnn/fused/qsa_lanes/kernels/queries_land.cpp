// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes block scores with this device's queries (scores.h), a landing core (NCRISC): the first one hands every
// device's queries to the scoring cores, the others count the call.
// Compile-time args: 0 rectangles of scoring cores, then TensorAccessorArgs queries.
// Runtime args: 0 rank, 1 landing addresses, 2-4 lane_ccl's counters, 5 whether this is the first one, 6 queries, 7-8
// its started pair, 9 the scoring cores, then per rectangle its NoC corners and cores.
#include "../../kernels/settle.h"
#include "../../kernels/started.h"
#include "exchange.h"
#include "scores.h"

void kernel_main() {
    constexpr uint32_t rects = get_compile_time_arg_val(0);
    constexpr auto queries_args = TensorAccessorArgs<1>();
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const bool first = get_arg_val<uint32_t>(5) != 0;
    const uint32_t all = get_write_ptr(CB_Q);
    Counters counters;
    counters.load(2);
    const uint32_t call = counters.call();
    if (first) {
        read_live_rows(TensorAccessor(queries_args, get_arg_val<uint32_t>(6)), all + rank * QUERY_BYTES);
    }
    counters.wait(call, ::devices - 1);
    if (first) {
        for (uint32_t d = 0; d < ::devices; ++d) {
            if (d != rank) {
                noc_async_read(
                    get_noc_addr(landing_slot(get_arg_val<uint32_t>(1), call, d)), all + d * QUERY_BYTES, QUERY_BYTES);
            }
        }
        fused_started::Started{get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)}.begin_and_wait(
            get_arg_val<uint32_t>(9));
        noc_async_read_barrier();
        const uint32_t flag = get_semaphore(SEM_QUERIES);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag) = 1;
        settle(flag);
        for (uint32_t r = 0; r < rects; ++r) {
            const uint32_t at = 10 + 5 * r;
            const uint32_t x0 = get_arg_val<uint32_t>(at), y0 = get_arg_val<uint32_t>(at + 1);
            const uint32_t x1 = get_arg_val<uint32_t>(at + 2), y1 = get_arg_val<uint32_t>(at + 3);
            const uint32_t cores = get_arg_val<uint32_t>(at + 4);
            const auto cast = [&](uint32_t to) {
                return noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, to)
                                      : get_noc_multicast_addr(x1, y1, x0, y0, to);
            };
            noc_async_write_barrier();
            noc_async_write_multicast(all, cast(all), ::devices * QUERY_BYTES, cores);
            noc_async_write_barrier();
            noc_semaphore_set_multicast(flag, cast(flag), cores);
        }
        noc_async_write_barrier();
    }
    counters.step(call);
    noc_async_full_barrier();
}

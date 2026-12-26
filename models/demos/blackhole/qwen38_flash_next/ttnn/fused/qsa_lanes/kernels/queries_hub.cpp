// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes block scores with this device's queries (scores.h), a link's hub core, both data-movement RISCs: the first
// hub's NCRISC reads the queries' live rows, packed as short tiles; they go to the peers' first landing core.
// Compile-time args: 0 whether this is the first hub, then TensorAccessorArgs queries.
// Runtime args: exchange.h's, 13 queries, then the fabric connection.
#include "exchange.h"
#include "scores.h"

void kernel_main() {
    constexpr bool sends = get_compile_time_arg_val(0) != 0;
    constexpr auto queries_args = TensorAccessorArgs<1>();
    const uint32_t stage = get_write_ptr(CB_Q);
    Counters counters;
    counters.load(2);
#if defined(COMPILE_FOR_NCRISC)
    if constexpr (sends) {
        read_live_rows(TensorAccessor(queries_args, get_arg_val<uint32_t>(exchange::HUB_ARGS)), stage);
    }
#endif
    size_t connection_arg = exchange::HUB_ARGS + 1;
    LineSender line;
    line.open<::devices>(get_arg_val<uint32_t>(0), connection_arg);
    if constexpr (sends) {
        volatile tt_l1_ptr uint32_t* here = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_QUERIES));
#if defined(COMPILE_FOR_NCRISC)
        noc_async_read_barrier();
        *here = 1;
#else
        noc_semaphore_wait_min(here, 1);
#endif
    }
    exchange::send(line, counters, stage, 0, SEM_READ, [](uint32_t p) { return sends && p == 0 ? QUERY_BYTES : 0; });
}

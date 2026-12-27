// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes select, a link's hub core (lists.h), both data-movement RISCs: its rows' lists to the peers on its side.
// Compile-time args: 0 rows of this link, 1 pack cores the first hub releases, 2 raisers of its started count (0, 0:
// the second hub).  Runtime args: exchange.h's, 13-14 the started pair, 15-16 the first hub's NoC (x, y), then the pack
// cores', then the fabric connection.
#include "../../kernels/started.h"
#include "exchange.h"
#include "lists.h"

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), releases = get_compile_time_arg_val(1);
    constexpr uint32_t raisers = get_compile_time_arg_val(2);
    Counters counters;
    counters.load(2);
    size_t connection_arg = 17 + 2 * releases;
#if defined(COMPILE_FOR_NCRISC)
    const fused_started::Started started{get_arg_val<uint32_t>(13), get_arg_val<uint32_t>(14)};
    if constexpr (raisers != 0) {
        started.begin_and_wait(raisers);
        for (uint32_t i = 0; i < releases; ++i) {
            noc_semaphore_inc(
                get_noc_addr(
                    get_arg_val<uint32_t>(17 + 2 * i), get_arg_val<uint32_t>(18 + 2 * i), get_semaphore(SEM_GO)),
                1);
        }
    } else {
        started.raise(get_arg_val<uint32_t>(15), get_arg_val<uint32_t>(16));
    }
#endif
    LineSender line;
    line.open<devices>(get_arg_val<uint32_t>(0), connection_arg);
    noc_semaphore_wait_min(
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PIECES)), rows * PACKERS * 2);
    exchange::send(line, counters, get_write_ptr(CB_LAND), LAND_ROWS * LIST_BYTES, SEM_READ, [](uint32_t p) {
        return p * LAND_ROWS < rows ? LAND_ROWS * LIST_BYTES : 0;
    });
}

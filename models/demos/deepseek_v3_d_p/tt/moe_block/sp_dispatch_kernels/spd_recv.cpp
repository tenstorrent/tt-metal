// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// spd_recv: SP dispatch's end on a chip - waits until every SP sender that may have written this chip has sent its fin
// (its rows here have landed) and this chip's own SP senders are done (so the TP phase has landed too), then zeroes the
// words for the next call: its own (0) and the TP fins' (1 .. 16, the hub's: every SP reader is past them). The op
// ending is then the dispatch's barrier, as sparse_dispatch_2d's.
// CT: 0 WANT, 1 the counter words' address (word 0)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WANT = get_compile_time_arg_val(0), cnt_addr = get_compile_time_arg_val(1);
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_addr);
    do {
        invalidate_l1_cache();
    } while (*cnt < WANT);
    for (uint32_t i = 0; i <= 16; ++i) {
        cnt[i] = 0;
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Measurement only (fused/moe/program.py dump_counters, probe "events"): a program of its own, run after the MoE
// program on every worker core of the chip. It copies what the core holds in the finishers' delivery counters
// (the meta page: the same circular buffer, declared first on the whole grid as in the MoE program, so the same
// address) into the core's probe words 64..: [64] 0xC0DE0000 | NF, [65] the meta page's address, [66 + f] counter f.
// Local loads and stores, nothing is sent and nothing is waited for.
//
// compile-time args: [cb_meta, NF]; define HY4_EVENTS: the probe buffer's address

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

void kernel_main() {
    constexpr uint32_t cb_meta = get_compile_time_arg_val(0);
    constexpr uint32_t NF = get_compile_time_arg_val(1);
    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* ctr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4moe::META_CTR_ACT);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_EVENTS + 4 * 64);
    out[0] = 0xC0DE0000u | NF;
    out[1] = meta_l1;
    for (uint32_t f = 0; f < NF && f < 12; ++f) {
        out[2 + f] = ctr[f];
    }
}

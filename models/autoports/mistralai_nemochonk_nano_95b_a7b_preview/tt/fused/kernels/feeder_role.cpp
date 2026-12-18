// SPDX-License-Identifier: Apache-2.0
// Test/utility role: BRISC runs send stages (common args: count, then send blocks), NCRISC wait stages
// (per-core args: count, then (sem, count) pairs), TRISC nothing.
#include "fused_common.hpp"
#include "send.hpp"

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_BRISC)
    ncf::ArgCursor c{0, false};
    const uint32_t n = c.next();
    for (uint32_t i = 0; i < n; ++i) {
        ncf::send_stage(c, tr, 0x10 + 2 * i);
    }
#elif defined(COMPILE_FOR_NCRISC)
    ncf::ArgCursor c{0, false};
    const uint32_t n = c.next();
    for (uint32_t i = 0; i < n; ++i) {
        ncf::wait_stage(c, tr, 0x40 + i);
    }
#endif
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front router-gather core, data-movement kernel: the 8 summed router logit tiles (page = tile + flag tail, landed
// by the 8 reducers n < 8 into the CB `cb_gin` of this core and pushed by mf_red_reader) go out as ONE multicast to
// slots 0..7 of the landing CB `cb_lg` of every core of the worker rectangle (the 32 token workers pick their row out
// of each tile).  One multicast instead of 8 concurrent ones: concurrent multicasts into the same rectangle serialise
// whole-packet at ~1 us each (measured). The tails already hold the flag (the reducers set it before their unicast);
// the reader of this core does not clear them at the end (named arg end_clear = 0), so they ride along; this kernel
// clears them once the multicast is acked. Named compile-time args: cb_gin, cb_lg, rs_page.  Runtime args: 0..3 worker
// rectangle (x0, y0, x1, y1) in NoC coordinates.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    constexpr uint32_t cb_gin = get_named_compile_time_arg_val("cb_gin");
    constexpr uint32_t cb_lg = get_named_compile_time_arg_val("cb_lg");
    constexpr uint32_t rs_page = get_named_compile_time_arg_val("rs_page");
    constexpr uint32_t slots = 8;
    const Noc noc;
    DataflowBuffer gin(cb_gin);
    DataflowBuffer lg(cb_lg);
    {
        DeviceZoneScopedN("rg_wait");
        gin.wait_front(slots);
    }
    DeviceZoneScopedN("rg_mcast");
    mf_mcast(
        noc,
        gin.get_read_ptr(),
        lg,
        slots * rs_page,
        0,
        get_arg_val<uint32_t>(0),
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3));
    noc.async_write_barrier();
    mf_clear_flags(gin.get_read_ptr(), rs_page, slots);  // sent: leave the tails clean for the next launch
    gin.pop_front(slots);
}

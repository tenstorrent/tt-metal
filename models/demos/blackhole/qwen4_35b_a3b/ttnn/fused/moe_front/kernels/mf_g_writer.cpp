// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front gather core, data-movement kernel on NOC 0: multicasts the 5 pages (mid 0..3, sigmoid gate; tile + flag
// tail) as ONE transaction into the mid landing CB of every core of the worker rectangle.  The gather core is outside
// the rectangle. Named compile-time args: cb_gout, cb_mid, mid_page, mid_pages.  Runtime args: 0..3 the worker
// rectangle (NoC x0 y0 x1 y1).

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    constexpr uint32_t cb_gout = get_named_compile_time_arg_val("cb_gout");
    constexpr uint32_t cb_mid = get_named_compile_time_arg_val("cb_mid");
    constexpr uint32_t mid_page = get_named_compile_time_arg_val("mid_page");
    constexpr uint32_t mid_pages = get_named_compile_time_arg_val("mid_pages");
    const Noc noc;
    DataflowBuffer gout(cb_gout);
    DataflowBuffer mid(cb_mid);
    {
        DeviceZoneScopedN("gw_wait");
        gout.wait_front(mid_pages);
    }
    DeviceZoneScopedN("gw_mcast");
    const uint32_t src = gout.get_read_ptr();
    mf_set_flags(src, mid_page, mid_pages);
    mf_mcast(
        noc,
        src,
        mid,
        mid_pages * mid_page,
        0,
        get_arg_val<uint32_t>(0),
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(3));
    noc.async_write_barrier();
    gout.pop_front(mid_pages);
}

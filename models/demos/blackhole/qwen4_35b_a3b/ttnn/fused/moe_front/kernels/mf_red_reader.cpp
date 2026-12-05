// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front reducer / gather core, NOC 1 kernel: reserves the landing CB of the incoming pages (the 64 workers' partial
// tiles on a reducer, the 9 reduced gate / up / scalar-gate tiles on the gather core), builds the zero tile, waits for
// the pages (in slot chunks, handing each chunk to the compute kernel as it lands).  The whole call shares ONE poll
// budget (spin_limit); a record (timeouts, polls) goes to page MF_STATUS_RED + core_id of the status tensor. Named
// compile-time args: cb_part, cb_zero, cb_sb, part_page, part_chunk, workers, spin_limit, end_clear (0: leave the flag
// tails as they landed: the router-gather core forwards the pages, tails included).  Compile-time args:
// TensorAccessorArgs(status).  Runtime args: 0 core id (reducer n, or 17 = gather core), 1 status addr.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t cb_sb = get_named_compile_time_arg_val("cb_sb");
    constexpr uint32_t part_page = get_named_compile_time_arg_val("part_page");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("part_chunk");
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    constexpr uint32_t spin_limit = get_named_compile_time_arg_val("spin_limit");
    constexpr bool end_clear = get_named_compile_time_arg_val("end_clear") != 0;
    static_assert(workers % chunk == 0, "the page count must be a multiple of the chunk");
    constexpr auto status_args = TensorAccessorArgs<0>();
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t status_addr = get_arg_val<uint32_t>(1);
    const Noc noc;
    DataflowBuffer part(cb_part);
    part.reserve_back(workers);
    mf_clear_flags(part.get_write_ptr(), part_page, workers);
    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
    MfWait total{0, 0};
    {
        DeviceZoneScopedN("dr_wait");
        const uint32_t base = part.get_write_ptr();
        for (uint32_t k = 0; k < workers; k += chunk) {
            const MfWait w = mf_wait_flags(base + k * part_page, part_page, chunk, spin_limit - total.spins);
            total.timeouts += w.timeouts;
            total.spins += w.spins;
            part.push_back(chunk);
        }
        if constexpr (end_clear) {
            mf_clear_flags(base, part_page, workers);  // consumed: leave the tails clean for the next launch
        }
    }
    DataflowBuffer sb(cb_sb);
    const auto status = TensorAccessor(status_args, status_addr);
    mf_write_status(noc, status, MF_STATUS_RED + core_id, sb.get_write_ptr(), total, workers);
    noc.async_write_barrier();
}

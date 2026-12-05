// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front reducer / gather core, NOC 1 kernel: reserves the landing CB of the incoming pages (the 64 workers' partial
// tiles on a reducer, the 9 reduced gate / up / scalar-gate tiles on the gather core), builds the zero tile, waits for
// the pages (in slot chunks, handing each chunk to the compute kernel as it lands). Named compile-time args: cb_part,
// cb_zero, part_page, part_chunk, workers.  No runtime args.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "mf_common.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t part_page = get_named_compile_time_arg_val("part_page");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("part_chunk");
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    static_assert(workers % chunk == 0, "the page count must be a multiple of the chunk");
    DataflowBuffer part(cb_part);
    part.reserve_back(workers);
    mf_clear_flags(part.get_write_ptr(), part_page, workers);
    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
    DeviceZoneScopedN("dr_wait");
    const uint32_t base = part.get_write_ptr();
    for (uint32_t k = 0; k < workers; k += chunk) {
        mf_wait_flags(base + k * part_page, part_page, chunk);
        part.push_back(chunk);
    }
}

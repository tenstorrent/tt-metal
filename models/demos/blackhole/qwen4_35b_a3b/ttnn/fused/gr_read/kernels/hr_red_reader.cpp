// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), reducer core of low-rank tile `item`: reserves the landing CB of the 64 workers' partial
// tiles, builds the zero tile, waits for the 64 partials and hands them to the compute kernel.
// Named compile-time args: cb_part, cb_zero, sem_part, workers.  No runtime args.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

#include "api/compile_time_args.h"
#include "hr_common.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_zero = get_named_compile_time_arg_val("cb_zero");
    constexpr uint32_t part_bytes = get_named_compile_time_arg_val("part_page");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("part_chunk");
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    DataflowBuffer part(cb_part);
    part.reserve_back(workers);
    hr_clear_flags(part.get_write_ptr(), part_bytes, workers);
    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
    DeviceZoneScopedN("dr_wait");
    const uint32_t base = part.get_write_ptr();
    for (uint32_t k = 0; k < workers; k += chunk) {  // hand the partials to the sum in slot chunks as they land
        hr_wait_flags(base + k * part_bytes, part_bytes, chunk);
        part.push_back(chunk);
    }
}

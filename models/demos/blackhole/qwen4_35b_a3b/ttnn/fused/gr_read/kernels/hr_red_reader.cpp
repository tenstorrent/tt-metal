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
    constexpr uint32_t sem_part = get_named_compile_time_arg_val("sem_part");
    constexpr uint32_t workers = get_named_compile_time_arg_val("workers");
    DataflowBuffer part(cb_part);
    Semaphore<> landed(sem_part);
    part.reserve_back(workers);
    dataflow_kernel_lib::prepare_zero_tile<cb_zero>();
    {
        DeviceZoneScopedN("dr_wait");
        hr_wait(landed, workers);
    }
    part.push_back(workers);
}

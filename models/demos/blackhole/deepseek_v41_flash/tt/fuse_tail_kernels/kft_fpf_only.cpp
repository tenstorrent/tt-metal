// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_KF_TAIL_FPF on a projection core of the next mHC front that has no other kernel in the fused-tail program
// (T <= 4: 40 expand cores): stream its weight block into the resident L1 buffer, nothing else.
// CT args: NW, WTILE, weight accessor. Common args: weight address, resident buffer address. Runtime arg 0: r.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t NW = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr auto w_args = TensorAccessorArgs<2>();
    const uint32_t r = get_arg_val<uint32_t>(0);
    DeviceZoneScopedN("FPF_ONLY");
    const auto w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(0), WT);
    const uint32_t res = get_common_arg_val<uint32_t>(1);
    for (uint32_t n = 0; n < NW; ++n) {
        noc_async_read(w.get_noc_addr(r * NW + n), res + n * WT, WT);
    }
    noc_async_read_barrier();
}

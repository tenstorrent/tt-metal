// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampler restack (dflash/batched.py _LaneSample.device, DFLASH_SAMPLE_RESTACK), reader (NCRISC): this core's
// logits tiles p0 .. p1 - 1 (page = row tile * NT + column tile, as stored: BFP8 or BF16) into cb_in, one at a time.
// runtime args: [p0, p1]; common runtime args: [logits_addr]; compile-time args: [cb_in, page bytes, accessor (logits)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t p1 = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr auto l_args = TensorAccessorArgs<2>();
    const auto s_l = TensorAccessor(l_args, get_common_arg_val<uint32_t>(0), PB);
    for (uint32_t p = p0; p < p1; ++p) {
        cb_reserve_back(cb_in, 1);
        noc_async_read_tile(p, s_l, get_write_ptr(cb_in));
        noc_async_read_barrier();
        cb_push_back(cb_in, 1);
    }
}

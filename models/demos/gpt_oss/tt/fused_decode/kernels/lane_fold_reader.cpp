// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampler fold (dflash/batched.py _LaneSample, DFLASH_SAMPLE_FOLD=F), reader (NCRISC): for this core's fold
// positions p0 .. p1 - 1 (p = row tile * HT + column tile ct < HT) the logits tiles (rt, ct + k HT), k < F with
// ct + k HT < NT, into cb_in (n tiles a position, as stored: BFP8 or BF16).
// runtime args: [p0, p1]; common runtime args: [logits_addr]; compile-time args: [cb_in, page bytes, NT, HT, F, accessor]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t p1 = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t F = get_compile_time_arg_val(4);
    constexpr auto l_args = TensorAccessorArgs<5>();
    const auto s_l = TensorAccessor(l_args, get_common_arg_val<uint32_t>(0), PB);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t rt = p / HT, ct = p % HT;
        // always F tiles per position (a missing tail tile repeats tile k = 0: the maximum is unchanged), so every
        // group of F stays contiguous in cb_in (the compute's copy_tile(cb_in, k) does not wrap)
        for (uint32_t k = 0; k < F; ++k) {
            cb_reserve_back(cb_in, 1);
            noc_async_read_tile(rt * NT + ct + (ct + k * HT < NT ? k * HT : 0), s_l, get_write_ptr(cb_in));
            noc_async_read_barrier();
            cb_push_back(cb_in, 1);
        }
    }
}

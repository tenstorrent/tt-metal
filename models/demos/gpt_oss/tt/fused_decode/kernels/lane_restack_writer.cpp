// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampler restack, writer (BRISC) (lane_restack_reader.cpp): logits tile (rt, ct) -> the stacked BF16 topk input
// [2 R, H] (H = HT tiles): ct < HT -> (rt, ct), else (RT + rt, ct - HT) (the tail row; its columns past the logits stay
// the persistent -inf padding).
// runtime args: [p0, p1]; common runtime args: [st_addr]; compile-time args: [cb_out, NT, HT, RT, accessor (st)]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t p1 = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t HT = get_compile_time_arg_val(2);
    constexpr uint32_t RT = get_compile_time_arg_val(3);
    constexpr auto s_args = TensorAccessorArgs<4>();
    constexpr uint32_t tile = 2048;
    const auto s_st = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0), tile);
    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t rt = p / NT, ct = p % NT;
        const uint32_t q = ct < HT ? rt * HT + ct : (RT + rt) * HT + (ct - HT);
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), s_st.get_noc_addr(q), tile);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter markov step, fused add + local argmax (DSV41_DRAFT_MADD), reader (NCRISC): core (u, c) stages its n columns
// [e0, e0 + n) of user row u as two contiguous fp32 runs, the row-major logits row (page row0 + u of the untilized head
// logits) in cb_a and the same columns of row u of the bias tile row (two 64 B face-row pieces per 32-column tile) in cb_b.
// The compute kernel adds them element by element, so the position of a value inside the staged "tile" does not matter.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);
    constexpr uint32_t ROW = get_compile_time_arg_val(2);  // bytes of one logits row (one page)
    constexpr auto l_args = TensorAccessorArgs<3>();
    constexpr auto b_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();

    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t u = get_arg_val<uint32_t>(1);
    const uint32_t e0 = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    Noc noc;
    const auto l_acc = TensorAccessor(l_args, get_common_arg_val<uint32_t>(0), ROW);
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB ca(cb_a), cbb(cb_b);
    ca.reserve_back(1);
    cbb.reserve_back(1);
    if (n > 0) {
        noc.async_read(l_acc, ca, n * 4, {.page_id = row, .offset_bytes = e0 * 4}, {.offset_bytes = 0});
        // fp32 tile: face f = (row >> 4) * 2 + (col >> 4) of 1024 B, 64 B per face row
        const uint32_t roff = ((u >> 4) << 11) + ((u & 15) << 6);
        for (uint32_t k = 0; k < n / 32; ++k) {
            const uint32_t tc = e0 / 32 + k;
            noc.async_read(b_acc, cbb, 64, {.page_id = tc, .offset_bytes = roff}, {.offset_bytes = k * 128});
            noc.async_read(b_acc, cbb, 64, {.page_id = tc, .offset_bytes = roff + 1024}, {.offset_bytes = k * 128 + 64});
        }
        noc.async_read_barrier();
    }
    ca.push_back(1);
    cbb.push_back(1);
}

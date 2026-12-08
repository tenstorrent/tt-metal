// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter post-SDPA glue, pass-through cores: unit u = t * 14 + k reads tile (t, k) of the TILE SDPA output [1,T,32,512]
// (row h = head h) and writes its rows h < NH, as 2 x 32 B face pieces, to row t of the output tiles (h, k) of
// [1,1,32,NH*512].
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t TS = get_compile_time_arg_val(2);  // tile pages per user of o (512 / 32)
    constexpr auto o_args = TensorAccessorArgs<3>();
    constexpr auto d_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t cnt = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    Noc noc;
    const auto o_acc = TensorAccessor(o_args, o_addr, 2048);
    const auto d_acc = TensorAccessor(d_args, d_addr, 2048);
    experimental::CB cbp(cb_p);
    cbp.reserve_back(1);
    for (uint32_t u = u0; u < u0 + cnt; ++u) {
        const uint32_t t = u / 14, k = u - t * 14;
        noc.async_read(o_acc, cbp, 2048, {.page_id = t * TS + k, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        const uint32_t dst = ((t >> 4) << 10) + ((t & 15) << 5);
        for (uint32_t h = 0; h < NH; ++h) {
            const uint32_t src = ((h >> 4) << 10) + ((h & 15) << 5);
            noc.async_write(cbp, d_acc, 32, {.offset_bytes = src}, {.page_id = h * 16 + k, .offset_bytes = dst});
            noc.async_write(cbp, d_acc, 32, {.offset_bytes = src + 512}, {.page_id = h * 16 + k, .offset_bytes = dst + 512});
        }
        noc.async_write_barrier();
    }
}

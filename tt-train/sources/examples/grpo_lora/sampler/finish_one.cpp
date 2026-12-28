// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "sample_finish.hpp"

void kernel_main() {
    constexpr uint32_t blocks = 128256 / 256;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto summaries = TensorAccessor(a, get_arg_val<uint32_t>(0), 512);
    const auto draws = TensorAccessor(b, get_arg_val<uint32_t>(1), 128);
    const auto result = TensorAccessor(c, get_arg_val<uint32_t>(2), 256);
    const uint32_t row = get_arg_val<uint32_t>(3);
    if (row >= 32) return;
    const uint32_t start = get_write_ptr(0);
    const uint32_t coins = start + blocks * 64;
    const auto* u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(coins);
    noc_async_read(draws.get_noc_addr(1), coins + 256, 128);
    noc_async_read(draws.get_noc_addr(4), coins, 128);
    noc_async_read(draws.get_noc_addr(5), coins + 128, 128);
    noc_async_read_barrier();
    if (row >= u[64]) return;
    for (uint32_t i = 0; i < blocks; ++i) {
        noc_async_read(summaries.get_noc_addr(i) + (row / 4) * 64, start + 64 * i, 64);
    }
    noc_async_read_barrier();
    const auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(start + (row % 4) * 16);
    const auto choice = sample_finish::choose(data, blocks, (uint64_t(u[row + 32]) << 32) | u[row]);
    const uint32_t output = coins + 384 + row * 8;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(output);
    words[0] = choice.token;
    words[1] = choice.negative_logp_q22;
    noc_async_write(output, result.get_noc_addr(0) + row * 8, 8);
    noc_async_write_barrier();
}

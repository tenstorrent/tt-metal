// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes commit counts (one core): counts[u] = (accepted[u] + 1) * commit[u], clamped to 0 .. rows, as uint32.
// accepted: fp32 ROW_MAJOR row (small integers, -1 for a lane that commits nothing); commit: fp32 TILE [1, lanes, 1,
// 1], element 0 of tile u, 0 or 1.  Compile-time args: 0 lanes, 1 rows, then TensorAccessorArgs accepted, commit,
// counts. Runtime args: those addresses.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr auto accepted_args = TensorAccessorArgs<2>();
    constexpr auto commit_args = TensorAccessorArgs<accepted_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<commit_args.next_compile_time_args_offset()>();
    const auto accepted = TensorAccessor(accepted_args, get_arg_val<uint32_t>(0));
    const auto commit = TensorAccessor(commit_args, get_arg_val<uint32_t>(1));
    const auto counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(2));
    const uint32_t l1 = get_write_ptr(0);
    noc_async_read(accepted.get_noc_addr(0), l1, 128);
    for (uint32_t u = 0; u < lanes; ++u) {
        noc_async_read(commit.get_noc_addr(u), l1 + 128 + 64 * u, 64);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t* words = reinterpret_cast<uint32_t*>(l1);
    uint32_t* out = words + 32 + 16 * lanes;
    for (uint32_t u = 0; u < 32; ++u) {
        uint32_t count = 0;
        if (u < lanes && words[32 + 16 * u] != 0) {
            const uint32_t bits = words[u];
            const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 127;
            const uint32_t magnitude =
                (bits & 0x7FFFFFFF) == 0 || exponent < 0 ? 0 : ((bits & 0x7FFFFF) | 0x800000) >> (23 - exponent);
            count = bits >> 31 ? 0 : magnitude + 1;
            count = count > rows ? rows : count;
        }
        out[u] = count;
    }
    asm volatile("" ::: "memory");
    settle(l1 + 128 + 64 * lanes + 31 * 4);
    noc_async_write(l1 + 128 + 64 * lanes, counts.get_noc_addr(0), 128);
    noc_async_write_barrier();
}

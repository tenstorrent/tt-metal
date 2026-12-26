// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (img_b1k DFLASH_B1_V4) Strided copy from this core's L1 (BRISC): chunk i (chunk bytes, contiguous in src) to
// dst + i * dst_stride, dst in this core's L1 (dst_dram = 0) or DRAM bank 0 (dst_dram = 1). The 4-row verify's
// context capture: [4, 32] row tiles (faces [4, 16], 128 B) into the drafter's [8, 32] context tiles (faces 256 B
// apart); the context rows 4 .. 7 keep stale data (the context pass writes only the accepted rows <= 3).
//
// runtime args: [src_addr, dst_addr, chunks, chunk_bytes, dst_stride]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst = get_arg_val<uint32_t>(1);
    const uint32_t chunks = get_arg_val<uint32_t>(2);
    const uint32_t chunk = get_arg_val<uint32_t>(3);
    const uint32_t stride = get_arg_val<uint32_t>(4);
    constexpr uint32_t dst_dram = get_compile_time_arg_val(0);
    for (uint32_t i = 0; i < chunks; ++i) {
        const uint32_t d_ = dst + i * stride;
        const uint64_t d = dst_dram ? get_noc_addr_from_bank_id<true>(0, d_) : get_noc_addr(d_);
        noc_async_write(src + i * chunk, d, chunk);
    }
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Zeroes L1 ranges on this core (BRISC, NOC0). Host side: common.zero_pending(), which zeroes the state tensors that
// zeroed_l1() allocated without a host write (inside a trace there are no host writes), in one program before the
// program that uses them. Each range: its first block (up to 2 KB) zeroed by stores, the rest copied from that block
// by NoC writes to this core's own L1.
// Arguments: kernel_args.ZERO_STATE_CT / ZERO_STATE_RT.
//   CT_RANGES: the number of ranges (every core the same count; unused ranges have 0 bytes).
//   RT_RANGES + 2 r: range r's L1 address, RT_RANGES + 2 r + 1: its bytes (a multiple of 4).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t blk = 2048;
    constexpr uint32_t n = get_compile_time_arg_val(CT_RANGES);
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t addr = get_arg_val<uint32_t>(RT_RANGES + 2 * r),
                       bytes = get_arg_val<uint32_t>(RT_RANGES + 1 + 2 * r);
        const uint32_t z = bytes < blk ? bytes : blk;
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t i = 0; i < z / 4; ++i) {
            p[i] = 0;
        }
        for (uint32_t off = z; off < bytes; off += z) {
            const uint32_t len = bytes - off < z ? bytes - off : z;
            noc_async_write(addr, get_noc_addr(my_x[noc_index], my_y[noc_index], addr + off), len);
        }
    }
    noc_async_write_barrier();
}

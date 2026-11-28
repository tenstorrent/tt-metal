// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// dram_endpoint_spread probe (READ-ONLY toward DRAM endpoints): for every bank b and subchannel s,
// read page b of the source (it lives in bank b) through translated DRAM core (17 + b/4, 12 + 3*(b%4) + s)
// on this RISC's NoC, and store it as output page b*3 + s.
// Output page 24 holds dram_bank_to_noc_xy[0][0..7], [1][0..7] and bank_to_dram_offset[0..7].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const auto src = TensorAccessor(src_args, src_addr, page);
    const auto dst = TensorAccessor(dst_args, dst_addr, page);
    const uint32_t l1 = get_write_ptr(cb);
    constexpr uint64_t local_mask = (1ULL << NOC_ADDR_LOCAL_BITS) - 1;
    const uint32_t rnoc = noc_index;
    {
        for (uint32_t b = 0; b < 8; ++b) {
            for (uint32_t s = 0; s < 3; ++s) {
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
                for (uint32_t i = 0; i < page / 4; ++i) {
                    p[i] = 0xDEADBEEF;
                }
                {
                    const uint64_t a = src.get_noc_addr(b, 0, (uint8_t)rnoc) & local_mask;
                    const uint32_t x = 17 + b / 4, y = 12 + 3 * (b % 4) + s;
                    const uint64_t na = ((uint64_t)((y << NOC_ADDR_NODE_ID_BITS) | x) << NOC_ADDR_LOCAL_BITS) | a;
                    noc_async_read(na, l1, page, (uint8_t)rnoc);
                    noc_async_read_barrier((uint8_t)rnoc);
                }
                noc_async_write(l1, dst.get_noc_addr(b * 3 + s), page);
                noc_async_write_barrier();
            }
        }
    }
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    for (uint32_t i = 0; i < page / 4; ++i) {
        p[i] = 0;
    }
    for (uint32_t b = 0; b < 8; ++b) {
        p[b] = dram_bank_to_noc_xy[0][b];
        p[8 + b] = dram_bank_to_noc_xy[1][b];
        p[16 + b] = (uint32_t)bank_to_dram_offset[b];
    }
    noc_async_write(l1, dst.get_noc_addr(24), page);
    noc_async_write_barrier();
}

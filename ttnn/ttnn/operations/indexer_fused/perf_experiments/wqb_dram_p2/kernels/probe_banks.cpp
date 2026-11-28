// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Writes the upper 32 bits of the NoC address of page b (b < banks) of an interleaved DRAM tensor, as seen on this
// RISC's NoC, into L1 word b of `out` + slot * 64 words.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t banks = get_compile_time_arg_val(0);
    constexpr uint32_t slot = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const uint32_t src = get_common_arg_val<uint32_t>(0);
    const uint32_t out = get_common_arg_val<uint32_t>(1);
    const auto acc = TensorAccessor(args, src, 1088);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out) + slot * 64;
    for (uint32_t b = 0; b < banks; ++b) {
        p[b] = static_cast<uint32_t>(acc.get_noc_addr(b) >> 32);
    }
    p[banks] = noc_index;
    p[banks + 1] = my_x[noc_index];
    p[banks + 2] = my_y[noc_index];
}

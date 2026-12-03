// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a35, test only (expert_kernel.poison_dest with l1=True): fills this program's CB 0 (as much of the core's L1 as the
// CB allocation allows, from the CB base, where the next program's CBs sit) with bf16 / fp32 NaN bits, so that any
// L1 the next kernel reads without having written it is NaN.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t words = get_compile_time_arg_val(1);
    CircularBuffer c(cb);
    c.reserve_back(1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c.get_write_ptr());
    for (uint32_t i = 0; i < words; ++i) {
        p[i] = 0x7FC07FC0u;
    }
    asm volatile("fence" ::: "memory");
}

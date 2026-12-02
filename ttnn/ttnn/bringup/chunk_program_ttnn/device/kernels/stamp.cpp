// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// tt/gather_hide.py _STAMP_KERNEL (deepseek_v41_flash_d_p PB.3H), verbatim (P1.8): the chip's wall clock into slot
// ``slot`` of a [SLOTS, 16] uint32 buffer (64 B pages).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr auto d_args = TensorAccessorArgs<0>();

void kernel_main() {
    const uint32_t dst = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const auto d = TensorAccessor(d_args, dst, 64);
    const uint32_t l1 = get_write_ptr(0);
    volatile tt_reg_ptr uint32_t* clo = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    volatile tt_reg_ptr uint32_t* chi = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_H);
    const uint32_t lo = clo[0];
    const uint32_t hi = chi[0];
    volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    b[0] = lo;
    b[1] = hi;
    noc_async_write(l1, d.get_noc_addr(slot), 64);
    noc_async_write_barrier();
}

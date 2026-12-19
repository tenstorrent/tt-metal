// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sums the positional compile-time args (Gen 1 compile_args / Metal 2.0 compile_time_varargs) at compile time
// and writes the result to WRITE_ADDRESS. Runs on WH/BH and Quasar.

#include "api/dataflow/dataflow_api.h"
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
#include "api/core_local_mem.h"
#include "risc_common.h"
#endif

template <size_t N>
constexpr uint32_t sum(const std::array<uint32_t, N>& array) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < N; i++) {
        sum += array[i];
    }
    return sum;
}

void kernel_main() {
    // constexpr: the sum is folded by the compiler, so the argument array never lands in the kernel image.
    constexpr uint32_t compile_time_args_sum = sum(kernel_compile_time_args);
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Quasar L1 is cacheable: write through CoreLocalMem, then flush so the host sees the value in node memory.
    CoreLocalMem<volatile uint32_t> result(WRITE_ADDRESS);
    result[0] = compile_time_args_sum;
    flush_l2_cache_range(WRITE_ADDRESS, sizeof(uint32_t));
#else
    volatile uint32_t tt_l1_ptr* l1_ptr = (volatile uint32_t tt_l1_ptr*)WRITE_ADDRESS;
    *l1_ptr = compile_time_args_sum;
#endif
}

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writes four named compile-time args (Metal 2.0 KernelSpec::compile_time_args) to WRITE_ADDRESS.
// Runs on WH/BH and Quasar.

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
#include "api/core_local_mem.h"
#include "risc_common.h"
#endif

void kernel_main() {
    // constexpr: a named compile-time arg is a compile-time constant.
    constexpr uint32_t buffer_size = get_arg(args::buffer_size);
    constexpr uint32_t single_char = get_arg(args::x);
    constexpr uint32_t leading_underscore = get_arg(args::_leading_underscore_and_digits_0123456789);
    constexpr uint32_t huge_string =
        get_arg(args::very_long_parameter_name_that_someone_could_potentially_use_to_try_to_break_the_kernel);

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Quasar L1 is cacheable: write through CoreLocalMem, then flush so the host sees the values in node memory.
    CoreLocalMem<volatile uint32_t> l1_ptr(WRITE_ADDRESS);
#else
    volatile uint32_t tt_l1_ptr* l1_ptr = (volatile uint32_t tt_l1_ptr*)WRITE_ADDRESS;
#endif

    l1_ptr[0] = leading_underscore;
    l1_ptr[1] = huge_string;
    l1_ptr[2] = buffer_size;
    l1_ptr[3] = single_char;

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    flush_l2_cache_range(WRITE_ADDRESS, 4 * sizeof(uint32_t));
#endif
}

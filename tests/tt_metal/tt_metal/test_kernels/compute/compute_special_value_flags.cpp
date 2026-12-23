// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/common.h"
#include "ckernel_defs.h"
#include "api/compute/compute_kernel_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    MATH({
        const uint32_t result_l1_addr = get_arg(args::result_l1_addr);
        const uint32_t test_pattern = get_arg(args::test_pattern);

        volatile tt_l1_ptr uint32_t* results = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_l1_addr);

        ckernel::clear_compute_special_value_flags();
        // store post-clear value
        results[0] = ckernel::get_compute_special_value_flags();

        RISCV_DEBUG_REGS->STICKY_BITS = test_pattern;

        results[1] = ckernel::get_compute_special_value_flags();
        results[2] = ckernel::get_compute_special_value_flags();

        ckernel::clear_compute_special_value_flags();
        results[3] = ckernel::get_compute_special_value_flags();
    });
}

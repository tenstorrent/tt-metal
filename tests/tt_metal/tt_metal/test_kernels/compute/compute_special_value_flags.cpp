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
        const uint32_t num_snapshots = get_arg(args::num_snapshots);

        volatile tt_l1_ptr uint32_t* results = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_l1_addr);

        ckernel::clear_compute_special_value_flags();
        results[0] = ckernel::get_compute_special_value_flags();

        // Seed all three fields independently of the API under test.
        RISCV_DEBUG_REGS->STICKY_BITS = test_pattern;

        const uint32_t flags = ckernel::get_compute_special_value_flags();
        results[1] = flags;
        results[2] = ckernel::get_compute_special_value_flags();

        ckernel::clear_compute_special_value_flags();
        results[3] = ckernel::get_compute_special_value_flags();

        // Extract after clearing to catch helpers that reread the register instead of using the snapshot.
        results[4] = flags;
        for (uint32_t i = 0; i < num_snapshots; ++i) {
            const uint32_t offset = 4 + 4 * i;
            const uint32_t raw = results[offset];
            results[offset + 1] = ckernel::get_compute_special_value_flags_fpu(raw);
            results[offset + 2] = ckernel::get_compute_special_value_flags_sfpu(raw);
            results[offset + 3] = ckernel::get_compute_special_value_flags_packer(raw);
        }
    });
}

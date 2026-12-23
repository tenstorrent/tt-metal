// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "ckernel_defs.h"
#include "api/compute/compute_kernel_api.h"
#include "experimental/kernel_args.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/compute_special_value_flags.h"

#ifdef TRISC_MATH
#include "sfpi.h"

static uint32_t read_sfpu_flags() {
    ckernel::wait_sfpu_idle();
    return ckernel::get_compute_special_value_flags_sfpu(ckernel::get_compute_special_value_flags());
}

static void record_sfpu_flags(volatile tt_l1_ptr uint32_t* results) {
    using ckernel::p_sfpu;
    using namespace special_value_flags;

    // Load BF16 +Inf before clearing so the load cannot account for the flag.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x7F80);
    ckernel::wait_sfpu_idle();
    ckernel::clear_compute_special_value_flags();

    TTI_SFPMUL(p_sfpu::LCONST_1, p_sfpu::LCONST_1, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    results[FiniteControl] = read_sfpu_flags();

    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    results[InfinityProduct] = read_sfpu_flags();

    // An ordinary multiply must not reset the sticky flag.
    TTI_SFPMUL(p_sfpu::LCONST_1, p_sfpu::LCONST_1, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    results[FiniteProduct] = read_sfpu_flags();
    ckernel::clear_compute_special_value_flags();
    results[AfterClear] = ckernel::get_compute_special_value_flags();
}
#endif

void kernel_main() {
    MATH({
        using namespace special_value_flags;
        const uint32_t result_l1_addr = get_arg(args::result_l1_addr);
        const uint32_t test_pattern = get_arg(args::test_pattern);
        const uint32_t num_snapshots = get_arg(args::num_snapshots);

        volatile tt_l1_ptr uint32_t* results = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_l1_addr);

        if (num_snapshots == 0) {
            record_sfpu_flags(results);
            return;
        }

        // With no seed, decode host-supplied snapshots without accessing the register (also runs on ttsim).
        if (test_pattern != 0) {
            ckernel::clear_compute_special_value_flags();
            results[InitialClear] = ckernel::get_compute_special_value_flags();

            RISCV_DEBUG_REGS->STICKY_BITS = test_pattern;
            const uint32_t flags = ckernel::get_compute_special_value_flags();
            results[FirstRead] = flags;
            results[SecondRead] = ckernel::get_compute_special_value_flags();

            ckernel::clear_compute_special_value_flags();
            results[FinalClear] = ckernel::get_compute_special_value_flags();
            // Decode after clearing to catch helpers that reread the register.
            results[snapshot_offset(0) + Raw] = flags;
        }

        for (uint32_t i = 0; i < num_snapshots; ++i) {
            const uint32_t offset = snapshot_offset(i);
            const uint32_t raw = results[offset + Raw];
            results[offset + Fpu] = ckernel::get_compute_special_value_flags_fpu(raw);
            results[offset + Sfpu] = ckernel::get_compute_special_value_flags_sfpu(raw);
            results[offset + Packer] = ckernel::get_compute_special_value_flags_packer(raw);
        }
    });
}

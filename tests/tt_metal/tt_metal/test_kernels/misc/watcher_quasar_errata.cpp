// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Device checks for Quasar hardware errata. One ERRATA_* define picks the check; runtime arg `trip` = 0 runs the
// permitted input, 1 the input the check must stop (a watcher assert that hangs this core).
// Each ERRATA_AIHWE_<n> define names the Jira ticket (AIHWE-<n>) of the erratum its check serves.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "experimental/kernel_args.h"
#include "internal/tt-2xx/quasar/overlay/addrgen_state.h"
#include "internal/tt-2xx/quasar/overlay/cmdbuff_api.hpp"

void kernel_main() {
    const uint32_t trip = get_arg(args::trip);
    const uint32_t scratch = get_arg(args::scratch);

#if defined(ERRATA_AIHWE_6388_INLINE_WRITE_BYTE_ENABLE)
    noc_inline_dw_write(get_noc_addr(scratch), 0xA5A5A5A5, trip ? 0x3 : 0xF);
    noc_async_write_barrier();
#elif defined(ERRATA_AIHWE_6502_SNOOP_ALIGNMENT)
    // Builds the fast-issue flags of a snooped write without issuing it: to a 16 B boundary, then 4 B past one.
    volatile uint64_t flags = overlay::detail::fast_issue_flags(
        /*has_xy=*/true, /*posted=*/true, {.snoop = true}, (scratch & ~0xFu) + (trip ? 4 : 0));
    (void)flags;
#elif defined(ERRATA_AIHWE_6064_ADDRGEN_REG_RANGE)
    const uint32_t offset = trip ? TT_ROCC_ACCEL_TT_ROCC_CPU0_ADDRESS_GEN_R_REG_FILE_SIZE
                                 : TT_ROCC_ACCEL_TT_ROCC_CPU0_ADDRESS_GEN_R_MISC_REG_OFFSET;
    (void)overlay::read_reg_addrgen<overlay::ADDRGEN_0>(offset);
#elif defined(ERRATA_AIHWE_8610_INLINE_MULTICAST)
    // A compile-time check: ERRATA_TRIP builds the multicast form, which must not compile for Quasar.
#if defined(ERRATA_TRIP)
    const uint32_t x = my_x[noc_index];
    const uint32_t y = my_y[noc_index];
    noc_inline_mcast_dw_write(
        get_noc_multicast_addr(x, y, x + 1, y, scratch), 0x8610 + trip, 0xF, noc_index, NOC_MULTICAST_WRITE_VC, 0, 2);
#else
    noc_inline_dw_write(get_noc_addr(scratch), 0x8610 + trip);
#endif
    noc_async_write_barrier();
#elif defined(ERRATA_AIHWE_6651_2605_IDMA_ACCUM)
    // Compile-only: the test builds this kernel and never runs it.
    if (trip) {
        overlay::idma_l1_atomic_accum_cmdbuf<overlay::CMDBUF_0>(scratch, scratch + 256, 64);
    }
#else
#error "watcher_quasar_errata.cpp: no ERRATA_* define selected"
#endif
}

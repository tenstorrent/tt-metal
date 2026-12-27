// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Four-Neo probe of kernel globals. The math thread of every Neo writes its own value to a plain kernel global and to a
// thread_local one, all threads meet in sync_threads(), then each Neo reports what it reads back. A thread_local reads
// back the Neo's own value. What a plain global reads back is the question: the last value written by any Neo if the
// four Neos share it, the Neo's own value if its copy is private to the Neo.

#include <cstdint>

#include "api/compute/common.h"
#include "api/kernel_thread_globals.h"
#include "ckernel.h"
#include "dev_mem_map.h"
#include "experimental/kernel_args.h"

inline volatile std::uint32_t g_plain = 0;
inline thread_local volatile std::uint32_t g_thread_local = 0;

void kernel_main() {
    const std::uint32_t neo = ckernel::csr_read<ckernel::CSR::NEO_ID>();
    const std::uint32_t report_addr = get_arg(args::report_addr);
#ifdef TRISC_MATH
    g_plain = 0x100 + neo;
    g_thread_local = 0x100 + neo;
#endif
    sync_threads();
#ifdef TRISC_MATH
    auto* report = reinterpret_cast<volatile std::uint32_t*>(report_addr + MEM_L1_UNCACHED_BASE);
    report[2 * neo] = g_plain;
    report[2 * neo + 1] = g_thread_local;
#endif
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 (named args) variant of add_two_ints.cpp that builds for all architectures.
// Reads two named runtime args and writes the sum to the L1 address given by the named
// compile-time arg `l1_address`.

#include <cstdint>
#include "api/debug/dprint.h"
#include "experimental/kernel_args.h"
#ifdef ARCH_QUASAR
#include "api/core_local_mem.h"
#endif

void kernel_main() {
    uint32_t a = get_arg(args::a);
    uint32_t b = get_arg(args::b);
    constexpr uint32_t l1_address = get_arg(args::l1_address);
#ifdef ARCH_QUASAR
    // Quasar L1 is cacheable; write through the uncached alias so the host read sees the result.
    CoreLocalMem<std::uint32_t> result(l1_address + MEM_L1_UNCACHED_BASE);
#else
    volatile tt_l1_ptr std::uint32_t* result = (tt_l1_ptr uint32_t*)(l1_address);
#endif

    result[0] = a + b;
    DPRINT("Adding two ints: {} + {} = {}\n", a, b, result[0]);
}

// SPDX-License-Identifier: Apache-2.0
// Launch-overhead probe (tests/probe_launch.py): stamps at kernel start and end, optional padding of the binary
// (padw words of rodata, kept by a data-dependent read) and an optional delay loop.
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_ts = NCT("cb_ts");
constexpr uint32_t PADW = NCT("padw");

// padw nops of never-run text (grows this RISC's binary by 4 * padw bytes)
FORCE_INLINE void pad_text() {
    if constexpr (PADW > 0) {
        if (get_common_arg_val<uint32_t>(2) == 0xdeadbeefu) {
            asm volatile(".rept %0\n nop\n .endr" ::"i"(PADW));
        }
    }
}

void kernel_main() {
#if defined(DM)
    stamp<cb_ts>(0);
    {  // optional busy time (common arg 1, ticks), so dispatch of the next program can overlap this one
        const uint64_t t0 = get_timestamp(), d = get_common_arg_val<uint32_t>(1);
        while (get_timestamp() - t0 < d) {
        }
    }
    pad_text();
    stamp<cb_ts>(1);
    noc_async_full_barrier(0);
    noc_async_full_barrier(1);
    ts_flush<cb_ts>(get_common_arg_val<uint32_t>(0), get_arg_val<uint32_t>(0));
    noc_async_full_barrier(0);
    noc_async_full_barrier(1);
#else
    pad_text();
    if constexpr (NCT("grp") == 12345) {
        asm volatile("nop");
    }
#endif
}

// SPDX-License-Identifier: Apache-2.0
// Launch-overhead probe (tests/probe_launch.py): stamps at kernel start and end, optional padding of the binary
// (padw words of rodata, kept by a data-dependent read) and an optional delay loop.
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_ts = NCT("cb_ts");
constexpr uint32_t PADW = NCT("padw");

template <uint32_t N>
struct Pad {
    uint32_t v[N > 0 ? N : 1];
    constexpr Pad() : v() {
        for (uint32_t i = 0; i < (N > 0 ? N : 1); i++) {
            v[i] = i * 2654435761u + NCT("grp") * 7919u + NCT("salt");
        }
    }
};
__attribute__((used)) static constexpr Pad<PADW> pad{};

void kernel_main() {
#if defined(DM)
    stamp<cb_ts>(0);
    volatile uint32_t sink = pad.v[get_common_arg_val<uint32_t>(2) % (PADW > 0 ? PADW : 1)];
    (void)sink;
    stamp<cb_ts>(1);
    noc_async_full_barrier(0);
    noc_async_full_barrier(1);
    ts_flush<cb_ts>(get_common_arg_val<uint32_t>(0), get_arg_val<uint32_t>(0));
    noc_async_full_barrier(0);
    noc_async_full_barrier(1);
#else
    volatile uint32_t sink = pad.v[NCT("grp") % (PADW > 0 ? PADW : 1)];
    (void)sink;
#endif
}

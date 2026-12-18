// SPDX-License-Identifier: Apache-2.0
// NOP role (tests/probe_dispatch.py): an empty kernel on every RISC; with NOP_WAIT, NCRISC spins a cycle count from
// its first common arg (a program of known length).
#include "fused_common.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC) && defined(NOP_WAIT)
    const uint32_t cycles = get_common_arg_val<uint32_t>(0);
    const uint32_t t0 = ncf::wall_clock_lo();
    while (ncf::wall_clock_lo() - t0 < cycles) {
    }
#endif
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "residual.hpp"

void kernel_main() {
    const unsigned blocks = get_arg_val<uint32_t>(0);
    DataflowBuffer in(6), out(7);
    in.wait_front(7);
    out.reserve_back(1);
    uint32_t addr = in.get_tile_address(0);
#if defined(TRISC_PACK) && defined(__riscv_vector)
    using namespace ink::rv;
    const float* states = reinterpret_cast<const float*>(addr);
    auto y = reinterpret_cast<float*>(out.get_write_ptr() << 4);
    mix(states, states + hidden * 5, states + hidden * 6, y, blocks, true);
#endif
    out.push_back(1);
    in.pop_front(7);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prologue_compute.hpp"
#include "api/compute/cb_api.h"

void kernel_main() {
    if (!get_arg_val<uint32_t>(0)) {
        return;
    }
    DataflowBuffer request(1), result(2);
    while (true) {
        request.wait_front(1);
        unsigned ticket = read_tile_value(1, 0, 0);
        request.pop_front(1);
        result.reserve_back(1);
#if defined(TRISC_PACK) && defined(__riscv_vector)
        if (ticket) {
            // CB0 belongs to the reader and writer. Its slot stays live
            // until the writer consumes this PACK completion and sends K.
            auto high = reinterpret_cast<uint16_t*>(ticket & ~1u);
            ink::attn::expand_page(high, high + 16 * 1024);
        }
        *reinterpret_cast<volatile uint32_t*>(result.get_write_ptr() << 4) = ticket;
#elif defined(TRISC_PACK)
#error "The key helper requires TRISC2 RVV"
#endif
        result.push_back(1);
        if (!ticket) {
            return;
        }
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "prologue_compute.hpp"
#include "api/compute/cb_api.h"
#include "sliding.hpp"

namespace {
unsigned receive_ticket() {
    DataflowBuffer request(1);
    request.wait_front(1);
    unsigned ticket = read_tile_value(1, 0, 0);
    request.pop_front(1);
    return ticket;
}

#if defined(TRISC_PACK) && defined(__riscv_vector)
void patch_row(uint16_t* high, uint16_t* low, unsigned row, bool value) {
    using namespace ink::attn;
    const auto* y = low + 16 * 1024;
    const auto* codes = reinterpret_cast<const int8_t*>(y + 128);
    auto* expanded = low + 16 * 1024 + 256;
    for (unsigned i = 0; i < 128; i += group_size) {
        expand_byte_group(y + i, codes + i, expanded + i);
    }
    for (unsigned j = 0; j < 8; ++j) {
        unsigned dst = sliding::lane(row, j, value);
        __riscv_vse16_v_u16m2(high + dst, __riscv_vle16_v_u16m2(y + j * 16, 16), 16);
        __riscv_vse16_v_u16m2(low + dst, __riscv_vle16_v_u16m2(expanded + j * 16, 16), 16);
    }
}
#endif
}  // namespace

void kernel_main() {
    using namespace ink::attn;
    unsigned ticket = receive_ticket();
    if (!ticket) {
        return;
    }
#if defined(TRISC_PACK) && defined(__riscv_vector)
    auto* high = reinterpret_cast<uint16_t*>(ticket & ~3u);
    auto* low = high + 16 * 1024;
    expand_page(high, low);
#elif defined(TRISC_PACK)
#error "The sliding helper requires TRISC2 RVV"
#endif
    if (ticket & sliding::updated) {
        [[maybe_unused]] const unsigned row = receive_ticket() - 1;
#if defined(TRISC_PACK) && defined(__riscv_vector)
        patch_row(high, low, row, ticket & sliding::is_value);
#endif
    }
    DataflowBuffer done(2);
    done.reserve_back(1);
#ifdef TRISC_PACK
    *reinterpret_cast<volatile uint32_t*>(done.get_write_ptr() << 4) = ticket;
#endif
    done.push_back(1);
}

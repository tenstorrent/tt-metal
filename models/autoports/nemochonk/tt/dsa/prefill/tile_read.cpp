// SPDX-License-Identifier: Apache-2.0
#include "../../gdp/projection/sync.hpp"

template <uint32_t workers>
inline void slices() {
    // Each strip is immutable after its producer notifies all W1
    // consumers. Stagger the first source inside this K slice.
    constexpr uint32_t width = 96 / workers, groups = 12 / width;
    const auto tiles = get_write_ptr(2);
    const auto stripe = get_arg_val<uint32_t>(4);
    for (uint32_t p = 0; p < 6; ++p) {
        await_panel(6 + workers, p + 1);
        for (uint32_t k = 0; k < 8; ++k) {
            cb_reserve_back(2, 24);
            for (uint32_t j = 0; j < 2 * groups; ++j) {
                const auto i = (j + stripe) % (2 * groups);
                const auto page = 2 * p + i / groups;
                const auto src = (k * groups + i % groups + page * 8) % workers;
                const auto xy = get_arg_val<uint32_t>(6 + src);
                noc_async_read(
                    get_noc_addr(xy >> 16, xy & 65535, tiles + page * width * 2048),
                    get_write_ptr(2) + i * width * 2048,
                    width * 2048);
            }
            noc_async_read_barrier();
            cb_push_back(2, 24);
        }
    }
}

void kernel_main() {
#ifndef DSA_STREAM_UP
    const auto base = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
    const auto off = get_arg_val<uint32_t>(2);
    cb_reserve_back(1, 288);
    const auto dst = get_write_ptr(1);
    constexpr uint32_t packet = 12288;
    noc_async_read_one_packet_set_state<true>(base, packet, get_arg_val<uint32_t>(3));
    for (uint32_t i = 0; i < 48; ++i) {
        noc_async_read_one_packet_with_state(static_cast<uint32_t>(base) + off + i * packet, dst + i * packet);
        if (i % 8 == 7) {
            noc_async_read_barrier();
        }
    }
    cb_push_back(1, 288);
#endif
    if (get_arg_val<uint32_t>(5) == 32) {
        slices<32>();
    } else {
        slices<24>();
    }
}

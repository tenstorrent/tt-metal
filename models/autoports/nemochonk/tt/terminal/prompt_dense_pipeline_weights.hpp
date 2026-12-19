// SPDX-License-Identifier: Apache-2.0
// Each core owns three complete BF16 columns throughout the pipeline.
// The input and output groups read independent parts of the same bank.
#pragma once
#include "api/dataflow/dataflow_api.h"

inline void load_dense_columns() {
    constexpr uint32_t bytes = 96 * 2048;
#ifdef NEMO_DENSE_PACKET
    constexpr uint32_t packet = NEMO_DENSE_PACKET;
#else
    constexpr uint32_t packet = 12288;
#endif
    static_assert(bytes % packet == 0 && packet <= 16384);
#ifdef NEMO_DENSE_DELAY
    if (get_arg_val<uint32_t>(6)) {
        auto now = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
        const auto begin = now();
        while (now() - begin < NEMO_DENSE_DELAY) {
        }
    }
#endif
    const uint32_t bank = get_arg_val<uint32_t>(1), vc = get_arg_val<uint32_t>(2);
    const auto weights = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
    noc_async_read_one_packet_set_state<true>(weights, packet, vc);
    cb_reserve_back(1, 288);
    const uint32_t base = get_write_ptr(1);
    for (uint32_t c = 0; c < 3; ++c) {
        const uint32_t src = get_arg_val<uint32_t>(3 + c);
        for (uint32_t off = 0; off < bytes; off += packet) {
            noc_async_read_one_packet_with_state<true, true>(
                static_cast<uint32_t>(weights) + src + off, base + c * bytes + off, vc);
        }
    }
    noc_async_read_barrier();
    cb_push_back(1, 288);
}

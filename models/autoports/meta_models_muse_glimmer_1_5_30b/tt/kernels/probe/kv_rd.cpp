// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Probe: a core reads N KV blocks (34816 B) from banks chosen by MODE, WINDOW packets in flight, as the SDPA cores do.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t P = get_arg_val<uint32_t>(0), addr = get_arg_val<uint32_t>(1), l1 = get_arg_val<uint32_t>(2);
    const uint32_t res = get_arg_val<uint32_t>(3), vc = get_arg_val<uint32_t>(4), home = get_arg_val<uint32_t>(5);
    constexpr uint32_t N = get_compile_time_arg_val(0), MODE = get_compile_time_arg_val(1), WINDOW = get_compile_time_arg_val(2);
    constexpr uint32_t BURST = get_compile_time_arg_val(3), KVB = 34816, TID = get_compile_time_arg_val(4), ROWS = get_compile_time_arg_val(5);
    uint64_t noc[8];
    for (uint32_t b = 0; b < 8; ++b) {
        noc[b] = get_noc_addr_from_bank_id<true>(b, 0);
    }
    uint32_t seed = 12345 + 7919 * P, i = 0, bank = 0xFF, len0 = 0;
    const uint64_t t0 = get_timestamp();
    for (uint32_t n = 0; n < N; ++n) {
        seed = seed * 1664525 + 1013904223;
        // 0: the core's index, always the same bank; 1: another one each block; 2: random; 3: the bank whose row it is in
        const uint32_t b = MODE == 0 ? P % 8 : MODE == 1 ? (P + n) % 8 : MODE == 2 ? (seed >> 16) % 8 : home;
        uint32_t a = addr + ((seed >> 8) % ROWS) * KVB, to = l1;
        for (uint32_t left = KVB; left;) {
            const uint32_t len = left < BURST ? left : BURST, t = TID + i % WINDOW;
            if (i >= WINDOW) {
                while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, t)) {
                }
            }
            if (b != bank || len != len0) {
                noc_async_read_one_packet_set_state<true>(noc[b], len, vc);
                bank = b, len0 = len;
            }
            noc_async_read_set_trid(t);
            noc_async_read_one_packet_with_state_with_trid<false, false>(noc[b], a, to, t);
            a += len, to += len, left -= len, ++i;
        }
    }
    for (uint32_t t = TID; t < TID + WINDOW; ++t) {
        noc_async_read_barrier_with_trid(t);
    }
    const uint64_t t1 = get_timestamp();
    reinterpret_cast<volatile uint32_t*>(res)[0] = static_cast<uint32_t>(t0);
    reinterpret_cast<volatile uint32_t*>(res)[1] = static_cast<uint32_t>(t1);
    noc_async_read_set_trid(0);
}

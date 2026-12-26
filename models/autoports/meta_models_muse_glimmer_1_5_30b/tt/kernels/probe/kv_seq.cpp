// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Probe: SDPA core P reads the KV blocks of USERS users as sdpa_b.cpp does in a full-attention layer (user u: logical core
// (P - 4 u) % 64, blocks C, C + 64, ..), landing in order in a ring of RING blocks that nothing holds back.
// TABLE: block j of a user is in bank 0: j % 8; 1: random; 2: (j + j / 64) % 8 (a core's next block is in the next bank).
// NOC: 0 / 1 only that one; 2 every second block; 3 every second packet; 4 the one with fewer packets in flight, counted per packet.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t P = get_arg_val<uint32_t>(0), addr = get_arg_val<uint32_t>(1), l1 = get_arg_val<uint32_t>(2);
    const uint32_t res = get_arg_val<uint32_t>(3);
    constexpr uint32_t USERS = get_compile_time_arg_val(0), BLOCKS = get_compile_time_arg_val(1), TABLE = get_compile_time_arg_val(2);
    constexpr uint32_t NOC = get_compile_time_arg_val(3), WINDOW = get_compile_time_arg_val(4), BURST = get_compile_time_arg_val(5);
    constexpr uint32_t ROWS = get_compile_time_arg_val(6), RING = get_compile_time_arg_val(7), CAP1 = get_compile_time_arg_val(8);
    constexpr uint32_t KVB = 34816, TID = 1;
    uint64_t noc[2][8];
    for (uint32_t b = 0; b < 8; ++b) {
        noc[0][b] = get_noc_addr_from_bank_id<true>(b, 0, 0);
        noc[1][b] = get_noc_addr_from_bank_id<true>(b, 0, 1);
    }
    uint32_t bank[2] = {0xFF, 0xFF}, len0[2] = {0, 0}, on[16], i = 0, done = 0, slot = 0, n = 0, sent1 = 0, seed = 12345 + 7919 * P;
    auto landed = [&](uint32_t k) { return ncrisc_noc_read_with_transaction_id_flushed(on[k % WINDOW], TID + k % WINDOW); };
    const uint64_t t0 = get_timestamp();
    for (uint32_t u = 0; u < USERS; ++u) {
        const uint32_t C = (P - 4 * u) & 63;
        for (uint32_t k = 0; k < BLOCKS; ++k, ++n) {
            const uint32_t j = C + 64 * k;
            seed = seed * 1664525 + 1013904223;
            const uint32_t b = TABLE == 0 ? j % 8 : TABLE == 1 ? (seed >> 16) % 8 : (j + j / 64) % 8;
            uint32_t a = addr + ((j / 8 + 37 * u) % ROWS) * KVB, to = l1 + slot * KVB;
            slot = slot + 1 == RING ? 0 : slot + 1;
            for (uint32_t left = KVB; left; ++i) {
                const uint32_t len = left < BURST ? left : BURST;
                while (i - done == WINDOW) {
                    done += landed(done);
                }
                uint32_t x = NOC == 1 ? 1 : NOC == 2 ? n & 1 : NOC == 3 ? i & 1 : 0;
                if constexpr (NOC == 4) {
                    uint32_t f[2] = {0, 0};
                    for (uint32_t k = done; k != i; ++k) {
                        f[on[k % WINDOW]] += !landed(k);
                    }
                    x = f[1] < f[0] && f[1] < CAP1;
                }
                sent1 += x;
                const uint32_t t = TID + i % WINDOW;
                if (b != bank[x] || len != len0[x]) {
                    noc_async_read_one_packet_set_state<true>(noc[x][b], len, P & 3, x);
                    bank[x] = b, len0[x] = len;
                }
                noc_async_read_set_trid(t, x);
                noc_async_read_one_packet_with_state_with_trid<false, false>(noc[x][b], a, to, t, x);
                on[i % WINDOW] = x;
                a += len, to += len, left -= len;
            }
        }
        if (u < 8) {
            reinterpret_cast<volatile uint32_t*>(res)[4 + u] = static_cast<uint32_t>(get_timestamp());
        }
    }
    while (done != i) {
        done += landed(done);
    }
    const uint64_t t1 = get_timestamp();
    reinterpret_cast<volatile uint32_t*>(res)[0] = static_cast<uint32_t>(t0);
    reinterpret_cast<volatile uint32_t*>(res)[1] = static_cast<uint32_t>(t1);
    reinterpret_cast<volatile uint32_t*>(res)[2] = sent1;
    for (uint32_t x = 0; x < 2; ++x) {
        noc_async_read_set_trid(0, x);
        noc_async_read_one_packet_set_state<true>(noc[x][0], 64, 1, x);
    }
}

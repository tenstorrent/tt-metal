// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Raw multicast sender (stream.hpp): NC classes of rounds read from DRAM into the sender's staging slots and multicast
// to one rectangle. TRID: each staging slot's reads carry their own transaction id, so a round waits only for its own
// read; otherwise a round waits for every outstanding read (the op's RoundClass).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "stream.hpp"

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr uint32_t num_dests = get_compile_time_arg_val(1);
    constexpr bool HS = get_compile_time_arg_val(2) != 0;
    constexpr bool TRID = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t credit_sem = get_compile_time_arg_val(4);
    constexpr uint32_t data_sem = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sig = get_compile_time_arg_val(6);
    constexpr uint32_t ring = get_compile_time_arg_val(7);
    constexpr bool RESIDENT = get_compile_time_arg_val(8) != 0;
    constexpr bool NOREAD = get_compile_time_arg_val(9) != 0;
    constexpr uint8_t read_noc = get_compile_time_arg_val(10);
    constexpr bool SPLIT = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t C0 = 12, C1 = 22;
    constexpr auto a0 = TensorAccessorArgs<32>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

    const uint32_t sx = get_arg_val<uint32_t>(0);
    const uint32_t sy = get_arg_val<uint32_t>(1);
    const uint32_t ex = get_arg_val<uint32_t>(2);
    const uint32_t ey = get_arg_val<uint32_t>(3);
    const auto acc0 = TensorAccessor(a0, get_arg_val<uint32_t>(4), get_compile_time_arg_val(C0 + 4));
    const auto acc1 = TensorAccessor(a1, get_arg_val<uint32_t>(5), get_compile_time_arg_val(C1 + 4));

#define MCS_CLASS(K, ACC, TRID0)                                                                                \
    mcs::SendClass<decltype(ACC)> {                                                                             \
        ACC, get_compile_time_arg_val(K + 0), get_compile_time_arg_val(K + 1), get_compile_time_arg_val(K + 2), \
            get_compile_time_arg_val(K + 3), get_compile_time_arg_val(K + 4),                                   \
            get_write_ptr(get_compile_time_arg_val(K + 5)), get_compile_time_arg_val(K + 6),                    \
            get_write_ptr(get_compile_time_arg_val(K + 7)), get_compile_time_arg_val(K + 8),                    \
            get_compile_time_arg_val(K + 9), TRID0, read_noc, get_compile_time_arg_val(K + 7)                   \
    }
    auto c0 = MCS_CLASS(C0, acc0, 1);
    auto c1 = MCS_CLASS(C1, acc1, 1 + get_compile_time_arg_val(C0 + 8));

    const uint64_t mc_base = get_noc_multicast_addr(sx, sy, ex, ey, 0);
    const uint64_t mc_data = get_noc_multicast_addr(sx, sy, ex, ey, get_semaphore(data_sem));
    const uint32_t sig_base = get_write_ptr(cb_sig);

    const uint32_t total = c0.count + (NC > 1 ? c1.count : 0);
    c0.template prefetch_all<TRID, NOREAD || SPLIT>();
    if constexpr (NC > 1) {
        c1.template prefetch_all<TRID, NOREAD || SPLIT>();
    }
    uint32_t g = 0;
    for (uint32_t c = 0; c < c0.count; ++c, ++g) {
        c0.template send<TRID, HS, RESIDENT, NOREAD, SPLIT>(
            c, g, mc_base, num_dests, credit_sem, ring, total, sig_base, mc_data);
    }
    if constexpr (NC > 1) {
        for (uint32_t c = 0; c < c1.count; ++c, ++g) {
            c1.template send<TRID, HS, RESIDENT, NOREAD, SPLIT>(
                c, g, mc_base, num_dests, credit_sem, ring, total, sig_base, mc_data);
        }
    }
    if constexpr (TRID) {
        noc_async_read_set_trid(0, read_noc);
    }
    noc_async_write_barrier();
}

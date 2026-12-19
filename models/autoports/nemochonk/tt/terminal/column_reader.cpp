// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// One transaction ID per ring slot. Only the oldest completed block
// is published to UNPACK. Until then all pending blocks count against
// every reservation, including wrap-around at the end of the ring.
void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t chunk = get_compile_time_arg_val(1);
    constexpr uint32_t blocks = get_compile_time_arg_val(2);
    constexpr uint32_t bytes = chunk * get_compile_time_arg_val(3);
    constexpr uint32_t packet = get_compile_time_arg_val(4);
    constexpr uint32_t depth = get_compile_time_arg_val(5);
    constexpr uint32_t window = get_compile_time_arg_val(6);
    static_assert(bytes % packet == 0 && packet <= 16384);
    static_assert(window > 0 && depth % window == 0 && depth <= 8 && blocks >= window);
    const auto base = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
    const auto vc = get_arg_val<uint32_t>(2);
    auto src = get_arg_val<uint32_t>(3);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(base, packet, vc);
    cb_reserve_back(cb, window * chunk);
    const uint32_t start = get_write_ptr(cb);
    auto dst = start;
    uint32_t next = 1;
    uint32_t oldest = 1;
    auto publish = [&]() {
        noc_async_read_barrier_with_trid(oldest);
        cb_push_back(cb, chunk);
        oldest = oldest == depth ? 1 : oldest + 1;
    };
    for (uint32_t i = 0; i < blocks; ++i) {
        if (i >= window) {
            publish();
            cb_reserve_back(cb, window * chunk);
        }
        noc_async_read_set_trid(next);
        for (uint32_t b = 0; b < bytes; b += packet) {
            noc_async_read_one_packet_with_state_with_trid(base, src + b, dst + b, next);
        }
        src += bytes;
        dst = next == depth ? start : dst + bytes;
        next = next == depth ? 1 : next + 1;
    }
    for (uint32_t i = 0; i < window; ++i) {
        publish();
    }
}

// SPDX-License-Identifier: Apache-2.0
#include "route_rows.hpp"

#include "partition_probe.hpp"
#include "assignment.hpp"
void kernel_main() {
    constexpr uint32_t packet = MOE_PACKET_TILES * 1088;
    static_assert(96 % MOE_PACKET_TILES == 0 && packet <= 16384);
    constexpr uint32_t stride = (MOE_GROUP + 17) / 16 * 16;
    const auto bank = get_arg_val<uint32_t>(0);
    const auto lane = get_arg_val<uint32_t>(1);
#ifdef MOE_PAYLOAD
    read_projection();
    route_rows();
    if (lane == 3) {
        return;
    }
#endif
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    invalidate_l1_cache();
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const uint32_t count = records[0];
    constexpr uint32_t banks = assignment::banks;
    const uint32_t first = (bank % banks) * MOE_LANES + lane;
    const uint32_t groups = assignment::size(first, count);
#if MOE_READ_MODE >= 2
    static_assert(banks == 1);
    // State is private to this RISC. No other reads after the projection.
    constexpr uint32_t shift = (MOE_READ_MODE >> 1) - 1;
    const uint32_t vc = (bank + lane + (get_compile_time_arg_val(0) == 24 ? 0 : shift)) % 4;
    noc_async_read_one_packet_set_state<true>(get_noc_addr_from_bank_id<true>(bank, 0), packet, vc);
#endif
    for (uint32_t i = 0; i < groups; ++i) {
        const uint32_t g = assignment::index(first, i);
        for (uint32_t b = 0; b < banks; ++b) {
            const uint32_t source = assignment::source(bank, b);
            const uint32_t id = records[(g + 1) * stride];
            uint64_t src =
                get_noc_addr_from_bank_id<true>(source, get_arg_val<uint32_t>(2 + id / 64)) + (id % 64) * 96 * 1088;
            cb_reserve_back(1, 96);
            const uint32_t dst = get_write_ptr(1);
            if (!(NEMO_TIMING_MASK & (1 | (get_compile_time_arg_val(0) == 24 ? 512 : 1024))) || i < 2) {
                for (uint32_t off = 0; off < 96 * 1088; off += packet) {
#if MOE_READ_MODE >= 2
                    noc_async_read_one_packet_with_state<true, true>(static_cast<uint32_t>(src) + off, dst + off, vc);
#else
                    noc_async_read_one_packet(src + off, dst + off, packet);
#endif
                }
            }
            noc_async_read_barrier();
            cb_push_back(1, 96);
        }
    }
}

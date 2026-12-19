// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Align with the trailing part of GDP. Timing only affects contention.
// Program completion, not the timer, guarantees the consumer sees the data.
void kernel_main() {
    const auto now = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const uint32_t start = now();
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t wt = get_arg_val<uint32_t>(2);
    const uint32_t addr = get_arg_val<uint32_t>(3);
    const uint32_t xy = get_arg_val<uint32_t>(4);
    const uint32_t remote = get_arg_val<uint32_t>(5);
    const uint32_t delay = get_arg_val<uint32_t>(6);
    constexpr uint32_t size = 2048 * get_compile_time_arg_val(0);
    constexpr uint32_t packet = 8192;
    static_assert(size % packet == 0);
    auto src = get_noc_addr_from_bank_id<true>(bank, wt) + slot * 96 * 2048;
    while (now() - start < delay) {
    }
#ifdef NEMO_DSA_HANDOFF
    // A local expert destination may still hold an input stripe for
    // one projection reader. Wait before the first direct overwrite.
    if (get_arg_val<uint32_t>(7)) {
        const auto sem = get_semaphore(NEMO_DSA_HANDOFF);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), 1);
    }
#endif
#ifdef NEMO_GDP_RELAY
    if (remote) {
        // Keep all 20 packets in flight, but forward each contiguous group
        // once its tag drains. No group aliases an outstanding read or write.
        constexpr uint32_t groups = NEMO_GDP_RELAY;
        constexpr uint32_t bytes = size / groups;
        static_assert(size == 80 * 2048 && (groups == 5 || groups == 10));
        static_assert(groups * bytes == size && bytes % packet == 0);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_one_packet_set_state<true>(src, packet, slot & 3);
        for (uint32_t i = 0; i < groups; ++i) {
            noc_async_read_set_trid(i + 1);
            for (uint32_t j = 0; j < bytes; j += packet) {
                const uint32_t off = i * bytes + j;
                noc_async_read_one_packet_with_state_with_trid(static_cast<uint32_t>(src), off, addr + off, i + 1);
            }
        }
        noc_async_read_set_trid(0);
        const auto dst = get_noc_addr(xy >> 16, xy & 65535, addr);
        for (uint32_t i = 0; i < groups; ++i) {
            noc_async_read_barrier_with_trid(i + 1);
            noc_async_write(addr + i * bytes, dst + i * bytes, bytes);
        }
        noc_async_write_barrier();
        return;
    }
#endif
    for (uint32_t off = 0; off < size; off += packet) {
        noc_async_read_one_packet(src + off, addr + off, packet, noc_index, slot & 3);
    }
    noc_async_read_barrier();
    if (remote) {
        noc_async_write(addr, get_noc_addr(xy >> 16, xy & 65535, addr), size);
        noc_async_write_barrier();
    }
}

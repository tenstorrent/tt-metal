// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// In an overlapping W2/W1 program there is one LayerNorm helper per
// W1 worker. Its idle BRISC pulls the tail of one stripe into local L1.
void kernel_main() {
    constexpr uint32_t stash = get_compile_time_arg_val(0);
    constexpr uint32_t direct = 3 * 96 - stash;
    [[maybe_unused]] constexpr uint32_t chunk = 12, packet = chunk * 1024;
    static_assert(stash > 0 && stash <= 240 && stash % 24 == 0);
    const auto dram = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
    const auto offset = get_arg_val<uint32_t>(2);
    const auto peer = get_arg_val<uint32_t>(5);
    const auto remote = get_noc_addr(peer >> 16, peer & 65535, 0);
#ifdef DSA_STASH_FILL
    const auto destination = get_write_ptr(33);
    for (uint32_t k = 0; k < stash; k += 24) {
        noc_async_read(dram + offset + (direct + k) * 2048, destination + k * 2048, 24 * 2048);
        if ((k % 96) == 72) {
            noc_async_read_barrier();
        }
    }
    noc_async_read_barrier();
    // Send the cache address after the last read completes. Contents
    // remain immutable for the rest of this dispatch.
    noc_semaphore_inc(remote + get_semaphore(3), destination);
    noc_async_atomic_barrier();
#else
    const auto rows = get_arg_val<uint32_t>(3);
    const auto vc = get_arg_val<uint32_t>(4);
    const uint32_t fifo = get_write_ptr(1);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    const auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    uint32_t cache_base = 0, previous = 0;
    for (uint32_t start = 0; start < rows; start += 64) {
        for (uint32_t k = 0; k < 3 * 96; k += chunk) {
            cb_reserve_back(1, previous ? 2 * chunk : chunk);
            if (k == 0) {
                noc_async_read_one_packet_set_state<true>(dram, packet, vc);
            } else if (k == direct) {
                if (!start) {
                    noc_semaphore_wait_min(ready, 1);
                    invalidate_l1_cache();
                    cache_base = *ready;
                }
                noc_async_read_one_packet_set_state<true>(remote, packet, vc);
            }
            const uint32_t src =
                k < direct ? static_cast<uint32_t>(dram) + offset + k * 2048 : cache_base + (k - direct) * 2048;
            const uint32_t slot = (k / chunk) % 4;
            const auto dst = fifo + slot * chunk * 2048;
            noc_async_read_set_trid(1 + slot);
            for (uint32_t i = 0; i < 2; ++i) {
                noc_async_read_one_packet_with_state_with_trid(src, i * packet, dst + i * packet, slot + 1);
            }
            if (previous) {
                noc_async_read_barrier_with_trid(previous);
                cb_push_back(1, chunk);
            }
            previous = slot + 1;
        }
    }
    noc_async_read_barrier_with_trid(previous);
    cb_push_back(1, chunk);
#endif
}

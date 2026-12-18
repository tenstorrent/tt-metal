// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// W1 weights are column-major, 96 tiles per output column.
// Keep the existing four-slot CB1 on both peers. The leader counts
// remote copies completed, the follower counts DRAM chunks published.
void kernel_main() {
    constexpr uint32_t chunk = 12, bytes = chunk * 2048, depth = 4;
    static_assert(get_compile_time_arg_val(6) == chunk);
    const uint32_t offset = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3) / 128 * 24;
    const uint32_t peer = get_arg_val<uint32_t>(6), base = get_write_ptr(1);
    const auto remote = get_noc_addr(peer >> 16, peer & 65535, 0);
    const auto sem = get_semaphore(3);
    const auto counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);

    if (get_arg_val<uint32_t>(5)) {
        for (uint32_t j = 0; j < n; ++j) {
            cb_reserve_back(1, chunk);
            noc_semaphore_wait_min(counter, j + 1);
            const auto slot = base + j % depth * bytes;
            noc_async_read(remote + slot, slot, bytes);
            noc_async_read_barrier();
            noc_semaphore_inc(remote + sem, 1);
            cb_push_back(1, chunk);
        }
    } else {
        const auto dram = get_noc_addr_from_bank_id<true>(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(0));
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_one_packet_set_state<true>(dram, bytes / 2, get_arg_val<uint32_t>(4));
        auto retire = [&](uint32_t tag) {
            noc_async_read_barrier_with_trid(tag);
            noc_semaphore_inc(remote + sem, 1);
            cb_push_back(1, chunk);
        };
        uint32_t previous = 0;
        for (uint32_t j = 0; j < n; ++j) {
            cb_reserve_back(1, previous ? 2 * chunk : chunk);
            // Reserve for both consumers. A local CB pop only releases
            // the local matmul and cannot retire the follower's read.
            if (j >= depth) {
                noc_semaphore_wait_min(counter, j - depth + 1);
            }
            const auto slot = base + j % depth * bytes;
            const auto addr = offset + j % 24 * bytes;
            const auto tag = j % depth + 1;
            noc_async_read_set_trid(tag);
            noc_async_read_one_packet_with_state_with_trid(dram, addr, slot, tag);
            noc_async_read_one_packet_with_state_with_trid(dram, addr + bytes / 2, slot + bytes / 2, tag);
            if (previous) {
                retire(previous);
            }
            previous = tag;
        }
        retire(previous);
    }
    noc_async_atomic_barrier();
}

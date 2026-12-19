// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Scratch is private to each data mover. Wait for its reads then send
// each stripe to the pinned shard of the corresponding expert worker.
void kernel_main() {
    const auto now = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const uint32_t start = now();
    constexpr uint32_t size = 2048 * get_compile_time_arg_val(0);
    constexpr uint32_t cb = get_compile_time_arg_val(1);
    static_assert(size % 8192 == 0);
    const auto delay = get_arg_val<uint32_t>(0);
    const auto dst = get_arg_val<uint32_t>(1);
    const auto n = get_arg_val<uint32_t>(2);
    const auto scratch = get_write_ptr(cb);
#ifdef NEMO_DSA_WAVES
    static_assert(size == 80 * 2048);
    const auto readers = get_arg_val<uint32_t>(3 + 4 * n);
    const auto first = get_arg_val<uint32_t>(4 + 4 * n) * 2048;
    const auto scan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8));
    noc_semaphore_wait_min(scan, readers);
    invalidate_l1_cache();
    // Each reader adds one after the scan, or 64 at startup on
    // the dense path. Neither mover clears these counters.
    const bool sparse = *scan < 64;
    if (!sparse) {
        while (now() - start < delay) {
        }
    }
    for (uint32_t part = 0; part < (sparse ? 2u : 1u); ++part) {
        if (part) {
            // No scratch reuse. Prefix writes may overlap suffix reads.
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9)), readers);
        }
        const auto begin = part ? first : 0;
        const auto end = sparse && !part ? first : size;
        for (uint32_t j = 0; j < n; ++j) {
            const auto bank = get_arg_val<uint32_t>(3 + 4 * j);
            const auto slot = get_arg_val<uint32_t>(4 + 4 * j);
            const auto base = get_arg_val<uint32_t>(5 + 4 * j);
            const auto src = get_noc_addr_from_bank_id<true>(bank, base) + slot * 96 * 2048;
            for (uint32_t off = begin; off < end; off += 8192) {
                noc_async_read_one_packet(src + off, scratch + j * size + off, 8192, noc_index, slot);
            }
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; ++j) {
            const auto xy = get_arg_val<uint32_t>(6 + 4 * j);
            noc_async_write(scratch + j * size + begin, get_noc_addr(xy >> 16, xy & 65535, dst + begin), end - begin);
        }
    }
#else
    while (now() - start < delay) {
    }
    for (uint32_t j = 0; j < n; ++j) {
        const auto bank = get_arg_val<uint32_t>(3 + 4 * j);
        const auto slot = get_arg_val<uint32_t>(4 + 4 * j);
        const auto base = get_arg_val<uint32_t>(5 + 4 * j);
        const auto src = get_noc_addr_from_bank_id<true>(bank, base) + slot * 96 * 2048;
        for (uint32_t off = 0; off < size; off += 8192) {
            noc_async_read_one_packet(src + off, scratch + j * size + off, 8192, noc_index, slot);
        }
    }
    noc_async_read_barrier();
#ifdef NEMO_DSA_HANDOFF
    // Until the last input reader has retired its tags, the destination
    // may still hold W1. Both movers use private scratch for the reads.
    const auto goal = get_arg_val<uint32_t>(3 + 4 * n);
    if (goal) {
        const auto sem = get_semaphore(NEMO_DSA_HANDOFF);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), goal);
    }
#endif
    for (uint32_t j = 0; j < n; ++j) {
        const auto xy = get_arg_val<uint32_t>(6 + 4 * j);
        noc_async_write(scratch + j * size, get_noc_addr(xy >> 16, xy & 65535, dst), size);
    }
#endif
    noc_async_write_barrier();
}

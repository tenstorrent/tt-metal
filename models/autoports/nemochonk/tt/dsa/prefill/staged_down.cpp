// SPDX-License-Identifier: Apache-2.0
#include "../../gdp/projection/sync.hpp"

// CB32 holds four private, immutable runs of four mixed rows each. All
// 24 W2 workers can read them after the single all-to-all rendezvous.
void kernel_main() {
    constexpr uint32_t workers = 24, row = 2048, span = 4;
    static_assert(get_compile_time_arg_val(0) == 2 && get_compile_time_arg_val(1) == 32);
    static_assert(get_compile_time_arg_val(3) == 4 && get_compile_time_arg_val(4) == 1);
    constexpr auto args = TensorAccessorArgs<9>();
    const auto mixed = TensorAccessor(args, get_arg_val<uint32_t>(4), row);
    const auto partial = TensorAccessor(args, get_arg_val<uint32_t>(5), 6144);
    const uint32_t worker = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    const auto bank = get_write_ptr(32);
    const auto ready = get_semaphore(3);
    for (uint32_t start = worker * span; start < rows; start += workers * span) {
        for (uint32_t j = 0; j < span; ++j) {
            const uint32_t slot = start / (workers * span) * span + j;
            noc_async_read(mixed.get_noc_addr(start + j), bank + slot * row, row);
        }
    }
    noc_async_read_barrier();
    for (uint32_t j = 1; j < workers; ++j) {
        const auto xy = get_common_arg_val<uint32_t>((worker + j) % workers);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, ready), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), workers - 1);

    auto gather = [&](uint32_t start) {
        // CB0 has two 64-row panels. Keep the tilizer's 32-row quanta.
        for (uint32_t half = start; half < start + 64; half += 32) {
            cb_reserve_back(0, 32);
            const auto dst = get_write_ptr(0);
            for (uint32_t j = 0; j < 32 / span; ++j) {
                const auto i = (worker + j) % (32 / span);
                const auto run = half / span + i;
                const auto xy = get_common_arg_val<uint32_t>(run % workers);
                const auto src = bank + run / workers * span * row;
                noc_async_read(get_noc_addr(xy >> 16, xy & 65535, src), dst + i * span * row, span * row);
            }
            noc_async_read_barrier();
            cb_push_back(0, 32);
        }
    };

    gather(0);
    for (uint32_t start = 0; start < rows; start += 64) {
        // The previous iteration retired all earlier results. Neither
        // panel of CB0 can require the current result to be retired.
        if (start + 64 < rows) {
            gather(start + 64);
        }
        cb_wait_front(16, 8);
        for (uint32_t i = 0; i < 64; ++i) {
            noc_async_write(get_read_ptr(16) + i * 256, partial.get_noc_addr(start + i) + worker * 256, 256);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 8);
        publish_panel(6, 1 + start / 64);
    }
}

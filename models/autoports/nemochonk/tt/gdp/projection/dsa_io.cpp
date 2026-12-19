// SPDX-License-Identifier: Apache-2.0
#include "sync.hpp"

// Each DSA projection has a dedicated program. The first reads from
// LayerNorm and the second sends completed partial panels to TP4.
void kernel_main() {
    constexpr uint32_t pass = get_compile_time_arg_val(4);
    constexpr uint32_t kt = pass ? get_compile_time_arg_val(1) : 96;
    constexpr uint32_t cols = pass ? get_compile_time_arg_val(3) : get_compile_time_arg_val(2);
#ifdef DSA_SHARED_STRIPS
    static_assert(!pass && kt == 96);
    [[maybe_unused]] constexpr uint32_t sync = 8;
#elif defined(NEMO_L1_X)
    static_assert(!pass && kt == 96);
    constexpr uint32_t activation = 52, sync = 7 + 32;
    const bool local = get_arg_val<uint32_t>(6);
#else
    constexpr uint32_t activation = 0, sync = 6;
#endif
    constexpr auto args = TensorAccessorArgs<9>();
    [[maybe_unused]] const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + pass * 2), kt * 64);
    const auto dst =
        TensorAccessor(args, get_arg_val<uint32_t>(3 + pass * 2), pass ? 6144 : get_compile_time_arg_val(8) * 2);
    const uint32_t worker = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t panel = m * 32;
#ifdef DSA_PAIRED_UP
    constexpr uint32_t stride = 2 * panel;
    const uint32_t initial = get_arg_val<uint32_t>(4) * panel;
    const uint32_t workers = get_arg_val<uint32_t>(5);
#else
#ifdef DSA_NORM24
    // The 24 LayerNorm producers use a different row stride from
    // the 32 wide entry helpers. Both reside in local CB52 rings.
    const uint32_t workers = get_arg_val<uint32_t>(6) == 24 ? 24 : 32;
#endif
    constexpr uint32_t initial = 0, stride = panel;
#endif
#ifdef DSA_SHARED_STRIPS
    // One producer per 32-row half, alternating two CB2 slots.
    // All readers and producers use the same CB2 base.
    constexpr uint32_t strip = 96 * 2048;
    const auto xy0 = get_arg_val<uint32_t>(6);
    const auto xy1 = get_arg_val<uint32_t>(7);
    auto load_panel = [&](uint32_t p) {
        cb_reserve_back(2, 2 * kt);
        const auto out = get_write_ptr(2);
        const auto src = out + (p % 2) * strip;
        const auto left = get_noc_addr(xy0 >> 16, xy0 & 65535, src);
        const auto right = get_noc_addr(xy1 >> 16, xy1 & 65535, src);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), p + 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), p + 1);
        for (uint32_t j = 0; j < strip; j += 16384) {
            noc_async_read(left + j, out + j, 16384);
            noc_async_read(right + j, out + strip + j, 16384);
        }
        noc_async_read_barrier();
        cb_push_back(2, 2 * kt);
        noc_semaphore_inc(get_noc_addr(xy0 >> 16, xy0 & 65535, get_semaphore(3)), 1);
        noc_semaphore_inc(get_noc_addr(xy1 >> 16, xy1 & 65535, get_semaphore(3)), 1);
        noc_async_atomic_barrier();
    };
#else
    auto load_rows = [&](uint32_t begin) {
        if constexpr (!pass) {
            if (!(begin % 64)) {
                await_panel(sync, 1 + begin / 64);
            }
        }
        cb_reserve_back(activation, kt);
#ifdef DSA_DIAGNOSTIC_ROWS
        // Only the first 32-row slot has valid input. No published
        // activation in this diagnostic is used for correctness.
        static_assert(m == 2);
        if (begin) {
            cb_push_back(activation, kt);
            return;
        }
#endif
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t t = (worker + j) % 32;
            const uint32_t row = begin + t;
            if (row < rows) {
                uint64_t address;
#ifdef NEMO_L1_X
                if (local) {
#if defined(DSA_PAIRED_UP) || defined(DSA_NORM24)
                    const uint32_t xy = get_arg_val<uint32_t>(7 + row % workers);
                    const uint32_t index = row / workers;
#else
                    const uint32_t xy = get_arg_val<uint32_t>(7 + t);
                    const uint32_t index = row / 32;
#endif
                    address = get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(activation) + index * 6144);
                } else
#endif
                {
                    address = src.get_noc_addr(row);
                }
                noc_async_read(address, get_write_ptr(activation) + t * kt * 64, kt * 64);
            }
        }
        noc_async_read_barrier();
        cb_push_back(activation, kt);
    };
#ifdef DSA_PREFETCH
    // Reuse the single 32-row ring as soon as the last tilize is done.
    load_rows(initial);
#endif
#endif
    for (uint32_t start = initial; start < rows; start += stride) {
#ifdef DSA_SHARED_STRIPS
        load_panel(start / panel);
#elif defined(DSA_PREFETCH)
        for (uint32_t i = 1; i < m; ++i) {
            load_rows(start + i * 32);
        }
        if (start + stride < rows) {
            load_rows(start + stride);
        }
#else
        for (uint32_t i = 0; i < m; ++i) {
            load_rows(start + i * 32);
        }
#endif
        cb_wait_front(16, m * cols);
        for (uint32_t t = 0; t < panel && start + t < rows; ++t) {
            noc_async_write(
                get_read_ptr(16) + t * cols * 64, dst.get_noc_addr(start + t) + worker * cols * 64, cols * 64);
        }
        noc_async_write_barrier();
        cb_pop_front(16, m * cols);
        if constexpr (pass) {
            for (uint32_t i = 0; i < m / 2; ++i) {
                publish_panel(sync, 1 + start / 64 + i);
            }
        }
    }
}

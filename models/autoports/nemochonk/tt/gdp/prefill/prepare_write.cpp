// SPDX-License-Identifier: Apache-2.0
#include "prompt.hpp"
#include "../markers.hpp"

// The scan credits each 13-tile destination before the producer can write to it.
void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    uint32_t first = get_arg_val<uint32_t>(1), blocks = get_arg_val<uint32_t>(2);
    uint32_t x = get_arg_val<uint32_t>(3), y = get_arg_val<uint32_t>(4);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    Markers stamps;
    for (uint32_t i = first; i < blocks; i += groups) {
#ifdef NEMO_REUSE_TAIL
        // At token 7, the prefix covers every active time. Rows 28..31
        // therefore contain the exact source-to-end and prefix-to-end
        // factors. Repeat row 31 using face offsets 47 and 63.
        cb_wait_front(57, 2);
        cb_reserve_back(58, 2);
        const uint32_t src = get_read_ptr(57), dst = get_write_ptr(58);
        noc_async_read_one_packet_set_state(get_noc_addr(src), 64);
        for (uint32_t t = 0; t < 2; ++t) {
            for (uint32_t row = 0; row < 64; ++row) {
                const uint32_t source = src + 4096 * t + 64 * (47 + (row & 16));
                noc_async_read_one_packet_with_state(source, dst + 4096 * t + 64 * row);
            }
        }
        noc_async_read_barrier();
        cb_pop_front(57, 2);
        cb_push_back(58, 2);
#endif
        cb_wait_front(22, 13);
        stamps.mark(i == first ? 7 : i == first + groups ? 15 : 23);
        if (i == 0 && get_arg_val<uint32_t>(6) != 0) {
            constexpr auto args = TensorAccessorArgs<1>();
            auto debug = TensorAccessor(args, get_arg_val<uint32_t>(6), 4096);
            for (uint32_t t = 0; t < 13; ++t) {
                noc_async_write(
                    get_read_ptr(22) + t * 4096, debug.get_noc_addr(get_arg_val<uint32_t>(5) * 13 + t), 4096);
            }
            noc_async_write_barrier();
        }
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
#ifdef NEMO_DIRECT_CACHE
        // On the scanner, CB20 follows the local-gate ring (CB52).
        // CB56 is the first allocation here, sharing CB52's base.
#ifdef NEMO_GDP_WIDE_GATE
        const uint32_t target = get_write_ptr(56) + 48 * 4096;
#else
        const uint32_t target = get_write_ptr(56) + 48 * 2048;
#endif
#else
        const uint32_t target = get_write_ptr(20);
#endif
#ifdef NEMO_PIPELINE_SCAN
        const uint32_t slot = i % 3, signal = scan_signal(i);
#else
        const uint32_t slot = i % 2, signal = 4;
#endif
        auto remote = get_noc_addr(x, y, target + slot * 13 * 4096);
        noc_async_write(get_read_ptr(22), remote, 13 * 4096);
        noc_async_write_barrier();
        cb_pop_front(22, 13);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(signal)), 1);
        noc_async_atomic_barrier();
    }
#ifdef NEMO_PROFILE
    constexpr auto tape = TensorAccessorArgs<1>();
    stamps.write(tape, Markers::prep_page + first * 6 + get_arg_val<uint32_t>(5));
#endif
}

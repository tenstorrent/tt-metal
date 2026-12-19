// SPDX-License-Identifier: Apache-2.0
// Rotated B1 GDP projection. The beta/decay column arrives early on
// six workers. Release the recurrence's scalar path immediately.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t up = get_compile_time_arg_val(0);
    constexpr uint32_t down = get_compile_time_arg_val(1);
    constexpr uint32_t down_k = get_compile_time_arg_val(2);
    const uint32_t x = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t peer = get_arg_val<uint32_t>(7);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t input = pass ? 2 : 0;
        uint32_t output = pass ? 17 : 16;
        uint32_t k = pass ? down_k : 96;
#if defined(NEMO_SPLIT_VALUE) || defined(NEMO_REBALANCE)
        // The auxiliary worker owns the last two rotated input columns.
        // Its output-projection stripe remains with the original worker.
        if (pass && !get_arg_val<uint32_t>(9)) {
            noc_semaphore_wait(ready, 2);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
            return;
        }
        uint32_t cols = pass ? down : get_arg_val<uint32_t>(8);
#else
        uint32_t cols = pass ? down : up;
#endif
        auto src = get_noc_addr(x, y, get_arg_val<uint32_t>(2 + 2 * pass));
        auto dst = get_noc_addr(x, y, get_arg_val<uint32_t>(3 + 2 * pass));
        cb_reserve_back(input, k);
        noc_semaphore_wait(ready, pass + 1);
#if defined(NEMO_GDP_INPUT) && defined(NEMO_GDP_WIDE_GATE)
        noc_async_read(src, get_write_ptr(input), k * 128);
#elif defined(NEMO_GDP_INPUT)
        noc_async_read(src, get_write_ptr(input), k * (pass ? 64 : 128));
#elif defined(NEMO_GDP_WIDE_GATE)
        noc_async_read(src, get_write_ptr(input), k * (pass ? 128 : 64));
#else
        noc_async_read(src, get_write_ptr(input), k * 64);
#endif
#if NEMO_PROJECTION_RELEASE == 1 || NEMO_PROJECTION_RELEASE == 2 || NEMO_PROJECTION_RELEASE == 4
        // Each first reader wakes three peers during its own input read.
        // Its phase word cannot change before all W1 outputs are sent.
        if ((pass || NEMO_PROJECTION_RELEASE != 1) && get_arg_val<uint32_t>(15)) {
            for (uint32_t j = 15; j < 18; ++j) {
                const auto xy = get_arg_val<uint32_t>(j);
                const auto addr = get_semaphore(1);
                const auto dest = get_noc_addr(xy >> 16, xy & 65535, addr);
#if NEMO_PROJECTION_RELEASE == 4
                noc_async_write_one_packet(addr, dest, 4);
#else
                noc_semaphore_inc(dest, 1);
#endif
            }
        }
#endif
        noc_async_read_barrier();
        cb_push_back(input, k);
#if defined(NEMO_SPLIT_VALUE) || defined(NEMO_REBALANCE)
        if (!pass) {
            for (uint32_t i = 0; i < cols; ++i) {
                cb_wait_front(output, i + 1);
                uint32_t col = (first + i) % up;
#ifdef NEMO_REBALANCE
                col = get_arg_val<uint32_t>(11 + col);
#endif
                noc_async_write_one_packet(get_read_ptr(output) + 64 * i, dst + 64 * col, 64);
#ifdef NEMO_EARLY_QK
                static_assert(up == 5);
                // Replicas from the last bank can contribute to several heads.
                const uint32_t target = get_arg_val<uint32_t>(16 + i);
                if (target) {
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(target >> 16, target & 65535, get_semaphore(7)), 1);
                }
#endif
                if (!i && peer) {
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(peer >> 16, peer & 65535, get_semaphore(5)), 1);
                }
            }
#else
        if (!pass && peer) {
            cb_wait_front(output, 1);
            noc_async_write_one_packet(get_read_ptr(output), dst + first * 64, 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(peer >> 16, peer & 65535, get_semaphore(5)), 1);
#if NEMO_HEAD_NOTIFY == 2
            const auto partial = get_arg_val<uint32_t>(11);
            if (partial) {
                const auto count = get_arg_val<uint32_t>(12);
                for (uint32_t i = 1; i < cols; ++i) {
                    cb_wait_front(output, i + 1);
                    const auto tile = (first + i) % up;
                    noc_async_write_one_packet(get_read_ptr(output) + 64 * i, dst + 64 * tile, 64);
                    if (i + 1 == count) {
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(partial >> 16, partial & 65535, get_semaphore(3)), 1);
                    }
                }
            } else
#endif
            {
                cb_wait_front(output, cols);
                uint32_t after = cols - 1 - first;
                if (after) {
                    noc_async_write_one_packet(get_read_ptr(output) + 64, dst + (first + 1) * 64, after * 64);
                }
                if (first) {
                    noc_async_write_one_packet(get_read_ptr(output) + (1 + after) * 64, dst, first * 64);
                }
            }
#endif
        } else {
            cb_wait_front(output, cols);
            noc_async_write_one_packet(get_read_ptr(output), dst, cols * 64);
        }
        noc_async_write_barrier();
#ifdef NEMO_HEAD_NOTIFY
        if (!pass) {
            for (uint32_t i = 13; i < 15; ++i) {
                const auto head = get_arg_val<uint32_t>(i);
                if (head) {
                    noc_semaphore_inc(get_noc_addr(head >> 16, head & 65535, get_semaphore(3)), 1);
                }
            }
        }
#endif
#ifdef NEMO_BANK_TIMER
        if (!pass) {
            const uint32_t stamp = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
            constexpr uint32_t index = 10;
            noc_inline_dw_write(get_noc_addr(x, y, get_arg_val<uint32_t>(index)), stamp);
            noc_async_write_barrier();
        }
#endif
        cb_pop_front(output, cols);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(pass ? 0 : 2)), 1);
        noc_async_atomic_barrier();
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "../tt/decoder/fold.hpp"
#include "../tt/attention/clock.hpp"
void kernel_main() {
#if defined(TRISC_PACK) && defined(__riscv_vector)
    DataflowBuffer log(29);
    log.reserve_back(1);
    auto ticks = reinterpret_cast<volatile uint32_t*>(log.get_write_ptr() << 4);
    auto* first = reinterpret_cast<uint16_t*>(DataflowBuffer(0).get_write_ptr() << 4);
    auto* landing = reinterpret_cast<uint16_t*>(DataflowBuffer(2).get_write_ptr() << 4);
    auto timer = []() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    ticks[0] = __riscv_vsetvlmax_e8m1();
    for (unsigned rep = 0; rep < 9; ++rep) {
        for (unsigned n = 0; n < 4608; ++n) {
            landing[n] = n + 1 + 5000 * rep;
        }
        asm volatile("" ::: "memory");
        const uint32_t t = timer();
        ink::local::expand(first, landing);
        asm volatile("" ::: "memory");
        ticks[1 + rep] = timer() - t;
        unsigned wrong = 0;
        for (unsigned tile = 0; tile < 72; ++tile) {
            for (unsigned face = 0; face < 4; ++face) {
                const unsigned start = tile / 3 * 192 + tile % 3 * 32 + face / 2 * 96 + face % 2 * 16;
                for (unsigned lane = 0; lane < 8; ++lane) {
                    auto* result = (lane < 4 ? first : landing) + tile * 1024 + face * 256 + lane % 4 * 16;
                    for (unsigned i = 0; i < 16; ++i) {
                        const uint16_t value = (i % 8 == lane ? start + i + 1 + 5000 * rep : 0);
                        wrong += result[i] != value;
                    }
                }
            }
        }
        ticks[16 + rep] = wrong;
    }
    ticks[25] = 9 * 72 * 4 * 8 * 16;
    log.push_back(1);
#endif
}
#else
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    DataflowBuffer log(29);
    log.wait_front(1);
    constexpr auto timing = TensorAccessorArgs<0>();
    constexpr auto counts = TensorAccessorArgs<timing.next_compile_time_args_offset()>();
    const auto dst = TensorAccessor(timing, get_arg_val<uint32_t>(0));
    const auto results = TensorAccessor(counts, get_arg_val<uint32_t>(1));
    noc_async_write(log.get_read_ptr(), dst.get_noc_addr(0), 64);
    noc_async_write(log.get_read_ptr() + 64, results.get_noc_addr(0), 64);
    noc_async_write_barrier();
    log.pop_front(1);
}
#endif

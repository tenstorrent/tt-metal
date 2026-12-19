// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"

void kernel_main() {
    using namespace pf;
    using namespace pf::resident;
    const auto lane = get_arg_val<uint32_t>(0);
    const auto out = TensorAccessor(ya, get_arg_val<uint32_t>(3), PACKET);
    const auto begin = get_arg_val<uint32_t>(1) * (LANES + SAMPLE_PAGES);
    if constexpr (ROUTE) {
        noc_semaphore_wait(ptr(get_semaphore(REGISTER_SLOT)), LANES);
    }
    for (uint32_t round = 0; round < ROUNDS; ++round) {
        if constexpr (ROUTE) {
            if (round >= SLOTS) {
                noc_semaphore_wait(ptr(get_semaphore(FREE_SLOT + round % SLOTS)), signal(round - SLOTS));
            }
        }
        for (uint32_t first = 0; first < LANES; first += 4) {
            cb_wait_front(LOGITS, 4);
            if constexpr (!ROUTE) {
                invalidate_l1_cache();
            }
            for (uint32_t j = 0; j < 4; ++j) {
                const auto dst = target(lane, first + j);
#ifdef NEMO_PROBE_PACKET
                static_assert(!ROUTE && PACKET <= 2048);
                const auto page = get_read_ptr(LOGITS) + j * 2048;
#else
                const auto page = get_read_ptr(LOGITS) + j * 4096;
#endif
                if constexpr (ROUTE) {
                    const auto offset = get_write_ptr(INBOX) + box(round) + lane * PACKET;
                    noc_async_write(page, remote(dst, offset), PACKET);
                } else {
                    sample(round, dst, page);
                    if (round + 1 == ROUNDS) {
                        noc_async_write(page, out.get_noc_addr(begin + dst), PACKET);
                    }
                }
            }
            if (ROUTE || round + 1 == ROUNDS) {
                noc_async_write_barrier();
            }
            cb_pop_front(LOGITS, 4);
        }
        if constexpr (ROUTE) {
            vote(READY_SLOT + round % SLOTS);
        }
    }
    if constexpr (ROUTE) {
        noc_semaphore_wait(ptr(get_semaphore(FREE_SLOT + (ROUNDS - 1) % SLOTS)), signal(ROUNDS - 1));
    } else {
        flush(begin, out);
    }
}

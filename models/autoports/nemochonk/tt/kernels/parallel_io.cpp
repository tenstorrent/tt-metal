// SPDX-License-Identifier: Apache-2.0
// One remote 1024-element slice of the B1 residual on a private core.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1);
    const auto residual = get_noc_addr(x, y, get_arg_val<uint32_t>(2));
    const auto ranks = get_noc_addr(x, y, get_arg_val<uint32_t>(3));
    const auto update = get_noc_addr(x, y, get_arg_val<uint32_t>(4));
    const auto out = get_noc_addr(x, y, get_arg_val<uint32_t>(5));
    constexpr uint32_t page = get_compile_time_arg_val(0);
    static_assert(page == 2048 || page == 4096);
    cb_reserve_back(3, 3);
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read_one_packet(residual + 3 * i * page, get_write_ptr(3) + i * page, page);
    }
    noc_async_read_barrier();
    cb_push_back(3, 3);
    cb_reserve_back(4, 4);
    const uint32_t signal = get_semaphore(2);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(signal), 1);
#ifdef NEMO_EXPERT_GAINS
    constexpr uint32_t stride = 8192;  // fourth page holds the latent contribution
#else
    constexpr uint32_t stride = 6144;
#endif
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read_one_packet(ranks + i * stride, get_write_ptr(4) + i * 2048, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(4, 4);
#ifdef NEMO_EXPERT_GAINS
    cb_reserve_back(16, 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)), 1);
    noc_async_read_one_packet(get_noc_addr(x, y, get_arg_val<uint32_t>(6)), get_write_ptr(16), 2048);
    noc_async_read_barrier();
    cb_push_back(16, 1);
#endif
    cb_wait_front(13, 1);
    noc_async_write_one_packet(get_read_ptr(13), update, 2048);
    cb_wait_front(12, 1);
    noc_async_write_one_packet(get_read_ptr(12), out, 4096);
    cb_wait_front(14, 1);
    noc_async_write_one_packet(get_read_ptr(14), out + 3 * 4096, 4096);
    cb_wait_front(15, 1);
    noc_async_write_one_packet(get_read_ptr(15), out + 6 * 4096, 4096);
    noc_async_write_barrier();
#ifdef NEMO_SUBSTEP
    // Only the timer needs a notification. The next program always
    // starts after all helpers complete their write barriers.
    noc_semaphore_inc(get_noc_addr(x, y, signal), 1);
    noc_async_atomic_barrier();
#endif
    cb_pop_front(13, 1);
    cb_pop_front(12, 1);
    cb_pop_front(14, 1);
    cb_pop_front(15, 1);
}

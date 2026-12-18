// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../markers.hpp"

// The scan pulls prepared chunks in sequence, alternating two 13-tile slots.
void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    uint32_t first = get_arg_val<uint32_t>(1), blocks = get_arg_val<uint32_t>(2);
    uint32_t x = get_arg_val<uint32_t>(3), y = get_arg_val<uint32_t>(4);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    Markers stamps;
    for (uint32_t i = first; i < blocks; i += groups) {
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
        auto remote = get_noc_addr(x, y, get_write_ptr(20) + (i % 2) * 13 * 4096);
        noc_async_write(get_read_ptr(22), remote, 13 * 4096);
        noc_async_write_barrier();
        cb_pop_front(22, 13);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(4)), 1);
        noc_async_atomic_barrier();
    }
#ifdef NEMO_PROFILE
    constexpr auto tape = TensorAccessorArgs<1>();
    stamps.write(tape, 320 + first * 6 + get_arg_val<uint32_t>(5));
#endif
}

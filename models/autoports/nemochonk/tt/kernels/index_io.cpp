// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t key = get_arg_val<uint32_t>(0);
    const uint32_t bx = get_arg_val<uint32_t>(1);
    const uint32_t by = get_arg_val<uint32_t>(2);
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t stride = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    auto params = TensorAccessor(args, get_arg_val<uint32_t>(5), 6144);
    cb_reserve_back(42, 3);
    cb_reserve_back(43, 3);
    noc_async_read(params.get_noc_addr(key * 2), get_write_ptr(42), 6144);
    noc_async_read(params.get_noc_addr(key * 2 + 1), get_write_ptr(43), 6144);
    cb_reserve_back(40, 1);
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(40));
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(40, 1);
    noc_async_read_barrier();
    cb_push_back(42, 3);
    cb_push_back(43, 3);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1 + key);
    for (uint32_t row = 0; row < batch; ++row) {
        // Q inputs and results share a local shard on each boundary row.
        // Projected keys are contiguous rows on the boundary leader.
        const uint32_t xy = get_arg_val<uint32_t>(12 + (key ? 0 : row));
        const uint32_t offset = key ? row * stride : 0;
        const auto src = get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(3) + offset);
        const auto dst = get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(4) + offset);
        cb_reserve_back(41, 3);
        const uint32_t bytes = key ? 256 : 6144;
        for (uint32_t i = 0; i < 6144; i += bytes) {
            noc_async_read(src, get_write_ptr(41) + i, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(41, 3);
        cb_wait_front(48, 3);
        noc_async_write(get_read_ptr(48), dst, bytes);
        noc_async_write_barrier();
        cb_pop_front(48, 3);
    }
    if (key) {
#ifdef NEMO_EARLY_INDEX
        constexpr uint32_t leader = NEMO_EARLY_INDEX;
        // Leave a distinct high bit for IK when its readers can start
        // ahead of the six IQ stripes (2 each) and the full W1 join (1).
#ifdef NEMO_INDEX_LEAD
        constexpr uint32_t value = 16;
#else
        constexpr uint32_t value = 2;
#endif
        noc_semaphore_inc(get_noc_addr(leader >> 16, leader & 65535, get_semaphore(3)), value);
#endif
        noc_semaphore_inc(get_noc_addr(bx, by, get_semaphore(2)), 2);
    } else {
        for (uint32_t i = 0; i < 6; ++i) {
            uint32_t xy = get_arg_val<uint32_t>(6 + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
        }
    }
    noc_async_atomic_barrier();
}

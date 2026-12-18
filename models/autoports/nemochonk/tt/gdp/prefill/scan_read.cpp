// SPDX-License-Identifier: Apache-2.0
#include "prompt.hpp"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    constexpr auto pa = TensorAccessorArgs<1>();
    constexpr auto sa = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const auto params = TensorAccessor(pa, get_arg_val<uint32_t>(0), 5984);
    const auto state = TensorAccessor(sa, get_arg_val<uint32_t>(1), 4096);
    uint32_t head = get_arg_val<uint32_t>(2);
    uint32_t chunks = get_arg_val<uint32_t>(3);
    const auto meta = read_prompt<41, 4>(head, chunks * 8);
    const uint32_t slot = meta.slot;
    const bool fresh = meta.fresh;
    cb_reserve_back(22, 8);
    cb_reserve_back(23, 8);
    cb_reserve_back(27, 2);
    cb_reserve_back(30, 1);
    uint32_t gamma = get_write_ptr(27), ones = get_write_ptr(30);
    for (uint32_t i = 0; i < 8; ++i) {
        uint32_t p = get_write_ptr(22) + i * 4096;
        if (fresh) {
            for (uint32_t j = 0; j < 4096; j += MEM_ZEROS_SIZE) {
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + j, MEM_ZEROS_SIZE);
            }
        } else {
            noc_async_read(state.get_noc_addr(slot * 8 + i), p, 4096);
        }
    }
    for (uint32_t i = 0; i < 2048; i += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ones + i, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    // DRAM and L1 offsets must match modulo 64 B. Stage all 64 values
    // in a spare scaler row before distributing 32-byte half rows locally.
    noc_async_read(params.get_noc_addr(head) + 2816 * 2, ones + 64, 128);
    noc_async_read_barrier();
    // Match the normalized gate's layout. Compact readouts occupy
    // every row, while the original layout uses one row in four.
#ifdef NEMO_BATCH_GATE
    for (uint32_t row = 0; row < 32; ++row) {
#else
    for (uint32_t n = 0; n < 8; ++n) {
        uint32_t row = n * 4 + 3;
#endif
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t dst = gamma + (i / 2) * 2048 + (i % 2) * 512 + (row / 16) * 1024 + (row % 16) * 32;
            noc_async_read(get_noc_addr(ones + 64 + i * 32), dst, 32);
        }
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ones + 64, 128);
    noc_async_read_barrier();
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ones);
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t i = 0; i < 8; ++i) {
            s[f * 128 + i] = 0x3f803f80;
        }
    }
    cb_push_back(22, 8);
    cb_push_back(23, 8);
    cb_push_back(27, 2);
    cb_push_back(30, 1);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    for (uint32_t n = 0; n < chunks; ++n) {
        uint32_t xy = get_arg_val<uint32_t>(6 + n % groups);
        cb_reserve_back(20, 13);
        cb_reserve_back(21, 13);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(3)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
        cb_push_back(20, 13);
        cb_push_back(21, 13);
    }
}

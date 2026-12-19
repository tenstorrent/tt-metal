// SPDX-License-Identifier: Apache-2.0
#include "prompt_residual.hpp"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t mode = get_compile_time_arg_val(3);
    constexpr auto args = TensorAccessorArgs<4>();
    const auto src = TensorAccessor(args, get_arg_val<uint32_t>(0), 6144);
    const auto packed = get_arg_val<uint32_t>(1);
    cb_reserve_back(3, 9 * batch);
    if constexpr (mode == 3) {
        const auto res = get_arg_val<uint32_t>(2 + workers);
        for (uint32_t r = 0; r < batch; ++r) {
            const auto xy = get_arg_val<uint32_t>(4 + workers + r);
            noc_async_read(get_noc_addr(xy >> 16, xy & 65535, res), get_write_ptr(3) + 18432 * r, 18432);
        }
        noc_async_read_barrier();
    } else if constexpr (mode != 0) {
        const auto res = TensorAccessor(args, get_arg_val<uint32_t>(2 + workers), residual_bytes);
        uint32_t row = get_arg_val<uint32_t>(3 + workers);
        if constexpr (mode == 2) {
            const auto meta = TensorAccessor(args, row, 128);
            noc_async_read(meta.get_noc_addr(0), get_write_ptr(3), 128);
            noc_async_read_barrier();
            const auto count = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(3))[2];
            row = count > 0 ? count - 1 : 0;
        }
        for (uint32_t i = 0; i < 3; ++i) {
            noc_async_read(res.get_noc_addr(3 * row + i), get_write_ptr(3) + residual_bytes * i, residual_bytes);
        }
        noc_async_read_barrier();
    }
    cb_push_back(3, 9 * batch);
    cb_reserve_back(5, 3);
    noc_async_read(src.get_noc_addr(0), get_write_ptr(5), 6144);
    cb_reserve_back(6, 1);
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(5, 3);
    for (uint32_t r = 0; r < batch; ++r) {
        cb_wait_front(10, 3);
        if constexpr (batch > 1) {
            // Transpose the 16-value half-rows directly into two-face matmul tiles.
            const auto dst = get_noc_addr(packed + (r / rows) * 6144 * rows + (r % rows) * 32);
            for (uint32_t f = 0; f < 192; ++f) {
                noc_async_write(get_read_ptr(10) + 32 * f, dst + 32 * f * rows, 32);
            }
            noc_async_write_barrier();
        }
        cb_pop_front(10, 3);
    }
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(2 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
}

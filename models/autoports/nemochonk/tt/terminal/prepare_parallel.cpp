// SPDX-License-Identifier: Apache-2.0
#include "prompt_residual.hpp"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t faces = 192 / rows;
    static_assert(rows * faces == 192 && batch % rows == 0);
    constexpr auto args = TensorAccessorArgs<4>();
    const auto gamma = TensorAccessor(args, get_arg_val<uint32_t>(0), 6144);
    const auto packed = get_arg_val<uint32_t>(1);
    const auto residual = get_arg_val<uint32_t>(2);
    const auto owner = get_arg_val<uint32_t>(3);
    const auto row = get_arg_val<uint32_t>(4);
    const auto addr = [](uint32_t i, uint32_t a) {
        const auto xy = get_arg_val<uint32_t>(5 + i);
        return get_noc_addr(xy >> 16, xy & 65535, a);
    };

    cb_reserve_back(3, 9);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    if constexpr (get_compile_time_arg_val(3) == 4) {
        // Each helper owns one 128-row prompt, with an independent
        // final-row page containing the absolute one-past-end position.
        const auto metadata = TensorAccessor(args, owner, 128);
        const auto res = TensorAccessor(args, residual, residual_bytes);
        const auto dst = get_write_ptr(3);
        noc_async_read(metadata.get_noc_addr(0), dst, 128);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const auto end = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst)[2];
        for (uint32_t i = 0; i < 3; ++i) {
            noc_async_read(res.get_noc_addr(3 * (end - 1) + i), dst + residual_bytes * i, residual_bytes);
        }
    } else {
        noc_async_read(get_noc_addr(owner >> 16, owner & 65535, residual), get_write_ptr(3), 18432);
    }
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 9);
    cb_push_back(5, 3);

    // Distribute the same [group,192,rows,16] tiny-tile order over
    // independent 6144-byte stripes on these readout workers.
    cb_wait_front(10, 3);
    const auto base = get_write_ptr(12);
    const auto source = get_read_ptr(10);
    for (uint32_t stripe = 0; stripe < rows; ++stripe) {
        const auto dest = addr(row / rows * rows + stripe, base + row % rows * 32);
        for (uint32_t f = 0; f < faces; ++f) {
            noc_async_write(source + (stripe * faces + f) * 32, dest + f * rows * 32, 32);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(10, 3);
    const auto ready = get_semaphore(1);
    noc_semaphore_inc(addr(0, ready), 1);
    noc_async_atomic_barrier();
    if (row == 0) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready), batch);
        for (uint32_t i = 0; i < workers; ++i) {
            noc_semaphore_inc(addr(batch + i, ready), 1);
        }
        noc_async_atomic_barrier();
        // Mirror the normalized input in the original scratch for diagnostic
        // reads. Projection workers fetch the stripes in parallel.
        for (uint32_t i = 0; i < batch; ++i) {
            noc_async_read(addr(i, base), packed + i * 6144, 6144);
        }
        noc_async_read_barrier();
    }
}

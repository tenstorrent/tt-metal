// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "../mhc_post_norm.hpp"

void kernel_main() {
    using namespace mhcn;
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = get_compile_time_arg_val(1);
    constexpr auto fp = TensorAccessorArgs<2>();
    constexpr auto bf = TensorAccessorArgs<fp.next_compile_time_args_offset()>();
    constexpr auto stream_args = TensorAccessorArgs<bf.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(stream_args, get_arg_val<uint32_t>(0));
    const auto y = TensorAccessor(bf, get_arg_val<uint32_t>(1));
    const auto logits = TensorAccessor(fp, get_arg_val<uint32_t>(2));
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t b = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    const uint32_t start = b * block_width;
    auto peer = [](uint32_t index, uint32_t addr) {
        const uint32_t xy = get_arg_val<uint32_t>(6 + index);
        return get_noc_addr(xy >> 16, xy & 0xffff, addr);
    };
    const uint32_t stream_bytes = get_tile_size(updated);
    // updated is immutable after publication. Both this writer and the
    // matmul read the same pages, and neither advances the read pointer.
    for (uint32_t c = 0; c < count; ++c) {
        cb_wait_front(updated, n * (c + 1));
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write(
                get_read_ptr(updated) + stream_bytes * (n * c + i),
                x.get_noc_addr((row * n + i) * cols + start + c),
                stream_bytes);
        }
    }

    // Slot b belongs to this worker independently of arrival order. The
    // semaphores signal only after the corresponding data write barrier.
    cb_reserve_back(inverse, 1);
    cb_reserve_back(gathered, blocks);
    cb_wait_front(partial, 1);
    noc_async_write(get_read_ptr(partial), peer(0, get_write_ptr(gathered) + b * 4096), 4096);
    noc_async_write_barrier();
    noc_semaphore_inc(peer(0, get_semaphore(partials_ready)), 1);
    if (!b) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(partials_ready)), blocks);
        cb_push_back(gathered, blocks);
        cb_wait_front(broadcast, 1);
        for (uint32_t dest = 0; dest < blocks; ++dest) {
            noc_async_write(get_read_ptr(broadcast), peer(dest, get_write_ptr(inverse)), 4096);
        }
        noc_async_write_barrier();
        for (uint32_t dest = 0; dest < blocks; ++dest) {
            noc_semaphore_inc(peer(dest, get_semaphore(inverse_ready)), 1);
        }
        cb_wait_front(mixes, 1);
        noc_async_write(get_read_ptr(mixes), logits.get_noc_addr(row), 4096);
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(inverse_ready)), 1);
    cb_push_back(inverse, 1);
    cb_wait_front(normalized, count);
    for (uint32_t c = 0; c < count; ++c) {
        noc_async_write(get_read_ptr(normalized) + 2048 * c, y.get_noc_addr(row * cols + start + c), 2048);
    }
    noc_async_write_barrier();
}

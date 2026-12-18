// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t groups = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<3>();
#ifndef NEMO_SEGMENT_LOGITS
    const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(0), 4096);
#endif
#ifndef STRIPED_READOUT
    const auto x = get_arg_val<uint32_t>(1);
    const auto bx = get_arg_val<uint32_t>(2);
    const auto by = get_arg_val<uint32_t>(3);
#endif
    const auto first = get_arg_val<uint32_t>(4);
    cb_reserve_back(0, groups * 96);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
#ifdef STRIPED_READOUT
    const auto base = get_write_ptr(12);
    for (uint32_t i = 0; i < groups * rows; ++i) {
        const auto xy = get_arg_val<uint32_t>(5 + i);
        noc_async_read(get_noc_addr(xy >> 16, xy & 65535, base), get_write_ptr(0) + i * 6144, 6144);
    }
#else
    noc_async_read(get_noc_addr(bx, by, x), get_write_ptr(0), groups * rows * 6144);
#endif
    noc_async_read_barrier();
    cb_push_back(0, groups * 96);
    for (uint32_t i = 0; i < cols; ++i) {
        const auto tile = first + i;
        cb_wait_front(16, groups);
        const auto src = get_read_ptr(16);
        for (uint32_t r = 0; r < groups * rows; ++r) {
#ifdef NEMO_SEGMENT_LOGITS
            const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(5 + groups * rows + r), 4096);
            const auto page = dst.get_noc_addr(tile / 32) + (tile % 32) * 128;
#else
            const auto page = dst.get_noc_addr(r * 64 + tile / 32) + (tile % 32) * 128;
#endif
            if constexpr (rows == 1) {
                noc_async_write(src, page, 128);
            } else {
                const auto offset = ((r / rows) * 2 * rows + r % rows) * 64;
                noc_async_write(src + offset, page, 64);
                noc_async_write(src + offset + rows * 64, page + 64, 64);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(16, groups);
    }
}

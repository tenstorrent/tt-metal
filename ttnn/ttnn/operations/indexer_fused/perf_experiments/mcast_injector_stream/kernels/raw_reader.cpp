// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// SPLIT injector, read half (the sender core's other RISC): the channel's rounds from DRAM into the staging CB, one
// round in flight behind the one being waited for (transaction id per slot), pushed round by round to the multicast
// half.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

template <typename Acc>
FORCE_INLINE void read_class(
    const Acc& acc,
    uint32_t count,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_stride,
    uint32_t tile_bytes,
    uint32_t cb,
    uint32_t depth) {
    const uint32_t blk = rows * cols;
    const uint32_t slot = blk * tile_bytes;
    cb_reserve_back(cb, blk);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t c = 0; c <= count; ++c) {
        if (c < count) {
            const uint32_t pending = c > 0 ? 2 : 1;
            cb_reserve_back(cb, pending * blk);
            const uint32_t dst = base + (c % depth) * slot;
            noc_async_read_set_trid(1 + c % depth);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t kk = 0; kk < cols; ++kk) {
                    noc_async_read_tile(i * row_stride + c * cols + kk, acc, dst + (i * cols + kk) * tile_bytes);
                }
            }
        }
        if (c > 0) {
            noc_async_read_barrier_with_trid(1 + (c - 1) % depth);
            cb_push_back(cb, blk);
        }
    }
    noc_async_read_set_trid(0);
}

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr auto a0 = TensorAccessorArgs<15>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    const auto acc0 = TensorAccessor(a0, get_arg_val<uint32_t>(0), get_compile_time_arg_val(5));
    const auto acc1 = TensorAccessor(a1, get_arg_val<uint32_t>(1), get_compile_time_arg_val(12));
#define MCS_READ(K, ACC)                 \
    read_class(                          \
        ACC,                             \
        get_compile_time_arg_val(K + 0), \
        get_compile_time_arg_val(K + 1), \
        get_compile_time_arg_val(K + 2), \
        get_compile_time_arg_val(K + 3), \
        get_compile_time_arg_val(K + 4), \
        get_compile_time_arg_val(K + 5), \
        get_compile_time_arg_val(K + 6))
    MCS_READ(1, acc0);
    if constexpr (NC > 1) {
        MCS_READ(8, acc1);
    }
}

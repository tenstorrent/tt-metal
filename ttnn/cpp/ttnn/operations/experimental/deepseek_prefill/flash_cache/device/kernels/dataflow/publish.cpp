// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t capacity = get_compile_time_arg_val(0);
constexpr uint32_t ratio = get_compile_time_arg_val(1);
constexpr uint32_t bytes = get_compile_time_arg_val(2);
constexpr uint32_t layers = get_compile_time_arg_val(3);
constexpr uint32_t layer = get_compile_time_arg_val(4);
constexpr bool snapshot = get_compile_time_arg_val(5);
constexpr bool index_key = bytes == 192;
constexpr uint32_t rows = 32 / ratio;
constexpr uint32_t slots = get_compile_time_arg_val(6);
constexpr auto meta_args = TensorAccessorArgs<7>();
constexpr auto src_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
constexpr auto scale_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(1), index_key ? 128 : 1024);
    auto dst = TensorAccessor(dst_args, get_arg_val<uint32_t>(2), rows * bytes);
    auto scales = TensorAccessor(scale_args, get_arg_val<uint32_t>(3), 4);
    const uint32_t chip = get_arg_val<uint32_t>(4), worker = get_arg_val<uint32_t>(5);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    noc_async_read(meta.get_noc_addr(0), buf, 12);
    noc_async_read_barrier();
    const uint32_t slot = data[0], start = data[1], end = data[2] / 64 * 64;
    if (slot >= slots || start % 32 || start > capacity - 5120 || end > start + 5120) {
        return;
    }
    const uint32_t base = (slot * layers + layer) * (snapshot ? 4 : capacity / 1024);
    if constexpr (snapshot) {
        // Four 32-row pages in the decoder's modulo-128 order on every chip.
        for (uint32_t i = worker; i < 128; i += 32) {
            const uint32_t past = (end + 127 - i) % 128;
            if (past < end) {
                noc_async_read(src.get_noc_addr(slot * 5248 + (end - 1 - past) % 5248), buf, 1024);
                noc_async_read_barrier();
            } else {
                for (uint32_t j = 0; j < 256; ++j) {
                    data[j] = 0;
                }
            }
            noc_async_write(buf, dst.get_noc_addr(base + i / 32, (i % 32) * 1024), 1024);
            noc_async_write_barrier();
        }
    } else {
        // A request can straddle a stripe. Derive the owner from the
        // absolute token position, independent of the query chip.
        for (uint32_t p = start; p < end; p += 32) {
            if ((p / 160) % 32 != chip || worker >= rows) {
                continue;
            }
            const uint32_t page = base + p / 5120 * 5 + (p % 160) / 32;
            // Only the pair KV source contains the prefix. Terminal KV and all
            // keys start at the compute record's first row on every replay.
            const uint32_t first = (index_key || ratio == 1) ? start : 0;
            const uint32_t row = (p - first) / ratio + worker;
            if constexpr (index_key) {
                for (uint32_t j = 33; j < 48; ++j) {
                    data[j] = 0;
                }
                noc_async_read(src.get_noc_addr(row), buf, 128);
                noc_async_read(scales.get_noc_addr(row), buf + 128, 4);
            } else {
                noc_async_read(src.get_noc_addr(row), buf, 1024);
            }
            noc_async_read_barrier();
            noc_async_write(buf, dst.get_noc_addr(page, worker * bytes), bytes);
            noc_async_write_barrier();
        }
    }
}

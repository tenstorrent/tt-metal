// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "select_pairs.hpp"

constexpr uint32_t capacity = get_compile_time_arg_val(0);
constexpr uint32_t offset = get_compile_time_arg_val(1);
constexpr auto meta_args = TensorAccessorArgs<2>();
constexpr auto score_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto output_args = TensorAccessorArgs<score_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto score = TensorAccessor(score_args, get_arg_val<uint32_t>(1), (capacity + 5120) * 2);
    auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(2), 640 * 4);
    const uint32_t chip = get_arg_val<uint32_t>(3), worker = get_arg_val<uint32_t>(4);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t dest = buf + capacity * 2;
    auto* scores = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(buf);
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
    auto* bins = ids + 640;
    noc_async_read(meta.get_noc_addr(0), dest, 12);
    noc_async_read_barrier();
    const uint32_t slot = ids[0], start = ids[1], end = ids[2] / 64 * 64;
    for (uint32_t row = worker; row < 160; row += 32) {
        const uint32_t pos = start + chip * 160 + row;
        const uint32_t visible = pos < end && pos < capacity * 2 ? (pos + 1) / 2 : 0;
        if (visible > flash_history::limit) {
            noc_async_read(score.get_noc_addr(row), buf, ((visible + 31) & ~31u) * 2);
            noc_async_read_barrier();
        }
        flash_history::attention_indices(scores, ids, bins, visible, offset, slot, start, pos, end);
        noc_async_write(dest, output.get_noc_addr(row), 640 * 4);
        noc_async_write_barrier();
    }
}

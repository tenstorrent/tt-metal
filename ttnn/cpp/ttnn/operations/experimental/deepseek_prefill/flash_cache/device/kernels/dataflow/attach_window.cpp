// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "compose_indices.hpp"

constexpr uint32_t offset = get_compile_time_arg_val(0);
constexpr auto meta_args = TensorAccessorArgs<1>();
constexpr auto compact_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto output_args = TensorAccessorArgs<compact_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto compact = TensorAccessor(compact_args, get_arg_val<uint32_t>(1), 512 * 4);
    auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(2), 640 * 4);
    const uint32_t chip = get_arg_val<uint32_t>(3), worker = get_arg_val<uint32_t>(4);
    const uint32_t dest = (get_write_ptr(0) + 63) & ~63u;
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
    auto* pages = ids + 640;
    noc_async_read(meta.get_noc_addr(0), dest, 12);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t slot = ids[0], start = ids[1], end = ids[2] / 64 * 64;
    for (uint32_t row = worker; row < 160; row += 32) {
        noc_async_read(compact.get_noc_addr(row), reinterpret_cast<uint32_t>(pages), 512 * 4);
        const uint32_t pos = start + chip * 160 + row;
        const uint32_t count = flash_history::window_prefix(ids, slot, start, pos, end);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 512; ++i) {
            const uint32_t page = pages[i];
            ids[count + i] = page == flash_history::invalid ? page : offset + page;
        }
        for (uint32_t i = count + 512; i < 640; ++i) {
            ids[i] = flash_history::invalid;
        }
        noc_async_write(dest, output.get_noc_addr(row), 640 * 4);
        noc_async_write_barrier();
    }
}

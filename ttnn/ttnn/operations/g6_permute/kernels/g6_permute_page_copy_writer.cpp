// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute generic regime page_copy, writer: store_pages.
// The core's output pages are contiguous: block k writes pages [start + k * pages_per_block, ...).
// Raw dataflow: no kernel_lib helper writes CB slots to consecutive TensorAccessor pages.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_generic_common.hpp"

using namespace g6_permute_generic;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t pages_per_block = get_compile_time_arg_val(1);
constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
constexpr uint32_t slot_bytes = get_compile_time_arg_val(3);
constexpr uint32_t out_aligned_page_bytes = get_compile_time_arg_val(4);
constexpr auto output_args = TensorAccessorArgs<5>();

void kernel_main() {
    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    uint32_t page = get_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    const auto output = TensorAccessor(output_args, output_addr, out_aligned_page_bytes);

    while (remaining > 0) {
        const uint32_t n = min_u32(remaining, pages_per_block);
        cb_wait_front(cb_stage, 1);
        uint32_t slot = align64(get_read_ptr(cb_stage));
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write(slot, output.get_noc_addr(page), page_bytes);
            slot += slot_bytes;
            ++page;
        }
        // The slots are the writes' source: they must have left L1 before the reader refills them.
        noc_async_writes_flushed();
        cb_pop_front(cb_stage, 1);
        remaining -= n;
    }
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// g6_permute generic regime page_copy, reader: load_pages.
// Output page o (a stick of a ROW_MAJOR tensor whose last dim stays last, or a tile of a TILE tensor
// whose last two dims stay last) is input page p(o); the odometer walks p over the core's output range.
// One block = up to pages_per_block pages, one read barrier and one push.
// Raw dataflow: no kernel_lib helper reads permuted page ids into a CB.

#include "api/dataflow/dataflow_api.h"
#include "g6_permute_generic_common.hpp"

using namespace g6_permute_generic;

constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
constexpr uint32_t pages_per_block = get_compile_time_arg_val(1);
constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
constexpr uint32_t slot_bytes = get_compile_time_arg_val(3);
constexpr uint32_t in_aligned_page_bytes = get_compile_time_arg_val(4);
constexpr auto input_args = TensorAccessorArgs<5>();

void kernel_main() {
    const uint32_t input_addr = get_common_arg_val<uint32_t>(0);
    uint32_t remaining = get_arg_val<uint32_t>(1);
    Odometer odo;
    odo.load();
    const auto input = TensorAccessor(input_args, input_addr, in_aligned_page_bytes);

    while (remaining > 0) {
        const uint32_t n = min_u32(remaining, pages_per_block);
        cb_reserve_back(cb_stage, 1);
        uint32_t slot = align64(get_write_ptr(cb_stage));
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read(input.get_noc_addr(odo.acc[0]), slot, page_bytes);
            slot += slot_bytes;
            odo.advance();
        }
        noc_async_read_barrier();
        cb_push_back(cb_stage, 1);
        remaining -= n;
    }
}

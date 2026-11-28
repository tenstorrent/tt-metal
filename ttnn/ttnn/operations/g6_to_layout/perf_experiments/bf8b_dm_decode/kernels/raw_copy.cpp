// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Test helper (bf8b_dm_decode exactness): copies N pages of `page_bytes` raw bytes from one tensor to another,
// so a bfloat8_b tensor can hold arbitrary exponent / datum bytes (the host packer never emits most of them).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t pages = get_arg_val<uint32_t>(2);
    const auto src = TensorAccessor(src_args, src_addr, page_bytes);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    const uint32_t l1 = get_write_ptr(cb);
    for (uint32_t p = 0; p < pages; ++p) {
        noc_async_read(src.get_noc_addr(p), l1, page_bytes);
        noc_async_read_barrier();
        noc_async_write(l1, dst.get_noc_addr(p), page_bytes);
        noc_async_write_barrier();
    }
}

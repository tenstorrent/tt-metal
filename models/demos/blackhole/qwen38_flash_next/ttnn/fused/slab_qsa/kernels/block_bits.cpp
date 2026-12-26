// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Block selection: a row's selected block ids (UINT32, 0xFFFFFFFF = none) as one bit per compressed block.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t ids_addr = get_arg_val<uint32_t>(0), bits_addr = get_arg_val<uint32_t>(1),
                   first = get_arg_val<uint32_t>(2), count = get_arg_val<uint32_t>(3);
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k"), words = get_named_compile_time_arg_val("words"),
                       cb = 0;
    constexpr auto ids_args = TensorAccessorArgs<0>();
    constexpr auto bits_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto bits = TensorAccessor(bits_args, bits_addr);
    const uint32_t ids_l1 = (get_write_ptr(cb) + 63) & ~63u, bits_l1 = ids_l1 + ((top_k * 4 + 63) & ~63u);
    auto* id = reinterpret_cast<tt_l1_ptr uint32_t*>(ids_l1);
    auto* word = reinterpret_cast<tt_l1_ptr uint32_t*>(bits_l1);
    for (uint32_t r = first; r < first + count; ++r) {
        noc_async_read(ids.get_noc_addr(r), ids_l1, top_k * 4);
        for (uint32_t i = 0; i < words; ++i) {
            word[i] = 0;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < top_k; ++i) {
            const uint32_t block = id[i];
            if (block != 0xFFFFFFFFu) {
                word[block >> 5] |= 1u << (block & 31);
            }
        }
        noc_async_write(bits_l1, bits.get_noc_addr(r), words * 4);
        noc_async_write_barrier();
    }
    noc_async_write_barrier();
}

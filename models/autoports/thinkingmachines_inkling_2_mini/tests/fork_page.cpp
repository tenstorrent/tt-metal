// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

// One worker per hybrid group, one independent copy on every TP rank.
// Input page IDs and the entire destination set are pairwise disjoint.
template <typename Accessor>
inline void fork_pages(const Accessor& tensor, uint32_t stride, uint32_t batch, uint32_t bytes) {
    const Noc noc;
    DataflowBuffer scratch(0);
    const uint32_t page = get_arg_val<uint32_t>(4);
    for (uint32_t start = 0; start < stride; start += batch) {
        for (uint32_t i = 0; i < batch; ++i) {
            noc.async_read(tensor, scratch, bytes, {.page_id = page * stride + start + i}, {.offset_bytes = i * bytes});
        }
        noc.async_read_barrier();
        for (uint32_t user = 0; user < 16; ++user) {
            const uint32_t dest = get_arg_val<uint32_t>(5 + user);
            for (uint32_t i = 0; i < batch; ++i) {
                noc.async_write(
                    scratch, tensor, bytes, {.offset_bytes = i * bytes}, {.page_id = dest * stride + start + i});
            }
        }
        noc.async_write_barrier();
    }
}

void kernel_main() {
    constexpr auto raw = TensorAccessorArgs<0>();
    constexpr auto kv = TensorAccessorArgs<raw.next_compile_time_args_offset()>();
    constexpr auto a = TensorAccessorArgs<kv.next_compile_time_args_offset()>();
    constexpr auto m = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    fork_pages(TensorAccessor(raw, get_arg_val<uint32_t>(0)), 12, 12, get_arg_val<uint32_t>(21));
    fork_pages(TensorAccessor(kv, get_arg_val<uint32_t>(1)), get_arg_val<uint32_t>(22), 16, 2048);
    fork_pages(TensorAccessor(a, get_arg_val<uint32_t>(2)), 3, 3, 9216);
    fork_pages(TensorAccessor(m, get_arg_val<uint32_t>(3)), 3, 3, 9216);
}

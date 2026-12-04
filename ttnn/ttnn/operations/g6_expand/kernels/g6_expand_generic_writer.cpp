// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_expand generic writer (BRISC, NoC1) — regime RG of op_design.md (Refinement 4).
//
// Walks this core's output range [start, start + count) in the host-permuted order (expanded dims
// innermost; `ndims` dims of (extent, out_stride) in common RT args), so runs of `seg_len` pages
// share one built slot. Block by block, with the reader's block sequence over segments: await each
// slot of the block (the reader publishes them one by one), write it to every page of its segment
// inside the range (no barrier between writes); flush (the slots are reusable once the writes left
// L1), pop the block. One write barrier at the end.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t MAX_DIMS = 8;
}

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t block = get_compile_time_arg_val(3);  // segments per block
    constexpr uint32_t ndims = get_compile_time_arg_val(4);
    constexpr uint32_t seg_len = get_compile_time_arg_val(5);
    constexpr auto output_args = TensorAccessorArgs<6>();
    static_assert(ndims >= 1 && ndims <= MAX_DIMS, "unit dims");

    // Common RT args: [output_addr, (extent, out_stride) x ndims]
    uint32_t extent[MAX_DIMS];
    uint32_t stride[MAX_DIMS];
    for (uint32_t k = 0; k < ndims; ++k) {
        extent[k] = get_common_arg_val<uint32_t>(1 + 2 * k);
        stride[k] = get_common_arg_val<uint32_t>(2 + 2 * k);
    }

    const uint32_t output_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }
    const auto output_accessor = TensorAccessor(output_args, output_addr, out_page_bytes);

    uint32_t idx[MAX_DIMS];
    uint32_t page = 0;
    {
        uint32_t rem = start;
        for (int32_t k = ndims - 1; k >= 0; --k) {
            idx[k] = rem % extent[k];
            rem /= extent[k];
            page += idx[k] * stride[k];
        }
    }

    const uint32_t end = start + count;
    const uint32_t first_seg = start / seg_len;
    const uint32_t num_segs = (end - 1) / seg_len - first_seg + 1;
    uint32_t u = start;
    for (uint32_t done = 0; done < num_segs;) {
        const uint32_t n = (num_segs - done) < block ? (num_segs - done) : block;
        cb_wait_front(cb_pages, 1);
        const uint32_t base = get_read_ptr(cb_pages);
        for (uint32_t i = 0; i < n; ++i) {
            cb_wait_front(cb_pages, i + 1);  // the reader publishes slot by slot
            const uint32_t slot = base + i * slot_bytes;
            const uint32_t seg_end_full = (first_seg + done + i + 1) * seg_len;
            const uint32_t seg_end = seg_end_full < end ? seg_end_full : end;
            for (; u < seg_end; ++u) {
                noc_async_write(slot, output_accessor.get_noc_addr(page), out_page_bytes);
                for (int32_t k = ndims - 1; k >= 0; --k) {
                    page += stride[k];
                    if (++idx[k] < extent[k]) {
                        break;
                    }
                    page -= extent[k] * stride[k];
                    idx[k] = 0;
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_pages, n);
        done += n;
    }
    noc_async_write_barrier();
}

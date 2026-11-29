// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The local experts some dispatched token selected (tt/fused/expert_mask.py), one core.
//
// Reads the dispatch metadata (one page per dispatched token: its top_k expert ids, uint16) and this chip's first
// expert id, and writes one row of uint16 flags: flag e is 1 when some token selected expert base + e (the condition
// under which all_to_all_combine_untilize reads that expert's output), else 0, for e < width.
//
// Named compile-time args: cb_meta, cb_mask, tokens, top_k, meta_stride (bytes between two tokens' ids in cb_meta),
// experts (local experts), width (flags in the output row), base_bytes (bytes of the expert-base row).
// Compile-time args: TensorAccessorArgs of metadata, expert base, output, chained from 0.
// Runtime args: 0 metadata addr, 1 expert base addr, 2 output addr.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t metadata_addr = get_arg_val<uint32_t>(0);
    const uint32_t base_addr = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_meta = get_named_compile_time_arg_val("cb_meta");
    constexpr uint32_t cb_mask = get_named_compile_time_arg_val("cb_mask");
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t meta_stride = get_named_compile_time_arg_val("meta_stride");
    constexpr uint32_t experts = get_named_compile_time_arg_val("experts");
    constexpr uint32_t width = get_named_compile_time_arg_val("width");
    constexpr uint32_t base_bytes = get_named_compile_time_arg_val("base_bytes");  // read for the expert-base row
    static_assert(top_k * sizeof(uint16_t) <= meta_stride, "a token's ids must fit its scratch slot");
    static_assert(experts <= width, "a flag per local expert");
    constexpr auto metadata_args = TensorAccessorArgs<0>();
    constexpr auto base_args = TensorAccessorArgs<metadata_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();

    const auto metadata = TensorAccessor(metadata_args, metadata_addr);
    const auto base = TensorAccessor(base_args, base_addr);
    const auto out = TensorAccessor(out_args, out_addr);
    const Noc noc;
    DataflowBuffer meta(cb_meta);  // scratch, never pushed
    DataflowBuffer mask(cb_mask);  // scratch, never pushed
    meta.reserve_back(1);
    mask.reserve_back(1);

    for (uint32_t t = 0; t < tokens; ++t) {
        // Whole DRAM-aligned units into equally aligned scratch slots (see META_STRIDE in expert_mask.py).
        noc.async_read(metadata, meta, meta_stride, {.page_id = t}, {.offset_bytes = t * meta_stride});
    }
    noc.async_read(base, meta, base_bytes, {.page_id = 0}, {.offset_bytes = tokens * meta_stride});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const uint32_t scratch = meta.get_write_ptr();
    const uint32_t first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + tokens * meta_stride)[0];
    auto flags = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mask.get_write_ptr());
    for (uint32_t e = 0; e < width; ++e) {
        flags[e] = 0;
    }
    for (uint32_t t = 0; t < tokens; ++t) {
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + t * meta_stride);
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t local = static_cast<uint32_t>(ids[k]) - first;  // wraps for experts below this chip's
            if (local < experts) {
                flags[local] = 1;
            }
        }
    }
    noc.async_write(mask, out, width * sizeof(uint16_t), {.offset_bytes = 0}, {.page_id = 0});
    noc.async_write_barrier();
}

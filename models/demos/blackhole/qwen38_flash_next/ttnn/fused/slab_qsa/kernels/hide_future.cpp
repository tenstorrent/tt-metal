// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Block selection, causal cut: -inf over the score columns [complete blocks of the row, P / 4 + rows / 4) of this
// device's rows of the ROW_MAJOR scores, in place. Later columns are outside the top-k's valid length.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t position_addr = get_arg_val<uint32_t>(0), scores_addr = get_arg_val<uint32_t>(1),
                   base = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3), count = get_arg_val<uint32_t>(4);
    constexpr uint32_t rows = get_named_compile_time_arg_val("rows"), cb = 0, align = 64;
    constexpr auto position_args = TensorAccessorArgs<0>();
    constexpr auto scores_args = TensorAccessorArgs<position_args.next_compile_time_args_offset()>();
    const auto position = TensorAccessor(position_args, position_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const uint32_t l1 = (get_write_ptr(cb) + align - 1) & ~(align - 1), fill = l1 + 2 * align;
    noc_async_read(position.get_noc_addr(0), l1, 4);
    noc_async_read_barrier();
    const uint32_t p0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1), end = (p0 + rows) / 4;
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fill);
    for (uint32_t i = 0; i < rows / 8 + align / 4; ++i) {
        words[i] = 0xFF80FF80;
    }
    for (uint32_t r = first; r < first + count; ++r) {
        const uint32_t start = (p0 + base + r + 1) / 4;
        if (start >= end) {
            continue;
        }
        const uint32_t aligned = start * 2 & ~(align - 1), edge = l1 + align;
        noc_async_read(scores.get_noc_addr(r, aligned), edge, align);
        noc_async_read_barrier();
        auto* columns = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(edge);
        for (uint32_t c = start - aligned / 2; c < align / 2; ++c) {
            columns[c] = 0xFF80;
        }
        noc_async_write(edge, scores.get_noc_addr(r, aligned), align);
        const uint32_t next = aligned + align,
                       stop = (end * 2 + align - 1) & ~(align - 1);  // past `end` nothing is ranked
        if (stop > next) {
            noc_async_write(fill, scores.get_noc_addr(r, next), stop - next);
        }
        noc_async_write_barrier();
    }
    noc_async_write_barrier();
}

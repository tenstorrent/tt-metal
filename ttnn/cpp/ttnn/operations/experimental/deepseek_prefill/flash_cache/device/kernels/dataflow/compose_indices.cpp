// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "compose_indices.hpp"

constexpr uint32_t capacity = get_compile_time_arg_val(0);
constexpr uint32_t offset = get_compile_time_arg_val(1);
constexpr uint32_t k = get_compile_time_arg_val(2);
constexpr uint32_t ranks = k < flash_history::candidates ? k : flash_history::candidates;
constexpr uint32_t stride = get_compile_time_arg_val(3);
constexpr uint32_t output_width = get_compile_time_arg_val(4);
constexpr bool native_ties = get_compile_time_arg_val(5);
constexpr auto meta_args = TensorAccessorArgs<6>();
constexpr auto score_args = TensorAccessorArgs<meta_args.next_compile_time_args_offset()>();
constexpr auto rank_args = TensorAccessorArgs<score_args.next_compile_time_args_offset()>();
constexpr auto output_args = TensorAccessorArgs<rank_args.next_compile_time_args_offset()>();

void kernel_main() {
    auto meta = TensorAccessor(meta_args, get_arg_val<uint32_t>(0), 12);
    auto scores = TensorAccessor(score_args, get_arg_val<uint32_t>(1), capacity * 2);
    auto ranked = TensorAccessor(rank_args, get_arg_val<uint32_t>(2), k * sizeof(uint32_t));
    auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(3), output_width * 4);
    const uint32_t chip = get_arg_val<uint32_t>(4), worker = get_arg_val<uint32_t>(5);
    const uint32_t dest = (get_write_ptr(0) + 63) & ~63u;
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
    auto* candidates = ids + 640;
    auto* scratch = candidates + flash_history::candidates;
    auto* bins = scratch + flash_history::candidates;
    auto* block = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bins + 256);
    noc_async_read(meta.get_noc_addr(0), dest, 12);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t slot = ids[0], start = ids[1], end = ids[2] / 64 * 64;
    for (uint32_t row = worker; row < 160; row += 32) {
        const uint32_t pos = start + chip * 160 + row;
        const uint32_t visible = pos < end && pos < capacity * 2 ? (pos + 1) / 2 : 0;
        if (visible > flash_history::limit) {
            // A narrow rank page needs the score prefix to resolve its boundary tie.
            noc_async_read(ranked.get_noc_addr(row), reinterpret_cast<uint32_t>(candidates), ranks * sizeof(uint32_t));
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        uint32_t cached = flash_history::invalid;
        // Read only score blocks touched by the boundary search. A clipped
        // tie walks the prefix in consecutive blocks. The shared
        // BF16 comparator flushes both signs of subnormals to zero.
        auto score = [&](uint32_t index) -> uint32_t {
            if (index >= visible) {
                return flash_history::invalid;
            }
            const uint32_t begin = index & ~255u;
            if (begin != cached) {
                const uint32_t count = capacity - begin < 256 ? capacity - begin : 256;
                noc_async_read(scores.get_noc_addr(row, 2 * begin), reinterpret_cast<uint32_t>(block), count * 2);
                noc_async_read_barrier();
                invalidate_l1_cache();
                cached = begin;
            }
            const uint32_t bits = block[index - cached];
            return (bits & 0x7f80) == 0 ? 0 : bits;
        };
        if constexpr (output_width == flash_history::limit) {
            // Dispatch deduplicates absolute history rows before attaching the local window.
            flash_history::compose_pairs<0, ranks, native_ties>(candidates, ids, scratch, bins, visible, 0, score);
        } else {
            flash_history::attention_indices<stride, ranks, native_ties>(
                candidates, ids, scratch, bins, score, visible, offset, slot, start, pos, end);
        }
        noc_async_write(dest, output.get_noc_addr(row), output_width * 4);
        noc_async_write_barrier();
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "grad_segments.hpp"

constexpr uint32_t cb_grad = tt::CBIndex::c_0;
constexpr uint32_t cb_sums = tt::CBIndex::c_1;
constexpr uint32_t cb_coef = tt::CBIndex::c_5;

constexpr auto sums_args = TensorAccessorArgs<0>();
constexpr auto grad_args = TensorAccessorArgs<sums_args.next_compile_time_args_offset()>();

using clip_layout::kPartialSlotBytes;
using clip_layout::kPartialsPerSumTile;
constexpr uint32_t kSlotWords = kPartialSlotBytes / sizeof(uint32_t);
static_assert(kPartialsPerSumTile * kSlotWords == tt::constants::TILE_HW);

// Each partial sum sits at element 0 of its tile. Its first kPartialSlotBytes bytes (one DRAM read) go to the next
// slot of an fp32 tile in cb_sums, kPartialsPerSumTile slots per tile, and everything else in that tile is zeroed so
// that it adds nothing. Unless compute then finds nothing to clip, the reader streams this core's gradient tiles to it.
void kernel_main() {
    uint32_t arg = 0;
    const uint32_t num_sum_tensors = get_arg_val<uint32_t>(arg++);
    const uint32_t sum_tile_bytes = get_tile_size(cb_sums);
    const Noc noc;

    uint32_t slot = 0U;
    uint32_t sum_tile_addr = 0U;
    auto push_sum_tile = [&]() {
        noc_async_read_barrier();
        // Words 1.. of each used slot came with the partial; the unused slots are zeroed with one NoC fill.
        auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sum_tile_addr);
        for (uint32_t s = 0; s < slot; ++s) {
            for (uint32_t w = 1U; w < kSlotWords; ++w) {
                words[s * kSlotWords + w] = 0U;
            }
        }
        fill_zeros_async(noc, cb_sums, (kPartialsPerSumTile - slot) * kPartialSlotBytes, slot * kPartialSlotBytes);
        noc.write_zeros_l1_barrier();
        cb_push_back(cb_sums, onetile);
        slot = 0U;
    };
    for (uint32_t i = 0; i < num_sum_tensors; ++i) {
        const uint32_t address = get_arg_val<uint32_t>(arg++);
        const uint32_t num_partials = get_arg_val<uint32_t>(arg++);
        const auto sums = TensorAccessor(sums_args, address, sum_tile_bytes);
        for (uint32_t page = 0; page < num_partials; ++page) {
            if (slot == 0U) {
                cb_reserve_back(cb_sums, onetile);
                sum_tile_addr = get_write_ptr(cb_sums);
            }
            noc_async_read(sums.get_noc_addr(page), sum_tile_addr + slot * kPartialSlotBytes, kPartialSlotBytes);
            if (++slot == kPartialsPerSumTile) {
                push_sum_tile();
            }
        }
    }
    if (slot > 0U) {
        push_sum_tile();
    }

    if (coefficient_is_one(cb_coef)) {
        return;
    }
    read_grad_blocks</* ZeroPadding */ false>(arg, cb_grad, grad_args);
}

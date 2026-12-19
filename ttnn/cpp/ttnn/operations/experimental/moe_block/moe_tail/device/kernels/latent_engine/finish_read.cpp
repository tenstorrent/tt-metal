// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fetch the shared-expert tiles and publish each column after both K halves arrive.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/finish_common.hpp"

constexpr auto tensor_args = TensorAccessorArgs<0>();
constexpr uint32_t stride = get_named_compile_time_arg_val(moe_tail_named_args::kSharedExpertBlockStrideBytes);

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    const uint32_t base = moe_block_args::arg(0);
    const uint32_t pair = moe_block_args::arg(1);

    for (uint32_t block = 0; block < row_blocks; ++block) {
        const auto tensor = TensorAccessor(tensor_args, base + block * stride, tile_bytes);
        for (uint32_t step = 0; step < max_steps; ++step) {
            const uint32_t row = output_row(step, pair, 2) * output_tiles;
            for (uint32_t group = 0; group < moe_tail_finish::groups; ++group) {
                const uint32_t first = row + (group ? second_tile : 0);
                // Each group occupies two three-page slots, including the
                // unused last page of a five-tile group. Publish them together.
                cb_reserve_back(CB_SHARED_EXPERT, moe_tail_finish::partials);
                const auto offset = get_write_ptr(CB_SHARED_EXPERT);
                for (uint32_t j = 0; j < (moe_tail_finish::partials - group); ++j) {
                    noc_async_read(tensor.get_noc_addr(first + j), offset + j * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(CB_SHARED_EXPERT, moe_tail_finish::partials);
                // Once all slots are occupied, a reservation proves compute
                // has popped this slot. Grant both halves permission to reuse it.
                cb_reserve_back(CB_EXCHANGE_RECEIVE, moe_tail_finish::group_pages);
                if (block) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const auto dest = moe_block_args::arg(2 + num_chunks + 2 * group + half);
                        noc_semaphore_inc(get_noc_addr(dest & 65535, dest >> 16, get_semaphore(FINISH_CREDIT_SEM)), 1);
                    }
                }
                const auto ready = block * max_steps + step + 1;
                noc_semaphore_wait_min(semaphore(2 * group), ready);
                noc_semaphore_wait_min(semaphore(2 * group + 1), ready);
                cb_push_back(CB_EXCHANGE_RECEIVE, moe_tail_finish::group_pages);
            }
        }
    }
    noc_async_atomic_barrier();
}

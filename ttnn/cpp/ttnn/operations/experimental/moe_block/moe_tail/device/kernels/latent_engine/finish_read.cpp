// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fetch the shared-expert tiles and publish each column after both K halves arrive.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"
#include "api/debug/kernel_profiler.hpp"

constexpr auto tensor_args = TensorAccessorArgs<0>();
constexpr uint32_t stride = get_named_compile_time_arg_val(moe_tail_named_args::kSharedExpertBlockStrideBytes);
constexpr uint32_t blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);

constexpr uint32_t second_tile = get_named_compile_time_arg_val(moe_tail_named_args::kSecondFinishTile);
constexpr uint32_t groups = second_tile ? 2 : 1;

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    const uint32_t base = moe_block_args::arg(0);
    const uint32_t pair = moe_block_args::arg(1);

    for (uint32_t block = 0; block < blocks; ++block) {
        const auto tensor = TensorAccessor(tensor_args, base + block * stride, tile_bytes);
        for (uint32_t step = 0; step < max_steps; ++step) {
            const auto row = step_row_tile(landing_step(step, edge_finish || second_tile != 0, pair), pair);
            const auto out_row =
                moe_block_args::arg(2 + row / row_tiles_per_chunk) * row_tiles_per_chunk + row % row_tiles_per_chunk;
            const bool last = block + 1 == blocks && step + 1 == max_steps;
            for (uint32_t group = 0; group < (last ? 1 : groups); ++group) {
                const auto first = out_row * 56 + (group ? second_tile : 0);
                // Each group occupies two three-page slots, including the
                // unused last page of a five-tile group. Publish them together.
                cb_reserve_back(CB_SHARED_EXPERT, 6);
                const auto offset = get_write_ptr(CB_SHARED_EXPERT);
                for (uint32_t j = 0; j < (group ? 5 : 6); ++j) {
                    noc_async_read(tensor.get_noc_addr(first + j), offset + j * tile_bytes, tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(CB_SHARED_EXPERT, 6);
                // Once all 16 slots are occupied, a reservation proves compute
                // has popped this slot. Grant both halves permission to reuse it.
                cb_reserve_back(CB_EXCHANGE_RECEIVE, finish_group_pages);
                if (groups == 2 && block) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        const auto dest = moe_block_args::arg(2 + num_chunks + 2 * group + half);
                        noc_semaphore_inc(get_noc_addr(dest & 65535, dest >> 16, get_semaphore(FINISH_CREDIT_SEM)), 1);
                    }
                }
                const auto ready = block * max_steps + step + 1;
                noc_semaphore_wait_min(semaphore(2 * group), ready);
                noc_semaphore_wait_min(semaphore(2 * group + 1), ready);
                cb_push_back(CB_EXCHANGE_RECEIVE, finish_group_pages);
            }
        }
    }
    noc_async_atomic_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Send the landing address to each producer and drain output tiles to their original DRAM rows.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/engine_common.hpp"
#include "api/debug/kernel_profiler.hpp"

constexpr auto tensor_args = TensorAccessorArgs<0>();
constexpr uint32_t stride = get_named_compile_time_arg_val(moe_tail_named_args::kOutputBlockStrideBytes);
constexpr uint32_t blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);

constexpr uint32_t second_tile = get_named_compile_time_arg_val(moe_tail_named_args::kSecondFinishTile);
constexpr uint32_t groups = second_tile ? 2 : 1;

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    const uint32_t base = moe_block_args::arg(0);
    const uint32_t pair = moe_block_args::arg(1);

    *semaphore(HELPER_ADDRESS_SEM) = get_write_ptr(CB_EXCHANGE_RECEIVE);
    for (uint32_t producer = 0; producer < 2 * groups; ++producer) {
        const auto dest = moe_block_args::arg(2 + num_chunks + producer);
        noc_semaphore_set_remote(
            get_semaphore(HELPER_ADDRESS_SEM), get_noc_addr(dest & 65535, dest >> 16, get_semaphore(FINISH_BASE_SEM)));
    }
    noc_async_write_barrier();

    for (uint32_t block = 0; block < blocks; ++block) {
        const auto tensor = TensorAccessor(tensor_args, base + block * stride, tile_bytes);
        for (uint32_t step = 0; step < max_steps; ++step) {
            const auto row = step_row_tile(landing_step(step, edge_finish || second_tile != 0, pair), pair);
            const auto out_row =
                moe_block_args::arg(2 + row / row_tiles_per_chunk) * row_tiles_per_chunk + row % row_tiles_per_chunk;
            const bool last = block + 1 == blocks && step + 1 == max_steps;
            for (uint32_t group = 0; group < (last ? 1 : groups); ++group) {
                const auto first = out_row * 56 + (group ? second_tile : 0);
                for (uint32_t half = 0; half < 2; ++half) {
                    // Keep three-page CB slots. The second column has only five tiles.
                    const uint32_t count = group && half ? 2 : 3;
                    cb_wait_front(CB_OUTPUT, 3);
                    const auto offset = get_read_ptr(CB_OUTPUT);
                    for (uint32_t j = 0; j < count; ++j) {
                        noc_async_write(offset + j * tile_bytes, tensor.get_noc_addr(first + half * 3 + j), tile_bytes);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_OUTPUT, 3);
                }
            }
        }
    }
    noc_async_write_barrier();
}

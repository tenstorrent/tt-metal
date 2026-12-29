// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Send the landing address to each producer and drain output tiles to their original DRAM rows.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/finish_common.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/output_writer.hpp"
constexpr auto tensor_args = TensorAccessorArgs<0>();
constexpr uint32_t stride = get_named_compile_time_arg_val(moe_tail_named_args::kOutputBlockStrideBytes);

void kernel_main() {
    moe_block_args::load();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    const uint32_t base = moe_block_args::arg(0);
    const uint32_t pair = moe_block_args::arg(1);

    *semaphore(moe_tail_finish::address_sem) = get_write_ptr(CB_EXCHANGE_RECEIVE);
    for (uint32_t producer = 0; producer < 2 * moe_tail_finish::groups; ++producer) {
        const auto dest = moe_block_args::arg(2 + num_chunks + producer);
        noc_semaphore_set_remote(
            get_semaphore(moe_tail_finish::address_sem),
            get_noc_addr(dest & 65535, dest >> 16, get_semaphore(FINISH_BASE_SEM)));
    }
    noc_async_write_barrier();

    for (uint32_t block = 0; block < block_capacity; ++block) {
        if (block == row_blocks) {
            moe_tail_output::zero_tile(get_read_ptr(CB_OUTPUT));
        }
        const auto tensor = TensorAccessor(tensor_args, base + block * stride, tile_bytes);
        for (uint32_t step = 0; step < max_steps; ++step) {
            const uint32_t row = output_row(step, pair, 2) * output_tiles;
            for (uint32_t group = 0; group < moe_tail_finish::groups; ++group) {
                const uint32_t first = row + (group ? second_tile : 0);
                for (uint32_t half = 0; half < 2; ++half) {
                    // Keep three-page CB slots. The second column has only five tiles.
                    const uint32_t count = moe_tail_finish::tiles(group, half);
                    const bool active = block < row_blocks;
                    if (active) {
                        cb_wait_front(CB_OUTPUT, moe_tail_finish::slot_tiles);
                    }
                    const auto offset = get_read_ptr(CB_OUTPUT);
                    for (uint32_t j = 0; j < count; ++j) {
                        noc_async_write(
                            offset + (active ? j * tile_bytes : 0),
                            tensor.get_noc_addr(first + half * moe_tail_finish::slot_tiles + j),
                            tile_bytes);
                    }
                    if (active) {
                        noc_async_writes_flushed();
                        cb_pop_front(CB_OUTPUT, moe_tail_finish::slot_tiles);
                    }
                }
            }
        }
    }
    noc_async_write_barrier();
}

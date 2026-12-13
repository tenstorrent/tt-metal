// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Port NCRISC, NoC 0. Clear the per-row ready words, release the workers and wait for each row.
// Resident rows have distinct worker L1 slots and ready words for all blocks. With DRAM staging,
// finish reading the previous block before releasing workers to reuse the buffer. Use the same
// NoC endpoint as the worker writer to avoid stale reads on Blackhole.
// Push whole groups to the sender, rounding up a partial group at each block boundary.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/port_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    constexpr uint32_t CB_OUTPUT = 3;
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr auto staging_args = TensorAccessorArgs<0>();
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    size_t arg_index = 0;
    const uint32_t staging_address = moe_block_args::arg(arg_index++), num_workers = moe_block_args::arg(arg_index++);
    const uint32_t z_ready_address = get_write_ptr(CB_Z_READY), owned_row_tiles = moe_block_args::arg(arg_index++);
    const uint32_t hidden_tiles = moe_block_args::arg(arg_index++), block_tiles = moe_block_args::arg(arg_index++);
    const uint32_t link = moe_block_args::arg(arg_index++), num_links = moe_block_args::arg(arg_index++);
    const uint32_t num_destinations = moe_block_args::arg(arg_index++);
    const uint32_t padding_args = arg_index;  // (the padding args, at a fixed place)
    if constexpr (skip_padding) {
        arg_index += 7;
    }
    // (my destinations: position | part << 8, then my workers' x | y << 16, num_workers of them)
    const uint32_t destinations = arg_index, workers = destinations + num_destinations;
    const auto staging = TensorAccessor(staging_args, staging_address, page_bytes);
    volatile tt_l1_ptr uint32_t* z_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_ready_address);
    if (num_destinations == 0) {
        return;  // (not a carrying port: no worker counts in here)
    }
    constexpr uint32_t words_per_row_tile = 16 / sizeof(uint32_t);  // (a row tile's z-ready word: 16 B apart)
    // A dense port stages 16 packets. Read the next group before waiting
    // for the current one, reserving both until we can publish the earlier group in order.
    const uint32_t ring_base = get_write_ptr(staging_cb);
    uint32_t next_group = 0, pending = 0;
    auto publish = [&]() {
        if (pending) {
            noc_async_read_barrier_with_trid(pending);
            cb_push_back(staging_cb, group_pages);
            pending = 0;
        }
    };
    constexpr uint32_t workers_per_destination = 48 / worker_columns;
    for (uint32_t block = 0; block < row_blocks; ++block) {
        if (!resident || block == 0) {
            const uint32_t ready_rows = resident ? row_blocks * owned_row_tiles : owned_row_tiles;
            for (uint32_t row_tile = 0; row_tile < ready_rows; ++row_tile) {
                for (uint32_t i = 0; i < (resident ? 4u : 1u); ++i) {
                    z_ready[words_per_row_tile * row_tile + i] = 0;
                }
            }
            for (uint32_t worker = 0; worker < num_workers; ++worker) {
                const uint32_t worker_xy = moe_block_args::arg(workers + worker);
                noc_semaphore_inc(get_noc_addr(worker_xy & 0xFFFF, worker_xy >> 16, get_semaphore(ZERO_GATE_SEM)), 1);
            }
        }
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {
            live_mask =
                read_live_row_tile_mask(padding_args, get_write_ptr(CB_PADDING_SCRATCH), owned_row_tiles, block);
        }
        uint32_t runs_in_group = 0, group_l1 = 0;
        for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
            if (!row_tile_is_live<skip_padding>(live_mask, row_tile)) {
                continue;  // (its workers neither wrote nor counted it)
            }
            const uint32_t ready_row = resident ? block * owned_row_tiles + row_tile : row_tile;
            auto* counters = z_ready + words_per_row_tile * ready_row;
            if constexpr (!resident) {
                noc_semaphore_wait_min(counters, num_workers);
            }
            for (uint32_t destination_index = 0; destination_index < num_destinations; ++destination_index) {
                const uint32_t entry = moe_block_args::arg(destinations + destination_index), position = entry & 0xFF,
                               part = (entry >> 8) & 3;
                if constexpr (resident) {
                    noc_semaphore_wait_min(counters + position, workers_per_destination);
                }
                const uint32_t row_tile_first_page = row_tile * hidden_tiles + position * block_tiles;
                for_each_run(
                    block_tiles,
                    link,
                    num_links,
                    part,
                    destination_index,
                    [&](uint32_t run_first_page, uint32_t pages) {
                        if (runs_in_group == 0) {
                            if constexpr (resident) {
                                cb_reserve_back(staging_cb, pending ? 2 * group_pages : group_pages);
                                group_l1 = ring_base + (next_group % 16) * group_pages * page_bytes;
                                noc_async_read_set_trid(1 + next_group % 2);
                            } else {
                                cb_reserve_back(staging_cb, group_pages);
                                group_l1 = get_write_ptr(staging_cb);
                            }
                        }
                        const uint32_t payload = group_l1 + (runs_in_group * packet_pages + header_pages) * page_bytes;
                        for (uint32_t i = 0; i < pages; ++i) {
                            const uint32_t offset = run_first_page + i * num_dram_banks;
                            uint64_t source;
                            if constexpr (resident) {
                                const uint32_t column = position * block_tiles + offset;
                                const uint32_t xy = moe_block_args::arg(workers + column / worker_columns);
                                const uint32_t tile = ready_row * worker_columns + column % worker_columns;
                                source =
                                    get_noc_addr(xy & 0xFFFF, xy >> 16, get_write_ptr(CB_OUTPUT) + tile * page_bytes);
                            } else {
                                source = staging.get_noc_addr(row_tile_first_page + offset);
                            }
                            noc_async_read(source, payload + i * page_bytes, page_bytes);
                        }
                        if (++runs_in_group == runs_per_group) {
                            if constexpr (resident) {
                                publish();
                                pending = 1 + next_group % 2;
                                if (next_group++ == 0) {
                                    publish();  // Start the fabric on the first group.
                                }
                            } else {
                                noc_async_read_barrier();
                                cb_push_back(staging_cb, group_pages);
                            }
                            runs_in_group = 0;
                        }
                    });
            }
        }
        if constexpr (resident) {
            publish();
        } else if (runs_in_group) {  // (a whole group: the sender pops a whole group too)
            noc_async_read_barrier();
            cb_push_back(staging_cb, group_pages);
        }
        noc_async_atomic_barrier();
    }
}

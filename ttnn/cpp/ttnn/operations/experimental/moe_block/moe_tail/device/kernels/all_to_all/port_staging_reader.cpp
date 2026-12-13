// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The ports read worker L1 directly. Each window starts with fresh ready counters.
// A port releases the next window only after its last read has completed.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/port_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    constexpr uint32_t CB_OUTPUT = 3;
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr uint32_t slots = get_named_compile_time_arg_val(moe_tail_named_args::kOutputSlots);
    constexpr bool recycle = get_named_compile_time_arg_val(moe_tail_named_args::kRecycleSlots) != 0;
    constexpr uint32_t ready_words = get_named_compile_time_arg_val(moe_tail_named_args::kReadyWords);
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    size_t arg_index = 0;
    const uint32_t num_workers = moe_block_args::arg(arg_index++);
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
    volatile tt_l1_ptr uint32_t* z_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_ready_address);
    if (num_destinations == 0) {
        return;  // (not a carrying port: no worker counts in here)
    }
    // Read one packet ahead, publishing in order with two transaction IDs.
    const uint32_t ring_base = get_write_ptr(staging_cb);
    uint32_t next_group = 0, pending = 0;
    auto publish = [&]() {
        if (pending) {
            noc_async_read_barrier_with_trid(pending);
            cb_push_back(staging_cb, packet_pages);
            pending = 0;
        }
    };
    const uint32_t workers_per_destination = block_tiles / worker_columns;
    auto arm_window = [&]() {
        for (uint32_t i = 0; i < slots * ready_words; ++i) {
            z_ready[i] = 0;
        }
        for (uint32_t worker = 0; worker < num_workers; ++worker) {
            const uint32_t worker_xy = moe_block_args::arg(workers + worker);
            noc_semaphore_inc(get_noc_addr(worker_xy & 0xFFFF, worker_xy >> 16, get_semaphore(ZERO_GATE_SEM)), 1);
        }
    };
    arm_window();
    PaddedRows rows{};
    if constexpr (skip_padding) {
        rows = read_padded_rows(padding_args, get_write_ptr(CB_PADDING_SCRATCH));
    }
    uint32_t slot = 0;
    for (uint32_t block = 0; block < row_blocks; ++block) {
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {
            live_mask = live_row_tile_mask(rows, first_owned_row(padding_args, block), owned_row_tiles);
        }
        for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
            if (!row_tile_is_live<skip_padding>(live_mask, row_tile)) {
                continue;  // (its workers neither wrote nor counted it)
            }
            // The compute CB compacts live rows across blocks. Dead rows consume no slot.
            auto* counters = z_ready + ready_words * slot;
            for (uint32_t destination_index = 0; destination_index < num_destinations; ++destination_index) {
                const uint32_t entry = moe_block_args::arg(destinations + destination_index), position = entry & 0xFF,
                               part = (entry >> 8) & 3;
                noc_semaphore_wait_min(counters + position, workers_per_destination);
                for_each_run(
                    block_tiles,
                    link,
                    num_links,
                    part,
                    destination_index,
                    [&](uint32_t run_first_page, uint32_t pages) {
                        cb_reserve_back(staging_cb, pending ? 2 * packet_pages : packet_pages);
                        const uint32_t packet = ring_base + (next_group % 16) * packet_pages * page_bytes;
                        const uint32_t payload = packet + header_pages * page_bytes;
                        noc_async_read_set_trid(1 + next_group % 2);
                        for (uint32_t i = 0; i < pages; ++i) {
                            const uint32_t column = position * block_tiles + run_first_page + i * num_dram_banks;
                            const uint32_t xy = moe_block_args::arg(workers + column / worker_columns);
                            const uint32_t tile = slot * worker_columns + column % worker_columns;
                            const uint64_t source =
                                get_noc_addr(xy & 0xFFFF, xy >> 16, get_write_ptr(CB_OUTPUT) + tile * page_bytes);
                            noc_async_read(source, payload + i * page_bytes, page_bytes);
                        }
                        publish();
                        pending = 1 + next_group % 2;
                        if (next_group++ == 0) {
                            publish();  // Start the fabric on the first packet.
                        }
                    });
            }
            ++slot;
            if constexpr (recycle) {
                if (slot == slots) {
                    publish();
                    arm_window();
                    slot = 0;
                }
            }
        }
        publish();
        noc_async_atomic_barrier();
    }
}

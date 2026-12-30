// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gather_port_staging_reader: a latent engine gather port's reader - its units' shares from the owners to staging
// Runs on: latent engine gather port cores (plan.port_cores, last column or first row), RISCV_1 (NCRISC), NoC 0
// Responsibilities:
//  - polls the owner engine cores' landed words (CB_STEP_WORDS) and reads the landed / tilized shares from their
//    landing slots (CB_LANDING, L1) over NoC 0, two groups in flight (transaction ids)
//  - pushes each group to the active staging buffer and its packet count to CB_PORT_PACKET_COUNTS
//  - waits on the zero gate (PORT_READER_GO_SEM) each row block; counts in on the engine gate lead's
//    BLOCK_GATE_COUNT_SEM when done with a block

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/gather_port_common.hpp"
#include "api/debug/kernel_profiler.hpp"

// Keep the two payload transactions in flight while polling for the next share.
// Publish a group's packet count only after all of its reads have landed.
struct GatherReader {
    uint32_t share_k_ranges, column_xs, pair_ys, poll;
    uint32_t poll_buffer = poll + STEP_WORD_BYTES;
    uint32_t landing = 0, step_words = 0, expected = 0;
    uint32_t first_column = 0, end_column = 0;
    bool paired = false;
    uint32_t packets = 0, group_l1 = 0, transaction_id = 1, pending_packets = 0, pending_transaction_id = 0;
    static constexpr uint32_t poll_id = 3;

    FORCE_INLINE void start_unit(uint32_t part) {
        paired = finish_workers && part != 0;
        first_column = part == 2 ? engine_columns / 2 : 0;
        while (!transports(first_column)) {
            ++first_column;
        }
        end_column = part == 1 ? engine_columns / 2 : engine_columns;
    }

    FORCE_INLINE void land_pending() {
        if (pending_transaction_id) {
            noc_async_read_barrier_with_trid(pending_transaction_id);
            cb_reserve_back(CB_PORT_PACKET_COUNTS, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_PORT_PACKET_COUNTS)) = pending_packets;
            cb_push_back(CB_PORT_PACKET_COUNTS, 1);
            pending_transaction_id = 0;
        }
    }

    FORCE_INLINE void flush() {
        cb_push_back(CB_PORT_STAGING, group_pages);
        land_pending();
        pending_packets = packets;
        pending_transaction_id = transaction_id;
        transaction_id = 3 - transaction_id;
        packets = 0;
    }

    FORCE_INLINE void drain() {
        if (packets > 0) {
            flush();
        }
        land_pending();
    }

    FORCE_INLINE void poll_row(uint32_t step, uint32_t py, uint32_t begin, uint32_t end) {
        noc_async_read_set_trid(poll_id);
        for (uint32_t column = begin; column < end; ++column) {
            if (!transports(column)) {
                continue;
            }
            const auto owner = owner_at(column_xs, column, py);
            noc_async_read(
                get_noc_addr(owner.x, owner.y, step_words + STEP_WORD_BYTES * step),
                poll_buffer + STEP_WORD_BYTES * column,
                4);
        }
    }

    FORCE_INLINE bool landed(uint64_t counter) {
        noc_async_read_set_trid(poll_id);
        noc_async_read(counter, poll, 4);
        noc_async_read_barrier_with_trid(poll_id);
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll) >= expected;
    }

    FORCE_INLINE void packet(uint32_t pair, uint32_t step, uint32_t column, uint32_t offset, uint32_t bytes, bool) {
        const uint32_t y = finish_workers && pair == num_pairs ? 0 : moe_block_args::arg(pair_ys + pair);
        const auto owner = owner_at(column_xs, column, y);
        // Interleaved panels may belong to different rows. Refresh
        // each panel's counters on its first nonempty share.
        const uint32_t share = moe_block_args::arg(share_k_ranges + 2 * column);
        // Each relay starts partway through one of the two panels.
        const bool start = paired           ? share % (2 * transport::kShareTiles) == 0
                           : finish_workers ? (share == 0 || share == transport::kPanelTiles)
                                            : column == first_column;
        if (offset == 0 && start && !paired) {
            const uint32_t end = finish_workers && share == 0 ? engine_columns / 2 : end_column;
            poll_row(step, y, column, end);
            noc_async_read_barrier_with_trid(poll_id);
        }
        const bool probe = offset == 0 && (paired ? start
                                                  : *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                                        poll_buffer + STEP_WORD_BYTES * column) < expected);
        if (probe) {
            // All shares in each relay group came over one ordered link. The
            // final packet of a share flushes the link's preceding writes
            // before incrementing its owner's counter. The last owner of
            // the batch therefore covers all earlier payloads on that link.
            Owner watcher = owner;
            if (paired) {
                // The split relay visits adjacent owners (0,1), (3,4),
                // (5,6) or (9,10). Their four packets arrive on one link.
                // The second owner's flushed increment covers both shares.
                // Use its physical row even when the lower link handles the
                // folded pair. Payload reads still use each owner's address.
                watcher = owner_at(column_xs, column + 1, y);
            }
            const uint64_t counter = get_noc_addr(watcher.x, watcher.y, step_words + STEP_WORD_BYTES * step);
            if (!landed(counter)) {
                drain();
                DeviceZoneScopedN("TP-RWAIT");
                while (!landed(counter)) {
                }
            }
        }
        if (packets == 0) {
            cb_reserve_back(CB_PORT_STAGING, group_pages);
            group_l1 = get_write_ptr(CB_PORT_STAGING);
        }
        noc_async_read_set_trid(transaction_id);
        noc_async_read(
            get_noc_addr(owner.x, owner.y, landing + step * max_share_tiles * tile_bytes + offset),
            group_l1 + packets * staging_pages * tile_bytes,
            bytes);
        if (++packets == packets_per_group) {
            flush();
        }
    }
};

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    const uint32_t landing_base = get_write_ptr(CB_LANDING), poll = get_write_ptr(CB_PORT_POLL);
    size_t arg_index = 0;
    const uint32_t words_base = get_write_ptr(CB_STEP_WORDS);  // (the owners' landed words: counted per block)
    const uint32_t num_units = moe_block_args::arg(arg_index++);
    // (unit: part | position here << 8; then the columns' share K ranges, the engine's NoC x by column and NoC y by
    // pair)
    const uint32_t units = arg_index, share_k_ranges = units + num_units,
                   column_xs = share_k_ranges + 2 * engine_columns;
    const uint32_t pair_ys = column_xs + engine_columns;
    const uint32_t lead_xy = moe_block_args::arg(pair_ys + num_pairs);  // (the engine's gate lead: x | y << 16)
    GatherReader reader{share_k_ranges, column_xs, pair_ys, poll};
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const uint32_t window = block % resident_blocks;
        reader.landing = landing_base + window * max_steps * max_share_tiles * tile_bytes;
        reader.step_words = words_base + window * moe_tail_transport::step_words_bytes(max_steps, engine_columns);
        reader.expected = block / resident_blocks + 1;  // (block b's landed words: l + 1 once a share landed)
        if (!pipeline_blocks || block == 0) {
            wait_zero_gate(PORT_READER_GO_SEM);
        }
        for (uint32_t unit_index = 0; unit_index < num_units; ++unit_index) {
            DeviceZoneScopedN("TP-RUNIT");
            const uint32_t unit = moe_block_args::arg(units + unit_index), part = unit & 0xFF, position = unit >> 8;
            reader.start_unit(part);
            relay_walk(block, pair_ys, units, part, position, share_k_ranges, reader);
        }
        reader.drain();
        if (!pipeline_blocks &&
            block + 1 < row_blocks) {  // (done with block b's landing slots: count in on the engine's gate)
            noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(BLOCK_GATE_COUNT_SEM)), 1);
            noc_async_atomic_barrier();
        }
    }
}

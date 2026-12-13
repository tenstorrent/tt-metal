// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gather_port_staging_reader: a latent engine gather port's reader - its units' shares from the owners to staging
// Runs on: latent engine gather port cores (plan.port_cores, last column or first row), RISCV_1 (NCRISC), NoC 0
// Responsibilities:
//  - polls the owner engine cores' landed words (CB_STEP_WORDS) and reads the landed / tilized shares from their
//    landing slots (landing_cb, L1) over NoC 0, two groups in flight (transaction ids)
//  - pushes each group to the active staging buffer and its packet count to packet_count_cb
//  - waits on the zero gate (PORT_READER_GO_SEM) each row block; counts in on the engine gate lead's
//    BLOCK_GATE_COUNT_SEM when done with a block

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/gather_port_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/short_ports.hpp"
#include "api/debug/kernel_profiler.hpp"

namespace short_ports = moe_tail_short_ports;

// Check the last incoming pair needed by each relay batch (pairs 0..2
// then 3..4). Only the four-step backward port reorders its local rows.
// The eight-step ports both send 0,1,2,3,4 for each of two distinct steps.
constexpr uint32_t relay_batch_end(uint32_t part, uint32_t pair) {
    if (pair < 3) {
        return 2;
    }
    return row_tiles_per_chunk == 5 && part == 2 ? 3 : 4;
}

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    const uint32_t landing_base = get_write_ptr(landing_cb), poll = get_write_ptr(poll_cb);
    constexpr bool direct_start = get_named_compile_time_arg_val(moe_tail_named_args::kDirectStart) != 0;
    StagingCursor staging;
    size_t arg_index = 0;
    const uint32_t words_base = get_write_ptr(CB_STEP_WORDS);  // (the owners' landed words: counted per block)
    const uint32_t num_units = moe_block_args::arg(arg_index++);
    // (unit: part | position here << 8; then the columns' share K ranges, the engine's NoC x by column and NoC y by
    // pair)
    const uint32_t units = arg_index, share_k_ranges = units + num_units,
                   column_xs = share_k_ranges + 2 * engine_columns;
    const uint32_t pair_ys = column_xs + engine_columns;
    const uint32_t lead_xy = moe_block_args::arg(pair_ys + num_pairs);  // (the engine's gate lead: x | y << 16)
    volatile tt_l1_ptr uint32_t* poll_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(poll);
    // A group reserves one padded block. Push its pages before publishing the packet
    // count in packet_count_cb - a share not landed yet ends the group early (never hold read packets while waiting)
    // (two groups in flight: a group's pages pushed once its reads are issued, its packet count (what the sender waits
    // for first) once they landed - its transaction id's barrier, after the next group's reads went out: a barrier a
    // group was the reader's - and the gather's - pace, ~16 GB/s a link of 23.7)
    bool first_group = small_groups || direct_start;
    uint32_t packets = 0, group_l1 = 0, transaction_id = 1, pending_packets = 0, pending_transaction_id = 0;
    auto land_pending = [&]() {
        if (pending_transaction_id) {
            noc_async_read_barrier_with_trid(pending_transaction_id);
            cb_reserve_back(packet_count_cb, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(packet_count_cb)) = pending_packets;
            cb_push_back(packet_count_cb, 1);
            pending_transaction_id = 0;
        }
    };
    auto flush = [&]() {
        cb_push_back(staging.cb(), staging.pages());
        staging.advance();
        land_pending();
        pending_packets = packets, pending_transaction_id = transaction_id, transaction_id = 3 - transaction_id,
        packets = 0;
    };
    // Keep readiness probes independent of the two payload transactions.
    // Waiting on poll_id leaves both payload groups in flight.
    constexpr uint32_t poll_id = 3;
    const uint32_t poll_buffer = poll + STEP_WORD_BYTES;  // (16 B a share, past the poll word)
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const uint32_t window = block % resident_blocks;
        const uint32_t landing = landing_base + window * max_steps * max_share_tiles * tile_bytes;
        const uint32_t step_words =
            words_base + window * moe_tail_transport::step_words_bytes(max_steps, engine_columns);
        const uint32_t expected = block / resident_blocks + 1;  // (block b's landed words: l + 1 once a share landed)
        if (!pipeline_blocks || block == 0) {
            wait_zero_gate(PORT_READER_GO_SEM);
        }
        for (uint32_t unit_index = 0; unit_index < num_units; ++unit_index) {
            DeviceZoneScopedN("TP-RUNIT");
            const uint32_t unit = moe_block_args::arg(units + unit_index), part = unit & 0xFF, position = unit >> 8;
            uint32_t first_column = part == 2 ? engine_columns / 2 : 0;
            while (transport_mask && !(transport_mask & (1u << first_column))) {
                ++first_column;
            }
            const uint32_t end_column = part == 1 ? engine_columns / 2 : engine_columns;
            auto poll_row = [&](uint32_t step, uint32_t py, uint32_t begin, uint32_t end) {
                noc_async_read_set_trid(poll_id);
                for (uint32_t column = begin; column < end; ++column) {
                    if (transport_mask && !(transport_mask & (1u << column))) {
                        continue;
                    }
                    const uint32_t xy = moe_block_args::arg(column_xs + column);
                    noc_async_read(
                        get_noc_addr(
                            !finish_workers || py ? xy & 255 : (xy >> 8) & 255,
                            !finish_workers || py ? py : xy >> 24,
                            step_words + STEP_WORD_BYTES * step),
                        poll_buffer + STEP_WORD_BYTES * column,
                        4);
                }
            };
            // The reader and sender visit the same row pairs, including
            // the backward port order in the four-step schedule.
            relay_walk(
                block,
                pair_ys,
                units,
                part,
                position,
                share_k_ranges,
                [&](uint32_t pair, uint32_t step, uint32_t column, uint32_t offset, uint32_t bytes, bool) {
                    const uint32_t coord = moe_block_args::arg(column_xs + column);
                    const uint32_t y = split_relay && pair == num_pairs ? 0 : moe_block_args::arg(pair_ys + pair);
                    const uint32_t owner_x = !finish_workers || y ? coord & 255 : (coord >> 8) & 255;
                    const uint32_t owner_y = !finish_workers || y ? y : coord >> 24;
                    // Interleaved panels may belong to different rows. Refresh
                    // each panel's counters on its first nonempty share.
                    const uint32_t share = moe_block_args::arg(share_k_ranges + 2 * column);
                    // Each relay starts partway through one of the two panels.
                    const bool paired = split_relay && part != 0;
                    const bool start = paired            ? share % 14 == 0
                                       : pipeline_panels ? (share == 0 || share == 28)
                                                         : column == first_column;
                    constexpr bool four_steps = transport_mask == moe_tail_transport::kRectangular &&
                                                landed_group_columns == 1 && max_steps == 4 &&
                                                row_tiles_per_chunk == 5 && num_pairs == 5 && engine_columns == 11;
                    constexpr bool eight_steps = alternate_staging && landed_group_columns == 1;
                    const bool relay = (four_steps || eight_steps) && part != 0;
                    if (offset == 0 && start && !relay && !paired) {
                        const uint32_t end = pipeline_panels && share == 0 ? engine_columns / 2 : end_column;
                        poll_row(step, y, column, end);
                        noc_async_read_barrier_with_trid(poll_id);
                    }
                    // For local input the first poll fills the counters for the remaining
                    // owners. Only the local prefix bypasses the staging queue.
                    if (direct_start && part == 0 && short_ports::pushes(pair, column)) {
                        return;
                    }
                    const bool probe =
                        offset == 0 && (paired  ? start
                                        : relay ? start && (pair == 0 || pair == 3)
                                                : *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                                      poll_buffer + STEP_WORD_BYTES * column) < expected);
                    if (probe) {
                        // All shares in each relay group came over one ordered link. The
                        // final packet of a share flushes the link's preceding writes
                        // before incrementing its owner's counter. The last owner of
                        // the batch therefore covers all earlier payloads on that link.
                        uint32_t x = owner_x, row = owner_y;
                        if (paired) {
                            // The split relay visits adjacent owners (0,1), (3,4),
                            // (5,6) or (9,10). Their four packets arrive on one link.
                            // The second owner's flushed increment covers both shares.
                            // Use its physical row even when the lower link handles the
                            // folded pair. Payload reads still use each owner's address.
                            const uint32_t xy = moe_block_args::arg(column_xs + column + 1);
                            x = y ? xy & 255 : (xy >> 8) & 255;
                            row = y ? y : xy >> 24;
                        } else if (relay) {
                            x = moe_block_args::arg(column_xs + (part == 1 ? 4 : 10)) & 255;
                            row = moe_block_args::arg(pair_ys + relay_batch_end(part, pair));
                        }
                        const uint64_t counter = get_noc_addr(x, row, step_words + STEP_WORD_BYTES * step);
                        auto landed = [&]() {
                            noc_async_read_set_trid(poll_id);
                            noc_async_read(counter, poll, 4);
                            noc_async_read_barrier_with_trid(poll_id);
                            return *poll_word >= expected;
                        };
                        if (!landed()) {
                            if (packets > 0) {
                                flush();
                            }
                            land_pending();
                            DeviceZoneScopedN("TP-RWAIT");
                            while (!landed()) {
                            }
                        }
                    }
                    if (packets == 0) {
                        cb_reserve_back(staging.cb(), staging.pages());
                        group_l1 = get_write_ptr(staging.cb());
                    }
                    noc_async_read_set_trid(transaction_id);
                    noc_async_read(
                        get_noc_addr(owner_x, owner_y, landing + step * max_share_tiles * tile_bytes + offset),
                        group_l1 + packets * staging_pages * tile_bytes + payload_start,
                        bytes);
                    if (++packets == packets_per_group) {
                        flush();
                        // Let the sender start without waiting for a second group.
                        // Later groups overlap reads on the two transaction IDs.
                        if (first_group) {
                            land_pending();
                            first_group = false;
                        }
                    }
                });
        }
        if (packets > 0) {
            flush();
        }
        land_pending();  // (every landing slot read of block b has landed here)
        if (!pipeline_blocks &&
            block + 1 < row_blocks) {  // (done with block b's landing slots: count in on the engine's gate)
            noc_semaphore_inc(get_noc_addr(lead_xy & 0xFFFF, lead_xy >> 16, get_semaphore(BLOCK_GATE_COUNT_SEM)), 1);
            noc_async_atomic_barrier();
        }
    }
}

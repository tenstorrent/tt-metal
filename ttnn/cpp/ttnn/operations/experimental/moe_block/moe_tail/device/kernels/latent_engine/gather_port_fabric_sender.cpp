// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gather_port_fabric_sender: a latent engine gather port's fabric sender - the latent all-gather into the next chip
// Runs on: latent engine gather port cores (plan.port_cores, last column or first row), RISCV_0 (BRISC), NoC 1
// Responsibilities:
//  - pops groups from the active staging buffer and their packet counts from packet_count_cb
//  - sends every packet of its units over the fabric into the next chip's engine cores' landing slots (L1); a
//    watcher's last share of a group carries a fused increment on that core's landed word
//  - fence, each row block: after the zero gate (PORT_WRITER_GO_SEM) sends its ready to the port writing into this
//    chip, waits for the next chip's ready before writing there; the fabric connection and the packet headers are set
//    up once for all blocks

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/gather_port_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/latent_engine/short_ports.hpp"
#include "api/debug/kernel_profiler.hpp"

namespace short_ports = moe_tail_short_ports;
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
using namespace tt::tt_fabric;

FORCE_INLINE volatile tt_l1_ptr PACKET_HEADER_TYPE* staged_header(uint32_t address) {
    return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
        address + payload_start - sizeof(PACKET_HEADER_TYPE));
}

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    const uint32_t landing_base = get_write_ptr(landing_cb);
    constexpr bool direct_start = get_named_compile_time_arg_val(moe_tail_named_args::kDirectStart) != 0;
    StagingCursor staging;
    size_t arg_index = 0;
    // (the next chip's landed words; my ready word, which the previous chip's port increments)
    const uint32_t words_base = get_write_ptr(CB_STEP_WORDS), ready_address = moe_block_args::arg(arg_index++);
    // (do I send a ready, and to which port core of the previous chip)
    const bool send_ready = moe_block_args::arg(arg_index++) != 0;
    const uint32_t ready_x = moe_block_args::arg(arg_index++), ready_y = moe_block_args::arg(arg_index++);
    const uint16_t mesh_id = moe_block_args::arg(arg_index++), chip_id = moe_block_args::arg(arg_index++);
    const uint32_t num_units = moe_block_args::arg(arg_index++), units = arg_index, share_k_ranges = units + num_units;
    const uint32_t column_xs = share_k_ranges + 2 * engine_columns, pair_ys = column_xs + engine_columns;
    arg_index = pair_ys + num_pairs;
    if (num_units == 0 &&
        !send_ready) {  // (no link: still in every gate - its go is incremented a block, re-armed here)
        for (uint32_t block = 0; block < row_blocks; ++block) {
            if (!pipeline_blocks || block == 0) {
                wait_zero_gate(PORT_WRITER_GO_SEM);
            }
        }
        return;
    }
    // The fabric connection and headers are shared by all blocks.
    size_t fabric_arg = moe_block_args::kEnabled ? 0 : arg_index;
    auto connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
    // With staged headers, only the ready packet needs a pool allocation.
    constexpr uint32_t header_count = inline_header ? 1 : packets_per_group;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[header_count];
    for (uint32_t header_index = 0; header_index < header_count; ++header_index) {
        headers[header_index] = PacketHeaderPool::allocate_header();
        (void)fabric_set_unicast_route(headers[header_index], chip_id, mesh_id);
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* ready_header = headers[0];
    connection.open();
    if constexpr (inline_header) {
        static_assert(!inline_header || sizeof(PACKET_HEADER_TYPE) <= payload_start);
        static_assert(payload_start % alignof(PACKET_HEADER_TYPE) == 0);
        // The reader touches only the payload. The route stays in each
        // slot while the command and destination change on every send.
        auto init_group = [&](uint32_t base) {
            for (uint32_t i = 0; i < packets_per_group; ++i) {
                (void)fabric_set_unicast_route(staged_header(base + i * staging_pages * tile_bytes), chip_id, mesh_id);
            }
        };
        constexpr uint32_t groups = 3 * reserved_group_packets / packets_per_group;
        static_assert(!inline_header || groups * packets_per_group == 3 * reserved_group_packets);
        static_assert(!alternate_staging || groups * landing_group_pages == landing_pages);
        for (uint32_t i = 0; i < groups; ++i) {
            init_group(get_read_ptr(staging_cb) + i * packets_per_group * staging_pages * tile_bytes);
            if constexpr (alternate_staging) {
                init_group(landing_base + i * landing_group_pages * tile_bytes);
            }
        }
    }

    for (uint32_t block = 0; block < row_blocks; ++block) {
        const uint32_t window = block % resident_blocks;
        const uint32_t landing = landing_base + window * max_steps * max_share_tiles * tile_bytes;
        const uint32_t step_words =
            words_base + window * STEP_WORD_BYTES * (3 * max_steps + 1 + max_steps * engine_columns);
        // (block 0: this chip's engine words zeroed; block l: everyone here done with block b - 1 - my ready goes out
        // only then: the previous chip's block b increments and shares land in them)
        if (!pipeline_blocks || block == 0) {
            if constexpr (direct_start) {
                // The lead increments bit zero. The independent owner increments
                // may arrive first, so a nonzero word alone cannot open the gate.
                auto* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(PORT_WRITER_GO_SEM));
                while ((*go & 1) == 0) {
                    invalidate_l1_cache();
                }
            } else {
                wait_zero_gate(PORT_WRITER_GO_SEM);
            }
            if (send_ready) {  // (my landing regions are free for this block)
                ready_header->to_noc_unicast_atomic_inc(
                    NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_address), 1, true});
                connection.wait_for_empty_write_slot();
                connection.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(ready_header), sizeof(PACKET_HEADER_TYPE));
            }
            if (num_units > 0) {
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_address);
                noc_semaphore_wait_min(ready, 1);
                noc_semaphore_inc(get_noc_addr(ready_address), 0u - 1u);  // (re-arm: one ready a block, one waiter)
                noc_async_atomic_barrier();
            }
        }
        // Flush before returning each group to the reader. This protects
        // both the staged payload and the header when its slot wraps.
        if constexpr (inline_header) {
            connection.setup_stateful_send_cmd_bufs();
        }
        uint32_t group_index = 0, group_packets = 0;
        auto next_group = [&]() {
            if (group_packets > 0) {
                noc_async_writes_flushed();  // (the group's packets and headers have left L1)
                cb_pop_front(staging.cb(), staging.pages());
                staging.advance();
            }
            {
                DeviceZoneScopedN("TP-SGWAIT");  // (the reader's next group not read yet)
                cb_wait_front(packet_count_cb, 1);
            }
            group_packets = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(packet_count_cb));
            cb_pop_front(packet_count_cb, 1);
            cb_wait_front(staging.cb(), staging.pages());
            group_index = 0;
        };
        for (uint32_t unit_index = 0; unit_index < num_units; ++unit_index) {
            DeviceZoneScopedN("TP-SUNIT");
            // (position: on the next chip)
            const uint32_t unit = moe_block_args::arg(units + unit_index), part = unit & 0xFF, position = unit >> 8;
            auto send =
                [&](uint32_t pair, uint32_t step, uint32_t column, uint32_t offset, uint32_t bytes, bool notify) {
                    const bool direct = direct_start && part == 0 && short_ports::pushes(pair, column);
                    if (direct && offset == 0) {
                        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(PORT_WRITER_GO_SEM));
                        while ((*ready & short_ports::ready_bit(column)) == 0) {
                            invalidate_l1_cache();
                        }
                    }
                    if (!direct && group_index == group_packets) {
                        next_group();
                    }
                    const uint32_t coord = moe_block_args::arg(column_xs + column);
                    const uint32_t y = split_relay && pair == num_pairs ? 0 : moe_block_args::arg(pair_ys + pair);
                    const uint32_t owner_x = !finish_workers || y ? coord & 255 : (coord >> 8) & 255;
                    const uint32_t owner_y = !finish_workers || y ? y : coord >> 24;
                    const uint64_t destination =
                        get_noc_addr(owner_x, owner_y, landing + step * max_share_tiles * tile_bytes + offset, 0);
                    const uint32_t packet = direct
                                                ? landing_base + (column - 1) * max_share_tiles * tile_bytes + offset
                                                : get_read_ptr(staging.cb()) + group_index * staging_pages * tile_bytes;
                    auto* header =
                        inline_header ? staged_header(packet) : headers[direct ? (offset != 0) : group_index];
                    if (notify) {
                        header->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{
                                destination,
                                get_noc_addr(owner_x, owner_y, step_words + STEP_WORD_BYTES * step, 0),
                                1,
                                true},
                            bytes);
                    } else {
                        header->to_noc_unicast_write(NocUnicastCommandHeader{destination}, bytes);
                    }
                    connection.wait_for_empty_write_slot();
                    if constexpr (inline_header) {
                        connection.send_current_slot_stateful_non_blocking_from_address(
                            reinterpret_cast<uint32_t>(header), bytes + sizeof(PACKET_HEADER_TYPE));
                    } else {
                        connection.send_current_slot_non_blocking(packet, bytes, reinterpret_cast<uint32_t>(header));
                    }
                    if (direct) {
                        // Retire both half-share headers before reusing them.
                        if (offset != 0) {
                            noc_async_writes_flushed();
                        }
                    } else {
                        ++group_index;
                    }
                };
            // The reader and sender visit the same row pairs, including
            // the backward port order in the four-step schedule.
            relay_walk(block, pair_ys, units, part, position, share_k_ranges, send);
        }
        if (group_packets > 0) {
            noc_async_writes_flushed();
            cb_pop_front(staging.cb(), staging.pages());
            staging.advance();
        }
    }
    connection.close();
    if constexpr (direct_start) {
        // The gate and both copies have arrived. No other producer touches
        // this semaphore until the next invocation.
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(PORT_WRITER_GO_SEM)) = 0;
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Port BRISC, NoC 1. Exchange ready signals, send staged packets and wait for the fused arrival
// increments. Resident output needs one handshake across all blocks. DRAM staging uses one per
// block. Keep the fabric connection open across blocks and resolve output DRAM on NoC 1, the
// fabric router's write endpoint (SYS-1419).

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/port_common.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
using namespace tt::tt_fabric;

// 2D fabrics route by destination node (multi-hop); 1D by hop count
inline void route_to(volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint16_t chip_id, uint16_t mesh_id, uint32_t hops) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)hops;
    (void)fabric_set_unicast_route(header, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(header), static_cast<uint16_t>(hops));
#endif
}

// the most destinations a port sends to (the host's kMaxPortDestinations: a port's destinations are TP group chips)
constexpr uint32_t max_destinations = 8;

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    constexpr auto output_args = TensorAccessorArgs<0>();
    // row blocks: their count and, a block, the output's rows that much further in every bank (bytes)
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    constexpr uint32_t output_block_stride_bytes =
        get_named_compile_time_arg_val(moe_tail_named_args::kOutputBlockStrideBytes);
    size_t arg_index = 0;
    const uint32_t output_address = moe_block_args::arg(arg_index++), my_position = moe_block_args::arg(arg_index++);
    const uint32_t owned_row_tiles = moe_block_args::arg(arg_index++);
    const uint32_t block_tiles = moe_block_args::arg(arg_index++), link = moe_block_args::arg(arg_index++);
    const uint32_t num_links = moe_block_args::arg(arg_index++);
    const uint32_t arrival_address = moe_block_args::arg(arg_index++),
                   expected_arrivals = moe_block_args::arg(arg_index++);
    const uint32_t ready_address = moe_block_args::arg(arg_index++),
                   expected_readies = moe_block_args::arg(arg_index++);
    const uint32_t padding_args = arg_index;  // (the padding args, at a fixed place)
    if constexpr (skip_padding) {
        arg_index += 7;
    }
    const uint32_t num_readies = moe_block_args::arg(arg_index++);  // (readies I send: x | y << 16, chip, mesh, hops)
    const uint32_t readies = arg_index;
    arg_index += 4 * num_readies;
    // (destinations: position | part << 8, chip, mesh, hops, runs, its port's x | y << 16)
    const uint32_t num_destinations = moe_block_args::arg(arg_index++);
    const uint32_t destinations = arg_index;
    arg_index += 6 * num_destinations;
    const uint32_t total_arrivals = resident ? expected_arrivals * row_blocks : expected_arrivals;
    const bool sends = num_destinations > 0 || num_readies > 0;
    WorkerToFabricEdmSender connection;
    // Resident payloads have inline headers and only the ready signal needs a pool header.
    constexpr uint32_t header_count = resident ? 1 : runs_per_group + 1;
    constexpr uint32_t flush_runs = resident ? 8 : runs_per_group;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[runs_per_group + 1];
    if (sends) {
        // (the fabric connection's args - the block's last three: runtime args too, kept from index 0; their eth
        // channel differs by chip, a per-device runtime arg)
        size_t fabric_arg = moe_block_args::kEnabled ? 0 : arg_index;
        connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
        connection.open_start();
        for (uint32_t header_index = 0; header_index < header_count; ++header_index) {
            headers[header_index] = PacketHeaderPool::allocate_header();
        }
        connection.open_finish();
    }
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const auto output = TensorAccessor(output_args, output_address + block * output_block_stride_bytes, page_bytes);
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {
            live_mask = read_live_row_tile_mask(
                padding_args,
                get_write_ptr(CB_PADDING_SCRATCH) + PADDING_SCRATCH_WRITER_OFFSET,
                owned_row_tiles,
                block);
        }
        // All output blocks are disjoint. A single handshake covers the call when staging never wraps.
        if (sends && (!resident || block == 0)) {
            for (uint32_t i = 0; i < num_readies; ++i) {  // (my output may be written: say so to each of its senders)
                const uint32_t ready_port_xy = moe_block_args::arg(readies + 4 * i);
                route_to(
                    headers[0],
                    moe_block_args::arg(readies + 4 * i + 1),
                    moe_block_args::arg(readies + 4 * i + 2),
                    moe_block_args::arg(readies + 4 * i + 3));
                headers[0]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                    get_noc_addr(ready_port_xy & 0xFFFF, ready_port_xy >> 16, ready_address), 1, true});
                connection.wait_for_empty_write_slot();
                connection.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(headers[0]), sizeof(PACKET_HEADER_TYPE));
            }
            if (num_destinations > 0) {
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_address);
                if constexpr (resident) {
                    // Install the routes while the ready packets travel. Eight packets go to each
                    // destination, so the same one or two routes repeat every 16 slots.
                    static_assert(!resident || (!skip_padding && runs_per_group == 1 && pages_per_run == 3));
                    for (uint32_t slot = 0; slot < 16; slot += 8) {
                        const uint32_t args = destinations + 6 * (num_destinations == 2 ? slot / 8 : 0);
                        const uint32_t payload =
                            get_read_ptr(staging_cb) + (slot * packet_pages + header_pages) * page_bytes;
                        auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
                            payload - sizeof(PACKET_HEADER_TYPE));
                        route_to(
                            header,
                            moe_block_args::arg(args + 1),
                            moe_block_args::arg(args + 2),
                            moe_block_args::arg(args + 3));
                        // Expand the route once per group. Copy only the header into the
                        // next seven slots, disjoint from the reader's payload writes.
                        // Each send fills in its own NoC command after the read barrier.
                        const uint32_t addr = reinterpret_cast<uint32_t>(header);
                        noc_async_read_one_packet_set_state(get_noc_addr(addr), sizeof(PACKET_HEADER_TYPE));
                        for (uint32_t i = 1; i < 8; ++i) {
                            noc_async_read_one_packet_with_state(addr, addr + i * packet_pages * page_bytes);
                        }
                    }
                    noc_async_read_barrier();
                }
                noc_semaphore_wait_min(ready, expected_readies);
                noc_semaphore_inc(get_noc_addr(ready_address), 0u - expected_readies);
                noc_async_atomic_barrier();
            }
            if constexpr (resident) {
                connection.setup_stateful_send_cmd_bufs();
            }
        }
        if (sends) {
            uint32_t runs_sent[max_destinations] = {};
            uint32_t next_header = 0, unflushed = 0;
            for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
                for (uint32_t destination_index = 0; destination_index < num_destinations; ++destination_index) {
                    const uint32_t destination_args = destinations + 6 * destination_index;
                    const uint32_t part = (moe_block_args::arg(destination_args) >> 8) & 3;
                    const uint16_t chip = moe_block_args::arg(destination_args + 1),
                                   mesh = moe_block_args::arg(destination_args + 2);
                    const uint32_t hops = moe_block_args::arg(destination_args + 3),
                                   runs = moe_block_args::arg(destination_args + 4);
                    const uint32_t port_xy = moe_block_args::arg(destination_args + 5);
                    const uint64_t arrival = get_noc_addr(port_xy & 0xFFFF, port_xy >> 16, arrival_address);
                    // (my rows' row_tile in the destination's output)
                    const uint32_t row_tile_first_page = (my_position * owned_row_tiles + row_tile) * block_tiles;
                    // (a padding row tile: nothing sent, its runs counted - an increment due goes alone, so the
                    // destination's arrival count stays the plan's)
                    if (!row_tile_is_live<skip_padding>(live_mask, row_tile)) {
                        for_each_run(block_tiles, link, num_links, part, destination_index, [&](uint32_t, uint32_t) {
                            if (++runs_sent[destination_index] % arrival_increment_every == 0 ||
                                runs_sent[destination_index] == runs) {
                                route_to(headers[runs_per_group], chip, mesh, hops);
                                headers[runs_per_group]->to_noc_unicast_atomic_inc(
                                    NocUnicastAtomicIncCommandHeader{arrival, 1, true});
                                connection.wait_for_empty_write_slot();
                                connection.send_payload_flush_blocking_from_address(
                                    reinterpret_cast<uint32_t>(headers[runs_per_group]), sizeof(PACKET_HEADER_TYPE));
                            }
                        });
                        continue;
                    }
                    for_each_run(
                        block_tiles,
                        link,
                        num_links,
                        part,
                        destination_index,
                        [&](uint32_t run_first_page, uint32_t pages) {
                            cb_wait_front(staging_cb, packet_pages * (unflushed + 1));
                            const uint32_t source =
                                get_read_ptr(staging_cb) + (unflushed * packet_pages + header_pages) * page_bytes;
                            // fabric router writes on NOC1: resolve the DRAM endpoint for its NoC (SYS-1419)
                            // (pages run_first_page, + banks, ..: consecutive)
                            const uint64_t destination = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                                output, row_tile_first_page + run_first_page);
                            volatile tt_l1_ptr PACKET_HEADER_TYPE* header;
                            if constexpr (resident) {
                                static_assert(!resident || sizeof(PACKET_HEADER_TYPE) <= page_bytes);
                                header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
                                    source - sizeof(PACKET_HEADER_TYPE));
                            } else {
                                header = headers[next_header];
                                next_header = next_header + 1 == runs_per_group ? 0 : next_header + 1;
                                route_to(header, chip, mesh, hops);
                            }
                            if (++runs_sent[destination_index] % arrival_increment_every == 0 ||
                                runs_sent[destination_index] == runs) {
                                header->to_noc_fused_unicast_write_atomic_inc(
                                    NocUnicastAtomicIncFusedCommandHeader{destination, arrival, 1, true},
                                    pages * page_bytes);
                            } else {
                                header->to_noc_unicast_write(NocUnicastCommandHeader{destination}, pages * page_bytes);
                            }
                            connection.wait_for_empty_write_slot();
                            if constexpr (resident) {
                                connection.send_current_slot_stateful_non_blocking_from_address(
                                    reinterpret_cast<uint32_t>(header),
                                    pages * page_bytes + sizeof(PACKET_HEADER_TYPE));
                            } else {
                                connection.send_current_slot_non_blocking(
                                    source, pages * page_bytes, reinterpret_cast<uint32_t>(header));
                            }
                            if (++unflushed == flush_runs) {
                                noc_async_writes_flushed();
                                cb_pop_front(staging_cb, flush_runs * packet_pages);
                                unflushed = 0;
                            }
                        });
                }
            }
            if (unflushed) {  // (a whole group: the reader pushed a whole group)
                noc_async_writes_flushed();
                cb_wait_front(staging_cb, group_pages);
                cb_pop_front(staging_cb, group_pages);
            }
        }
        if (sends && block + 1 == row_blocks) {
            connection.close_start();  // Overlap teardown with the last inbound packets.
        }
        if (total_arrivals > 0 && (!resident || block + 1 == row_blocks)) {
            volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_address);
            noc_semaphore_wait_min(arrived, total_arrivals);
            noc_semaphore_inc(get_noc_addr(arrival_address), 0u - total_arrivals);
            noc_async_atomic_barrier();
        }
    }
    if (sends) {
        connection.close_finish();
    }
}

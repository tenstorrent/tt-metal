// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Port BRISC, NoC 1. A single ready handshake covers all row blocks. Send the inline
// header and payload together, then wait for every arrival before returning.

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
    const uint32_t total_arrivals = expected_arrivals * row_blocks;
    const bool sends = num_destinations > 0 || num_readies > 0;
    WorkerToFabricEdmSender connection;
    constexpr uint32_t flush_runs = 8;
    static_assert(packet_slots % flush_runs == 0);
    static_assert(max_destinations <= packet_slots);
    static_assert(2 * sizeof(PACKET_HEADER_TYPE) <= page_bytes);  // Route template and inline header.
    const uint32_t base = get_read_ptr(staging_cb);
    constexpr uint32_t packet_bytes = packet_pages * page_bytes;
    volatile tt_l1_ptr PACKET_HEADER_TYPE* control = nullptr;
    if (sends) {
        // (the fabric connection's args - the block's last three: runtime args too, kept from index 0; their eth
        // channel differs by chip, a per-device runtime arg)
        size_t fabric_arg = moe_block_args::kEnabled ? 0 : arg_index;
        connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fabric_arg);
        connection.open_start();
        control = PacketHeaderPool::allocate_header();
        connection.open_finish();
    }
    PaddedRows rows{};
    if constexpr (skip_padding) {
        rows = read_padded_rows(padding_args, get_write_ptr(CB_PADDING_SCRATCH) + PADDING_SCRATCH_WRITER_OFFSET);
    }
    uint32_t unflushed = 0;
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const auto output = TensorAccessor(output_args, output_address + block * output_block_stride_bytes, page_bytes);
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {
            live_mask = live_row_tile_mask(rows, first_owned_row(padding_args, block), owned_row_tiles);
        }
        // All output blocks are disjoint. A single handshake covers the call when staging never wraps.
        if (sends && block == 0) {
            for (uint32_t i = 0; i < num_readies; ++i) {  // (my output may be written: say so to each of its senders)
                const uint32_t ready_port_xy = moe_block_args::arg(readies + 4 * i);
                route_to(
                    control,
                    moe_block_args::arg(readies + 4 * i + 1),
                    moe_block_args::arg(readies + 4 * i + 2),
                    moe_block_args::arg(readies + 4 * i + 3));
                control->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                    get_noc_addr(ready_port_xy & 0xFFFF, ready_port_xy >> 16, ready_address), 1, true});
                connection.wait_for_empty_write_slot();
                connection.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(control), sizeof(PACKET_HEADER_TYPE));
            }
            if (num_destinations > 0) {
                volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_address);
                // Prepare one route per destination in the free space at the front of its
                // first staging page. Every payload starts on the next page.
                for (uint32_t d = 0; d < num_destinations; ++d) {
                    const uint32_t args = destinations + 6 * d;
                    const uint32_t addr = base + d * packet_bytes;
                    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(addr);
                    route_to(
                        header,
                        moe_block_args::arg(args + 1),
                        moe_block_args::arg(args + 2),
                        moe_block_args::arg(args + 3));
                    if constexpr (packets_per_destination > 0) {
                        // A whole number of live rows fits in the ring. Padding consumes no packet slots.
                        noc_async_read_one_packet_set_state(get_noc_addr(addr), sizeof(PACKET_HEADER_TYPE));
                        for (uint32_t first = d * packets_per_destination; first < packet_slots;
                             first += num_destinations * packets_per_destination) {
                            for (uint32_t i = 0; i < packets_per_destination; ++i) {
                                const uint32_t payload = base + (first + i) * packet_bytes + page_bytes;
                                noc_async_read_one_packet_with_state(addr, payload - sizeof(PACKET_HEADER_TYPE));
                            }
                        }
                    }
                }
                if constexpr (packets_per_destination > 0) {
                    noc_async_read_barrier();
                }
                noc_semaphore_wait_min(ready, expected_readies);
                noc_semaphore_inc(get_noc_addr(ready_address), 0u - expected_readies);
                noc_async_atomic_barrier();
            }
            connection.setup_stateful_send_cmd_bufs();
        }
        if (sends) {
            uint32_t runs_sent[max_destinations] = {};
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
                        for_each_run(block_tiles, link, part, destination_index, [&](uint32_t, uint32_t) {
                            if (++runs_sent[destination_index] % arrival_increment_every == 0 ||
                                runs_sent[destination_index] == runs) {
                                route_to(control, chip, mesh, hops);
                                control->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{arrival, 1, true});
                                connection.wait_for_empty_write_slot();
                                connection.send_current_slot_stateful_non_blocking_from_address(
                                    reinterpret_cast<uint32_t>(control), sizeof(PACKET_HEADER_TYPE));
                                noc_async_writes_flushed();  // The next increment reuses the control header.
                            }
                        });
                        continue;
                    }
                    for_each_run(
                        block_tiles, link, part, destination_index, [&](uint32_t run_first_page, uint32_t pages) {
                            cb_wait_front(staging_cb, packet_pages * (unflushed + 1));
                            const uint32_t source =
                                get_read_ptr(staging_cb) + (unflushed * packet_pages + header_pages) * page_bytes;
                            // fabric router writes on NOC1: resolve the DRAM endpoint for its NoC (SYS-1419)
                            // (pages run_first_page, + banks, ..: consecutive)
                            const uint64_t destination = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                                output, row_tile_first_page + run_first_page);
                            auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(
                                source - sizeof(PACKET_HEADER_TYPE));
                            if constexpr (packets_per_destination == 0) {
                                // Irregular packet counts can change the route when a slot wraps.
                                noc_async_read_one_packet(
                                    get_noc_addr(base + destination_index * packet_bytes),
                                    reinterpret_cast<uint32_t>(header),
                                    sizeof(PACKET_HEADER_TYPE));
                                noc_async_read_barrier();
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
                            connection.send_current_slot_stateful_non_blocking_from_address(
                                reinterpret_cast<uint32_t>(header), pages * page_bytes + sizeof(PACKET_HEADER_TYPE));
                            if (++unflushed == flush_runs) {
                                noc_async_writes_flushed();
                                cb_pop_front(staging_cb, flush_runs * packet_pages);
                                unflushed = 0;
                            }
                        });
                }
            }
            if (unflushed && block + 1 == row_blocks) {
                noc_async_writes_flushed();
                cb_pop_front(staging_cb, unflushed * packet_pages);
            }
        }
        if (sends && block + 1 == row_blocks) {
            connection.close_start();  // Overlap teardown with the last inbound packets.
        }
        if (total_arrivals > 0 && block + 1 == row_blocks) {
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

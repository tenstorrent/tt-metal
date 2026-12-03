// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "cpp/ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include <cstdint>
#include <utility>
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"

using address_t = uint32_t;
using namespace tt::tt_fabric::linear::experimental;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t packet_size_in_pages = get_arg(args::packet_size_in_pages);
constexpr uint32_t tensor0_page_size = get_arg(args::tensor0_page_size);
constexpr uint32_t num_targets_forward_direction = get_arg(args::num_targets_forward_direction);
constexpr uint32_t num_targets_backward_direction = get_arg(args::num_targets_backward_direction);
constexpr bool is_sender = get_arg(args::is_sender);
constexpr uint32_t start_distance_in_hops_forward = get_arg(args::start_distance_in_hops_forward);
constexpr uint32_t range_hops_forward = get_arg(args::range_hops_forward);
constexpr uint32_t start_distance_in_hops_backward = get_arg(args::start_distance_in_hops_backward);
constexpr uint32_t range_hops_backward = get_arg(args::range_hops_backward);

/*
 * CCL Send will present various operating modes. Although there is only a single send kernel, it may (compile time)
 * dispatch implementations depending on those invocation parameters.
 */
void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    // Load the input tensor spec
    const size_t out_ready_sem_bank_addr = GlobalSemaphore(global_sem::out_ready).address();
    uint32_t tile_id_start = get_arg(args::tile_id_start);
    uint32_t tile_id_end = get_arg(args::tile_id_end);
    bool wait_output_semaphore = get_arg(args::wait_output_semaphore);
    bool reset_global_semaphore = get_arg(args::reset_global_semaphore);
    const uint8_t out_ready_sem_noc0_x = get_arg(args::out_ready_sem_noc0_x);
    const uint8_t out_ready_sem_noc0_y = get_arg(args::out_ready_sem_noc0_y);
    uint32_t out_ready_sem_wait_value = get_arg(args::out_ready_sem_wait_value);
    size_t barrier_sem = GlobalSemaphore(global_sem::barrier).address();
    const uint8_t barrier_sem_noc0_x = get_arg(args::barrier_sem_noc0_x);
    const uint8_t barrier_sem_noc0_y = get_arg(args::barrier_sem_noc0_y);
    const uint32_t num_connections = get_arg(args::num_connections);

    auto unicast_route_id = PacketHeaderPool::allocate_header_n(num_connections);
    auto scatter_route_id = PacketHeaderPool::allocate_header_n(num_connections);
    auto sem_route_id = PacketHeaderPool::allocate_header_n(num_connections);
    tt::tt_fabric::RoutingPlaneConnectionManager fabric_connection;
    // Interleaved and sharded tensors both go through the TensorAccessor.
    auto tensor0_addrgen = TensorAccessor(tensor::dst);
    open_connections(fabric_connection, fabric::routes);

    Noc noc;
    DataflowBuffer dfb0(dfb::in0);
    uint8_t starts[] = {
        static_cast<uint8_t>(start_distance_in_hops_forward), static_cast<uint8_t>(start_distance_in_hops_backward)};
    uint8_t ranges[] = {static_cast<uint8_t>(range_hops_forward), static_cast<uint8_t>(range_hops_backward)};
    if (ranges[0] == 0) {
        starts[0] = starts[1];
        ranges[0] = ranges[1];
    }
    fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        fabric_connection, unicast_route_id, starts, ranges, nullptr, tensor0_page_size);
    fabric_multicast_noc_scatter_write_set_state<
        UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
        fabric_connection,
        scatter_route_id,
        starts,
        ranges,
        NocUnicastScatterCommandHeader({0, 0}, {static_cast<uint16_t>(tensor0_page_size)}),
        tensor0_page_size * 2);

    uint32_t num_total_targets = num_targets_forward_direction + num_targets_backward_direction;

    uint64_t barrier_sem_noc_addr_in_pkt = safe_get_noc_addr(barrier_sem_noc0_x, barrier_sem_noc0_y, barrier_sem, 0);
    fabric_multicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        fabric_connection,
        sem_route_id,
        starts,
        ranges,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            0,  // ignore
            static_cast<uint32_t>(1)});
    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
        fabric_connection,
        sem_route_id,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier_sem_noc_addr_in_pkt, 0});
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), num_total_targets);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), 0);

    // 1. mcast via fabric to remote tensor addresses
    if (is_sender) {
        uint32_t tile_id = tile_id_start;
        while (tile_id < tile_id_end) {
            dfb0.wait_front(packet_size_in_pages);
            size_t l1_read_addr = dfb0.get_read_ptr();

            uint32_t num_pages_read = 0;
            uint32_t num_pages_to_read = std::min(tile_id_end - tile_id, packet_size_in_pages);
            while (num_pages_read < num_pages_to_read) {
                // scatter-write currently only supports up to 2 distinct addresses
                uint32_t num_pages_for_current_packet = std::min<uint32_t>(num_pages_to_read - num_pages_read, 2);
                if (num_pages_for_current_packet == 1) {
                    noc.async_write(
                        CoreLocalMem<uint8_t>(l1_read_addr),
                        tensor0_addrgen,
                        tensor0_page_size,
                        {},
                        {.page_id = tile_id});
                    fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        fabric_connection,
                        unicast_route_id,
                        l1_read_addr,
                        tt::tt_fabric::NocUnicastCommandHeader{
                            linear::addrgen_detail::get_noc_address(tensor0_addrgen, tile_id, 0)});
                    noc.async_writes_flushed();
                    l1_read_addr += tensor0_page_size;
                    tile_id++;
                    num_pages_read++;
                } else if (num_pages_for_current_packet == 2) {
                    noc.async_write(
                        CoreLocalMem<uint8_t>(l1_read_addr),
                        tensor0_addrgen,
                        tensor0_page_size,
                        {},
                        {.page_id = tile_id});
                    noc.async_write(
                        CoreLocalMem<uint8_t>(l1_read_addr + tensor0_page_size),
                        tensor0_addrgen,
                        tensor0_page_size,
                        {},
                        {.page_id = tile_id + 1});
                    fabric_multicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        fabric_connection,
                        scatter_route_id,
                        l1_read_addr,
                        tt::tt_fabric::NocUnicastScatterCommandHeader(
                            {linear::addrgen_detail::get_noc_address(tensor0_addrgen, tile_id, 0),
                             linear::addrgen_detail::get_noc_address(tensor0_addrgen, tile_id + 1, 0)}),
                        tensor0_page_size * 2);
                    noc.async_writes_flushed();
                    l1_read_addr += tensor0_page_size * 2;
                    tile_id += 2;
                    num_pages_read += 2;
                } else {
                    ASSERT(false);
                }
            }
            dfb0.pop_front(packet_size_in_pages);
        }
        // 2. mcast output ready semaphore
        uint64_t out_ready_sem_noc_addr_in_pkt =
            safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem_bank_addr, 0);
        fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            fabric_connection,
            sem_route_id,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
        // increment locally
        uint64_t out_ready_sem_noc_addr =
            safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem_bank_addr);
        noc_semaphore_inc(out_ready_sem_noc_addr, 1);

        // 3. wait for mcast output ready semaphore
        if (wait_output_semaphore) {
            volatile tt_l1_ptr uint32_t* sem_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ready_sem_bank_addr);
            noc_semaphore_wait(sem_ptr, out_ready_sem_wait_value);
        }

        // 4. global semaphore reset
        if (reset_global_semaphore) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ready_sem_bank_addr), 0);
        }

        close_connections(fabric_connection);

        noc.async_write_barrier();
        // Drain the local out_ready increment; the write barrier does not wait for atomics.
        noc.async_atomic_barrier();
    } else {
        if (wait_output_semaphore) {
            volatile tt_l1_ptr uint32_t* sem_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ready_sem_bank_addr);
            noc_semaphore_wait(sem_ptr, out_ready_sem_wait_value);
        }

        // 4. global semaphore reset
        if (reset_global_semaphore) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ready_sem_bank_addr), 0);
        }

        close_connections(fabric_connection);

        noc.async_write_barrier();
    }
}

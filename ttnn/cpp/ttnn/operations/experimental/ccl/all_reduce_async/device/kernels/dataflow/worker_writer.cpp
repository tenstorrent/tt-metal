// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/tensor_accessor.h"
#include "api/buffer_types.hpp"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include <cstdint>
#include <utility>

using address_t = uint32_t;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t packet_size_in_pages = get_arg(args::packet_size_in_pages);
constexpr uint32_t tensor0_page_size = get_arg(args::tensor0_page_size);
constexpr auto forward_route = get_arg(args::forward_route);
constexpr auto backward_route = get_arg(args::backward_route);
constexpr ccl_routing_utils::line_multicast_route_info_t forward_multicast_route_info = {
    .dst_mesh_id = static_cast<uint16_t>(forward_route[0]),
    .dst_chip_id = static_cast<uint16_t>(forward_route[1]),
    .e_num_hops = static_cast<uint16_t>(forward_route[2]),
    .w_num_hops = static_cast<uint16_t>(forward_route[3]),
    .n_num_hops = static_cast<uint16_t>(forward_route[4]),
    .s_num_hops = static_cast<uint16_t>(forward_route[5]),
};
constexpr ccl_routing_utils::line_multicast_route_info_t backward_multicast_route_info = {
    .dst_mesh_id = static_cast<uint16_t>(backward_route[0]),
    .dst_chip_id = static_cast<uint16_t>(backward_route[1]),
    .e_num_hops = static_cast<uint16_t>(backward_route[2]),
    .w_num_hops = static_cast<uint16_t>(backward_route[3]),
    .n_num_hops = static_cast<uint16_t>(backward_route[4]),
    .s_num_hops = static_cast<uint16_t>(backward_route[5]),
};

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    const size_t out_ready_sem_bank_addr = GlobalSemaphore(global_sem::semaphore).address();
    uint32_t num_tiles_per_core = get_arg(args::num_tiles_per_core);
    uint32_t num_tiles_to_read = get_arg(args::num_tiles_to_read);
    // The varargs hold, per output core of this link, its NoC x, then its NoC y, then its buffer shard id.
    uint32_t num_cores = get_arg(args::num_cores);

    Noc noc_obj;
    DataflowBuffer cb0(dfb::src0);
    const auto reduction_buffer = TensorAccessor(tensor::buffer);

    // Open the fabric connection at the same time we build but only start the "open" process and don't
    // require it to finish before exiting because open_finish requires a barrier which can impact performance
    // We do open_finish later - deferred as late as possible
    auto fabric_connection = FabricConnectionManager::build_from_optional_bindings<
        FabricConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
        fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());

    // pre-populate packet headers
    volatile PACKET_HEADER_TYPE* pkt_hdr_forward = PacketHeaderPool::allocate_header();
    volatile PACKET_HEADER_TYPE* pkt_hdr_backward = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_forward, forward_multicast_route_info);
    ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_backward, backward_multicast_route_info);

    if (fabric_connection.is_logically_connected()) {
        fabric_connection.open_finish();
    }

    // 1. mcast via fabric to remote tensor addresses
    uint32_t tiles_read = 0;
    uint32_t shard_tile_id = 0;
    uint32_t core_id = 0;
    uint32_t writer_chip_offset = my_chip_id * num_tiles_per_core * tensor0_page_size;

    while (tiles_read < num_tiles_to_read) {
        uint32_t num_tiles_to_read_this_core = std::min(num_tiles_per_core - shard_tile_id, packet_size_in_pages);
        num_tiles_to_read_this_core = std::min(num_tiles_to_read - tiles_read, num_tiles_to_read_this_core);
        cb0.wait_front(num_tiles_to_read_this_core);
        size_t l1_read_addr = cb0.get_read_ptr();

        const uint64_t noc0_dest_noc_addr = reduction_buffer.get_shard_noc_addr(
            get_vararg(2 * num_cores + core_id), writer_chip_offset + shard_tile_id * tensor0_page_size);

        uint64_t sema_noc_addr =
            safe_get_noc_addr(get_vararg(core_id), get_vararg(num_cores + core_id), out_ready_sem_bank_addr);

        // This issues a flush barrier
        if (shard_tile_id + num_tiles_to_read_this_core >= num_tiles_per_core ||
            tiles_read + num_tiles_to_read_this_core >= num_tiles_to_read) {
            fused_write_atomic_and_advance_local_read_address_for_fabric_write(
                noc_obj,
                noc0_dest_noc_addr,
                pkt_hdr_forward,
                pkt_hdr_backward,
                fabric_connection,
                l1_read_addr,
                num_tiles_to_read_this_core * tensor0_page_size,
                sema_noc_addr,
                static_cast<uint32_t>(1),
                false);
            noc_obj.async_writes_flushed();
        } else {
            write_and_advance_local_read_address_for_fabric_write(
                noc_obj,
                noc0_dest_noc_addr,
                pkt_hdr_forward,
                pkt_hdr_backward,
                fabric_connection,
                l1_read_addr,
                num_tiles_to_read_this_core * tensor0_page_size);
        }

        tiles_read += num_tiles_to_read_this_core;
        shard_tile_id += num_tiles_to_read_this_core;
        if (shard_tile_id >= num_tiles_per_core) {
            shard_tile_id = 0;
            core_id++;
        }
        cb0.pop_front(num_tiles_to_read_this_core);
    }

    // 2. local semaphore increment
    // Device 2.0 migration: legacy primitive retained: out_ready_sem_bank_addr is the address of a GlobalSemaphore.
    // Semaphore<> binds to per-program ids via get_semaphore<>(id), so it cannot wrap a GlobalSemaphore.
    for (uint32_t i = 0; i < core_id; i++) {
        noc_semaphore_inc(safe_get_noc_addr(get_vararg(i), get_vararg(num_cores + i), out_ready_sem_bank_addr), 1);
    }
    if (fabric_connection.is_logically_connected()) {
        fabric_connection.close_start();
    }
    if (fabric_connection.is_logically_connected()) {
        fabric_connection.close_finish();
    }

    noc_obj.async_write_barrier();
}

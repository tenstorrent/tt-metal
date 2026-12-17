// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
constexpr bool direction = get_arg(args::direction);  // 1 is forward, 0 is backward

void kernel_main() {
    const uint8_t op_semaphore_noc0_x = get_arg(args::op_semaphore_noc0_x);
    const uint8_t op_semaphore_noc0_y = get_arg(args::op_semaphore_noc0_y);
    size_t op_semaphore = GlobalSemaphore(global_sem::op_semaphore).address();

    const uint8_t pre_op_barrier_semaphore_noc0_x = get_arg(args::pre_op_barrier_semaphore_noc0_x);
    const uint8_t pre_op_barrier_semaphore_noc0_y = get_arg(args::pre_op_barrier_semaphore_noc0_y);
    size_t pre_op_barrier_semaphore = GlobalSemaphore(global_sem::pre_op_barrier_semaphore).address();

    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);

    const auto intermediate_slice_0_tensor_accesor = TensorAccessor(tensor::intermediate_0);
    const auto intermediate_slice_1_tensor_accesor = TensorAccessor(tensor::intermediate_1);
    const auto intermediate_slice_2_tensor_accesor = TensorAccessor(tensor::intermediate_2);
    const auto intermediate_slice_3_tensor_accesor = TensorAccessor(tensor::intermediate_3);
    const auto intermediate_slice_4_tensor_accesor = TensorAccessor(tensor::intermediate_4);
    const auto intermediate_slice_5_tensor_accesor = TensorAccessor(tensor::intermediate_5);
    const auto intermediate_slice_6_tensor_accesor = TensorAccessor(tensor::intermediate_6);
    const auto intermediate_slice_7_tensor_accesor = TensorAccessor(tensor::intermediate_7);
    auto output_tensor_accessor = TensorAccessor(tensor::output);
    // This core's shard of the first slice of the walk: it is sent as is, without a reduction.
    const LocalTensorAccessor<uint32_t> first_slice(tensor::first_slice);
    uint32_t first_slice_l1_read_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(first_slice.local_mem()));

    DataflowBuffer compute_dfb(dfb::compute);

    // connect to fabric
    tt::tt_fabric::RoutingPlaneConnectionManager fabric_connection;
    constexpr uint32_t num_connections = 1;
    open_connections(fabric_connection, fabric::route);

    // pre-populate packet headers
    auto unicast_scatter_write_route_id = PacketHeaderPool::allocate_header_n(num_connections);
    auto unicast_sem_inc_route_id = PacketHeaderPool::allocate_header_n(num_connections);

    uint8_t unicast_num_hops[] = {static_cast<uint8_t>(1)};

    // execute pre op barrier send phase
    uint64_t pre_op_barrier_semaphore_noc_address = safe_get_noc_addr(
        pre_op_barrier_semaphore_noc0_x, pre_op_barrier_semaphore_noc0_y, pre_op_barrier_semaphore, 0);
    fabric_unicast_noc_unicast_atomic_inc(
        fabric_connection,
        unicast_sem_inc_route_id,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{pre_op_barrier_semaphore_noc_address, 1, false},
        unicast_num_hops);

    // set state for scatter write and op semaphore
    uint64_t op_semaphore_noc_address = safe_get_noc_addr(op_semaphore_noc0_x, op_semaphore_noc0_y, op_semaphore, 0);
    fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
        fabric_connection,
        unicast_scatter_write_route_id,
        unicast_num_hops,
        tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
            {0, 0}, op_semaphore_noc_address, {static_cast<uint16_t>(page_size)}, 1, true),
        page_size * 2);

    // execute pre op barrier wait phase
    // Device 2.0 migration: legacy primitives retained, pre_op_barrier_semaphore is a GlobalSemaphore address.
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pre_op_barrier_semaphore), 1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pre_op_barrier_semaphore), 0);

    Noc noc_obj;
    int slice_idx = direction ? my_chip_id - 1 : my_chip_id + 1;
    for (uint32_t i = 0; i < ring_size; ++i) {
        uint32_t actual_slice_idx;
        if (direction) {
            actual_slice_idx = slice_idx < 0 ? slice_idx + ring_size : slice_idx;
        } else {
            actual_slice_idx = slice_idx >= (int)ring_size ? (uint32_t)slice_idx - ring_size : (uint32_t)slice_idx;
        }

        uint32_t tiles_read = start_tiles_read;
        uint32_t tiles_to_read = start_tiles_to_read;
        if (i < (ring_size - 1)) {
            while (tiles_read < tiles_to_read) {
                uint64_t intermediate_slice_noc_address_one;
                uint64_t intermediate_slice_noc_address_two;
                switch (actual_slice_idx) {
                    case 0:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_0_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_0_tensor_accesor, tiles_read++, 0);
                        break;
                    case 1:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_1_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_1_tensor_accesor, tiles_read++, 0);
                        break;
                    case 2:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_2_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_2_tensor_accesor, tiles_read++, 0);
                        break;
                    case 3:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_3_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_3_tensor_accesor, tiles_read++, 0);
                        break;
                    case 4:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_4_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_4_tensor_accesor, tiles_read++, 0);
                        break;
                    case 5:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_5_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_5_tensor_accesor, tiles_read++, 0);
                        break;
                    case 6:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_6_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_6_tensor_accesor, tiles_read++, 0);
                        break;
                    case 7:
                        intermediate_slice_noc_address_one = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_7_tensor_accesor, tiles_read++, 0);
                        intermediate_slice_noc_address_two = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_slice_7_tensor_accesor, tiles_read++, 0);
                        break;
                }

                // op hardcoded for each worker handling even multiple of 2 tiles, so always use scatter_write
                if (i != 0) {
                    compute_dfb.wait_front(tile_granularity);
                }
                uint32_t intermediate_slice_l1_read_addr =
                    i == 0 ? first_slice_l1_read_addr : compute_dfb.get_read_ptr();
                fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs>(
                    fabric_connection,
                    unicast_scatter_write_route_id,
                    intermediate_slice_l1_read_addr,
                    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                        {intermediate_slice_noc_address_one, intermediate_slice_noc_address_two},
                        op_semaphore_noc_address,
                        {static_cast<uint16_t>(page_size)},
                        1,
                        true));

                noc_obj.async_writes_flushed();
                if (i != 0) {
                    compute_dfb.pop_front(tile_granularity);
                } else {
                    first_slice_l1_read_addr += tile_granularity * page_size;
                }
            }
        } else {
            while (tiles_read < tiles_to_read) {
                compute_dfb.wait_front(tile_granularity);
                uint32_t output_l1_read_addr = compute_dfb.get_read_ptr();
                for (uint32_t j = 0; j < tile_granularity; ++j) {
                    noc_obj.async_write(
                        CoreLocalMem<uint32_t>(output_l1_read_addr),
                        output_tensor_accessor,
                        page_size,
                        {},
                        {.page_id = tiles_read});
                    output_l1_read_addr += page_size;
                    tiles_read++;
                }

                noc_obj.async_writes_flushed();
                compute_dfb.pop_front(tile_granularity);
            }
        }

        // next slice idx
        if (direction) {
            slice_idx--;
        } else {
            slice_idx++;
        }
    }

    close_connections(fabric_connection);

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();
}

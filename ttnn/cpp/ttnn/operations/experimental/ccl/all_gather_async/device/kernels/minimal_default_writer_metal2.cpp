// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/kernels/all_gather_worker_split.hpp"
#include <cstdint>
#include <utility>
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "api/tensor/noc_traits.h"

using ttnn::ccl::Topology;
using namespace tt::tt_fabric::linear::experimental;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t my_chip_id = get_arg(args::my_chip_id);
constexpr uint32_t num_tiles_to_write_per_packet = get_arg(args::num_tiles_to_write_per_packet);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_targets_forward_direction = get_arg(args::num_targets_forward_direction);
constexpr uint32_t num_targets_backward_direction = get_arg(args::num_targets_backward_direction);
constexpr Topology topology = static_cast<Topology>(get_arg(args::topology));
constexpr uint32_t gather_dim = get_arg(args::gather_dim);
constexpr uint32_t input_batch_head_count = get_arg(args::input_batch_head_count);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t input_tensor_C = get_arg(args::input_tensor_C);
constexpr uint32_t output_tensor_Wt = get_arg(args::output_tensor_Wt);
constexpr uint32_t output_tensor_C = get_arg(args::output_tensor_C);
constexpr uint32_t reverse = get_arg(args::reverse_order) == 1;
constexpr uint32_t barrier_target_count = get_arg(args::barrier_target_count);
constexpr uint32_t direction = get_arg(args::direction);  // 0 is forward, 1 is backward

template <typename Route>
constexpr ccl_routing_utils::line_unicast_route_info_t to_unicast_route_info(const Route& route) {
    return {.dst_mesh_id = static_cast<uint16_t>(route[0]), .dst_chip_id = static_cast<uint16_t>(route[1])};
}
template <typename Route>
constexpr ccl_routing_utils::line_multicast_route_info_t to_multicast_route_info(const Route& route) {
    return {
        .dst_mesh_id = static_cast<uint16_t>(route[0]),
        .dst_chip_id = static_cast<uint16_t>(route[1]),
        .e_num_hops = static_cast<uint16_t>(route[2]),
        .w_num_hops = static_cast<uint16_t>(route[3]),
        .n_num_hops = static_cast<uint16_t>(route[4]),
        .s_num_hops = static_cast<uint16_t>(route[5])};
}

constexpr ccl_routing_utils::line_unicast_route_info_t forward_unicast_route_info =
    to_unicast_route_info(get_arg(args::forward_unicast_route));
constexpr ccl_routing_utils::line_multicast_route_info_t forward_barrier_multicast_route_info =
    to_multicast_route_info(get_arg(args::forward_barrier_route));
constexpr ccl_routing_utils::line_unicast_route_info_t backward_unicast_route_info =
    to_unicast_route_info(get_arg(args::backward_unicast_route));
constexpr ccl_routing_utils::line_multicast_route_info_t backward_barrier_multicast_route_info =
    to_multicast_route_info(get_arg(args::backward_barrier_route));

namespace detail {

constexpr bool valid_targets_forward() {
    if constexpr (num_targets_forward_direction) {
        return (direction == 0);
    } else {
        return false;
    }
}

constexpr bool valid_targets_backward() {
    if constexpr (num_targets_backward_direction) {
        return (direction == 1);
    } else {
        return false;
    }
}

constexpr bool valid_targets() {
    if constexpr (num_targets_backward_direction + num_targets_forward_direction == 0) {
        return false;
    } else {
        return (valid_targets_forward() || valid_targets_backward());
    }
}
}  // namespace detail
void kernel_main() {
    ///////////////////////////////////////////////////
    // RUNTIME ARGS
    ///////////////////////////////////////////////////

    // Input rows in tiles is the one runtime length word; the output row count follows from the gather dim.
    const uint32_t input_tensor_Ht = get_arg(args::input_tensor_Ht);
    const uint32_t output_tensor_Ht = gather_dim == 2 ? input_tensor_Ht * ring_size : input_tensor_Ht;
    const uint8_t out_ready_sem_noc0_x = get_arg(args::out_ready_sem_noc0_x);
    const uint8_t out_ready_sem_noc0_y = get_arg(args::out_ready_sem_noc0_y);

    const uint8_t opposite_core_sem_noc0_x = get_arg(args::opposite_core_sem_noc0_x);
    const uint8_t opposite_core_sem_noc0_y = get_arg(args::opposite_core_sem_noc0_y);

    GlobalSemaphore out_ready_sem(global_sem::out_ready);  // this direction's semaphore
    const auto global_worker_id = get_arg(args::global_worker_id);
    const auto global_worker_count = get_arg(args::global_worker_count);
    const auto chunks_per_sync_or_zero = get_arg(args::chunks_per_sync);
    const AllGatherWorkerSplit split = all_gather_worker_split(
        global_worker_id,
        global_worker_count,
        input_tensor_Ht,
        input_tensor_Wt,
        output_tensor_Wt,
        num_tiles_to_write_per_packet,
        chunks_per_sync_or_zero);
    const uint32_t input_tile_id_start = split.input_tile_id_start;
    const uint32_t input_tile_id_end = split.input_tile_id_end;
    const uint32_t start_pages_read_in_row = split.start_pages_read_in_row;
    const uint32_t start_row_offset = split.start_row_offset;
    const uint32_t chunks_per_sync = split.chunks_per_sync;
    const auto& unicast_route_info = (direction == 0) ? forward_unicast_route_info : backward_unicast_route_info;
    const auto& barrier_multicast_route_info =
        (direction == 0) ? forward_barrier_multicast_route_info : backward_barrier_multicast_route_info;

    const auto output_addrgen = TensorAccessor(tensor::output);
    // Consecutive tiles of a row sit side by side in a shard, so the forwarding loop looks up an address once per such
    // run.
    const bool output_has_page_runs = output_addrgen.contiguous_page_stride() == 1;

    // The host binds this direction's mux when several workers share it (USE_WORKER_MUX), else a connection straight to
    // the router. The writer of a direction with no neighbor binds neither and never sends.
#ifdef USE_WORKER_MUX
    constexpr auto& mux_token = fabric_mux::v1::mux;
    // Waits for the mux to be ready to accept connections.
    auto mux_connection =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);
    auto* fabric_direction_connection = &mux_connection;
#else
    auto fabric_connection = FabricConnectionManager::build_from_optional_bindings(
        fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());
#endif
    Noc noc_obj;
    DataflowBuffer in0(dfb::in0);

#ifdef USE_WORKER_MUX
    tt::tt_fabric::fabric_client_connect(*fabric_direction_connection);
#else
    fabric_connection.open();

    // An edge device of a line has no neighbour in one direction, so the connection manager holds
    // no sender for it and get_{forward,backward}_connection() would trip its own ASSERT. Every send
    // below is already gated on detail::valid_targets() (see the comment there: the writers
    // at the end of the line pointing outward do not send over fabric), and teardown closes the
    // manager rather than this pointer, so leave it null in that case.
    auto* fabric_direction_connection =
        direction
            ? (fabric_connection.has_backward_connection() ? &fabric_connection.get_backward_connection() : nullptr)
            : (fabric_connection.has_forward_connection() ? &fabric_connection.get_forward_connection() : nullptr);
#endif
    // pre-populate packet headers
    auto pkt_scatter_hdr = PacketHeaderPool::allocate_header();
    auto pkt_unicast_hdr = PacketHeaderPool::allocate_header();
    auto pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();

#ifdef USE_BARRIER_SEM
    {
        GlobalSemaphore barrier_sem(global_sem::barrier);
        if (detail::valid_targets()) {
            // only initialize if we're actually going to send something over fabric

            ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_sem_inc, barrier_multicast_route_info);
            fabric_multicast_noc_unicast_atomic_inc_set_state<
                UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
                pkt_hdr_sem_inc,
                static_cast<uint8_t>(barrier_multicast_route_info.start_distance_in_hops),
                static_cast<uint8_t>(barrier_multicast_route_info.range_hops),
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                    0,  // ignore
                    static_cast<uint32_t>(1)});

            if constexpr (topology == Topology::Linear) {
                // multicast to both the forward and backward worker on all devices that you write to.
                // this only executes if the worker actually sends something over fabric (i.e. the writers
                // on the end of the line pointing outward don't issue sem incs)

                // device going in the same direction
                uint64_t same_direction_barrier_sem_noc_addr_in_pkt =
                    safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, barrier_sem.address(), 0);
                fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{same_direction_barrier_sem_noc_addr_in_pkt, 0});

                // device going in the opposite direction
                uint64_t opposite_direction_barrier_sem_noc_addr_in_pkt =
                    safe_get_noc_addr(opposite_core_sem_noc0_x, opposite_core_sem_noc0_y, barrier_sem.address(), 0);
                fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{opposite_direction_barrier_sem_noc_addr_in_pkt, 0});

            } else if constexpr (topology == Topology::Ring) {
                // multicast to entire ring of workers going in the same direction
                uint64_t barrier_sem_noc_addr_in_pkt =
                    safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, barrier_sem.address(), 0);
                fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier_sem_noc_addr_in_pkt, 0});
            } else {
                ASSERT(false);
            }
        }

        barrier_sem.wait_min(barrier_target_count);
        barrier_sem.set(0);
    }
#endif

    uint32_t slice_writes = 0;
    bool split_forwarding_enabled = false;
    if constexpr (topology == Topology::Ring) {
        if (ring_size % 2 == 0 && ring_size > 2 &&
            input_tile_id_end - input_tile_id_start >= 2) {  // if ring size is even, we need to write the first half of
                                                             // the tiles, otherwise we write the entire packet
            split_forwarding_enabled = true;
        }
    }

    // Write out the local slice to both DRAM and forward and backward
    uint32_t pages_read_in_row = start_pages_read_in_row;
    uint32_t row_offset = start_row_offset;
    uint32_t tiles_read = input_tile_id_start;
    uint32_t tiles_to_read = input_tile_id_end;

    uint32_t position = my_chip_id;
    if constexpr (reverse) {
        position = (ring_size - 1) - my_chip_id;
    }

    uint32_t tile_id_start;
    if constexpr (gather_dim == 3) {
        tile_id_start = position * input_tensor_Wt;
    } else if constexpr (gather_dim == 2) {
        tile_id_start = position * input_tensor_Ht * input_tensor_Wt;
    } else if constexpr (gather_dim == 1) {
        tile_id_start = position * input_tensor_C * input_tensor_Ht * input_tensor_Wt;
    } else {
        tile_id_start = position * input_batch_head_count * input_tensor_Ht * input_tensor_Wt;
    }

    // only initialize if we're actually going to send something over fabric
    if (detail::valid_targets()) {
        // A one-tile packet uses the unicast header below, but the scatter header is still pre-populated for
        // the shared packet-state setup. Scatter writes require at least two chunks, so seed that otherwise-unused
        // header with the minimum valid chunk count rather than the one-tile unicast packet size.
        constexpr uint32_t scatter_header_chunk_count = num_tiles_to_write_per_packet < NOC_SCATTER_WRITE_MIN_CHUNKS
                                                            ? NOC_SCATTER_WRITE_MIN_CHUNKS
                                                            : num_tiles_to_write_per_packet;
        static_assert(
            scatter_header_chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS, "tiles per packet > 4 is unsupported");
        uint64_t dummy_addrs[4] = {0, 0, 0, 0};
        uint16_t chunk_sizes[3] = {page_size, page_size, page_size};
        fabric_unicast_noc_scatter_write_set_state<
            UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
            pkt_scatter_hdr,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            NocUnicastScatterCommandHeader(dummy_addrs, chunk_sizes, scatter_header_chunk_count),
            page_size * scatter_header_chunk_count);

        fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
            pkt_unicast_hdr, static_cast<uint8_t>(unicast_route_info.distance_in_hops), nullptr, page_size);

        fabric_unicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            pkt_hdr_sem_inc,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                0,  // ignore
                static_cast<uint32_t>(1)});
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_scatter_hdr, unicast_route_info);
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_unicast_hdr, unicast_route_info);
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);
    }

    uint64_t out_ready_sem_noc_addr_in_pkt =
        safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem.address(), 0);
    uint32_t num_channels_processed_in_current_batch = 0;
    uint32_t chunk_count = 0;

    for (uint32_t bh_idx = 0; bh_idx < input_batch_head_count; bh_idx++) {
        chunk_count = 0;
        while (tiles_read < tiles_to_read) {
            uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
            uint32_t tiles_to_put_in_current_packet = std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);

            in0.wait_front(num_tiles_to_write_per_packet);
            size_t l1_read_addr = in0.get_read_ptr();

            uint16_t chunk_sizes[3] = {page_size, page_size, page_size};
            uint64_t noc_addrs[4] = {0, 0, 0, 0};
            uint64_t local_noc_addrs[4] = {0, 0, 0, 0};
            for (uint32_t i = 0; i < tiles_to_put_in_current_packet; i++) {
                uint32_t tile_id = tile_id_start + row_offset + pages_read_in_row;
                pages_read_in_row++;
                if (pages_read_in_row >= input_tensor_Wt) {
                    row_offset += output_tensor_Wt;
                    pages_read_in_row = 0;
                }

                noc_addrs[i] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(output_addrgen, tile_id, 0);
                local_noc_addrs[i] = output_addrgen.get_noc_addr(tile_id);
            }

            if (direction == 1) {
                if constexpr (num_targets_backward_direction) {
                    if (tiles_to_put_in_current_packet > 1) {
                        fabric_unicast_noc_scatter_write_with_state<
                            UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::ChunkSizes |
                            UnicastScatterWriteUpdateMask::PayloadSize>(
                            fabric_direction_connection,
                            pkt_scatter_hdr,
                            l1_read_addr,
                            NocUnicastScatterCommandHeader(noc_addrs, chunk_sizes, tiles_to_put_in_current_packet),
                            page_size * tiles_to_put_in_current_packet);
                    } else {
                        fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                            fabric_direction_connection,
                            pkt_unicast_hdr,
                            l1_read_addr,
                            NocUnicastCommandHeader{noc_addrs[0]});
                    }
                }

                for (uint32_t i = 0; i < tiles_to_put_in_current_packet; i++) {
                    noc_obj.async_write(
                        CoreLocalMem<uint32_t>(l1_read_addr + i * page_size),
                        PrecomposedUnicastEndpoint{},
                        page_size,
                        {},
                        {.noc_addr = local_noc_addrs[i]});
                }
                noc_obj.async_write_barrier();
            } else {
                if constexpr (num_targets_forward_direction) {
                    if (tiles_to_put_in_current_packet > 1) {
                        fabric_unicast_noc_scatter_write_with_state<
                            UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::ChunkSizes |
                            UnicastScatterWriteUpdateMask::PayloadSize>(
                            fabric_direction_connection,
                            pkt_scatter_hdr,
                            l1_read_addr,
                            NocUnicastScatterCommandHeader(noc_addrs, chunk_sizes, tiles_to_put_in_current_packet),
                            page_size * tiles_to_put_in_current_packet);
                    } else {
                        fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                            fabric_direction_connection,
                            pkt_unicast_hdr,
                            l1_read_addr,
                            NocUnicastCommandHeader{noc_addrs[0]});
                    }
                }
            }
            tiles_read += tiles_to_put_in_current_packet;

            noc_obj.async_writes_flushed();

            in0.pop_front(num_tiles_to_write_per_packet);

            chunk_count++;
            if (chunk_count % chunks_per_sync == 0) {
                // 2. unicast output ready semaphore
                if (detail::valid_targets()) {
                    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        fabric_direction_connection,
                        pkt_hdr_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
                }
            }
            noc_obj.async_writes_flushed();
        }

        if (chunk_count % chunks_per_sync != 0) {
            // Write the unicast packet
            if (detail::valid_targets()) {
                fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
            }
        }

        num_channels_processed_in_current_batch++;
        if (gather_dim == 1 && num_channels_processed_in_current_batch == input_tensor_C) {
            tile_id_start += output_tensor_Wt * output_tensor_Ht * (output_tensor_C - input_tensor_C + 1);
        } else {
            tile_id_start += output_tensor_Wt * output_tensor_Ht;
        }

        if (num_channels_processed_in_current_batch == input_tensor_C) {
            num_channels_processed_in_current_batch = 0;
        }

        tiles_read = input_tile_id_start;
        tiles_to_read = input_tile_id_end;
        pages_read_in_row = start_pages_read_in_row;
        row_offset = start_row_offset;
    }

    uint32_t writes_expected = 0;
    if constexpr (topology == Topology::Linear) {
        if (detail::valid_targets_backward()) {
            writes_expected = num_targets_forward_direction;
        } else if (detail::valid_targets_forward()) {
            writes_expected = num_targets_backward_direction;
        }
    } else if constexpr (topology == Topology::Ring) {
        if (direction == 1) {
            writes_expected = num_targets_backward_direction - 1;
            if (split_forwarding_enabled) {
                writes_expected++;  // Backward worker will also forward 1 slice (but only half of it)
            }
        } else {
            writes_expected = num_targets_forward_direction - 1;
            // For 4-device ring, forward worker will only send half of last slice
        }
    }

    while (slice_writes < writes_expected) {
        // Direction == backward
        // Did I get something from my left to send to my right?
        // In the linear case, I expect num_targets_backward_direction slices from the left, and check if I have a
        // neighbor to the right
        // In the ring case, I expect to write to the right num_forward_target times
        // Direction == forward
        // Did I get something from my right to send to my left?
        // In the linear case, I expect num_targets_forward_direction slices from the right, and check if I have a
        // neighbor to the left
        // In the ring case, I expect to write to the left num_backward_target times

        // Check if this is the last slice for split-forwarding
        bool is_last_slice = (slice_writes == writes_expected - 1);

        int slice_chip_id;
        uint32_t actual_slice_chip_id;
        if (direction == 1) {
            slice_chip_id = my_chip_id + slice_writes + 1;
            actual_slice_chip_id = (slice_chip_id >= (int)ring_size) ? slice_chip_id - ring_size : slice_chip_id;
        } else {
            slice_chip_id = my_chip_id - slice_writes - 1;
            actual_slice_chip_id = (slice_chip_id < 0) ? ring_size + slice_chip_id : slice_chip_id;
        }
        if constexpr (reverse) {
            actual_slice_chip_id = (ring_size - 1) - actual_slice_chip_id;
        }
        uint32_t tiles_read = input_tile_id_start;
        uint32_t tiles_to_read = input_tile_id_end;
        uint32_t tile_id_start;
        uint32_t row_offset = start_row_offset;
        uint32_t pages_read_in_row = start_pages_read_in_row;
        uint32_t slice_Wt = input_tensor_Wt;
        uint32_t stride_Wt = output_tensor_Wt;

        if (split_forwarding_enabled && is_last_slice) {
            uint32_t total_tiles = input_tile_id_end - input_tile_id_start;
            uint32_t first_half_tiles = total_tiles / 2;

            if (direction == 0) {
                // Forward worker: only forward first half
                tiles_to_read = input_tile_id_start + first_half_tiles;
            } else {
                // Backward worker: skip first half, forward second half
                tiles_read = input_tile_id_start + first_half_tiles;

                // Adjust starting position for tiles
                uint32_t tiles_to_skip = first_half_tiles;
                while (tiles_to_skip > 0) {
                    if (tiles_to_skip < slice_Wt - pages_read_in_row) {
                        pages_read_in_row += tiles_to_skip;
                        tiles_to_skip = 0;
                    } else {
                        tiles_to_skip -= (slice_Wt - pages_read_in_row);
                        row_offset += stride_Wt;
                        pages_read_in_row = 0;
                    }
                }
            }
        }
        if constexpr (gather_dim == 3) {
            tile_id_start = actual_slice_chip_id * input_tensor_Wt;
        } else if constexpr (gather_dim == 2) {
            tile_id_start = actual_slice_chip_id * input_tensor_Ht * input_tensor_Wt;
        } else if constexpr (gather_dim == 1) {
            tile_id_start = actual_slice_chip_id * input_tensor_C * input_tensor_Ht * input_tensor_Wt;
        } else {
            tile_id_start = actual_slice_chip_id * input_batch_head_count * input_tensor_Ht * input_tensor_Wt;
        }

        num_channels_processed_in_current_batch = 0;
        for (uint32_t bh_idx = 0; bh_idx < input_batch_head_count; bh_idx++) {
            chunk_count = 0;
            uint64_t run_noc_addr = 0;
            uint32_t run_pages_left = 0;

            while (tiles_read < tiles_to_read) {
                uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                uint32_t tiles_to_put_in_current_packet =
                    std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);

                in0.wait_front(num_tiles_to_write_per_packet);
                size_t l1_read_addr = in0.get_read_ptr();

                uint16_t chunk_sizes[3] = {page_size, page_size, page_size};
                uint64_t noc_addrs[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < tiles_to_put_in_current_packet; i++) {
                    if (run_pages_left == 0) {
                        const uint32_t tile_id = tile_id_start + row_offset + pages_read_in_row;
                        const uint32_t row_end = tile_id + slice_Wt - pages_read_in_row;
                        run_noc_addr =
                            tt::tt_fabric::linear::addrgen_detail::get_noc_address(output_addrgen, tile_id, 0);
                        run_pages_left =
                            output_has_page_runs ? output_addrgen.num_contiguous_pages(tile_id, row_end) : 1;
                    }
                    noc_addrs[i] = run_noc_addr;
                    run_noc_addr += output_addrgen.get_aligned_page_size();
                    run_pages_left--;
                    pages_read_in_row++;
                    if (pages_read_in_row >= slice_Wt) {
                        row_offset += stride_Wt;
                        pages_read_in_row = 0;
                    }
                }
                if (tiles_to_put_in_current_packet > 1) {
                    fabric_unicast_noc_scatter_write_with_state<
                        UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::ChunkSizes |
                        UnicastScatterWriteUpdateMask::PayloadSize>(
                        fabric_direction_connection,
                        pkt_scatter_hdr,
                        l1_read_addr,
                        NocUnicastScatterCommandHeader(noc_addrs, chunk_sizes, tiles_to_put_in_current_packet),
                        page_size * tiles_to_put_in_current_packet);
                } else {
                    fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        fabric_direction_connection,
                        pkt_unicast_hdr,
                        l1_read_addr,
                        NocUnicastCommandHeader{noc_addrs[0]});
                }

                tiles_read += tiles_to_put_in_current_packet;

                noc_obj.async_writes_flushed();

                in0.pop_front(num_tiles_to_write_per_packet);

                chunk_count++;
                if (chunk_count % chunks_per_sync == 0) {
                    // 2. unicast output ready semaphore
                    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        fabric_direction_connection,
                        pkt_hdr_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
                }
                noc_obj.async_writes_flushed();
            }

            if (chunk_count % chunks_per_sync != 0) {
                // 2. unicast output ready semaphore
                fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
            }

            num_channels_processed_in_current_batch++;
            if (gather_dim == 1 && num_channels_processed_in_current_batch == input_tensor_C) {
                tile_id_start += output_tensor_Wt * output_tensor_Ht * (output_tensor_C - input_tensor_C + 1);
            } else {
                tile_id_start += output_tensor_Wt * output_tensor_Ht;
            }

            if (num_channels_processed_in_current_batch == input_tensor_C) {
                num_channels_processed_in_current_batch = 0;
            }

            // Reset for next batch, but respect split slice boundaries
            tiles_read = input_tile_id_start;
            tiles_to_read = input_tile_id_end;
            row_offset = start_row_offset;
            pages_read_in_row = start_pages_read_in_row;
            if (split_forwarding_enabled && is_last_slice) {
                uint32_t total_tiles = input_tile_id_end - input_tile_id_start;
                uint32_t first_half_tiles = total_tiles / 2;
                if (direction == 0) {
                    tiles_to_read = input_tile_id_start + first_half_tiles;
                } else {
                    tiles_read = input_tile_id_start + first_half_tiles;
                    // Re-adjust position for second half
                    uint32_t tiles_to_skip = first_half_tiles;
                    while (tiles_to_skip > 0) {
                        if (tiles_to_skip < slice_Wt - pages_read_in_row) {
                            pages_read_in_row += tiles_to_skip;
                            tiles_to_skip = 0;
                        } else {
                            tiles_to_skip -= (slice_Wt - pages_read_in_row);
                            row_offset += stride_Wt;
                            pages_read_in_row = 0;
                        }
                    }
                }
            }
        }
        slice_writes++;
    }

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();
#ifdef USE_WORKER_MUX
    tt::tt_fabric::fabric_client_disconnect(*fabric_direction_connection);
    tt::tt_fabric::fabric_endpoint_terminate(mux_token);
#else
    if (fabric_connection.is_logically_connected()) {
        fabric_connection.close();
    }
#endif
    noc_obj.async_write_barrier();
}

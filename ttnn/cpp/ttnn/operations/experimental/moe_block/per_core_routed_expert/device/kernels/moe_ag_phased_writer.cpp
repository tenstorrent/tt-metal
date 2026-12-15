// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The minimal default all-gather's writer (all_gather_async/device/kernels/minimal_default_writer.cpp: ring,
// interleaved output, no fused-op signaling) run for two tensors in a row over the same fabric connection: phase 0 the
// all-gather's own tensor, then phase 1 a second tensor of the same page size gathered on dim 2 (moe_ag_phased_reader.cpp
// has the common args). The fabric connection, packet headers and the start barrier are set up once.

#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/kernels/all_gather_worker_split.hpp"
#include <cstdint>
#include <utility>
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "api/tensor/noc_traits.h"

using address_t = uint32_t;
using ttnn::ccl::Topology;
using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t ring_size = get_compile_time_arg_val(0);
constexpr uint32_t my_chip_id = get_compile_time_arg_val(1);
constexpr uint32_t cb_output_id = get_compile_time_arg_val(2);
constexpr uint32_t num_tiles_to_write_per_packet = get_compile_time_arg_val(3);
constexpr uint32_t page_size = get_compile_time_arg_val(4);
constexpr uint32_t num_targets_forward_direction = get_compile_time_arg_val(5);
constexpr uint32_t num_targets_backward_direction = get_compile_time_arg_val(6);
constexpr Topology topology = static_cast<Topology>(get_compile_time_arg_val(7));
constexpr uint32_t gather_dim = get_compile_time_arg_val(8);
constexpr uint32_t input_batch_head_count0 = get_compile_time_arg_val(9);
constexpr uint32_t input_tensor_Wt0 = get_compile_time_arg_val(10);
constexpr uint32_t input_tensor_C0 = get_compile_time_arg_val(11);
constexpr uint32_t output_tensor_Wt0 = get_compile_time_arg_val(12);
constexpr uint32_t output_tensor_C0 = get_compile_time_arg_val(13);
constexpr bool fuse_op = get_compile_time_arg_val(14);
constexpr uint32_t reverse = get_compile_time_arg_val(15) == 1;
constexpr uint32_t barrier_target_count = get_compile_time_arg_val(16);
static_assert(!fuse_op && !reverse && topology == Topology::Ring, "the phased all-gather: plain ring only");
#ifdef USE_WORKER_MUX
constexpr uint8_t fabric_mux_num_buffers_per_channel = get_compile_time_arg_val(17);
constexpr size_t fabric_mux_channel_buffer_size_bytes = get_compile_time_arg_val(18);
constexpr uint32_t fabric_mux_l1_base_semaphore_id = get_compile_time_arg_val(19);
constexpr size_t fabric_mux_termination_signal_offset = get_compile_time_arg_val(20);
constexpr uint32_t num_mux_clients = get_compile_time_arg_val(21);
constexpr uint32_t rt_arg_count = 22;
#else
constexpr uint32_t rt_arg_count = 17;
#endif

constexpr ccl_routing_utils::line_unicast_route_info_t forward_unicast_route_info =
    ccl_routing_utils::get_line_unicast_route_info_from_args<rt_arg_count>();
constexpr ccl_routing_utils::line_multicast_route_info_t forward_barrier_multicast_route_info =
    ccl_routing_utils::get_line_multicast_route_info_from_args<
        rt_arg_count + ccl_routing_utils::num_line_unicast_args>();
constexpr ccl_routing_utils::line_unicast_route_info_t backward_unicast_route_info =
    ccl_routing_utils::get_line_unicast_route_info_from_args<
        rt_arg_count + ccl_routing_utils::num_line_unicast_args + ccl_routing_utils::num_line_multicast_args>();
constexpr ccl_routing_utils::line_multicast_route_info_t backward_barrier_multicast_route_info =
    ccl_routing_utils::get_line_multicast_route_info_from_args<
        rt_arg_count + 2 * ccl_routing_utils::num_line_unicast_args + ccl_routing_utils::num_line_multicast_args>();
inline constexpr uint32_t output_args_start_idx =
    rt_arg_count + 2 * (ccl_routing_utils::num_line_unicast_args + ccl_routing_utils::num_line_multicast_args);
constexpr auto output_tensor_args = TensorAccessorArgs<output_args_start_idx>();

constexpr uint32_t P1 = ttnn::ccl::AllGatherCommonArgs::count;  // the later phases (moe_ag_phased_reader.cpp)
constexpr uint32_t PHASE_ARGS = 7;

struct Phase {
    uint32_t output_address;
    uint32_t gather_dim, batch_head_count, input_Wt, input_C, output_Wt, output_C, input_Ht;
};

constexpr bool has_targets(bool direction) {
    return direction ? num_targets_backward_direction != 0 : num_targets_forward_direction != 0;
}

// The phase's local slice to the output (backward worker) and both neighbours, then the slices it forwards.
template <typename Conn, typename Hdr>
FORCE_INLINE void run_phase(
    const Phase& ph,
    Conn* fabric_direction_connection,
    Hdr pkt_scatter_hdr,
    Hdr pkt_unicast_hdr,
    Hdr pkt_hdr_sem_inc,
    CircularBuffer& cb_output,
    Noc& noc_obj,
    bool direction,
    uint64_t out_ready_sem_noc_addr_in_pkt,
    uint32_t global_worker_id,
    uint32_t global_worker_count,
    uint32_t chunks_per_sync_or_zero) {
    const auto output_addrgen = TensorAccessor(output_tensor_args, ph.output_address);
    const AllGatherWorkerSplit split = all_gather_worker_split(
        global_worker_id,
        global_worker_count,
        ph.input_Ht,
        ph.input_Wt,
        ph.output_Wt,
        num_tiles_to_write_per_packet,
        chunks_per_sync_or_zero);
    const uint32_t input_tile_id_start = split.input_tile_id_start;
    const uint32_t input_tile_id_end = split.input_tile_id_end;
    const uint32_t start_pages_read_in_row = split.start_pages_read_in_row;
    const uint32_t start_row_offset = split.start_row_offset;
    const uint32_t chunks_per_sync = split.chunks_per_sync;
    const uint32_t output_tensor_Ht = ph.gather_dim == 2 ? ph.input_Ht * ring_size : ph.input_Ht;
    const bool valid = has_targets(direction);

    uint32_t slice_writes = 0;
    const bool split_forwarding_enabled =
        ring_size % 2 == 0 && ring_size > 2 && input_tile_id_end - input_tile_id_start >= 2;

    uint32_t pages_read_in_row = start_pages_read_in_row;
    uint32_t row_offset = start_row_offset;
    uint32_t tiles_read = input_tile_id_start;
    uint32_t tiles_to_read = input_tile_id_end;
    const uint32_t position = my_chip_id;
    uint32_t tile_id_start;
    if (ph.gather_dim == 3) {
        tile_id_start = position * ph.input_Wt;
    } else if (ph.gather_dim == 2) {
        tile_id_start = position * ph.input_Ht * ph.input_Wt;
    } else if (ph.gather_dim == 1) {
        tile_id_start = position * ph.input_C * ph.input_Ht * ph.input_Wt;
    } else {
        tile_id_start = position * ph.batch_head_count * ph.input_Ht * ph.input_Wt;
    }

    uint32_t num_channels_processed_in_current_batch = 0;
    uint32_t chunk_count = 0;
    for (uint32_t bh_idx = 0; bh_idx < ph.batch_head_count; bh_idx++) {
        chunk_count = 0;
        while (tiles_read < tiles_to_read) {
            uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
            uint32_t tiles_to_put_in_current_packet = std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);
            cb_output.wait_front(num_tiles_to_write_per_packet);
            size_t l1_read_addr = cb_output.get_read_ptr();
            uint16_t chunk_sizes[3] = {page_size, page_size, page_size};
            uint64_t noc_addrs[4] = {0, 0, 0, 0};
            uint64_t local_noc_addrs[4] = {0, 0, 0, 0};
            for (uint32_t i = 0; i < tiles_to_put_in_current_packet; i++) {
                uint32_t tile_id = tile_id_start + row_offset + pages_read_in_row;
                pages_read_in_row++;
                if (pages_read_in_row >= ph.input_Wt) {
                    row_offset += ph.output_Wt;
                    pages_read_in_row = 0;
                }
                noc_addrs[i] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(output_addrgen, tile_id, 0);
                local_noc_addrs[i] = output_addrgen.get_noc_addr(tile_id);
            }
            if (valid) {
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
            if (direction == 1) {
                for (uint32_t i = 0; i < tiles_to_put_in_current_packet; i++) {
                    noc_async_write(l1_read_addr + i * page_size, local_noc_addrs[i], page_size);
                }
                noc_obj.async_write_barrier();
            }
            tiles_read += tiles_to_put_in_current_packet;
            noc_obj.async_writes_flushed();
            cb_output.pop_front(num_tiles_to_write_per_packet);
            chunk_count++;
            if (chunk_count % chunks_per_sync == 0) {
                if (valid) {
                    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        fabric_direction_connection,
                        pkt_hdr_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
                }
            }
            noc_obj.async_writes_flushed();
        }
        if (chunk_count % chunks_per_sync != 0) {
            if (valid) {
                fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
            }
        }
        num_channels_processed_in_current_batch++;
        if (ph.gather_dim == 1 && num_channels_processed_in_current_batch == ph.input_C) {
            tile_id_start += ph.output_Wt * output_tensor_Ht * (ph.output_C - ph.input_C + 1);
        } else {
            tile_id_start += ph.output_Wt * output_tensor_Ht;
        }
        if (num_channels_processed_in_current_batch == ph.input_C) {
            num_channels_processed_in_current_batch = 0;
        }
        tiles_read = input_tile_id_start;
        tiles_to_read = input_tile_id_end;
        pages_read_in_row = start_pages_read_in_row;
        row_offset = start_row_offset;
    }

    uint32_t writes_expected = 0;
    if (direction == 1) {
        writes_expected = num_targets_backward_direction - 1;
        if (split_forwarding_enabled) {
            writes_expected++;
        }
    } else {
        writes_expected = num_targets_forward_direction - 1;
    }

    while (slice_writes < writes_expected) {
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
        uint32_t tiles_read = input_tile_id_start;
        uint32_t tiles_to_read = input_tile_id_end;
        uint32_t tile_id_start;
        uint32_t row_offset = start_row_offset;
        uint32_t pages_read_in_row = start_pages_read_in_row;
        uint32_t slice_Wt = ph.input_Wt;
        uint32_t stride_Wt = ph.output_Wt;

        const auto skip_first_half = [&]() {
            uint32_t total_tiles = input_tile_id_end - input_tile_id_start;
            uint32_t first_half_tiles = total_tiles / 2;
            if (direction == 0) {
                tiles_to_read = input_tile_id_start + first_half_tiles;
            } else {
                tiles_read = input_tile_id_start + first_half_tiles;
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
        };
        if (split_forwarding_enabled && is_last_slice) {
            skip_first_half();
        }
        if (ph.gather_dim == 3) {
            tile_id_start = actual_slice_chip_id * ph.input_Wt;
        } else if (ph.gather_dim == 2) {
            tile_id_start = actual_slice_chip_id * ph.input_Ht * ph.input_Wt;
        } else if (ph.gather_dim == 1) {
            tile_id_start = actual_slice_chip_id * ph.input_C * ph.input_Ht * ph.input_Wt;
        } else {
            tile_id_start = actual_slice_chip_id * ph.batch_head_count * ph.input_Ht * ph.input_Wt;
        }

        num_channels_processed_in_current_batch = 0;
        for (uint32_t bh_idx = 0; bh_idx < ph.batch_head_count; bh_idx++) {
            chunk_count = 0;
            while (tiles_read < tiles_to_read) {
                uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                uint32_t tiles_to_put_in_current_packet =
                    std::min(tiles_remaining_to_read, num_tiles_to_write_per_packet);
                cb_output.wait_front(num_tiles_to_write_per_packet);
                size_t l1_read_addr = cb_output.get_read_ptr();
                uint16_t chunk_sizes[3] = {page_size, page_size, page_size};
                uint64_t noc_addrs[4] = {0, 0, 0, 0};
                for (uint32_t i = 0; i < tiles_to_put_in_current_packet; i++) {
                    uint32_t tile_id = tile_id_start + row_offset + pages_read_in_row;
                    pages_read_in_row++;
                    if (pages_read_in_row >= slice_Wt) {
                        row_offset += stride_Wt;
                        pages_read_in_row = 0;
                    }
                    noc_addrs[i] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(output_addrgen, tile_id, 0);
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
                cb_output.pop_front(num_tiles_to_write_per_packet);
                chunk_count++;
                if (chunk_count % chunks_per_sync == 0) {
                    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        fabric_direction_connection,
                        pkt_hdr_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
                }
                noc_obj.async_writes_flushed();
            }
            if (chunk_count % chunks_per_sync != 0) {
                fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    fabric_direction_connection,
                    pkt_hdr_sem_inc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
            }
            num_channels_processed_in_current_batch++;
            if (ph.gather_dim == 1 && num_channels_processed_in_current_batch == ph.input_C) {
                tile_id_start += ph.output_Wt * output_tensor_Ht * (ph.output_C - ph.input_C + 1);
            } else {
                tile_id_start += ph.output_Wt * output_tensor_Ht;
            }
            if (num_channels_processed_in_current_batch == ph.input_C) {
                num_channels_processed_in_current_batch = 0;
            }
            tiles_read = input_tile_id_start;
            tiles_to_read = input_tile_id_end;
            row_offset = start_row_offset;
            pages_read_in_row = start_pages_read_in_row;
            if (split_forwarding_enabled && is_last_slice) {
                skip_first_half();
            }
        }
        slice_writes++;
    }
}

void kernel_main() {
    uint32_t arg_idx = 0;
    const uint8_t out_ready_sem_noc0_x = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t out_ready_sem_noc0_y = get_arg_val<uint32_t>(arg_idx++);
    bool use_barrier_sem = get_arg_val<uint32_t>(arg_idx++);
    size_t barrier_sem = get_common_arg_val<uint32_t>(ttnn::ccl::AllGatherCommonArgs::barrier);
    arg_idx += 2;  // the opposite core (linear topology only)
    const bool direction = get_arg_val<uint32_t>(arg_idx++);  // 0 is forward, 1 is backward
    size_t out_ready_sem = get_common_arg_val<uint32_t>(ttnn::ccl::AllGatherCommonArgs::semaphore_0 + direction);
    const auto global_worker_id = get_arg_val<uint32_t>(arg_idx++);
    const auto global_worker_count = get_arg_val<uint32_t>(arg_idx++);
    const auto chunks_per_sync_or_zero = get_arg_val<uint32_t>(arg_idx++);
#ifdef USE_WORKER_MUX
    bool mux_connection_valid = get_arg_val<uint32_t>(arg_idx++) == 1;
    const bool is_termination_master = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t fabric_mux_x = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t fabric_mux_y = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_channel_base_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_connection_info_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_connection_handshake_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_flow_control_offset = get_arg_val<uint32_t>(arg_idx++);
    const size_t fabric_mux_buffer_index_offset = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t fabric_mux_channel_id = get_arg_val<uint32_t>(arg_idx++);
    uint32_t termination_sync_id = get_arg_val<uint32_t>(arg_idx++);
    uint32_t termination_sync_address = get_semaphore(termination_sync_id);
    uint32_t local_fabric_mux_status_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t local_flow_control_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t local_teardown_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t local_buffer_index_address = get_semaphore(get_arg_val<uint32_t>(arg_idx++));
    uint32_t termination_master_noc_x = get_arg_val<uint32_t>(arg_idx++);
    uint32_t termination_master_noc_y = get_arg_val<uint32_t>(arg_idx++);
#endif
    const auto& unicast_route_info = (direction == 0) ? forward_unicast_route_info : backward_unicast_route_info;
    const auto& barrier_multicast_route_info =
        (direction == 0) ? forward_barrier_multicast_route_info : backward_barrier_multicast_route_info;

#ifdef USE_WORKER_MUX
    tt::tt_fabric::WorkerToFabricMuxSender<fabric_mux_num_buffers_per_channel>* fabric_direction_connection;
    tt::tt_fabric::WorkerToFabricMuxSender<fabric_mux_num_buffers_per_channel> mux_connection;
    uint32_t fabric_mux_l1_base = 0;
    if (mux_connection_valid) {
        mux_connection = tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux_num_buffers_per_channel>(
            fabric_mux_x,
            fabric_mux_y,
            fabric_mux_channel_id,
            fabric_mux_num_buffers_per_channel,
            fabric_mux_channel_buffer_size_bytes,
            fabric_mux_l1_base_semaphore_id,
            fabric_mux_channel_base_offset,
            fabric_mux_connection_info_offset,
            fabric_mux_connection_handshake_offset,
            fabric_mux_flow_control_offset,
            fabric_mux_buffer_index_offset,
            local_flow_control_address,
            local_teardown_address,
            local_buffer_index_address,
            local_fabric_mux_status_address,
            fabric_mux_l1_base);
        fabric_direction_connection = &mux_connection;
    } else {
        fabric_direction_connection = nullptr;
    }
#else
    size_t arg_for_fab = arg_idx;
    auto fabric_connection = FabricConnectionManager::build_from_args(arg_for_fab);
#endif
    Noc noc_obj;
    CircularBuffer cb_output(cb_output_id);

#ifdef USE_WORKER_MUX
    if (mux_connection_valid) {
        tt::tt_fabric::fabric_client_connect(*fabric_direction_connection);
    }
#else
    fabric_connection.open();
    auto* fabric_direction_connection =
        direction
            ? (fabric_connection.has_backward_connection() ? &fabric_connection.get_backward_connection() : nullptr)
            : (fabric_connection.has_forward_connection() ? &fabric_connection.get_forward_connection() : nullptr);
#endif
    auto pkt_scatter_hdr = PacketHeaderPool::allocate_header();
    auto pkt_unicast_hdr = PacketHeaderPool::allocate_header();
    auto pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();
    const bool valid = has_targets(direction);

    if (use_barrier_sem) {
        if (valid) {
            ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_sem_inc, barrier_multicast_route_info);
            fabric_multicast_noc_unicast_atomic_inc_set_state<
                UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
                pkt_hdr_sem_inc,
                static_cast<uint8_t>(barrier_multicast_route_info.start_distance_in_hops),
                static_cast<uint8_t>(barrier_multicast_route_info.range_hops),
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, static_cast<uint32_t>(1)});
            uint64_t barrier_sem_noc_addr_in_pkt =
                safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, barrier_sem, 0);
            fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                fabric_direction_connection,
                pkt_hdr_sem_inc,
                tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier_sem_noc_addr_in_pkt, 0});
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), barrier_target_count);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), 0);
    }

    if (valid) {
        constexpr uint32_t scatter_header_chunk_count = num_tiles_to_write_per_packet < NOC_SCATTER_WRITE_MIN_CHUNKS
                                                            ? NOC_SCATTER_WRITE_MIN_CHUNKS
                                                            : num_tiles_to_write_per_packet;
        static_assert(scatter_header_chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS, "tiles per packet > 4 is unsupported");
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
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, static_cast<uint32_t>(1)});
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_scatter_hdr, unicast_route_info);
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_unicast_hdr, unicast_route_info);
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);
    }
    const uint64_t out_ready_sem_noc_addr_in_pkt =
        safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem, 0);

    const Phase p0{
        .output_address = get_common_arg_val<address_t>(ttnn::ccl::AllGatherCommonArgs::output),
        .gather_dim = gather_dim,
        .batch_head_count = input_batch_head_count0,
        .input_Wt = input_tensor_Wt0,
        .input_C = input_tensor_C0,
        .output_Wt = output_tensor_Wt0,
        .output_C = output_tensor_C0,
        .input_Ht = get_common_arg_val<uint32_t>(ttnn::ccl::AllGatherCommonArgs::input_Ht)};
    run_phase(
        p0,
        fabric_direction_connection,
        pkt_scatter_hdr,
        pkt_unicast_hdr,
        pkt_hdr_sem_inc,
        cb_output,
        noc_obj,
        direction,
        out_ready_sem_noc_addr_in_pkt,
        global_worker_id,
        global_worker_count,
        chunks_per_sync_or_zero);
    const uint32_t phases = get_common_arg_val<uint32_t>(P1);
    for (uint32_t i = 0; i < phases; ++i) {
        const uint32_t a = P1 + 1 + i * PHASE_ARGS;
        const uint32_t wt = get_common_arg_val<uint32_t>(a + 3);
        const Phase p{
            .output_address = get_common_arg_val<address_t>(a + 1),
            .gather_dim = 2,
            .batch_head_count = get_common_arg_val<uint32_t>(a + 4),
            .input_Wt = wt,
            .input_C = 1,
            .output_Wt = wt,
            .output_C = 1,
            .input_Ht = get_common_arg_val<uint32_t>(a + 2)};
        run_phase(
            p,
            fabric_direction_connection,
            pkt_scatter_hdr,
            pkt_unicast_hdr,
            pkt_hdr_sem_inc,
            cb_output,
            noc_obj,
            direction,
            out_ready_sem_noc_addr_in_pkt,
            global_worker_id,
            global_worker_count,
            chunks_per_sync_or_zero);
    }

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();
#ifdef USE_WORKER_MUX
    if (mux_connection_valid) {
        tt::tt_fabric::fabric_client_disconnect(*fabric_direction_connection);
        if (is_termination_master) {
            Semaphore<> termination_sync(termination_sync_id);
            termination_sync.wait(num_mux_clients - 1);
            tt::tt_fabric::fabric_endpoint_terminate(
                fabric_mux_x, fabric_mux_y, fabric_mux_l1_base + fabric_mux_termination_signal_offset);
        } else {
            uint64_t dest_addr =
                safe_get_noc_addr(termination_master_noc_x, termination_master_noc_y, termination_sync_address, 0);
            noc_semaphore_inc(dest_addr, 1);
            noc_obj.async_atomic_barrier();
        }
    }
#else
    if (fabric_connection.is_logically_connected()) {
        fabric_connection.close();
    }
#endif
    noc_obj.async_write_barrier();
    // done targets (moe_ag_phased_reader.cpp): this worker's local slice is in the gathered tensor
    const uint32_t done_at = P1 + 1 + phases * PHASE_ARGS;
    const uint32_t done_targets = get_common_arg_val<uint32_t>(done_at);
    if (done_targets > 0) {
        const uint32_t sem = get_semaphore(get_common_arg_val<uint32_t>(done_at + 1));
        for (uint32_t c = 0; c < done_targets; ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(done_at + 2 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, sem), 1);
        }
        noc_obj.async_atomic_barrier();
    }
}

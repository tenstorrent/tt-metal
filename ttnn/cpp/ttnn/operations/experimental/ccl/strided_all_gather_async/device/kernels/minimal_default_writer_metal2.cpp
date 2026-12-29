// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Strided all-gather writer, Metal 2.0. The fused strided_all_gather_minimal_matmul_async still uses
// minimal_default_writer.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "cpp/ttnn/operations/experimental/ccl/strided_all_gather_async/device/kernels/strided_all_gather_common_metal2.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "experimental/kernel_args.h"
#include <cstdint>

using ttnn::ccl::Topology;
using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t max_tiles_per_packet = get_arg(args::max_tiles_per_packet);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_targets_forward_direction = get_arg(args::num_targets_forward_direction);
constexpr uint32_t num_targets_backward_direction = get_arg(args::num_targets_backward_direction);
constexpr Topology topology = static_cast<Topology>(get_arg(args::topology));
constexpr bool direction = get_arg(args::direction);  // 1 is forward, 0 is backward
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t ag_worker_cores = get_arg(args::ag_worker_cores);

constexpr auto unicast_route = get_arg(args::unicast_route);
constexpr ccl_routing_utils::line_unicast_route_info_t unicast_route_info = {
    .dst_mesh_id = static_cast<uint16_t>(unicast_route[0]), .dst_chip_id = static_cast<uint16_t>(unicast_route[1])};

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    const uint32_t ag_worker_id = get_arg(args::ag_worker_id);  // also the worker's first tile in a chunk
    const uint8_t out_ready_sem_noc0_x = get_arg(args::out_ready_sem_noc0_x);
    const uint8_t out_ready_sem_noc0_y = get_arg(args::out_ready_sem_noc0_y);
    const uint32_t my_chip_id = get_arg(args::my_chip_id);
    const uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
    const uint32_t input_tensor_Ht = get_arg(args::input_tensor_Ht);
    const uint32_t output_tensor_Wt = get_arg(args::output_tensor_Wt);
    const uint32_t output_tensor_Ht = get_arg(args::output_tensor_Ht);
    const uint32_t num_batches = get_arg(args::num_batches);
    const uint32_t mm_block_ht = get_arg(args::mm_block_ht);
    const uint32_t mm_cores_y = get_arg(args::mm_cores_y);
    const uint32_t device_max_chunks = get_arg(args::device_max_chunks);
    // device_max_chunks widths per device, of which the first device_k_block_counts[device] are used
    const auto device_k_block_counts = get_arg(args::device_k_block_counts);
    const auto device_chunk_widths = get_arg(args::device_chunk_widths);

    Noc noc_obj;
    DataflowBuffer dfb_output(dfb::output);
    const uint32_t out_ready_sem = GlobalSemaphore(global_sem::out_ready).address();
    const auto output_accessor = TensorAccessor(tensor::output);

    // pre-populate packet headers
    auto pkt_scatter_hdr = PacketHeaderPool::allocate_header();
    auto pkt_unicast_hdr = PacketHeaderPool::allocate_header();
    auto pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();

    // The writer at the end of a line has no neighbour in its direction and binds no mux.
    const auto* mux_token = fabric_mux::v2::get_token_if_present<"mux">();
    const bool has_remote_target = mux_token != nullptr;
    tt::tt_fabric::FabricMuxV2Sender</*EAGER_STAGING=*/false> mux_connection{};
    if (has_remote_target) {
        mux_connection = tt::tt_fabric::FabricMuxV2Sender</*EAGER_STAGING=*/false>::build_from_binding(*mux_token);
        // open() gates on the mux reporting READY_FOR_TRAFFIC internally, then opens the connection.
        mux_connection.open();
    }

    // Template holds the max-arity payload/chunk layout. One-tile packets (Float32) go as unicast writes instead: a
    // scatter write needs at least 2 chunks.
    if constexpr (max_tiles_per_packet >= NOC_SCATTER_WRITE_MIN_CHUNKS) {
        uint64_t scatter_dummy_addrs[NOC_SCATTER_WRITE_MAX_CHUNKS] = {0, 0, 0, 0};
        uint16_t scatter_init_chunk_sizes[NOC_SCATTER_WRITE_MAX_CHUNKS - 1] = {
            static_cast<uint16_t>(page_size), static_cast<uint16_t>(page_size), static_cast<uint16_t>(page_size)};
        fabric_unicast_noc_scatter_write_set_state<
            UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
            pkt_scatter_hdr,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            NocUnicastScatterCommandHeader(scatter_dummy_addrs, scatter_init_chunk_sizes, max_tiles_per_packet),
            page_size * max_tiles_per_packet);
    }

    fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        pkt_unicast_hdr, static_cast<uint8_t>(unicast_route_info.distance_in_hops), nullptr, page_size);

    fabric_unicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        pkt_hdr_sem_inc,
        static_cast<uint8_t>(unicast_route_info.distance_in_hops),
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            0,                           // ignore
            static_cast<uint16_t>(1)});  // increment 1

    ccl_routing_utils::fabric_set_line_unicast_route(pkt_scatter_hdr, unicast_route_info);
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_unicast_hdr, unicast_route_info);
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);

    // 2. unicast output ready semaphore
    uint64_t out_ready_sem_noc_addr_in_pkt =
        safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem, 0);

    uint32_t writes_expected = 0;
    if (topology == Topology::Linear) {
        if (direction == 1 && num_targets_backward_direction) {
            writes_expected = num_targets_forward_direction;
        } else if (direction == 0 && num_targets_forward_direction) {
            writes_expected = num_targets_backward_direction;
        }
    } else if (topology == Topology::Ring) {
        if (direction == 1) {
            writes_expected = num_targets_backward_direction - 1;
        } else {
            writes_expected = num_targets_forward_direction - 1;
        }
    }

    // On an even ring the diametric device's slice is the last one relayed and would otherwise traverse the full
    // half ring in one direction only: relay half of it in each.
    constexpr bool split_forwarding_enabled = (topology == Topology::Ring) && (ring_size % 2 == 0) && (ring_size > 2);
    if (split_forwarding_enabled && direction == 1) {
        writes_expected++;
    }

    uint32_t batch_output_start_page = 0;
    uint32_t output_tiles_per_batch = output_tensor_Wt * output_tensor_Ht;

    uint32_t M_tiles_per_core = div_up(input_tensor_Ht, mm_cores_y);
    uint32_t M_blocks_per_core = div_up(M_tiles_per_core, mm_block_ht);

    // Write out the local slice to both DRAM and forward and backward
    for (uint32_t b_idx = 0; b_idx < num_batches; b_idx++) {
        uint32_t global_tile_index = 0;
        for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
            // Send out local
            uint32_t input_chunk_start_tile = global_tile_index;
            for (uint32_t chunk_idx = 0; chunk_idx < device_k_block_counts[my_chip_id]; chunk_idx++) {
                uint32_t actual_chunk_w = device_chunk_widths[my_chip_id * device_max_chunks + chunk_idx];
                uint32_t actual_chunk_h = next_mm_aligned_chunk_height(
                    input_chunk_start_tile, M_tiles_per_core, input_tensor_Wt, mm_block_ht);
                uint32_t tiles_in_current_chunk = actual_chunk_w * actual_chunk_h * mm_cores_y;
                write_chunk(
                    noc_obj,
                    input_chunk_start_tile,
                    batch_output_start_page,
                    dfb_output,
                    tiles_in_current_chunk,
                    actual_chunk_w,
                    actual_chunk_h,
                    M_tiles_per_core,
                    max_tiles_per_packet,
                    ag_worker_id,
                    ag_worker_cores,
                    output_accessor,
                    page_size,
                    input_tensor_Wt,
                    input_tensor_Ht,
                    output_tensor_Wt,
                    my_chip_id,
                    mux_connection,
                    pkt_scatter_hdr,
                    pkt_unicast_hdr,
                    pkt_hdr_sem_inc,
                    out_ready_sem_noc_addr_in_pkt,
                    has_remote_target,
                    /*write_local=*/direction == 1);
            }

            // Forward chunks
            uint32_t slice_writes = 0;
            while (slice_writes < writes_expected) {
                uint32_t actual_sender_chip_id = get_sender_id(direction, my_chip_id, slice_writes, ring_size);
                uint32_t num_chunks = device_k_block_counts[actual_sender_chip_id];
                bool is_split_forwarded_slice =
                    split_forwarding_enabled && (slice_writes == writes_expected - 1) && (num_chunks >= 2);
                uint32_t first_half_chunks = num_chunks / 2;
                input_chunk_start_tile = global_tile_index;
                for (uint32_t chunk_idx = 0; chunk_idx < num_chunks; chunk_idx++) {
                    uint32_t actual_chunk_w =
                        device_chunk_widths[actual_sender_chip_id * device_max_chunks + chunk_idx];
                    uint32_t actual_chunk_h = next_mm_aligned_chunk_height(
                        input_chunk_start_tile, M_tiles_per_core, input_tensor_Wt, mm_block_ht);

                    // Direction 0 relays the first half of a split slice, direction 1 the second
                    bool relay_this_chunk =
                        !is_split_forwarded_slice ||
                        (direction == 0 ? (chunk_idx < first_half_chunks) : (chunk_idx >= first_half_chunks));
                    if (!relay_this_chunk) {
                        advance_chunk_start_tile(
                            input_chunk_start_tile, actual_chunk_w, actual_chunk_h, input_tensor_Wt);
                        continue;
                    }

                    uint32_t tiles_in_current_chunk = actual_chunk_w * actual_chunk_h * mm_cores_y;
                    write_chunk(
                        noc_obj,
                        input_chunk_start_tile,
                        batch_output_start_page,
                        dfb_output,
                        tiles_in_current_chunk,
                        actual_chunk_w,
                        actual_chunk_h,
                        M_tiles_per_core,
                        max_tiles_per_packet,
                        ag_worker_id,
                        ag_worker_cores,
                        output_accessor,
                        page_size,
                        input_tensor_Wt,
                        input_tensor_Ht,
                        output_tensor_Wt,
                        actual_sender_chip_id,
                        mux_connection,
                        pkt_scatter_hdr,
                        pkt_unicast_hdr,
                        pkt_hdr_sem_inc,
                        out_ready_sem_noc_addr_in_pkt,
                        has_remote_target,
                        /*write_local=*/false);
                }
                slice_writes++;
            }
            global_tile_index = input_chunk_start_tile;
        }
        batch_output_start_page += output_tiles_per_batch;
    }

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();

    if (has_remote_target) {
        // close() requests teardown and blocks on the manager's ack
        mux_connection.close();
    }
    noc_obj.async_write_barrier();
}

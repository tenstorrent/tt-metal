// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Strided reduce-scatter WRITER kernel, Metal 2.0. The fused minimal_matmul_strided_reduce_scatter_async still uses
 * minimal_ring_strided_reduce_scatter_async_writer.cpp.
 *
 * Consumes tiles produced by the reader (step 0) or compute (steps 1+) and
 * dispatches them according to the current ring step:
 *
 *   Steps i=0 .. ring_size-2: reads from reader_output (i=0) or
 *     compute_output (i>0), writes tiles to the intermediate buffer on the
 *     neighboring device via fabric unicast, then signals the neighbor's
 *     reader by incrementing its "intermediate ready" semaphore.
 *
 *   Step i=ring_size-1 (final): reads from compute_output and writes the
 *     fully reduced tiles to the local output tensor in DRAM.
 *
 * After all chunks within a batch are processed, a batch-level barrier
 * ensures all devices have finished before any device reuses its
 * single-batch intermediate buffer.
 */

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/core_local_mem.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include <cstdint>
#include "strided_ring_reduce_scatter_common.hpp"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

using namespace tt::tt_fabric::linear::experimental;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr bool direction = get_arg(args::direction);  // 1 is forward, 0 is backward
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t num_workers = get_arg(args::num_workers);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t num_tiles_to_write_per_packet = get_arg(args::num_tiles_to_write_per_packet);
constexpr uint32_t input_tensor_B = get_arg(args::input_tensor_B);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t slice_C = get_arg(args::slice_C);
constexpr uint32_t slice_Wt = get_arg(args::slice_Wt);
constexpr uint32_t mm_block_ht = get_arg(args::mm_block_ht);
constexpr uint32_t mm_cores_y = get_arg(args::mm_cores_y);
constexpr uint32_t N_full_block_wt = get_arg(args::mm_N_full_block_wt);
constexpr uint32_t chunk_width_in_tiles = get_arg(args::chunk_width_in_tiles);
constexpr uint32_t chunks_per_mm_N_full_block = get_arg(args::chunks_per_mm_N_full_block);

constexpr auto unicast_route = get_arg(args::unicast_route);
constexpr auto mcast_route = get_arg(args::mcast_route);
constexpr ccl_routing_utils::line_unicast_route_info_t unicast_route_info = {
    .dst_mesh_id = static_cast<uint16_t>(unicast_route[0]), .dst_chip_id = static_cast<uint16_t>(unicast_route[1])};
constexpr ccl_routing_utils::line_multicast_route_info_t multicast_route_info = {
    .dst_mesh_id = static_cast<uint16_t>(mcast_route[0]),
    .dst_chip_id = static_cast<uint16_t>(mcast_route[1]),
    .e_num_hops = static_cast<uint16_t>(mcast_route[2]),
    .w_num_hops = static_cast<uint16_t>(mcast_route[3]),
    .n_num_hops = static_cast<uint16_t>(mcast_route[4]),
    .s_num_hops = static_cast<uint16_t>(mcast_route[5])};

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    Noc noc_obj;
    DataflowBuffer dfb_compute_output(dfb::compute_output);
    DataflowBuffer dfb_reader_output(dfb::reader_output);

    const uint32_t worker_id = get_arg(args::worker_id);
    const uint8_t out_ready_sem_noc0_x = get_arg(args::out_ready_sem_noc0_x);
    const uint8_t out_ready_sem_noc0_y = get_arg(args::out_ready_sem_noc0_y);
    const uint32_t slice_Ht = get_arg(args::slice_Ht);
    const uint32_t my_chip_id = get_arg(args::my_chip_id);

    const uint32_t out_ready_sem = GlobalSemaphore(global_sem::out_ready).address();
    GlobalSemaphore batch_ready_sem(global_sem::batch_ready);

    // Same split as the reader and the matmul's in0 kernels.
    const uint32_t slice_Ht_per_core = ttnn::runtime_length::div_up(slice_Ht, mm_cores_y);
    const uint32_t mm_M_unit_blocks_per_core = ttnn::runtime_length::div_up(slice_Ht_per_core, mm_block_ht);
    const uint32_t output_batch_num_pages = slice_C * slice_Ht * slice_Wt;

    const auto intermediate_accessor = TensorAccessor(tensor::intermediate);
    const auto output_accessor = TensorAccessor(tensor::output);

    // Waits for the mux to be ready to accept connections.
    constexpr auto mux_token = fabric_mux::v1::mux;
    auto mux_connection_handle =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);

    auto pkt_scatter_hdr = PacketHeaderPool::allocate_header();
    auto pkt_unicast_hdr = PacketHeaderPool::allocate_header();
    auto pkt_hdr_seminc = PacketHeaderPool::allocate_header();
    auto pkt_hdr_mcastseminc = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_seminc, unicast_route_info);
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_unicast_hdr, unicast_route_info);
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_scatter_hdr, unicast_route_info);

    tt::tt_fabric::fabric_client_connect(mux_connection_handle);

    fabric_multicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        pkt_hdr_mcastseminc,
        static_cast<uint8_t>(multicast_route_info.start_distance_in_hops),
        static_cast<uint8_t>(multicast_route_info.range_hops),
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            0,                           // ignore
            static_cast<uint32_t>(1)});  // increment 1
#ifdef USE_BARRIER_SEM
    // multicast to entire ring of workers going in the same direction
    GlobalSemaphore barrier_sem(global_sem::barrier);
    const uint64_t barrier_sem_noc_addr_in_pkt =
        safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, barrier_sem.address(), 0);
    ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_mcastseminc, multicast_route_info);
    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
        &mux_connection_handle,
        pkt_hdr_mcastseminc,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{barrier_sem_noc_addr_in_pkt, 0});

    barrier_sem.wait_min(ring_size - 1);
    barrier_sem.set(0);
#endif

    fabric_unicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        pkt_hdr_seminc,
        static_cast<uint8_t>(unicast_route_info.distance_in_hops),
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            0,                           // ignore
            static_cast<uint32_t>(1)});  // increment 1

    fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        pkt_unicast_hdr, static_cast<uint8_t>(unicast_route_info.distance_in_hops), nullptr, page_size);

    // Scatter write requires chunk_count >= 2 (NOC_SCATTER_WRITE_MIN_CHUNKS).
    // When num_tiles_to_write_per_packet < 2 (e.g. float32 with large pages),
    // the dispatch loop falls back to individual unicast writes, so we skip
    // scatter header initialization entirely.
    if constexpr (num_tiles_to_write_per_packet >= 2) {
        uint64_t dummy_addrs[4] = {0, 0, 0, 0};
        uint16_t chunk_sizes[3] = {
            static_cast<uint16_t>(page_size), static_cast<uint16_t>(page_size), static_cast<uint16_t>(page_size)};
        fabric_unicast_noc_scatter_write_set_state<
            UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
            pkt_scatter_hdr,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            NocUnicastScatterCommandHeader(dummy_addrs, chunk_sizes, num_tiles_to_write_per_packet),
            page_size * num_tiles_to_write_per_packet);
    }

    const uint32_t batch_size = input_tensor_B;
    const uint32_t last_mm_core_idx = mm_cores_y - 1;
    // Use actual row count per core (not padded), so coordinates_to_slice_coordinates
    // produces correct absolute row offsets across MM cores.
    const uint32_t tiles_ht_per_core = slice_Ht_per_core;
    const uint32_t effective_worker_id = worker_id + (direction ? num_workers : 0);
    const uint32_t effective_advance_by_tiles = 2 * num_workers;

    for (uint32_t b = 0; b < batch_size; b++) {
        const uint32_t output_tile_id_start = b * output_batch_num_pages;

        for (uint32_t m_block_iter = 0; m_block_iter < mm_M_unit_blocks_per_core; m_block_iter++) {
            const uint32_t current_mm_block_ht =
                get_current_mm_block_ht(m_block_iter, mm_M_unit_blocks_per_core, mm_block_ht, slice_Ht_per_core);
            for (uint32_t chunk_idx = 0; chunk_idx < chunks_per_mm_N_full_block; chunk_idx++) {
                const uint32_t effective_chunk_width_in_tiles =
                    get_effective_chunk_width_in_tiles(chunk_idx, chunk_width_in_tiles, N_full_block_wt);
                const uint32_t effective_subchunk_size = current_mm_block_ht * effective_chunk_width_in_tiles;
                // Hoist the (run-invariant) divisions out of the per-tile advance.
                const auto steps_worker = decompose_tile_advance(
                    effective_worker_id, effective_subchunk_size, effective_chunk_width_in_tiles);
                const auto steps_advance = decompose_tile_advance(
                    effective_advance_by_tiles, effective_subchunk_size, effective_chunk_width_in_tiles);
                int32_t slice_idx = direction ? my_chip_id - 1 : my_chip_id + 1;

                // Ring reduce-scatter loop for this chunk.
                // i=0: consume reader_output, send to neighbor's intermediate buffer.
                // i=1..R-2: consume compute_output (from compute), send to neighbor's intermediate.
                // i=R-1: consume compute_output, write final reduced tiles to local output.
                for (uint32_t i = 0; i < ring_size; i++) {
                    const uint32_t actual_slice_idx = wrap_slice_idx(slice_idx, direction, ring_size);
                    auto& dfb_output = i > 0 ? dfb_compute_output : dfb_reader_output;

                    const auto [mm_N_full_blocks_per_slice, cols_before_actual_slice] =
                        get_slice_N_block_info(actual_slice_idx, slice_Wt, N_full_block_wt);

                    for (uint32_t chunk_piece_idx = 0; chunk_piece_idx < mm_N_full_blocks_per_slice;
                         chunk_piece_idx++) {
                        uint32_t tile_row_in_mm_M_unit_block = 0;
                        uint32_t chunk_col_in_tiles = 0;
                        uint32_t mm_core_idx = 0;
                        get_next_tile_coordinates(
                            tile_row_in_mm_M_unit_block,
                            chunk_col_in_tiles,
                            mm_core_idx,
                            steps_worker,
                            effective_chunk_width_in_tiles,
                            current_mm_block_ht);
                        uint32_t tiles_to_read = how_many_tiles_to_read_formula(
                            tile_row_in_mm_M_unit_block,
                            chunk_col_in_tiles,
                            mm_core_idx,
                            effective_advance_by_tiles,
                            last_mm_core_idx,
                            effective_subchunk_size,
                            effective_chunk_width_in_tiles);

                        while (tiles_to_read > 0) {
                            const uint32_t tiles_to_read_in_this_step = std::min(tiles_to_read, tile_granularity);
                            tiles_to_read -= tiles_to_read_in_this_step;

                            dfb_output.wait_front(tile_granularity);
                            size_t l1_read_addr = dfb_output.get_read_ptr();

                            uint32_t tiles_remaining_in_step = tiles_to_read_in_this_step;
                            while (tiles_remaining_in_step > 0) {
                                const uint32_t tiles_to_put_in_current_packet =
                                    (i < (ring_size - 1))
                                        ? std::min(tiles_remaining_in_step, num_tiles_to_write_per_packet)
                                        : 1;
                                tiles_remaining_in_step -= tiles_to_put_in_current_packet;

                                // Gather phase: compute tile indices for every slot in this packet.
                                // The reader always advances l1_write_addr regardless of validity,
                                // so DFB entry i corresponds to iteration tile i. We track valid_l1_addrs
                                // per valid tile because ghost tiles can appear mid-packet (e.g. VGVV)
                                // when chunk_col_in_tiles wraps within a batch.
                                uint32_t global_tile_idxs[num_tiles_to_write_per_packet];
                                uint32_t valid_l1_addrs[num_tiles_to_write_per_packet];
                                uint32_t slice_tile_idx_first = 0;
                                uint32_t num_in_bounds_tiles = 0;
                                for (uint32_t packet_slot = 0; packet_slot < tiles_to_put_in_current_packet;
                                     ++packet_slot) {
                                    const auto [slice_row, slice_col] = coordinates_to_slice_coordinates(
                                        tile_row_in_mm_M_unit_block,
                                        chunk_col_in_tiles,
                                        mm_core_idx,
                                        chunk_piece_idx,
                                        m_block_iter,
                                        chunk_idx,
                                        N_full_block_wt,
                                        tiles_ht_per_core,
                                        mm_block_ht,
                                        chunk_width_in_tiles);
                                    if (slice_row < slice_Ht && slice_col >= cols_before_actual_slice &&
                                        slice_col < cols_before_actual_slice + slice_Wt) {
                                        global_tile_idxs[num_in_bounds_tiles] = slice_coordinates_to_global_tile_index(
                                            slice_row,
                                            slice_col - cols_before_actual_slice,
                                            actual_slice_idx,
                                            slice_Wt,
                                            input_tensor_Wt);
                                        valid_l1_addrs[num_in_bounds_tiles] = l1_read_addr + packet_slot * page_size;
                                        if (num_in_bounds_tiles == 0) {
                                            slice_tile_idx_first = slice_coordinates_to_slice_tile_index(
                                                slice_row, slice_col - cols_before_actual_slice, slice_Wt);
                                        }
                                        ++num_in_bounds_tiles;
                                    }
                                    get_next_tile_coordinates(
                                        tile_row_in_mm_M_unit_block,
                                        chunk_col_in_tiles,
                                        mm_core_idx,
                                        steps_advance,
                                        effective_chunk_width_in_tiles,
                                        current_mm_block_ht);
                                }

                                // Dispatch phase. All DFB entries are consumed regardless of bounds,
                                // so l1_read_addr always advances by tiles_to_put_in_current_packet.
                                if (i < (ring_size - 1)) {
                                    // Send tile(s) to the intermediate buffer on the neighboring device.
                                    if (num_in_bounds_tiles > 0) {
                                        uint64_t noc_addrs[4] = {0, 0, 0, 0};
                                        for (uint32_t t = 0; t < num_in_bounds_tiles; t++) {
                                            noc_addrs[t] = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                                                intermediate_accessor, global_tile_idxs[t], 0);
                                        }

                                        // Check if all valid tiles are contiguous in L1.
                                        // Ghost tiles can create gaps (e.g. VGVV pattern),
                                        // in which case we must fall back to individual writes.
                                        bool contiguous = true;
                                        for (uint32_t t = 1; t < num_in_bounds_tiles; t++) {
                                            if (valid_l1_addrs[t] != valid_l1_addrs[t - 1] + page_size) {
                                                contiguous = false;
                                                break;
                                            }
                                        }

                                        if (num_in_bounds_tiles > 1 && contiguous) {
                                            // Scatter write: one packet, multiple destinations.
                                            uint16_t chunk_sizes[3] = {
                                                static_cast<uint16_t>(page_size),
                                                static_cast<uint16_t>(page_size),
                                                static_cast<uint16_t>(page_size)};
                                            fabric_unicast_noc_scatter_write_with_state<
                                                UnicastScatterWriteUpdateMask::DstAddrs |
                                                UnicastScatterWriteUpdateMask::ChunkSizes |
                                                UnicastScatterWriteUpdateMask::PayloadSize>(
                                                &mux_connection_handle,
                                                pkt_scatter_hdr,
                                                valid_l1_addrs[0],
                                                NocUnicastScatterCommandHeader(
                                                    noc_addrs, chunk_sizes, num_in_bounds_tiles),
                                                page_size * num_in_bounds_tiles);
                                        } else {
                                            // Non-contiguous or single tile: individual unicast writes.
                                            // All iterations reuse pkt_unicast_hdr
                                            for (uint32_t t = 0; t < num_in_bounds_tiles; t++) {
                                                fabric_unicast_noc_unicast_write_with_state<
                                                    UnicastWriteUpdateMask::DstAddr>(
                                                    &mux_connection_handle,
                                                    pkt_unicast_hdr,
                                                    valid_l1_addrs[t],
                                                    NocUnicastCommandHeader{noc_addrs[t]});
                                                noc_obj.async_writes_flushed();
                                            }
                                        }
                                    }
                                    noc_obj.async_writes_flushed();
                                } else {
                                    // Write the tile to the output buffer on this device.
                                    if (num_in_bounds_tiles > 0) {
                                        const uint32_t output_tile_id = output_tile_id_start + slice_tile_idx_first;
                                        noc_obj.async_write(
                                            CoreLocalMem<uint8_t>(valid_l1_addrs[0]),
                                            output_accessor,
                                            page_size,
                                            {},
                                            {.page_id = output_tile_id});
                                    }
                                }
                                l1_read_addr += page_size * tiles_to_put_in_current_packet;
                            }
                            noc_obj.async_write_barrier();
                            dfb_output.pop_front(tile_granularity);
                        }
                    }

                    if (i < (ring_size - 1)) {
                        // Signal reader on the neighboring device after all chunk_piece_idx tiles for this ring
                        // iteration are written.
                        const uint64_t out_ready_sem_noc_addr_in_pkt =
                            safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem, 0);
                        fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                            &mux_connection_handle,
                            pkt_hdr_seminc,
                            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
                        noc_obj.async_writes_flushed();
                    } else {
                        noc_obj.async_write_barrier();
                    }

                    // Move to the next slice
                    slice_idx += direction ? -1 : 1;
                }
            }
        }

        // Batch barrier: the intermediate buffer holds only one batch element, so all
        // devices must finish the current batch before any starts the next one.
        const uint64_t batch_ready_sem_noc_addr_in_pkt =
            safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, batch_ready_sem.address(), 0);
        fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            &mux_connection_handle,
            pkt_hdr_mcastseminc,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{batch_ready_sem_noc_addr_in_pkt, 0});
        noc_obj.async_writes_flushed();

        batch_ready_sem.wait_min(ring_size - 1);
        batch_ready_sem.set(0);
    }

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();

    tt::tt_fabric::fabric_client_disconnect(mux_connection_handle);
    tt::tt_fabric::fabric_endpoint_terminate(mux_token);

    noc_obj.async_write_barrier();
}

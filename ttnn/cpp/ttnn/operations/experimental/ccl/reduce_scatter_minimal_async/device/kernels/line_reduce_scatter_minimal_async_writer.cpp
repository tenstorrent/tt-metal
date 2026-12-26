// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/global_semaphore.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include <cstdint>
#include <utility>
#include "api/tensor/noc_traits.h"

using ttnn::ccl::Topology;
using namespace tt::tt_fabric::linear::experimental;

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
constexpr uint32_t page_size = get_arg(args::page_size);
constexpr uint32_t contig_pages_advanced = get_arg(args::contig_pages_advanced);
constexpr uint32_t ct_input_num_pages = get_arg(args::input_num_pages);
constexpr uint32_t ct_input_batch_num_pages = get_arg(args::input_batch_num_pages);
constexpr uint32_t ct_input_channel_num_pages = get_arg(args::input_channel_num_pages);
constexpr uint32_t ct_output_batch_num_pages = get_arg(args::output_batch_num_pages);
constexpr uint32_t ct_output_channel_num_pages = get_arg(args::output_channel_num_pages);
constexpr uint32_t input_tensor_B = get_arg(args::input_tensor_B);
constexpr uint32_t input_tensor_Wt = get_arg(args::input_tensor_Wt);
constexpr uint32_t slice_C = get_arg(args::slice_C);
constexpr uint32_t slice_Ht = get_arg(args::slice_Ht);
constexpr uint32_t slice_Wt = get_arg(args::slice_Wt);
constexpr uint32_t dim = get_arg(args::dim);
constexpr bool sync_with_other_direction = get_arg(args::sync_with_other_direction);
constexpr bool runtime_rows = get_arg(args::runtime_rows);
constexpr bool is_forward = get_arg(args::is_forward);
constexpr bool is_first_device_in_direction = get_arg(args::is_first_device_in_direction);
constexpr uint32_t num_targets_in_direction = get_arg(args::num_targets_in_direction);
constexpr bool do_final_reduction = get_arg(args::do_final_reduction);

// Route to the neighbour in this writer's direction.
constexpr ccl_routing_utils::line_unicast_route_info_t unicast_route_info = {
    .dst_mesh_id = static_cast<uint16_t>(get_arg(args::route_dst_mesh_id)),
    .dst_chip_id = static_cast<uint16_t>(get_arg(args::route_dst_chip_id))};

namespace detail {

inline bool do_forward_sync(const bool is_forward) {
    if constexpr (!sync_with_other_direction) {
        return false;
    }

    return is_forward;
}
}  // namespace detail
void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    const uint8_t out_ready_sem_noc0_x = get_arg(args::out_ready_sem_noc0_x);
    const uint8_t out_ready_sem_noc0_y = get_arg(args::out_ready_sem_noc0_y);
    const uint32_t out_ready_sem = GlobalSemaphore(global_sem::out_ready).address();
    Semaphore<> fwd_bwd_sem(sem::fwd_bwd);
    uint32_t opposite_core_sem_noc0_x = get_arg(args::opposite_core_sem_noc0_x);
    uint32_t opposite_core_sem_noc0_y = get_arg(args::opposite_core_sem_noc0_y);
    const uint32_t chunks_per_sync = get_arg(args::chunks_per_sync);
    const uint32_t start_pages_read_in_row = get_arg(args::start_pages_read_in_row);
    const uint32_t start_row_offset = get_arg(args::start_row_offset);
    const uint32_t start_tiles_read = get_arg(args::start_tiles_read);
    const uint32_t start_tiles_to_read = get_arg(args::start_tiles_to_read);

    Noc noc_obj;
    DataflowBuffer cb_compute_output(dfb::compute_output);
    DataflowBuffer cb_reader_output(dfb::reader_output);

    const auto intermediate_accessor = TensorAccessor(tensor::intermediate);
    const auto output_accessor = TensorAccessor(tensor::output);

    // Not bound at the end of the line, where this direction has no neighbour.
    static constexpr auto* mux_token = fabric_mux::v1::get_token_if_present<"mux">();
    constexpr uint8_t mux_num_buffers = [] {
        if constexpr (num_targets_in_direction != 0) {
            return mux_token->num_buffers_per_client();
        } else {
            return uint8_t{1};
        }
    }();
    tt::tt_fabric::WorkerToFabricMuxSender<mux_num_buffers>* mux_connection_handle = nullptr;
    tt::tt_fabric::WorkerToFabricMuxSender<mux_num_buffers> mux_connection;
    if constexpr (num_targets_in_direction != 0) {
        // Waits for the mux to be ready to accept connections.
        mux_connection = tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_num_buffers>(*mux_token);
        mux_connection_handle = &mux_connection;
        tt::tt_fabric::fabric_client_connect_start(*mux_connection_handle);
        tt::tt_fabric::fabric_client_connect_finish(*mux_connection_handle);
    }

    auto pkt_scatter_hdr = PacketHeaderPool::allocate_header();
    auto pkt_unicast_hdr = PacketHeaderPool::allocate_header();
    auto pkt_hdr_seminc = PacketHeaderPool::allocate_header();

#ifdef USE_BARRIER_SEM
    if (num_targets_in_direction) {
        GlobalSemaphore barrier_sem(global_sem::barrier);
        // Use neighbor unicast instead of multicast to support reshaped 'logical linear' mesh devices
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_seminc, unicast_route_info);
        fabric_unicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            pkt_hdr_seminc,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                0,                           // ignore
                static_cast<uint32_t>(1)});  // increment 1

        uint64_t opposite_direction_barrier_sem_noc_addr_in_pkt =
            safe_get_noc_addr(opposite_core_sem_noc0_x, opposite_core_sem_noc0_y, barrier_sem.address(), 0);
        fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            mux_connection_handle,
            pkt_hdr_seminc,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{opposite_direction_barrier_sem_noc_addr_in_pkt, 0});

        // Exactly one increment arrives: the two workers sharing a link (Dk forward and Dk+1
        // backward) handshake with each other.
        barrier_sem.wait_min(1);
        barrier_sem.set(0);
    }
#endif

    uint64_t out_ready_sem_noc_addr_in_pkt =
        safe_get_noc_addr(out_ready_sem_noc0_x, out_ready_sem_noc0_y, out_ready_sem, 0);

    // only initialize if we're actually going to send anything over fabric
    if (num_targets_in_direction) {
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_scatter_hdr, unicast_route_info);
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_unicast_hdr, unicast_route_info);
        ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_seminc, unicast_route_info);

        fabric_unicast_noc_scatter_write_set_state<
            UnicastScatterWriteUpdateMask::ChunkSizes | UnicastScatterWriteUpdateMask::PayloadSize>(
            pkt_scatter_hdr,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            NocUnicastScatterCommandHeader({0, 0}, {static_cast<uint16_t>(page_size)}),
            page_size * 2);

        fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
            pkt_unicast_hdr, static_cast<uint8_t>(unicast_route_info.distance_in_hops), nullptr, page_size);

        fabric_unicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            pkt_hdr_seminc,
            static_cast<uint8_t>(unicast_route_info.distance_in_hops),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                0,                           // ignore
                static_cast<uint32_t>(1)});  // increment 1
    }

    uint32_t input_num_pages = ct_input_num_pages;
    uint32_t input_batch_num_pages = ct_input_batch_num_pages;
    uint32_t input_channel_num_pages = ct_input_channel_num_pages;
    uint32_t output_batch_num_pages = ct_output_batch_num_pages;
    uint32_t output_channel_num_pages = ct_output_channel_num_pages;
    uint32_t tiles_read_begin = start_tiles_read;
    uint32_t tiles_read_end = start_tiles_to_read;
    uint32_t pages_in_row_begin = start_pages_read_in_row;
    uint32_t row_offset_begin = start_row_offset;
    uint32_t intermediate_full_offset = is_forward ? 0 : input_num_pages;
    if constexpr (runtime_rows) {
        constexpr uint32_t num_workers = get_arg(args::num_workers);
        const uint32_t worker_id = get_arg(args::worker_id);
        const uint32_t input_Ht = get_arg(args::input_Ht);
        const uint32_t intermediate_half_pages = get_arg(args::intermediate_half_pages);
        input_num_pages = input_Ht * input_tensor_Wt;
        input_batch_num_pages = input_num_pages;
        input_channel_num_pages = input_num_pages;
        output_channel_num_pages = input_Ht * slice_Wt;
        output_batch_num_pages = output_channel_num_pages;
        tiles_read_begin = ttnn::runtime_length::balanced_start(worker_id, output_channel_num_pages, num_workers);
        tiles_read_end = ttnn::runtime_length::balanced_end(worker_id, output_channel_num_pages, num_workers);
        pages_in_row_begin = tiles_read_begin % slice_Wt;
        row_offset_begin = tiles_read_begin / slice_Wt * input_tensor_Wt;
        intermediate_full_offset = is_forward ? 0 : intermediate_half_pages;
    }

    uint32_t chunk_count = 0;
    for (uint32_t b = 0; b < input_tensor_B; b++) {
        int slice_idx = is_forward ? ring_size - 1 : 0;

        uint32_t batch_offset = input_batch_num_pages * b;
        for (uint32_t iter = 0; iter < num_targets_in_direction; ++iter) {
            DataflowBufferAnyPattern& cb_output = is_first_device_in_direction ? cb_reader_output : cb_compute_output;
            chunk_count = 0;

            uint32_t intermediate_tile_id_start;
            if constexpr (dim == 3) {
                intermediate_tile_id_start = slice_idx * slice_Wt + batch_offset + intermediate_full_offset;
            } else if constexpr (dim == 2) {
                intermediate_tile_id_start = slice_idx * slice_Ht * slice_Wt + batch_offset + intermediate_full_offset;
            } else if constexpr (dim == 1) {
                intermediate_tile_id_start =
                    slice_idx * slice_C * slice_Ht * slice_Wt + batch_offset + intermediate_full_offset;
            } else {
                ASSERT(false);
            }
            for (uint32_t c = 0; c < slice_C; ++c) {
                uint32_t intermediate_pages_read_in_row = pages_in_row_begin;
                uint32_t intermediate_row_offset = row_offset_begin;

                uint32_t tiles_read = tiles_read_begin;
                uint32_t tiles_to_read = tiles_read_end;

                // Write to remote intermediate buffer
                while (tiles_read < tiles_to_read) {
                    uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                    uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                    cb_output.wait_front(tile_granularity);
                    size_t l1_read_addr = cb_output.get_read_ptr();
                    for (uint32_t j = 0; j < num_pages_to_read; j += contig_pages_advanced) {
                        uint32_t num_pages_to_write = std::min(contig_pages_advanced, num_pages_to_read - j);

                        uint32_t first_intermediate_tile_id =
                            intermediate_tile_id_start + intermediate_row_offset + intermediate_pages_read_in_row;
                        auto noc_address0 = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                            intermediate_accessor, first_intermediate_tile_id, 0);

                        intermediate_pages_read_in_row++;
                        if (intermediate_pages_read_in_row == slice_Wt) {
                            intermediate_row_offset += input_tensor_Wt;
                            intermediate_pages_read_in_row -= slice_Wt;
                        }

                        if (num_pages_to_write == 1) {
                            fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                                mux_connection_handle,
                                pkt_unicast_hdr,
                                l1_read_addr,
                                NocUnicastCommandHeader{noc_address0});
                            l1_read_addr += page_size;
                        } else if (num_pages_to_write == 2) {
                            uint32_t second_intermediate_tile_id =
                                intermediate_tile_id_start + intermediate_row_offset + intermediate_pages_read_in_row;

                            intermediate_pages_read_in_row++;
                            if (intermediate_pages_read_in_row == slice_Wt) {
                                intermediate_row_offset += input_tensor_Wt;
                                intermediate_pages_read_in_row -= slice_Wt;
                            }

                            auto noc_address1 = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                                intermediate_accessor, second_intermediate_tile_id, 0);
                            fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                                mux_connection_handle,
                                pkt_scatter_hdr,
                                l1_read_addr,
                                NocUnicastScatterCommandHeader({noc_address0, noc_address1}));
                            l1_read_addr += page_size * 2;
                        } else {
                            ASSERT(false);
                        }
                        noc_obj.async_writes_flushed();
                        tiles_read += num_pages_to_write;
                    }
                    cb_output.pop_front(tile_granularity);

                    chunk_count++;
                    if (chunk_count % chunks_per_sync == 0) {
                        // 2. unicast output ready semaphore
                        fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                            mux_connection_handle,
                            pkt_hdr_seminc,
                            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
                    }
                }
                intermediate_tile_id_start += input_channel_num_pages;
            }

            if (chunk_count % chunks_per_sync != 0) {
                // 2. unicast output ready semaphore
                fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                    mux_connection_handle,
                    pkt_hdr_seminc,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{out_ready_sem_noc_addr_in_pkt, 0});
            }

            // Next slice idx
            if (is_forward) {
                slice_idx--;
            } else {
                slice_idx++;
            }
        }

        // Do write of final reduction and sync local FWD/BWD cores
        if (do_final_reduction) {
            // Write output
            uint32_t output_tile_id_start = b * output_batch_num_pages;
            for (uint32_t c = 0; c < slice_C; ++c) {
                uint32_t tiles_read = tiles_read_begin;
                uint32_t tiles_to_read = tiles_read_end;

                while (tiles_read < tiles_to_read) {
                    uint32_t tiles_remaining_to_read = tiles_to_read - tiles_read;
                    uint32_t num_pages_to_read = std::min(tiles_remaining_to_read, tile_granularity);

                    cb_compute_output.wait_front(tile_granularity);
                    uint32_t l1_read_offset = 0;
                    for (uint32_t j = 0; j < num_pages_to_read; ++j) {
                        uint32_t output_tile_id = output_tile_id_start + tiles_read;
                        noc_obj.async_write(
                            cb_compute_output,
                            output_accessor,
                            page_size,
                            {.offset_bytes = l1_read_offset},
                            {.page_id = output_tile_id});
                        l1_read_offset += page_size;
                        tiles_read++;
                    }

                    if (detail::do_forward_sync(is_forward)) {
                        noc_obj.async_write_barrier();
                    } else {
                        noc_obj.async_writes_flushed();
                    }
                    cb_compute_output.pop_front(tile_granularity);
                    if (detail::do_forward_sync(is_forward)) {
                        // Tell local backwards reader that it can proceed
                        fwd_bwd_sem.up(noc_obj, opposite_core_sem_noc0_x, opposite_core_sem_noc0_y, 1);
                    }
                }
                output_tile_id_start += output_channel_num_pages;
            }
            noc_obj.async_write_barrier();
        }
    }

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();

    if constexpr (num_targets_in_direction != 0) {
        tt::tt_fabric::fabric_client_disconnect(*mux_connection_handle);
        tt::tt_fabric::fabric_endpoint_terminate(*mux_token);
    }

    noc_obj.async_write_barrier();
    noc_obj.async_atomic_barrier();
}

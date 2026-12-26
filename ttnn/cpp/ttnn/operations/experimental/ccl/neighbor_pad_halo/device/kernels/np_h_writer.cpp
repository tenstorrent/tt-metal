// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// H fabric writer of neighbor_pad_halo, directly connected to the fabric: one core per (link, direction).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include <algorithm>
#include <cstdint>

using namespace tt::tt_fabric::linear::experimental;

constexpr bool is_padding_zeros = get_arg(args::is_padding_zeros);
constexpr uint32_t stick_size = get_arg(args::stick_size);
// Corner sticks go to the neighbor's recv scratchpad instead of its DRAM
constexpr bool use_l1_intermediate = get_arg(args::use_l1_intermediate);
constexpr uint32_t ring_size = get_arg(args::ring_size);
constexpr bool direction = get_arg(args::direction);
// Send the corner sticks and raise the neighbor's semaphore before the middle sticks
constexpr bool H_CORNER_FIRST = get_arg(args::corner_first);
// H-send bank-major coalesce factor (0 = per-stick)
constexpr uint32_t H_COALESCE = get_arg(args::coalesce);
constexpr uint32_t NUM_BANKS = get_arg(args::num_dram_banks);

void kernel_main() {
    GlobalSemaphore neighbor_sem(global_sem::neighbor_sem);
    GlobalSemaphore barrier_sem(global_sem::barrier_sem);

    const uint32_t padding = get_arg(args::padding);
    const uint32_t pad2_left = get_arg(args::pad2_left);
    const uint32_t pad2_right = get_arg(args::pad2_right);
    const uint32_t row_sticks = get_arg(args::row_sticks);
    const bool is_first_chip = get_arg(args::is_first_chip);
    const bool is_last_chip = get_arg(args::is_last_chip);
    const ccl_routing_utils::line_unicast_route_info_t unicast_route_info = {
        .dst_mesh_id = static_cast<uint16_t>(get_arg(args::unicast_dst_mesh_id)),
        .dst_chip_id = static_cast<uint16_t>(get_arg(args::unicast_dst_chip_id))};
    const ccl_routing_utils::line_multicast_route_info_t barrier_multicast_route_info = {
        .dst_mesh_id = static_cast<uint16_t>(get_arg(args::mcast_dst_mesh_id)),
        .dst_chip_id = static_cast<uint16_t>(get_arg(args::mcast_dst_chip_id)),
        .e_num_hops = static_cast<uint16_t>(get_arg(args::mcast_e_num_hops)),
        .w_num_hops = static_cast<uint16_t>(get_arg(args::mcast_w_num_hops)),
        .n_num_hops = static_cast<uint16_t>(get_arg(args::mcast_n_num_hops)),
        .s_num_hops = static_cast<uint16_t>(get_arg(args::mcast_s_num_hops))};

    const uint32_t outer_dim_offset_start_id = get_arg(args::outer_dim_offset_start_id);
    const uint32_t outer_dim_size = get_arg(args::outer_dim_size);
    // This core and the opposite-direction core of the link; the same cores are the targets on the neighbor
    const uint8_t same_dir_noc_x = get_arg(args::same_dir_noc_x);
    const uint8_t same_dir_noc_y = get_arg(args::same_dir_noc_y);
    const uint8_t opposite_dir_noc_x = get_arg(args::opposite_dir_noc_x);
    const uint8_t opposite_dir_noc_y = get_arg(args::opposite_dir_noc_y);

    auto fabric_connection = FabricConnectionManager::build_from_optional_bindings(
        fabric::get_token_if_present<"fwd">(), fabric::get_token_if_present<"bwd">());
    // The connection toward the neighbor this core sends to; only for a device that has one
    auto connection = [&]() -> tt::tt_fabric::WorkerToFabricEdmSender& {
        return direction ? fabric_connection.get_backward_connection() : fabric_connection.get_forward_connection();
    };

    const auto dst_accessor = TensorAccessor(tensor::halo);

    Noc noc;
    DataflowBuffer pad_dfb(dfb::pad);
    DataflowBuffer send_dfb(dfb::send);

    // The recv scratchpad sits at the same address on the neighbor device: its program has the same L1 layout.
    uint32_t recv_buf_base = 0;
    if constexpr (use_l1_intermediate) {
        Scratchpad<uint8_t> recv(*scratch::get_token_if_present<"recv">());
        recv_buf_base = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(recv.local_mem()));
    }

    // pre-populate packet headers with proper routing
    auto pkt_hdr = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr, unicast_route_info);
    auto pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);

    auto fabric_send = [&](uint32_t l1_read_addr, uint64_t dst_noc_addr, uint32_t num_bytes) {
        auto& conn = connection();
        pkt_hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc_addr}, num_bytes);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(l1_read_addr, num_bytes);
        conn.send_payload_flush_non_blocking_from_address((uint32_t)pkt_hdr, sizeof(PACKET_HEADER_TYPE));
        noc.async_writes_flushed();
    };

    auto raise_neighbor_sem = [&]() {
        auto& conn = connection();
        const uint64_t sem_noc_addr = safe_get_noc_addr(same_dir_noc_x, same_dir_noc_y, neighbor_sem.address(), 0);
        pkt_hdr_sem_inc->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc_addr, 1u});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)pkt_hdr_sem_inc, sizeof(PACKET_HEADER_TYPE));
        noc.async_writes_flushed();
    };

    fabric_connection.open();

    // Startup barrier: multicast to both cores of the link on all H-axis devices (same column)
    if (!is_last_chip) {
        auto pkt_hdr_barrier = PacketHeaderPool::allocate_header();
        ccl_routing_utils::fabric_set_line_multicast_route(pkt_hdr_barrier, barrier_multicast_route_info);
        fabric_multicast_noc_unicast_atomic_inc_set_state<
            UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
            pkt_hdr_barrier,
            static_cast<uint8_t>(barrier_multicast_route_info.start_distance_in_hops),
            static_cast<uint8_t>(barrier_multicast_route_info.range_hops),
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, 1u});
        fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            &connection(),
            pkt_hdr_barrier,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                safe_get_noc_addr(same_dir_noc_x, same_dir_noc_y, barrier_sem.address(), 0), 0});
        fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
            &connection(),
            pkt_hdr_barrier,
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                safe_get_noc_addr(opposite_dir_noc_x, opposite_dir_noc_y, barrier_sem.address(), 0), 0});
    }
    if constexpr (ring_size > 1) {
        barrier_sem.wait_min(ring_size - 1);
    }
    barrier_sem.set(0);

    // Corner sticks, which the W exchange forwards: the first pad2_right and the last pad2_left of the row
    const uint32_t left_corner_end = std::min(pad2_right, row_sticks);
    const uint32_t right_corner_start = std::max(row_sticks - std::min(pad2_left, row_sticks), left_corner_end);
    auto is_corner_stick = [&](uint32_t iter) { return iter < left_corner_end || iter >= right_corner_start; };

    // Commit one incoming corner stick from the reader to the halo buffer.
    auto commit_stick = [&](uint32_t page) {
        pad_dfb.wait_front(1);
        noc.async_write(pad_dfb, dst_accessor, stick_size, {}, {.page_id = page});
        noc.async_write_barrier();
        pad_dfb.pop_front(1);
    };

    uint32_t outer_dim_offset = outer_dim_offset_start_id;
    uint32_t recv_offset = 0;  // accumulates across all outer_dims (no reuse)
    for (uint32_t outer_dim = 0; outer_dim < outer_dim_size; outer_dim++) {
        if (is_first_chip) {
            // Zeros: one entry for the whole row. Replicate: one entry per stick.
            if constexpr (is_padding_zeros) {
                pad_dfb.wait_front(1);
            }
            for (uint32_t iter = 0; iter < row_sticks; ++iter) {
                if constexpr (!is_padding_zeros) {
                    pad_dfb.wait_front(1);
                }
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    noc.async_write(
                        pad_dfb,
                        dst_accessor,
                        stick_size,
                        {},
                        {.page_id = outer_dim_offset + pad_id * row_sticks + iter});
                }
                noc.async_write_barrier();
                if constexpr (!is_padding_zeros) {
                    pad_dfb.pop_front(1);
                }
            }
            if constexpr (is_padding_zeros) {
                pad_dfb.pop_front(1);
            }
        }

        if (!is_last_chip) {
            if (use_l1_intermediate && H_CORNER_FIRST) {
                send_dfb.wait_front(row_sticks);
                const uint32_t row_l1_addr = send_dfb.get_read_ptr();
                // Pass 1: corner sticks -> neighbor L1.
                for (uint32_t iter = 0; iter < row_sticks; ++iter) {
                    if (is_corner_stick(iter)) {
                        fabric_send(
                            row_l1_addr + iter * stick_size,
                            safe_get_noc_addr(same_dir_noc_x, same_dir_noc_y, recv_buf_base + recv_offset, 0),
                            stick_size);
                        recv_offset += stick_size;
                    }
                }
                noc.async_write_barrier();

                // Corners delivered: raise the recv sem before the middle bulk so the neighbor commits them early.
                raise_neighbor_sem();

                // Pass 2: bulk middle sticks -> neighbor DRAM (off the H-recv critical path).
                for (uint32_t iter = left_corner_end; iter < right_corner_start; ++iter) {
                    fabric_send(
                        row_l1_addr + iter * stick_size,
                        dst_accessor.get_noc_addr(outer_dim_offset + iter, 0, 0),
                        stick_size);
                }
                noc.async_write_barrier();
                send_dfb.pop_front(row_sticks);
            } else {
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    const uint32_t row_page = outer_dim_offset + pad_id * row_sticks;
                    send_dfb.wait_front(row_sticks);
                    uint32_t l1_read_addr = send_dfb.get_read_ptr();
                    if constexpr (H_COALESCE > 0) {
                        // Entries are in dst-bank order: ship up to H_COALESCE same-bank sticks per packet.
                        for (uint32_t j = 0; j < NUM_BANKS; j++) {
                            for (uint32_t w = j; w < row_sticks;) {
                                const uint64_t dst_noc_addr = dst_accessor.get_noc_addr(row_page + w, 0, 0);
                                uint32_t g = 0;
                                for (; g < H_COALESCE && w < row_sticks; w += NUM_BANKS) {
                                    g++;
                                }
                                fabric_send(l1_read_addr, dst_noc_addr, g * stick_size);
                                l1_read_addr += g * stick_size;
                            }
                        }
                    } else {
                        for (uint32_t iter = 0; iter < row_sticks; ++iter) {
                            uint64_t dst_noc_addr;
                            if (use_l1_intermediate && is_corner_stick(iter)) {
                                dst_noc_addr =
                                    safe_get_noc_addr(same_dir_noc_x, same_dir_noc_y, recv_buf_base + recv_offset, 0);
                                recv_offset += stick_size;
                            } else {
                                dst_noc_addr = dst_accessor.get_noc_addr(row_page + iter, 0, 0);
                            }
                            fabric_send(l1_read_addr, dst_noc_addr, stick_size);
                            l1_read_addr += stick_size;
                        }
                    }
                    send_dfb.pop_front(row_sticks);
                }
                raise_neighbor_sem();
            }
        }

        // Per-batch H-commit: write this outer_dim's incoming corner sticks to the halo buffer
        if constexpr (use_l1_intermediate) {
            if (!is_first_chip) {
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    const uint32_t row_page = outer_dim_offset + pad_id * row_sticks;
                    for (uint32_t iter = 0; iter < left_corner_end; iter++) {
                        commit_stick(row_page + iter);
                    }
                    for (uint32_t iter = right_corner_start; iter < row_sticks; iter++) {
                        commit_stick(row_page + iter);
                    }
                }
            }
        }

        outer_dim_offset += padding * row_sticks;
    }

    noc.async_write_barrier();
    fabric_connection.close();

#ifdef SIGNAL_W_READERS
    // The H halo is in DRAM: release the W readers, which read its corners.
    const auto w_reader_noc_x = get_arg(args::w_reader_noc_x);
    const auto w_reader_noc_y = get_arg(args::w_reader_noc_y);
    for (uint32_t t = 0; t < get_arg(args::num_w_readers); t++) {
        barrier_sem.up(noc, w_reader_noc_x[t], w_reader_noc_y[t], 1);
    }
    noc.async_atomic_barrier();
#endif
}

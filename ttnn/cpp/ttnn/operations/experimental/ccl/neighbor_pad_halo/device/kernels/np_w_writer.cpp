// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// W fabric writer of neighbor_pad_halo, directly connected to the fabric: one core per (link, direction).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_common/kernels/np_reorder.hpp"
#include <cstdint>

constexpr uint32_t stick_size = get_arg(args::stick_size);
constexpr bool direction = get_arg(args::direction);
// W-send bank-major coalesce factor (0 = per-stick)
constexpr uint32_t W_COALESCE = get_arg(args::coalesce);
constexpr uint32_t NUM_BANKS = get_arg(args::num_dram_banks);

void kernel_main() {
    GlobalSemaphore neighbor_sem(global_sem::neighbor_sem);
    GlobalSemaphore startup_sem(global_sem::startup_sem);

    const uint32_t input_H_dev = get_arg(args::input_halo_dim_size);
    const uint32_t padding_h = get_arg(args::padding_h);
    const uint32_t padding = get_arg(args::padding);
    const bool is_first_chip = get_arg(args::is_first_chip);
    const bool is_last_chip = get_arg(args::is_last_chip);
    const ccl_routing_utils::line_unicast_route_info_t unicast_route_info = {
        .dst_mesh_id = static_cast<uint16_t>(get_arg(args::unicast_dst_mesh_id)),
        .dst_chip_id = static_cast<uint16_t>(get_arg(args::unicast_dst_chip_id))};

    // First page of this core's rows in the W section of the halo buffer
    const uint32_t base = get_arg(args::base);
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
    DataflowBuffer send_dfb(dfb::send);

    auto pkt_hdr = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr, unicast_route_info);
    auto pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);

    // Send the first num_bytes at the front of the send DFB to a page of the neighbor's halo buffer.
    auto fabric_send = [&](uint32_t page, uint32_t num_bytes) {
        auto& conn = connection();
        pkt_hdr->to_noc_unicast_write(
            tt::tt_fabric::NocUnicastCommandHeader{dst_accessor.get_noc_addr(page, 0, 0)}, num_bytes);
        conn.wait_for_empty_write_slot();
        conn.send_payload_without_header_non_blocking_from_address(send_dfb.get_read_ptr(), num_bytes);
        conn.send_payload_flush_non_blocking_from_address((uint32_t)pkt_hdr, sizeof(PACKET_HEADER_TYPE));
        noc.async_writes_flushed();
    };

    auto raise_remote_sem = [&](uint8_t noc_x, uint8_t noc_y, const GlobalSemaphore& sem, uint32_t value) {
        auto& conn = connection();
        pkt_hdr_sem_inc->to_noc_unicast_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(noc_x, noc_y, sem.address(), 0), value});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address((uint32_t)pkt_hdr_sem_inc, sizeof(PACKET_HEADER_TYPE));
        noc.async_writes_flushed();
    };

    fabric_connection.open();

    // Startup barrier with the adjacent W devices: 1-hop unicast to both cores of the link on the neighbor, then wait
    // for one increment from each neighbor.
    if (!is_last_chip) {
        raise_remote_sem(same_dir_noc_x, same_dir_noc_y, startup_sem, 1);
        raise_remote_sem(opposite_dir_noc_x, opposite_dir_noc_y, startup_sem, 1);
    }
    startup_sem.wait_min((is_first_chip ? 0u : 1u) + (is_last_chip ? 0u : 1u));
    startup_sem.set(0);

    if (W_COALESCE > 0 && !is_first_chip && !is_last_chip) {
        // Middle device: ship up to W_COALESCE same-bank sticks per packet, in lockstep with np_phase2_w_reader.
        for (uint32_t j = 0; j < NUM_BANKS; j++) {
            for (uint32_t r = j; r < outer_dim_size;) {
                const uint32_t dst_page = base + r;
                uint32_t g = 0;
                for (; g < W_COALESCE && r < outer_dim_size; r += NUM_BANKS) {
                    g++;
                }
                send_dfb.wait_front(W_COALESCE);
                fabric_send(dst_page, g * stick_size);
                send_dfb.pop_front(W_COALESCE);
            }
        }
        raise_remote_sem(same_dir_noc_x, same_dir_noc_y, neighbor_sem, outer_dim_size);
    } else {
        // Lockstep with np_phase2_w_reader: interior rows first when frames align.
        const uint32_t h_total = input_H_dev + 2 * padding_h;
        const uint32_t slice_frames = outer_dim_size / h_total;
        const bool interior_first = outer_dim_size == slice_frames * h_total;
        for (uint32_t outer_dim = 0; outer_dim < outer_dim_size; outer_dim++) {
            uint32_t row = outer_dim;
            if (interior_first) {
                uint32_t frame_in_slice, h_padded;
                np_reorder_batch(outer_dim, slice_frames, input_H_dev, padding_h, frame_in_slice, h_padded);
                row = frame_in_slice * h_total + h_padded;
            }
            const uint32_t row_page = base + row * padding;
            if (is_first_chip) {
                send_dfb.wait_front(1);
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    noc.async_write(send_dfb, dst_accessor, stick_size, {}, {.page_id = row_page + pad_id});
                }
                noc.async_write_barrier();
                send_dfb.pop_front(1);
            }
            if (!is_last_chip) {
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    send_dfb.wait_front(1);
                    fabric_send(row_page + pad_id, stick_size);
                    send_dfb.pop_front(1);
                }
                raise_remote_sem(same_dir_noc_x, same_dir_noc_y, neighbor_sem, 1);
            }
        }
    }

    noc.async_write_barrier();
    fabric_connection.close();
}

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_routing_utils.hpp"
#include "cpp/ttnn/operations/ccl/kernel_common/worker_sync_utils.hpp"
#include "cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "cpp/ttnn/operations/ccl/common/kernels/minimal_ccl_common.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include <cstdint>
#include <utility>
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

using namespace tt::tt_fabric::linear::experimental;

// Compile-time args (uniform across all cores sharing this kernel)
constexpr bool is_padding_zeros = get_arg(args::is_padding_zeros);
constexpr uint32_t stick_size = get_arg(args::stick_size);
constexpr bool use_l1_intermediate = get_arg(args::use_l1_intermediate);
constexpr bool handle_incoming_writes = get_arg(args::handle_incoming_writes);
constexpr bool is_w_fabric_writer = get_arg(args::is_w_fabric_writer);
constexpr uint32_t ring_size = get_arg(args::ring_size);

void kernel_main() {
    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////
    const size_t neighbor_sem = GlobalSemaphore(global_sem::neighbor_sem).address();
    const size_t barrier_sem = GlobalSemaphore(global_sem::barrier_sem).address();

    // Common runtime args
    const uint32_t input_halo_dim_size = get_arg(args::input_halo_dim_size);
    const uint32_t output_halo_dim_size = get_arg(args::output_halo_dim_size);
    const uint32_t padding_left = get_arg(args::padding_left);
    const uint32_t num_sticks_per_halo_dim = get_arg(args::num_sticks_per_halo_dim);
    bool use_barrier_sem = get_arg(args::use_barrier_sem);
    // Phase 2 barrier signal targets (0 for 1D, >0 for 2D): up to 8 W fabric cores
    const uint32_t num_phase2_signal_targets = get_arg(args::num_phase2_signal_targets);
    const auto signal_noc_x = get_arg(args::phase2_signal_noc_x);
    const auto signal_noc_y = get_arg(args::phase2_signal_noc_y);

    // Per-core runtime args: work split, direction and routes
    const uint32_t outer_dim_offset_start_id = get_arg(args::outer_dim_offset_start_id);
    const uint32_t stick_start_id = get_arg(args::stick_start_id);
    const uint32_t outer_dim_size = get_arg(args::outer_dim_size);
    const uint32_t padding = get_arg(args::padding);
    const uint32_t num_sticks_to_read = get_arg(args::num_sticks_to_read);
    const uint8_t neighbor_sem_noc0_x = get_arg(args::neighbor_sem_noc0_x);
    const uint8_t neighbor_sem_noc0_y = get_arg(args::neighbor_sem_noc0_y);
    const uint8_t barrier_sem_noc0_x = get_arg(args::barrier_sem_noc0_x);
    const uint8_t barrier_sem_noc0_y = get_arg(args::barrier_sem_noc0_y);
    const bool is_first_chip = get_arg(args::is_first_chip);
    const bool is_last_chip = get_arg(args::is_last_chip);
    const bool direction = get_arg(args::direction);
    const auto unicast_route = get_arg(args::unicast_route);
    const auto barrier_mcast_route = get_arg(args::barrier_mcast_route);
    const ccl_routing_utils::line_unicast_route_info_t unicast_route_info = {
        .dst_mesh_id = static_cast<uint16_t>(unicast_route[0]), .dst_chip_id = static_cast<uint16_t>(unicast_route[1])};
    const ccl_routing_utils::line_multicast_route_info_t barrier_multicast_route_info = {
        .dst_mesh_id = static_cast<uint16_t>(barrier_mcast_route[0]),
        .dst_chip_id = static_cast<uint16_t>(barrier_mcast_route[1]),
        .e_num_hops = static_cast<uint16_t>(barrier_mcast_route[2]),
        .w_num_hops = static_cast<uint16_t>(barrier_mcast_route[3]),
        .n_num_hops = static_cast<uint16_t>(barrier_mcast_route[4]),
        .s_num_hops = static_cast<uint16_t>(barrier_mcast_route[5])};

    // Each writer binds the fabric connection toward the neighbour it sends to, when that neighbour exists.
    auto fabric_connection = FabricConnectionManager::build_from_optional_bindings(
        fabric::get_token_if_present<"fwd">(), fabric::get_token_if_present<"bwd">());

    // W writer two-pass args (W writers only)
    const uint32_t w2_t_start = get_arg(args::w2_t_start);
    const uint32_t w2_t_count = get_arg(args::w2_t_count);
    const uint32_t w2_h_pad_top = get_arg(args::w2_h_pad_top);
    const uint32_t w2_h_in = get_arg(args::w2_h_in);
    const uint32_t w2_h_pad_bot = get_arg(args::w2_h_pad_bot);
    const uint32_t w2_h_out = get_arg(args::w2_h_out);

    const auto dst_accessor = TensorAccessor(tensor::output);

    Noc noc_obj;
    DataflowBuffer cb_output(dfb::out);

    // L1 intermediate: the recv scratchpad base address (same on the neighbor device: same L1 layout)
    uint32_t recv_buf_base = 0;
    if constexpr (use_l1_intermediate) {
        Scratchpad<uint8_t> recv(*scratch::get_token_if_present<"recv">());
        recv_buf_base = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(recv.local_mem()));
    }

    // pre-populate packet headers with proper routing
    auto pkt_hdr = PacketHeaderPool::allocate_header();
    ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr, unicast_route_info);
    auto pkt_hdr_sem_inc = PacketHeaderPool::allocate_header();

    // H writers: always open fabric at start (for data transfer in main loop).
    // W writers: open at start only when startup barrier is enabled (defer data transfer until CB ready).
    bool fabric_opened = false;
    if (!is_w_fabric_writer || use_barrier_sem) {
        fabric_connection.open();
        fabric_opened = true;
    }

    // Startup barrier: sync across all devices before sending new fabric data.
    // H writers: multicast to all H-axis devices (same column, consistent harvesting).
    // W writers: 1-hop unicast to immediate W neighbor only.
    //   W-axis devices span different UBBs with potentially different core harvesting,
    //   so multicast (which targets fixed NOC x,y) would hit wrong cores on remote devices.
    //   H all-to-all multicast + W 1-hop unicast transitively synchronizes the full mesh.
    if (use_barrier_sem) {
        if constexpr (!is_w_fabric_writer) {
            // H barrier: multicast to all H-axis devices (same column)
            auto pkt_hdr_barrier_sem_inc = PacketHeaderPool::allocate_header();

            if (!is_last_chip) {
                // Set up multicast routing and atomic inc state
                ccl_routing_utils::fabric_set_line_multicast_route(
                    pkt_hdr_barrier_sem_inc, barrier_multicast_route_info);
                fabric_multicast_noc_unicast_atomic_inc_set_state<
                    UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
                    pkt_hdr_barrier_sem_inc,
                    static_cast<uint8_t>(barrier_multicast_route_info.start_distance_in_hops),
                    static_cast<uint8_t>(barrier_multicast_route_info.range_hops),
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, static_cast<uint32_t>(1)});

                // Multicast to same-direction cores on all reachable devices
                uint64_t same_dir_noc_addr =
                    safe_get_noc_addr(neighbor_sem_noc0_x, neighbor_sem_noc0_y, barrier_sem, 0);
                if (direction) {
                    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        &fabric_connection.get_backward_connection(),
                        pkt_hdr_barrier_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{same_dir_noc_addr, 0});
                } else {
                    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        &fabric_connection.get_forward_connection(),
                        pkt_hdr_barrier_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{same_dir_noc_addr, 0});
                }

                // Multicast to opposite-direction cores on all reachable devices
                uint64_t opp_dir_noc_addr = safe_get_noc_addr(barrier_sem_noc0_x, barrier_sem_noc0_y, barrier_sem, 0);
                if (direction) {
                    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        &fabric_connection.get_backward_connection(),
                        pkt_hdr_barrier_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{opp_dir_noc_addr, 0});
                } else {
                    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
                        &fabric_connection.get_forward_connection(),
                        pkt_hdr_barrier_sem_inc,
                        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{opp_dir_noc_addr, 0});
                }
            }

            if constexpr (ring_size > 1) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), ring_size - 1);
            }
        } else {
            // W barrier: 1-hop unicast to immediate W neighbor only.
            // neighbor_sem_noc0_x/y and barrier_sem_noc0_x/y are NOC coords of the local
            // device's worker cores. Since NOC coords are not chip-dependent, these are
            // valid targets on the neighbor device as well.
            if (!is_last_chip) {
                auto pkt_hdr_barrier_sem_inc = PacketHeaderPool::allocate_header();

                // Unicast barrier inc to same-direction W core on immediate neighbor
                uint64_t same_dir_noc_addr =
                    safe_get_noc_addr(neighbor_sem_noc0_x, neighbor_sem_noc0_y, barrier_sem, 0);
                pkt_hdr_barrier_sem_inc->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{same_dir_noc_addr, 1u});
                ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_barrier_sem_inc, unicast_route_info);
                if (direction) {
                    fabric_connection.get_backward_connection().wait_for_empty_write_slot();
                    fabric_connection.get_backward_connection().send_payload_flush_blocking_from_address(
                        (uint32_t)pkt_hdr_barrier_sem_inc, sizeof(PACKET_HEADER_TYPE));
                } else {
                    fabric_connection.get_forward_connection().wait_for_empty_write_slot();
                    fabric_connection.get_forward_connection().send_payload_flush_blocking_from_address(
                        (uint32_t)pkt_hdr_barrier_sem_inc, sizeof(PACKET_HEADER_TYPE));
                }

                // Unicast barrier inc to opposite-direction W core on immediate neighbor
                uint64_t opp_dir_noc_addr = safe_get_noc_addr(barrier_sem_noc0_x, barrier_sem_noc0_y, barrier_sem, 0);
                pkt_hdr_barrier_sem_inc->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{opp_dir_noc_addr, 1u});
                ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_barrier_sem_inc, unicast_route_info);
                if (direction) {
                    fabric_connection.get_backward_connection().wait_for_empty_write_slot();
                    fabric_connection.get_backward_connection().send_payload_flush_blocking_from_address(
                        (uint32_t)pkt_hdr_barrier_sem_inc, sizeof(PACKET_HEADER_TYPE));
                } else {
                    fabric_connection.get_forward_connection().wait_for_empty_write_slot();
                    fabric_connection.get_forward_connection().send_payload_flush_blocking_from_address(
                        (uint32_t)pkt_hdr_barrier_sem_inc, sizeof(PACKET_HEADER_TYPE));
                }
            }

            // Wait for 1 barrier inc from each adjacent W device (if it exists)
            uint32_t w_barrier_wait = (is_first_chip ? 0u : 1u) + (is_last_chip ? 0u : 1u);
            if (w_barrier_wait > 0) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), w_barrier_wait);
            }
        }
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(barrier_sem), 0);
    }

    // Corners-only optimization for 2D H writers:
    // Only W-boundary sticks (corners) go to neighbor L1; non-corner sticks go directly to DRAM.
    // Phase 2 W reader only needs corners, so this is safe.
    // Derivation: the output row is [pad2_left | W interior sticks | pad2_right].
    // The factory sets stick_start_id = pad2_left (the W offset where interior data begins),
    // num_sticks_per_halo_dim = W + pad2_left + pad2_right (full output row width),
    // and num_sticks_to_read = W (interior width). So:
    //   pad2_left_sticks  = stick_start_id = pad2_left
    //   pad2_right_sticks = (W + pad2_left + pad2_right) - W - pad2_left = pad2_right
    // These can be different (asymmetric W padding is supported).
    uint32_t pad2_left_sticks = 0;
    uint32_t pad2_right_sticks = 0;
    if constexpr (use_l1_intermediate && !is_w_fabric_writer) {
        pad2_left_sticks = stick_start_id;
        pad2_right_sticks = num_sticks_per_halo_dim - num_sticks_to_read - stick_start_id;
    }

    // Per-row processing body shared between H writer sequential loop and W writer two-pass loop.
    // Captured by reference so it sees all local variables (outer_dim_offset, l1_buf_offset, etc.).
    uint32_t outer_dim_offset = outer_dim_offset_start_id;
    uint32_t l1_buf_offset = 0;  // L1 intermediate: accumulates across all outer_dims (no reuse)

    auto process_one_row = [&]() {
        if (is_first_chip) {
            if (!is_padding_zeros) {
                // Replicate a slice of 1 from input to output
                uint32_t dst_stick_id = 0;
                if (direction) {
                    dst_stick_id = (output_halo_dim_size - padding) * num_sticks_per_halo_dim + stick_start_id;
                } else {
                    dst_stick_id = stick_start_id;
                }
                dst_stick_id += outer_dim_offset;
                for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
                    cb_output.wait_front(1);
                    if constexpr (is_w_fabric_writer) {
                        if (!fabric_opened) {
                            fabric_connection.open();
                            fabric_opened = true;
                        }
                    }
                    uint32_t l1_read_addr = cb_output.get_read_ptr();

                    for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                        noc_obj.async_write(
                            CoreLocalMem<uint8_t>(l1_read_addr),
                            dst_accessor,
                            stick_size,
                            {},
                            {.page_id = dst_stick_id + pad_id * num_sticks_per_halo_dim});
                    }
                    dst_stick_id++;

                    noc_obj.async_write_barrier();
                    cb_output.pop_front(1);
                }
            } else {
                uint32_t dst_stick_id = 0;
                if (direction) {
                    dst_stick_id = (output_halo_dim_size - padding) * num_sticks_per_halo_dim + stick_start_id;
                } else {
                    dst_stick_id = stick_start_id;
                }
                dst_stick_id += outer_dim_offset;
                cb_output.wait_front(1);
                if constexpr (is_w_fabric_writer) {
                    if (!fabric_opened) {
                        fabric_connection.open();
                        fabric_opened = true;
                    }
                }
                uint32_t l1_read_addr = cb_output.get_read_ptr();
                for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
                    for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                        noc_obj.async_write(
                            CoreLocalMem<uint8_t>(l1_read_addr),
                            dst_accessor,
                            stick_size,
                            {},
                            {.page_id = dst_stick_id + pad_id * num_sticks_per_halo_dim});
                    }
                    dst_stick_id++;

                    noc_obj.async_write_barrier();
                }
                cb_output.pop_front(1);
            }
        }

        if (!is_last_chip) {
            // Read the "end" of each slice into the CB to write to the neighbor
            for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                uint32_t dst_stick_id = 0;
                if (direction) {
                    dst_stick_id =
                        (output_halo_dim_size - (padding - pad_id)) * num_sticks_per_halo_dim + stick_start_id;
                } else {
                    dst_stick_id = pad_id * num_sticks_per_halo_dim + stick_start_id;
                }
                dst_stick_id += outer_dim_offset;
                for (uint32_t iter = 0; iter < num_sticks_to_read; ++iter) {
                    cb_output.wait_front(1);
                    if constexpr (is_w_fabric_writer) {
                        if (!fabric_opened) {
                            fabric_connection.open();
                            fabric_opened = true;
                        }
                    }
                    uint32_t l1_read_addr = cb_output.get_read_ptr();

                    uint64_t dst_noc_addr;
                    if constexpr (use_l1_intermediate && !is_w_fabric_writer) {
                        // Corners-only: W-boundary sticks go to L1, rest to DRAM
                        bool is_corner =
                            (iter < pad2_right_sticks) || (iter >= (num_sticks_to_read - pad2_left_sticks));
                        if (is_corner) {
                            dst_noc_addr = safe_get_noc_addr(
                                neighbor_sem_noc0_x, neighbor_sem_noc0_y, recv_buf_base + l1_buf_offset, 0);
                            l1_buf_offset += stick_size;
                        } else {
                            // Non-corner: send directly to neighbor's output DRAM
                            dst_noc_addr = dst_accessor.get_noc_addr(dst_stick_id, 0, 0);
                        }
                    } else if constexpr (use_l1_intermediate) {
                        // W writer: all sticks to L1
                        dst_noc_addr = safe_get_noc_addr(
                            neighbor_sem_noc0_x, neighbor_sem_noc0_y, recv_buf_base + l1_buf_offset, 0);
                        l1_buf_offset += stick_size;
                    } else {
                        dst_noc_addr = dst_accessor.get_noc_addr(dst_stick_id, 0, 0);
                    }

                    pkt_hdr->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_noc_addr}, stick_size);
                    if (direction) {
                        fabric_connection.get_backward_connection().wait_for_empty_write_slot();
                        fabric_connection.get_backward_connection()
                            .send_payload_without_header_non_blocking_from_address(l1_read_addr, stick_size);
                        fabric_connection.get_backward_connection().send_payload_flush_non_blocking_from_address(
                            (uint32_t)pkt_hdr, sizeof(PACKET_HEADER_TYPE));
                    } else {
                        fabric_connection.get_forward_connection().wait_for_empty_write_slot();
                        fabric_connection.get_forward_connection()
                            .send_payload_without_header_non_blocking_from_address(l1_read_addr, stick_size);
                        fabric_connection.get_forward_connection().send_payload_flush_non_blocking_from_address(
                            (uint32_t)pkt_hdr, sizeof(PACKET_HEADER_TYPE));
                    }
                    noc_obj.async_writes_flushed();

                    dst_stick_id++;

                    noc_obj.async_write_barrier();
                    cb_output.pop_front(1);
                }
            }

            // unicast output ready semaphore
            uint64_t neighbor_sem_noc_addr_in_pkt =
                safe_get_noc_addr(neighbor_sem_noc0_x, neighbor_sem_noc0_y, neighbor_sem, 0);
            pkt_hdr_sem_inc->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
                neighbor_sem_noc_addr_in_pkt, static_cast<uint32_t>(1)});  // increment 1
            // Write the unicast packet
            if (direction) {
                fabric_connection.get_backward_connection().wait_for_empty_write_slot();
                ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);
                fabric_connection.get_backward_connection().send_payload_flush_blocking_from_address(
                    (uint32_t)pkt_hdr_sem_inc, sizeof(PACKET_HEADER_TYPE));

            } else {
                fabric_connection.get_forward_connection().wait_for_empty_write_slot();
                ccl_routing_utils::fabric_set_line_unicast_route(pkt_hdr_sem_inc, unicast_route_info);
                fabric_connection.get_forward_connection().send_payload_flush_blocking_from_address(
                    (uint32_t)pkt_hdr_sem_inc, sizeof(PACKET_HEADER_TYPE));
            }
            noc_obj.async_writes_flushed();
        }
    };  // end process_one_row

    if constexpr (!is_w_fabric_writer) {
        // H writer: sequential outer_dim loop (unchanged)
        for (uint32_t outer_dim = 0; outer_dim < outer_dim_size; outer_dim++) {
            process_one_row();
            // No local interior copy in this kernel. Dedicated local-copy kernels handle that work.
            outer_dim_offset += (num_sticks_per_halo_dim * output_halo_dim_size);
        }
    } else {
        // W writer two-pass loop.
        // Pass 1: interior rows (h_pad_top <= row < h_pad_top + h_in per T batch).
        // CB is fed by W reader Phase 1 which reads from INPUT DRAM — no barrier needed.
        for (uint32_t t = 0; t < w2_t_count; ++t) {
            for (uint32_t h = 0; h < w2_h_in; ++h) {
                // dst_row is the flat output row index for interior row h in T batch (w2_t_start + t)
                uint32_t dst_row = (w2_t_start + t) * w2_h_out + w2_h_pad_top + h;
                outer_dim_offset = dst_row * output_halo_dim_size;
                process_one_row();
            }
        }
        // Pass 2: H-pad rows (corners). CB is fed by W reader Phase 2 after H barrier.
        for (uint32_t t = 0; t < w2_t_count; ++t) {
            // Top H-pad rows
            for (uint32_t h = 0; h < w2_h_pad_top; ++h) {
                uint32_t dst_row = (w2_t_start + t) * w2_h_out + h;
                outer_dim_offset = dst_row * output_halo_dim_size;
                process_one_row();
            }
            // Bottom H-pad rows
            for (uint32_t h = 0; h < w2_h_pad_bot; ++h) {
                uint32_t dst_row = (w2_t_start + t) * w2_h_out + w2_h_pad_top + w2_h_in + h;
                outer_dim_offset = dst_row * output_halo_dim_size;
                process_one_row();
            }
        }
    }

    // Ensure all DRAM writes from main loop are complete.
    noc_obj.async_write_barrier();

    // Incoming writes: pop sticks that the paired reader pushed from its L1 recv buffer
    // (fabric-delivered padding from neighbor) and write to output DRAM.
    // Used by both H fabric writers (incoming H halo) and W fabric writers (incoming W padding).
    if constexpr (handle_incoming_writes) {
        if (!is_first_chip) {
            uint32_t inc_offset = outer_dim_offset_start_id;
            for (uint32_t od = 0; od < outer_dim_size; od++) {
                for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
                    uint32_t row_offset;
                    if (direction) {
                        row_offset = (output_halo_dim_size - padding + pad_id) * num_sticks_per_halo_dim;
                    } else {
                        row_offset = pad_id * num_sticks_per_halo_dim;
                    }
                    uint32_t base_dst = inc_offset + row_offset + stick_start_id;

                    if constexpr (use_l1_intermediate && !is_w_fabric_writer) {
                        if (pad2_right_sticks + pad2_left_sticks >= num_sticks_to_read) {
                            // Overlap: all sticks are corners, pop exactly num_sticks_to_read
                            for (uint32_t c = 0; c < num_sticks_to_read; c++) {
                                cb_output.wait_front(1);
                                noc_obj.async_write(cb_output, dst_accessor, stick_size, {}, {.page_id = base_dst + c});
                                noc_obj.async_write_barrier();
                                cb_output.pop_front(1);
                            }
                        } else {
                            // Corners-only: pop left corners then right corners from CB
                            // Left corners: first pad2_right_sticks of interior
                            for (uint32_t c = 0; c < pad2_right_sticks; c++) {
                                cb_output.wait_front(1);
                                noc_obj.async_write(cb_output, dst_accessor, stick_size, {}, {.page_id = base_dst + c});
                                noc_obj.async_write_barrier();
                                cb_output.pop_front(1);
                            }
                            // Right corners: last pad2_left_sticks of interior
                            uint32_t right_start = base_dst + (num_sticks_to_read - pad2_left_sticks);
                            for (uint32_t c = 0; c < pad2_left_sticks; c++) {
                                cb_output.wait_front(1);
                                noc_obj.async_write(
                                    cb_output, dst_accessor, stick_size, {}, {.page_id = right_start + c});
                                noc_obj.async_write_barrier();
                                cb_output.pop_front(1);
                            }
                        }
                    } else {
                        // Original: all sticks sequentially
                        uint32_t dst_stick_id = base_dst;
                        for (uint32_t iter = 0; iter < num_sticks_to_read; iter++) {
                            cb_output.wait_front(1);
                            noc_obj.async_write(cb_output, dst_accessor, stick_size, {}, {.page_id = dst_stick_id});
                            noc_obj.async_write_barrier();
                            cb_output.pop_front(1);
                            dst_stick_id++;
                        }
                    }
                }
                inc_offset += num_sticks_per_halo_dim * output_halo_dim_size;
            }
        }
    }

    // Close fabric connection.
    if (fabric_opened) {
        noc_obj.async_write_barrier();
        fabric_connection.close();
    }

    // Signal Phase 2 AFTER fabric close and all work is complete.
    // Uses barrier_sem from CRTA[3] — same for all targets.
    noc_obj.async_write_barrier();
    for (uint32_t st = 0; st < num_phase2_signal_targets; st++) {
        uint64_t sem_noc_addr = get_noc_addr(signal_noc_x[st], signal_noc_y[st], barrier_sem);
        noc_semaphore_inc(sem_noc_addr, 1);
    }
    noc_obj.async_atomic_barrier();
}

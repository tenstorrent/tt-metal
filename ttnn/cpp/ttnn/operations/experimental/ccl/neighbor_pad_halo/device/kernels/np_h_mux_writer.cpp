// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// H fabric writer of neighbor_pad_halo for large sends: several workers per (link, direction) feed the link through a
// fabric mux. The workers of an edge device's outward direction have no mux and only write the local padding.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include <cstdint>

using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t stick_size = get_arg(args::stick_size);
constexpr uint32_t H_COALESCE = get_arg(args::coalesce);
constexpr uint32_t NUM_BANKS = get_arg(args::num_dram_banks);

void kernel_main() {
    GlobalSemaphore neighbor_sem(global_sem::neighbor_sem);

    const uint32_t padding = get_arg(args::padding);
    const uint32_t row_sticks = get_arg(args::row_sticks);

    // First page of this worker's frames in the H section of the halo buffer
    const uint32_t h_base = get_arg(args::h_base);
    const uint32_t outer_dim_count = get_arg(args::outer_dim_count);
    // This core: the same core is the target on the neighbor
    const uint8_t same_dir_noc_x = get_arg(args::same_dir_noc_x);
    const uint8_t same_dir_noc_y = get_arg(args::same_dir_noc_y);
    const bool is_first_chip = get_arg(args::is_first_chip);

    const auto dst_accessor = TensorAccessor(tensor::halo);

    Noc noc;
    DataflowBuffer pad_dfb(dfb::pad);
    DataflowBuffer send_dfb(dfb::send);

#ifdef HAS_MUX
    // Waits for the mux to be ready to accept connections.
    auto mux_connection =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux::v1::mux.num_buffers_per_client()>(
            fabric_mux::v1::mux);
    tt::tt_fabric::fabric_client_connect(mux_connection);

    constexpr uint8_t num_hops = 1;
    auto pkt_hdr = PacketHeaderPool::allocate_header();
    fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        pkt_hdr, num_hops, nullptr, static_cast<uint16_t>(H_COALESCE * stick_size));
    auto pkt_hdr_sem = PacketHeaderPool::allocate_header();
    fabric_unicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        pkt_hdr_sem, num_hops, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, outer_dim_count});
#endif

    // Compact H-section layout: rows are [frame][pad_id][W], stride padding rows per frame
    for (uint32_t od = 0; od < outer_dim_count; od++) {
        const uint32_t frame_base = h_base + od * padding * row_sticks;
        if (is_first_chip) {
            // Zero padding for this device's edge H-halo (no fabric): one entry for all its sticks
            pad_dfb.wait_front(1);
            for (uint32_t stick = 0; stick < padding * row_sticks; stick++) {
                noc.async_write(pad_dfb, dst_accessor, stick_size, {}, {.page_id = frame_base + stick});
            }
            noc.async_write_barrier();
            pad_dfb.pop_front(1);
        }
#ifdef HAS_MUX
        for (uint32_t pad_id = 0; pad_id < padding; pad_id++) {
            const uint32_t row_page = frame_base + pad_id * row_sticks;
            send_dfb.wait_front(row_sticks);
            uint32_t l1_read_addr = send_dfb.get_read_ptr();
            // Entries are in dst-bank order: ship up to H_COALESCE same-bank sticks per packet.
            for (uint32_t j = 0; j < NUM_BANKS; j++) {
                for (uint32_t w = j; w < row_sticks;) {
                    const uint64_t dst_noc_addr = dst_accessor.get_noc_addr(row_page + w, 0, 0);
                    uint32_t g = 0;
                    for (; g < H_COALESCE && w < row_sticks; w += NUM_BANKS) {
                        g++;
                    }
                    fabric_unicast_noc_unicast_write_with_state<
                        UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                        &mux_connection,
                        pkt_hdr,
                        l1_read_addr,
                        tt::tt_fabric::NocUnicastCommandHeader{dst_noc_addr},
                        static_cast<uint16_t>(g * stick_size));
                    // The payload copy into the mux is non-blocking, and the next packet reuses pkt_hdr.
                    noc.async_writes_flushed();
                    l1_read_addr += g * stick_size;
                }
            }
            send_dfb.pop_front(row_sticks);
        }
#endif
    }

#ifdef HAS_MUX
    // Single deferred recv-sem inc of the full frame count (set_state configured Val=outer_dim_count).
    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::DstAddr>(
        &mux_connection,
        pkt_hdr_sem,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            safe_get_noc_addr(same_dir_noc_x, same_dir_noc_y, neighbor_sem.address(), 0), 0});

    noc.async_write_barrier();
    noc.async_atomic_barrier();
    tt::tt_fabric::fabric_client_disconnect(mux_connection);
    tt::tt_fabric::fabric_endpoint_terminate(fabric_mux::v1::mux);
#endif
}

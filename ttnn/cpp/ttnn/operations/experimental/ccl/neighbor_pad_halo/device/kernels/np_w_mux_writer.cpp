// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// W fabric writer of neighbor_pad_halo for large sends: several workers per (link, direction) feed the link through a
// fabric mux. The workers of an edge device's outward direction have no mux and nothing to send.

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
constexpr uint32_t W_COALESCE = get_arg(args::coalesce);
constexpr uint32_t NUM_BANKS = get_arg(args::num_dram_banks);

void kernel_main() {
#ifdef HAS_MUX
    GlobalSemaphore neighbor_sem(global_sem::neighbor_sem);

    // First page of this worker's rows in the W section of the halo buffer
    const uint32_t base = get_arg(args::base);
    const uint32_t outer_dim_size = get_arg(args::outer_dim_size);
    // This core: the same core is the target on the neighbor
    const uint8_t same_dir_noc_x = get_arg(args::same_dir_noc_x);
    const uint8_t same_dir_noc_y = get_arg(args::same_dir_noc_y);

    const auto dst_accessor = TensorAccessor(tensor::halo);

    Noc noc;
    DataflowBuffer send_dfb(dfb::send);

    // Waits for the mux to be ready to accept connections.
    auto mux_connection =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux::v1::mux.num_buffers_per_client()>(
            fabric_mux::v1::mux);
    tt::tt_fabric::fabric_client_connect(mux_connection);

    constexpr uint8_t num_hops = 1;
    auto pkt_hdr = PacketHeaderPool::allocate_header();
    fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::PayloadSize>(
        pkt_hdr, num_hops, nullptr, static_cast<uint16_t>(W_COALESCE * stick_size));
    auto pkt_hdr_sem = PacketHeaderPool::allocate_header();
    fabric_unicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        pkt_hdr_sem, num_hops, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0, outer_dim_size});

    // Coalesced bank-major send, in lockstep with np_phase2_w_reader
    for (uint32_t j = 0; j < NUM_BANKS; j++) {
        for (uint32_t r = j; r < outer_dim_size;) {
            const uint64_t dst_noc_addr = dst_accessor.get_noc_addr(base + r, 0, 0);
            uint32_t g = 0;
            for (; g < W_COALESCE && r < outer_dim_size; r += NUM_BANKS) {
                g++;
            }
            send_dfb.wait_front(W_COALESCE);
            // Tail groups on a bank are shorter than W_COALESCE, so update PayloadSize too.
            fabric_unicast_noc_unicast_write_with_state<
                UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                &mux_connection,
                pkt_hdr,
                send_dfb.get_read_ptr(),
                tt::tt_fabric::NocUnicastCommandHeader{dst_noc_addr},
                static_cast<uint16_t>(g * stick_size));
            // Flush the non-blocking payload copy into the mux before releasing the group.
            noc.async_writes_flushed();
            send_dfb.pop_front(W_COALESCE);
        }
    }

    // Raise the neighbor's W recv sem (deferred single inc of the full row count)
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

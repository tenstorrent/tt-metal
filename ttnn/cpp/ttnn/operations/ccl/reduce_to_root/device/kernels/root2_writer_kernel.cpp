// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
// Sends the l, s and m tiles reduced on this core to the same core of the root once the root asks for them.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "cpp/ttnn/operations/data_movement/common/kernels/common.hpp"

using namespace tt::tt_fabric::linear::experimental;
using tt::data_movement::common::tt_memmove;

void kernel_main() {
    constexpr uint32_t num_l_tiles = get_arg(args::num_l_tiles);
    constexpr uint32_t page_bytes = get_arg(args::page_bytes);
    constexpr uint32_t l_bytes = num_l_tiles * page_bytes;
    constexpr uint32_t packet_bytes = l_bytes + 2 * page_bytes;  // l, s and m
    constexpr uint8_t num_hops = 1;
    constexpr auto& mux_token = fabric_mux::v1::mux;

    // This core: the same core is the target on the neighbor
    const uint8_t core_noc_x = get_arg(args::core_noc_x);
    const uint8_t core_noc_y = get_arg(args::core_noc_y);

    Noc noc;
    DataflowBuffer out_l_dfb(dfb::out_l);
    DataflowBuffer out_s_dfb(dfb::out_s);
    DataflowBuffer out_m_dfb(dfb::out_m);
    Scratchpad<uint8_t> packet(scratch::packet);
    const uint32_t packet_addr = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(packet.local_mem()));
    GlobalSemaphore round_sem(global_sem::round_sem);
    // The neighbor's shard has the same address as this core's.
    const LocalTensorAccessor<uint32_t> intermediate(tensor::intermediate);
    const uint32_t intermediate_addr =
        static_cast<uint32_t>(local_mem::detail::AddressAccess::address(intermediate.local_mem()));

    // Waits for the mux to be ready to accept connections.
    auto mux_connection =
        tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);
    tt::tt_fabric::fabric_client_connect(mux_connection);

    // Wait for the receiver to signal that it is ready.
    round_sem.wait_min(1);
    round_sem.set(0);

    out_l_dfb.wait_front(num_l_tiles);
    tt_memmove<true, false, false, 0>(noc, packet_addr, out_l_dfb.get_read_ptr(), l_bytes);
    out_l_dfb.pop_front(num_l_tiles);
    out_s_dfb.wait_front(1);
    tt_memmove<true, false, false, 0>(noc, packet_addr + l_bytes, out_s_dfb.get_read_ptr(), page_bytes);
    out_s_dfb.pop_front(1);
    out_m_dfb.wait_front(1);
    tt_memmove<true, false, false, 0>(noc, packet_addr + l_bytes + page_bytes, out_m_dfb.get_read_ptr(), page_bytes);
    out_m_dfb.pop_front(1);

    fabric_unicast_noc_fused_unicast_with_atomic_inc(
        &mux_connection,
        PacketHeaderPool::allocate_header(),
        packet_addr,
        packet_bytes,
        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
            safe_get_noc_addr(core_noc_x, core_noc_y, intermediate_addr, 0),
            safe_get_noc_addr(core_noc_x, core_noc_y, round_sem.address(), 0),
            1,
            true},
        num_hops);

    tt::tt_fabric::fabric_client_disconnect(mux_connection);
    tt::tt_fabric::fabric_endpoint_terminate(mux_token);
}

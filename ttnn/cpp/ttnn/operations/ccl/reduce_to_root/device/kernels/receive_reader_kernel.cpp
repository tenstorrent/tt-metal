// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
// Reader of the root and root2 devices. In each round, asks a neighbor for its l, s and m tiles, which arrive in this
// core's shard of the intermediate tensor, and passes them to compute. root2 has one round, the root has two.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"

using namespace tt::tt_fabric::linear::experimental;

constexpr uint32_t num_l_tiles = get_arg(args::num_l_tiles);
constexpr uint32_t page_bytes = get_arg(args::page_bytes);
constexpr uint32_t l_bytes = num_l_tiles * page_bytes;

void push_local_tiles(
    const Noc& noc, DataflowBuffer& local_l_dfb, DataflowBuffer& local_s_dfb, DataflowBuffer& local_m_dfb) {
    const LocalTensorAccessor<uint32_t> input_l(tensor::input_l);
    const LocalTensorAccessor<uint32_t> input_s(tensor::input_s);
    const LocalTensorAccessor<uint32_t> input_m(tensor::input_m);

    local_l_dfb.reserve_back(num_l_tiles);
    local_s_dfb.reserve_back(1);
    local_m_dfb.reserve_back(1);
    noc.async_read(input_l, local_l_dfb, l_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(input_s, local_s_dfb, page_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(input_m, local_m_dfb, page_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    local_l_dfb.push_back(num_l_tiles);
    local_s_dfb.push_back(1);
    local_m_dfb.push_back(1);
}

void push_received_tiles(
    const Noc& noc, DataflowBuffer& received_l_dfb, DataflowBuffer& received_s_dfb, DataflowBuffer& received_m_dfb) {
    // The packet is l, s, m.
    const LocalTensorAccessor<uint32_t> intermediate(tensor::intermediate);

    received_l_dfb.reserve_back(num_l_tiles);
    received_s_dfb.reserve_back(1);
    received_m_dfb.reserve_back(1);
    noc.async_read(intermediate, received_l_dfb, l_bytes, {.offset_bytes = 0}, {.offset_bytes = 0});
    noc.async_read(intermediate, received_s_dfb, page_bytes, {.offset_bytes = l_bytes}, {.offset_bytes = 0});
    noc.async_read(
        intermediate, received_m_dfb, page_bytes, {.offset_bytes = l_bytes + page_bytes}, {.offset_bytes = 0});
    noc.async_read_barrier();
    received_l_dfb.push_back(num_l_tiles);
    received_s_dfb.push_back(1);
    received_m_dfb.push_back(1);
}

template <typename MuxConnection>
void request_packet(MuxConnection& mux_connection, const GlobalSemaphore& round_sem) {
    constexpr uint8_t num_hops = 1;
    // This core: the same core is the sender on the neighbor
    const uint8_t core_noc_x = get_arg(args::core_noc_x);
    const uint8_t core_noc_y = get_arg(args::core_noc_y);
    fabric_unicast_noc_unicast_atomic_inc(
        &mux_connection,
        PacketHeaderPool::allocate_header(),
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{
            safe_get_noc_addr(core_noc_x, core_noc_y, round_sem.address(), 0), 1},
        num_hops);
}

void kernel_main() {
    Noc noc;
    DataflowBuffer local_l_dfb(dfb::local_l);
    DataflowBuffer local_s_dfb(dfb::local_s);
    DataflowBuffer local_m_dfb(dfb::local_m);
    DataflowBuffer received_l_dfb(dfb::received_l);
    DataflowBuffer received_s_dfb(dfb::received_s);
    DataflowBuffer received_m_dfb(dfb::received_m);

    {
        constexpr auto& mux_token = fabric_mux::v1::round1_mux;
        GlobalSemaphore round_sem(global_sem::round1_sem);
        // Waits for the mux to be ready to accept connections.
        auto mux_connection =
            tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);
        tt::tt_fabric::fabric_client_connect(mux_connection);
        request_packet(mux_connection, round_sem);
        push_local_tiles(noc, local_l_dfb, local_s_dfb, local_m_dfb);
        round_sem.wait(1);
        round_sem.set(0);
        tt::tt_fabric::fabric_client_disconnect(mux_connection);
        tt::tt_fabric::fabric_endpoint_terminate(mux_token);
        push_received_tiles(noc, received_l_dfb, received_s_dfb, received_m_dfb);
    }

#ifdef HAS_ROUND2
    {
        constexpr auto& mux_token = fabric_mux::v1::round2_mux;
        GlobalSemaphore round_sem(global_sem::round2_sem);
        auto mux_connection =
            tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_token.num_buffers_per_client()>(mux_token);
        tt::tt_fabric::fabric_client_connect(mux_connection);
        request_packet(mux_connection, round_sem);
        round_sem.wait(1);
        round_sem.set(0);
        tt::tt_fabric::fabric_client_disconnect(mux_connection);
        tt::tt_fabric::fabric_endpoint_terminate(mux_token);
        push_received_tiles(noc, received_l_dfb, received_s_dfb, received_m_dfb);
    }
#endif
}

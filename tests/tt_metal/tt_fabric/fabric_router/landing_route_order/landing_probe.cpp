// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The router's landing decode, compiled as the router compiles it, for test_landing_route_order.py to run.

#include "eth_l1_address_map.h"
#include "noc_parameters.h"
#include "internal/ethernet/dataflow_api.h"
#include "noc.h"
#include "noc_overlay_parameters.h"
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/router/router_route_decode.hpp"

// The L1 layout the test fills in: LAYOUT_FIELDS in test_landing_route_order.py, in order.
extern "C" __attribute__((used)) constexpr uint32_t probe_layout[] = {
    ROUTING_TABLE_BASE,
    offsetof(routing_l1_info_t, my_mesh_id),
    offsetof(routing_l1_info_t, route_table_2d),
    offsetof(routing_l1_info_t, route_table_2d) + offsetof(route_table_2d_t, mcast_trees),
    offsetof(routing_l1_info_t, exit_node_table),
    offsetof(routing_l1_info_t, my_mesh_coord_y),
    sizeof(PACKET_HEADER_TYPE),
    offsetof(PACKET_HEADER_TYPE, inter_domain_exit),
    offsetof(PACKET_HEADER_TYPE, route_buffer),
    offsetof(PACKET_HEADER_TYPE, dst_start_node_id),
    offsetof(PACKET_HEADER_TYPE, mcast_params),
};

// Runs read() on the header, then stops at an ebreak with the route word in a0. Every caller consumes the word before
// it issues a NoC write (the word decides which writes there are), so the probe does too.
extern "C" __attribute__((used, noinline)) void landing_probe(
    tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t my_y, uint32_t my_x, uint32_t my_mesh_id) {
    const fabric_router::ChipCoordinates my_chip{
        static_cast<uint8_t>(my_y), static_cast<uint8_t>(my_x), static_cast<uint16_t>(my_mesh_id)};
    const uint32_t route_word = fabric_router::Routing2D<PROBE_VC, true>::read(header, my_chip);
    asm volatile("mv a0, %0\n\tebreak" ::"r"(route_word) : "a0", "memory");
    __builtin_unreachable();
}

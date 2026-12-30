// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All-to-all packet header for topologies where every device is reachable in one NoC hop
// (e.g., Horizon AXI crossbar). Split out of fabric_edm_packet_header.hpp, which includes
// it at the end. Host code and a2a API kernels can also include this header directly.

#include "fabric_edm_packet_header.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"

// NOLINTBEGIN(misc-unused-parameters)
namespace tt::tt_fabric {

// All-to-all packet header for topologies where every device is reachable in one NoC hop
// (e.g., Horizon AXI crossbar). There are no routers and no routing buffers; every send
// goes directly over the NoC. This header stores only the state needed by the stateful APIs:
//   - linear API: num_hops (always 1; kept for API symmetry, not consumed by any router)
//   - mesh API:   dst_start_chip_id / dst_start_mesh_id (destination device for a2a lookup)
// A kernel includes exactly one of the linear or mesh API headers, so the union members
// are mutually exclusive by construction.
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
struct AllToAllPacketHeader : public PacketHeaderBase<AllToAllPacketHeader> {
    union {
        uint32_t num_hops;  // linear API set_state
        struct {
            uint16_t dst_start_chip_id;  // mesh API set_state: destination device id
            uint16_t dst_start_mesh_id;  // mesh API set_state: destination mesh id
        };
        uint32_t dst_start_node_id;  // efficient 32-bit write of chip+mesh ids
    };

    uint8_t mcast_params[4] = {};  // e, w, n, s hop counts for multicast set_state/with_state
    using SPARSE_MCAST_ROUTING_CMD_HDR_TYPE = SparseMulticastRoutingCommandHeader<AllToAllPacketHeader>;

    void to_chip_unicast_impl(uint8_t distance_in_hops) { num_hops = distance_in_hops; }
    void to_chip_unicast_impl(uint8_t distance_in_hops) volatile { num_hops = distance_in_hops; }
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) {}
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) volatile {}
    void to_chip_sparse_multicast_impl(const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }
    void to_chip_sparse_multicast_impl(
        const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }
} __attribute__((packed, aligned(16)));
// NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)

template <>
struct get_max_num_hops<AllToAllPacketHeader> {
    static constexpr uint32_t value = 1;
};

}  // namespace tt::tt_fabric

#pragma GCC diagnostic pop
// NOLINTEND(misc-unused-parameters)

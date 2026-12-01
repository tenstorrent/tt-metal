// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <variant>

#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::experimental {

// ============================================================================
//  FabricMuxSpec API
// ============================================================================
//
// A fabric mux is work that the runtime manages for the Program. It lets many client kernel
// instances share one fabric connection: each client sends its packets to the mux, and the mux
// sends them into one fabric router of its device.
//
// A fabric mux is declared in ProgramAdvancedOptions::fabric_muxes, as one FabricMuxSpec for
// each mux. Its version_specific_config selects the mux version.
//
// NODE: The Program gives the mux's node to the runtime. The runtime may use any resource of the
// node; the Program must not place its own kernels or resources on it.
//
// LIFETIME: A mux runs for the length of the Program. It starts before the Program's kernels and
// stops after each of its clients has closed its channel.
//
// TARGET: The mux's fabric connection resolves like a FabricConnectionsSpec target (see
// fabric_connections_spec.hpp): a routing direction on a 1D fabric, or a peer fabric node on a 2D
// fabric. The connection uses the router of `link` in the resolved direction, and counts in the
// Program's exclusive fabric link check.
//
// CLIENTS: A data-movement kernel binds a mux via KernelAdvancedOptions::fabric_mux_bindings.
//   Each node of the kernel is one client of the mux and gets one channel of its own.
//   The runtime sizes the mux from its clients.
//   The channels follow the kernel order, then the node order. The order affects only the order in which
//   the mux serves its channels.
//   The kernel opens and closes its channel from the binding token fabric_mux::v1::<accessor_name> or
//   fabric_mux::v2::<accessor_name>, after the version of the mux (see api/dataflow/fabric_mux_binding_token.h).
//
// TERMINATION: A V1 mux stops when its termination master has seen all other clients end.
//   A V2 mux stops by itself when all its clients have closed their channels.
//
// ============================================================================

}  // namespace tt::tt_metal::experimental

namespace tt::tt_metal {
// A name identifying a KernelSpec within a ProgramSpec (also declared in kernel_spec.hpp).
using KernelSpecName = ttsl::StrongType<std::string, struct KernelSpecNameTag>;
}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental {

// A name identifying a FabricMuxSpec within a ProgramSpec.
using FabricMuxSpecName = ttsl::StrongType<std::string, struct FabricMuxSpecNameTag>;

struct FabricMuxSpec {
    // FabricMuxSpec identifier: used to reference this mux within the ProgramSpec
    FabricMuxSpecName unique_id;

    // The node that the mux runs on.
    NodeCoord node;

    // The fabric router target of the mux's connection.
    FabricTarget target;

    // The link of the mux's connection. The user must set it.
    uint32_t link;

    // The number of packet slots of each client channel. The user must set it; it must be at least 1.
    // More slots let a client send more packets before it waits for credits.
    uint8_t num_buffers_per_channel;

    // ---- Version-specific configs ----

    // A V1 fabric mux: it runs on one data-movement processor of its node.
    struct V1Config {
        // The NOC that the mux uses for its reads and writes.
        tt::tt_metal::NOC noc = tt::tt_metal::NOC::NOC_0;

        // A client kernel instance of the mux: one node of a kernel that binds it.
        struct ClientInstance {
            KernelSpecName kernel;
            NodeCoord node;
        };

        // The client that ends the mux: it waits until all other clients end, and then stops the mux.
        // The user must set it.
        ClientInstance termination_master;
    };

    // A V2 fabric mux: a forwarder and a manager on the two data-movement processors of its node.
    // It has at most 64 clients.
    struct V2Config {
        // The NOC that the forwarder uses for its reads and writes. The manager uses the other NOC.
        tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::NOC_0;
    };

    // The mux version, with its version-specific settings. A V1 mux by default.
    std::variant<V1Config, V2Config> version_specific_config;
};

using FabricMuxSpecV1Config = FabricMuxSpec::V1Config;
using FabricMuxSpecV2Config = FabricMuxSpec::V2Config;

}  // namespace tt::tt_metal::experimental

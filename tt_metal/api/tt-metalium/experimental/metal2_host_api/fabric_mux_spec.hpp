// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <variant>

#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>
#include <tt-metalium/workload/utils/table.hpp>
#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::experimental {

// ============================================================================
//  FabricMuxSpec API
// ============================================================================
//
// A fabric mux is a program-scope resource that allows multiple kernel instances to share one fabric
// connection (and so one fabric router).
//
// Like other program-scope resources:
//   1. The runtime manages the lifetime and the allocation of the fabric mux.
//   2. The fabric mux has the same lifetime as its program.
//   3. The user interacts with the fabric mux through kernel bindings and kernel constructs.
//
// Unlike other program-scope resources, a fabric mux also assumes exclusive ownership of the compute
// and NOC resources of a given node.
//
// A FabricMuxSpec describes one fabric mux. A fabric mux has two parts: one mux server, and one or more
// mux clients.
//
//   +-----------------+    +------------+
//   | kernel instance |--->| mux client |---+
//   +-----------------+    +------------+   |
//   +-----------------+    +------------+   |    +------------+    +---------------+
//   | kernel instance |--->| mux client |---+--->| mux server |--->| fabric router |
//   +-----------------+    +------------+   |    +------------+    +---------------+
//   +-----------------+    +------------+   |
//   | kernel instance |--->| mux client |---+
//   +-----------------+    +------------+
//
// ////////////////////////////////////////////////////////////////////////////
// ///                              Mux Server                              ///
// ////////////////////////////////////////////////////////////////////////////
//
// The mux server forwards fabric traffic from multiple mux clients through a single fabric connection.
// Users do not interact with the mux server directly.
//
// INSTANCING: One mux server for each FabricMuxSpec.
//
// PLACEMENT: One node as supplied in the spec.
//
// EXCLUSIVE USE: The mux server assumes exclusive use of:
//   - The compute and NOC resources of its node. The user must not place work units or program-local
//     memory resources (DFBs, scratchpads, etc.) on this node.
//   - The fabric router of its fabric connection.
//
// LIFETIME: The combined lifetime of all its mux clients (at most the lifetime of its program).
//
// ////////////////////////////////////////////////////////////////////////////
// ///                              Mux Client                              ///
// ////////////////////////////////////////////////////////////////////////////
//
// A mux client, by interacting with the mux server, provides an ingress point for a kernel instance to
// share a fabric connection with other kernel instances. The kernel accesses its mux client through a
// device-side sender, built from the binding token.
//
// INSTANCING: One mux client for each kernel instance of a kernel that binds the mux.
//
// PLACEMENT: The node of its kernel instance.
//
// LIFETIME: Starts with its program and ends through an explicit call. The kernel must end the lifetime of its mux
//   clients, including those that were never opened. Failure to do so leaves the runtime in an undefined state.
//
// KERNEL BINDING: A data-movement kernel binds the mux via KernelAdvancedOptions::fabric_mux_bindings.
//   More than one KernelSpec may bind the same FabricMuxSpec.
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
    // FabricMuxSpec identifier: used to reference this fabric mux within the ProgramSpec
    FabricMuxSpecName unique_id;

    // The node that the mux server runs on.
    NodeCoord node;

    // The target of the mux server's fabric connection: a routing direction on a 1D fabric,
    // or a peer fabric node on a 2D fabric.
    FabricTarget target;

    // The devices whose target is not `target`, with their own, of the same kind (see
    // FabricConnectionsSpec::device_targets).
    Table<distributed::MeshCoordinate, FabricTarget> device_targets = {};

    // The link of the mux server's fabric connection. A link is the index of a routing plane:
    // an independent instance of the fabric network.
    uint32_t link;

    // The number of packets that the mux server can hold for each mux client. Must be at least 1.
    // A mux client waits when the mux server holds this many of its packets.
    uint8_t num_buffers_per_client;

    // ---- Version-specific configs ----

    // Specifies a V1 fabric mux.
    //
    // A mux client of a V1 fabric mux can be constructed and connected using:
    //   constexpr auto& token = fabric_mux::v1::<accessor_name>;
    //   constexpr auto N = token.num_buffers_per_client();
    //   auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<N>(token);
    //   tt::tt_fabric::fabric_client_connect(mux);
    //   ... send through mux ...
    //   tt::tt_fabric::fabric_client_disconnect(mux);
    //
    // The kernel must end the lifetime of its mux client. If the client is connected, disconnect it first. Then end it
    // using:
    //   tt::tt_fabric::fabric_endpoint_terminate(token);
    //
    // (V1 only) One mux client must be chosen as the termination master (see termination_master).
    struct V1Config {
        // The NOC that the mux server uses.
        tt::tt_metal::NOC noc = tt::tt_metal::NOC::NOC_0;

        // The termination master is the mux client that terminates the mux server.
        // The termination master waits until all other mux clients end before terminating the mux server.
        // Any mux client can be the termination master.
        struct TerminationInstance {
            // The kernel and the node of the kernel instance that uses the termination master.
            // The kernel must have only one thread. Then the kernel and the node identify one kernel
            // instance.
            KernelSpecName kernel;
            NodeCoord node;
        };
        TerminationInstance termination_master;
    };

    // Specifies a V2 fabric mux.
    //
    // A mux client of a V2 fabric mux can be constructed using:
    //   constexpr auto& token = fabric_mux::v2::<accessor_name>;
    //   constexpr auto N = token.num_buffers_per_client();
    //   auto mux = tt::tt_fabric::FabricMuxV2Sender<false, N>::build_from_binding(token);
    //   mux.open();
    //
    // The kernel must end the lifetime of its mux client using:
    //   mux.close();
    struct V2Config {
        // The NOC on which the mux server sends packets to the fabric router.
        tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::NOC_0;
    };

    std::variant<V1Config, V2Config> version_specific_config;
};

using FabricMuxSpecV1Config = FabricMuxSpec::V1Config;
using FabricMuxSpecV2Config = FabricMuxSpec::V2Config;

}  // namespace tt::tt_metal::experimental

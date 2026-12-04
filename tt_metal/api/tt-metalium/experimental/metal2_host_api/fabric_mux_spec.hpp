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
// A fabric mux service is a program-scope service that allows multiple kernel instances to share one
// fabric connection (and so one fabric router).
//
// A program-scope service is a piece of runtime-managed work that user supplied kernels can interact
// with during the lifetime of a program. A program's lifetime ends when all user supplied kernel
// instances as well as all program-scope services end. A service can stay active after all user kernels
// end (e.g. to clean up), therefore misuse of a program-scope service may cause unexpected hangs.
//
// A FabricMuxSpec describes one fabric mux service. Fabric mux service has two parts: one mux server,
// and one or more mux clients.
//
// ////////////////////////////////////////////////////////////////////////////
// ///                              Mux Server                              ///
// ////////////////////////////////////////////////////////////////////////////
//
// The mux server is a runtime managed piece of work that serializes and forwards traffic from multiple
// mux clients through a single fabric connection. Mux server runs on and assumes exclusive access to a
// node of user's choice. A Mux server can only be accessed via a Mux client.
//
// INSTANCING: One mux server for each FabricMuxSpec.
//
// PLACEMENT: One node as supplied in the spec. The mux server assumes exclusive access to compute, NOC
//   and program-scope allocation of the node. Users are not allowed to specify work units or
//   program-local memory resource (dfb, scratchpad, etc...) onto this node.
//
// FABRIC ROUTER: The mux server assumes it holds the exclusive right to talk to the given fabric router.
//
// LIFETIME: Starts when the program starts. Ends when all its mux clients have ended.
//   Caution: any clients instanced must signal when its lifetime is ending, otherwise mux server may
//   not be able to end its lifetime effectively leading to the program hanging.
//
// ////////////////////////////////////////////////////////////////////////////
// ///                              Mux Client                              ///
// ////////////////////////////////////////////////////////////////////////////
//
// A mux client is a kernel instance that sends fabric packets through the mux. It is created implicitly
// when a kernel binds the fabric mux. The kernel accesses the mux via the device-side sender, built from
// the binding token:
//   // V1 mux, N = token.num_buffers_per_client()
//   tt::tt_fabric::build_connection_to_program_local_fabric_mux<N>(fabric_mux::v1::<accessor_name>)
//   // V2 mux
//   tt::tt_fabric::FabricMuxV2Sender<false, N>::build_from_binding(fabric_mux::v2::<accessor_name>)
//
// INSTANCING: For each kernel that binds the mux, one mux client per node where the kernel runs.
//
// PLACEMENT: Derived from the kernels that bind the mux.
//
// LIFETIME: Starts when the program starts. Users need to explicitly end the lifetime of the client to
//   allow proper mux server lifetime management. Note this includes bindings that were not used by the
//   kernel instance.
//
// KERNEL BINDING: A data-movement kernel binds the mux via KernelAdvancedOptions::fabric_mux_bindings,
//   at most once per mux. More than one KernelSpec may bind the same FabricMuxSpec: each of their
//   kernel instances is its own mux client.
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

    // The link of the mux server's fabric connection. A link is the index of a routing plane:
    // an independent instance of the fabric network.
    // Required: it has no default.
    uint32_t link;

    // The number of packets that the mux server can hold for each mux client. Must be at least 1.
    // A mux client waits when the mux server holds this many of its packets.
    // Required: it has no default.
    uint8_t num_buffers_per_client;

    // ---- Version-specific configs ----

    // A V1 fabric mux.
    //   - It has at most 64 mux clients.
    //   - A mux client uses the mux through a WorkerToFabricMuxSender
    //     (N is the packet slot count of the binding token):
    //       auto mux =
    //           tt::tt_fabric::build_connection_to_program_local_fabric_mux<N>(fabric_mux::v1::<accessor_name>);
    //       tt::tt_fabric::fabric_client_connect(mux);
    //       ...
    //       tt::tt_fabric::fabric_client_disconnect(mux);
    //       tt::tt_fabric::fabric_endpoint_terminate(fabric_mux::v1::<accessor_name>);
    //   - A V1 mux has two requirements for its lifetime to be properly managed:
    //       - Each mux client must call fabric_endpoint_terminate, including a mux client that
    //         did not send through its binding.
    //       - The spec must name one mux client as the termination master (see termination_master).
    struct V1Config {
        // The NOC that the mux server uses.
        tt::tt_metal::NOC noc = tt::tt_metal::NOC::NOC_0;

        // The termination master is the mux client instance that performs the bookkeeping to allow
        // proper lifetime management of the mux server.
        struct TerminationInstance {
            // This struct identifies the kernel instance.

            // The referenced KernelSpec can have at most one thread, so that the kernel and the node
            // identify exactly one kernel instance.
            KernelSpecName kernel;
            NodeCoord node;
        };
        TerminationInstance termination_master;
    };

    // A V2 fabric mux.
    //   - It has at most 64 mux clients.
    //   - A mux client uses the mux through a FabricMuxV2Sender
    //     (N is the packet slot count of the binding token):
    //       auto mux =
    //           tt::tt_fabric::FabricMuxV2Sender<false, N>::build_from_binding(fabric_mux::v2::<accessor_name>);
    //       mux.open();
    //       ...
    //       mux.close();
    //   - A V2 mux has one requirement for its lifetime to be properly managed:
    //       - Each mux client must call open and then close, including a mux client that
    //         did not send through its binding.
    //     Unlike V1, a V2 mux does not need a designated termination master.
    struct V2Config {
        // The NOC on which the mux server sends packets to the fabric router.
        tt::tt_metal::NOC forwarder_noc = tt::tt_metal::NOC::NOC_0;
    };

    std::variant<V1Config, V2Config> version_specific_config;
};

using FabricMuxSpecV1Config = FabricMuxSpec::V1Config;
using FabricMuxSpecV2Config = FabricMuxSpec::V2Config;

}  // namespace tt::tt_metal::experimental

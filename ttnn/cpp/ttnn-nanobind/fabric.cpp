// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <internal/fabric.hpp>
#include <internal/host_rdma_services.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>

namespace ttnn::fabric {

namespace {

tt::tt_fabric::FabricApiType parse_fabric_api_type(const std::string& api_type_str) {
    if (api_type_str == "Linear") {
        return tt::tt_fabric::FabricApiType::Linear;
    }
    if (api_type_str == "Mesh") {
        return tt::tt_fabric::FabricApiType::Mesh;
    }
    throw std::invalid_argument("api_type must be 'Linear' or 'Mesh', got: " + api_type_str);
}

}  // namespace

void bind_fabric_api(nb::module_& mod) {
    nb::class_<tt::tt_fabric::MeshId>(mod, "MeshId", R"(
        Mesh identifier wrapping a uint32_t value.
        Used to identify different meshes in a multi-mesh fabric topology.
    )")
        .def(nb::init<uint32_t>(), nb::arg("value"), "Create a MeshId from an integer value.")
        .def(
            "__int__", [](const tt::tt_fabric::MeshId& id) { return *id; }, "Convert MeshId to integer.")
        .def(
            "__eq__",
            [](const tt::tt_fabric::MeshId& lhs, const tt::tt_fabric::MeshId& rhs) { return lhs == rhs; },
            nb::arg("other"))
        .def("__repr__", [](const tt::tt_fabric::MeshId& id) { return fmt::format("MeshId({})", *id); });

    nb::class_<tt::tt_fabric::FabricNodeId>(mod, "FabricNodeId", R"(
        Identifies a node (chip) in the fabric topology.
        Combines a mesh_id and chip_id to uniquely identify a device.
    )")
        .def(
            nb::init<tt::tt_fabric::MeshId, uint32_t>(),
            nb::arg("mesh_id"),
            nb::arg("chip_id"),
            "Create a FabricNodeId from mesh_id and chip_id.")
        .def_ro("mesh_id", &tt::tt_fabric::FabricNodeId::mesh_id, "The mesh identifier.")
        .def_ro("chip_id", &tt::tt_fabric::FabricNodeId::chip_id, "The chip identifier within the mesh.")
        .def(
            "__eq__",
            [](const tt::tt_fabric::FabricNodeId& lhs, const tt::tt_fabric::FabricNodeId& rhs) { return lhs == rhs; },
            nb::arg("other"))
        .def("__repr__", [](const tt::tt_fabric::FabricNodeId& id) {
            return fmt::format("FabricNodeId(M{}, D{})", *id.mesh_id, id.chip_id);
        });

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricConfig>(mod, "FabricConfig")
        .value("DISABLED", tt::tt_fabric::FabricConfig::DISABLED)
        .value("FABRIC_1D", tt::tt_fabric::FabricConfig::FABRIC_1D)
        .value("FABRIC_1D_RING", tt::tt_fabric::FabricConfig::FABRIC_1D_RING)
        .value("FABRIC_1D_NEIGHBOR_EXCHANGE", tt::tt_fabric::FabricConfig::FABRIC_1D_NEIGHBOR_EXCHANGE)
        .value("FABRIC_2D", tt::tt_fabric::FabricConfig::FABRIC_2D)
        .value("FABRIC_2D_TORUS_XY", tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY)
        .value("FABRIC_2D_TORUS_X", tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X)
        .value("FABRIC_2D_TORUS_Y", tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y)
        .value("CUSTOM", tt::tt_fabric::FabricConfig::CUSTOM)
        .value("MGD_DEFAULT", tt::tt_fabric::FabricConfig::MGD_DEFAULT);

    nb::enum_<tt::tt_fabric::FabricType>(mod, "FabricType", nb::is_arithmetic())
        .value("MESH", tt::tt_fabric::FabricType::MESH)
        .value("TORUS_X", tt::tt_fabric::FabricType::TORUS_X)
        .value("TORUS_Y", tt::tt_fabric::FabricType::TORUS_Y)
        .value("TORUS_XY", tt::tt_fabric::FabricType::TORUS_XY);

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricReliabilityMode>(mod, "FabricReliabilityMode", R"(
        Specifies how the fabric initialization handles system health and configuration.
        Values:
            STRICT_INIT: Initialize fabric such that the live links/devices must exactly match the mesh graph descriptor. Any downed devices/links will result in errors.
            RELAXED_INIT: Initialize the fabric with flexibility towards downed links/devices. The fabric will initialize with fewer routing planes than in mesh graph descriptor, based on live links.
            DYNAMIC_RECONFIG: [Unsupported] Placeholder for dynamic (runtime) reconfiguration based on live system events (such as hardware failures).
        )")
        .value("STRICT_INIT", tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE)
        .value("RELAXED_INIT", tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE)
        .value("DYNAMIC_RECONFIG", tt::tt_fabric::FabricReliabilityMode::DYNAMIC_RECONFIGURATION_SETUP_MODE);

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricTensixConfig>(mod, "FabricTensixConfig", R"(
        Specifies the fabric tensix configuration mode for mux functionality. Enabling a FabricTensixConfig will result in fabric permanently reserving additional worker cores for the duration of the workload.
        Values:
            DISABLED: Fabric tensix mux functionality is disabled (default).
            MUX: Enable fabric tensix mux mode for worker → mux → fabric router routing.
        )")
        .value("DISABLED", tt::tt_fabric::FabricTensixConfig::DISABLED)
        .value("MUX", tt::tt_fabric::FabricTensixConfig::MUX);

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricUDMMode>(mod, "FabricUDMMode", R"(
        Specifies the Unified Datamovement mode for configuring fabric with different parameters.
        Values:
            DISABLED: UDM mode is disabled (default).
            ENABLED: UDM mode is enabled.
        )")
        .value("DISABLED", tt::tt_fabric::FabricUDMMode::DISABLED)
        .value("ENABLED", tt::tt_fabric::FabricUDMMode::ENABLED);

    nb::enum_<tt::tt_fabric::FabricManagerMode>(mod, "FabricManagerMode", R"(
        Specifies the fabric manager mode configuration.
        Values:
            DEFAULT: Fabric is not managed by a separate process (default).
            ENABLED: Fabric is maintained by a separate fabric manager process.
            INIT_FABRIC: Initialize the fabric.
            TERMINATE_FABRIC: Terminate the fabric.
        )")
        .value("DEFAULT", tt::tt_fabric::FabricManagerMode::DEFAULT)
        .value("ENABLED", tt::tt_fabric::FabricManagerMode::ENABLED)
        .value("INIT_FABRIC", tt::tt_fabric::FabricManagerMode::INIT_FABRIC)
        .value("TERMINATE_FABRIC", tt::tt_fabric::FabricManagerMode::TERMINATE_FABRIC);

    nb::class_<tt::tt_fabric::FabricRouterConfig>(mod, "FabricRouterConfig", R"(
        Configuration for router-level parameters.
        Extensible for future router tuning (buffer counts, VC settings, etc.)
        )")
        .def(nb::init<>())
        .def_rw(
            "max_packet_payload_size_bytes",
            &tt::tt_fabric::FabricRouterConfig::max_packet_payload_size_bytes,
            "Optional override for maximum packet payload size (bytes). If not set, uses architecture and routing mode "
            "defaults.");

    mod.def(
        "set_fabric_config",
        &tt::tt_fabric::SetFabricConfig,
        nb::arg("config"),
        nb::arg("reliability_mode") = nb::cast(tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE),
        nb::arg("num_planes") = nb::none(),
        nb::arg("fabric_tensix_config") = nb::cast(tt::tt_fabric::FabricTensixConfig::DISABLED),
        nb::arg("fabric_udm_mode") = nb::cast(tt::tt_fabric::FabricUDMMode::DISABLED),
        nb::arg("fabric_manager_mode") = nb::cast(tt::tt_fabric::FabricManagerMode::DEFAULT),
        nb::arg("router_config") = nb::cast(tt::tt_fabric::FabricRouterConfig{}));

    mod.def(
        "get_fabric_config",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device) {
            return tt::tt_fabric::GetFabricConfig(mesh_device);
        },
        nb::arg("mesh_device"),
        R"(
            Returns the fabric configuration in effect for ``mesh_device``.
        )");

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    mod.def(
        "get_fabric_config",
        []() { return tt::tt_fabric::GetFabricConfig(); },
        R"(
            Returns the currently active global fabric configuration.

            .. deprecated::
                Pass ``mesh_device`` instead. This overload resolves the default context and will be
                removed after 2026-12-31.
        )");
#pragma GCC diagnostic pop

    mod.def(
        "setup_fabric_connection",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device,
           const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const tt::tt_fabric::FabricNodeId& dst_fabric_node_id,
           uint32_t link_idx,
           tt::tt_metal::ProgramDescriptor& program_descriptor,
           tt::tt_metal::CoreCoord worker_core,
           tt::CoreType core_type) {
            std::vector<uint32_t> fabric_args;

            tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                mesh_device,
                src_fabric_node_id,
                dst_fabric_node_id,
                link_idx,
                program_descriptor,
                worker_core,
                fabric_args,
                core_type);

            return fabric_args;
        },
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_fabric_node_id"),
        nb::arg("link_idx"),
        nb::arg("program_descriptor"),
        nb::arg("worker_core"),
        nb::arg("core_type") = nb::cast(tt::CoreType::WORKER),
        R"(
            Sets up fabric connection: returns necessary runtime args and appends SemaphoreDescriptors to
            the given ProgramDescriptor
            Args:
                mesh_device: The mesh device whose fabric the connection is resolved in
                src_fabric_node_id: FabricNodeId of the source chip
                dst_fabric_node_id: FabricNodeId of the destination chip
                link_idx: Link index (0..n) to use between src and dst chips
                program_descriptor: ProgramDescriptor to add semaphores to (mutated)
                worker_core: Logical core coordinate of the worker
                core_type: Core type (WORKER or ETH), defaults to WORKER
        )");

    mod.def(
        "setup_routing_plane_connection",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device,
           const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
           const std::vector<uint32_t>& connection_link_indices,
           tt::tt_metal::ProgramDescriptor& program_descriptor,
           size_t kernel_idx,
           tt::tt_metal::CoreCoord worker_core) {
            std::vector<uint32_t> fabric_args;

            tt::tt_metal::KernelHandle kernel_id = static_cast<tt::tt_metal::KernelHandle>(kernel_idx);
            tt::tt_fabric::append_routing_plane_connection_manager_rt_args<tt::tt_metal::ProgramDescriptor>(
                mesh_device,
                src_fabric_node_id,
                dst_nodes,
                connection_link_indices,
                program_descriptor,
                kernel_id,
                worker_core,
                fabric_args);

            return fabric_args;
        },
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_nodes"),
        nb::arg("connection_link_indices"),
        nb::arg("program_descriptor"),
        nb::arg("kernel_idx"),
        nb::arg("worker_core"),
        R"(
            Sets up routing plane connection manager: returns necessary runtime args and appends
            SemaphoreDescriptors and defines to the given ProgramDescriptor.
            This API supports both 1D and 2D fabric routing.
            Args:
                mesh_device: The mesh device whose fabric the connection is resolved in
                src_fabric_node_id: FabricNodeId of the source chip
                dst_nodes: List of FabricNodeIds of destination chips (one per route)
                connection_link_indices: List of link indices (empty for auto-select, size 1 for all routes, or per-route)
                program_descriptor: ProgramDescriptor to add semaphores/defines to (mutated)
                kernel_idx: Index of the kernel in the program descriptor
                worker_core: Logical core coordinate of the worker
        )");

    mod.def(
        "get_fabric_kernel_defines",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device, const std::string& api_type_str) {
            return tt::tt_metal::internal::get_fabric_kernel_defines(mesh_device, parse_fabric_api_type(api_type_str));
        },
        nb::arg("mesh_device"),
        nb::arg("api_type") = "Linear",
        R"(
            Query the kernel defines required by the fabric configuration of ``mesh_device``.
            Pure query — no PD mutation, no side effects. Safe to call before kernel compilation.

            Args:
                mesh_device: The mesh device whose fabric is queried.
                api_type: Fabric API type ("Linear" or "Mesh"). Defaults to "Linear".

            Returns:
                List of (name, value) tuples, e.g. [("FABRIC_2D", "1"), ("API_TYPE_Linear", "1")].
        )");

    mod.def(
        "get_fabric_kernel_defines",
        [](const std::string& api_type_str) {
            return tt::tt_metal::internal::get_fabric_kernel_defines(parse_fabric_api_type(api_type_str));
        },
        nb::arg("api_type") = "Linear",
        R"(
            Query the kernel defines required by the current fabric configuration.
            Pure query — no PD mutation, no side effects. Safe to call before kernel compilation.

            .. deprecated::
                Pass ``mesh_device`` as the first argument instead. This overload resolves the
                default context and will be removed after 2026-12-31.

            Args:
                api_type: Fabric API type ("Linear" or "Mesh"). Defaults to "Linear".

            Returns:
                List of (name, value) tuples, e.g. [("FABRIC_2D", "1"), ("API_TYPE_Linear", "1")].
        )");

    mod.def(
        "fabric_connection_rt_args",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device,
           const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
           const std::vector<uint32_t>& connection_link_indices,
           tt::tt_metal::ProgramDescriptor& program_descriptor,
           size_t kernel_idx,
           tt::tt_metal::CoreCoord worker_core) {
            std::vector<uint32_t> fabric_args;

            tt::tt_metal::KernelHandle kernel_id = static_cast<tt::tt_metal::KernelHandle>(kernel_idx);
            tt::tt_metal::internal::append_routing_plane_connection_rt_args_no_defines<tt::tt_metal::ProgramDescriptor>(
                mesh_device,
                src_fabric_node_id,
                dst_nodes,
                connection_link_indices,
                program_descriptor,
                kernel_id,
                worker_core,
                fabric_args);

            return fabric_args;
        },
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_nodes"),
        nb::arg("connection_link_indices"),
        nb::arg("program_descriptor"),
        nb::arg("kernel_idx"),
        nb::arg("worker_core"),
        R"(
            Set up fabric connections: allocate semaphores and compute runtime args.
            Does NOT inject kernel defines — use get_fabric_kernel_defines() for that.

            Use this when kernel defines must be set before compilation (e.g., blaze
            eager-compile model), and connection setup happens after compilation.

            Args:
                mesh_device: The mesh device whose fabric the connections are resolved in
                src_fabric_node_id: FabricNodeId of the source chip
                dst_nodes: List of FabricNodeIds of destination chips (one per route)
                connection_link_indices: List of link indices (empty for auto-select, size 1 for all routes, or per-route)
                program_descriptor: ProgramDescriptor to add semaphores to (mutated)
                kernel_idx: Index of the kernel in the program descriptor
                worker_core: Logical core coordinate of the worker

            Returns:
                List of runtime args to extend into per-core NCRISC runtime args.
        )");

    mod.def(
        "fabric_connection_rt_args_size",
        &tt::tt_metal::internal::fabric_connection_rt_args_size,
        nb::arg("mesh_device"),
        nb::arg("num_connections"),
        R"(
            Return the number of runtime-argument words required for a fabric connection
            block in the fabric context of the given mesh device.

            Args:
                mesh_device: The mesh device whose fabric context is queried
                num_connections: Number of connections in the block
        )");

    mod.def(
        "compute_fabric_connection_rt_args",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device,
           const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
           const std::vector<uint32_t>& connection_link_indices,
           const std::vector<uint32_t>& teardown_sem_args,
           const std::vector<uint32_t>& buffer_index_sem_args,
           bool sem_args_are_l1_addresses) {
            return tt::tt_metal::internal::compute_fabric_connection_rt_args(
                mesh_device,
                src_fabric_node_id,
                dst_nodes,
                connection_link_indices,
                teardown_sem_args,
                buffer_index_sem_args,
                sem_args_are_l1_addresses);
        },
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_nodes"),
        nb::arg("connection_link_indices"),
        nb::arg("teardown_sem_args"),
        nb::arg("buffer_index_sem_args"),
        nb::arg("sem_args_are_l1_addresses") = false,
        R"(
            Compute fabric connection RT args without any PD mutation.
            Pure computation — resolves routing in ``mesh_device``'s context and assembles the flat
            RT args vector from the caller's semaphore values. No PD needed.

            The two semaphore values are copied through verbatim; sem_args_are_l1_addresses
            says they are raw L1 addresses rather than program semaphore IDs, and must then
            be 16 B aligned.

            Args:
                mesh_device: The mesh device whose fabric is used
                src_fabric_node_id: FabricNodeId of the source chip
                dst_nodes: List of FabricNodeIds of destination chips
                connection_link_indices: List of link indices (empty for auto-select)
                teardown_sem_args: One per connection — IDs, or addresses when the flag is set
                buffer_index_sem_args: One per connection — same interpretation
                sem_args_are_l1_addresses: False (IDs, default) or True (L1 addresses)

            Returns:
                List of runtime args for RoutingPlaneConnectionManager::build_from_args().
        )");

    mod.def(
        "compute_fabric_connection_rt_args",
        [](const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
           const std::vector<uint32_t>& connection_link_indices,
           const std::vector<uint32_t>& teardown_sem_args,
           const std::vector<uint32_t>& buffer_index_sem_args,
           bool sem_args_are_l1_addresses) {
            return tt::tt_metal::internal::compute_fabric_connection_rt_args(
                src_fabric_node_id,
                dst_nodes,
                connection_link_indices,
                teardown_sem_args,
                buffer_index_sem_args,
                sem_args_are_l1_addresses);
        },
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_nodes"),
        nb::arg("connection_link_indices"),
        nb::arg("teardown_sem_args"),
        nb::arg("buffer_index_sem_args"),
        nb::arg("sem_args_are_l1_addresses") = false,
        R"(
            Compute fabric connection RT args without any PD mutation, in the default context.

            .. deprecated::
                Pass ``mesh_device`` as the first argument instead. This overload resolves the
                default context and will be removed after 2026-12-31.

            Args:
                src_fabric_node_id: FabricNodeId of the source chip
                dst_nodes: List of FabricNodeIds of destination chips
                connection_link_indices: List of link indices (empty for auto-select)
                teardown_sem_args: One per connection — IDs, or addresses when the flag is set
                buffer_index_sem_args: One per connection — same interpretation
                sem_args_are_l1_addresses: False (IDs, default) or True (L1 addresses)

            Returns:
                List of runtime args for RoutingPlaneConnectionManager::build_from_args().
        )");

    mod.def(
        "get_tt_fabric_packet_header_size_bytes",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device) {
            return tt::tt_fabric::get_tt_fabric_packet_header_size_bytes(mesh_device);
        },
        nb::arg("mesh_device"),
        R"(
            Returns the fabric packet header size in bytes for ``mesh_device``.
        )");

    mod.def(
        "get_tt_fabric_packet_header_size_bytes",
        []() { return tt::tt_fabric::get_tt_fabric_packet_header_size_bytes(); },
        R"(
            Returns the fabric packet header size in bytes of the default context.

            .. deprecated::
                Pass ``mesh_device`` instead. This overload resolves the default context and will be
                removed after 2026-12-31.
        )");

    mod.def(
        "get_tt_fabric_max_payload_size_bytes",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device) {
            return tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(mesh_device);
        },
        nb::arg("mesh_device"),
        R"(
            Returns the maximum fabric packet payload size in bytes for ``mesh_device``.
        )");

    mod.def(
        "get_tt_fabric_max_payload_size_bytes",
        []() { return tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(); },
        R"(
            Returns the maximum fabric packet payload size in bytes of the default context.

            .. deprecated::
                Pass ``mesh_device`` instead. This overload resolves the default context and will be
                removed after 2026-12-31.
        )");

    mod.def(
        "get_physical_mesh_shapes",
        []() {
            // Return plain ints ({mesh_id: (rows, cols)}) to avoid MeshId/MeshShape
            // Python-type friction -- callers just need the open shape per local mesh.
            std::unordered_map<uint32_t, std::array<uint32_t, 2>> out;
            for (const auto& [mid, shape] : tt::tt_fabric::get_physical_mesh_shapes()) {
                out[*mid] = {shape[0], shape[1]};
            }
            return out;
        },
        R"(
            Physical shape of each mesh local to this rank, read from the active mesh graph descriptor.

            Returns a {mesh_id: (rows, cols)} map scoped to get_user_physical_mesh_ids() -- i.e. only
            this rank's local mesh(es). This is exactly the shape to pass to open_mesh_device, so it is
            safe to call before the device is opened (the control plane lazily inits from the MGD).
        )");

    mod.def(
        "get_eth_forwarding_direction",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device,
           const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const tt::tt_fabric::FabricNodeId& dst_fabric_node_id) -> std::optional<int> {
            auto dir = tt::tt_fabric::get_eth_forwarding_direction(mesh_device, src_fabric_node_id, dst_fabric_node_id);
            if (!dir.has_value()) {
                return std::nullopt;
            }
            return static_cast<int>(*dir);
        },
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_fabric_node_id"),
        R"(
            Query the ethernet forwarding direction a fabric packet would take from src to dst.

            ``mesh_device`` selects the context the fabric is resolved in; src and dst do not have to
            belong to it.

            Returns the raw eth_chan_directions enum value (EAST=0, WEST=1, NORTH=2, SOUTH=3, Z=4),
            or None if no route exists between the two chips. The returned int matches the
            per-connection `tag` stored in RoutingPlaneConnectionManager, so it can be used by
            callers to dedup fabric connections by direction.
        )");

    mod.def(
        "get_eth_forwarding_direction",
        [](const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const tt::tt_fabric::FabricNodeId& dst_fabric_node_id) -> std::optional<int> {
            auto dir = tt::tt_fabric::get_eth_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
            if (!dir.has_value()) {
                return std::nullopt;
            }
            return static_cast<int>(*dir);
        },
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_fabric_node_id"),
        R"(
            Query the ethernet forwarding direction a fabric packet would take from src to dst, in the
            default context.

            .. deprecated::
                Pass ``mesh_device`` as the first argument instead. This overload resolves the
                default context and will be removed after 2026-12-31.

            Returns the raw eth_chan_directions enum value (EAST=0, WEST=1, NORTH=2, SOUTH=3, Z=4),
            or None if no route exists between the two chips. The returned int matches the
            per-connection `tag` stored in RoutingPlaneConnectionManager, so it can be used by
            callers to dedup fabric connections by direction.
        )");

    mod.def(
        "get_forwarding_link_indices",
        &tt::tt_fabric::get_forwarding_link_indices,
        nb::arg("mesh_device"),
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_fabric_node_id"),
        R"(
            Return the fabric link indices that can forward packets from src to dst.

            ``mesh_device`` selects the context the fabric is resolved in; src and dst do not have to
            belong to it. The returned indices are valid inputs to setup_routing_plane_connection.
        )");

    mod.def(
        "get_all_fabric_mesh_ids",
        &tt::tt_metal::internal::get_all_fabric_mesh_ids,
        R"(
            Returns every compute mesh id declared in the active mesh graph descriptor.

            Unlike get_user_physical_mesh_ids (which is scoped to the local rank's meshes),
            this enumerates peer meshes as well, enabling multi-mesh topology discovery.
        )");

    mod.def(
        "get_all_mgd_fabric_types",
        &tt::tt_fabric::get_all_mgd_fabric_types,
        R"(
            Returns the FabricType each compute mesh's dim_types imply, one entry per mesh in
            the active mesh graph descriptor. Callers can map these to a FabricConfig to match
            the wired topology (RING/LINE) instead of inferring it from process count.
        )");

    using tt::tt_metal::internal::HostRdmaChipService;
    using tt::tt_metal::internal::HostRdmaServices;
    nb::class_<HostRdmaChipService>(mod, "HostRdmaChipService", R"(
        One chip's host RDMA service and its completion counters, as a client attaches to them. Addresses are plain
        L1 addresses on the named (virtual) core; add the l1_noc_offset to reach them over the NoC.
    )")
        .def_ro("asic_id", &HostRdmaChipService::asic_id)
        .def_ro("domain", &HostRdmaChipService::domain)
        .def_ro("mesh_id", &HostRdmaChipService::mesh_id)
        .def_ro("chip_id", &HostRdmaChipService::chip_id)
        .def_ro("service_x", &HostRdmaChipService::service_x)
        .def_ro("service_y", &HostRdmaChipService::service_y)
        .def_ro("service_on_dram", &HostRdmaChipService::service_on_dram)
        .def_ro("service_l1_noc_offset", &HostRdmaChipService::service_l1_noc_offset)
        .def_ro("layout_addr", &HostRdmaChipService::layout_addr)
        .def_ro("dram_read_alignment", &HostRdmaChipService::dram_read_alignment)
        .def_ro("dram_cores", &HostRdmaChipService::dram_cores)
        .def_ro("entries", &HostRdmaChipService::entries)
        .def_ro("domains", &HostRdmaChipService::domains)
        .def_ro("sources", &HostRdmaChipService::sources)
        .def_ro("completions_x", &HostRdmaChipService::completions_x)
        .def_ro("completions_y", &HostRdmaChipService::completions_y)
        .def_ro("completions_addr", &HostRdmaChipService::completions_addr)
        .def_ro("completion_slots", &HostRdmaChipService::completion_slots)
        .def_ro("flows_per_slot", &HostRdmaChipService::flows_per_slot)
        .def_ro("own_domain_slot", &HostRdmaChipService::own_domain_slot);

    nb::class_<HostRdmaServices>(mod, "HostRdmaServices", R"(
        The host RDMA service running on every local chip of a mesh. Wrapped by ttnn._host_rdma_services.
    )")
        .def("chips", &HostRdmaServices::chips, nb::rv_policy::copy)
        .def("read_completions", &HostRdmaServices::read_completions, nb::arg("source"))
        .def("stop", &HostRdmaServices::stop)
        .def("describe", &HostRdmaServices::describe);

    mod.def(
        "start_host_rdma_services",
        [](tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t domain) {
            return HostRdmaServices::start(mesh_device.shared_from_this(), domain);
        },
        nb::arg("mesh_device"),
        nb::arg("domain") = 0,
        R"(
            Launches the host RDMA service on every local chip of mesh_device, in fabric domain `domain`, on a DRAM
            core, with a channel open toward every fabric node. Each service keeps its completion counters in its own
            core's L1 and zeroes them as it starts. Needs TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 before the fabric is
            configured. Start it after the mesh opens and before the model allocates; stop it before the mesh closes.
        )");
}

}  // namespace ttnn::fabric

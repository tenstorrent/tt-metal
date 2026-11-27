// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <optional>
#include <utility>
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>

namespace tt::tt_metal {
class Program;
struct ProgramDescriptor;
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
class MeshShape;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::internal {

// EXPERIMENTAL / INTERNAL API. Not part of the stable public surface; signature may change.
//
// These APIs separate compile-time concerns (kernel defines) from runtime concerns (semaphores +
// RT args), enabling an eager-compile model where defines are queried before kernel build and
// connections are set up after build without post_build hooks.

// The fabric settings of the default context, as the last set_fabric_config (or a close, or fabric enabled for
// dispatch) left them. Read only: when the default context does not exist it is not created, and every field is at
// its default. For checks that nothing changed them, e.g. the precompile plugin after each dry-run body.
struct FabricSettings {
    tt::tt_fabric::FabricConfig fabric_config = tt::tt_fabric::FabricConfig::DISABLED;
    tt::tt_fabric::FabricReliabilityMode reliability_mode =
        tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
    tt::tt_fabric::FabricManagerMode fabric_manager = tt::tt_fabric::FabricManagerMode::DEFAULT;
    tt::tt_fabric::FabricTensixConfig fabric_tensix_config = tt::tt_fabric::FabricTensixConfig::DISABLED;
    tt::tt_fabric::FabricUDMMode fabric_udm_mode = tt::tt_fabric::FabricUDMMode::DISABLED;
    std::optional<size_t> max_packet_payload_size_bytes;  // FabricRouterConfig
    // A fabric context in the control plane: CreateKernel adds its defines to every data-movement kernel, whatever
    // fabric_config says.
    bool fabric_context = false;
};
FabricSettings get_default_context_fabric_settings();

// Query the kernel defines required by the current fabric configuration and API type.
// Pure query — no PD mutation, no side effects. Safe to call before kernel compilation.
// Returns defines like {("FABRIC_2D", "1"), ("API_TYPE_Linear", "1")}.
// Exact 2D mesh shape is runtime routing metadata; configuration-wide header sizing and express
// capacity are injected automatically when the kernel is created.
std::vector<std::pair<std::string, std::string>> get_fabric_kernel_defines(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricApiType api_type = tt::tt_fabric::FabricApiType::Linear);

// Same, in the default context.
[[deprecated("Use the overload that takes a MeshDevice instead. This API will be removed after 2026-12-31.")]]
std::vector<std::pair<std::string, std::string>> get_fabric_kernel_defines(
    tt::tt_fabric::FabricApiType api_type = tt::tt_fabric::FabricApiType::Linear);

// Number of runtime-argument words emitted for the given connection count in the
// fabric context of `mesh_device`.
size_t fabric_connection_rt_args_size(const tt::tt_metal::distributed::MeshDevice& mesh_device, size_t num_connections);

// Compute fabric connection RT args without any PD mutation.
// Pure computation — resolves routing + assembles RT args; the semaphore values are copied
// through verbatim. sem_args_are_l1_addresses says they are raw L1 addresses rather than
// program semaphore ids, which is checked here.
// Returns flat vector matching RoutingPlaneConnectionManager::build_from_args() layout.
std::vector<uint32_t> compute_fabric_connection_rt_args(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    const std::vector<uint32_t>& teardown_sem_args,
    const std::vector<uint32_t>& buffer_index_sem_args,
    bool sem_args_are_l1_addresses = false);

// Same, in the default context.
[[deprecated("Use the overload that takes a MeshDevice instead. This API will be removed after 2026-12-31.")]]
std::vector<uint32_t> compute_fabric_connection_rt_args(
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    const std::vector<uint32_t>& teardown_sem_args,
    const std::vector<uint32_t>& buffer_index_sem_args,
    bool sem_args_are_l1_addresses = false);

// Like append_routing_plane_connection_manager_rt_args but does NOT inject kernel defines.
// Use with get_fabric_kernel_defines() when defines must be set before kernel compilation
// (e.g., blaze eager-compile model). Allocates semaphores and computes RT args only.
template <typename ProgramOrDescriptor>
void append_routing_plane_connection_rt_args_no_defines(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
    const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
    const std::vector<uint32_t>& connection_link_indices,
    ProgramOrDescriptor& worker_program_or_desc,
    tt::tt_metal::KernelHandle& kernel_id,
    const CoreCoord& worker_core,
    std::vector<uint32_t>& worker_args,
    tt::tt_fabric::FabricApiType api_type = tt::tt_fabric::FabricApiType::Linear,
    CoreType core_type = CoreType::WORKER);

// Returns all compute mesh ids known to the current mesh graph descriptor, including
// peer meshes that are not visible via get_user_physical_mesh_ids() (which only
// returns the local rank's meshes). Intended for inter-mesh topology discovery.
std::vector<tt::tt_fabric::MeshId> get_all_fabric_mesh_ids();

}  // namespace tt::tt_metal::internal

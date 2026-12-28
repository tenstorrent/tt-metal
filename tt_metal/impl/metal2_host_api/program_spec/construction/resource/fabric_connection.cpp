// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/metal2_host_api/program_spec/construction/resource/resource.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "fabric/fabric_context.hpp"
#include "fabric/fabric_host_utils.hpp"
#include "impl/buffers/semaphore.hpp"
#include "impl/context/metal_env_impl.hpp"

namespace tt::tt_metal {

namespace {

using tt::tt_fabric::FabricNodeId;
using tt::tt_fabric::RoutingDirection;

// The worker semaphores of one connection: teardown and buffer index.
constexpr size_t kSemaphoresPerConnection = 2;

// Whether `node` is a fabric node of the system that `control_plane` manages.
bool IsFabricNodeOfSystem(const tt::tt_fabric::ControlPlane& control_plane, const FabricNodeId& node) {
    const auto& connectivity = control_plane.get_mesh_graph().get_intra_mesh_connectivity();
    return *node.mesh_id < connectivity.size() && node.chip_id < connectivity[*node.mesh_id].size();
}

// The name of `connection` at the start of its error messages.
std::string ConnectionOwner(const experimental::FabricConnectionsSpec& connection) {
    return fmt::format("FabricConnectionsSpec '{}'", connection.unique_id);
}

// Each target of `connection` resolved on the device at `coord` of `mesh_device` (fabric node `src`), in target order;
// nullopt for a mesh neighbour target that the device has no neighbour for.
std::vector<std::optional<ResolvedFabricTarget>> ResolveTargets(
    const tt::tt_fabric::ControlPlane& control_plane,
    bool is_2d_fabric,
    bool is_all_to_all,
    bool is_flat_addr,
    const distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& coord,
    const FabricNodeId& src,
    const experimental::FabricConnectionsSpec& connection) {
    const std::string owner = ConnectionOwner(connection);
    std::vector<std::optional<ResolvedFabricTarget>> resolved;
    if (const auto* neighbours = std::get_if<experimental::FabricNeighbourTargets>(&connection.targets)) {
        const distributed::MeshShape& shape = mesh_device.shape();
        for (const auto& target : *neighbours) {
            TT_FATAL(
                target.axis < shape.dims(),
                "FabricConnectionsSpec '{}' has a mesh neighbour target on axis {}, but the MeshDevice {} has {} axes",
                connection.unique_id,
                target.axis,
                shape,
                shape.dims());
            const auto neighbour = coord.get_neighbor(
                shape,
                target.offset,
                target.axis,
                target.wrap ? distributed::MeshCoordinate::BoundaryMode::WRAP
                            : distributed::MeshCoordinate::BoundaryMode::NONE);
            if (!neighbour.has_value()) {
                resolved.emplace_back(std::nullopt);
                continue;
            }
            resolved.emplace_back(
                ResolvePeerTarget(control_plane, src, mesh_device.get_fabric_node_id(*neighbour), owner));
        }
    } else if (const auto* directions = std::get_if<experimental::Fabric1DTargets>(&connection.targets)) {
        TT_FATAL(
            !is_2d_fabric && !is_all_to_all,
            "FabricConnectionsSpec '{}' has 1D targets, but the fabric is not in a 1D or all-to-all mode",
            connection.unique_id);
        std::ranges::transform(*directions, std::back_inserter(resolved), [&](RoutingDirection direction) {
            return ResolveDirectionTarget(control_plane, src, direction, owner);
        });
    } else {
        TT_FATAL(
            is_2d_fabric || is_all_to_all,
            "FabricConnectionsSpec '{}' has 2D targets, but the fabric is not in a 2D or all-to-all mode",
            connection.unique_id);
        std::ranges::transform(
            std::get<experimental::Fabric2DTargets>(connection.targets),
            std::back_inserter(resolved),
            [&](const FabricNodeId& peer) { return ResolvePeerTarget(control_plane, src, peer, owner); });
    }

    if (!is_flat_addr) {
        std::set<RoutingDirection> directions;
        for (const auto& target : resolved) {
            if (!target.has_value()) {
                continue;
            }
            TT_FATAL(
                directions.insert(target->direction).second,
                "FabricConnectionsSpec '{}': two targets resolve to direction {} on fabric node {}",
                connection.unique_id,
                target->direction,
                src);
        }
    }
    return resolved;
}

// The semaphore ids of the connections of one (node, target).
struct ConnectionSemaphores {
    uint32_t teardown_id;
    uint32_t buffer_index_id;
};

// Allocates the two worker semaphores of the connections of target `target_index` of `connection` on `node`.
// side-effect: adds the semaphores to `program_impl`.
ConnectionSemaphores CreateConnectionSemaphores(
    detail::ProgramImpl& program_impl,
    const experimental::FabricConnectionsSpec& connection,
    const NodeCoord& node,
    uint32_t target_index) {
    const size_t num_node_semaphores = program_impl.semaphores_on_core(node, CoreType::WORKER).size();
    TT_FATAL(
        num_node_semaphores + kSemaphoresPerConnection <= NUM_SEMAPHORES,
        "FabricConnectionsSpec '{}': node {} has no semaphores left for the connection of target {}. Each "
        "target of a node uses {} of the {} semaphores of the node, and the Program already uses {} on the node. "
        "Hint: use fewer SemaphoreSpecs or fewer fabric connection targets on the node",
        connection.unique_id,
        node.str(),
        target_index,
        kSemaphoresPerConnection,
        NUM_SEMAPHORES,
        num_node_semaphores);
    const CoreRangeSet node_set(CoreRange(node, node));
    return ConnectionSemaphores{
        .teardown_id = program_impl.create_semaphore(node_set, 0, CoreType::WORKER),
        .buffer_index_id = program_impl.create_semaphore(node_set, 0, CoreType::WORKER)};
}

}  // namespace

FabricDevices ResolveFabricDevices(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, std::string_view what) {
    TT_FATAL(
        tt::tt_fabric::GetFabricConfig(mesh_device) != tt::tt_fabric::FabricConfig::DISABLED,
        "A Program with {} needs the fabric to be enabled",
        what);
    const auto& control_plane = mesh_device.impl().metal_env().get_control_plane();
    TT_FATAL(
        control_plane.get_fabric_tensix_config() != tt::tt_fabric::FabricTensixConfig::UDM,
        "A Program with {} does not support the UDM fabric tensix config yet",
        what);
    FabricDevices fabric_devices{
        .control_plane = &control_plane,
        .is_2d_fabric = control_plane.get_fabric_context().is_2D_routing_enabled(),
        .coords = std::vector<distributed::MeshCoordinate>(devices.begin(), devices.end())};
    std::ranges::transform(
        fabric_devices.coords, std::back_inserter(fabric_devices.srcs), [&](const distributed::MeshCoordinate& device) {
            return mesh_device.get_fabric_node_id(device);
        });
    return fabric_devices;
}

// A 1D fabric has one mesh, so a direction target never connects to another mesh.
ResolvedFabricTarget ResolveDirectionTarget(
    const tt::tt_fabric::ControlPlane& control_plane,
    const FabricNodeId& src,
    RoutingDirection direction,
    std::string_view owner) {
    const auto chips = control_plane.get_intra_chip_neighbors(src, direction);
    TT_FATAL(
        !chips.empty(),
        "{}: fabric node {} has no fabric neighbour in direction {}. Hint: the op handles the "
        "edges of the fabric: give the devices at an edge their own ProgramSpec that lists only the directions they "
        "have (one ProgramSpec per device range of a MeshWorkload), or that does not bind the spec",
        owner,
        src,
        direction);
    return ResolvedFabricTarget{direction, FabricNodeId(src.mesh_id, chips.front())};
}

ResolvedFabricTarget ResolvePeerTarget(
    const tt::tt_fabric::ControlPlane& control_plane,
    const FabricNodeId& src,
    const FabricNodeId& peer,
    std::string_view owner) {
    TT_FATAL(peer != src, "{}: peer target {} is the Program's own fabric node", owner, peer);
    TT_FATAL(
        IsFabricNodeOfSystem(control_plane, peer),
        "{}: peer target {} is not a fabric node of the system",
        owner,
        peer);
    const auto direction = control_plane.get_forwarding_direction(src, peer);
    TT_FATAL(direction.has_value(), "{}: fabric node {} has no route to peer target {}", owner, src, peer);
    return ResolvedFabricTarget{*direction, peer};
}

void CheckFabricLinkExists(
    const tt::tt_fabric::ControlPlane& control_plane,
    const FabricNodeId& src,
    RoutingDirection direction,
    uint32_t link,
    const NodeCoord& node,
    std::string_view owner) {
    const size_t num_links = control_plane.get_active_fabric_eth_channels_in_direction(src, direction).size();
    TT_FATAL(
        link < num_links,
        "{}: node {} uses link {}, but direction {} of fabric node {} has {} links",
        owner,
        node.str(),
        link,
        direction,
        src,
        num_links);
}

FabricLinkUsage::FabricLinkUsage(size_t num_devices, bool exclusive) :
    exclusive_(exclusive), used_by_device_(num_devices) {}

void FabricLinkUsage::claim(
    size_t device_index, const FabricNodeId& src, RoutingDirection direction, uint32_t link, std::string_view owner) {
    TT_FATAL(
        used_by_device_.at(device_index).emplace(direction, link).second || !exclusive_,
        "{}: (direction {}, link {}) of fabric node {} is used by more than one fabric connection of the Program",
        owner,
        direction,
        link,
        src);
}

FabricConnectionsBySpec RegisterFabricConnections(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinateRange& devices,
    const ProgramSpec& spec,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl) {
    FabricConnectionsBySpec connections;
    if (spec.advanced_options.fabric_connections.empty()) {
        return connections;
    }
    const FabricDevices fabric_devices = ResolveFabricDevices(mesh_device, devices, "fabric connections");
    const auto& control_plane = *fabric_devices.control_plane;
    const bool is_2d_fabric = fabric_devices.is_2d_fabric;
    const bool is_all_to_all = control_plane.get_fabric_context().is_all_to_all_routing_enabled();
    const std::vector<distributed::MeshCoordinate>& coords = fabric_devices.coords;
    const std::vector<FabricNodeId>& srcs = fabric_devices.srcs;

    const bool is_flat_addr = control_plane.fabric_uses_flat_addressing();
    for (const auto& connection : spec.advanced_options.fabric_connections) {
        const std::string owner = ConnectionOwner(connection);
        std::vector<std::vector<std::optional<ResolvedFabricTarget>>> targets_by_device;
        targets_by_device.reserve(srcs.size());
        for (size_t device_index = 0; device_index < srcs.size(); ++device_index) {
            targets_by_device.push_back(ResolveTargets(
                control_plane,
                is_2d_fabric,
                is_all_to_all,
                is_flat_addr,
                mesh_device,
                coords[device_index],
                srcs[device_index],
                connection));
        }
        ResolvedFabricConnection& resolved = connections[connection.unique_id];
        resolved.num_targets = static_cast<uint32_t>(targets_by_device.front().size());
        uint32_t words_per_target = FabricConnectionBindingHandle::kWordsPerTarget1D;
        if (is_flat_addr) {
            words_per_target = 2u;
        } else if (is_2d_fabric) {
            words_per_target = FabricConnectionBindingHandle::kWordsPerTarget2D;
        }
        resolved.words_per_target = words_per_target;
        std::ranges::transform(coords, std::back_inserter(resolved.words_by_device), [](const auto& coord) {
            return std::make_pair(coord, std::unordered_map<NodeCoord, std::vector<uint32_t>>{});
        });
        for (const auto& [node, link] : connection.links) {
            for (uint32_t target_index = 0; target_index < resolved.num_targets; ++target_index) {
                const ConnectionSemaphores semaphores =
                    is_flat_addr ? ConnectionSemaphores{}
                                 : CreateConnectionSemaphores(program_impl, connection, node, target_index);
                for (size_t device_index = 0; device_index < srcs.size(); ++device_index) {
                    const FabricNodeId& src = srcs[device_index];
                    const std::optional<ResolvedFabricTarget>& optional_target =
                        targets_by_device[device_index][target_index];
                    std::vector<uint32_t>& words = resolved.words_by_device[device_index].second[node];
                    if (!optional_target.has_value()) {
                        // A mesh neighbour past the end of a line: unconnected on this device.
                        words.insert(words.end(), words_per_target, FabricConnectionBindingHandle::kNotConnectedWord);
                        continue;
                    }
                    const ResolvedFabricTarget& target = *optional_target;
                    if (is_flat_addr) {
                        words.insert(words.end(), {static_cast<uint32_t>(target.dst.chip_id), *target.dst.mesh_id});
                    } else {
                        CheckFabricLinkExists(control_plane, src, target.direction, link, node, owner);
                        link_usage.claim(device_index, src, target.direction, link, owner);
                        const auto eth_channel = tt::tt_fabric::get_worker_fabric_router_channel(
                            control_plane, src, target.dst, target.direction, link);
                        tt::tt_fabric::record_worker_fabric_connection_for_emule(
                            src, target.dst, node, target.direction);
                        words.insert(
                            words.end(),
                            {static_cast<uint32_t>(eth_channel), semaphores.teardown_id, semaphores.buffer_index_id});
                        if (is_2d_fabric) {
                            words.insert(words.end(), {static_cast<uint32_t>(target.dst.chip_id), *target.dst.mesh_id});
                        }
                    }
                }
            }
        }
    }
    return connections;
}

FabricConnectionBindingsForKernel ResolveFabricConnectionBindingsForKernel(
    const KernelSpec& kernel, const FabricConnectionsBySpec& connections, uint32_t fabric_connection_base_rta_word) {
    FabricConnectionBindingsForKernel out;
    uint32_t rta_word = fabric_connection_base_rta_word;
    for (const auto& binding : kernel.advanced_options.fabric_connection_bindings) {
        const ResolvedFabricConnection& resolved = connections.at(binding.fabric_connections_spec_name);
        out.handles.push_back(FabricConnectionBindingHandle{
            .accessor_name = binding.accessor_name,
            .rta_word = rta_word,
            .num_targets = resolved.num_targets,
            .words_per_target = resolved.words_per_target,
            .words_by_device = resolved.words_by_device,
        });
        rta_word += resolved.num_targets * resolved.words_per_target;
    }
    out.section_words = rta_word - fabric_connection_base_rta_word;
    return out;
}

}  // namespace tt::tt_metal

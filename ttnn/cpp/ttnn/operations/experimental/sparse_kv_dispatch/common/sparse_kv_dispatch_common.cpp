// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_kv_dispatch_common.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/indestructible.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "kernels/sparse_kv_plan_constants.hpp"

namespace ttnn::operations::experimental::sparse_kv_dispatch {

bool stripe_chunk_ok(uint32_t stripe_chunk, uint32_t max_rows) {
    return stripe_chunk > 0 && stripe_chunk % 32 == 0 && max_rows > 0 && max_rows % stripe_chunk == 0;
}

uint32_t plan_range_blocks(uint32_t num_devices) {
    constexpr uint32_t kMinOwnerRounds = 4;
    constexpr uint32_t kRangeBlockAlign = 16;
    uint32_t range_blocks = kMinOwnerRounds * num_devices;
    while (range_blocks % kRangeBlockAlign != 0) {
        range_blocks += num_devices;
    }
    return range_blocks;
}

bool plan_word_ranks_fit(uint32_t num_devices, uint32_t stripe_chunk, uint32_t max_rows) {
    // an owner's blocks in a range (the last range may be cut short by the cache's end)
    const uint32_t blocks = std::min(plan_range_blocks(num_devices), max_rows / stripe_chunk);
    return uint64_t{(blocks + num_devices - 1) / num_devices} * stripe_chunk <= 65536;
}

void validate_stripe_chunk(uint32_t stripe_chunk, uint32_t max_rows) {
    TT_FATAL(
        stripe_chunk > 0 && stripe_chunk % 32 == 0,
        "sparse KV dispatch stripe_chunk {} must be a positive multiple of 32",
        stripe_chunk);
    TT_FATAL(
        max_rows > 0 && max_rows % stripe_chunk == 0,
        "sparse KV dispatch max_rows {} must be a positive multiple of stripe_chunk {}",
        max_rows,
        stripe_chunk);
}

uint32_t inbox_slot_bytes(uint32_t max_rows, uint32_t stripe_chunk, uint32_t num_devices) {
    const uint32_t owner_blocks = tt::div_up(max_rows / stripe_chunk, num_devices);
    const uint32_t words = kPlanTableBitmapOff + owner_blocks * (stripe_chunk / kPlanTableRowsPerWord);
    return tt::round_up(words * sizeof(uint32_t), 64);
}

namespace {

// Whether the fabric config and mesh shape allow the dispatch at all: a 2D fabric (FABRIC_2D or a torus on either or
// both axes) on a 2D mesh of at least 2 chips. Whether it can route there is fabric_routes' question.
bool fabric_supported(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const auto& mesh_shape = mesh_device->shape();
    return tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device)) && mesh_shape.dims() == 2 &&
           mesh_shape.mesh_size() >= 2;
}

using tt::tt_metal::distributed::MeshCoordinate;
using AxisTopologies = std::array<std::optional<tt::tt_fabric::Topology>, 2>;

// Each axis' topology, the same for every chip on it: Ring when every line's ends are wired to each other and the
// fabric routes the axis' first chip to its last over that closing link (its first hop there differs from its first hop
// to the second chip), else Linear (always for 2 chips); none for an axis of one chip. Read from the fabric's routes,
// not its torus flags: a view axis need not be the fabric axis of the same index (the LoudBox's 4x2 view is folded: its
// axis 0 is the fabric's X). The wiring check keeps a submesh of a torus linear: there the shortest route to the far
// end can wrap through chips outside it.
AxisTopologies axis_topologies(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    AxisTopologies topologies;
    const auto& shape = mesh_device->shape();
    for (uint32_t axis = 0; axis < topologies.size(); ++axis) {
        const uint32_t n = shape[axis];
        if (n < 2) {
            continue;
        }
        topologies[axis] = tt::tt_fabric::Topology::Linear;
        if (n == 2) {
            continue;
        }
        auto along = [&](uint32_t i) {
            return mesh_device->get_fabric_node_id(axis == 0 ? MeshCoordinate(i, 0) : MeshCoordinate(0, i));
        };
        const auto to_second = tt::tt_fabric::get_eth_forwarding_direction(*mesh_device, along(0), along(1));
        const auto to_last = tt::tt_fabric::get_eth_forwarding_direction(*mesh_device, along(0), along(n - 1));
        if (to_second.has_value() && to_last.has_value() && *to_second != *to_last &&
            ttnn::ccl::is_axis_wrap_wired(*mesh_device, axis)) {
            topologies[axis] = tt::tt_fabric::Topology::Ring;
        }
    }
    return topologies;
}

// The chip's directions into `directions`, or why the dispatch cannot route from it (see fabric_routes).
std::string chip_directions(
    tt::tt_metal::distributed::MeshDevice* mesh_device,
    const AxisTopologies& topologies,
    const MeshCoordinate& coord,
    uint32_t num_links,
    std::vector<FabricDirection>& directions) {
    // get_neighbors' direction order: E, W along axis 1, then N, S along axis 0.
    enum : uint32_t { kEast = 0, kWest = 1, kNorth = 2, kSouth = 3 };
    constexpr std::array<std::pair<uint32_t, std::array<uint32_t, 2>>, 2> kAxes = {
        {{1, {kEast, kWest}}, {0, {kNorth, kSouth}}}};
    const auto& mesh_view = mesh_device->get_view();
    const auto my_node = mesh_device->get_fabric_node_id(coord);
    for (const auto& [axis, axis_directions] : kAxes) {
        if (!topologies[axis].has_value()) {
            continue;
        }
        const auto [neighbors, present] =
            ttnn::operations::ccl::common::get_neighbors(mesh_view, coord, *topologies[axis], axis);
        auto neighbor = neighbors.begin();
        for (const uint32_t direction : axis_directions) {
            if (!present[direction]) {
                continue;
            }
            const auto neighbor_node = mesh_device->get_fabric_node_id(*neighbor);
            // a view edge must be one fabric link: the kernels count a step to a neighbour as one hop
            if (!tt::tt_fabric::are_intra_mesh_neighbors(*mesh_device, my_node, neighbor_node)) {
                return fmt::format("chip {} is not wired to its neighbour {}", coord, *neighbor);
            }
            // The fabric's forwarding direction to the neighbour, the one get_forwarding_link_indices takes the links
            // from, so a channel's label and its links name the same direction even where two chips are wired in
            // more than one.
            const auto eth_direction =
                tt::tt_fabric::get_eth_forwarding_direction(*mesh_device, my_node, neighbor_node);
            if (!eth_direction.has_value()) {
                return fmt::format("chip {} has no fabric link to its neighbour {}", coord, *neighbor);
            }
            FabricDirection found{
                .port = std::array<uint32_t, 4>{0, 1, 3, 2}[direction],
                .eth_direction = static_cast<uint32_t>(*eth_direction),
                .neighbor = *neighbor,
                .links = tt::tt_fabric::get_forwarding_link_indices(*mesh_device, my_node, neighbor_node)};
            if (found.links.size() < num_links) {
                return fmt::format(
                    "chip {} forwards to its neighbour {} on {} links, fewer than {}: {}",
                    coord,
                    *neighbor,
                    found.links.size(),
                    num_links,
                    found.links);
            }
            for (const auto& other : directions) {
                if (other.neighbor == found.neighbor) {
                    return fmt::format("chip {} reaches one neighbour two ways", coord);
                }
                if (other.eth_direction == found.eth_direction) {
                    return fmt::format(
                        "chip {} reaches neighbours {} and {} in the same fabric direction",
                        coord,
                        other.neighbor,
                        found.neighbor);
                }
            }
            directions.push_back(std::move(found));
            ++neighbor;
        }
    }
    for (const auto& other : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device->shape())) {
        if (other == coord) {
            continue;
        }
        const auto first_hop =
            tt::tt_fabric::get_eth_forwarding_direction(*mesh_device, my_node, mesh_device->get_fabric_node_id(other));
        const bool covered =
            first_hop.has_value() && std::any_of(directions.begin(), directions.end(), [&](const FabricDirection& d) {
                return d.eth_direction == static_cast<uint32_t>(*first_hop);
            });
        if (!covered) {
            return fmt::format("chip {} has no channel on the fabric's route to chip {}", coord, other);
        }
    }
    return {};
}

FabricRoutes compute_fabric_routes(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_links) {
    FabricRoutes routes;
    if (mesh_device->arch() == tt::ARCH::QUASAR) {  // (the port reader's NoC transaction ids reach 8, reserved there)
        routes.problem = "not supported on Quasar";
        return routes;
    }
    if (!fabric_supported(mesh_device)) {
        routes.problem = fmt::format(
            "needs a 2D fabric (FABRIC_2D or a 2D torus) on a 2D mesh of at least 2 chips, got {} on {}",
            tt::tt_fabric::GetFabricConfig(*mesh_device),
            mesh_device->shape());
        return routes;
    }
    const auto topologies = axis_topologies(mesh_device);
    routes.mesh = {
        .rows = mesh_device->shape()[0],
        .cols = mesh_device->shape()[1],
        .wrap_x = topologies[1] == tt::tt_fabric::Topology::Ring,
        .wrap_y = topologies[0] == tt::tt_fabric::Topology::Ring};
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(mesh_device->shape())) {
        auto& directions = routes.chips.emplace_back();
        routes.problem = chip_directions(mesh_device, topologies, coord, num_links, directions);
        if (!routes.ok()) {
            routes.chips.clear();
            return routes;
        }
    }
    return routes;
}

}  // namespace

const FabricRoutes& fabric_routes(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_links) {
    // The view (shape and each position's fabric node, row-major) is part of the key: reshape() keeps the mesh id but
    // swaps the view, which changes every chip's neighbours and routes.
    using Key = std::tuple<
        int,
        tt::tt_fabric::FabricConfig,
        uint32_t,
        std::vector<uint32_t>,
        std::vector<tt::tt_fabric::FabricNodeId>>;
    static ttsl::Indestructible<std::map<Key, FabricRoutes>> cache;
    static ttsl::Indestructible<std::mutex> mutex;
    const auto& shape = mesh_device->shape();
    std::vector<tt::tt_fabric::FabricNodeId> nodes;
    nodes.reserve(shape.mesh_size());
    for (const auto& coord : tt::tt_metal::distributed::MeshCoordinateRange(shape)) {
        nodes.push_back(mesh_device->get_fabric_node_id(coord));
    }
    const Key key{
        mesh_device->id(),
        tt::tt_fabric::GetFabricConfig(*mesh_device),
        num_links,
        std::vector<uint32_t>(shape.cbegin(), shape.cend()),
        std::move(nodes)};
    std::lock_guard lock(mutex.get());
    auto it = cache.get().find(key);
    if (it == cache.get().end()) {
        // std::map never moves its entries, so the reference stays valid as other meshes are added.
        it = cache.get().emplace(key, compute_fabric_routes(mesh_device, num_links)).first;
    }
    return it->second;
}

uint32_t plan_cores(tt::tt_metal::distributed::MeshDevice* mesh_device) {
    const auto grid = mesh_device->compute_with_storage_grid_size();
    return grid.x * grid.y;
}

bool plan_fits(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t max_rows) {
    return plan_cores(mesh_device) >= mesh_device->shape().mesh_size() &&  // (core o builds owner o's slot)
           max_rows % kPlanChunkRows == 0 &&
           tt::div_up(max_rows / kPlanChunkRows, plan_cores(mesh_device)) <= kPlanMaxChunksPerCore;
}

tt::tt_metal::TensorTopology rows_over_every_chip(const tt::tt_metal::distributed::MeshShape& mesh_shape) {
    using tt::tt_metal::distributed::MeshCoordinate;
    using tt::tt_metal::distributed::MeshMapperConfig;
    const tt::tt_metal::distributed::MeshCoordinateRange chips(mesh_shape);
    ttsl::SmallVector<MeshMapperConfig::Placement> placements(mesh_shape.dims(), MeshMapperConfig::Shard{2});
    return tt::tt_metal::TensorTopology(
        mesh_shape, std::move(placements), std::vector<MeshCoordinate>(chips.begin(), chips.end()));
}

}  // namespace ttnn::operations::experimental::sparse_kv_dispatch

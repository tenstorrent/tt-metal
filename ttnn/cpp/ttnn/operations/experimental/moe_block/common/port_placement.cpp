// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "port_placement.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <tuple>

#include <internal/mesh_device.hpp>
#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp"

namespace ttnn::operations::experimental::moe_block {

namespace placement_detail {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::distributed::MeshCoordinate;
using tt::tt_metal::distributed::MeshDevice;

bool row_major_less(const CoreCoord& a, const CoreCoord& b) { return std::tie(a.y, a.x) < std::tie(b.y, b.x); }

// NoC hops from a worker core to a port's Ethernet core on one chip.
class EthDistance {
public:
    EthDistance(MeshDevice& mesh_device, const MeshTopology& topo, ChipCoord chip, tt::tt_metal::NOC noc) :
        mesh_device_(mesh_device),
        topo_(topo),
        coord_(mesh_coord(chip, topo)),
        device_(tt::tt_metal::internal::get_device(mesh_device, coord_)),
        noc_(noc) {}

    // The closest worker to the Ethernet core `link` of chip -> peer forwards through, and its hops.
    tt::tt_metal::experimental::Device::CoreAtNocHops closest(ChipCoord chip, ChipCoord peer, uint32_t link) const {
        const auto eth = tt::tt_fabric::get_forwarding_eth_core(
            mesh_device_,
            mesh_device_.get_fabric_node_id(mesh_coord(chip, topo_)),
            mesh_device_.get_fabric_node_id(mesh_coord(peer, topo_)),
            link);
        return tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(*device_, eth, noc_);
    }

    uint32_t hops(
        const CoreCoord& worker_core, const tt::tt_metal::experimental::Device::CoreAtNocHops& closest) const {
        const uint32_t to_closest = worker_core == closest.logical_coord
                                        ? 0
                                        : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                              device_, worker_core, closest.logical_coord, noc_);
        return to_closest + closest.distance_in_noc_hops;
    }

private:
    MeshDevice& mesh_device_;
    MeshTopology topo_;
    MeshCoordinate coord_;
    tt::tt_metal::IDevice* device_;
    tt::tt_metal::NOC noc_;
};

// One chip's ports on the allowed cores, in (direction, link) order; placed by the rank that owns the chip. A port sends
// its rows to its Ethernet core over NOC1, which goes north (up the port core's column) first, so ports in the same
// column share that column's links. To spread them:
//  - a port's load is the number of destination chips the fabric routes through it (its first hop);
//  - ports are placed heaviest first, each on the free core with the lowest cost: NOC1 hops to its Ethernet core plus
//    kColumnLoadHops for each unit of load already placed in that core's column;
//  - a placed port adds its load + 1 to its column (the + 1: a port with no load still counts against its column).
// Placing each port on its nearest core instead stacks them in the few columns next to the Ethernet cores.
constexpr uint32_t kColumnLoadHops = 2;

std::vector<CoreCoord> place_chip(
    MeshDevice& mesh_device,
    const MeshPlan& plan,
    ChipCoord chip,
    tt::tt_metal::NOC noc,
    const std::vector<CoreCoord>& allowed,
    const FirstHops& first_hops) {
    const EthDistance dist(mesh_device, plan.topo, chip, noc);
    const uint32_t num_chips = plan.topo.num_chips();
    const uint32_t me = plan.topo.index(chip);
    struct Port {
        uint32_t index;  // (direction, link) order: the port's place in the returned cores
        uint32_t load;
        tt::tt_metal::experimental::Device::CoreAtNocHops eth;
    };
    std::vector<Port> wanted;
    const auto& ports = plan.chips.at(chip);
    for (Dir d : kDirs) {
        const auto& port = ports[static_cast<size_t>(d)];
        if (!port) {
            continue;
        }
        uint32_t load = 0;
        for (uint32_t t = 0; t < num_chips; ++t) {
            load += (t != me && first_hops.at(me, t) == d) ? 1u : 0u;
        }
        for (uint32_t li = 0; li < port->links.size(); ++li) {
            wanted.push_back(
                {static_cast<uint32_t>(wanted.size()), load, dist.closest(chip, port->peer, port->links[li])});
        }
    }
    std::vector<CoreCoord> out(wanted.size());
    std::stable_sort(wanted.begin(), wanted.end(), [](const Port& a, const Port& b) { return a.load > b.load; });
    std::set<std::pair<size_t, size_t>> taken;
    std::map<size_t, uint32_t> column_load;
    for (const auto& w : wanted) {
        std::optional<CoreCoord> best;
        uint32_t best_cost = std::numeric_limits<uint32_t>::max();
        for (const auto& candidate : allowed) {  // (row-major: a tie keeps the lower row, then column)
            if (taken.contains({candidate.x, candidate.y})) {
                continue;
            }
            const auto column = column_load.find(candidate.x);
            const uint32_t cost =
                dist.hops(candidate, w.eth) + kColumnLoadHops * (column == column_load.end() ? 0u : column->second);
            if (cost < best_cost) {
                best_cost = cost;
                best = candidate;
            }
        }
        TT_FATAL(best.has_value(), "moe_block: too few allowed cores for the ports of chip ({}, {})", chip.r, chip.c);
        taken.insert({best->x, best->y});
        column_load[best->x] += w.load + 1;
        out[w.index] = *best;
    }
    return out;
}

size_t port_count(const MeshPlan& plan, ChipCoord chip) {
    size_t count = 0;
    for (const auto& port : plan.chips.at(chip)) {
        count += port ? port->links.size() : 0;
    }
    return count;
}

// Each chip's ports are placed by the rank that owns it (the hops come from that chip's NoC and Ethernet layout) and
// exchanged, so every rank gets every chip's cores, its own included, decoded from the same words.
PortCores place_spread(
    MeshDevice& mesh_device,
    const MeshPlan& plan,
    tt::tt_metal::NOC noc,
    const std::vector<CoreCoord>& allowed,
    const FirstHops* first_hops_in) {
    const FirstHops first_hops = first_hops_in != nullptr ? *first_hops_in : fabric_first_hops(mesh_device, plan.topo);
    using ttnn::operations::ccl::common::RecordReader;
    using ttnn::operations::ccl::common::RecordWriter;
    constexpr uint32_t kWordsPerCore = 2;
    size_t max_ports = 0;
    for (const auto& [chip, ports] : plan.chips) {
        max_ports = std::max(max_ports, port_count(plan, chip));
    }
    const uint32_t words_per_chip = static_cast<uint32_t>(max_ports * kWordsPerCore);
    const auto records = ttnn::operations::ccl::common::exchange_chip_records(
        mesh_device,
        ttnn::operations::ccl::common::mesh_distributed_context(mesh_device),
        words_per_chip,
        [&mesh_device, &plan, noc, &allowed, &first_hops, words_per_chip](const MeshCoordinate& coord) {
            RecordWriter writer(words_per_chip);
            const ChipCoord chip = chip_of(coord, plan.topo);
            if (plan.chips.contains(chip)) {
                for (const auto& core : place_chip(mesh_device, plan, chip, noc, allowed, first_hops)) {
                    writer.put_core(core);
                }
            }
            return writer.finish();
        });
    PortCores out;
    for (const auto& [chip, ports] : plan.chips) {
        const auto& record = records.at(mesh_coord(chip, plan.topo).to_linear_index(mesh_device.shape()));
        RecordReader reader(record);
        for (Dir d : kDirs) {
            const auto& port = ports[static_cast<size_t>(d)];
            if (!port) {
                continue;
            }
            for (uint32_t li = 0; li < port->links.size(); ++li) {
                out[PortKey{chip, d, li}] = reader.get_core();
            }
        }
    }
    return out;
}

// The full compute-with-storage grid, row-major (y, then x).
std::vector<tt::tt_metal::CoreCoord> all_worker_cores(const tt::tt_metal::distributed::MeshDevice& mesh_device) {
    const auto grid = mesh_device.compute_with_storage_grid_size();
    std::vector<tt::tt_metal::CoreCoord> grid_cores;
    grid_cores.reserve(grid.x * grid.y);
    for (size_t y = 0; y < grid.y; ++y) {
        for (size_t x = 0; x < grid.x; ++x) {
            grid_cores.emplace_back(x, y);
        }
    }
    return grid_cores;
}

}  // namespace placement_detail

PortCores place_ports(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const MeshPlan& plan,
    const std::optional<std::vector<tt::tt_metal::CoreCoord>>& allowed_in,
    const FirstHops* first_hops) {
    auto allowed = allowed_in.value_or(placement_detail::all_worker_cores(mesh_device));
    std::sort(allowed.begin(), allowed.end(), placement_detail::row_major_less);
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    return placement_detail::place_spread(mesh_device, plan, tt::tt_metal::NOC::NOC_1, allowed, first_hops);
}

}  // namespace ttnn::operations::experimental::moe_block

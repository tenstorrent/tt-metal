// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// high_bw_all_gather's program factory.
// Terms: kernels/fabric/fabric_all_gather_chunk_walk.hpp.
//
// build_gather_plan decides the rings, every fabric link worker's outgoing shards and every core's placement; the
// kernels only walk what they are given. Rings: an axis ring or line (cluster_axis 0 / 1), a snake over the whole mesh
// (cluster_axis None), or on a torus with both sides >= 3 two edge-disjoint Hamiltonian cycles that each own half of
// the fabric chunks, so every chip uses all four neighbours. On a 4x4 cylinder (one axis a ring, the other a line)
// three Hamiltonian cycles each own a third, with every edge on at most two of them: the line-end chips (three
// neighbours) then receive on all three. A hop shared by two rings gives each its own fabric links.

#include "high_bw_all_gather_fabric_factory.hpp"
#include "kernels/fabric/fabric_all_gather_chunk_walk.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/experimental/device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/mesh_chip_exchange.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"

namespace ttnn::operations::experimental::high_bw_all_gather {

namespace CMAKE_UNIQUE_NAMESPACE {

namespace chunk_walk = ::ttnn::operations::experimental::high_bw_all_gather::chunk_walk;

constexpr uint32_t kFabricChunkCbIndex = tt::CBIndex::c_0;
constexpr uint32_t kReaderMetadataCbIndex = tt::CBIndex::c_1;  // the reader's metadata landing slot
constexpr uint32_t kWriterMetadataCbIndex =
    tt::CBIndex::c_2;  // the sender's / copy writer's (the RISCs read concurrently)
constexpr uint32_t kMetadataCbBytes = 64;
constexpr uint32_t kFabricChunkCbBudgetBytes = 112 * 1024;  // chunk CB per core: two CB batches
constexpr uint32_t kMaxChunksPerCbBatch = 8;
constexpr uint32_t kForward = 0;
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather/device/kernels/fabric/";

using Coord = ttnn::MeshCoordinate;

// One chip's place on one ring.
struct ChipOnRing {
    std::optional<Coord> next_chip;      // forward neighbour
    std::optional<Coord> previous_chip;  // backward neighbour
    // Outgoing shards (packed chunk_walk::make_outgoing_shard) of this chip's forward and backward link workers, in
    // the order they arrive downstream; outgoing shard 0 is this chip's own shard.
    std::vector<uint32_t> forward_outgoing_shards;
    std::vector<uint32_t> backward_outgoing_shards;

    const std::optional<Coord>& neighbour(uint32_t direction) const {
        return direction == kForward ? next_chip : previous_chip;
    }
    const std::optional<Coord>& upstream(uint32_t direction) const {
        return direction == kForward ? previous_chip : next_chip;
    }
    const std::vector<uint32_t>& outgoing_shards(uint32_t direction) const {
        return direction == kForward ? forward_outgoing_shards : backward_outgoing_shards;
    }
};

struct FabricLinkWorker {
    tt::tt_metal::CoreCoord core;        // logical
    bool has_fabric_connection = false;  // sends data or the started signal
    uint32_t fabric_link_index = 0;      // routing plane toward its downstream
};

struct GatherPlan {
    uint32_t num_ranks = 0;
    uint32_t num_rings = 0;
    uint32_t num_links = 0;      // per (ring, direction)
    uint32_t links_per_hop = 0;  // num_links * the most (ring, direction)s sharing a hop
    uint32_t mesh_cols = 0;
    std::vector<uint32_t> rank_of_chip;                              // [linear chip index]
    std::vector<std::vector<ChipOnRing>> chip_on_ring;               // [linear chip index][ring]
    std::vector<std::vector<FabricLinkWorker>> fabric_link_workers;  // [linear chip index][link_worker_index(...)]
    // What a sender on another chip addresses: fabric_link_workers' cores in the owning chip's translated coordinates.
    std::vector<std::vector<tt::tt_metal::CoreCoord>> fabric_link_worker_translated_cores;  // same indexing
    std::vector<std::vector<tt::tt_metal::CoreCoord>> local_copy_cores;                     // [linear chip index][link]
    // One program per coordinate range (every chip's link workers are where its own Ethernet cores want them, and
    // the local copy cores are the same on every chip), else one per chip (the grid is too small for that).
    bool one_program_per_range = false;

    uint32_t linear_chip_index(const Coord& chip) const { return chip[0] * mesh_cols + chip[1]; }
};

uint32_t fabric_link_worker_index(uint32_t ring, uint32_t direction, uint32_t link, uint32_t num_links) {
    return (ring * 2 + direction) * num_links + link;
}

// Outgoing shards of the chip at `position` of a ring of `num_ranks` chips, as (forward, backward). They hold ring
// POSITIONS here; build_gather_plan replaces them with ranks.
std::pair<std::vector<uint32_t>, std::vector<uint32_t>> outgoing_shards_at_ring_position(
    uint32_t position, uint32_t num_ranks, bool closed_ring) {
    std::vector<uint32_t> forward, backward;
    const uint32_t G = num_ranks;
    if (closed_ring && G % 2 == 0 && G >= 4) {
        // balanced: G/2 shards each way; the opposite shard (the last one each way) goes half each way
        const uint32_t per_direction = G / 2;
        for (uint32_t i = 0; i < per_direction; ++i) {
            const bool last = i == per_direction - 1;
            forward.push_back(chunk_walk::make_outgoing_shard(
                (position + G - i) % G, last ? chunk_walk::kFirstChunkHalf : chunk_walk::kWholeChipShard));
            backward.push_back(chunk_walk::make_outgoing_shard(
                (position + i) % G, last ? chunk_walk::kSecondChunkHalf : chunk_walk::kWholeChipShard));
        }
    } else if (closed_ring) {
        const uint32_t num_forward = G / 2;
        const uint32_t num_backward = G - 1 - num_forward;
        for (uint32_t i = 0; i < num_forward; ++i) {
            forward.push_back(chunk_walk::make_outgoing_shard((position + G - i) % G, chunk_walk::kWholeChipShard));
        }
        for (uint32_t i = 0; i < num_backward; ++i) {
            backward.push_back(chunk_walk::make_outgoing_shard((position + i) % G, chunk_walk::kWholeChipShard));
        }
    } else {  // open line: every shard travels to both ends
        if (position < G - 1) {
            for (uint32_t i = 0; i <= position; ++i) {
                forward.push_back(chunk_walk::make_outgoing_shard(position - i, chunk_walk::kWholeChipShard));
            }
        }
        if (position > 0) {
            for (uint32_t i = 0; i < G - position; ++i) {
                backward.push_back(chunk_walk::make_outgoing_shard(position + i, chunk_walk::kWholeChipShard));
            }
        }
    }
    return {forward, backward};
}

// Two edge-disjoint Hamiltonian cycles covering every edge of a rows x cols torus (both >= 3, so a chip's four
// neighbours are distinct): randomized Warnsdorff search for cycle A, accepted when the complementary edges form one
// cycle B. Deterministic (fixed seed).
std::pair<std::vector<Coord>, std::vector<Coord>> hamiltonian_decomposition(uint32_t rows, uint32_t cols) {
    const uint32_t num_chips = rows * cols;
    auto torus_neighbours = [&](uint32_t chip) {
        const uint32_t r = chip / cols, c = chip % cols;
        return std::array<uint32_t, 4>{
            ((r + 1) % rows) * cols + c,
            ((r + rows - 1) % rows) * cols + c,
            r * cols + (c + 1) % cols,
            r * cols + (c + cols - 1) % cols};
    };
    auto edge_key = [&](uint32_t a, uint32_t b) {
        return static_cast<uint64_t>(std::min(a, b)) * num_chips + std::max(a, b);
    };
    std::mt19937 rng(1);
    for (int attempt = 0; attempt < 20000; ++attempt) {
        std::vector<uint32_t> cycle_a{0};
        std::vector<bool> visited(num_chips, false);
        visited[0] = true;
        uint64_t search_budget = 200000;
        std::function<bool()> extend = [&]() -> bool {
            if (search_budget == 0) {
                return false;  // exhausted: every branch above gives up too
            }
            --search_budget;
            if (cycle_a.size() == num_chips) {
                const auto closing = torus_neighbours(cycle_a.back());
                return std::find(closing.begin(), closing.end(), cycle_a[0]) != closing.end();
            }
            std::vector<uint32_t> candidates;
            for (uint32_t next : torus_neighbours(cycle_a.back())) {
                if (!visited[next]) {
                    candidates.push_back(next);
                }
            }
            std::shuffle(candidates.begin(), candidates.end(), rng);
            auto unvisited_degree = [&](uint32_t chip) {
                uint32_t degree = 0;
                for (uint32_t n : torus_neighbours(chip)) {
                    degree += visited[n] ? 0 : 1;
                }
                return degree;
            };
            std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
                return unvisited_degree(a) < unvisited_degree(b);
            });
            for (uint32_t next : candidates) {
                cycle_a.push_back(next);
                visited[next] = true;
                if (extend()) {
                    return true;
                }
                cycle_a.pop_back();
                visited[next] = false;
            }
            return false;
        };
        if (!extend()) {
            continue;
        }
        std::set<uint64_t> cycle_a_edges;
        for (uint32_t i = 0; i < num_chips; ++i) {
            cycle_a_edges.insert(edge_key(cycle_a[i], cycle_a[(i + 1) % num_chips]));
        }
        // every chip must have exactly two edges left over, forming one cycle
        std::vector<std::vector<uint32_t>> leftover_neighbours(num_chips);
        bool two_left_each = true;
        for (uint32_t chip = 0; chip < num_chips && two_left_each; ++chip) {
            for (uint32_t n : torus_neighbours(chip)) {
                if (!cycle_a_edges.contains(edge_key(chip, n))) {
                    leftover_neighbours[chip].push_back(n);
                }
            }
            two_left_each = leftover_neighbours[chip].size() == 2;
        }
        if (!two_left_each) {
            continue;
        }
        std::vector<uint32_t> cycle_b{0};
        uint32_t previous = num_chips, current = 0;
        while (true) {
            const uint32_t next = leftover_neighbours[current][0] != previous ? leftover_neighbours[current][0]
                                                                              : leftover_neighbours[current][1];
            if (next == 0) {
                break;
            }
            cycle_b.push_back(next);
            previous = current;
            current = next;
            if (cycle_b.size() > num_chips) {
                break;
            }
        }
        if (cycle_b.size() != num_chips) {
            continue;
        }
        auto to_coords = [&](const std::vector<uint32_t>& chips) {
            std::vector<Coord> coords;
            coords.reserve(chips.size());
            for (uint32_t chip : chips) {
                coords.push_back(Coord(chip / cols, chip % cols));
            }
            return coords;
        };
        return {to_coords(cycle_a), to_coords(cycle_b)};
    }
    TT_THROW("high_bw_all_gather: no Hamiltonian decomposition found for a {}x{} torus", rows, cols);
}

// The search depends only on the torus shape (fixed seed), so one result per shape serves every program: a program
// cache miss for a new shape or dtype no longer searches again (8x4: 0.4 ms, 8x8: ~230 ms).
const std::pair<std::vector<Coord>, std::vector<Coord>>& cached_hamiltonian_decomposition(
    uint32_t rows, uint32_t cols) {
    static std::mutex mutex;
    static std::map<std::pair<uint32_t, uint32_t>, std::pair<std::vector<Coord>, std::vector<Coord>>> cycles_of_shape;
    std::lock_guard lock(mutex);
    auto it = cycles_of_shape.find({rows, cols});
    if (it == cycles_of_shape.end()) {
        it = cycles_of_shape.emplace(std::pair{rows, cols}, hamiltonian_decomposition(rows, cols)).first;
    }
    return it->second;
}

// Three Hamiltonian cycles of the 4x4 cylinder, as {line axis index, ring axis index}; every edge is on at most two of
// them (the 16 edges at a line end on exactly two, 4 middle edges on two, 8 middle edges on one). With each cycle
// owning a third of every shard, the busiest directed edge carries 2 * 7.5 / 3 = 5 shards, the bound of a line-end chip
// (15 shards over three neighbours); a snake carries 7.5. Found by exhaustive search (112 such triples exist); this one
// is symmetric under reflecting either axis.
// clang-format off
constexpr std::array<std::array<std::array<uint8_t, 2>, 16>, 3> kCylinder4x4Cycles{{
    {{{0, 0}, {0, 3}, {0, 2}, {0, 1}, {1, 1}, {2, 1}, {2, 0}, {2, 3},
      {3, 3}, {3, 0}, {3, 1}, {3, 2}, {2, 2}, {1, 2}, {1, 3}, {1, 0}}},
    {{{0, 0}, {0, 1}, {0, 2}, {1, 2}, {2, 2}, {2, 3}, {2, 0}, {3, 0},
      {3, 3}, {3, 2}, {3, 1}, {2, 1}, {1, 1}, {1, 0}, {1, 3}, {0, 3}}},
    {{{0, 0}, {0, 1}, {1, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3},
      {3, 3}, {3, 2}, {2, 2}, {2, 1}, {3, 1}, {3, 0}, {2, 0}, {1, 0}}},
}};
// clang-format on

// Each cycle visits every chip once over direct neighbours (ring steps wrap, line steps do not), and no edge is on more
// than two cycles.
constexpr bool cylinder_4x4_cycles_valid() {
    std::array<uint32_t, 16 * 16> cycles_on_edge{};
    for (const auto& cycle : kCylinder4x4Cycles) {
        std::array<bool, 16> visited{};
        for (size_t i = 0; i < cycle.size(); ++i) {
            const uint32_t line = cycle[i][0], ring = cycle[i][1];
            const uint32_t next_line = cycle[(i + 1) % cycle.size()][0], next_ring = cycle[(i + 1) % cycle.size()][1];
            if (line > 3 || ring > 3 || visited[line * 4 + ring]) {
                return false;
            }
            visited[line * 4 + ring] = true;
            const bool ring_step = line == next_line && ((ring + 1) % 4 == next_ring || (next_ring + 1) % 4 == ring);
            const bool line_step = ring == next_ring && (line + 1 == next_line || next_line + 1 == line);
            if (!ring_step && !line_step) {
                return false;
            }
            const uint32_t a = line * 4 + ring, b = next_line * 4 + next_ring;
            if (++cycles_on_edge[std::min(a, b) * 16 + std::max(a, b)] > 2) {
                return false;
            }
        }
    }
    return true;
}
static_assert(cylinder_4x4_cycles_valid());

// The cycles above on a 4x4 mesh whose `ring_axis` wraps and whose other axis is a line.
std::vector<std::vector<Coord>> cylinder_4x4_cycles(uint32_t ring_axis) {
    std::vector<std::vector<Coord>> cycles;
    for (const auto& stored : kCylinder4x4Cycles) {
        auto& cycle = cycles.emplace_back();
        for (const auto& [line, ring] : stored) {
            cycle.push_back(
                ring_axis == 1 ? Coord(uint32_t{line}, uint32_t{ring}) : Coord(uint32_t{ring}, uint32_t{line}));
        }
    }
    return cycles;
}

// A link worker's downstream sends back into this chip (the opposite direction) iff it has outgoing shards; then this
// link worker signals it that this chip has started the call.
bool signals_started_to_downstream(const GatherPlan& plan, uint32_t chip_index, uint32_t ring, uint32_t direction) {
    const auto downstream = plan.chip_on_ring[chip_index][ring].neighbour(direction);
    return downstream.has_value() &&
           !plan.chip_on_ring[plan.linear_chip_index(*downstream)][ring].outgoing_shards(1 - direction).empty();
}

std::vector<tt::tt_metal::CoreCoord> cores_in_row_major_order(const CoreRangeSet& core_ranges) {
    auto cores = tt::tt_metal::corerange_to_cores(core_ranges, std::nullopt, /*row_wise=*/true);
    std::sort(
        cores.begin(), cores.end(), [](const auto& a, const auto& b) { return a.y != b.y ? a.y < b.y : a.x < b.x; });
    return cores;
}

GatherPlan build_gather_plan(
    const HighBwAllGatherParams& args,
    const Tensor& input_tensor,
    MeshDevice* mesh_device,
    const CoreRangeSet& allowed_core_ranges,
    bool input_interleaved) {
    const auto& mesh_shape = mesh_device->shape();
    const uint32_t mesh_rows = mesh_shape[0], mesh_cols = mesh_shape[1];
    const uint32_t num_chips = mesh_rows * mesh_cols;
    GatherPlan plan;
    plan.mesh_cols = mesh_cols;
    plan.rank_of_chip.assign(num_chips, 0);
    plan.chip_on_ring.assign(num_chips, {});
    plan.fabric_link_workers.assign(num_chips, {});
    plan.fabric_link_worker_translated_cores.assign(num_chips, {});
    plan.local_copy_cores.assign(num_chips, {});
    const bool is_2d = tt::tt_fabric::is_2d_fabric_config(args.fabric_config);
    std::array<tt::tt_fabric::Topology, 2> axis_topology{
        tt::tt_fabric::Topology::Linear, tt::tt_fabric::Topology::Linear};
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if (mesh_shape[axis] > 1) {
            axis_topology[axis] = ::ttnn::ccl::get_axis_topology(input_tensor, args.fabric_config, axis);
        }
    }

    // Gather groups (rank = index in the group) and the ring orders over each. An axis group's members run
    // along the axis; the full-mesh group's run row-major, or column-major with full_mesh_outer_axis 1 (a
    // TP-deduplicated cache with SP on mesh axis 1 holds its shards SP-major).
    std::vector<std::vector<Coord>> groups;
    std::vector<std::vector<std::vector<Coord>>> rings_of_group;
    bool closed_ring = false;
    if (!args.linearized_mesh_ring) {
        const uint32_t axis = args.cluster_axis;
        const uint32_t other_axis = 1 - axis;
        closed_ring = axis_topology[axis] == tt::tt_fabric::Topology::Ring && mesh_shape[axis] > 2;
        for (uint32_t o = 0; o < mesh_shape[other_axis]; ++o) {
            std::vector<Coord> members;
            members.reserve(mesh_shape[axis]);
            for (uint32_t i = 0; i < mesh_shape[axis]; ++i) {
                members.push_back(axis == 0 ? Coord(i, o) : Coord(o, i));
            }
            groups.push_back(members);
            rings_of_group.push_back({members});
        }
    } else {
        std::vector<Coord> members;
        for (uint32_t outer = 0; outer < mesh_shape[args.full_mesh_outer_axis]; ++outer) {
            for (uint32_t inner = 0; inner < mesh_shape[1 - args.full_mesh_outer_axis]; ++inner) {
                members.push_back(args.full_mesh_outer_axis == 0 ? Coord(outer, inner) : Coord(inner, outer));
            }
        }
        groups.push_back(members);
        const bool torus = is_2d && axis_topology[0] == tt::tt_fabric::Topology::Ring &&
                           axis_topology[1] == tt::tt_fabric::Topology::Ring && mesh_rows >= 3 && mesh_cols >= 3;
        // A 4x4 cylinder takes three cycles when every hop on them offers two links (a hop shared by two cycles gives
        // each its own), else the snake.
        const bool cylinder_4x4 =
            is_2d && mesh_rows == 4 && mesh_cols == 4 &&
            (axis_topology[0] == tt::tt_fabric::Topology::Ring) != (axis_topology[1] == tt::tt_fabric::Topology::Ring);
        std::vector<std::vector<Coord>> cylinder_cycles;
        if (cylinder_4x4 && args.num_links.value_or(2) >= 2) {
            cylinder_cycles = cylinder_4x4_cycles(axis_topology[1] == tt::tt_fabric::Topology::Ring ? 1 : 0);
            auto two_links = [&](const Coord& a, const Coord& b) {
                return tt::tt_fabric::get_forwarding_link_indices(
                           *mesh_device, mesh_device->get_fabric_node_id(a), mesh_device->get_fabric_node_id(b))
                           .size() >= 2;
            };
            for (const auto& cycle : cylinder_cycles) {
                for (uint32_t i = 0; i < cycle.size(); ++i) {
                    const auto& a = cycle[i];
                    const auto& b = cycle[(i + 1) % cycle.size()];
                    if (!two_links(a, b) || !two_links(b, a)) {
                        log_info(
                            tt::LogOp,
                            "high_bw_all_gather: {} <-> {} has fewer than two links, the 4x4 cylinder uses the snake",
                            a,
                            b);
                        cylinder_cycles.clear();
                        break;
                    }
                }
                if (cylinder_cycles.empty()) {
                    break;
                }
            }
        }
        if (torus) {
            const auto& [cycle_a, cycle_b] = cached_hamiltonian_decomposition(mesh_rows, mesh_cols);
            rings_of_group.push_back({cycle_a, cycle_b});
            closed_ring = true;
        } else if (!cylinder_cycles.empty()) {
            rings_of_group.push_back(cylinder_cycles);
            closed_ring = true;
        } else {
            const uint32_t probe_links = args.num_links.value_or(1);
            const auto resolved = ttnn::operations::ccl::common::resolve_mesh_ring_plan(
                input_tensor, std::nullopt, probe_links, axis_topology, true, "high_bw_all_gather", true);
            TT_FATAL(
                resolved.has_value(),
                "high_bw_all_gather: no direct-neighbour snake over the {}x{} mesh",
                mesh_rows,
                mesh_cols);
            std::vector<Coord> snake;
            snake.reserve(num_chips);
            for (uint32_t t = 0; t < num_chips; ++t) {
                snake.push_back(
                    ttnn::operations::ccl::common::snake_ring_coordinate(t, mesh_shape, resolved->plan.orientation));
            }
            rings_of_group.push_back({snake});
            closed_ring = resolved->topology == tt::tt_fabric::Topology::Ring;
        }
    }
    plan.num_ranks = groups[0].size();
    plan.num_rings = rings_of_group[0].size();
    const uint32_t G = plan.num_ranks;

    for (size_t group = 0; group < groups.size(); ++group) {
        for (uint32_t i = 0; i < G; ++i) {
            plan.rank_of_chip[plan.linear_chip_index(groups[group][i])] = i;
        }
        for (const auto& ring : rings_of_group[group]) {
            // outgoing shards of a ring position name the chip at that position by its rank
            auto positions_to_ranks = [&](std::vector<uint32_t> outgoing_shards) {
                for (auto& outgoing_shard : outgoing_shards) {
                    outgoing_shard = chunk_walk::make_outgoing_shard(
                        plan.rank_of_chip[plan.linear_chip_index(
                            ring[chunk_walk::outgoing_shard_rank(outgoing_shard)])],
                        chunk_walk::outgoing_shard_chunk_half(outgoing_shard));
                }
                return outgoing_shards;
            };
            for (uint32_t position = 0; position < G; ++position) {
                ChipOnRing on_ring;
                if (closed_ring || position + 1 < G) {
                    on_ring.next_chip = ring[(position + 1) % G];
                }
                if (closed_ring || position > 0) {
                    on_ring.previous_chip = ring[(position + G - 1) % G];
                }
                auto [forward, backward] = outgoing_shards_at_ring_position(position, G, closed_ring);
                if (on_ring.next_chip) {
                    on_ring.forward_outgoing_shards = positions_to_ranks(forward);
                }
                if (on_ring.previous_chip) {
                    on_ring.backward_outgoing_shards = positions_to_ranks(backward);
                }
                plan.chip_on_ring[plan.linear_chip_index(ring[position])].push_back(on_ring);
            }
        }
    }

    // Links. A directed hop (chip -> downstream) is used by one (ring, direction), or by two on the cylinder; a fabric
    // link takes one worker connection, so each user of a hop gets its own links of it. Links per hop: the requested
    // number, else the fewest any used hop offers; every (ring, direction) gets that / the most users of any hop.
    // forwarding_links[chip][ring * 2 + direction]: its links (empty without a downstream).
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> users_of_hop;  // ring * 2 + direction, in order
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> links_of_hop;
    uint32_t links_per_hop = args.num_links.value_or(UINT32_MAX);
    uint32_t max_users_per_hop = 1;
    for (uint32_t chip_index = 0; chip_index < num_chips; ++chip_index) {
        const Coord chip(chip_index / mesh_cols, chip_index % mesh_cols);
        for (uint32_t ring = 0; ring < plan.num_rings; ++ring) {
            for (uint32_t direction = 0; direction < 2; ++direction) {
                const auto downstream = plan.chip_on_ring[chip_index][ring].neighbour(direction);
                if (!downstream) {
                    continue;
                }
                const auto hop = std::pair{chip_index, plan.linear_chip_index(*downstream)};
                auto& users = users_of_hop[hop];
                users.push_back(ring * 2 + direction);
                max_users_per_hop = std::max<uint32_t>(max_users_per_hop, users.size());
                auto [it, inserted] = links_of_hop.try_emplace(hop);
                if (!inserted) {
                    continue;
                }
                auto& links = it->second;
                links = tt::tt_fabric::get_forwarding_link_indices(
                    *mesh_device, mesh_device->get_fabric_node_id(chip), mesh_device->get_fabric_node_id(*downstream));
                TT_FATAL(
                    !links.empty(),
                    "high_bw_all_gather: {} -> {} is not a direct fabric neighbour (fabric config {})",
                    chip,
                    *downstream,
                    args.fabric_config);
                if (args.num_links.has_value()) {
                    TT_FATAL(
                        links.size() >= *args.num_links,
                        "high_bw_all_gather: {} -> {} has {} usable link(s), {} requested",
                        chip,
                        *downstream,
                        links.size(),
                        *args.num_links);
                } else {
                    links_per_hop = std::min<uint32_t>(links_per_hop, links.size());
                }
            }
        }
    }
    TT_FATAL(
        links_per_hop >= max_users_per_hop,
        "high_bw_all_gather: {} rings share a hop and need a link each, but only {} link(s) per hop are used",
        max_users_per_hop,
        links_per_hop);
    const uint32_t L = links_per_hop / max_users_per_hop;
    plan.num_links = L;
    plan.links_per_hop = L * max_users_per_hop;
    std::vector<std::vector<std::vector<uint32_t>>> forwarding_links(
        num_chips, std::vector<std::vector<uint32_t>>(plan.num_rings * 2));
    for (const auto& [hop, users] : users_of_hop) {
        const auto& links = links_of_hop.at(hop);
        for (uint32_t user = 0; user < users.size(); ++user) {
            forwarding_links[hop.first][users[user]].assign(links.begin() + user * L, links.begin() + (user + 1) * L);
        }
    }

    // Placement: every link worker with a fabric connection as close as the grid allows (NoC1 hops, the sender's NoC)
    // to its link's Ethernet core, then the receive-only link workers and the local copy cores on free cores.
    const auto allowed_cores = cores_in_row_major_order(allowed_core_ranges);
    // local copy cores: from the middle row of the grid downward (away from the Ethernet row), then upward
    std::vector<tt::tt_metal::CoreCoord> local_copy_core_order(allowed_cores.begin(), allowed_cores.end());
    const auto middle_y = local_copy_core_order[local_copy_core_order.size() / 2].y;
    std::stable_partition(local_copy_core_order.begin(), local_copy_core_order.end(), [&](const auto& core) {
        return core.y >= middle_y;
    });
    // Interleaved input: one per link of a hop. Any other input (the ND-sharded KV cache): none, the link workers write
    // the own shard from the chunks they read for sending. The write goes where the gather has slack: the ND-sharded
    // gather is bound by the reader's page reads (NoC0), so the sender writes on NoC1; the interleaved gather is bound
    // by the sender, so copy cores write (sender: ~4% slower, reader: ~2%; copy cores for ND: ~3% slower).
    const uint32_t num_local_copy_cores = input_interleaved ? plan.links_per_hop : 0;
    // A rank can only read the layout of its own chips (which core is nearest an Ethernet core, what a core's
    // translated address is), so each places the link workers of its own chips and the ranks swap the results.
    // Words per link worker: logical core (2), translated core (2), has_fabric_connection, fabric_link_index.
    const uint32_t num_link_workers = plan.num_rings * 2 * L;
    const auto place_link_workers_of_chip =
        [&plan, &forwarding_links, &allowed_cores, &allowed_core_ranges, mesh_device, mesh_cols, L, num_link_workers](
            const Coord& chip) {
            const uint32_t chip_index = chip[0] * mesh_cols + chip[1];
            auto* device = tt::tt_metal::internal::get_device(*mesh_device, chip);
            std::vector<FabricLinkWorker> fabric_link_workers(plan.num_rings * 2 * L);
            std::set<std::pair<size_t, size_t>> taken;
            auto take = [&](const tt::tt_metal::CoreCoord& core) { taken.insert({core.x, core.y}); };
            auto is_free = [&](const tt::tt_metal::CoreCoord& core) { return !taken.contains({core.x, core.y}); };
            for (uint32_t ring = 0; ring < plan.num_rings; ++ring) {
                for (uint32_t direction = 0; direction < 2; ++direction) {
                    const auto& on_ring = plan.chip_on_ring[chip_index][ring];
                    const auto downstream = on_ring.neighbour(direction);
                    const bool has_fabric_connection =
                        downstream.has_value() && (!on_ring.outgoing_shards(direction).empty() ||
                                                   signals_started_to_downstream(plan, chip_index, ring, direction));
                    if (!has_fabric_connection) {
                        continue;
                    }
                    const auto& links = forwarding_links[chip_index][ring * 2 + direction];
                    for (uint32_t link = 0; link < L; ++link) {
                        const auto eth_core = tt::tt_fabric::get_forwarding_eth_core(
                            *mesh_device,
                            mesh_device->get_fabric_node_id(chip),
                            mesh_device->get_fabric_node_id(*downstream),
                            links[link]);
                        const auto closest = tt::tt_metal::experimental::Device::get_closest_worker_to_eth_core(
                                                 *device, eth_core, tt::tt_metal::NOC::NOC_1)
                                                 .logical_coord;
                        std::optional<tt::tt_metal::CoreCoord> best;
                        uint32_t best_hops = UINT32_MAX;
                        for (const auto& candidate : allowed_cores) {
                            if (!is_free(candidate)) {
                                continue;
                            }
                            const uint32_t hops = candidate == closest
                                                      ? 0
                                                      : tt::tt_metal::experimental::Device::get_worker_noc_hop_distance(
                                                            device, candidate, closest, tt::tt_metal::NOC::NOC_1);
                            if (hops < best_hops) {
                                best_hops = hops;
                                best = candidate;
                            }
                        }
                        TT_FATAL(
                            best.has_value(),
                            "high_bw_all_gather: the core grid {} has too few cores",
                            allowed_core_ranges);
                        take(*best);
                        fabric_link_workers[fabric_link_worker_index(ring, direction, link, L)] =
                            FabricLinkWorker{*best, true, links[link]};
                        log_debug(
                            tt::LogOp,
                            "high_bw_all_gather: chip {} ring {} direction {} link {} worker {} eth {}",
                            chip,
                            ring,
                            direction,
                            links[link],
                            *best,
                            eth_core);
                    }
                }
            }
            for (auto& fabric_link_worker : fabric_link_workers) {
                if (fabric_link_worker.has_fabric_connection) {
                    continue;
                }
                auto it = std::find_if(allowed_cores.begin(), allowed_cores.end(), is_free);
                TT_FATAL(
                    it != allowed_cores.end(),
                    "high_bw_all_gather: the core grid {} has too few cores",
                    allowed_core_ranges);
                take(*it);
                fabric_link_worker.core = *it;
            }
            ttnn::operations::ccl::common::RecordWriter writer(num_link_workers * 6);
            for (const auto& fabric_link_worker : fabric_link_workers) {
                writer.put_core(fabric_link_worker.core);
                writer.put_core(device->worker_core_from_logical_core(fabric_link_worker.core));
                writer.put(fabric_link_worker.has_fabric_connection ? 1u : 0u);
                writer.put(fabric_link_worker.fabric_link_index);
            }
            return writer.finish();
        };
    const auto link_worker_records = ttnn::operations::ccl::common::exchange_chip_records(
        *mesh_device,
        ttnn::operations::ccl::common::mesh_distributed_context(*mesh_device),
        num_link_workers * 6,
        place_link_workers_of_chip);
    std::vector<std::set<std::pair<size_t, size_t>>> link_worker_cores_of_chip(num_chips);
    for (uint32_t chip_index = 0; chip_index < num_chips; ++chip_index) {
        ttnn::operations::ccl::common::RecordReader reader(link_worker_records.at(chip_index));
        auto& fabric_link_workers = plan.fabric_link_workers[chip_index];
        auto& translated_cores = plan.fabric_link_worker_translated_cores[chip_index];
        fabric_link_workers.assign(num_link_workers, {});
        translated_cores.assign(num_link_workers, {});
        for (uint32_t i = 0; i < num_link_workers; ++i) {
            fabric_link_workers[i].core = reader.get_core();
            translated_cores[i] = reader.get_core();
            fabric_link_workers[i].has_fabric_connection = reader.get() != 0;
            fabric_link_workers[i].fabric_link_index = reader.get();
            link_worker_cores_of_chip[chip_index].insert(
                {fabric_link_workers[i].core.x, fabric_link_workers[i].core.y});
        }
    }
    // Local copy cores: the first free ones in local_copy_core_order. Free on every chip, past the link workers of any
    // chip, so one program serves all of them (a link worker core of one chip idles on the others); else free on
    // each chip, one program per chip.
    auto pick_local_copy_cores = [&](const std::set<std::pair<size_t, size_t>>& taken) {
        std::vector<tt::tt_metal::CoreCoord> cores;
        cores.reserve(num_local_copy_cores);
        for (const auto& core : local_copy_core_order) {
            if (cores.size() < num_local_copy_cores && !taken.contains({core.x, core.y})) {
                cores.push_back(core);
            }
        }
        return cores;
    };
    std::set<std::pair<size_t, size_t>> link_worker_cores_of_any_chip;
    for (const auto& taken : link_worker_cores_of_chip) {
        link_worker_cores_of_any_chip.insert(taken.begin(), taken.end());
    }
    const auto shared_local_copy_cores = pick_local_copy_cores(link_worker_cores_of_any_chip);
    plan.one_program_per_range = shared_local_copy_cores.size() == num_local_copy_cores;
    for (uint32_t chip_index = 0; chip_index < num_chips; ++chip_index) {
        plan.local_copy_cores[chip_index] = plan.one_program_per_range
                                                ? shared_local_copy_cores
                                                : pick_local_copy_cores(link_worker_cores_of_chip[chip_index]);
        TT_FATAL(
            plan.local_copy_cores[chip_index].size() == num_local_copy_cores,
            "high_bw_all_gather: the core grid {} has too few cores",
            allowed_core_ranges);
    }
    return plan;
}

// Outer slices and pages per outer slice of the chip shard (see kernels/fabric/fabric_all_gather_chunk_walk.hpp).
ChipShardPageGeometry derive_shard_page_geometry(
    const HighBwAllGatherParams& args, const HighBwAllGatherInputs& tensor_args, bool selected_batch) {
    const auto& input = tensor_args.input_tensor;
    const auto& shape = input.padded_shape();
    const int32_t tensor_rank = static_cast<int32_t>(shape.rank());
    const int32_t dim = args.dim;
    const bool tile = input.layout() == Layout::TILE;
    const auto tile_spec = tile ? input.tensor_spec().tile() : tt::tt_metal::Tile();
    // the length of dim i, counted in pages
    auto length_in_pages = [&](int32_t i) -> uint32_t {
        const uint32_t dim_length = (i == 0 && selected_batch) ? 1u : shape[i];
        if (tile && i == tensor_rank - 1) {
            return dim_length / tile_spec.get_width();
        }
        if (tile && i == tensor_rank - 2) {
            return dim_length / tile_spec.get_height();
        }
        if (!tile && i == tensor_rank - 1) {
            return 1;
        }
        return dim_length;
    };
    ChipShardPageGeometry geometry;
    geometry.num_outer_slices = 1;
    for (int32_t i = 0; i < dim; ++i) {
        geometry.num_outer_slices *= length_in_pages(i);
    }
    geometry.pages_per_outer_slice = 1;
    for (int32_t i = dim; i < tensor_rank; ++i) {
        geometry.pages_per_outer_slice *= length_in_pages(i);
    }
    const uint32_t num_pages = input.mesh_buffer().num_pages();
    geometry.pages_per_cache_slot = selected_batch ? num_pages / shape[0] : num_pages;
    TT_FATAL(
        geometry.num_outer_slices * geometry.pages_per_outer_slice == geometry.pages_per_cache_slot,
        "high_bw_all_gather: page geometry {} x {} does not cover the {} pages of a cache slot (shape {}, dim {})",
        geometry.num_outer_slices,
        geometry.pages_per_outer_slice,
        geometry.pages_per_cache_slot,
        shape,
        dim);
    geometry.local_gather_dim_length = shape[dim];
    geometry.gather_dim_elements_per_page = tile && dim == tensor_rank - 1
                                                ? tile_spec.get_width()
                                                : (tile && dim == tensor_rank - 2 ? tile_spec.get_height() : 1);
    geometry.num_ranks = args.num_devices;
    const uint32_t output_local_length = tensor_args.window_metadata
                                             ? geometry.local_gather_dim_length
                                             : tensor_args.output_tensor.padded_shape()[dim] / args.num_devices;
    TT_FATAL(
        output_local_length % geometry.gather_dim_elements_per_page == 0 &&
            (uint64_t{output_local_length} * geometry.pages_per_outer_slice) % geometry.local_gather_dim_length == 0,
        "high_bw_all_gather: a rank's {} output rows along dim {} must be whole pages",
        output_local_length,
        dim);
    geometry.output_pages_per_outer_slice = static_cast<uint32_t>(
        uint64_t{output_local_length} * geometry.pages_per_outer_slice / geometry.local_gather_dim_length);
    if (tensor_args.has_gathered_prefix_metadata()) {
        const uint32_t full_gathered_length = shape[dim] * args.num_devices;
        TT_FATAL(
            full_gathered_length % args.gathered_slab_global == 0,
            "high_bw_all_gather: gathered_slab_global {} must divide the full gathered length {}",
            args.gathered_slab_global,
            full_gathered_length);
        TT_FATAL(
            (args.gathered_slab_global / args.num_devices) % geometry.gather_dim_elements_per_page == 0,
            "high_bw_all_gather: the per-chip KV slab {} must be a multiple of the {} elements a page spans along dim "
            "{}",
            args.gathered_slab_global / args.num_devices,
            geometry.gather_dim_elements_per_page,
            dim);
        const uint32_t num_kv_slabs = full_gathered_length / args.gathered_slab_global;
        TT_FATAL(
            geometry.pages_per_outer_slice % num_kv_slabs == 0,
            "high_bw_all_gather: {} pages per outer slice do not split into {} KV slabs",
            geometry.pages_per_outer_slice,
            num_kv_slabs);
        geometry.pages_per_kv_slab = geometry.pages_per_outer_slice / num_kv_slabs;
    }
    return geometry;
}

uint32_t host_valid_pages_per_outer_slice(const HighBwAllGatherParams& args, const ChipShardPageGeometry& geometry) {
    if (!args.gathered_dim_size.has_value()) {
        return geometry.pages_per_outer_slice;
    }
    const uint64_t valid_local_length = *args.gathered_dim_size / args.num_devices;
    TT_FATAL(
        valid_local_length % geometry.gather_dim_elements_per_page == 0,
        "high_bw_all_gather: the valid length {} per chip must be a multiple of the {} elements a page spans (tile "
        "alignment)",
        valid_local_length,
        geometry.gather_dim_elements_per_page);
    const uint64_t pages = valid_local_length * geometry.pages_per_outer_slice;
    TT_FATAL(
        pages % geometry.local_gather_dim_length == 0,
        "high_bw_all_gather: gathered_dim_size {} does not cover whole pages",
        *args.gathered_dim_size);
    return static_cast<uint32_t>(pages / geometry.local_gather_dim_length);
}

uint32_t host_cache_slot_first_page(const HighBwAllGatherParams& args, const ChipShardPageGeometry& geometry) {
    return args.input_batch_index.value_or(0) * geometry.pages_per_cache_slot;
}

// Common args of the readers and local copy writers (first) and of the senders (second); the same for every program
// of the mesh workload. Each kernel's own args come first, then the chip shard geometry block (read by
// read_chip_shard_geometry in kernels/fabric/fabric_all_gather_common.hpp): reader [0] input [1] output [2]
// shards-arrived counter [3] cache slot tensor [4] layers per user [5] layer [6] cache slot first page (host) [7] pages
// per cache slot, geometry at 8; sender [0] output [1] shards-arrived counter [2] downstream-started counter, geometry
// at 3.
std::pair<std::vector<uint32_t>, std::vector<uint32_t>> common_args(
    const HighBwAllGatherParams& args,
    const HighBwAllGatherInputs& tensor_args,
    const Tensor& output,
    const ChipShardPageGeometry& geometry,
    uint32_t shards_arrived_counter_address,
    uint32_t downstream_started_counter_address) {
    std::vector<uint32_t> reader{
        tensor_args.input_tensor.mesh_buffer().address(),
        output.mesh_buffer().address(),
        shards_arrived_counter_address,
        tensor_args.has_batch_index_metadata() ? tensor_args.input_batch_index_tensor->mesh_buffer().address() : 0u,
        args.batch_slot_num_layers,
        args.batch_slot_layer_idx,
        host_cache_slot_first_page(args, geometry),
        geometry.pages_per_cache_slot};
    std::vector<uint32_t> sender{
        output.mesh_buffer().address(), shards_arrived_counter_address, downstream_started_counter_address};
    // the chip shard geometry: [0] prefix tensor address [1] valid pages per outer slice (host) [2] outer slices [3]
    // pages per outer slice [4] ranks [5] KV slab [6] full gathered length [7] pages per KV slab [8] output pages per
    // outer slice
    const std::array<uint32_t, 9> geometry_block{
        tensor_args.has_gathered_prefix_metadata() ? tensor_args.gathered_prefix_tensor->mesh_buffer().address() : 0u,
        host_valid_pages_per_outer_slice(args, geometry),
        geometry.num_outer_slices,
        geometry.pages_per_outer_slice,
        geometry.num_ranks,
        args.gathered_slab_global,
        tensor_args.input_tensor.padded_shape()[args.dim] * args.num_devices,
        geometry.pages_per_kv_slab,
        geometry.output_pages_per_outer_slice};
    reader.insert(reader.end(), geometry_block.begin(), geometry_block.end());
    sender.insert(sender.end(), geometry_block.begin(), geometry_block.end());
    if (tensor_args.window_metadata) {
        reader.push_back(tensor_args.window_metadata->mesh_buffer().address());
        sender.push_back(tensor_args.window_metadata->mesh_buffer().address());
        const uint32_t slots = output.logical_shape()[2] / 5248;
        reader.push_back(slots);
        sender.push_back(slots);
        reader.push_back(tensor_args.window_indices ? tensor_args.window_indices->mesh_buffer().address() : 0);
    }
    return {std::move(reader), std::move(sender)};
}

CoreRangeSet resolve_fabric_worker_cores(MeshDevice* mesh_device, const HighBwAllGatherParams& args) {
    TT_FATAL(
        mesh_device->get_active_sub_device_manager_id() == args.subdevice_manager_id,
        "high_bw_all_gather active subdevice manager changed from {} to {} during operation dispatch",
        args.subdevice_manager_id,
        mesh_device->get_active_sub_device_manager_id());
    const auto subdevice_id = args.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto subdevice_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice_id);
    TT_FATAL(
        subdevice_cores.contains(args.resolved_worker_core_grid),
        "high_bw_all_gather resolved worker grid {} must be fully contained in TENSIX subdevice {} cores {}",
        args.resolved_worker_core_grid,
        subdevice_id,
        subdevice_cores);
    return args.resolved_worker_core_grid;
}

void validate_semaphore_core_coverage(
    const tt::tt_metal::GlobalSemaphore& semaphore, const CoreRangeSet& required_cores, const char* name) {
    const auto attributes = semaphore.attribute_values();
    const auto& cores = std::get<0>(attributes);
    TT_FATAL(
        cores.contains(required_cores),
        "high_bw_all_gather {} cores {} must cover all of the op's cores {}",
        name,
        cores,
        required_cores);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE

using namespace CMAKE_UNIQUE_NAMESPACE;

HighBwAllGatherFabricFactory::cached_mesh_workload_t HighBwAllGatherFabricFactory::create_mesh_workload(
    const HighBwAllGatherParams& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const HighBwAllGatherInputs& tensor_args,
    Tensor& output_tensor) {
    const auto& input = tensor_args.input_tensor;
    auto* mesh_device = input.device();
    const auto subdevice_id = args.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto available_cores = resolve_fabric_worker_cores(mesh_device, args);

    const bool input_interleaved = input.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED;
    const GatherPlan plan = build_gather_plan(args, input, mesh_device, available_cores, input_interleaved);
    const bool selected_batch = args.input_batch_index.has_value() || tensor_args.has_batch_index_metadata();
    const auto chip_shard_geometry = derive_shard_page_geometry(args, tensor_args, selected_batch);

    // Shards-arrived counter (data_valid_semaphore) and downstream-started counter (ready_semaphore, the fence), at one
    // address on every core of every chip.
    const auto counter_buffer_type = ttnn::ccl::prefer_l1_small_buffer_type(*mesh_device);
    const bool external_counters = args.ready_semaphore.has_value();
    if (!external_counters) {
        ttnn::ccl::warn_if_semaphores_fall_back_to_l1(counter_buffer_type);
    }
    auto downstream_started_counter = external_counters ? *args.ready_semaphore
                                                        : ttnn::global_semaphore::create_global_semaphore(
                                                              mesh_device, available_cores, 0, counter_buffer_type);
    auto shards_arrived_counter = external_counters ? *args.data_valid_semaphore
                                                    : ttnn::global_semaphore::create_global_semaphore(
                                                          mesh_device, available_cores, 0, counter_buffer_type);
    if (external_counters) {
        for (const auto& chip_fabric_link_workers : plan.fabric_link_workers) {
            std::vector<tt::tt_metal::CoreCoord> cores;
            cores.reserve(chip_fabric_link_workers.size());
            for (const auto& fabric_link_worker : chip_fabric_link_workers) {
                cores.push_back(fabric_link_worker.core);
            }
            const CoreRangeSet core_set(cores);
            validate_semaphore_core_coverage(downstream_started_counter, core_set, "ready_semaphore");
            validate_semaphore_core_coverage(shards_arrived_counter, core_set, "data_valid_semaphore");
        }
    } else {
        // every chip's counters must be zero before any chip's first call can increment a neighbour's
        ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};
        tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);
    }

    const uint32_t page_bytes = input.mesh_buffer().aligned_page_size();
    const uint32_t fabric_payload_bytes = static_cast<uint32_t>(args.packet_size);
    const uint32_t num_dram_banks = mesh_device->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    // a page larger than the payload is a chunk of its own, sent as several packets
    uint32_t pages_per_fabric_chunk = std::max<uint32_t>(1, fabric_payload_bytes / page_bytes);
    if (tensor_args.window_metadata) {
        // Select a bank run that tiles both the 160-row shard and the 5248-row circular destination.
        // At 6208 bytes with eight banks the six-page payload admits a four-page contiguous run.
        while (pages_per_fabric_chunk > 1) {
            const uint32_t block_rows = num_dram_banks * pages_per_fabric_chunk;
            if (160 % block_rows == 0 && 5248 % block_rows == 0) {
                break;
            }
            --pages_per_fabric_chunk;
        }
    }
    const uint32_t fabric_chunk_bytes = pages_per_fabric_chunk * page_bytes;
    const uint32_t chunks_per_cb_batch = std::max<uint32_t>(
        1, std::min<uint32_t>(kMaxChunksPerCbBatch, kFabricChunkCbBudgetBytes / (2 * fabric_chunk_bytes)));
    const uint32_t L = plan.num_links;
    // the link workers of one (ring, link) own chunk numbers ring * L + link, + num_rings * L, ... in each direction
    const uint32_t owned_chunk_stride = plan.num_rings * L;
    const auto data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const bool cache_slot_from_metadata = tensor_args.has_batch_index_metadata();
    const bool valid_prefix_from_metadata = tensor_args.has_gathered_prefix_metadata();

    // Compile-time args, see the kernels. Absent metadata tensors pass the output's accessor as a placeholder.
    const Tensor& batch_index_tensor = cache_slot_from_metadata ? *tensor_args.input_batch_index_tensor : output_tensor;
    std::map<std::string, std::string> window_defines;
    if (tensor_args.window_metadata) {
        window_defines.emplace("FLASH_WINDOW_LANDING", "1");
        if (tensor_args.window_indices) {
            window_defines.emplace("FLASH_WINDOW_INDICES", "1");
        }
    }
    const Tensor& prefix_tensor = tensor_args.window_metadata  ? *tensor_args.window_metadata
                                  : valid_prefix_from_metadata ? *tensor_args.gathered_prefix_tensor
                                                               : output_tensor;
    auto append_accessor = [](std::vector<uint32_t>& compile_args, const Tensor& tensor) {
        tt::tt_metal::TensorAccessorArgs(tensor.mesh_tensor()).append_to(compile_args);
    };
    auto reader_config = [&]() {
        std::vector<uint32_t> compile_args{
            kFabricChunkCbIndex,
            kReaderMetadataCbIndex,
            page_bytes,
            pages_per_fabric_chunk,
            num_dram_banks,
            chunks_per_cb_batch,
            cache_slot_from_metadata ? 1u : 0u,
            valid_prefix_from_metadata ? 1u : 0u,
            input_interleaved ? 1u : 0u};
        append_accessor(compile_args, input);
        append_accessor(compile_args, output_tensor);
        append_accessor(compile_args, batch_index_tensor);
        append_accessor(compile_args, prefix_tensor);
        return tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt::tt_metal::NOC::RISCV_0_default,
            .compile_args = compile_args,
            .defines = window_defines};
    };
    std::vector<uint32_t> sender_compile_args{
        kFabricChunkCbIndex,
        kWriterMetadataCbIndex,
        page_bytes,
        pages_per_fabric_chunk,
        num_dram_banks,
        chunks_per_cb_batch,
        valid_prefix_from_metadata ? 1u : 0u,
        fabric_payload_bytes};
    append_accessor(sender_compile_args, output_tensor);
    append_accessor(sender_compile_args, prefix_tensor);
    const auto sender_config = tt::tt_metal::DataMovementConfig{
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
        .noc = tt::tt_metal::NOC::RISCV_1_default,
        .compile_args = sender_compile_args,
        .defines = window_defines};
    auto local_copy_writer_config = [&]() {
        std::vector<uint32_t> compile_args{
            kFabricChunkCbIndex,
            kWriterMetadataCbIndex,
            page_bytes,
            pages_per_fabric_chunk,
            num_dram_banks,
            chunks_per_cb_batch,
            valid_prefix_from_metadata ? 1u : 0u};
        append_accessor(compile_args, output_tensor);
        append_accessor(compile_args, prefix_tensor);
        if (tensor_args.window_indices) {
            append_accessor(compile_args, *tensor_args.window_indices);
        }
        return tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::RISCV_1_default,
            .compile_args = compile_args,
            .defines = window_defines};
    };

    // the same for every program: one geometry and one pair of counters (global semaphores) for the whole mesh
    const auto [reader_common, writer_common] = common_args(
        args,
        tensor_args,
        output_tensor,
        chip_shard_geometry,
        shards_arrived_counter.address(),
        downstream_started_counter.address());
    // 1D fabric routes by hop count (always one), 2D by destination chip
    const bool is_2d = tt::tt_fabric::is_2d_fabric_config(args.fabric_config);

    // One program serves every chip of a coordinate range (plan.one_program_per_range, where the mesh supports
    // per-device runtime args on that range): the per-core args, which differ from chip to chip, are per-device
    // runtime args (distributed::SetRuntimeArgsPerDevice). Otherwise one program per chip, with its own runtime args.
    std::vector<ttnn::MeshCoordinateRange> program_ranges;
    program_ranges.reserve(tensor_coords.coords().size());
    for (const auto& range : tensor_coords.ranges()) {
        if (plan.one_program_per_range &&
            tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(*mesh_device, range)) {
            program_ranges.push_back(range);
        } else {
            for (const auto& chip : range) {
                program_ranges.emplace_back(chip);
            }
        }
    }

    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, shared_variables_t> shared_variables;
    for (const auto& program_range : program_ranges) {
        tt::tt_metal::Program program = tt::tt_metal::CreateProgram(*mesh_device);
        // the link worker cores of any chip of the range (sorted), and the local copy cores (the same on every chip)
        std::set<tt::tt_metal::CoreCoord> link_worker_core_set;
        for (const auto& chip : program_range) {
            for (const auto& fabric_link_worker : plan.fabric_link_workers[plan.linear_chip_index(chip)]) {
                link_worker_core_set.insert(fabric_link_worker.core);
            }
        }
        const std::vector<tt::tt_metal::CoreCoord> link_worker_cores(
            link_worker_core_set.begin(), link_worker_core_set.end());
        const auto& local_copy_cores = plan.local_copy_cores[plan.linear_chip_index(program_range.start_coord())];
        std::vector<tt::tt_metal::CoreCoord> all_cores = link_worker_cores;
        all_cores.insert(all_cores.end(), local_copy_cores.begin(), local_copy_cores.end());
        const auto fabric_link_worker_core_set = CoreRangeSet(link_worker_cores);
        const auto local_copy_core_set = CoreRangeSet(local_copy_cores);
        const auto all_core_set = CoreRangeSet(all_cores);

        tt::tt_metal::CreateCircularBuffer(
            program,
            all_core_set,
            tt::tt_metal::CircularBufferConfig(
                2 * chunks_per_cb_batch * fabric_chunk_bytes, {{kFabricChunkCbIndex, data_format}})
                .set_page_size(kFabricChunkCbIndex, page_bytes));
        for (const uint32_t metadata_cb : {kReaderMetadataCbIndex, kWriterMetadataCbIndex}) {
            const uint32_t metadata_bytes = tensor_args.window_indices ? 512 : kMetadataCbBytes;
            tt::tt_metal::CreateCircularBuffer(
                program,
                all_core_set,
                tt::tt_metal::CircularBufferConfig(metadata_bytes, {{metadata_cb, tt::DataFormat::UInt32}})
                    .set_page_size(metadata_cb, metadata_bytes));
        }

        // the fabric connection's teardown and buffer index semaphores (append_fabric_connection_rt_args), on every
        // link worker core: the same ids whichever chip's link worker it is
        const uint32_t fabric_teardown_semaphore =
            tt::tt_metal::CreateSemaphore(program, fabric_link_worker_core_set, 0);
        const uint32_t fabric_buffer_index_semaphore =
            tt::tt_metal::CreateSemaphore(program, fabric_link_worker_core_set, 0);
        // Per-core args of every chip of the range: [chip][core] -> reader's, sender's / local copy writer's. A link
        // worker core of another chip idles on this one (no outgoing shards, nothing to signal or wait for). This
        // relies on the kernels doing nothing for such args: the sender opens no fabric connection without outgoing
        // shards or a started signal, and consumes no shards-arrived count when none are expected
        // (kernels/fabric/fabric_all_gather_sender.cpp); the reader's outgoing-shard loop is empty.
        using CoreArgs = std::map<tt::tt_metal::CoreCoord, std::vector<uint32_t>>;
        std::vector<std::pair<CoreArgs, CoreArgs>> chip_core_args;
        for (const auto& chip : program_range) {
            const uint32_t chip_index = plan.linear_chip_index(chip);
            const auto& fabric_link_workers = plan.fabric_link_workers[chip_index];
            auto& [reader_args_of_core, writer_args_of_core] = chip_core_args.emplace_back();
            for (const auto& core : link_worker_cores) {
                reader_args_of_core[core] = {0, 1, 0};
                writer_args_of_core[core] = {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
            for (uint32_t ring = 0; ring < plan.num_rings; ++ring) {
                const auto& on_ring = plan.chip_on_ring[chip_index][ring];
                for (uint32_t direction = 0; direction < 2; ++direction) {
                    const auto downstream = on_ring.neighbour(direction);
                    const auto upstream = on_ring.upstream(direction);
                    const auto& outgoing_shards = on_ring.outgoing_shards(direction);
                    const uint32_t shards_expected_from_upstream =
                        upstream ? plan.chip_on_ring[plan.linear_chip_index(*upstream)][ring]
                                       .outgoing_shards(direction)
                                       .size()
                                 : 0;
                    const bool signal_started_to_downstream =
                        signals_started_to_downstream(plan, chip_index, ring, direction);
                    // no local copy cores (non-interleaved input): one direction per ring writes the own shard
                    // (outgoing shard 0, whole), forward if it has any
                    const uint32_t local_write_direction =
                        on_ring.outgoing_shards(kForward).empty() ? 1u - kForward : kForward;
                    const bool write_own_shard_locally =
                        !input_interleaved && direction == local_write_direction && !outgoing_shards.empty();
                    if (write_own_shard_locally) {
                        TT_FATAL(
                            chunk_walk::outgoing_shard_chunk_half(outgoing_shards[0]) == chunk_walk::kWholeChipShard &&
                                chunk_walk::outgoing_shard_rank(outgoing_shards[0]) == plan.rank_of_chip[chip_index],
                            "high_bw_all_gather: outgoing shard 0 must be the whole own shard");
                    }
                    for (uint32_t link = 0; link < L; ++link) {
                        const auto& fabric_link_worker =
                            fabric_link_workers[fabric_link_worker_index(ring, direction, link, L)];
                        const uint32_t first_owned_chunk = ring * L + link;

                        auto& reader_args = reader_args_of_core[fabric_link_worker.core];
                        reader_args = {
                            first_owned_chunk, owned_chunk_stride, static_cast<uint32_t>(outgoing_shards.size())};
                        reader_args.insert(reader_args.end(), outgoing_shards.begin(), outgoing_shards.end());

                        // the started signal goes to the downstream's link worker that sends back into this chip;
                        // data and shards-arrived increments go to the downstream's link worker of the same direction
                        tt::tt_metal::CoreCoord started_signal_target{0, 0}, downstream_worker{0, 0};
                        tt::tt_fabric::FabricNodeId downstream_node = mesh_device->get_fabric_node_id(chip);
                        if (downstream) {
                            const auto& downstream_workers =
                                plan.fabric_link_worker_translated_cores[plan.linear_chip_index(*downstream)];
                            started_signal_target =
                                downstream_workers[fabric_link_worker_index(ring, 1 - direction, link, L)];
                            downstream_worker = downstream_workers[fabric_link_worker_index(ring, direction, link, L)];
                            downstream_node = mesh_device->get_fabric_node_id(*downstream);
                        }
                        auto& sender_args = writer_args_of_core[fabric_link_worker.core];
                        sender_args = {
                            first_owned_chunk,
                            owned_chunk_stride,
                            (signal_started_to_downstream ? 1u : 0u) | (write_own_shard_locally ? 2u : 0u),
                            static_cast<uint32_t>(started_signal_target.x),
                            static_cast<uint32_t>(started_signal_target.y),
                            static_cast<uint32_t>(downstream_worker.x),
                            static_cast<uint32_t>(downstream_worker.y),
                            static_cast<uint32_t>(*downstream_node.mesh_id),
                            is_2d ? downstream_node.chip_id : 1u,
                            shards_expected_from_upstream,
                            static_cast<uint32_t>(outgoing_shards.size())};
                        sender_args.insert(sender_args.end(), outgoing_shards.begin(), outgoing_shards.end());
                        if (fabric_link_worker.has_fabric_connection) {
                            // [Ethernet channel, teardown semaphore, buffer index semaphore]: the channel is this
                            // chip's; the semaphores are the program's own, created above on every link worker core
                            tt::tt_metal::Program scratch_program = tt::tt_metal::CreateProgram(*mesh_device);
                            std::vector<uint32_t> connection_args;
                            tt::tt_fabric::append_fabric_connection_rt_args(
                                *mesh_device,
                                mesh_device->get_fabric_node_id(chip),
                                mesh_device->get_fabric_node_id(*downstream),
                                fabric_link_worker.fabric_link_index,
                                scratch_program,
                                fabric_link_worker.core,
                                connection_args);
                            TT_FATAL(
                                connection_args.size() == 3,
                                "high_bw_all_gather: expected a 3-word worker fabric connection, got {} words",
                                connection_args.size());
                            sender_args.insert(
                                sender_args.end(),
                                {connection_args[0], fabric_teardown_semaphore, fabric_buffer_index_semaphore});
                        }
                    }
                }
            }
            // Local copy core c of n (interleaved input) owns chunk numbers c, c + n, ... of this chip's shard.
            const uint32_t rank = plan.rank_of_chip[chip_index];
            const uint32_t num_local_copy_cores = local_copy_cores.size();
            for (uint32_t c = 0; c < num_local_copy_cores; ++c) {
                reader_args_of_core[local_copy_cores[c]] = {
                    c, num_local_copy_cores, 1, chunk_walk::make_outgoing_shard(rank, chunk_walk::kWholeChipShard)};
                writer_args_of_core[local_copy_cores[c]] = {c, num_local_copy_cores, rank};
            }
        }

        const std::string dir(kKernelDir);
        const auto fabric_link_worker_reader_id = tt::tt_metal::CreateKernel(
            program, dir + "fabric_all_gather_reader.cpp", fabric_link_worker_core_set, reader_config());
        const auto fabric_link_worker_sender_id = tt::tt_metal::CreateKernel(
            program, dir + "fabric_all_gather_sender.cpp", fabric_link_worker_core_set, sender_config);
        const bool has_local_copy_cores = !local_copy_cores.empty();
        tt::tt_metal::KernelHandle local_copy_core_reader_id{}, local_copy_core_writer_id{};
        if (has_local_copy_cores) {
            local_copy_core_reader_id = tt::tt_metal::CreateKernel(
                program, dir + "fabric_all_gather_reader.cpp", local_copy_core_set, reader_config());
            local_copy_core_writer_id = tt::tt_metal::CreateKernel(
                program, dir + "fabric_all_gather_copy_writer.cpp", local_copy_core_set, local_copy_writer_config());
        }
        tt::tt_metal::SetCommonRuntimeArgs(program, fabric_link_worker_reader_id, reader_common);
        tt::tt_metal::SetCommonRuntimeArgs(program, fabric_link_worker_sender_id, writer_common);
        if (has_local_copy_cores) {
            tt::tt_metal::SetCommonRuntimeArgs(program, local_copy_core_reader_id, reader_common);
            tt::tt_metal::SetCommonRuntimeArgs(program, local_copy_core_writer_id, reader_common);
        }

        // Per core and kernel: the program's own args are the first chip's (padded to the longest of any chip); with
        // several chips, every chip's args become per-device runtime args over the whole slot.
        struct CoreKernelArgs {
            tt::tt_metal::CoreCoord core;
            tt::tt_metal::KernelHandle kernel;
            uint32_t num_words;
            bool reader;
        };
        std::vector<CoreKernelArgs> slots;
        slots.reserve(2 * all_cores.size());
        for (const auto& core : all_cores) {
            const bool link_worker = link_worker_core_set.contains(core);
            for (const bool reader : {true, false}) {
                uint32_t num_words = 0;
                for (const auto& [reader_args_of_core, writer_args_of_core] : chip_core_args) {
                    const auto& args = (reader ? reader_args_of_core : writer_args_of_core).at(core);
                    num_words = std::max<uint32_t>(num_words, args.size());
                }
                const auto kernel = reader ? (link_worker ? fabric_link_worker_reader_id : local_copy_core_reader_id)
                                           : (link_worker ? fabric_link_worker_sender_id : local_copy_core_writer_id);
                const auto& [first_reader_args, first_writer_args] = chip_core_args.front();
                auto own = (reader ? first_reader_args : first_writer_args).at(core);
                own.resize(num_words, 0);
                tt::tt_metal::SetRuntimeArgs(program, kernel, core, own);
                slots.push_back({core, kernel, num_words, reader});
            }
        }

        workload.add_program(program_range, std::move(program));
        if (chip_core_args.size() > 1) {
            std::vector<uint32_t> values;
            for (const auto& slot : slots) {
                values.assign(chip_core_args.size() * slot.num_words, 0);
                for (size_t chip = 0; chip < chip_core_args.size(); ++chip) {
                    const auto& [reader_args_of_core, writer_args_of_core] = chip_core_args[chip];
                    const auto& args = (slot.reader ? reader_args_of_core : writer_args_of_core).at(slot.core);
                    std::copy(args.begin(), args.end(), values.begin() + chip * slot.num_words);
                }
                tt::tt_metal::distributed::SetRuntimeArgsPerDevice(
                    workload, program_range, slot.kernel, slot.core, 0, slot.num_words, values);
            }
        }
        shared_variables.emplace(
            program_range,
            shared_variables_t{
                .fabric_link_worker_reader_kernel_id = fabric_link_worker_reader_id,
                .fabric_link_worker_sender_kernel_id = fabric_link_worker_sender_id,
                .local_copy_core_reader_kernel_id = local_copy_core_reader_id,
                .local_copy_core_writer_kernel_id = local_copy_core_writer_id,
                .has_local_copy_cores = has_local_copy_cores,
                .downstream_started_counter = downstream_started_counter,
                .shards_arrived_counter = shards_arrived_counter,
                .fabric_link_worker_cores = fabric_link_worker_core_set,
                .chip_shard_geometry = chip_shard_geometry});
    }
    return cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

void HighBwAllGatherFabricFactory::override_runtime_arguments(
    cached_mesh_workload_t& cached_workload,
    const HighBwAllGatherParams& args,
    const HighBwAllGatherInputs& tensor_args,
    Tensor& output_tensor) {
    // Only the common args change between calls (addresses, cache slot, valid length), and they are the same for every
    // program: every program's shared state holds the same geometry and counters (the call's external semaphores, if
    // any, replace them below in every program alike). So they are built once.
    auto& any_shared = cached_workload.shared_variables.begin()->second;
    const bool external_counters = args.ready_semaphore.has_value();
    const auto [reader_common, writer_common] = common_args(
        args,
        tensor_args,
        output_tensor,
        any_shared.chip_shard_geometry,
        external_counters ? args.data_valid_semaphore->address() : any_shared.shards_arrived_counter.address(),
        external_counters ? args.ready_semaphore->address() : any_shared.downstream_started_counter.address());
    // Every program gets the same common args, and a completed update writes them to all of them, so one record (on the
    // first program's shared state) stands for the workload. In steady state the addresses, slot, length and counters
    // repeat, and nothing needs rewriting. The counter addresses are part of the args, so a match also means no
    // external-semaphore swap is pending.
    if (any_shared.applied_reader_common == reader_common && any_shared.applied_writer_common == writer_common) {
        return;
    }
    const auto swaps_counters = [&](const shared_variables_t& shared) {
        return external_counters && (shared.downstream_started_counter.address() != args.ready_semaphore->address() ||
                                     shared.shards_arrived_counter.address() != args.data_valid_semaphore->address());
    };
    // Validate every program before patching any: a failed check then leaves the workload and the record as they were.
    for (const auto& [coordinate_range, shared] : cached_workload.shared_variables) {
        if (swaps_counters(shared)) {
            validate_semaphore_core_coverage(*args.ready_semaphore, shared.fabric_link_worker_cores, "ready_semaphore");
            validate_semaphore_core_coverage(
                *args.data_valid_semaphore, shared.fabric_link_worker_cores, "data_valid_semaphore");
        }
    }
    for (auto& [coordinate_range, program] : cached_workload.workload.get_programs()) {
        auto& shared = cached_workload.shared_variables.at(coordinate_range);
        if (swaps_counters(shared)) {
            shared.downstream_started_counter = *args.ready_semaphore;
            shared.shards_arrived_counter = *args.data_valid_semaphore;
        }
        auto patch_common_args = [&](tt::tt_metal::KernelHandle kernel, const std::vector<uint32_t>& values) {
            auto& common = GetCommonRuntimeArgs(program, kernel);
            for (size_t i = 0; i < values.size(); ++i) {
                common[i] = values[i];
            }
        };
        patch_common_args(shared.fabric_link_worker_reader_kernel_id, reader_common);
        patch_common_args(shared.fabric_link_worker_sender_kernel_id, writer_common);
        if (shared.has_local_copy_cores) {
            patch_common_args(shared.local_copy_core_reader_kernel_id, reader_common);
            patch_common_args(shared.local_copy_core_writer_kernel_id, reader_common);
        }
    }
    any_shared.applied_reader_common = reader_common;
    any_shared.applied_writer_common = writer_common;
}

}  // namespace ttnn::operations::experimental::high_bw_all_gather

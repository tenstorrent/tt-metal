// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <optional>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <hwloc.h>
#include <unistd.h>

#include <cxxopts.hpp>
#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_metal/fabric/physical_system_descriptor.hpp"
#include "tt_metal/fabric/topology_mapper_utils.hpp"
#include "tt_metal/fabric/physical_system_discovery.hpp"
#include <tt-metalium/experimental/fabric/mesh_graph_descriptor.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include "tt_metal/fabric/physical_grouping_descriptor.hpp"
#include "tt_metal/fabric/physical_descriptor_builder.hpp"
#include <yaml-cpp/yaml.h>
#include "tt_metal/fabric/fabric_host_utils.hpp"
#include "tt_metal/impl/context/metal_context.hpp"
#include <llrt/tt_cluster.hpp>

#include "generate_rank_bindings_helpers.hpp"
#include <factory_system_descriptor/utils.hpp>

#ifdef OPEN_MPI
#include <mpi.h>
#endif

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental::tt_fabric;
using namespace tt::tt_fabric;

namespace {
struct TopologyMappingParts {
    std::vector<TopologyMappingResult> parts;
};

// OpenMPI rankfile `slot` counts per physical host. After merging several MGD extracts, each extract used its own
// per-host counter; reassign slots in global MPI rank order so consecutive global ranks on the same host get
// slot 0,1,2,...
void assign_rankfile_slots_in_global_mpi_order(std::vector<RankBindingConfig>& bindings) {
    if (bindings.empty()) {
        return;
    }
    std::sort(bindings.begin(), bindings.end(), [](const RankBindingConfig& a, const RankBindingConfig& b) {
        return a.rank < b.rank;
    });
    std::map<std::string, int> next_slot_for_host;
    for (RankBindingConfig& b : bindings) {
        b.slot = next_slot_for_host[b.hostname]++;
    }
}

// MGDs with a single mesh or with no inter-mesh (fabric) links do not define inter-mesh STRICT vs RELAXED in a
// meaningful way; skip them in the multi-MGD merge so a sibling MGD (e.g. two meshes + inter-mesh) sets
// the policy and other overlays follow that choice.
bool mesh_graph_includes_intermesh_links(const MeshGraph& g) {
    if (g.get_all_mesh_ids().size() <= 1) {
        return false;
    }
    return !g.get_requested_intermesh_connections().empty() || !g.get_requested_intermesh_ports().empty();
}
}  // namespace

/**
 * @brief Run Physical System Descriptor discovery via MPI
 *
 * This function:
 * 1. Gets the MetalContext instance (which should already be initialized)
 * 2. Runs physical discovery on all ranks using the distributed context
 * 3. Returns the PhysicalSystemDescriptor
 */
PhysicalSystemDescriptor run_psd_discovery() {
    auto& context = tt::tt_metal::MetalContext::instance();
    auto distributed_context = context.get_distributed_context_ptr();
    const auto& cluster = context.get_cluster();
    const auto& rtoptions = context.rtoptions();
    auto& driver_ref = const_cast<tt::umd::Cluster&>(*cluster.get_driver());

    return tt::tt_metal::run_physical_system_discovery(
        *driver_ref.get_cluster_description(), distributed_context, rtoptions.get_target_device());
}

/**
 * @brief Write one mock cluster descriptor per FSD host into `output_dir`/mock_cluster_desc.
 *
 * @return FSD host index -> descriptor path.
 */
std::map<int, std::string> write_offline_mock_cluster_descriptors(
    const std::string& fsd_path, const std::filesystem::path& output_dir) {
    const std::filesystem::path desc_dir = std::filesystem::absolute(output_dir / "mock_cluster_desc");
    const std::string written =
        tt::scaleout_tools::generate_cluster_descriptor_from_fsd(fsd_path, desc_dir.string(), "mock_cluster_desc");
    // A single-host FSD gets just the descriptor; a multi-host one gets a rank mapping.
    const YAML::Node mapping = YAML::LoadFile(written)["rank_to_cluster_mock_cluster_desc"];
    if (!mapping) {
        return {{0, written}};
    }
    std::map<int, std::string> rank_to_desc;
    for (const auto& entry : mapping) {
        rank_to_desc[entry.first.as<int>()] = entry.second.as<std::string>();
    }
    return rank_to_desc;
}

/**
 * @brief Build the shared MultiMeshSolutionEnumerator for single- and multi-solution mapping.
 *
 * Configures topology mapping (validation modes, MGD + galaxy-corner pinnings, mesh-rank bindings)
 * and constructs the enumerator once. Callers pull solutions with next(): the single-solution path
 * takes one value; --all-solutions keeps this enumerator and loops next() on the same session.
 */
MultiMeshSolutionEnumerator make_topology_mapping_enumerator(
    const PhysicalSystemDescriptor& psd,
    const PhysicalGroupingDescriptor* pgd,
    const std::vector<MeshGraphDescriptor>& mesh_graph_descriptors,
    const std::vector<std::filesystem::path>& mgd_paths_in_order,
    bool unique_shapes,
    int world_size) {
    if (mesh_graph_descriptors.size() != mgd_paths_in_order.size() || mesh_graph_descriptors.empty()) {
        throw std::invalid_argument(
            "make_topology_mapping_enumerator: mesh_graph_descriptors and mgd_paths_in_order size must match and be "
            "non-empty");
    }

    auto& metal_context = MetalContext::instance();
    const auto& cluster = metal_context.get_cluster();

    // MeshGraphs are for galaxy-corner pin shapes, inter-mesh policy, and fabric-node host ranks.
    // Logical adjacency and local->global MeshId remap are owned by the enumerator.
    std::vector<MeshGraph> mesh_graphs;
    mesh_graphs.reserve(mgd_paths_in_order.size());
    for (const auto& p : mgd_paths_in_order) {
        mesh_graphs.emplace_back(cluster, p.string());
    }

    TopologyMappingConfig config;
    config.strict_mode = true;
    config.disable_rank_bindings = false;

    // Keyed by address, matching the physical graph the solver is handed.
    for (const auto& [asic_id, desc] : psd.get_asic_descriptors()) {
        config.hostname_to_asics[desc.host_name].insert(desc.physical_node_id);
    }

    std::vector<MultiMeshMappingPart> parts(mesh_graph_descriptors.size());
    for (std::size_t mgi = 0; mgi < mesh_graph_descriptors.size(); ++mgi) {
        parts[mgi].mesh_graph_descriptor = &mesh_graph_descriptors[mgi];
        PinningsByMesh local_pins = mesh_graph_descriptors[mgi].get_pinnings();
        drop_inactive_revision_pinnings(local_pins, psd);
        if (cluster.is_ubb_galaxy()) {
            for (const auto& mesh_id : mesh_graphs[mgi].get_all_mesh_ids()) {
                const auto& mesh_shape = mesh_graphs[mgi].get_mesh_shape(mesh_id);
                const bool is_1d = mesh_shape[0] == 1 || mesh_shape[1] == 1;
                if (!is_1d && mesh_shape.mesh_size() % 32 == 0) {
                    auto corner_pins = get_galaxy_fixed_asic_position_pinnings_for_mesh(
                        mesh_id, mesh_shape, /*hard_pin_node_0=*/world_size == 1, /*nw_corner_only=*/false);
                    merge_pinnings_by_mesh(local_pins, corner_pins);
                }
            }
        }
        if (!local_pins.empty()) {
            parts[mgi].pinnings = std::move(local_pins);
        }
        for (const auto& mesh_id_local : mesh_graphs[mgi].get_all_mesh_ids()) {
            const auto& chip_ids = mesh_graphs[mgi].get_chip_ids(mesh_id_local);
            for (const auto& [coord, chip_id] : chip_ids) {
                FabricNodeId fabric_node_id(mesh_id_local, chip_id);
                auto mesh_host_rank = mesh_graphs[mgi].get_host_rank_for_chip(mesh_id_local, chip_id);
                if (mesh_host_rank.has_value()) {
                    parts[mgi].fabric_node_id_to_mesh_rank[mesh_id_local][fabric_node_id] = mesh_host_rank.value();
                }
            }
        }
    }

    log_info(tt::LogFabric, "Preparing topology mapping ({} MGD(s))...", mesh_graph_descriptors.size());
    for (const auto& mesh_graph : mesh_graphs) {
        if (!mesh_graph_includes_intermesh_links(mesh_graph)) {
            continue;
        }
        const bool relaxed = mesh_graph.is_inter_mesh_policy_relaxed();
        if (!config.inter_mesh_validation_mode.has_value()) {
            config.inter_mesh_validation_mode = relaxed ? ::tt::tt_fabric::ConnectionValidationMode::RELAXED
                                                        : ::tt::tt_fabric::ConnectionValidationMode::STRICT;
        } else {
            const bool existing_relaxed =
                config.inter_mesh_validation_mode.value() == ::tt::tt_fabric::ConnectionValidationMode::RELAXED;
            if (existing_relaxed != relaxed) {
                throw std::runtime_error(
                    "Multi-MGD: conflicting inter-mesh validation policy between MGDs (STRICT vs RELAXED).");
            }
        }
    }
    if (!config.inter_mesh_validation_mode.has_value()) {
        config.inter_mesh_validation_mode = ::tt::tt_fabric::ConnectionValidationMode::STRICT;
    }
    if (config.inter_mesh_validation_mode.value() == ::tt::tt_fabric::ConnectionValidationMode::RELAXED) {
        log_info(tt::LogFabric, "Inter-mesh validation mode: RELAXED");
    } else {
        log_info(tt::LogFabric, "Inter-mesh validation mode: STRICT");
    }

    log_info(tt::LogFabric, "Building topology mapping enumerator ({} MGD(s))...", mesh_graph_descriptors.size());
    if (pgd != nullptr) {
        return MultiMeshSolutionEnumerator(psd, *pgd, parts, config, unique_shapes);
    }
    return MultiMeshSolutionEnumerator(psd, parts, config, unique_shapes);
}

/**
 * @brief Run topology mapper to map logical meshes to physical ASICs
 *
 * @param mesh_graph_descriptors  Const reference to the caller's vector of loaded MGDs (the `std::vector`
 *                                is not copied—only a reference is passed). Must match `mgd_paths_in_order`
 *                                in length and order (one path per descriptor for `MeshGraph` host ranks).
 * @param mgd_paths_in_order      Const reference to paths parallel to `mesh_graph_descriptors`.
 *
 * @return One local-mesh-id mapping per input MGD. A failed mapping still returns one result
 *         per MGD (success=false, error_message, closest intra-mesh maps). Empty parts means
 *         the enumerator was not initialized.
 */
TopologyMappingParts run_topology_mapping(
    const PhysicalSystemDescriptor& psd,
    const PhysicalGroupingDescriptor* pgd,
    const std::vector<MeshGraphDescriptor>& mesh_graph_descriptors,
    const std::vector<std::filesystem::path>& mgd_paths_in_order,
    int world_size) {
    log_info(tt::LogFabric, "Running topology mapping with mesh graph rank bindings...");
    MultiMeshSolutionEnumerator enumerator = make_topology_mapping_enumerator(
        psd, pgd, mesh_graph_descriptors, mgd_paths_in_order, /*unique_shapes=*/false, world_size);
    TopologyMappingParts out;
    out.parts = enumerator.next();
    return out;
}

/**
 * @brief Extract rank bindings from topology mapping result with topology-aware splitting.
 *
 * Bindings are one row per (mesh_id, PSD hostname, mesh_host_rank), after sorting by PSD MPI rank
 * (physical host order), then mesh_id, mesh_host_rank, hostname.
 *
 * - **Multi-process Phase 1** (several MPI ranks / PSD hostnames): each distinct hostname usually owns
 *   ASICs for a single mesh_host_rank, so the per-hostname map has one entry — behavior matches the
 *   historical `(mesh_id, hostname)` grouping.
 * - **Single-process Phase 1** (`mpirun -np 1`, e.g. bare mock cluster YAML): every ASIC shares one
 *   PSD hostname; mesh_host_rank in the key splits logical mesh hosts so MGD `host_topology` still
 *   yields the correct number of Phase 2 MPI ranks.
 *
 * Assigns contiguous ranks 0..N-1 and per-hostname slot indices for the rankfile (`binding.rank` is sequential
 * within this output). `binding.mesh_host_rank` always reflects the MGD/MeshGraph value for `(local mesh id, chip)`.
 *
 * `mapping_result` already uses this MeshGraph's local MeshIds.
 *
 * `offline`: the PSD comes from the FSD and only the first host's descriptor is open, so other hosts' chips
 * may be unknown to the cluster. Every chip in a generated descriptor is its own MMIO device.
 */
std::vector<RankBindingConfig> extract_rank_bindings(
    const PhysicalSystemDescriptor& psd,
    const TopologyMappingResult& mapping_result,
    const MeshGraph& mesh_graph,
    bool offline) {
    struct AsicGrouping {
        std::vector<tt::tt_metal::experimental::PhysicalNodeId> physical_node_ids;
        std::vector<tt::ChipId> chip_ids;
        std::optional<MeshHostRankId> mesh_host_rank;
        uint32_t mpi_rank = 0;
    };

    // mesh_id -> hostname -> mesh_host_rank -> AsicGrouping
    std::map<int, std::map<std::string, std::map<int, AsicGrouping>>> mesh_host_asics;

    for (const auto& [fabric_node_id, physical_node_id] : mapping_result.fabric_node_to_physical) {
        const MeshId mesh_id_local = fabric_node_id.mesh_id;
        tt::ChipId chip_id_from_fabric_node = static_cast<tt::ChipId>(fabric_node_id.chip_id);

        std::optional<MeshHostRankId> mesh_host_rank =
            mesh_graph.get_host_rank_for_chip(mesh_id_local, chip_id_from_fabric_node);

        if (!mesh_host_rank.has_value()) {
            log_error(
                tt::LogFabric,
                "No mesh host rank found for mesh_id {} and chip_id {}",
                *mesh_id_local,
                chip_id_from_fabric_node);
            continue;
        }

        // Emit the hostname exactly as the descriptor spells it, not the canonical form carried in the
        // node id. The rankfile uses it to place the process, and the binding exports it as
        // TT_METAL_CLUSTER_ID so phase 2 discovery stamps the same cluster id phase 1 saw.
        const AsicID asic_id = psd.get_asic_id(physical_node_id);
        std::string hostname = psd.get_host_name_for_asic(asic_id);
        tt::ChipId chip_id = psd.get_umd_unique_id(asic_id);

        int mesh_id_int = static_cast<int>(*mesh_id_local);
        const int mesh_host_rank_int = static_cast<int>(*mesh_host_rank.value());
        auto& bucket = mesh_host_asics[mesh_id_int][hostname][mesh_host_rank_int];
        bucket.physical_node_ids.push_back(physical_node_id);
        bucket.chip_ids.push_back(chip_id);
        bucket.mesh_host_rank = mesh_host_rank;
        bucket.mpi_rank = psd.get_mpi_rank_for_asic(asic_id);
    }

    // Build flat list of (mesh_id, hostname, chip_ids, mesh_host_rank, psd_rank) for canonical ordering.
    // Order: mesh_id first (so sequential output rank i tracks mesh order, keeping MPI rank == mesh_id for
    // single-MGD), then mesh_host_rank, hostname, and PSD rank as a deterministic tiebreaker.
    using Entry = std::tuple<int, std::string, std::vector<tt::ChipId>, int, int>;
    std::vector<Entry> entries;
    for (const auto& [mesh_id, hostname_map] : mesh_host_asics) {
        for (const auto& [hostname, rank_map] : hostname_map) {
            for (const auto& [_, asic_data] : rank_map) {
                const auto& chip_ids = asic_data.chip_ids;
                const auto& mesh_host_rank = asic_data.mesh_host_rank;
                if (!mesh_host_rank.has_value()) {
                    continue;
                }
                const uint32_t psd_rank = asic_data.mpi_rank;
                entries.emplace_back(
                    mesh_id, hostname, chip_ids, static_cast<int>(*mesh_host_rank.value()), static_cast<int>(psd_rank));
            }
        }
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        // Primary: mesh_id ascending, so the sequential binding.rank aligns with mesh order (rank 0 from mesh id 0
        // first). This preserves main's single-MGD invariant that MPI world rank == mesh_id (needed for e.g. the
        // Blitz pipeline's rank_bindings / discovery alignment). PSD identity is not lost: it is stored separately
        // in binding.psd_mpi_rank below, so PSD rank only needs to be a deterministic tiebreaker here.
        if (std::get<0>(a) != std::get<0>(b)) {
            return std::get<0>(a) < std::get<0>(b);
        }
        if (std::get<3>(a) != std::get<3>(b)) {
            return std::get<3>(a) < std::get<3>(b);
        }
        if (std::get<1>(a) != std::get<1>(b)) {
            return std::get<1>(a) < std::get<1>(b);
        }
        return std::get<4>(a) < std::get<4>(b);
    });

    // Assign contiguous ranks 0..N-1 and track slot per host for rankfile
    std::vector<RankBindingConfig> rank_bindings;
    std::map<std::string, int> host_slot_counters;

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& [mesh_id, hostname, chip_ids, mesh_host_rank, psd_rank] = entries[i];

        RankBindingConfig binding;
        // binding.rank is a sequential MPI rank (0, 1, 2, ...) that must be unique and contiguous.
        // It must match: (1) the rank in rank_bindings.yaml, and (2) the rank in rankfile.
        // binding.psd_mpi_rank stores the PSD MPI rank from discovery, used for phase2_mock_mapping.yaml lookup.
        binding.rank = static_cast<int>(i);  // Sequential rank for rankfile and rank_bindings.yaml

        // The chip's MPI rank. Several ranks share a hostname, so the host map cannot supply this.
        binding.psd_mpi_rank = psd_rank;
        binding.mesh_id = mesh_id;
        binding.mesh_host_rank = mesh_host_rank;
        binding.hostname = hostname;
        binding.slot = host_slot_counters[hostname]++;
        binding.env_overrides = {};
        if (!hostname.empty()) {
            binding.env_overrides["TT_METAL_CLUSTER_ID"] = hostname;
        }

        // Build TT_VISIBLE_DEVICES from ChipIds - only include MMIO devices, not remote devices.
        // For each chip, get its associated MMIO device; remote chips share an MMIO device.
        const auto& cluster = MetalContext::instance().get_cluster();
        std::set<tt::ChipId> mmio_device_ids;
        for (tt::ChipId chip_id : chip_ids) {
            mmio_device_ids.insert(offline ? chip_id : cluster.get_associated_mmio_device(chip_id));
        }
        std::string visible_devices;
        for (auto it = mmio_device_ids.begin(); it != mmio_device_ids.end(); ++it) {
            if (it != mmio_device_ids.begin()) {
                visible_devices += ",";
            }
            visible_devices += std::to_string(*it);
        }
        if (!visible_devices.empty()) {
            binding.env_overrides["TT_VISIBLE_DEVICES"] = visible_devices;
        }

        rank_bindings.push_back(binding);
    }

    return rank_bindings;
}

/**
 * @brief Collect one list from every MPI rank on rank 0, indexed by rank; other ranks get an empty vector.
 *
 * Every rank must call this, even with an empty list. gather needs the same length from every rank, so each list is
 * padded to the longest one and cut back to its own length on rank 0.
 */
template <typename T>
std::vector<std::vector<T>> gather_to_root(
    const std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>& distributed_context,
    const std::vector<T>& mine) {
    static_assert(std::is_trivially_copyable_v<T>);
    using namespace tt::tt_metal::distributed::multihost;
    constexpr int root_rank = 0;
    const auto world_size = static_cast<std::size_t>(*distributed_context->size());
    if (world_size == 1) {
        return {mine};
    }

    std::size_t my_size = mine.size();
    std::vector<std::size_t> sizes(world_size);
    distributed_context->all_gather(
        ttsl::as_writable_bytes(ttsl::Span<std::size_t>(&my_size, 1)),
        ttsl::as_writable_bytes(ttsl::Span<std::size_t>(sizes.data(), sizes.size())));
    const std::size_t width = *std::max_element(sizes.begin(), sizes.end());

    const bool is_root = *distributed_context->rank() == root_rank;
    std::vector<T> padded = mine;
    padded.resize(width);
    std::vector<T> all(is_root ? width * world_size : 0);
    if (width > 0) {
        distributed_context->gather(
            ttsl::as_writable_bytes(ttsl::Span<T>(padded.data(), padded.size())),
            ttsl::as_writable_bytes(ttsl::Span<T>(all.data(), all.size())),
            Rank{root_rank});
    }
    if (!is_root) {
        return {};
    }
    std::vector<std::vector<T>> gathered;
    for (std::size_t r = 0; r < world_size; ++r) {
        const auto first = all.begin() + static_cast<std::ptrdiff_t>(r * width);
        gathered.emplace_back(first, first + static_cast<std::ptrdiff_t>(sizes[r]));
    }
    return gathered;
}

std::vector<std::string> gather_strings_to_root(
    const std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>& distributed_context,
    const std::string& mine) {
    std::vector<std::string> gathered;
    for (const auto& chars : gather_to_root(distributed_context, std::vector<char>(mine.begin(), mine.end()))) {
        gathered.emplace_back(chars.begin(), chars.end());
    }
    return gathered;
}

/**
 * @brief Gather mock cluster descriptor paths from all MPI ranks to rank 0.
 *
 * When TT_METAL_MOCK_CLUSTER_DESC_PATH is set (mock mode), each rank may have its own descriptor.
 * This collects rank -> path for use when writing phase2_mock_mapping.yaml.
 *
 * @param distributed_context MPI distributed context
 * @param mpi_rank_to_path Output map (populated only on rank 0): MPI rank -> absolute path (non-empty paths only)
 */
void gather_mock_cluster_desc_paths(
    const std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>& distributed_context,
    std::map<int, std::string>& mpi_rank_to_path) {
    std::string my_path;
    const char* my_path_env = std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH");
    if (my_path_env && std::strlen(my_path_env) > 0) {
        my_path.assign(my_path_env);
        std::error_code ec;
        auto resolved = std::filesystem::absolute(std::filesystem::path(my_path), ec);
        if (!ec) {
            my_path = resolved.string();
        }
    }

    const auto paths = gather_strings_to_root(distributed_context, my_path);
    for (std::size_t r = 0; r < paths.size(); ++r) {
        if (!paths[r].empty()) {
            mpi_rank_to_path[static_cast<int>(r)] = paths[r];
        }
    }
}

/**
 * @brief This host's usable cores as hwloc logical indexes, the numbering an Open MPI rankfile slot uses.
 *
 * A core is usable when the host's cgroup allows all of its CPUs and none of them is in `exclude`, a Linux CPU list
 * such as "1,2" or "0-3". This process's own CPU affinity is ignored: Phase 1 caches the result, so a launcher run
 * once under taskset must not shrink the cores of later runs.
 */
std::vector<int> usable_logical_cores(const std::string& exclude) {
    using Bitmap = std::unique_ptr<hwloc_bitmap_s, decltype(&hwloc_bitmap_free)>;
    hwloc_topology_t topology = nullptr;
    hwloc_topology_init(&topology);
    hwloc_topology_load(topology);
    const hwloc_const_cpuset_t allowed = hwloc_topology_get_allowed_cpuset(topology);
    Bitmap excluded(hwloc_bitmap_alloc(), &hwloc_bitmap_free);
    if (!exclude.empty() && hwloc_bitmap_list_sscanf(excluded.get(), exclude.c_str()) != 0) {
        hwloc_topology_destroy(topology);
        throw std::invalid_argument("--cpu-exclude is not a CPU list: " + exclude);
    }
    if (!hwloc_bitmap_isincluded(excluded.get(), hwloc_topology_get_complete_cpuset(topology))) {
        hwloc_topology_destroy(topology);
        throw std::invalid_argument(
            "--cpu-exclude " + exclude + " names CPUs that host " + get_actual_hostname("localhost") +
            " does not have");
    }

    std::vector<int> cores;
    for (hwloc_obj_t core = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_CORE, nullptr); core != nullptr;
         core = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_CORE, core)) {
        if (hwloc_bitmap_isincluded(core->cpuset, allowed) && !hwloc_bitmap_intersects(core->cpuset, excluded.get())) {
            cores.push_back(static_cast<int>(core->logical_index));
        }
    }
    hwloc_topology_destroy(topology);
    return cores;
}

/**
 * @brief The name the rankfile gives this process's host: the discovery name, which is TT_METAL_CLUSTER_ID when that
 * is set. A mock rankfile names every host "localhost", and write_rankfile looks that up as this machine's hostname.
 */
std::string rankfile_host_name(const PhysicalSystemDescriptor& psd) {
    const char* mock_desc = std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH");
    return mock_desc != nullptr && *mock_desc != '\0' ? get_actual_hostname("localhost") : psd.my_host_name();
}

/**
 * @brief Every Phase 1 host's usable cores on rank 0, keyed by rankfile_host_name(); other ranks get an empty map.
 *
 * Several Phase 1 processes can share a host, as in mock mode, and each reports that host's cores, so a host keeps
 * the first report.
 */
std::map<std::string, std::vector<int>> gather_host_cores(
    const std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>& distributed_context,
    const PhysicalSystemDescriptor& psd,
    const std::string& exclude) {
    const auto hostnames = gather_strings_to_root(distributed_context, rankfile_host_name(psd));
    auto cores = gather_to_root(distributed_context, usable_logical_cores(exclude));
    std::map<std::string, std::vector<int>> host_cores;
    for (std::size_t r = 0; r < hostnames.size(); ++r) {
        host_cores.emplace(hostnames[r], std::move(cores[r]));
    }
    return host_cores;
}

struct ProgramArgs {
    /// After parsing, sub-context id -> MGD path. `-m` is normalized to `{0: path}`; `-M` is loaded from YAML.
    std::map<int, std::filesystem::path> subcontext_id_to_mgd_path;
    std::optional<std::string> physical_grouping_descriptor_path;
    std::optional<std::string> output_dir;
    bool all_solutions = false;       // --all-solutions/-a: one artifact set per solution (single-MGD only)
    std::size_t max_solutions = 0;    // --max-solutions/-n: cap (0 = all up to solver cap); implies --all-solutions
    bool distinct_host_sets = false;  // --distinct-host-sets/-d: one solution per unique host set
    bool allow_shape_permutations = false;  // hidden: disable the solver's unique_shapes dedup
    // --offline: map on this FSD instead of a discovered cluster
    std::optional<std::string> offline_fsd;
    std::string cpu_exclude;  // --cpu-exclude: CPUs no rank is bound to, on every host
    bool cpu_binding = true;  // --no-cpu-binding: the rankfile gives each rank only its index on its host
};

/**
 * @brief Parse command line arguments
 */
ProgramArgs parse_arguments(int argc, char** argv) {
    cxxopts::Options options(
        "generate_rank_bindings",
        "Generate rank bindings YAML file from Physical System Descriptor (PSD) discovery and topology mapping.\n"
        "Requires a Metal build with Open MPI (USE_MPI) enabled; run under an MPI launcher (e.g. mpirun, srun).\n"
        "Single-process runs are allowed (e.g. mpirun -np 1) when mapping a single-rank allocation.\n\n"
        "The Mesh Graph Descriptor (MGD) specifies the logical mesh topology.\n"
        "Provide either -m (single MGD) or -M (YAML map of subcontext_id_to_mesh_graph_descriptor). Not both.\n"
        "The Physical Grouping Descriptor (PGD) is optional and will be searched using fallback logic if not "
        "provided.");

    options.add_options()(
        "m,mesh-graph-descriptor",
        "Path to Mesh Graph Descriptor file (.textproto) — one of -m or -M is required",
        cxxopts::value<std::string>())(
        "M,mesh-graph-descriptor-mapping",
        "Path to YAML mapping: subcontext_id_to_mesh_graph_descriptor: {0: mgd0.textproto, ...} — mutually exclusive "
        "with -m",
        cxxopts::value<std::string>())(
        "p,physical-grouping-descriptor",
        "Path to Physical Grouping Descriptor file (.textproto) - OPTIONAL",
        cxxopts::value<std::string>())(
        "o,output-dir",
        "Output directory for rank_bindings.yaml, rankfile, etc. (default: generated/ttrun)",
        cxxopts::value<std::string>())(
        "a,all-solutions",
        "Enumerate all valid solutions and write one artifact set per solution into per-solution subdirectories "
        "(plus solutions_index.yaml). SINGLE-MGD only (-m). Default: write only the first solution flat in "
        "--output-dir.")(
        "n,max-solutions",
        "Maximum number of solutions to enumerate (0 = all up to the solver safety cap). Implies --all-solutions.",
        cxxopts::value<std::size_t>())(
        "d,distinct-host-sets",
        "Keep only one solution per unique set of HOSTS: after enumeration, solutions that occupy the same hosts "
        "(even if they wire/assign the meshes differently) are collapsed to the first. Only meaningful with "
        "--all-solutions.")(
        "offline",
        "Map on --factory-system-descriptor without a cluster: write one mock cluster descriptor per FSD host into "
        "<output-dir>/mock_cluster_desc, then the usual outputs, with phase2_mock_mapping.yaml pointing at those "
        "descriptors. Runs as a single process; do not launch it under mpirun with more than one rank.")(
        "factory-system-descriptor",
        "Factory System Descriptor (.textproto) for --offline",
        cxxopts::value<std::string>())(
        "cpu-exclude",
        "CPUs to keep every rank off on every host, as a Linux CPU list such as 1,2 or 0-3. The rankfile gives each "
        "rank its own share of every host's other cores.",
        cxxopts::value<std::string>())(
        "no-cpu-binding",
        "Give each rank only its index on its host in the rankfile, not cores of its own, for ranks that run unbound.")(
        "h,help", "Print usage information");

    // Hidden/advanced options (in a separate group so they do NOT appear in --help).
    options.add_options("hidden")(
        "allow-shape-permutations",
        "(advanced) Disable the solver's unique_shapes dedup, which is otherwise always on. When set, the solver "
        "may enumerate multiple automorphic physical footprints (same set of physical meshes, permuted). Rarely "
        "needed; mainly for debugging enumeration completeness.");

    try {
        const auto result = options.parse(argc, argv);

        if (result.contains("help") || argc == 1) {
            std::cout << options.help() << std::endl;
            exit(0);
        }

        const bool has_m = result.contains("mesh-graph-descriptor");
        const bool has_M = result.contains("mesh-graph-descriptor-mapping");
        if (has_m == has_M) {
            throw std::invalid_argument(
                "Exactly one of --mesh-graph-descriptor (-m) or --mesh-graph-descriptor-mapping (-M) is required");
        }

        ProgramArgs args;
        if (has_m) {
            const std::string p = result["mesh-graph-descriptor"].as<std::string>();
            args.subcontext_id_to_mgd_path[0] = std::filesystem::path(p);
        } else {
            const std::string yaml_path = result["mesh-graph-descriptor-mapping"].as<std::string>();
            args.subcontext_id_to_mgd_path =
                load_subcontext_id_to_mesh_graph_descriptor_mapping(std::filesystem::path(yaml_path));
        }

        if (result.contains("offline") != result.contains("factory-system-descriptor")) {
            throw std::invalid_argument("--offline and --factory-system-descriptor must be given together");
        }
        if (result.contains("offline")) {
            args.offline_fsd = result["factory-system-descriptor"].as<std::string>();
        }
        if (result.contains("physical-grouping-descriptor")) {
            args.physical_grouping_descriptor_path = result["physical-grouping-descriptor"].as<std::string>();
        }
        if (result.contains("output-dir")) {
            args.output_dir = result["output-dir"].as<std::string>();
        }
        if (result.contains("max-solutions")) {
            args.max_solutions = result["max-solutions"].as<std::size_t>();
            args.all_solutions = true;  // --max-solutions implies --all-solutions
        }
        if (result.contains("all-solutions")) {
            args.all_solutions = true;
        }
        if (result.contains("distinct-host-sets")) {
            args.distinct_host_sets = true;
            if (!args.all_solutions) {
                log_warning(
                    tt::LogFabric,
                    "--distinct-host-sets has no effect without --all-solutions/--max-solutions; ignoring it.");
            }
        }
        if (result.contains("allow-shape-permutations")) {
            args.allow_shape_permutations = true;
        }
        if (result.contains("cpu-exclude")) {
            args.cpu_exclude = result["cpu-exclude"].as<std::string>();
        }
        if (result.contains("no-cpu-binding")) {
            args.cpu_binding = false;
        }

        return args;

    } catch (const cxxopts::exceptions::exception& e) {
        std::cerr << "Error parsing arguments: " << e.what() << std::endl;
        std::cerr << "Use --help for usage information" << std::endl;
        exit(1);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        std::cerr << "Use --help for usage information" << std::endl;
        exit(1);
    }
}

int main(int argc, char** argv) {
    // Parse arguments first (before MPI initialization)
    ProgramArgs args = parse_arguments(argc, argv);

    // --offline: FSD host index -> generated mock cluster descriptor.
    std::map<int, std::string> offline_rank_to_desc;
    if (args.offline_fsd.has_value()) {
        try {
            offline_rank_to_desc =
                write_offline_mock_cluster_descriptors(*args.offline_fsd, args.output_dir.value_or("generated/ttrun"));
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << std::endl;
            return 1;
        }
        // MetalContext opens the first FSD host's descriptor, as Phase 1 rank 0 would.
        setenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", offline_rank_to_desc.at(0).c_str(), 1);
    }

    tt::tt_metal::distributed::multihost::DistributedContext::create(argc, argv);

    const auto& context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();

    try {
        log_info(tt::LogFabric, "Generating rank bindings...");
        if (args.offline_fsd.has_value() && *context->size() != 1) {
            throw std::runtime_error("--offline runs as a single process, not under mpirun with several ranks");
        }
        // Ranks the outputs are for: one per FSD host offline, else the MPI world.
        const int world_size = args.offline_fsd.has_value() ? static_cast<int>(offline_rank_to_desc.size())
                                                            : static_cast<int>(*context->size());

        // Factory System Descriptor (FSD) path comes from RTOptions, populated from the
        // TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH environment variable (set by tt-run and propagated to this
        // MPI worker). NOTE: FSD-driven mapping is not yet implemented; today we always fall back to live PSD
        // discovery below. See issue #52859 for the follow-up that consumes this.
        const auto& fsd_path = tt::tt_metal::MetalContext::instance().rtoptions().get_factory_system_descriptor_path();
        if (!fsd_path.empty() && !args.offline_fsd.has_value()) {
            log_info(
                tt::LogFabric,
                "Factory System Descriptor provided via TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH ({}); FSD-driven "
                "mapping not yet implemented, falling back to live PSD discovery.",
                fsd_path);
        }

        // Stage: Run PSD discovery
        log_info(tt::LogFabric, "Stage: Running Physical System Descriptor discovery...");
        PhysicalSystemDescriptor psd =
            args.offline_fsd.has_value() ? build_physical_descriptor_from_file(*args.offline_fsd) : run_psd_discovery();
        log_info(tt::LogFabric, "PSD discovery complete");

        // Gather mock cluster descriptor paths from all ranks (when TT_METAL_MOCK_CLUSTER_DESC_PATH is set)
        std::map<int, std::string> mpi_rank_to_cluster_desc_path = offline_rank_to_desc;
        if (!args.offline_fsd.has_value()) {
            gather_mock_cluster_desc_paths(context, mpi_rank_to_cluster_desc_path);
        }
        // Every process takes the same branch, so none waits in a gather the others skip.
        const std::map<std::string, std::vector<int>> host_cores =
            args.cpu_binding ? gather_host_cores(context, psd, args.cpu_exclude)
                             : std::map<std::string, std::vector<int>>{};
        // Offline, Phase 1 runs on the launch host alone, so the FSD's other hosts report no cores.
        const bool every_host_reported = !args.offline_fsd.has_value();

        // Stage: Load Mesh Graph Descriptor (single MGD: either -m, or -M with one sub-context)
        std::vector<MeshGraphDescriptor> mgds;
        std::vector<std::filesystem::path> mgd_paths_in_order;
        for (const auto& [subctx_id, mgd_path] : args.subcontext_id_to_mgd_path) {
            log_info(
                tt::LogFabric,
                "Stage: Loading Mesh Graph Descriptor subcontext {} from: {}",
                subctx_id,
                mgd_path.string());
            if (!std::filesystem::exists(mgd_path) || !std::filesystem::is_regular_file(mgd_path)) {
                throw std::runtime_error("Mesh Graph Descriptor file does not exist: " + mgd_path.string());
            }
            // Matches MeshGraph in Phase 2, so what Control Plane rejects is rejected here too.
            mgds.emplace_back(MeshGraphDescriptor(mgd_path, /*backwards_compatible=*/true));
            mgd_paths_in_order.push_back(mgd_path);
        }
        std::optional<PhysicalGroupingDescriptor> pgd = PhysicalGroupingDescriptor::find_and_load(
            MetalContext::instance().get_cluster(),
            args.physical_grouping_descriptor_path.has_value()
                ? std::optional<std::filesystem::path>(*args.physical_grouping_descriptor_path)
                : std::nullopt,
            &psd);
        const PhysicalGroupingDescriptor* pgd_ptr = pgd.has_value() ? &*pgd : nullptr;

        // Get current rank - only rank 0 performs topology mapping and file generation
        auto current_rank = *context->rank();
        if (current_rank == 0) {
            if (args.all_solutions) {
                if (args.subcontext_id_to_mgd_path.size() != 1) {
                    log_error(
                        tt::LogFabric,
                        "--all-solutions is only supported with a single MGD (-m); multi-MGD (-M / multiple "
                        "sub-contexts) is not supported.");
                    return 1;
                }
                const std::filesystem::path& mgd_path = mgd_paths_in_order.front();
                const std::string mgd_path_str = mgd_path.string();
                auto& metal_context = tt::tt_metal::MetalContext::instance();
                const auto& cluster = metal_context.get_cluster();
                // Single MeshGraph in a vector to match main's multi-MGD extract_rank_bindings signature.
                std::vector<MeshGraph> mesh_graphs_for_extract;
                mesh_graphs_for_extract.emplace_back(cluster, mgd_path.string());
                const std::filesystem::path output_dir =
                    args.output_dir.has_value() ? std::filesystem::path(*args.output_dir) : "generated/ttrun";
                std::filesystem::create_directories(output_dir);

                const bool mock_cluster_rankfile = !mpi_rank_to_cluster_desc_path.empty();

                // Flush a file and its parent directory to storage before signaling peers via barrier.
                // std::ofstream::close() only drains the C++ stream buffer to the OS page cache; without fsync(),
                // NFS peers (and local readers) may see stale or absent files even after this process exits. We
                // fsync each file and its parent directory so both data and directory entries are durable before
                // the barrier() below — making the barrier the authoritative "writes are visible" signal.
                auto fsync_path = [](const std::filesystem::path& p) noexcept {
                    int fd = ::open(p.c_str(), O_RDONLY);
                    if (fd >= 0) {
                        ::fsync(fd);
                        ::close(fd);
                    }
                    int dir_fd = ::open(p.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
                    if (dir_fd >= 0) {
                        ::fsync(dir_fd);
                        ::close(dir_fd);
                    }
                };

                // Write one solution's artifacts (rank_bindings.yaml, rankfile, optional phase2 mock mapping) into
                // `dir`.
                auto write_solution_artifacts = [&](const std::vector<RankBindingConfig>& rank_bindings,
                                                    const std::filesystem::path& dir) {
                    std::filesystem::create_directories(dir);
                    const std::filesystem::path rank_bindings_file = dir / "rank_bindings.yaml";
                    write_rank_bindings_yaml(rank_bindings, mgd_path_str, rank_bindings_file.string());
                    const std::filesystem::path rankfile_path = dir / "rankfile";
                    write_rankfile(
                        rank_bindings, rankfile_path.string(), mock_cluster_rankfile, host_cores, every_host_reported);
                    fsync_path(rank_bindings_file);
                    fsync_path(rankfile_path);
                    if (!mpi_rank_to_cluster_desc_path.empty()) {
                        const std::filesystem::path phase2_mock_path = dir / "phase2_mock_mapping.yaml";
                        write_phase2_mock_mapping_yaml(
                            rank_bindings, mpi_rank_to_cluster_desc_path, phase2_mock_path.string());
                        fsync_path(phase2_mock_path);
                    }
                    log_info(tt::LogFabric, "Successfully wrote solution artifacts to: {}", dir.string());
                };

                // --all-solutions: one artifact set per solution in a content-hash subdirectory, plus a
                // top-level solutions_index.yaml summarizing them all.
                log_info(tt::LogFabric, "Stage: Enumerating all topology mapping solutions (streaming)...");
                // Solver-level unique_shapes dedup is ALWAYS ON (collapses automorphic physical footprints);
                // only the hidden --allow-shape-permutations turns it off.
                const bool unique_shapes = !args.allow_shape_permutations;
                const std::string enumeration_mode = args.distinct_host_sets ? "distinct-host-sets" : "all";

                // Same enumerator as the single-solution path, built once. Each next() yields one mapping
                // from the live SAT session; this loop is the only extra work for --all-solutions.
                MultiMeshSolutionEnumerator enumerator =
                    make_topology_mapping_enumerator(psd, pgd_ptr, mgds, mgd_paths_in_order, unique_shapes, world_size);

                std::vector<SolutionIndexEntry> index_entries;

                // --distinct-host-sets: dedup written solutions by their resolved set of HOSTS. This is coarser
                // than the solver's unique_shapes (which dedups by physical-mesh footprint): for sub-host meshes,
                // several shape-distinct solutions can share one host set, and this keeps only the first.
                std::set<std::set<std::string>> seen_host_sets;
                const std::filesystem::path index_path = output_dir / "solutions_index.yaml";

                // Cap semantics: WITHOUT --distinct-host-sets, the cap bounds raw enumerator outputs
                // (matches the batch --max-solutions semantics). WITH --distinct-host-sets, the cap bounds
                // WRITTEN (distinct) solutions instead: the SAT enumeration explores near-neighbor
                // assignments first, so many consecutive raw solutions share one host set -- counting raw
                // outputs starves the mode of exactly the host-set variety it exists to produce (e.g. 20
                // raw solutions collapsing to 7 distinct sets, all anchored on the first host). The raw
                // safety cap still bounds total solver work in both modes.
                // cap_reached distinguishes "stopped at the cap (more may exist)" from "genuinely exhausted".
                constexpr std::size_t kEnumerationSafetyCap = 500000;
                const std::size_t effective_cap = args.max_solutions != 0 ? args.max_solutions : kEnumerationSafetyCap;
                std::size_t emitted = 0;
                bool cap_reached = false;
                while (true) {
                    const std::size_t capped_count = args.distinct_host_sets ? index_entries.size() : emitted;
                    if (capped_count >= effective_cap || emitted >= kEnumerationSafetyCap) {
                        cap_reached = true;
                        break;
                    }
                    const std::vector<TopologyMappingResult> parts = enumerator.next();
                    if (parts.empty() || !parts.front().success) {
                        break;  // exhausted, or first next() reported no valid mapping
                    }
                    ++emitted;

                    std::vector<RankBindingConfig> rank_bindings = extract_rank_bindings(
                        psd, parts.front(), mesh_graphs_for_extract.front(), args.offline_fsd.has_value());

                    const std::set<std::string> hosts = solution_host_set(rank_bindings);
                    if (args.distinct_host_sets && !seen_host_sets.insert(hosts).second) {
                        log_info(
                            tt::LogFabric,
                            "--distinct-host-sets: skipping solution on an already-seen host set ({} hosts)",
                            hosts.size());
                        continue;
                    }

                    // Disambiguate short-hash collisions BEFORE writing: if the natural dir already holds a
                    // DIFFERENT solution (its .solution_key differs from this one's canonical signature), pick a
                    // suffixed id instead of overwriting it. Same signature => reuse the dir (idempotent re-run).
                    const std::string signature = compute_solution_signature_string(rank_bindings);
                    const std::string base_id = compute_solution_signature_hash(rank_bindings);
                    std::string solution_id = base_id;
                    std::filesystem::path solution_dir = output_dir / solution_id;
                    for (int suffix = 1;; ++suffix) {
                        std::ifstream existing_key(solution_dir / ".solution_key");
                        std::string existing;
                        if (!existing_key || (std::getline(existing_key, existing), existing == signature)) {
                            break;  // free dir, or the same solution already there -> use it
                        }
                        log_warning(
                            tt::LogFabric,
                            "Short-hash collision on {}: a different solution already occupies it; disambiguating",
                            solution_id);
                        solution_id = base_id + "-" + std::to_string(suffix);
                        solution_dir = output_dir / solution_id;
                    }

                    write_solution_artifacts(rank_bindings, solution_dir);

                    // Full canonical signature for short-hash collision disambiguation.
                    const std::filesystem::path key_path = solution_dir / ".solution_key";
                    {
                        std::ofstream key_file(key_path);
                        key_file << signature << std::endl;
                    }
                    const std::filesystem::path meta_path = solution_dir / "solution_meta.yaml";
                    write_solution_meta_yaml(rank_bindings, solution_id, mgd_path_str, meta_path.string());
                    fsync_path(key_path);
                    fsync_path(meta_path);

                    SolutionIndexEntry entry;
                    entry.id = solution_id;
                    entry.num_ranks = static_cast<int>(rank_bindings.size());
                    entry.num_hosts = static_cast<int>(hosts.size());
                    entry.host_set.assign(hosts.begin(), hosts.end());
                    index_entries.push_back(std::move(entry));

                    // Rewrite the index after every solution so the on-disk index always reflects everything written
                    // so far (crash/timeout resilient). While streaming we mark truncated=true (more may still come);
                    // the definitive flag is written after the enumeration ends below.
                    write_solutions_index_yaml(
                        mgd_path_str,
                        enumeration_mode,
                        args.max_solutions,
                        /*truncated=*/true,
                        index_entries,
                        index_path.string());
                    fsync_path(index_path);
                    log_info(
                        tt::LogFabric, "Streamed solution {} ({} written so far)", solution_id, index_entries.size());
                }

                // Final index rewrite with the definitive truncated flag: true only if a positive cap bounded the
                // output (more solutions may exist), false once the enumeration is genuinely exhausted.
                const bool truncated = cap_reached;
                write_solutions_index_yaml(
                    mgd_path_str, enumeration_mode, args.max_solutions, truncated, index_entries, index_path.string());
                fsync_path(index_path);
                log_info(
                    tt::LogFabric,
                    "Wrote solutions index: {} ({} solution(s), truncated={})",
                    index_path.string(),
                    index_entries.size(),
                    truncated);

                if (index_entries.empty()) {
                    log_error(tt::LogFabric, "No valid topology solutions found");
                    return 1;
                }
            } else {
                // Stage: Run topology mapping
                log_info(tt::LogFabric, "Stage: Running topology mapping...");

                TopologyMappingParts topology =
                    run_topology_mapping(psd, pgd_ptr, mgds, mgd_paths_in_order, world_size);

                if (topology.parts.empty() || !topology.parts.front().success) {
                    log_error(
                        tt::LogFabric,
                        "Topology mapping failed: {}",
                        topology.parts.empty() ? "no valid placement+intra-mesh mapping found"
                                               : topology.parts.front().error_message);
                    return 1;
                }
                log_info(tt::LogFabric, "Topology mapping complete");

                auto& metal_context = tt::tt_metal::MetalContext::instance();
                const auto& cluster = metal_context.get_cluster();
                std::vector<MeshGraph> mesh_graphs_for_extract;
                mesh_graphs_for_extract.reserve(mgd_paths_in_order.size());
                for (const auto& p : mgd_paths_in_order) {
                    mesh_graphs_for_extract.emplace_back(cluster, p.string());
                }

                std::vector<int> subcontext_ids_in_order;
                subcontext_ids_in_order.reserve(args.subcontext_id_to_mgd_path.size());
                for (const auto& [sid, _] : args.subcontext_id_to_mgd_path) {
                    subcontext_ids_in_order.push_back(sid);
                }

                std::filesystem::path output_dir =
                    args.output_dir.has_value() ? std::filesystem::path(*args.output_dir) : "generated/ttrun";
                std::filesystem::create_directories(output_dir);

                const bool mock_cluster_rankfile = !mpi_rank_to_cluster_desc_path.empty();

                const bool multi_mgd = mesh_graphs_for_extract.size() > 1;
                if (multi_mgd) {
                    log_info(
                        tt::LogFabric,
                        "Stage: Extracting rank bindings per MGD (per-sub-context YAML + one global rankfile / phase2 "
                        "mock)...");
                } else {
                    log_info(tt::LogFabric, "Stage: Extracting rank bindings...");
                }

                std::vector<RankBindingConfig> merged_global_rank_bindings;
                std::vector<std::pair<int, std::string>> rank_bindings_mapping_entries;
                int global_rank_base = 0;

                for (size_t mgi = 0; mgi < mesh_graphs_for_extract.size(); ++mgi) {
                    const int subctx_id = subcontext_ids_in_order[mgi];
                    if (mgi >= topology.parts.size()) {
                        log_error(
                            tt::LogFabric, "Sub-context {}: no local mapping part from the enumerator", subctx_id);
                        return 1;
                    }
                    std::vector<RankBindingConfig> rank_bindings = extract_rank_bindings(
                        psd, topology.parts[mgi], mesh_graphs_for_extract[mgi], args.offline_fsd.has_value());

                    if (rank_bindings.empty()) {
                        if (multi_mgd) {
                            log_info(tt::LogFabric, "Sub-context {}: extracted 0 rank binding(s)", subctx_id);
                        } else {
                            log_info(tt::LogFabric, "Extracted 0 rank binding(s)");
                        }
                    } else if (multi_mgd) {
                        log_info(
                            tt::LogFabric,
                            "Sub-context {}: extracted {} rank binding(s) (global mpi rank range [{} , {}))",
                            subctx_id,
                            rank_bindings.size(),
                            global_rank_base,
                            global_rank_base + static_cast<int>(rank_bindings.size()) - 1);
                    } else {
                        log_info(tt::LogFabric, "Extracted {} rank binding(s)", rank_bindings.size());
                    }

                    if (!multi_mgd) {
                        log_info(tt::LogFabric, "Stage: Writing rank bindings to YAML...");
                    }
                    const std::string mesh_desc_path_for_sub = mgd_paths_in_order[mgi].string();
                    const std::filesystem::path yaml_path =
                        multi_mgd ? output_dir / fmt::format("rank_bindings_subctx_{}.yaml", subctx_id)
                                  : output_dir / "rank_bindings.yaml";
                    if (multi_mgd) {
                        rank_bindings_mapping_entries.emplace_back(subctx_id, yaml_path.filename().string());
                    }
                    write_rank_bindings_yaml(rank_bindings, mesh_desc_path_for_sub, yaml_path.string());
                    log_info(tt::LogFabric, "Successfully wrote: {}", yaml_path.string());

                    for (const RankBindingConfig& b : rank_bindings) {
                        RankBindingConfig merged = b;
                        merged.rank = global_rank_base + b.rank;
                        merged_global_rank_bindings.push_back(std::move(merged));
                    }
                    global_rank_base += static_cast<int>(rank_bindings.size());
                }

                if (multi_mgd) {
                    const std::filesystem::path mapping_path = output_dir / "rank_bindings_mapping.yaml";
                    write_subcontext_rank_bindings_mapping_yaml(rank_bindings_mapping_entries, mapping_path.string());
                    log_info(tt::LogFabric, "Successfully wrote: {}", mapping_path.string());
                }

                assign_rankfile_slots_in_global_mpi_order(merged_global_rank_bindings);

                std::filesystem::path rankfile_path = output_dir / "rankfile";
                write_rankfile(
                    merged_global_rank_bindings,
                    rankfile_path.string(),
                    mock_cluster_rankfile,
                    host_cores,
                    every_host_reported);
                if (global_rank_base == 0) {
                    log_info(tt::LogFabric, "Successfully wrote: {} (empty)", rankfile_path.string());
                } else {
                    log_info(
                        tt::LogFabric,
                        "Successfully wrote: {} (MPI world size {}, ranks {} .. {})",
                        rankfile_path.string(),
                        global_rank_base,
                        0,
                        global_rank_base - 1);
                }

                if (!mpi_rank_to_cluster_desc_path.empty()) {
                    std::filesystem::path phase2_mock_path = output_dir / "phase2_mock_mapping.yaml";
                    write_phase2_mock_mapping_yaml(
                        merged_global_rank_bindings, mpi_rank_to_cluster_desc_path, phase2_mock_path.string());
                    log_info(
                        tt::LogFabric,
                        "Successfully wrote: {} (cluster descriptors used during allocation)",
                        phase2_mock_path.string());
                }

                // Flush all output files to storage before signaling peers via barrier.
                // std::ofstream::close() only drains the C++ stream buffer to the OS page cache.
                // Without fsync(), NFS peers (and local readers) may see stale or absent files
                // even after generate_rank_bindings exits.  We fsync each file and its parent
                // directory so that both data and directory entries are durable before we call
                // barrier() below — making the barrier the authoritative "writes are visible"
                // signal and allowing ttrun.py to skip any blind sleep after this subprocess.
                auto fsync_path = [](const std::filesystem::path& p) noexcept {
                    int fd = ::open(p.c_str(), O_RDONLY);
                    if (fd >= 0) {
                        ::fsync(fd);
                        ::close(fd);
                    }
                    int dir_fd = ::open(p.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
                    if (dir_fd >= 0) {
                        ::fsync(dir_fd);
                        ::close(dir_fd);
                    }
                };
                fsync_path(rankfile_path);
                if (!mpi_rank_to_cluster_desc_path.empty()) {
                    fsync_path(output_dir / "phase2_mock_mapping.yaml");
                }
            }
            log_info(tt::LogFabric, "Fsynced output files; barrier will signal peers that writes are visible.");

            log_info(tt::LogFabric, "Rank bindings generation complete!");
        } else {
            log_info(
                tt::LogFabric,
                "Rank {}: Skipping topology mapping and file generation (only rank 0 performs these operations)",
                current_rank);
        }

        // Synchronize all ranks before exiting
        context->barrier();

    } catch (const std::exception& e) {
        // Teardown plan P9: only rank 0 runs the solve (topology mapping), so an unsatisfiable mesh graph
        // descriptor throws here on rank 0 only. Returning 1 locally would skip the barrier above and leave every
        // other rank waiting in it forever. Abort the whole job (MPI_Abort) so the launcher ends Phase 1 non-zero
        // with nothing left, instead of hanging on the peers still in the barrier.
        log_error(tt::LogFabric, "Error: {}", e.what());
        context->abort(1);
        return 1;  // not reached under MPI (abort terminates); kept for the single-host context path
    }

    return 0;
}

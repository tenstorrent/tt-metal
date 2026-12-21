// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core_descriptor.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <bitset>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <tt_stl/assert.hpp>
#include "common/core_coord.hpp"
#include "llrt/hal.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <llrt/tt_cluster.hpp>
#include "impl/dispatch/dispatch_engine_cores.hpp"

namespace tt {

using tt_metal::RelativeCoreCoord;

// Convert "x,y" to YAML::Node sequence [x, y]
inline YAML::Node string_to_yaml_node(const std::string& input) {
    // Format as YAML sequence: "[x, y]"
    std::string yaml_seq = "[" + input + "]";
    return YAML::Load(yaml_seq);
}

inline std::string get_core_descriptor_file(
    tt::tt_metal::MetalEnvImpl& env,
    const tt::ARCH& arch,
    const metal_SocDescriptor& soc_desc,
    const tt::tt_metal::DispatchCoreConfig& dispatch_core_config) {
    // Ability to skip this runtime opt, since trimmed SOC desc limits which DRAM channels are available.
    std::string core_desc_dir = env.get_rtoptions().get_root_dir();
    if (core_desc_dir.back() != '/') {
        core_desc_dir += "/";
    }
    core_desc_dir += "tt_metal/core_descriptors/";

    const bool quasar_tensix_dispatch_fd =
        arch == tt::ARCH::QUASAR && env.get_rtoptions().get_fast_dispatch() &&
        tt::tt_metal::detail::resolve_dispatch_core_type(
            arch, dispatch_core_config, soc_desc, env.get_rtoptions().get_use_quasar_tensix_dispatch_cores()) ==
            CoreType::WORKER;

    if (env.get_rtoptions().is_simulator_or_emulated()) {
        const tt_xy_pair& grid_size = soc_desc.grid_size;
        if (grid_size.y <= 2 || grid_size.x <= 2) {  // small simulation grids (any dimension <= 2)
            switch (arch) {
                default:
                    throw std::runtime_error(
                        "Invalid arch not supported");  // will be overwritten in tt_global_state constructor
                case tt::ARCH::WORMHOLE_B0: return core_desc_dir + "wormhole_b0_versim_1x1_arch.yaml";
                case tt::ARCH::BLACKHOLE: return core_desc_dir + "blackhole_simulation_1x2_arch.yaml";
                case tt::ARCH::QUASAR:
                    // Small Quasar sims: x_size=1 -> 1x3, x_size=2 -> 2x3
                    if (grid_size.x >= 2) {
                        return core_desc_dir + (quasar_tensix_dispatch_fd
                                                    ? "quasar_simulation_2x3_arch_tensix_dispatch.yaml"
                                                    : "quasar_simulation_2x3_arch.yaml");
                    }
                    return core_desc_dir + "quasar_simulation_1x3_arch.yaml";
            };
        }
    }
    // Check if fabric tensix is enabled based on fabric tensix config
    tt_fabric::FabricTensixConfig fabric_tensix_config = env.get_fabric_tensix_config();
    bool use_fabric_tensix = (fabric_tensix_config != tt_fabric::FabricTensixConfig::DISABLED);

    auto core_type = get_core_type_from_config(dispatch_core_config);
    switch (arch) {
        default:
            throw std::runtime_error(
                "Invalid arch not supported");  // will be overwritten in tt_global_state constructor
        case tt::ARCH::WORMHOLE_B0:
            if (core_type == CoreType::ETH) {
                return core_desc_dir + "wormhole_b0_80_arch_eth_dispatch.yaml";
            } else if (use_fabric_tensix) {
                return core_desc_dir + "wormhole_b0_80_arch_fabric_mux.yaml";
            } else {
                return core_desc_dir + "wormhole_b0_80_arch.yaml";
            }
        case tt::ARCH::BLACKHOLE:
            if (core_type == CoreType::ETH) {
                return core_desc_dir + "blackhole_140_arch_eth_dispatch.yaml";
            } else if (use_fabric_tensix) {
                return core_desc_dir + "blackhole_140_arch_fabric_mux.yaml";
            } else {
                return core_desc_dir + "blackhole_140_arch.yaml";
            }
        case tt::ARCH::QUASAR:
            // QSR3.A2 packages three 8x4 Quasar dies into one chip, stacked into an 8x12 worker grid.
            const bool is_qsr3a2 = soc_desc.get_grid_size(CoreType::TENSIX) == tt_xy_pair{8, 12};
            if (is_qsr3a2) {
                return core_desc_dir + (quasar_tensix_dispatch_fd ? "quasar_qsr3a2_arch_tensix_dispatch.yaml"
                                                                  : "quasar_qsr3a2_arch.yaml");
            }
            return core_desc_dir + (quasar_tensix_dispatch_fd ? "quasar_simulation_8x4_arch_tensix_dispatch.yaml"
                                                              : "quasar_simulation_8x4_arch.yaml");
    };
    return "";
}

}  // namespace tt

namespace tt::tt_metal {

using tt_metal::RelativeCoreCoord;

bool MetalEnvImpl::CoreDescriptorCacheKey::operator==(const CoreDescriptorCacheKey& other) const {
    return product_name == other.product_name && dispatch_core_config == other.dispatch_core_config &&
           fabric_tensix_config == other.fabric_tensix_config && num_hw_cqs == other.num_hw_cqs &&
           fast_dispatch == other.fast_dispatch;
}

std::size_t MetalEnvImpl::CoreDescriptorCacheKeyHash::operator()(const CoreDescriptorCacheKey& key) const {
    return std::hash<std::string>{}(key.product_name) ^ std::hash<DispatchCoreConfig>{}(key.dispatch_core_config) ^
           (static_cast<std::size_t>(key.fabric_tensix_config) << 1) ^
           (static_cast<std::size_t>(key.num_hw_cqs) << 8) ^ (static_cast<std::size_t>(key.fast_dispatch) << 16);
}

const tt::core_descriptor_t& MetalEnvImpl::get_core_descriptor_config(
    ChipId device_id, const uint8_t num_hw_cqs, const DispatchCoreConfig& dispatch_core_config) {
    ARCH arch = get_cluster().arch();
    uint32_t harvesting_mask = get_cluster().get_harvesting_mask(device_id);
    std::bitset<32> mask_bitset(harvesting_mask);
    uint32_t num_harvested_on_axis = mask_bitset.count();

    if (num_harvested_on_axis > 2) {
        TT_THROW(
            "At most two rows or cols can be harvested, but detected {} along harvested axis", num_harvested_on_axis);
    }

    std::string product_name = tt::get_product_name(arch, num_harvested_on_axis);
    if (get_cluster().is_galaxy_cluster()) {
        if (get_cluster().get_board_type(device_id) == BoardType::N150) {
            // some Galaxy machines are setup with N150s that have 0 harvested rows.
            // get_product_name ( ) returns those chips as galaxy. Override that to nebula_x1.
            product_name = "nebula_x1";
        } else {
            TT_ASSERT(
                get_cluster().get_board_type(device_id) == BoardType::GALAXY,
                "Invalid Board Type in Galaxy Cluster. Only GALAXY and N150 are supported.");
        }
    }

    tt_fabric::FabricTensixConfig fabric_tensix_config = get_fabric_tensix_config();
    bool fast_dispatch = get_rtoptions().get_fast_dispatch();
    // Only Quasar registers HalProgrammableCoreType::DISPATCH; resolve_dispatch_core_type returns DISPATCH only then.
    const bool quasar_dispatch_engine_fd =
        fast_dispatch && !get_rtoptions().get_use_quasar_tensix_dispatch_cores() &&
        tt::tt_metal::detail::resolve_dispatch_core_type(
            arch,
            dispatch_core_config,
            get_cluster().get_soc_desc(device_id),
            /*use_quasar_tensix_dispatch_cores=*/false) == tt::CoreType::DISPATCH;

    tt_metal::DispatchCoreAxis resolved_axis =
        tt_metal::resolve_dispatch_core_axis(dispatch_core_config, arch, fabric_tensix_config);

    const CoreDescriptorCacheKey cache_key{
        .product_name = product_name,
        .dispatch_core_config = dispatch_core_config,
        .fabric_tensix_config = fabric_tensix_config,
        .num_hw_cqs = num_hw_cqs,
        .fast_dispatch = fast_dispatch,
    };
    if (core_descriptor_cache_.contains(cache_key)) {
        return core_descriptor_cache_.at(cache_key);
    }

    YAML::Node core_descriptor_yaml = YAML::LoadFile(
        get_core_descriptor_file(*this, arch, get_cluster().get_soc_desc(device_id), dispatch_core_config));
    YAML::Node desc_yaml =
        core_descriptor_yaml[product_name][(resolved_axis == tt_metal::DispatchCoreAxis::ROW) ? "row" : "col"]
                            [std::to_string(num_hw_cqs)];

    auto compute_with_storage_start = desc_yaml["compute_with_storage_grid_range"]["start"];
    auto compute_with_storage_end = desc_yaml["compute_with_storage_grid_range"]["end"];
    if (get_cluster().is_galaxy_cluster() and product_name == "nebula_x1") {
        compute_with_storage_start = desc_yaml["tg_compute_with_storage_grid_range"]["start"];
        compute_with_storage_end = desc_yaml["tg_compute_with_storage_grid_range"]["end"];
    }
    TT_ASSERT(compute_with_storage_start.IsSequence() and compute_with_storage_end.IsSequence());
    TT_ASSERT(compute_with_storage_end[0].as<size_t>() >= compute_with_storage_start[0].as<size_t>());
    TT_ASSERT(compute_with_storage_end[1].as<size_t>() >= compute_with_storage_start[1].as<size_t>());
    // // Adjusts the core grid configuration based on the value of the environment variable
    if (get_rtoptions().is_core_grid_override_todeprecate()) {
        auto compute_with_storage_end_override =
            string_to_yaml_node(get_rtoptions().get_core_grid_override_todeprecate());
        TT_FATAL(
            compute_with_storage_end_override.IsSequence(),
            "compute_with_storage_end_override must be a YAML sequence");
        TT_FATAL(
            (compute_with_storage_end[0].as<int>() >= compute_with_storage_end_override[0].as<int>()),
            "compute_with_storage_end[0]= {} should be >= compute_with_storage_end_override[0]= {}",
            compute_with_storage_end[0].as<int>(),
            compute_with_storage_end_override[0].as<int>());
        TT_FATAL(
            compute_with_storage_end[1].as<int>() >= compute_with_storage_end_override[1].as<int>(),
            "compute_with_storage_end[1]= {} should be >= compute_with_storage_end_override[1]= {}",
            compute_with_storage_end[1].as<int>(),
            compute_with_storage_end_override[1].as<size_t>());
        TT_FATAL(
            compute_with_storage_end_override[0].as<int>() >= compute_with_storage_start[0].as<int>(),
            "compute_with_storage_end_override[0]= {} should be >= compute_with_storage_start[0]= {}",
            compute_with_storage_end_override[0].as<int>(),
            compute_with_storage_start[0].as<int>());
        TT_FATAL(
            compute_with_storage_end_override[1].as<int>() >= compute_with_storage_start[1].as<int>(),
            "compute_with_storage_end_override[1]= {} should be >= compute_with_storage_start[1]= {}",
            compute_with_storage_end_override[1].as<int>(),
            compute_with_storage_start[1].as<int>());
        compute_with_storage_end = compute_with_storage_end_override;
        log_warning(
            tt::LogDevice,
            "Overrode compute_with_storage_end [x, y]=[{}, {}]",
            compute_with_storage_end[0].as<std::string>(),
            compute_with_storage_end[1].as<std::string>());
    }
    size_t end_x = compute_with_storage_end[0].as<size_t>();
    size_t end_y = compute_with_storage_end[1].as<size_t>();
    size_t start_x = compute_with_storage_start[0].as<size_t>();
    size_t start_y = compute_with_storage_start[1].as<size_t>();

    tt::tt_metal::CoreCoord compute_grid_size;
    // When slow dispatch is on, use full logical grid (no dispatch cores to reserve).
    // Quasar dispatch-engine FD uses dedicated dispatch tiles from the soc `dispatch:` list, so
    // Tensix workers listed under dispatch_cores in the fast-dispatch core descriptor YAML are not
    // reserved (same effective worker pool as slow dispatch).
    // A worker-grid override (TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE) is honoured on the dispatch-engine
    // path too, falling through to the descriptor-derived grid below.
    // In slow dispatch, silicon and the Wormhole/Blackhole simulator get the full grid; the emulator and other
    // simulators keep the descriptor grid. The simulator keeps a worker-grid override.
    const bool full_grid_target =
        !get_rtoptions().is_simulator_or_emulated() ||
        (get_rtoptions().get_simulator_enabled() && !get_rtoptions().is_core_grid_override_todeprecate() &&
         (arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE));
    const bool slow_dispatch_full_grid = !fast_dispatch && full_grid_target;
    if (slow_dispatch_full_grid ||
        (quasar_dispatch_engine_fd && !get_rtoptions().is_core_grid_override_todeprecate())) {
        compute_grid_size = get_cluster().get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
        if (quasar_dispatch_engine_fd) {
            log_info(
                tt::LogDevice,
                "Quasar dispatch-engine FD: using full worker grid ({}, {})",
                compute_grid_size.x,
                compute_grid_size.y);
        } else {
            log_info(
                tt::LogDevice,
                "Slow dispatch mode: Using full logical grid ({}, {})",
                compute_grid_size.x,
                compute_grid_size.y);
        }
    } else {
        compute_grid_size = tt::tt_metal::CoreCoord((end_x - start_x) + 1, (end_y - start_y) + 1);
    }

    std::vector<RelativeCoreCoord> compute_cores;
    compute_cores.reserve(compute_grid_size.x * compute_grid_size.y);
    for (auto x = 0; x < compute_grid_size.x; x++) {
        for (auto y = 0; y < compute_grid_size.y; y++) {
            const RelativeCoreCoord relative_coord{.x = x, .y = y};
            compute_cores.push_back(relative_coord);
        }
    }

    std::vector<RelativeCoreCoord> dispatch_cores;
    const auto* dispatch_cores_string = "dispatch_cores";
    if (get_cluster().is_galaxy_cluster() and product_name == "nebula_x1") {
        dispatch_cores_string = "tg_dispatch_cores";
    }

    const auto& soc_desc = get_cluster().get_soc_desc(device_id);
    tt::tt_metal::CoreCoord grid_size = soc_desc.get_grid_size(CoreType::TENSIX);
    // For mock devices, control plane doesn't exist, use empty set
    std::unordered_set<tt::tt_metal::CoreCoord> logical_active_eth_cores;
    if (!get_cluster().is_mock_or_emulated()) {
        // Every chip must get the same dispatch cores and the result is cached per product, so skip a core that is an
        // active link on any chip, not only on this one.
        for (const ChipId chip_id : get_cluster().all_chip_ids()) {
            const auto chip_active_eth_cores = get_control_plane().get_active_ethernet_cores(chip_id);
            logical_active_eth_cores.insert(chip_active_eth_cores.begin(), chip_active_eth_cores.end());
        }
    }
    // The logical ETH cores this chip actually has. UMD numbers them 0..N-1 over the unharvested ethernet channels
    // only (an ethernet-capable Blackhole has 12 of its 14 channels, an ethernet-less part such as the p100 has none),
    // so an ETH dispatch descriptor written for the full ethernet grid can name logical cores that do not exist on
    // this chip and cannot be translated.
    const auto& logical_eth_cores = soc_desc.logical_eth_core_to_chan_map;

    dispatch_cores.reserve(desc_yaml[dispatch_cores_string].size());
    for (const auto& core_node : desc_yaml[dispatch_cores_string]) {
        RelativeCoreCoord coord = {};
        if (core_node.IsSequence()) {
            // Logical coord
            coord = RelativeCoreCoord({.x = core_node[0].as<int>(), .y = core_node[1].as<int>()});
            if (get_core_type_from_config(dispatch_core_config) == CoreType::ETH) {
                auto logical_coord = get_core_coord_from_relative(coord, grid_size);
                if (!logical_eth_cores.contains(logical_coord)) {
                    log_debug(
                        tt::LogMetal,
                        "Core descriptor ETH dispatch core {} does not exist on device {} (harvested ethernet "
                        "channel), skipping it",
                        logical_coord.str(),
                        device_id);
                    continue;
                }
                if (logical_active_eth_cores.contains(logical_coord)) {
                    continue;
                }
            }
        } else {
            TT_THROW("Only logical relative coords supported for dispatch_cores cores");
        }
        dispatch_cores.push_back(coord);
    }
    TT_ASSERT(
        !dispatch_cores.empty() || get_rtoptions().is_simulator_or_emulated() ||
            get_rtoptions().get_target_device() == tt::TargetDevice::Mock,
        "Dispatch cores size must be positive");

    // Parse fabric_mux_cores
    std::vector<RelativeCoreCoord> fabric_mux_cores;
    if (desc_yaml["fabric_mux_cores"]) {
        fabric_mux_cores.reserve(desc_yaml["fabric_mux_cores"].size());
        for (const auto& core_node : desc_yaml["fabric_mux_cores"]) {
            RelativeCoreCoord coord = {};
            if (core_node.IsSequence()) {
                coord = RelativeCoreCoord({.x = core_node[0].as<int>(), .y = core_node[1].as<int>()});
            } else {
                TT_THROW("Only logical relative coords supported for fabric_mux_cores");
            }
            fabric_mux_cores.push_back(coord);
        }
    }

    std::vector<tt::tt_metal::CoreCoord> logical_compute_cores;
    logical_compute_cores.reserve(compute_cores.size());
    std::transform(
        compute_cores.cbegin(),
        compute_cores.cend(),
        std::back_inserter(logical_compute_cores),
        [&grid_size](RelativeCoreCoord rel_coord) { return get_core_coord_from_relative(rel_coord, grid_size); });

    std::vector<tt::tt_metal::CoreCoord> logical_dispatch_cores;
    // In slow dispatch mode, no cores are reserved for dispatch. Quasar dispatch-engine FD sources
    // dispatch cores from the soc descriptor via get_quasar_dispatch_cores(), not Tensix YAML entries.
    if (fast_dispatch && !quasar_dispatch_engine_fd) {
        logical_dispatch_cores.reserve(dispatch_cores.size());
        std::transform(
            dispatch_cores.cbegin(),
            dispatch_cores.cend(),
            std::back_inserter(logical_dispatch_cores),
            [&grid_size](RelativeCoreCoord rel_coord) { return get_core_coord_from_relative(rel_coord, grid_size); });
    }

    // Convert fabric mux cores to logical coordinates
    std::vector<tt::tt_metal::CoreCoord> logical_fabric_mux_cores;
    logical_fabric_mux_cores.reserve(fabric_mux_cores.size());
    std::transform(
        fabric_mux_cores.cbegin(),
        fabric_mux_cores.cend(),
        std::back_inserter(logical_fabric_mux_cores),
        [&grid_size](RelativeCoreCoord rel_coord) { return get_core_coord_from_relative(rel_coord, grid_size); });

    tt::core_descriptor_t config{
        .compute_grid_size = compute_grid_size,
        .relative_compute_cores = std::move(compute_cores),
        .relative_dispatch_cores = std::move(dispatch_cores),
        .relative_fabric_mux_cores = std::move(fabric_mux_cores),
        .logical_compute_cores = std::move(logical_compute_cores),
        .logical_dispatch_cores = std::move(logical_dispatch_cores),
        .logical_fabric_mux_cores = std::move(logical_fabric_mux_cores),
    };
    core_descriptor_cache_.emplace(cache_key, std::move(config));
    return core_descriptor_cache_.at(cache_key);
}

}  // namespace tt::tt_metal

namespace tt {

std::vector<tt::tt_metal::CoreCoord> get_logical_fabric_mux_cores_wh_b0_worker_fabric_mux_yaml_overlay(
    tt::tt_metal::MetalEnvImpl& env,
    ChipId device_id,
    uint8_t num_hw_cqs,
    const tt_metal::DispatchCoreConfig& dispatch_core_config) {
    if (env.get_rtoptions().get_simulator_enabled()) {
        return {};
    }
    if (env.get_cluster().arch() != ARCH::WORMHOLE_B0) {
        return {};
    }
    if (tt_metal::get_core_type_from_config(dispatch_core_config) != CoreType::WORKER) {
        return {};
    }
    if (env.get_fabric_tensix_config() != tt_fabric::FabricTensixConfig::DISABLED) {
        return {};
    }

    std::string core_desc_dir = env.get_rtoptions().get_root_dir();
    if (core_desc_dir.back() != '/') {
        core_desc_dir += "/";
    }
    core_desc_dir += "tt_metal/core_descriptors/wormhole_b0_80_arch_fabric_mux.yaml";

    ARCH arch = env.get_cluster().arch();
    uint32_t harvesting_mask = env.get_cluster().get_harvesting_mask(device_id);
    std::bitset<32> mask_bitset(harvesting_mask);
    uint32_t num_harvested_on_axis = mask_bitset.count();
    if (num_harvested_on_axis > 2) {
        return {};
    }

    std::string product_name = get_product_name(arch, num_harvested_on_axis);
    if (env.get_cluster().is_galaxy_cluster()) {
        if (env.get_cluster().get_board_type(device_id) == BoardType::N150) {
            product_name = "nebula_x1";
        }
    }

    tt_fabric::FabricTensixConfig fabric_tensix_config = env.get_fabric_tensix_config();
    tt_metal::DispatchCoreAxis resolved_axis =
        tt_metal::resolve_dispatch_core_axis(dispatch_core_config, arch, fabric_tensix_config);

    YAML::Node core_descriptor_yaml;
    try {
        core_descriptor_yaml = YAML::LoadFile(core_desc_dir);
    } catch (const YAML::Exception&) {
        return {};
    }

    YAML::Node product_node = core_descriptor_yaml[product_name];
    if (!product_node || !product_node.IsMap()) {
        return {};
    }
    YAML::Node axis_node = product_node[(resolved_axis == tt_metal::DispatchCoreAxis::ROW) ? "row" : "col"];
    if (!axis_node || !axis_node.IsMap()) {
        return {};
    }
    YAML::Node desc_yaml = axis_node[std::to_string(num_hw_cqs)];
    if (!desc_yaml || !desc_yaml.IsMap() || !desc_yaml["fabric_mux_cores"]) {
        return {};
    }

    tt::tt_metal::CoreCoord grid_size = env.get_cluster().get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    std::vector<tt::tt_metal::CoreCoord> logical_fabric_mux_cores;
    logical_fabric_mux_cores.reserve(desc_yaml["fabric_mux_cores"].size());
    for (const auto& core_node : desc_yaml["fabric_mux_cores"]) {
        if (!core_node.IsSequence()) {
            continue;
        }
        RelativeCoreCoord coord = {
            .x = core_node[0].as<int>(),
            .y = core_node[1].as<int>(),
        };
        logical_fabric_mux_cores.push_back(get_core_coord_from_relative(coord, grid_size));
    }
    return logical_fabric_mux_cores;
}

const std::tuple<uint32_t, tt_metal::CoreRange>& get_physical_worker_grid_config(
    tt::tt_metal::MetalEnvImpl& env,
    ChipId device_id,
    uint8_t num_hw_cqs,
    const tt_metal::DispatchCoreConfig& dispatch_core_config) {
    static std::unordered_map<uint64_t, std::tuple<uint32_t, tt_metal::CoreRange>> physical_grid_config_cache = {};
    tt_fabric::FabricTensixConfig fabric_tensix_config_phys = env.get_fabric_tensix_config();
    tt_metal::DispatchCoreAxis resolved_axis_phys =
        tt_metal::resolve_dispatch_core_axis(dispatch_core_config, env.get_cluster().arch(), fabric_tensix_config_phys);

    uint64_t config_hash = ((uint8_t)(get_core_type_from_config(dispatch_core_config))) |
                           ((uint64_t)(resolved_axis_phys) << 4) | ((uint64_t)num_hw_cqs << 8) |
                           ((uint64_t)device_id << 16) | ((uint64_t)env.get_cluster().arch() << 32) |
                           ((uint64_t)env.get_cluster().get_target_device_type() << 40);
    if (!physical_grid_config_cache.contains(config_hash)) {
        auto worker_grid = tt::get_compute_grid_size(env, device_id, num_hw_cqs, dispatch_core_config);
        std::size_t tensix_num_worker_cols = worker_grid.x;
        std::size_t tensix_num_worker_rows = worker_grid.y;
        uint32_t tensix_num_worker_cores = tensix_num_worker_cols * tensix_num_worker_rows;
        const metal_SocDescriptor& soc_desc = env.get_cluster().get_soc_desc(device_id);
        // Get physical compute grid range based on SOC Desc and Logical Coords
        // Logical Worker Coords start at 0,0
        tt::tt_metal::CoreCoord tensix_worker_start_phys = soc_desc.get_physical_tensix_core_from_logical(tt::tt_metal::CoreCoord(0, 0));
        tt::tt_metal::CoreCoord tensix_worker_end_phys = soc_desc.get_physical_tensix_core_from_logical(
            tt::tt_metal::CoreCoord(tensix_num_worker_cols - 1, tensix_num_worker_rows - 1));
        tt_metal::CoreRange tensix_worker_physical_grid =
            tt_metal::CoreRange(tensix_worker_start_phys, tensix_worker_end_phys);
        physical_grid_config_cache.insert(
            {config_hash, std::make_tuple(tensix_num_worker_cores, tensix_worker_physical_grid)});
    }
    return physical_grid_config_cache.at(config_hash);
}

}  // namespace tt

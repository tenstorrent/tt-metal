// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include <tt_stl/fmt.hpp>
#include "tt_cluster.hpp"
#include "llrt/rtoptions.hpp"

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-logger/tt-logger.hpp>
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/hal/tt-2xx/quasar/qa_emulator_models.hpp"
#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <map>
#include <set>
#include <string_view>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>  // for get
#include <unordered_map>
#include <filesystem>
#include <unordered_set>
#include <utility>

#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include "get_platform_architecture.hpp"
#include "llrt/hal_types.hpp"
#include "llrt/hal.hpp"
#include "sanitize_noc_host.hpp"
#include "tracy/Tracy.hpp"
#include "tunnels_from_mmio_device.hpp"
#include <tt-umd/utils/semver.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd/soc_arch_descriptor.hpp>
#include <yaml-cpp/yaml.h>
#include <tt-umd/firmware/firmware_utils.hpp>
#include <tt-umd/firmware/firmware_info_provider.hpp>
#include <tt-umd-workload/simulation/simulation_chip.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/simulation/simulation_server_protocol.hpp>
#include <tt-umd/system_memory/system_memory_allocator.hpp>
#include <tt-umd/tt_device/protocol/pcie_interface.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/cluster_types.hpp>
#include <tt-umd/types/xy_pair.hpp>

static constexpr uint32_t HOST_MEM_CHANNELS = 4;
static constexpr uint32_t HOST_MEM_CHANNELS_MASK = HOST_MEM_CHANNELS - 1;

namespace {

// `node`, which is defined, on one line in YAML flow style for a message, whatever style its file wrote it in.
std::string yaml_flow(const YAML::Node& node) {
    std::vector<std::string> parts;
    switch (node.Type()) {
        case YAML::NodeType::Scalar: return node.Scalar();
        case YAML::NodeType::Sequence:
            for (const auto& entry : node) {
                parts.push_back(yaml_flow(entry));
            }
            return fmt::format("[{}]", fmt::join(parts, ", "));
        case YAML::NodeType::Map:
            for (const auto& entry : node) {
                parts.push_back(fmt::format("{}: {}", entry.first.Scalar(), yaml_flow(entry.second)));
            }
            return fmt::format("{{{}}}", fmt::join(parts, ", "));
        default: return "~";
    }
}

// Structural equality: scalars by text, sequences in order, maps by key; an absent node equals only an absent one.
// Map keys are scalars.
bool yaml_equal(const YAML::Node& a, const YAML::Node& b) {
    if (!a.IsDefined() || !b.IsDefined()) {
        return a.IsDefined() == b.IsDefined();
    }
    if (a.Type() != b.Type() || a.size() != b.size()) {
        return false;
    }
    switch (a.Type()) {
        case YAML::NodeType::Scalar: return a.Scalar() == b.Scalar();
        case YAML::NodeType::Sequence: return std::equal(a.begin(), a.end(), b.begin(), yaml_equal);
        case YAML::NodeType::Map:
            return std::all_of(a.begin(), a.end(), [&](const auto& entry) {
                return yaml_equal(entry.second, b[entry.first.Scalar()]);
            });
        default: return true;
    }
}

// The index of the first entry of `sequence` that is yaml_equal() to `node`, or nullopt.
std::optional<size_t> yaml_index(const YAML::Node& sequence, const YAML::Node& node) {
    const auto it = std::find_if(
        sequence.begin(), sequence.end(), [&](const YAML::Node& entry) { return yaml_equal(entry, node); });
    return it == sequence.end() ? std::nullopt : std::optional<size_t>(std::distance(sequence.begin(), it));
}

// Fatal unless every chip's descriptor (`paths`, by chip id) is the package's with only `eth`,
// `keraunos.cores` and `dram_views` narrowed to entries the package has, each listed once, and no Ethernet core or
// programmable DRAM view is in two chips' descriptors. With that, no chip resets or loads a core of another, and
// everything UMD builds from the package descriptor holds for each chip.
void check_chip_soc_descs(const std::map<tt::ChipId, std::string>& paths, const std::string& package_path) {
    // An entry is known by its kind and its index in the package's list, so key order in a file does not matter.
    using Entry = std::pair<std::string_view, size_t>;
    const YAML::Node package = YAML::LoadFile(package_path);
    std::map<Entry, tt::ChipId> owner;
    for (const auto& [id, path] : paths) {
        const YAML::Node chip = YAML::LoadFile(path);
        TT_FATAL(
            chip.IsMap(),
            "Chip {} descriptor {} differs from the package descriptor {} in key {}",
            id,
            path,
            package_path,
            "(the document is not a map)");
        // Fatal unless maps `ours` and `theirs` hold the same keys with equal values. A key in `narrowed` may differ in
        // value: it is in both or in neither, as the same kind of node (scalar, sequence or map).
        const auto check_keys_equal = [&](const YAML::Node& ours,
                                          const YAML::Node& theirs,
                                          std::initializer_list<std::string_view> narrowed,
                                          const std::string& prefix) {
            const auto same_kind = [](const YAML::Node& a, const YAML::Node& b) {
                return a.IsDefined() == b.IsDefined() && (!a.IsDefined() || a.Type() == b.Type());
            };
            for (const YAML::Node& keys_of : {ours, theirs}) {
                for (const auto& entry : keys_of) {
                    const std::string& key = entry.first.Scalar();
                    TT_FATAL(
                        std::find(narrowed.begin(), narrowed.end(), key) != narrowed.end()
                            ? same_kind(ours[key], theirs[key])
                            : yaml_equal(ours[key], theirs[key]),
                        "Chip {} descriptor {} differs from the package descriptor {} in key {}",
                        id,
                        path,
                        package_path,
                        prefix + key);
                }
            }
        };
        check_keys_equal(chip, package, {"eth", "keraunos", "dram_views"}, "");
        check_keys_equal(chip["keraunos"], package["keraunos"], {"cores"}, "keraunos.");
        std::set<Entry> listed;
        // The package's index of `node`; fatal when the package lacks it or the chip lists it twice.
        const auto package_entry = [&](std::string_view kind, const YAML::Node& node, const YAML::Node& package_list) {
            const std::optional<size_t> index = yaml_index(package_list, node);
            TT_FATAL(
                index.has_value(),
                "Chip {} descriptor {}: {} {} is not the package descriptor's",
                id,
                path,
                kind,
                yaml_flow(node));
            TT_FATAL(
                listed.emplace(kind, *index).second,
                "Chip {} descriptor {} lists {} {} twice",
                id,
                path,
                kind,
                yaml_flow(node));
            return Entry{kind, *index};
        };
        const auto claim = [&](const Entry& entry, const YAML::Node& node) {
            const auto [it, added] = owner.emplace(entry, id);
            TT_FATAL(added, "Chips {} and {} both list {} {}", it->second, id, entry.first, yaml_flow(node));
        };
        for (const auto& core : chip["eth"]) {
            claim(package_entry("Ethernet core", core, package["eth"]), core);
        }
        const YAML::Node cores = chip["keraunos"] ? chip["keraunos"]["cores"] : YAML::Node();
        for (const auto& entry : cores) {
            package_entry("keraunos.cores entry", entry, package["keraunos"]["cores"]);
            TT_FATAL(
                yaml_index(chip["eth"], entry["core"]).has_value(),
                "Chip {} descriptor {}: keraunos.cores entry {} names a core its eth list lacks",
                id,
                path,
                yaml_flow(entry));
        }
        size_t programmable_views = 0;
        for (const auto& view : chip["dram_views"]) {
            const Entry entry = package_entry("DRAM view", view, package["dram_views"]);
            if (view["programmable"] && view["programmable"].as<bool>()) {
                claim(entry, view);
                programmable_views++;
            }
        }
        // metal_SocDescriptor keeps only the programmable views' cores when there is one, and every DRAM core
        // otherwise.
        TT_FATAL(
            programmable_views > 0,
            "Chip {} descriptor {} lists no programmable DRAM view; every DRAM core of the package would be its own",
            id,
            path);
    }
}

// TT_METAL_EMU_CLUSTER_DESC on EmuAxi, the mock cluster descriptor path otherwise; empty when unset.
const std::string& test_cluster_desc_path(const tt::llrt::RunTimeOptions& rtoptions) {
    return rtoptions.get_target_device() == tt::TargetDevice::EmuAxi ? rtoptions.get_emu_cluster_desc_path()
                                                                     : rtoptions.get_mock_cluster_desc_path();
}

// Metal's SoC descriptor of each chip on Mock and EmuAxi, by chip id: the cluster descriptor's `chip_soc_descs`, a
// relative path resolved against that file's directory; each narrows the package descriptor TT_METAL_EMU_SOC_DESC.
// Empty on other targets or without the key. Fatal when the map is malformed or names a missing file, or the package
// is unset or not Quasar.
std::map<tt::ChipId, std::string> chip_soc_descs(const tt::llrt::RunTimeOptions& rtoptions) {
    const std::string& file = test_cluster_desc_path(rtoptions);
    if (file.empty() || (rtoptions.get_target_device() != tt::TargetDevice::Mock &&
                         rtoptions.get_target_device() != tt::TargetDevice::EmuAxi)) {
        return {};
    }
    const YAML::Node node = YAML::LoadFile(file)["chip_soc_descs"];
    if (!node) {
        return {};
    }
    const std::string& package = rtoptions.get_emu_soc_desc_path();
    TT_FATAL(
        !package.empty(),
        "Cluster descriptor {} names chip SoC descriptors (chip_soc_descs): TT_METAL_EMU_SOC_DESC must name the "
        "package descriptor they narrow",
        file);
    // An Ethernet core's translated coordinate is its NOC0 coordinate on Quasar only; elsewhere UMD, on the package
    // descriptor, could resolve a chip descriptor's core to another tile.
    const tt::ARCH arch = tt::umd::SocDescriptor::get_arch_from_soc_descriptor_path(package);
    TT_FATAL(
        arch == tt::ARCH::QUASAR,
        "Cluster descriptor {} names chip SoC descriptors on architecture {}; they are read on Quasar only",
        file,
        arch);
    TT_FATAL(
        node.IsMap(),
        "Cluster descriptor {}: chip_soc_descs is {}, not a map of chip id to SoC descriptor path",
        file,
        yaml_flow(node));
    std::map<tt::ChipId, std::string> paths;
    for (const auto& entry : node) {
        tt::ChipId id = -1;
        TT_FATAL(
            YAML::convert<tt::ChipId>::decode(entry.first, id) && id >= 0 && entry.second.IsScalar() &&
                !entry.second.Scalar().empty(),
            "Cluster descriptor {}: chip_soc_descs entry {}: {} is not a chip id and a path",
            file,
            yaml_flow(entry.first),
            yaml_flow(entry.second));
        TT_FATAL(!paths.contains(id), "Cluster descriptor {}: chip_soc_descs lists chip {} twice", file, id);
        std::filesystem::path path = entry.second.Scalar();
        if (path.is_relative()) {
            path = std::filesystem::path(file).parent_path() / path;
        }
        TT_FATAL(
            std::filesystem::exists(path),
            "Cluster descriptor {}: chip {} SoC descriptor {} does not exist",
            file,
            id,
            path.string());
        paths.emplace(id, path.string());
    }
    return paths;
}

// Loads a cluster descriptor YAML (a mock or test cluster descriptor). Throws when the path is empty or does not load.
std::unique_ptr<tt::umd::ClusterDescriptor> load_cluster_desc(const std::string& path) {
    TT_FATAL(!path.empty(), "No cluster descriptor path set");
    std::unique_ptr<tt::umd::ClusterDescriptor> cluster_desc = tt::umd::ClusterDescriptor::create_from_yaml(path);
    TT_FATAL(cluster_desc != nullptr, "Failed to load cluster descriptor from {}", path);
    return cluster_desc;
}

// Whether [addr, addr + size) lies entirely in the core's L1 or DRAM bank, where nothing is a register.
bool is_in_core_memory(
    const tt::umd::SocDescriptor& soc_desc, const tt::umd::CoreCoord& core, uint64_t addr, uint64_t size) {
    uint64_t memory_size = 0;
    switch (core.core_type) {
        case tt::CoreType::TENSIX:
        case tt::CoreType::WORKER: memory_size = soc_desc.worker_l1_size; break;
        case tt::CoreType::ETH:
        case tt::CoreType::ACTIVE_ETH:
        case tt::CoreType::IDLE_ETH: memory_size = soc_desc.eth_l1_size; break;
        case tt::CoreType::DRAM: memory_size = soc_desc.dram_bank_size; break;
        default: return false;
    }
    return (addr < memory_size) && (size <= (memory_size - addr));
}

std::pair<std::string, uint32_t> parse_host_port(const std::string& endpoint, const char* env_var) {
    const size_t colon = endpoint.rfind(':');
    TT_FATAL(
        colon != std::string::npos && colon != 0 && colon + 1 < endpoint.size(),
        "{} must be host:port, got '{}'",
        env_var,
        endpoint);
    unsigned long port = 0;
    try {
        port = std::stoul(endpoint.substr(colon + 1));
    } catch (const std::exception& e) {
        TT_THROW("Invalid {} '{}': {}", env_var, endpoint, e.what());
    }
    TT_FATAL(port > 0 && port <= 65535, "Invalid port in {} '{}'", env_var, endpoint);
    return {endpoint.substr(0, colon), static_cast<uint32_t>(port)};
}

}  // namespace
namespace tt {

std::unordered_set<ChipId> Cluster::simulator_target_devices(const std::filesystem::path& simulator_dir, tt::ARCH arch) {
    // Open every chip UMD discovery finds for wh/bh.
    const bool umd_discovers_topology = simulator_dir.extension() == ".so" && arch != tt::ARCH::QUASAR;
    std::error_code error;  // An unreadable directory counts as no layout, rather than throwing.
    // A simulation server's directory (UMD sim_server) serves every chip of its host's cluster: open them all, as the
    // host process would.
    const bool simulation_server = std::filesystem::exists(simulator_dir / "tt-umd-sim-0.sock", error);
    if (umd_discovers_topology || simulation_server ||
        std::filesystem::exists(simulator_dir / "ip_layout.yaml", error)) {
        return {};
    }
    return {0};
}

tt::tt_metal::ClusterType Cluster::get_cluster_type_from_cluster_desc(
    const llrt::RunTimeOptions& rtoptions, const umd::ClusterDescriptor* cluster_desc) {
    std::unique_ptr<umd::ClusterDescriptor> temp_cluster_desc = nullptr;
    if (cluster_desc == nullptr) {
        // Descriptor-less simulator callers have no topology to classify. Preserve the legacy architecture-only
        // simulator types for that fallback, but prefer a supplied/discovered descriptor below so direct simulation
        // is classified the same way as silicon (for example, a discovered two-chip N300 remains an N300).
        if (rtoptions.get_simulator_enabled()) {
            auto arch = tt::tt_metal::get_simulator_architecture(rtoptions.get_simulator_path());
            if (arch == tt::ARCH::WORMHOLE_B0) {
                return tt::tt_metal::ClusterType::SIMULATOR_WORMHOLE_B0;
            }
            if (arch == tt::ARCH::BLACKHOLE) {
                return tt::tt_metal::ClusterType::SIMULATOR_BLACKHOLE;
            }
            if (arch == tt::ARCH::QUASAR) {
                return tt::tt_metal::ClusterType::SIMULATOR_QUASAR;
            }
            return tt::tt_metal::ClusterType::INVALID;
        }
        const std::string& cluster_desc_path = test_cluster_desc_path(rtoptions);
        temp_cluster_desc = !cluster_desc_path.empty() ? load_cluster_desc(cluster_desc_path)
                                                       : tt::umd::Cluster::create_cluster_descriptor();
        cluster_desc = temp_cluster_desc.get();
    }
    tt::tt_metal::ClusterType cluster_type = tt::tt_metal::ClusterType::INVALID;

    const auto num_chips = cluster_desc->get_all_chips().size();
    TT_FATAL(num_chips > 0, "No chips detected in the cluster");
    const auto board_type = cluster_desc->get_board_type(*cluster_desc->get_all_chips().begin());
    bool all_same_board = true;
    for (const auto& chip_id : cluster_desc->get_all_chips()) {
        if (cluster_desc->get_board_type(chip_id) != board_type) {
            all_same_board = false;
            break;
        }
    }

    if (all_same_board) {
        if (board_type == BoardType::N300) {
            if (num_chips == 8) {
                cluster_type = tt::tt_metal::ClusterType::T3K;
                // Basic check to determine if the cluster is a T3K cluster
                // MMIO chips should have 3 connections to other chips, remote chips should have 2 connections to other
                // chips
                for (const auto& [chip_id, connections] : cluster_desc->get_ethernet_connections()) {
                    std::unordered_set<ChipId> remote_chips;
                    for (const auto& [channel, remote_chip_and_channel] : connections) {
                        remote_chips.insert(std::get<0>(remote_chip_and_channel));
                    }
                    if (cluster_desc->is_chip_mmio_capable(chip_id)) {
                        if (remote_chips.size() != 3) {
                            cluster_type = tt::tt_metal::ClusterType::N300;
                            break;
                        }
                    } else {
                        if (remote_chips.size() != 2) {
                            cluster_type = tt::tt_metal::ClusterType::N300;
                            break;
                        }
                    }
                }
            } else if (num_chips == 4) {
                cluster_type = tt::tt_metal::ClusterType::N300_2x2;

                // Expect every chip to have exactly two remote connections
                for (const auto& [chip_id, connections] : cluster_desc->get_ethernet_connections()) {
                    std::unordered_set<ChipId> remote_chips;
                    for (const auto& [channel, remote_chip_and_channel] : connections) {
                        remote_chips.insert(std::get<0>(remote_chip_and_channel));
                    }
                    if (remote_chips.size() != 2) {
                        cluster_type = tt::tt_metal::ClusterType::N300;
                        break;
                    }
                }
            } else {
                cluster_type = tt::tt_metal::ClusterType::N300;
            }
        } else if (board_type == BoardType::N150) {
            cluster_type = tt::tt_metal::ClusterType::N150;
        } else if (board_type == BoardType::P100) {
            if (num_chips == 1) {
                cluster_type = tt::tt_metal::ClusterType::P100;
            } else {
                log_warning(tt::LogDevice, "Using CUSTOM cluster type for P100 board with {} chips", num_chips);
                cluster_type = tt::tt_metal::ClusterType::CUSTOM;
            }
        } else if (board_type == BoardType::P150) {
            if (num_chips == 1) {
                cluster_type = tt::tt_metal::ClusterType::P150;
            } else if (num_chips == 2) {
                cluster_type = tt::tt_metal::ClusterType::P150_X2;
            } else if (num_chips == 4) {
                cluster_type = tt::tt_metal::ClusterType::P150_X4;
            } else if (num_chips == 8) {
                cluster_type = tt::tt_metal::ClusterType::P150_X8;
            } else {
                log_warning(tt::LogDevice, "Using CUSTOM cluster type for P150 board with {} chips", num_chips);
                cluster_type = tt::tt_metal::ClusterType::CUSTOM;
            }
        } else if (board_type == BoardType::P300) {
            // PCIe is enabled to both chips on the P300 board
            if (num_chips == 2) {
                cluster_type = tt::tt_metal::ClusterType::P300;
            } else if (num_chips == 4) {
                cluster_type = tt::tt_metal::ClusterType::P300_X2;
            } else {
                log_warning(tt::LogDevice, "Using CUSTOM cluster type for P300 board with {} chips", num_chips);
                cluster_type = tt::tt_metal::ClusterType::CUSTOM;
            }
        } else if (board_type == BoardType::UBB) {
            cluster_type = tt::tt_metal::ClusterType::GALAXY;
        } else if (board_type == BoardType::UBB_BLACKHOLE) {
            cluster_type = tt::tt_metal::ClusterType::BLACKHOLE_GALAXY;
        }
    }
    return cluster_type;
}

bool Cluster::is_base_routing_fw_enabled(tt::tt_metal::ClusterType cluster_type) {
    // Ideally we should get the routing enabled/disabled from a config in L1
    return (
        cluster_type == tt::tt_metal::ClusterType::INVALID || cluster_type == tt::tt_metal::ClusterType::N150 ||
        cluster_type == tt::tt_metal::ClusterType::N300 || cluster_type == tt::tt_metal::ClusterType::T3K ||
        cluster_type == tt::tt_metal::ClusterType::N300_2x2);
}

bool Cluster::is_iommu_enabled() const { return this->iommu_enabled_; }

bool Cluster::needs_d2h_hugepage_fallback() const {
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    return !this->hal_->get_supports_64_bit_pcie_addressing() && !this->iommu_enabled_;
}

bool Cluster::is_read_only_page_pinning_supported() const { return this->read_only_page_pinning_supported_; }

Cluster::Cluster(llrt::RunTimeOptions& rtoptions) : rtoptions_(rtoptions) {
    ZoneScoped;
    log_info(tt::LogDevice, "Opening user mode device driver");

    this->detect_arch_and_target();
    // Fixed for the cluster's lifetime, as on silicon: an emulated chip runs metal's dispatch firmware when the
    // cluster opens in fast dispatch. A later change of the dispatch mode does not move it while FD queues exist.
    this->runs_dispatch_firmware_ =
        this->target_type_ != tt::TargetDevice::Mock &&
        (this->target_type_ != tt::TargetDevice::Emule || this->rtoptions_.get_fast_dispatch());

    this->initialize_device_drivers();

#if defined(TT_UMD_BUILD_SIMULATION)
    if (this->target_type_ == tt::TargetDevice::Simulator) {
        // A simulation server's directory doesn't say whether its host runs ttsim or an RTL build; the connection UMD
        // opened does.
        const auto connection = this->driver_->get_simulation_connection();
        rtoptions.set_simulation_backend_is_ttsim(
            connection.has_value() && connection->backend == umd::SimulationBackendType::TTSIM);
    }
#endif

    this->initialize_ethernet_cores_router_mode();

    TT_FATAL(this->driver_, "UMD cluster object must be initialized and available");
    auto& cluster_desc = (*(this->driver_->get_cluster_description()));
    this->tunnels_from_mmio_device = llrt::discover_tunnels_from_mmio_device(cluster_desc);

    // Emulated fast dispatch runs each chip's dispatch kernels on that chip, as on an MMIO chip: it has no ethernet
    // tunnel or fabric to reach a remote chip's dispatch through, so a cluster with remote chips is not supported.
    if (this->target_type_ == tt::TargetDevice::Emule && this->runs_dispatch_firmware_) {
        for (ChipId chip_id : cluster_desc.get_all_chips()) {
            TT_FATAL(
                cluster_desc.is_chip_mmio_capable(chip_id),
                "Emulated fast dispatch needs every chip to be MMIO-capable, but chip {} of the cluster descriptor is "
                "remote. Use slow dispatch (TT_METAL_SLOW_DISPATCH_MODE=1) or a descriptor without remote chips.",
                chip_id);
        }
    }

    if (this->target_type_ != tt::TargetDevice::Mock && this->target_type_ != tt::TargetDevice::Emule) {
        this->assert_risc_reset();
    }
}

void Cluster::detect_arch_and_target() {
    this->target_type_ = rtoptions_.get_target_device();

    this->arch_ = tt_metal::get_platform_architecture(rtoptions_);

    if (this->target_type_ == tt::TargetDevice::Mock) {
        log_warning(tt::LogDevice, "Currently using mock cluster descriptor, all device driver calls will be mocked");
    }
    if (this->target_type_ == tt::TargetDevice::Emule) {
        log_warning(tt::LogDevice, "Using emulated device mode with memory-backed I/O");
    }
    if (this->target_type_ == tt::TargetDevice::EmuAxi) {
        log_warning(tt::LogDevice, "Using chippy emu_axi device mode");
    }
    if (this->target_type_ == tt::TargetDevice::GrendelJtag) {
        log_warning(tt::LogDevice, "Using Grendel JTAG attach mode");
    }

    TT_FATAL(
        this->target_type_ == tt::TargetDevice::Silicon || this->target_type_ == tt::TargetDevice::Simulator ||
            this->target_type_ == tt::TargetDevice::Mock || this->target_type_ == tt::TargetDevice::Emule ||
            this->target_type_ == tt::TargetDevice::EmuAxi || this->target_type_ == tt::TargetDevice::GrendelJtag,
        "Target type={} is not supported",
        this->target_type_);
}

// TODO: remove this when we deprecate TG
bool Cluster::is_galaxy_cluster() const { return false; }

bool Cluster::is_ubb_galaxy() const { return Cluster::is_ubb_galaxy(this->cluster_type_); }

bool Cluster::runs_dispatch_firmware() const { return this->runs_dispatch_firmware_; }

tt::tt_metal::ClusterType Cluster::get_cluster_type() const { return this->cluster_type_; }

BoardType Cluster::get_board_type(ChipId chip_id) const { return this->get_cluster_desc()->get_board_type(chip_id); }

bool Cluster::is_base_routing_fw_enabled() const { return Cluster::is_base_routing_fw_enabled(this->cluster_type_); }

void Cluster::generate_cluster_descriptor() {
    this->cluster_type_ =
        Cluster::get_cluster_type_from_cluster_desc(this->rtoptions_, this->get_cluster_desc());
    if (this->cluster_type_ == tt::tt_metal::ClusterType::CUSTOM) {
        TT_FATAL(
            this->rtoptions_.is_custom_fabric_mesh_graph_desc_path_specified(),
            "Custom fabric mesh graph descriptor path must be specified for CUSTOM cluster type");
    }
    if (this->target_type_ == TargetDevice::Simulator || this->target_type_ == TargetDevice::Mock ||
        this->target_type_ == TargetDevice::Emule) {
        return;
    }

    if (this->arch_ == tt::ARCH::BLACKHOLE) {
        TT_FATAL(
            this->get_cluster_desc()->get_noc_translation_table_en().at(0),
            "Running Metal on Blackhole requires FW >= 80.18.0.0");
    }
}

void Cluster::validate_harvesting_masks() const {
    // Metal expects all chips to have same number of harvested cores for a given core type
    std::optional<HarvestingMasks> harvesting_mask_tracker = std::nullopt;
    for (const auto device_id : this->user_exposed_chip_ids()) {
        HarvestingMasks masks = sdesc_per_chip_.at(device_id).harvesting_masks;
        if (!harvesting_mask_tracker.has_value()) {
            harvesting_mask_tracker = masks;
        } else {
            TT_FATAL(
                std::popcount(masks.tensix_harvesting_mask) ==
                    std::popcount(harvesting_mask_tracker->tensix_harvesting_mask),
                "Number of harvested Tensix mismatch across devices");
            TT_FATAL(
                std::popcount(masks.dram_harvesting_mask) ==
                    std::popcount(harvesting_mask_tracker->dram_harvesting_mask),
                "Number of harvested Dram mismatch across devices");
            TT_FATAL(
                std::popcount(masks.eth_harvesting_mask) == std::popcount(harvesting_mask_tracker->eth_harvesting_mask),
                "Number of harvested Eth mismatch across devices");
            TT_FATAL(
                std::popcount(masks.pcie_harvesting_mask) ==
                    std::popcount(harvesting_mask_tracker->pcie_harvesting_mask),
                "Number of harvested Pcie mismatch across devices");
        }
    }
}

void Cluster::initialize_device_drivers() {
    this->open_driver();
    this->generate_cluster_descriptor();
    this->get_metal_desc_from_tt_desc();
    this->validate_harvesting_masks();

    for (const auto& [mmio_device_id, controlled_devices] : this->get_cluster_desc()->get_chips_grouped_by_closest_mmio()) {
        this->assign_mem_channels_to_devices(mmio_device_id, controlled_devices);
    }

    umd::DeviceParams default_params;
    this->start_driver(default_params);

    this->apply_tdp_limit_override();

    // Cache IOMMU status (expensive to query repeatedly)
    this->iommu_enabled_ = false;
    this->read_only_page_pinning_supported_ = false;
    if (this->target_type_ == tt::TargetDevice::Silicon) {
        const auto& mmio_ids = this->driver_->get_target_mmio_device_ids();
        if (!mmio_ids.empty()) {
            ChipId mmio_id = *mmio_ids.begin();
            // Ask through the same allocator map_sysmem_buffer() goes through, rather than re-deriving the
            // IOMMU and KMD version gates here.
            if (auto* allocator = this->driver_->get_chip(mmio_id)->get_system_memory_allocator()) {
                this->iommu_enabled_ = allocator->is_user_buffer_mapping_supported();
                this->read_only_page_pinning_supported_ = allocator->is_read_only_page_pinning_supported();
            }
        }
    }
}

void Cluster::apply_tdp_limit_override() {
    const std::optional<uint32_t> tdp_limit_watts = this->rtoptions_.get_tdp_limit_watts();
    if (!tdp_limit_watts.has_value() || this->target_type_ != TargetDevice::Silicon) {
        return;
    }

    // The limit applies per ASIC, so it is set on every chip that this process drives over PCIe. It
    // outlives this process: firmware drops it on chip reset, and nothing else restores it.
    for (const ChipId mmio_device_id : this->driver_->get_target_mmio_device_ids()) {
        try {
            // Silicon only, so the chip is backed by a real TTDevice rather than a null mock one.
            umd::TTDevice* tt_device = this->driver_->get_chip(mmio_device_id)->get_tt_device();
            if (tdp_limit_watts.value() == llrt::TDP_LIMIT_RESTORE_DEFAULT_SENTINEL) {
                umd::restore_default_tdp_limit(tt_device);
            } else {
                umd::set_tdp_limit(tt_device, tdp_limit_watts.value());
            }
            // Read back rather than echo: the board default is only known once firmware applies it.
            log_info(
                tt::LogDevice,
                "TT_METAL_TDP_LIMIT_WATTS: firmware TDP limit on chip {} is now {} W",
                mmio_device_id,
                tt_device->get_firmware_info_provider()->get_tdp_limit());
        } catch (const std::exception& e) {
            // Capping power is optional: an unsupported architecture, firmware too old to take the
            // message, or a limit firmware rejects must not fail the run. UMD carries the detail.
            log_warning(
                tt::LogDevice,
                "TT_METAL_TDP_LIMIT_WATTS: leaving the firmware TDP limit on chip {} as it is: {}",
                mmio_device_id,
                e.what());
        }
    }
}

void Cluster::assert_risc_reset() { this->driver_->assert_risc_reset(); }

void Cluster::assign_mem_channels_to_devices(
    ChipId mmio_device_id, const std::unordered_set<ChipId>& controlled_device_ids) {
    // g_MAX_HOST_MEM_CHANNELS (4) is defined in tt::umd::Cluster and denotes the max number of host memory channels per
    // MMIO device Metal currently assigns 1 channel per device. See https://github.com/tenstorrent/tt-metal/issues/4087
    // One WH gateway should have 8 remote devices in its control group.
    TT_ASSERT(controlled_device_ids.size() <= 9, "Unable to assign each device to its own host memory channel!");
    uint16_t channel = 0;
    this->device_to_host_mem_channel_[mmio_device_id] = channel++;
    for (const ChipId& device_id : controlled_device_ids) {
        if (device_id == mmio_device_id) {
            continue;
        }
        this->device_to_host_mem_channel_[device_id] = channel++;
        if ((channel + 1) % 4 == 0) {
            channel++;
        }
    }
}

void Cluster::get_metal_desc_from_tt_desc() {
    // UMD has no device descriptor path when it uses an arch-default soc descriptor (silicon, or a ttsim image that
    // ships no soc_descriptor.yaml); only then does metal_SocDescriptor read its dram_views from Metal's YAML. A
    // descriptor UMD loaded from a YAML, as for IP clients' silicon, keeps its own path.
    std::string default_dram_metadata_yaml;
    if (this->target_type_ == TargetDevice::Silicon || this->target_type_ == TargetDevice::Simulator) {
        default_dram_metadata_yaml = get_soc_description_file(this->arch_, this->target_type_, rtoptions_);
    }
    // The 1x3, 2x3 and 2x3_DISPATCH emulator models back less DRAM than their soc descriptor declares, unless
    // the descriptor declares the full 2 GiB DRAM tile. They are recognised by the
    // simulator directory name and their DRAM size is clamped to what they back, unless
    // TT_METAL_SIMULATOR_DRAM_UNCAPPED=1 asks for the descriptor's size.
    const tt_metal::quasar_emu::ModelInfo* emulator_model = nullptr;
    std::string simulator_name;
    const bool dram_uncapped = rtoptions_.get_simulator_dram_uncapped();
    if (this->target_type_ == TargetDevice::Simulator && this->arch_ == tt::ARCH::QUASAR) {
        simulator_name = rtoptions_.get_simulator_name();
        emulator_model = tt_metal::quasar_emu::find_model(simulator_name);
        if (emulator_model == nullptr && (dram_uncapped || !simulator_name.ends_with(".so"))) {
            log_info(
                tt::LogDevice,
                "Quasar simulator '{}' is not a listed emulator model; DRAM size taken from its soc descriptor{}",
                simulator_name,
                dram_uncapped ? " (TT_METAL_SIMULATOR_DRAM_UNCAPPED: no clamp to lift on this model)" : "");
        }
    }
    // With chip_soc_descs in the cluster descriptor, UMD holds the package descriptor for every chip and Metal's
    // copy of chip i is built from entry i.
    const auto chip_ids = this->driver_->get_target_device_ids();
    if (!chip_soc_desc_paths_.empty()) {
        const std::string& file = test_cluster_desc_path(rtoptions_);
        for (const auto& [id, path] : chip_soc_desc_paths_) {
            TT_FATAL(
                this->get_cluster_desc()->get_all_chips().contains(id),
                "Cluster descriptor {}: chip_soc_descs names chip {}, which the descriptor does not have",
                file,
                id);
        }
        for (const auto& id : chip_ids) {
            TT_FATAL(
                chip_soc_desc_paths_.contains(id),
                "Cluster descriptor {}: chip_soc_descs has no descriptor for chip {}",
                file,
                id);
            const size_t eth_harvesting_mask = this->get_cluster_desc()->get_harvesting_masks(id).eth_harvesting_mask;
            TT_FATAL(
                eth_harvesting_mask == 0,
                "Chip {} has Ethernet harvesting mask {:#x}; a descriptor a chip takes none",
                id,
                eth_harvesting_mask);
        }
        check_chip_soc_descs(chip_soc_desc_paths_, rtoptions_.get_emu_soc_desc_path());
    }
    for (const auto& id : chip_ids) {
        const tt::umd::SocDescriptor& driver_soc = this->driver_->get_soc_descriptor(id);
        // chip_info as UMD fills it when it opens the chip.
        const tt::umd::SocDescriptor umd_soc =
            !chip_soc_desc_paths_.empty()
                ? tt::umd::SocDescriptor(
                      std::make_shared<tt::umd::SocArchDescriptor>(chip_soc_desc_paths_.at(id)),
                      tt::ChipInfo{
                          .noc_translation_enabled = driver_soc.noc_translation_enabled,
                          .harvesting_masks = driver_soc.harvesting_masks,
                          .board_type = this->get_cluster_desc()->get_board_type(id),
                          .asic_location = this->get_cluster_desc()->get_asic_location(id),
                      })
                : driver_soc;
        std::optional<std::string> dram_metadata_yaml_path;
        if ((this->target_type_ == TargetDevice::Silicon || this->target_type_ == TargetDevice::Simulator) &&
            umd_soc.get_device_descriptor_file_path().empty()) {
            dram_metadata_yaml_path = default_dram_metadata_yaml;
        }
        const bool fully_backed =
            emulator_model != nullptr && tt_metal::quasar_emu::backs_declared_dram(umd_soc.dram_bank_size);
        std::optional<uint64_t> dram_view_size_limit;
        if (emulator_model != nullptr && !fully_backed && !dram_uncapped) {
            dram_view_size_limit = emulator_model->dram_size_per_channel;
        }
        metal_SocDescriptor sdesc(
            umd_soc,
            this->get_cluster_desc()->get_board_type(id),
            this->target_type_ == TargetDevice::Silicon ? read_mrisc_noc2axi_ports(this->driver_->get_tt_device(id))
                                                        : std::nullopt,
            dram_metadata_yaml_path,
            dram_view_size_limit);
        if (dram_view_size_limit.has_value()) {
            log_info(
                tt::LogDevice,
                "Quasar emulator model '{}': DRAM limited to {} MiB per channel, the DRAM the model backs",
                simulator_name,
                sdesc.dram_view_size >> 20);
        } else if (fully_backed) {
            log_info(
                tt::LogDevice,
                "Quasar emulator model '{}': DRAM is the descriptor's {} MiB per channel, all of it backed{}",
                simulator_name,
                sdesc.dram_view_size >> 20,
                dram_uncapped ? " (TT_METAL_SIMULATOR_DRAM_UNCAPPED: no clamp to lift)" : "");
        } else if (emulator_model != nullptr) {
            log_warning(
                tt::LogDevice,
                "Quasar emulator model '{}': DRAM is the descriptor's {} MiB per channel, not the {} MiB the model "
                "backs (TT_METAL_SIMULATOR_DRAM_UNCAPPED); offsets above the backing wrap onto the low DRAM",
                simulator_name,
                sdesc.dram_view_size >> 20,
                emulator_model->dram_size_per_channel >> 20);
        }
        this->sdesc_per_chip_.emplace(id, std::move(sdesc));
    }
}

const std::unordered_map<tt::tt_metal::CoreCoord, int32_t>& Cluster::get_virtual_routing_to_profiler_flat_id(ChipId chip_id) const {
    return this->virtual_routing_to_profiler_flat_id_.at(this->get_board_type(chip_id));
}

IpVariant Cluster::get_quasar_ip_variant() const {
    return this->get_soc_desc(*this->driver_->get_target_device_ids().begin())
        .get_arch_descriptor()
        .get_ip_variant()
        .value_or(IpVariant::GRENDEL);
}

void Cluster::open_driver(const bool& /*skip_driver_allocs*/) {
    std::unique_ptr<tt::umd::Cluster> device_driver;
    if (this->target_type_ == TargetDevice::Silicon) {
        device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
            .num_host_mem_ch_per_mmio_device = std::nullopt,  // Automatically determine number of host mem channels.
            // Names the accelerator group on the descriptor discovery builds. Nullopt on bare metal,
            // where UMD falls back to gethostname(). UMD throws if this is set to an illegal id, so
            // do not pre-validate it here and keep two copies of the rule.
            .topology_discovery_options = {.cluster_id = rtoptions_.get_cluster_id()},
        });
    } else if (this->target_type_ == TargetDevice::Simulator) {
        const std::string sdesc_path = get_soc_description_file(this->arch_, this->target_type_, rtoptions_);
        std::unique_ptr<umd::ClusterDescriptor> mock_cluster_desc;
        if (!rtoptions_.get_mock_cluster_desc_path().empty()) {
            mock_cluster_desc = load_cluster_desc(rtoptions_.get_mock_cluster_desc_path());
            device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
                .chip_type = tt::umd::ChipType::SIMULATION,
                .num_host_mem_ch_per_mmio_device = 1,
                .cluster_descriptor = mock_cluster_desc.get(),
                .simulator_directory = rtoptions_.get_simulator_path(),
                .serve_simulation_devices_over_sockets = rtoptions_.get_simulator_serve_over_sockets(),
                .topology_discovery_options = {.soc_descriptor_path = sdesc_path},
            });
        } else {
            device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
                .chip_type = tt::umd::ChipType::SIMULATION,
                .num_host_mem_ch_per_mmio_device = 1,
                .target_devices = simulator_target_devices(rtoptions_.get_simulator_path(), this->arch_),
                .simulator_directory = rtoptions_.get_simulator_path(),
                .serve_simulation_devices_over_sockets = rtoptions_.get_simulator_serve_over_sockets(),
            });
        }
    } else if (this->target_type_ == TargetDevice::Mock) {
        // chip_soc_descs in the mock cluster descriptor gives the mock chips the emulator's descriptors: UMD the
        // package's (TT_METAL_EMU_SOC_DESC), and Metal its own of each chip (get_metal_desc_from_tt_desc).
        chip_soc_desc_paths_ = chip_soc_descs(rtoptions_);
        const std::string sdesc_path = chip_soc_desc_paths_.empty()
                                           ? get_soc_description_file(this->arch_, this->target_type_, rtoptions_)
                                           : rtoptions_.get_emu_soc_desc_path();
        // If a cluster descriptor was not provided via constructor, and mock is enabled via rtoptions,
        // load it from the YAML path and pass it into UMD for mock initialization.
        auto mock_cluster_desc = load_cluster_desc(rtoptions_.get_mock_cluster_desc_path());

        device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
            .chip_type = tt::umd::ChipType::MOCK,
            .cluster_descriptor = mock_cluster_desc.get(),
            .topology_discovery_options = {.soc_descriptor_path = sdesc_path},
        });
    } else if (this->target_type_ == TargetDevice::Emule) {
#ifdef TT_METAL_USE_EMULE
        const std::string sdesc_path = get_soc_description_file(this->arch_, this->target_type_, rtoptions_);
        auto mock_cluster_desc = load_cluster_desc(rtoptions_.get_mock_cluster_desc_path());

        device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
            .chip_type = tt::umd::ChipType::SWEMULE,
            .cluster_descriptor = mock_cluster_desc.get(),
            .topology_discovery_options = {.soc_descriptor_path = sdesc_path},
        });
#else
        TT_FATAL(false, "TargetDevice::Emule requires building with TT_METAL_USE_EMULE=ON");
#endif
    } else if (this->target_type_ == TargetDevice::EmuAxi) {
        const auto [host, port] = parse_host_port(rtoptions_.get_emu_server(), "TT_METAL_EMU_SERVER");
        // A test cluster descriptor (TT_METAL_EMU_CLUSTER_DESC) presents the package as several chips.
        const std::string& cluster_desc_path = rtoptions_.get_emu_cluster_desc_path();
        auto test_cluster_desc = !cluster_desc_path.empty() ? load_cluster_desc(cluster_desc_path)
                                                            : std::unique_ptr<umd::ClusterDescriptor>{};
        // Its chip_soc_descs is checked before UMD connects to the emulator.
        chip_soc_desc_paths_ = chip_soc_descs(rtoptions_);
        device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
            .chip_type = tt::umd::ChipType::EMU_AXI,
            .num_host_mem_ch_per_mmio_device = 0,
            .target_devices = test_cluster_desc ? std::unordered_set<tt::ChipId>{} : std::unordered_set<tt::ChipId>{0},
            .cluster_descriptor = test_cluster_desc.get(),
            .emu_host = host,
            .emu_port = port,
            // Chippy owns clock, cold reset, CCE remap, GDDR, and (on mmk) the D2D
            // links before Metal attaches. INIT on the SiVal server re-asserts reset
            // and drops that bring-up.
            .emu_skip_init = true,
            .topology_discovery_options = {.soc_descriptor_path = rtoptions_.get_emu_soc_desc_path()},
        });
    } else if (this->target_type_ == TargetDevice::GrendelJtag) {
        const auto [host, port] = parse_host_port(rtoptions_.get_grendel_jtag_server(), "TT_METAL_GRENDEL_JTAG_SERVER");
        device_driver = std::make_unique<tt::umd::Cluster>(tt::umd::ClusterOptions{
            .chip_type = tt::umd::ChipType::GRENDEL_JTAG,
            .num_host_mem_ch_per_mmio_device = 0,
            .target_devices = {0},
            .grendel_jtag_host = host,
            .grendel_jtag_port = port,
            .grendel_jtag_chiplet = rtoptions_.get_grendel_jtag_chiplet(),
            .grendel_jtag_use_v1 = rtoptions_.get_grendel_jtag_transport() == "jtag2axi_v1",
            .topology_discovery_options = {.soc_descriptor_path = rtoptions_.get_grendel_jtag_soc_desc_path()},
        });
    }

    this->driver_ = std::move(device_driver);
}

void Cluster::set_hal(const tt_metal::Hal* hal) {
    TT_ASSERT(this->hal_ == nullptr, "Hal is already set");
    TT_ASSERT(hal != nullptr, "Cannot set a null hal");
    TT_ASSERT(this->driver_ != nullptr, "Driver has not been created. Need to call open_driver() first.");
    this->hal_ = hal;
    this->routing_info_addr_ = hal->get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH, tt::tt_metal::HalL1MemAddrType::APP_ROUTING_INFO);
    this->num_nocs_ = hal->get_num_nocs();
    this->retrain_count_addr_ = hal->get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH, tt::tt_metal::HalL1MemAddrType::RETRAIN_COUNT);

    umd::BarrierAddressParams barrier_params;
    barrier_params.tensix_l1_barrier_base =
        hal->get_dev_addr(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::BARRIER);
    // The HAL gives the DRAM barrier as a bank offset; like every other DRAM address tt-metal hands to UMD, it is
    // reached through a DRAM view, so add that view's address offset (0 on architectures whose views start at 0).
    // UMD takes one DRAM barrier for all chips, so view 0 of the first chip's descriptor stands for all of them.
    const uint64_t dram_view_offset =
        this->sdesc_per_chip_.empty() ? 0 : this->sdesc_per_chip_.begin()->second.get_address_offset(0);
    barrier_params.dram_barrier_base = hal->get_dev_addr(tt_metal::HalDramMemAddrType::BARRIER) + dram_view_offset;

    barrier_params.eth_l1_barrier_base =
        hal->get_dev_addr(tt_metal::HalProgrammableCoreType::ACTIVE_ETH, tt_metal::HalL1MemAddrType::BARRIER);
    this->driver_->set_barrier_address_params(barrier_params);

    this->generate_virtual_to_umd_coord_mapping();
    this->generate_virtual_to_profiler_flat_id_mapping();
    this->disable_ethernet_cores_with_retrain();
    this->initialize_ethernet_sockets();
}

void Cluster::start_driver(umd::DeviceParams& device_params) const {
    device_params.init_device = true;

    TT_FATAL(!this->sdesc_per_chip_.empty(), "Descriptor must be loaded. Try open_driver()");

    // May block waiting for other processes to release the device.
    this->driver_->start_device(device_params);
}

Cluster::~Cluster() {
    log_info(tt::LogDevice, "Closing user mode device drivers");
    this->driver_->close_device();

    this->sdesc_per_chip_.clear();
    this->device_to_host_mem_channel_.clear();
    this->device_eth_routing_info_.clear();
    this->tunnels_from_mmio_device.clear();
    this->ethernet_sockets_.clear();
}

std::unordered_map<ChipId, EthCoord> Cluster::get_user_chip_ethernet_coordinates() const {
    return this->get_cluster_desc()->get_chip_locations();
}

std::unordered_map<ChipId, EthCoord> Cluster::get_all_chip_ethernet_coordinates() const {
    return this->get_cluster_desc()->get_chip_locations();
}

ChipId Cluster::get_physical_chip_id_from_eth_coord(const EthCoord& eth_coord) const {
    for (const auto& [physical_chip_id, coord] : this->get_all_chip_ethernet_coordinates()) {
        if (coord == eth_coord) {
            return physical_chip_id;
        }
    }
    TT_FATAL(false, "Physical chip id not found for eth coord");
    return 0;
}

size_t Cluster::number_of_user_devices() const {
    return this->driver_->get_target_device_ids().size();
}

std::set<ChipId> Cluster::user_exposed_chip_ids() const {
    return this->driver_->get_target_device_ids();
}

const metal_SocDescriptor& Cluster::get_soc_desc(ChipId chip) const {
    if (!this->sdesc_per_chip_.contains(chip)) {
        TT_THROW(
            "Cannot access soc descriptor for {} before device driver is initialized! Call "
            "initialize_device_driver({}) first",
            chip,
            chip);
    }
    return this->sdesc_per_chip_.at(chip);
}

void Cluster::restrict_metal_dram_cores(ChipId chip, const std::vector<tt::tt_metal::CoreCoord>& translated_cores) {
    this->sdesc_per_chip_.at(chip).restrict_metal_dram_cores(translated_cores);
}

void Cluster::generate_virtual_to_umd_coord_mapping() {
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    for (auto chip_id : this->driver_->get_target_device_ids()) {
        this->virtual_worker_cores_[chip_id] = {};
        for (const tt::umd::CoreCoord& core :
             get_soc_desc(chip_id).get_cores(CoreType::TENSIX, CoordSystem::TRANSLATED)) {
            this->virtual_worker_cores_[chip_id].insert({core.x, core.y});
        }
        this->virtual_dispatch_cores_[chip_id] = {};
        for (const tt::umd::CoreCoord& core :
             get_soc_desc(chip_id).get_cores(CoreType::DISPATCH, CoordSystem::TRANSLATED)) {
            this->virtual_dispatch_cores_[chip_id].insert({core.x, core.y});
        }
        this->virtual_eth_cores_[chip_id] = {};
        for (const tt::umd::CoreCoord& core : get_soc_desc(chip_id).get_cores(CoreType::ETH, CoordSystem::TRANSLATED)) {
            this->virtual_eth_cores_[chip_id].insert({core.x, core.y});
        }
        this->virtual_pcie_cores_[chip_id] = {};
        this->virtual_dram_cores_[chip_id] = {};
        this->virtual_dram_hw_cores_[chip_id] = {};
        if (this->arch_ == ARCH::BLACKHOLE ||
            this->hal_->has_programmable_core_type(tt_metal::HalProgrammableCoreType::DRAM)) {
            for (const tt::umd::CoreCoord& core :
                 get_soc_desc(chip_id).get_cores(CoreType::DRAM, CoordSystem::TRANSLATED)) {
                this->virtual_dram_hw_cores_[chip_id].insert({core.x, core.y});
            }
        }
        if (this->arch_ == ARCH::BLACKHOLE) {
            for (const tt::umd::CoreCoord& core :
                 get_soc_desc(chip_id).get_cores(CoreType::PCIE, CoordSystem::TRANSLATED)) {
                this->virtual_pcie_cores_[chip_id].insert({core.x, core.y});
            }

            for (uint32_t noc = 0; noc < this->num_nocs_; noc++) {
                for (auto dram_channel = 0; dram_channel < this->get_soc_desc(chip_id).get_num_dram_views();
                     dram_channel++) {
                    auto worker_dram_ep =
                        this->get_soc_desc(chip_id).get_preferred_worker_core_for_dram_view(dram_channel, noc);
                    auto eth_dram_ep =
                        this->get_soc_desc(chip_id).get_preferred_eth_core_for_dram_view(dram_channel, noc);
                    this->virtual_dram_cores_[chip_id].insert({worker_dram_ep.x, worker_dram_ep.y});
                    if (worker_dram_ep != eth_dram_ep) {
                        this->virtual_dram_cores_[chip_id].insert({eth_dram_ep.x, eth_dram_ep.y});
                    }
                }
            }
        }
    }
}

void Cluster::generate_virtual_to_profiler_flat_id_mapping() {
#if defined(TRACY_ENABLE)
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    for (auto chip_id : this->driver_->get_target_device_ids()) {
        auto board_type = this->get_board_type(chip_id);
        if (this->virtual_routing_to_profiler_flat_id_.contains(board_type)) {
            continue;
        }
        this->virtual_routing_to_profiler_flat_id_.insert({board_type, {}});
        const auto& soc_desc = this->get_soc_desc(chip_id);
        for (const auto& core_to_profiler_id : soc_desc.physical_routing_to_profiler_flat_id) {
            this->virtual_routing_to_profiler_flat_id_.at(board_type)
                .insert(
                    {this->get_virtual_coordinate_from_physical_coordinates(chip_id, core_to_profiler_id.first),
                     core_to_profiler_id.second});
        }
    }
#endif
}

bool Cluster::is_worker_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const {
    return this->virtual_worker_cores_.at(chip_id).contains(core);
}

bool Cluster::is_ethernet_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const {
    return this->virtual_eth_cores_.contains(chip_id) and this->virtual_eth_cores_.at(chip_id).contains(core);
}

bool Cluster::is_dram_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const {
    return this->virtual_dram_hw_cores_.contains(chip_id) and this->virtual_dram_hw_cores_.at(chip_id).contains(core);
}

bool Cluster::is_dispatch_core(const tt::tt_metal::CoreCoord& core, ChipId chip_id) const {
    return this->virtual_dispatch_cores_.contains(chip_id) and this->virtual_dispatch_cores_.at(chip_id).contains(core);
}

const std::unordered_set<tt::tt_metal::CoreCoord>& Cluster::get_virtual_worker_cores(ChipId chip_id) const {
    return this->virtual_worker_cores_.at(chip_id);
}

const std::unordered_set<tt::tt_metal::CoreCoord>& Cluster::get_virtual_eth_cores(ChipId chip_id) const {
    return this->virtual_eth_cores_.at(chip_id);
}

tt::tt_metal::CoreCoord Cluster::get_virtual_coordinate_from_logical_coordinates(
    ChipId chip_id, tt::tt_metal::CoreCoord logical_coord, const CoreType& core_type) const {
    // TBD: Remove when all WORKER are rewritten to TENSIX
    CoreType core_type_to_use = core_type;
    if (core_type_to_use == CoreType::WORKER) {
        core_type_to_use = CoreType::TENSIX;
    }

    // Keeping the old behavior, although UMD does define translation for other cores as well.
    if (core_type_to_use != CoreType::TENSIX && core_type != CoreType::DRAM && core_type != CoreType::ETH &&
        core_type != CoreType::DISPATCH) {
        TT_THROW("Undefined conversion for core type.");
    }

    const auto& soc_desc = this->get_soc_desc(chip_id);
    if (core_type == CoreType::DRAM) {
        return soc_desc.get_physical_dram_core_from_logical(logical_coord);
    }

    if (core_type == CoreType::DISPATCH) {
        const tt::tt_metal::CoreCoord noc0_coord =
            soc_desc.get_physical_dispatch_engine_core_from_logical(logical_coord);
        tt::umd::CoreCoord translated_coord = soc_desc.translate_coord_to(
            {noc0_coord, CoreType::DISPATCH, CoordSystem::NOC0}, CoordSystem::TRANSLATED);
        return {translated_coord.x, translated_coord.y};
    }

    tt::umd::CoreCoord translated_coord =
        soc_desc.translate_coord_to({logical_coord, core_type_to_use, CoordSystem::LOGICAL}, CoordSystem::TRANSLATED);
    return {translated_coord.x, translated_coord.y};
}

tt_cxy_pair Cluster::get_virtual_coordinate_from_logical_coordinates(
    tt_cxy_pair logical_coordinate, const CoreType& core_type) const {
    auto xy_virtual_coord = this->get_virtual_coordinate_from_logical_coordinates(
        logical_coordinate.chip, tt::tt_metal::CoreCoord(logical_coordinate.x, logical_coordinate.y), core_type);
    return tt_cxy_pair(logical_coordinate.chip, xy_virtual_coord);
}
tt::tt_metal::CoreCoord Cluster::get_virtual_coordinate_from_physical_coordinates(ChipId chip_id, tt::tt_metal::CoreCoord physical_coord) const {
    const auto& soc_desc = this->get_soc_desc(chip_id);
    tt::umd::CoreCoord translated_coord =
        soc_desc.translate_coord_to(physical_coord, CoordSystem::NOC0, CoordSystem::TRANSLATED);
    return {translated_coord.x, translated_coord.y};
}

tt::tt_metal::CoreCoord Cluster::get_physical_coordinate_from_logical_coordinates(
    ChipId chip_id, tt::tt_metal::CoreCoord logical_coord, const CoreType& core_type, bool no_warn) const {
    if (!no_warn) {
        log_warning(
            tt::LogDevice,
            "Conversion requested to Physical Coordinates. Please note that Physical Coordinates are not expected to "
            "be used in tt-metal APIs.");
    }
    const auto& soc_desc = this->get_soc_desc(chip_id);
    return soc_desc.get_physical_core_from_logical_core(logical_coord, core_type);
}

uint32_t Cluster::get_keraunos_eth_cce(ChipId chip, tt::tt_metal::CoreCoord virtual_core) const {
    if (this->arch() != tt::ARCH::QUASAR) {
        return 0;
    }
    const auto& soc = this->get_soc_desc(chip);
    const auto& keraunos = soc.get_arch_descriptor().get_keraunos();
    if (keraunos.cores.empty()) {
        return 0;
    }
    const tt_xy_pair noc0 = soc.translate_coord_to(
        tt_xy_pair(virtual_core.x, virtual_core.y), CoordSystem::TRANSLATED, CoordSystem::NOC0);
    for (const auto& core : keraunos.cores) {
        if (core.coord == noc0) {
            return core.eth_cce;
        }
    }
    return 0;
}

tt::tt_metal::CoreCoord Cluster::get_logical_ethernet_core_from_virtual(ChipId chip, tt::tt_metal::CoreCoord core) const {
    tt::umd::CoreCoord logical_core =
        get_soc_desc(chip).translate_coord_to(core, CoordSystem::TRANSLATED, CoordSystem::LOGICAL);
    return {logical_core.x, logical_core.y};
}

std::unordered_map<int, int> Cluster::get_worker_logical_to_virtual_x(ChipId chip_id) const {
    std::unordered_map<int, int> worker_logical_to_virtual_x;
    const auto& soc_desc = this->get_soc_desc(chip_id);
    for (const tt::umd::CoreCoord& logical_core : soc_desc.get_cores(CoreType::TENSIX, CoordSystem::LOGICAL)) {
        tt::umd::CoreCoord translated_core = soc_desc.translate_coord_to(logical_core, CoordSystem::TRANSLATED);
        worker_logical_to_virtual_x[logical_core.x] = translated_core.x;
    }
    return worker_logical_to_virtual_x;
}

std::unordered_map<int, int> Cluster::get_worker_logical_to_virtual_y(ChipId chip_id) const {
    std::unordered_map<int, int> worker_logical_to_virtual_y;
    const auto& soc_desc = this->get_soc_desc(chip_id);
    for (const tt::umd::CoreCoord& logical_core : soc_desc.get_cores(CoreType::TENSIX, CoordSystem::LOGICAL)) {
        tt::umd::CoreCoord translated_core = soc_desc.translate_coord_to(logical_core, CoordSystem::TRANSLATED);
        worker_logical_to_virtual_y[logical_core.y] = translated_core.y;
    }
    return worker_logical_to_virtual_y;
}

int Cluster::get_device_aiclk(const ChipId& chip_id) const {
    // Functional ttsim (.so) clock queries are unreliable; RTL sim uses a directory path and
    // metal/umd unit tests expect a non-zero AICLK (see test_dram_kernels, watcher tests).
    if (this->target_type_ == TargetDevice::Simulator && rtoptions_.is_ttsim_simulator()) {
        return 0;
    }
    return this->driver_->get_chip(chip_id)->get_clock();
}

uint32_t Cluster::get_arc_timer_heartbeat(const ChipId& chip_id) const {
    auto* tt_device = driver_->get_chip(chip_id)->get_tt_device();
    if (!tt_device) {
        return 0;
    }

    auto* fw = tt_device->get_firmware_info_provider();

    const std::optional<uint32_t> heartbeat = fw->get_heartbeat();
    return heartbeat.value_or(0);
}

bool Cluster::is_arc_telemetry_available(const ChipId& chip_id) const {
    auto* tt_device = driver_->get_chip(chip_id)->get_tt_device();
    return tt_device && tt_device->get_firmware_info_provider();
}

uint16_t Cluster::get_bus_id(ChipId chip) const { return this->get_cluster_desc()->get_bus_id(chip); }

std::optional<int> Cluster::get_physical_slot(ChipId chip) const {
    if (this->target_type_ != tt::TargetDevice::Silicon) {
        log_warning(tt::LogDevice, "get_physical_slot is not supported for non-silicon devices");
        return std::nullopt;
    }
    auto* pcie_interface = this->driver_->get_tt_device(chip)->get_pcie_interface();
    if (pcie_interface == nullptr) {
        return std::nullopt;
    }
    return pcie_interface->get_physical_slot();
}

void Cluster::deassert_risc_reset_at_core(
    const tt_cxy_pair& core, const tt::umd::RiscType& soft_resets, bool staggered_start) const {
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(core.chip);
    tt::umd::CoreCoord core_coord = soc_desc.get_coord_at(core, CoordSystem::TRANSLATED);
    this->driver_->deassert_risc_reset(core.chip, core_coord, soft_resets, staggered_start);
}

void Cluster::assert_risc_reset_at_core(const tt_cxy_pair& core, const tt::umd::RiscType& soft_resets) const {
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(core.chip);
    tt::umd::CoreCoord core_coord = soc_desc.get_coord_at(core, CoordSystem::TRANSLATED);
    this->driver_->assert_risc_reset(core.chip, core_coord, soft_resets);
}

void Cluster::release_cce_uncore_for_firmware_load(const tt_cxy_pair& core) const {
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(core.chip);
    tt::umd::CoreCoord core_coord = soc_desc.get_coord_at(core, CoordSystem::TRANSLATED);
    this->driver_->get_chip(core.chip)->release_cce_uncore_for_firmware_load(core_coord);
}

void Cluster::write_dram_vec(
    const void* mem_ptr,
    uint32_t sz_in_bytes,
    ChipId device_id,
    int dram_view,
    uint64_t addr,
    std::optional<tt::umd::IoOrdering> ordering,
    tt::umd::SysmemBuffer* pinned_src) const {
    const metal_SocDescriptor& desc_to_use = get_soc_desc(device_id);
    TT_FATAL(
        dram_view < desc_to_use.get_num_dram_views(),
        "Bounds-Error -- dram_view={} is outside of num_dram_views={}",
        dram_view,
        desc_to_use.get_num_dram_views());

    tt::tt_metal::CoreCoord dram_core_coord = desc_to_use.get_preferred_worker_core_for_dram_view(dram_view, tt_metal::NOC::NOC_0);
    tt_cxy_pair dram_core = tt_cxy_pair(device_id, dram_core_coord.x, dram_core_coord.y);
    size_t offset = desc_to_use.get_address_offset(dram_view);
    write_core(
        mem_ptr, sz_in_bytes, tt_cxy_pair(device_id, dram_core.x, dram_core.y), addr + offset, ordering, pinned_src);
}

void Cluster::read_dram_vec(void* mem_ptr, uint32_t sz_in_bytes, ChipId device_id, int dram_view, uint64_t addr) const {
    const metal_SocDescriptor& desc_to_use = get_soc_desc(device_id);
    TT_FATAL(
        dram_view < desc_to_use.get_num_dram_views(),
        "Bounds-Error -- dram_view={} is outside of num_dram_views={}",
        dram_view,
        desc_to_use.get_num_dram_views());

    tt::tt_metal::CoreCoord dram_core_coord = desc_to_use.get_preferred_worker_core_for_dram_view(dram_view, tt_metal::NOC::NOC_0);
    tt_cxy_pair dram_core = tt_cxy_pair(device_id, dram_core_coord.x, dram_core_coord.y);
    size_t offset = desc_to_use.get_address_offset(dram_view);
    read_core(mem_ptr, sz_in_bytes, tt_cxy_pair(device_id, dram_core.x, dram_core.y), addr + offset);
}

namespace {

// Currently, DMA reads/writes hang for small sizes. As a safety measure, we disable DMA for small sizes.
// TODO: Remove this once we have a proper fix for small DMA sizes.
constexpr uint32_t min_dma_size_bytes = 32;

// UMD rejects a DMA transfer whose device address or size is not a multiple of 4, so those stay on MMIO.
bool dma_transfer_shape_supported(uint32_t sz_in_bytes, uint64_t addr) {
    return addr % 4 == 0 && sz_in_bytes % 4 == 0 && sz_in_bytes >= min_dma_size_bytes;
}

}  // namespace

bool Cluster::dma_available(ChipId chip_id) const {
    return this->hal_ != nullptr && !this->rtoptions_.get_disable_dma_ops() &&
           this->get_cluster_desc()->is_chip_mmio_capable(chip_id);
}

bool Cluster::use_dma_read(ChipId chip_id, uint32_t sz_in_bytes, uint64_t addr) const {
    return this->dma_available(chip_id) && this->hal_->supports_dma_reads() &&
           dma_transfer_shape_supported(sz_in_bytes, addr);
}

bool Cluster::use_dma_write(ChipId chip_id, uint32_t sz_in_bytes, uint64_t addr, tt::umd::IoOrdering ordering) const {
    return this->dma_available(chip_id) && dma_transfer_shape_supported(sz_in_bytes, addr) &&
           sz_in_bytes >= this->hal_->get_dma_write_min_bytes(ordering);
}

void Cluster::write_core(
    const void* mem_ptr,
    uint32_t sz_in_bytes,
    tt_cxy_pair core,
    uint64_t addr,
    std::optional<tt::umd::IoOrdering> ordering,
    tt::umd::SysmemBuffer* pinned_src) const {
    if (sz_in_bytes == 0) {
        return;  // nothing to write
    }
    const ChipId chip_id = core.chip;
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);
    if (rtoptions_.get_watcher_enabled() && !rtoptions_.watcher_noc_sanitize_disabled()) {
        TT_FATAL(this->hal_ != nullptr, "HAL must be set before host NOC sanitization");
        tt::watcher_sanitize_host_noc_write(
            *this->hal_,
            soc_desc,
            this->virtual_worker_cores_.at(chip_id),
            this->virtual_eth_cores_.at(chip_id),
            this->virtual_pcie_cores_.at(chip_id),
            this->virtual_dram_cores_.at(chip_id),
            this->virtual_dram_hw_cores_.at(chip_id),
            this->virtual_dispatch_cores_.at(chip_id),
            {core.x, core.y},
            addr,
            sz_in_bytes);
    }
    tt::umd::CoreCoord core_coord = soc_desc.get_coord_at(core, CoordSystem::TRANSLATED);
    const tt::umd::IoOrdering resolved_ordering = ordering.value_or(
        core_coord.core_type == CoreType::DRAM ? tt::umd::IoOrdering::Relaxed : tt::umd::IoOrdering::Strict);

    if (this->use_dma_write(chip_id, sz_in_bytes, addr, resolved_ordering)) {
        const auto* src = static_cast<const uint8_t*>(mem_ptr);
        const auto* pinned_base = pinned_src != nullptr ? static_cast<const uint8_t*>(pinned_src->get_va()) : nullptr;
        const bool in_pinned = pinned_base != nullptr && src >= pinned_base &&
                               src + sz_in_bytes <= pinned_base + pinned_src->get_size();
        const uint64_t src_iova = in_pinned ? pinned_src->get_iova(static_cast<size_t>(src - pinned_base)) : 0;
        // The KMD maps UMD's host memory channels to the NOC from address 0 up. A zero-copy DMA whose source IOVA is
        // below the end of those windows reads the channel instead of the caller's pages, so it takes the bounce
        // buffer.
        uint64_t host_channel_windows_end = 0;
        if (in_pinned) {
            for (uint32_t channel = 0; channel < this->get_num_host_channels(chip_id); channel++) {
                host_channel_windows_end += this->get_host_channel_size(chip_id, channel);
            }
        }
        if (in_pinned && src_iova >= host_channel_windows_end) {
            // The DMA engine reads the caller's pinned pages directly; the call returns once the transfer is done.
            this->driver_->get_chip(chip_id)->get_tt_device()->dma_write_zero_copy(
                src_iova,
                addr,
                sz_in_bytes,
                tt_xy_pair{core_coord.x, core_coord.y},
                tt::umd::get_selected_noc_id());
        } else {
            this->driver_->dma_write_to_device(mem_ptr, sz_in_bytes, core.chip, core_coord, addr);
        }
    } else {
        this->driver_->write_to_device(mem_ptr, sz_in_bytes, core.chip, core_coord, addr, resolved_ordering);
    }

    if (this->get_cluster_desc()->is_chip_remote(chip_id)) {
        this->driver_->wait_for_non_mmio_flush(chip_id);
    }
}

// AIHWE-6409: a NOC read of a RoCC command-buffer register (the tile-local RoCC accelerator window) never completes
// while the command FIFO is empty, which includes every DM core in reset, and wedges the NIU. Cluster::read_core and
// Cluster::read_reg refuse a read that touches the window. A DRAM core has ordinary memory at these addresses.
static void check_quasar_rocc_window_read(
    tt::ARCH arch, tt::CoreType core_type, tt_cxy_pair target, uint64_t addr, uint64_t size_in_bytes) {
    constexpr uint64_t quasar_rocc_window_base = 0x03004000;
    constexpr uint64_t quasar_rocc_window_end = 0x0300D000;
    TT_FATAL(
        arch != tt::ARCH::QUASAR || core_type == tt::CoreType::DRAM ||
            addr + size_in_bytes <= quasar_rocc_window_base || addr >= quasar_rocc_window_end,
        "Host read of RoCC command-buffer register {:#x} on chip {} core ({}, {}) is not supported: it can hang the "
        "NOC",
        addr,
        target.chip,
        target.x,
        target.y);
}

void Cluster::read_core(void* mem_ptr, uint32_t size_in_bytes, tt_cxy_pair core, uint64_t addr) const {
    const ChipId chip_id = core.chip;
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);
    check_quasar_rocc_window_read(
        this->arch_, soc_desc.get_coord_at(core, CoordSystem::TRANSLATED).core_type, core, addr, size_in_bytes);

    if (rtoptions_.get_watcher_enabled() && !rtoptions_.watcher_noc_sanitize_disabled()) {
        TT_FATAL(this->hal_ != nullptr, "HAL must be set before host NOC sanitization");
        tt::watcher_sanitize_host_noc_read(
            *this->hal_,
            soc_desc,
            this->virtual_worker_cores_.at(chip_id),
            this->virtual_eth_cores_.at(chip_id),
            this->virtual_pcie_cores_.at(chip_id),
            this->virtual_dram_cores_.at(chip_id),
            this->virtual_dram_hw_cores_.at(chip_id),
            this->virtual_dispatch_cores_.at(chip_id),
            {core.x, core.y},
            addr,
            size_in_bytes);
    }
    tt::umd::CoreCoord core_coord = soc_desc.get_coord_at(core, CoordSystem::TRANSLATED);

    if (this->use_dma_read(chip_id, size_in_bytes, addr)) {
        this->driver_->dma_read_from_device(mem_ptr, size_in_bytes, core.chip, core_coord, addr);
    } else {
        this->driver_->read_from_device(mem_ptr, core.chip, core_coord, addr, size_in_bytes);
    }
}

void Cluster::write_core_immediate(const void* mem_ptr, uint32_t sz_in_bytes, tt_cxy_pair core, uint64_t addr) const {
    const ChipId chip_id = core.chip;
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);

    if (rtoptions_.get_watcher_enabled() && !rtoptions_.watcher_noc_sanitize_disabled()) {
        TT_FATAL(this->hal_ != nullptr, "HAL must be set before host NOC sanitization");
        tt::watcher_sanitize_host_noc_write(
            *this->hal_,
            soc_desc,
            this->virtual_worker_cores_.at(chip_id),
            this->virtual_eth_cores_.at(chip_id),
            this->virtual_pcie_cores_.at(chip_id),
            this->virtual_dram_cores_.at(chip_id),
            this->virtual_dram_hw_cores_.at(chip_id),
            this->virtual_dispatch_cores_.at(chip_id),
            {core.x, core.y},
            addr,
            sz_in_bytes);
    }

    tt::umd::CoreCoord core_coord = soc_desc.get_coord_at(core, CoordSystem::TRANSLATED);
    const bool is_remote = this->get_cluster_desc()->is_chip_remote(chip_id);
    if (is_remote && is_in_core_memory(soc_desc, core_coord, addr, sz_in_bytes)) {
        // Write combining only splits writes through a local chip's TLB window. A remote chip's writes go over
        // ethernet, where a register-width write costs one command per word, so a payload in L1 or a DRAM bank goes
        // as a block. Registers keep register-width writes.
        this->driver_->write_to_device(mem_ptr, sz_in_bytes, core.chip, core_coord, addr);
    } else {
        this->driver_->write_to_device_reg(mem_ptr, sz_in_bytes, core.chip, core_coord, addr);
    }

    if (is_remote) {
        this->driver_->wait_for_non_mmio_flush(chip_id);
    }
}

void Cluster::read_core(std::vector<uint32_t>& data, uint32_t size_in_bytes, tt_cxy_pair core, uint64_t addr) const {
    data.resize((size_in_bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
    read_core(data.data(), size_in_bytes, core, addr);
}

void Cluster::write_reg(const std::uint32_t* mem_ptr, tt_cxy_pair target, uint64_t addr) const {
    const unsigned int size_in_bytes = sizeof(uint32_t);
    int chip_id = target.chip;
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);

    if (rtoptions_.get_watcher_enabled() && !rtoptions_.watcher_noc_sanitize_disabled()) {
        TT_FATAL(this->hal_ != nullptr, "HAL must be set before host NOC sanitization");
        tt::watcher_sanitize_host_noc_write(
            *this->hal_,
            soc_desc,
            this->virtual_worker_cores_.at(chip_id),
            this->virtual_eth_cores_.at(chip_id),
            this->virtual_pcie_cores_.at(chip_id),
            this->virtual_dram_cores_.at(chip_id),
            this->virtual_dram_hw_cores_.at(chip_id),
            this->virtual_dispatch_cores_.at(chip_id),
            {target.x, target.y},
            addr,
            size_in_bytes);
    }
    tt::umd::CoreCoord target_coord = soc_desc.get_coord_at(target, CoordSystem::TRANSLATED);
    this->driver_->write_to_device_reg(mem_ptr, size_in_bytes, target.chip, target_coord, addr);
    if (this->get_cluster_desc()->is_chip_remote(chip_id)) {
        this->driver_->wait_for_non_mmio_flush(chip_id);
    }
}

void Cluster::read_reg(std::uint32_t* mem_ptr, tt_cxy_pair target, uint64_t addr) const {
    const unsigned int size_in_bytes = sizeof(uint32_t);
    int chip_id = target.chip;
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);
    check_quasar_rocc_window_read(
        this->arch_, soc_desc.get_coord_at(target, CoordSystem::TRANSLATED).core_type, target, addr, size_in_bytes);

    if (rtoptions_.get_watcher_enabled() && !rtoptions_.watcher_noc_sanitize_disabled()) {
        TT_FATAL(this->hal_ != nullptr, "HAL must be set before host NOC sanitization");
        tt::watcher_sanitize_host_noc_read(
            *this->hal_,
            soc_desc,
            this->virtual_worker_cores_.at(chip_id),
            this->virtual_eth_cores_.at(chip_id),
            this->virtual_pcie_cores_.at(chip_id),
            this->virtual_dram_cores_.at(chip_id),
            this->virtual_dram_hw_cores_.at(chip_id),
            this->virtual_dispatch_cores_.at(chip_id),
            {target.x, target.y},
            addr,
            size_in_bytes);
    }
    tt::umd::CoreCoord target_coord = soc_desc.get_coord_at(target, CoordSystem::TRANSLATED);
    this->driver_->read_from_device_reg(mem_ptr, target.chip, target_coord, addr, size_in_bytes);
}

void Cluster::noc_multicast_write(
    const void* mem_ptr, uint32_t sz_in_bytes, tt_cxy_pair core_start, tt_cxy_pair core_end, uint64_t addr) const {
    TT_FATAL(core_start.chip == core_end.chip, "core_start and core_end must be on the same chip");
    noc_multicast_write(
        mem_ptr,
        sz_in_bytes,
        core_start.chip,
        tt_xy_pair(core_start.x, core_start.y),
        tt_xy_pair(core_end.x, core_end.y),
        addr);
}

void Cluster::noc_multicast_write(
    const void* mem_ptr, uint32_t sz_in_bytes, ChipId chip_id, tt::tt_metal::CoreCoord core_start, tt::tt_metal::CoreCoord core_end, uint64_t addr)
    const {
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);

    if (rtoptions_.get_watcher_enabled() && !rtoptions_.watcher_noc_sanitize_disabled()) {
        TT_FATAL(this->hal_ != nullptr, "HAL must be set before host NOC sanitization");
        tt::watcher_sanitize_host_noc_multicast_write(
            *this->hal_,
            soc_desc,
            this->virtual_worker_cores_.at(chip_id),
            {core_start.x, core_start.y},
            {core_end.x, core_end.y},
            addr,
            sz_in_bytes);
    }

    if (this->target_type_ == tt::TargetDevice::Emule) {
        // The emulated chip has no NOC multicast: write each worker core of the rectangle, as UMD's simulation
        // backends do. Watcher sanitized the rectangle above; write_core sanitizes each core again.
        const auto& worker_cores = this->virtual_worker_cores_.at(chip_id);
        for (auto x = std::min(core_start.x, core_end.x); x <= std::max(core_start.x, core_end.x); x++) {
            for (auto y = std::min(core_start.y, core_end.y); y <= std::max(core_start.y, core_end.y); y++) {
                if (worker_cores.contains(tt::tt_metal::CoreCoord(x, y))) {
                    this->write_core(mem_ptr, sz_in_bytes, tt_cxy_pair(chip_id, x, y), addr);
                }
            }
        }
        return;
    }

    tt::umd::CoreCoord start_coord = soc_desc.get_coord_at(core_start, CoordSystem::TRANSLATED);
    tt::umd::CoreCoord end_coord = soc_desc.get_coord_at(core_end, CoordSystem::TRANSLATED);

    this->driver_->noc_multicast_write(const_cast<void*>(mem_ptr), sz_in_bytes, chip_id, start_coord, end_coord, addr);

    if (this->get_cluster_desc()->is_chip_remote(chip_id)) {
        this->driver_->wait_for_non_mmio_flush(chip_id);
    }
}

void Cluster::write_sysmem(
    const void* vec, uint32_t size_in_bytes, uint64_t addr, ChipId src_device_id, uint16_t channel) const {
    TT_ASSERT(this->get_cluster_desc()->is_chip_mmio_capable(src_device_id));
    this->driver_->write_to_sysmem(vec, size_in_bytes, addr, channel & HOST_MEM_CHANNELS_MASK, src_device_id);
}

void Cluster::read_sysmem(
    void* vec, uint32_t size_in_bytes, uint64_t addr, ChipId src_device_id, uint16_t channel) const {
    TT_ASSERT(this->get_cluster_desc()->is_chip_mmio_capable(src_device_id));
    this->driver_->read_from_sysmem(vec, addr, channel & HOST_MEM_CHANNELS_MASK, size_in_bytes, src_device_id);
}

void Cluster::advance_device_execution(ChipId device_id) const { this->driver_->advance_device_execution(device_id); }

std::unique_ptr<tt::umd::SysmemBuffer> Cluster::allocate_sysmem_buffer(
    ChipId device_id, size_t sysmem_buffer_size, bool map_to_noc) const {
    tt::umd::SystemMemoryAllocator* allocator = this->driver_->get_chip(device_id)->get_system_memory_allocator();
    if (!allocator) {
        TT_THROW("Failed to get SystemMemoryAllocator for device {}", device_id);
    }
    return allocator->allocate_buffer(sysmem_buffer_size, map_to_noc);
}

std::unique_ptr<tt::umd::SysmemBuffer> Cluster::map_sysmem_buffer(
    ChipId device_id,
    void* buffer,
    size_t sysmem_buffer_size,
    bool map_to_noc,
    tt::umd::DeviceBufferAccess device_access) const {
    tt::umd::SystemMemoryAllocator* allocator = this->driver_->get_chip(device_id)->get_system_memory_allocator();
    if (!allocator) {
        TT_THROW("Failed to get SystemMemoryAllocator for device {}", device_id);
    }
    return allocator->map_user_buffer(buffer, sysmem_buffer_size, map_to_noc, device_access);
}

std::optional<tt::umd::SemVer> Cluster::get_ethernet_firmware_version() const {
    return this->driver_->get_ethernet_firmware_version();
}

// DRAM barrier is used to implement host-to-device synchronization and should be used when all previous writes to DRAM
// need to be flushed This is needed because writes to device are not blocking unless strict TLB ordering is used
// (default ordering is posted) This barrier is intended to prevent races caused by out of order writes, specifically to
// ensure metadata and data to compute on are committed before launching kernels
void Cluster::dram_barrier(ChipId chip_id) const {
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    std::unordered_set<uint32_t> dram_channels;
    for (uint32_t channel = 0; channel < this->get_soc_desc(chip_id).get_num_dram_channels(); channel++) {
        dram_channels.insert(channel);
    }
    this->driver_->dram_membar(chip_id, dram_channels);
}

// L1 barrier is used to implement host-to-device synchronization and should be used when all previous writes to L1 need
// to be flushed This is needed because writes to device are not blocking unless strict TLB ordering is used (default
// ordering is posted) This barrier is intended to prevent races caused by out of order writes, specifically to ensure
// binaries, metadata, and data to compute on are committed before launching kernels
void Cluster::l1_barrier(ChipId chip_id) const {
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    // Sets and resets L1 barrier of all tensix cores and ethernet cores
    this->driver_->l1_membar(chip_id);
}

void Cluster::l1_barrier(ChipId chip_id, const std::set<tt::tt_metal::CoreCoord>& virtual_cores) const {
    // UMD treats an empty set as every core on the chip.
    if (virtual_cores.empty()) {
        return;
    }
    const metal_SocDescriptor& soc_desc = this->get_soc_desc(chip_id);
    std::unordered_set<tt::umd::CoreCoord> cores;
    for (const auto& core : virtual_cores) {
        cores.insert(soc_desc.get_coord_at(core, CoordSystem::TRANSLATED));
    }
    this->driver_->l1_membar(chip_id, cores);
}

uint32_t Cluster::get_num_host_channels(ChipId device_id) const {
    bool mmio_capable = this->get_cluster_desc()->is_chip_mmio_capable(device_id);
    return mmio_capable ? this->driver_->get_num_host_channels(device_id) : 0;
}

uint32_t Cluster::get_host_channel_size(ChipId device_id, uint32_t channel) const {
    TT_ASSERT(this->get_cluster_desc()->is_chip_mmio_capable(device_id));
    return this->driver_->get_host_channel_size(device_id, channel & HOST_MEM_CHANNELS_MASK);
}

void* Cluster::host_dma_address(uint64_t offset, ChipId src_device_id, uint16_t channel) const {
    TT_ASSERT(this->get_cluster_desc()->is_chip_mmio_capable(src_device_id));
    return this->driver_->host_dma_address(offset, src_device_id, channel & HOST_MEM_CHANNELS_MASK);
}

uint64_t Cluster::get_pcie_base_addr_from_device(ChipId chip_id) const {
    return this->driver_->get_sysmem_window_noc_base(chip_id);
}

const std::unordered_set<ChipId>& Cluster::get_devices_controlled_by_mmio_device(ChipId mmio_device_id) const {
    TT_FATAL(driver_, "UMD cluster object must be initialized and available");
    auto& cluster_desc = (*(driver_->get_cluster_description()));
    return llrt::get_devices_controlled_by_mmio_device(cluster_desc, mmio_device_id);
}

std::unordered_map<ChipId, std::vector<tt::tt_metal::CoreCoord>> Cluster::get_ethernet_cores_grouped_by_connected_chips(
    ChipId chip_id) const {
    std::unordered_map<ChipId, std::vector<tt::tt_metal::CoreCoord>> connected_chips;
    const auto& all_eth_connections = this->get_cluster_desc()->get_ethernet_connections();
    if (!all_eth_connections.contains(chip_id)) {
        return {};
    }
    for (const auto& [eth_chan, connected_chip_chan] : all_eth_connections.at(chip_id)) {
        const auto& other_chip_id = std::get<0>(connected_chip_chan);
        if (!connected_chips.contains(other_chip_id)) {
            std::vector<tt::tt_metal::CoreCoord> active_ethernet_cores;

            for (const auto& channel_pair :
                 this->get_cluster_desc()->get_directly_connected_ethernet_channels_between_chips(chip_id, other_chip_id)) {
                EthernetChannel local_chip_chan = std::get<0>(channel_pair);
                active_ethernet_cores.emplace_back(
                    get_soc_desc(chip_id).get_eth_core_for_channel(local_chip_chan, CoordSystem::LOGICAL));
            }
            connected_chips.insert({other_chip_id, active_ethernet_cores});
        } else {
            continue;
        }
    }
    return connected_chips;
}

// Ethernet cluster api
void Cluster::initialize_ethernet_sockets() {
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    for (const auto& chip_id : this->driver_->get_target_device_ids()) {
        if (!this->ethernet_sockets_.contains(chip_id)) {
            this->ethernet_sockets_.insert({chip_id, {}});
        }
        for (const auto& [connected_chip_id, eth_cores] :
             this->get_ethernet_cores_grouped_by_connected_chips(chip_id)) {
            if (!this->ethernet_sockets_.at(chip_id).contains(connected_chip_id)) {
                this->ethernet_sockets_.at(chip_id).insert({connected_chip_id, {}});
            }
            if (!this->ethernet_sockets_.contains(connected_chip_id)) {
                this->ethernet_sockets_.insert({connected_chip_id, {}});
            }
            if (!this->ethernet_sockets_.at(connected_chip_id).contains(chip_id)) {
                this->ethernet_sockets_.at(connected_chip_id).insert({chip_id, {}});
            } else {
                continue;
            }
            for (const auto& eth_core : eth_cores) {
                if (this->device_eth_routing_info_.at(chip_id).at(eth_core) == EthRouterMode::IDLE) {
                    this->ethernet_sockets_.at(chip_id).at(connected_chip_id).emplace_back(eth_core);
                    this->ethernet_sockets_.at(connected_chip_id)
                        .at(chip_id)
                        .emplace_back(
                            std::get<1>(this->get_connected_ethernet_core(std::make_tuple(chip_id, eth_core))));
                }
            }
        }
    }
}

void Cluster::disable_ethernet_cores_with_retrain() {
    TT_ASSERT(this->hal_ != nullptr, "Hal is not set. Need to call set_hal() first.");
    std::vector<uint32_t> read_vec;
    const auto& chips = this->driver_->get_target_device_ids();
    for (const auto& chip_id : chips) {
        if (!this->frequent_retrain_cores_.contains(chip_id)) {
            this->frequent_retrain_cores_.insert({chip_id, {}});
        }
        const auto& connected_chips = this->get_ethernet_cores_grouped_by_connected_chips(chip_id);
        for (const auto& [other_chip_id, eth_cores] : connected_chips) {
            for (const auto& eth_core : eth_cores) {
                if (rtoptions_.get_skip_eth_cores_with_retrain() and
                    this->get_cluster_desc()->get_board_type(chip_id) == BoardType::UBB) {
                    tt_cxy_pair virtual_eth_core(
                        chip_id, get_virtual_coordinate_from_logical_coordinates(chip_id, eth_core, CoreType::ETH));
                    this->read_core(read_vec, sizeof(uint32_t), virtual_eth_core, retrain_count_addr_);
                    if (read_vec[0] != 0) {
                        log_warning(
                            LogDevice,
                            "Disabling active eth core {} due to retraining (count={})",
                            virtual_eth_core.str(),
                            read_vec[0]);
                        this->frequent_retrain_cores_[chip_id].insert(eth_core);
                    }
                }
            }
        }
    }
}

void Cluster::rediscover_ethernet_links() {
    this->driver_->refresh_cluster_description();

    // initialize_ethernet_cores_router_mode is insert-only; clear first so stale entries
    // (gone chips/cores, prior fabric router reservations) don't survive the refresh.
    this->device_eth_routing_info_.clear();
    this->ethernet_sockets_.clear();
    this->frequent_retrain_cores_.clear();

    this->initialize_ethernet_cores_router_mode();
    this->disable_ethernet_cores_with_retrain();
    this->initialize_ethernet_sockets();

    // Tunnels are derived from the cluster descriptor's ethernet connections; recompute so
    // dispatch/fabric consumers see the refreshed topology instead of a stale cache.
    this->tunnels_from_mmio_device = llrt::discover_tunnels_from_mmio_device(*this->get_cluster_desc());
}

void Cluster::initialize_ethernet_cores_router_mode() {
    for (const auto& [assoc_mmio_device, devices] : this->get_cluster_desc()->get_chips_grouped_by_closest_mmio()) {
        for (const auto& chip_id : devices) {
            if (!this->device_eth_routing_info_.contains(chip_id)) {
                this->device_eth_routing_info_.insert({chip_id, {}});
            }
        }
        std::map<std::tuple<ChipId, ChipId>, bool> reserved_chip_connections = {};
        for (const auto& chip_id : devices) {
            // Mark all remaining ethernet cores as idle to be used by fabric
            const auto& soc_desc = get_soc_desc(chip_id);
            for (const auto& eth_channel : get_cluster_desc()->get_active_eth_channels(chip_id)) {
                auto eth_core = soc_desc.get_eth_core_for_channel(eth_channel, CoordSystem::LOGICAL);
                // Chip ID is guaranteed to be present in device_eth_routing_info_, since it was populated above
                auto& routing_info = this->device_eth_routing_info_[chip_id];
                if (!routing_info.contains(eth_core)) {
                    routing_info.insert({eth_core, EthRouterMode::IDLE});
                }
            }
        }
    }
}

std::unordered_set<ChipId> Cluster::get_ethernet_connected_device_ids(ChipId chip_id) const {
    std::unordered_set<ChipId> device_ids;
    const auto& connected_chips = this->get_ethernet_cores_grouped_by_connected_chips(chip_id);
    for (const auto& [other_chip_id, eth_cores] : connected_chips) {
        for ([[maybe_unused]] const auto& eth_core : eth_cores) {
            device_ids.insert(other_chip_id);
        }
    }
    return device_ids;
}

void Cluster::configure_ethernet_cores_for_fabric_routers(
    tt_fabric::FabricConfig fabric_config, std::optional<uint8_t> num_routing_planes) {
    if (fabric_config != tt_fabric::FabricConfig::DISABLED) {
        TT_FATAL(num_routing_planes.has_value(), "num_routing_planes should be set for reserving cores for fabric");
        TT_FATAL(num_routing_planes.value() > 0, "Expected non-zero num_routing_planes for reserving cores for fabric");
        this->reserve_ethernet_cores_for_fabric_routers(num_routing_planes.value());
    } else {
        if (num_routing_planes.has_value()) {
            log_warning(
                tt::LogMetal,
                "Got num_routing_planes while releasing fabric cores, ignoring it and releasing all reserved cores");
        }
        this->release_ethernet_cores_for_fabric_routers();
    }
}

void Cluster::configure_ethernet_cores_for_remote_transfers(
    ChipId mmio_chip_id, const std::set<tt_fabric::chan_id_t>& eth_chans) {
    if (this->arch_ != tt::ARCH::WORMHOLE_B0 || this->target_type_ != tt::TargetDevice::Silicon || eth_chans.empty()) {
        return;
    }
    const auto& soc_desc = this->get_soc_desc(mmio_chip_id);
    std::unordered_set<tt::umd::CoreCoord> eth_cores;
    std::string eth_chans_str;
    for (const auto eth_chan : eth_chans) {
        eth_cores.insert(soc_desc.get_eth_core_for_channel(eth_chan, CoordSystem::LOGICAL));
        eth_chans_str += fmt::format("{}{}", eth_chans_str.empty() ? "" : ", ", eth_chan);
    }
    log_debug(
        tt::LogMetal,
        "Pinning remote transfer cores of MMIO chip {} to ethernet channel(s) {}",
        mmio_chip_id,
        eth_chans_str);
    this->driver_->configure_active_ethernet_cores_for_mmio_device(mmio_chip_id, eth_cores);
}

void Cluster::reserve_ethernet_cores_for_fabric_routers(uint8_t num_routing_planes) {
    if (num_routing_planes == std::numeric_limits<uint8_t>::max()) {
        // default behavior, reserve whatever cores are available
        for (const auto& [chip_id, eth_cores] : this->device_eth_routing_info_) {
            for (const auto& [eth_core, mode] : eth_cores) {
                if (mode == EthRouterMode::IDLE) {
                    this->device_eth_routing_info_[chip_id][eth_core] = EthRouterMode::FABRIC_ROUTER;
                }
            }
        }

        // Update sockets to reflect fabric routing
        this->ethernet_sockets_.clear();
        return;
    }

    std::set<std::pair<ChipId, ChipId>> pairs_done;
    // to reserve specified number of cores, ensure that the same are available on connected chip id as well
    for (const auto& chip_id : this->driver_->get_target_device_ids()) {
        const auto& connected_chips_and_cores = this->get_ethernet_cores_grouped_by_connected_chips(chip_id);
        for (const auto& [connected_chip_id, cores] : connected_chips_and_cores) {
            if (pairs_done.contains(std::make_pair(chip_id, connected_chip_id))) {
                // the cores for this pair of chips are already allocated, skip
                continue;
            }

            const uint8_t num_cores_to_reserve = std::min(num_routing_planes, static_cast<uint8_t>(cores.size()));
            uint8_t num_reserved_cores = 0;
            for (const auto eth_core : cores) {
                if (num_reserved_cores == num_cores_to_reserve) {
                    pairs_done.insert(std::make_pair(chip_id, connected_chip_id));
                    pairs_done.insert(std::make_pair(connected_chip_id, chip_id));
                    break;
                }

                // Last link reserved for dispatch
                // Only need fabric routers in the same tunnel
                // TODO: https://github.com/tenstorrent/tt-metal/issues/24413
                const auto is_mmio_device = [&](int id) { return get_cluster_desc()->is_chip_mmio_capable(id); };
                const auto is_last_link = [&]() { return num_reserved_cores == num_cores_to_reserve - 1; };
                if (is_last_link() && is_mmio_device(chip_id) && is_mmio_device(connected_chip_id)) {
                    num_reserved_cores++;
                    break;
                }

                const auto connected_core =
                    std::get<1>(this->get_connected_ethernet_core(std::make_tuple(chip_id, eth_core)));
                if (this->device_eth_routing_info_.at(chip_id).at(eth_core) == EthRouterMode::FABRIC_ROUTER) {
                    // already reserved for fabric, potentially by the connected chip id
                    num_reserved_cores++;
                    continue;
                }

                if (this->device_eth_routing_info_[chip_id][eth_core] == EthRouterMode::IDLE &&
                    this->device_eth_routing_info_.at(connected_chip_id).at(connected_core) == EthRouterMode::IDLE) {
                    this->device_eth_routing_info_[chip_id][eth_core] = EthRouterMode::FABRIC_ROUTER;
                    this->device_eth_routing_info_[connected_chip_id][connected_core] = EthRouterMode::FABRIC_ROUTER;
                    num_reserved_cores++;
                }
            }

            TT_FATAL(
                num_reserved_cores == num_cores_to_reserve,
                "Unable to reserve {} routing planes b/w chip {} and {} for fabric, reserved only {}",
                num_cores_to_reserve,
                chip_id,
                connected_chip_id,
                num_reserved_cores);
        }
    }

    // re-init sockets to reflect fabric routing
    this->ethernet_sockets_.clear();
    this->initialize_ethernet_sockets();
}

void Cluster::release_ethernet_cores_for_fabric_routers() {
    for (const auto& [chip_id, eth_cores] : this->device_eth_routing_info_) {
        for (const auto& [eth_core, mode] : eth_cores) {
            if (mode == EthRouterMode::FABRIC_ROUTER) {
                this->device_eth_routing_info_[chip_id][eth_core] = EthRouterMode::IDLE;
            }
        }
    }
    // TODO: We should just cache restore
    this->initialize_ethernet_sockets();
}

std::set<tt_fabric::chan_id_t> Cluster::get_fabric_ethernet_channels(
    const tt::tt_fabric::ControlPlane& control_plane, ChipId chip_id) const {
    std::set<tt_fabric::chan_id_t> fabric_ethernet_channels;
    const auto& active_eth_cores = control_plane.get_active_ethernet_cores(chip_id, false);
    for (const auto& eth_core : active_eth_cores) {
        if (!this->is_ethernet_link_up(chip_id, eth_core)) {
            continue;
        }
        if (this->device_eth_routing_info_.at(chip_id).at(eth_core) == EthRouterMode::FABRIC_ROUTER) {
            fabric_ethernet_channels.insert(this->get_soc_desc(chip_id).logical_eth_core_to_chan_map.at(eth_core));
        }
    }
    return fabric_ethernet_channels;
}

std::vector<tt::tt_metal::CoreCoord> Cluster::get_fabric_ethernet_routers_between_src_and_dest(ChipId src_id, ChipId dst_id) const {
    std::vector<tt::tt_metal::CoreCoord> fabric_ethernet_channels;
    const auto& connected_chips = this->get_ethernet_cores_grouped_by_connected_chips(src_id);
    TT_FATAL(connected_chips.contains(dst_id), "Dst Chip {} is not connected to Src Chip {}", dst_id, src_id);
    fabric_ethernet_channels.reserve(connected_chips.at(dst_id).size());
    for (const auto& eth_core : connected_chips.at(dst_id)) {
        if (this->device_eth_routing_info_.at(src_id).at(eth_core) == EthRouterMode::FABRIC_ROUTER) {
            fabric_ethernet_channels.push_back(eth_core);
        }
    }
    return fabric_ethernet_channels;
}

bool Cluster::is_ethernet_link_up(ChipId chip_id, const tt::tt_metal::CoreCoord& logical_core) const {
    const auto& soc_desc = get_soc_desc(chip_id);
    EthernetChannel eth_chan = soc_desc.logical_eth_core_to_chan_map.at(logical_core);
    return this->get_cluster_desc()->ethernet_core_has_active_ethernet_link(chip_id, eth_chan);
}

std::tuple<ChipId, tt::tt_metal::CoreCoord> Cluster::get_connected_ethernet_core(std::tuple<ChipId, tt::tt_metal::CoreCoord> eth_core) const {
    const auto& soc_desc = get_soc_desc(std::get<0>(eth_core));
    EthernetChannel eth_chan = soc_desc.logical_eth_core_to_chan_map.at(std::get<1>(eth_core));
    TT_FATAL(
        this->is_ethernet_link_up(std::get<0>(eth_core), std::get<1>(eth_core)),
        "Logical eth core {} is not an active eth core on chip {}.",
        std::get<1>(eth_core).str(),
        std::get<0>(eth_core));
    const auto& ethernet_connections_within_cluster = this->get_ethernet_connections();
    TT_FATAL(
        ethernet_connections_within_cluster.contains(std::get<0>(eth_core)) and
            ethernet_connections_within_cluster.at(std::get<0>(eth_core)).contains(eth_chan),
        "Chip {} logical eth core {} connects to a remote mmio device",
        std::get<0>(eth_core),
        std::get<1>(eth_core).str());
    auto connected_eth_core =
        this->get_cluster_desc()->get_chip_and_channel_of_remote_ethernet_core(std::get<0>(eth_core), eth_chan);
    return std::make_tuple(
        std::get<0>(connected_eth_core),
        get_soc_desc(std::get<0>(connected_eth_core))
            .get_eth_core_for_channel(std::get<1>(connected_eth_core), CoordSystem::LOGICAL));
}

// TODO: unify uint64_t with ChipUID
std::tuple<uint64_t, tt::tt_metal::CoreCoord> Cluster::get_connected_ethernet_core_to_remote_mmio_device(
    std::tuple<ChipId, tt::tt_metal::CoreCoord> eth_core) const {
    const auto& soc_desc = get_soc_desc(std::get<0>(eth_core));
    EthernetChannel eth_chan = soc_desc.logical_eth_core_to_chan_map.at(std::get<1>(eth_core));
    TT_FATAL(
        this->is_ethernet_link_up(std::get<0>(eth_core), std::get<1>(eth_core)),
        "Logical eth core {} is not an active eth core on chip {}.",
        std::get<1>(eth_core).str(),
        std::get<0>(eth_core));
    const auto& ethernet_connections_to_remote_cluster = this->get_ethernet_connections_to_remote_devices();
    const auto& local_chip_id = std::get<0>(eth_core);
    const auto& local_eth_core = std::get<1>(eth_core);
    TT_FATAL(
        ethernet_connections_to_remote_cluster.contains(local_chip_id) and
            ethernet_connections_to_remote_cluster.at(local_chip_id).contains(eth_chan),
        "Chip {} logical eth core {} connects to a local mmio device",
        local_chip_id,
        local_eth_core.str());

    const auto& connected_eth_core = ethernet_connections_to_remote_cluster.at(local_chip_id).at(eth_chan);
    return std::make_tuple(
        std::get<0>(connected_eth_core),
        soc_desc.get_eth_core_for_channel(std::get<1>(connected_eth_core), CoordSystem::LOGICAL));
}

std::vector<tt::tt_metal::CoreCoord> Cluster::get_ethernet_sockets(ChipId local_chip, ChipId remote_chip) const {
    const auto& local_ethernet_sockets = this->ethernet_sockets_.at(local_chip);
    TT_FATAL(
        local_ethernet_sockets.contains(remote_chip),
        "Device {} is not connected to Device {}",
        local_chip,
        remote_chip);
    return local_ethernet_sockets.at(remote_chip);
}

tt::tt_metal::CoreCoord Cluster::ethernet_core_from_logical_core(ChipId chip_id, const tt::tt_metal::CoreCoord& logical_core) const {
    const metal_SocDescriptor& soc_desc = get_soc_desc(chip_id);
    return soc_desc.get_physical_ethernet_core_from_logical(logical_core);
}

tt::tt_metal::CoreCoord Cluster::get_virtual_eth_core_from_channel(ChipId chip_id, int channel) const {
    tt::umd::CoreCoord logical_coord =
        this->get_soc_desc(chip_id).get_eth_core_for_channel(channel, CoordSystem::LOGICAL);
    return this->get_virtual_coordinate_from_logical_coordinates(
        chip_id, {logical_coord.x, logical_coord.y}, CoreType::ETH);
}

// TODO: ALLAN Can change to write one bit
void Cluster::set_internal_routing_info_for_ethernet_cores(
    const tt::tt_fabric::ControlPlane& control_plane,
    bool enable_internal_routing,
    const std::vector<ChipId>& target_mmio_devices) const {
    log_debug(tt::LogDevice, "Set internal routing bit {}", enable_internal_routing);
    // routing_info lives in base Ethernet firmware's L1; without base firmware there is nothing to set.
    if (!this->hal_->has_eth_base_firmware()) {
        return;
    }
    // TODO: initialize devices if user does not
    // Must initialize remote chips first, then mmio chips since once mmio chips are doing fd routing
    // we do not always context switch to base FW
    std::vector<ChipId> non_mmio_devices;
    std::vector<ChipId> mmio_devices = target_mmio_devices;
    if (mmio_devices.empty()) {
        mmio_devices.reserve(this->number_of_pci_devices());
        for (auto chip_id : this->driver_->get_target_mmio_device_ids()) {
            mmio_devices.emplace_back(chip_id);
        }
    }
    const auto& remote_device_ids = this->driver_->get_target_remote_device_ids();
    non_mmio_devices.reserve(remote_device_ids.size());
    for (auto chip_id : remote_device_ids) {
        non_mmio_devices.emplace_back(chip_id);
    }

    auto dev_msgs_factory = this->hal_->get_dev_msgs_factory(tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
    if (enable_internal_routing) {
        auto routing_info_enabled = dev_msgs_factory.create<tt_metal::dev_msgs::routing_info_t>();
        routing_info_enabled.view().routing_enabled() = 1;
        routing_info_enabled.view().src_sent_valid_cmd() = 0;
        routing_info_enabled.view().dst_acked_valid_cmd() = 0;
        for (const auto& chip_id : non_mmio_devices) {
            for (const auto& eth_core : control_plane.get_active_ethernet_cores(chip_id, false)) {
                tt_cxy_pair virtual_eth_core(
                    chip_id, get_virtual_coordinate_from_logical_coordinates(chip_id, eth_core, CoreType::ETH));
                // Enable internal ethernet routing for non-mmio devices
                write_core(
                    routing_info_enabled.data(), routing_info_enabled.size(), virtual_eth_core, routing_info_addr_);
            }
        }
        for (const auto& chip_id : mmio_devices) {
            for (const auto& eth_core : control_plane.get_active_ethernet_cores(chip_id, false)) {
                tt_cxy_pair virtual_eth_core(
                    chip_id, get_virtual_coordinate_from_logical_coordinates(chip_id, eth_core, CoreType::ETH));
                // Enable internal ethernet routing for mmio devices
                write_core(
                    routing_info_enabled.data(), routing_info_enabled.size(), virtual_eth_core, routing_info_addr_);
            }
        }
    } else {
        auto routing_info_disabled = dev_msgs_factory.create<tt_metal::dev_msgs::routing_info_t>();
        routing_info_disabled.view().routing_enabled() = 0;
        routing_info_disabled.view().src_sent_valid_cmd() = 0;
        routing_info_disabled.view().dst_acked_valid_cmd() = 0;
        for (const auto& chip_id : mmio_devices) {
            for (const auto& eth_core : control_plane.get_active_ethernet_cores(chip_id, false)) {
                tt_cxy_pair virtual_eth_core(
                    chip_id, get_virtual_coordinate_from_logical_coordinates(chip_id, eth_core, CoreType::ETH));
                // Disable internal ethernet routing for mmio devices
                write_core(
                    routing_info_disabled.data(), routing_info_disabled.size(), virtual_eth_core, routing_info_addr_);
            }
        }
        for (const auto& chip_id : non_mmio_devices) {
            for (const auto& eth_core : control_plane.get_active_ethernet_cores(chip_id, false)) {
                tt_cxy_pair virtual_eth_core(
                    chip_id, get_virtual_coordinate_from_logical_coordinates(chip_id, eth_core, CoreType::ETH));
                // Disable internal ethernet routing for non-mmio devices
                write_core(
                    routing_info_disabled.data(), routing_info_disabled.size(), virtual_eth_core, routing_info_addr_);
            }
        }
    }
}

std::uint32_t Cluster::get_ubb_asic_id(ChipId physical_chip_id) const {
    auto unique_chip_id = this->get_unique_chip_ids().at(physical_chip_id);
    return ((unique_chip_id >> 56) & 0xFF);
}

bool Cluster::is_external_cable(ChipId physical_chip_id, tt::tt_metal::CoreCoord eth_core) const {
    auto chan_id = this->get_soc_desc(physical_chip_id).logical_eth_core_to_chan_map.at(eth_core);
    bool is_external_cable = false;
    auto board_type = this->get_board_type(physical_chip_id);
    if (board_type == BoardType::UBB) {
        auto ubb_asic_id = get_ubb_asic_id(physical_chip_id);
        if (ubb_asic_id == 1) {
            // UBB 1 has external cables on channels 0-7
            is_external_cable = (chan_id >= 0 and chan_id <= 7);
        } else if (ubb_asic_id >= 2 and ubb_asic_id <= 4) {
            // UBB 2 to 4 has external cables on channels 0-3
            is_external_cable = (chan_id >= 0 and chan_id <= 3);
        } else if (ubb_asic_id == 5) {
            // UBB 5 has external cables on channels 4-7
            is_external_cable = (chan_id >= 4 and chan_id <= 7);
        }
    } else if (board_type == BoardType::N300) {
        // N300 has external cables on channels 8-9 on MMIO chips and channels 0-1 on non-MMIO chips
        auto mmio_device_id = this->get_associated_mmio_device(physical_chip_id);
        if (mmio_device_id == physical_chip_id) {
            is_external_cable = (chan_id != 8 and chan_id != 9);
        } else {
            is_external_cable = (chan_id != 0 and chan_id != 1);
        }
    } else if (board_type == BoardType::P150) {
        is_external_cable = (4 <= chan_id && chan_id <= 11);
    } else if (board_type == BoardType::P300) {
        auto asic_loc = this->get_cluster_desc()->get_asic_location(physical_chip_id);
        if (asic_loc == 1) {
            is_external_cable = (chan_id == 2 || chan_id == 3 || chan_id == 4 || chan_id == 6);
        } else if (asic_loc == 0) {
            is_external_cable = (chan_id == 4 || chan_id == 5 || chan_id == 7 || chan_id == 9);
        }
    }
    return is_external_cable;
}

uint32_t Cluster::get_alignment_requirements(ChipId chip_id, uint32_t size_in_bytes) const {
    if (this->dma_available(chip_id) && size_in_bytes >= min_dma_size_bytes) {
        return this->hal_->get_dma_alignment();
    }
    return 1;
}

umd::ClusterDescriptor* Cluster::get_cluster_desc() const {
    TT_FATAL(this->driver_ != nullptr, "UMD driver is not initialized.");
    return this->driver_->get_cluster_description();
}

const std::unique_ptr<tt::umd::Cluster>& Cluster::get_driver() const {
    TT_FATAL(driver_ != nullptr, "UMD driver is not initialized.");
    return driver_;
}

bool Cluster::supports_ethernet_link_retraining() const {
    if (this->arch_ == tt::ARCH::WORMHOLE_B0) {
        return true;
    }
    if (this->arch_ == tt::ARCH::BLACKHOLE) {
        return this->get_ethernet_firmware_version() >= tt::umd::SemVer(1, 9, 0);
    }
    return false;
}

}  // namespace tt

std::ostream& operator<<(std::ostream& os, const tt_target_dram& dram) {
    os << "Target DRAM chip = " << std::get<0>(dram) << ", chan = " << std::get<1>(dram);
    return os;
}

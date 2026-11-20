// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include "fabric_firmware_initializer.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <optional>
#include <string_view>

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <llrt/tt_cluster.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "device/device_impl.hpp"
#include "common/executor.hpp"
#include "impl/context/context_descriptor.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dispatch_core_manager.hpp"
#include "llrt.hpp"
#include "program/program_impl.hpp"
#include "program/slow_dispatch.hpp"
#include "tt_metal/fabric/fabric_init.hpp"

#include <experimental/fabric/control_plane.hpp>
#include <experimental/fabric/fabric_types.hpp>
#include "fabric/fabric_host_utils.hpp"
#include "fabric/fabric_context.hpp"
#include "fabric/fabric_builder.hpp"
#include "fabric/fabric_builder_context.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include <llrt/llrt.hpp>

namespace tt::tt_metal {

namespace {

using tt::tt_fabric::chan_id_t;
using tt::tt_fabric::EDMStatus;

// Emule teleports cross-chip traffic at the fabric client-API shim and never runs the ERISC router,
// so its launch/sync handshake would never complete — skip it (as for Mock).
bool skip_fabric_fw_for_emule(const Cluster& cluster) {
    return cluster.get_target_device_type() == tt::TargetDevice::Emule;
}

static_assert(static_cast<uint32_t>(EDMStatus::STARTED) != 0);
static_assert(static_cast<uint32_t>(EDMStatus::REMOTE_HANDSHAKE_COMPLETE) != 0);
static_assert(static_cast<uint32_t>(EDMStatus::LOCAL_HANDSHAKE_COMPLETE) != 0);
static_assert(static_cast<uint32_t>(EDMStatus::READY_FOR_TRAFFIC) != 0);
static_assert(static_cast<uint32_t>(EDMStatus::TERMINATED) != 0);

// Progress stages observable at a router's edm_status_address during init.
// Ordering is significant: declaration order of the first five enumerators
// reflects the kernel's *edm_status_ptr write sequence in
// tt_metal/fabric/impl/kernels/edm_fabric/fabric_erisc_router.cpp, so
// `a < b` means stage `a` is earlier in init than stage `b`.
//
// Sentinels that do not lie on the linear progress axis
// (TerminatedIndeterminate, Unknown) must be declared AFTER all comparable
// stages so has_comparable_progress() stays correct.
enum class EdmInitProgress : uint8_t {
    NotStarted,
    Started,
    RemoteHandshakeComplete,
    LocalHandshakeComplete,
    ReadyForTraffic,
    TerminatedIndeterminate,
    Unknown,
};

constexpr bool has_comparable_progress(EdmInitProgress p) { return p <= EdmInitProgress::ReadyForTraffic; }

std::string_view progress_name(EdmInitProgress p) {
    switch (p) {
        case EdmInitProgress::NotStarted: return "NOT_STARTED";
        case EdmInitProgress::Started: return "STARTED";
        case EdmInitProgress::RemoteHandshakeComplete: return "REMOTE_HANDSHAKE_COMPLETE";
        case EdmInitProgress::LocalHandshakeComplete: return "LOCAL_HANDSHAKE_COMPLETE";
        case EdmInitProgress::ReadyForTraffic: return "READY_FOR_TRAFFIC";
        case EdmInitProgress::TerminatedIndeterminate: return "TERMINATED";
        case EdmInitProgress::Unknown: return "UNKNOWN";
    }
    return "UNKNOWN";
}

EdmInitProgress classify_edm_status(uint32_t raw_status) {
    switch (raw_status) {
        case 0: return EdmInitProgress::NotStarted;
        case static_cast<uint32_t>(EDMStatus::STARTED): return EdmInitProgress::Started;
        case static_cast<uint32_t>(EDMStatus::REMOTE_HANDSHAKE_COMPLETE):
            return EdmInitProgress::RemoteHandshakeComplete;
        case static_cast<uint32_t>(EDMStatus::LOCAL_HANDSHAKE_COMPLETE): return EdmInitProgress::LocalHandshakeComplete;
        case static_cast<uint32_t>(EDMStatus::READY_FOR_TRAFFIC): return EdmInitProgress::ReadyForTraffic;
        case static_cast<uint32_t>(EDMStatus::TERMINATED): return EdmInitProgress::TerminatedIndeterminate;
        default: return EdmInitProgress::Unknown;
    }
}

struct RouterStatusReport {
    chan_id_t chan;
    tt::umd::CoreCoord logical_core;
    uint32_t raw_status;
    EdmInitProgress stage;
    bool is_master;
};

// Build a human-readable hint explaining the most likely root cause for a
// router stuck at the given init stage. Returns an empty string when no
// stage-specific hint is available. Stages align with kernel writes to
// *edm_status_ptr in fabric_erisc_router.cpp.
std::string diagnostic_hint_for_stuck_stage(EdmInitProgress stuck_stage, uint32_t num_initialized_routers) {
    switch (stuck_stage) {
        case EdmInitProgress::NotStarted:
            return "Hint: router(s) never reached kernel main loop. The ERISC kernel may have failed "
                   "to launch, the kernel image may not have been loaded, or the core was wedged "
                   "before writing the STARTED status.";
        case EdmInitProgress::Started:
            return "Hint: router(s) likely entered the main function but did not complete the remote "
                   "(ethernet) handshake. Ethernet handshake likely failed -- the link may not be "
                   "healthy. Investigate link training state, cable integrity, and whether the "
                   "remote-side partner kernel is running and responsive.";
        case EdmInitProgress::RemoteHandshakeComplete:
            return fmt::format(
                "Hint: remote (ethernet) handshake completed but local (intra-device, master <-> "
                "subordinate) handshake did not. Master expects {} router(s) on this device. "
                "Likely causes: (1) master was configured with the wrong router count, so it is "
                "waiting on notifications from routers that will never signal; (2) one or more "
                "subordinate routers is corrupted or stuck before reaching the local-handshake "
                "notify step.",
                num_initialized_routers);
        case EdmInitProgress::LocalHandshakeComplete:
            return "Hint: local handshake completed but READY_FOR_TRAFFIC was never signaled. The "
                   "router is likely stuck waiting for local forwarded ethernet connections (over "
                   "NoC). Likely causes: (1) router was misprogrammed to expect a producer when it "
                   "has none; (2) handshake addresses were misconfigured; (3) producer core(s) were "
                   "misconfigured and are pointing to the wrong address, or are corrupted.";
        case EdmInitProgress::ReadyForTraffic:
        case EdmInitProgress::TerminatedIndeterminate:
        case EdmInitProgress::Unknown: return {};
    }
    return {};
}

[[noreturn]] void report_router_sync_timeout_and_throw(
    Device* dev,
    chan_id_t master_chan,
    const tt::umd::CoreCoord& master_core,
    uint32_t master_raw_status,
    uint32_t expected_status,
    uint32_t router_sync_address,
    uint32_t timeout_ms,
    tt::tt_fabric::ControlPlane& control_plane,
    Cluster& cluster,
    const Hal& hal) {
    const auto fabric_node_id = control_plane.get_fabric_node_id_from_physical_chip_id(dev->id());
    const auto active_channels = control_plane.get_active_fabric_eth_channels(fabric_node_id);
    const auto& soc_desc = cluster.get_soc_desc(dev->id());
    const uint32_t num_initialized_routers =
        control_plane.get_fabric_context().get_builder_context().get_num_fabric_initialized_routers(dev->id());

    std::vector<RouterStatusReport> reports;
    reports.reserve(active_channels.size());

    // Master's status was already read by the caller; reuse it.
    reports.push_back({
        master_chan,
        master_core,
        master_raw_status,
        classify_edm_status(master_raw_status),
        /*is_master=*/true,
    });

    for (const auto& [chan, _direction] : active_channels) {
        if (chan == master_chan) {
            continue;
        }
        auto core = soc_desc.get_eth_core_for_channel(chan, CoordSystem::LOGICAL);
        std::vector<uint32_t> status_buf{0};
        detail::ReadFromDeviceL1(dev, core, router_sync_address, 4, status_buf, CoreType::ETH);
        reports.push_back({chan, core, status_buf[0], classify_edm_status(status_buf[0]), /*is_master=*/false});
    }

    std::optional<EdmInitProgress> min_stage;
    for (const auto& r : reports) {
        if (has_comparable_progress(r.stage) && (!min_stage || r.stage < *min_stage)) {
            min_stage = r.stage;
        }
    }
    const RouterStatusReport* representative_laggard = nullptr;
    size_t laggard_count = 0;
    if (min_stage) {
        for (const auto& r : reports) {
            if (r.stage == *min_stage) {
                ++laggard_count;
                if (representative_laggard == nullptr) {
                    representative_laggard = &r;
                }
            }
        }
    }

    log_error(
        tt::LogMetal,
        "Fabric Router Sync: Timeout after {} ms on Device {}. Expected status 0x{:08x} ({}) at "
        "edm_status_address=0x{:08x}. Per-router status:",
        timeout_ms,
        dev->id(),
        expected_status,
        progress_name(classify_edm_status(expected_status)),
        router_sync_address);

    // Coarse always-on eth firmware stage breadcrumb, which reveals whether each router core is even
    // running the fabric kernel yet, or is still stuck in base FW / Metal application FW (in which case
    // the EDMStatus above would be UNKNOWN/stale because the kernel never started).
    for (const auto& r : reports) {
        const bool is_laggard = min_stage && r.stage == *min_stage;
        const CoreCoord virtual_core =
            dev->ethernet_core_from_logical_core(CoreCoord{r.logical_core.x, r.logical_core.y});
        const std::string eth_fw_stage = tt::llrt::format_eth_fw_stage_slots(
            hal,
            HalProgrammableCoreType::ACTIVE_ETH,
            tt::llrt::read_eth_fw_stage_slots(
                hal, cluster, dev->id(), virtual_core, HalProgrammableCoreType::ACTIVE_ETH));
        log_error(
            tt::LogMetal,
            "  {} chan={:2d} logical={} status=0x{:08x} ({}) eth_fw_stage=[{}]{}",
            r.is_master ? "master" : "sub   ",
            r.chan,
            r.logical_core.str(),
            r.raw_status,
            progress_name(r.stage),
            eth_fw_stage,
            is_laggard ? "  <-- least progress" : "");
    }

    std::string diagnostic_hint;
    if (min_stage) {
        log_error(
            tt::LogMetal,
            "Earliest init stage reached: {} ({} core(s) stuck at this stage).",
            progress_name(*min_stage),
            laggard_count);
        diagnostic_hint = diagnostic_hint_for_stuck_stage(*min_stage, num_initialized_routers);
        if (!diagnostic_hint.empty()) {
            log_error(tt::LogMetal, "{}", diagnostic_hint);
        }
    }

    const size_t terminated_count = std::count_if(reports.begin(), reports.end(), [](const auto& r) {
        return r.stage == EdmInitProgress::TerminatedIndeterminate;
    });
    const size_t unknown_count = std::count_if(
        reports.begin(), reports.end(), [](const auto& r) { return r.stage == EdmInitProgress::Unknown; });
    if (terminated_count > 0) {
        log_error(
            tt::LogMetal,
            "{} core(s) in TERMINATED state -- progress before termination is indeterminate.",
            terminated_count);
    }
    if (unknown_count > 0) {
        log_error(
            tt::LogMetal,
            "{} core(s) reported an unrecognized status value -- treated as UNKNOWN progress.",
            unknown_count);
    }

    const std::string laggard_summary = representative_laggard != nullptr
                                            ? fmt::format(
                                                  "furthest-behind stage: {} ({} core(s), e.g. chan={} got 0x{:08x})",
                                                  progress_name(*min_stage),
                                                  laggard_count,
                                                  representative_laggard->chan,
                                                  representative_laggard->raw_status)
                                            : std::string("no cores reached a comparable init stage");

    TT_THROW(
        "Fabric Router Sync: Timeout after {} ms on Device {}: expected status 0x{:08x}. "
        "Master chan={} got 0x{:08x}. {}.{}{} See error log above for per-core status breakdown.",
        timeout_ms,
        dev->id(),
        expected_status,
        master_chan,
        master_raw_status,
        laggard_summary,
        diagnostic_hint.empty() ? "" : " ",
        diagnostic_hint);
}

}  // namespace

FabricFirmwareInitializer::FabricFirmwareInitializer(
    std::shared_ptr<const ContextDescriptor> descriptor, tt::tt_fabric::ControlPlane& control_plane) :
    FirmwareInitializer(std::move(descriptor)), control_plane_(control_plane) {}

void FabricFirmwareInitializer::init(
    const std::vector<Device*>& devices, const std::unordered_set<InitializerKey>& /*init_done*/) {
    devices_ = devices;

    tt_fabric::FabricConfig fabric_config = descriptor_->fabric_config();
    if (!tt_fabric::is_tt_fabric_config(fabric_config)) {
        devices_.clear();
        return;
    }

    // Emule compiles kernels to x86 and never links an erisc binary.
    if (skip_fabric_fw_for_emule(cluster_)) {
        log_info(tt::LogMetal, "Skipping fabric initialization for emule devices");
        return;
    }

    // Mock: compile only, to warm the erisc kernel cache. Everything past the compile is device
    // I/O that MockChip discards.
    if (descriptor_->is_mock_device()) {
        const auto fabric_manager = descriptor_->fabric_manager();
        if (has_flag(fabric_manager, tt_fabric::FabricManagerMode::INIT_FABRIC) ||
            has_flag(fabric_manager, tt_fabric::FabricManagerMode::TERMINATE_FABRIC)) {
            compile_fabric_only();
        } else {
            build_fabric_programs(/*parallel=*/false, {}, /*compile=*/false);
        }
        return;
    }

    if (has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC)) {
        // Reject fabric launch on a single-host mesh with fewer than 2 opened chips.
        // Multi-host meshes with 1 local chip per rank are unaffected: peers live on other ranks. So are
        // multi-mesh graphs (e.g. a pipeline of one-chip stages): peers live in the other meshes.
        const auto local_mesh_ids = control_plane_.get_local_mesh_id_bindings();
        const auto& mesh_graph = control_plane_.get_mesh_graph();
        const size_t num_hosts = mesh_graph.get_host_ranks(local_mesh_ids.front()).size();
        const size_t num_meshes = mesh_graph.get_mesh_ids().size();
        TT_FATAL(
            devices_.size() > 1 || num_hosts > 1 || num_meshes > 1 || rtoptions_.get_fabric_inter_domain(),
            "Fabric config {} requires at least 2 participating chips, but the opened mesh has {} "
            "local device(s) on a single host. Either open a larger mesh (e.g. a MeshShape with >= 2 "
            "devices) or call SetFabricConfig(FabricConfig::DISABLED) before opening a 1-chip mesh.",
            enchantum::to_string(fabric_config),
            devices_.size());

        log_info(tt::LogMetal, "Initializing Fabric");
#if defined(TT_UMD_BUILD_SIMULATION)
        if (rtoptions_.get_simulator_enabled()) {
            if (!control_plane_.fabric_uses_flat_addressing()) {
                for (auto* dev : devices_) {
                    const auto fabric_node_id = control_plane_.get_fabric_node_id_from_physical_chip_id(dev->id());
                    cluster_.get_driver()->register_sim_fabric_node_id(
                        dev->id(), uint32_t(fabric_node_id.mesh_id.get()), uint32_t(fabric_node_id.chip_id));
                    for (const auto& [eth_chan, direction] :
                         control_plane_.get_active_fabric_eth_channels(fabric_node_id)) {
                        cluster_.get_driver()->register_sim_fabric_endpoint_direction(
                            dev->id(), uint32_t(eth_chan), uint32_t(direction));
                    }
                }
            }
        }
#endif
        control_plane_.write_routing_tables_to_all_chips();
        compile_and_configure_fabric();
        log_info(tt::LogMetal, "Fabric Initialized with config {}", fabric_config);
    } else if (has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::TERMINATE_FABRIC)) {
        log_info(tt::LogMetal, "Compiling fabric to setup fabric context for fabric termination");
        build_fabric_programs(/*parallel=*/false);
    } else {
        // The fabric manager launched the routers; build them again, uncompiled, for their channel layouts.
        build_fabric_programs(/*parallel=*/false, {}, /*compile=*/false);
        log_info(tt::LogMetal, "Fabric initialized through Fabric Manager");
    }
}

void FabricFirmwareInitializer::configure() {
    // Mock/Emule: no router ever runs, so the sync below would spin to its timeout and throw.
    if (descriptor_->is_mock_device() || skip_fabric_fw_for_emule(cluster_)) {
        log_info(tt::LogMetal, "Skipping fabric configure (router sync) for mock/emule devices");
        initialized_.test_and_set();
        return;
    }

    if (control_plane_.fabric_uses_flat_addressing()) {
        // No ERISC routers to sync.
        initialized_.test_and_set();
        return;
    }
    if (has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC)) {
        wait_for_fabric_router_sync(get_fabric_router_sync_timeout_ms());
    }
    initialized_.test_and_set();
}

void FabricFirmwareInitializer::teardown(std::unordered_set<InitializerKey>& init_done) {
    TT_FATAL(
        !init_done.contains(InitializerKey::Dispatch),
        "FabricFirmwareInitializer must be torn down after DispatchKernelInitializer");
    if (descriptor_->is_mock_device() || skip_fabric_fw_for_emule(cluster_)) {
        log_info(tt::LogMetal, "Skipping fabric teardown for mock/emule devices");
        // Free any compiled fabric programs and the session, but leave devices_/initialized_ as they were.
        fabric_programs_.clear();
        build_session_.reset();
        init_done.erase(key);
        return;
    }
    if (!has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::TERMINATE_FABRIC) ||
        descriptor_->metal_context().skip_hw_teardown_after_quiesce()) {
        reset_state(init_done);
        return;
    }

    if (devices_.empty()) {
        reset_state(init_done);
        return;
    }

    if (!control_plane_.fabric_uses_flat_addressing()) {
        const auto& fabric_context = control_plane_.get_fabric_context();
        const auto& builder_ctx = fabric_context.get_builder_context();
        auto [termination_signal_address, signal] = builder_ctx.get_fabric_router_termination_address_and_signal();
        std::vector<uint32_t> termination_signal(1, signal);

        // Terminate fabric tensix mux cores if enabled
        // TODO: issue #26855, move the termination process to device
        if (descriptor_->fabric_tensix_config() != tt::tt_fabric::FabricTensixConfig::DISABLED) {
            const auto& tensix_config = builder_ctx.get_tensix_config();

            for (auto* dev : devices_) {
                if (builder_ctx.get_num_fabric_initialized_routers(dev->id()) == 0) {
                    continue;
                }

                const auto fabric_node_id = control_plane_.get_fabric_node_id_from_physical_chip_id(dev->id());
                const auto& active_fabric_eth_channels = control_plane_.get_active_fabric_eth_channels(fabric_node_id);

                for (const auto& [eth_chan_id, direction] : active_fabric_eth_channels) {
                    auto core_id = tensix_config.get_core_id_for_channel(dev->id(), eth_chan_id);
                    auto [tensix_termination_address, tensix_signal] =
                        tensix_config.get_termination_address_and_signal(core_id);
                    std::vector<uint32_t> tensix_termination_signal(1, tensix_signal);
                    auto mux_core = tensix_config.get_core_for_channel(dev->id(), eth_chan_id);

                    detail::WriteToDeviceL1(
                        dev, mux_core, tensix_termination_address, tensix_termination_signal, CoreType::WORKER);
                }

                cluster_.l1_barrier(dev->id());
            }
        }

        // Terminate fabric routers via master router on each device
        for (auto* dev : devices_) {
            if (builder_ctx.get_num_fabric_initialized_routers(dev->id()) == 0) {
                continue;
            }

            auto master_router_logical_core = cluster_.get_soc_desc(dev->id()).get_eth_core_for_channel(
                builder_ctx.get_fabric_master_router_chan(dev->id()), CoordSystem::LOGICAL);
            detail::WriteToDeviceL1(
                dev, master_router_logical_core, termination_signal_address, termination_signal, CoreType::ETH);
        }

    }  // !fabric_uses_flat_addressing()

    reset_state(init_done);
}

bool FabricFirmwareInitializer::quiesce_fabric(std::optional<std::chrono::steady_clock::time_point> deadline) {
    if (!is_initialized() || descriptor_->is_mock_device() || skip_fabric_fw_for_emule(cluster_) || devices_.empty()) {
        return true;
    }
    if (!tt_fabric::is_tt_fabric_config(descriptor_->fabric_config())) {
        return true;
    }

    const auto& fabric_context = control_plane_.get_fabric_context();
    const auto& builder_ctx = fabric_context.get_builder_context();
    auto [termination_signal_address, signal] = builder_ctx.get_fabric_router_termination_address_and_signal();
    std::vector<uint32_t> termination_signal(1, signal);

    if (descriptor_->fabric_tensix_config() != tt::tt_fabric::FabricTensixConfig::DISABLED) {
        const auto& tensix_config = builder_ctx.get_tensix_config();
        for (auto* dev : devices_) {
            if (builder_ctx.get_num_fabric_initialized_routers(dev->id()) == 0) {
                continue;
            }
            const auto fabric_node_id = control_plane_.get_fabric_node_id_from_physical_chip_id(dev->id());
            const auto& active_fabric_eth_channels = control_plane_.get_active_fabric_eth_channels(fabric_node_id);
            for (const auto& [eth_chan_id, _direction] : active_fabric_eth_channels) {
                auto core_id = tensix_config.get_core_id_for_channel(dev->id(), eth_chan_id);
                auto [tensix_termination_address, tensix_signal] =
                    tensix_config.get_termination_address_and_signal(core_id);
                std::vector<uint32_t> tensix_termination_signal(1, tensix_signal);
                auto mux_core = tensix_config.get_core_for_channel(dev->id(), eth_chan_id);
                detail::WriteToDeviceL1(
                    dev, mux_core, tensix_termination_address, tensix_termination_signal, CoreType::WORKER);
            }
        }
    }

    for (auto* dev : devices_) {
        if (builder_ctx.get_num_fabric_initialized_routers(dev->id()) == 0) {
            continue;
        }
        auto master_router_logical_core = cluster_.get_soc_desc(dev->id()).get_eth_core_for_channel(
            builder_ctx.get_fabric_master_router_chan(dev->id()), CoordSystem::LOGICAL);
        detail::WriteToDeviceL1(
            dev, master_router_logical_core, termination_signal_address, termination_signal, CoreType::ETH);
    }

    const auto [router_sync_address, _expected_ready_status] = builder_ctx.get_fabric_router_sync_address_and_status();
    constexpr uint32_t kTerminatedStatus = static_cast<uint32_t>(EDMStatus::TERMINATED);

    for (auto* dev : devices_) {
        if (builder_ctx.get_num_fabric_initialized_routers(dev->id()) == 0) {
            continue;
        }
        const auto fabric_node_id = control_plane_.get_fabric_node_id_from_physical_chip_id(dev->id());
        const auto& active_channels = control_plane_.get_active_fabric_eth_channels(fabric_node_id);
        const auto& soc_desc = cluster_.get_soc_desc(dev->id());
        for (const auto& [chan, _direction] : active_channels) {
            const auto eth_core = soc_desc.get_eth_core_for_channel(chan, CoordSystem::LOGICAL);
            std::vector<uint32_t> status_buf{0};
            while (true) {
                detail::ReadFromDeviceL1(
                    dev, eth_core, router_sync_address, sizeof(uint32_t), status_buf, CoreType::ETH);
                if (status_buf[0] == kTerminatedStatus) {
                    break;
                }
                if (deadline.has_value() && std::chrono::steady_clock::now() >= *deadline) {
                    return false;
                }
            }
        }
    }
    return true;
}

void FabricFirmwareInitializer::reset_state(std::unordered_set<InitializerKey>& init_done) {
    // Release fabric programs before the devices they were compiled for are closed.
    fabric_programs_.clear();
    // End this launch's build session; the next launch starts a new one.
    build_session_.reset();
    devices_.clear();
    initialized_.clear();
    init_done.erase(key);
}

void FabricFirmwareInitializer::post_teardown() {
    // Reset fabric config
    descriptor_->metal_context().set_fabric_config(tt::tt_fabric::FabricConfig::DISABLED);
}

bool FabricFirmwareInitializer::is_initialized() const { return initialized_.test(); }

FabricFirmwareInitializer::~FabricFirmwareInitializer() = default;

void FabricFirmwareInitializer::for_each_device(
    bool parallel, const std::function<void(size_t)>& task, const std::function<void(size_t)>& on_done) const {
    if (!parallel) {
        for (size_t i = 0; i < devices_.size(); ++i) {
            task(i);
            if (on_done) {
                on_done(i);
            }
        }
        return;
    }
    std::vector<std::shared_future<void>> events;
    // The tasks write into this object, and detail::async futures do not join on destruction, so every exit
    // (including a throw from get() or on_done) must wait for all of them.
    struct WaitForTasks {
        std::vector<std::shared_future<void>>& events;
        ~WaitForTasks() {
            for (const auto& event : events) {
                event.wait();
            }
        }
    } wait_for_tasks{events};
    events.reserve(devices_.size());
    for (size_t i = 0; i < devices_.size(); ++i) {
        events.emplace_back(detail::async([&task, i]() { task(i); }));
    }
    for (size_t i = 0; i < events.size(); ++i) {
        events[i].get();
        if (on_done) {
            on_done(i);
        }
    }
}

void FabricFirmwareInitializer::build_fabric_programs(
    bool parallel, const std::function<void(size_t)>& on_compiled, bool compile) {
    // Each task writes only its own slot, and the vector is not resized while tasks are running.
    fabric_programs_.clear();
    fabric_programs_.resize(devices_.size());
    // Every device's routers exist, and have published their channel layouts, before any router kernel is created.
    std::vector<std::optional<tt::tt_fabric::FabricDeviceBuild>> builds(devices_.size());
    std::exception_ptr phase1_error;
    try {
        // One session per launch, created on this thread before the per-device builds that read it.
        build_session_ = tt::tt_fabric::begin_fabric_build_session(descriptor_->env_impl());
        if (!build_session_) {
            return;
        }
        for_each_device(parallel, [this, &builds](size_t i) { builds[i] = build_fabric(devices_[i]); });
    } catch (...) {
        // the other ranks are on their way to the exchange: fail there, with them
        phase1_error = std::current_exception();
    }
    tt::tt_fabric::exchange_fabric_router_channel_layouts(descriptor_->env_impl(), phase1_error);
    if (!compile) {
        return;
    }
    for_each_device(
        parallel,
        [this, &builds](size_t i) { fabric_programs_[i] = compile_fabric(devices_[i], std::move(builds[i])); },
        on_compiled);
}

std::optional<tt::tt_fabric::FabricDeviceBuild> FabricFirmwareInitializer::build_fabric(Device* dev) const {
    return tt::tt_fabric::build_fabric_routers(
        descriptor_->env_impl(),
        descriptor_->metal_context().get_dispatch_core_manager().get_dispatch_core_config(),
        dev,
        *build_session_);
}

std::unique_ptr<Program> FabricFirmwareInitializer::compile_fabric(
    Device* dev, std::optional<tt::tt_fabric::FabricDeviceBuild> build) const {
    if (!build) {
        // Compile failure mostly comes from Nebula (TG)
        log_trace(tt::LogMetal, "Did not build fabric on Device {}", dev->id());
        return nullptr;
    }
    auto fabric_program = tt::tt_fabric::compile_fabric_program(descriptor_->env_impl(), dev, std::move(*build));
    fabric_program->impl().finalize_offsets(dev);
    return fabric_program;
}

void FabricFirmwareInitializer::configure_fabric(Device* dev, Program& fabric_program) const {
    MetalEnvImpl& env_impl = descriptor_->env_impl();
    tt::tt_fabric::configure_fabric_cores(env_impl, dev);

    const bool using_fast_dispatch = rtoptions_.get_fast_dispatch();
    slow_dispatch::WriteRuntimeArgsToDevice(*dev, fabric_program, /*force_slow_dispatch=*/using_fast_dispatch);
    slow_dispatch::ConfigureDeviceWithProgram(*dev, fabric_program, /*force_slow_dispatch=*/using_fast_dispatch);

    // Note: the l1_barrier below is needed to be sure writes to cores that
    // don't get the GO mailbox have all landed
    cluster_.l1_barrier(dev->id());
    std::vector<std::vector<CoreCoord>> logical_cores_used_in_program = fabric_program.impl().logical_cores();
    for (uint32_t programmable_core_type_index = 0; programmable_core_type_index < logical_cores_used_in_program.size();
         programmable_core_type_index++) {
        CoreType core_type = hal_.get_core_type(programmable_core_type_index);
        for (const auto& logical_core : logical_cores_used_in_program[programmable_core_type_index]) {
            auto* kg = fabric_program.impl().kernels_on_core(logical_core, programmable_core_type_index);
            dev_msgs::launch_msg_t::View msg = kg->launch_msg.view();
            dev_msgs::go_msg_t::ConstView go_msg = kg->go_msg.view();
            msg.kernel_config().host_assigned_id() = fabric_program.get_runtime_id();

            auto physical_core = dev->virtual_core_from_logical_core(logical_core, core_type);
            slow_dispatch::WriteLaunchMsgToCore(
                *dev,
                physical_core,
                msg,
                go_msg,
                hal_.get_dev_addr(dev->get_programmable_core_type(physical_core), HalL1MemAddrType::LAUNCH));
        }
    }
    log_debug(tt::LogMetal, "Fabric initialized on Device {}", dev->id());
}

void FabricFirmwareInitializer::compile_and_configure_fabric() {
    const bool configure = has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC);
    size_t configured_count = 0;
    // Compiles run in parallel; configuring runs on this thread as each device's compile lands. Serial on purpose:
    // configuring in parallel hangs Galaxy.
    build_fabric_programs(/*parallel=*/true, [&](size_t i) {
        if (configure && fabric_programs_[i]) {
            configure_fabric(devices_[i], *fabric_programs_[i]);
            configured_count++;
        }
    });
    if (configure) {
        log_info(tt::LogMetal, "Fabric initialized on {} devices", configured_count);
    }
}

void FabricFirmwareInitializer::compile_fabric_only() {
    // ERISC debug builds run from L1 and may exceed the fabric router's L1 budget.
    // Skipping only leaves the cache cold. The routers are still built, so this rank reaches the layout exchange.
    const bool compile = rtoptions_.get_erisc_iram_enabled();
    if (compile) {
        log_info(tt::LogMetal, "Compiling fabric on mock devices (no router programming or sync)");
    } else {
        log_info(tt::LogMetal, "Skipping mock fabric compile: erisc IRAM disabled by debug tooling");
    }

    // Serial on purpose: the shared tensix mux config mutates state from a const getter, which
    // races when devices compile in parallel.
    build_fabric_programs(/*parallel=*/false, {}, compile);
}

void FabricFirmwareInitializer::wait_for_fabric_router_sync(uint32_t timeout_ms) const {
    tt_fabric::FabricConfig fabric_config = descriptor_->fabric_config();
    if (!tt_fabric::is_tt_fabric_config(fabric_config)) {
        return;
    }

    const auto& fabric_context = control_plane_.get_fabric_context();
    const auto& builder_context = fabric_context.get_builder_context();

    auto wait_for_handshake = [&](Device* dev) {
        if (!dev) {
            TT_THROW("Fabric router sync on null device. All devices must be opened for Fabric.");
        }
        if (builder_context.get_num_fabric_initialized_routers(dev->id()) == 0) {
            return;
        }

        const auto master_router_chan = builder_context.get_fabric_master_router_chan(dev->id());
        const auto master_router_logical_core =
            cluster_.get_soc_desc(dev->id()).get_eth_core_for_channel(master_router_chan, CoordSystem::LOGICAL);

        const auto [router_sync_address, expected_status] = builder_context.get_fabric_router_sync_address_and_status();
        std::vector<std::uint32_t> master_router_status{0};
        auto start_time = std::chrono::steady_clock::now();
        while (master_router_status[0] != expected_status) {
            detail::ReadFromDeviceL1(
                dev, master_router_logical_core, router_sync_address, 4, master_router_status, CoreType::ETH);
            if (master_router_status[0] == expected_status) {
                break;
            }
            auto current_time = std::chrono::steady_clock::now();
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - start_time).count();
            if (elapsed_ms > timeout_ms) {
                report_router_sync_timeout_and_throw(
                    dev,
                    master_router_chan,
                    master_router_logical_core,
                    master_router_status[0],
                    expected_status,
                    router_sync_address,
                    timeout_ms,
                    control_plane_,
                    cluster_,
                    hal_);
            }
        }

        auto ready_address_and_signal = builder_context.get_fabric_router_ready_address_and_signal();
        if (ready_address_and_signal) {
            std::vector<uint32_t> ready_signal(1, ready_address_and_signal->second);
            detail::WriteToDeviceL1(
                dev, master_router_logical_core, ready_address_and_signal->first, ready_signal, CoreType::ETH);
        }
    };

    // Poll devices in tunnel order: farthest-to-closest, then MMIO device itself
    for (auto* dev : devices_) {
        if (cluster_.get_associated_mmio_device(dev->id()) != dev->id()) {
            continue;
        }

        auto tunnels_from_mmio = cluster_.get_tunnels_from_mmio_device(dev->id());
        for (const auto& tunnel : tunnels_from_mmio) {
            for (auto j = tunnel.size() - 1; j > 0; j--) {
                // Find the device in our device list by chip ID
                auto it =
                    std::find_if(devices_.begin(), devices_.end(), [&](Device* d) { return d->id() == tunnel[j]; });
                if (it != devices_.end()) {
                    wait_for_handshake(*it);
                }
            }
        }

        wait_for_handshake(dev);
    }
}

uint32_t FabricFirmwareInitializer::get_fabric_router_sync_timeout_ms() const {
    auto timeout = rtoptions_.get_fabric_router_sync_timeout_ms();
    if (rtoptions_.get_simulator_enabled()) {
        return timeout.value_or(15000);
    }
    return timeout.value_or(10000);
}

}  // namespace tt::tt_metal

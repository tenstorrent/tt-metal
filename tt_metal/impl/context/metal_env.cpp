
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <pthread.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <enchantum/enchantum.hpp>
#include <tt_stl/cleanup.hpp>
#include <tt_stl/fmt.hpp>
#include <limits>
#include <optional>
#include <unordered_set>
#include "metal_env_impl.hpp"
#include "metal_env_accessor.hpp"
#include "metal_context.hpp"
#include "device/device_manager.hpp"
#include "firmware_capability.hpp"
#include "get_platform_architecture.hpp"
#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/drisc_service/seat_lock.hpp"
#include "impl/profiler/profiler_state_manager.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include "tt_metal/llrt/hal.hpp"
#include "tt_metal/llrt/hal/tt-2xx/quasar/qa_emulator_models.hpp"
#include "tt_metal/llrt/rtoptions.hpp"
#include "tt_metal/common/tt_backend_api_types.hpp"
#include <tt-logger/tt-logger.hpp>
#include <utility>

#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include "fabric/fabric_host_utils.hpp"
#include "fabric/channel_trimming_export.hpp"
#include "fabric/fabric_context.hpp"
#include "fabric/fabric_builder_context.hpp"

namespace tt::tt_metal {

// ─── MetalEnvImpl core ───────────────────────────────────────────────────────

std::mutex MetalEnvImpl::s_registry_mutex_;
std::set<MetalEnvImpl*> MetalEnvImpl::s_registry_;
std::once_flag MetalEnvImpl::s_atfork_registered_;
bool MetalEnvImpl::s_physical_devices_claimed_ = false;

MetalEnvImpl::PhysicalDevicesClaim::PhysicalDevicesClaim() {
    std::lock_guard<std::mutex> lock(s_registry_mutex_);
    TT_FATAL(
        !s_physical_devices_claimed_,
        "Another MetalEnv in this process already holds the physical devices: either a physical MetalEnv, or the "
        "process-default context, which API calls made without a MetalEnv create. Only one physical MetalEnv can "
        "exist per process. Destroy the other one first, or use a mock MetalEnv.");
    s_physical_devices_claimed_ = true;
}

MetalEnvImpl::PhysicalDevicesClaim::~PhysicalDevicesClaim() {
    std::lock_guard<std::mutex> lock(s_registry_mutex_);
    s_physical_devices_claimed_ = false;
}

void MetalEnvImpl::prefork_check_all() {
    std::lock_guard<std::mutex> lock(s_registry_mutex_);
    for (auto* impl : s_registry_) {
        impl->check_use_count_zero();
    }
}

MetalEnvImpl::MetalEnvImpl(MetalEnvDescriptor descriptor) : descriptor_(std::move(descriptor)) {
    initialize_base_objects();
    verify_fw_capabilities();

    // Pick up any custom mesh graph descriptor from env/rtoptions
    if (rtoptions_->is_custom_fabric_mesh_graph_desc_path_specified()) {
        custom_mesh_graph_desc_path_ = rtoptions_->get_custom_fabric_mesh_graph_desc_path();
    }

    // Pick up the launcher's mesh binding (TT_MESH_ID / TT_MESH_HOST_RANK) from env/rtoptions
    fabric_desc_.mesh_id = rtoptions_->get_fabric_mesh_id();
    fabric_desc_.host_rank = rtoptions_->get_fabric_mesh_host_rank();
    fabric_mesh_id_ = fabric_desc_.mesh_id;
    fabric_host_rank_ = fabric_desc_.host_rank;

    // Initialize distributed context
    distributed_context_ = distributed::multihost::DistributedContext::get_current_world();

    std::call_once(s_atfork_registered_, []() { pthread_atfork(prefork_check_all, nullptr, nullptr); });

    std::lock_guard<std::mutex> lock(s_registry_mutex_);
    s_registry_.insert(this);
}

MetalEnvImpl::~MetalEnvImpl() {
    {
        std::lock_guard<std::mutex> lock(s_registry_mutex_);
        s_registry_.erase(this);
    }
    // NOTE: the env-owned context (see ensure_context_registered) is intentionally torn down earlier, in
    // MetalEnv::~MetalEnv(), before the MetalEnv::impl_ unique_ptr is reset. MetalContext::teardown()
    // routes get_cluster()/rtoptions() back through *env_ (the outer MetalEnv), whose impl_ is already
    // nullptr by the time ~MetalEnvImpl runs, so destroying it here would dereference that null impl_.
    check_use_count_zero();
    teardown_fabric_objects();
    cluster_.reset();
    hal_.reset();
    rtoptions_.reset();
}

void MetalEnvImpl::acquire() { use_count_.fetch_add(1, std::memory_order_acq_rel); }
void MetalEnvImpl::release() { use_count_.fetch_sub(1, std::memory_order_acq_rel); }

bool MetalEnvImpl::check_use_count_zero() const {
    const int use_count = use_count_.load(std::memory_order_acquire);
    if (use_count > 0) {
        log_error(
            tt::LogMetal,
            "MetalEnv has {} outstanding reference(s) at teardown or fork. All objects using the MetalEnv (e.g. open "
            "devices) must stop using it before the MetalEnv is destroyed or the process forks.",
            use_count);
        return false;
    }
    return true;
}

llrt::RunTimeOptions& MetalEnvImpl::get_rtoptions() { return *rtoptions_; }
const Hal& MetalEnvImpl::get_hal() { return *hal_; }
const Hal& MetalEnvImpl::get_hal() const { return *hal_; }
Cluster& MetalEnvImpl::get_cluster() { return *cluster_; }
const Cluster& MetalEnvImpl::get_cluster() const { return *cluster_; }
const MetalEnvDescriptor& MetalEnvImpl::get_descriptor() const { return descriptor_; }

namespace {
// Decide whether to register Blackhole DRAM programmable cores (the "DRAM-core" / tensor-prefetcher
// path) in the HAL. Queryable afterwards via Hal::has_programmable_core_type(HalProgrammableCoreType::DRAM).
//
// A tri-state env var (TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES) overrides the auto-detect:
//   =1 → force enable, =0 → force disable, unset → auto-detect (below).
//
// Auto-detect resolves firmware support only (architecture + firmware-bundle floor, via
// check_firmware_capabilities). DRAM harvesting no longer disables the core type: DRAM programs and
// GCB credit targets resolve sender coordinates from each device's SOC descriptor.
bool should_enable_blackhole_dram_programmable_cores(const Cluster& cluster, const llrt::RunTimeOptions& rtoptions) {
    const auto override = rtoptions.get_blackhole_dram_programmable_cores_override();
    if (override.has_value()) {
        log_info(
            tt::LogMetal,
            "TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES={} — {} DRAM programmable cores",
            *override ? "1" : "0",
            *override ? "force enabling" : "force disabling");
        return *override;
    }

    FirmwareCapabilityRequest req;
    req.dram_programmable_cores = true;
    FirmwareCapabilityResult res;
    check_firmware_capabilities(
        cluster.arch(),
        {.firmware_bundle = cluster.get_cluster_desc()->get_cluster_firmware_bundle_version()},
        req,
        res);
    return res.dram_programmable_cores;
}

// The message of an error thrown by TT_FATAL or TT_THROW, without its location and backtrace; e.what() otherwise.
std::string error_message(const std::exception& e) {
    const std::string_view what = e.what();
    constexpr std::string_view info = "info:\n";
    const size_t start = what.find(info);
    if (start == std::string_view::npos) {
        return std::string(what);
    }
    const std::string_view message = what.substr(start + info.size());
    return std::string(message.substr(0, message.find('\n')));
}

// Takes the seat lock of every DRAM core metal programs and resets, so no DRISC service can start on one while this
// env exists. Holds them all in `held`, or holds none and returns why: another process holds one, or taking one
// failed.
std::optional<std::string> hold_dram_core_seats(
    const Cluster& cluster, std::vector<internal::drisc_service::SeatLock>& held) {
    for (const ChipId chip : cluster.all_chip_ids()) {
        const uint64_t asic_id = cluster.get_unique_chip_ids().at(chip);
        for (const CoreCoord& core : cluster.get_soc_desc(chip).get_metal_dram_cores(CoordSystem::NOC0)) {
            std::optional<internal::drisc_service::SeatLock> lock;
            try {
                lock = internal::drisc_service::SeatLock::try_acquire_exclusive(
                    {.asic_id = asic_id,
                     .noc0_x = static_cast<uint32_t>(core.x),
                     .noc0_y = static_cast<uint32_t>(core.y)});
            } catch (const std::exception& e) {
                held.clear();
                return fmt::format("taking the DRAM cores' DRISC seat locks failed ({})", error_message(e));
            }
            if (!lock.has_value()) {
                held.clear();
                return fmt::format(
                    "another process (a DRISC service client or metal) holds the seat of chip {} DRAM core {} (ASIC "
                    "{})",
                    chip,
                    core.str(),
                    asic_id);
            }
            held.push_back(std::move(*lock));
        }
    }
    return std::nullopt;
}

// Narrows the DRAM cores metal takes, on every chip, to the seats TT_METAL_DRAM_KERNEL_SEATS names. Throws when a seat
// names a bank the chip does not have.
void reserve_dram_kernel_seats(Cluster& cluster, const std::vector<std::pair<uint32_t, uint32_t>>& seats) {
    for (const ChipId chip : cluster.all_chip_ids()) {
        const metal_SocDescriptor& soc_desc = cluster.get_soc_desc(chip);
        std::vector<CoreCoord> reserved;
        reserved.reserve(seats.size());
        for (const auto& [bank, noc] : seats) {
            reserved.push_back(
                soc_desc.get_physical_dram_core_from_logical(dram_seat_logical_core(soc_desc, bank, noc, chip)));
        }
        cluster.restrict_metal_dram_cores(chip, reserved);
    }
}

// The qsr.s1 emulator model only routes device NoC traffic through the boot-programmed
// address-translation tables, so tt-metal defaults it to the grendel_qsr1 ATT map.
// Set the qsr.s1 ATT default from the simulator path alone. Only called when the user did not set
// TT_METAL_NOC_ATT.
void default_quasar_noc_att_from_path(llrt::RunTimeOptions& rtoptions) {
    if (!rtoptions.is_qsr_s1_simulator()) {
        return;
    }
    rtoptions.set_noc_att_map("grendel_qsr1");
    log_info(
        tt::LogMetal,
        "TT_METAL_NOC_ATT defaulted to grendel_qsr1 for the qsr.s1 simulator '{}' (set TT_METAL_NOC_ATT=off to opt "
        "out)",
        rtoptions.get_simulator_name());
}

// A listed emulator model whose soc descriptor declares the full DRAM tile backs all of it, so an ATT run of
// quasar_aether_2x3 (64 MiB DRAM window) moves to quasar_aether_2x3_uncapped, whose DRAM window covers the tile.
void switch_quasar_noc_att_for_full_dram(const Cluster& cluster, llrt::RunTimeOptions& rtoptions) {
    const std::set<ChipId> chips = cluster.all_chip_ids();
    if (rtoptions.get_noc_att_map() != "quasar_aether_2x3" || chips.empty() ||
        quasar_emu::find_model(rtoptions.get_simulator_name()) == nullptr) {
        return;
    }
    const uint64_t declared_dram_size = cluster.get_soc_desc(*chips.begin()).get_dram_bank_size();
    if (!quasar_emu::backs_declared_dram(declared_dram_size)) {
        return;
    }
    rtoptions.set_noc_att_map("quasar_aether_2x3_uncapped");
    log_info(
        tt::LogMetal,
        "Quasar emulator model '{}' backs its full {} MiB DRAM tile: TT_METAL_NOC_ATT map quasar_aether_2x3 switched "
        "to quasar_aether_2x3_uncapped",
        rtoptions.get_simulator_name(),
        declared_dram_size >> 20);
}

}  // namespace

void MetalEnvImpl::initialize_base_objects() {
    this->rtoptions_ = std::make_unique<llrt::RunTimeOptions>();

    if (descriptor_.is_mock_device()) {
        log_info(tt::LogMetal, "Using programmatically configured mock mode: {}", *descriptor_.mock_cluster_desc_path);
        this->rtoptions_->set_mock_cluster_desc(*descriptor_.mock_cluster_desc_path);
    } else if (this->rtoptions_->get_target_device() == tt::TargetDevice::Mock) {
        // Mock mode selected through TT_METAL_MOCK_CLUSTER_DESC_PATH. Record the resolved target so that
        // get_descriptor() and is_mock_device() describe the environment that was actually created.
        descriptor_.mock_cluster_desc_path = this->rtoptions_->get_mock_cluster_desc_path();
    }
    if (this->rtoptions_->get_target_device() == tt::TargetDevice::Silicon) {
        physical_devices_claim_.emplace();
    }

    const auto platform_arch = get_platform_architecture(*this->rtoptions_);

    // Default the ATT map for the qsr.s1 model before constructing the Cluster, whose constructor
    // opens the simulator. Only when TT_METAL_NOC_ATT is not set at all.
    if (platform_arch == tt::ARCH::QUASAR && this->rtoptions_->get_simulator_enabled() &&
        !this->rtoptions_->is_noc_att_specified()) {
        default_quasar_noc_att_from_path(*this->rtoptions_);
    }
    if (platform_arch == tt::ARCH::QUASAR && this->rtoptions_->get_noc_att_map() == "grendel_qsr1") {
        setenv("TT_UMD_NOC_ATT", "grendel_qsr1", 0);
    }

    cluster_ = std::make_unique<Cluster>(*this->rtoptions_);
    if (platform_arch == tt::ARCH::QUASAR && this->rtoptions_->get_simulator_enabled()) {
        switch_quasar_noc_att_for_full_dram(*cluster_, *this->rtoptions_);
    }
    this->verify_fw_capabilities();

    if (platform_arch == tt::ARCH::QUASAR && this->rtoptions_->get_fast_dispatch()) {
        // An explicit TT_METAL_DRAM_BACKED_CQ setting (including =0) wins over the force-enable.
        if (!this->rtoptions_->is_dram_backed_cq_specified()) {
            log_info(
                tt::LogMetal,
                "Enabling DRAM-backed command queues for Quasar simulator because host hugepages are not available");
            this->rtoptions_->set_dram_backed_cq(true);
        }
    }

    // Get is_base_routing_fw_enabled from the already-constructed Cluster instead of running
    // a throwaway TopologyDiscovery via get_cluster_type_from_cluster_desc().
    const bool is_base_routing_fw_enabled = cluster_->is_base_routing_fw_enabled();
    const auto dram_cores_override = this->rtoptions_->get_blackhole_dram_programmable_cores_override();
    bool enable_dram_cores = should_enable_blackhole_dram_programmable_cores(*this->cluster_, *this->rtoptions_);
    const bool dram_kernel_seats_named = !this->rtoptions_->get_dram_kernel_seats().empty();
    if (dram_kernel_seats_named) {
        TT_FATAL(
            platform_arch == tt::ARCH::BLACKHOLE && cluster_->get_target_device_type() == tt::TargetDevice::Silicon,
            "TT_METAL_DRAM_KERNEL_SEATS names DRAM cores of Blackhole silicon");
        TT_FATAL(
            enable_dram_cores,
            "TT_METAL_DRAM_KERNEL_SEATS needs the DRAM programmable cores, which are off: the firmware is older than "
            "19.12.0.0, or TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0");
        reserve_dram_kernel_seats(*this->cluster_, this->rtoptions_->get_dram_kernel_seats());
    }
    if (!enable_dram_cores) {
        dram_cores_off_reason_ = dram_cores_override.has_value()
                                     ? "TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=0"
                                     : "they auto-enable on Blackhole with firmware >= 19.12.0.0";
    } else if (
        platform_arch == tt::ARCH::BLACKHOLE && cluster_->get_target_device_type() == tt::TargetDevice::Silicon) {
        if (auto reason = hold_dram_core_seats(*this->cluster_, this->dram_core_seat_locks_)) {
            TT_FATAL(
                !dram_kernel_seats_named,
                "TT_METAL_DRAM_KERNEL_SEATS is set, but {}, so metal cannot take the seats it names",
                *reason);
            TT_FATAL(
                !dram_cores_override.has_value(),
                "TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES=1, but {}, so metal cannot safely turn its DRAM "
                "programmable cores on. Unset the variable to run with them off.",
                *reason);
            log_warning(tt::LogMetal, "Disabling Blackhole DRAM programmable cores for this process: {}", *reason);
            enable_dram_cores = false;
            dram_cores_off_reason_ = std::move(*reason);
        }
    }
    this->hal_ = std::make_unique<Hal>(
        platform_arch,
        is_base_routing_fw_enabled,
        this->rtoptions_->get_enable_2_erisc_mode(),
        get_profiler_dram_bank_size_for_hal_allocation(*this->rtoptions_),
        this->rtoptions_->get_dram_backed_cq(),
        this->rtoptions_->get_simulator_enabled(),
        enable_dram_cores,
        this->rtoptions_->get_eth_ptp_trace(),
        // just take the descriptor of the first device
        this->cluster_->get_quasar_ip_variant());
    if (!this->hal_->has_programmable_core_type(HalProgrammableCoreType::DRAM) && dram_cores_off_reason_.empty()) {
        dram_cores_off_reason_ =
            platform_arch == tt::ARCH::BLACKHOLE ? "the simulator does not support them" : "only Blackhole has them";
    }
    if (platform_arch == tt::ARCH::QUASAR) {
        log_info(tt::LogMetal, "Quasar IP variant: {}", this->cluster_->get_quasar_ip_variant());
    }

    this->rtoptions_->ParseAllFeatureEnv(*hal_);
    this->cluster_->set_hal(hal_.get());
}

void MetalEnvImpl::verify_fw_capabilities() {
    FirmwareCapabilityRequest req;
    req.enable_2_erisc_mode = this->rtoptions_->get_enable_2_erisc_mode();
    req.eth_ptp_trace = this->rtoptions_->get_eth_ptp_trace();

    FirmwareCapabilityResult res;
    const auto platform_arch = get_platform_architecture(*this->rtoptions_);
    if (!check_firmware_capabilities(platform_arch, {.eth_fw = cluster_->get_ethernet_firmware_version()}, req, res)) {
        this->rtoptions_->set_enable_2_erisc_mode(res.enable_2_erisc_mode);
        this->rtoptions_->set_eth_ptp_trace(res.eth_ptp_trace);
    }
}

// ─── Fabric config ────────────────────────────────────────────────────────────

tt_fabric::FabricConfig MetalEnvImpl::get_fabric_config() const { return fabric_config_; }

tt_fabric::FabricReliabilityMode MetalEnvImpl::get_fabric_reliability_mode() const { return fabric_reliability_mode_; }

const tt_fabric::FabricRouterConfig& MetalEnvImpl::get_fabric_router_config() const { return fabric_router_config_; }

tt_fabric::FabricTensixConfig MetalEnvImpl::get_fabric_tensix_config() const { return fabric_tensix_config_; }

tt_fabric::FabricUDMMode MetalEnvImpl::get_fabric_udm_mode() const { return fabric_udm_mode_; }

tt_fabric::FabricManagerMode MetalEnvImpl::get_fabric_manager() const { return fabric_manager_; }

uint8_t MetalEnvImpl::get_num_fabric_active_routing_planes() const { return num_fabric_active_routing_planes_; }

void MetalEnvImpl::configure_fabric(const FabricSettings& fabric) {
    // The control plane is the first object built from the fabric configuration, so its existence marks the
    // configuration as committed.
    std::lock_guard<std::mutex> lock(control_plane_mutex_);
    TT_FATAL(
        !control_plane_,
        "configure_fabric() is not allowed after the fabric topology has been materialized by get_system_mesh() or a "
        "create_* call. Configure fabric before those calls.");

    apply_fabric_settings(fabric);
    fabric_desc_ = fabric;
}

void MetalEnvImpl::apply_fabric_settings(const FabricSettings& fabric) {
    if (fabric.fabric_config == tt_fabric::FabricConfig::DISABLED) {
        if (fabric.num_routing_planes.has_value()) {
            log_warning(
                tt::LogMetal,
                "Got num_routing_planes while disabling fabric, ignoring it and disabling all active routing planes");
        }
        num_fabric_active_routing_planes_ = 0;
    } else {
        if (fabric.num_routing_planes.has_value()) {
            TT_FATAL(
                fabric.num_routing_planes.value() > 0,
                "num_routing_planes must be greater than 0, got {}",
                fabric.num_routing_planes.value());
        }
        // Unset means every available plane, matching set_fabric_config. Leaving this at 0 makes device open fatal
        // in Cluster::configure_ethernet_cores_for_fabric_routers.
        num_fabric_active_routing_planes_ = fabric.num_routing_planes.value_or(std::numeric_limits<uint8_t>::max());
    }

    fabric_config_ = fabric.fabric_config;
    fabric_reliability_mode_ = fabric.reliability_mode;
    fabric_tensix_config_ = fabric.fabric_tensix_config;
    fabric_udm_mode_ = fabric.fabric_udm_mode;
    fabric_manager_ = fabric.fabric_manager;
    fabric_router_config_ = fabric.router_config;
    fabric_mesh_id_ = fabric.mesh_id;
    fabric_host_rank_ = fabric.host_rank;
}

namespace {

// Rebuilding the control plane for a fabric change must not move devices of a published system mesh.
void check_fabric_rebuild_preserves_system_mesh(
    const distributed::SystemMesh& kept, const distributed::SystemMesh& rebuilt) {
    TT_FATAL(
        kept.shape() == rebuilt.shape() && kept.local_shape() == rebuilt.local_shape(),
        "Enabling fabric changed the system mesh shape from {} (local {}) to {} (local {})",
        kept.shape(),
        kept.local_shape(),
        rebuilt.shape(),
        rebuilt.local_shape());
    const auto kept_devices = kept.get_mapped_devices(std::nullopt);
    const auto rebuilt_devices = rebuilt.get_mapped_devices(std::nullopt);
    TT_FATAL(
        kept_devices.device_ids == rebuilt_devices.device_ids &&
            kept_devices.fabric_node_ids == rebuilt_devices.fabric_node_ids,
        "Enabling fabric changed the system mesh device mapping");
}

}  // namespace

void MetalEnvImpl::enable_fabric_for_dispatch() {
    TT_FATAL(
        this->fabric_config_ == tt_fabric::FabricConfig::DISABLED,
        "enable_fabric_for_dispatch() requires fabric to be disabled; fabric is {}",
        enchantum::to_string(this->fabric_config_));

    this->fabric_config_ = tt_fabric::FabricConfig::FABRIC_1D;
    this->fabric_reliability_mode_ = tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE;
    this->num_fabric_active_routing_planes_ = 1;

    {
        std::lock_guard<std::mutex> lock(control_plane_mutex_);
        this->rebuild_control_plane_keeping_system_mesh();
    }
    this->initialize_fabric_config();
}

void MetalEnvImpl::rebuild_control_plane_keeping_system_mesh() {
    if (!control_plane_) {
        return;
    }
    this->initialize_control_plane_impl();
    if (system_mesh_) {
        // SystemMesh copies what it needs from the control plane, so the published one stays valid across the
        // rebuild. The temporary mesh is only a check that the copy would have been the same.
        auto rebuilt = std::unique_ptr<distributed::SystemMesh>(new distributed::SystemMesh(*control_plane_));
        check_fabric_rebuild_preserves_system_mesh(*system_mesh_, *rebuilt);
    }
}

void MetalEnvImpl::register_context(MetalContext* ctx) {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    active_contexts_.insert(ctx);
}

void MetalEnvImpl::unregister_context(MetalContext* ctx) {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    active_contexts_.erase(ctx);
}

bool MetalEnvImpl::has_active_contexts() const {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    return !active_contexts_.empty();
}

bool MetalEnvImpl::has_active_devices() const {
    std::lock_guard<std::mutex> lock(contexts_mutex_);
    for (MetalContext* ctx : active_contexts_) {
        const auto& device_manager = ctx->device_manager();
        if (device_manager != nullptr && !device_manager->get_all_active_device_ids().empty()) {
            return true;
        }
    }
    return false;
}

void MetalEnvImpl::restore_configured_fabric() {
    if (fabric_desc_.fabric_config == tt_fabric::FabricConfig::DISABLED) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(control_plane_mutex_);
        if (fabric_config_ != tt_fabric::FabricConfig::DISABLED) {
            return;
        }
        TT_FATAL(
            !has_active_devices(),
            "Closing a mesh disabled the fabric of this MetalEnv while another of its meshes is still open. Close "
            "every mesh of the MetalEnv before opening a new one.");
        this->apply_fabric_settings(fabric_desc_);
        this->rebuild_control_plane_keeping_system_mesh();
    }
    this->initialize_fabric_config();
}

// configure_fabric() is the public way to set fabric, and it refuses changes once the topology is materialized.
// This entry point ignores that freeze: the legacy SetFabricConfig path reconfigures fabric while no devices are
// open, and doing so rebuilds the control plane and drops the system mesh.
bool MetalEnvImpl::set_fabric_config(
    tt_fabric::FabricConfig fabric_config,
    tt_fabric::FabricReliabilityMode reliability_mode,
    std::optional<uint8_t> num_routing_planes,
    tt_fabric::FabricTensixConfig fabric_tensix_config,
    tt_fabric::FabricUDMMode fabric_udm_mode,
    tt_fabric::FabricManagerMode fabric_manager,
    tt_fabric::FabricRouterConfig router_config) {
    // Reject transitions that would reinitialize the control plane while devices are still open.
    // Callers must close the mesh device first. Going TO DISABLED is allowed
    if (fabric_config != tt_fabric::FabricConfig::DISABLED) {
        const bool devices_still_open = MetalContext::instance_exists() && MetalContext::instance().device_manager() &&
                                        !MetalContext::instance().device_manager()->get_all_active_devices().empty();
        TT_FATAL(
            !devices_still_open,
            "SetFabricConfig({}) is not allowed while devices are still open: it would reinitialize the control "
            "plane underneath running fabric kernels and dangle the ControlPlane& held by the fabric firmware "
            "initializer. Close the mesh device before changing the fabric config to a non-DISABLED value.",
            enchantum::to_string(fabric_config));
    }

    // On failure, restore the previous config; the next control plane access rebuilds from it.
    auto rollback = ttsl::make_cleanup([this,
                                        prev_fabric_config = fabric_config_,
                                        prev_reliability_mode = fabric_reliability_mode_,
                                        prev_tensix_config = fabric_tensix_config_,
                                        prev_udm_mode = fabric_udm_mode_,
                                        prev_manager = fabric_manager_,
                                        prev_router_config = fabric_router_config_,
                                        prev_routing_planes = num_fabric_active_routing_planes_]() {
        fabric_config_ = prev_fabric_config;
        fabric_reliability_mode_ = prev_reliability_mode;
        fabric_tensix_config_ = prev_tensix_config;
        fabric_udm_mode_ = prev_udm_mode;
        fabric_manager_ = prev_manager;
        fabric_router_config_ = prev_router_config;
        num_fabric_active_routing_planes_ = prev_routing_planes;
        control_plane_.reset();
    });

    force_reinit_ = true;

    // Export channel trimming capture data before fabric config changes.
    // Must happen while fabric_config_ is still active and fabric context is alive.
    bool is_tearing_down_fabric =
        fabric_config == tt_fabric::FabricConfig::DISABLED && this->fabric_config_ != tt_fabric::FabricConfig::DISABLED;
    if (is_tearing_down_fabric) {
        tt::tt_fabric::export_channel_trimming_capture(*this);
    }

    if (this->fabric_config_ == tt_fabric::FabricConfig::DISABLED ||
        fabric_config == tt_fabric::FabricConfig::DISABLED) {
        this->fabric_config_ = fabric_config;
        this->fabric_reliability_mode_ = reliability_mode;
    } else {
        TT_FATAL(
            this->fabric_config_ == fabric_config,
            "Tried to override previous value of fabric config: {}, with: {}",
            enchantum::to_string(this->fabric_config_),
            enchantum::to_string(fabric_config));
    }

    if (this->fabric_config_ == tt_fabric::FabricConfig::DISABLED) {
        if (num_routing_planes.has_value()) {
            log_warning(
                tt::LogMetal,
                "Got num_routing_planes while disabling fabric, ignoring it and disabling all active routing planes");
        }

        std::move(rollback).cancel();
        this->teardown_fabric_config();
        return false;
    }

    if (num_routing_planes.has_value() && num_routing_planes.value() < this->num_fabric_active_routing_planes_) {
        // This is the expected, common case: DeviceManager's legacy dispatch-fallback path (see
        // DeviceManager::initialize) always requests num_routing_planes=1 to enable minimal fabric for dispatch,
        // regardless of how many routing planes the control plane already has active. Silently keeping the higher
        // existing value is correct behavior, not a misconfiguration, so this does not warrant warning severity.
        log_debug(
            tt::LogMetal,
            "Got num_routing_planes: {}, which is less than current value: {}, ignoring the override",
            num_routing_planes.value(),
            this->num_fabric_active_routing_planes_);
        std::move(rollback).cancel();
        return false;
    }

    const auto new_val = std::max(
        this->num_fabric_active_routing_planes_, num_routing_planes.value_or(std::numeric_limits<uint8_t>::max()));
    if (new_val != this->num_fabric_active_routing_planes_ && this->num_fabric_active_routing_planes_ > 0) {
        log_info(
            tt::LogMetal,
            "Overriding the number of routing planes to activate from {} to {}",
            this->num_fabric_active_routing_planes_,
            new_val);
    }
    this->num_fabric_active_routing_planes_ = new_val;

    this->fabric_tensix_config_ = fabric_tensix_config;
    this->fabric_udm_mode_ = fabric_udm_mode;
    this->fabric_manager_ = fabric_manager;
    this->fabric_router_config_ = router_config;

    if (control_plane_ != nullptr) {
        const auto prev_fabric_config = this->get_control_plane().get_fabric_config();
        // Reinitialization is still required unconditionally here (other fields such as
        // fabric_tensix_config_/fabric_udm_mode_/fabric_router_config_ may have changed even when
        // fabric_config_ itself has not), but the log message should only claim a "change"
        // occurred when the fabric config value actually differs; otherwise this fires on every
        // call (e.g. repeated no-op calls from callers that always pass the same config) and
        // floods logs with a misleading message.
        if (prev_fabric_config != this->fabric_config_) {
            log_info(
                tt::LogMetal,
                "Fabric config changed from {} to {}, reinitializing control plane",
                prev_fabric_config,
                this->fabric_config_);
        } else {
            log_debug(tt::LogMetal, "Fabric config unchanged ({}), reinitializing control plane", this->fabric_config_);
        }
        system_mesh_.reset();
        this->initialize_control_plane_impl();
    } else if (this->fabric_config_ == tt_fabric::FabricConfig::MGD_DEFAULT) {
        // Resolve now so the routing setup below sees the concrete config.
        this->get_control_plane();
    }

    // Active tt-fabric: refresh routing tables (control plane rebuild is not enough).
    if (tt::tt_fabric::is_tt_fabric_config(this->fabric_config_)) {
        this->initialize_fabric_config();
    }

    std::move(rollback).cancel();
    return true;
}

void MetalEnvImpl::teardown_fabric_config() {
    // defer clear_fabric_context to fabric firmware teardown if devices are still open
    const bool devices_still_open = has_active_devices();

    bool need_eager_control_plane = false;
    {
        std::lock_guard<std::mutex> lock(control_plane_mutex_);
        this->fabric_config_ = tt_fabric::FabricConfig::DISABLED;
        this->get_cluster().configure_ethernet_cores_for_fabric_routers(this->fabric_config_);
        this->num_fabric_active_routing_planes_ = 0;
        // When no control plane exists and no factory descriptor is configured, rebuild one eagerly here
        // (the pre-FSD behavior): leaving it null means the next consumer is the atexit firmware teardown,
        // which would lazily construct a control plane during static destruction — after function-local
        // statics it depends on (e.g. MeshGraph's proto-arch table) have been destroyed, aborting the
        // process. With a factory descriptor configured, skip instead: a STRICT build here rejects a
        // mismatched factory descriptor before the caller has chosen a mode.
        if (!devices_still_open) {
            if (this->control_plane_) {
                this->control_plane_->clear_fabric_context();
            } else if (!rtoptions_->has_factory_system_descriptor_path()) {
                need_eager_control_plane = true;
            }
        }
    }
    if (need_eager_control_plane) {
        this->get_control_plane().clear_fabric_context();
    }
}

void MetalEnvImpl::initialize_fabric_config() {
    if (this->fabric_config_ == tt_fabric::FabricConfig::DISABLED) {
        return;
    }

    auto& cp = this->get_control_plane();
    // Fabric-over-NoC reaches every device directly, so it only implements the all-to-all topology. The
    // converse does not hold: all-to-all is a logical topology that ethernet systems can implement too.
    TT_FATAL(
        !cp.fabric_uses_flat_addressing() || this->fabric_config_ == tt_fabric::FabricConfig::FABRIC_ALL_TO_ALL,
        "Fabric over NoC requires FabricConfig::FABRIC_ALL_TO_ALL, got {}",
        enchantum::to_string(this->fabric_config_));
    TT_FATAL(
        cp.fabric_uses_flat_addressing() || this->fabric_config_ != tt_fabric::FabricConfig::FABRIC_ALL_TO_ALL,
        "FabricConfig::FABRIC_ALL_TO_ALL is not yet supported over ethernet fabric routers");
    if (cp.fabric_uses_flat_addressing()) {
        // Horizon (QUASAR arch + HORIZON variant): no Ethernet fabric routers.
        // Routing tables are built from crossbar flat addresses via get_flat_address().
        cp.configure_routing_tables_for_fabric_flat_address();
    } else {
        // WH/BH/Quasar: Ethernet-based routing.
        this->get_cluster().configure_ethernet_cores_for_fabric_routers(
            this->fabric_config_, this->num_fabric_active_routing_planes_);
        cp.configure_routing_tables_for_fabric_ethernet_channels();
    }
}

void MetalEnvImpl::initialize_fabric_tensix_datamover_config(const tt_fabric::FabricTensixSessionInputs& inputs) {
    if (this->fabric_config_ == tt_fabric::FabricConfig::DISABLED) {
        return;
    }

    // Mock is included: this is control-plane/soc-descriptor derived (no device I/O), and the mock
    // fabric compile fatals on a null tensix_config_ when FabricTensixConfig != DISABLED.
    if (tt::tt_fabric::is_tt_fabric_config(this->fabric_config_)) {
        this->get_control_plane().get_fabric_context().get_builder_context().initialize_tensix_config(inputs);
    }
}

bool MetalEnvImpl::consume_force_reinit() {
    bool val = force_reinit_;
    force_reinit_ = false;
    return val;
}

// ─── Control plane ────────────────────────────────────────────────────────────

int MetalEnvImpl::ensure_context_registered(MetalEnv& env) {
    if (!registered_context_id_.has_value()) {
        registered_context_id_ = MetalContext::create_instance(env).get();
    }
    return *registered_context_id_;
}

void MetalEnvImpl::teardown_registered_context() {
    if (registered_context_id_.has_value()) {
        MetalContext::destroy_instance(/*check_device_count=*/false, ContextId{*registered_context_id_});
        registered_context_id_.reset();
    }
}

tt::tt_fabric::ControlPlane& MetalEnvImpl::get_control_plane() {
    std::lock_guard<std::mutex> lock(control_plane_mutex_);
    if (!control_plane_) {
        this->initialize_control_plane_impl();
    }
    return *control_plane_;
}

void MetalEnvImpl::initialize_control_plane() {
    std::lock_guard<std::mutex> lock(control_plane_mutex_);
    initialize_control_plane_impl();
}

void MetalEnvImpl::initialize_control_plane_impl() {
    if (custom_mesh_graph_desc_path_.has_value()) {
        log_debug(tt::LogDistributed, "Using custom mesh graph descriptor: {}", custom_mesh_graph_desc_path_.value());
        std::filesystem::path mesh_graph_desc_path = std::filesystem::path(custom_mesh_graph_desc_path_.value());
        TT_FATAL(
            std::filesystem::exists(mesh_graph_desc_path),
            "Custom mesh graph descriptor file not found: {}",
            mesh_graph_desc_path.string());

        log_info(tt::LogDistributed, "Using custom mesh graph descriptor: {}", mesh_graph_desc_path.string());
        this->construct_control_plane(mesh_graph_desc_path);
        return;
    }
    log_info(tt::LogDistributed, "Using auto discovery to generate mesh graph.");

    if (*distributed_context_->size() == 1) {
        this->construct_control_plane();
    } else {
        const auto cluster_type = get_cluster().get_cluster_type();
        auto fabric_type = tt::tt_fabric::get_fabric_type(this->fabric_config_, get_cluster().is_ubb_galaxy());
        std::filesystem::path mesh_graph_desc_path =
            tt::tt_fabric::MeshGraph::get_mesh_graph_descriptor_path_for_cluster_type(
                cluster_type, rtoptions_->get_root_dir(), fabric_type);

        log_debug(tt::LogMetal, "Using mesh graph descriptor: {}", mesh_graph_desc_path.string());

        TT_FATAL(!mesh_graph_desc_path.empty(), "No mesh graph descriptor found for cluster type");
        TT_FATAL(
            std::filesystem::exists(mesh_graph_desc_path),
            "Mesh graph descriptor file not found: {}",
            mesh_graph_desc_path.string());
        this->construct_control_plane(mesh_graph_desc_path);
    }
}

void MetalEnvImpl::construct_control_plane(const std::filesystem::path& mesh_graph_desc_path) {
    if (!logical_mesh_chip_id_to_physical_chip_id_mapping_.empty()) {
        log_info(tt::LogDistributed, "Using custom Fabric Node Id to physical chip mapping.");
        control_plane_ = std::make_unique<tt::tt_fabric::ControlPlane>(
            get_cluster(),
            *rtoptions_,
            get_hal(),
            *distributed_context_,
            mesh_graph_desc_path.string(),
            logical_mesh_chip_id_to_physical_chip_id_mapping_,
            this->control_plane_config());
    } else {
        control_plane_ = std::make_unique<tt::tt_fabric::ControlPlane>(
            get_cluster(),
            *rtoptions_,
            get_hal(),
            *distributed_context_,
            mesh_graph_desc_path.string(),
            this->control_plane_config());
    }
    fabric_config_ = control_plane_->get_fabric_config();
}

void MetalEnvImpl::construct_control_plane() {
    if (!logical_mesh_chip_id_to_physical_chip_id_mapping_.empty()) {
        log_warning(
            tt::LogDistributed,
            "Custom Fabric Node Id to physical chip mapping provided but no mesh graph descriptor path. "
            "Mapping will be ignored. Please provide a custom mesh graph descriptor path for custom logical to "
            "physical mapping.");
    }
    log_info(tt::LogDistributed, "Constructing control plane using auto-discovery (no mesh graph descriptor).");
    control_plane_ = std::make_unique<tt::tt_fabric::ControlPlane>(
        get_cluster(), *rtoptions_, get_hal(), *distributed_context_, this->control_plane_config());
    fabric_config_ = control_plane_->get_fabric_config();
}

FabricSettings MetalEnvImpl::control_plane_config() const {
    return FabricSettings{
        .fabric_config = fabric_config_,
        .reliability_mode = fabric_reliability_mode_,
        .num_routing_planes = num_fabric_active_routing_planes_,
        .fabric_tensix_config = fabric_tensix_config_,
        .fabric_udm_mode = fabric_udm_mode_,
        .fabric_manager = fabric_manager_,
        .router_config = fabric_router_config_,
        .mesh_id = fabric_mesh_id_,
        .host_rank = fabric_host_rank_};
}

// ─── System mesh ──────────────────────────────────────────────────────────────

distributed::SystemMesh& MetalEnvImpl::get_system_mesh() {
    std::lock_guard<std::mutex> lock(control_plane_mutex_);
    if (!system_mesh_) {
        if (!control_plane_) {
            this->initialize_control_plane_impl();
        }
        system_mesh_ = std::unique_ptr<distributed::SystemMesh>(new distributed::SystemMesh(*control_plane_));
    }
    return *system_mesh_;
}

// ─── Custom topology ──────────────────────────────────────────────────────────

void MetalEnvImpl::set_custom_fabric_topology(
    const std::string& mesh_graph_desc_file,
    const std::map<tt_fabric::FabricNodeId, ChipId>& logical_mesh_chip_id_to_physical_chip_id_mapping) {
    this->logical_mesh_chip_id_to_physical_chip_id_mapping_ = logical_mesh_chip_id_to_physical_chip_id_mapping;
    custom_mesh_graph_desc_path_ = mesh_graph_desc_file;
    this->set_fabric_config(fabric_config_, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
}

void MetalEnvImpl::set_default_fabric_topology() {
    system_mesh_.reset();
    control_plane_.reset();
    this->logical_mesh_chip_id_to_physical_chip_id_mapping_.clear();

    if (rtoptions_->is_custom_fabric_mesh_graph_desc_path_specified()) {
        custom_mesh_graph_desc_path_ = rtoptions_->get_custom_fabric_mesh_graph_desc_path();
    } else {
        custom_mesh_graph_desc_path_ = std::nullopt;
    }
    this->set_fabric_config(fabric_config_, tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE);
}

// ─── Distributed context ──────────────────────────────────────────────────────

namespace {
std::shared_ptr<distributed::multihost::DistributedContext> construct_compute_only_distributed_context(
    tt::tt_fabric::ControlPlane& control_plane) {
    const auto& global_context = distributed::multihost::DistributedContext::get_current_world();
    if (*global_context->size() == 1) {
        return global_context;
    }

    const auto& mesh_graph = control_plane.get_mesh_graph();

    if (mesh_graph.get_switch_ids().empty()) {
        return global_context;
    }

    const auto& compute_mesh_ids = mesh_graph.get_mesh_ids();
    const auto& global_logical_bindings = control_plane.get_global_logical_bindings();

    std::unordered_set<int> compute_mpi_ranks;
    for (const auto& [rank, mesh_binding] : global_logical_bindings) {
        const auto& [mesh_id, _] = mesh_binding;
        if (std::find(compute_mesh_ids.begin(), compute_mesh_ids.end(), mesh_id) != compute_mesh_ids.end()) {
            compute_mpi_ranks.insert(rank.get());
        }
    }

    if (compute_mpi_ranks.empty()) {
        TT_THROW("No compute meshes found in mesh graph.");
    }

    std::vector<int> compute_ranks_vec(compute_mpi_ranks.begin(), compute_mpi_ranks.end());
    std::sort(compute_ranks_vec.begin(), compute_ranks_vec.end());

    int current_rank = *global_context->rank();
    bool is_current_rank_in_compute =
        std::find(compute_ranks_vec.begin(), compute_ranks_vec.end(), current_rank) != compute_ranks_vec.end();

    if (!is_current_rank_in_compute) {
        return control_plane.get_host_local_context();
    }

    return global_context->create_sub_context(compute_ranks_vec);
}
}  // namespace

const distributed::multihost::DistributedContext& MetalEnvImpl::full_world_distributed_context() const {
    TT_FATAL(distributed_context_, "Distributed context not initialized.");
    return *distributed_context_;
}

const distributed::multihost::DistributedContext& MetalEnvImpl::global_distributed_context() {
    if (!control_plane_) {
        return *distributed_context_;
    }
    if (!compute_only_distributed_context_) {
        compute_only_distributed_context_ = construct_compute_only_distributed_context(get_control_plane());
    }
    return *compute_only_distributed_context_;
}

std::shared_ptr<distributed::multihost::DistributedContext> MetalEnvImpl::get_distributed_context_ptr() {
    TT_FATAL(distributed_context_, "Distributed context not initialized.");
    return distributed_context_;
}

void MetalEnvImpl::teardown_fabric_objects() {
    system_mesh_.reset();
    control_plane_.reset();
    distributed_context_.reset();
    compute_only_distributed_context_.reset();
}

// ─── MetalEnv public forwarding ───────────────────────────────────────────────

MetalEnv::MetalEnv(MetalEnvDescriptor descriptor) : impl_(std::make_unique<MetalEnvImpl>(std::move(descriptor))) {}

MetalEnv::~MetalEnv() {
    // Destroy the env-owned MetalContext (if any) while impl_ is still valid: MetalContext::teardown()
    // reaches back through *env_ -> MetalEnv::impl_, which unique_ptr::reset() nulls before running
    // ~MetalEnvImpl. See ensure_context_registered / teardown_registered_context.
    impl_->teardown_registered_context();
    this->impl_.reset();
}

const MetalEnvDescriptor& MetalEnv::get_descriptor() const { return impl_->get_descriptor(); }

void MetalEnv::configure_fabric(const FabricSettings& fabric) { impl_->configure_fabric(fabric); }

const FabricSettings& MetalEnv::get_fabric_settings() const { return impl_->get_fabric_settings(); }

uint32_t MetalEnv::get_num_pcie_devices() const { return impl_->get_cluster().number_of_pci_devices(); }
uint32_t MetalEnv::get_num_available_devices() const { return impl_->get_cluster().number_of_user_devices(); }
ClusterType MetalEnv::get_cluster_type() const { return impl_->get_cluster().get_cluster_type(); }
std::string MetalEnv::serialize_cluster_descriptor() const {
    return impl_->get_cluster().get_cluster_desc()->serialize_to_file().string();
}
MetalDeviceProperties MetalEnv::get_device_properties() const { return MetalDeviceProperties(*impl_); }

tt::ARCH MetalDeviceProperties::arch() const { return impl_->get_cluster().arch(); }
std::string MetalDeviceProperties::arch_name() const { return tt::get_string_lowercase(arch()); }
uint32_t MetalDeviceProperties::node_local_mem_size() const {
    return impl_->get_hal().get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
}
uint32_t MetalDeviceProperties::dram_alignment() const { return impl_->get_hal().get_alignment(HalMemType::DRAM); }
uint32_t MetalDeviceProperties::node_local_mem_alignment() const {
    return impl_->get_hal().get_alignment(HalMemType::L1);
}
uint32_t MetalDeviceProperties::alignment(BufferType buffer_type) const {
    switch (buffer_type) {
        case BufferType::DRAM:
        case BufferType::TRACE: return dram_alignment();
        case BufferType::L1:
        case BufferType::L1_SMALL: return node_local_mem_alignment();
        default: TT_THROW("No alignment for buffer type {}", enchantum::to_string(buffer_type));
    }
}
uint32_t MetalDeviceProperties::num_dataflow_buffers() const { return impl_->get_hal().get_num_dataflow_buffers(); }
uint32_t MetalDeviceProperties::max_worker_node_local_mem_unreserved_size() const {
    const Hal& hal = impl_->get_hal();
    size_t node_local_mem_end = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
                                hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    return node_local_mem_end - hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::KERNEL_CONFIG);
}
float MetalDeviceProperties::sfpu_eps() const { return impl_->get_hal().get_eps(); }
float MetalDeviceProperties::sfpu_nan() const { return impl_->get_hal().get_nan(); }
float MetalDeviceProperties::sfpu_inf() const { return impl_->get_hal().get_inf(); }

distributed::SystemMesh& MetalEnv::get_system_mesh() {
    // If a mesh-owned context is already active on this env, reuse its control plane instead of registering an
    // env-owned context (which would fail on silicon, where only one silicon context is permitted at a time).
    if (!impl_->has_active_contexts()) {
        impl_->ensure_context_registered(*this);
    }
    return impl_->get_system_mesh();
}

}  // namespace tt::tt_metal

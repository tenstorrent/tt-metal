// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "risc_firmware_initializer.hpp"

#include "impl/emulation/emule_hooks.hpp"

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <thread>

#include <enchantum/enchantum.hpp>
#include <tracy/Tracy.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "context/metal_context.hpp"
#include "debug/l1_ecc_halt.hpp"
#include "device/device_event_listener.hpp"
#include "impl/context/context_descriptor.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "allocator/l1_banking_allocator.hpp"
#include "debug/noc_logging.hpp"
#include "dispatch/dispatch_core_manager.hpp"
#include "dispatch/topology.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/dispatch/kernel_config/tensor_prefetcher.hpp"
#include "impl/dispatch/host_transfer_stats.hpp"
#include "jit_build/build.hpp"
#include "jit_build/build_env_manager.hpp"
#include "jit_build/jit_device_config.hpp"
#include "llrt/llrt.hpp"
#include "common/executor.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include "fabric/fabric_context.hpp"
#include "hostdev/eth_link.h"
#include "hostdev/keraunos_noc_channels.h"
#include "hostdev/keraunos_spa_routes.h"
#include "hostdev/mimir_cce_spa_routes.h"
#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-umd/coordinates/grendel_noc_address_resolver.hpp>
#include <tt-umd/types/blackhole_eth.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::tt_metal {

namespace {

// True when this Quasar chip's soc descriptor lists ethernet cores.
bool quasar_device_has_ethernet_cores(const Cluster& cluster, ChipId device_id) {
    return cluster.arch() == ARCH::QUASAR && !cluster.get_soc_desc(device_id).logical_eth_core_to_chan_map.empty();
}

// A Quasar chip with Ethernet cores whose descriptor lists them as Keraunos cores (keraunos.cores).
bool quasar_device_has_keraunos_cores(const Cluster& cluster, ChipId device_id) {
    return quasar_device_has_ethernet_cores(cluster, device_id) &&
           !cluster.get_soc_desc(device_id).get_arch_descriptor().get_keraunos().cores.empty();
}

tt::umd::RiscType dram_core_reset_riscs(ARCH arch) {
    // Harts only. RiscType::ALL also holds the CCE uncore and, on deassert, reprograms the DMRISC
    // remap. SMC firmware owns both on full Grendel, and chippy owns both on the Mimir-local path.
    return arch == ARCH::QUASAR ? tt::umd::RiscType::ALL_NEO_DMS : tt::umd::RiscType::BRISC;
}

// At exit, reset only the CCE harts and leave the uncore running, matching the state chippy bring-up leaves.
// A full reset would also reset the uncore, and then TL1 and the DMRISC remap stay unreachable to the host
// until another process's CreateDevice releases the uncore again.
tt::umd::RiscType dram_core_teardown_reset_riscs(ARCH arch) {
    return arch == ARCH::QUASAR ? tt::umd::RiscType::ALL_DATA_MOVEMENT : tt::umd::RiscType::BRISC;
}

// Port this core uses to reach SPA instance `dest`. Local GDDR stays on D2D0: that is the window
// the remapper claims. A recorded peer route selects the port. With no topology, Mimir 0 reaches
// any other instance through D2D1 and every other sender uses D2D0.
uint8_t gddr_cce_port(const tt::umd::SocDescriptor& soc, uint32_t channel, uint32_t sender, uint32_t dest) {
    if (dest == sender) {
        return 0;
    }
    const auto& channels = soc.get_arch_descriptor().get_mimir_channels();
    if (channels.empty()) {
        return sender == 0 ? 1 : 0;
    }
    TT_FATAL(channel < channels.size(), "CCE channel {} has no mimir_channels entry", channel);
    for (const auto& route : channels[channel].routes) {
        if (route.peer_instance == dest) {
            TT_FATAL(route.d2d < 2, "CCE GDDR route d2d {} is not 0 or 1", route.d2d);
            return static_cast<uint8_t>(route.d2d);
        }
    }
    return 0;
}

// Package SPA of HSIO 0's CCE0 SRAM: identity DMRISC windows over HSIO SPA 0x12_0400_0000 + n * tile_stride, with the
// CCE SRAM 0x280_0000 into each tile (bringup_mmk.py programs them).
constexpr uint64_t kKeraunosHsioSramSpaBase = 0x12'0680'0000ULL;

MimirCceSpaRoutes mimir_cce_spa_routes_for_channel(const metal_SocDescriptor& soc, uint32_t channel) {
    const auto& channels = soc.get_arch_descriptor().get_mimir_channels();
    uint32_t sender = channel;
    if (!channels.empty()) {
        TT_FATAL(channel < channels.size(), "CCE channel {} has no mimir_channels entry", channel);
        sender = channels[channel].instance;
    }
    const tt::umd::GrendelAddressWindows windows{};
    MimirCceSpaRoutes routes{};
    routes.gddr_d2d_base[0] = windows.dram_base;
    routes.gddr_d2d_base[1] = windows.dram_base + MIMIR_CCE_GDDR_D2D_LANE_INSTANCES * windows.dram_stride;
    routes.gddr_instance_stride = windows.dram_stride;
    routes.sram_spa_base = windows.dram_l1_base;
    routes.sram_tile_stride = windows.dram_l1_stride;
    for (uint32_t dest = 0; dest < MIMIR_CCE_SPA_ROUTES_MAX_INSTANCES; ++dest) {
        routes.gddr_d2d[dest] = gddr_cce_port(soc, channel, sender, dest);
    }
    // A Mimir CCE reaches Keraunos HSIO SRAM through the package address the Keraunos CCEs use for it.
    const auto& arch = soc.get_arch_descriptor();
    if (!arch.get_keraunos().cores.empty()) {
        routes.keraunos_sram_base = kKeraunosHsioSramSpaBase;
        routes.keraunos_tile_stride = arch.get_keraunos().tile_stride.value_or(0);
        routes.keraunos_cce_sram_size = arch.get_eth_l1_size();
    }
    return routes;
}

// The routes a kernel on one Keraunos HSIO CCE uses, filled from the descriptor's keraunos and mimir_channels
// blocks. Keraunos sits on the D2D1 lane of the package ATT, so its Mimir GDDR windows are the D2D1 ones.
KeraunosSpaRoutes keraunos_spa_routes_for_core(const metal_SocDescriptor& soc, const tt::umd::KeraunosCore& core) {
    const auto& arch = soc.get_arch_descriptor();
    const auto& keraunos = arch.get_keraunos();
    const tt::umd::GrendelAddressWindows windows{};
    KeraunosSpaRoutes routes{};
    routes.hsio_sram_base = kKeraunosHsioSramSpaBase;
    routes.hsio_tile_stride = keraunos.tile_stride.value_or(0);
    routes.eth_cce_sram_size = arch.get_eth_l1_size();
    routes.mimir_cce_sram_base = windows.dram_l1_base;
    routes.mimir_cce_sram_stride = windows.dram_l1_stride;
    const size_t channels = arch.get_mimir_channels().size();
    const uint32_t num_mimirs = static_cast<uint32_t>(std::min<size_t>(channels == 0 ? 2 : channels, KERAUNOS_SPA_ROUTES_MAX_MIMIRS));
    routes.num_mimirs = num_mimirs;
    for (uint32_t mimir = 0; mimir < num_mimirs; ++mimir) {
        routes.mimir_gddr_base[mimir] =
            windows.dram_base + (MIMIR_CCE_GDDR_D2D_LANE_INSTANCES + mimir) * windows.dram_stride;
    }
    routes.hsio = core.hsio;
    for (const auto& c : keraunos.cores) {
        routes.num_hsio += c.eth_cce == 0 ? 1 : 0;
    }
    return routes;
}

std::optional<uint32_t> dram_channel_for_translated_core(const metal_SocDescriptor& soc, const CoreCoord& translated) {
    // Matches get_metal_dram_cores: once any view is programmable, only those views are CCE cores.
    const bool only_programmable = soc.arch == tt::ARCH::QUASAR && soc.has_programmable_dram_views();
    for (size_t view = 0; view < soc.dram_bank_endpoint_coords.size(); ++view) {
        if (only_programmable && !soc.is_dram_view_programmable(static_cast<int>(view))) {
            continue;
        }
        for (const auto& endpoint : soc.dram_bank_endpoint_coords[view]) {
            if (endpoint.x == translated.x && endpoint.y == translated.y) {
                return static_cast<uint32_t>(soc.get_channel_for_dram_view(static_cast<int>(view)));
            }
        }
    }
    return std::nullopt;
}

// The Ethernet-link slot (HalL1MemAddrType::ETH_LINK) of linked Quasar Ethernet core `logical_eth` on `chip`. Fatal
// when the cluster's link table has no peer for the core, or the peer has no keraunos.cores entry.
EthLink quasar_eth_link_slot(const Cluster& cluster, ChipId chip, const CoreCoord& logical_eth) {
    const auto& soc = cluster.get_soc_desc(chip);
    const uint32_t chan = soc.logical_eth_core_to_chan_map.at(logical_eth);
    EthLink slot{};
    const auto& connections = cluster.get_ethernet_connections();
    const auto chip_links = connections.find(chip);
    TT_FATAL(
        chip_links != connections.end() && chip_links->second.contains(chan),
        "Chip {} Ethernet core {} (channel {}) is active, but the cluster's link table lists no peer for it",
        chip,
        logical_eth.str(),
        chan);
    const auto& [peer_chip, peer_chan] = chip_links->second.at(chan);
    slot.peer_tile = cluster.get_soc_desc(peer_chip).get_keraunos_core_for_channel(peer_chan).hsio;
    slot.valid = ETH_LINK_VALID;
    return slot;
}

// The Ethernet channels (KeraunosNocChannels, hostdev/keraunos_noc_channels.h) of Keraunos chip `chip`, from its SoC
// descriptor, the same for every core of the chip. Fatal when the chip has more channels than the record holds, a
// core on a tile its cores word has no bit for, or a Keraunos core whose virtual coordinate is not
// (KERAUNOS_NOC_CCE0_X + eth_cce, hsio), the rule the device resolves a core's own coordinate by.
KeraunosNocChannels keraunos_noc_channels(const Cluster& cluster, ChipId chip) {
    const auto& soc = cluster.get_soc_desc(chip);
    const uint32_t num_channels = soc.get_num_eth_channels();
    TT_FATAL(
        num_channels <= KERAUNOS_NOC_CHANNELS_MAX,
        "Chip {} has {} Ethernet channels, a Keraunos CCE resolves {}",
        chip,
        num_channels,
        KERAUNOS_NOC_CHANNELS_MAX);
    KeraunosNocChannels channels{};
    channels.num_channels = num_channels;
    for (uint32_t chan = 0; chan < num_channels; chan++) {
        const tt::umd::KeraunosCore& core = soc.get_keraunos_core_for_channel(chan);
        const CoreCoord virtual_core = cluster.get_virtual_coordinate_from_logical_coordinates(
            chip, soc.get_eth_core_for_channel(chan, CoordSystem::LOGICAL), CoreType::ETH);
        TT_FATAL(
            virtual_core.x == KERAUNOS_NOC_CCE0_X + core.eth_cce && virtual_core.y == core.hsio,
            "Chip {} Ethernet channel {} (HSIO tile {}, CCE{}) is at virtual {}, not ({}, {})",
            chip,
            chan,
            core.hsio,
            core.eth_cce,
            virtual_core.str(),
            KERAUNOS_NOC_CCE0_X + core.eth_cce,
            core.hsio);
        const uint8_t entry = keraunos_noc_channel(core.hsio, core.eth_cce);
        TT_FATAL(
            core.hsio < KERAUNOS_NOC_CORES_MAX / 2,
            "Chip {} Ethernet channel {} is on HSIO tile {}, a Keraunos CCE resolves tiles below {}",
            chip,
            chan,
            core.hsio,
            KERAUNOS_NOC_CORES_MAX / 2);
        channels.channels[chan] = entry;
        channels.cores |= 1u << entry;
    }
    channels.valid = KERAUNOS_NOC_CHANNELS_VALID;
    return channels;
}

int firmware_wait_timeout_ms(const llrt::RunTimeOptions& rtoptions) {
    // Default timeout for real silicon.
    constexpr int kDefaultTimeoutMs = 10'000;
    // Functional sim (.so) is slower than silicon; sometimes 10s is not enough, so use half a minute.
    constexpr int kFunctionalSimTimeoutMs = 30'000;
    // SiVal AXI emulation reports firmware completion after the host has finished loading it.
    // JTAG takes 15 to 20 ms per 32-bit access, so its completion polls are slower still.
    constexpr int kEmulatorTimeoutMs = 60'000;

    if (rtoptions.get_simulator_enabled()) {
        // RTL sim directory backends are event-driven and much slower than functional ttsim (.so).
        // llrt treats timeout_ms==0 on sim as infinite wait; TT_METAL_OPERATION_TIMEOUT_SECONDS bounds it.
        if (rtoptions.get_simulator_path().extension() != ".so") {
            const auto bound = rtoptions.get_timeout_duration_for_operations();
            return bound.count() > 0.0f
                       ? static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(bound).count())
                       : 0;
        }
        return kFunctionalSimTimeoutMs;
    }
    if (rtoptions.get_target_device() == tt::TargetDevice::EmuAxi ||
        rtoptions.get_target_device() == tt::TargetDevice::GrendelJtag) {
        return kEmulatorTimeoutMs;
    }
    return kDefaultTimeoutMs;
}

// The handler of every device event type tt-metal handles. A new type adds its handler here; see
// tech_reports/Blackhole/DeviceEvents.md.
std::vector<internal::DeviceEventHandler> device_event_handlers(MetalContext& ctx) {
    std::vector<internal::DeviceEventHandler> handlers;
    if (auto handler = internal::l1_ecc_halt_event_handler(ctx)) {
        handlers.push_back(std::move(*handler));
    }
    return handlers;
}

}  // namespace

RiscFirmwareInitializer::RiscFirmwareInitializer(
    std::shared_ptr<const ContextDescriptor> descriptor,
    const GetControlPlaneFn& get_control_plane,
    dispatch_core_manager& dispatch_core_manager) :
    FirmwareInitializer(std::move(descriptor)),
    get_control_plane_(get_control_plane),
    dispatch_core_manager_(dispatch_core_manager),
    num_hw_cqs_(static_cast<uint8_t>(descriptor_->num_cqs())) {
    const Hal& hal = descriptor_->hal();
    size_t worker_l1_size = descriptor_->worker_l1_size();
    std::uint32_t max_alignment = std::max(hal.get_alignment(HalMemType::DRAM), hal.get_alignment(HalMemType::L1));
    worker_l1_unreserved_start_ = tt::align(
        hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
            hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) - worker_l1_size,
        max_alignment);
}

RiscFirmwareInitializer::~RiscFirmwareInitializer() = default;

void RiscFirmwareInitializer::init(
    const std::vector<Device*>& /*devices*/, const std::unordered_set<InitializerKey>& /*init_done*/) {
    TT_THROW(
        "RiscFirmwareInitializer::init is not implemented. Use run_async_build_phase and run_launch_phase instead.");
}

void RiscFirmwareInitializer::run_async_build_phase(const std::set<tt::ChipId>& device_ids) {
    ZoneScopedN("FW builds and Device Inits");

    std::vector<std::shared_future<void>> futures;
    futures.reserve(device_ids.size());

    // Reserve tables per device ID (single-threaded)
    dram_bank_offset_map_.reserve(device_ids.size());
    l1_bank_offset_map_.reserve(device_ids.size());
    dram_bank_to_noc_xy_.reserve(device_ids.size());
    l1_bank_to_noc_xy_.reserve(device_ids.size());
    worker_logical_col_to_virtual_col_.reserve(device_ids.size());
    worker_logical_row_to_virtual_row_.reserve(device_ids.size());
    tensor_prefetcher_signal_noc_xy_.reserve(device_ids.size());
    for (tt::ChipId device_id : device_ids) {
        dram_bank_offset_map_[device_id].reserve(num_hw_cqs_);
        l1_bank_offset_map_[device_id].reserve(num_hw_cqs_);
        dram_bank_to_noc_xy_[device_id].reserve(num_hw_cqs_);
        l1_bank_to_noc_xy_[device_id].reserve(num_hw_cqs_);
        worker_logical_col_to_virtual_col_[device_id].reserve(num_hw_cqs_);
        worker_logical_row_to_virtual_row_[device_id].reserve(num_hw_cqs_);
    }

    // Set pointers to directly access the tables for each device as
    // multi threaded unordered_map access is not thread-safe
    struct PerDeviceTableRefs {
        tt::ChipId device_id;
        std::vector<int32_t>* dram_bank_offset_map;
        std::vector<int32_t>* l1_bank_offset_map;
        std::vector<uint16_t>* dram_bank_to_noc_xy;
        std::vector<uint16_t>* l1_bank_to_noc_xy;
        std::vector<uint8_t>* worker_logical_col_to_virtual_col;
        std::vector<uint8_t>* worker_logical_row_to_virtual_row;
        std::vector<uint32_t>* tensor_prefetcher_signal_noc_xy;
    };
    std::vector<PerDeviceTableRefs> table_refs;
    table_refs.reserve(device_ids.size());
    for (tt::ChipId device_id : device_ids) {
        table_refs.push_back(
            {device_id,
             &dram_bank_offset_map_[device_id],
             &l1_bank_offset_map_[device_id],
             &dram_bank_to_noc_xy_[device_id],
             &l1_bank_to_noc_xy_[device_id],
             &worker_logical_col_to_virtual_col_[device_id],
             &worker_logical_row_to_virtual_row_[device_id],
             &tensor_prefetcher_signal_noc_xy_[device_id]});
    }

    MetalContext& metal_context = descriptor_->metal_context();
    BuildEnvManager& build_env_manager = metal_context.build_env_manager();
    for (auto refs : table_refs) {
        // Built here rather than in the task: create_jit_device_config() may write rtoptions.
        JitDeviceConfig jit_device_config = create_jit_device_config(refs.device_id, num_hw_cqs_, metal_context);
        futures.emplace_back(detail::async([this, refs, jit_device_config, &metal_context, &build_env_manager]() {
            tt::ChipId device_id = refs.device_id;
            // Clear L1/DRAM if requested - skip for mock devices (no memory), but do for emulated (memory-backed)
            if (cluster_.get_target_device_type() != tt::TargetDevice::Mock) {
                if (rtoptions_.get_clear_l1()) {
                    clear_l1_state(device_id);
                }
                if (rtoptions_.get_clear_dram()) {
                    clear_dram_state(device_id);
                }
            }
            [[maybe_unused]] int ai_clk = cluster_.get_device_aiclk(device_id);
            log_debug(tt::LogMetal, "AI CLK for device {} is:   {} MHz", device_id, ai_clk);
            generate_device_bank_to_noc_tables(
                device_id,
                *refs.dram_bank_offset_map,
                *refs.l1_bank_offset_map,
                *refs.dram_bank_to_noc_xy,
                *refs.l1_bank_to_noc_xy);
            // Quasar FW never loads the logical→virtual scratch table (WH/BH brisc/ncrisc only).
            if (cluster_.arch() != ARCH::QUASAR) {
                generate_worker_logical_to_virtual_map(
                    device_id, *refs.worker_logical_col_to_virtual_col, *refs.worker_logical_row_to_virtual_row);
            }
            // Only BH brisc/ncrisc and Quasar DM FW load the Tensor prefetcher signal table; elsewhere it stays
            // empty and nothing is written.
            if (cluster_.arch() == ARCH::BLACKHOLE || cluster_.arch() == ARCH::QUASAR) {
                generate_tensor_prefetcher_signal_table(
                    device_id, refs.dram_bank_offset_map->size(), *refs.tensor_prefetcher_signal_noc_xy);
            }

            // Register the build env unconditionally so JIT compilation (CompileProgram) works on mock
            // and emulated devices too. The build env is HAL/arch-derived and does not probe hardware.
            build_env_manager.add_build_env(device_id, jit_device_config, metal_context.rtoptions());
            // build_firmware() is a pure compile/link step that doesn't touch hardware, and the
            // resulting ELFs export symbols (e.g. __fw_export_text_end) that kernel linker scripts
            // depend on -- without them, JIT-compiling kernels on a mock device fails with
            // "non constant or forward reference address expression". So we run it for mock as
            // well as real devices. Emule is the exception: its kernel JIT uses an x86 toolchain, so
            // the riscv firmware ELFs are never linked or consumed.
            if (cluster_.get_target_device_type() != tt::TargetDevice::Emule) {
                build_env_manager.build_firmware(device_id);
            }
            if (!cluster_.is_mock_or_emulated()) {
                // Clear the entire launch message ring buffer on ethernet cores before application firmware is
                // activated. This is required since ethernet cores context switch between application and routing
                // firmware. If ERISC application firmware is activated before the launch messages are cleared, it
                // can enter an undefined state by reading a corrupted launch message. Routing firmware will never
                // run in this case, causing UMD issued transactions to hang.
                clear_launch_messages_on_eth_cores(device_id);
            }
        }));
    }

    for (auto& fut : futures) {
        fut.get();
    }
}

void RiscFirmwareInitializer::run_launch_phase(const std::set<tt::ChipId>& device_ids) {
    // Launch FW on each device sequentially, since a multithreaded launch leads to initialization hangs.
    // See https://github.com/tenstorrent/tt-metal/issues/35701
    ZoneScopedN("Resets and FW Launch");
    if (!cluster_.is_mock_or_emulated()) {
        terminate_active_ethernet_cores_on_all_chips();

        // Before any firmware starts, since a reader sees only the events that arrive after it.
        device_events_ = std::make_unique<internal::DeviceEventListener>(
            *cluster_.get_driver(), device_ids, device_event_handlers(descriptor_->metal_context()));
        for (tt::ChipId device_id : device_ids) {
            ClearNocData(descriptor_->env_impl(), device_id);
            // Wait for base FW to finish its eth_init() on all idle ETH cores before
            // asserting reset (otherwise we could kill it mid-init)
            for (const auto& eth_core : this->get_control_plane_().get_inactive_ethernet_cores(device_id)) {
                CoreCoord virtual_core =
                    cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);
                if (!wait_for_eth_fw_ready(device_id, virtual_core)) {
                    TT_THROW(
                        "Device {}: eth base firmware not ready on core ({},{}), cannot proceed with reset",
                        device_id,
                        virtual_core.x,
                        virtual_core.y);
                }
            }
            // 1. Find BRISCs an earlier process left in an interrupt handler, before their halt records are cleared.
            const std::vector<internal::LatchedBrisc> released_briscs =
                internal::find_latched_briscs(descriptor_->metal_context(), device_id);
            internal::clear_l1_ecc_halt_records(descriptor_->metal_context(), device_id);
            // 2. With every core held in reset, point those interrupts at code that returns from the handler.
            reset_cores(device_id);
            internal::release_latched_briscs(descriptor_->metal_context(), device_id, released_briscs);
            // 3. Load firmware and release the cores. A latched BRISC returns from the handler first, then boots.
            try {
                initialize_and_launch_firmware(device_id);
            } catch (const std::exception&) {
                // A BRISC that stayed in its interrupt handler is the likelier cause of a firmware init timeout.
                internal::check_briscs_released(descriptor_->metal_context(), device_id, released_briscs);
                throw;
            }
        }
    } else if (cluster_.get_target_device_type() == tt::TargetDevice::Emule) {
        for (tt::ChipId device_id : device_ids) {
            initialize_emulated_firmware_state(device_id);
        }
    }
    initialized_ = true;
}

void RiscFirmwareInitializer::configure() {}

void RiscFirmwareInitializer::teardown_simulator_ethernet_cores() {
    // If simulator is enabled, force a teardown of active ethernet cores for WH
    if (rtoptions_.get_simulator_enabled()) {
        if (hal_.get_eth_fw_is_cooperative()) {
            // A remote simulator chip is reached through its active Ethernet firmware. Asking that
            // core to stop over its own remote-I/O path prevents the request from being flushed.
            // Keep remote routing firmware alive until the shared simulator backend shuts down.
            for (tt::ChipId device_id : cluster_.mmio_chip_ids()) {
                for (const auto& logical_core : this->get_control_plane_().get_active_ethernet_cores(device_id)) {
                    CoreCoord virtual_core = cluster_.get_virtual_coordinate_from_logical_coordinates(
                        device_id, logical_core, CoreType::ETH);
                    erisc_send_exit_signal(device_id, virtual_core, false);
                    while (erisc_app_still_running(device_id, virtual_core)) {
                    }
                }
            }
        }
    }
}

void RiscFirmwareInitializer::teardown(std::unordered_set<InitializerKey>& /*init_done*/) {
    device_events_.reset();
    auto all_devices = cluster_.all_chip_ids();

    if (!cluster_.is_mock_or_emulated()) {
        // Teardown runs from ~MetalContext and from the atexit handler, both of which cannot let an
        // exception escape (a throw from a noexcept destructor is std::terminate). When a device has
        // already failed (for example a PCIe MMIO timeout during init), asserting its cores throws
        // again here; log and move on so the process still exits cleanly instead of aborting under
        // a profiler or crash handler and holding the CI step open.
        for (tt::ChipId device_id : all_devices) {
            try {
                assert_cores(device_id);
                cluster_.l1_barrier(device_id);
            } catch (const std::runtime_error& e) {
                log_warning(
                    tt::LogMetal, "Skipping RISC reset on device {} during teardown: {}", device_id, e.what());
            }
            try {
                internal::report_l1_ecc_at_close(descriptor_->metal_context(), device_id);
            } catch (const std::runtime_error& e) {
                log_warning(
                    tt::LogMetal, "Skipping L1 ECC report on device {} during teardown: {}", device_id, e.what());
            }
        }
        // Set internal routing to false to exit active ethernet FW & go back to base FW
        // Must be last
        if (get_control_plane_) {
            try {
                cluster_.set_internal_routing_info_for_ethernet_cores(this->get_control_plane_(), false);
            } catch (const std::runtime_error& e) {
                log_warning(tt::LogMetal, "Skipping ethernet routing reset during teardown: {}", e.what());
            }
        }
    }

#ifdef TT_METAL_USE_EMULE
    if (cluster_.get_target_device_type() == tt::TargetDevice::Emule) {
        // Resets the emulated cores, stopping the firmware boot_core_firmware started. Teardown must not throw
        // (see above): a run left parked on a wait nothing feeds makes the drain throw, so log and move on.
        try {
            emule::reset_core_firmware(std::vector<int>(all_devices.begin(), all_devices.end()));
        } catch (const std::exception& e) {
            log_warning(tt::LogMetal, "Skipping emulated core reset during teardown: {}", e.what());
        }
    }
#endif

    // Keep simulator routing firmware alive until all cleanup that may access remote chips is done.
    teardown_simulator_ethernet_cores();

    initialized_ = false;
}

bool RiscFirmwareInitializer::is_initialized() const { return initialized_; }

void RiscFirmwareInitializer::clear_l1_state(tt::ChipId device_id) {
    log_debug(tt::LogMetal, "Clearing L1 for device {}", device_id);
    CoreCoord logical_grid_size = cluster_.get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    uint32_t l1_size_per_core = cluster_.get_soc_desc(device_id).worker_l1_size;
    TT_ASSERT(l1_size_per_core % sizeof(uint32_t) == 0);
    std::vector<uint32_t> zero_vec(l1_size_per_core / sizeof(uint32_t), 0);
    constexpr uint32_t start_address = 0;
    for (uint32_t x = 0; x < logical_grid_size.x; x++) {
        for (uint32_t y = 0; y < logical_grid_size.y; y++) {
            CoreCoord logical_core(x, y);
            auto virtual_core =
                cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::WORKER);
            cluster_.write_core(device_id, virtual_core, zero_vec, start_address);
        }
    }

    const auto active_eth_cores = this->get_control_plane_().get_active_ethernet_cores(device_id);
    if (!active_eth_cores.empty()) {
        // Resolved from this context's HAL, once per call (not cached across contexts).
        const uint32_t eth_zero_vec_size =
            hal_.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
        const uint32_t eth_zero_vec_addr =
            hal_.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::UNRESERVED);
        const std::vector<uint32_t> eth_zero_vec(eth_zero_vec_size / sizeof(uint32_t), 0);
        for (const auto& eth_core : active_eth_cores) {
            CoreCoord virtual_core =
                cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);
            cluster_.write_core(device_id, virtual_core, eth_zero_vec, eth_zero_vec_addr);
        }
    }

    bool has_dram_fw = hal_.has_programmable_core_type(HalProgrammableCoreType::DRAM);
    if (has_dram_fw) {
        uint32_t dram_l1_size = hal_.get_dev_size(HalProgrammableCoreType::DRAM, HalL1MemAddrType::BASE);
        std::vector<uint32_t> dram_zero_vec(dram_l1_size / sizeof(uint32_t), 0);
        const auto& soc_d = cluster_.get_soc_desc(device_id);
        for (const auto& virtual_core : soc_d.get_metal_dram_cores(CoordSystem::TRANSLATED)) {
            cluster_.write_core(
                dram_zero_vec.data(),
                dram_l1_size,
                tt_cxy_pair(device_id, virtual_core),
                hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::BASE));
        }
    }

    cluster_.l1_barrier(device_id);
}

void RiscFirmwareInitializer::clear_dram_state(tt::ChipId device_id) {
    log_debug(tt::LogMetal, "Clearing DRAM for device {}", device_id);
    auto dram_size_per_channel = cluster_.get_soc_desc(device_id).dram_view_size;
    auto num_dram_channels = cluster_.get_soc_desc(device_id).get_num_dram_views();
    constexpr uint32_t start_address = 0;
    std::vector<uint8_t> zero_vec(dram_size_per_channel, 0);
    for (int channel = 0; channel < num_dram_channels; ++channel) {
        cluster_.write_dram_vec(zero_vec.data(), zero_vec.size(), device_id, channel, start_address);
        cluster_.dram_barrier(device_id);
    }
}

void RiscFirmwareInitializer::clear_launch_messages_on_eth_cores(tt::ChipId device_id) {
    auto clear_ethernet_core = [&](const CoreCoord& logical_eth_core, HalProgrammableCoreType programmable_core_type) {
        auto factory = hal_.get_dev_msgs_factory(programmable_core_type);
        std::vector<std::byte> init_launch_msg_data(
            dev_msgs::launch_msg_buffer_num_entries * factory.size_of<dev_msgs::launch_msg_t>(), std::byte{0});
        dev_msgs::go_msg_t go_msg = factory.create<dev_msgs::go_msg_t>();
        go_msg.view().signal() = dev_msgs::RUN_MSG_INIT;

        CoreCoord virtual_eth_core =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_eth_core, CoreType::ETH);
        cluster_.write_core(
            init_launch_msg_data.data(),
            init_launch_msg_data.size(),
            tt_cxy_pair(device_id, virtual_eth_core),
            hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::LAUNCH));
        cluster_.write_core(
            go_msg.data(),
            go_msg.size(),
            {static_cast<size_t>(device_id), virtual_eth_core},
            hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::GO_MSG));
    };

    if (!has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC)) {
        return;
    }
    for (const auto& eth_core : this->get_control_plane_().get_active_ethernet_cores(device_id)) {
        clear_ethernet_core(eth_core, HalProgrammableCoreType::ACTIVE_ETH);
    }
    for (const auto& eth_core : this->get_control_plane_().get_inactive_ethernet_cores(device_id)) {
        clear_ethernet_core(eth_core, HalProgrammableCoreType::IDLE_ETH);
    }
    cluster_.l1_barrier(device_id);
}

void RiscFirmwareInitializer::assert_active_ethernet_cores_to_reset(tt::ChipId device_id) {
    // A Quasar Ethernet core is a Keraunos CCE: no base firmware to return to or to keep ERISC0 for.
    const bool quasar_ethernet = quasar_device_has_ethernet_cores(cluster_, device_id);
    for (const auto& logical_core : this->get_control_plane_().get_active_ethernet_cores(device_id)) {
        CoreCoord virtual_core =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::ETH);
        if (rtoptions_.get_enable_2_erisc_mode() && hal_.has_eth_base_firmware()) {
            llrt::internal_::return_to_base_firmware_and_wait_for_heartbeat(
                descriptor_->env_impl(), device_id, virtual_core);
        }
        tt::umd::RiscType reset_val = quasar_ethernet ? tt::umd::RiscType::ALL_NEO_DMS
                                                      : tt::umd::RiscType::ALL_TENSIX & ~tt::umd::RiscType::ERISC0;
        cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, virtual_core), reset_val);
    }
}

void RiscFirmwareInitializer::assert_tensix_workers_impl(tt::ChipId device_id) {
    CoreCoord grid_size = cluster_.get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    for (uint32_t y = 0; y < grid_size.y; y++) {
        for (uint32_t x = 0; x < grid_size.x; x++) {
            CoreCoord logical_core(x, y);
            CoreCoord worker_core =
                cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::WORKER);
            cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, worker_core), tt::umd::RiscType::ALL);
        }
    }
}

void RiscFirmwareInitializer::assert_inactive_ethernet_cores(tt::ChipId device_id) {
    for (const auto& logical_core : this->get_control_plane_().get_inactive_ethernet_cores(device_id)) {
        CoreCoord virtual_core =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::ETH);
        cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, virtual_core), tt::umd::RiscType::ALL);
    }
}

void RiscFirmwareInitializer::assert_dram_cores(tt::ChipId device_id, tt::umd::RiscType riscs) {
    bool has_dram_fw = hal_.has_programmable_core_type(HalProgrammableCoreType::DRAM);
    if (has_dram_fw) {
        const auto& soc_d = cluster_.get_soc_desc(device_id);
        for (const auto& virtual_core : soc_d.get_metal_dram_cores(CoordSystem::TRANSLATED)) {
            cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, virtual_core), riscs);
        }
    }
}

void RiscFirmwareInitializer::assert_dispatch_cores(tt::ChipId device_id) {
    if (!hal_.has_programmable_core_type(HalProgrammableCoreType::DISPATCH) ||
        rtoptions_.get_use_quasar_tensix_dispatch_cores()) {
        return;
    }
    for (const CoreCoord& logical_dispatch_core :
         detail::get_quasar_soc_dispatch_engine_logical_cores(cluster_.get_soc_desc(device_id))) {
        CoreCoord virtual_core = cluster_.get_virtual_coordinate_from_logical_coordinates(
            device_id, logical_dispatch_core, CoreType::DISPATCH);
        cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, virtual_core), tt::umd::RiscType::ALL);
    }
}

void RiscFirmwareInitializer::terminate_active_ethernet_cores_on_all_chips() {
    if (cluster_.arch() != ARCH::BLACKHOLE ||
        !has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC) ||
        hal_.get_eth_fw_is_cooperative()) {
        return;
    }

    constexpr auto k_ActiveEthCoreType = HalProgrammableCoreType::ACTIVE_ETH;
    auto dev_msgs_factory = hal_.get_dev_msgs_factory(k_ActiveEthCoreType);
    DeviceAddr launch_base_addr = hal_.get_dev_addr(k_ActiveEthCoreType, HalL1MemAddrType::LAUNCH);
    DeviceAddr rd_ptr_addr = hal_.get_dev_addr(k_ActiveEthCoreType, HalL1MemAddrType::LAUNCH_MSG_BUFFER_RD_PTR);
    auto launch_msg_size = dev_msgs_factory.size_of<dev_msgs::launch_msg_t>();
    auto launch_msg_buf = dev_msgs_factory.create<dev_msgs::launch_msg_t>();

    for (tt::ChipId chip_id : cluster_.all_chip_ids()) {
        for (const auto& logical_core : this->get_control_plane_().get_active_ethernet_cores(chip_id)) {
            CoreCoord virtual_core =
                cluster_.get_virtual_coordinate_from_logical_coordinates(chip_id, logical_core, CoreType::ETH);
            uint32_t rd_ptr = 0;
            cluster_.read_reg(&rd_ptr, tt_cxy_pair(chip_id, virtual_core), rd_ptr_addr);
            rd_ptr &= (dev_msgs::launch_msg_buffer_num_entries - 1);
            DeviceAddr launch_slot_addr = launch_base_addr + (rd_ptr * launch_msg_size);
            cluster_.read_core(
                launch_msg_buf.data(), launch_msg_buf.size(), tt_cxy_pair(chip_id, virtual_core), launch_slot_addr);
            launch_msg_buf.view().kernel_config().exit_erisc_kernel() = 1;
            cluster_.write_core(
                launch_msg_buf.data(), launch_msg_buf.size(), tt_cxy_pair(chip_id, virtual_core), launch_slot_addr);
        }
        cluster_.l1_barrier(chip_id);
    }
}

void RiscFirmwareInitializer::reset_cores(tt::ChipId device_id) {
    ZoneScoped;
    std::unordered_map<tt::ChipId, std::unordered_set<CoreCoord>> device_to_early_exit_cores;

    if (has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC)) {
        if (hal_.get_eth_fw_is_cooperative()) {
            for (const auto& logical_core : this->get_control_plane_().get_active_ethernet_cores(device_id)) {
                CoreCoord virtual_core =
                    cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::ETH);
                if (erisc_app_still_running(device_id, virtual_core)) {
                    log_info(
                        tt::LogMetal,
                        "While initializing device {}, active ethernet dispatch core {} detected as still "
                        "running, issuing exit signal.",
                        device_id,
                        virtual_core.str());
                    erisc_send_exit_signal(device_id, virtual_core, false);
                    device_to_early_exit_cores[device_id].insert(virtual_core);
                }
            }
        } else {
            assert_active_ethernet_cores_to_reset(device_id);
        }
    }

    for (auto& id_and_cores : device_to_early_exit_cores) {
        const int timeout_ms = firmware_wait_timeout_ms(rtoptions_);
        if (!id_and_cores.second.empty()) {
            try {
                llrt::internal_::wait_until_cores_done(
                    descriptor_->metal_context(),
                    id_and_cores.first,
                    dev_msgs::RUN_MSG_GO,
                    id_and_cores.second,
                    timeout_ms);
            } catch (std::runtime_error&) {
                log_warning(
                    tt::LogAlways,
                    "Detected dispatch kernels still running but failed to complete an early exit. This may happen "
                    "from time to time following a reset, continuing to FW initialization...");
            }
        }
    }

    assert_tensix_workers_impl(device_id);
    assert_dram_cores(device_id, dram_core_reset_riscs(cluster_.arch()));
    assert_dispatch_cores(device_id);
    if (has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC)) {
        assert_inactive_ethernet_cores(device_id);
    }
    cluster_.l1_barrier(device_id);
}

void RiscFirmwareInitializer::assert_cores(tt::ChipId device_id) {
    assert_tensix_workers_impl(device_id);
    if (!hal_.get_eth_fw_is_cooperative()) {
        assert_active_ethernet_cores_to_reset(device_id);
    }
    assert_inactive_ethernet_cores(device_id);
    assert_dram_cores(device_id, dram_core_teardown_reset_riscs(cluster_.arch()));
    assert_dispatch_cores(device_id);
}

CoreCoord RiscFirmwareInitializer::virtual_noc0_coordinate(tt::ChipId device_id, uint8_t noc_index, CoreCoord coord) {
    const auto& grid_size = cluster_.get_soc_desc(device_id).grid_size;
    if (coord.x >= grid_size.x || coord.y >= grid_size.y || cluster_.arch() == ARCH::BLACKHOLE) {
        return coord;
    }
    coord = cluster_.get_virtual_coordinate_from_physical_coordinates(device_id, coord);
    CoreCoord virtual_coord = {
        hal_.noc_coordinate(noc_index, grid_size.x, coord.x), hal_.noc_coordinate(noc_index, grid_size.y, coord.y)};
    return virtual_coord;
}

void RiscFirmwareInitializer::generate_device_bank_to_noc_tables(tt::ChipId device_id) {
    generate_device_bank_to_noc_tables(
        device_id,
        dram_bank_offset_map_[device_id],
        l1_bank_offset_map_[device_id],
        dram_bank_to_noc_xy_[device_id],
        l1_bank_to_noc_xy_[device_id]);
}

void RiscFirmwareInitializer::generate_device_bank_to_noc_tables(
    tt::ChipId device_id,
    std::vector<int32_t>& dram_bank_offset_map,
    std::vector<int32_t>& l1_bank_offset_map,
    std::vector<uint16_t>& dram_bank_to_noc_xy,
    std::vector<uint16_t>& l1_bank_to_noc_xy) {
    BankMapping l1_bank_remap(descriptor_->l1_bank_remap().begin(), descriptor_->l1_bank_remap().end());
    auto config = L1BankingAllocator::generate_config(
        descriptor_->metal_context().get_dispatch_core_manager(),
        descriptor_->env_impl(),
        device_id,
        num_hw_cqs_,
        DEFAULT_L1_SMALL_SIZE,      // Not required for noc table gen
        DEFAULT_TRACE_REGION_SIZE,  // Not required for noc table gen
        worker_l1_unreserved_start_,
        l1_bank_remap);
    const auto allocator = L1BankingAllocator(config);
    const auto& soc_d = cluster_.get_soc_desc(device_id);
    const size_t num_dram_banks = allocator.get_num_banks(BufferType::DRAM);
    dram_bank_offset_map.clear();
    dram_bank_offset_map.resize(num_dram_banks);
    for (unsigned bank_id = 0; bank_id < num_dram_banks; bank_id++) {
        dram_bank_offset_map[bank_id] = allocator.get_bank_offset(BufferType::DRAM, bank_id);
    }
    const size_t num_l1_banks = allocator.get_num_banks(BufferType::L1);
    std::vector<CoreCoord> l1_noc_coord_per_bank(num_l1_banks);
    l1_bank_offset_map.clear();
    l1_bank_offset_map.resize(num_l1_banks);
    for (unsigned bank_id = 0; bank_id < num_l1_banks; bank_id++) {
        l1_noc_coord_per_bank[bank_id] = cluster_.get_virtual_coordinate_from_logical_coordinates(
            device_id, allocator.get_logical_core_from_bank_id(bank_id), CoreType::WORKER);
        l1_bank_offset_map[bank_id] = allocator.get_bank_offset(BufferType::L1, bank_id);
    }

    dram_bank_to_noc_xy.clear();
    dram_bank_to_noc_xy.reserve(hal_.get_num_nocs() * num_dram_banks);
    bool noc_translation_enabled =
        !cluster_.is_mock_or_emulated() && cluster_.get_cluster_desc()->get_noc_translation_table_en().at(device_id);
    bool dram_is_virtualized =
        noc_translation_enabled && (hal_.get_virtualized_core_types().contains(dev_msgs::AddressableCoreType::DRAM));
    for (unsigned int noc = 0; noc < hal_.get_num_nocs(); noc++) {
        for (unsigned int bank_id = 0; bank_id < num_dram_banks; bank_id++) {
            CoreCoord dram_noc_coord =
                soc_d.get_preferred_worker_core_for_dram_view(allocator.get_dram_channel_from_bank_id(bank_id), noc);
            uint16_t noc_x, noc_y;
            if (dram_is_virtualized) {
                noc_x = dram_noc_coord.x;
                noc_y = dram_noc_coord.y;
            } else {
                noc_x = hal_.noc_coordinate(noc, soc_d.grid_size.x, dram_noc_coord.x);
                noc_y = hal_.noc_coordinate(noc, soc_d.grid_size.y, dram_noc_coord.y);
            }
            dram_bank_to_noc_xy.push_back(static_cast<uint16_t>(pack_bank_noc_xy(noc_x, noc_y)));
        }
    }

    l1_bank_to_noc_xy.clear();
    l1_bank_to_noc_xy.reserve(hal_.get_num_nocs() * l1_noc_coord_per_bank.size());
    for (unsigned int noc = 0; noc < hal_.get_num_nocs(); noc++) {
        for (const auto& noc_coord : l1_noc_coord_per_bank) {
            auto l1_noc_coords = virtual_noc0_coordinate(device_id, noc, noc_coord);
            uint16_t noc_x = l1_noc_coords.x;
            uint16_t noc_y = l1_noc_coords.y;
            l1_bank_to_noc_xy.push_back(static_cast<uint16_t>(pack_bank_noc_xy(noc_x, noc_y)));
        }
    }
}

uint32_t RiscFirmwareInitializer::pack_bank_noc_xy(uint32_t noc_x, uint32_t noc_y) const {
    return ((noc_y << hal_.get_noc_addr_node_id_bits()) | noc_x) << hal_.get_noc_coord_reg_offset();
}

void RiscFirmwareInitializer::generate_worker_logical_to_virtual_map(tt::ChipId device_id) {
    generate_worker_logical_to_virtual_map(
        device_id, worker_logical_col_to_virtual_col_[device_id], worker_logical_row_to_virtual_row_[device_id]);
}

void RiscFirmwareInitializer::generate_worker_logical_to_virtual_map(
    tt::ChipId device_id,
    std::vector<uint8_t>& worker_logical_col_to_virtual_col,
    std::vector<uint8_t>& worker_logical_row_to_virtual_row) {
    const auto& soc_desc = cluster_.get_soc_desc(device_id);
    auto tensix_grid_size = soc_desc.get_grid_size(CoreType::TENSIX);

    worker_logical_col_to_virtual_col.clear();
    worker_logical_row_to_virtual_row.clear();
    worker_logical_col_to_virtual_col.reserve(tensix_grid_size.x);
    worker_logical_row_to_virtual_row.reserve(tensix_grid_size.y);

    for (size_t x = 0; x < tensix_grid_size.x; x++) {
        worker_logical_col_to_virtual_col.push_back(
            soc_desc
                .translate_coord_to({tt_xy_pair{x, 0}, CoreType::TENSIX, CoordSystem::LOGICAL}, CoordSystem::TRANSLATED)
                .x);
    }
    for (size_t y = 0; y < tensix_grid_size.y; y++) {
        worker_logical_row_to_virtual_row.push_back(
            soc_desc
                .translate_coord_to({tt_xy_pair{0, y}, CoreType::TENSIX, CoordSystem::LOGICAL}, CoordSystem::TRANSLATED)
                .y);
    }

    // Pad to a multiple of 4 bytes so these vectors can be multicast via noc_multicast_write without a
    // sub-word tail. UMD's WC memcpy_to_device handles a misaligned tail with a device read-modify-write,
    // which on a multicast window issues a broadcast read — undefined per the NoC spec. The firmware reader
    // indexes by logical col/row only, so the trailing zero bytes are never read.
    worker_logical_col_to_virtual_col.resize(tt::round_up(tensix_grid_size.x, 4), 0);
    worker_logical_row_to_virtual_row.resize(tt::round_up(tensix_grid_size.y, 4), 0);
}

void RiscFirmwareInitializer::generate_tensor_prefetcher_signal_table(
    tt::ChipId device_id, size_t num_dram_banks, std::vector<uint32_t>& tensor_prefetcher_signal_noc_xy) const {
    tensor_prefetcher_signal_noc_xy.assign(num_dram_banks, 0);
    const auto placement = dram_sender_placement(descriptor_->metal_context(), num_hw_cqs_);
    if (!placement.has_value()) {
        return;
    }
    if (*placement == DramSenderPlacement::DispatchEngine) {
        // The engine keeps one table of counters for every bank, so every bank names it.
        const CoreCoord xy = cluster_.get_virtual_coordinate_from_logical_coordinates(
            device_id, tensor_prefetcher_dispatch_engine(dispatch_core_manager_, device_id), CoreType::DISPATCH);
        tensor_prefetcher_signal_noc_xy.assign(num_dram_banks, pack_bank_noc_xy(xy.x, xy.y));
        return;
    }
    const auto& soc_desc = cluster_.get_soc_desc(device_id);
    for (uint32_t bank_id = 0; bank_id < num_dram_banks; ++bank_id) {
        // The bank's free subchannel: its NIUs are in stream mode on both NoCs, so a signal reaches its L1 from
        // either. Blackhole virtualizes DRAM coords identically on both NoCs, so one coord serves both.
        const CoreCoord signal_core = pick_unused_dram_logical_core(soc_desc, bank_id, device_id);
        const CoreCoord xy =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, signal_core, CoreType::DRAM);
        tensor_prefetcher_signal_noc_xy[bank_id] = pack_bank_noc_xy(xy.x, xy.y);
    }
}

void RiscFirmwareInitializer::initialize_device_bank_to_noc_tables(
    tt::ChipId device_id,
    const HalProgrammableCoreType& core_type,
    CoreCoord virtual_core,
    std::optional<CoreCoord> end_core) {
    // Firmware uses bank_noc_xy_t (uint32_t for Quasar configs with odd bank counts, uint16_t otherwise)
    // to ensure table sizes are always 4-byte aligned for l1_to_local_mem_copy. Match that here.
    const uint32_t dram_noc_xy_size = dram_bank_to_noc_xy_[device_id].size();
    const uint32_t l1_noc_xy_size = l1_bank_to_noc_xy_[device_id].size();
    const uint32_t num_nocs = hal_.get_num_nocs();
    const bool use_u32_entries = (cluster_.arch() == tt::ARCH::QUASAR) &&
                                 ((dram_noc_xy_size / num_nocs) % 2 != 0 || (l1_noc_xy_size / num_nocs) % 2 != 0);

    std::vector<uint32_t> dram_noc_xy_padded, l1_noc_xy_padded;
    void* dram_noc_data;
    void* l1_noc_data;
    uint32_t dram_to_noc_sz_in_bytes;
    uint32_t l1_to_noc_sz_in_bytes;

    if (use_u32_entries) {
        dram_noc_xy_padded.assign(dram_bank_to_noc_xy_[device_id].begin(), dram_bank_to_noc_xy_[device_id].end());
        l1_noc_xy_padded.assign(l1_bank_to_noc_xy_[device_id].begin(), l1_bank_to_noc_xy_[device_id].end());
        dram_noc_data = dram_noc_xy_padded.data();
        l1_noc_data = l1_noc_xy_padded.data();
        dram_to_noc_sz_in_bytes = dram_noc_xy_size * sizeof(uint32_t);
        l1_to_noc_sz_in_bytes = l1_noc_xy_size * sizeof(uint32_t);
    } else {
        dram_noc_data = dram_bank_to_noc_xy_[device_id].data();
        l1_noc_data = l1_bank_to_noc_xy_[device_id].data();
        dram_to_noc_sz_in_bytes = dram_noc_xy_size * sizeof(uint16_t);
        l1_to_noc_sz_in_bytes = l1_noc_xy_size * sizeof(uint16_t);
    }

    const uint32_t dram_offset_sz_in_bytes = dram_bank_offset_map_[device_id].size() * sizeof(int32_t);
    const uint32_t l1_offset_sz_in_bytes = l1_bank_offset_map_[device_id].size() * sizeof(int32_t);

    const uint64_t mem_bank_to_noc_addr = hal_.get_dev_noc_addr(core_type, HalL1MemAddrType::BANK_TO_NOC_SCRATCH);
    const uint32_t mem_bank_to_noc_size = hal_.get_dev_size(core_type, HalL1MemAddrType::BANK_TO_NOC_SCRATCH);

    // Only Tensix firmware loads the Tensor prefetcher signal table (Blackhole only; empty elsewhere), and Tensix
    // always takes the multicast path below.
    const uint32_t tensor_prefetcher_sz_in_bytes =
        core_type == HalProgrammableCoreType::TENSIX
            ? tensor_prefetcher_signal_noc_xy_[device_id].size() * sizeof(uint32_t)
            : 0;

    TT_ASSERT(
        (dram_to_noc_sz_in_bytes + l1_to_noc_sz_in_bytes + dram_offset_sz_in_bytes + l1_offset_sz_in_bytes +
         tensor_prefetcher_sz_in_bytes) <= mem_bank_to_noc_size,
        "Size of bank_to_noc table is greater than available space");

    if (end_core.has_value()) {
        auto start_core = virtual_core;
        cluster_.noc_multicast_write(
            dram_noc_data, dram_to_noc_sz_in_bytes, device_id, start_core, end_core.value(), mem_bank_to_noc_addr);

        uint64_t l1_noc_addr = mem_bank_to_noc_addr + dram_to_noc_sz_in_bytes;
        cluster_.noc_multicast_write(
            l1_noc_data, l1_to_noc_sz_in_bytes, device_id, start_core, end_core.value(), l1_noc_addr);

        uint64_t dram_offset_addr = l1_noc_addr + l1_to_noc_sz_in_bytes;
        cluster_.noc_multicast_write(
            dram_bank_offset_map_[device_id].data(),
            dram_offset_sz_in_bytes,
            device_id,
            start_core,
            end_core.value(),
            dram_offset_addr);

        uint64_t l1_offset_addr = dram_offset_addr + dram_offset_sz_in_bytes;
        cluster_.noc_multicast_write(
            l1_bank_offset_map_[device_id].data(),
            l1_offset_sz_in_bytes,
            device_id,
            start_core,
            end_core.value(),
            l1_offset_addr);

        if (tensor_prefetcher_sz_in_bytes > 0) {
            cluster_.noc_multicast_write(
                tensor_prefetcher_signal_noc_xy_[device_id].data(),
                tensor_prefetcher_sz_in_bytes,
                device_id,
                start_core,
                end_core.value(),
                l1_offset_addr + l1_offset_sz_in_bytes);
        }
    } else {
        cluster_.write_core(
            dram_noc_data, dram_to_noc_sz_in_bytes, tt_cxy_pair(device_id, virtual_core), mem_bank_to_noc_addr);

        uint64_t l1_noc_addr = mem_bank_to_noc_addr + dram_to_noc_sz_in_bytes;
        cluster_.write_core(l1_noc_data, l1_to_noc_sz_in_bytes, tt_cxy_pair(device_id, virtual_core), l1_noc_addr);

        uint64_t dram_offset_addr = l1_noc_addr + l1_to_noc_sz_in_bytes;
        cluster_.write_core(
            dram_bank_offset_map_[device_id].data(),
            dram_offset_sz_in_bytes,
            tt_cxy_pair(device_id, virtual_core),
            dram_offset_addr);

        uint64_t l1_offset_addr = dram_offset_addr + dram_offset_sz_in_bytes;
        cluster_.write_core(
            l1_bank_offset_map_[device_id].data(),
            l1_offset_sz_in_bytes,
            tt_cxy_pair(device_id, virtual_core),
            l1_offset_addr);
    }
}

void RiscFirmwareInitializer::initialize_worker_logical_to_virtual_tables(
    tt::ChipId device_id, const HalProgrammableCoreType& core_type, CoreCoord start_core, CoreCoord end_core) {
    const auto& soc_desc = cluster_.get_soc_desc(device_id);
    const uint32_t logical_col_to_virtual_col_sz_in_bytes =
        worker_logical_col_to_virtual_col_[device_id].size() * sizeof(uint8_t);
    const uint8_t firmware_grid_size_x = tt::round_up(soc_desc.grid_size.x, 4);
    const uint32_t logical_row_to_virtual_row_sz_in_bytes =
        worker_logical_row_to_virtual_row_[device_id].size() * sizeof(uint8_t);
    const uint64_t logical_to_virtual_map_addr =
        hal_.get_dev_addr(core_type, HalL1MemAddrType::LOGICAL_TO_VIRTUAL_SCRATCH);
    const uint32_t logical_to_virtual_map_size =
        hal_.get_dev_size(core_type, HalL1MemAddrType::LOGICAL_TO_VIRTUAL_SCRATCH);

    TT_ASSERT(
        (firmware_grid_size_x + logical_row_to_virtual_row_sz_in_bytes) <= logical_to_virtual_map_size,
        "Size of logical to virtual map is greater than available space");

    uint64_t logical_col_to_virtual_col_addr = logical_to_virtual_map_addr;
    cluster_.noc_multicast_write(
        worker_logical_col_to_virtual_col_[device_id].data(),
        logical_col_to_virtual_col_sz_in_bytes,
        device_id,
        start_core,
        end_core,
        logical_col_to_virtual_col_addr);

    uint64_t logical_row_to_virtual_row_addr = logical_to_virtual_map_addr + (firmware_grid_size_x * sizeof(uint8_t));
    cluster_.noc_multicast_write(
        worker_logical_row_to_virtual_row_[device_id].data(),
        logical_row_to_virtual_row_sz_in_bytes,
        device_id,
        start_core,
        end_core,
        logical_row_to_virtual_row_addr);
}

uint32_t RiscFirmwareInitializer::get_active_erisc_launch_flag_addr() {
    auto core_type_idx = hal_.get_programmable_core_type_index(HalProgrammableCoreType::ACTIVE_ETH);
    return hal_.get_jit_build_config(core_type_idx, 0, 0).fw_launch_addr;
}

bool RiscFirmwareInitializer::erisc_app_still_running(tt::ChipId device_id, CoreCoord virtual_core) {
    if (cluster_.arch() != ARCH::WORMHOLE_B0) {
        return false;
    }
    TT_ASSERT(
        cluster_.is_ethernet_core(virtual_core, device_id),
        "Invalid core {} for context switch check",
        virtual_core.str());
    std::uint32_t launch_erisc_addr = get_active_erisc_launch_flag_addr();
    uint32_t launch_flag = 0;
    cluster_.read_reg(&launch_flag, tt_cxy_pair(device_id, virtual_core), launch_erisc_addr);
    return (launch_flag != 0);
}

void RiscFirmwareInitializer::erisc_send_exit_signal(tt::ChipId device_id, CoreCoord virtual_core, bool is_idle_eth) {
    HalProgrammableCoreType programmable_core_type =
        is_idle_eth ? HalProgrammableCoreType::IDLE_ETH : HalProgrammableCoreType::ACTIVE_ETH;
    auto dev_msgs_factory = hal_.get_dev_msgs_factory(programmable_core_type);
    auto launch_msg = dev_msgs_factory.create<dev_msgs::launch_msg_t>();
    auto go_msg = dev_msgs_factory.create<dev_msgs::go_msg_t>();
    DeviceAddr launch_addr = hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::LAUNCH);

    cluster_.read_core(
        launch_msg.data(), launch_msg.size(), {static_cast<size_t>(device_id), virtual_core}, launch_addr);

    launch_msg.view().kernel_config().exit_erisc_kernel() = 1;
    llrt::write_launch_msg_to_core(
        descriptor_->env_impl(), device_id, virtual_core, launch_msg.view(), go_msg.view(), false);

    if (!is_idle_eth) {
        std::vector<uint32_t> clear_flag_data = {0};
        cluster_.write_core_immediate(device_id, virtual_core, clear_flag_data, get_active_erisc_launch_flag_addr());
    }
}

// TODO: this can be removed once base FW removes interrupts entirely.
void RiscFirmwareInitializer::disable_eth_interrupts(tt::ChipId device_id, const CoreCoord& virtual_core) {
    // We only switch back to base FW on active eth cores; on idle eth nothing can re-enable
    // these interrupts after we zero them. Guard against misuse on active eth.
    const auto logical_core = cluster_.get_logical_ethernet_core_from_virtual(device_id, virtual_core);
    TT_ASSERT(
        !this->get_control_plane_().get_active_ethernet_cores(device_id).contains(logical_core),
        "disable_eth_interrupts must only be called on idle eth cores (device {}, virtual core {})",
        device_id,
        virtual_core.str());

    const uint32_t zero = 0;
    const auto base = hal_.get_eth_interrupt_mode_base_reg();
    const auto num_vecs = hal_.get_eth_interrupt_num_vecs();
    for (uint32_t i = 0; i < num_vecs; i++) {
        cluster_.write_reg(&zero, tt_cxy_pair(device_id, virtual_core), base + (4 * i));
    }
}

// TODO: this can be removed once the base-FW readiness check is lowered into UMD.
bool RiscFirmwareInitializer::wait_for_eth_fw_ready(
    tt::ChipId device_id, const CoreCoord& virtual_core, int timeout_ms) {
    // skip for Non-BH archs and simulation (which has no base FW running)
    if (cluster_.arch() != ARCH::BLACKHOLE || rtoptions_.get_simulator_enabled()) {
        return true;
    }
    constexpr auto k_sleep_time = std::chrono::microseconds{100};
    // Note: get_eth_fw_mailbox_val is hardcoded to the ACTIVE_ETH HAL slot, but we call this
    // for idle eth cores too. Works because active and idle eth share the same underlying
    // memory map.
    const uint32_t postcode_addr = hal_.get_eth_fw_mailbox_val(FWMailboxMsg::POSTCODE);

    const auto start_time = std::chrono::steady_clock::now();

    while (true) {
        uint32_t postcode = 0;
        cluster_.read_reg(&postcode, tt_cxy_pair(device_id, virtual_core), postcode_addr);

        if (postcode == tt::umd::blackhole::POSTCODE_ETH_INIT_PASS ||
            postcode == tt::umd::blackhole::POSTCODE_ETH_INIT_FAIL ||
            postcode == tt::umd::blackhole::POSTCODE_ETH_INIT_SKIP) {
            log_debug(
                tt::LogMetal,
                "Device {}: eth base FW ready on core ({},{}) postcode={:#010x} (waited {}ms)",
                device_id,
                virtual_core.x,
                virtual_core.y,
                postcode,
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time)
                    .count());
            return true;
        }

        const auto elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time)
                .count();

        if (elapsed > timeout_ms) {
            log_warning(
                tt::LogMetal,
                "Device {}: Timed out ({}ms) waiting for eth base firmware ready on core ({},{}). "
                "Last postcode: {:#010x}",
                device_id,
                timeout_ms,
                virtual_core.x,
                virtual_core.y,
                postcode);
            return false;
        }

        std::this_thread::sleep_for(k_sleep_time);
    }
}

dev_msgs::core_info_msg_t RiscFirmwareInitializer::populate_core_info_msg(
    tt::ChipId device_id, HalProgrammableCoreType programmable_core_type) const {
    const metal_SocDescriptor& soc_d = cluster_.get_soc_desc(device_id);
    auto factory = hal_.get_dev_msgs_factory(programmable_core_type);
    dev_msgs::core_info_msg_t buffer = factory.create<dev_msgs::core_info_msg_t>();
    auto core_info = buffer.view();
    core_info.noc_pcie_addr_base() = hal_.get_pcie_addr_lower_bound();
    core_info.noc_pcie_addr_end() = hal_.get_pcie_addr_upper_bound();
    core_info.noc_dram_addr_base() = 0;
    core_info.noc_dram_addr_end() = soc_d.dram_core_size;
    core_info.l1_unreserved_start() = align(worker_l1_unreserved_start_, hal_.get_alignment(HalMemType::DRAM));
    if (programmable_core_type == HalProgrammableCoreType::TENSIX) {
        core_info.core_magic_number() = dev_msgs::CoreMagicNumber::WORKER;
    } else if (programmable_core_type == HalProgrammableCoreType::ACTIVE_ETH) {
        core_info.core_magic_number() = dev_msgs::CoreMagicNumber::ACTIVE_ETH;
    } else if (programmable_core_type == HalProgrammableCoreType::DRAM) {
        core_info.core_magic_number() = dev_msgs::CoreMagicNumber::DRAM;
    } else if (programmable_core_type == HalProgrammableCoreType::DISPATCH) {
        core_info.core_magic_number() = dev_msgs::CoreMagicNumber::DISPATCH;
    } else {
        core_info.core_magic_number() = dev_msgs::CoreMagicNumber::IDLE_ETH;
    }
    const std::vector<tt::umd::CoreCoord>& pcie_cores = soc_d.get_cores(CoreType::PCIE, CoordSystem::NOC0);
    std::unordered_set<tt::umd::CoreCoord> dram_cores;
    auto num_dram_channels = cluster_.get_soc_desc(device_id).get_num_dram_views();
    for (uint32_t dram_channel = 0; dram_channel < num_dram_channels; dram_channel++) {
        for (uint32_t noc = 0; noc < hal_.get_num_nocs(); noc++) {
            auto worker_dram_ep = soc_d.get_preferred_worker_core_for_dram_view(dram_channel, noc);
            auto eth_dram_ep = soc_d.get_preferred_eth_core_for_dram_view(dram_channel, noc);
            auto physical_worker_dram_ep =
                soc_d.translate_coord_to(worker_dram_ep, CoordSystem::TRANSLATED, CoordSystem::NOC0);
            auto physical_eth_dram_ep =
                soc_d.translate_coord_to(eth_dram_ep, CoordSystem::TRANSLATED, CoordSystem::NOC0);
            dram_cores.insert(physical_worker_dram_ep);
            dram_cores.insert(physical_eth_dram_ep);
        }
    }

    const std::vector<tt::umd::CoreCoord>& eth_cores = soc_d.get_cores(CoreType::ETH, CoordSystem::NOC0);
    const std::vector<tt::umd::CoreCoord> dispatch_cores =
        hal_.has_programmable_core_type(HalProgrammableCoreType::DISPATCH)
            ? soc_d.get_cores(CoreType::DISPATCH, CoordSystem::NOC0)
            : std::vector<tt::umd::CoreCoord>{};

    TT_ASSERT(
        pcie_cores.size() + dram_cores.size() + eth_cores.size() + dispatch_cores.size() <=
            core_info.non_worker_cores().size(),
        "Detected more pcie/dram/eth/dispatch cores than fit in the device mailbox.");
    TT_ASSERT(
        eth_cores.size() <= core_info.virtual_non_worker_cores().size(),
        "Detected more eth cores (virtual non-workers) than can fit in device mailbox.");
    auto set_addressable_core =
        [](dev_msgs::addressable_core_t::View core, const CoreCoord& core_coord, dev_msgs::AddressableCoreType type) {
            core.x() = core_coord.x;
            core.y() = core_coord.y;
            core.type() = type;
        };
    for (auto non_worker_core : core_info.non_worker_cores()) {
        set_addressable_core(
            non_worker_core,
            {dev_msgs::CORE_COORD_INVALID, dev_msgs::CORE_COORD_INVALID},
            dev_msgs::AddressableCoreType::UNKNOWN);
    }
    for (auto virtual_non_worker_core : core_info.virtual_non_worker_cores()) {
        set_addressable_core(
            virtual_non_worker_core,
            {dev_msgs::CORE_COORD_INVALID, dev_msgs::CORE_COORD_INVALID},
            dev_msgs::AddressableCoreType::UNKNOWN);
    }
    int non_worker_cores_idx = 0;
    const bool virtualizes_non_worker_cores = hal_.virtualizes_non_worker_cores();
    bool skip_physical = hal_.is_coordinate_virtualization_enabled() and virtualizes_non_worker_cores;
    if (not skip_physical) {
        for (tt::umd::CoreCoord core : pcie_cores) {
            set_addressable_core(
                core_info.non_worker_cores()[non_worker_cores_idx++], core, dev_msgs::AddressableCoreType::PCIE);
        }
        for (tt::umd::CoreCoord core : dram_cores) {
            set_addressable_core(
                core_info.non_worker_cores()[non_worker_cores_idx++], core, dev_msgs::AddressableCoreType::DRAM);
        }
        for (tt::umd::CoreCoord core : eth_cores) {
            set_addressable_core(
                core_info.non_worker_cores()[non_worker_cores_idx++], core, dev_msgs::AddressableCoreType::ETH);
        }
    }
    // DISPATCH cores (Quasar-only) are never virtualized, so always register them in the physical list.
    for (tt::umd::CoreCoord core : dispatch_cores) {
        set_addressable_core(
            core_info.non_worker_cores()[non_worker_cores_idx++], core, dev_msgs::AddressableCoreType::DISPATCH);
    }

    if (hal_.is_coordinate_virtualization_enabled()) {
        const size_t num_virtual_non_worker_cores =
            eth_cores.size() + (virtualizes_non_worker_cores ? pcie_cores.size() + dram_cores.size() : 0);
        TT_FATAL(
            num_virtual_non_worker_cores <= core_info.virtual_non_worker_cores().size(),
            "Virtual non-worker cores ({}) exceed the mailbox capacity ({}) for this architecture",
            num_virtual_non_worker_cores,
            core_info.virtual_non_worker_cores().size());
        uint32_t virtual_non_worker_cores_idx = 0;
        for (tt::umd::CoreCoord core : eth_cores) {
            auto virtual_core = cluster_.get_virtual_coordinate_from_physical_coordinates(device_id, {core.x, core.y});
            set_addressable_core(
                core_info.virtual_non_worker_cores()[virtual_non_worker_cores_idx++],
                virtual_core,
                dev_msgs::AddressableCoreType::ETH);
        }

        if (virtualizes_non_worker_cores) {
            for (const CoreCoord& core : pcie_cores) {
                auto virtual_core =
                    cluster_.get_virtual_coordinate_from_physical_coordinates(device_id, {core.x, core.y});
                set_addressable_core(
                    core_info.virtual_non_worker_cores()[virtual_non_worker_cores_idx++],
                    virtual_core,
                    dev_msgs::AddressableCoreType::PCIE);
            }

            for (const CoreCoord& core : dram_cores) {
                auto virtual_core =
                    cluster_.get_virtual_coordinate_from_physical_coordinates(device_id, {core.x, core.y});
                set_addressable_core(
                    core_info.virtual_non_worker_cores()[virtual_non_worker_cores_idx++],
                    virtual_core,
                    dev_msgs::AddressableCoreType::DRAM);
            }
        }
    }

    std::vector<uint32_t> harvested_axis_coord;
    CoreCoord logical_grid_size = cluster_.get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);
    uint32_t harvested_noc_coords = umd::CoordinateManager::shuffle_tensix_harvesting_mask_to_noc0_coords(
        cluster_.get_soc_desc(device_id).arch, cluster_.get_harvesting_mask(device_id));
    uint32_t max_along_axis =
        hal_.get_tensix_harvest_axis() == HalTensixHarvestAxis::ROW ? soc_d.grid_size.y : soc_d.grid_size.x;
    harvested_axis_coord.reserve(max_along_axis);
    for (uint32_t idx = 0; idx < max_along_axis; idx++) {
        bool harvested_axis = (harvested_noc_coords >> idx) & 0x1;
        if (harvested_axis) {
            harvested_axis_coord.push_back(idx);
        }
    }
    TT_ASSERT(
        harvested_axis_coord.size() <= core_info.harvested_coords().size(),
        "Detected more harvested rows than fit in mailbox.");
    for (size_t idx = 0; idx < core_info.harvested_coords().size(); idx++) {
        core_info.harvested_coords()[idx] =
            (idx < harvested_axis_coord.size()) ? harvested_axis_coord[idx] : dev_msgs::CORE_COORD_INVALID;
        if (hal_.is_coordinate_virtualization_enabled() and idx < harvested_axis_coord.size()) {
            uint32_t end_virtual_grid;
            if (hal_.get_tensix_harvest_axis() == HalTensixHarvestAxis::ROW) {
                end_virtual_grid = hal_.get_virtual_worker_start_y() + logical_grid_size.y;
            } else if (cluster_.arch() != ARCH::WORMHOLE_B0) {
                end_virtual_grid = max_along_axis - 1;
            } else {
                end_virtual_grid = hal_.get_virtual_worker_start_x() + logical_grid_size.x;
            }
            core_info.virtual_harvested_coords()[idx] = end_virtual_grid + harvested_axis_coord.size() - (idx + 1);
        } else {
            core_info.virtual_harvested_coords()[idx] = dev_msgs::CORE_COORD_INVALID;
        }
    }

    core_info.noc_size_x() = soc_d.grid_size.x;
    core_info.noc_size_y() = soc_d.grid_size.y;
    core_info.worker_grid_size_x() = logical_grid_size.x;
    core_info.worker_grid_size_y() = logical_grid_size.y;

    return buffer;
}

void RiscFirmwareInitializer::initialize_firmware(
    tt::ChipId device_id,
    const HalProgrammableCoreType& core_type,
    CoreCoord virtual_core,
    dev_msgs::launch_msg_t::View launch_msg,
    dev_msgs::go_msg_t::ConstView go_msg,
    std::optional<CoreCoord> end_core) {
    ZoneScoped;

    BuildEnvManager& build_env_manager = descriptor_->metal_context().build_env_manager();
    auto* transfer_stats = &descriptor_->metal_context().host_transfer_stats();

    TT_FATAL(
        core_type != HalProgrammableCoreType::TENSIX or end_core.has_value(),
        "Tensix cores require end_core to be specified for bank to noc table initialization.");

    initialize_device_bank_to_noc_tables(device_id, core_type, virtual_core, end_core);
    // Quasar FW never loads the logical→virtual scratch table (WH/BH brisc/ncrisc only).
    if (core_type == HalProgrammableCoreType::TENSIX && cluster_.arch() != ARCH::QUASAR) {
        initialize_worker_logical_to_virtual_tables(device_id, core_type, virtual_core, end_core.value());
    }

    uint32_t core_type_idx = hal_.get_programmable_core_type_index(core_type);
    uint32_t processor_class_count = hal_.get_processor_classes_count(core_type);
    auto jit_build_config = hal_.get_jit_build_config(core_type_idx, 0, 0);

    const auto start_core = virtual_core;

    size_t launch_msg_size = launch_msg.size();
    std::vector<std::byte> init_launch_msg_data(
        dev_msgs::launch_msg_buffer_num_entries * launch_msg_size, std::byte{0});
    auto prepare_initial_launch_msg = [&]() {
        for (size_t i = 0; i < dev_msgs::launch_msg_buffer_num_entries; ++i) {
            std::copy(
                launch_msg.data(),
                launch_msg.data() + launch_msg_size,
                init_launch_msg_data.data() + (i * launch_msg_size));
        }
    };
    const auto write_initial_go_launch_msg = [&]() {
        auto programmable_core_type = llrt::get_core_type(descriptor_->env_impl(), device_id, virtual_core);
        uint32_t launch_addr = hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::LAUNCH);
        uint32_t go_addr = hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::GO_MSG);
        uint64_t launch_msg_buffer_read_ptr_addr =
            hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::LAUNCH_MSG_BUFFER_RD_PTR);
        uint32_t go_message_index_addr = hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::GO_MSG_INDEX);
        if (core_type != HalProgrammableCoreType::TENSIX) {
            cluster_.write_core(
                init_launch_msg_data.data(),
                init_launch_msg_data.size(),
                tt_cxy_pair(device_id, virtual_core),
                launch_addr);
            cluster_.write_core(go_msg.data(), go_msg.size(), tt_cxy_pair(device_id, virtual_core), go_addr);
            uint32_t zero = 0;
            cluster_.write_reg(&zero, tt_cxy_pair(device_id, virtual_core), launch_msg_buffer_read_ptr_addr);
            cluster_.write_reg(&zero, tt_cxy_pair(device_id, virtual_core), go_message_index_addr);
        } else {
            cluster_.noc_multicast_write(
                init_launch_msg_data.data(),
                init_launch_msg_data.size(),
                device_id,
                start_core,
                end_core.value(),
                launch_addr);
            cluster_.noc_multicast_write(
                go_msg.data(), go_msg.size(), device_id, start_core, end_core.value(), go_addr);
            uint32_t zero = 0;
            cluster_.noc_multicast_write(
                &zero, sizeof(uint32_t), device_id, start_core, end_core.value(), launch_msg_buffer_read_ptr_addr);
            cluster_.noc_multicast_write(
                &zero, sizeof(uint32_t), device_id, start_core, end_core.value(), go_message_index_addr);
        }

        // Initialize fw_shared_globals_ready_addr Quasar DM0 to WAIT
        if (cluster_.arch() == ARCH::QUASAR) {
            auto factory = hal_.get_dev_msgs_factory(programmable_core_type);
            const DeviceAddr mailbox_addr = hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::MAILBOX);
            const DeviceAddr fw_shared_globals_ready_addr =
                mailbox_addr +
                factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::fw_shared_globals_ready);
            const uint8_t zero = 0;
            if (core_type != HalProgrammableCoreType::TENSIX) {
                cluster_.write_core(
                    &zero, sizeof(zero), tt_cxy_pair(device_id, virtual_core), fw_shared_globals_ready_addr);
            } else {
                cluster_.noc_multicast_write(
                    &zero, sizeof(zero), device_id, start_core, end_core.value(), fw_shared_globals_ready_addr);
            }
        }
    };

    switch (core_type) {
        case HalProgrammableCoreType::TENSIX: {
            for (uint32_t processor_class = 0; processor_class < processor_class_count; processor_class++) {
                auto [_, num_build_states] =
                    build_env_manager.get_build_index_and_state_count(core_type_idx, processor_class, true);
                for (uint32_t riscv_id = 0; riscv_id < num_build_states; riscv_id++) {
                    auto fw_path =
                        build_env_manager.get_firmware_binary_path(device_id, core_type_idx, processor_class, riscv_id);
                    const ll_api::memory& binary_mem = llrt::get_risc_binary(fw_path);
                    uint32_t fw_size = binary_mem.get_text_size();
                    hal_.set_iram_text_size(
                        launch_msg, core_type, static_cast<HalProcessorClassType>(processor_class), riscv_id, fw_size);

                    if (not rtoptions_.get_skip_loading_fw()) {
                        ScopedHostTransfer firmware_upload(
                            transfer_stats, HostTransferCategory::Firmware, binary_mem.get_packed_size());
                        llrt::test_load_multicast_write_risc_binary(
                            descriptor_->env_impl(),
                            binary_mem,
                            device_id,
                            start_core,
                            end_core.value(),
                            core_type_idx,
                            processor_class,
                            riscv_id);
                    }
                }
            }

            if (!rtoptions_.get_fast_dispatch()) {
                launch_msg.kernel_config().mode() = dev_msgs::DISPATCH_MODE_HOST;
            } else {
                launch_msg.kernel_config().mode() = dev_msgs::DISPATCH_MODE_DEV;
            }
            prepare_initial_launch_msg();
            write_initial_go_launch_msg();
            if (rtoptions_.get_fast_dispatch() && dispatch_core_manager_.get_dispatch_core_type() == CoreType::WORKER) {
                launch_msg.kernel_config().mode() = dev_msgs::DISPATCH_MODE_HOST;
                prepare_initial_launch_msg();
                for (const auto& logical_core : dispatch_core_manager_.get_all_logical_dispatch_cores(device_id)) {
                    auto virtual_dispatch_core = cluster_.get_virtual_coordinate_from_logical_coordinates(
                        device_id, logical_core, CoreType::WORKER);
                    auto programmable_core_type =
                        llrt::get_core_type(descriptor_->env_impl(), device_id, virtual_dispatch_core);
                    cluster_.write_core(
                        init_launch_msg_data.data(),
                        init_launch_msg_data.size(),
                        tt_cxy_pair(device_id, virtual_dispatch_core),
                        hal_.get_dev_addr(programmable_core_type, HalL1MemAddrType::LAUNCH));
                }
            }

            cluster_.noc_multicast_write(
                &jit_build_config.fw_launch_addr_value,
                sizeof(uint32_t),
                device_id,
                start_core,
                end_core.value(),
                jit_build_config.fw_launch_addr);

            break;
        }
        case HalProgrammableCoreType::ACTIVE_ETH:
        case HalProgrammableCoreType::IDLE_ETH: {
            // Quasar ethernet cores initialize without fabric-manager init.
            const bool quasar_ethernet = quasar_device_has_ethernet_cores(cluster_, device_id);
            if (!quasar_ethernet &&
                !has_flag(descriptor_->fabric_manager(), tt_fabric::FabricManagerMode::INIT_FABRIC)) {
                break;
            }
            const bool is_idle_eth = core_type == HalProgrammableCoreType::IDLE_ETH;
            const bool is_active_eth = !is_idle_eth;
            tt::umd::RiscType reset_val =
                quasar_ethernet ? tt::umd::RiscType::ALL_NEO_DMS : tt::umd::RiscType::ALL_TENSIX;
            if (is_active_eth && !quasar_ethernet) {
                reset_val &= ~tt::umd::RiscType::ERISC0;
            }
            if (is_idle_eth or !hal_.get_eth_fw_is_cooperative()) {
                cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, virtual_core), reset_val);
            }
            if (not rtoptions_.get_skip_loading_fw()) {
                for (uint32_t processor_class = 0; processor_class < processor_class_count; processor_class++) {
                    auto num_build_states = hal_.get_processor_class_num_fw_binaries(core_type_idx, processor_class);
                    for (uint32_t eriscv_id = 0; eriscv_id < num_build_states; eriscv_id++) {
                        if (is_idle_eth && quasar_ethernet &&
                            eriscv_id != cluster_.get_keraunos_eth_cce(device_id, virtual_core)) {
                            continue;  // One image per CCE; load only this core's.
                        }
                        auto fw_path = build_env_manager.get_firmware_binary_path(
                            device_id, core_type_idx, processor_class, eriscv_id);
                        const ll_api::memory& binary_mem = llrt::get_risc_binary(fw_path);
                        ScopedHostTransfer firmware_upload(
                            transfer_stats, HostTransferCategory::Firmware, binary_mem.get_packed_size());
                        llrt::test_load_write_read_risc_binary(
                            descriptor_->env_impl(),
                            binary_mem,
                            device_id,
                            virtual_core,
                            core_type_idx,
                            processor_class,
                            eriscv_id);
                    }
                }
            }
            launch_msg.kernel_config().mode() = (!rtoptions_.get_fast_dispatch() or is_idle_eth or !hal_.has_eth_base_firmware())
                                                    ? dev_msgs::DISPATCH_MODE_HOST
                                                    : dev_msgs::DISPATCH_MODE_DEV;
            prepare_initial_launch_msg();
            write_initial_go_launch_msg();
            // Initialize the always-on ethernet firmware stage breadcrumb to UNKNOWN (0) before the core
            // starts. The Metal application FW stamps its own stage as it runs, so an erisc that never reaches
            // application FW reads back as UNKNOWN. Only the slots of the eriscs Metal FW runs on are cleared: in single-erisc mode base FW keeps
            // running on erisc0 and stamps its own stages into slot 0.
            if (hal_.get_dev_size(core_type, HalL1MemAddrType::FW_STAGE) != 0) {
                const DeviceAddr fw_stage_addr = hal_.get_dev_addr(core_type, HalL1MemAddrType::FW_STAGE);
                const uint32_t unknown_stage = 0;
                for (uint32_t processor = 0; processor < hal_.get_num_risc_processors(core_type); processor++) {
                    const uint32_t slot = llrt::eth_fw_stage_slot(hal_, core_type, processor);
                    cluster_.write_core(
                        &unknown_stage,
                        sizeof(unknown_stage),
                        tt_cxy_pair(device_id, virtual_core),
                        fw_stage_addr + (slot * sizeof(uint32_t)));
                }
            }
            if (quasar_ethernet && is_idle_eth) {
                const auto& soc_k = cluster_.get_soc_desc(device_id);
                const auto& keraunos = soc_k.get_arch_descriptor().get_keraunos();
                const tt_xy_pair noc0 = soc_k.translate_coord_to(
                    tt_xy_pair(virtual_core.x, virtual_core.y), CoordSystem::TRANSLATED, CoordSystem::NOC0);
                for (const auto& keraunos_core : keraunos.cores) {
                    if (keraunos_core.coord == noc0) {
                        // After the bank-to-NOC scratch, the same place the Mimir routes use. CCE-relative address.
                        const KeraunosSpaRoutes routes = keraunos_spa_routes_for_core(soc_k, keraunos_core);
                        const uint64_t routes_addr =
                            hal_.get_dev_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::BANK_TO_NOC_SCRATCH) +
                            hal_.get_dev_size(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::BANK_TO_NOC_SCRATCH);
                        cluster_.write_core(&routes, sizeof(routes), tt_cxy_pair(device_id, virtual_core), routes_addr);
                        break;
                    }
                }
            }
            if (quasar_device_has_keraunos_cores(cluster_, device_id)) {
                // A CCE resolves NOC addresses with KeraunosNocChannels and KeraunosSpaRoutes. An idle core has its
                // routes from the block above; a linked core takes them here, at the same CCE-relative address.
                const auto& soc_k = cluster_.get_soc_desc(device_id);
                const KeraunosNocChannels channels = keraunos_noc_channels(cluster_, device_id);
                cluster_.write_core(
                    &channels,
                    sizeof(channels),
                    tt_cxy_pair(device_id, virtual_core),
                    hal_.get_dev_addr(core_type, HalL1MemAddrType::KERAUNOS_NOC_CHANNELS));
                if (!is_idle_eth) {
                    const auto* keraunos_core = soc_k.find_keraunos_core(soc_k.translate_coord_to(
                        tt_xy_pair(virtual_core.x, virtual_core.y), CoordSystem::TRANSLATED, CoordSystem::NOC0));
                    TT_FATAL(
                        keraunos_core != nullptr,
                        "Chip {} Ethernet core {} has no keraunos.cores entry",
                        device_id,
                        virtual_core.str());
                    const KeraunosSpaRoutes routes = keraunos_spa_routes_for_core(soc_k, *keraunos_core);
                    const uint64_t routes_addr =
                        hal_.get_dev_addr(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::BANK_TO_NOC_SCRATCH) +
                        hal_.get_dev_size(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::BANK_TO_NOC_SCRATCH);
                    cluster_.write_core(&routes, sizeof(routes), tt_cxy_pair(device_id, virtual_core), routes_addr);
                }
            }
            if (quasar_ethernet) {
                // All eight harts start together, and the completion word is 0. The L1 wipe leaves it at 0, so seed
                // INIT or hart 0 treats the other harts as finished before they have written their slots.
                const auto factory = hal_.get_dev_msgs_factory(core_type);
                const uint64_t mailbox_addr = hal_.get_dev_addr(core_type, HalL1MemAddrType::MAILBOX);
                const uint64_t subordinate_sync_addr =
                    mailbox_addr +
                    factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::subordinate_sync);
                const uint64_t subordinate_init = dev_msgs::RUN_SYNC_MSG_ALL_SUBORDINATES_DMS_INIT;
                cluster_.write_core(
                    &subordinate_init,
                    sizeof(subordinate_init),
                    tt_cxy_pair(device_id, virtual_core),
                    subordinate_sync_addr);
            }
            if (core_type == HalProgrammableCoreType::ACTIVE_ETH) {
                DeviceAddr mailbox_addr = hal_.get_dev_addr(core_type, HalL1MemAddrType::MAILBOX);
                auto factory = hal_.get_dev_msgs_factory(core_type);
                DeviceAddr ncrisc_halt_addr =
                    mailbox_addr + factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::ncrisc_halt);
                std::vector<uint8_t> data(factory.size_of<dev_msgs::ncrisc_halt_msg_t>(), 0);
                cluster_.write_core(data.data(), data.size(), tt_cxy_pair(device_id, virtual_core), ncrisc_halt_addr);
            }

            // 2-ERISC mode is base firmware on ERISC0 releasing ERISC1; without base firmware the host launches.
            if (hal_.get_eth_fw_is_cooperative() || core_type != HalProgrammableCoreType::ACTIVE_ETH ||
                !rtoptions_.get_enable_2_erisc_mode() || !hal_.has_eth_base_firmware()) {
                if (is_idle_eth && !quasar_ethernet) {
                    // Disable all ERISC interrupts on idle eth: base FW interrupts can corrupt PC when
                    // we switch to runtime FW. Must happen before we write PC and deassert.
                    disable_eth_interrupts(device_id, virtual_core);
                }
                uint32_t fw_launch_addr_value = jit_build_config.fw_launch_addr_value;
                if (is_idle_eth && quasar_ethernet) {
                    // The CCE's image is linked at its native SRAM base.
                    fw_launch_addr_value += cluster_.get_keraunos_eth_cce(device_id, virtual_core) *
                                            hal_.get_dev_size(core_type, HalL1MemAddrType::BASE);
                }
                cluster_.write_reg(
                    &fw_launch_addr_value, tt_cxy_pair(device_id, virtual_core), jit_build_config.fw_launch_addr);
            } else {
                constexpr uint32_t mailbox_index = 0;
                tt::llrt::internal_::send_msg_to_eth_mailbox(
                    descriptor_->env_impl(),
                    device_id,
                    virtual_core,
                    tt_metal::FWMailboxMsg::ETH_MSG_RELEASE_CORE,
                    mailbox_index,
                    {/*l1 addr to exec*/ jit_build_config.fw_launch_addr_value},
                    false);
            }

            break;
        }
        case HalProgrammableCoreType::DRAM: {
            cluster_.assert_risc_reset_at_core(
                tt_cxy_pair(device_id, virtual_core), dram_core_reset_riscs(cluster_.arch()));
            if (not rtoptions_.get_skip_loading_fw()) {
                for (uint32_t processor_class = 0; processor_class < processor_class_count; processor_class++) {
                    auto num_build_states = hal_.get_processor_class_num_fw_binaries(core_type_idx, processor_class);
                    for (uint32_t drisc_id = 0; drisc_id < num_build_states; drisc_id++) {
                        auto fw_path = build_env_manager.get_firmware_binary_path(
                            device_id, core_type_idx, processor_class, drisc_id);
                        const ll_api::memory& binary_mem = llrt::get_risc_binary(fw_path);
                        ScopedHostTransfer firmware_upload(
                            transfer_stats, HostTransferCategory::Firmware, binary_mem.get_packed_size());
                        llrt::test_load_write_read_risc_binary(
                            descriptor_->env_impl(),
                            binary_mem,
                            device_id,
                            virtual_core,
                            core_type_idx,
                            processor_class,
                            drisc_id);
                    }
                }
            }
            launch_msg.kernel_config().mode() = dev_msgs::DISPATCH_MODE_HOST;
            prepare_initial_launch_msg();

            uint64_t launch_addr = hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::LAUNCH);
            uint64_t go_addr = hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::GO_MSG);
            uint64_t launch_msg_rd_ptr_addr =
                hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::LAUNCH_MSG_BUFFER_RD_PTR);
            uint64_t go_message_index_addr =
                hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::GO_MSG_INDEX);
            const auto factory = hal_.get_dev_msgs_factory(HalProgrammableCoreType::DRAM);
            const uint64_t mailbox_addr =
                hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::MAILBOX);
            const uint64_t subordinate_sync_addr =
                mailbox_addr + factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::subordinate_sync);
            const uint64_t fw_shared_globals_ready_addr =
                mailbox_addr +
                factory.offset_of<dev_msgs::mailboxes_t>(dev_msgs::mailboxes_t::Field::fw_shared_globals_ready);
            cluster_.write_core(
                init_launch_msg_data.data(),
                init_launch_msg_data.size(),
                tt_cxy_pair(device_id, virtual_core),
                launch_addr);
            cluster_.write_core(go_msg.data(), go_msg.size(), tt_cxy_pair(device_id, virtual_core), go_addr);
            uint32_t zero = 0;
            cluster_.write_core(&zero, sizeof(uint32_t), tt_cxy_pair(device_id, virtual_core), launch_msg_rd_ptr_addr);
            cluster_.write_core(&zero, sizeof(uint32_t), tt_cxy_pair(device_id, virtual_core), go_message_index_addr);
            const uint64_t subordinate_init = dev_msgs::RUN_SYNC_MSG_ALL_SUBORDINATES_DMS_INIT;
            cluster_.write_core(
                &subordinate_init,
                sizeof(subordinate_init),
                tt_cxy_pair(device_id, virtual_core),
                subordinate_sync_addr);
            const uint8_t shared_globals_wait = dev_msgs::SHARED_GLOBALS_READY_WAIT;
            cluster_.write_core(
                &shared_globals_wait,
                sizeof(shared_globals_wait),
                tt_cxy_pair(device_id, virtual_core),
                fw_shared_globals_ready_addr);

            // Write reset PC (register address, no L1 NOC offset needed)
            cluster_.write_reg(
                &jit_build_config.fw_launch_addr_value,
                tt_cxy_pair(device_id, virtual_core),
                jit_build_config.fw_launch_addr);
            break;
        }
        case HalProgrammableCoreType::DISPATCH: {
            cluster_.assert_risc_reset_at_core(tt_cxy_pair(device_id, virtual_core), tt::umd::RiscType::ALL);
            if (not rtoptions_.get_skip_loading_fw()) {
                for (uint32_t processor_class = 0; processor_class < processor_class_count; processor_class++) {
                    auto num_build_states = hal_.get_processor_types_count(core_type_idx, processor_class);
                    for (uint32_t dm_id = 0; dm_id < num_build_states; dm_id++) {
                        auto fw_path = build_env_manager.get_firmware_binary_path(
                            device_id, core_type_idx, processor_class, dm_id);
                        const ll_api::memory& binary_mem = llrt::get_risc_binary(fw_path);
                        uint32_t fw_size = binary_mem.get_text_size();
                        hal_.set_iram_text_size(
                            launch_msg,
                            core_type,
                            static_cast<HalProcessorClassType>(processor_class),
                            dm_id,
                            fw_size);
                        ScopedHostTransfer firmware_upload(
                            transfer_stats, HostTransferCategory::Firmware, binary_mem.get_packed_size());
                        llrt::test_load_write_read_risc_binary(
                            descriptor_->env_impl(),
                            binary_mem,
                            device_id,
                            virtual_core,
                            core_type_idx,
                            processor_class,
                            dm_id);
                    }
                }
            }
            launch_msg.kernel_config().mode() = dev_msgs::DISPATCH_MODE_HOST;
            prepare_initial_launch_msg();
            write_initial_go_launch_msg();
            cluster_.write_reg(
                &jit_build_config.fw_launch_addr_value,
                tt_cxy_pair(device_id, virtual_core),
                jit_build_config.fw_launch_addr);
            break;
        }
        default:
            TT_THROW(
                "Unsupported programable core type {} to initialize build states", enchantum::to_string(core_type));
    }
}

void RiscFirmwareInitializer::initialize_emulated_firmware_state(tt::ChipId device_id) {
    // Each core's core_info message and the reset jump word at the firmware launch address, as
    // initialize_and_launch_firmware writes them; the watcher and kernels read both. As there, core_info is built
    // once per core type and only the coordinates change per core.
    std::map<HalProgrammableCoreType, dev_msgs::core_info_msg_t> core_infos;
    auto write_core_state = [&](HalProgrammableCoreType core_type,
                                const CoreCoord& logical_core,
                                const CoreCoord& virtual_core) {
        auto it = core_infos.find(core_type);
        if (it == core_infos.end()) {
            it = core_infos.emplace(core_type, populate_core_info_msg(device_id, core_type)).first;
        }
        auto& core_info = it->second;
        core_info.view().absolute_logical_x() = logical_core.x;
        core_info.view().absolute_logical_y() = logical_core.y;
        cluster_.write_core_immediate(
            core_info.data(),
            core_info.size(),
            {static_cast<size_t>(device_id), virtual_core},
            hal_.get_dev_addr(core_type, HalL1MemAddrType::CORE_INFO));
        const auto jit_build_config = hal_.get_jit_build_config(hal_.get_programmable_core_type_index(core_type), 0, 0);
        cluster_.write_core_immediate(
            &jit_build_config.fw_launch_addr_value,
            sizeof(uint32_t),
            {static_cast<size_t>(device_id), virtual_core},
            jit_build_config.fw_launch_addr);
    };
    emule::initialize_firmware_state(device_id, *descriptor_->metal_context().get_context_id(), write_core_state);
}

void RiscFirmwareInitializer::initialize_and_launch_firmware(tt::ChipId device_id) {
    ZoneScoped;

    log_debug(tt::LogMetal, "Initializing worker cores");
    std::unordered_set<CoreCoord> not_done_cores;
    CoreCoord logical_grid_size = cluster_.get_soc_desc(device_id).get_grid_size(CoreType::TENSIX);

    auto dev_msgs_factory = hal_.get_dev_msgs_factory(HalProgrammableCoreType::TENSIX);
    auto core_info = populate_core_info_msg(device_id, HalProgrammableCoreType::TENSIX);
    auto launch_msg = dev_msgs_factory.create<dev_msgs::launch_msg_t>();
    auto go_msg = dev_msgs_factory.create<dev_msgs::go_msg_t>();
    go_msg.view().signal() = dev_msgs::RUN_MSG_INIT;

    // A package with no Tensix cores (e.g. a standalone Mimir) has no worker grid: there is no
    // logical (0, 0) to resolve to a virtual core, and no worker firmware to place.
    if (logical_grid_size.x > 0 && logical_grid_size.y > 0) {
        for (uint32_t y = 0; y < logical_grid_size.y; y++) {
            for (uint32_t x = 0; x < logical_grid_size.x; x++) {
                CoreCoord logical_core(x, y);
                CoreCoord worker_core =
                    cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::WORKER);
                core_info.view().absolute_logical_x() = logical_core.x;
                core_info.view().absolute_logical_y() = logical_core.y;
                cluster_.write_core_immediate(
                    core_info.data(),
                    core_info.size(),
                    {static_cast<size_t>(device_id), worker_core},
                    hal_.get_dev_addr(
                        llrt::get_core_type(descriptor_->env_impl(), device_id, worker_core),
                        HalL1MemAddrType::CORE_INFO));
                not_done_cores.insert(worker_core);
            }
        }
        CoreCoord start_core =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, CoreCoord(0, 0), CoreType::WORKER);
        CoreCoord end_core = cluster_.get_virtual_coordinate_from_logical_coordinates(
            device_id, CoreCoord(logical_grid_size.x - 1, logical_grid_size.y - 1), CoreType::WORKER);
        initialize_firmware(
            device_id, HalProgrammableCoreType::TENSIX, start_core, launch_msg.view(), go_msg.view(), end_core);
    }

    std::unordered_set<CoreCoord> dispatch_not_done_cores;
    if (hal_.has_programmable_core_type(HalProgrammableCoreType::DISPATCH) &&
        !rtoptions_.get_use_quasar_tensix_dispatch_cores() &&
        cluster_.get_soc_desc(device_id).get_num_dispatch_engine_cores() > 0) {
        log_debug(tt::LogMetal, "Initializing dispatch-engine cores");
        auto dispatch_dev_msgs_factory = hal_.get_dev_msgs_factory(HalProgrammableCoreType::DISPATCH);
        auto dispatch_core_info = populate_core_info_msg(device_id, HalProgrammableCoreType::DISPATCH);
        auto dispatch_launch_msg = dispatch_dev_msgs_factory.create<dev_msgs::launch_msg_t>();
        auto dispatch_go_msg = dispatch_dev_msgs_factory.create<dev_msgs::go_msg_t>();
        dispatch_go_msg.view().signal() = dev_msgs::RUN_MSG_INIT;

        for (const CoreCoord& logical_dispatch_core :
             detail::get_quasar_soc_dispatch_engine_logical_cores(cluster_.get_soc_desc(device_id))) {
            CoreCoord virtual_dispatch_core = cluster_.get_virtual_coordinate_from_logical_coordinates(
                device_id, logical_dispatch_core, CoreType::DISPATCH);
            dispatch_core_info.view().absolute_logical_x() = logical_dispatch_core.x;
            dispatch_core_info.view().absolute_logical_y() = logical_dispatch_core.y;
            cluster_.write_core_immediate(
                dispatch_core_info.data(),
                dispatch_core_info.size(),
                {static_cast<size_t>(device_id), virtual_dispatch_core},
                hal_.get_dev_addr(HalProgrammableCoreType::DISPATCH, HalL1MemAddrType::CORE_INFO));
            initialize_firmware(
                device_id,
                HalProgrammableCoreType::DISPATCH,
                virtual_dispatch_core,
                dispatch_launch_msg.view(),
                dispatch_go_msg.view());
            dispatch_not_done_cores.insert(virtual_dispatch_core);
        }
    }

    const bool has_quasar_ethernet = quasar_device_has_ethernet_cores(cluster_, device_id);
    std::unordered_set<CoreCoord> multi_risc_active_eth_cores;

    // APP_SYNC_INFO is base Ethernet firmware's.
    if (hal_.has_eth_base_firmware()) {
        for (const auto& eth_core : this->get_control_plane_().get_active_ethernet_cores(device_id)) {
            static std::vector<uint32_t> zero_vec_erisc_init(
                hal_.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::APP_SYNC_INFO) /
                    sizeof(uint32_t),
                0);

            CoreCoord virtual_core =
                cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);

            cluster_.write_core_immediate(
                device_id,
                virtual_core,
                zero_vec_erisc_init,
                hal_.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::APP_SYNC_INFO));
        }
    }

    log_debug(tt::LogMetal, "Initializing active ethernet cores");
    dev_msgs_factory = hal_.get_dev_msgs_factory(HalProgrammableCoreType::ACTIVE_ETH);
    core_info = populate_core_info_msg(device_id, HalProgrammableCoreType::ACTIVE_ETH);
    launch_msg = dev_msgs_factory.create<dev_msgs::launch_msg_t>();
    go_msg = dev_msgs_factory.create<dev_msgs::go_msg_t>();
    go_msg.view().signal() = dev_msgs::RUN_MSG_INIT;

    const bool keraunos_ethernet = quasar_device_has_keraunos_cores(cluster_, device_id);
    for (const auto& eth_core : this->get_control_plane_().get_active_ethernet_cores(device_id)) {
        CoreCoord virtual_core =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);
        core_info.view().absolute_logical_x() = eth_core.x;
        core_info.view().absolute_logical_y() = eth_core.y;
        cluster_.write_core_immediate(
            core_info.data(),
            core_info.size(),
            {static_cast<size_t>(device_id), virtual_core},
            hal_.get_dev_addr(
                llrt::get_core_type(descriptor_->env_impl(), device_id, virtual_core),
                HalL1MemAddrType::CORE_INFO));
        if (keraunos_ethernet) {
            // ACTIVE_ETH has one image, linked into CCE0's SRAM.
            TT_FATAL(
                cluster_.get_keraunos_eth_cce(device_id, virtual_core) == 0,
                "Chip {} Ethernet core {} is CCE1 of its HSIO tile; a linked Ethernet core must be CCE0",
                device_id,
                eth_core.str());
            const auto slot = quasar_eth_link_slot(cluster_, device_id, eth_core);
            TT_FATAL(
                hal_.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::ETH_LINK) == sizeof(slot),
                "HAL Ethernet-link slot is {} B, the host writes {} B",
                hal_.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::ETH_LINK),
                sizeof(slot));
            cluster_.write_core_immediate(
                &slot,
                sizeof(slot),
                {static_cast<size_t>(device_id), virtual_core},
                hal_.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::ETH_LINK));
        }
        initialize_firmware(
            device_id, HalProgrammableCoreType::ACTIVE_ETH, virtual_core, launch_msg.view(), go_msg.view());
        if (!hal_.get_eth_fw_is_cooperative()) {
            multi_risc_active_eth_cores.insert(virtual_core);
            not_done_cores.insert(virtual_core);
        }
    }

    log_debug(tt::LogMetal, "Initializing idle ethernet cores");
    dev_msgs_factory = hal_.get_dev_msgs_factory(HalProgrammableCoreType::IDLE_ETH);
    core_info = populate_core_info_msg(device_id, HalProgrammableCoreType::IDLE_ETH);
    launch_msg = dev_msgs_factory.create<dev_msgs::launch_msg_t>();
    go_msg = dev_msgs_factory.create<dev_msgs::go_msg_t>();
    go_msg.view().signal() = dev_msgs::RUN_MSG_INIT;
    for (const auto& eth_core : this->get_control_plane_().get_inactive_ethernet_cores(device_id)) {
        CoreCoord virtual_core =
            cluster_.get_virtual_coordinate_from_logical_coordinates(device_id, eth_core, CoreType::ETH);
        core_info.view().absolute_logical_x() = eth_core.x;
        core_info.view().absolute_logical_y() = eth_core.y;
        cluster_.write_core_immediate(
            core_info.data(),
            core_info.size(),
            {static_cast<size_t>(device_id), virtual_core},
            hal_.get_dev_addr(
                llrt::get_core_type(descriptor_->env_impl(), device_id, virtual_core),
                HalL1MemAddrType::CORE_INFO));
        initialize_firmware(
            device_id, HalProgrammableCoreType::IDLE_ETH, virtual_core, launch_msg.view(), go_msg.view());
        not_done_cores.insert(virtual_core);
    }

    std::unordered_set<CoreCoord> dram_not_done_cores;
    bool has_dram_fw = hal_.has_programmable_core_type(HalProgrammableCoreType::DRAM);
    if (has_dram_fw) {
        log_debug(tt::LogMetal, "Initializing DRAM cores");
        auto dram_dev_msgs_factory = hal_.get_dev_msgs_factory(HalProgrammableCoreType::DRAM);
        auto dram_core_info = populate_core_info_msg(device_id, HalProgrammableCoreType::DRAM);
        auto dram_launch_msg = dram_dev_msgs_factory.create<dev_msgs::launch_msg_t>();
        auto dram_go_msg = dram_dev_msgs_factory.create<dev_msgs::go_msg_t>();
        dram_go_msg.view().signal() = dev_msgs::RUN_MSG_INIT;
        const metal_SocDescriptor& soc_d = cluster_.get_soc_desc(device_id);
        const uint64_t core_info_addr =
            hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::CORE_INFO);

        for (const auto& virtual_dram_core : soc_d.get_metal_dram_cores(CoordSystem::TRANSLATED)) {
            dram_core_info.view().absolute_logical_x() = virtual_dram_core.x;
            dram_core_info.view().absolute_logical_y() = virtual_dram_core.y;
            // Firmware keeps these NIUs in NOC2AXI and puts the rest in stream mode.
            dram_core_info.view().noc2axi_niu_mask() = soc_d.get_dram_endpoint_noc_mask(virtual_dram_core);
            cluster_.write_core(
                dram_core_info.data(),
                dram_core_info.size(),
                {static_cast<size_t>(device_id), virtual_dram_core},
                core_info_addr);
            initialize_firmware(
                device_id,
                HalProgrammableCoreType::DRAM,
                virtual_dram_core,
                dram_launch_msg.view(),
                dram_go_msg.view());
            if (cluster_.arch() == ARCH::QUASAR) {
                const auto dram_channel = dram_channel_for_translated_core(soc_d, virtual_dram_core);
                TT_FATAL(dram_channel.has_value(), "DRAM core {} has no programmable view", virtual_dram_core.str());
                const MimirCceSpaRoutes routes = mimir_cce_spa_routes_for_channel(soc_d, *dram_channel);
                const uint64_t routes_addr =
                    hal_.get_dev_noc_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::BANK_TO_NOC_SCRATCH) +
                    hal_.get_dev_size(HalProgrammableCoreType::DRAM, HalL1MemAddrType::BANK_TO_NOC_SCRATCH);
                cluster_.write_core(
                    &routes, sizeof(routes), {static_cast<size_t>(device_id), virtual_dram_core}, routes_addr);
            }
            dram_not_done_cores.insert(virtual_dram_core);
        }
    }

    cluster_.l1_barrier(device_id);

    for (const auto& worker_core : not_done_cores) {
        // Base firmware releases a 2-ERISC core itself; a core without base firmware is deasserted here.
        if (multi_risc_active_eth_cores.contains(worker_core) && rtoptions_.get_enable_2_erisc_mode() &&
            hal_.has_eth_base_firmware()) {
            continue;
        }

        tt::umd::RiscType reset_val;
        if (has_quasar_ethernet) {
            const auto core_type = llrt::get_core_type(descriptor_->env_impl(), device_id, worker_core);
            const bool ethernet_core = core_type == HalProgrammableCoreType::ACTIVE_ETH ||
                                       core_type == HalProgrammableCoreType::IDLE_ETH;
            reset_val = ethernet_core ? tt::umd::RiscType::ALL_NEO_DMS : tt::umd::RiscType::ALL;
        } else if (cluster_.arch() == ARCH::QUASAR) {
            reset_val = tt::umd::RiscType::ALL;
        } else {
            reset_val = tt::umd::RiscType::BRISC;
            if (multi_risc_active_eth_cores.contains(worker_core)) {
                reset_val |= tt::umd::RiscType::ERISC1;
            }
        }
        cluster_.deassert_risc_reset_at_core(tt_cxy_pair(device_id, worker_core), reset_val);
    }
    for (const auto& dram_core : dram_not_done_cores) {
        cluster_.deassert_risc_reset_at_core(tt_cxy_pair(device_id, dram_core), dram_core_reset_riscs(cluster_.arch()));
    }
    for (const auto& dispatch_core : dispatch_not_done_cores) {
        cluster_.deassert_risc_reset_at_core(tt_cxy_pair(device_id, dispatch_core), tt::umd::RiscType::ALL);
    }

    log_debug(LogDevice, "Waiting for firmware init complete");
    const int timeout_ms = firmware_wait_timeout_ms(rtoptions_);
    try {
        llrt::internal_::wait_until_cores_done(
            descriptor_->metal_context(), device_id, dev_msgs::RUN_MSG_INIT, not_done_cores, timeout_ms);
    } catch (std::runtime_error&) {
        TT_THROW("Device {} init: failed to initialize FW! Try resetting the board.", device_id);
    }
    log_debug(LogDevice, "Firmware init complete");

    if (!dram_not_done_cores.empty()) {
        log_debug(LogDevice, "Waiting for DRAM firmware init complete");
        try {
            llrt::internal_::wait_until_cores_done(
                descriptor_->metal_context(), device_id, dev_msgs::RUN_MSG_INIT, dram_not_done_cores, timeout_ms);
        } catch (std::runtime_error&) {
            TT_THROW("Device {} init: failed to initialize DRAM FW!", device_id);
        }
        log_debug(LogDevice, "DRAM firmware init complete");
    }

    if (!dispatch_not_done_cores.empty()) {
        log_info(LogDevice, "Waiting for dispatch-engine firmware init complete ({} cores)", dispatch_not_done_cores.size());
        try {
            llrt::internal_::wait_until_cores_done(
                descriptor_->metal_context(), device_id, dev_msgs::RUN_MSG_INIT, dispatch_not_done_cores, timeout_ms);
        } catch (std::runtime_error&) {
            TT_THROW("Device {} init: failed to initialize dispatch-engine FW!", device_id);
        }
        log_info(LogDevice, "Dispatch-engine firmware init complete");
    }
}

}  // namespace tt::tt_metal

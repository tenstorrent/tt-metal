// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/streaming_profiler/capture.hpp"

#include <algorithm>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/streaming_profiler.hpp>
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt/insight/host/capture.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/indestructible.hpp>

#include "impl/streaming_profiler/ops_csv.hpp"
#include "impl/streaming_profiler/tracy_consumer.hpp"
#include "impl/streaming_profiler/zone_csv.hpp"
#include "llrt/hal.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/control_plane.hpp"

namespace tt::tt_metal::streaming_profiler {

namespace api = experimental::streaming_profiler;

namespace {

struct Hook {
    std::mutex mutex;
    std::vector<tt::insight::DeviceLease> leases;
    std::optional<tt::insight::Capture> capture;
    bool has_two_eriscs = true;
    bool is_active = false;
    // The sinks outlive a capture so that every capture of the process writes to the same files.
#if defined(TRACY_ENABLE)
    std::optional<TracyConsumer> tracy;
#endif
    std::optional<ZoneCsvConsumer> zone_csv;
    std::optional<OpsCsvConsumer> ops_csv;
    std::vector<api::Callback> callbacks;
};

Hook& hook() {
    static ttsl::Indestructible<Hook> instance;
    return instance.get();
}

tt::insight::DeviceLease make_device_lease(
    ChipId device_id,
    const tt::Cluster& cluster,
    const Hal& hal,
    const tt::llrt::RunTimeOptions& rtoptions,
    const tt::tt_fabric::ControlPlane& control_plane,
    tt::tt_fabric::FabricConfig fabric_config) {
    // UMD's id of a PCIe device is its index under /dev/tenstorrent.
    const tt::umd::TTDevice* tt_device = cluster.get_driver()->get_tt_device(device_id);
    TT_FATAL(
        tt_device->get_communication_device_type() == tt::umd::IODeviceType::PCIe,
        "The streaming profiler needs a PCIe device, which device {} is not",
        device_id);
    const tt::insight::DeviceHandle device = tt::insight::DeviceHandle::open(tt_device->get_communication_device_id());
    const tt::insight::LendableTiles lendable = tt::insight::lendable_tiles(device);
    std::vector<tt::insight::TranslatedCoordinate> active_eth_tiles;
    for (const CoreCoord& core : control_plane.get_active_ethernet_cores(device_id)) {
        const CoreCoord xy = cluster.get_virtual_coordinate_from_logical_coordinates(device_id, core, CoreType::ETH);
        active_eth_tiles.emplace_back(xy.x, xy.y);
    }
    const bool has_two_eriscs = rtoptions.get_enable_2_erisc_mode();
    const tt::insight::Processor::Type main_erisc =
        has_two_eriscs ? tt::insight::Processor::ERISC0 : tt::insight::Processor::ERISC1;
    std::vector<tt::insight::TilePublishers> publishers{
        {.tiles = lendable.tensix},
        // main.ld links the main Ethernet program above the base firmware's local data on either ERISC.
        {.tiles = active_eth_tiles,
         .processors = {main_erisc},
         .publish_state_address = tt::insight::kLowestEthernetPublishStateAddress}};
    if (has_two_eriscs) {
        publishers.push_back({.tiles = active_eth_tiles, .processors = {tt::insight::Processor::ERISC1}});
    }
    const metal_SocDescriptor& soc = cluster.get_soc_desc(device_id);
    // Metal writes unicast on static channel 1, multicast on 4, dispatch multicast on 5 and fabric on 2 and 3.
    const tt::insight::NocTraffic traffic{
        .writes =
            {.static_channels = fabric_config != tt_fabric::FabricConfig::DISABLED ? std::vector<uint8_t>{1, 2, 3, 4, 5}
                                                                                   : std::vector<uint8_t>{1, 4, 5}},
        .reads = {.static_channels = {1}},
        .reads_dram = true};
    std::vector<tt::insight::TranslatedCoordinate> free_dram_tiles;
    std::vector<tt::insight::DramRange> dram_ranges;
    const uint64_t dram_buffer_bytes = std::min(
        uint64_t{rtoptions.get_streaming_profiler_spool_mb()} << 20,
        uint64_t{hal.get_dev_size(HalDramMemAddrType::PROFILER)});
    for (const tt::insight::TranslatedCoordinate& tile : lendable.dram) {
        const CoreCoord xy(tile.x, tile.y);
        const bool is_dram_endpoint = soc.get_dram_endpoint_noc_mask(xy) != 0;
        if (is_dram_endpoint) {
            continue;
        }
        free_dram_tiles.push_back(tile);
        if (dram_buffer_bytes != 0) {
            const int view = static_cast<int>(soc.get_logical_dram_core_from_translated(xy).x);
            dram_ranges.push_back(
                {.tile = tile,
                 .offset = soc.get_address_offset(view) + hal.get_dev_addr(HalDramMemAddrType::PROFILER),
                 .size_bytes = dram_buffer_bytes});
        }
    }
    return {
        .device = device,
        .insight_only_idle_eth_tiles = lendable.idle_eth,
        .user_serviced_ptp_eth_tiles = active_eth_tiles,
        .insight_only_dram_tiles = free_dram_tiles,
        .l1 =
            {{.tiles = lendable.tensix,
              .range =
                  {.address = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::PROFILER),
                   .size_bytes = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::PROFILER)}},
             {.tiles = active_eth_tiles,
              .range =
                  {.address = hal.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::PROFILER),
                   .size_bytes = hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::PROFILER)}}},
        .publishers = publishers,
        .dram_ranges = dram_ranges,
        .host_memory_bytes = size_t{rtoptions.get_streaming_profiler_fifo_mb()} << 20,
        .user_noc_traffic = {.noc0 = traffic, .noc1 = traffic},
        // A device without an idle Ethernet tile has no timekeeper.
        .accept_severely_degraded_clock_sync = lendable.idle_eth.empty(),
        .device_id = static_cast<uint64_t>(device_id)};
}

// A chip's table is filled once and never changed, so api::detail::core_of() reads it without a lock.
void fill_chip_cores(ChipId chip_id, const metal_SocDescriptor& soc) {
    if (static_cast<size_t>(chip_id) >= api::detail::chip_cores.size() || api::detail::chip_cores[chip_id] != nullptr) {
        return;
    }
    auto* cores = new std::array<api::Core, 64 * 64>{};
    std::vector<tt::umd::CoreCoord> tiles = soc.get_cores(CoreType::TENSIX, CoordSystem::TRANSLATED);
    std::ranges::copy(soc.get_cores(CoreType::ETH, CoordSystem::TRANSLATED), std::back_inserter(tiles));
    for (const tt::umd::CoreCoord& tile : tiles) {
        const tt::umd::CoreCoord logical = soc.translate_coord_to(tile, CoordSystem::LOGICAL);
        const tt::umd::CoreCoord noc0 = soc.translate_coord_to(tile, CoordSystem::NOC0);
        cores->at((tile.y * 64) + tile.x) = {
            .logical = {logical.x, logical.y}, .physical = {noc0.x, noc0.y}, .chip_id = chip_id};
    }
    api::detail::chip_cores[chip_id] = cores;
}

}  // namespace

void lease_devices(
    const std::set<ChipId>& chip_ids,
    const tt::Cluster& cluster,
    const Hal& hal,
    const tt::llrt::RunTimeOptions& rtoptions,
    const tt::tt_fabric::ControlPlane& control_plane,
    tt::tt_fabric::FabricConfig fabric_config) {
    Hook& held = hook();
    std::lock_guard lock(held.mutex);
    for (const ChipId chip_id : chip_ids) {
        held.leases.push_back(make_device_lease(chip_id, cluster, hal, rtoptions, control_plane, fabric_config));
        fill_chip_cores(chip_id, cluster.get_soc_desc(chip_id));
    }
    held.has_two_eriscs = rtoptions.get_enable_2_erisc_mode();
    held.capture.emplace(
        held.leases,
        tt::insight::CaptureOptions{
            .clock_sync_self_test = rtoptions.get_streaming_profiler_sync_check_enabled(), .paused = true});
}

bool is_lent_tile(ChipId chip_id, const CoreCoord& translated) {
    Hook& held = hook();
    std::lock_guard lock(held.mutex);
    const tt::insight::TranslatedCoordinate tile(translated.x, translated.y);
    return std::ranges::any_of(held.leases, [&](const tt::insight::DeviceLease& lease) {
        return lease.device_id == static_cast<uint64_t>(chip_id) &&
               (std::ranges::count(lease.insight_only_idle_eth_tiles, tile) != 0 ||
                std::ranges::count(lease.insight_only_dram_tiles, tile) != 0);
    });
}

// Metal loads one image on every device. That works because every device lends the same L1 and publishers.
void patch_image(const std::string& elf_path, std::span<std::byte> elf) {
    using tt::insight::Processor;
    Hook& held = hook();
    std::lock_guard lock(held.mutex);
    if (!held.capture) {
        return;
    }
    const std::map<std::string, Processor::Type> processor_of_elf_name{
        {"brisc", Processor::BRISC},
        {"ncrisc", Processor::NCRISC},
        {"trisc0", Processor::TRISC0},
        {"trisc1", Processor::TRISC1},
        {"trisc2", Processor::TRISC2},
        {"active_erisc", held.has_two_eriscs ? Processor::ERISC0 : Processor::ERISC1},
        {"subordinate_active_erisc", Processor::ERISC1}};
    const auto processor = processor_of_elf_name.find(std::filesystem::path(elf_path).stem().string());
    if (processor == processor_of_elf_name.end()) {
        return;
    }
    try {
        held.capture->patch_program_elf(elf, processor->second);
    } catch (const std::exception& error) {
        log_error(tt::LogMetal, "[streaming profiler] {} publishes nothing: {}", elf_path, error.what());
    }
}

void start_capture(const tt::Cluster& cluster, const llrt::RunTimeOptions& rtoptions) {
    Hook& held = hook();
    std::lock_guard lock(held.mutex);
    if (cluster.get_target_device_type() == tt::TargetDevice::Mock) {
        log_info(tt::LogMetal, "[streaming profiler] mock cluster: kernels are built with the profiler, nothing runs");
        return;
    }
    if (!held.capture) {
        log_warning(tt::LogMetal, "[streaming profiler] not capturing: it needs Blackhole devices of this host");
        return;
    }
    if (held.is_active) {
        return;
    }
    const auto add = [&](auto& sink, const char* name) {
        held.callbacks.push_back(api::RegisterCallback(std::ref(sink), name));
    };
#if defined(TRACY_ENABLE)
    if (rtoptions.get_streaming_profiler_tracy_enabled()) {
        add(held.tracy ? *held.tracy : held.tracy.emplace(), "tracy");
    }
#endif
    if (const std::string& path = rtoptions.get_streaming_profiler_zone_csv_path(); !path.empty()) {
        add(held.zone_csv ? *held.zone_csv : held.zone_csv.emplace(path), "zone-csv");
    }
    if (const std::string& path = rtoptions.get_streaming_profiler_ops_csv_path(); !path.empty()) {
        add(held.ops_csv ? *held.ops_csv : held.ops_csv.emplace(path), "ops-csv");
    }
    log_info(tt::LogMetal, "[streaming profiler] active on {} device(s)", held.leases.size());
    held.capture->resume();
    held.is_active = true;
}

void stop_capture() {
    Hook& held = hook();
    std::lock_guard lock(held.mutex);
    if (!std::exchange(held.is_active, false)) {
        return;
    }
    try {
        held.capture->pause();
    } catch (const std::exception& error) {
        log_error(tt::LogMetal, "[streaming profiler] the capture's stop failed: {}", error.what());
    }
    // Destroying a registration delivers the records that are still buffered.
    held.callbacks.clear();
    if (held.zone_csv) {
        held.zone_csv->write_csv();
    }
    if (held.ops_csv) {
        held.ops_csv->write_csv();
    }
}

void end_leases() {
    stop_capture();
    Hook& held = hook();
    std::lock_guard lock(held.mutex);
    try {
        if (held.capture) {
            held.capture->stop();
        }
    } catch (const std::exception& error) {
        log_error(tt::LogMetal, "[streaming profiler] the capture's end failed: {}", error.what());
    }
    held.capture.reset();
    held.leases.clear();
}

}  // namespace tt::tt_metal::streaming_profiler

bool tt::tt_metal::experimental::streaming_profiler::IsActive() {
    tt::tt_metal::streaming_profiler::Hook& held = tt::tt_metal::streaming_profiler::hook();
    std::lock_guard lock(held.mutex);
    return held.is_active;
}

std::array<const std::array<tt::tt_metal::experimental::streaming_profiler::Core, 64 * 64>*, 64>
    tt::tt_metal::experimental::streaming_profiler::detail::chip_cores{};

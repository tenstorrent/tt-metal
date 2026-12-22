// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include <core_descriptor.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include "impl/profiler/profiler.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/profiler/tt_metal_profiler.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
#include <queue>

#include <tt_stl/assert.hpp>
#include "tt-metalium/memory/buffer/buffer.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "hostdev/profiler_common.h"
#include "context/context_types.hpp"
#include "context/metal_context.hpp"
#include "context/metal_env_accessor.hpp"
#include "tt-metalium/workload/legacy/kernel_types.hpp"
#include "llrt.hpp"
#include "llrt/hal.hpp"
#include <tt-logger/tt-logger.hpp>
#include "tt-metalium/mesh/mesh_device.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "tt-metalium/observability/profiler/profiler_optional_metadata.hpp"
#include "profiler_analysis.hpp"
#include "profiler_paths.hpp"
#include "profiler_state.hpp"
#include "impl/profiler/profiler_types.hpp"
#include "profiler_state_manager.hpp"
#include "tt-metalium/workload/program.hpp"
#include "program/program_impl.hpp"
#include "program/slow_dispatch.hpp"
#include "kernels/kernel.hpp"
#include "device/device_manager.hpp"
#include "rtoptions.hpp"
#include "tracy/Tracy.hpp"
#include "tracy/TracyTTDevice.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <llrt/tt_cluster.hpp>
#include <impl/debug/noc_debugging.hpp>
#include "tools/profiler/noc_event_profiler_utils.hpp"

#if !defined(TRACY_ENABLE) && defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif

namespace tt::tt_metal {

namespace detail {

void setControlBuffer(
    MetalContext& ctx,
    distributed::MeshDevice* mesh_device,
    IDevice* device,
    std::vector<uint32_t>& control_buffer,
    bool force_slow_dispatch = false) {
#if defined(TRACY_ENABLE)
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    const ChipId device_id = device->id();
    const metal_SocDescriptor& soc_d = env.get_cluster().get_soc_desc(device_id);

    control_buffer[kernel_profiler::CORE_COUNT_PER_DRAM] = soc_d.profiler_ceiled_core_count_perf_dram_bank;

    // In accumulate mode, tag dispatch cores so their firmware main scope keeps the
    // classic guaranteed-slot layout + finish (accumulate is worker-core-only).
    // Computed once here; otherwise the flag stays zero and behavior is unchanged.
    std::vector<CoreCoord> dispatch_virtual_cores;
    const bool tag_dispatch_cores = env.get_rtoptions().get_profiler_accumulate();
    if (tag_dispatch_cores) {
        const auto& dispatch_core_config = ctx.get_dispatch_core_config();
        for (const CoreCoord& core :
             tt::get_logical_dispatch_cores(env, device_id, device->num_hw_cqs(), dispatch_core_config)) {
            dispatch_virtual_cores.push_back(
                device->virtual_core_from_logical_core(core, get_core_type_from_config(dispatch_core_config)));
        }
    }

    for (auto core : env.get_cluster().get_virtual_routing_to_profiler_flat_id(device_id)) {
        const CoreCoord curr_core = core.first;

        control_buffer[kernel_profiler::FLAT_ID] = core.second;
        control_buffer[kernel_profiler::PROFILER_DISPATCH_CORE] =
            (std::find(dispatch_virtual_cores.begin(), dispatch_virtual_cores.end(), curr_core) !=
             dispatch_virtual_cores.end())
                ? 1
                : 0;

        writeToCoreControlBuffer(ctx, mesh_device, device, curr_core, control_buffer, force_slow_dispatch);
    }
#endif
}

void syncDeviceHost(
    MetalContext& ctx, distributed::MeshDevice* mesh_device, IDevice* device, CoreCoord logical_core, bool doHeader) {
    ZoneScopedC(tracy::Color::Tomato3);
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!env.get_rtoptions().get_profiler_sync_enabled()) {
        return;
    }
    auto device_id = device->id();
    auto core = device->worker_core_from_logical_core(logical_core);

    const metal_SocDescriptor& soc_desc = env.get_cluster().get_soc_desc(device_id);
    auto phys_core = soc_desc.translate_coord_to(core, CoordSystem::TRANSLATED, CoordSystem::NOC0);

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();

    profiler_state_manager->device_host_time_pair.emplace(device_id, (std::vector<std::pair<uint64_t, uint64_t>>){});
    profiler_state_manager->smallest_host_time.emplace(device_id, 0);

    constexpr uint16_t sampleCount = 249;
    // TODO(MO): Always recreate a new program until subdevice
    // allows using the first program generated by default manager
    tt_metal::Program sync_program(std::make_shared<detail::ProgramImpl>(ctx.get_context_id()));

    std::map<std::string, std::string> kernel_defines = {
        {"SAMPLE_COUNT", std::to_string(sampleCount)},
    };

    tt_metal::CreateKernel(
        sync_program,
        "tt_metal/tools/profiler/sync/sync_kernel.cpp",
        logical_core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .defines = kernel_defines});

    // Using MeshDevice APIs if the current device is managed by MeshDevice
    tt_metal::slow_dispatch::LaunchProgramAsync(*device, sync_program, /*force_slow_dispatch=*/true);

    std::filesystem::path output_dir = std::filesystem::path(get_profiler_logs_dir());
    std::filesystem::path log_path = output_dir / "sync_device_info.csv";
    std::ofstream log_file;

    constexpr int millisecond_wait = 10;

    const double tracyToSecRatio = TracyGetTimerMul();
    const int64_t tracyBaseTime = TracyGetBaseTime();
    const int64_t hostStartTime = TracyGetCpuTime();
    std::vector<int64_t> writeTimes(sampleCount);

    const auto& hal = env.get_hal();
    HalProgrammableCoreType core_type = device->get_programmable_core_type(core);
    auto dev_msgs_factory = hal.get_dev_msgs_factory(core_type);
    DeviceAddr profiler_msg_addr = hal.get_dev_addr(core_type, HalL1MemAddrType::PROFILER);
    DeviceAddr control_vector_addr = profiler_msg_addr + dev_msgs_factory.offset_of<dev_msgs::profiler_msg_t>(
                                                             dev_msgs::profiler_msg_t::Field::control_vector);
    DeviceAddr control_addr = control_vector_addr + (kernel_profiler::FW_RESET_L * sizeof(uint32_t));
    auto& cluster = env.get_cluster();
    const tt_cxy_pair target(device_id, core);
    constexpr auto sample_timeout = std::chrono::seconds(30);
    for (int i = 0; i < sampleCount; i++) {
        ZoneScopedC(tracy::Color::Tomato2);
        std::this_thread::sleep_for(std::chrono::milliseconds(millisecond_wait));
        int64_t writeStart = TracyGetCpuTime();
        uint32_t sinceStart = writeStart - hostStartTime;
        // Zero is reserved for the device acknowledgment.
        sinceStart = std::max(sinceStart, uint32_t{1});

        cluster.write_reg(&sinceStart, target, control_addr);
        writeTimes[i] = (TracyGetCpuTime() - writeStart);

        const auto deadline = std::chrono::steady_clock::now() + sample_timeout;
        auto poll_interval = std::chrono::microseconds(100);
        uint32_t control_word;
        do {
            cluster.read_reg(&control_word, target, control_addr);
            if (control_word == 0) {
                break;
            }
            TT_FATAL(
                std::chrono::steady_clock::now() < deadline,
                "Profiler sync timed out after {} s waiting for device {} core {} to consume sample {} (control word {})",
                sample_timeout.count(),
                device_id,
                core.str(),
                i,
                control_word);
            std::this_thread::sleep_for(poll_interval);
            // Back off so that a slow device is not flooded with register reads
            poll_interval = std::min(poll_interval * 2, std::chrono::microseconds(5000));
        } while (true);
    }
    tt_metal::slow_dispatch::WaitProgramDone(*device, sync_program);
    std::vector<CoreCoord> cores = {core};
    profiler_state_manager->device_profiler_map.at(device_id).readResults(
        mesh_device, device, cores, ProfilerReadState::NORMAL, ProfilerDataBufferSource::L1);
    profiler_state_manager->device_profiler_map.at(device_id).processResults(
        device, cores, ProfilerReadState::NORMAL, ProfilerDataBufferSource::L1);

    log_info(tt::LogMetal, "SYNC PROGRAM FINISH IS DONE ON {}", device_id);
    if ((profiler_state_manager->smallest_host_time.at(device_id) == 0) ||
        (profiler_state_manager->smallest_host_time.at(device_id) > hostStartTime)) {
        profiler_state_manager->smallest_host_time.at(device_id) = hostStartTime;
    }

    uint64_t addr = profiler_msg_addr +
                    dev_msgs_factory.offset_of<dev_msgs::profiler_msg_t>(dev_msgs::profiler_msg_t::Field::buffer) +
                    (kernel_profiler::CUSTOM_MARKERS * sizeof(uint32_t));

    std::vector<std::uint32_t> sync_times =
        env.get_cluster().read_core(device_id, core, addr, (sampleCount + 1) * 2 * sizeof(uint32_t));

    uint32_t preDeviceTime = 0;
    uint32_t preHostTime = 0;
    bool firstSample = true;

    uint32_t deviceStartTime_H = sync_times[0] & 0xFFF;
    uint32_t deviceStartTime_L = sync_times[1];
    preDeviceTime = deviceStartTime_L;

    uint32_t hostStartTime_H = 0;

    for (int i = 2; i < 2 * (sampleCount + 1); i += 2) {
        uint32_t deviceTime = sync_times[i];
        if (deviceTime < preDeviceTime) {
            deviceStartTime_H++;
        }
        preDeviceTime = deviceTime;
        uint64_t deviceTimeLarge = (uint64_t(deviceStartTime_H) << 32) | deviceTime;

        uint32_t hostTime = sync_times[i + 1] + writeTimes[(i / 2) - 1];
        if (hostTime < preHostTime) {
            hostStartTime_H++;
        }
        preHostTime = hostTime;
        uint64_t hostTimeLarge = hostStartTime - profiler_state_manager->smallest_host_time.at(device_id) +
                                 ((uint64_t(hostStartTime_H) << 32) | hostTime);

        profiler_state_manager->device_host_time_pair.at(device_id).push_back(
            std::pair<uint64_t, uint64_t>{deviceTimeLarge, hostTimeLarge});

        if (firstSample) {
            firstSample = false;
        }
    }

    double hostSum = 0;
    double deviceSum = 0;
    double hostSquaredSum = 0;
    double hostDeviceProductSum = 0;

    for (auto& deviceHostTime : profiler_state_manager->device_host_time_pair.at(device_id)) {
        double deviceTime = deviceHostTime.first;
        double hostTime = deviceHostTime.second;

        deviceSum += deviceTime;
        hostSum += hostTime;
        hostSquaredSum += (hostTime * hostTime);
        hostDeviceProductSum += (hostTime * deviceTime);
    }

    uint16_t accumulateSampleCount = profiler_state_manager->device_host_time_pair.at(device_id).size();

    double frequencyFit = (hostDeviceProductSum * accumulateSampleCount - hostSum * deviceSum) /
                          ((hostSquaredSum * accumulateSampleCount - hostSum * hostSum) * tracyToSecRatio);

    double delay = (deviceSum - frequencyFit * hostSum * tracyToSecRatio) / accumulateSampleCount;

    if (doHeader) {
        log_file.open(log_path);
        log_file << fmt::format(
                        "device id,core_x, "
                        "core_y,device,host_tracy,host_real,write_overhead,host_start,delay,frequency,tracy_ratio,"
                        "tracy_base_time,device_frequency_ratio,device_shift")
                 << std::endl;
    } else {
        log_file.open(log_path, std::ios_base::app);
    }

    int init = profiler_state_manager->device_host_time_pair.at(device_id).size() - sampleCount;
    for (int i = init; i < profiler_state_manager->device_host_time_pair.at(device_id).size(); i++) {
        log_file << fmt::format(
                        "{:5},{:5},{:5},{:20},{:20},{:20.2f},{:20},{:20},{:20.2f},{:20.15f},{:20.15f},{:20},1.0,0",
                        device_id,
                        phys_core.x,
                        phys_core.y,
                        profiler_state_manager->device_host_time_pair.at(device_id)[i].first,
                        profiler_state_manager->device_host_time_pair.at(device_id)[i].second,
                        (double)profiler_state_manager->device_host_time_pair.at(device_id)[i].second * tracyToSecRatio,
                        writeTimes[i - init],
                        profiler_state_manager->smallest_host_time.at(device_id),
                        delay,
                        frequencyFit,
                        tracyToSecRatio,
                        tracyBaseTime)
                 << std::endl;
    }
    log_file.close();
    log_info(
        tt::LogMetal,
        "Host sync data for device: {}, cpu_start:{}, delay:{}, freq:{} Hz",
        device_id,
        profiler_state_manager->smallest_host_time.at(device_id),
        delay,
        frequencyFit);

    double host_timestamp = hostStartTime;
    double device_timestamp = delay + ((host_timestamp - profiler_state_manager->smallest_host_time.at(device_id)) *
                                       frequencyFit * tracyToSecRatio);
    // disable linting here; slicing is __intended__
    // NOLINTBEGIN
    profiler_state_manager->device_profiler_map.at(device_id).device_core_sync_info.insert_or_assign(
        CoreCoord(phys_core), SyncInfo(host_timestamp, device_timestamp, frequencyFit));
    // NOLINTEND
}

void setShift(MetalContext& ctx, int device_id, int64_t shift, double scale, const SyncInfo& root_sync_info) {
    if (std::isnan(scale)) {
        return;
    }
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    log_info(tt::LogMetal, "Device sync data for device: {}, delay: {} ns, freq scale: {}", device_id, shift, scale);
    if (env.get_rtoptions().get_profiler_mid_run_dump()) {
        log_warning(
            tt::LogMetal,
            "Note that tracy mid-run data dumping is enabled. This means device-device sync is not as accurate. Please "
            "do not use tracy mid-run data dumping for sensitive device-device event analysis.");
    }

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();

    auto device_profiler_it = profiler_state_manager->device_profiler_map.find(device_id);
    if (device_profiler_it != profiler_state_manager->device_profiler_map.end()) {
        device_profiler_it->second.freq_scale = scale;
        device_profiler_it->second.shift = shift;
        device_profiler_it->second.setSyncInfo(root_sync_info);

        std::filesystem::path output_dir = std::filesystem::path(get_profiler_logs_dir());
        std::filesystem::path log_path = output_dir / "sync_device_info.csv";
        std::ofstream log_file;
        log_file.open(log_path, std::ios_base::app);
        log_file << fmt::format("{:5},,,,,,,,,,,,{:20.15f},{:20}", device_id, scale, shift) << std::endl;
        log_file.close();
    }
}

void peekDeviceData(
    MetalContext& ctx, distributed::MeshDevice* mesh_device, IDevice* device, std::vector<CoreCoord>& worker_cores) {
    ZoneScoped;
    auto device_id = device->id();
    std::string zoneName = fmt::format("peek {}", device_id);
    ZoneName(zoneName.c_str(), zoneName.size());
    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    const auto& device_profiler_it = profiler_state_manager->device_profiler_map.find(device_id);
    if (device_profiler_it != profiler_state_manager->device_profiler_map.end()) {
        DeviceProfiler& device_profiler = device_profiler_it->second;
        device_profiler.device_sync_new_markers.clear();
        device_profiler.readResults(
            mesh_device, device, worker_cores, ProfilerReadState::NORMAL, ProfilerDataBufferSource::L1);
        device_profiler.processResults(device, worker_cores, ProfilerReadState::NORMAL, ProfilerDataBufferSource::L1);
        for (const auto& [core, risc_map] : device_profiler.device_markers_per_core_risc_map) {
            for (const auto& [risc, device_markers] : risc_map) {
                for (const tracy::TTDeviceMarker& marker : device_markers) {
                    const tracy::MarkerDetails marker_details = device_profiler.getMarkerDetails(marker.marker_id);
                    if (marker_details.marker_name_keyword_flags[static_cast<uint16_t>(
                            tracy::MarkerDetails::MarkerNameKeyword::SYNC_ZONE)]) {
                        ZoneScopedN("Adding_device_sync_marker");
                        auto ret = device_profiler.device_sync_markers.insert(marker);
                        if (ret.second) {
                            device_profiler.device_sync_new_markers.insert(marker);
                        }
                    }
                }
            }
        }
    }
}

void syncDeviceDevice(MetalContext& ctx, ChipId device_id_sender, ChipId device_id_receiver) {
    ZoneScopedC(tracy::Color::Tomato4);
    std::string zoneName = fmt::format("sync_device_device_{}->{}", device_id_sender, device_id_receiver);
    ZoneName(zoneName.c_str(), zoneName.size());
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!env.get_rtoptions().get_profiler_sync_enabled()) {
        return;
    }

    const auto& device_manager = ctx.device_manager();
    auto get_active_device = [&device_manager](ChipId id) -> IDevice* {
        return device_manager->is_device_active(id) ? device_manager->get_active_device(id) : nullptr;
    };
    IDevice* device_sender = get_active_device(device_id_sender);
    IDevice* device_receiver = get_active_device(device_id_receiver);

    if (device_sender != nullptr and device_receiver != nullptr) {
        constexpr std::uint16_t sample_count = 240;
        constexpr std::uint16_t sample_size = 16;
        constexpr std::uint16_t channel_count = 1;

        const auto& connected_chips = env.get_cluster().get_ethernet_cores_grouped_by_connected_chips(device_id_sender);

        if (!connected_chips.contains(device_id_receiver) || connected_chips.at(device_id_receiver).empty()) {
            log_warning(
                tt::LogMetal,
                "No eth connection could be found between device {} and {}",
                device_id_sender,
                device_id_receiver);
            return;
        }

        CoreCoord eth_sender_core = connected_chips.at(device_id_receiver)[0];
        auto eth_receiver_core = std::get<1>(
            env.get_cluster().get_connected_ethernet_core(std::make_tuple(device_id_sender, eth_sender_core)));

        const std::vector<uint32_t>& ct_args = {
            channel_count, static_cast<uint32_t>(sample_count), static_cast<uint32_t>(sample_size)};

        Program program_sender(std::make_shared<detail::ProgramImpl>(ctx.get_context_id()));
        Program program_receiver(std::make_shared<detail::ProgramImpl>(ctx.get_context_id()));

        tt_metal::CreateKernel(
            program_sender,
            "tt_metal/tools/profiler/sync/sync_device_kernel_sender.cpp",
            eth_sender_core,
            tt_metal::EthernetConfig{.noc = tt_metal::NOC::RISCV_0_default, .compile_args = ct_args});

        tt_metal::CreateKernel(
            program_receiver,
            "tt_metal/tools/profiler/sync/sync_device_kernel_receiver.cpp",
            eth_receiver_core,
            tt_metal::EthernetConfig{.noc = tt_metal::NOC::RISCV_0_default, .compile_args = ct_args});

        try {
            program_sender.impl().compile(device_sender);
            program_receiver.impl().compile(device_receiver);
        } catch (std::exception& e) {
            log_error(tt::LogMetal, "Failed compile: {}", e.what());
            throw e;
        }
        tt_metal::slow_dispatch::LaunchProgramAsync(*device_sender, program_sender, /*force_slow_dispatch=*/true);
        tt_metal::slow_dispatch::LaunchProgramAsync(*device_receiver, program_receiver, /*force_slow_dispatch=*/true);

        tt_metal::slow_dispatch::WaitProgramDone(*device_sender, program_sender);
        tt_metal::slow_dispatch::WaitProgramDone(*device_receiver, program_receiver);

        CoreCoord sender_core = {eth_sender_core.x, eth_sender_core.y};
        std::vector<CoreCoord> sender_cores = {
            device_sender->virtual_core_from_logical_core(sender_core, CoreType::ETH)};

        CoreCoord receiver_core = {eth_receiver_core.x, eth_receiver_core.y};
        std::vector<CoreCoord> receiver_cores = {
            device_receiver->virtual_core_from_logical_core(receiver_core, CoreType::ETH)};

        distributed::MeshDevice* mesh_device_sender = nullptr;
        distributed::MeshDevice* mesh_device_receiver = nullptr;
        try {
            mesh_device_sender = device_sender->get_mesh_device().get();
            mesh_device_receiver = device_receiver->get_mesh_device().get();
        } catch (const std::exception&) {
            log_info(
                tt::LogMetal,
                "Device {} or {} is not managed by MeshDevice. Skipping device-device sync.",
                device_id_sender,
                device_id_receiver);
        }
        peekDeviceData(ctx, mesh_device_sender, device_sender, sender_cores);
        peekDeviceData(ctx, mesh_device_receiver, device_receiver, receiver_cores);

        const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
        TT_ASSERT(
            profiler_state_manager->device_profiler_map.at(device_id_sender).device_sync_new_markers.size() ==
            profiler_state_manager->device_profiler_map.at(device_id_receiver).device_sync_new_markers.size());

        auto event_receiver =
            profiler_state_manager->device_profiler_map.at(device_id_receiver).device_sync_new_markers.begin();

        for (auto event_sender =
                 profiler_state_manager->device_profiler_map.at(device_id_sender).device_sync_new_markers.begin();
             event_sender !=
             profiler_state_manager->device_profiler_map.at(device_id_sender).device_sync_new_markers.end();
             event_sender++) {
            TT_ASSERT(
                event_receiver !=
                profiler_state_manager->device_profiler_map.at(device_id_receiver).device_sync_markers.end());
            profiler_state_manager->device_device_time_pair.at(device_id_sender)
                .at(device_id_receiver)
                .push_back({event_sender->timestamp, event_receiver->timestamp});
            event_receiver++;
        }
    }
}

void setSyncInfo(
    MetalContext& ctx,
    ChipId device_id,
    std::pair<double, int64_t> syncInfo,
    SyncInfo& root_sync_info,
    std::unordered_map<ChipId, std::unordered_map<ChipId, std::pair<double, int64_t>>>& deviceDeviceSyncInfo,
    const std::string& parentInfo = "") {
    ZoneScoped;
    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    if (!profiler_state_manager->sync_set_devices.contains(device_id)) {
        profiler_state_manager->sync_set_devices.insert(device_id);
        if (deviceDeviceSyncInfo.contains(device_id)) {
            std::string parentInfoNew =
                parentInfo + fmt::format("->{}: ({},{})", device_id, syncInfo.second, syncInfo.first);
            for (auto child_device : deviceDeviceSyncInfo.at(device_id)) {
                std::pair<double, int64_t> childSyncInfo = child_device.second;
                childSyncInfo.second *= syncInfo.first;
                childSyncInfo.second += syncInfo.second;
                childSyncInfo.first *= syncInfo.first;
                setSyncInfo(
                    ctx, child_device.first, childSyncInfo, root_sync_info, deviceDeviceSyncInfo, parentInfoNew);
            }
        }
        detail::setShift(ctx, device_id, syncInfo.second, syncInfo.first, root_sync_info);
    }
}

void syncAllDevices(MetalContext& ctx, ChipId host_connected_device) {
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    // Check if profiler on host connected device is initialized
    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    if (!profiler_state_manager->device_profiler_map.contains(host_connected_device)) {
        return;
    }

    if (!env.get_rtoptions().get_profiler_sync_enabled()) {
        return;
    }
    // Update device_device_time_pair
    for (const auto& sender : profiler_state_manager->device_device_time_pair) {
        for (const auto& receiver : sender.second) {
            syncDeviceDevice(ctx, sender.first, receiver.first);
        }
    }

    // Run linear regression to calculate scale and bias between devices
    // deviceDeviceSyncInfo[dev0][dev1] = {scale, bias} of dev0 over dev1
    std::unordered_map<ChipId, std::unordered_map<ChipId, std::pair<double, int64_t>>> deviceDeviceSyncInfo;
    for (auto& sender : profiler_state_manager->device_device_time_pair) {
        for (auto& receiver : sender.second) {
            std::vector<std::pair<uint64_t, uint64_t>> timePairs;
            timePairs.reserve(receiver.second.size() / 2);
            for (int i = 0; i < receiver.second.size(); i += 2) {
                uint64_t senderTime = (receiver.second[i].first + receiver.second[i + 1].first) / 2;
                timePairs.push_back({senderTime, receiver.second[i].second});
            }
            double senderSum = 0;
            double receiverSum = 0;
            double receiverSquareSum = 0;
            double senderReceiverProductSum = 0;

            // Direct computation causes large error because square of clock is very big
            // So apply linear regression on shifted values
            uint64_t senderBase = 0;
            uint64_t receiverBase = 0;

            if (!timePairs.empty()) {
                senderBase = timePairs[0].first;
                receiverBase = timePairs[0].second;
            }
            for (auto& timePair : timePairs) {
                double senderTime = timePair.first - senderBase;
                double receiverTime = timePair.second - receiverBase;

                receiverSum += receiverTime;
                senderSum += senderTime;
                receiverSquareSum += (receiverTime * receiverTime);
                senderReceiverProductSum += (senderTime * receiverTime);
            }

            uint16_t accumulateSampleCount = timePairs.size();

            double freqScale = (senderReceiverProductSum * accumulateSampleCount - senderSum * receiverSum) /
                               (receiverSquareSum * accumulateSampleCount - receiverSum * receiverSum);

            uint64_t shift = ((double)(senderSum - (freqScale * (double)receiverSum)) / accumulateSampleCount) +
                             (senderBase - freqScale * receiverBase);
            deviceDeviceSyncInfo.try_emplace(sender.first);
            deviceDeviceSyncInfo.at(sender.first)
                .insert_or_assign(receiver.first, (std::pair<double, int64_t>){freqScale, shift});

            deviceDeviceSyncInfo.try_emplace(receiver.first);
            deviceDeviceSyncInfo.at(receiver.first)
                .insert_or_assign(sender.first, (std::pair<double, int64_t>){1.0 / freqScale, -1 * shift});
        }
    }

    // Find any sync info from root device
    // Currently, sync info only exists for SYNC_CORE
    SyncInfo root_sync_info;
    for (auto& [core, info] :
         profiler_state_manager->device_profiler_map.at(host_connected_device).device_core_sync_info) {
        root_sync_info = info;
        break;
    }

    // Propagate sync info with DFS through sync tree
    profiler_state_manager->sync_set_devices.clear();
    setSyncInfo(ctx, host_connected_device, (std::pair<double, int64_t>){1.0, 0}, root_sync_info, deviceDeviceSyncInfo);
}

std::optional<ChipId> getUnvisitedDevice(const std::map<ChipId, bool>& visited_map) {
    for (auto [device, visited] : visited_map) {
        if (!visited) {
            return device;
        }
    }

    return std::nullopt;
}

void ProfilerSync(MetalContext& ctx, ProfilerSyncState state) {
#if defined(TRACY_ENABLE)
    ZoneScoped;
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!env.get_rtoptions().get_profiler_sync_enabled()) {
        return;
    }
    // In accumulate mode, skip the dedicated device-host sync. Its kernel runs on
    // SYNC_CORE (0,0) and overwrites that core's accumulated L1 profiler buffer
    // (which is only flushed to DRAM when full), destroying its zones. The
    // realtime (dispatch-core) profiler already provides device-host sync across
    // all reporting cores, so the dedicated pass is redundant here. This is
    // equivalent to running with sync disabled, which is a supported path.
    if (env.get_rtoptions().get_profiler_accumulate()) {
        return;
    }
    if (!getDeviceProfilerState(env)) {
        return;
    }

    TT_ASSERT(
        !ctx.device_manager()->is_dispatch_firmware_active(),
        "Profiler sync is not supported with fast dispatch enabled!");

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    // Create a mapping of all connected devices to determine how to sync
    auto& num_connected_devices = profiler_state_manager->num_connected_devices;
    if (state == ProfilerSyncState::INIT) {
        profiler_state_manager->do_sync_on_close = true;
        num_connected_devices.clear();
        constexpr int TOTAL_DEVICE_COUNT = 36;
        std::map<ChipId, bool> visited;
        for (int i = 0; i < TOTAL_DEVICE_COUNT; i++) {
            if (ctx.device_manager()->is_device_active(i)) {
                visited[i] = false;
            }
        }
        std::queue<ChipId> device_queue;
        while (true) {
            auto root_device = getUnvisitedDevice(visited);
            if (!root_device.has_value()) {
                break;
            }
            num_connected_devices[*root_device] = 1;

            // do BFS starting from root_device to find all connected devices and update num_connected_devices
            device_queue.push(*root_device);
            visited[*root_device] = true;
            while (!device_queue.empty()) {
                ChipId sender_device_id = device_queue.front();
                device_queue.pop();

                if (!ctx.device_manager()->is_device_active(sender_device_id)) {
                    continue;
                }

                const auto& connected_chips =
                    env.get_cluster().get_ethernet_cores_grouped_by_connected_chips(sender_device_id);

                for (const auto& connected_chip : connected_chips) {
                    ChipId receiver_device_id = connected_chip.first;
                    if (visited.contains(receiver_device_id) && !visited[receiver_device_id]) {
                        visited[receiver_device_id] = true;
                        num_connected_devices[*root_device]++;
                        device_queue.push(receiver_device_id);

                        profiler_state_manager->device_device_time_pair.emplace(
                            sender_device_id,
                            (std::unordered_map<ChipId, std::vector<std::pair<uint64_t, uint64_t>>>){});
                        profiler_state_manager->device_device_time_pair.at(sender_device_id)
                            .emplace(receiver_device_id, (std::vector<std::pair<uint64_t, uint64_t>>){});
                    }
                }
            }
        }
    }

    // Run host-device sync on all root devices
    // only run device-device sync if number of connected devices to root is bigger than 1 (i.e there is actually
    // something to sync with)

    if (state == ProfilerSyncState::INIT) {
        for (auto [root_device_id, num_devices] : num_connected_devices) {
            auto* root_device = ctx.device_manager()->get_active_device(root_device_id);
            distributed::MeshDevice* mesh_device = nullptr;
            try {
                mesh_device = root_device->get_mesh_device().get();
            } catch (const std::exception&) {
                log_info(
                    tt::LogMetal, "Device {} is not managed by MeshDevice. Skipping host-device sync.", root_device_id);
                continue;
            }
            syncDeviceHost(ctx, mesh_device, root_device, ProfilerStateManager::SYNC_CORE, true);
            if (num_devices > 1) {
                syncAllDevices(ctx, root_device->id());
            }
        }
    }
    if (state == ProfilerSyncState::CLOSE_DEVICE and profiler_state_manager->do_sync_on_close) {
        profiler_state_manager->do_sync_on_close = false;
        for (auto [root_device_id, num_devices] : num_connected_devices) {
            auto* root_device = ctx.device_manager()->get_active_device(root_device_id);
            distributed::MeshDevice* mesh_device = nullptr;
            try {
                mesh_device = root_device->get_mesh_device().get();
            } catch (const std::exception&) {
                log_info(
                    tt::LogMetal, "Device {} is not managed by MeshDevice. Skipping host-device sync.", root_device_id);
                continue;
            }
            syncDeviceHost(ctx, mesh_device, root_device, ProfilerStateManager::SYNC_CORE, false);
            if (num_devices > 1) {
                syncAllDevices(ctx, root_device->id());
            }
        }
    }
#endif
}

void ClearProfilerControlBuffer(IDevice* device) {
#if defined(TRACY_ENABLE)
    std::vector<uint32_t> control_buffer(kernel_profiler::PROFILER_L1_CONTROL_VECTOR_SIZE, 0);
    detail::setControlBuffer(MetalContext::instance(extract_context_id(device)), nullptr, device, control_buffer);
#endif
}

void InitDeviceProfiler(MetalContext& ctx, IDevice* device) {
#if defined(TRACY_ENABLE)
    ZoneScoped;
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    // L1-accumulate is an internal runtime-team mode, not a general profiling mode.
    // Warn loudly, once per process, at the start of any accumulate run.
    if (env.get_rtoptions().get_profiler_accumulate()) {
        static std::atomic<bool> accumulate_warned = false;
        if (!accumulate_warned.exchange(true)) {
            log_warning(
                tt::LogAlways,
                "===================================== L1-ACCUMULATE PROFILING "
                "=====================================");
            log_warning(
                tt::LogAlways,
                "Accumulate mode is for INTERNAL RUNTIME-TEAM use only and must NOT be used for general "
                "profiling: key information such as program / op IDs is not recorded, and the per-op perf "
                "report is disabled. Results are raw accumulated device zones only.");
            log_warning(
                tt::LogAlways,
                "=================================================================================="
                "=================");
        }
    }

    TracySetCpuTime(TracyGetCpuTime());

    const ChipId device_id = device->id();

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    if (!profiler_state_manager->device_profiler_map.contains(device_id)) {
        if (ProfilerRegistry::instance().first_device_profiler_init.exchange(false)) {
            profiler_state_manager->device_profiler_map.try_emplace(device_id, device, true);
        } else {
            profiler_state_manager->device_profiler_map.try_emplace(device_id, device, false);
        }
    } else {
        profiler_state_manager->device_profiler_map.at(device_id).clearStateForDeviceReinit();
    }

    const auto& soc_desc = env.get_cluster().get_soc_desc(device_id);
    const auto& hal = env.get_hal();

    const uint32_t num_cores_per_dram_bank = soc_desc.profiler_ceiled_core_count_perf_dram_bank;
    // 64-bit so a large TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT cannot wrap the product.
    const uint64_t bank_size_bytes =
        static_cast<uint64_t>(get_profiler_dram_bank_size_per_risc_bytes(env.get_rtoptions())) *
        hal.get_max_processors_per_core() * num_cores_per_dram_bank;
    const uint32_t profiler_size = hal.get_dev_size(HalDramMemAddrType::PROFILER);
    TT_FATAL(
        bank_size_bytes <= profiler_size,
        "Device profiler needs {} B per DRAM bank but only {} B are reserved; lower "
        "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT (currently {})",
        bank_size_bytes,
        profiler_size,
        env.get_rtoptions().get_profiler_program_support_count().value_or(0));

    const uint32_t num_dram_banks = soc_desc.get_num_dram_views();

    auto& profiler = profiler_state_manager->device_profiler_map.at(device_id);
    profiler.setLastFDReadAsNotDone();
    profiler.setProfileBufferBankSizeBytes(static_cast<uint32_t>(bank_size_bytes), num_dram_banks);

    std::vector<uint32_t> control_buffer(kernel_profiler::PROFILER_L1_CONTROL_VECTOR_SIZE, 0);
    // Quasar uses the L1-only path for now;
    if (hal.get_arch() != tt::ARCH::QUASAR) {
        control_buffer[kernel_profiler::DRAM_PROFILER_ADDRESS_DEFAULT] = hal.get_dev_addr(HalDramMemAddrType::PROFILER);
    }

    if (env.get_rtoptions().get_experimental_noc_debug_dump_enabled()) {
        // Split into two buffers. Assign the active DRAM buffer address to all control buffer indices.
        control_buffer[kernel_profiler::DRAM_PROFILER_ADDRESS_BR_ER_0] = hal.get_dev_addr(HalDramMemAddrType::PROFILER);
        control_buffer[kernel_profiler::DRAM_PROFILER_ADDRESS_NC_0] = hal.get_dev_addr(HalDramMemAddrType::PROFILER);
        control_buffer[kernel_profiler::DRAM_PROFILER_ADDRESS_T0_0] = hal.get_dev_addr(HalDramMemAddrType::PROFILER);
        control_buffer[kernel_profiler::DRAM_PROFILER_ADDRESS_T1_0] = hal.get_dev_addr(HalDramMemAddrType::PROFILER);
        control_buffer[kernel_profiler::DRAM_PROFILER_ADDRESS_T2_0] = hal.get_dev_addr(HalDramMemAddrType::PROFILER);
    }

    setControlBuffer(ctx, nullptr, device, control_buffer);

    if (env.get_rtoptions().get_profiler_noc_events_enabled()) {
        tt::tt_metal::dumpRoutingInfo(env, profiler.getNocTraceDataOutputDir());
        tt::tt_metal::dumpSocDescriptor(env.get_cluster(), device_id, profiler.getNocTraceDataOutputDir());
    }
#endif
}

bool areAllCoresDispatchCores(MetalContext& ctx, IDevice* device, const std::vector<CoreCoord>& virtual_cores) {
    const ChipId device_id = device->id();
    const uint8_t device_num_hw_cqs = device->num_hw_cqs();
    const auto& dispatch_core_config = ctx.get_dispatch_core_config();
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    const CoreType dispatch_core_type = resolve_dispatch_core_type(env, device_id, dispatch_core_config);
    std::vector<CoreCoord> dispatch_cores;
    for (const CoreCoord& core :
         tt::get_logical_dispatch_cores(env, device_id, device_num_hw_cqs, dispatch_core_config)) {
        const CoreCoord virtual_dispatch_core = device->virtual_core_from_logical_core(core, dispatch_core_type);
        dispatch_cores.push_back(virtual_dispatch_core);
    }

    for (const CoreCoord& core : virtual_cores) {
        if (std::find(dispatch_cores.begin(), dispatch_cores.end(), core) == dispatch_cores.end()) {
            return false;
        }
    }
    return true;
}

bool skipReadingDeviceProfilerResults(const llrt::RunTimeOptions& rtoptions, const ProfilerReadState state) {
    return !rtoptions.get_profiler_do_dispatch_cores() && state == ProfilerReadState::ONLY_DISPATCH_CORES;
}

bool onlyProfileDispatchCores(const llrt::RunTimeOptions& rtoptions, const ProfilerReadState state) {
    return rtoptions.get_profiler_do_dispatch_cores() && state == ProfilerReadState::ONLY_DISPATCH_CORES;
}

#if defined(TRACY_ENABLE)
// Shared implementation for reading device profiler results
static void ReadDeviceProfilerResultsImpl(
    MetalContext& ctx,
    distributed::MeshDevice* mesh_device,
    IDevice* device,
    const std::vector<CoreCoord>& virtual_cores,
    ProfilerReadState state,
    const std::optional<ProfilerOptionalMetadata>& metadata) {
    ZoneScoped;
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    auto profiler_it = profiler_state_manager->device_profiler_map.find(device->id());
    TT_ASSERT(profiler_it != profiler_state_manager->device_profiler_map.end());
    DeviceProfiler& profiler = profiler_it->second;

    if (skipReadingDeviceProfilerResults(env.get_rtoptions(), state)) {
        return;
    }

    if (onlyProfileDispatchCores(env.get_rtoptions(), state)) {
        TT_ASSERT(areAllCoresDispatchCores(ctx, device, virtual_cores));

        constexpr uint8_t maxLoopCount = 10;
        constexpr uint32_t loopDuration_us = 10000;

        const auto& hal = env.get_hal();
        for (const CoreCoord& core : virtual_cores) {
            bool is_core_done = false;

            const HalProgrammableCoreType core_type = tt::llrt::get_core_type(env, device->id(), core);

            DeviceAddr profiler_msg_addr = hal.get_dev_addr(core_type, HalL1MemAddrType::PROFILER);
            DeviceAddr control_vector_addr =
                profiler_msg_addr + hal.get_dev_msgs_factory(core_type).offset_of<dev_msgs::profiler_msg_t>(
                                        dev_msgs::profiler_msg_t::Field::control_vector);
            for (int i = 0; i < maxLoopCount; i++) {
                const std::vector<std::uint32_t> control_buffer = env.get_cluster().read_core(
                    device->id(), core, control_vector_addr, kernel_profiler::PROFILER_L1_CONTROL_BUFFER_SIZE);
                if (control_buffer[kernel_profiler::PROFILER_DONE] == 1) {
                    is_core_done = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(loopDuration_us));
            }
            if (!is_core_done) {
                std::string msg = fmt::format(
                    "Device profiling never finished on device {}, worker core {}, {}", device->id(), core.x, core.y);
                TracyMessageC(msg.c_str(), msg.size(), tracy::Color::Tomato3);
                log_warning(tt::LogMetal, "{}", msg);
            }
        }
    }

    TT_FATAL(!ctx.dprint_server(), "Debug print server is running, cannot read device profiler data");

    if (env.get_rtoptions().get_profiler_trace_only() || env.get_rtoptions().get_profiler_accumulate()) {
        // Accumulate mode keeps the un-pushed residual in L1 (only flushing to DRAM when the
        // buffer is nearly full), so the L1 buffers must be read alongside DRAM.
        profiler.readResults(
            mesh_device, device, virtual_cores, state, ProfilerDataBufferSource::DRAM_AND_L1, metadata);
    } else if (env.get_hal().get_arch() == tt::ARCH::QUASAR) {
        // Quasar uses the L1-only profiler path (no DRAM drain).
        profiler.readResults(mesh_device, device, virtual_cores, state, ProfilerDataBufferSource::L1, metadata);
    } else {
        profiler.readResults(mesh_device, device, virtual_cores, state, ProfilerDataBufferSource::DRAM, metadata);
    }
}
#endif

void ReadDeviceProfilerResults(
    MetalContext& ctx,
    distributed::MeshDevice* mesh_device,
    IDevice* device,
    const std::vector<CoreCoord>& virtual_cores,
    ProfilerReadState state,
    const std::optional<ProfilerOptionalMetadata>& metadata) {
#if defined(TRACY_ENABLE)
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (getDeviceDebugDumpEnabled(env)) {
        return;
    }

    ReadDeviceProfilerResultsImpl(ctx, mesh_device, device, virtual_cores, state, metadata);
#endif
}

void ReadDeviceProfilerResultsInternal(
    MetalContext& ctx,
    distributed::MeshDevice* mesh_device,
    IDevice* device,
    const std::vector<CoreCoord>& virtual_cores,
    ProfilerReadState state,
    const std::optional<ProfilerOptionalMetadata>& metadata,
    bool include_l1) {
    // Note: This function bypasses the getDeviceDebugDumpEnabled() check
    // It is intended only for use by ProfilerStateManager during cleanup
#if defined(TRACY_ENABLE)
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    auto profiler_it = profiler_state_manager->device_profiler_map.find(device->id());
    TT_ASSERT(profiler_it != profiler_state_manager->device_profiler_map.end());
    DeviceProfiler& profiler = profiler_it->second;

    TT_FATAL(!ctx.dprint_server(), "Debug print server is running, cannot read device profiler data");

    if (include_l1 || env.get_rtoptions().get_profiler_trace_only() || env.get_rtoptions().get_profiler_accumulate()) {
        profiler.readResults(
            mesh_device, device, virtual_cores, state, ProfilerDataBufferSource::DRAM_AND_L1, metadata);
    } else if (env.get_hal().get_arch() == tt::ARCH::QUASAR) {
        // Quasar uses the L1-only profiler path (no DRAM drain).
        profiler.readResults(mesh_device, device, virtual_cores, state, ProfilerDataBufferSource::L1, metadata);
    } else {
        profiler.readResults(mesh_device, device, virtual_cores, state, ProfilerDataBufferSource::DRAM, metadata);
    }
#endif
}

bool dumpDeviceProfilerDataMidRun(const llrt::RunTimeOptions& rtoptions, const ProfilerReadState state) {
    if (!rtoptions.get_profiler_mid_run_dump()) {
        return false;
    }

    TT_FATAL(
        rtoptions.get_profiler_mid_run_dump() && !rtoptions.get_profiler_trace_only(),
        "Cannot dump data mid-run if only profiling trace runs");

    TT_FATAL(
        rtoptions.get_profiler_mid_run_dump() && !rtoptions.get_profiler_do_dispatch_cores(),
        "Cannot dump data mid-run if profiling dispatch cores");

    return rtoptions.get_profiler_mid_run_dump() && state == ProfilerReadState::NORMAL;
}

bool getProgramsPerfDataMidRun(const llrt::RunTimeOptions& rtoptions) {
    return rtoptions.get_profiler_mid_run_dump() && rtoptions.get_profiler_cpp_post_process();
}

void ProcessDeviceProfilerResults(
    MetalContext& ctx,
    IDevice* device,
    const std::vector<CoreCoord>& virtual_cores,
    ProfilerReadState state,
    const std::optional<ProfilerOptionalMetadata>& metadata) {
#if defined(TRACY_ENABLE)
    ZoneScoped;

    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();

    auto profiler_it = profiler_state_manager->device_profiler_map.find(device->id());
    TT_ASSERT(profiler_it != profiler_state_manager->device_profiler_map.end());
    DeviceProfiler& profiler = profiler_it->second;

    if (skipReadingDeviceProfilerResults(env.get_rtoptions(), state)) {
        return;
    }

    if (env.get_rtoptions().get_profiler_trace_only() || env.get_rtoptions().get_profiler_accumulate()) {
        profiler.processResults(device, virtual_cores, state, ProfilerDataBufferSource::DRAM_AND_L1, metadata);
    } else if (env.get_hal().get_arch() == tt::ARCH::QUASAR) {
        // Quasar uses the L1-only profiler path (no DRAM drain).
        profiler.processResults(device, virtual_cores, state, ProfilerDataBufferSource::L1, metadata);
    } else {
        profiler.processResults(device, virtual_cores, state, ProfilerDataBufferSource::DRAM, metadata);
    }

    if (dumpDeviceProfilerDataMidRun(env.get_rtoptions(), state)) {
        profiler.dumpDeviceResults(/*is_mid_run_dump=*/true);
    }
#endif
}

std::vector<CoreCoord> getVirtualCoresForProfiling(
    MetalContext& ctx, const IDevice* device, const ProfilerReadState state) {
    std::vector<CoreCoord> virtual_cores;

    const ChipId device_id = device->id();
    const uint8_t device_num_hw_cqs = device->num_hw_cqs();
    const auto& dispatch_core_config = ctx.get_dispatch_core_config();
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();

    if (!onlyProfileDispatchCores(env.get_rtoptions(), state)) {
        for (const CoreCoord& core :
             tt::get_logical_compute_cores(env, device_id, device_num_hw_cqs, dispatch_core_config)) {
            const CoreCoord curr_core = device->worker_core_from_logical_core(core);
            virtual_cores.push_back(curr_core);
        }
        for (const CoreCoord& core : device->get_active_ethernet_cores(true)) {
            const CoreCoord curr_core = device->virtual_core_from_logical_core(core, CoreType::ETH);
            virtual_cores.push_back(curr_core);
        }
        // The idle ethernet firmware flushes its ERISC0 buffer like the active one, but its zones are only read
        // when TT_METAL_DEVICE_PROFILER_IDLE_ETH or the RISC-V counter capture asks for them, on Blackhole only.
        const bool read_idle_eth = env.get_rtoptions().get_profiler_do_idle_eth_cores() ||
                                   env.get_rtoptions().get_profiler_riscv_pmc_enabled();
        if (read_idle_eth && env.get_hal().get_arch() != tt::ARCH::BLACKHOLE) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                log_warning(
                    tt::LogMetal, "TT_METAL_DEVICE_PROFILER_IDLE_ETH reads idle ethernet cores on Blackhole only");
            }
        } else if (read_idle_eth) {
            for (const CoreCoord& core : device->get_inactive_ethernet_cores()) {
                const CoreCoord curr_core = device->virtual_core_from_logical_core(core, CoreType::ETH);
                virtual_cores.push_back(curr_core);
            }
        }
    }

    if (env.get_rtoptions().get_profiler_do_dispatch_cores()) {
        const CoreType dispatch_core_type =
            resolve_dispatch_core_type(env, device_id, dispatch_core_config);
        for (const CoreCoord& core :
             tt::get_logical_dispatch_cores(env, device_id, device_num_hw_cqs, dispatch_core_config)) {
            const CoreCoord curr_core = device->virtual_core_from_logical_core(core, dispatch_core_type);
            virtual_cores.push_back(curr_core);
        }
    }

    // A dispatch core type of ETH puts the idle ethernet cores in the dispatch pool too.
    std::vector<CoreCoord> unique_cores;
    for (const CoreCoord& core : virtual_cores) {
        if (std::find(unique_cores.begin(), unique_cores.end(), core) == unique_cores.end()) {
            unique_cores.push_back(core);
        }
    }
    return unique_cores;
}

void ReadDeviceProfilerResults(
    IDevice* device, ProfilerReadState state, const std::optional<ProfilerOptionalMetadata>& metadata) {
#if defined(TRACY_ENABLE)
    ZoneScoped;

    auto& ctx = MetalContext::instance(extract_context_id(device));
    auto& env = MetalEnvAccessor(ctx.get_env()).impl();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    // Manual reading of device profiler results is not supported when there is already another thread reading the
    // results
    if (getDeviceDebugDumpEnabled(env)) {
        return;
    }

    TT_ASSERT(device->is_initialized());

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();
    auto profiler_it = profiler_state_manager->device_profiler_map.find(device->id());
    TT_ASSERT(profiler_it != profiler_state_manager->device_profiler_map.end());
    DeviceProfiler& profiler = profiler_it->second;

    distributed::MeshDevice* mesh_device = nullptr;
    try {
        mesh_device = device->get_mesh_device().get();
    } catch (const std::exception&) {
        log_info(tt::LogMetal, "Device {} is not managed by MeshDevice", device->id());
    }
    if (useFastDispatch(ctx, mesh_device, device)) {
        if (profiler.isLastFDReadDone() && state == ProfilerReadState::LAST_FD_READ) {
            ZoneScopedN("Skipping! Last FD dispatch is done");
            return;
        }
        if (state == ProfilerReadState::LAST_FD_READ) {
            profiler.setLastFDReadAsDone();
        }
    }

    const std::vector<CoreCoord> virtual_cores = getVirtualCoresForProfiling(ctx, device, state);
    ReadDeviceProfilerResults(ctx, mesh_device, device, virtual_cores, state, metadata);
    ProcessDeviceProfilerResults(ctx, device, virtual_cores, state, metadata);
#endif
}

void SetDeviceProfilerDir(distributed::MeshDevice& mesh_device, const std::string& output_dir) {
#if defined(TRACY_ENABLE)
    if (!getDeviceProfilerState(mesh_device.impl().metal_env())) {
        return;
    }

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager =
        mesh_device.impl().metal_context().profiler_state_manager();
    if (profiler_state_manager) {
        for (const ChipId device_id : mesh_device.get_device_ids()) {
            auto profiler_it = profiler_state_manager->device_profiler_map.find(device_id);
            if (profiler_it != profiler_state_manager->device_profiler_map.end()) {
                profiler_it->second.setOutputDir(output_dir);
            }
        }
    }
#endif
}

void FreshProfilerDeviceLog(distributed::MeshDevice& mesh_device) {
#if defined(TRACY_ENABLE)
    if (!getDeviceProfilerState(mesh_device.impl().metal_env())) {
        return;
    }

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager =
        mesh_device.impl().metal_context().profiler_state_manager();
    if (profiler_state_manager) {
        for (const ChipId device_id : mesh_device.get_device_ids()) {
            auto profiler_it = profiler_state_manager->device_profiler_map.find(device_id);
            if (profiler_it != profiler_state_manager->device_profiler_map.end()) {
                profiler_it->second.freshDeviceLog();
            }
        }
    }
#endif
}

constexpr uint32_t DEVICE_ID_NUM_BITS = 10;
constexpr uint32_t DEVICE_OP_ID_NUM_BITS = 31;

// Given the base (host assigned id) for a program running on multiple devices, generate a unique per-device
// id by coalescing the physical_device id with the program id.
// For ops running on device, the MSB is 0. For host-fallback ops, the MSB is 1. This avoids aliasing.
uint32_t EncodePerDeviceProgramID(uint32_t base_program_id, uint32_t device_id, bool is_host_fallback_op) {
    return (is_host_fallback_op << DEVICE_OP_ID_NUM_BITS) | (base_program_id << DEVICE_ID_NUM_BITS) | device_id;
}

// Decode per device program ID to get encoded values (base program id, device id, and a flag indicating whether
// it's a host-fallback op).
DeviceProgramId DecodePerDeviceProgramID(uint32_t encoded_device_program_id) {
    DeviceProgramId device_program_id;
    device_program_id.device_id = encoded_device_program_id & ((1 << DEVICE_ID_NUM_BITS) - 1);
    device_program_id.base_program_id =
        (encoded_device_program_id & ((uint32_t)(1 << DEVICE_OP_ID_NUM_BITS) - 1)) >> DEVICE_ID_NUM_BITS;
    device_program_id.is_host_fallback_op = encoded_device_program_id >> DEVICE_OP_ID_NUM_BITS;
    return device_program_id;
}

}  // namespace detail

void ReadMeshDeviceProfilerResults(
    distributed::MeshDevice& mesh_device,
    ProfilerReadState state,
    const std::optional<ProfilerOptionalMetadata>& metadata) {
#if defined(TRACY_ENABLE)
    ZoneScoped;
    auto& ctx = mesh_device.impl().metal_context();
    auto& env = mesh_device.impl().metal_env();
    if (!getDeviceProfilerState(env)) {
        return;
    }

    TT_ASSERT(mesh_device.is_initialized());

    const std::unique_ptr<ProfilerStateManager>& profiler_state_manager = ctx.profiler_state_manager();

    if (useFastDispatch(ctx, &mesh_device, &mesh_device)) {
        for (auto device_id : mesh_device.get_device_ids()) {
            auto profiler_it = profiler_state_manager->device_profiler_map.find(device_id);
            TT_ASSERT(profiler_it != profiler_state_manager->device_profiler_map.end());
            DeviceProfiler& profiler = profiler_it->second;

            if (profiler.isLastFDReadDone() && state == ProfilerReadState::LAST_FD_READ) {
                ZoneScopedN("Skipping! Last FD dispatch is done");
                return;
            }
            if (state == ProfilerReadState::LAST_FD_READ) {
                profiler.setLastFDReadAsDone();
            }
        }
    }

    for (uint8_t cq_id = 0; cq_id < mesh_device.num_hw_cqs(); ++cq_id) {
        mesh_device.mesh_command_queue(cq_id).finish();
    }

    // At this point the kernels are done executing
    // Manual reading of device profiler results is not supported when there is already another thread reading the
    // results. Signal the debug dump thread to do a read instead.
    if (getDeviceDebugDumpEnabled(env)) {
        if (auto& profiler_state_manager = ctx.profiler_state_manager()) {
            profiler_state_manager->signal_debug_dump_read();
        }
        if (auto& noc_debug_state = ctx.noc_debug_state()) {
            noc_debug_state->process_accumulated_events_all_chips();
            noc_debug_state->finish_cores();
            if (state != ProfilerReadState::LAST_FD_READ) {
                // User-initiated read: print the full aggregated summary.
                noc_debug_state->print_aggregated_errors();
            } else {
                // Device close / final read: no full summary.
                noc_debug_state->report_new_issues();
            }
        }
        return;
    }

    for (auto* device : mesh_device.impl().get_devices()) {
        const std::vector<CoreCoord> virtual_cores = detail::getVirtualCoresForProfiling(ctx, device, state);
        detail::ReadDeviceProfilerResults(ctx, &mesh_device, device, virtual_cores, state, metadata);
    }

    for (auto* device : mesh_device.impl().get_devices()) {
        mesh_device.enqueue_to_thread_pool([&ctx, device, state, &metadata]() {
            const std::vector<CoreCoord> virtual_cores = detail::getVirtualCoresForProfiling(ctx, device, state);
            detail::ProcessDeviceProfilerResults(ctx, device, virtual_cores, state, metadata);
        });
    }

    mesh_device.wait_for_thread_pool();
#endif
}

namespace experimental {

namespace {

constexpr std::string_view DEVICE_KERNEL_DURATION_KEY = "DEVICE KERNEL DURATION [ns]";

experimental::KernelDurationSummary summarize_kernel_duration_for_program_set(
    const std::set<experimental::ProgramAnalysisData>& perf_data,
    uint64_t histogram_min_ns,
    uint64_t histogram_max_ns,
    uint32_t histogram_buckets) {
    experimental::KernelDurationSummary summary;

    std::vector<uint64_t> kernel_durations_ns;
    kernel_durations_ns.reserve(perf_data.size());

    for (const auto& program : perf_data) {
        auto it = program.program_analyses_results.find(std::string(DEVICE_KERNEL_DURATION_KEY));
        if (it == program.program_analyses_results.end()) {
            continue;
        }
        const uint64_t duration_ns = it->second.duration;
        if (duration_ns == 0) {
            continue;
        }
        kernel_durations_ns.push_back(duration_ns);
    }

    if (!kernel_durations_ns.empty()) {
        summary.count = kernel_durations_ns.size();
        const auto [min_it, max_it] = std::minmax_element(kernel_durations_ns.begin(), kernel_durations_ns.end());
        summary.min_ns = *min_it;
        summary.max_ns = *max_it;

        long double sum = 0.0L;
        for (uint64_t v : kernel_durations_ns) {
            sum += static_cast<long double>(v);
        }
        summary.avg_ns = static_cast<double>(sum / static_cast<long double>(summary.count));
    }

    // Histogram range:
    // - By default (histogram_min_ns == 0 and histogram_max_ns == 0), span the observed [min..max].
    // - If data is empty, use a conservative fallback.
    constexpr uint64_t FALLBACK_MIN_NS = 100;
    constexpr uint64_t FALLBACK_MAX_NS = 10'000'000;  // 10ms
    uint64_t hist_min = histogram_min_ns;
    uint64_t hist_max = histogram_max_ns;

    if (hist_min == 0 && hist_max == 0) {
        if (summary.count > 0) {
            hist_min = summary.min_ns;
            hist_max = summary.max_ns;
        } else {
            hist_min = FALLBACK_MIN_NS;
            hist_max = FALLBACK_MAX_NS;
        }
    } else {
        if (hist_min == 0) {
            hist_min = summary.count > 0 ? summary.min_ns : FALLBACK_MIN_NS;
        }
        if (hist_max == 0) {
            hist_max = summary.count > 0 ? summary.max_ns : FALLBACK_MAX_NS;
        }
    }
    hist_max = std::max(hist_max, hist_min);

    summary.histogram =
        tt::tt_metal::detail::make_quantized_histogram_ns(kernel_durations_ns, hist_min, hist_max, histogram_buckets);

    return summary;
}

}  // namespace

std::map<ChipId, std::set<ProgramAnalysisData>> GetLatestProgramsPerfData() {
    std::map<ChipId, std::set<ProgramAnalysisData>> latest_programs_perf_data;
#if defined(TRACY_ENABLE)
    ZoneScoped;

    ProfilerRegistry::instance().with_sole_attached([&](const ProfilerStateManager* profiler_state_manager) {
        if (profiler_state_manager == nullptr) {
            log_warning(
                tt::LogMetal,
                "No device is being profiled. Either enable profiling or open the device before calling this API.");
            return;
        }
        if (!detail::getProgramsPerfDataMidRun(profiler_state_manager->env_.get_rtoptions())) {
            return;
        }

        for (const auto& [device_id, device_programs_perf_analyses] :
             profiler_state_manager->device_programs_perf_analyses_map) {
            if (device_programs_perf_analyses.empty()) {
                latest_programs_perf_data[device_id] = {};
            } else {
                latest_programs_perf_data[device_id] = device_programs_perf_analyses.back();
            }
        }
    });

#endif
    return latest_programs_perf_data;
}

std::map<ChipId, std::set<ProgramAnalysisData>> GetAllProgramsPerfData() {
    std::map<ChipId, std::set<ProgramAnalysisData>> all_programs_perf_data;
#if defined(TRACY_ENABLE)
    ZoneScoped;

    ProfilerRegistry::instance().with_sole_attached([&](const ProfilerStateManager* profiler_state_manager) {
        if (profiler_state_manager == nullptr) {
            log_warning(
                tt::LogMetal,
                "No device is being profiled. Either enable profiling or open the device before calling this API.");
            return;
        }
        if (!detail::getProgramsPerfDataMidRun(profiler_state_manager->env_.get_rtoptions())) {
            return;
        }

        for (const auto& [device_id, device_programs_perf_analyses] :
             profiler_state_manager->device_programs_perf_analyses_map) {
            std::set<ProgramAnalysisData>& device_all_programs_perf_data = all_programs_perf_data[device_id];
            for (const auto& programs_perf_analysis : device_programs_perf_analyses) {
                device_all_programs_perf_data.insert(programs_perf_analysis.begin(), programs_perf_analysis.end());
            }
        }
    });

#endif
    return all_programs_perf_data;
}

std::map<ChipId, KernelDurationSummary> GetLatestKernelDurationSummary(
    uint64_t histogram_min_ns, uint64_t histogram_max_ns, uint32_t histogram_buckets) {
    std::map<ChipId, KernelDurationSummary> summaries;
    const auto perf_data = GetLatestProgramsPerfData();
    for (const auto& [chip_id, program_set] : perf_data) {
        summaries[chip_id] = summarize_kernel_duration_for_program_set(
            program_set, histogram_min_ns, histogram_max_ns, histogram_buckets);
    }
    return summaries;
}

std::map<ChipId, KernelDurationSummary> GetAllKernelDurationSummary(
    uint64_t histogram_min_ns, uint64_t histogram_max_ns, uint32_t histogram_buckets) {
    std::map<ChipId, KernelDurationSummary> summaries;
    const auto perf_data = GetAllProgramsPerfData();
    for (const auto& [chip_id, program_set] : perf_data) {
        summaries[chip_id] = summarize_kernel_duration_for_program_set(
            program_set, histogram_min_ns, histogram_max_ns, histogram_buckets);
    }
    return summaries;
}

}  // namespace experimental

void LaunchIntervalBasedProfilerReadThread(MetalContext& ctx, const std::vector<IDevice*>& active_devices) {
#if defined(TRACY_ENABLE)
    std::unordered_map<ChipId, std::vector<CoreCoord>> virtual_cores_map;
    for (IDevice* device : active_devices) {
        virtual_cores_map[device->id()] = detail::getVirtualCoresForProfiling(ctx, device, ProfilerReadState::NORMAL);
    }

    ctx.profiler_state_manager()->start_debug_dump_thread(active_devices, virtual_cores_map);
#endif
}

}  // namespace tt::tt_metal

#if !defined(TRACY_ENABLE) && defined(__clang__)
#pragma clang diagnostic pop
#endif

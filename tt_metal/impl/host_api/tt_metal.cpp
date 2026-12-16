// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/mesh/allocator.hpp>
#include "impl/allocator/allocator.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>
#include <cstdint>
#include "context/context_types.hpp"
#include "context/metal_env_accessor.hpp"
#include "device/device_manager.hpp"
#include "impl/dispatch/host_device_transfer.hpp"
#include "host_api/helpers.hpp"
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include "impl/buffers/global_semaphore_impl.hpp"
#include "impl/program/legacy_host_api.hpp"
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/utils/runtime_config.hpp>
#include <enchantum/enchantum.hpp>
#include <memory>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string_view>
#include <utility>
#include <type_traits>
#include <variant>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "impl/buffers/circular_buffer_config.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-umd-workload/cluster.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <filesystem>
#include "context/metal_context.hpp"
#include "kernels/kernel.hpp"
#include "dispatch/dispatch_settings.hpp"
#include "device/device_impl.hpp"
#include "distributed/mesh_device_impl.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/kernels/kernel_types.hpp"
#include <fmt/format.h>
#include "llrt.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include "program/dispatch.hpp"
#include "program/program_impl.hpp"
#include "program/slow_dispatch.hpp"
#include "impl/dataflow_buffer/cross_node_dfb.hpp"
#include "impl/profiler/host_capture.hpp"
#include "impl/buffers/semaphore.hpp"
#include "tracy/Tracy.hpp"
#include <tt-umd/types/xy_pair.hpp>
#include <tt_stl/enum.hpp>
#include <tt-metalium/observability/capture_hooks.hpp>
#include <tt_stl/overloaded.hpp>
#include "get_platform_architecture.hpp"
#include "common/tt_backend_api_types.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "impl/buffers/circular_buffer.hpp"
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include "impl/internal/service/service_core_manager.hpp"

#ifdef TT_METAL_USE_EMULE
#include "emulated_program_runner.hpp"
#endif
#include "impl/emulation/host_sanitizers.hpp"
#include "impl/emulation/emule_live_ranges.hpp"

namespace tt::tt_metal {
struct TraceDescriptor;

namespace {

struct DataMovementConfigStatus {
    bool riscv0_in_use;
    bool riscv1_in_use;
    bool noc0_in_use;
    bool noc1_in_use;
};

DataMovementConfigStatus CheckDataMovementConfig(
    const HalProgrammableCoreType& programmable_core, Program& program, const CoreRangeSet& core_ranges) {
    DataMovementConfigStatus data_movement_config_status{
        .riscv0_in_use = false, .riscv1_in_use = false, .noc0_in_use = false, .noc1_in_use = false};

    auto set_global_and_local_noc_usage =
        [&](const std::shared_ptr<Kernel>& kernel, bool& local_noc0_usage, bool& local_noc1_usage) {
            int noc_value;
            switch (programmable_core) {
                case HalProgrammableCoreType::TENSIX:
                    noc_value = enchantum::to_underlying(std::get<DataMovementConfig>(kernel->config()).noc);
                    break;
                case HalProgrammableCoreType::ACTIVE_ETH:
                case HalProgrammableCoreType::IDLE_ETH:
                    noc_value = enchantum::to_underlying(std::get<EthernetConfig>(kernel->config()).noc);
                    break;
                default:
                    TT_THROW(
                        "Checking NoC and DataMovementProcessor is unsupported for programmable core {}",
                        enchantum::to_string(programmable_core));
            }
            local_noc0_usage = noc_value == 0;
            local_noc1_usage = noc_value == 1;
            data_movement_config_status.noc0_in_use = local_noc0_usage;
            data_movement_config_status.noc1_in_use = local_noc1_usage;
        };

    const auto& hal = MetalContext::instance(program.impl().get_context_id()).hal();
    for (const auto& core_range : core_ranges.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                const KernelGroup* kernel_group = program.impl().kernels_on_core(
                    CoreCoord(x, y), hal.get_programmable_core_type_index(programmable_core));
                if (kernel_group != nullptr) {
                    bool local_noc0_in_use = false;
                    bool local_noc1_in_use = false;
                    bool has_dm0 = false;
                    bool has_dm1 = false;
                    for (auto kernel_id : kernel_group->kernel_ids) {
                        const auto kernel = program.impl().get_kernel(kernel_id);
                        if (kernel->get_kernel_processor_class() == HalProcessorClassType::DM) {
                            switch (kernel->get_kernel_processor_type(0)) {
                                case 0:
                                    has_dm0 = true;
                                    data_movement_config_status.riscv0_in_use = true;
                                    set_global_and_local_noc_usage(kernel, local_noc0_in_use, local_noc1_in_use);
                                    break;
                                case 1:
                                    has_dm1 = true;
                                    data_movement_config_status.riscv1_in_use = true;
                                    set_global_and_local_noc_usage(kernel, local_noc0_in_use, local_noc1_in_use);
                                    break;
                                default: TT_THROW("Unknown DataMovementProcessor type"); break;
                            }
                        }
                    }
                    if (has_dm0 and has_dm1) {
                        TT_FATAL(
                            local_noc0_in_use and local_noc1_in_use,
                            "Illegal NOC usage: data movement kernels on logical core {} cannot use the same NOC, "
                            "doing so results in hangs!",
                            CoreCoord(x, y).str());
                    }
                }
            }
        }
    }

    return data_movement_config_status;
}

void ValidateLegacyRuntimeArgsAPI(const Program& program, std::string_view api_name) {
    TT_FATAL(
        !program.impl().has_metal2_registry(),
        "{} cannot be used with a Program created from a Metal 2.0 ProgramSpec. "
        "Use Program::set_program_run_args or Program::update_program_run_args instead.",
        api_name);
}

inline void SetRuntimeArgsImpl(
    const Program& program, KernelHandle kernel_id, const CoreCoord& c, ttsl::Span<const uint32_t> runtime_args) {
    if (!runtime_args.empty()) {
        program.impl().get_kernel(kernel_id)->set_runtime_args(c, runtime_args);
    }
}

inline void SetRuntimeArgsImpl(
    const Program& program,
    KernelHandle kernel_id,
    const CoreRange& core_range,
    ttsl::Span<const uint32_t> runtime_args) {
    if (!runtime_args.empty()) {
        auto kernel = program.impl().get_kernel(kernel_id);
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; ++x) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; ++y) {
                kernel->set_runtime_args(CoreCoord(x, y), runtime_args);
            }
        }
    }
}

inline void SetRuntimeArgsImpl(
    const Program& program,
    KernelHandle kernel_id,
    const CoreRangeSet& core_range_set,
    ttsl::Span<const uint32_t> runtime_args) {
    if (!runtime_args.empty()) {
        auto kernel = program.impl().get_kernel(kernel_id);
        for (const auto& core_range : core_range_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; ++x) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; ++y) {
                    kernel->set_runtime_args(CoreCoord(x, y), runtime_args);
                }
            }
        }
    }
}

}  // namespace

namespace detail {

bool WriteToDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    std::span<const std::uint8_t> host_buffer,
    CoreType core_type) {
    ZoneScoped;
    if constexpr (emule::kEmuleAsanBuild) {
        if (emule::emule_asan_enabled()) {
            emule::LiveL1HostPokeRanges::add(
                device->id(), address, address + static_cast<uint32_t>(host_buffer.size()));
        }
    }
    auto worker_core = device->virtual_core_from_logical_core(logical_core, core_type);
    const MetalContext& metal_ctx = MetalContext::instance(extract_context_id(device));
    metal_ctx.get_cluster().write_core(device->id(), worker_core, host_buffer, address);
    return true;
}

bool WriteToDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    std::vector<uint32_t>& host_buffer,
    CoreType core_type) {
    return WriteToDeviceL1(
        device,
        logical_core,
        address,
        std::span(reinterpret_cast<const std::uint8_t*>(host_buffer.data()), host_buffer.size() * sizeof(uint32_t)),
        core_type);
}

bool ReadFromDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    std::span<uint8_t> host_buffer,
    CoreType core_type) {
    if constexpr (emule::kEmuleAsanBuild) {
        if (emule::emule_asan_enabled()) {
            emule::LiveL1HostPokeRanges::add(
                device->id(), address, address + static_cast<uint32_t>(host_buffer.size()));
        }
    }
    const MetalContext& metal_ctx = MetalContext::instance(extract_context_id(device));
    metal_ctx.get_cluster().l1_barrier(device->id());
    auto virtual_core = device->virtual_core_from_logical_core(logical_core, core_type);
    metal_ctx.get_cluster().read_core(
        host_buffer.data(), host_buffer.size(), tt_cxy_pair(device->id(), virtual_core), address);
    return true;
}

bool ReadFromDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    uint32_t size,
    std::vector<uint32_t>& host_buffer,
    CoreType core_type) {
    if constexpr (emule::kEmuleAsanBuild) {
        if (emule::emule_asan_enabled()) {
            emule::LiveL1HostPokeRanges::add(device->id(), address, address + size);
        }
    }
    const MetalContext& metal_ctx = MetalContext::instance(extract_context_id(device));
    metal_ctx.get_cluster().l1_barrier(device->id());
    auto virtual_core = device->virtual_core_from_logical_core(logical_core, core_type);
    host_buffer = metal_ctx.get_cluster().read_core(device->id(), virtual_core, address, size);
    return true;
}

std::string get_platform_architecture_name() { return tt::get_string_lowercase(get_platform_architecture({})); }

}  // namespace detail

namespace slow_dispatch {

bool StageCompiledProgram(Device* device, Program& program) {
    ZoneScoped;

    auto device_id = device->id();
    MetalContext& metal_ctx = MetalContext::instance(extract_context_id(device));

#ifdef TT_METAL_USE_EMULE
    if (metal_ctx.get_cluster().get_target_device_type() == tt::TargetDevice::Emule &&
        !metal_ctx.get_cluster().runs_dispatch_firmware()) {
        // Emule lazily JIT-compiles inside execute_program_emulated, so is_finalized()/is_compiled()
        // are never set — skip both asserts (HW-only) and run synchronously, mirroring LaunchProgram.
        // Configure before writing runtime args: ConfigureDeviceWithProgram allocates the ephemeral
        // scratchpad buffers whose addresses are passed as common runtime args, so the write must see
        // them (matches LaunchProgram and the non-emule path below).
        ConfigureDeviceWithProgram(*device, program, /*force_slow_dispatch=*/false);
        WriteRuntimeArgsToDevice(*device, program, /*force_slow_dispatch=*/false);
        emule::execute_program_emulated(device, program);
        return false;
    }
#endif

    // Verify program was prepared by prior LaunchProgram call
    TT_FATAL(
        program.impl().is_finalized(),
        "Program must be finalized before calling DispatchCompiledProgram (target device {}). "
        "Call LaunchProgram on another device first.",
        device_id);

    TT_FATAL(
        program.impl().is_compiled(),
        "Program must be compiled on at least one device before calling DispatchCompiledProgram (target device "
        "{}). "
        "Call LaunchProgram on another device first.",
        device_id);

    std::vector<std::vector<CoreCoord>> logical_cores_used_in_program = program.impl().logical_cores();
    TT_FATAL(
        !logical_cores_used_in_program.empty(),
        "Program has no logical cores to dispatch to device {}. Ensure the program has kernels.",
        device_id);

    // First configure (allocate buffers + write configs/binaries), then write runtime args.
    // This allows us to allocate ephemeral scratchpad buffers, and pass their locations as implicit CRTAs.
    ConfigureDeviceWithProgram(*device, program, /*force_slow_dispatch=*/false);
    WriteRuntimeArgsToDevice(*device, program, /*force_slow_dispatch=*/false);

    metal_ctx.get_cluster().dram_barrier(device_id);
    metal_ctx.get_cluster().l1_barrier(device_id);
    return true;
}

void SendCompiledProgramGo(Device* device, Program& program) {
    MetalContext& metal_ctx = MetalContext::instance(extract_context_id(device));
    std::vector<std::vector<CoreCoord>> logical_cores_used_in_program = program.impl().logical_cores();
    const auto& hal = metal_ctx.hal();
    for (uint32_t programmable_core_type_index = 0; programmable_core_type_index < logical_cores_used_in_program.size();
         programmable_core_type_index++) {
        CoreType core_type = hal.get_core_type(programmable_core_type_index);
        HalProgrammableCoreType programmable_core_type = hal.get_programmable_core_type(programmable_core_type_index);
        for (const auto& logical_core : logical_cores_used_in_program[programmable_core_type_index]) {
            auto* kg = program.impl().kernels_on_core(logical_core, programmable_core_type_index);

            // Use a thread-local copy of launch_msg to avoid racing on the shared KernelGroup state
            dev_msgs::launch_msg_t local_launch_msg = kg->launch_msg;
            local_launch_msg.view().kernel_config().host_assigned_id() = program.get_runtime_id();

            auto physical_core = device->virtual_core_from_logical_core(logical_core, core_type);
            slow_dispatch::WriteLaunchMsgToCore(
                *device,
                physical_core,
                local_launch_msg.view(),
                kg->go_msg.view(),
                hal.get_dev_addr(programmable_core_type, HalL1MemAddrType::LAUNCH));
        }
    }
}

void DispatchCompiledProgram(Device* device, Program& program) {
    if (!StageCompiledProgram(device, program)) {
        return;
    }
    host_capture::begin_program(MetalContext::instance(extract_context_id(device)), *device, program);
    SendCompiledProgramGo(device, program);
}

}  // namespace slow_dispatch

namespace detail {

void ReleaseOwnership() {
    MetalContext::destroy_all_instances();
}

void print_page(
    uint32_t dev_page_id,
    CoreCoord core,
    uint32_t host_page_id,
    CoreCoord noc_coordinates,
    uint32_t l1_address,
    uint32_t bank_id,
    const std::vector<uint32_t>& page) {
    std::cout << "dev_page_index " << dev_page_id << " on core " << core.str() << std::endl;
    std::cout << "host_page_index " << host_page_id << std::endl;
    std::cout << "noc coordinates " << noc_coordinates.str() << std::endl;
    std::cout << "l1_address " << l1_address << std::endl;
    std::cout << "bank id " << bank_id << std::endl;

    std::cout << "0x";
    for (auto entry : page) {
        std::cout << std::hex << entry << std::dec;
    }
    std::cout << std::dec << std::endl;
}

void ReadShard(Buffer& buffer, uint8_t* host_buffer, const uint32_t& core_id) {
    slow_dispatch::ReadShard(buffer, host_buffer, core_id);
}

}  // namespace detail

size_t GetNumAvailableDevices() { return MetalContext::instance().get_cluster().number_of_user_devices(); }

size_t GetNumPCIeDevices() { return MetalContext::instance().get_cluster().number_of_pci_devices(); }

ChipId GetPCIeDeviceID(ChipId device_id) {
    return MetalContext::instance().get_cluster().get_associated_mmio_device(device_id);
}

ClusterType GetClusterType() { return MetalContext::instance().get_cluster().get_cluster_type(); }

std::string SerializeClusterDescriptor() {
    // Serialize the descriptor the cluster already holds. The cluster makes the
    // mock-vs-real (emule) decision once when it builds the descriptor at init
    // (see tt_cluster.cpp, gated on rtoptions.has_mock_cluster_desc()), so this layer
    // must not re-create it: a fresh real-UMD create here would open the physical
    // card and bypass the emulator. Assumes the cluster is initialized (this API's
    // only caller, ttnn serialize_cluster_descriptor, runs in an active session).
    return MetalContext::instance().get_cluster().get_cluster_desc()->serialize_to_file().string();
}

// This function is used to set a default root directory for the tt_metal library.
void SetRootDir(const std::string& root_dir) { tt::llrt::RunTimeOptions::set_root_dir(root_dir); }

Program CreateProgram(distributed::MeshDevice& mesh_device) {
    return Program(std::make_shared<detail::ProgramImpl>(mesh_device.impl().get_context_id()));
}

KernelHandle CreateDataMovementKernel(
    Program& program,
    const KernelSource& kernel_src,
    const CoreRangeSet& core_range_set,
    const DataMovementConfig& config) {
    const DataMovementConfigStatus& data_movement_config_status =
        CheckDataMovementConfig(HalProgrammableCoreType::TENSIX, program, core_range_set);
    const bool are_both_riscv_in_use =
        data_movement_config_status.riscv0_in_use && data_movement_config_status.riscv1_in_use;
    const bool are_both_noc_in_use = data_movement_config_status.noc0_in_use && data_movement_config_status.noc1_in_use;

    std::string kernel_name;
    if (kernel_src.source_type_ == KernelSource::FILE_PATH) {
        kernel_name = kernel_src.source_;
    } else {
        TT_FATAL(kernel_src.source_type_ == KernelSource::SOURCE_CODE, "Unsupported kernel source type!");
        kernel_name = "kernel";
    }

    TT_FATAL(
        !(are_both_riscv_in_use),
        "DataMovementKernel creation failure: Cannot create data movement kernel for {} across specified "
        "cores because both data movement processors are in use!",
        kernel_name);
    TT_FATAL(
        !(are_both_noc_in_use),
        "DataMovementKernel creation failure: Cannot create data movement kernels for {} across specified "
        "cores because both NOCs are in use!",
        kernel_name);

    TT_FATAL(
        config.processor == DataMovementProcessor::RISCV_0 || config.processor == DataMovementProcessor::RISCV_1,
        "DataMovementKernel creation failure: Data movement kernels can only be created on DM0 or DM1 processors.");

    const ContextId context_id = program.impl().get_context_id();
    std::shared_ptr<Kernel> kernel =
        std::make_shared<DataMovementKernel>(context_id, kernel_src, core_range_set, config);

    // Inject all fabric-related defines (routing mode, UDM mode, dynamic header sizes, etc.)
    const auto fabric_defines = MetalContext::instance(context_id).get_control_plane().get_fabric_kernel_defines();
    if (!fabric_defines.empty()) {
        kernel->add_defines(fabric_defines);
    }

    return program.impl().add_kernel(kernel, HalProgrammableCoreType::TENSIX);
}

KernelHandle CreateComputeKernel(
    Program& program, const KernelSource& kernel_src, const CoreRangeSet& core_range_set, const ComputeConfig& config) {
    std::shared_ptr<Kernel> kernel =
        std::make_shared<ComputeKernel>(program.impl().get_context_id(), kernel_src, core_range_set, config);
    return program.impl().add_kernel(kernel, HalProgrammableCoreType::TENSIX);
}

KernelHandle CreateEthernetKernel(
    Program& program,
    const KernelSource& kernel_src,
    const CoreRangeSet& core_range_set,
    const EthernetConfig& config) {
    HalProgrammableCoreType eth_core_type =
        config.eth_mode == Eth::IDLE ? HalProgrammableCoreType::IDLE_ETH : HalProgrammableCoreType::ACTIVE_ETH;
    const DataMovementConfigStatus& data_movement_config_status =
        CheckDataMovementConfig(eth_core_type, program, core_range_set);
    const bool are_both_riscv_in_use =
        data_movement_config_status.riscv0_in_use && data_movement_config_status.riscv1_in_use;
    const bool are_both_noc_in_use = data_movement_config_status.noc0_in_use && data_movement_config_status.noc1_in_use;

    TT_FATAL(
        config.processor == DataMovementProcessor::RISCV_0 || config.processor == DataMovementProcessor::RISCV_1,
        "EthernetKernel creation failure: Ethernet kernels can only be created on DM0 or DM1 processors.");

    const ContextId context_id = program.impl().get_context_id();
    auto& metal_context = MetalContext::instance(context_id);
    std::shared_ptr<Kernel> kernel = std::make_shared<EthernetKernel>(context_id, kernel_src, core_range_set, config);

    // Inject all fabric-related defines (routing mode, UDM mode, dynamic header sizes, etc.)
    const auto fabric_defines = metal_context.get_control_plane().get_fabric_kernel_defines();
    if (!fabric_defines.empty()) {
        kernel->add_defines(fabric_defines);
    }

    // Disable watcher on ethernet cores if requested
    const auto& rt_options = metal_context.rtoptions();
    if (rt_options.watcher_eth_disabled()) {
        kernel->add_defines({{"FORCE_WATCHER_OFF", "1"}});
    }

    TT_FATAL(
        ttsl::as_underlying_type<DataMovementProcessor>(config.processor) <
            metal_context.hal().get_num_risc_processors(eth_core_type),
        "EthernetKernel creation failure: {} kernel cannot target processor {} because Ethernet core only has {} "
        "processors. "
        "Update DataMovementProcessor in the config.",
        kernel->name(),
        enchantum::to_string(config.processor),
        metal_context.hal().get_num_risc_processors(eth_core_type));
    TT_FATAL(
        !(are_both_riscv_in_use),
        "EthernetKernel creation failure: Cannot create data movement kernel for {} across specified "
        "cores because both data movement processors are in use!",
        kernel->name());
    TT_FATAL(
        !(are_both_noc_in_use),
        "EthernetKernel creation failure: Cannot create data movement kernels for {} across specified "
        "cores because both NOCs are in use!",
        kernel->name());

    //
    // Valid configurations for Blackhole ERISC
    //
    // |                | Valid NOC Configuration     |                             |
    // |----------------|-----------------------------|-----------------------------|
    // | **ERISC Mode** | **Physical ERISC0**         | **Physical ERISC1**         |
    // | Single         | Not enabled for dispatch    | Dedicated NOC1              |
    // | Dual           | Dedicated NOC0, Dynamic NOC | Dedicated NOC1, Dynamic NOC |
    //
    if (!metal_context.hal().get_eth_fw_is_cooperative() && config.eth_mode != Eth::IDLE &&
        config.noc_mode != NOC_MODE::DM_DYNAMIC_NOC) {
        bool is_dual_erisc_mode = metal_context.rtoptions().get_enable_2_erisc_mode();
        bool is_erisc0 = (config.processor == DataMovementProcessor::RISCV_0);
        bool is_erisc1 = (config.processor == DataMovementProcessor::RISCV_1);

        if (is_dual_erisc_mode) {
            // Dual ERISC mode: ERISC0 uses NOC0, ERISC1 uses NOC1 (when in dedicated mode)
            if (is_erisc0) {
                TT_FATAL(
                    config.noc == NOC::NOC_0,
                    "EthernetKernel creation failure: In dual ERISC mode, ERISC0 in dedicated mode must use NOC0. "
                    "Kernel: {}, Current NOC: {}, Required NOC: NOC_0. Use Dynamic NOC mode for flexible routing.",
                    kernel->name(),
                    config.noc);
            } else if (is_erisc1) {
                TT_FATAL(
                    config.noc == NOC::NOC_1,
                    "EthernetKernel creation failure: In dual ERISC mode, ERISC1 in dedicated mode must use NOC1. "
                    "Kernel: {}, Current NOC: {}, Required NOC: NOC_1. Use Dynamic NOC mode for flexible routing.",
                    kernel->name(),
                    config.noc);
            }
        } else {
            // ERISC1 must use NOC1 in dedicated mode
            TT_FATAL(
                config.noc == NOC::NOC_1,
                "EthernetKernel creation failure: In single ERISC mode, ERISC0 must use NOC1. "
                "Kernel: {}, Current NOC: {}, Required NOC: NOC_1.",
                kernel->name(),
                config.noc);
        }
    }

    // Dynamic noc is not supported on single erisc mode
    if (!metal_context.hal().get_eth_fw_is_cooperative() && !metal_context.rtoptions().get_enable_2_erisc_mode()) {
        TT_FATAL(
            config.noc_mode == NOC_MODE::DM_DEDICATED_NOC,
            "EthernetKernel creation failure: Dynamic NOC is not supported on single ERISC mode. "
            "Kernel: {}, Current NOC Mode: {}, Required NOC Mode: DM_DEDICATED_NOC.",
            kernel->name(),
            config.noc_mode);
    }

    if (metal_context.hal().get_eth_fw_is_cooperative()) {
        // Dynamic NOC is not supported with this configuration
        TT_FATAL(
            config.noc_mode != NOC_MODE::DM_DYNAMIC_NOC,
            "EthernetKernel creation failure: Cannot create data movement kernels for {} across specified "
            "cores because NOC Mode {} is not supported on this platform",
            kernel->name(),
            config.noc_mode);
    }
    return program.impl().add_kernel(kernel, eth_core_type);
}

void ValidateKernelConfigDefines(const std::map<std::string, std::string>& defines) {
    for (const auto& [key, value] : defines) {
        if (value.find('\0') != std::string::npos) {
            throw std::invalid_argument("Define value for key '" + key + "' contains null character");
        }
    }
}

KernelHandle CreateKernel(
    Program& program,
    const std::string& file_name,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const std::variant<DataMovementConfig, ComputeConfig>& config) {
    std::visit([](const auto& cfg) { ValidateKernelConfigDefines(cfg.defines); }, config);

    CoreRangeSet core_ranges = detail::GetCoreRangeSet(core_spec);
    KernelSource kernel_src = KernelSource::from_path(program.impl().get_context_id(), file_name);
    KernelHandle kernel = std::visit(
        [&](const auto& cfg) -> KernelHandle {
            using T = std::decay_t<decltype(cfg)>;
            if constexpr (std::is_same_v<T, DataMovementConfig>) {
                return CreateDataMovementKernel(program, kernel_src, core_ranges, cfg);
            } else {
                return CreateComputeKernel(program, kernel_src, core_ranges, cfg);
            }
        },
        config);

    return kernel;
}

KernelHandle CreateKernel(
    Program& program,
    const std::string& file_name,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const EthernetConfig& config) {
    ValidateKernelConfigDefines(config.defines);
    CoreRangeSet core_ranges = detail::GetCoreRangeSet(core_spec);
    KernelSource kernel_src = KernelSource::from_path(program.impl().get_context_id(), file_name);
    return CreateEthernetKernel(program, kernel_src, core_ranges, config);
}

static KernelHandle CreateDramKernel(
    Program& program, const KernelSource& kernel_src, const CoreRangeSet& core_range_set, const DramConfig& config) {
    const ContextId context_id = program.impl().get_context_id();
    auto& metal_context = MetalContext::instance(context_id);
    TT_FATAL(metal_context.get_cluster().arch() == ARCH::BLACKHOLE, "DramKernel is only supported on Blackhole.");
    TT_FATAL(
        metal_context.hal().has_programmable_core_type(HalProgrammableCoreType::DRAM),
        "DRAM programmable cores are off: {}",
        MetalEnvAccessor(metal_context.get_env()).impl().get_dram_cores_off_reason());
    if (!metal_context.rtoptions().get_dram_kernel_seats().empty()) {
        // Metal loaded firmware on its reserved seats only: a kernel on any other DRAM core would never start.
        const Cluster& cluster = metal_context.get_cluster();
        for (const ChipId chip : cluster.all_chip_ids()) {
            const std::vector<CoreCoord> reserved =
                cluster.get_soc_desc(chip).get_metal_dram_cores(CoordSystem::LOGICAL);
            for (const CoreRange& range : core_range_set.ranges()) {
                for (size_t y = range.start_coord.y; y <= range.end_coord.y; y++) {
                    for (size_t x = range.start_coord.x; x <= range.end_coord.x; x++) {
                        TT_FATAL(
                            std::find(reserved.begin(), reserved.end(), CoreCoord{x, y}) != reserved.end(),
                            "DRAM core {} of chip {} is not a seat TT_METAL_DRAM_KERNEL_SEATS reserves for metal",
                            CoreCoord{x, y}.str(),
                            chip);
                    }
                }
            }
        }
    }
    std::shared_ptr<Kernel> kernel = std::make_shared<DramKernel>(context_id, kernel_src, core_range_set, config);
    return program.impl().add_kernel(kernel, HalProgrammableCoreType::DRAM);
}

KernelHandle CreateKernel(
    Program& program,
    const std::string& file_name,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const DramConfig& config) {
    ValidateKernelConfigDefines(config.defines);
    CoreRangeSet core_ranges = detail::GetCoreRangeSet(core_spec);
    KernelSource kernel_src = KernelSource::from_path(program.impl().get_context_id(), file_name);
    return CreateDramKernel(program, kernel_src, core_ranges, config);
}

CBHandle CreateCircularBuffer(
    Program& program,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    const CircularBufferConfig& config) {
    CoreRangeSet core_ranges = detail::GetCoreRangeSet(core_spec);
    auto cb_handle = program.impl().add_circular_buffer(core_ranges, config);
    return cb_handle;
}

uint32_t CreateSemaphore(
    Program& program, const std::variant<CoreRange, CoreRangeSet>& core_spec, uint32_t initial_value) {
    return CreateSemaphore(program, core_spec, initial_value, CoreType::WORKER);
}

uint32_t CreateSemaphore(
    Program& program,
    const std::variant<CoreRange, CoreRangeSet>& core_spec,
    uint32_t initial_value,
    CoreType core_type) {
    CoreRangeSet crs = std::visit(
        ttsl::overloaded{
            [](const CoreRange& c) { return CoreRangeSet(c); },
            [](const CoreRangeSet& c) {
                // Merge ranges to reduce the number of multicasts needed to initialize semaphores.
                return c.merge_ranges();
            },
        },
        core_spec);
    return program.impl().create_semaphore(crs, initial_value, core_type);
}

void SetRuntimeArgs(
    const Program& program,
    KernelHandle kernel_id,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    ttsl::Span<const uint32_t> runtime_args) {
    ValidateLegacyRuntimeArgsAPI(program, "SetRuntimeArgs");
    std::visit([&](auto&& core_spec) { SetRuntimeArgsImpl(program, kernel_id, core_spec, runtime_args); }, core_spec);
}

void SetRuntimeArgs(
    const Program& program,
    KernelHandle kernel_id,
    const std::variant<CoreCoord, CoreRange, CoreRangeSet>& core_spec,
    std::initializer_list<uint32_t> runtime_args) {
    ZoneScoped;
    ValidateLegacyRuntimeArgsAPI(program, "SetRuntimeArgs");
    std::visit([&](auto&& core_spec) { SetRuntimeArgsImpl(program, kernel_id, core_spec, runtime_args); }, core_spec);
}

}  // namespace tt::tt_metal

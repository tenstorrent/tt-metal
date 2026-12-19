// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/device.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>

#include "ttnn/compiled_program.hpp"

namespace ttnn {

namespace device {

namespace {

tt::tt_metal::DispatchCoreType cluster_aware_dispatch_core_type(tt::tt_metal::ClusterType cluster_type) {
    if (cluster_type == tt::tt_metal::ClusterType::N300 || cluster_type == tt::tt_metal::ClusterType::T3K ||
        cluster_type == tt::tt_metal::ClusterType::N300_2x2) {
        return tt::tt_metal::DispatchCoreType::ETH;
    }
    return tt::tt_metal::DispatchCoreType::WORKER;
}

tt::tt_metal::DispatchCoreAxis default_dispatch_core_axis(
    tt::ARCH arch, tt::tt_fabric::FabricTensixConfig fabric_tensix_config) {
    if (arch == tt::ARCH::BLACKHOLE && fabric_tensix_config != tt::tt_fabric::FabricTensixConfig::MUX) {
        return tt::tt_metal::DispatchCoreAxis::COL;
    }
    return tt::tt_metal::DispatchCoreAxis::ROW;
}

void validate_dispatch_core_config(
    tt::ARCH arch,
    std::optional<tt::tt_metal::DispatchCoreType> type,
    std::optional<tt::tt_metal::DispatchCoreAxis> axis,
    tt::tt_fabric::FabricTensixConfig fabric_tensix_config) {
    if (type.has_value() && axis.has_value() && type.value() == tt::tt_metal::DispatchCoreType::ETH &&
        axis.value() == tt::tt_metal::DispatchCoreAxis::COL) {
        TT_THROW("COL axis is not supported for ETH dispatch core type");
    }

    if (axis.has_value() && axis.value() == tt::tt_metal::DispatchCoreAxis::ROW && arch == tt::ARCH::BLACKHOLE &&
        fabric_tensix_config != tt::tt_fabric::FabricTensixConfig::MUX) {
        TT_THROW("ROW dispatch core axis is not supported for blackhole arch unless fabric tensix MUX is enabled");
    }
}

tt::tt_metal::DispatchCoreConfig resolve_cluster_aware_dispatch_config(
    tt::ARCH arch,
    tt::tt_metal::ClusterType cluster_type,
    std::optional<tt::tt_metal::DispatchCoreType> type,
    std::optional<tt::tt_metal::DispatchCoreAxis> axis,
    tt::tt_fabric::FabricTensixConfig fabric_tensix_config) {
    validate_dispatch_core_config(arch, type, axis, fabric_tensix_config);

    const auto resolved_axis = axis.value_or(default_dispatch_core_axis(arch, fabric_tensix_config));
    // When the type is not specified, the default depends on the axis: COL is only supported on WORKER
    // dispatch cores, so it must not fall back to the cluster-aware (potentially ETH) default type.
    const auto resolved_type = type.value_or(
        resolved_axis == tt::tt_metal::DispatchCoreAxis::COL ? tt::tt_metal::DispatchCoreType::WORKER
                                                             : cluster_aware_dispatch_core_type(cluster_type));
    return tt::tt_metal::DispatchCoreConfig(resolved_type, resolved_axis);
}

}  // namespace

tt::tt_metal::DispatchCoreConfig create_cluster_aware_dispatch_config(
    std::optional<tt::tt_metal::DispatchCoreType> type,
    std::optional<tt::tt_metal::DispatchCoreAxis> axis,
    tt::tt_fabric::FabricTensixConfig fabric_tensix_config) {
    const auto arch = tt::tt_metal::hal::get_arch();
    const auto cluster_type = type.has_value() ? tt::tt_metal::ClusterType::INVALID : tt::tt_metal::GetClusterType();
    return resolve_cluster_aware_dispatch_config(arch, cluster_type, type, axis, fabric_tensix_config);
}

tt::tt_metal::DispatchCoreConfig create_cluster_aware_dispatch_config(
    const tt::tt_metal::MetalEnv& env,
    std::optional<tt::tt_metal::DispatchCoreType> type,
    std::optional<tt::tt_metal::DispatchCoreAxis> axis,
    tt::tt_fabric::FabricTensixConfig fabric_tensix_config) {
    const auto arch = env.get_device_properties().arch();
    const auto cluster_type = type.has_value() ? tt::tt_metal::ClusterType::INVALID : env.get_cluster_type();
    return resolve_cluster_aware_dispatch_config(arch, cluster_type, type, axis, fabric_tensix_config);
}

std::shared_ptr<MeshDevice> open_mesh_device(
    int device_id,
    size_t l1_small_size,
    size_t trace_region_size,
    size_t num_command_queues,
    const std::optional<tt::tt_metal::DispatchCoreConfig>& dispatch_core_config,
    size_t worker_l1_size) {
    return MeshDevice::create_unit_mesh(
        device_id,
        l1_small_size,
        trace_region_size,
        num_command_queues,
        dispatch_core_config.value_or(create_cluster_aware_dispatch_config()),
        {},
        worker_l1_size);
}

void enable_program_cache(MeshDevice& device) { device.enable_program_cache(); }

void disable_and_clear_program_cache(MeshDevice& device) { device.disable_and_clear_program_cache(); }

void close_device(MeshDevice& device) {
    const int device_id = device.id();
    device.close();
    ttnn::device_operation::detail::clear_compiled_workloads(device_id);
}

bool is_wormhole_or_blackhole(tt::ARCH arch) { return arch == tt::ARCH::WORMHOLE_B0 or arch == tt::ARCH::BLACKHOLE; }

void deallocate_buffers(MeshDevice* device) {
    // Queued work may still read the buffers and cached kernel binaries freed below.
    tt::tt_metal::distributed::Synchronize(*device, std::nullopt);
    // Cached programs own their kernel-binary buffers; drop them while the allocator still tracks those
    // addresses, or a later program could be loaded over a binary the cache still dispatches.
    device->clear_program_cache();
    ttnn::device_operation::detail::clear_compiled_workloads(device->id());
    device->allocator()->deallocate_buffers();
}

// Device management for auto-formatting
// Note: This functionality is planned for deprecation in the future.
namespace {
MeshDevice* default_device = nullptr;
}  // namespace

void SetDefaultDevice(MeshDevice* dev) { default_device = dev; }

MeshDevice* GetDefaultDevice() { return default_device; }

}  // namespace device

using namespace device;

}  // namespace ttnn

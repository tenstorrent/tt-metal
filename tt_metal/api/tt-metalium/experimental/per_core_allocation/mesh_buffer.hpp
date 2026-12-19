// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/per_core_allocation/device_memory_span.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

namespace tt::tt_metal::experimental::per_core_allocation {

// Return a non-owning view; the caller retains storage and guarantees the supplied spans are backed.
// Spans must cover the padded tensor footprint on every configured data core of each selected device.
distributed::MeshBuffer create_sram_buffer_view(
    distributed::MeshDevice& mesh, const TensorSpec& spec, const PerNodeMeshDeviceMemorySpan& memory);

// Per-core address for a core on a specific device. A per-core-allocated MeshBuffer allocates
// each device independently, so the address is only defined once a device is named: there is
// deliberately no (mesh_buffer, core) overload, which could only answer for the reference
// (first-local) device and would silently be wrong on every other one.
DeviceAddr get_per_core_address(
    const distributed::MeshBuffer& mesh_buffer, const distributed::MeshCoordinate& device_coord, const CoreCoord& core);

bool is_per_core_allocation(const distributed::MeshBuffer& mesh_buffer);

// Creates a MeshBuffer that only allocates on a single device within the mesh.
std::shared_ptr<distributed::MeshBuffer> create_on_single_device(
    const distributed::ReplicatedBufferConfig& replicated_config,
    const distributed::DeviceLocalBufferConfig& device_local_config,
    distributed::MeshDevice* mesh_device,
    const distributed::MeshCoordinate& coord);

// Creates a per-core L1 MeshBuffer whose address is the same on every core it is reserved on. The buffer owns that
// L1: it is reserved only on the cores of the shard grid, and it is freed when the MeshBuffer is destroyed.
//
// With `coord` the buffer is reserved on that one device only; without it, on every device of the mesh. Every
// device it is reserved on must be driven by this process. MeshBuffer::address() returns the common address.
//
// The address is the highest one that is free on all of those cores of all of those devices at the time of the call.
// The call fails, and reserves nothing, when no such address exists.
//
// Requires AllocatorMode::HYBRID, an L1 buffer type and sharding args with per-core allocation set (see
// set_per_core_allocation in experimental/per_core_allocation/buffer.hpp), and no sub-device id.
//
// With `coord`, the other devices of the mesh hold nothing at that address. Never write the buffer on them:
// MeshBuffer::get_device_buffer() for such a device would describe memory that is not reserved there.
std::shared_ptr<distributed::MeshBuffer> create_at_common_address(
    const distributed::ReplicatedBufferConfig& replicated_config,
    const distributed::DeviceLocalBufferConfig& device_local_config,
    distributed::MeshDevice* mesh_device,
    const std::optional<distributed::MeshCoordinate>& coord = std::nullopt);

}  // namespace tt::tt_metal::experimental::per_core_allocation

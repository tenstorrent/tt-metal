// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {

class GlobalSemaphore;
namespace distributed {
class MeshCommandQueue;
class MeshDevice;
}  // namespace distributed

// GlobalSemaphoreImpl is implemented as a wrapper around a sharded buffer
// This can be updated in the future to be its own container with optimized dispatch functions
class GlobalSemaphoreImpl {
public:
    // The semaphore is created on `mesh_cq`'s device.
    GlobalSemaphoreImpl(
        distributed::MeshCommandQueue& mesh_cq,
        CoreRangeSet cores,
        std::optional<uint32_t> initial_value,
        BufferType buffer_type);

    // Dedicated constructor for creating a global semaphore **without allocation**.
    // The instantiation of GlobalSemphore will be emplaced onto the address specified.
    GlobalSemaphoreImpl(
        distributed::MeshCommandQueue& mesh_cq,
        CoreRangeSet cores,
        std::optional<uint32_t> initial_value,
        BufferType buffer_type,
        uint64_t address);

    // Creates a semaphore whose L1 is reserved only on its own cores when the allocator is in hybrid mode, and only
    // on `device_coord` when one is given. See experimental/per_core_allocation/global_semaphore.hpp.
    static GlobalSemaphoreImpl create_per_core(
        distributed::MeshCommandQueue& mesh_cq,
        CoreRangeSet cores,
        std::optional<uint32_t> initial_value,
        const std::optional<distributed::MeshCoordinate>& device_coord);

    // Copy/move semantics
    GlobalSemaphoreImpl(const GlobalSemaphoreImpl&) = default;
    GlobalSemaphoreImpl& operator=(const GlobalSemaphoreImpl&) = default;
    GlobalSemaphoreImpl(GlobalSemaphoreImpl&&) noexcept = default;
    GlobalSemaphoreImpl& operator=(GlobalSemaphoreImpl&&) noexcept = default;

    distributed::MeshDevice& device() const;

    const CoreRangeSet& cores() const;

    BufferType buffer_type() const;

    DeviceAddr address() const;

    // `mesh_cq` must belong to this semaphore's device. It is only used with fast dispatch; it is ignored on slow
    // dispatch / simulator.
    void reset_semaphore_value(uint32_t reset_value, distributed::MeshCommandQueue& mesh_cq) const;

private:
    // Leaves the buffer for the caller to set up.
    GlobalSemaphoreImpl(
        distributed::MeshDevice* device, CoreRangeSet cores, std::optional<distributed::MeshCoordinate> device_coord);

    void setup_buffer(
        std::optional<uint32_t> initial_value,
        BufferType buffer_type,
        std::optional<uint64_t> address,
        distributed::MeshCommandQueue& mesh_cq);

    std::shared_ptr<distributed::MeshBuffer> buffer_;
    distributed::MeshDevice* device_;
    CoreRangeSet cores_;
    // Set when the semaphore lives on one device of the mesh only: the one device that is ever written.
    std::optional<distributed::MeshCoordinate> device_coord_;
    // Used only when buffer_ is null: the semaphore lives on a device another MPI rank drives, and this is the
    // address that rank reserved.
    DeviceAddr remote_address_ = 0;
};

}  // namespace tt::tt_metal

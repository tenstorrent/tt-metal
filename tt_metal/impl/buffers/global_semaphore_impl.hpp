// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

namespace tt::tt_metal {

class GlobalSemaphore;
class IdleEthL1Allocation;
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

    // A semaphore on idle Ethernet cores of `devices` (slow dispatch).
    GlobalSemaphoreImpl(
        distributed::MeshDevice& device,
        const distributed::MeshCoordinateRange& devices,
        CoreRangeSet cores,
        uint32_t initial_value);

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
    void setup_buffer(
        std::optional<uint32_t> initial_value,
        BufferType buffer_type,
        std::optional<uint64_t> address,
        distributed::MeshCommandQueue& mesh_cq);

    std::shared_ptr<distributed::MeshBuffer> buffer_;
    // Idle Ethernet L1, in place of buffer_.
    std::shared_ptr<IdleEthL1Allocation> idle_eth_l1_;
    distributed::MeshDevice* device_;
    CoreRangeSet cores_;
    // The devices holding idle_eth_l1_.
    std::vector<distributed::MeshCoordinate> idle_eth_devices_;
};

}  // namespace tt::tt_metal

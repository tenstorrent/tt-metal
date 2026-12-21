// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// First-fit allocator for the UNRESERVED L1 of idle Ethernet cores, which have no bank allocator. Ranges are tracked
// per (chip, core): an allocation takes one address free on every core it lists and occupies only those cores, so
// sockets on different chips never constrain each other. A tt-metal service (the streaming profiler) reserves whole
// cores, and an allocation that lists a reserved core throws.
//
// One arena serves a root mesh and its submeshes, which share chips. It lives as a std::shared_ptr on the root
// MeshDeviceImpl so allocation handles can hold a weak_ptr back and outlive close.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>

namespace tt::llrt {
class RunTimeOptions;
}

namespace tt::tt_metal {

class IDevice;
namespace distributed {
class MeshCoordinate;
class MeshDevice;
}  // namespace distributed

// A logical idle Ethernet core of one chip.
struct IdleEthCore {
    ChipId chip = 0;
    CoreCoord core;

    bool operator==(const IdleEthCore& other) const = default;
    bool operator<(const IdleEthCore& other) const {
        return chip != other.chip ? chip < other.chip : core < other.core;
    }
};

class IdleEthL1Arena;

// One range on a set of cores; freed on destruction.
class IdleEthL1Allocation {
public:
    DeviceAddr addr() const { return base_; }
    uint32_t size() const { return size_; }
    const std::vector<IdleEthCore>& cores() const { return cores_; }
    ~IdleEthL1Allocation();

    IdleEthL1Allocation(const IdleEthL1Allocation&) = delete;
    IdleEthL1Allocation& operator=(const IdleEthL1Allocation&) = delete;
    IdleEthL1Allocation(IdleEthL1Allocation&&) = delete;
    IdleEthL1Allocation& operator=(IdleEthL1Allocation&&) = delete;

private:
    friend class IdleEthL1Arena;
    IdleEthL1Allocation(
        std::weak_ptr<IdleEthL1Arena> arena, DeviceAddr base, uint32_t size, std::vector<IdleEthCore> cores) :
        arena_(std::move(arena)), base_(base), size_(size), cores_(std::move(cores)) {}

    std::weak_ptr<IdleEthL1Arena> arena_;
    DeviceAddr base_;
    uint32_t size_;
    std::vector<IdleEthCore> cores_;
};

// Idle Ethernet L1 allocator of a root mesh.
class IdleEthL1Arena : public std::enable_shared_from_this<IdleEthL1Arena> {
public:
    IdleEthL1Arena(DeviceAddr base, uint32_t size);

    IdleEthL1Arena(const IdleEthL1Arena&) = delete;
    IdleEthL1Arena& operator=(const IdleEthL1Arena&) = delete;

    // One address free on every listed core.
    std::shared_ptr<IdleEthL1Allocation> allocate(std::vector<IdleEthCore> cores, uint32_t size, uint32_t alignment);

    // Holds a whole empty core for a service.
    std::shared_ptr<IdleEthL1Allocation> reserve(const IdleEthCore& core, const std::string& owner);

    // Whether a service holds `core`.
    bool is_reserved(const IdleEthCore& core) const;
    // Whether nothing lives on `core`.
    bool is_free(const IdleEthCore& core) const;
    // Largest free range on `core`; 0 if reserved.
    uint32_t largest_free_range(const IdleEthCore& core) const;

private:
    friend class IdleEthL1Allocation;
    void release(DeviceAddr base, const std::vector<IdleEthCore>& cores);

    struct LiveRange {
        DeviceAddr base;
        uint32_t size;
        // Service holding the whole core, else empty.
        std::string owner;
    };

    DeviceAddr base_;
    uint32_t size_;
    // Each core's live ranges, ascending by base.
    std::map<IdleEthCore, std::vector<LiveRange>> live_;
    mutable std::mutex mutex_;
};

// Fails unless slow dispatch, which application idle Ethernet use needs.
void validate_idle_eth_slow_dispatch(const llrt::RunTimeOptions& rtoptions);

// The local device at `coord`, whose idle Ethernet `cores` an application uses.
IDevice* get_idle_eth_device(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& coord,
    const std::vector<CoreCoord>& cores);

}  // namespace tt::tt_metal

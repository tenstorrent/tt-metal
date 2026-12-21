// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/idle_eth_l1_arena.hpp"

#include <algorithm>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal {

IdleEthL1Arena::IdleEthL1Arena(DeviceAddr base, uint32_t size) : base_(base), size_(size) {
    TT_FATAL(size > 0, "Idle Ethernet L1 arena has no unreserved L1");
}

std::shared_ptr<IdleEthL1Allocation> IdleEthL1Arena::allocate(
    std::vector<IdleEthCore> cores, uint32_t size, uint32_t alignment) {
    TT_FATAL(!cores.empty(), "Idle Ethernet L1 allocation lists no core");
    TT_FATAL(size > 0, "Idle Ethernet L1 allocation requires size > 0");
    TT_FATAL(alignment > 0 && (alignment & (alignment - 1)) == 0, "alignment must be a power of two");
    std::sort(cores.begin(), cores.end());
    cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
    const uint32_t aligned_size = tt::align(size, alignment);

    std::lock_guard<std::mutex> lock(mutex_);
    // Merged ranges of all listed cores, ascending.
    std::vector<LiveRange> taken;
    for (const IdleEthCore& core : cores) {
        const auto it = live_.find(core);
        if (it == live_.end()) {
            continue;
        }
        for (const LiveRange& range : it->second) {
            if (!range.owner.empty()) {
                TT_THROW(
                    "Idle Ethernet core {} of chip {} is held by the {}; it cannot hold application L1",
                    core.core.str(),
                    core.chip,
                    range.owner);
            }
            taken.push_back(range);
        }
    }
    std::ranges::sort(taken, {}, &LiveRange::base);
    DeviceAddr candidate = tt::align(base_, alignment);
    for (const LiveRange& range : taken) {
        if (range.base >= candidate + aligned_size) {
            break;
        }
        if (candidate < range.base + range.size) {
            candidate = tt::align(range.base + range.size, alignment);
        }
    }
    TT_FATAL(
        candidate + aligned_size <= base_ + size_,
        "Idle Ethernet L1 full: {} B (aligned {} B) on {} core(s) of chip {} do not fit in [0x{:x}, 0x{:x})",
        size,
        aligned_size,
        cores.size(),
        cores.front().chip,
        base_,
        base_ + size_);
    for (const IdleEthCore& core : cores) {
        auto& ranges = live_[core];
        ranges.insert(std::ranges::lower_bound(ranges, candidate, {}, &LiveRange::base), {candidate, aligned_size, {}});
    }
    return std::shared_ptr<IdleEthL1Allocation>(
        new IdleEthL1Allocation(weak_from_this(), candidate, aligned_size, std::move(cores)));
}

std::shared_ptr<IdleEthL1Allocation> IdleEthL1Arena::reserve(const IdleEthCore& core, const std::string& owner) {
    TT_FATAL(!owner.empty(), "An idle Ethernet core reservation needs an owner");
    std::lock_guard<std::mutex> lock(mutex_);
    auto& ranges = live_[core];
    TT_FATAL(
        ranges.empty(),
        "The {} cannot reserve idle Ethernet core {} of chip {}: {} range(s) already live on it",
        owner,
        core.core.str(),
        core.chip,
        ranges.size());
    ranges.push_back({base_, size_, owner});
    return std::shared_ptr<IdleEthL1Allocation>(new IdleEthL1Allocation(weak_from_this(), base_, size_, {core}));
}

bool IdleEthL1Arena::is_reserved(const IdleEthCore& core) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = live_.find(core);
    return it != live_.end() &&
           std::ranges::any_of(it->second, [](const LiveRange& range) { return !range.owner.empty(); });
}

bool IdleEthL1Arena::is_free(const IdleEthCore& core) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = live_.find(core);
    return it == live_.end() || it->second.empty();
}

uint32_t IdleEthL1Arena::largest_free_range(const IdleEthCore& core) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = live_.find(core);
    if (it == live_.end()) {
        return size_;
    }
    DeviceAddr start = base_;
    uint32_t largest = 0;
    for (const LiveRange& range : it->second) {
        if (!range.owner.empty()) {
            return 0;
        }
        largest = std::max(largest, static_cast<uint32_t>(range.base - start));
        start = range.base + range.size;
    }
    return std::max(largest, static_cast<uint32_t>(base_ + size_ - start));
}

void IdleEthL1Arena::release(DeviceAddr base, const std::vector<IdleEthCore>& cores) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const IdleEthCore& core : cores) {
        auto& ranges = live_[core];
        // A base names one range per core.
        const auto it = std::ranges::lower_bound(ranges, base, {}, &LiveRange::base);
        if (it != ranges.end() && it->base == base) {
            ranges.erase(it);
        }
    }
}

IdleEthL1Allocation::~IdleEthL1Allocation() {
    if (auto arena = arena_.lock()) {
        arena->release(base_, cores_);
    }
}

void validate_idle_eth_slow_dispatch(const llrt::RunTimeOptions& rtoptions) {
    TT_FATAL(
        !rtoptions.get_fast_dispatch(),
        "Idle Ethernet kernels, sockets and global semaphores need slow dispatch (TT_METAL_SLOW_DISPATCH_MODE=1)");
}

IDevice* get_idle_eth_device(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinate& coord,
    const std::vector<CoreCoord>& cores) {
    auto& mesh_device_impl = mesh_device.impl();
    validate_idle_eth_slow_dispatch(mesh_device_impl.metal_env().get_rtoptions());
    TT_FATAL(mesh_device_impl.is_local(coord), "MeshCoordinate {} maps to a device this rank does not drive", coord);
    IDevice* device = mesh_device_impl.get_device(coord);
    const auto idle_cores = device->get_inactive_ethernet_cores();
    for (const CoreCoord& core : cores) {
        TT_FATAL(idle_cores.contains(core), "{} is not an idle Ethernet core of device {}", core.str(), device->id());
    }
    return device;
}

}  // namespace tt::tt_metal

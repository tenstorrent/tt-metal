// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/buffers/drisc_l1_arena.hpp"

#include <algorithm>

#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"

namespace tt::tt_metal {

DriscL1Arena::DriscL1Arena(ContextId context_id) {
    const auto& hal = MetalContext::instance(context_id).hal();
    TT_FATAL(
        hal.has_programmable_core_type(HalProgrammableCoreType::DRAM),
        "DriscL1Arena requires programmable DRAM cores, which are off: {}",
        MetalEnvAccessor(MetalContext::instance(context_id).get_env()).impl().get_dram_cores_off_reason());

    unreserved_base_ = hal.get_dev_addr(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    drisc_unreserved_size_ = hal.get_dev_size(HalProgrammableCoreType::DRAM, HalL1MemAddrType::UNRESERVED);
    TT_FATAL(
        kSenderStateZoneSize < drisc_unreserved_size_,
        "DRISC L1 sender-state zone ({} B) must leave room for the above-zone kernel working region "
        "(unreserved size: {} B)",
        kSenderStateZoneSize,
        drisc_unreserved_size_);
}

DriscL1Arena::DriscL1Arena(DeviceAddr zone_base, uint32_t zone_size) :
    unreserved_base_(zone_base),
    drisc_unreserved_size_(zone_size),
    zone_size_(zone_size),
    endpoint_l1_(EndpointL1::Shared) {}

std::shared_ptr<DriscL1Arena> DriscL1Arena::for_dispatch_engine(DeviceAddr zone_base, uint32_t zone_size) {
    TT_FATAL(zone_size > 0, "Dispatch-engine sender-state zone is empty");
    return std::shared_ptr<DriscL1Arena>(new DriscL1Arena(zone_base, zone_size));
}

std::shared_ptr<DriscL1Arena> DriscL1Arena::for_receiver_tiles(DeviceAddr zone_base, uint32_t zone_size) {
    TT_FATAL(zone_size > 0, "Receiver-tile sender-page zone is empty");
    return std::shared_ptr<DriscL1Arena>(new DriscL1Arena(zone_base, zone_size));
}

std::shared_ptr<DriscL1Allocation> DriscL1Arena::allocate_on(const CoreCoord& core, uint32_t size, uint32_t alignment) {
    TT_FATAL(size > 0, "DriscL1Arena allocation requires size > 0");
    TT_FATAL(alignment > 0 && (alignment & (alignment - 1)) == 0, "alignment must be a power of two");

    const uint32_t aligned_size = tt::align(size, alignment);
    const DeviceAddr zone_begin = unreserved_base_;
    const DeviceAddr zone_end = unreserved_base_ + zone_size_;

    std::lock_guard<std::mutex> lock(mutex_);

    // First-fit over the ranges on this core; ranges on other cores may share addresses. live_ is
    // sorted ascending by base, so a single forward pass that steps past every overlap lands on the
    // lowest free candidate.
    DeviceAddr candidate = tt::align(zone_begin, alignment);
    for (const LiveRange& range : live_) {
        if (!same_l1(range.core, core)) {
            continue;
        }
        if (range.base >= candidate + aligned_size) {
            break;  // sorted: this and every later range start above the candidate window
        }
        if (candidate < range.base + range.size) {
            candidate = tt::align(range.base + range.size, alignment);
        }
    }
    if (candidate + aligned_size <= zone_end) {
        auto insert_it =
            std::lower_bound(live_.begin(), live_.end(), candidate, [](const LiveRange& range, DeviceAddr val) {
                return range.base < val;
            });
        live_.insert(insert_it, LiveRange{candidate, aligned_size, core});
        return std::shared_ptr<DriscL1Allocation>(
            new DriscL1Allocation(weak_from_this(), candidate, aligned_size, core));
    }

    TT_THROW(
        "DRISC L1 sender zone full: requested {} B (aligned {} B) on DRAM sender core ({}, {}); zone is {} B "
        "starting at 0x{:x}",
        size,
        aligned_size,
        core.x,
        core.y,
        zone_size_,
        zone_begin);
}

void DriscL1Arena::release(DeviceAddr base, uint32_t size, const CoreCoord& core) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::lower_bound(
        live_.begin(), live_.end(), base, [](const LiveRange& range, DeviceAddr val) { return range.base < val; });
    // Ranges on different cores can share a base, so match the core too.
    for (; it != live_.end() && it->base == base; ++it) {
        if (it->size == size && it->core == core) {
            live_.erase(it);
            return;
        }
    }
}

DriscL1Allocation::~DriscL1Allocation() {
    // If the owning MeshDeviceImpl has already dropped the arena (close_impl
    // ran before the user destroyed their pipes), lock() returns null and the
    // destructor becomes a no-op — no UAF on the arena pointer. Same shape as
    // MeshBuffer::deallocate() locking its weak_ptr<MeshDevice>.
    if (auto arena = arena_.lock()) {
        arena->release(base_, size_, core_);
    }
}

}  // namespace tt::tt_metal

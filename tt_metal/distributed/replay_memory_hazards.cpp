// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/distributed/replay_memory_hazards.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/allocator/allocator.hpp"
#include "tt_metal/impl/buffers/drisc_l1_arena.hpp"
#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/impl/internal/service/service_core_manager_impl.hpp"
#include <internal/service/service_core_manager.hpp>

namespace tt::tt_metal::detail {

namespace {

using RangeList = std::vector<std::pair<DeviceAddr, DeviceAddr>>;

std::optional<std::pair<DeviceAddr, DeviceAddr>> find_first_overlap(
    const RangeList& sorted_ranges, DeviceAddr begin, DeviceAddr end) {
    const auto it = std::partition_point(
        sorted_ranges.begin(), sorted_ranges.end(), [&](const auto& range) { return range.second <= begin; });
    if (it == sorted_ranges.end() || it->first >= end) {
        return std::nullopt;
    }
    return *it;
}

std::optional<std::pair<DeviceAddr, DeviceAddr>> find_first_scoped_l1_overlap(
    const std::vector<ScopedL1Allocation>& sorted_allocs, const CoreRange& cores, DeviceAddr begin, DeviceAddr end) {
    auto it = std::partition_point(
        sorted_allocs.begin(), sorted_allocs.end(), [&](const auto& alloc) { return alloc.end <= begin; });
    for (; it != sorted_allocs.end() && it->begin < end; ++it) {
        if (!it->cores.has_value() || it->cores->intersects(cores)) {
            return std::pair{it->begin, it->end};
        }
    }
    return std::nullopt;
}

std::string_view buffer_type_name(BufferType buffer_type) {
    if (buffer_type == BufferType::DRAM) {
        return "DRAM";
    }
    if (buffer_type == BufferType::L1) {
        return "L1";
    }
    TT_ASSERT(buffer_type == BufferType::L1_SMALL);
    return "L1_SMALL";
}

bool contains_mesh_coord(
    const distributed::MeshCoordinateRangeSet& range_set, const distributed::MeshCoordinate& coord) {
    return std::any_of(
        range_set.ranges().begin(), range_set.ranges().end(), [&](const auto& range) { return range.contains(coord); });
}

void check_overwrite_range(
    const RangeList& sorted_allocations,
    DeviceAddr begin,
    DeviceAddr accessed_size,
    DeviceAddr expected_alloc_size,
    const std::optional<size_t>& buffer_id,
    const AllocatorImpl* owner_allocator,
    const std::optional<CoreCoord>& per_core,
    std::string_view space_name,
    std::string_view label) {
    const DeviceAddr accessed_end = begin + accessed_size;
    const DeviceAddr expected_end = begin + expected_alloc_size;
    const auto overlap = find_first_overlap(sorted_allocations, begin, accessed_end);
    if (!overlap.has_value()) {
        return;
    }
    const auto [alloc_begin, alloc_end] = *overlap;
    if (owner_allocator != nullptr && buffer_id.has_value() && alloc_begin == begin && alloc_end >= accessed_end) {
        const bool same_owner = per_core.has_value()
                                    ? owner_allocator->is_buffer_allocated_at(*buffer_id, *per_core, begin)
                                    : owner_allocator->is_buffer_allocated_at(*buffer_id, begin);
        if (same_owner) {
            return;
        }
    }
    TT_FATAL(
        alloc_begin == begin && alloc_end == expected_end,
        "{} {} range [{:#x}, {:#x}) (reserved [{:#x}, {:#x})) overlaps a live allocation at [{:#x}, {:#x}) that does "
        "not exactly match it",
        label,
        space_name,
        begin,
        accessed_end,
        begin,
        expected_end,
        alloc_begin,
        alloc_end);
    log_warning(
        tt::LogMetal,
        "{} {} range [{:#x}, {:#x}) is exactly occupied by a live allocation other than the buffer bound to it. "
        "Replay will read or overwrite that allocation. This is expected for a same-size replacement buffer, but not "
        "for an unrelated allocation.",
        label,
        space_name,
        begin,
        expected_end);
}

void check_no_persistent_l1_overlap(
    const PersistentL1Arena& persistent_l1,
    std::optional<RangeList>& persistent_all_cache,
    std::unordered_map<CoreCoord, RangeList>& persistent_by_core_cache,
    const std::optional<CoreRangeSet>& cores,
    DeviceAddr begin,
    DeviceAddr end,
    std::string_view label) {
    if (cores.has_value()) {
        for (const CoreCoord& core : corerange_to_cores(*cores)) {
            auto [it, inserted] = persistent_by_core_cache.try_emplace(core);
            if (inserted) {
                it->second = persistent_l1.occupied_ranges(core);
            }
            if (const auto overlap = find_first_overlap(it->second, begin, end)) {
                TT_FATAL(
                    false,
                    "{} L1 range [{:#x}, {:#x}) on core {} overlaps a live PersistentL1Arena allocation at "
                    "[{:#x}, {:#x})",
                    label,
                    begin,
                    end,
                    core.str(),
                    overlap->first,
                    overlap->second);
            }
        }
        return;
    }
    if (!persistent_all_cache.has_value()) {
        persistent_all_cache = persistent_l1.occupied_ranges();
    }
    if (const auto overlap = find_first_overlap(*persistent_all_cache, begin, end)) {
        TT_FATAL(
            false,
            "{} L1 range [{:#x}, {:#x}) overlaps a live PersistentL1Arena allocation at [{:#x}, {:#x})",
            label,
            begin,
            end,
            overlap->first,
            overlap->second);
    }
}

void append_metadata_regions(
    EphemeralL1Footprints& dst,
    const EphemeralAllocationMetadata& metadata,
    SubDeviceId sub_device_id,
    const distributed::MeshCoordinateRange& device_range) {
    for (const auto& lockstep_region : metadata.regions) {
        for (const auto& [begin, end] : lockstep_region.l1_regions) {
            if (end <= begin) {
                continue;
            }
            dst.regions.push_back(
                {.sub_device_id = sub_device_id,
                 .device_range = device_range,
                 .core_range = lockstep_region.core_range,
                 .begin = begin,
                 .end = end});
            dst.max_end = std::max(dst.max_end, end);
        }
    }
}

}  // namespace

void EphemeralL1Footprints::clear() {
    regions.clear();
    sub_device_ids.clear();
    max_end = 0;
}

void EphemeralL1Footprints::append(
    const ProgramImpl& program, SubDeviceId sub_device_id, const distributed::MeshCoordinateRange& device_range) {
    const size_t before = regions.size();
    append_metadata_regions(*this, program.cb_allocation_metadata(), sub_device_id, device_range);
    append_metadata_regions(*this, program.dfb_allocation_metadata(), sub_device_id, device_range);
    if (regions.size() > before &&
        std::find(sub_device_ids.begin(), sub_device_ids.end(), sub_device_id) == sub_device_ids.end()) {
        sub_device_ids.push_back(sub_device_id);
    }
}

void EphemeralL1Footprints::deduplicate() {
    auto key = [](const EphemeralL1Region& r) {
        return std::tie(r.sub_device_id, r.device_range, r.core_range, r.begin, r.end);
    };
    std::sort(regions.begin(), regions.end(), [&](const EphemeralL1Region& a, const EphemeralL1Region& b) {
        return key(a) < key(b);
    });
    regions.erase(
        std::unique(
            regions.begin(),
            regions.end(),
            [&](const EphemeralL1Region& a, const EphemeralL1Region& b) { return key(a) == key(b); }),
        regions.end());
}

RecordedCoreUsage make_recorded_core_usage(
    const distributed::MeshCoordinateRange& device_range, const ProgramImpl& program) {
    RecordedCoreUsage usage{.device_range = device_range, .logical_cores = {}};
    for (const auto& per_type : program.logical_cores()) {
        usage.logical_cores.insert(usage.logical_cores.end(), per_type.begin(), per_type.end());
    }
    return usage;
}

void verify_ephemeral_l1_footprints(
    const distributed::MeshDevice& mesh_device, const EphemeralL1Footprints& footprints, std::string_view caller) {
    if (footprints.empty()) {
        return;
    }

    const auto& mesh_allocator = mesh_device.allocator_impl();
    const bool is_hybrid = mesh_allocator->get_config().allocator_mode == AllocatorMode::HYBRID;
    const auto& persistent_l1 = mesh_allocator->persistent_l1();
    const auto persistent_all = persistent_l1.occupied_ranges();

    // Fast path for lockstep mode with no persistent L1 allocations: an O(1) frontier check.
    if (!is_hybrid && persistent_all.empty()) {
        const auto lowest = mesh_device.lowest_occupied_compute_l1_address(footprints.sub_device_ids);
        if (!lowest.has_value() || footprints.max_end <= *lowest) {
            return;
        }
    }

    const auto mesh_l1_allocs = mesh_allocator->get_lockstep_l1_allocations();
    std::unordered_map<SubDeviceId, RangeList> sub_device_l1_ranges;
    std::unordered_map<CoreCoord, RangeList> persistent_l1_by_core;
    std::map<std::pair<ChipId, uint32_t>, RangeList> per_core_l1_by_bank;

    auto get_per_core_l1 = [&](ChipId dev_id, const AllocatorImpl& phys_alloc, uint32_t bank_id) -> const RangeList& {
        auto [it, inserted] = per_core_l1_by_bank.try_emplace(std::pair{dev_id, bank_id});
        if (inserted) {
            it->second = phys_alloc.get_l1_per_core_allocations(bank_id);
        }
        return it->second;
    };

    for (const auto& region : footprints.regions) {
        if (const auto overlap =
                find_first_scoped_l1_overlap(mesh_l1_allocs, region.core_range, region.begin, region.end)) {
            TT_FATAL(
                false,
                "{} static CB/DFB/scratchpad region [{:#x}, {:#x}) on core range {} overlaps a live L1 allocation at "
                "[{:#x}, {:#x})",
                caller,
                region.begin,
                region.end,
                region.core_range.str(),
                overlap->first,
                overlap->second);
        }

        const auto& sub_dev_allocator = mesh_device.allocator_impl(region.sub_device_id);
        if (sub_dev_allocator.get() != mesh_allocator.get()) {
            auto [it, inserted] = sub_device_l1_ranges.try_emplace(region.sub_device_id);
            if (inserted) {
                it->second = sub_dev_allocator->get_allocated_ranges(BufferType::L1);
            }
            if (const auto overlap = find_first_overlap(it->second, region.begin, region.end)) {
                TT_FATAL(
                    false,
                    "{} static CB/DFB/scratchpad region [{:#x}, {:#x}) on core range {} overlaps a live sub-device {} "
                    "L1 allocation at [{:#x}, {:#x})",
                    caller,
                    region.begin,
                    region.end,
                    region.core_range.str(),
                    *region.sub_device_id,
                    overlap->first,
                    overlap->second);
            }
        }

        if (is_hybrid) {
            for (const auto& coord : region.device_range) {
                if (!mesh_device.impl().is_local(coord)) {
                    continue;
                }
                auto* dev = mesh_device.impl().get_device(coord);
                TT_FATAL(dev != nullptr, "Expected local device at mesh coordinate {} to be non-null", coord);
                const auto& phys_alloc = dev->allocator_impl();
                for (const CoreCoord& core : region.core_range) {
                    const auto* bank_ids = phys_alloc->find_bank_ids(BufferType::L1, core);
                    if (bank_ids == nullptr || bank_ids->empty()) {
                        continue;
                    }
                    const auto& per_core_ranges = get_per_core_l1(dev->id(), *phys_alloc, bank_ids->front());
                    if (const auto overlap = find_first_overlap(per_core_ranges, region.begin, region.end)) {
                        TT_FATAL(
                            false,
                            "{} static CB/DFB/scratchpad region [{:#x}, {:#x}) on core {} (device {}) overlaps a live "
                            "per-core L1 allocation at [{:#x}, {:#x})",
                            caller,
                            region.begin,
                            region.end,
                            core.str(),
                            dev->id(),
                            overlap->first,
                            overlap->second);
                    }
                }
            }
        }

        if (!persistent_all.empty()) {
            for (const CoreCoord& core : region.core_range) {
                auto [it, inserted] = persistent_l1_by_core.try_emplace(core);
                if (inserted) {
                    it->second = persistent_l1.occupied_ranges(core);
                }
                if (const auto overlap = find_first_overlap(it->second, region.begin, region.end)) {
                    TT_FATAL(
                        false,
                        "{} static CB/DFB/scratchpad region [{:#x}, {:#x}) on core {} overlaps a live "
                        "PersistentL1Arena allocation at [{:#x}, {:#x})",
                        caller,
                        region.begin,
                        region.end,
                        core.str(),
                        overlap->first,
                        overlap->second);
                }
            }
        }
    }
}

void verify_no_service_cores_claimed(
    const distributed::MeshDevice& mesh_device,
    const std::vector<RecordedCoreUsage>& recorded_cores,
    std::string_view caller) {
    const auto& service_core_manager = mesh_device.impl().metal_context().get_service_core_manager().impl();
    if (!service_core_manager.has_any_claims()) {
        return;
    }
    for (const auto& usage : recorded_cores) {
        for (const auto& coord : usage.device_range) {
            if (!mesh_device.impl().is_local(coord)) {
                continue;
            }
            auto* device = mesh_device.impl().get_device(coord);
            TT_FATAL(device != nullptr, "Expected local device at mesh coordinate {} to be non-null", coord);
            for (const CoreCoord& core : usage.logical_cores) {
                TT_FATAL(
                    !service_core_manager.is_service_core(device->id(), core),
                    "{} targets core {} on device {}, which is now claimed as a service core",
                    caller,
                    core.str(),
                    device->id());
            }
        }
    }
}

void verify_bound_tensor_footprints(
    const distributed::MeshDevice& mesh_device,
    const std::vector<BoundTensorFootprint>& footprints,
    std::string_view label) {
    if (footprints.empty()) {
        return;
    }

    const auto& mesh_allocator = mesh_device.allocator_impl();
    const bool is_hybrid = mesh_allocator->get_config().allocator_mode == AllocatorMode::HYBRID;
    const auto& persistent_l1 = mesh_allocator->persistent_l1();

    std::optional<RangeList> dram_ranges;
    std::optional<RangeList> l1_ranges;
    std::optional<RangeList> l1_small_ranges;
    std::optional<std::vector<ScopedL1Allocation>> scoped_lockstep_l1;
    std::unordered_map<CoreCoord, RangeList> lockstep_l1_by_core;
    std::unordered_map<uint32_t, RangeList> sub_device_ranges;
    std::optional<RangeList> persistent_all_cache;
    std::unordered_map<CoreCoord, RangeList> persistent_by_core_cache;
    std::map<std::pair<ChipId, uint32_t>, RangeList> per_core_l1_by_bank;

    auto get_lockstep_l1_for_core = [&](const CoreCoord& core) -> const RangeList& {
        if (!scoped_lockstep_l1.has_value()) {
            scoped_lockstep_l1 = mesh_allocator->get_lockstep_l1_allocations();
        }
        auto [it, inserted] = lockstep_l1_by_core.try_emplace(core);
        if (inserted) {
            for (const auto& alloc : *scoped_lockstep_l1) {
                if (!alloc.cores.has_value() || alloc.cores->intersects(core)) {
                    it->second.emplace_back(alloc.begin, alloc.end);
                }
            }
        }
        return it->second;
    };

    auto get_per_core_l1 = [&](ChipId dev_id, const AllocatorImpl& phys_alloc, uint32_t bank_id) -> const RangeList& {
        auto [it, inserted] = per_core_l1_by_bank.try_emplace(std::pair{dev_id, bank_id});
        if (inserted) {
            it->second = phys_alloc.get_l1_per_core_allocations(bank_id);
        }
        return it->second;
    };

    auto get_lockstep_ranges = [&](const AllocatorImpl& allocator,
                                   BufferType buffer_type,
                                   std::optional<SubDeviceId> sub_device_id) -> const RangeList& {
        if (sub_device_id.has_value() && &allocator != mesh_allocator.get()) {
            const uint32_t key = (static_cast<uint32_t>(**sub_device_id) << 8) | static_cast<uint32_t>(buffer_type);
            auto [it, inserted] = sub_device_ranges.try_emplace(key);
            if (inserted) {
                it->second = allocator.get_allocated_ranges(buffer_type);
            }
            return it->second;
        }
        if (buffer_type == BufferType::DRAM) {
            if (!dram_ranges.has_value()) {
                dram_ranges = allocator.get_allocated_ranges(BufferType::DRAM);
            }
            return *dram_ranges;
        }
        if (buffer_type == BufferType::L1) {
            if (!l1_ranges.has_value()) {
                l1_ranges = allocator.get_allocated_ranges(BufferType::L1);
            }
            return *l1_ranges;
        }
        TT_ASSERT(buffer_type == BufferType::L1_SMALL);
        if (!l1_small_ranges.has_value()) {
            l1_small_ranges = allocator.get_allocated_ranges(BufferType::L1_SMALL);
        }
        return *l1_small_ranges;
    };

    for (const auto& region : footprints) {
        if (region.size_per_bank == 0) {
            continue;
        }
        // Only device-allocator-managed user pools (DRAM, L1, L1_SMALL) participate in overlap checking:
        // - BufferType::SYSTEM_MEMORY is host-side memory not managed by any on-device allocator and cannot alias
        //   device DRAM/L1 ranges.
        // - BufferType::TRACE resides in the dedicated trace-command DRAM pool separate from user tensor/program
        //   memory spaces and is not queried by AllocatorImpl::get_allocated_ranges().
        if (region.buffer_type != BufferType::DRAM && region.buffer_type != BufferType::L1 &&
            region.buffer_type != BufferType::L1_SMALL) {
            continue;
        }

        const auto space_name = buffer_type_name(region.buffer_type);

        // Per-core HYBRID L1 allocation: each (device, core) holds its own address on that device's allocator.
        if (region.buffer_type == BufferType::L1 && !region.per_core_ranges.empty()) {
            const DeviceAddr expected_lockstep_alloc_size = region.allocated_size_per_bank.value_or(
                tt::align(region.size_per_bank, mesh_allocator->get_config().dram_alignment));
            for (const auto& entry : region.per_core_ranges) {
                if (region.device_ranges.has_value() &&
                    !contains_mesh_coord(*region.device_ranges, entry.device_coord)) {
                    continue;
                }
                if (!mesh_device.impl().is_local(entry.device_coord)) {
                    continue;
                }
                auto* dev = mesh_device.impl().get_device(entry.device_coord);
                TT_FATAL(
                    dev != nullptr, "Expected local device at mesh coordinate {} to be non-null", entry.device_coord);
                const auto& phys_alloc = dev->allocator_impl();
                const auto* bank_ids = phys_alloc->find_bank_ids(BufferType::L1, entry.core);
                if (bank_ids == nullptr || bank_ids->empty()) {
                    continue;
                }
                const DeviceAddr expected_per_core_alloc_size = region.allocated_size_per_bank.value_or(
                    tt::align(region.size_per_bank, phys_alloc->get_config().dram_alignment));
                const auto& per_core_allocs = get_per_core_l1(dev->id(), *phys_alloc, bank_ids->front());
                check_overwrite_range(
                    per_core_allocs,
                    entry.address,
                    region.size_per_bank,
                    expected_per_core_alloc_size,
                    region.buffer_id,
                    phys_alloc.get(),
                    entry.core,
                    "per-core L1",
                    label);
                check_overwrite_range(
                    get_lockstep_l1_for_core(entry.core),
                    entry.address,
                    region.size_per_bank,
                    expected_lockstep_alloc_size,
                    std::nullopt,
                    nullptr,
                    std::nullopt,
                    "L1",
                    label);
                check_no_persistent_l1_overlap(
                    persistent_l1,
                    persistent_all_cache,
                    persistent_by_core_cache,
                    CoreRangeSet(CoreRange(entry.core)),
                    entry.address,
                    entry.address + region.size_per_bank,
                    label);
            }
            continue;
        }

        const auto& target_allocator =
            region.sub_device_id.has_value() ? mesh_device.allocator_impl(*region.sub_device_id) : mesh_allocator;
        const DeviceAddr expected_alloc_size = region.allocated_size_per_bank.value_or(
            tt::align(region.size_per_bank, target_allocator->get_config().dram_alignment));
        const auto& allocations = get_lockstep_ranges(*target_allocator, region.buffer_type, region.sub_device_id);
        check_overwrite_range(
            allocations,
            region.address,
            region.size_per_bank,
            expected_alloc_size,
            region.buffer_id,
            target_allocator.get(),
            std::nullopt,
            space_name,
            label);

        if (region.buffer_type == BufferType::L1 && target_allocator.get() == mesh_allocator.get()) {
            if (is_hybrid) {
                auto check_device_per_core = [&](IDevice* dev) {
                    const auto& phys_alloc = dev->allocator_impl();
                    const DeviceAddr expected_per_core_alloc_size = region.allocated_size_per_bank.value_or(
                        tt::align(region.size_per_bank, phys_alloc->get_config().dram_alignment));
                    if (region.cores.has_value()) {
                        for (const CoreCoord& core : corerange_to_cores(*region.cores)) {
                            const auto* bank_ids = phys_alloc->find_bank_ids(BufferType::L1, core);
                            if (bank_ids == nullptr || bank_ids->empty()) {
                                continue;
                            }
                            const auto& per_core_allocs = get_per_core_l1(dev->id(), *phys_alloc, bank_ids->front());
                            check_overwrite_range(
                                per_core_allocs,
                                region.address,
                                region.size_per_bank,
                                expected_per_core_alloc_size,
                                std::nullopt,
                                nullptr,
                                std::nullopt,
                                "per-core L1",
                                label);
                        }
                    } else {
                        const uint32_t num_banks = phys_alloc->get_num_banks(BufferType::L1);
                        for (uint32_t bank_id = 0; bank_id < num_banks; ++bank_id) {
                            const auto& per_core_allocs = get_per_core_l1(dev->id(), *phys_alloc, bank_id);
                            check_overwrite_range(
                                per_core_allocs,
                                region.address,
                                region.size_per_bank,
                                expected_per_core_alloc_size,
                                std::nullopt,
                                nullptr,
                                std::nullopt,
                                "per-core L1",
                                label);
                        }
                    }
                };
                if (region.device_ranges.has_value()) {
                    for (const auto& coord : region.device_ranges->coords()) {
                        if (!mesh_device.impl().is_local(coord)) {
                            continue;
                        }
                        auto* dev = mesh_device.impl().get_device(coord);
                        TT_FATAL(dev != nullptr, "Expected local device at mesh coordinate {} to be non-null", coord);
                        check_device_per_core(dev);
                    }
                } else {
                    for (IDevice* dev : mesh_device.impl().get_devices()) {
                        check_device_per_core(dev);
                    }
                }
            }
            check_no_persistent_l1_overlap(
                persistent_l1,
                persistent_all_cache,
                persistent_by_core_cache,
                region.cores,
                region.address,
                region.address + region.size_per_bank,
                label);
        }
    }
}

void verify_prefetcher_pipe_liveness(
    const distributed::MeshDevice& mesh_device,
    const std::vector<experimental::PrefetcherPipeLivenessRecord>& records,
    std::string_view caller) {
    if (records.empty()) {
        return;
    }

    const auto& mesh_allocator = mesh_device.allocator_impl();
    const auto& persistent_l1 = mesh_allocator->persistent_l1();

    for (const auto& record : records) {
        TT_FATAL(
            !record.pipe_liveness.expired(),
            "{} relies on PrefetcherPipe (id {}) which has been destroyed or detached from its space since build",
            caller,
            *record.identity);

        if (record.l1_source == experimental::PrefetcherPipeL1Source::PersistentArena) {
            TT_FATAL(
                persistent_l1.is_allocation_live(record.data_allocation_id, record.data_address, record.data_size),
                "{} relies on PrefetcherPipe (id {}) ring allocation {} at {:#x} ({} B) in PersistentL1Arena, which "
                "is no longer live",
                caller,
                *record.identity,
                record.data_allocation_id,
                record.data_address,
                record.data_size);
            TT_FATAL(
                persistent_l1.is_allocation_live(
                    record.config_allocation_id, record.config_address, record.config_size),
                "{} relies on PrefetcherPipe (id {}) config allocation {} at {:#x} ({} B) in PersistentL1Arena, which "
                "is no longer live",
                caller,
                *record.identity,
                record.config_allocation_id,
                record.config_address,
                record.config_size);
        } else {
            TT_FATAL(
                record.data_buffer_id.has_value() &&
                    mesh_allocator->is_buffer_allocated_at(*record.data_buffer_id, record.data_buffer_address),
                "{} relies on PrefetcherPipe (id {}) allocator ring buffer at {:#x}, which is no longer live",
                caller,
                *record.identity,
                record.data_buffer_address);
            TT_FATAL(
                record.config_buffer_id.has_value() &&
                    mesh_allocator->is_buffer_allocated_at(*record.config_buffer_id, record.config_buffer_address),
                "{} relies on PrefetcherPipe (id {}) allocator config buffer at {:#x}, which is no longer live",
                caller,
                *record.identity,
                record.config_buffer_address);
        }

        if (record.has_drisc_allocation) {
            TT_FATAL(
                !record.drisc_allocation.expired(),
                "{} relies on DRAM-sender PrefetcherPipe (id {}) DRISC L1 sender state at {:#x}, which is no longer "
                "live",
                caller,
                *record.identity,
                record.drisc_address);
        }
    }
}

}  // namespace tt::tt_metal::detail

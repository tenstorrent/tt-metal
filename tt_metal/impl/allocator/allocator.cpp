// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <memory>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/allocator.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/buffer.hpp>
#include "allocator_state.hpp"
#include <tt-metalium/experimental/allocation_context.hpp>
#include "allocator_types.hpp"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include "impl/buffers/buffer_impl.hpp"
#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include "impl/allocator/bank_manager.hpp"
#include "impl/allocator/bank_layout.hpp"
#include "impl/allocator/banked_region.hpp"
#include "impl/allocator/trace_region.hpp"
#include <tt-metalium/vocabulary/node_coord.hpp>
#include "impl/allocator/allocator_types.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-logger/tt-logger.hpp>
#include "impl/allocator/allocator.hpp"
#include "tt_metal/impl/allocator/algorithms/address_ranges.hpp"
#include "tt_metal/impl/allocator/allocation_request.hpp"

namespace tt::tt_metal {

AllocatorImpl::AllocatorImpl(const AllocatorConfig& alloc_config) :
    config_(std::make_unique<AllocatorConfig>(alloc_config)),
    persistent_l1_(
        alloc_config.l1_unreserved_base,
        alloc_config.worker_l1_size - alloc_config.l1_small_size,
        alloc_config.worker_grid),
    view_(std::make_unique<Allocator>(this)),
    tracking_enabled_(trace_allocation_tracking_enabled()),
    traceback_capture_enabled_(tracking_enabled_ && trace_allocation_diagnostics_enabled()),
    skip_program_cache_(trace_allocation_skip_program_cache_enabled()) {
    // Aggregate allocation queries need every tracking-enabled allocator, even
    // when traceback diagnostics are disabled.
    if (tracking_enabled_) {
        register_traceback_allocator(this);
    }
}

namespace {

// The index of buffer_type in AllocatorImpl::regions_.
size_t region_index(BufferType buffer_type) {
    const auto index = static_cast<size_t>(buffer_type);
    TT_FATAL(index < enchantum::count<BufferType>, "Buffer type {} is out of range", index);
    return index;
}

}  // namespace

const BankedRegion& AllocatorImpl::region(BufferType buffer_type) const {
    const BankedRegion& found = regions_[region_index(buffer_type)];
    if (!found.manager) {
        TT_THROW("Unsupported buffer type!");
    }
    return found;
}

BankedRegion& AllocatorImpl::region(BufferType buffer_type) {
    return const_cast<BankedRegion&>(std::as_const(*this).region(buffer_type));
}

void AllocatorImpl::set_region(BufferType buffer_type, BankedRegion banked_region) {
    TT_FATAL(banked_region.manager, "The {} region has no bank manager", enchantum::to_string(buffer_type));
    BankedRegion& stored = regions_[region_index(buffer_type)];
    TT_FATAL(!stored.manager, "The {} region is already set", enchantum::to_string(buffer_type));
    stored = std::move(banked_region);
}

void AllocatorImpl::validate_bank_assignments() const {
    TT_ASSERT(region(BufferType::DRAM).layout.num_nodes() > 0);
    TT_ASSERT(region(BufferType::DRAM).layout.num_nodes() == config_->num_dram_channels);
    TT_ASSERT(region(BufferType::L1).layout.num_nodes() > 0);
}

void AllocatorImpl::init_one_bank_per_channel() {
    // Each DRAM bank is UNRESERVED | DRAM | TRACE, with the trace region at the top.
    const DeviceAddr per_bank_trace_size =
        trace_region_size_per_bank(config_->trace_region_size, config_->num_dram_channels);
    const DeviceAddr dram_bank_size = config_->dram_bank_size - config_->dram_unreserved_base - per_bank_trace_size;
    std::vector<int64_t> bank_offsets(config_->num_dram_channels);
    for (uint32_t channel_id = 0; channel_id < config_->num_dram_channels; channel_id++) {
        bank_offsets.at(channel_id) = static_cast<int32_t>(config_->dram_bank_offsets.at(channel_id));
    }
    // One bank per channel. The logical DRAM grid is one row, so channel c is the node {c, 0}. Storing the unused y
    // costs a few bytes per channel and lets DRAM share BankLayout with SRAM.
    BankLayout dram_layout = BankLayout::one_row(config_->num_dram_channels);
    set_region(
        BufferType::DRAM,
        BankedRegion{
            .manager = std::make_unique<BankManager>(
                BufferType::DRAM,
                bank_offsets,
                dram_bank_size,
                config_->dram_alignment,
                config_->dram_alignment,
                config_->dram_unreserved_base,
                config_->disable_interleaved),
            .layout = dram_layout,
        });
    // Trace buffers are allocated in this region (top-down).
    set_region(
        BufferType::TRACE,
        BankedRegion{
            .manager = std::make_unique<BankManager>(
                BufferType::TRACE,
                bank_offsets,
                per_bank_trace_size,
                config_->dram_alignment,
                config_->dram_alignment,
                config_->dram_unreserved_base + dram_bank_size,
                config_->disable_interleaved),
            .layout = std::move(dram_layout),
        });
}

void AllocatorImpl::verify_safe_allocation() const {
    if (!allocations_unsafe_ || allocation_context_contains("trace_storage")) {
        return;
    }

    // Emit at most once per host thread for the process lifetime, shared across all allocator instances.
    thread_local static bool warning_generated = false;
    if (!warning_generated) {
        log_warning(
            tt::LogMetal,
            "Allocating device buffers is potentially unsafe due to the existence of an active trace. These buffers "
            "may be corrupted once a trace is executed if they are not released before then. Use the trace allocation "
            "tracker to verify.");
        warning_generated = true;
    }
}

DeviceAddr AllocatorImpl::allocate_buffer(Buffer* buffer, const std::vector<OtherAllocator>& other_allocators) {
    // Read before this allocator's lock is taken: an allocator reading another's under its own lock while that one
    // places over the same chips would wait on it forever. Until this one is placed, the caller's
    // CrossAllocatorPlacement keeps the other allocators from placing at given addresses.
    const std::vector<RequestedRange> requested = this->requested_ranges(*buffer, other_allocators);
    std::lock_guard<std::mutex> lock(mutex_);
    DeviceAddr address = 0;
    auto size = buffer->aligned_size();
    auto page_size = buffer->aligned_page_size();
    auto buffer_type = buffer->buffer_type();
    auto bottom_up = buffer->impl().bottom_up();
    auto num_cores = buffer->num_cores();
    this->verify_safe_allocation();
    if (config_->disable_interleaved) {
        TT_FATAL(num_cores.has_value(), "Interleaved allocation is disabled, see validate_num_banks");
    }
    if (buffer_type == BufferType::L1_SMALL) {
        TT_FATAL(num_cores.has_value(), "L1_SMALL only supports sharded allocations, see validate_num_banks");
    }

    // Per-core allocation path: each core gets an independent address
    if (buffer->impl().per_core_allocation_) {
        TT_FATAL(
            config_->allocator_mode == AllocatorMode::HYBRID,
            "Per-core allocation requires AllocatorMode::HYBRID when opening the device");
        TT_FATAL(buffer_type == BufferType::L1, "per_core_allocation is only supported for L1 buffers");
        using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
        const std::vector<CoreCoord> cores = allocator::per_node_allocation_nodes(buffer->impl().shard_spec_);
        DeviceAddr alloc_size = buffer->aligned_size_per_bank();

        BankedRegion& l1 = region(BufferType::L1);
        BufferRecord record{
            .unique_id = buffer->unique_id(),
            .buffer_type = buffer_type,
            .per_core = true,
            .device_id = buffer->device()->id()};
        record.per_core_addresses.reserve(cores.size());
        std::unordered_map<CoreCoord, DeviceAddr> addrs;
        if (!requested.empty()) {
            this->allocate_per_core_l1_at(*buffer, requested);
            for (const RequestedRange& range : requested) {
                record.per_core_addresses.emplace_back(l1.layout.bank_ids(*range.core)->at(0), range.request.begin);
            }
            // Every core of the grid and no other has its address there, now placed: the request is the result.
            addrs = std::move(buffer->impl().requested_per_core_addresses_);
            buffer->impl().requested_per_core_addresses_.clear();
        } else {
            for (const auto& core : cores) {
                const auto* bank_ids = l1.layout.bank_ids(core);
                TT_FATAL(bank_ids != nullptr, "No L1 bank exists for core {}", core.str());
                auto bank_id = bank_ids->at(0);
                // PrefetcherPipe / persistent L1 sit outside BankManager. Per-core placement
                // must skip this core's persistent occupancy; lockstep uses the flattened
                // all-cores list below because it picks one address for every bank.
                const DeviceAddr core_address = l1.manager->allocate_buffer(
                    alloc_size,
                    page_size,
                    bottom_up,
                    config_->compute_grid,
                    /*num_shards=*/1,
                    AllocatorID{bank_id + 1},
                    persistent_l1_.occupied_ranges(core));
                addrs[core] = core_address;
                record.per_core_addresses.emplace_back(bank_id, core_address);
            }
        }
        buffer->impl().set_per_core_addresses(std::move(addrs));
        address = buffer->impl().per_core_addresses_.at(cores[0]);
        record.address = address;
        allocated_buffers_.insert_or_assign(buffer, std::move(record));
        if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
            this->record_allocation_if_unsafe(buffer);
        }
        return address;
    }

    switch (buffer_type) {
        case BufferType::L1: {
            // In HYBRID mode the per-core allocators hand out addresses this one cannot see, so
            // gather their occupied ranges and keep the lockstep address clear of them.
            //
            // By default that means every bank, since an op may reach the buffer on a core outside
            // its own shard grid; experimental/range_lockstep_allocation/buffer.hpp covers when a
            // buffer may instead be scanned against just the cores it occupies.
            //
            // Either way the scan spans devices: a mesh buffer holds the same address on all of them.
            const bool scope_to_own_cores =
                experimental::range_lockstep_allocation::is_range_lockstep_allocation(*buffer);
            const std::vector<CoreCoord> cores_to_scan =
                scope_to_own_cores ? allocator::range_lockstep_allocation_nodes(
                                         buffer->buffer_distribution_spec(), buffer->impl().shard_spec_)
                                   : std::vector<CoreCoord>{};

            // PrefetcherPipe / persistent L1 regions sit outside BankManager, so lockstep must avoid
            // them too. They stay unscoped under range lockstep: they are reservations this allocator
            // cannot attribute to a core, so there is no smaller set to narrow them to.
            std::vector<std::pair<DeviceAddr, DeviceAddr>> additional_ranges = persistent_l1_.occupied_ranges();
            if (!hybrid_device_allocators_.empty()) {
                using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
                auto gather_from = [&](const AllocatorImpl* dev_alloc, uint32_t bank_id) {
                    auto ranges = dev_alloc->get_l1_allocated_ranges(AllocatorID{bank_id + 1});
                    additional_ranges.insert(additional_ranges.end(), ranges.begin(), ranges.end());
                };

                for (auto* dev_alloc : hybrid_device_allocators_) {
                    if (!scope_to_own_cores) {
                        // Each device's own bank count: harvesting varies across a mesh, so the
                        // reference device's count would leave the extra banks of a less-harvested
                        // device unscanned. Pre-existing, kept in step with the narrowed branch.
                        const uint32_t num_l1_banks = dev_alloc->get_num_banks(BufferType::L1);
                        for (uint32_t bank_id = 0; bank_id < num_l1_banks; bank_id++) {
                            gather_from(dev_alloc, bank_id);
                        }
                        continue;
                    }
                    for (const auto& core : cores_to_scan) {
                        // Resolve the core in this device's own mapping. L1 bank ids are handed out
                        // per device, in worker-grid order over that device's ComputeAndStore cores,
                        // so a core's bank id here is not necessarily its bank id there once the
                        // compute/dispatch split or the harvesting differs across the mesh.
                        //
                        // A core with no bank contributes nothing: a service core claimed by fast
                        // dispatch is a legal shard core with real L1, but the allocator gives it no
                        // bank, so it holds no per-core ranges to avoid.
                        if (const auto* bank_ids = dev_alloc->find_bank_ids(BufferType::L1, core)) {
                            gather_from(dev_alloc, bank_ids->front());
                        }
                    }
                }
            }
            // The scan above only covers device allocators reachable from a mesh allocator. This
            // allocator's own per-core allocators are subtracted separately, through the dependency
            // graph, and that path is the only one a direct Buffer::create takes. Narrow it the same
            // way, or the same request would be range lockstep through a mesh and full lockstep
            // through a device.
            std::optional<std::unordered_set<uint32_t>> scoped_dependent_allocators;
            if (scope_to_own_cores) {
                scoped_dependent_allocators.emplace();
                for (const auto& core : cores_to_scan) {
                    if (const auto* bank_ids = this->find_bank_ids(BufferType::L1, core)) {
                        scoped_dependent_allocators->insert(bank_ids->front() + 1);
                    }
                }
            }
            // The loop above reaches only local devices; co-owning ranks' per-bank reservations
            // arrive here. compute_available_addresses() sorts and coalesces the combined list,
            // so unsorted and overlapping ranges are fine.
            additional_ranges.insert(
                additional_ranges.end(), hybrid_remote_occupied_ranges_.begin(), hybrid_remote_occupied_ranges_.end());
            if (!requested.empty()) {
                address = this->allocate_lockstep_l1_at(
                    *buffer, requested.front(), additional_ranges, scoped_dependent_allocators);
                break;
            }
            BankManager& l1_manager = *region(BufferType::L1).manager;
            address = l1_manager.allocate_buffer(
                size,
                page_size,
                bottom_up,
                config_->compute_grid,
                num_cores,
                BankManager::AllocatorDependencies::AllocatorID{0},
                additional_ranges,
                scoped_dependent_allocators);
            break;
        }
        case BufferType::DRAM: {
            if (!requested.empty()) {
                address = this->allocate_dram_at(*buffer, requested.front());
            } else {
                address = region(BufferType::DRAM)
                              .manager->allocate_buffer(size, page_size, bottom_up, config_->compute_grid, num_cores);
            }
            break;
        }
        default: {
            BankManager& manager = *region(buffer_type).manager;
            address = manager.allocate_buffer(size, page_size, bottom_up, config_->compute_grid, num_cores);
        }
    }
    allocated_buffers_.insert_or_assign(
        buffer, BufferRecord{.unique_id = buffer->unique_id(), .address = address, .buffer_type = buffer_type});
    if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
        this->record_allocation_if_unsafe(buffer);
    }
    return address;
}

void AllocatorImpl::deallocate_buffer(Buffer* buffer) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto address = buffer->address();
    auto buffer_type = buffer->buffer_type();

    // Per-core deallocation path
    if (buffer->impl().per_core_allocation_) {
        TT_FATAL(buffer_type == BufferType::L1, "per_core_allocation is only supported for L1 buffers");
        using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
        for (const auto& [core, addr] : buffer->impl().per_core_addresses_) {
            const auto* bank_ids = region(BufferType::L1).layout.bank_ids(core);
            TT_FATAL(bank_ids != nullptr, "No L1 bank exists for core {}", core.str());
            auto bank_id = bank_ids->at(0);
            region(BufferType::L1).manager->deallocate_buffer(addr, AllocatorID{bank_id + 1});
        }
        allocated_buffers_.erase(buffer);
        if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
            this->record_deallocation(buffer->unique_id());
        }
        return;
    }

    region(buffer_type).manager->deallocate_buffer(address);
    allocated_buffers_.erase(buffer);
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_deallocation(buffer->unique_id());
    }
}

void AllocatorImpl::deallocate_buffers() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (BankedRegion& banked_region : regions_) {
        if (banked_region.manager) {
            banked_region.manager->deallocate_all();
        }
    }
    this->mark_buffers_unplaced();
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_all_deallocations();
    }
}

void AllocatorImpl::set_hybrid_device_allocators(const std::vector<AllocatorImpl*>& device_allocators) {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_device_allocators_ = device_allocators;
}

void AllocatorImpl::clear_hybrid_device_allocators() {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_device_allocators_.clear();
}

void AllocatorImpl::set_hybrid_remote_occupied_ranges(std::vector<std::pair<DeviceAddr, DeviceAddr>> ranges) {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_remote_occupied_ranges_ = std::move(ranges);
}

void AllocatorImpl::clear_hybrid_remote_occupied_ranges() {
    std::lock_guard<std::mutex> lock(mutex_);
    hybrid_remote_occupied_ranges_.clear();
}

bool AllocatorImpl::try_begin_hybrid_allocation(const std::vector<AllocatorImpl*>& device_allocators) {
    bool expected = false;
    if (!hybrid_allocation_in_progress_.compare_exchange_strong(expected, true)) {
        return false;
    }
    set_hybrid_device_allocators(device_allocators);
    return true;
}

void AllocatorImpl::end_hybrid_allocation() {
    clear_hybrid_remote_occupied_ranges();
    clear_hybrid_device_allocators();
    hybrid_allocation_in_progress_.store(false);
}

std::vector<std::pair<DeviceAddr, DeviceAddr>> AllocatorImpl::get_l1_allocated_ranges(
    BankManager::AllocatorDependencies::AllocatorID allocator_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocator::coalesce(region(BufferType::L1).manager->get_allocated_ranges(allocator_id));
}

void AllocatorImpl::mirror_lockstep_allocation(DeviceAddr address, DeviceAddr size, size_t mesh_buffer_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    region(BufferType::L1).manager->mark_allocated(AllocatorID{0}, address, size);
    l1_mirrors_[address] = mesh_buffer_id;
}

void AllocatorImpl::unmirror_lockstep_allocation(DeviceAddr address) {
    std::lock_guard<std::mutex> lock(mutex_);
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    region(BufferType::L1).manager->mark_deallocated(AllocatorID{0}, address);
    l1_mirrors_.erase(address);
}

void AllocatorImpl::mark_buffers_unplaced() {
    for (BufferRecord& record : std::views::values(allocated_buffers_)) {
        record.placed = false;
    }
    l1_mirrors_.clear();
}

namespace {

// Those of `ranges`, the lockstep or DRAM allocations of an allocator, that overlap [begin, end), not named yet.
std::vector<AllocatorImpl::Occupant> lockstep_occupants(
    const std::vector<std::pair<DeviceAddr, DeviceAddr>>& ranges, DeviceAddr begin, DeviceAddr end) {
    std::vector<AllocatorImpl::Occupant> found;
    for (const auto& range : ranges) {
        if (begin < range.second && range.first < end) {
            found.push_back({.begin = range.first, .end = range.second});
        }
    }
    return found;
}

}  // namespace

std::optional<std::vector<CoreCoord>> AllocatorImpl::scoped_cores(const Buffer& buffer) {
    if (!experimental::range_lockstep_allocation::is_range_lockstep_allocation(buffer)) {
        return std::nullopt;
    }
    return allocator::range_lockstep_allocation_nodes(buffer.buffer_distribution_spec(), buffer.impl().shard_spec_);
}

std::vector<AllocatorImpl::RequestedRange> AllocatorImpl::requested_ranges(
    const Buffer& buffer, const std::vector<OtherAllocator>& other_allocators) const {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    const auto add_others = [](RequestedRange& range, const OtherAllocator& other, const std::vector<Occupant>& held) {
        for (const Occupant& occupant : held) {
            range.others.push_back(occupant);
            range.others.back().mesh_id = other.mesh_id;
        }
    };
    std::vector<RequestedRange> ranges;

    if (const auto& requested = buffer.impl().requested_address_) {
        const BufferType buffer_type = buffer.buffer_type();
        RequestedRange& range = ranges.emplace_back();
        range.request = region(buffer_type)
                            .manager->request_at(
                                *requested,
                                buffer.aligned_size(),
                                buffer.aligned_page_size(),
                                config_->compute_grid,
                                buffer.num_cores());
        const auto cores = scoped_cores(buffer);
        for (const OtherAllocator& other : other_allocators) {
            add_others(
                range,
                other,
                buffer_type == BufferType::DRAM
                    ? other.allocator->get_dram_occupants(range.request.begin, range.request.end)
                    : other.allocator->get_l1_occupants(range.request.begin, range.request.end, cores));
        }
        return ranges;
    }

    const auto& requested = buffer.impl().requested_per_core_addresses_;
    if (requested.empty()) {
        return ranges;
    }
    TT_FATAL(
        config_->allocator_mode == AllocatorMode::HYBRID,
        "Per-core allocation requires AllocatorMode::HYBRID when opening the device");
    // The whole request is checked before anything is placed: an address for each core of the shard grid, a bank on
    // each, and no address for a core outside it.
    const std::vector<CoreCoord> cores = allocator::per_node_allocation_nodes(buffer.impl().shard_spec_);
    const BankedRegion& l1 = region(BufferType::L1);
    ranges.reserve(cores.size());
    for (const auto& core : cores) {
        const auto* bank_ids = l1.layout.bank_ids(core);
        TT_FATAL(bank_ids != nullptr, "No L1 bank exists for core {}", core.str());
        const auto requested_address = requested.find(core);
        TT_FATAL(
            requested_address != requested.end(),
            "Per-core buffer {} has no address for core {} of its shard grid",
            buffer.unique_id(),
            core.str());
        ranges.push_back(
            {.core = core,
             .request = l1.manager->request_at(
                 requested_address->second,
                 buffer.aligned_size_per_bank(),
                 buffer.aligned_page_size(),
                 config_->compute_grid,
                 /*num_shards=*/1,
                 AllocatorID{bank_ids->at(0) + 1})});
    }
    TT_FATAL(
        requested.size() == ranges.size(),
        "Per-core buffer {} has addresses for {} cores, {} of them outside its shard grid of {} cores",
        buffer.unique_id(),
        requested.size(),
        requested.size() - ranges.size(),
        ranges.size());

    for (const OtherAllocator& other : other_allocators) {
        const auto held = other.allocator->get_core_l1_occupants(ranges);
        for (size_t index = 0; index < ranges.size(); index++) {
            add_others(ranges[index], other, held[index]);
        }
    }
    return ranges;
}

DeviceAddr AllocatorImpl::allocate_lockstep_l1_at(
    const Buffer& buffer,
    const RequestedRange& range,
    const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges,
    const std::optional<std::unordered_set<uint32_t>>& scoped_dependent_allocators) {
    const auto& request = range.request;
    const bool placed =
        range.others.empty() &&
        region(BufferType::L1)
            .manager->allocate_buffer_at(request, additional_occupied_ranges, scoped_dependent_allocators);
    TT_FATAL(
        placed,
        "Cannot allocate L1 buffer {} at {:#x}: [{:#x}, {:#x}) is not free on every bank it takes. {}",
        buffer.unique_id(),
        request.begin,
        request.begin,
        request.end,
        this->describe_occupants(
            this->own_l1_occupants(request.begin, request.end, scoped_cores(buffer), /*persistent_on_every_core=*/true),
            range.others,
            BufferType::L1));
    return request.begin;
}

void AllocatorImpl::allocate_per_core_l1_at(const Buffer& buffer, const std::vector<RequestedRange>& ranges) {
    BankManager& l1_manager = *region(BufferType::L1).manager;
    size_t placed = 0;
    try {
        for (const RequestedRange& range : ranges) {
            const auto& request = range.request;
            const CoreCoord& core = range.core.value();
            const bool free =
                range.others.empty() && l1_manager.allocate_buffer_at(request, persistent_l1_.occupied_ranges(core));
            TT_FATAL(
                free,
                "Cannot allocate per-core L1 buffer {} at {:#x} on core {}: [{:#x}, {:#x}) is not free. {}",
                buffer.unique_id(),
                request.begin,
                core.str(),
                request.begin,
                request.end,
                this->describe_occupants(
                    this->own_l1_occupants(request.begin, request.end, std::vector<CoreCoord>{core}),
                    range.others,
                    BufferType::L1));
            placed++;
        }
    } catch (...) {
        for (size_t index = 0; index < placed; index++) {
            l1_manager.deallocate_buffer(ranges[index].request.begin, ranges[index].request.allocator_id);
        }
        throw;
    }
}

DeviceAddr AllocatorImpl::allocate_dram_at(const Buffer& buffer, const RequestedRange& range) {
    const auto& request = range.request;
    const bool placed = range.others.empty() && region(BufferType::DRAM).manager->allocate_buffer_at(request);
    TT_FATAL(
        placed,
        "Cannot allocate DRAM buffer {} at {:#x}: [{:#x}, {:#x}) is not free on every bank it takes. {}",
        buffer.unique_id(),
        request.begin,
        request.begin,
        request.end,
        this->describe_occupants(this->own_dram_occupants(request.begin, request.end), range.others, BufferType::DRAM));
    return request.begin;
}

std::string AllocatorImpl::Occupant::describe() const {
    const std::string of_mesh = mesh_id.has_value() ? fmt::format(" of mesh {}", *mesh_id) : "";
    switch (kind) {
        case Kind::Lockstep:
            if (buffer_id.has_value()) {
                return fmt::format("buffer {} at [{:#x}, {:#x}) on every bank{}", *buffer_id, begin, end, of_mesh);
            }
            return fmt::format("a lockstep allocation at [{:#x}, {:#x}) on every bank{}", begin, end, of_mesh);
        case Kind::Mirrored:
            return fmt::format("MeshBuffer {}'s lockstep allocation at [{:#x}, {:#x})", buffer_id.value(), begin, end);
        case Kind::PerCore:
            if (buffer_id.has_value()) {
                return fmt::format(
                    "per-core buffer {} at [{:#x}, {:#x}) on {} {} core {}",
                    *buffer_id,
                    begin,
                    end,
                    mesh_id.has_value() ? "mesh" : "device",
                    mesh_id.value_or(device_id.value()),
                    core.value().str());
            }
            return fmt::format(
                "a per-core allocation at [{:#x}, {:#x}) on core {}{}", begin, end, core.value().str(), of_mesh);
        case Kind::Persistent: return fmt::format("persistent L1 at [{:#x}, {:#x}){}", begin, end, of_mesh);
    }
    TT_THROW("Unknown occupant kind {}", static_cast<int>(kind));
}

bool AllocatorImpl::Occupant::same_allocation(const Occupant& other) const {
    return *this == other || (buffer_id.has_value() && buffer_id == other.buffer_id && begin == other.begin &&
                              device_id == other.device_id && core == other.core);
}

std::vector<AllocatorImpl::Occupant> AllocatorImpl::get_l1_occupants(
    DeviceAddr begin, DeviceAddr end, const std::optional<std::vector<CoreCoord>>& cores) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return this->own_l1_occupants(begin, end, cores, /*persistent_on_every_core=*/true);
}

std::vector<std::vector<AllocatorImpl::Occupant>> AllocatorImpl::get_core_l1_occupants(
    const std::vector<RequestedRange>& ranges) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto lockstep = region(BufferType::L1).manager->get_allocated_ranges();
    std::vector<std::vector<Occupant>> found;
    found.reserve(ranges.size());
    for (const RequestedRange& range : ranges) {
        const CoreCoord& core = range.core.value();
        std::vector<Occupant>& held = found.emplace_back();
        // A lockstep allocation is on the banks of its allocator, which need not have one on this core.
        if (this->has_bank(BufferType::L1, core)) {
            held = lockstep_occupants(lockstep, range.request.begin, range.request.end);
        }
        const auto on_core =
            this->find_core_l1_occupants(range.request.begin, range.request.end, std::vector<CoreCoord>{core});
        held.insert(held.end(), on_core.begin(), on_core.end());
    }
    this->name_occupants(found, BufferType::L1);
    return found;
}

std::vector<AllocatorImpl::Occupant> AllocatorImpl::own_l1_occupants(
    DeviceAddr begin,
    DeviceAddr end,
    const std::optional<std::vector<CoreCoord>>& cores,
    bool persistent_on_every_core) const {
    std::vector<Occupant> found =
        lockstep_occupants(region(BufferType::L1).manager->get_allocated_ranges(), begin, end);
    const auto on_cores = this->find_core_l1_occupants(begin, end, cores, persistent_on_every_core);
    found.insert(found.end(), on_cores.begin(), on_cores.end());
    this->name_occupants({&found, 1}, BufferType::L1);
    return found;
}

std::vector<AllocatorImpl::Occupant> AllocatorImpl::find_core_l1_occupants(
    DeviceAddr begin,
    DeviceAddr end,
    const std::optional<std::vector<CoreCoord>>& cores,
    bool persistent_on_every_core) const {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    const auto overlaps = [&](const std::pair<DeviceAddr, DeviceAddr>& range) {
        return range.first < end && begin < range.second;
    };

    std::vector<Occupant> found;
    const BankedRegion& l1 = region(BufferType::L1);
    // Per-core allocators exist only in HYBRID mode: the bank of each of `cores`, or every bank.
    std::vector<uint32_t> bank_ids;
    if (config_->allocator_mode == AllocatorMode::HYBRID) {
        if (cores.has_value()) {
            for (const auto& core : *cores) {
                if (const auto* core_bank_ids = l1.layout.bank_ids(core)) {
                    bank_ids.push_back(core_bank_ids->front());
                }
            }
        } else {
            bank_ids.resize(l1.manager->num_banks());
            std::iota(bank_ids.begin(), bank_ids.end(), 0);
        }
    }
    for (const uint32_t bank_id : bank_ids) {
        const std::optional<NodeCoord> core = l1.layout.node(bank_id);
        if (!core.has_value()) {
            continue;
        }
        for (const auto& range : l1.manager->get_allocated_ranges(AllocatorID{bank_id + 1})) {
            if (overlaps(range)) {
                found.push_back(
                    {.begin = range.first, .end = range.second, .kind = Occupant::Kind::PerCore, .core = *core});
            }
        }
    }

    std::vector<std::pair<DeviceAddr, DeviceAddr>> persistent;
    if (persistent_on_every_core || !cores.has_value()) {
        persistent = persistent_l1_.occupied_ranges();
    } else {
        for (const auto& core : *cores) {
            const auto on_core = persistent_l1_.occupied_ranges(core);
            persistent.insert(persistent.end(), on_core.begin(), on_core.end());
        }
    }
    for (const auto& range : allocator::coalesce(persistent)) {
        if (overlaps(range)) {
            found.push_back({.begin = range.first, .end = range.second, .kind = Occupant::Kind::Persistent});
        }
    }
    return found;
}

std::vector<AllocatorImpl::Occupant> AllocatorImpl::get_dram_occupants(DeviceAddr begin, DeviceAddr end) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return this->own_dram_occupants(begin, end);
}

std::vector<AllocatorImpl::Occupant> AllocatorImpl::own_dram_occupants(DeviceAddr begin, DeviceAddr end) const {
    std::vector<Occupant> found =
        lockstep_occupants(region(BufferType::DRAM).manager->get_allocated_ranges(), begin, end);
    this->name_occupants({&found, 1}, BufferType::DRAM);
    return found;
}

void AllocatorImpl::name_occupants(std::span<std::vector<Occupant>> found, BufferType buffer_type) const {
    // By allocator id, 0 for a lockstep allocation and the bank id + 1 for a per-core one, and address. One allocation
    // can be in several of `found`.
    std::multimap<std::pair<uint32_t, DeviceAddr>, Occupant*> unnamed;
    for (std::vector<Occupant>& occupants : found) {
        for (Occupant& occupant : occupants) {
            if (occupant.kind == Occupant::Kind::Persistent) {
                continue;
            }
            const uint32_t allocator_id =
                occupant.core.has_value() ? region(buffer_type).layout.bank_ids(*occupant.core)->front() + 1 : 0;
            unnamed.emplace(std::pair{allocator_id, occupant.begin}, &occupant);
        }
    }
    if (unnamed.empty()) {
        return;
    }
    const auto name = [&](uint32_t allocator_id, DeviceAddr address, const Occupant& holder) {
        const auto [first, last] = unnamed.equal_range({allocator_id, address});
        for (auto it = first; it != last; ++it) {
            Occupant& occupant = *it->second;
            // Two can share an address: a buffer that outlives deallocate_buffers() or override_state() frees, when
            // destroyed, whatever has been placed at its address since. The range is then the later one's.
            if (!occupant.buffer_id.has_value() || *occupant.buffer_id < holder.buffer_id) {
                occupant.kind = holder.kind;
                occupant.buffer_id = holder.buffer_id;
                occupant.device_id = holder.device_id;
            }
        }
    };
    if (buffer_type == BufferType::L1) {
        for (const auto& [address, mesh_buffer_id] : l1_mirrors_) {
            name(0, address, {.kind = Occupant::Kind::Mirrored, .buffer_id = mesh_buffer_id});
        }
    }
    for (const BufferRecord& record : std::views::values(allocated_buffers_)) {
        if (!record.placed || record.buffer_type != buffer_type) {
            continue;
        }
        if (!record.per_core) {
            name(0, record.address, {.kind = Occupant::Kind::Lockstep, .buffer_id = record.unique_id});
            continue;
        }
        for (const auto& [bank_id, address] : record.per_core_addresses) {
            name(
                bank_id + 1,
                address,
                {.kind = Occupant::Kind::PerCore, .buffer_id = record.unique_id, .device_id = record.device_id});
        }
    }
}

std::string AllocatorImpl::describe_occupants(
    std::vector<Occupant> occupants, const std::vector<Occupant>& others, BufferType buffer_type) const {
    for (const Occupant& other : others) {
        const auto same = [&](const Occupant& occupant) { return occupant.same_allocation(other); };
        if (std::none_of(occupants.begin(), occupants.end(), same)) {
            occupants.push_back(other);
        }
    }
    if (occupants.empty()) {
        const bool l1 = buffer_type == BufferType::L1;
        return fmt::format(
            "Nothing is allocated there: the range is not within the {} B per bank this allocator hands out from "
            "{:#x}, or lies {}in a shrunk part of it.",
            region(buffer_type).manager->bank_size(),
            l1 ? config_->l1_unreserved_base : config_->dram_unreserved_base,
            l1 ? "below the interleaved address limit or " : "");
    }
    std::string text = "Held by:";
    for (const Occupant& occupant : occupants) {
        text += fmt::format(" {};", occupant.describe());
    }
    text.pop_back();
    return text;
}

std::unordered_set<Buffer*> AllocatorImpl::get_allocated_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto buffers = std::views::keys(allocated_buffers_);
    return {buffers.begin(), buffers.end()};
}

size_t AllocatorImpl::get_num_allocated_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_buffers_.size();
}

std::vector<std::pair<DeviceAddr, DeviceAddr>> AllocatorImpl::get_dram_allocations() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(BufferType::DRAM).manager->get_allocated_ranges();
}

bool AllocatorImpl::is_buffer_allocated_at(size_t unique_id, DeviceAddr address) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::ranges::any_of(std::views::values(allocated_buffers_), [&](const BufferRecord& record) {
        return record.unique_id == unique_id && record.address == address;
    });
}

uint32_t AllocatorImpl::get_num_banks(const BufferType& buffer_type) const {
    // Don't lock mutex_ because the number of banks is a constant and does not change.
    return region(buffer_type).manager->num_banks();
}

DeviceAddr AllocatorImpl::get_bank_size(const BufferType& buffer_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(buffer_type).manager->bank_size();
}

// Reject reserved, misaligned and out-of-range SRAM before constructing addressed buffers.
void AllocatorImpl::validate_l1_range(DeviceAddr address, DeviceAddr size, BufferType buffer_type) const {
    TT_FATAL(
        buffer_type == BufferType::L1 || buffer_type == BufferType::L1_SMALL,
        "SRAM range validation requires an L1 buffer type");
    const DeviceAddr base =
        buffer_type == BufferType::L1 ? config_->l1_unreserved_base : config_->worker_l1_size - config_->l1_small_size;
    const DeviceAddr end = base + get_bank_size(buffer_type);
    TT_FATAL(address % config_->l1_alignment == 0, "SRAM address must be aligned");
    TT_FATAL(address >= base && address <= end && size <= end - address, "SRAM range is outside allocatable L1");
}

uint32_t AllocatorImpl::get_dram_channel_from_bank_id(uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::optional<NodeCoord> node = region(BufferType::DRAM).layout.node(bank_id);
    TT_FATAL(node.has_value(), "No DRAM bank exists with id {}", bank_id);
    return static_cast<uint32_t>(node->x);
}

CoreCoord AllocatorImpl::get_logical_core_from_bank_id(uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::optional<NodeCoord> node = region(BufferType::L1).layout.node(bank_id);
    TT_FATAL(node.has_value(), "No L1 bank exists with id {}", bank_id);
    return *node;
}

int32_t AllocatorImpl::get_bank_offset(BufferType buffer_type, uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(buffer_type).manager->bank_offset(bank_id);
}

const std::vector<uint32_t>& AllocatorImpl::get_bank_ids_from_dram_channel(uint32_t dram_channel) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto* bank_ids = region(BufferType::DRAM).layout.bank_ids(NodeCoord{dram_channel, 0});
    if (bank_ids == nullptr) {
        TT_THROW("No DRAM bank exists for DRAM channel {}", dram_channel);
    }
    return *bank_ids;
}

const std::vector<uint32_t>& AllocatorImpl::get_bank_ids_from_logical_core(
    BufferType buffer_type, const CoreCoord& logical_core) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto* bank_ids = region(buffer_type).layout.bank_ids(logical_core);
    if (bank_ids == nullptr) {
        TT_THROW("No {} bank exists for core {}", enchantum::to_string(buffer_type), logical_core.str());
    }
    return *bank_ids;
}

const std::vector<uint32_t>* AllocatorImpl::find_bank_ids(BufferType buffer_type, const CoreCoord& logical_core) const {
    // Don't lock mutex_ because regions_ is populated during init and is not mutated afterwards,
    // the same reasoning get_num_banks() relies on.
    // A buffer type without a region has an empty layout.
    return regions_[region_index(buffer_type)].layout.bank_ids(logical_core);
}

bool AllocatorImpl::has_bank(BufferType buffer_type, const CoreCoord& logical_core) const {
    return this->find_bank_ids(buffer_type, logical_core) != nullptr;
}

const AllocatorConfig& AllocatorImpl::get_config() const { return *config_; }

uint32_t AllocatorImpl::get_alignment(BufferType buffer_type) const {
    switch (buffer_type) {
        case BufferType::DRAM:
        case BufferType::TRACE: return config_->dram_alignment;
        case BufferType::L1:
        case BufferType::L1_SMALL: return config_->l1_alignment;
        default: {
            TT_THROW("Unsupported buffer type!");
        }
    }
}

size_t AllocatorImpl::get_worker_l1_size() const { return config_->worker_l1_size; }

DeviceAddr AllocatorImpl::get_base_allocator_addr(const HalMemType& mem_type) const {
    switch (mem_type) {
        case HalMemType::DRAM: return config_->dram_unreserved_base;
        case HalMemType::L1: return config_->l1_unreserved_base;
        default: {
            TT_THROW("Allocator does not support allocating in {}", enchantum::to_string(mem_type));
        }
    }
    return 0;
}

Statistics AllocatorImpl::get_statistics(const BufferType& buffer_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(buffer_type).manager->get_statistics();
}

MemoryBlockTable AllocatorImpl::get_memory_block_table(const BufferType& buffer_type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(buffer_type).manager->get_memory_block_table();
}

void AllocatorImpl::dump_memory_blocks(const BufferType& buffer_type, std::ostream& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    region(buffer_type).manager->dump_blocks(out);
}

std::optional<DeviceAddr> AllocatorImpl::get_lowest_occupied_l1_address(uint32_t bank_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // l1_manager always sits below l1_small_manager in the address space, so there is no need to check l1_small_manager
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    auto lowest = region(BufferType::L1).manager->lowest_occupied_address(bank_id, AllocatorID{0});
    // In HYBRID mode, also check this bank's per-core allocator (AllocatorID{bank_id + 1}), since it may
    // have occupied a lower address range in this bank.
    if (config_->allocator_mode == AllocatorMode::HYBRID) {
        auto per_core = region(BufferType::L1).manager->lowest_occupied_address(bank_id, AllocatorID{bank_id + 1});
        if (per_core.has_value()) {
            lowest = lowest.has_value() ? std::make_optional(std::min(*lowest, *per_core)) : per_core;
        }
    }
    return lowest;
}

void AllocatorImpl::shrink_allocator_size(const BufferType& buffer_type, DeviceAddr shrink_size, bool bottom_up) {
    std::lock_guard<std::mutex> lock(mutex_);
    region(buffer_type).manager->shrink_size(shrink_size, bottom_up);
}

void AllocatorImpl::reset_allocator_size(const BufferType& buffer_type) {
    std::lock_guard<std::mutex> lock(mutex_);
    region(buffer_type).manager->reset_size();
}

void AllocatorImpl::begin_dram_high_water_mark_tracking() {
    std::lock_guard<std::mutex> lock(mutex_);
    region(BufferType::DRAM).manager->begin_high_water_mark_tracking();
}

DeviceAddr AllocatorImpl::end_dram_high_water_mark_tracking() {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(BufferType::DRAM).manager->end_high_water_mark_tracking();
}

DeviceAddr AllocatorImpl::get_dram_high_water_mark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(BufferType::DRAM).manager->get_high_water_mark();
}

DeviceAddr AllocatorImpl::get_dram_allocation_high_water_mark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(BufferType::DRAM).manager->get_allocation_high_water_mark();
}

DeviceAddr AllocatorImpl::get_dram_deletion_high_water_mark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return region(BufferType::DRAM).manager->get_deletion_high_water_mark();
}

void AllocatorImpl::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (BankedRegion& banked_region : regions_) {
        if (banked_region.manager) {
            banked_region.manager->clear();
        }
    }
    this->mark_buffers_unplaced();
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_all_deallocations();
    }
}

void AllocatorConfig::reset() {
    dram_bank_offsets.clear();
    core_type_from_noc_coord_table.clear();
    worker_log_to_virtual_routing_x.clear();
    worker_log_to_virtual_routing_y.clear();
    l1_bank_remap.clear();
}

AllocatorImpl::~AllocatorImpl() {
    if (tracking_enabled_) {
        unregister_traceback_allocator(this);
    }
    this->clear_trace_allocation_state();

    // A derived constructor may throw before every region has its bank manager.
    for (BankedRegion& banked_region : regions_) {
        if (banked_region.manager) {
            banked_region.manager->clear();
        }
    }
    allocated_buffers_.clear();
}

AllocatorState AllocatorImpl::extract_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const BufferRecord& record : std::views::values(allocated_buffers_)) {
        TT_FATAL(!record.per_core, "extract_state does not yet support per-core L1 allocations");
    }

    std::unordered_map<BufferType, AllocatorState::BufferTypeState> states_per_buffer_type;

    for (size_t index = 0; index < regions_.size(); index++) {
        const BankedRegion& banked_region = regions_[index];
        if (banked_region.manager) {
            states_per_buffer_type[static_cast<BufferType>(index)] =
                banked_region.manager->extract_state(BankManager::AllocatorDependencies::AllocatorID{0});
        }
    }

    return AllocatorState(std::move(states_per_buffer_type));
}

void AllocatorImpl::override_state(const AllocatorState& state) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const BufferRecord& record : std::views::values(allocated_buffers_)) {
        TT_FATAL(!record.per_core, "override_state does not yet support per-core L1 allocations");
    }

    // Clear all buffer types
    for (BankedRegion& banked_region : regions_) {
        if (banked_region.manager) {
            banked_region.manager->deallocate_all();
        }
    }
    l1_mirrors_.clear();
    if (tracking_enabled_ && !unsafe_allocation_contexts_.empty()) [[unlikely]] {
        this->record_all_deallocations();
    }
    allocated_buffers_.clear();

    // Apply state for each buffer type
    for (const auto& [buffer_type, type_state] : state.get_states_per_buffer_type()) {
        if (buffer_type == BufferType::SYSTEM_MEMORY) {
            TT_THROW("Unsupported buffer type: {}", enchantum::to_string(buffer_type));
        }
        region(buffer_type).manager->override_state(type_state, BankManager::AllocatorDependencies::AllocatorID{0});
    }
}

const std::unique_ptr<Allocator>& AllocatorImpl::view() const { return view_; };

namespace detail {

DeviceAddr calculate_bank_size_spread(
    DeviceAddr size_bytes, DeviceAddr page_size_bytes, uint32_t num_banks, uint32_t alignment_bytes) {
    TT_ASSERT(
        page_size_bytes == 0 ? size_bytes == 0 : size_bytes % page_size_bytes == 0,
        "Page size {} should be divisible by buffer size {}",
        page_size_bytes,
        size_bytes);
    DeviceAddr num_pages = page_size_bytes == 0 ? 0 : size_bytes / page_size_bytes;
    DeviceAddr num_equally_distributed_pages = num_pages == 0 ? 0 : 1 + ((num_pages - 1) / num_banks);
    return num_equally_distributed_pages * round_up(page_size_bytes, static_cast<DeviceAddr>(alignment_bytes));
}

}  // namespace detail

// External facing Allocator
Allocator::Allocator(AllocatorImpl* _impl) : impl_(_impl) {}

void Allocator::deallocate_buffers() { impl_->deallocate_buffers(); }

std::unordered_set<Buffer*> Allocator::get_allocated_buffers() const { return impl_->get_allocated_buffers(); }

uint32_t Allocator::get_num_banks(const BufferType& buffer_type) const { return impl_->get_num_banks(buffer_type); }

DeviceAddr Allocator::get_bank_size(const BufferType& buffer_type) const { return impl_->get_bank_size(buffer_type); }

CoreCoord Allocator::get_logical_core_from_bank_id(uint32_t bank_id) const {
    return impl_->get_logical_core_from_bank_id(bank_id);
}

int32_t Allocator::get_bank_offset(BufferType buffer_type, uint32_t bank_id) const {
    return impl_->get_bank_offset(buffer_type, bank_id);
}

const std::vector<uint32_t>& Allocator::get_bank_ids_from_logical_core(
    BufferType buffer_type, const CoreCoord& logical_core) const {
    return impl_->get_bank_ids_from_logical_core(buffer_type, logical_core);
}

DeviceAddr Allocator::get_base_allocator_addr(const HalMemType& mem_type) const {
    return impl_->get_base_allocator_addr(mem_type);
}

uint32_t Allocator::get_alignment(BufferType buffer_type) const { return impl_->get_alignment(buffer_type); }

Statistics Allocator::get_statistics(const BufferType& buffer_type) const { return impl_->get_statistics(buffer_type); }

size_t Allocator::get_worker_l1_size() const { return impl_->get_worker_l1_size(); }

}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental {

void synchronize_allocator_state(Allocator* target, const std::vector<Allocator*>& sources) {
    AllocatorState merged_state;
    for (auto* source : sources) {
        merged_state.merge(source->impl().extract_state());
    }
    target->impl().override_state(merged_state);
}

}  // namespace tt::tt_metal::experimental

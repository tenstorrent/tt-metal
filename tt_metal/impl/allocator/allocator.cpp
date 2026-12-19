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
#include <mutex>
#include <optional>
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

DeviceAddr AllocatorImpl::allocate_buffer(Buffer* buffer) {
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
        std::unordered_map<CoreCoord, DeviceAddr> addrs;
        if (!buffer->impl().requested_per_core_addresses_.empty()) {
            addrs = this->allocate_per_core_l1_at(*buffer, cores, alloc_size, page_size);
        } else {
            for (const auto& core : cores) {
                const auto* bank_ids = l1.layout.bank_ids(core);
                TT_FATAL(bank_ids != nullptr, "No L1 bank exists for core {}", core.str());
                auto bank_id = bank_ids->at(0);
                // PrefetcherPipe / persistent L1 sit outside BankManager. Per-core placement
                // must skip this core's persistent occupancy; lockstep uses the flattened
                // all-cores list below because it picks one address for every bank.
                addrs[core] = l1.manager->allocate_buffer(
                    alloc_size,
                    page_size,
                    bottom_up,
                    config_->compute_grid,
                    /*num_shards=*/1,
                    AllocatorID{bank_id + 1},
                    persistent_l1_.occupied_ranges(core));
            }
        }
        buffer->impl().set_per_core_addresses(std::move(addrs));
        allocated_buffers_.insert(buffer);
        if (tracking_enabled_ && !unsafe_tracked_ids_by_manager_and_trace_.empty()) [[unlikely]] {
            this->record_allocation_if_unsafe(buffer);
        }
        return buffer->impl().per_core_addresses_.at(cores[0]);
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
            if (buffer->impl().requested_address_.has_value()) {
                address = this->allocate_lockstep_l1_at(
                    *buffer,
                    std::move(additional_ranges),
                    scoped_dependent_allocators,
                    scope_to_own_cores ? std::optional<std::vector<CoreCoord>>(cores_to_scan) : std::nullopt);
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
        default: {
            BankManager& manager = *region(buffer_type).manager;
            address = manager.allocate_buffer(size, page_size, bottom_up, config_->compute_grid, num_cores);
        }
    }
    allocated_buffers_.insert(buffer);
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

void AllocatorImpl::mirror_lockstep_allocation(DeviceAddr address, DeviceAddr size) {
    std::lock_guard<std::mutex> lock(mutex_);
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    region(BufferType::L1).manager->mark_allocated(AllocatorID{0}, address, size);
}

void AllocatorImpl::unmirror_lockstep_allocation(DeviceAddr address) {
    std::lock_guard<std::mutex> lock(mutex_);
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    region(BufferType::L1).manager->mark_deallocated(AllocatorID{0}, address);
}

DeviceAddr AllocatorImpl::allocate_lockstep_l1_at(
    const Buffer& buffer,
    std::vector<std::pair<DeviceAddr, DeviceAddr>> additional_occupied_ranges,
    const std::optional<std::unordered_set<uint32_t>>& scoped_dependent_allocators,
    const std::optional<std::vector<CoreCoord>>& scoped_cores) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    const DeviceAddr address = *buffer.impl().requested_address_;
    // A mesh allocator mirrors the allocation onto its devices' lockstep allocators once placed, so the range must be
    // free there too: they also hold their devices' own lockstep allocations and other meshes' mirrors.
    for (const AllocatorImpl* dev_alloc : hybrid_device_allocators_) {
        const auto ranges = dev_alloc->get_l1_allocated_ranges(AllocatorID{0});
        additional_occupied_ranges.insert(additional_occupied_ranges.end(), ranges.begin(), ranges.end());
    }
    const BankManager::Placement placement = region(BufferType::L1)
                                                 .manager->allocate_buffer_at(
                                                     address,
                                                     buffer.aligned_size(),
                                                     buffer.aligned_page_size(),
                                                     config_->compute_grid,
                                                     buffer.num_cores(),
                                                     AllocatorID{0},
                                                     additional_occupied_ranges,
                                                     scoped_dependent_allocators);
    TT_FATAL(
        placement.placed,
        "Cannot allocate L1 buffer {} at {:#x}: [{:#x}, {:#x}) is not free on every bank it takes. {}",
        buffer.unique_id(),
        address,
        placement.begin,
        placement.end,
        this->describe_l1_occupants(placement.begin, placement.end, scoped_cores, /*persistent_on_every_core=*/true));
    return address;
}

std::unordered_map<CoreCoord, DeviceAddr> AllocatorImpl::allocate_per_core_l1_at(
    const Buffer& buffer, const std::vector<CoreCoord>& cores, DeviceAddr size_per_core, DeviceAddr page_size) {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    const auto& requested = buffer.impl().requested_per_core_addresses_;
    const std::unordered_set<CoreCoord> shard_cores(cores.begin(), cores.end());
    for (const auto& [core, address] : requested) {
        TT_FATAL(
            shard_cores.contains(core),
            "Per-core buffer {} has an address for core {}, which is not in its shard grid",
            buffer.unique_id(),
            core.str());
    }

    BankedRegion& l1 = region(BufferType::L1);
    std::vector<std::pair<CoreCoord, AllocatorID>> placed;
    std::unordered_map<CoreCoord, DeviceAddr> addresses;
    try {
        for (const auto& core : cores) {
            const auto* bank_ids = l1.layout.bank_ids(core);
            TT_FATAL(bank_ids != nullptr, "No L1 bank exists for core {}", core.str());
            const auto requested_address = requested.find(core);
            TT_FATAL(
                requested_address != requested.end(),
                "Per-core buffer {} has no address for core {} of its shard grid",
                buffer.unique_id(),
                core.str());
            const AllocatorID allocator_id{bank_ids->at(0) + 1};
            const BankManager::Placement placement = l1.manager->allocate_buffer_at(
                requested_address->second,
                size_per_core,
                page_size,
                config_->compute_grid,
                /*num_shards=*/1,
                allocator_id,
                persistent_l1_.occupied_ranges(core));
            TT_FATAL(
                placement.placed,
                "Cannot allocate per-core L1 buffer {} at {:#x} on core {}: [{:#x}, {:#x}) is not free. {}",
                buffer.unique_id(),
                requested_address->second,
                core.str(),
                placement.begin,
                placement.end,
                this->describe_l1_occupants(placement.begin, placement.end, std::vector<CoreCoord>{core}));
            placed.emplace_back(core, allocator_id);
            addresses.emplace(core, requested_address->second);
        }
    } catch (...) {
        for (const auto& [core, allocator_id] : placed) {
            l1.manager->deallocate_buffer(addresses.at(core), allocator_id);
        }
        throw;
    }
    return addresses;
}

std::string AllocatorImpl::L1Occupant::describe() const {
    switch (kind) {
        case Kind::Lockstep:
            return fmt::format("buffer {} at [{:#x}, {:#x}) on every bank", buffer_id.value(), begin, end);
        case Kind::Mirrored: return fmt::format("a MeshBuffer's lockstep allocation at [{:#x}, {:#x})", begin, end);
        case Kind::PerCore:
            if (buffer_id.has_value()) {
                return fmt::format(
                    "per-core buffer {} at [{:#x}, {:#x}) on device {} core {}",
                    *buffer_id,
                    begin,
                    end,
                    device_id.value(),
                    core.value().str());
            }
            return fmt::format("a per-core allocation at [{:#x}, {:#x}) on core {}", begin, end, core.value().str());
        case Kind::Persistent: return fmt::format("persistent L1 at [{:#x}, {:#x})", begin, end);
        case Kind::CoOwnerPerCore:
            return fmt::format(
                "a per-core allocation at [{:#x}, {:#x}) on a device a co-owning rank drives", begin, end);
    }
    TT_THROW("Unknown L1 occupant kind {}", static_cast<int>(kind));
}

std::vector<AllocatorImpl::L1Occupant> AllocatorImpl::get_l1_occupants(
    DeviceAddr begin, DeviceAddr end, const std::optional<std::vector<CoreCoord>>& cores) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return this->own_l1_occupants(begin, end, cores);
}

std::vector<AllocatorImpl::L1Occupant> AllocatorImpl::own_l1_occupants(
    DeviceAddr begin,
    DeviceAddr end,
    const std::optional<std::vector<CoreCoord>>& cores,
    bool persistent_on_every_core) const {
    using AllocatorID = BankManager::AllocatorDependencies::AllocatorID;
    const auto overlaps = [&](const std::pair<DeviceAddr, DeviceAddr>& range) {
        return range.first < end && begin < range.second;
    };
    std::unordered_map<DeviceAddr, const Buffer*> lockstep_buffers;
    std::unordered_map<CoreCoord, std::unordered_map<DeviceAddr, const Buffer*>> per_core_buffers;
    for (const Buffer* buffer : allocated_buffers_) {
        if (buffer->buffer_type() != BufferType::L1) {
            continue;
        }
        if (!buffer->impl().per_core_allocation_) {
            // The buffer takes its address once allocate_buffer returns, so one another thread is allocating has none
            // yet; its range is reported unnamed.
            if (buffer->is_allocated()) {
                lockstep_buffers.emplace(buffer->address(), buffer);
            }
            continue;
        }
        for (const auto& [core, address] : buffer->impl().per_core_addresses_) {
            per_core_buffers[core].emplace(address, buffer);
        }
    }

    // The ranges come from the allocators, which know each allocation's rounded size; the buffers only name them.
    std::vector<L1Occupant> found;
    const BankedRegion& l1 = region(BufferType::L1);
    for (const auto& range : l1.manager->get_allocated_ranges(AllocatorID{0})) {
        if (!overlaps(range)) {
            continue;
        }
        const auto buffer = lockstep_buffers.find(range.first);
        if (buffer != lockstep_buffers.end()) {
            found.push_back(
                {.begin = range.first,
                 .end = range.second,
                 .kind = L1Occupant::Kind::Lockstep,
                 .allocator_id = 0,
                 .buffer_id = buffer->second->unique_id()});
        } else {
            found.push_back(
                {.begin = range.first, .end = range.second, .kind = L1Occupant::Kind::Mirrored, .allocator_id = 0});
        }
    }
    const uint32_t num_banks = l1.manager->num_banks();
    for (uint32_t bank_id = 0; bank_id < num_banks; bank_id++) {
        const std::optional<NodeCoord> core = l1.layout.node(bank_id);
        if (!core.has_value() ||
            (cores.has_value() && std::find(cores->begin(), cores->end(), *core) == cores->end())) {
            continue;
        }
        const auto on_core = per_core_buffers.find(*core);
        for (const auto& range : l1.manager->get_allocated_ranges(AllocatorID{bank_id + 1})) {
            if (!overlaps(range)) {
                continue;
            }
            const Buffer* buffer = nullptr;
            if (on_core != per_core_buffers.end()) {
                const auto it = on_core->second.find(range.first);
                buffer = it != on_core->second.end() ? it->second : nullptr;
            }
            L1Occupant occupant{
                .begin = range.first,
                .end = range.second,
                .kind = L1Occupant::Kind::PerCore,
                .allocator_id = bank_id + 1,
                .core = *core};
            if (buffer != nullptr) {
                occupant.buffer_id = buffer->unique_id();
                occupant.device_id = buffer->device()->id();
            }
            found.push_back(std::move(occupant));
        }
    }

    std::vector<std::pair<DeviceAddr, DeviceAddr>> persistent;
    if (cores.has_value() && !persistent_on_every_core) {
        for (const auto& core : *cores) {
            const auto ranges = persistent_l1_.occupied_ranges(core);
            persistent.insert(persistent.end(), ranges.begin(), ranges.end());
        }
    } else {
        persistent = persistent_l1_.occupied_ranges();
    }
    for (const auto& range : allocator::coalesce(persistent)) {
        if (overlaps(range)) {
            found.push_back({.begin = range.first, .end = range.second, .kind = L1Occupant::Kind::Persistent});
        }
    }
    return found;
}

std::vector<AllocatorImpl::L1Occupant> AllocatorImpl::l1_occupants(
    DeviceAddr begin,
    DeviceAddr end,
    const std::optional<std::vector<CoreCoord>>& cores,
    bool persistent_on_every_core) const {
    std::vector<L1Occupant> found = this->own_l1_occupants(begin, end, cores, persistent_on_every_core);
    if (!hybrid_device_allocators_.empty()) {
        std::unordered_set<DeviceAddr> lockstep_buffers;
        for (const Buffer* buffer : allocated_buffers_) {
            if (buffer->buffer_type() == BufferType::L1 && !buffer->impl().per_core_allocation_ &&
                buffer->is_allocated()) {
                lockstep_buffers.insert(buffer->address());
            }
        }
        for (const AllocatorImpl* dev_alloc : hybrid_device_allocators_) {
            for (auto& occupant : dev_alloc->get_l1_occupants(begin, end, cores)) {
                // This allocator's own allocations, mirrored there, are named above.
                if (occupant.kind != L1Occupant::Kind::Mirrored || !lockstep_buffers.contains(occupant.begin)) {
                    found.push_back(std::move(occupant));
                }
            }
        }
    }
    for (const auto& range : hybrid_remote_occupied_ranges_) {
        if (range.first < end && begin < range.second) {
            found.push_back({.begin = range.first, .end = range.second, .kind = L1Occupant::Kind::CoOwnerPerCore});
        }
    }
    return found;
}

std::string AllocatorImpl::describe_l1_occupants(
    DeviceAddr begin,
    DeviceAddr end,
    const std::optional<std::vector<CoreCoord>>& cores,
    bool persistent_on_every_core) const {
    const std::vector<L1Occupant> occupants = this->l1_occupants(begin, end, cores, persistent_on_every_core);
    if (occupants.empty()) {
        const BankManager& l1 = *region(BufferType::L1).manager;
        return fmt::format(
            "Nothing is allocated there: the range is not within the {} B per bank this allocator hands out from "
            "{:#x}, "
            "or lies below the interleaved address limit or in a shrunk part of it.",
            l1.bank_size(),
            config_->l1_unreserved_base);
    }
    std::string text = "Held by:";
    for (const L1Occupant& occupant : occupants) {
        text += fmt::format(" {};", occupant.describe());
    }
    text.pop_back();
    return text;
}

std::unordered_set<Buffer*> AllocatorImpl::get_allocated_buffers() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return allocated_buffers_;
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
    return std::any_of(allocated_buffers_.begin(), allocated_buffers_.end(), [&](const Buffer* buffer) {
        return buffer->unique_id() == unique_id && buffer->address() == address;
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
    for (auto* buf : allocated_buffers_) {
        TT_FATAL(!buf->impl().per_core_allocation_, "extract_state does not yet support per-core L1 allocations");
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
    for (auto* buf : allocated_buffers_) {
        TT_FATAL(!buf->impl().per_core_allocation_, "override_state does not yet support per-core L1 allocations");
    }

    // Clear all buffer types
    for (BankedRegion& banked_region : regions_) {
        if (banked_region.manager) {
            banked_region.manager->deallocate_all();
        }
    }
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

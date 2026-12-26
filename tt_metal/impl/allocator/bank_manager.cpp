// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "bank_manager.hpp"

#include <enchantum/enchantum.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include "allocator_state.hpp"
#include <string>
#include <utility>
#include <algorithm>

#include "allocator/algorithms/allocator_algorithm.hpp"
#include <tt_stl/assert.hpp>
#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/impl/allocator/algorithms/free_list_opt.hpp"
#include "tt_metal/impl/allocator/algorithms/address_ranges.hpp"
#include "tt_metal/impl/allocator/allocation_request.hpp"

namespace tt::tt_metal {

namespace {

// L1_SMALL is sized once at device open, so running out of it looks like fragmentation of a
// near-empty card unless the message names the parameter that sizes it.
std::string l1_small_hint(BufferType buffer_type, DeviceAddr bank_size) {
    if (buffer_type != BufferType::L1_SMALL) {
        return "";
    }
    if (bank_size == 0) {
        return " The L1_SMALL region is 0 B because it is reserved at device open; set l1_small_size large enough for "
               "this allocation when opening the device.";
    }
    return " The L1_SMALL region is sized at device open; increase l1_small_size when opening the device.";
}

}  // namespace

void BankManager::init_allocators(DeviceAddr size_bytes, uint32_t alignment_bytes, DeviceAddr offset) {
    const uint32_t n = num_allocators();
    allocators_.resize(n);
    allocated_buffers_.resize(n);
    allocated_ranges_cache_.resize(n);

    for (uint32_t index = 0; index < n; ++index) {
        allocators_[index] = std::make_unique<allocator::FreeListOpt>(
            size_bytes, offset, alignment_bytes, alignment_bytes, allocator::FreeListOpt::SearchPolicy::FIRST);
    }
}

void validate_num_banks(uint32_t num_banks, const BufferType& buffer_type, bool disable_interleaved) {
    bool doesnt_support_interleaved = buffer_type == BufferType::L1_SMALL or disable_interleaved;
    bool is_pow2_num_banks = num_banks && (!(num_banks & (num_banks - 1)));
    // Dataflow API does not have a working implementation of generic modulo to determine bank_id for interleaved
    // address gen For non pow2 num banks, special cases need to be added to avoid falling back to generic
    // implementation. See https://github.com/tenstorrent/tt-metal/issues/3321
    std::unordered_set<uint32_t> acceptable_num_non_pow2_mem_banks = {7,  12, 20,  28,  48,  56,  63,  70,  72,  80, 84,
                                                                      94, 96, 108, 110, 117, 120, 124, 126, 130, 140};
    bool custom_mod_bank_id_calculation_exists = acceptable_num_non_pow2_mem_banks.contains(num_banks);
    bool valid_num_banks = (is_pow2_num_banks or custom_mod_bank_id_calculation_exists or doesnt_support_interleaved);
    if (not valid_num_banks) {
        TT_THROW(
            "Invalid number of memory banks {} for {}. Num banks must be power of 2 or have a dedicated modulo "
            "implementation",
            num_banks,
            enchantum::to_string(buffer_type));
    }
}

BankManager::BankManager(
    const BufferType& buffer_type,
    const std::vector<int64_t>& bank_offsets,
    DeviceAddr size_bytes,
    uint32_t alignment_bytes,
    uint32_t dram_alignment_bytes,
    DeviceAddr alloc_offset,
    bool disable_interleaved,
    AllocatorMode mode) :
    buffer_type_(buffer_type),

    alignment_bytes_(alignment_bytes),
    dram_alignment_bytes_(dram_alignment_bytes),
    mode_(mode) {
    unsigned int bank_id = 0;
    for (const auto bank_offset : bank_offsets) {
        bank_id_to_bank_offset_.insert({bank_id, bank_offset});
        bank_id++;
    }

    validate_num_banks(bank_id_to_bank_offset_.size(), buffer_type_, disable_interleaved);

    // Initialize all allocators; sets up allocator-dependent members
    // Pass in the DRAM alignment to ensure L1<->DRAM or DRAM<->DRAM data transfers are aligned
    this->init_allocators(size_bytes, dram_alignment_bytes, alloc_offset);
}

BankManager::BankManager(
    const BufferType& buffer_type,
    const std::unordered_map<uint32_t, int64_t>& bank_id_to_bank_offset,
    DeviceAddr size_bytes,
    DeviceAddr interleaved_address_limit,
    uint32_t alignment_bytes,
    uint32_t dram_alignment_bytes,
    DeviceAddr alloc_offset,
    bool disable_interleaved,
    AllocatorMode mode) :
    buffer_type_(buffer_type),
    bank_id_to_bank_offset_(bank_id_to_bank_offset),
    interleaved_address_limit_(interleaved_address_limit),
    alignment_bytes_(alignment_bytes),
    dram_alignment_bytes_(dram_alignment_bytes),
    mode_(mode) {
    validate_num_banks(bank_id_to_bank_offset_.size(), buffer_type_, disable_interleaved);

    // Initialize all allocators; sets up allocator-dependent members
    // Pass in the DRAM alignment to ensure L1<->DRAM or DRAM<->DRAM data transfers are aligned
    this->init_allocators(size_bytes, dram_alignment_bytes, alloc_offset);
}

uint32_t BankManager::num_banks() const { return bank_id_to_bank_offset_.size(); }

DeviceAddr BankManager::bank_size() const {
    const auto* alloc0 = this->get_allocator(lockstep_index);
    TT_FATAL(alloc0, "Allocator not initialized!");
    return alloc0->max_size_bytes();
}

int64_t BankManager::bank_offset(uint32_t bank_id) const {
    this->validate_bank_id(bank_id);
    return bank_id_to_bank_offset_.at(bank_id);
}

void BankManager::validate_bank_id(uint32_t bank_id) const {
    TT_FATAL(
        bank_id_to_bank_offset_.contains(bank_id),
        "Expected bank {} to be tracked!",
        bank_id,
        bank_id_to_bank_offset_.size());
}

uint32_t BankManager::allocator_index(std::optional<uint32_t> node) const {
    if (!node.has_value()) {
        return lockstep_index;
    }
    TT_FATAL(*node < num_node_allocators(), "Invalid node {} (num_node_allocators={})", *node, num_node_allocators());
    return 1 + *node;
}

ttsl::SmallVector<uint32_t> BankManager::dependent_allocators(
    uint32_t index, const std::optional<std::unordered_set<uint32_t>>& scoped_nodes) const {
    ttsl::SmallVector<uint32_t> dependents;
    if (index != lockstep_index) {
        dependents.push_back(lockstep_index);
        return dependents;
    }
    dependents.reserve(scoped_nodes.has_value() ? scoped_nodes->size() : num_node_allocators());
    for (uint32_t node = 0; node < num_node_allocators(); ++node) {
        if (!scoped_nodes.has_value() || scoped_nodes->contains(node)) {
            dependents.push_back(this->allocator_index(node));
        }
    }
    return dependents;
}

allocator::Algorithm* BankManager::get_allocator(uint32_t index) {
    TT_FATAL(index < num_allocators(), "Invalid allocator index {} (num_allocators={})", index, num_allocators());
    return allocators_[index] ? allocators_[index].get() : nullptr;
}

const allocator::Algorithm* BankManager::get_allocator(uint32_t index) const {
    return const_cast<BankManager*>(this)->get_allocator(index);
}

void BankManager::invalidate_allocated_ranges_cache_for_dependent_allocators(uint32_t index) {
    // Runs on every allocation and deallocation, so avoid building the dependent_allocators list.
    if (index != lockstep_index) {
        allocated_ranges_cache_[lockstep_index].reset();
        return;
    }
    for (uint32_t node = 0; node < num_node_allocators(); ++node) {
        allocated_ranges_cache_[this->allocator_index(node)].reset();
    }
}

std::vector<std::pair<DeviceAddr, DeviceAddr>> BankManager::merge_allocated_ranges_from(
    const ttsl::SmallVector<uint32_t>& dependent_allocators) {
    // Collect allocated address ranges per dependent allocator (single pass)
    std::vector<std::pair<DeviceAddr, DeviceAddr>> all_allocated_ranges;
    for (const auto dependent_index : dependent_allocators) {
        auto* dep_alloc = this->get_allocator(dependent_index);
        TT_FATAL(dep_alloc, "Allocator not initialized!");
        const auto allocated_addresses = dep_alloc->allocated_addresses();
        all_allocated_ranges.reserve(all_allocated_ranges.size() + allocated_addresses.size());
        for (const auto& [addr, end_addr] : allocated_addresses) {
            if (end_addr > addr) {
                all_allocated_ranges.emplace_back(addr, end_addr);
            }
        }
    }

    return allocator::coalesce(std::move(all_allocated_ranges));
}

const std::vector<std::pair<DeviceAddr, DeviceAddr>>& BankManager::compute_merged_allocated_ranges(uint32_t index) {
    TT_FATAL(index < num_allocators(), "Invalid allocator index {} (num_allocators={})", index, num_allocators());

    // Return cached value if available
    if (allocated_ranges_cache_[index].has_value()) {
        return allocated_ranges_cache_[index].value();
    }

    allocated_ranges_cache_[index] = this->merge_allocated_ranges_from(this->dependent_allocators(index));
    return allocated_ranges_cache_[index].value();
}

std::vector<std::pair<DeviceAddr, DeviceAddr>> BankManager::compute_available_addresses(
    uint32_t index,
    DeviceAddr size_per_bank,
    DeviceAddr address_limit,
    const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges,
    const std::optional<std::unordered_set<uint32_t>>& scoped_nodes) {
    auto* alloc = this->get_allocator(index);
    TT_FATAL(alloc, "Allocator not initialized!");

    // available_addresses includes addresses below address_limit
    std::vector<std::pair<DeviceAddr, DeviceAddr>> available_ranges = alloc->available_addresses(size_per_bank);
    allocator::trim_below(available_ranges, address_limit);
    std::sort(available_ranges.begin(), available_ranges.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    // Allocated ranges from dependent allocators; ranges are merged. A scope narrows that to the
    // named node allocators, which is how a range lockstep buffer avoids only its own cores here.
    // Scoped ranges are not cached: the cache is keyed by allocator alone.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> scoped_ranges;
    if (scoped_nodes.has_value()) {
        scoped_ranges = this->merge_allocated_ranges_from(this->dependent_allocators(index, scoped_nodes));
    }
    const auto& allocated_ranges_in_dependent_allocators =
        scoped_nodes.has_value() ? scoped_ranges : this->compute_merged_allocated_ranges(index);

    std::vector<std::pair<DeviceAddr, DeviceAddr>> updated_available_ranges =
        allocator::set_difference(available_ranges, allocated_ranges_in_dependent_allocators);

    // Also subtract additional occupied ranges (e.g., from device-level per-bank allocators passed at allocation time)
    if (!additional_occupied_ranges.empty()) {
        updated_available_ranges =
            allocator::set_difference(updated_available_ranges, allocator::coalesce(additional_occupied_ranges));
    }

    return updated_available_ranges;
}

uint64_t BankManager::allocate_buffer(
    DeviceAddr size,
    DeviceAddr page_size,
    bool bottom_up,
    const CoreRangeSet& compute_grid,
    std::optional<uint32_t> num_shards,
    std::optional<uint32_t> node,
    const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges,
    const std::optional<std::unordered_set<uint32_t>>& scoped_nodes) {
    const uint32_t index = this->allocator_index(node);
    auto* alloc = this->get_allocator(index);
    TT_FATAL(alloc, "Allocator not initialized!");

    const allocator::BankRequest request = allocator::compute_bank_request(
        buffer_type_,
        size,
        page_size,
        this->num_banks(),
        alignment_bytes_,
        interleaved_address_limit_,
        compute_grid,
        num_shards);
    const uint32_t num_banks = request.num_banks;
    const DeviceAddr size_per_bank = request.size_per_bank;
    const DeviceAddr address_limit = request.address_limit;

    // If there are no node allocators, fall back to allocator's single allocator strategy.
    // If using single allocator strategy, Algorithm::allocate handles address limit, which means it can only be used
    // with top-down allocation. Otherwise, address limit is used to trim the available ranges regardless of bottom_up
    // vs. top-down allocation
    if (num_node_allocators() == 0) {
        auto address = alloc->allocate(size_per_bank, bottom_up, address_limit);
        if (!address.has_value()) {
            auto mem_stats = alloc->get_statistics();
            TT_FATAL(
                false,
                "Out of Memory: Not enough space to allocate {} B {} buffer across {} banks, where each bank needs to "
                "store {} B, but bank size is {} B (allocated: {} B, free: {} B, largest free block: {} B).{}",
                size,
                enchantum::to_string(buffer_type_),
                num_banks,
                size_per_bank,
                bank_size(),
                mem_stats.total_allocated_bytes,
                mem_stats.total_free_bytes,
                mem_stats.largest_free_block_bytes,
                l1_small_hint(buffer_type_, bank_size()));
        }
        allocated_buffers_[index].insert(address.value());

        // Track allocation high water mark
        if (tracking_high_water_mark_) {
            // Calculate end address in interleaved space: address + size_per_bank
            // Bank offsets don't need to be accounted for here since overlap comparisons
            // are done in interleaved space where both allocations have the same bank offset applied
            DeviceAddr end_address = address.value() + size_per_bank;
            allocation_high_water_mark_ = std::max(allocation_high_water_mark_, end_address);
        }

        // No neighbors, nothing to invalidate
        return address.value();
    }

    // Get available address ranges after subtracting dependencies
    // The pair represents (start, end) of the available address range(s)
    std::vector<std::pair<DeviceAddr, DeviceAddr>> available_ranges = this->compute_available_addresses(
        index, size_per_bank, address_limit, additional_occupied_ranges, scoped_nodes);

    // To avoid overlapping the next buffer, the window must fit the size allocate_at_address reserves. That size can
    // exceed the requested one, because allocate_at_address rounds it up to the allocator's minimum allocation size.
    const DeviceAddr reserved_size_per_bank = alloc->allocation_size(size_per_bank);
    std::optional<DeviceAddr> chosen = allocator::first_fit(available_ranges, reserved_size_per_bank, bottom_up);

    if (!chosen.has_value()) {
        auto mem_stats = alloc->get_statistics();
        // The free/largest-free-block figures are this allocator's own view; dependency and
        // additional ranges are subtracted before an address is chosen. Report what survived that
        // too, or a failure with plenty free reads as capacity exhaustion.
        DeviceAddr placeable_bytes = 0;
        DeviceAddr largest_placeable = 0;
        for (const auto& r : available_ranges) {
            placeable_bytes += (r.second - r.first);
            largest_placeable = std::max(largest_placeable, r.second - r.first);
        }
        TT_FATAL(
            false,
            "Out of Memory: Not enough space after considering dependencies to allocate {} B {} across {} banks ({} B "
            "per bank), bank size is {} B (allocated: {} B, free: {} B, largest free block: {} B). After subtracting "
            "{} dependency range(s) and {} additional occupied range(s), {} B remained placeable across {} window(s), "
            "largest {} B.{}",
            size,
            enchantum::to_string(buffer_type_),
            num_banks,
            size_per_bank,
            bank_size(),
            mem_stats.total_allocated_bytes,
            mem_stats.total_free_bytes,
            mem_stats.largest_free_block_bytes,
            this->merge_allocated_ranges_from(this->dependent_allocators(index, scoped_nodes)).size(),
            additional_occupied_ranges.size(),
            placeable_bytes,
            available_ranges.size(),
            largest_placeable,
            l1_small_hint(buffer_type_, bank_size()));
    }
    // DRAM <-> L1 transfers need each buffer to start at a multiple of the DRAM alignment.
    TT_FATAL(
        chosen.value() % dram_alignment_bytes_ == 0,
        "Chosen address {} is not aligned to the DRAM alignment {} B",
        chosen.value(),
        dram_alignment_bytes_);

    auto address = alloc->allocate_at_address(chosen.value(), size_per_bank);
    TT_FATAL(address.has_value(), "Allocator failed to place at chosen address {}", chosen.value());
    allocated_buffers_[index].insert(address.value());

    // Track allocation high water mark
    if (tracking_high_water_mark_) {
        // Calculate end address in interleaved space: address + size_per_bank
        // Bank offsets don't need to be accounted for here since overlap comparisons
        // are done in interleaved space where both allocations have the same bank offset applied
        DeviceAddr end_address = address.value() + size_per_bank;
        allocation_high_water_mark_ = std::max(allocation_high_water_mark_, end_address);
    }

    // Allocation in this allocator invalidates caches in allocators that depend on this allocator
    this->invalidate_allocated_ranges_cache_for_dependent_allocators(index);
    return address.value();
}

void BankManager::deallocate_buffer(DeviceAddr address, std::optional<uint32_t> node) {
    const uint32_t index = this->allocator_index(node);
    auto* alloc = this->get_allocator(index);
    TT_FATAL(alloc, "Allocator not initialized!");

    // Track deletion high water mark - remember the extent of buffers being freed
    if (tracking_high_water_mark_) {
        auto size_opt = alloc->get_allocation_size(address);
        if (size_opt.has_value()) {
            // Update deletion high water mark with the end address of the buffer being deallocated
            DeviceAddr end_address = address + size_opt.value();
            deletion_high_water_mark_ = std::max(deletion_high_water_mark_, end_address);
        }
    }

    alloc->deallocate(address);
    allocated_buffers_[index].erase(address);
    // Deallocation in this allocator invalidates caches in allocators that depend on this allocator
    this->invalidate_allocated_ranges_cache_for_dependent_allocators(index);
}

void BankManager::deallocate_all() {
    for (uint32_t index = 0; index < num_allocators(); ++index) {
        auto* alloc = this->get_allocator(index);
        TT_FATAL(alloc, "Allocator not initialized!");
        for (DeviceAddr addr : allocated_buffers_[index]) {
            alloc->deallocate(addr);
        }
        allocated_buffers_[index].clear();
        allocated_ranges_cache_[index].reset();
    }
}

void BankManager::clear() {
    for (uint32_t index = 0; index < num_allocators(); ++index) {
        if (allocators_[index]) {
            allocators_[index]->clear();
            allocated_buffers_[index].clear();
        }
        allocated_ranges_cache_[index].reset();
    }
}

BankManager& BankManager::operator=(BankManager&& that) noexcept {
    buffer_type_ = that.buffer_type_;
    allocated_buffers_ = std::move(that.allocated_buffers_);
    bank_id_to_bank_offset_ = std::move(that.bank_id_to_bank_offset_);
    allocators_ = std::move(that.allocators_);
    interleaved_address_limit_ = that.interleaved_address_limit_;
    alignment_bytes_ = that.alignment_bytes_;
    dram_alignment_bytes_ = that.dram_alignment_bytes_;
    mode_ = that.mode_;
    allocated_ranges_cache_ = std::move(that.allocated_ranges_cache_);
    return *this;
}

std::optional<DeviceAddr> BankManager::lowest_occupied_address(uint32_t bank_id, std::optional<uint32_t> node) const {
    const auto* alloc = this->get_allocator(this->allocator_index(node));
    if (alloc == nullptr) {
        return std::nullopt;
    }
    auto lowest_address = alloc->lowest_occupied_address();
    if (not lowest_address.has_value()) {
        return lowest_address;
    }
    DeviceAddr adjusted_abs_addr = lowest_address.value() + this->bank_offset(bank_id);
    return adjusted_abs_addr;
}

Statistics BankManager::get_statistics() const {
    const auto* alloc = this->get_allocator(lockstep_index);
    return alloc ? alloc->get_statistics() : Statistics();
}

void BankManager::begin_high_water_mark_tracking() {
    tracking_high_water_mark_ = true;
    allocation_high_water_mark_ = 0;
    deletion_high_water_mark_ = 0;
}

DeviceAddr BankManager::end_high_water_mark_tracking() {
    tracking_high_water_mark_ = false;
    return std::max(allocation_high_water_mark_, deletion_high_water_mark_);
}

DeviceAddr BankManager::get_high_water_mark() const {
    return std::max(allocation_high_water_mark_, deletion_high_water_mark_);
}

DeviceAddr BankManager::get_allocation_high_water_mark() const { return allocation_high_water_mark_; }

DeviceAddr BankManager::get_deletion_high_water_mark() const { return deletion_high_water_mark_; }

void BankManager::dump_blocks(std::ostream& out) const {
    const auto* alloc = this->get_allocator(lockstep_index);
    if (alloc) {
        alloc->dump_blocks(out);
    }
}

MemoryBlockTable BankManager::get_memory_block_table() const {
    const auto* alloc = this->get_allocator(lockstep_index);
    if (alloc) {
        return alloc->get_memory_block_table();
    }

    log_warning(tt::LogAlways, "allocator is not initialized, cannot get block table for memory");
    return {};
}

std::vector<std::pair<DeviceAddr, DeviceAddr>> BankManager::get_allocated_ranges(std::optional<uint32_t> node) const {
    const auto* alloc = this->get_allocator(this->allocator_index(node));
    if (alloc == nullptr) {
        return {};
    }
    auto ranges = alloc->allocated_addresses();
    std::sort(ranges.begin(), ranges.end());
    return ranges;
}

void BankManager::shrink_size(DeviceAddr shrink_size, bool bottom_up) {
    if (num_allocators() == 1) {
        auto* alloc = this->get_allocator(lockstep_index);
        if (alloc) {
            alloc->shrink_size(shrink_size, bottom_up);
            this->invalidate_allocated_ranges_cache_for_dependent_allocators(lockstep_index);
        }
        return;
    }

    // Validate every allocator first, so a failure leaves them all unchanged
    for (uint32_t index = 0; index < num_allocators(); ++index) {
        const auto* alloc = this->get_allocator(index);
        TT_FATAL(alloc != nullptr, "Allocator {} is not initialized", index);
        alloc->validate_shrink_size(shrink_size, bottom_up);
    }
    for (uint32_t index = 0; index < num_allocators(); ++index) {
        auto* alloc = this->get_allocator(index);
        TT_FATAL(alloc != nullptr, "Allocator {} is not initialized", index);
        alloc->shrink_size(shrink_size, bottom_up);
    }
    for (uint32_t index = 0; index < num_allocators(); ++index) {
        this->invalidate_allocated_ranges_cache_for_dependent_allocators(index);
    }
}

void BankManager::reset_size() {
    for (uint32_t index = 0; index < num_allocators(); ++index) {
        auto* alloc = this->get_allocator(index);
        if (alloc) {
            alloc->reset_size();
            this->invalidate_allocated_ranges_cache_for_dependent_allocators(index);
        }
    }
}

// ============================================================================
// Allocator State Methods
// ============================================================================

AllocatorState::BufferTypeState BankManager::extract_state() const {
    AllocatorState::BufferTypeState state;

    // Copy metadata
    state.buffer_type = buffer_type_;
    state.num_banks = num_banks();
    state.bank_size = bank_size();
    state.interleaved_address_limit = interleaved_address_limit_;
    state.alignment_bytes = alignment_bytes_;
    state.bank_id_to_bank_offset = bank_id_to_bank_offset_;

    // Extract allocated regions from the allocator
    const auto* alloc = get_allocator(lockstep_index);
    if (alloc) {
        auto allocated_addresses = alloc->allocated_addresses();
        state.allocated_regions.reserve(allocated_addresses.size());

        for (const auto& [start, end] : allocated_addresses) {
            if (end > start) {
                state.allocated_regions.emplace_back(start, end);
            }
        }
    }

    // Normalize to sort and coalesce
    state.normalize();

    return state;
}

void BankManager::mark_allocated(DeviceAddr address, DeviceAddr size) {
    auto* alloc = get_allocator(lockstep_index);
    TT_FATAL(alloc, "Lockstep allocator not initialized");
    // Skip if this address is already marked (e.g., multiple devices mirroring the same address)
    if (allocated_buffers_[lockstep_index].contains(address)) {
        return;
    }
    auto stats = alloc->get_statistics();
    auto result = alloc->allocate_at_address(address, size);
    TT_FATAL(
        result.has_value(),
        "Failed to mirror allocation at address {} of size {} in the lockstep allocator "
        "(num_allocators={}, bank_size={}, alloc_stats: total_alloc={}, total_free={}, largest_free={})",
        address,
        size,
        num_allocators(),
        bank_size(),
        stats.total_allocated_bytes,
        stats.total_free_bytes,
        stats.largest_free_block_bytes);
    allocated_buffers_[lockstep_index].insert(address);
    invalidate_allocated_ranges_cache_for_dependent_allocators(lockstep_index);
}

void BankManager::mark_deallocated(DeviceAddr address) {
    auto* alloc = get_allocator(lockstep_index);
    TT_FATAL(alloc, "Lockstep allocator not initialized");
    // Skip if this address is not marked (e.g., was deduplicated during mirroring)
    if (!allocated_buffers_[lockstep_index].contains(address)) {
        return;
    }
    alloc->deallocate(address);
    allocated_buffers_[lockstep_index].erase(address);
    invalidate_allocated_ranges_cache_for_dependent_allocators(lockstep_index);
}

void BankManager::override_state(const AllocatorState::BufferTypeState& state) {
    // Validate that state can be applied
    TT_FATAL(can_apply_state(state), "Cannot apply state: incompatible configuration");

    auto* alloc = get_allocator(lockstep_index);
    TT_FATAL(alloc, "Lockstep allocator not initialized");

    // Clear current allocations
    for (DeviceAddr addr : allocated_buffers_[lockstep_index]) {
        alloc->deallocate(addr);
    }
    allocated_buffers_[lockstep_index].clear();
    allocated_ranges_cache_[lockstep_index].reset();

    // Apply each allocated region
    for (const auto& [start_addr, end_addr] : state.allocated_regions) {
        DeviceAddr size = end_addr - start_addr;

        // Use allocate_at_address to mark this region as allocated
        auto result = alloc->allocate_at_address(start_addr, size);
        TT_FATAL(
            result.has_value(),
            "Failed to apply state: cannot allocate region [{}, {}) of size {} B at address {} in {} buffer type. "
            "Region may already be occupied or invalid.",
            start_addr,
            end_addr,
            size,
            start_addr,
            enchantum::to_string(buffer_type_));

        // Track the allocation
        allocated_buffers_[lockstep_index].insert(start_addr);
    }

    // Invalidate caches for dependent allocators
    invalidate_allocated_ranges_cache_for_dependent_allocators(lockstep_index);
}

bool BankManager::can_apply_state(const AllocatorState::BufferTypeState& state) const {
    return buffer_type_ == state.buffer_type &&                              //
           interleaved_address_limit_ == state.interleaved_address_limit &&  //
           num_banks() == state.num_banks &&                                 //
           bank_size() == state.bank_size &&                                 //
           alignment_bytes_ == state.alignment_bytes;
}

}  // namespace tt::tt_metal

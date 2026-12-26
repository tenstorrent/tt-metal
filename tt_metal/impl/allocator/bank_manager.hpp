// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <cstdint>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <tt_stl/small_vector.hpp>

#include "algorithms/allocator_algorithm.hpp"
#include <tt-metalium/experimental/per_core_allocation/allocator_mode.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "allocator_state.hpp"

namespace tt::tt_metal {
enum class BufferType;
namespace allocator {
class Algorithm;
}  // namespace allocator

class BankManager {
public:
    BankManager() = default;

    // The DRAM alignment bytes is used to initialize the allocator. The alignment_bytes needs to be compatible with the
    // DRAM alignment.
    //
    // In HYBRID mode, the BankManager also holds one node allocator per bank. Methods that take a node select its
    // allocator by bank id; std::nullopt selects the lockstep allocator.
    BankManager(
        const BufferType& buffer_type,
        const std::vector<int64_t>& bank_offsets,
        DeviceAddr size_bytes,
        uint32_t alignment_bytes,
        uint32_t dram_alignment_bytes,
        DeviceAddr alloc_offset = 0,
        bool disable_interleaved = false,
        AllocatorMode mode = AllocatorMode::LOCKSTEP);
    BankManager(
        const BufferType& buffer_type,
        const std::unordered_map<uint32_t, int64_t>& bank_id_to_bank_offset,
        DeviceAddr size_bytes,
        DeviceAddr interleaved_address_limit,
        uint32_t alignment_bytes,
        uint32_t dram_alignment_bytes,
        DeviceAddr alloc_offset = 0,
        bool disable_interleaved = false,
        AllocatorMode mode = AllocatorMode::LOCKSTEP);
    BankManager& operator=(BankManager&& that) noexcept;
    uint32_t num_banks() const;

    DeviceAddr bank_size() const;

    int64_t bank_offset(uint32_t bank_id) const;

    DeviceAddr allocate_buffer(
        DeviceAddr size,
        DeviceAddr page_size,
        bool bottom_up,
        const CoreRangeSet& compute_grid,
        std::optional<uint32_t> num_shards,
        std::optional<uint32_t> node = std::nullopt,
        const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges = {},
        // When set, a lockstep allocation avoids only these node allocators, instead of every one.
        // Range lockstep uses it to keep the scan to the buffer's own cores on the path that does
        // not go through a mesh allocator.
        const std::optional<std::unordered_set<uint32_t>>& scoped_nodes = std::nullopt);

    void deallocate_buffer(DeviceAddr address, std::optional<uint32_t> node = std::nullopt);
    void deallocate_all();

    void clear();

    std::optional<DeviceAddr> lowest_occupied_address(
        uint32_t bank_id, std::optional<uint32_t> node = std::nullopt) const;

    // Statistics, blocks and block table of the lockstep allocator.
    Statistics get_statistics() const;
    void dump_blocks(std::ostream& out) const;
    MemoryBlockTable get_memory_block_table() const;

    // Allocated [begin, end) ranges in address order. Unlike extract_state, touching ranges are not coalesced.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_allocated_ranges(
        std::optional<uint32_t> node = std::nullopt) const;

    // Shrink and restore the space of every allocator, lockstep and node, together.
    void shrink_size(DeviceAddr shrink_size, bool bottom_up = true);
    void reset_size();

    // High water mark tracking for all allocations (both bottom-up and top-down)
    // Tracks the maximum address extent reached during the tracking period, including deallocated buffers
    void begin_high_water_mark_tracking();
    DeviceAddr end_high_water_mark_tracking();
    DeviceAddr get_high_water_mark() const;
    DeviceAddr get_allocation_high_water_mark() const;
    DeviceAddr get_deletion_high_water_mark() const;

    // Cross-allocator mirroring: mark a region as allocated/deallocated in the lockstep allocator.
    // Used to mirror lockstep allocations from the mesh-level allocator into per-device allocators.
    void mark_allocated(DeviceAddr address, DeviceAddr size);
    void mark_deallocated(DeviceAddr address);

    // AllocatorState Methods
    // Extracts the state of the lockstep allocator.
    AllocatorState::BufferTypeState extract_state() const;
    // Overrides the state of the lockstep allocator with the given state.
    void override_state(const AllocatorState::BufferTypeState& state);

private:
    /*********************************
     * Allocator-independent members *
     *********************************/
    // Type of buffers allocated in the banks (same across allocators)
    BufferType buffer_type_{0};
    // This is to store offsets for any banks that share a core or node (dram in wh/storage core), so we can view all
    // banks using only bank_id. Set to 0 for cores/nodes with only 1 bank.
    std::unordered_map<uint32_t, int64_t> bank_id_to_bank_offset_;

    DeviceAddr interleaved_address_limit_{};
    uint32_t alignment_bytes_{};
    uint32_t dram_alignment_bytes_{};

    /*******************************
     * Allocator-dependent members *
     *******************************/
    // Allocators are indexed by lockstep_index for the lockstep allocator and 1 + node for node allocators.
    static constexpr uint32_t lockstep_index = 0;
    AllocatorMode mode_ = AllocatorMode::LOCKSTEP;

    // Track allocations per allocator
    ttsl::SmallVector<std::unordered_set<DeviceAddr>> allocated_buffers_{};
    ttsl::SmallVector<std::unique_ptr<allocator::Algorithm>> allocators_{};

    // Per-allocator cache of: merged allocated ranges of all other dependent allocators
    ttsl::SmallVector<std::optional<std::vector<std::pair<DeviceAddr, DeviceAddr>>>> allocated_ranges_cache_{};

    // High water mark tracking for allocations and deallocations
    bool tracking_high_water_mark_ = false;
    DeviceAddr allocation_high_water_mark_ = 0;
    DeviceAddr deletion_high_water_mark_ = 0;

    /*********************************
     * Allocator-independent methods *
     *********************************/
    void validate_bank_id(uint32_t bank_id) const;
    void init_allocators(DeviceAddr size_bytes, uint32_t alignment_bytes, DeviceAddr offset);

    /*******************************
     * Allocator-dependent methods *
     *******************************/
    uint32_t num_node_allocators() const { return mode_ == AllocatorMode::HYBRID ? num_banks() : 0; }
    uint32_t num_allocators() const { return 1 + num_node_allocators(); }
    // Index of the allocator for the given node, or of the lockstep allocator for std::nullopt
    uint32_t allocator_index(std::optional<uint32_t> node) const;
    // Allocators whose ranges the allocator at the index must avoid: every node allocator for the
    // lockstep allocator, and the lockstep allocator for a node allocator. Node allocators do not
    // avoid each other, because each one places buffers in a different bank. When scoped_nodes is set,
    // the lockstep allocator avoids only those node allocators; a node allocator ignores the scope.
    ttsl::SmallVector<uint32_t> dependent_allocators(
        uint32_t index, const std::optional<std::unordered_set<uint32_t>>& scoped_nodes = std::nullopt) const;

    // Returns the allocator at the index; returns nullptr if it is not initialized
    allocator::Algorithm* get_allocator(uint32_t index);
    const allocator::Algorithm* get_allocator(uint32_t index) const;

    // Returns true if the given state can be applied to the current state:
    // - The buffer type must match
    // - The interleaved address limit must match
    // - The number of banks must match
    // - The bank size must match
    // - The alignment bytes must match
    bool can_apply_state(const AllocatorState::BufferTypeState& state) const;

    // Invalidate caches stored on allocators that depend on the allocator at the index
    void invalidate_allocated_ranges_cache_for_dependent_allocators(uint32_t index);

    // Merge, sort and coalesce the allocated ranges of the allocators at the given indices
    std::vector<std::pair<DeviceAddr, DeviceAddr>> merge_allocated_ranges_from(
        const ttsl::SmallVector<uint32_t>& dependent_allocators);

    // Compute and cache the merged allocated ranges of all dependent allocators for the allocator at the index
    const std::vector<std::pair<DeviceAddr, DeviceAddr>>& compute_merged_allocated_ranges(uint32_t index);

    // Compute available address ranges for the allocator at the index and request, after subtracting merged neighbor
    // allocations and any additional occupied ranges (e.g., from device-level allocators at mesh level)
    std::vector<std::pair<DeviceAddr, DeviceAddr>> compute_available_addresses(
        uint32_t index,
        DeviceAddr size_per_bank,
        DeviceAddr address_limit,
        const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges = {},
        const std::optional<std::unordered_set<uint32_t>>& scoped_nodes = std::nullopt);
};

}  // namespace tt::tt_metal

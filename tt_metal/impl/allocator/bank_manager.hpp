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
#include <tt_stl/strong_type.hpp>

#include "algorithms/allocator_algorithm.hpp"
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

    /**
     * @brief Describes dependencies between multiple allocators which share the same memory space.
     *
     * Allocator dependencies are bidirectional and are stored as undirected adjacency lists.
     * Eg. If allocator A depends on allocator B, then A and B cannot allocate in regions occupied by the other.
     * It is used by BankManager to differentiate between different allocators and query dependencies between them.

     * AllocatorDependencies is created from an unordered map of allocator IDs with their dependencies.
     * Some nuances:
        - Default value (AllocatorDependencies() or AllocatorDependencies{}) represents a single independent allocator.
        - The presence of allocator IDs in keys or values implies the existence of previous allocator IDs.
          Eg. 3: {0, 1} (read as: 3 depends on 0 and 1) implies that 0: {3}, 1: {3}, 2: {}, 3: {0, 1}.
        - Undirected adjacency lists means that 0: 1 implies 1: 0 (as seen in the example above).
          Eg. 0: {1}, 1: {2}, 2: {3} implies 0: {1}, 1: {0, 2}, 2: {1, 3}, 3: {2}.
     */
    struct AllocatorDependencies {
        using AllocatorID = ttsl::StrongType<uint32_t, struct AllocatorIDTag>;
        using AdjacencyList = ttsl::SmallVector<ttsl::SmallVector<AllocatorID>>;

        // Position of each state in the adjacency list corresponds to the allocator ID of that state
        // Dependencies per state are sorted in order of allocator IDs
        AdjacencyList dependencies{{}};  // Default: single allocator (0) with no dependencies

        AllocatorDependencies();
        explicit AllocatorDependencies(
            const std::unordered_map<AllocatorID, ttsl::SmallVector<AllocatorID>>& dependencies_map);

        uint32_t num_allocators() const;
        ttsl::SmallVector<AllocatorID> allocator_ids() const;

        bool operator==(const AllocatorDependencies& other) const noexcept;
        bool operator!=(const AllocatorDependencies& other) const noexcept { return !(*this == other); }
    };

    // The DRAM alignment bytes is used to initialize the allocator. The alignment_bytes needs to be compatible with the
    // DRAM alignment.
    BankManager(
        const BufferType& buffer_type,
        const std::vector<int64_t>& bank_offsets,
        DeviceAddr size_bytes,
        uint32_t alignment_bytes,
        uint32_t dram_alignment_bytes,
        DeviceAddr alloc_offset = 0,
        bool disable_interleaved = false,
        const AllocatorDependencies& dependencies = AllocatorDependencies());
    BankManager(
        const BufferType& buffer_type,
        const std::unordered_map<uint32_t, int64_t>& bank_id_to_bank_offset,
        DeviceAddr size_bytes,
        DeviceAddr interleaved_address_limit,
        uint32_t alignment_bytes,
        uint32_t dram_alignment_bytes,
        DeviceAddr alloc_offset = 0,
        bool disable_interleaved = false,
        const AllocatorDependencies& dependencies = AllocatorDependencies());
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
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0},
        const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges = {},
        // When set, only these dependent allocators are subtracted, instead of every one this
        // allocator depends on. Range lockstep uses it to keep the scan to the buffer's own cores
        // on the path that does not go through a mesh allocator.
        const std::optional<std::unordered_set<uint32_t>>& scoped_dependent_allocators = std::nullopt);

    // A request at a caller-given address, and the per-bank range [begin, end) it takes: the size per bank rounded up
    // as the allocator rounds it.
    struct AddressedRequest {
        AllocatorDependencies::AllocatorID allocator_id{0};
        DeviceAddr begin = 0;
        DeviceAddr end = 0;
        DeviceAddr size_per_bank = 0;
        DeviceAddr address_limit = 0;
    };

    // The request for a buffer at `address`. Throws for an address first fit would not pick. Reads only what never
    // changes after init.
    AddressedRequest request_at(
        DeviceAddr address,
        DeviceAddr size,
        DeviceAddr page_size,
        const CoreRangeSet& compute_grid,
        std::optional<uint32_t> num_shards,
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;

    // allocate_buffer at the requested address instead of first fit. The range must be free in this allocator, in the
    // allocators it depends on (or the scoped ones) and outside additional_occupied_ranges: the same ranges first fit
    // avoids. When it is not, returns false and changes nothing.
    bool allocate_buffer_at(
        const AddressedRequest& request,
        const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges = {},
        const std::optional<std::unordered_set<uint32_t>>& scoped_dependent_allocators = std::nullopt);

    void deallocate_buffer(
        DeviceAddr address, AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0});
    void deallocate_all();

    void clear();

    std::optional<DeviceAddr> lowest_occupied_address(
        uint32_t bank_id,
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;

    Statistics get_statistics(
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;

    void dump_blocks(
        std::ostream& out,
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;

    MemoryBlockTable get_memory_block_table(
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;

    // Allocated [begin, end) ranges in address order. Unlike extract_state, touching ranges are not coalesced.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_allocated_ranges(
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;

    void shrink_size(
        DeviceAddr shrink_size,
        bool bottom_up = true,
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0});
    void reset_size(AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0});

    // High water mark tracking for all allocations (both bottom-up and top-down)
    // Tracks the maximum address extent reached during the tracking period, including deallocated buffers
    void begin_high_water_mark_tracking();
    DeviceAddr end_high_water_mark_tracking();
    DeviceAddr get_high_water_mark() const;
    DeviceAddr get_allocation_high_water_mark() const;
    DeviceAddr get_deletion_high_water_mark() const;

    // Cross-allocator mirroring: mark a region as allocated/deallocated in a specific sub-allocator.
    // Used to mirror lockstep allocations from the mesh-level allocator into per-device allocators.
    void mark_allocated(AllocatorDependencies::AllocatorID allocator_id, DeviceAddr address, DeviceAddr size);
    void mark_deallocated(AllocatorDependencies::AllocatorID allocator_id, DeviceAddr address);

    // AllocatorState Methods
    // Extracts the state of the given allocator.
    AllocatorState::BufferTypeState extract_state(
        AllocatorDependencies::AllocatorID allocator_id = AllocatorDependencies::AllocatorID{0}) const;
    // Overrides the current state with the given state.
    void override_state(
        const AllocatorState::BufferTypeState& state,
        AllocatorDependencies::AllocatorID target_allocator_id = AllocatorDependencies::AllocatorID{0});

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
    // Dependencies between allocators (also encodes number of allocators)
    AllocatorDependencies allocator_dependencies_;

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
    // Returns allocator for the given allocator ID; returns nullptr if allocator ID is invalid
    allocator::Algorithm* get_allocator_from_id(AllocatorDependencies::AllocatorID allocator_id);
    const allocator::Algorithm* get_allocator_from_id(AllocatorDependencies::AllocatorID allocator_id) const;

    // Returns true if the given state can be applied to the current state:
    // - The buffer type must match
    // - The interleaved address limit must match
    // - The number of banks must match
    // - The bank size must match
    // - The alignment bytes must match
    bool can_apply_state(const AllocatorState::BufferTypeState& state) const;

    // Invalidate caches stored on allocators that depend on the given allocator
    void invalidate_allocated_ranges_cache_for_dependent_allocators(AllocatorDependencies::AllocatorID allocator_id);
    // Places `size_per_bank` at `address`, which must be free in `alloc`, and records it: allocate_buffer and
    // allocate_buffer_at once they have chosen the address.
    DeviceAddr place_at(
        allocator::Algorithm& alloc,
        AllocatorDependencies::AllocatorID allocator_id,
        DeviceAddr address,
        DeviceAddr size_per_bank);

    // Merge, sort and coalesce the allocated ranges of the given allocators
    std::vector<std::pair<DeviceAddr, DeviceAddr>> merge_allocated_ranges_from(
        const ttsl::SmallVector<AllocatorDependencies::AllocatorID>& dependent_allocators);

    // Compute and cache the merged allocated ranges of all dependent allocators for the given allocator
    const std::vector<std::pair<DeviceAddr, DeviceAddr>>& compute_merged_allocated_ranges(
        AllocatorDependencies::AllocatorID allocator_id);

    // The same, restricted to the dependent allocators named in the scope. Not cached: the cache is
    // keyed by allocator id alone.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> compute_scoped_allocated_ranges(
        AllocatorDependencies::AllocatorID allocator_id,
        const std::unordered_set<uint32_t>& scoped_dependent_allocators);

    // Compute available address ranges for the given allocator and request, after subtracting merged neighbor
    // allocations and any additional occupied ranges (e.g., from device-level allocators at mesh level)
    std::vector<std::pair<DeviceAddr, DeviceAddr>> compute_available_addresses(
        AllocatorDependencies::AllocatorID allocator_id,
        DeviceAddr size_per_bank,
        DeviceAddr address_limit,
        const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges = {},
        const std::optional<std::unordered_set<uint32_t>>& scoped_dependent_allocators = std::nullopt);
};

}  // namespace tt::tt_metal

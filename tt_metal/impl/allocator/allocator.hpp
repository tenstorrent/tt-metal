// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>

#include "impl/allocator/allocator_types.hpp"
#include "impl/allocator/bank_manager.hpp"
#include "impl/allocator/banked_region.hpp"
#include "impl/allocator/persistent_l1_arena.hpp"

namespace tt::tt_metal {

namespace distributed {
class MeshDeviceImpl;
}

// One live lockstep L1 allocation in [begin, end). `cores` is std::nullopt for full-lockstep allocations (which
// occupy every core) and populated for range-lockstep allocations (which only occupy their own cores).
struct ScopedL1Allocation {
    DeviceAddr begin = 0;
    DeviceAddr end = 0;
    std::optional<CoreRangeSet> cores;
};

// THREAD SAFETY: Allocator is thread safe.
class AllocatorImpl {
public:
    // AllocatorConfig is not in the API directory, thus Allocator currently cannot be constructed publicly,
    // this is because we are in the middle of moving Allocator into implementation details.
    // This initiative is established from our analysis that Allocator is only used to query memory profiles
    // (e.g. how much memory is left in L1?)
    // but not for allocator-specific operations (managing allocations).
    //
    // While in the middle of this refactor,
    // runtime (river) splits moving AllocatorConfig out of public API,
    // coming up with a memory profile access interface to replace current Allocator API into two (or more) PRs.
    //
    // See: #29569
    explicit AllocatorImpl(const AllocatorConfig& alloc_config);

    virtual ~AllocatorImpl();

    DeviceAddr allocate_buffer(Buffer* buffer);

    // Set/clear device allocators for HYBRID mode mesh-level lockstep allocation.
    // When set, allocate_buffer() queries these allocators' per-bank ranges
    // so the lockstep allocator avoids regions occupied on any device.
    void set_hybrid_device_allocators(const std::vector<AllocatorImpl*>& device_allocators);
    void clear_hybrid_device_allocators();

    // Per-bank ranges reserved on devices this rank does not drive, appended to the locally
    // gathered ranges in allocate_buffer(). set_hybrid_device_allocators() reaches only local
    // devices, so on a submesh co-owned by several ranks each co-owner would otherwise subtract a
    // smaller occupied set and place the same replicated buffer at a different address over the
    // same physical L1. MeshBuffer::create collects these by all-gather over the co-owning ranks.
    // Empty on a single-rank mesh.
    void set_hybrid_remote_occupied_ranges(std::vector<std::pair<DeviceAddr, DeviceAddr>> ranges);
    void clear_hybrid_remote_occupied_ranges();

    // Claim/release the HYBRID allocation span. The two setters above pass state into
    // allocate_buffer, so a hybrid allocation is a set -> allocate -> teardown protocol rather
    // than one atomic call, and per-method locking cannot make it safe: a second thread's
    // teardown lands between the first's set and its allocate, the first then places without the
    // per-core reservations, and its buffer overlaps one on the same core. Concurrent hybrid
    // allocations on a mesh are therefore unsupported, and this reports the violation instead of
    // leaving it silent.
    //
    // try_begin returns false when a span is already open; the caller is expected to fail. Fails
    // rather than blocking because on a co-owned mesh the span contains a collective, and a
    // blocking guard would park every other thread behind a rank that never arrives. LOCKSTEP
    // mode sets none of this state and is unaffected.
    [[nodiscard]] bool try_begin_hybrid_allocation(const std::vector<AllocatorImpl*>& device_allocators);
    void end_hybrid_allocation();

    void deallocate_buffer(Buffer* buffer);
    void deallocate_buffers();

    std::unordered_set<Buffer*> get_allocated_buffers() const;
    size_t get_num_allocated_buffers() const;
    // Live lockstep allocations for buffer_type (DRAM, L1, or L1_SMALL) as disjoint per-bank [begin, end) ranges
    // in address order. Scans every allocation. When exclude_corruptible is true, omits ranges owned by buffers
    // acknowledged as corruptible for trace allocation tracking.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_allocated_ranges(
        BufferType buffer_type, bool exclude_corruptible = false) const;
    // Live lockstep L1 allocations in address order with core scopes (nullopt for full-lockstep; populated for
    // range-lockstep allocations). When include_unowned is false, omits ranges not backed by a lockstep L1 Buffer in
    // this allocator (such as HYBRID mirrored reservations from a mesh or sub-device allocator). When
    // exclude_corruptible is true, omits ranges owned by buffers acknowledged as corruptible.
    std::vector<ScopedL1Allocation> get_lockstep_l1_allocations(
        bool include_unowned = true, bool exclude_corruptible = false) const;
    // Lock-free O(1) check whether this allocator directly owns any live lockstep L1 Buffer (excluding per-core and
    // mirrored reservations).
    bool has_owned_lockstep_l1_allocations() const {
        return owned_lockstep_l1_count_.load(std::memory_order_acquire) != 0;
    }
    // Lock-free O(1) check whether this allocator has any live L1_SMALL allocations.
    bool has_l1_small_allocations() const { return l1_small_allocation_count_.load(std::memory_order_acquire) != 0; }
    // Live DRAM allocations as disjoint per-bank [begin, end) ranges in address order. Scans every allocation.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_dram_allocations() const;
    // Live per-core L1 allocations on bank_id (HYBRID mode) as uncoalesced disjoint [begin, end) ranges in address
    // order. Scans every allocation on that bank. When exclude_corruptible is true, omits ranges owned by buffers
    // acknowledged as corruptible.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_l1_per_core_allocations(
        uint32_t bank_id, bool exclude_corruptible = false) const;
    // Whether the buffer with this Buffer::unique_id() is allocated at address. Scans every allocated buffer.
    bool is_buffer_allocated_at(size_t unique_id, DeviceAddr address) const;
    // Per-core variant: whether the buffer with unique_id is allocated at address on core (checks per_core_addresses_
    // for per-core buffers, or address() for lockstep buffers).
    bool is_buffer_allocated_at(size_t unique_id, CoreCoord core, DeviceAddr address) const;

    std::uint32_t get_num_banks(const BufferType& buffer_type) const;
    DeviceAddr get_bank_size(const BufferType& buffer_type) const;

    // Check an addressed buffer against its ordinary or small SRAM allocation region.
    void validate_l1_range(DeviceAddr address, DeviceAddr size, BufferType buffer_type = BufferType::L1) const;

    std::uint32_t get_dram_channel_from_bank_id(std::uint32_t bank_id) const;
    CoreCoord get_logical_core_from_bank_id(std::uint32_t bank_id) const;

    int32_t get_bank_offset(BufferType buffer_type, std::uint32_t bank_id) const;

    const std::vector<std::uint32_t>& get_bank_ids_from_dram_channel(std::uint32_t dram_channel) const;
    const std::vector<std::uint32_t>& get_bank_ids_from_logical_core(
        BufferType buffer_type, const CoreCoord& logical_core) const;

    // Whether logical_core has a bank of buffer_type. Same lookup as
    // get_bank_ids_from_logical_core(), but reports absence instead of throwing, for callers
    // validating a core before they need its bank ids.
    bool has_bank(BufferType buffer_type, const CoreCoord& logical_core) const;

    // One lookup where has_bank() followed by get_bank_ids_from_logical_core() is two. Null when
    // the core has no bank of this type.
    const std::vector<uint32_t>* find_bank_ids(BufferType buffer_type, const CoreCoord& logical_core) const;

    DeviceAddr get_base_allocator_addr(const HalMemType& mem_type) const;

    const AllocatorConfig& get_config() const;
    // Alignment can be pulled out of the AllocatorConfig but this getter is a helper
    // so client code does not need to condition based on BufferType
    std::uint32_t get_alignment(BufferType buffer_type) const;

    // This a proxy of get_config().worker_l1_size,
    // this helper function is made for reports.cpp in TTNN and act as a transient member function
    // before we figure out a good memory profile accessor.
    size_t get_worker_l1_size() const;

    Statistics get_statistics(const BufferType& buffer_type) const;
    MemoryBlockTable get_memory_block_table(const BufferType& buffer_type) const;
    void dump_memory_blocks(const BufferType& buffer_type, std::ostream& out) const;

    std::optional<DeviceAddr> get_lowest_occupied_l1_address(std::uint32_t bank_id) const;

    void shrink_allocator_size(const BufferType& buffer_type, DeviceAddr shrink_size, bool bottom_up = true);
    void reset_allocator_size(const BufferType& buffer_type);

    // See <tt-metalium/experimental/allocation_context.hpp> for the thread-local context stack API.

    // High water mark tracking for DRAM allocations during trace capture
    // Delegates to BankManager to account for banking properly
    void begin_dram_high_water_mark_tracking();
    DeviceAddr end_dram_high_water_mark_tracking();
    DeviceAddr get_dram_high_water_mark() const;
    DeviceAddr get_dram_allocation_high_water_mark() const;
    DeviceAddr get_dram_deletion_high_water_mark() const;

    // what does clear even mean on an allocator???
    void clear();

    // AllocatorState Methods
    // Extracts the current state of the allocator.
    AllocatorState extract_state() const;

    // Overrides the current state with the given state, deallocating all of existing buffers.
    void override_state(const AllocatorState& state);

    // Get allocated ranges from this allocator's L1 per-bank sub-allocator.
    // Used at mesh-level allocation time to query device per-bank state.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_l1_allocated_ranges(
        BankManager::AllocatorDependencies::AllocatorID allocator_id) const;

    // Expires on bulk reset or state replacement without extending this allocator's lifetime.
    std::weak_ptr<const void> allocation_lifetime();
    // Mirrors reserve L1 against per-core placement. The owner's reset lifetime lets this allocator retire stale
    // reservations locally, without taking the owning mesh allocator's mutex.
    void mirror_lockstep_allocation(
        DeviceAddr address, DeviceAddr size, size_t owner_id, std::weak_ptr<const void> owner_lifetime);
    void unmirror_lockstep_allocation(DeviceAddr address, size_t owner_id);

    // Device-global L1 arena for allocations that outlive individual programs.
    PersistentL1Arena& persistent_l1() { return persistent_l1_; }
    const PersistentL1Arena& persistent_l1() const { return persistent_l1_; }

    // We likely won't need to perform heap allocation just to expose the user side of Allocator,
    // this is to ease transition so we keep the pointer-to-allocator semantics.
    const std::unique_ptr<Allocator>& view() const;

protected:
    // Initializers for mapping banks to DRAM channels / L1 banks
    void init_one_bank_per_channel();
    void init_compute_and_storage_l1_bank_manager();

    void validate_bank_assignments() const;

    // The region of buffer_type. Throws if the buffer type has no region, such as SYSTEM_MEMORY.
    BankedRegion& region(BufferType buffer_type);
    const BankedRegion& region(BufferType buffer_type) const;

    // Installs buffer_type's region during init.
    void set_region(BufferType buffer_type, BankedRegion banked_region);

private:
    friend class distributed::MeshDeviceImpl;
    friend std::unordered_set<size_t> get_all_unsafe_tracked_ids();

    void register_active_trace(SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void unregister_active_trace(SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void unregister_active_traces(SubDeviceManagerId manager_id);
    std::unordered_map<size_t, std::string> get_unsafe_tracked_ids(
        SubDeviceManagerId manager_id, const distributed::MeshTraceId& trace_id);
    void remove_unsafe_tracked_id(size_t buffer_unique_id);
    void verify_safe_allocation() const;
    void record_allocation_if_unsafe(Buffer* buffer);
    void record_deallocation(size_t buffer_unique_id);
    void record_all_deallocations();
    // Called with mutex_ held; marking buffers must not re-enter allocator deallocation.
    void retire_allocated_buffers();
    void prune_expired_mirrors() const;
    void retire_buffer_if_unreferenced(size_t buffer_unique_id);
    void clear_trace_allocation_state();
    bool in_corruptible_allocation_scope() const;

    mutable std::mutex mutex_;

    // One region per buffer type, indexed by the type. Populated during init and not mutated afterwards. A
    // buffer type without a region, such as SYSTEM_MEMORY, has no manager.
    std::array<BankedRegion, enchantum::count<BufferType>> regions_;
    std::unordered_set<Buffer*> allocated_buffers_;
    std::atomic<size_t> l1_small_allocation_count_{0};
    std::atomic<size_t> owned_lockstep_l1_count_{0};
    std::shared_ptr<const void> allocation_lifetime_;
    struct MirroredAllocation {
        size_t owner_id;
        std::weak_ptr<const void> owner_lifetime;
    };
    mutable std::unordered_map<DeviceAddr, MirroredAllocation> mirrored_allocations_;

    // HYBRID mode: device allocators to query per-bank ranges during lockstep allocation.
    std::vector<AllocatorImpl*> hybrid_device_allocators_;

    // HYBRID mode: per-bank ranges occupied on co-owning ranks' devices (see the setter).
    std::vector<std::pair<DeviceAddr, DeviceAddr>> hybrid_remote_occupied_ranges_;

    // Set while a HYBRID allocation span is open (see try_begin_hybrid_allocation). Not a mutex:
    // a same-thread re-entry must report a bug, not deadlock or hit try_lock's UB.
    std::atomic<bool> hybrid_allocation_in_progress_{false};

    // config_ is stored in a unique_ptr because AllocatorConfig is currently an incomplete type in API directory.
    //
    // TODO(river): revert this to inplace storage if we can shove Allocator into impl.
    std::unique_ptr<AllocatorConfig> config_;

    PersistentL1Arena persistent_l1_;

    // External view of the allocator, this shouldn't need to be a unique_ptr, but currently kept as so to preserve API
    // stability
    // TODO(river): Revisit during API refactor.
    std::unique_ptr<Allocator> view_;

    // Keep tracker-only state after the allocator's original fields so the
    // compiled-in feature does not perturb their cache layout when tracking is disabled.
    bool allocations_unsafe_ = false;
    const bool tracking_enabled_;
    const bool traceback_capture_enabled_;
    const bool skip_program_cache_;
    std::unordered_map<SubDeviceManagerId, std::unordered_set<distributed::MeshTraceId>> active_traces_by_manager_;
    std::unordered_map<SubDeviceManagerId, std::unordered_map<distributed::MeshTraceId, std::unordered_set<size_t>>>
        unsafe_tracked_ids_by_manager_and_trace_;
    std::unordered_map<size_t, std::string> unsafe_allocation_contexts_;
    std::unordered_set<size_t> corruptible_buffer_ids_;
};

// Process-wide and thread-local implementation state used by the trace allocation diagnostics layer.
void push_corruptible_allocation_scope(const std::vector<AllocatorImpl*>& allocators);
void pop_corruptible_allocation_scope();
std::vector<size_t> drain_pending_traceback_ids();
std::unordered_set<size_t> get_all_unsafe_tracked_ids();
void register_traceback_allocator(AllocatorImpl* allocator);
void unregister_traceback_allocator(AllocatorImpl* allocator);

}  // namespace tt::tt_metal

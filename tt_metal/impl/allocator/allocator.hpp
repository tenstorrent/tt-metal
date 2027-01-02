// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <atomic>
#include <optional>
#include <span>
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

    // Another allocator over a chip's memory: the chip's own, or that of the MeshDevice `mesh_id` spanning it.
    struct OtherAllocator {
        const AllocatorImpl* allocator;
        std::optional<int> mesh_id;
    };

    // `other_allocators` matters only to a buffer at caller-given addresses (addressed_allocation): the other
    // allocators over the same chips, whose L1 and DRAM the placement must also stay clear of. They come from a
    // CrossAllocatorPlacement the caller holds across this call.
    DeviceAddr allocate_buffer(Buffer* buffer, const std::vector<OtherAllocator>& other_allocators = {});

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
    // Live DRAM allocations as disjoint per-bank [begin, end) ranges in address order. Scans every allocation.
    std::vector<std::pair<DeviceAddr, DeviceAddr>> get_dram_allocations() const;
    // Whether the buffer with this Buffer::unique_id() is allocated at address. Scans every allocated buffer.
    bool is_buffer_allocated_at(size_t unique_id, DeviceAddr address) const;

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

    // An allocation: one this allocator holds, or, in a refusal at a caller-given address (addressed_allocation), one
    // found there. A DRAM one is Lockstep: the DRAM allocator keeps one range for all of its banks.
    struct Occupant {
        enum class Kind {
            // A buffer this allocator placed at one address on every bank, or, with no buffer_id, a lockstep range it
            // holds without a buffer (one restored by override_state).
            Lockstep,
            // A lockstep allocation held for the MeshBuffer buffer_id, mirrored from its mesh allocator.
            Mirrored,
            PerCore,
            // Persistent L1, coalesced over the queried cores: this allocator's own, or, in a refusal, another
            // allocator's over the same chip.
            Persistent,
        };
        DeviceAddr begin = 0;
        DeviceAddr end = 0;
        Kind kind = Kind::Lockstep;
        // Buffer::unique_id() of the buffer holding it, when this allocator knows the buffer.
        std::optional<size_t> buffer_id;
        // That buffer's device, for a PerCore one.
        std::optional<ChipId> device_id;
        // The core of a PerCore allocation.
        std::optional<CoreCoord> core;
        // In a refusal, the MeshDevice whose allocator holds it, when that is another mesh's.
        std::optional<int> mesh_id;

        // The occupant as a refusal message names it.
        std::string describe() const;
        // Whether both are one allocation: a MeshBuffer's is held by its mesh's allocator and mirrored on each chip.
        bool same_allocation(const Occupant& other) const;
        bool operator==(const Occupant&) const = default;
    };
    // The L1 allocations this allocator holds overlapping [begin, end) that a lockstep placement on `cores` (on every
    // core when nullopt) must avoid: the lockstep ones, the per-core ones on `cores`, and persistent L1 on every core.
    std::vector<Occupant> get_l1_occupants(
        DeviceAddr begin, DeviceAddr end, const std::optional<std::vector<CoreCoord>>& cores) const;
    // The DRAM allocations this allocator holds overlapping [begin, end).
    std::vector<Occupant> get_dram_occupants(DeviceAddr begin, DeviceAddr end) const;

    // Mirror a lockstep allocation (from the mesh-level allocator) into this allocator's lockstep sub-allocator.
    // This marks the region as occupied so per-bank allocators avoid it. `mesh_buffer_id` is the MeshBuffer's
    // unique_id(), which names the mirror.
    void mirror_lockstep_allocation(DeviceAddr address, DeviceAddr size, size_t mesh_buffer_id);
    void unmirror_lockstep_allocation(DeviceAddr address);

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
    void retire_buffer_if_unreferenced(size_t buffer_unique_id);
    void clear_trace_allocation_state();
    bool in_corruptible_allocation_scope() const;

    // A range a buffer asks to be allocated at (BufferImpl::requested_address_ and requested_per_core_addresses_), on
    // every bank or, for a per-core buffer, on `core`, and what the other allocators over the chips hold there.
    struct RequestedRange {
        std::optional<CoreCoord> core;
        BankManager::AddressedRequest request;
        std::vector<Occupant> others;
    };
    // The cores a range lockstep buffer must be free on; nullopt, for every core, for any other lockstep buffer.
    static std::optional<std::vector<CoreCoord>> scoped_cores(const Buffer& buffer);
    // The ranges `buffer` asks for: one, one for each core of a per-core buffer, or none when first fit places it.
    // Called without mutex_, since it takes the other allocators'.
    std::vector<RequestedRange> requested_ranges(
        const Buffer& buffer, const std::vector<OtherAllocator>& other_allocators) const;
    // For each of the `ranges` a per-core buffer asks for, the L1 allocations this allocator holds there: the lockstep
    // ones, and the per-core ones and persistent L1 on its core. Takes mutex_.
    std::vector<std::vector<Occupant>> get_core_l1_occupants(const std::vector<RequestedRange>& ranges) const;
    // Allocation at the requested ranges. Each places all of the buffer or none of it, and throws naming the occupants
    // when a range is taken. Called with mutex_ held.
    DeviceAddr allocate_lockstep_l1_at(
        const Buffer& buffer,
        const RequestedRange& range,
        const std::vector<std::pair<DeviceAddr, DeviceAddr>>& additional_occupied_ranges,
        const std::optional<std::unordered_set<uint32_t>>& scoped_dependent_allocators);
    void allocate_per_core_l1_at(const Buffer& buffer, const std::vector<RequestedRange>& ranges);
    DeviceAddr allocate_dram_at(const Buffer& buffer, const RequestedRange& range);
    // The occupants above with mutex_ held. Persistent L1 is that on `cores` (on every core when nullopt), or, with
    // `persistent_on_every_core`, on every core, as a lockstep placement checks it.
    std::vector<Occupant> own_l1_occupants(
        DeviceAddr begin,
        DeviceAddr end,
        const std::optional<std::vector<CoreCoord>>& cores,
        bool persistent_on_every_core = false) const;
    std::vector<Occupant> own_dram_occupants(DeviceAddr begin, DeviceAddr end) const;
    // The per-core and persistent ones of own_l1_occupants(), not named yet.
    std::vector<Occupant> find_core_l1_occupants(
        DeviceAddr begin,
        DeviceAddr end,
        const std::optional<std::vector<CoreCoord>>& cores,
        bool persistent_on_every_core = false) const;
    // Fills in which buffers hold the occupants in `found`, with one scan of allocated_buffers_, or none when there is
    // nothing to name, as when a placement succeeds.
    void name_occupants(std::span<std::vector<Occupant>> found, BufferType buffer_type) const;
    // What holds a refused range of `buffer_type`, as the refusal names it: this allocator's `occupants` and `others`,
    // each allocation once.
    std::string describe_occupants(
        std::vector<Occupant> occupants, const std::vector<Occupant>& others, BufferType buffer_type) const;
    // Marks every recorded buffer as no longer placed, once the regions are emptied under them (mutex_ held).
    void mark_buffers_unplaced();

    mutable std::mutex mutex_;

    // One region per buffer type, indexed by the type. Populated during init and not mutated afterwards. A
    // buffer type without a region, such as SYSTEM_MEMORY, has no manager.
    std::array<BankedRegion, enchantum::count<BufferType>> regions_;

    // A buffer this allocator placed, recorded by value under mutex_. No Buffer is read through its key: another thread
    // may still be publishing it, or it may be gone, since a graph capture hook can skip deallocate_buffer(). Its range
    // then stays held, and a new Buffer at the same host address takes over the key.
    struct BufferRecord {
        size_t unique_id = 0;
        // Buffer::address(), for a per-core buffer that of its first core.
        DeviceAddr address = 0;
        BufferType buffer_type = BufferType::L1;
        bool per_core = false;
        // False for a live buffer whose allocation deallocate_buffers() or clear() has released.
        bool placed = true;
        // Of a per-core buffer, its device and each core's {bank id, address}.
        ChipId device_id = 0;
        std::vector<std::pair<uint32_t, DeviceAddr>> per_core_addresses;
    };
    std::unordered_map<Buffer*, BufferRecord> allocated_buffers_;
    // The MeshBuffer allocations mirrored from a mesh allocator, by address, to the MeshBuffer's id.
    std::unordered_map<DeviceAddr, size_t> l1_mirrors_;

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
};

// Process-wide and thread-local implementation state used by the trace allocation diagnostics layer.
void push_corruptible_allocation_scope(const std::vector<AllocatorImpl*>& allocators);
void pop_corruptible_allocation_scope();
std::vector<size_t> drain_pending_traceback_ids();
std::unordered_set<size_t> get_all_unsafe_tracked_ids();
void register_traceback_allocator(AllocatorImpl* allocator);
void unregister_traceback_allocator(AllocatorImpl* allocator);

}  // namespace tt::tt_metal

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "program_command_sequence.hpp"

#include "tt-metalium/memory/buffer/buffer.hpp"
#include "tt-metalium/workload/legacy/circular_buffer.hpp"
#include "tt-metalium/workload/legacy/circular_buffer_constants.h"
#include "tt-metalium/workload/legacy/circular_buffer_config.hpp"
#include <tt_stl/assert.hpp>
#include <tt_stl/optional_reference.hpp>
#include "tt-metalium/vocabulary/core_coord.hpp"
#include "tt-metalium/vocabulary/hal_types.hpp"          // HalProgrammableCoreType
#include "tt-metalium/workload/legacy/kernel_types.hpp"  // KernelHandle
#include "tt-metalium/workload/program.hpp"              // KernelGroup
#include "tt-metalium/workload/mesh_workload.hpp"
#include "tt-metalium/memory/buffer/mesh_buffer.hpp"  // detail::make_bound_buffer_footprint
#include "hostdev/remote_dfb_constants.h"  // REMOTE_DFB_OFFSET_NONE
#include "program_device_map.hpp"          // ProgramTransferInfo
#include "program_allocation_support.hpp"
#include "impl/buffers/semaphore.hpp"
#include "impl/metal2_host_api/sram_arena_support.hpp"
#include "tt-metalium/mesh/sub_device_types.hpp"
#include "tt-metalium/memory/tensor/spec/tensor_spec.hpp"                  // Metal 2.0 TensorParameter registry
#include "tt-metalium/workload/specification/tensor_spec_relaxations.hpp"  // Metal 2.0 TensorParameter relaxations
#include "tt-metalium/experimental/sram_arena/sram_arena_properties.hpp"
#include "tt-metalium/experimental/metal2_host_api/sram_arena_parameter.hpp"
#include "tt-metalium/workload/specification/tensor_parameter.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "tt_metal/impl/dataflow_buffer/dataflow_buffer_impl.hpp"
#include <impl/context/context_types.hpp>

#include <tt-umd/types/core_coordinates.hpp>          // CoreType
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId

#include <atomic>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <tt_stl/span.hpp>

namespace tt::tt_metal {

class CircularBufferConfig;
class IDevice;
class JitBuildOptions;
class MeshTensor;

class HWCommandQueue;
class EnqueueProgramCommand;

class Kernel;
struct ScratchpadBindingHandle;

namespace distributed {
class MeshDevice;
class MeshWorkload;
class MeshWorkloadImpl;
}  // namespace distributed

namespace experimental {
class GlobalCircularBuffer;
class CrossNodeDFB;
class PrefetcherPipeImpl;
class KernelConfigBufferImpl;
}  // namespace experimental

namespace program_dispatch {

void assemble_device_commands(
    ProgramCommandSequence& program_command_sequence,
    detail::ProgramImpl& program,
    distributed::MeshDevice* mesh_device,
    SubDeviceId sub_device_id,
    bool use_prefetcher_cache);
}

struct KernelGroup {
    uint32_t programmable_core_type_index{};
    ContextId context_id_{DEFAULT_CONTEXT_ID};
    CoreRangeSet core_ranges;
    // kernel_ids are ordered by processor index
    std::vector<KernelHandle> kernel_ids;
    // RTA/CRTA layout for each kernel
    std::vector<uint32_t> rta_sizes;
    std::vector<uint32_t> crta_offsets;
    std::vector<uint32_t> crta_sizes;
    uint32_t total_rta_size{};
    // kernel_text_offsets is indexed by processor index within core.
    std::vector<uint32_t> kernel_text_offsets;
    dev_msgs::launch_msg_t launch_msg;
    dev_msgs::go_msg_t go_msg;
    // DFBs on the group's cores. Until the program's offsets are finalized, the launch message's local_cb_mask holds
    // only the group's CB mask, which sizes the CB config region; finalize_dfb_masks then writes the DFBs there.
    uint32_t num_local_dfbs{};

    KernelGroup(
        const detail::ProgramImpl& program,
        uint32_t programmable_core_type_index,
        std::vector<KernelHandle> kernel_ids,
        uint64_t local_cb_mask,
        uint32_t num_local_dfbs,
        uint32_t min_remote_cb_start_index,
        const CoreRangeSet& new_ranges,
        const dev_msgs::Factory& dev_msgs_factory);

    CoreType get_core_type() const;
};

// Contains the program's worker memory map
struct ProgramConfig {
    uint32_t rta_offset;
    uint32_t sem_offset;
    uint32_t sem_size;
    uint32_t cb_offset;
    uint32_t cb_size;
    uint32_t dfb_offset;
    uint32_t dfb_size;
    uint32_t local_cb_size;
    // CrossNodeDFB dense index byte offset from kernel_config_base, or
    // REMOTE_DFB_OFFSET_NONE when no CrossNodeDFB participants are present.
    // Dense region: word[0]=num_slots, then num_slots × fixed 3-word entries
    // [absolute_config_buffer_addr, entry_size, relay_dfb_id]. Full per-core pages
    // (fifo/NOC/credits) live in a dedicated program-owned L1 config Buffer rather than
    // inflating every worker-config ringbuffer slot.
    uint32_t cross_node_dfb_offset = REMOTE_DFB_OFFSET_NONE;
    // PrefetcherPipe dense index byte offset from kernel_config_base, or
    // REMOTE_DFB_OFFSET_NONE when no PrefetcherPipe attachments are present.
    uint32_t prefetcher_pipe_offset = REMOTE_DFB_OFFSET_NONE;
    uint32_t kernel_text_offset;  // offset of first kernel bin
    uint32_t kernel_text_size;    // max size of all kernel bins across all kernel groups
};

// Bytes of `kernel_group`'s packed kernel text, from the start of the program's text section: what a
// core of the group needs in a kernel config buffer.
uint32_t kernel_text_footprint(const KernelGroup& kernel_group, const ProgramConfig& program_config);

// Represents the status of Program Kernel Binaries in Device DRAM with respect to the dispatcher
enum class ProgramBinaryStatus : uint8_t {
    NotSent = 0,    // Binaries have not been written
    InFlight = 1,   // Fast Dispatch Commands to write the binaries to DRAM has been issued
    Committed = 2,  // Binaries have been committed to DRAM
};

namespace detail {

struct ProgramOffsetsState {
    // Base offset for Program Configs across all core types, wrt kernel config slot start address
    uint32_t config_base_offset = 0;
    // Incremental offset. Will correspond to the size of the program config per core, once the
    // program is finalized.
    uint32_t offset = 0;
    // Unique RTA offset.
    uint32_t rta_offset = 0;
    // Semaphore offsets and sizes.
    uint32_t sem_offset = 0;
    uint32_t sem_size = 0;
    // CB offsets and sizes.
    uint32_t cb_offset = 0;
    uint32_t cb_size = 0;
    uint32_t local_cb_size = 0;
    uint32_t dfb_offset = 0;
    uint32_t dfb_size = 0;
    // CrossNodeDFB offset from config base, or REMOTE_DFB_OFFSET_NONE if none.
    uint32_t cross_node_dfb_offset = REMOTE_DFB_OFFSET_NONE;
    // PrefetcherPipe offset from config base, or REMOTE_DFB_OFFSET_NONE if none.
    uint32_t prefetcher_pipe_offset = REMOTE_DFB_OFFSET_NONE;
    // Kernel binary offsets and sizes.
    uint32_t kernel_text_offset = 0;
    uint32_t kernel_text_size = 0;
};

// Callable types for dependency injection
using KernelsGetter = std::function<std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>&(uint32_t index)>;
using KernelGroupsGetter = std::function<std::vector<std::shared_ptr<KernelGroup>>&(uint32_t index)>;
using SemaphoresGetter = std::function<const std::vector<Semaphore>&()>;

// Internal class for holding a group of programs for parallel compilation.
class ProgramCompileGroup {
private:
    std::mutex mutex_;
    std::unordered_map<IDevice*, std::unique_ptr<Program>> program_device_map_;

public:
    ProgramCompileGroup() = default;

    ~ProgramCompileGroup();

    // Add a program to the compile group. Throws if the program already exists in the group.
    void add_program(IDevice* device, std::unique_ptr<Program> program);

    // Compiles all programs in the group
    void compile_all(bool force_slow_dispatch);

    // Finalize program offsets for all programs in the group
    void finalize_offsets();

    // Write runtime args for all programs in the group
    void write_runtime_args(bool force_slow_dispatch);

    // Remove and return a program from the compile group
    std::unique_ptr<Program> remove_program(IDevice* device);

    void clear();

    bool contains(IDevice* device);
};

// One (device, core, address) entry of a per-core HYBRID L1 allocation.
struct PerCoreTensorRange {
    distributed::MeshCoordinate device_coord;
    CoreCoord core;
    DeviceAddr address = 0;
};

// Lightweight bind-time record captured on ProgramImpl without allocator locks or heap allocations.
// Promoted to a full BoundTensorFootprint only when recorded into a command list.
struct BoundTensorBinding {
    BufferType buffer_type = BufferType::DRAM;
    DeviceAddr address = 0;
    DeviceAddr size_per_bank = 0;
    std::optional<size_t> buffer_id;
    std::optional<SubDeviceId> sub_device_id;
    bool per_core_allocation = false;
    bool range_lockstep_allocation = false;
    // Populated only for per-core or range-lockstep L1/L1_SMALL buffers so command-list capture can extract core
    // scopes and per-core addresses without paying for heap allocations on every eager Program bind.
    std::weak_ptr<const distributed::MeshBuffer> mesh_buffer;
};

// Lightweight bind-time record for a bound SRAMArenaParameter (zero heap allocations, zero allocator locks).
struct BoundSRAMArenaBinding {
    DeviceAddr address = 0;
    DeviceAddr size_per_bank = 0;
    std::optional<size_t> buffer_id;
};

// The device memory a bound TensorParameter or program buffer occupies, whether or not an allocation backs it.
struct BoundTensorFootprint {
    BufferType buffer_type = BufferType::DRAM;
    DeviceAddr address = 0;
    DeviceAddr size_per_bank = 0;
    // MeshBuffer::unique_id() of the tensor's allocation when it was bound. Empty when the tensor does not own its
    // allocation.
    std::optional<size_t> buffer_id;
    // Sub-device whose local allocator owns this buffer, when allocated on a sub-device local allocator.
    std::optional<SubDeviceId> sub_device_id;
    // Physical device ID when this footprint is owned directly by a physical IDevice allocator (e.g., a borrowed
    // CrossNodeDFB data buffer), rather than a MeshDevice allocator.
    std::optional<ChipId> owner_device_id;
    // Narrowed L1/L1_SMALL core scope for per-core or range-lockstep allocations (nullopt for full-lockstep /
    // interleaved access).
    std::optional<CoreRangeSet> cores;
    // Mesh coordinates that access this buffer (nullopt means all local devices in the mesh).
    std::optional<distributed::MeshCoordinateRangeSet> device_ranges;
    // True when backed by a per-core HYBRID L1 allocation, even if per_core_ranges is empty after filtering to local
    // coordinates or program device_ranges.
    bool per_core_allocation = false;
    // Per-(device, core) addresses for per-core HYBRID L1 allocations within the local/scoped device_ranges.
    std::vector<PerCoreTensorRange> per_core_ranges;
};

BoundTensorBinding make_bound_tensor_binding(const MeshTensor& tensor);
BoundTensorFootprint make_bound_buffer_footprint(
    const distributed::MeshBuffer& mesh_buffer,
    const std::optional<distributed::MeshCoordinateRangeSet>& device_ranges = std::nullopt);
BoundTensorFootprint make_bound_tensor_footprint(
    const MeshTensor& tensor, const std::optional<distributed::MeshCoordinateRangeSet>& device_ranges = std::nullopt);
BoundTensorFootprint make_bound_tensor_footprint(
    const BoundTensorBinding& binding,
    const std::optional<distributed::MeshCoordinateRangeSet>& device_ranges = std::nullopt);

// The internal implementation of the Program class. Program is a view of this class that's usable by API clients.
class ProgramImpl : public std::enable_shared_from_this<ProgramImpl> {
public:
    explicit ProgramImpl(ContextId context_id = DEFAULT_CONTEXT_ID);

    ProgramImpl(const ProgramImpl& other) = delete;
    ProgramImpl& operator=(const ProgramImpl& other) = delete;

    ProgramImpl(ProgramImpl&& other) = default;
    ProgramImpl& operator=(ProgramImpl&& other) = default;

    ~ProgramImpl() noexcept;

    // CB mask width derived from kernel_config_msg_t::local_cb_mask type
    using LocalCBMaskType = typename dev_msgs::kernel_config_msg_t::
        FieldTraits<false, dev_msgs::kernel_config_msg_t::Field::local_cb_mask>::element_type;
    static constexpr size_t cb_mask_width_ = sizeof(LocalCBMaskType) * 8;

    ContextId get_context_id() const { return context_id_; }

    void set_runtime_id(ProgramId id);
    ProgramId get_runtime_id() const;
    ProgramId get_id() const;
    std::size_t num_kernels() const;
    std::span<const std::shared_ptr<CircularBufferImpl>> circular_buffers() const;
    void check_circular_buffers_bound();
    const std::vector<Semaphore>& semaphores() const;
    const std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>>& dataflow_buffers()
        const;
    KernelGroup* kernels_on_core(const CoreCoord& core, uint32_t programmable_core_type_index);
    std::vector<std::shared_ptr<KernelGroup>>& get_kernel_groups(uint32_t programmable_core_type_index);
    std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& get_kernels(uint32_t programmable_core_type_index);
    void add_buffer(std::shared_ptr<Buffer> buf);
    void release_buffers();
    std::vector<std::shared_ptr<CircularBufferImpl>> circular_buffers_on_core(const CoreCoord& core) const;
    std::vector<std::shared_ptr<CircularBufferImpl>> circular_buffers_on_corerange(const CoreRange& cr) const;
    std::vector<CoreRange> circular_buffers_unique_coreranges() const;
    std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>> dataflow_buffers_on_core(
        const CoreCoord& core) const;
    std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>>
    dataflow_buffers_on_corerange(const CoreRange& cr) const;
    std::vector<CoreRange> dataflow_buffers_unique_coreranges() const;
    std::vector<std::reference_wrapper<const Semaphore>> semaphores_on_core(
        const CoreCoord& core, CoreType core_type) const;
    void init_semaphores(
        const IDevice& device, const CoreCoord& logical_core, uint32_t programmable_core_type_index) const;
    std::vector<std::vector<CoreCoord>> logical_cores() const;
    CoreRangeSet tensix_kernel_cores() const;
    /// Compiles all kernels in the program for `device`. Binaries are written to
    /// `<cache root>/<build key>/kernels/<kernel name>/<kernel hash>/`, where the cache root is TT_METAL_CACHE
    /// (default ~/.cache/tt-metal-cache/).
    ///  - The build key hashes the device build configuration: architecture, compiler flags and version, dispatch
    ///    core config, number of HW CQs, harvesting (without coordinate virtualization) and compile-affecting
    ///    rtoptions (watcher, sanitizer, DPRINT and other debug features).
    ///  - The kernel hash combines the build key with the kernel's compile-time args, defines, CB/DFB formats and
    ///    other kernel-type attributes (e.g. NOC, math fidelity).
    /// Each kernel hash is built at most once per process (see experimental::ClearKernelCache). Across processes,
    /// objects on disk are reused unless the content hash of a source or header dependency changed (or
    /// TT_METAL_FORCE_JIT_COMPILE is set). A program is compiled once per build key; later calls return early.
    void compile(IDevice* device, bool force_slow_dispatch = false);
    void compile_and_allocate(IDevice* device, bool force_slow_dispatch);
    void invalidate_circular_buffer_allocation();
    void invalidate_dataflow_buffer_allocation();
    // Call before allocate_circular_buffers, allocate_dataflow_buffers and allocate_scratchpads.
    // Seals the program's cores in the device's persistent L1 and sets the base address of every registered region.
    void prepare_ephemeral_allocation(const IDevice* device);
    // Always used in conjunction with validate_circular_buffer_region and compile
    void allocate_circular_buffers(const IDevice* device);
    void allocate_dataflow_buffers(const IDevice* device);
    // Metal 2.0 only: allocate Program-scope L1 for each kernel's scratchpads,
    // and patch the base address into the CRTA buffer
    void allocate_scratchpads(const IDevice* device);
    // Reject arena scratchpads whose storage has not been bound before execution. Mock devices are exempt.
    void validate_scratchpad_bindings() const;
    bool is_finalized() const;
    bool is_compiled() const { return !compiled_.empty(); }
    void set_finalized();
    bool is_cached() const { return this->cached_device_hash_.has_value(); }
    void set_cached(uint64_t device_hash) { this->cached_device_hash_ = device_hash; }
    void set_reload_table(uint32_t addr, const CoreRangeSet& cores) {
        this->reload_table_addr_ = addr;
        this->reload_core_ranges_ = cores;
    }
    // What a kernel group's launch message carries: the table address if the group reloads, else 0.
    // Every core of a group shares that launch message, so the nominated cores must cover the whole
    // group or none of it: a partially covered group would hand its other cores a table they were
    // not built for, and they would run another core's binary.
    uint32_t get_reload_table_addr(const CoreRangeSet& group_cores) const {
        if (!this->reload_table_addr_.has_value() || !this->reload_core_ranges_.intersects(group_cores)) {
            return 0;
        }
        TT_FATAL(
            this->reload_core_ranges_.contains(group_cores),
            "reload_core_ranges {} covers only part of a kernel group {}: a kernel group shares one launch "
            "message, so every core of the group must reload or none of it",
            this->reload_core_ranges_,
            group_cores);
        return *this->reload_table_addr_;
    }
    const std::optional<uint64_t>& get_cached() const { return this->cached_device_hash_; }
    std::shared_ptr<Kernel> get_kernel(KernelHandle kernel_id) const;
    ProgramConfig& get_program_config(uint32_t programmable_core_type_index);
    const ProgramConfig& get_program_config(uint32_t programmable_core_type_index) const;
    // The sub-devices whose cores hold the program's kernels, or objects that fast dispatch writes to their cores.
    const std::vector<SubDeviceId>& determine_sub_device_ids(const IDevice* device);
    // What puts the program on a sub-device, for an error message. Empty if nothing does.
    std::string describe_on_sub_device(const IDevice* device, SubDeviceId sub_device_id);

    void generate_trace_dispatch_commands(distributed::MeshDevice* mesh_device, bool use_prefetcher_cache);
    std::unordered_map<uint64_t, ProgramCommandSequence>& get_trace_cached_program_command_sequences() noexcept;

    // debug/test
    uint32_t get_sem_base_addr(IDevice* device, CoreCoord logical_core, CoreType core_type);
    uint32_t get_cb_base_addr(IDevice* device, CoreCoord logical_core, CoreType core_type);
    uint32_t get_sem_size(IDevice* device, CoreCoord logical_core, CoreType core_type) const;
    uint32_t get_cb_size(IDevice* device, CoreCoord logical_core, CoreType core_type) const;
    void set_last_used_command_queue_for_testing(HWCommandQueue* queue);
    HWCommandQueue* get_last_used_command_queue() const;

    void set_kernels_bin_buffer(const distributed::MeshDevice& mesh_device, const std::shared_ptr<Buffer>& buffer);

    // Runtime binary reload: see internal::ReloadTable (ProgramDescriptor::reload_table).
    std::optional<uint32_t> reload_table_addr_;
    CoreRangeSet reload_core_ranges_;

    void populate_dispatch_data(IDevice* device);

    // Lays out the program's kernel-config block. Checks no size limit: where the block runs is only
    // known at launch, which checks it with check_kernel_config_fits.
    void finalize_offsets(IDevice* device);

    // Lays out the kernel-config block of `programs` for each programmable core type, in core-type
    // index order. Writes each kernel group's offsets (RTAs, kernel text) into the group and returns
    // the program-level offsets and size; checks no size limit and stores nothing on the programs.
    static std::vector<ProgramOffsetsState> compute_program_offsets_and_size(
        ContextId context_id,
        IDevice* device,
        const KernelsGetter& kernels_getter,
        const KernelGroupsGetter& kernel_groups_getter,
        const SemaphoresGetter& semaphores_getter,
        ttsl::Span<ProgramImpl*> programs);

    // Helper function to finalize program offsets with custom getters: lays out the block and stores it
    // on the programs, checking no size limit. Returns the maximum kernel binaries size among all the
    // programs, to determine whether the mesh workload can fit in the prefetcher cache all of the
    // programs in it.
    // context_id is which context the program and device belong to
    static uint32_t finalize_program_offsets(
        ContextId context_id,
        IDevice* device,
        const KernelsGetter& kernels_getter,
        const KernelGroupsGetter& kernel_groups_getter,
        const SemaphoresGetter& semaphores_getter,
        ttsl::Span<ProgramImpl*> programs);

    // Throws if this program's kernel-config block does not fit where it runs on `device`: its core
    // type's KERNEL_CONFIG window, except the Tensix kernel binaries, which go in `kernel_config_buffer`
    // when one is given. Does nothing for a program that is not finalized.
    void check_kernel_config_fits(
        IDevice* device, const experimental::KernelConfigBufferImpl* kernel_config_buffer = nullptr);

    // Whether `program`'s whole kernel-config block, kernel binaries included, fits each core type's KERNEL_CONFIG
    // window on `device`: what check_kernel_config_fits checks with no kernel config buffer, without throwing.
    static bool fits_kernel_config_window(ContextId context_id, IDevice* device, const ProgramImpl& program);

    // Marks a fast-dispatch kernels' program. Its Tensix KERNEL_CONFIG window ends at DEFAULT_UNRESERVED, where the
    // dispatch kernels' own L1 starts, rather than at the allocator's l1_unreserved_base, which a large
    // worker_l1_size pulls below it.
    void set_runs_on_dispatch_cores() { runs_on_dispatch_cores_ = true; }

    // The same check for programs laid out together, as a MeshWorkload's are: `program` is any of them,
    // since they share one layout, and the getters name the kernels of all of them, for the error's
    // breakdown.
    static void check_kernel_config_fits(
        ContextId context_id,
        IDevice* device,
        const KernelsGetter& kernels_getter,
        const KernelGroupsGetter& kernel_groups_getter,
        const ProgramImpl& program,
        const experimental::KernelConfigBufferImpl* kernel_config_buffer);

    std::vector<uint32_t>& get_program_config_sizes() noexcept { return program_config_sizes_; }

    CBHandle add_circular_buffer(const CoreRangeSet& core_range_set, const CircularBufferConfig& config);
    CBHandle add_circular_buffer(
        const CoreRangeSet& core_range_set,
        const CircularBufferConfig& config,
        const experimental::GlobalCircularBuffer& global_circular_buffer);

    // Register a DFB, defaulting its allocation placement to its configuration nodes.
    // side-effect: Invalidates program allocation.
    uint32_t add_dataflow_buffer(
        const CoreRangeSet& core_range_set,
        const experimental::dfb::DataflowBufferConfig& config,
        ttsl::optional_reference<const CoreRangeSet> allocation_core_range_set = std::nullopt);

    uint32_t assign_dfb_device_slot(const experimental::dfb::detail::DataflowBufferImpl& dfb) const;

    // Declare an alias relationship: secondary shares primary's L1 address.
    void set_dfb_alias(uint32_t primary_id, uint32_t secondary_id);

    // Per-core CrossNodeDFB participant record. Host storage is sparse: a core only lists
    // slots it participates in. Device config is still dense by program-wide remote_dfb_id
    struct CrossNodeDFBParticipant {
        uint8_t remote_dfb_id;
        // Absolute L1 address of this slot's page in its dedicated sharded config Buffer.
        uint32_t config_page_addr;
        uint32_t entry_size;
        uint8_t relay_dfb_id;
    };

    // Per-core PrefetcherPipe slot record. A slot is reserved (geometry only) before the program
    // compiles and bound to a live pipe object afterwards: `pipe_identity` / `config_page_addr` /
    // `num_credit_lanes` stay 0 / 0 / 1 until commit_prefetcher_pipe_slot_bind copies them from the
    // core's own pipe or, on one of the slot's extra cores, the accessor group's first pipe. The record
    // holds values only, so dispatch never reads the pipe itself; by the time a program is enqueued
    // every participant must be bound.
    struct PrefetcherPipeParticipant {
        uint8_t prefetcher_pipe_id;
        uint32_t config_page_addr;
        uint32_t entry_size;
        uint8_t relay_dfb_id;
        // identity() of the pipe this core's slot is bound to, 0 until bound. The pipe may be
        // destroyed while the program lives on; the sticky-binding checks still know which pipe it was.
        experimental::PrefetcherPipeIdentity pipe_identity{0};
        // The bound pipe's num_credit_lanes(). On a sender-only slot it can differ from the slot's.
        uint32_t num_credit_lanes = 1;
        bool is_bound() const { return pipe_identity != experimental::PrefetcherPipeIdentity{0}; }
    };

    // Program-wide PrefetcherPipe slot (dense [0, num) id space, one per kernel accessor, i.e. per
    // (kernel, PrefetcherPipeBinding)). The slot is the attachment point between a compiled
    // Program and a live pipe: it holds only the geometry the program was built against, so
    // finalize / dispatch never need a live pipe; the per-core PrefetcherPipeParticipant records
    // are its device-side entries, filled when a pipe binds.
    struct PrefetcherPipeSlot {
        CoreRangeSet cores;           // every core the slot is present on in this program
        CoreRangeSet receiver_cores;  // subset of `cores` where this slot's kernel is a pipe receiver
        // Subset of `cores` where this slot's kernel runs but none of its pipes has a sender or receiver (the
        // binding's extra_nodes); they take the record of the accessor group's first pipe.
        CoreRangeSet extra_cores;
        uint32_t ring_size = 0;
        uint32_t entry_size = 0;
        // Receiver-side credit lanes P this program declares for the slot (the receiver kernel's
        // num_threads, which a relay DFB's num_producers must equal). A pipe binding receivers here
        // must have been carved with this many. 1 on sender-only slots, which take the bound pipe's.
        uint32_t num_credit_lanes = 1;
        std::optional<uint32_t> relay_dfb_host_id;
    };

    // Read-only accessor for dispatch to iterate CrossNodeDFB participant records.
    const std::unordered_map<CoreCoord, std::vector<CrossNodeDFBParticipant>>& get_per_core_cross_node_dfbs() const {
        return per_core_cross_node_dfbs_;
    }

    const std::unordered_map<uint8_t, experimental::CrossNodeDFB>& cross_node_dfbs() const { return cross_node_dfbs_; }
    const EphemeralAllocationMetadata& cb_allocation_metadata() const { return cb_allocation_metadata_; }
    const EphemeralAllocationMetadata& dfb_allocation_metadata() const { return dfb_allocation_metadata_; }

    // Program-wide slot count (dense [0, num) remote_dfb_id space).
    uint8_t num_cross_node_dfb_slots() const { return next_cross_node_dfb_slot_; }

    // Wire a CrossNodeDFB onto its all_cores and store it under the new slot id.
    uint8_t add_cross_node_dfb(experimental::CrossNodeDFB gdfb);

    const experimental::CrossNodeDFB& get_cross_node_dfb(uint8_t remote_dfb_id) const;
    experimental::CrossNodeDFB& get_cross_node_dfb(uint8_t remote_dfb_id);

    // Mark a normal local DFB as the typed relay for a CrossNodeDFB this core participates in.
    // The local DFB borrows the CrossNode data buffer; its device_slot is emitted
    // only on receiver cores and consumed by CrossNodeDFB::bind_relay().
    void register_cross_node_relay_dfb(
        const CoreRangeSet& receiver_cores, uint8_t remote_dfb_id, uint32_t relay_dfb_host_id);

    // Retarget the data ring of an existing CrossNodeDFB slot to `buffer`.
    void update_dynamic_cross_node_dfb_address(uint8_t remote_dfb_id, Buffer& buffer);

    const std::unordered_map<CoreCoord, std::vector<PrefetcherPipeParticipant>>& get_per_core_prefetcher_pipes() const {
        return per_core_prefetcher_pipes_;
    }

    uint8_t num_prefetcher_pipe_slots() const { return static_cast<uint8_t>(prefetcher_pipe_slots_.size()); }
    const PrefetcherPipeSlot& get_prefetcher_pipe_slot(uint8_t prefetcher_pipe_id) const;

    // Reserve a PrefetcherPipe slot from geometry alone (before compile). `receiver_cores` is the
    // subset of `cores` on which this slot's kernel consumes, and `extra_cores` the subset, disjoint
    // from it, on which no pipe of the slot has an endpoint; `num_credit_lanes` is the P those
    // receivers run with (1 when `receiver_cores` is empty). Returns the dense slot id the kernel
    // constructs its PrefetcherPipe with.
    uint8_t reserve_prefetcher_pipe_slot(
        const CoreRangeSet& cores,
        const CoreRangeSet& receiver_cores,
        const CoreRangeSet& extra_cores,
        uint32_t ring_size,
        uint32_t entry_size,
        uint32_t num_credit_lanes);

    // Binding a live pipe to a reserved slot on `cores` (a subset of the slot's cores whose sender /
    // receiver split matches the pipe's) is split in two so a batch of bindings can be checked in
    // full before any of it lands (a rejected Program::set_program_run_args must leave the program untouched):
    //   check_prefetcher_pipe_slot_bind validates the pipe against the slot geometry and credit
    //     lanes, the sticky per-core binding and the relay ring agreement. No mutation.
    //     `preflight` accumulates what earlier checks in the same batch would commit (ring address
    //     per relay slot, pipe per core) so two bindings in one batch are checked against each
    //     other as well as against committed state.
    //   commit_prefetcher_pipe_slot_bind points the slot's relay DFB (if any) at the pipe ring and
    //     fills the per-core records. Only valid right after a successful check of the same batch.
    // Rebinding the same pipe is a no-op. A different pipe on an already-bound core is rejected
    // unless it replaces `replaced`, the identity of the pipe the parameter was bound to, whose key
    // it matches.
    // Legal after compile.
    struct PrefetcherPipeBindPreflight {
        std::unordered_map<uint8_t, DeviceAddr> relay_rings;
        // (slot, core) -> pipe checked earlier in this batch; a second pipe on the same core is a
        // collision (e.g. two pipes carved with the same sender node under one sender accessor).
        std::map<std::pair<uint8_t, CoreCoord>, const experimental::PrefetcherPipeImpl*> claimed;
    };
    void check_prefetcher_pipe_slot_bind(
        uint8_t prefetcher_pipe_id,
        const CoreRangeSet& cores,
        const experimental::PrefetcherPipeImpl& prefetcher_pipe,
        experimental::PrefetcherPipeIdentity replaced,
        PrefetcherPipeBindPreflight& preflight) const;
    void commit_prefetcher_pipe_slot_bind(
        uint8_t prefetcher_pipe_id, const CoreRangeSet& cores, const experimental::PrefetcherPipeImpl& prefetcher_pipe);

    // The slot whose relay DFB is `relay_dfb_host_id`, if that DFB relays a pipe.
    std::optional<uint8_t> get_prefetcher_pipe_id_for_relay(uint32_t relay_dfb_host_id) const;

    // Finalize-time check for `kernel_group`: on every receiver core of a PrefetcherPipe slot,
    // some Quasar DM kernel must run exactly P = the slot's credit lanes threads (hart tid binds
    // to lane tid on device, where the guard is a debug-only ASSERT). Works from slot geometry, so
    // it holds before any pipe is bound.
    void validate_prefetcher_pipe_consumer_threads(const KernelGroup& kernel_group) const;

    // Mark a borrowed-memory local DFB as the typed relay of a PrefetcherPipe slot on that slot's
    // receiver cores. Validated against the slot geometry (before compile, before any pipe is
    // bound); the relay's num_producers becomes the slot's credit lanes. The DFB is pointed at the
    // ring when a pipe binds (immediately for pipes already bound). Its device_slot is emitted only
    // on receiver cores and consumed by PrefetcherPipe::bind_relay().
    void register_prefetcher_pipe_relay_dfb(uint8_t prefetcher_pipe_id, uint32_t relay_dfb_host_id);

    // What a program bakes in from the pipe it binds: config page and ring addresses, entry size,
    // credit lanes and core layout. A pipe whose key matches the bound one's can replace it, e.g. one
    // re-carved at the same addresses after the bound pipe was destroyed. A DRAM sender's core is not
    // in it (sender_cores is empty): receivers read the sender's address from their config pages, so
    // the program does not depend on which DRAM core sends. The program cache key
    // (PrefetcherPipe::attribute_values) covers every field here, so a cache hit always rebinds.
    struct PrefetcherPipeBindingKey {
        experimental::SenderCoreType sender_core_type{};
        CoreRangeSet sender_cores;
        CoreRangeSet receiver_cores;
        uint32_t config_address = 0;
        uint32_t buffer_address = 0;
        uint32_t initial_entry_size = 0;
        uint32_t ring_size = 0;
        uint32_t num_credit_lanes = 1;
        bool operator==(const PrefetcherPipeBindingKey&) const = default;
        // Equal but for config_address and buffer_address: a program bound to a pipe with one key runs a pipe with
        // the other once those two addresses are rewritten in its commands.
        bool same_geometry(const PrefetcherPipeBindingKey& other) const;
    };
    static PrefetcherPipeBindingKey prefetcher_pipe_binding_key(
        const experimental::PrefetcherPipeImpl& prefetcher_pipe);

    // Metal 2.0: a PrefetcherPipeParameter's placement in this program. One parameter may feed
    // several slots (one per accessor group that names it), on the cores where that group's
    // kernel runs and the parameter's pipe is present. The spec names no sender: on a sender-role
    // slot `cores` is every node the sender kernel runs on other than its extra nodes (one per pipe
    // in the accessor group), and the bind claims the one that is the supplied pipe's sender.
    struct PrefetcherPipeParameterBinding {
        // Mesh the program was built for; a bound pipe must live on it (its config pages and ring
        // are L1 on that mesh).
        distributed::MeshDevice* device = nullptr;
        CoreRangeSet receivers;
        uint32_t ring_size = 0;
        struct SlotCores {
            uint8_t prefetcher_pipe_id;
            CoreRangeSet cores;
            // This parameter is its accessor group's first pipe, so its bind also gives the slot's
            // extra cores this pipe's record.
            bool binds_extra_cores = false;
            bool sender_role = false;
        };
        std::vector<SlotCores> slots;
        // identity() of the pipe Program::set_program_run_args bound, 0 until one is. Same-pipe checks compare
        // this, not the address: a destroyed pipe's address can be reused by a new pipe, but its
        // identity never is. The bound pipe may be destroyed while the program lives on; a later bind
        // may replace it only with a pipe of the same bound_pipe_key.
        experimental::PrefetcherPipeIdentity bound_pipe_identity{0};
        PrefetcherPipeBindingKey bound_pipe_key;
        // Non-owning liveness record captured once when the pipe binds, used by checked command-list replay.
        std::optional<experimental::PrefetcherPipeLivenessRecord> liveness_record;
        bool is_bound() const { return bound_pipe_identity != experimental::PrefetcherPipeIdentity{0}; }
        // Whether `pipe` may be bound: nothing is bound yet, it is the bound pipe, or it matches the
        // bound pipe's key.
        bool accepts(const experimental::PrefetcherPipeImpl& pipe) const;
    };
    void register_prefetcher_pipe_parameter(const std::string& name, PrefetcherPipeParameterBinding&& binding);
    const PrefetcherPipeParameterBinding* get_prefetcher_pipe_parameter(const std::string& name) const;
    std::vector<std::string> get_registered_prefetcher_pipe_parameter_names() const;
    // Bind each named parameter to its pipe, on every slot the parameter feeds. All-or-nothing:
    // every pair is validated (pipe geometry against the parameter, then every slot bind) before
    // the first mutation, so a rejected batch leaves the program and the pipes as they were. A
    // parameter already bound to the same pipe is a no-op; to a pipe with the same binding key, the
    // new pipe replaces it; to any other pipe: rejected.
    struct PrefetcherPipeParameterBind {
        std::string name;
        const experimental::PrefetcherPipeImpl* pipe;
    };
    void bind_prefetcher_pipe_parameters(std::span<const PrefetcherPipeParameterBind> binds);
    // The cores a parameter's slot placement binds for `prefetcher_pipe`: the placement's cores
    // on a receiver-role slot; on a sender-role slot, the pipe's sender node, which must be one
    // of them (throws otherwise, naming parameter `name`).
    static CoreRangeSet prefetcher_pipe_slot_bind_cores(
        const std::string& name,
        const PrefetcherPipeParameterBinding::SlotCores& slot_cores,
        const experimental::PrefetcherPipeImpl& prefetcher_pipe);

    // Allocates TCs and remapper configs, cannot be done on creation because we need to determine if a set of DFBs on a
    // core require remapper being enabled
    void finalize_dataflow_buffer_configs();

    // Rejects implicit-sync DFBs under Quasar NOC API v1, which cannot complete their transactions.
    void validate_dataflow_buffer_noc_api_version(ContextId device_context_id) const;

    std::shared_ptr<CircularBufferImpl> get_circular_buffer(CBHandle cb_id) const;

    std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl> get_dataflow_buffer(
        uint32_t dfb_id) const;

    // A single DFB size override request, resolved to a DFB id. Overrides are applied as a batch
    // so an alias group can be validated for agreement before any mutation.
    struct DfbSizeOverride {
        uint32_t dfb_id;
        std::optional<uint32_t> entry_size;
        std::optional<uint32_t> num_entries;
    };

    void apply_dfb_size_overrides(const std::vector<DfbSizeOverride>& overrides);

    // Ensures that statically allocated circular buffers do not grow into L1 buffer space
    void validate_circular_buffer_region(const IDevice* device);
    // True if any static CB region of this program covers a core claimed through ServiceCoreManager on
    // any physical device behind `device`. False (and cheap) when nothing is claimed.
    bool cb_regions_touch_service_cores(const IDevice* device) const;
    // Records the lockstep fast-path state after a full validation (see simple_l1_validation_cached_).
    void cache_simple_l1_validation(const IDevice* device);
    // True if a cached compile_and_allocate on `device` may replace the full CB/DFB validation with the
    // lockstep L1 frontier check.
    bool simple_l1_validation_usable(const IDevice* device) const;
    void validate_dataflow_buffer_region(const IDevice* device);
    // Ensures that circular buffer core ranges are within the device compute grid
    void validate_circular_buffer_core_ranges(const IDevice* device);

    // Deallocate circular buffers and unregister from devices
    void deallocate_circular_buffers();

    // CB tracking for SHM memory reporting
    // Merge exact core-range unions before expanding to individual cores.
    void merge_cb_l1_regions_by_core_range(
        std::map<CoreRange, std::vector<std::pair<uint64_t, uint64_t>>>& regions_per_range) const;
    static std::map<CoreCoord, std::vector<std::pair<uint64_t, uint64_t>>> expand_cb_l1_regions_per_core(
        const std::map<CoreRange, std::vector<std::pair<uint64_t, uint64_t>>>& regions_per_range);

    KernelHandle add_kernel(const std::shared_ptr<Kernel>& kernel, const HalProgrammableCoreType& core_type);

    // Allocate the next free semaphore ID on the given cores and insert the semaphore.
    // Returns the allocated ID; TT_FATALs if no slot can be found.
    uint32_t create_semaphore(const CoreRangeSet& crs, uint32_t initial_value, CoreType core_type);

    // Insert a semaphore at the caller-specified ID. Used by:
    //   - Construction paths where the ID is already decided upstream (ProgramDescriptor ctor path).
    //   - create_semaphore above
    // The ProgramDescriptor path is something of a hack; it will eventually be deprecated in favor of Metal 2.0.
    void add_semaphore(const CoreRangeSet& crs, uint32_t semaphore_id, uint32_t init_value, CoreType core_type);

    // Validates that a semaphore ID is within bounds and not already in use on overlapping cores
    void validate_semaphore_id(const CoreRangeSet& crs, uint32_t semaphore_id, CoreType core_type) const;

    bool runs_on_noc_multicast_only_cores();

    std::unordered_map<uint64_t, ProgramCommandSequence>& get_cached_program_command_sequences() noexcept;

    void generate_dispatch_commands(distributed::MeshDevice* mesh_device, bool use_prefetcher_cache);

    // Backs experimental::collect_kernel_meta
    std::vector<detail::KernelMeta> collect_kernel_meta(IDevice* device) const;

    // Metal 2.0: Mark this Program as created from ProgramSpec
    // This enables legality checks against illegal mixing of Metal 2.0 idioms with legacy Programs.
    void mark_created_from_spec() { created_from_spec_ = true; }
    bool created_from_spec() const { return created_from_spec_; }

    // Metal 2.0: Add name -> handle mappings (temporary indirection)
    bool has_metal2_registry() const { return metal2_registry_.has_value(); }
    void register_kernel_spec_name(const std::string& name, KernelHandle handle);
    void register_dfb_spec_name(const std::string& name, uint32_t dfb_id);
    void register_semaphore_spec_name(const std::string& name, uint32_t sem_id);
    void register_tensor_parameter(
        const std::string& name, const TensorSpec& spec, const TensorSpecRelaxations& relaxations);

    // Describes the required properties and device of an SRAMArena argument.
    struct RegisteredSRAMArenaParameter {
        experimental::SRAMArenaProperties properties;
        // invariant: The device outlives the program.
        std::reference_wrapper<const distributed::MeshDevice> device;
        std::optional<BoundSRAMArenaBinding> bound;
    };

    // Declare the required properties and device for a named allocation argument.
    // precondition: device outlives the program.
    // side-effect: Add the declaration to the program's runtime argument schema.
    void register_sram_arena_parameter(
        const std::string& name,
        const experimental::SRAMArenaProperties& properties,
        const distributed::MeshDevice& device);

    // Record the most recently bound SRAMArena for a registered parameter. Ignores unregistered names.
    void set_bound_sram_arena(const std::string& name, const BoundSRAMArenaBinding& binding);

    // Return the program's SRAMArena parameter declarations.
    const std::unordered_map<std::string, RegisteredSRAMArenaParameter>& get_sram_arena_parameters() const;

    // Metal 2.0: Get handle from name (TT_FATAL if not found)
    KernelHandle get_kernel_handle(const std::string& name) const;
    uint32_t get_dfb_handle(const std::string& name) const;
    uint32_t get_semaphore_handle(const std::string& name) const;
    // Returns nullptr if name is not registered (caller validates).
    const TensorSpec* get_tensor_parameter_layout(const std::string& name) const;
    // Returns the relaxations the parameter was registered with (default-constructed / strict if the
    // name is unknown; the caller validates known-ness separately).
    TensorSpecRelaxations get_tensor_parameter_relaxations(const std::string& name) const;
    std::vector<std::string> get_registered_tensor_parameter_names() const;
    // Metal 2.0: GlobalSemaphoreParameters, with the mesh the program was built for (a bound
    // GlobalSemaphore must live on it).
    void register_global_semaphore_parameter(const std::string& name, const distributed::MeshDevice& device);
    // Returns nullptr if name is not registered (caller validates).
    const distributed::MeshDevice* get_global_semaphore_parameter_device(const std::string& name) const;
    std::vector<std::string> get_registered_global_semaphore_parameter_names() const;
    // Metal 2.0: MeshSocketParameters, with the mesh and the device range the program was built for (a bound
    // MeshSocket must live on that mesh and have an endpoint core on each device of the range).
    // A MeshSocketParameter as the Program was built for it.
    struct RegisteredMeshSocketParameter {
        const distributed::MeshDevice* device = nullptr;
        distributed::MeshCoordinateRange devices;
    };
    // Records the MeshSocketParameter `name` with the mesh and the device range that the Program was built for.
    // side-effect: get_mesh_socket_parameter(name) returns this record.
    void register_mesh_socket_parameter(
        const std::string& name,
        const distributed::MeshDevice& device,
        const distributed::MeshCoordinateRange& devices);
    // Returns nullptr if name is not registered (caller validates).
    const RegisteredMeshSocketParameter* get_mesh_socket_parameter(const std::string& name) const;
    std::vector<std::string> get_registered_mesh_socket_parameter_names() const;
    // Lightweight binding of the tensor most recently bound to a registered parameter. The setter ignores unregistered
    // names; the getter returns nullptr if no tensor has been bound.
    void set_bound_tensor_binding(const std::string& name, BoundTensorBinding binding);
    const BoundTensorBinding* get_bound_tensor_binding(const std::string& name) const;

    // Identifies the tensor storage or SRAM arena allocation used by a DFB.
    struct DFBStorageBinding {
        uint32_t dfb_id;
        std::variant<TensorParamName, SRAMArenaSource> source;
    };

    // Register the tensor storage or SRAM arena allocation used by a DFB.
    void register_dfb_storage_binding(DFBStorageBinding binding);
    // Return the program's DFB storage bindings.
    const std::vector<DFBStorageBinding>& get_dfb_storage_bindings() const;

    // Metal 2.0: Get kernel by name (TT_FATAL if not found)
    std::shared_ptr<Kernel> get_kernel_by_spec_name(const std::string& name) const {
        return get_kernel(get_kernel_handle(name));
    }

    // Metal 2.0: Runtime argument schema for validation.
    // Includes both the named args (declaration-order name lists) and the vararg counts.
    struct KernelRTASchema {
        // Named arg names, in declaration order. Used to serialize ProgramRunArgs values
        // into the dispatch buffer and to validate that every declared name is supplied.
        std::vector<std::string> runtime_arg_names;
        std::vector<std::string> common_runtime_arg_names;

        // Precomputed name -> slot-index maps mirroring the *_names vectors above (slot = the arg's
        // position within its dispatch-buffer section). Built once at Program construction so the
        // hot Program::update_program_run_args path does O(1) lookups instead of rebuilding a map per call —
        // that path is not bypassable via ValidationMode::SKIP, so per-call construction would be pure
        // host overhead on the inner re-enqueue loop.
        std::unordered_map<std::string, size_t> runtime_arg_name_to_slot;
        std::unordered_map<std::string, size_t> common_runtime_arg_name_to_slot;

        // Array arg name -> its slots in the dispatch buffer: [first_slot, first_slot + size).
        // The arrays follow the scalars in the named section. (Copied from the kernel's ArrayArgLayouts:
        // first_slot is their word_offset.)
        struct ArraySlots {
            size_t first_slot = 0;
            size_t size = 0;
        };
        std::unordered_map<std::string, ArraySlots> runtime_array_arg_slots;
        std::unordered_map<std::string, ArraySlots> common_runtime_array_arg_slots;

        // Vararg counts. RTA vararg count is per-node (stored post-expansion from the
        // user-facing schema, which groups nodes that share a count); CRTA vararg is a single
        // broadcast count.
        std::unordered_map<CoreCoord, size_t> num_runtime_varargs_per_node;
        size_t num_common_runtime_varargs = 0;
    };

    // Metal 2.0: Runtime argument schema registration and lookup
    void register_kernel_rta_schema(const std::string& name, const KernelRTASchema& schema);
    const KernelRTASchema* get_kernel_rta_schema(const std::string& name) const;

    // Metal 2.0: Get all registered kernel names (for completeness validation)
    std::vector<std::string> get_registered_kernel_names() const;

    // Metal 2.0: Pre-size RTA/CRTA host buffers from the registered schema + CRTA layout so
    // finalize_offsets can compute dispatch sizes before Program::set_program_run_args fills values.
    void reserve_runtime_arg_buffers();

    // Metal 2.0: a run of a kernel's runtime args words on one core whose values differ per device of the MeshDevice
    // that the Program was built on (for example the args of a fabric connection).
    struct DeviceSpecificRuntimeArgs {
        KernelHandle kernel = 0;
        CoreCoord core;
        uint32_t first_word = 0;
        uint32_t num_words = 0;
        std::vector<uint32_t> values_in_range_order;  // [device index in the range][num_words]
    };
    // Metal 2.0: the runs of runtime args words whose values on some device of `range` differ from the Program's own
    // runtime args, with the values of each device of `range`.
    // precondition: the Program was built to run on each device of `range`.
    std::vector<DeviceSpecificRuntimeArgs> device_specific_runtime_args(
        const distributed::MeshCoordinateRange& range) const;

    bool program_run_args_initialized() const { return program_run_args_initialized_; }
    void mark_program_run_args_initialized() { program_run_args_initialized_ = true; }

    // Metal 2.0 per-device run args (MeshWorkload::update_program_run_args_for_device). A program-level set of the run
    // args drops every per-device value, and an update drops those of the args it lists. The MeshWorkload holds the
    // per-device values, so the program only records the drops; the workload applies them before its next per-device
    // set and at enqueue. Nothing is recorded until the workload tracks a per-device arg of this program, so programs
    // without per-device args pay one empty() check per set or update.
    struct PerDeviceRunArgKey {
        KernelHandle kernel = 0;
        std::optional<CoreCoord> core;  // nullopt: a common run arg
        uint32_t first_word = 0;        // the arg's slot (an array's first slot)
        bool operator==(const PerDeviceRunArgKey&) const = default;
    };
    struct PerDeviceRunArgKeyHash {
        size_t operator()(const PerDeviceRunArgKey& key) const noexcept {
            uint64_t h = (static_cast<uint64_t>(key.kernel) << 32) ^ key.first_word;
            if (key.core.has_value()) {
                h ^= ((static_cast<uint64_t>(key.core->x) << 16) ^ key.core->y ^ (uint64_t{1} << 31)) *
                     0x9E3779B97F4A7C15ull;
            }
            return std::hash<uint64_t>{}(h);
        }
    };
    using PerDeviceRunArgKeys = std::unordered_set<PerDeviceRunArgKey, PerDeviceRunArgKeyHash>;
    struct PerDeviceRunArgDrops {
        PerDeviceRunArgKeys tracked;  // the args the workload holds per-device values of
        std::unordered_map<KernelHandle, uint32_t> tracked_per_kernel;  // number of tracked args per kernel
        // Program::set_program_run_args since the workload last applied the drops
        bool drop_all = false;
        // tracked args Program::update_program_run_args set since then (empty when drop_all)
        PerDeviceRunArgKeys pending;
        bool any_pending() const { return drop_all || !pending.empty(); }
        // The workload entry that holds per-device args of the program (see MeshWorkloadImpl): the drops are its.
        uint64_t owner = 0;
    };
    bool tracks_per_device_run_args() const { return !per_device_run_arg_drops_.tracked.empty(); }
    bool tracks_per_device_run_args_of(KernelHandle kernel) const {
        return per_device_run_arg_drops_.tracked_per_kernel.contains(kernel);
    }
    void track_per_device_run_arg(const PerDeviceRunArgKey& key) {
        if (per_device_run_arg_drops_.tracked.insert(key).second) {
            per_device_run_arg_drops_.tracked_per_kernel[key.kernel]++;
        }
    }
    void untrack_per_device_run_arg(const PerDeviceRunArgKey& key) {
        auto& drops = per_device_run_arg_drops_;
        if (drops.tracked.erase(key) != 0) {
            const auto it = drops.tracked_per_kernel.find(key.kernel);
            TT_ASSERT(it != drops.tracked_per_kernel.end(), "Per-device run arg tracking out of sync");
            if (--it->second == 0) {
                drops.tracked_per_kernel.erase(it);
            }
        }
    }
    void record_per_device_run_args_drop_all() {
        if (tracks_per_device_run_args()) {
            per_device_run_arg_drops_.drop_all = true;
            per_device_run_arg_drops_.pending.clear();
        }
    }
    void record_per_device_run_arg_drop(const PerDeviceRunArgKey& key) {
        auto& drops = per_device_run_arg_drops_;
        if (!drops.drop_all && drops.tracked.contains(key)) {
            drops.pending.insert(key);
        }
    }
    PerDeviceRunArgDrops& per_device_run_arg_drops() { return per_device_run_arg_drops_; }
    const PerDeviceRunArgDrops& per_device_run_arg_drops() const { return per_device_run_arg_drops_; }
    // A workload entry starts holding per-device args of this program: what an earlier one tracked or left pending
    // (the program was moved out of it) does not apply to it, and the earlier entry is no longer the owner.
    void reset_per_device_run_arg_drops(uint64_t owner) { per_device_run_arg_drops_ = {.owner = owner}; }

    // Set data format and tile metadata in `build_options` for every dataflow buffer intersecting `crs` (the
    // compile's prep, and emulation's copy of a kernel's generated descriptors).
    void set_dfb_data_fmt_and_tile(const std::vector<CoreRange>& crs, JitBuildOptions& build_options) const;

private:
    HWCommandQueue* last_used_command_queue_for_testing = nullptr;

    // Buffers temporarily owned by the program
    std::vector<std::shared_ptr<Buffer>> owned_buffer_pool;

    // The buffer that holds the kernel/binaries/etc for this program, by MeshDevice::id() of the mesh it was loaded on
    std::unordered_map<int, std::shared_ptr<Buffer>> kernels_buffer_;
    ProgramTransferInfo program_transfer_info;

    bool finalized_{false};
    bool runs_on_dispatch_cores_{false};
    bool program_run_args_initialized_{false};
    PerDeviceRunArgDrops per_device_run_arg_drops_;
    // Used only when devices do not have virtualization enabled and used to check that programs are only rerun on
    // the same device
    std::optional<uint64_t> cached_device_hash_;

    // TODO: Should map based on the hash of the configured sub-devices
    // This way we can cache it agnostic of the device
    std::unordered_map<ChipId, std::unordered_map<SubDeviceManagerId, std::vector<SubDeviceId>>> sub_device_ids_;

    ContextId context_id_{DEFAULT_CONTEXT_ID};
    uint32_t programmable_core_count_;
    uint32_t max_dfbs_;  // Architecture-specific max DFBs
    uint64_t id;         // Need to make non-const due to move constructor
    uint64_t runtime_id{0};
    static std::atomic<uint64_t> program_counter;
    // Programmable core type index -> KernelHandle -> Kernel
    std::vector<std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>> kernels_;
    std::vector<CoreCoord> grid_extent_;

    std::vector<std::shared_ptr<CircularBufferImpl>> circular_buffers_;
    std::unordered_map<CBHandle, std::shared_ptr<CircularBufferImpl>> circular_buffer_by_id_;
    // Tracks which circular buffer indices are being used
    std::unordered_map<CoreCoord, std::bitset<NUM_CIRCULAR_BUFFERS>> per_core_cb_indices_;
    std::unordered_map<CoreCoord, std::bitset<NUM_CIRCULAR_BUFFERS>> per_core_local_cb_indices_;
    std::unordered_map<CoreCoord, std::bitset<NUM_CIRCULAR_BUFFERS>> per_core_remote_cb_indices_;
    EphemeralAllocationMetadata cb_allocation_metadata_;
    // Tracks which devices this program has CBs allocated on (for CB memory reporting)
    std::unordered_set<const IDevice*> cb_devices_;

    std::vector<std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>> dataflow_buffers_;
    std::unordered_map<uint32_t, std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>>
        dataflow_buffer_by_id_;

    // CrossNodeDFB participants: per-core list of (remote_dfb_id, config_page_addr, entry_size).
    // 0-based ascending index space; separate from DFB index space.
    std::unordered_map<CoreCoord, std::vector<CrossNodeDFBParticipant>> per_core_cross_node_dfbs_;
    // Host objects owned by this program, keyed by remote_dfb_id.
    std::unordered_map<uint8_t, experimental::CrossNodeDFB> cross_node_dfbs_;
    // Optional typed relay: remote_dfb_id → local DFB host id (from CreateCrossNodeRelayDataflowBuffer).
    std::unordered_map<uint8_t, uint32_t> cross_node_relay_host_ids_;
    uint8_t next_cross_node_dfb_slot_ = 0;

    std::unordered_map<CoreCoord, std::vector<PrefetcherPipeParticipant>> per_core_prefetcher_pipes_;
    // Slot geometry, indexed by prefetcher_pipe_id.
    std::vector<PrefetcherPipeSlot> prefetcher_pipe_slots_;
    // Metal 2.0: PrefetcherPipeParameter name -> placement + bound pipe.
    std::unordered_map<std::string, PrefetcherPipeParameterBinding> prefetcher_pipe_parameters_;
    tt::tt_metal::experimental::dfb::detail::TileCounterAllocator tile_counter_allocator_;
    tt::tt_metal::experimental::dfb::detail::RemapperIndexAllocator remapper_index_allocator_;
    tt::tt_metal::experimental::dfb::detail::TxnIdAllocator txn_id_allocator_;
    std::unordered_map<CoreCoord, uint8_t> per_core_num_dfbs_;
    EphemeralAllocationMetadata dfb_allocation_metadata_;

    // Initial Metal 2.0 implementation uses a name registry to map names to handles.
    // This indirection is simple and non-invasive, but less efficient than a direct mapping.
    struct Metal2NameRegistry {
        std::unordered_map<std::string, KernelHandle> kernel_handles;
        std::unordered_map<std::string, uint32_t> dfb_handles;
        std::unordered_map<std::string, uint32_t> semaphore_handles;
        std::unordered_map<std::string, KernelRTASchema> kernel_rta_schemas;
        // TensorParameter name -> the parameter's declared layout + loosening opt-ins.
        // Used by ValidateProgramRunArgs to check that the supplied MeshTensor's spec matches
        // the parameter's declared layout (with relaxations applied per the opt-in flags), and as
        // the per-parameter lookup for completeness checks.
        struct RegisteredTensorParameter {
            TensorSpec spec;
            TensorSpecRelaxations relaxations;
            std::optional<BoundTensorBinding> bound;
        };
        std::unordered_map<std::string, RegisteredTensorParameter> tensor_parameter_layouts;
        std::unordered_map<std::string, RegisteredSRAMArenaParameter> sram_arena_parameters;
        std::unordered_map<std::string, const distributed::MeshDevice*> global_semaphore_parameters;
        std::unordered_map<std::string, RegisteredMeshSocketParameter> mesh_socket_parameters;

        std::vector<DFBStorageBinding> dfb_storage_bindings;
    };
    std::optional<Metal2NameRegistry> metal2_registry_;  // Only populated for Metal 2.0 programs

    // True only for Programs minted by BuildProgramFromSpec (the sole legitimate source of
    // Metal 2.0 kernels). Metal 2.0 named bindings require the ProgramSpec path; add_kernel
    // rejects an is_metal2_kernel() kernel added to any other Program (e.g. the
    // ProgramDescriptor ctor path or a legacy CreateKernel program).
    bool created_from_spec_ = false;

    // Semaphores
    std::vector<Semaphore> semaphores_;

    std::unordered_set<uint64_t> compiled_;
    bool local_circular_buffer_allocation_needed_{false};
    bool local_dataflow_buffer_allocation_needed_{false};

    // Guards compile_and_allocate, which runs on every enqueue of a program, not just the first.
    // Once a program has been compiled and laid out for a device, every step inside it is a no-op
    // until something invalidates the CB or DFB layout, so it can be skipped wholesale. The
    // invalidate_*_allocation hooks and the CB/DFB creation paths set this back to true. Recorded
    // per device, since the layout steps also register the program against the device.
    bool compile_and_allocate_needed_{true};
    // Set once a check finds every CB bound.
    bool circular_buffers_bound_{false};
    const IDevice* compile_and_allocate_device_{nullptr};
    // For lockstep allocation, a single live L1 frontier check covers every static CB and DFB
    // region validated during layout. Service-core claims only add checks for CB regions that sit
    // on a claimed core, so the shortcut also holds while services run, for any program whose CBs
    // touch no claimed core. That answer depends only on which cores are claimed, so it is cached
    // against the ServiceCoreManager claims generation and recomputed when the claims change.
    bool simple_l1_validation_cached_{false};
    SubDeviceManagerId simple_l1_validation_manager_id_;
    uint64_t simple_l1_validation_region_end_{0};
    uint64_t simple_l1_validation_claims_gen_{0};
    bool simple_l1_validation_touches_service_{false};

    // Scratchpads (Metal 2.0 only)
    // Guards allocate_scratchpads to ensure that it runs once per allocation cycle.
    // Scratchpad allocation occurs once on Program creation, and is re-run if the DFB layout
    // is recomputed (due to a DFB size override at runtime).
    bool scratchpads_allocated_{false};

    struct ScratchpadAllocationGroup {
        CoreRangeSet cores;
        std::vector<std::pair<Kernel*, ScratchpadBindingHandle*>> bindings;
    };
    // Reconstructed from binding metadata; used consistently for registration and allocation.
    //
    // Function does not mutate *this, but is non-const as it needs to return constructs containing mutable pointers
    // to subobjects of *this.
    std::vector<ScratchpadAllocationGroup> scratchpad_allocation_groups();

    static constexpr uint8_t core_to_kernel_group_invalid_index = 0xff;
    std::vector<std::vector<std::shared_ptr<KernelGroup>>> kernel_groups_;
    std::vector<std::vector<uint8_t>> core_to_kernel_group_index_table_;

    std::vector<ProgramConfig> program_configs_;
    // Counts how much space is needed for each core + each launch buffer msg queue.
    std::vector<uint32_t> program_config_sizes_;

    uint32_t kernel_bins_sizeB = 0;

    // The rta_updates from one cached command sequence may reference data in another cached command sequence.
    std::unordered_map<uint64_t, ProgramCommandSequence> cached_program_command_sequences_;
    std::unordered_map<uint64_t, ProgramCommandSequence> trace_cached_program_command_sequences_;

    void finalize_single_dfb_config(
        std::shared_ptr<tt::tt_metal::experimental::dfb::detail::DataflowBufferImpl>& dfb,
        const CoreCoord& core,
        bool core_has_remapper);

    CBHandle add_circular_buffer_(const std::shared_ptr<CircularBufferImpl>& circular_buffer);

    void set_remote_circular_buffer_init(const std::shared_ptr<Kernel>& kernel) const;

    // Set data format and tile metadata in `build_options` for every circular buffer
    // intersecting `crs`.
    void set_cb_data_fmt_and_tile(const std::vector<CoreRange>& crs, JitBuildOptions& build_options) const;

    void set_dfb_page_order_define(const std::shared_ptr<Kernel>& kernel) const;

    void update_kernel_groups(uint32_t programmable_core_type_index);

    uint32_t& get_program_config_size(uint32_t programmable_core_type_index);

    void set_launch_msg_sem_offsets();

    void set_program_offsets_and_sizes(uint32_t index, const ProgramOffsetsState& state);
    void set_program_attrs_across_core_types(IDevice* device);

    const ProgramTransferInfo& get_program_transfer_info() const noexcept;
    std::shared_ptr<Buffer> get_kernels_buffer(const distributed::MeshDevice& mesh_device) const noexcept;

    friend void program_dispatch::assemble_device_commands(
        ProgramCommandSequence& program_command_sequence,
        ProgramImpl& program,
        distributed::MeshDevice* mesh_device,
        SubDeviceId sub_device_id,
        bool use_prefetcher_cache);

    friend HWCommandQueue;
    friend EnqueueProgramCommand;
    friend Program;
    friend distributed::MeshWorkload;
    friend distributed::MeshWorkloadImpl;
};

}  // namespace detail

// Launch `program` on every device in `mesh_device` via EnqueueMeshWorkload, blocking until completion.
//
// Exception: a service workload (a program targeting claimed service cores) is routed by
// EnqueueMeshWorkload to slow dispatch, which rings GO and returns without waiting - `blocking` is not
// consulted on that path. Callers that launch onto claimed service cores must synchronize themselves.
//
// @return MeshWorkload that takes ownership of the program.
distributed::MeshWorkload LaunchProgram(distributed::MeshDevice& mesh_device, Program&& program);

// Launch `program` on every device in `mesh_device` via EnqueueMeshWorkload, without blocking.
//
// @return MeshWorkload that takes ownership of the program, and must be kept alive until Finish (or a blocking enqueue)
// on the same command queue. The reason is that MeshWorkload owns kernel-binary DRAM that fast dispatch may
// still prefetch after this function returns.
[[nodiscard]] distributed::MeshWorkload LaunchProgramAsync(distributed::MeshDevice& mesh_device, Program&& program);

}  // namespace tt::tt_metal

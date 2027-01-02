// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt_stl/move_only_function.hpp>
#include <tt_stl/span.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <hostdevcommon/common_values.hpp>
#include "impl/context/context_types.hpp"
#include "impl/device/device_impl.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt_stl/small_vector.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/core_coordinates.hpp>

namespace tt::tt_metal {
class Allocator;
class HWCommandQueue;
class MetalEnv;
class MetalEnvImpl;
class MetalContext;
class SubDevice;
class SystemMemoryManager;

namespace experimental {
class DispatchContext;
class HostRegion;
}  // namespace experimental

namespace internal {
class ServiceCoreManagerImpl;
}  // namespace internal

namespace program_cache::detail {
struct ProgramCache;
struct CachedProgramFactory;
}  // namespace program_cache::detail

}  // namespace tt::tt_metal

namespace tt::tt_fabric {
class FabricNodeId;
}
namespace tt::tt_metal {

class SubDeviceManagerTracker;
class AllocatorImpl;
class ThreadPool;
struct TraceDescriptor;
class DriscL1Arena;
enum class DramSenderPlacement : uint8_t;
namespace streaming_profiler {
class Receiver;
}

namespace distributed {

class MeshCommandQueue;
class MeshDeviceView;
struct MeshTraceBuffer;
class MeshTraceDescriptor;
class MeshCommandQueueBase;
class MeshDevice;
class ReleasedWorkloads;
class RealtimeProfilerManager;
class TensorPrefetcherManager;

namespace multihost {
class DistributedContext;
}

using DeviceIds = std::vector<int>;

class MeshDeviceImpl : public IDevice {
private:
    // Resource management class / RAII wrapper for *physical devices* of the mesh
    class ScopedDevices {
    private:
        std::vector<MaybeRemote<Device*>> devices_;
        std::map<ChipId, Device*> opened_local_devices_;
        ContextId context_id_ = DEFAULT_CONTEXT_ID;

    public:
        // Constructor acquires physical resources
        ScopedDevices(
            size_t l1_small_size,
            size_t trace_region_size,
            size_t num_command_queues,
            size_t worker_l1_size,
            const DispatchCoreConfig& dispatch_core_config,
            const MeshDeviceConfig& config,
            ContextId context_id);
        ScopedDevices(
            const std::vector<MaybeRemote<int>>& all_device_ids,
            const std::vector<MaybeRemote<int>>& active_device_ids,
            size_t l1_small_size,
            size_t trace_region_size,
            size_t num_command_queues,
            size_t worker_l1_size,
            const DispatchCoreConfig& dispatch_core_config,
            ContextId context_id);

        // Destructor releases physical resources
        ~ScopedDevices();
        ScopedDevices(const ScopedDevices&) = delete;
        ScopedDevices& operator=(const ScopedDevices&) = delete;

        const std::map<ChipId, Device*>& opened_local_devices() const;

        const std::vector<MaybeRemote<Device*>>& root_devices() const;
    };

    // THREAD SAFETY: Enqueueing work on the device should be thread safe. Operations that modify state should be
    // protected by api_mutex_. Operations that reconfigure global state (e.g. setting subdevices or enabling tracing)
    // on the device may not be thread safe.
    std::mutex api_mutex_;
    bool command_list_builder_active_ = false;
    // Traces and command lists may both be used on a MeshDevice, but never at the same time.
    // Traces are the legacy pre-recorded dispatch path (supported today, slated for deprecation);
    // command lists are the Metal 2.0 replacement. This counter, and the trace checks that use it
    // and command_list_builder_active_, can be removed once traces are retired.
    // Atomic rather than guarded by api_mutex_ so CommandList teardown never takes the API lock. Lists are
    // only registered while a builder is active, so begin_mesh_trace, which checks both under api_mutex_,
    // cannot miss a newly built list.
    std::atomic<uint32_t> num_command_lists_ = 0;
    bool is_internal_state_initialized = false;
    // Which MetalContext instance this MeshDevice uses
    // To be removed in favor of directly passing around the MetalContext reference.
    ContextId context_id_ = DEFAULT_CONTEXT_ID;
    // Handles to the runtime this MeshDevice belongs to, resolved once at construction.
    // context_id_ is retained while thread pools, DriscL1Arena, and context teardown still take an id.
    MetalContext* metal_context_ = nullptr;
    MetalEnvImpl* metal_env_ = nullptr;
    // Legacy path (MeshDevice::create): the MetalContext instance is managed externally and is
    // not destroyed when the MeshDevice closes.
    // New path (MeshDevice::open_mesh_device): a MetalContext instance is created for the
    // MeshDevice, and when the MeshDevice closes it also destroys the associated MetalContext.
    bool destroy_metal_context_instance_on_close_ = false;
    std::shared_ptr<ScopedDevices> scoped_devices_;
    int mesh_id_;
    std::unique_ptr<MeshDeviceView> view_;
    // The view's local devices, which the view fixes when it is constructed. Held here because the
    // accessors that cross-check a property against every device would otherwise rebuild this list
    // on every call. Rewritten when a reshape swaps the view, under the api lock.
    std::vector<Device*> local_devices_;
    // Filled on first use per range and cleared by reshape, both under the api lock, which the
    // dispatch path also holds while it reads an entry by reference.
    mutable std::unordered_map<MeshCoordinateRange, std::vector<Device*>> local_devices_by_range_;
    // The mesh-wide properties that are fixed once the devices are open. Each is otherwise answered
    // by a cross-device agreement check that walks the whole mesh, and the dispatch path asks for
    // several of them once per program on every enqueue. Established as a unit (see
    // establish_device_property_caches) so that the accessors below never write, which is what lets
    // ttnn call them from many threads without holding the api lock. Initialization and reshape are
    // the only writers; reshape takes the api lock, so it cannot rewrite these under the dispatch
    // path, but it is still the caller's job not to reshape a mesh other threads are reading. Each
    // accessor keeps the agreement check as its unestablished path, which covers the window before
    // initialization runs and a remote-only mesh, where there is no local device to agree with and
    // the check raises as it always did.
    struct MeshProperties {
        uint8_t num_hw_cqs = 0;
        CoreCoord compute_with_storage_grid_size;
        CoreCoord grid_size;
        CoreCoord logical_grid_size;
        CoreCoord dram_grid_size;
        uint32_t l1_size_per_core = 0;
        uint32_t dram_size_per_channel = 0;
        std::set<CoreCoord> ethernet_cores;
    };
    std::optional<MeshProperties> mesh_properties_;
    // Submesh keeps the parent mesh alive. Parent_mesh_ is null if the current mesh is the parent mesh.
    std::shared_ptr<MeshDevice> parent_mesh_;
    std::vector<std::weak_ptr<MeshDevice>> submeshes_;

    ttsl::SmallVector<std::unique_ptr<MeshCommandQueueBase>> mesh_command_queues_;

    std::unique_ptr<SubDeviceManagerTracker> sub_device_manager_tracker_;
    uint32_t trace_buffers_size_ = 0;
    uint32_t max_num_eth_cores_ = 0;
    std::shared_ptr<ThreadPool> dispatch_thread_pool_;
    std::shared_ptr<ThreadPool> reader_thread_pool_;
    std::unique_ptr<program_cache::detail::ProgramCache> program_cache_;
    // The workloads the command queues still held when this mesh closed. Like the program cache's entries, they
    // outlive close_impl() and are destroyed with this object.
    std::vector<program_cache::detail::CachedProgramFactory> closed_held_workloads_;
    // Before a sub-device manager switch or a quiesce, with the API lock held: if any queue holds workloads, waits
    // locally on those queues, runs a cross-host barrier on active ranks if the mesh spans hosts, and detaches held
    // workloads into `released` (to be destroyed after releasing the API lock)
    void drain_held_workloads_nolock(ReleasedWorkloads& released);
    // With the API lock held: the CommandListBuilder and tracker preconditions shared by loading and clearing a
    // sub-device manager. `action` completes "Cannot {action} while a CommandListBuilder is active".
    void validate_sub_device_manager_switch_nolock(std::string_view action) const;
    // With the API lock re-taken after destroying drained workloads: TT_FATALs if the active manager is no longer
    // `outgoing` or any command queue holds a workload again. Never drains, so divergent ranks can't deadlock.
    void validate_no_work_since_drain_nolock(SubDeviceManagerId outgoing, std::string_view caller) const;

    // Owns the real-time profiler subsystem (per-device sockets, receiver thread, Tracy
    // handler). Constructed by init_realtime_profiler_socket() and torn down in close_impl()
    // before the rest of the mesh shutdown so its receiver thread observes a live device.
    std::unique_ptr<RealtimeProfilerManager> realtime_profiler_;

    // Constructed by init_streaming_profiler() when TT_METAL_STREAMING_PROFILER is set; torn down in
    // close_impl().
    std::unique_ptr<streaming_profiler::Receiver> streaming_profiler_;

    // DRISC L1 arena for DRAM-sender PrefetcherPipe sender config pages.
    // Constructed eagerly in initialize_impl() when the HAL exposes programmable
    // DRAM cores; torn down in close_impl(). Held as a shared_ptr so
    // DriscL1Allocation handles can hold a weak_ptr back and become safe no-ops
    // if the MeshDevice closes before their owning pipes are destroyed (mirrors
    // the MeshBuffer / weak_ptr<MeshDevice> pattern).
    std::shared_ptr<::tt::tt_metal::DriscL1Arena> drisc_l1_arena_;
    // Where this mesh runs DRAM-sender endpoints, or nullopt when it runs none. Set by initialize_impl().
    std::optional<::tt::tt_metal::DramSenderPlacement> dram_sender_placement_;
    // Under DramSenderPlacement::DispatchEngine an endpoint names a role of its bank rather than a DRAM
    // core. TT_FATALs unless `bank_id` is one of `device`'s DRAM banks.
    void check_dram_bank(const IDevice* device, uint32_t bank_id) const;

    // Owns the Tensor prefetcher (DRISC) subsystem. Lazily constructed on first call
    // to experimental::StartTensorPrefetcher; torn down in close_impl() before the
    // rest of the mesh shutdown so any in-flight kernel completes against live resources.
    std::unique_ptr<TensorPrefetcherManager> tensor_prefetcher_;

    // The one pinned host region backing this mesh's D2H2H2D's D2H sockets. Lazily constructed on the
    // first host_region() call; released in close_impl() so the pin is dropped while the
    // cluster is still live, which a process-lifetime singleton could not guarantee.
    // SHARED, not unique: every RingAlias holds a handle and calls clear_aliases() from its
    // destructor, which may run after this mesh is closed or gone. close_impl() releases the
    // pin but keeps this reference, so there is only ever one region per mesh; the object
    // lives until its last holder does.
    std::shared_ptr<experimental::HostRegion> host_region_;
    // This is a reference device used to query properties that are the same for all devices in the mesh.
    Device* reference_device() const;
    // Recursively quiesce all submeshes.
    void quiesce_internal();

    // Check if the mesh device or any of its parents have a CQ in use, and returns one of the parent mesh IDs if found.
    std::optional<int> get_parent_mesh_id_with_in_use_cq(uint32_t cq_id) const;
    // Check if the mesh device or any of its children have a CQ in use, and returns one of the child mesh IDs if found.
    std::optional<int> get_child_mesh_id_with_in_use_cq(uint32_t cq_id) const;

    std::shared_ptr<MeshTraceBuffer>& create_mesh_trace(const MeshTraceId& trace_id);

    std::lock_guard<std::mutex> lock_api() { return std::lock_guard<std::mutex>(api_mutex_); }

    // Validates that the sub_device_manager_tracker_ is initialized before accessing it.
    // Throws if the tracker is null (e.g., on remote-only MeshDevices).
    void validate_sub_device_manager_tracker() const;
    std::vector<AllocatorImpl*> trace_allocators() const;
    std::vector<AllocatorImpl*> trace_allocators(SubDeviceManagerId manager_id) const;
    // Resolves the mesh-wide device properties that are fixed once the devices are open. Called
    // during initialization and again after a reshape swaps the view.
    void establish_device_property_caches();
    // One sub-device spanning the current compute grid, the shape of the default sub-device manager.
    std::vector<SubDevice> full_grid_sub_devices() const;
    // Re-derives the property caches and the default sub-device from the devices' current compute grid.
    // Manual fast dispatch calls it on entry and exit, since the dispatch cores leave and rejoin the grid. The service
    // core manager calls it when the last claim on a chip is released and the chip's grid grows back.
    void refresh_compute_grid();

    // Distributed context used to synchronize operations done by all ranks on the given mesh device.
    std::shared_ptr<distributed::multihost::DistributedContext> distributed_context_;
    // Active distributed context used by mesh command queues (split from distributed_context_).
    std::shared_ptr<distributed::multihost::DistributedContext> active_distributed_context_;
    // Lazily computed; see coowner_ranks() / coowner_context(). Both die with the mesh, so a
    // carved submesh does not leave a communicator behind.
    mutable std::mutex coowner_mutex_;
    mutable std::optional<std::vector<int>> coowner_ranks_;
    mutable std::shared_ptr<distributed::multihost::DistributedContext> coowner_context_;

    friend class ::tt::tt_metal::experimental::DispatchContext;
    friend class ::tt::tt_metal::internal::ServiceCoreManagerImpl;

public:
    MeshDeviceImpl(
        std::shared_ptr<ScopedDevices> mesh_handle,
        std::unique_ptr<MeshDeviceView> mesh_device_view,
        std::shared_ptr<MeshDevice> parent_mesh,
        MetalContext& metal_context);
    ~MeshDeviceImpl() override;

    MeshDeviceImpl(const MeshDeviceImpl&) = delete;
    MeshDeviceImpl& operator=(const MeshDeviceImpl&) = delete;

    MeshDeviceImpl(MeshDeviceImpl&&) = delete;
    MeshDeviceImpl& operator=(MeshDeviceImpl&&) = delete;

    ContextId get_context_id() const { return context_id_; }
    MetalContext& metal_context() const;
    MetalEnvImpl& metal_env() const;
    // The MeshDevice will call MetalContext::destroy_instance on close when this is set to true.
    // This was added to cleanup the MetalContext after MeshDevice closes.
    // It needs to be removed to enable https://github.com/tenstorrent/tt-metal/issues/21500.
    void set_destroy_metal_context_instance_on_close(bool destroy) {
        destroy_metal_context_instance_on_close_ = destroy;
    }

    // Trace allocation safety lifecycle.
    // NOLINTNEXTLINE(readability-make-member-function-const)
    void register_active_trace(const MeshTraceId& trace_id);
    // NOLINTNEXTLINE(readability-make-member-function-const)
    void unregister_active_trace(const MeshTraceId& trace_id);

    // Unsafe allocation tracking
    std::unordered_map<size_t, std::string> get_unsafe_tracked_ids(const MeshTraceId& trace_id) const;
    std::unordered_map<size_t, std::string> get_unsafe_tracked_ids(
        SubDeviceManagerId manager_id, const MeshTraceId& trace_id) const;
    void remove_unsafe_tracked_id(size_t buffer_unique_id);
    // Throws if a buffer that replaying the trace would corrupt is alive: always for L1 buffers in the region the
    // trace's static circular buffers use; with TT_METAL_TRACE_ALLOC_TRACKING, for every unsafe buffer it tracks.
    // The command queue runs it on every trace replay, before sending anything.
    void verify_trace_replay(const MeshTraceId& trace_id, const MeshTraceDescriptor& trace_desc) const;
    // Re-sends the Tensor prefetcher requests captured with the trace, if any. The command queue calls it on every
    // trace replay, after verify_trace_replay and before the trace, so the host worker can begin filling the pipes as
    // the consuming programs are dispatched.
    void replay_tensor_prefetcher_requests(const MeshTraceId& trace_id);
    void push_corruptible_allocation_scope();
    void pop_corruptible_allocation_scope();

    // Command List builder lifecycle. The reservation is device-wide; the active
    // SubDeviceManagerId is captured separately by the builder for validation.
    SubDeviceManagerId acquire_command_list_builder();
    void release_command_list_builder();

    // Tracks live CommandLists so trace capture can be rejected while any exist; see num_command_lists_.
    void register_command_list();
    void unregister_command_list() noexcept;

    // IDevice interface implementation
    tt::ARCH arch() const override;
    int id() const override;
    ChipId build_id() const override;
    uint8_t num_hw_cqs() const override;
    bool is_initialized() const override;

    int num_dram_channels() const override;
    uint32_t l1_size_per_core() const override;
    uint32_t dram_size_per_channel() const override;
    int get_clock_rate_mhz() const override;

    CoreCoord grid_size() const override;
    CoreCoord logical_grid_size() const override;
    CoreCoord dram_grid_size() const override;
    CoreCoord virtual_noc0_coordinate(uint8_t noc_index, CoreCoord coord) const override;

    std::vector<CoreCoord> worker_cores_from_logical_cores(const std::vector<CoreCoord>& logical_cores) const override;
    std::vector<CoreCoord> ethernet_cores_from_logical_cores(
        const std::vector<CoreCoord>& logical_cores) const override;
    std::vector<CoreCoord> get_optimal_dram_bank_to_logical_worker_assignment(NOC noc) const override;
    std::unordered_map<uint32_t, CoreCoord> get_optimal_dram_bank_to_logical_worker_assignment(
        NOC noc, const MeshCoordinate& coord) const;
    CoreCoord virtual_core_from_logical_core(const CoreCoord& logical_coord, const CoreType& core_type) const override;
    CoreCoord worker_core_from_logical_core(const CoreCoord& logical_core) const override;
    CoreCoord logical_core_from_worker_core(const CoreCoord& virtual_coord) const override;
    CoreCoord ethernet_core_from_logical_core(const CoreCoord& logical_core) const override;
    CoreCoord logical_core_from_ethernet_core(const CoreCoord& ethernet_core) const override;
    std::unordered_set<CoreCoord> get_active_ethernet_cores(bool skip_reserved_tunnel_cores = false) const override;
    std::unordered_set<CoreCoord> get_inactive_ethernet_cores() const override;
    bool is_active_ethernet_core(CoreCoord logical_core, bool skip_reserved_tunnel_cores = false) const override;
    std::tuple<ChipId, CoreCoord> get_connected_ethernet_core(CoreCoord eth_core) const override;
    std::vector<CoreCoord> get_ethernet_sockets(ChipId connected_chip_id) const override;
    bool is_inactive_ethernet_core(CoreCoord logical_core) const override;
    CoreCoord compute_with_storage_grid_size() const override;
    CoreRangeSet worker_cores(HalProgrammableCoreType core_type, SubDeviceId sub_device_id) const override;
    uint32_t num_worker_cores(HalProgrammableCoreType core_type, SubDeviceId sub_device_id) const override;
    const std::unique_ptr<Allocator>& allocator() const override;
    const std::unique_ptr<Allocator>& allocator(SubDeviceId sub_device_id) const override;
    const std::unique_ptr<AllocatorImpl>& allocator_impl() const override;
    const std::unique_ptr<AllocatorImpl>& allocator_impl(SubDeviceId sub_device_id) const override;
    CoreCoord logical_core_from_dram_channel(uint32_t dram_channel) const override;
    uint32_t dram_channel_from_logical_core(const CoreCoord& logical_core) const override;
    uint32_t dram_channel_from_virtual_core(const CoreCoord& virtual_core) const override;
    std::optional<DeviceAddr> lowest_occupied_compute_l1_address() const override;
    std::optional<DeviceAddr> lowest_occupied_compute_l1_address(
        ttsl::Span<const SubDeviceId> sub_device_ids) const override;
    const std::set<CoreCoord>& ethernet_cores() const override;
    uint32_t get_noc_unicast_encoding(uint8_t noc_index, const CoreCoord& core) const override;
    uint32_t get_noc_multicast_encoding(uint8_t noc_index, const CoreRange& cores) const override;
    SystemMemoryManager& sysmem_manager() override;

    // MeshTrace Internal APIs - these should be used to deprecate the single device backed trace APIs
    MeshTraceId begin_mesh_trace(uint8_t cq_id);
    void begin_mesh_trace(uint8_t cq_id, const MeshTraceId& trace_id);
    void end_mesh_trace(uint8_t cq_id, const MeshTraceId& trace_id);
    void replay_mesh_trace(uint8_t cq_id, const MeshTraceId& trace_id, bool blocking);
    void release_mesh_trace(const MeshTraceId& trace_id);
    std::shared_ptr<MeshTraceBuffer> get_mesh_trace(const MeshTraceId& trace_id);
    uint32_t get_trace_buffers_size() const override;
    void set_trace_buffers_size(uint32_t size) override;

    // Initialization APIs
    bool initialize(
        uint8_t num_hw_cqs,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t worker_l1_size,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        bool minimal = false) override;
    bool initialize_impl(
        MeshDevice* pimpl_wrapper,
        uint8_t num_hw_cqs,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t worker_l1_size,
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        bool minimal = false);
    void init_realtime_profiler_socket(const std::shared_ptr<MeshDevice>& mesh_device);
    void init_streaming_profiler(const std::shared_ptr<MeshDevice>& mesh_device);
    void trigger_realtime_profiler_sync_check();
    RealtimeProfilerManager* get_realtime_profiler() const;

    // DRISC L1 arena. Consumed by the DRAM-sender PrefetcherPipe factory for its
    // sender config pages. Constructed eagerly in initialize_impl() when the
    // HAL exposes programmable DRAM cores; TT_FATAL otherwise.
    ::tt::tt_metal::DriscL1Arena& drisc_l1_arena() const;

    // Where this mesh runs the sender endpoints of DRAM-sender PrefetcherPipes, or nullopt when it can run
    // none (impl/buffers/dram_sender_topology.hpp). Fixed for the mesh's lifetime.
    std::optional<::tt::tt_metal::DramSenderPlacement> dram_sender_placement() const { return dram_sender_placement_; }

    // Lazily-constructed Tensor prefetcher (DRISC) subsystem. The first call materializes
    // the manager bound to this mesh device; subsequent calls return the same instance.
    // experimental::StartTensorPrefetcher / StopTensorPrefetcher delegate here.
    TensorPrefetcherManager& tensor_prefetcher(MeshDevice* mesh_device);
    // WaitForCqOnTensorPrefetcher(cq) if a Tensor prefetcher is running on this mesh, deciding
    // under the API lock. Returns false, having done nothing, if none is. Does not create the manager.
    bool wait_for_cq_on_tensor_prefetcher_if_active(MeshCommandQueue& cq) const;
    // Created on first use. One per mesh: the region is provisioned against this device's
    // PCIe endpoint, so two meshes cannot share one. A handle, so a holder that may outlive
    // this mesh (RingAlias) keeps the object valid; see host_region_. After close() it
    // returns the released region, or TT_FATALs if none was ever created.
    std::shared_ptr<experimental::HostRegion> host_region();

    // tt::tt_metal::pick_unused_dram_logical_core (impl/buffers/dram_sender_topology.hpp) against
    // `device`'s SoC descriptor.
    CoreCoord pick_unused_dram_logical_core(const IDevice* device, uint32_t bank_id) const;

    // tt::tt_metal::dram_sender_logical_cores (impl/buffers/dram_sender_topology.hpp) against
    // `device`'s SoC descriptor: the DRISC cores that drive a bank's DRAM-sender prefetcher. Both run
    // their kernels on NOC0 (the NOC1 endpoint is idle for NOC0 during matmul); the pair lets two DRISC
    // cores share a bank's receiver set. Under DramSenderPlacement::DispatchEngine a bank has one
    // endpoint, so the list has one element.
    //
    // The result names endpoint roles (see metal_SocDescriptor::dram_bank_endpoint_coords), so a
    // well-formed descriptor set returns the same coords for every `device` in a mesh; the
    // `device` argument exists because that is a property of the descriptors rather than one this
    // function can guarantee, and because the physical subchannel each role resolves to does vary
    // with the device's DRAM harvest mask. Callers addressing hardware must translate the returned
    // coords through the device they mean.
    std::vector<CoreCoord> dram_sender_logical_cores(const IDevice* device, uint32_t bank_id) const;

    bool close() override;
    bool close_impl(MeshDevice* pimpl_wrapper);
    static uint64_t close_count();  // MeshDevice closes so far.
    /// A handle that expires when this MeshDevice's devices close: every MeshDevice that holds them, such as a submesh
    /// and its parent, has released them.
    std::weak_ptr<const void> devices_lifetime() const { return scoped_devices_; }
    /// Whether close_impl() has closed this MeshDevice, which releases its allocations. Unlike devices_lifetime(), this
    /// is true for a closed submesh even while its parent keeps the devices open.
    bool is_closed() const { return scoped_devices_ == nullptr; }
    void enable_program_cache() override;
    void clear_program_cache() override;
    void disable_and_clear_program_cache() override;
    program_cache::detail::ProgramCache& get_program_cache() override;
    std::size_t num_program_cache_entries() override;
    HalProgrammableCoreType get_programmable_core_type(CoreCoord virtual_core) const override;
    HalMemType get_mem_type_of_core(CoreCoord virtual_core) const override;
    bool has_noc_mcast_txns(SubDeviceId sub_device_id) const;
    SubDeviceManagerId get_active_sub_device_manager_id() const override;
    SubDeviceManagerId get_default_sub_device_manager_id() const override;
    SubDeviceManagerId create_sub_device_manager(
        std::initializer_list<SubDevice> sub_devices, DeviceAddr local_l1_size) override;
    SubDeviceManagerId create_sub_device_manager(
        ttsl::Span<const SubDevice> sub_devices, DeviceAddr local_l1_size) override;
    void remove_sub_device_manager(SubDeviceManagerId sub_device_manager_id) override;
    void load_sub_device_manager(SubDeviceManagerId sub_device_manager_id) override;
    void clear_loaded_sub_device_manager() override;
    CoreCoord virtual_program_dispatch_core(uint8_t cq_id) const override;
    const std::vector<SubDeviceId>& get_sub_device_ids() const override;
    const std::vector<SubDeviceId>& get_sub_device_stall_group() const override;
    void set_sub_device_stall_group(ttsl::Span<const SubDeviceId> sub_device_ids) override;
    void reset_sub_device_stall_group() override;
    uint32_t num_sub_devices() const override;
    bool is_mmio_capable() const override;
    // Returns true if this MeshDevice contains only remote devices (no local devices on this host).
    // Remote-only MeshDevices cannot perform operations requiring local device access like
    // allocator(), create_sub_device_manager(), etc. Use this to check before calling such methods.
    bool is_remote_only() const;
    std::shared_ptr<distributed::MeshDevice> get_mesh_device() override;

    // A MeshDevice is a collection of devices arranged in a 2D grid.
    // The type parameter allows the caller to specify how to linearize the devices in the mesh.

    // Returns the devices in the mesh in row-major order.
    std::vector<Device*> get_devices() const;
    const std::vector<Device*>& get_local_devices(const MeshCoordinateRange& range) const;
    Device* get_device(ChipId physical_device_id) const;
    Device* get_device(const MeshCoordinate& coord) const;
    tt_fabric::FabricNodeId get_fabric_node_id(const MeshCoordinate& coord) const;

    // The MPI ranks driving at least one device of this mesh, sorted; empty when this rank drives
    // all of them. Computed once -- the walk costs one control-plane lookup per device.
    const std::vector<int>& coowner_ranks() const;

    // The MPI rank driving the device at `coord`, in the rank space of coowner_ranks(). Answers for
    // devices other ranks drive too, without communicating.
    int owner_rank(const MeshCoordinate& coord) const;

    // Sub-context over coowner_ranks(), or null when this mesh is not co-owned. Created on first
    // use, since building one per carved submesh up front would create communicators for the many
    // slots that never allocate. All co-owners reach their first co-owned allocation together,
    // which is what makes the lazy (collective) creation safe.
    const std::shared_ptr<distributed::multihost::DistributedContext>& coowner_context() const;

    DeviceIds get_device_ids() const;

    size_t num_devices() const;

    // The following methods assume 2D mesh, and throw if the mesh is not 2D.
    // TODO: #17477 - Remove the methods that assume 2D mesh.
    size_t num_rows() const;
    size_t num_cols() const;
    Device* get_device(size_t row_idx, size_t col_idx) const;

    // Returns true if the coordinate is local to this mesh device.
    // Throws if the coordinate is out of bounds of this mesh device.
    bool is_local(const MeshCoordinate& coord) const;

    const MeshShape& shape() const;

    // Reshapes the logical mesh and re-maps the physical devices to the new logical coordinates.
    // Reshaping Rules:
    // 1. The old_shape volume must equal the new_shape volume (i.e. number of devices must remain constant)
    // 2. Line-to-Line Reshaping (when either dimension is 1):
    //    - Always possible between 1xN and Nx1 shapes (e.g.: 1x8 <-> 8x1)
    // 3. Grid-to-Grid Reshaping:
    //    - Only possible if the devices can form a connected physical mesh in the new shape
    //    - Must maintain physical connectivity between adjacent devices
    // 4. Line-to-Grid Reshaping:
    //    - Only possible if the physical devices can form a connected physical mesh in the new shape
    //    - Example: 1x8 -> 2x4 is possible only if physical mesh permits a 2x4 configuration
    //
    // @throws std::runtime_error if any of the following constraints are not met:
    // 1. The old_shape volume must equal the new_shape volume (i.e. number of devices must remain constant)
    // 2. For Grid-to-Grid or Line-to-Grid reshaping: physical connectivity must be possible with current devices
    void reshape(const MeshShape& new_shape);
    const MeshDeviceView& get_view() const;

    std::string to_string() const;
    bool is_parent_mesh() const;

    const std::shared_ptr<MeshDevice>& get_parent_mesh() const;
    std::vector<std::shared_ptr<MeshDevice>> get_submeshes() const;

    /**
     * @brief Synchronize with all devices derived from this mesh (including submeshes).
     *
     * Blocks until all in-flight work enqueued on every submesh derived from this mesh has completed. Use this to
     * insert a barrier between phases that use overlapping submeshes on the same physical devices. After this call
     * returns, it is safe to enqueue new work on this mesh or any submesh derived from this mesh that may overlap with
     * submeshes that were previously active. All submeshes must be using the default subdevice manager when this is
     * called.
     */
    void quiesce_devices();

    std::shared_ptr<MeshDevice> create_submesh(
        const std::shared_ptr<MeshDevice>& parent_mesh,
        const MeshShape& submesh_shape,
        const std::optional<MeshCoordinate>& offset = std::nullopt);

    std::vector<std::shared_ptr<MeshDevice>> create_submeshes(
        const std::shared_ptr<MeshDevice>& parent_mesh, const MeshShape& submesh_shape);

    // This method will get removed once in favour of the ones in IDevice* and TT-Mesh bringup
    // These are prefixed with "mesh_" to avoid conflicts with the IDevice* methods
    // The command queue id is always explicit.
    MeshCommandQueue& mesh_command_queue(uint8_t cq_id) const;

    // Same queue as mesh_command_queue(cq_id) but returned as the internal
    // MeshCommandQueueBase, exposing dispatch-implementation methods (e.g.
    // enqueue_write_dram_core_counter) without a downcast.
    MeshCommandQueueBase& mesh_command_queue_base(uint8_t cq_id) const;

    // Currently expose users to the dispatch thread pool through the MeshDevice
    void enqueue_to_thread_pool(ttsl::move_only_function<void()>&& f);
    void wait_for_thread_pool();
    static std::shared_ptr<MeshDevice> create(
        const MeshDeviceConfig& config,
        size_t l1_small_size = DEFAULT_L1_SMALL_SIZE,
        size_t trace_region_size = DEFAULT_TRACE_REGION_SIZE,
        size_t num_command_queues = 1,
        const DispatchCoreConfig& dispatch_core_config = DispatchCoreConfig{},
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        size_t worker_l1_size = DEFAULT_WORKER_L1_SIZE);
    static std::shared_ptr<MeshDevice> create_unit_mesh(
        int device_id,
        size_t l1_small_size = DEFAULT_L1_SMALL_SIZE,
        size_t trace_region_size = DEFAULT_TRACE_REGION_SIZE,
        size_t num_command_queues = 1,
        const DispatchCoreConfig& dispatch_core_config = DispatchCoreConfig{},
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        size_t worker_l1_size = DEFAULT_WORKER_L1_SIZE);
    static std::map<int, std::shared_ptr<MeshDevice>> create_unit_meshes(
        const std::vector<int>& device_ids,
        size_t l1_small_size = DEFAULT_L1_SMALL_SIZE,
        size_t trace_region_size = DEFAULT_TRACE_REGION_SIZE,
        size_t num_command_queues = 1,
        const DispatchCoreConfig& dispatch_core_config = DispatchCoreConfig{},
        ttsl::Span<const std::uint32_t> l1_bank_remap = {},
        size_t worker_l1_size = DEFAULT_WORKER_L1_SIZE);

    // Create Mesh Devices which refer to a specific MetalContext instance.
    // When owns_context is true, the MeshDevice will destroy the MetalContext on close.
    // TODO: This will be updated in favor of directly passing around the MetalContext and/or MetalEnv reference.
    static std::shared_ptr<MeshDevice> create(
        ContextId context_id,
        const MeshDeviceConfig& config,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t num_command_queues,
        const DispatchCoreConfig& dispatch_core_config,
        ttsl::Span<const std::uint32_t> l1_bank_remap,
        size_t worker_l1_size);
    static std::shared_ptr<MeshDevice> create_unit_mesh(
        ContextId context_id,
        int device_id,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t num_command_queues,
        const DispatchCoreConfig& dispatch_core_config,
        ttsl::Span<const std::uint32_t> l1_bank_remap,
        size_t worker_l1_size);
    static std::map<int, std::shared_ptr<MeshDevice>> create_unit_meshes(
        ContextId context_id,
        const std::vector<int>& device_ids,
        size_t l1_small_size,
        size_t trace_region_size,
        size_t num_command_queues,
        const DispatchCoreConfig& dispatch_core_config,
        ttsl::Span<const std::uint32_t> l1_bank_remap,
        size_t worker_l1_size);
};

std::ostream& operator<<(std::ostream& os, const MeshDeviceImpl& mesh_device);

}  // namespace distributed

}  // namespace tt::tt_metal

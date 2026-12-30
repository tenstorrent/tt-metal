// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <unordered_map>
#include <vector>

#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/metal2_host_api/socket_bindings.hpp"

namespace tt::tt_metal {

// Data structure built up from ProgramSpec to enable fast lookups
struct CollectedSpecData {
    // Note that invariants listed within CollectedSpecData is a subset of the invariant
    // of ProgramSpec it's trying to represent.
    //
    // Pointers stored here point into the ProgramSpec this was built from.

    // ------------------------------------------------------------------------
    // Name -> spec lookups.
    //
    // Invariant within this section:
    // - No values of *_by_name are nullptr.
    // - Each key of *_by_name is the unique_id (or equivalent) of the spec its value points at.
    std::unordered_map<KernelSpecName, const KernelSpec*> kernel_by_name;
    std::unordered_map<DFBSpecName, const DataflowBufferSpec*> dfb_by_name;
    std::unordered_map<SemaphoreSpecName, const SemaphoreSpec*> semaphore_by_name;
    std::unordered_map<ScratchpadSpecName, const ScratchpadSpec*> scratchpad_by_name;
    std::unordered_map<TensorParamName, const TensorParameter*> tensor_parameter_by_name;
    std::unordered_map<GlobalSemaphoreParamName, const GlobalSemaphoreParameter*> global_semaphore_parameter_by_name;
    std::unordered_map<experimental::FabricConnectionsSpecName, const experimental::FabricConnectionsSpec*>
        fabric_connection_by_name;
    std::unordered_map<experimental::FabricMuxSpecName, const experimental::FabricMuxSpec*> fabric_mux_by_name;
    std::unordered_map<experimental::SRAMArenaParamName, const experimental::SRAMArenaParameter*>
        sram_arena_parameter_by_name;
    std::unordered_map<experimental::PrefetcherPipeParamName, const experimental::PrefetcherPipeParameter*>
        prefetcher_pipe_by_name;
    // The MeshSocketParameters and the HostDeviceSocketParameters.
    std::unordered_map<SocketParamName, SocketParameter> socket_parameter_by_name;

    // ------------------------------------------------------------------------
    // Resource -> Users lookups.

    // Relay DFBs per PrefetcherPipeParameter. A local DFB relays a pipe when it lists it in
    // DFBAdvancedOptions::prefetcher_pipe_relays (its ring aliases the pipe's ring).
    //
    // Invariants:
    // - Every key is a key in prefetcher_pipe_by_name.
    // - Every vector is non-empty.
    // - Every pointer is non-nullptr, and the pointers in each vector are unique within the vector.
    // - Every pointer p is the registered DFB: dfb_by_name[p->unique_id] == p.
    // - Every element lists this pipe in its advanced_options.prefetcher_pipe_relays.
    std::unordered_map<experimental::PrefetcherPipeParamName, std::vector<const DataflowBufferSpec*>>
        prefetcher_pipe_relays;

    // Scratchpad binders (derived from kernel scratchpad bindings).
    // Tracks which kernels bind a given ScratchpadSpec.
    //
    // Invariants:
    // - Every key is a key in scratchpad_by_name.
    // - Every vector is non-empty.
    // - Every pointer is non-nullptr, and the pointers in each vector are unique within the vector.
    // - Every pointer k is the registered kernel: kernel_by_name[k->unique_id] == k.
    // - Every kernel in a vector has a scratchpad binding naming this key
    //   (some k->scratchpad_bindings entry has scratchpad_spec_name == key).
    std::unordered_map<ScratchpadSpecName, std::vector<const KernelSpec*>> scratchpad_binders;

    // Fabric connection binders (derived from kernel fabric connection bindings).
    // Tracks which kernels bind a given FabricConnectionsSpec.
    //
    // Invariants:
    // - Every key is a key in fabric_connection_by_name.
    // - Every vector is non-empty.
    // - Every pointer is non-nullptr.
    // - Every pointer k is the registered kernel: kernel_by_name[k->unique_id] == k.
    // - Every kernel in a vector has a fabric connection binding naming this key.
    std::unordered_map<experimental::FabricConnectionsSpecName, std::vector<const KernelSpec*>>
        fabric_connection_binders;

    // Socket binders (derived from kernel MeshSocket and host-device socket bindings).
    // Tracks which kernels bind a given socket parameter.
    //
    // Invariants:
    // - Every key is a key in socket_parameter_by_name.
    // - Every vector is non-empty.
    // - Every pointer is non-nullptr.
    // - Every pointer k is the registered kernel: kernel_by_name[k->unique_id] == k.
    // - Every kernel in a vector has a socket binding naming this key.
    std::unordered_map<SocketParamName, std::vector<const KernelSpec*>> socket_binders;

    // Fabric mux binders (derived from kernel fabric mux bindings), in the order of ProgramSpec::kernels.
    // Tracks which kernels bind a given FabricMuxSpec. Each node of such a kernel is one mux client.
    //
    // Invariants:
    // - Every key is a key in fabric_mux_by_name.
    // - Every vector is non-empty.
    // - Every pointer is non-nullptr.
    // - Every pointer k is the registered kernel: kernel_by_name[k->unique_id] == k.
    // - Every kernel in a vector has a fabric mux binding naming this key.
    std::unordered_map<experimental::FabricMuxSpecName, std::vector<const KernelSpec*>> fabric_mux_binders;

    // DFB endpoint info (derived from kernel bindings).
    //
    // Multiple PRODUCER KernelSpecs (and multiple CONSUMER KernelSpecs) may bind the same DFB,
    // provided they have non-overlapping node coverage and matching binding-site parameters
    // (access_pattern, num_threads). This permits the canonical Metal 2.0 expression of the
    // legacy "two KernelDescriptors per work split, sharing CBs" pattern. The physical
    // invariant is local: at each node, exactly one producer kernel instance and one
    // consumer kernel instance.
    struct DFBEndpointInfo {
        // Invariants:
        // - Neither producers nor consumers is empty.
        // - Every producers' binding->endpoint_type == EndpointType::PRODUCER.
        // - Every consumers' binding->endpoint_type == EndpointType::CONSUMER.
        // - All bindings (across producers and consumers) have the same dfb_spec_name.
        // - A binding appears at most once across producers and consumers (a binding has one role).

        struct EndpointRecord {
            // Invariants:
            // - Neither pointer is nullptr.
            // - kernel is the registered kernel: kernel_by_name[kernel->unique_id] == kernel.
            // - binding is one of kernel->dfb_bindings.
            const KernelSpec* kernel = nullptr;
            const DFBBinding* binding = nullptr;
        };
        std::vector<EndpointRecord> producers;
        std::vector<EndpointRecord> consumers;
    };
    // Invariants:
    // - Every key is a key in dfb_by_name, and equals the dfb_spec_name of every binding in its entry.
    // - Every key of dfb_by_name has an entry.
    std::unordered_map<DFBSpecName, DFBEndpointInfo> dfb_endpoints;

    // ------------------------------------------------------------------------
    // Derived node sets

    // kernel_node_set: union of containing WorkUnitSpec target_nodes.
    //  - For each KernelSpecName, the node set could be empty.
    //  - Every kernel in kernel_by_name have an entry.
    std::unordered_map<KernelSpecName, NodeRangeSet> kernel_node_set;

    // Node sets used to configure a DFB and reserve its backing memory.
    struct DFBPlacement {
        NodeRangeSet configuration;
        NodeRangeSet allocation;
    };

    // dfb_placements: configuration and backing-memory placement of each DFB.
    //   - For each DFBSpecName, the node sets could be empty.
    //   - Every key of dfb_by_name has an entry.
    //   - Configuration is the union of the producer and consumer kernels' node sets.
    //   - Allocation is override_placement when set; otherwise it matches configuration.
    std::unordered_map<DFBSpecName, DFBPlacement> dfb_placements;

    // Semaphore binder census (derived from kernel semaphore bindings and kernel_node_set): which
    // kernel instances bind each semaphore, and their placement. A kernel binds a given semaphore at
    // most once (enforced during collection). A declared but unbound semaphore has no entry.
    struct SemaphoreBinderInfo {
        struct BinderRecord {
            // Invariants:
            // - Neither pointer is nullptr.
            // - kernel is the registered kernel: kernel_by_name[kernel->unique_id] == kernel.
            // - binding is one of kernel->semaphore_bindings.
            const KernelSpec* kernel = nullptr;
            const SemaphoreBinding* binding = nullptr;
        };
        // Invariants:
        // - Non-empty.
        // - No kernel appears more than once.
        // - Every binding->semaphore_spec_name equals the key of this entry in semaphore_binders.
        std::vector<BinderRecord> binders;
        // Invariant: union of kernel_node_set[rec.kernel->unique_id] over binders.
        // May contain no nodes if every binder kernel is placed on no nodes (binders itself is never empty).
        NodeRangeSet binder_node_set;
        // Invariant: sum over binders of
        //   kernel_node_set[rec.kernel->unique_id].num_cores() * rec.kernel->num_threads.
        // Counts kernel instances, not distinct nodes: kernels overlapping on a node each count there.
        uint32_t binder_instance_count = 0;
    };
    using SemaphoreBinderCensus = std::unordered_map<SemaphoreSpecName, SemaphoreBinderInfo>;
    // Invariant: every key is a key in semaphore_by_name.
    SemaphoreBinderCensus semaphore_binders;
};

// ----------------------------------------------------------------------------
// CollectSpecData: Build derived data structures from a ProgramSpec
// ----------------------------------------------------------------------------
//
// Indexes the ProgramSpec into lookup tables for efficient access.
//
// Some structural validations are to the ProgramSpec, but it is by no means exhaustive.
//
// post-condition:
//   - The CollectedSpecData follows it's invariants and reflects the ProgramSpec correctly.
//
CollectedSpecData CollectSpecData(const ProgramSpec& spec);

}  // namespace tt::tt_metal

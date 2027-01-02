// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/host_device_socket_parameter.hpp>
#include <tt-metalium/experimental/metal2_host_api/mesh_socket_parameter.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/prefetcher_pipe_parameter.hpp>
#include <tt-metalium/experimental/metal2_host_api/sram_arena_parameter.hpp>
#include <tt-metalium/workload/utils/group.hpp>
#include <tt-metalium/workload/utils/table.hpp>
#include <tt_stl/strong_type.hpp>

// ============================================================================
// Advanced options for Metal 2.0 specs
// ============================================================================
//
// Each Metal 2.0 Spec (KernelSpec, DataflowBufferSpec, ...) may
// carry a *AdvancedOptions field at the end of its struct.
// Features in "advanced options" are one (or more) of:
//
//   - Not safe by construction (requires extreme caution to use correctly)
//   - Extremely niche (only relevant to a tiny fraction of use cases)
//   - Unstable / experimental
//
// NOTE: Features that are "advanced" but mainstream and core to the API
//       belong on the primary Spec. *AdvancedOptions features are limited
//       to those that are truly niche, unsafe, or unstable.
//
// Use the advanced options with caution!
// The header comments for each field describe special considerations for use.
//
// ============================================================================

// Handles to experimental user-managed resource objects.
// NOTE: These remain experimental independently of the stable Metal 2.0 specification API.
//       These class names will need to retain an explicit experimental:: name scope.
namespace tt::tt_metal::experimental {
class PrefetcherPipe;
struct SRAMArena;
}  // namespace tt::tt_metal::experimental

namespace tt::tt_metal::distributed {
class D2HSocket;
class H2DSocket;
class MeshSocket;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal {

// Name identifying a DataflowBufferSpec within a ProgramSpec.
using DFBSpecName = ttsl::StrongType<std::string, struct DFBSpecNameTag>;
// NOTE: DFBSpecName is also declared at the top of dataflow_buffer_spec.hpp, but is
//       re-declared here for use in AdvancedOptions to avoid circular dependency.
//       This is legal so long as the declarations are identical, which is compiler-enforced.

}  // namespace tt::tt_metal

namespace tt::tt_metal::experimental {

struct ProgramAdvancedOptions {
    ////////////////////////////////////////////////////////////////////////////////
    // SRAMArena parameters (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // An SRAMArena is a user-managed resource that simply reserves a region of
    // device memory, with no specific semantics beyond allocation / reservation.
    // Advanced users can manually allocate Program-scope resources from within an
    // SRAMArena, rather than rely on the runtime's default allocation behavior.
    //
    // SRAMArena parameters specify the properties of the SRAMArena the
    // Program expects; a matching SRAMArena object must be provided at runtime.
    Group<SRAMArenaParameter> sram_arena_parameters;

    ////////////////////////////////////////////////////////////////////////////////
    // PrefetcherPipe parameters (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // A PrefetcherPipe is a user-managed resource that facilitates prefetching of
    // data from external memory into the SRAM memory.
    //
    // PrefetcherPipeParameters name the geometry (receivers, ring size, entry size)
    // of each durable PrefetcherPipe the Program's kernels use.
    // The actual PrefetcherPipe objects are supplied via
    // AdvancedProgramRunArgs::prefetcher_pipe_args. A kernel's sender/receiver role is
    // derived from its WorkUnitSpec node coverage; see prefetcher_pipe_parameter.hpp.
    Group<PrefetcherPipeParameter> prefetcher_pipe_parameters;

    ////////////////////////////////////////////////////////////////////////////////
    // Fabric connections (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // Fabric connections let data-movement kernels send packets into the fabric routers of their device.
    // See fabric_connections_spec.hpp.
    Group<FabricConnectionsSpec> fabric_connections;

    // Relaxations of the checks on the Program's fabric connections (fabric_connections) and fabric muxes
    // (fabric_muxes).
    struct FabricConnectionAdvancedOptions {
        // Turns off the check that, on each device, each (direction, link) is used by at most one
        // fabric connection or fabric mux of the Program.
        // The op must then make sure that its kernels share each fabric router correctly,
        // for example by having only one connection to a router open at a time.
        bool disable_exclusive_fabric_link_check = false;
    };
    FabricConnectionAdvancedOptions fabric_connection_options;

    ////////////////////////////////////////////////////////////////////////////////
    // MeshSocket parameters (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // MeshSocketParameters name each MeshSocket endpoint the Program's kernels use.
    // The actual MeshSocket objects are supplied via AdvancedProgramRunArgs::mesh_socket_args.
    // Each parameter must be bound by at least one kernel (KernelAdvancedOptions::mesh_socket_bindings).
    // See mesh_socket_parameter.hpp.
    Group<MeshSocketParameter> mesh_socket_parameters;

    ////////////////////////////////////////////////////////////////////////////////
    // Host-device socket parameters (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // HostDeviceSocketParameters name each H2DSocket or D2HSocket the Program's kernels use, and declare its type.
    // The actual socket objects are supplied via AdvancedProgramRunArgs::host_device_socket_args.
    // Each parameter must be bound by one kernel, on one node (KernelAdvancedOptions::host_device_socket_bindings).
    // See host_device_socket_parameter.hpp.
    Group<HostDeviceSocketParameter> host_device_socket_parameters;

    ////////////////////////////////////////////////////////////////////////////////
    // Fabric muxes (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // The fabric mux services of the Program. A fabric mux service is a program-scope service that allows
    // multiple kernel instances to share one fabric connection. See fabric_mux_spec.hpp.
    Group<FabricMuxSpec> fabric_muxes;
};

using FabricConnectionAdvancedOptions = ProgramAdvancedOptions::FabricConnectionAdvancedOptions;

// Whether a kernel is compiled in LLK debug mode.
//
// In LLK debug mode, the kernel is compiled with LLK asserts on (ENABLE_LLK_ASSERT), and the device checks that the
// kernel does not touch an L1 page of a LocalTensorAccessor that holds no tensor data (padding, or pages past the
// node's share). A failed check is reported by the Watcher when it is on, and stops the core otherwise. See
// LocalTensorAccessor (api/tensor/local_tensor_accessor.h) for which accesses are checked.
//
// LLK debug mode costs code size, and one more runtime argument per L1 tensor binding on each node.
enum class LLKDebugMode {
    DEFAULT,  // Follow the LLK asserts runtime option (TT_METAL_LLK_ASSERTS).
    ENABLE,   // Always compile the kernel in LLK debug mode.
    DISABLE,  // Never compile the kernel in LLK debug mode, e.g. for a kernel that touches padding on purpose.
};

struct KernelAdvancedOptions {
    ////////////////////////////////////////////////////////////////////////////////
    // Varargs
    ////////////////////////////////////////////////////////////////////////////////

    // In Metal 2.0, kernel arguments are named parameters declared in the KernelSpec.
    // Varargs are the exception: unnamed arguments that the kernel accesses POSITIONALLY,
    // by index. They are intended for arguments that the kernel reads only as elements of an
    // indexed collection, e.g. N runtime arguments holding the shape of an N-dimensional tensor.
    //
    // (Array arguments serve the same purpose, and are named; prefer them. See KernelSpec.)
    // (For a variable number of tensor bindings, use a TensorBindingSequence instead; see below.)

    //--------------------------------
    // Runtime varargs
    //--------------------------------
    // Number of runtime varargs for the kernel.
    // Set the vararg values (per node) via ProgramRunArgs (KernelRunArgs::advanced_options.runtime_varargs).
    //
    // To retrieve these values in kernel code, use:
    //   get_vararg(uint32_t idx); // index in [0, num_runtime_varargs - 1]
    // (There is no kernel-side count accessor; if the kernel needs the count, pass it as a named argument.)
    //
    // CAUTION: This feature exists to address niche use cases only.
    //          Prefer named runtime arguments unless varargs are strictly necessary.
    uint32_t num_runtime_varargs = 0;

    // Number of common runtime varargs for the kernel.
    // Set the vararg values via ProgramRunArgs (KernelRunArgs::advanced_options.common_runtime_varargs).
    // (The same argument values are broadcast to every node the kernel runs on.)
    //
    // To retrieve these values in kernel code, use:
    //   get_common_vararg(uint32_t idx); // index in [0, num_common_runtime_varargs - 1]
    // (There is no kernel-side count accessor; if the kernel needs the count, pass it as a named argument.)
    //
    // CAUTION: This feature exists to address niche use cases only.
    //          Prefer named common runtime arguments unless varargs are strictly necessary.
    uint32_t num_common_runtime_varargs = 0;

    // Per-node runtime vararg-count override.
    // In very rare cases a kernel needs a DIFFERENT number of runtime varargs on
    // different nodes. Each entry pairs a node set with its vararg count; nodes
    // not listed default to num_runtime_varargs.
    //
    // CAUTION: This feature is deprecated and will be removed from the API once all existing
    //          uses are refactored to avoid it. Do not add new uses of this feature.
    [[deprecated("Per-node-vararg-count feature is deprecated and will be removed.")]]
    Table<Nodes, /* num_varargs */ uint32_t> num_runtime_varargs_per_node;

    //--------------------------------
    // Compile time varargs
    //--------------------------------
    // Compile-time vararg VALUES for the kernel.
    // (Unlike the runtime varargs fields above, these values are baked into the Program
    // at kernel compile time: each distinct set of values compiles a distinct kernel binary.)
    //
    // To retrieve these values in kernel code, use:
    //   - get_compile_time_vararg(idx)   // for a computed index
    //   - get_compile_time_vararg<idx>() // for a compile-time constant index
    //   - get_num_compile_time_varargs() // for the count
    //
    // CAUTION: This feature exists to address niche use cases only.
    //          Always prefer named compile-time arguments.
    std::vector<uint32_t> compile_time_varargs;

    ////////////////////////////////////////////////////////////////////////////////
    // Tensor binding sequences
    ////////////////////////////////////////////////////////////////////////////////

    // A tensor binding sequence gives a kernel an additional way to retrieve its tensor
    // bindings: positionally, by index, rather than by name.
    //
    // In kernel code, a tensor binding is normally retrieved by name (e.g. `tensor::in0`).
    // Declaring a TensorBindingSequence with a list of tensor binding names also emits the
    // following into the generated header's `tensor` namespace, in the order specified:
    //
    //    constexpr auto my_binding_sequence = std::make_tuple(in0, in1, /* ... */ inN);
    //
    // To make use of this, the kernel then calls:
    //   /* create a tuple of TensorAccessor from the binding token tuple */
    //   auto accessor_tuple =  make_tensor_accessors(tensor::my_binding_sequence);
    //   /* create an array of non-owning, type-erased TensorAccessor handles */
    //   auto accessor_array = make_abstract_tensor_accessor_wrappers(accessor_tuple);
    //
    // Usage: A niche mechanism for a kernel that wishes to express a compile-time-variadic number of
    //        tensor bindings, and therefore needs to access them positionally. Prefer the default
    //        named TensorBindingToken access whenever possible.
    //
    // Notes:
    //   - The named tokens are still emitted, so a sequence adds positional access rather than
    //      replacing named access.
    //   - A separate count argument is not required, as the sequence is available kernel-side via
    //      `std::tuple_size_v<decltype(tensor::my_binding_sequence)>`
    //
    // Constraints:
    //   - Every `members` entry is a TensorBinding::accessor_name on this kernel
    //   - No duplicate members within a sequence (one binding may appear in several sequences)
    //   - `sequence_name` is a valid C++ identifier, unique in this kernel's `tensor::` namespace
    //   - An empty members list is legal; this produces an empty std::tuple<>.

    struct TensorBindingSequence {
        std::string sequence_name;         // device: tensor::<sequence_name>
        std::vector<std::string> members;  // TensorBinding::accessor_name; order is the device tuple order
    };
    Group<TensorBindingSequence> tensor_binding_sequences;

    ////////////////////////////////////////////////////////////////////////////////
    // PrefetcherPipe bindings (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // Declares that this data-movement kernel participates in one or more PrefetcherPipes
    // (declared in ProgramAdvancedOptions::prefetcher_pipe_parameters). The kernel constructs
    // the device object from the binding token:
    //   experimental::PrefetcherPipe pipe(pipe::<accessor_name>)
    //
    // Each binding reserves one pipe slot: a per-Program id (carried by the token) backed by one
    // kernel-config entry [config_page_addr, entry_size, relay_dfb_id] on every node the kernel
    // runs on. The slot is reserved from the parameter's geometry at Program construction, so the
    // Program compiles without a live pipe, and bound to a PrefetcherPipe at Program::set_program_run_args,
    // which fills config_page_addr per node. Every node's slot must be bound before enqueue.
    //
    // Several pipes may share one slot when they tile the kernel's nodes (exactly one present per
    // node; the host resolves which), so one compiled kernel serves them all. The group's pipes
    // must agree on ring_size / entry_size.
    //
    // The kernel's role (sender or receiver) is derived by comparing its WorkUnitSpec nodes,
    // minus extra_nodes, with the group's receiver sets; see prefetcher_pipe_parameter.hpp. Compute
    // kernels cannot bind a pipe; they consume through a relay DFB (DFBAdvancedOptions::prefetcher_pipe_relays).
    //
    // CAUTION: PrefetcherPipe is experimental and its protocol is user-managed (a pipe outlives
    //          the Programs that use it; peers must agree on entry sizes and lane counts).
    struct PrefetcherPipeBinding {
        // PrefetcherPipeParameters (within the ProgramSpec) reachable through this accessor.
        // Non-empty. Typically one; several when they tile the kernel's nodes (see above).
        Group<PrefetcherPipeParamName> pipe_parameter_names;
        std::string accessor_name;  // pipe accessor name (used in the kernel source code)

        // Nodes the kernel runs on that are not a sender or receiver of any pipe in the group,
        // e.g. to fill out a rectangle around the receivers. The kernel's role is derived from
        // its other nodes.
        //
        // Each extra node must be one of the kernel's nodes and must not be a receiver of any
        // pipe in the group (Program construction checks this) or a pipe's sender
        // (Program::set_program_run_args checks this, when the pipe objects are supplied).
        //
        // An extra node owns no part of any pipe. Its slot entry is copied from
        // pipe_parameter_names[0], so its config-page address can hold another pipe's page.
        // On an extra node:
        //  - this kernel must not construct the PrefetcherPipe;
        //  - no kernel may construct the group's relay DataflowBuffer. The relay's consumer
        //    kernels run here too, because a DFB's producers and consumers cover the same nodes.
        // Nothing on the device catches either mistake. Tell extra nodes apart with your own
        // runtime arguments.
        //
        // When all pipes in the group have the same config_address() (one pipe, or pipes carved
        // from one PrefetcherPipeSpace), every node of the kernel has the same slot entry, and
        // one multicast per rectangle configures them all.
        NodeRangeSet extra_nodes;
    };
    Group<PrefetcherPipeBinding> prefetcher_pipe_bindings;

    ////////////////////////////////////////////////////////////////////////////////
    // Fabric connection bindings (experimental, data-movement kernels only)
    ////////////////////////////////////////////////////////////////////////////////

    // Declares that this kernel opens the fabric connections of a FabricConnectionsSpec
    // (declared in ProgramAdvancedOptions::fabric_connections) on each of its nodes; each node must be in the
    // spec's links.
    // The kernel builds a fabric sender or a connection manager from the binding token:
    //   WorkerToFabricEdmSender::build_from_binding(fabric::<accessor_name>)
    struct FabricConnectionBinding {
        FabricConnectionsSpecName fabric_connections_spec_name;  // identify the spec within the ProgramSpec
        std::string accessor_name;  // fabric connection accessor name (used in the kernel source code)
    };
    Group<FabricConnectionBinding> fabric_connection_bindings;

    ////////////////////////////////////////////////////////////////////////////////
    // MeshSocket bindings (experimental, single-threaded data-movement kernels only)
    ////////////////////////////////////////////////////////////////////////////////

    // Declares that this kernel uses the endpoint of a MeshSocketParameter (declared in
    // ProgramAdvancedOptions::mesh_socket_parameters) on each of its nodes.
    // At most one kernel may bind a given parameter on a given node, and that kernel has one thread.
    // The kernel builds the socket interface from the binding token:
    //   create_sender_socket_interface(mesh_socket::<accessor_name>)
    //   create_receiver_socket_interface(mesh_socket::<accessor_name>)
    struct MeshSocketBinding {
        MeshSocketParamName mesh_socket_parameter_name;  // identify the parameter within the ProgramSpec
        std::string accessor_name;                       // MeshSocket accessor name (used in the kernel source code)
    };
    Group<MeshSocketBinding> mesh_socket_bindings;

    ////////////////////////////////////////////////////////////////////////////////
    // Host-device socket bindings (experimental, single-threaded data-movement kernels only)
    ////////////////////////////////////////////////////////////////////////////////

    // Declares that this kernel uses the endpoint of a HostDeviceSocketParameter (declared in
    // ProgramAdvancedOptions::host_device_socket_parameters).
    // Only one kernel may bind a given parameter. That kernel has one thread and runs on one node.
    // The kernel builds the socket interface from the binding token:
    //   create_receiver_socket_interface(host_device_socket::<accessor_name>)  for an H2DSocket
    //   create_sender_socket_interface(host_device_socket::<accessor_name>)    for a D2HSocket
    struct HostDeviceSocketBinding {
        HostDeviceSocketParamName host_device_socket_parameter_name;  // identify the parameter within the ProgramSpec
        std::string accessor_name;  // host-device socket accessor name (used in the kernel source code)
    };
    Group<HostDeviceSocketBinding> host_device_socket_bindings;

    ////////////////////////////////////////////////////////////////////////////////
    // Fabric mux bindings (experimental, data-movement kernels only)
    ////////////////////////////////////////////////////////////////////////////////

    // Declares that this kernel binds a fabric mux (declared in ProgramAdvancedOptions::fabric_muxes):
    // each kernel instance of the kernel is one mux client.
    // The kernel builds its sender from the binding token fabric_mux::v1::<accessor_name> or
    // fabric_mux::v2::<accessor_name>, after the version of the mux. See fabric_mux_spec.hpp.
    struct FabricMuxBinding {
        FabricMuxSpecName fabric_mux_spec_name;  // identify the mux within the ProgramSpec
        std::string accessor_name;               // fabric mux accessor name (used in the kernel source code)
    };
    Group<FabricMuxBinding> fabric_mux_bindings;

    ////////////////////////////////////////////////////////////////////////////////
    // LLK debug mode
    ////////////////////////////////////////////////////////////////////////////////

    // See LLKDebugMode.
    LLKDebugMode llk_debug_mode = LLKDebugMode::DEFAULT;
};

// Describes a resource allocation within a program's SRAM arena parameter.
//
// With this allocation, runtime gives ownership and lifetime management of the resource's memory to the user,
// and only places the resource in the arena. Runtime does not check for overlapping allocations in an arena.
//
// See these fields for more details:
// - DFBAdvancedOptions::allocation_override: DFB placement, invariants, and overlap rules.
// - ScratchpadAdvancedOptions::allocation_override: scratchpad placement, invariants, and overlap rules.
struct SRAMArenaAllocation {
    // Invariant: arena identifies a parameter declared in ProgramAdvancedOptions::sram_arena_parameters.
    SRAMArenaParamName arena;
    // Byte offset from the arena's base address.
    // Invariant: offset is a multiple of the SRAM alignment.
    uint32_t offset = 0;
};

struct DFBAdvancedOptions {
    ////////////////////////////////////////////////////////////////////////////////
    // Aliased DFBs
    ////////////////////////////////////////////////////////////////////////////////

    // Alias two or more DFBs.
    // Aliased DFBs are logically distinct, but physically share the same backing memory.
    // This is an advanced feature for memory use optimization in niche use cases.
    //
    // CAUTION:
    // Aliased DFBs offer NO guarantees against data clobbering!
    // This feature is unsafe in most circumstances; kernel logic must ensure safety.
    //
    // Rules for aliased DFBs:
    //   - Every DFB in the alias group must list every other member as an alias
    //   - Aliased DFBs must have the same total size (num_entries * entry_size).
    //   - All members must allocate backing memory on the same node set.
    //     Each member can derive its placement from its bound kernels or specify
    //     override_placement.
    //   - If any member overrides allocation, all members must use the same arena parameter and byte offset.
    Group<DFBSpecName> alias_with;

    ////////////////////////////////////////////////////////////////////////////////
    // DFB multi-bindings
    ////////////////////////////////////////////////////////////////////////////////

    // A DFB is a software FIFO. By default, a DFB instance (i.e., a DFB on a
    // particular node) must have exactly one producer kernel instance and exactly
    // one consumer kernel instance.
    //
    // This invariant holds at the INSTANCE level; a *DFBSpec* (spanning multiple
    // nodes) can have more than one KernelSpec producer or more consumer bindings,
    // as long as every node's DFB instance has one producer and one consumer.
    // (This enables, for example, a grid-spanning compute kernel to be fed data by
    // different types of producer kernels on different nodes.)
    //
    // "Multi-binding" refers to a DFB instance that has more than one producer
    // and/or more than one consumer kernel instance. 1st-gen (1xx) hardware (Wormhole,
    // Blackhole) is technically capable of supporting multi-binding: a DFB lowers
    // to a plain circular buffer there, so the FIFO pointers are shared L1 state
    // that any number of producer/consumer RISCs can drive.
    // However, this configuration is unsafe and its use is discouraged.
    //
    // CAUTION:
    // Multi-binding a DFB instance is UNSAFE in most circumstances.
    // The kernel logic must explicitly ensure access safety and synchronization.
    // Multi-binding forfeits the protections of the FIFO synchronization mechanics.
    // There is a high likelihood of race conditions and non-deterministic behavior.
    //
    // NOTE:
    // This feature is included for backwards compatibility with legacy APIs.
    // It is NOT supported on 2nd-gen (2xx) architectures: setting this flag on a 2nd-gen
    // target is a hard error, whether or not any instance is actually multi-bound.
    bool allow_instance_multi_binding = false;

    ////////////////////////////////////////////////////////////////////////////////
    // Allocation override (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // Override default DFB storage allocation with an allocation in an SRAM arena.
    // The DFB is placed at the arena's base address plus allocation_override->offset.
    // The actual arena is supplied at runtime through ProgramRunArgs.
    // The DFB owns its assigned region for its active lifetime; the arena owns the backing reservation.
    // When omitted, the DFB uses default allocation unless tensor storage or a pipe relay is specified.
    //
    // Invariants:
    //  - The arena covers every node occupied by the DFB.
    //  - The offset plus entry_size * num_entries does not exceed the arena's declared per-bank size.
    //  - An override is mutually exclusive with DataflowBufferSpec::borrowed_from and prefetcher_pipe_relays.
    //
    // The runtime does not check for overlap with other DFBs or scratchpads in the arena.
    // The caller must ensure that resources with overlapping regions have non-overlapping active lifetimes.
    std::optional<SRAMArenaAllocation> allocation_override = std::nullopt;

    ////////////////////////////////////////////////////////////////////////////////
    // PrefetcherPipe relay (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // A relay DFB aliases the data ring of one or more PrefetcherPipeParameters (declared in
    // ProgramAdvancedOptions::prefetcher_pipe_parameters) as its backing storage, so a
    // receiver-side data-movement kernel can hand pipe entries to a compute kernel without
    // copying: the DM kernel is the DFB's PRODUCER (it pushes each entry it receives from the
    // pipe), the compute kernel is its CONSUMER. Empty = ordinary local DFB.
    //
    // Requirements (validated at Program construction):
    //  - mutually exclusive with DataflowBufferSpec::borrowed_from and allocation_override
    //  - entry_size divides the pipe entry_size (the relay may page one pipe entry as several
    //    relay entries), and entry_size * num_entries equals the pipe's ring_size rounded down to
    //    a multiple of the pipe entry_size, for every named pipe (all named pipes share ring_size
    //    and entry_size)
    //  - the DFB's node set (union of its bound kernels' nodes) is the receiver kernel's node set:
    //    the union of the named pipes' receiver nodes, which must be pairwise disjoint, plus that
    //    kernel's extra_nodes (KernelAdvancedOptions::PrefetcherPipeBinding::extra_nodes). The
    //    consumer kernels therefore run on the extra nodes too and must not construct the DFB there
    //  - every PRODUCER kernel binds exactly this pipe set under one accessor
    //    (KernelAdvancedOptions::prefetcher_pipe_bindings); it is the pipes' receiver kernel, and
    //    its num_threads is the pipes' receiver-side credit lane count
    //  - a BLOCKED producer's block is one pipe entry (block_size == relay entries
    //    per pipe entry). Any other producer pattern with several relay entries per pipe entry
    //    needs a single-threaded producer kernel. The consumer may use any pattern.
    //
    // Naming more than one pipe makes a single DFB serve several 1:N pipes whose receiver sets
    // tile the DFB's nodes (one relay for a whole grid fed by several senders), mirroring the
    // producer kernel's multi-pipe accessor. The pipes then supplied via ProgramRunArgs must
    // share ring and config addresses (come from one space); that is checked at
    // Program::set_program_run_args, when the objects exist.
    //
    // CAUTION: The relay's storage is the pipe's ring, owned outside the Program. The DFB cannot
    //          be resized by DFBRunOverrides, and its address is only known once the pipe is bound.
    Group<PrefetcherPipeParamName> prefetcher_pipe_relays;

    ////////////////////////////////////////////////////////////////////////////////
    // Placement override
    ////////////////////////////////////////////////////////////////////////////////

    // Restrict the nodes on which DFB instances (and their backing memory) exist.
    // By default, a DFB has an instance on every node where its bound kernels run.
    // With an override, it has instances only on the override's nodes.
    //
    // CAUTION: With an override, kernel instances on the excluded nodes hold a "dangling binding":
    // a DFB binding with no DFB instance behind it. The kernel author must handle this explicitly;
    // the runtime provides no device-side checks. It is undefined behavior for a kernel instance
    // to access the binding of an absent DFB instance.
    //
    // Invariants:
    //  - The override is a non-empty subset of the bound kernels' nodes (equality is allowed).
    //  - Every overridden node has at least one producer and one consumer bound to this DFB.
    //  - Cannot be combined with borrowed_from or prefetcher_pipe_relays.
    //
    // Notes:
    //  - The per-instance endpoint rules (see dataflow_buffer_spec.hpp) and
    //    allow_instance_multi_binding apply on the nodes that have a DFB instance.
    //  - Placement is fixed for the Program lifetime. DFBRunOverrides can still change
    //    entry_size and num_entries.
    std::optional<NodeRangeSet> override_placement = std::nullopt;
};

struct ScratchpadAdvancedOptions {
    ////////////////////////////////////////////////////////////////////////////////
    // Scratchpad multi-bindings
    ////////////////////////////////////////////////////////////////////////////////

    // By default, a scratchpad instance (i.e., a scratchpad on a particular node) is
    // bound by exactly one kernel instance. A *ScratchpadSpec* may still be bound by
    // more than one KernelSpec, as long as their node sets are disjoint.
    //
    // "Multi-binding" refers to a scratchpad instance bound by more than one kernel
    // instance. All binding kernel instances on a node access the same backing memory.
    //
    // CAUTION:
    // Multi-binding a scratchpad instance is UNSAFE in most circumstances.
    // Scratchpad provides no synchronization; kernel logic must explicitly ensure
    // access safety and synchronization.
    //
    // Note:
    // On Gen2 (Quasar), only DM kernel instances may share a node's scratchpad.
    // DM cores and Compute cores have cache coherency misalignment that currently
    // lacks ways to synchronize. See: #62551
    bool allow_instance_multi_binding = false;

    ////////////////////////////////////////////////////////////////////////////////
    // Placement override
    ////////////////////////////////////////////////////////////////////////////////

    // Restrict the nodes on which scratchpad instances (and their backing memory) exist.
    // By default, a scratchpad has an instance on every node where its bound kernels run.
    // With an override, it has instances only on the override's nodes, all at the same
    // local L1 address.
    //
    // CAUTION: With an override, kernel instances on the excluded nodes hold a "dangling binding":
    // a scratchpad binding with no scratchpad instance behind it. The kernel author must handle
    // this explicitly; the runtime provides no device-side checks. It is undefined behavior for a
    // kernel instance to access the binding of an absent scratchpad instance.
    //
    // Invariants:
    //  - The override is a non-empty subset of the bound kernels' nodes (equality is allowed).
    std::optional<NodeRangeSet> override_placement = std::nullopt;

    ////////////////////////////////////////////////////////////////////////////////
    // Allocation override (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // Override default scratchpad storage allocation with an allocation in an SRAM arena.
    // The scratchpad is placed at the arena's base address plus allocation_override->offset.
    // The actual arena is supplied at runtime through ProgramRunArgs.
    // The scratchpad owns its assigned region for its active lifetime; the arena owns the backing reservation.
    // When omitted, the runtime allocates scratchpad storage using its default behavior.
    //
    // Invariants:
    //  - The arena covers every node occupied by the scratchpad.
    //  - The offset plus size_per_node does not exceed the arena's declared per-bank size.
    //
    // The runtime does not check for overlap with other DFBs or scratchpads in the arena.
    // The caller must ensure that resources with overlapping regions have non-overlapping active lifetimes.
    // To use a tensor's local shard as working memory, use a TensorBinding and LocalTensorAccessor.
    std::optional<SRAMArenaAllocation> allocation_override = std::nullopt;
};

struct AdvancedKernelRunArgs {
    ////////////////////////////////////////////////////////////////////////////////
    // Varargs
    ////////////////////////////////////////////////////////////////////////////////

    using Varargs = std::vector<uint32_t>;

    // Unnamed runtime argument "varargs"
    // (Companion to the vararg schema declared on KernelAdvancedOptions).
    // Specified per-node; each node's list must have num_runtime_varargs entries
    // (unless overridden by the deprecated num_runtime_varargs_per_node).
    Table<NodeCoord, Varargs> runtime_varargs;

    // Unnamed common runtime argument "varargs"
    // (Companion to num_common_runtime_varargs in the schema.)
    // Broadcast to every node the kernel runs on.
    Varargs common_runtime_varargs;
};

struct AdvancedProgramRunArgs {
    ////////////////////////////////////////////////////////////////////////////////
    // SRAMArena arguments (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // The actual SRAMArena argument. (Non-owning reference.)
    using SRAMArenaArgument = std::reference_wrapper<const tt::tt_metal::experimental::SRAMArena>;

    // An SRAMArenaArgument must be specified:
    //  For EVERY SRAMArenaParameter in the ProgramSpec, when calling Program::set_program_run_args.
    //  For any SUBSET of SRAMArenaParameters, when calling Program::update_program_run_args.
    //
    // The supplied SRAMArena MUST live on the MeshDevice the Program was built for, and its
    // properties MUST match the SRAMArenaParameter's (see sram_arena_parameter.hpp).
    //
    // A different SRAMArena may be supplied for each Program execution. Every DFB and
    // scratchpad whose allocation_override names the parameter is placed at the new arena's
    // base address plus its allocation_override->offset.
    //
    // CAUTION: SRAMArena is an RAII object. The user is responsible for keeping it alive until
    //          the last Program execution that uses it has completed on the device. A stale binding
    //          to a destroyed SRAMArena (e.g. one retained by a Program::update_program_run_args call that
    //          omits it) will produce undefined behavior.
    Table<SRAMArenaParamName, SRAMArenaArgument> sram_arena_args;

    ////////////////////////////////////////////////////////////////////////////////
    // PrefetcherPipe arguments (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // The actual PrefetcherPipe argument.
    // (Non-owning reference. Non-const: binding a Program records program-side state on the pipe.)
    using PrefetcherPipeArgument = std::reference_wrapper<PrefetcherPipe>;

    // A PrefetcherPipeArgument must be specified:
    //  For EVERY PrefetcherPipeParameter in the ProgramSpec that is not yet bound, when calling
    //  Program::set_program_run_args. The binding is sticky (see below), so a later Program::set_program_run_args on
    //  the same Program MAY omit a parameter it already bound; the first call must supply them all. It MAY be omitted
    //  when calling Program::update_program_run_args.
    //
    // The supplied pipe MUST live on the MeshDevice the Program was built for, and its geometry
    // (receivers, ring size) MUST match the parameter's; its ring must accommodate the parameter's
    // entry_size. When this Program runs the pipe's sender kernel, the pipe's sender MUST be one of
    // that kernel's nodes (a consumer-only Program never sees the sender, which may be a DRAM
    // core). A Program binds a given parameter to one pipe object for its lifetime:
    // re-supplying the same pipe is a no-op, supplying a different one is rejected.
    //
    // Binding is all-or-nothing per call: every supplied pipe is checked before any is bound, so a
    // rejected call leaves the Program exactly as it was and can be retried with corrected arguments.
    //
    // Parameters that share a kernel accessor (one PrefetcherPipeBinding naming several pipes)
    // resolve to one device slot, filled per node from whichever pipe is present there. When a
    // relay DFB aliases that group, the supplied pipes must share a ring address (come from one
    // space); this is cross-checked here, when the objects exist.
    //
    // CAUTION: PrefetcherPipe is an RAII object owning durable L1. The user is responsible for keeping
    //          it alive until the last Program execution that uses it has completed on the device.
    Table<PrefetcherPipeParamName, PrefetcherPipeArgument> prefetcher_pipe_args;

    ////////////////////////////////////////////////////////////////////////////////
    // MeshSocket arguments (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // The actual MeshSocket argument. (Non-owning reference.)
    using MeshSocketArgument = std::reference_wrapper<const distributed::MeshSocket>;

    // A MeshSocketArgument must be specified:
    //  For EVERY MeshSocketParameter in the ProgramSpec, when calling Program::set_program_run_args.
    //  For any SUBSET of MeshSocketParameters, when calling Program::update_program_run_args.
    //
    // The supplied MeshSocket MUST live on the MeshDevice the Program was built for, and every node
    // of each kernel that binds the parameter MUST be an endpoint core of the socket.
    //
    // A different MeshSocket may be supplied for each Program execution.
    //
    // CAUTION: MeshSocket is an RAII object. The user is responsible for keeping it alive until
    //          the last Program execution that uses it has completed on the device. A stale binding
    //          to a destroyed MeshSocket (e.g. one retained by a Program::update_program_run_args call that
    //          omits it) will produce undefined behavior.
    Table<MeshSocketParamName, MeshSocketArgument> mesh_socket_args;

    ////////////////////////////////////////////////////////////////////////////////
    // Host-device socket arguments (experimental)
    ////////////////////////////////////////////////////////////////////////////////

    // The actual host-device socket argument. (Non-owning reference.)
    using HostDeviceSocketArgument = std::variant<
        std::reference_wrapper<const distributed::H2DSocket>,
        std::reference_wrapper<const distributed::D2HSocket>>;

    // A HostDeviceSocketArgument must be specified:
    //  For EVERY HostDeviceSocketParameter in the ProgramSpec, when calling Program::set_program_run_args.
    //  For any SUBSET of HostDeviceSocketParameters, when calling Program::update_program_run_args.
    //
    // The supplied socket MUST be of the type that the parameter declares (HostDeviceSocketParameter::type), and it
    // MUST live on the MeshDevice the Program was built for. Its endpoint core MUST be a Tensix core, and it MUST be
    // the node of the kernel that binds the parameter, on the device of the Program.
    // A connector (H2DSocket::connect or D2HSocket::connect) is not accepted, because it has no MeshDevice.
    //
    // A different socket of the declared type may be supplied for each Program execution.
    //
    // CAUTION: H2DSocket and D2HSocket are RAII objects. The user is responsible for keeping the socket alive
    //          until the last Program execution that uses it has completed on the device. A stale binding
    //          to a destroyed socket (e.g. one retained by a Program::update_program_run_args call that
    //          omits it) will produce undefined behavior.
    Table<HostDeviceSocketParamName, HostDeviceSocketArgument> host_device_socket_args;
};

struct SemaphoreAdvancedOptions {
    ////////////////////////////////////////////////////////////////////////////////
    // Non-zero initial value
    ////////////////////////////////////////////////////////////////////////////////

    // NOTE: Setting a non-zero initial value is not supported on 2nd-gen (2xx) architectures.
    //       Once existing uses are refactored to avoid it, this feature will be removed
    //       for 1st-gen (1xx) architectures as well. Do not add new uses of this feature.
    [[deprecated("Non-zero semaphore initialization is deprecated and will be removed.")]]
    uint32_t initial_value = 0;

    ////////////////////////////////////////////////////////////////////////////////
    // Compute semaphores (experimental; Blackhole only)
    ////////////////////////////////////////////////////////////////////////////////

    // A semaphore bound only by compute kernels is a "compute semaphore". It synchronizes the Pack and
    // Unpack stages of a single compute kernel instance (e.g. to hand tiles from Pack back to Unpack
    // through an L1 ring, without a DFB). Data-movement kernels and other nodes cannot reach it.
    //
    // Rules: Not available on 11x architectures (Wormhole). At most one compute semaphore per Program. It cannot
    // also be bound by a data-movement kernel, and its initial value is always 0. For kernel-side usage, see
    // api/semaphore.h.
    //
    // max_value is the compute semaphore's capacity, in credits: typically the number of slots in the ring
    // it guards. Waiting on not_full blocks when max_value is reached.
    // Range 1..15; 0 (the default) means 15. Must be 0 for a semaphore not bound by compute kernels.
    //
    // CAUTION: Compute semaphores are experimental, and may change or be removed.
    uint32_t max_value = 0;
};

//------------------------------------------------
// Convenience aliases
//------------------------------------------------

using PrefetcherPipeBinding = KernelAdvancedOptions::PrefetcherPipeBinding;
using FabricConnectionBinding = KernelAdvancedOptions::FabricConnectionBinding;
using MeshSocketBinding = KernelAdvancedOptions::MeshSocketBinding;
using HostDeviceSocketBinding = KernelAdvancedOptions::HostDeviceSocketBinding;
using FabricMuxBinding = KernelAdvancedOptions::FabricMuxBinding;
using PrefetcherPipeArgument = AdvancedProgramRunArgs::PrefetcherPipeArgument;
using SRAMArenaArgument = AdvancedProgramRunArgs::SRAMArenaArgument;
using MeshSocketArgument = AdvancedProgramRunArgs::MeshSocketArgument;
using HostDeviceSocketArgument = AdvancedProgramRunArgs::HostDeviceSocketArgument;

}  // namespace tt::tt_metal::experimental

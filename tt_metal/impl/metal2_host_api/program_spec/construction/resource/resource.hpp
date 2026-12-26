// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>

#include "impl/context/metal_env_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/metal2_host_api/llk_metadata.hpp"
#include "impl/metal2_host_api/program_spec/collection/collect_metadata.hpp"
#include "impl/metal2_host_api/program_spec/construction/processor_assignment/processor_assignment.hpp"
#include "impl/program/program_impl.hpp"
#include "jit_build/jit_build_settings.hpp"

namespace tt::tt_metal {

// Break down of program & kernel construction by resource type.
// For each resource, there are always two sides:
// - Register with the Program
// - Register with a Kernel

// ----------------------------------------------------------------------------
// Tensor parameters (tensor.cpp)
// ----------------------------------------------------------------------------

// Per-TensorParameter resolved layout.
//
// cta_payload: positional CTA words appended to the kernel's compile-time args for
// each binding of this TensorParameter. Mirrors what TensorAccessorArgs::append_to
// would produce on the legacy path, but is built from the TensorSpec + MeshDevice
// since no Buffer exists at spec-build time.
//
// extra_crta_words: additional CRTA words (beyond the always-present base address
// slot) that this binding occupies, used by the device-side accessor to read
// runtime-resolved fields. Non-zero when the TensorParameter opts into a dynamic
// field that lives in CRTAs: either sharded + dynamic_tensor_shape (which puts
// `rank` shape words in CRTAs), or interleaved row-major + dynamic_tensor_shape (one
// page-size word). The two are mutually exclusive per binding -- see runtime_field_is_page_size.
struct ResolvedTensorParameter {
    std::vector<uint32_t> cta_payload;

    // How many CRTA words (beyond the base address) does this binding consume?
    // This is only used if TensorParameter relaxations have been requested.
    uint32_t extra_crta_words = 0;

    // What info the runtime field CRTA words actually contain depends on the relaxation.
    // Currently, there are only two mutually exclusive possibilities (though more may be added):
    //  1. The interleaved row-major page-size (one CRTA only)
    //  2. The sharded dynamic_tensor_shape shape (one CRTA per tensor dim)
    // For now, since there are only two mutually exclusive possibilities, it's sufficient to
    // distinguish them with a boolean.
    bool runtime_field_is_page_size = false;

    // Per-node allocated tensor (see TensorBindingHandle::is_per_node).
    bool is_per_node = false;

    // The tensor is stored in L1 (SRAM) node-local memory.
    bool is_l1 = false;

    // Compile-time LLK metadata derived from the TensorParameter's spec, baked onto the binding token.
    // Always present: a tensor has a dtype and a tile.
    LLKMetadata llk_metadata;
};

// Register tensor parameters with the Program
std::unordered_map<TensorParamName, ResolvedTensorParameter> RegisterTensorParameters(
    const ProgramSpec& spec, const distributed::MeshDevice& mesh_device, detail::ProgramImpl& program_impl);

// Register tensor parameters with a Kernel
// Per-kernel resolved tensor binding data:
//  - All the kernel's TensorBindingHandle (type is defined in kernel.hpp)
//  - The positional CTAs to append to the kernel's (unnamed) CTAs
//  - The full CRTA buffer layout (named CRTAs + binding section + vararg-section start),
//    precomputed here so consumers (headergen, runtime) don't have to re-derive section
//    boundaries by walking handles. See KernelCrtaLayout in jit_build_settings.hpp.
//  - The per-node RTA buffer layout (named RTAs + per-node binding section + vararg-section start).
struct TensorBindingsForKernel {
    std::vector<TensorBindingHandle> handles;
    // Binding-only CTA payload; appended after the user CTA-vararg positional prefix.
    std::vector<uint32_t> cta_words;
    KernelCrtaLayout crta_layout;
    KernelRtaLayout rta_layout;
};

// `llk_debug` is whether the kernel is compiled in LLK debug mode.
TensorBindingsForKernel ResolveTensorBindingsForKernel(
    const KernelSpec& kernel,
    const std::unordered_map<TensorParamName, ResolvedTensorParameter>& resolved_tensor_parameters,
    size_t base_named_crta_words,
    size_t base_named_rta_words,
    uint32_t base_cta_offset,
    bool llk_debug);

// ----------------------------------------------------------------------------
// Dataflow buffers (dfb.cpp)
// ----------------------------------------------------------------------------

// DFB name -> program-wide DFB ID map (host-side identity: aliasing, borrowed bindings)
using DFBNameToIdMap = std::unordered_map<DFBSpecName, uint32_t>;
// DFB name -> device slot map. The slot is what a kernel sees (the dfb::<name> accessor value) and
// what indexes the per-core config table, so it is what device-facing lowering must use.
using DFBNameToSlotMap = std::unordered_map<DFBSpecName, uint32_t>;
// Both sides' access patterns for one DFB, in the device's dfb::AccessPattern numbering
// (STRIDED 0, ALL 1, BLOCKED 2). Baked into each binding's DFBBindingToken at compile time.
struct DFBSidePatterns {
    uint8_t pap = 0;
    uint8_t cap = 0;
};
using DFBNameToPatternsMap = std::unordered_map<DFBSpecName, DFBSidePatterns>;

// Per-DFB handles produced by RegisterDataflowBuffers (relay_pipe_id is filled by RecordRelayPipeIds).
struct DataflowBufferHandles {
    DFBNameToIdMap id;
    DFBNameToSlotMap slot;
    std::unordered_map<DFBSpecName, bool> is_relay;
    std::unordered_map<DFBSpecName, uint8_t> relay_pipe_id;
    DFBNameToPatternsMap patterns;
    // DFB_TRISC_ROLE_* bits per DFB, baked into each binding's kernel_bindings_generated.h on Quasar.
    std::unordered_map<DFBSpecName, uint8_t> trisc_roles;
};

// Register DFBs with the Program
DataflowBufferHandles RegisterDataflowBuffers(
    const ProgramSpec& spec,
    const CollectedSpecData& collected,
    const KernelRiscMaskMap& kernel_to_risc_mask,
    tt::ARCH arch,
    detail::ProgramImpl& program_impl);

void WireDFBAliases(const ProgramSpec& spec, const DFBNameToIdMap& dfb_name_to_id, detail::ProgramImpl& program_impl);

// Register DFBs with a Kernel
tt::tt_metal::DataflowBufferBindingHandleMap MakeDataflowBufferBindingHandles(
    const KernelSpec& kernel_spec,
    const DFBNameToSlotMap& dfb_name_to_slot,
    const std::unordered_map<DFBSpecName, bool>& dfb_name_to_is_relay,
    const std::unordered_map<DFBSpecName, uint8_t>& dfb_name_to_prefetcher_pipe_id,
    const std::unordered_map<DFBSpecName, const DataflowBufferSpec*>& dfb_by_name,
    const DFBNameToIdMap& dfb_name_to_id,
    const DFBNameToPatternsMap& dfb_name_to_patterns,
    const std::unordered_map<DFBSpecName, uint8_t>& dfb_name_to_trisc_roles);

// ----------------------------------------------------------------------------
// PrefetcherPipes (prefetcher_pipe.cpp)
// ----------------------------------------------------------------------------

using PrefetcherPipeHandlesByKernel =
    std::unordered_map<const KernelSpec*, std::vector<tt::tt_metal::PrefetcherPipeBindingHandle>>;

// Register PrefetcherPipes with the Program (each kernel's PrefetcherPipe binding handles come out of the slot
// reservation)
PrefetcherPipeHandlesByKernel ReservePrefetcherPipeSlots(
    distributed::MeshDevice& mesh_device,
    const ProgramSpec& spec,
    const CollectedSpecData& collected,
    detail::ProgramImpl& program_impl,
    const DFBNameToIdMap& dfb_name_to_id);

std::unordered_map<DFBSpecName, uint8_t> RecordRelayPipeIds(
    const DFBNameToIdMap& dfb_name_to_id, const detail::ProgramImpl& program_impl);

// ----------------------------------------------------------------------------
// Semaphores (semaphore.cpp)
// ----------------------------------------------------------------------------

using SemaphoreNameToIdMap = std::unordered_map<SemaphoreSpecName, uint32_t>;
using SemaphoreNameToScopeMap = std::unordered_map<SemaphoreSpecName, SemScope>;

struct SemaphoreHandles {
    SemaphoreNameToIdMap id;
    SemaphoreNameToScopeMap scope;
};

// Decides how each semaphore is accessed. The answer is a SemScope, which codegen bakes into every
// binding's token, so the kernel receives it as a compile-time constant. Per semaphore, picks the
// fastest access path that keeps its operations atomic, from the binder census
// (CollectedSpecData::semaphore_binders). Every declared semaphore resolves, bound or not.
//
// The mechanism depends on the architecture, not just the ProgramSpec: Gen1 only ever gets
// LOCAL_NONATOMIC or COMPUTE_ATOMIC. So the same spec can resolve differently on different devices.
SemaphoreNameToScopeMap ResolveSemaphoreScopes(
    const ProgramSpec& spec, const CollectedSpecData::SemaphoreBinderCensus& census, MetalEnvImpl& env);

// Register semaphores with the Program
SemaphoreHandles RegisterSemaphores(
    const ProgramSpec& spec,
    const CollectedSpecData& collected,
    MetalEnvImpl& metal_env,
    detail::ProgramImpl& program_impl);

// Register semaphores with a Kernel
tt::tt_metal::SemaphoreBindingHandleMap MakeSemaphoreBindingHandles(
    const KernelSpec& kernel_spec,
    const CollectedSpecData::SemaphoreBinderCensus& semaphore_binders,
    const SemaphoreNameToIdMap& semaphore_name_to_id,
    const SemaphoreNameToScopeMap& semaphore_name_to_scope);

// ----------------------------------------------------------------------------
// Scratchpads (scratchpad.cpp)
// ----------------------------------------------------------------------------

// Scratchpad does not need to be registered with the program.

// Register scratchpads with a Kernel
// Per-kernel resolved scratchpad bindings:
//  - one CRTA word per binding (the scratchpad's allocated L1 base address), in declaration order
//  - the scratchpad section sits immediately after the TensorBinding section and before varargs, so
//    each binding's absolute CRTA word index (and thus addr_crta_word) is fixed at codegen time
//    (varargs are open-ended / runtime-counted, so a section placed after them would not be).
// The address stays 0 until local allocation or SRAMArena argument binding.
struct ScratchpadBindingsForKernel {
    std::vector<ScratchpadBindingHandle> handles;
    uint32_t section_words = 0;  // == number of scratchpad bindings
};

// Resolves scratchpad metadata and placement for each binding of a kernel.
ScratchpadBindingsForKernel ResolveScratchpadBindingsForKernel(
    const KernelSpec& kernel,
    const CoreRangeSet& kernel_nodes,
    const std::unordered_map<ScratchpadSpecName, const ScratchpadSpec*>& scratchpad_by_name,
    size_t scratchpad_base_crta_word);

// ----------------------------------------------------------------------------
// Fabric devices, targets and links (fabric_connection.cpp)
// ----------------------------------------------------------------------------

// The devices that a Program's fabric resources resolve on, with the fabric node of each.
struct FabricDevices {
    const tt::tt_fabric::ControlPlane* control_plane = nullptr;
    bool is_2d_fabric = false;
    std::vector<distributed::MeshCoordinate> coords;  // in range order
    std::vector<tt::tt_fabric::FabricNodeId> srcs;    // the fabric node of each device in coords
};

// The fabric devices of `devices` of `mesh_device`, for a Program with `what` (for example "fabric connections").
// Fails if the fabric is disabled or uses the UDM fabric tensix config.
// precondition: `devices` is in the shape of `mesh_device`.
FabricDevices ResolveFabricDevices(
    distributed::MeshDevice& mesh_device, const distributed::MeshCoordinateRange& devices, std::string_view what);

// Where one fabric target goes on a device: the direction of the first hop, and the fabric node that the packets go
// to (the neighbour for a direction target, the peer for a peer target).
struct ResolvedFabricTarget {
    tt::tt_fabric::RoutingDirection direction;
    tt::tt_fabric::FabricNodeId dst;
};

// Direction target `direction` of `owner` resolved on the device of `src`.
ResolvedFabricTarget ResolveDirectionTarget(
    const tt::tt_fabric::ControlPlane& control_plane,
    const tt::tt_fabric::FabricNodeId& src,
    tt::tt_fabric::RoutingDirection direction,
    std::string_view owner);

// Peer target `peer` of `owner` resolved on the device of `src`.
ResolvedFabricTarget ResolvePeerTarget(
    const tt::tt_fabric::ControlPlane& control_plane,
    const tt::tt_fabric::FabricNodeId& src,
    const tt::tt_fabric::FabricNodeId& peer,
    std::string_view owner);

// Checks that `src` has link `link` in `direction`, which `owner` uses on `node`.
void CheckFabricLinkExists(
    const tt::tt_fabric::ControlPlane& control_plane,
    const tt::tt_fabric::FabricNodeId& src,
    tt::tt_fabric::RoutingDirection direction,
    uint32_t link,
    const NodeCoord& node,
    std::string_view owner);

// The (direction, link) pairs that a Program's fabric resources use on each device that the Program runs on.
class FabricLinkUsage {
public:
    // `exclusive`: whether each (direction, link) of a device may have at most one user.
    FabricLinkUsage(size_t num_devices, bool exclusive);

    // Records that `owner` uses (direction, link) of the device at `device_index`, whose fabric node is `src`.
    // With exclusive use, fails if another user already uses that (direction, link) of the device.
    void claim(
        size_t device_index,
        const tt::tt_fabric::FabricNodeId& src,
        tt::tt_fabric::RoutingDirection direction,
        uint32_t link,
        std::string_view owner);

private:
    bool exclusive_;
    std::vector<std::set<std::pair<tt::tt_fabric::RoutingDirection, uint32_t>>> used_by_device_;
};

// ----------------------------------------------------------------------------
// Fabric connections (fabric_connection.cpp)
// ----------------------------------------------------------------------------

// One FabricConnectionsSpec resolved on each device that the Program runs on.
struct ResolvedFabricConnection {
    uint32_t num_targets = 0;
    uint32_t words_per_target = 0;
    // For each device that the Program runs on, in range order, and each node in the spec's links: words_per_target
    // words per target, in target order.
    FabricConnectionWordsByDevice words_by_device;
};
using FabricConnectionsBySpec = std::unordered_map<experimental::FabricConnectionsSpecName, ResolvedFabricConnection>;

// Resolve each fabric connection of `spec` on each device of `devices`, check its links, and allocate the two
// semaphores of each (node, target).
// precondition: the spec passed ValidateProgramSpec, and `devices` is in the shape of `mesh_device`.
// side-effect: adds the connection semaphores to `program_impl`, and claims their links in `link_usage`.
FabricConnectionsBySpec RegisterFabricConnections(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinateRange& devices,
    const ProgramSpec& spec,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl);

// Per-kernel resolved fabric connection bindings: one section of per-node RTA words, one block per binding in
// declaration order, starting at fabric_connection_base_rta_word.
struct FabricConnectionBindingsForKernel {
    std::vector<FabricConnectionBindingHandle> handles;
    uint32_t section_words = 0;
};

FabricConnectionBindingsForKernel ResolveFabricConnectionBindingsForKernel(
    const KernelSpec& kernel, const FabricConnectionsBySpec& connections, uint32_t fabric_connection_base_rta_word);

// ----------------------------------------------------------------------------
// Fabric muxes (fabric_mux.cpp)
// ----------------------------------------------------------------------------

// A kernel that the runtime runs on the node of a fabric mux.
struct FabricMuxKernel {
    std::string source_path;
    DataMovementConfig config;
    // The kernel's runtime args on the mux node, with the first device's router connection words.
    std::vector<uint32_t> runtime_args;
    // The router connection words within runtime_args, on each device; absent if the kernel has no router connection.
    std::optional<FabricConnectionBindingHandle> router_connection;
};

// One FabricMuxSpec resolved for the Program.
struct ResolvedFabricMux {
    uint32_t version = 1;  // 1 or 2
    uint32_t num_buffers_per_client = 0;  // the FabricMuxSpec's num_buffers_per_client
    // The size of the mux's map, which the runtime reserves in program-local L1 on the mux node.
    uint32_t map_size_bytes = 0;
    // The kernels of the mux, in the order that the runtime adds them.
    std::vector<FabricMuxKernel> kernels;
    // The number of mux client words on every node of a client kernel.
    uint32_t client_words_per_node = 0;
    // The mux client words of each node of each client kernel: the args of the node's channel.
    std::unordered_map<KernelSpecName, std::unordered_map<NodeCoord, std::vector<uint32_t>>> client_words;
};
using FabricMuxesBySpec = std::unordered_map<experimental::FabricMuxSpecName, ResolvedFabricMux>;

// Resolve each fabric mux of `spec` on each device of `devices`: its target, its link and its kernels, with one
// channel for each node of each client kernel.
// precondition: the spec passed ValidateProgramSpec, and `devices` is in the shape of `mesh_device`.
// side-effect: adds the mux and client semaphores to `program_impl`, and claims the muxes' links in `link_usage`.
FabricMuxesBySpec RegisterFabricMuxes(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinateRange& devices,
    const ProgramSpec& spec,
    const CollectedSpecData& collected,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl);

// Per-kernel resolved fabric mux bindings: one section of per-node RTA words, one block per binding in declaration
// order, starting at fabric_mux_base_rta_word.
struct FabricMuxBindingsForKernel {
    std::vector<FabricMuxBindingHandle> handles;
    uint32_t section_words = 0;
};

FabricMuxBindingsForKernel ResolveFabricMuxBindingsForKernel(
    const KernelSpec& kernel, const FabricMuxesBySpec& muxes, uint32_t fabric_mux_base_rta_word);

// Adds the kernels of each fabric mux of `spec` to `program_impl`, on the mux's node, after the Program's own kernels.
// side-effect: adds the mux kernels, and the program-local L1 of each mux's map, to `program_impl`.
void AddFabricMuxKernels(const ProgramSpec& spec, const FabricMuxesBySpec& muxes, detail::ProgramImpl& program_impl);

// ----------------------------------------------------------------------------
// Drivers (resource.cpp)
// ----------------------------------------------------------------------------

// Watcher: the nodes each DFB's and semaphore's address is reserved on, as rectangles in NoC coordinates, so kernels
// can check multicasts into them. A borrowed-memory DFB gets its backing tensor's nodes. Filled only with Watcher NoC
// sanitizing, so kernels are unchanged without it.
struct WatcherNodeRanges {
    std::unordered_map<DFBSpecName, std::vector<NodeRange>> dfbs;
    std::unordered_map<SemaphoreSpecName, std::vector<NodeRange>> semaphores;
};

// Everything kernel lowering reads that resource registration creates.
// Used by kernel lowering.
struct ProgramResources {
    std::unordered_map<TensorParamName, ResolvedTensorParameter> tensor_parameters;
    DataflowBufferHandles dfbs;
    PrefetcherPipeHandlesByKernel prefetcher_pipes;
    SemaphoreHandles semaphores;
    FabricConnectionsBySpec fabric_connections;
    FabricMuxesBySpec fabric_muxes;
    WatcherNodeRanges watcher_node_ranges;
};

// Register every resource with the Program (resource.cpp fixes the order). The Program runs on `devices` of
// `mesh_device`.
ProgramResources RegisterResources(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinateRange& devices,
    const ProgramSpec& spec,
    const CollectedSpecData& collected,
    const KernelRiscMaskMap& risc_masks,
    MetalEnvImpl& metal_env,
    detail::ProgramImpl& program_impl);

// A kernel's binding handles to the registered resources. (Tensor and scratchpad bindings also place
// words in the kernel's argument buffers, so kernel lowering resolves them with the argument layout.)
struct KernelResourceBindings {
    tt::tt_metal::DataflowBufferBindingHandleMap dfbs;
    tt::tt_metal::SemaphoreBindingHandleMap semaphores;
    std::vector<tt::tt_metal::PrefetcherPipeBindingHandle> prefetcher_pipes;
};

KernelResourceBindings ResolveKernelResourceBindings(
    const KernelSpec& kernel_spec, const CollectedSpecData& collected, const ProgramResources& resources);

}  // namespace tt::tt_metal

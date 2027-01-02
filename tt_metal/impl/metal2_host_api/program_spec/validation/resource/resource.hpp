// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>
#include <unordered_map>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "impl/metal2_host_api/program_spec/validation/validate_spec.hpp"
#include "impl/metal2_host_api/sram_arena_support.hpp"

namespace tt::tt_metal {

// ----------------------------------------------------------------------------
// Resource validation: declarations, bindings, and cross-kernel usage of every
// resource a ProgramSpec declares (DFBs, prefetcher pipes, scratchpads,
// semaphores, tensor parameters, SRAM arena parameters).
// ----------------------------------------------------------------------------
//
// Callers outside this folder use only the three phase drivers below
// (resource.cpp fixes the order of checks within each phase).

// One kernel's bindings to every resource kind.
void ValidateResourceBindings(const KernelSpec& kernel, const ValidationContext& ctx, tt::ARCH arch);

// Each resource declaration on its own.
void ValidateResourceSpecs(
    const ValidationContext& ctx,
    tt::ARCH arch,
    uint32_t l1_alignment,
    const NumBanksFromBufferType& num_banks_from_buffer_type);

// Rules that need every kernel's bindings: shared use, endpoints, aliasing, unused declarations.
void ValidateResourceUsage(const ValidationContext& ctx, tt::ARCH arch);

// ----------------------------------------------------------------------------
// These are the individual validator
// ----------------------------------------------------------------------------

// dfb.cpp
void ValidateDFBSpec(
    const DataflowBufferSpec& dfb,
    const CollectedSpecData& collected,
    uint32_t l1_alignment,
    tt::ARCH arch,
    const NumBanksFromBufferType& num_banks_from_buffer_type);
void ValidateDFBBindings(const KernelSpec& kernel, const ValidationContext& ctx);
void ValidateDFBEndpoints(const ValidationContext& ctx, tt::ARCH arch);
void ValidateDFBAliasing(const ValidationContext& ctx);
// all dfb used are validated in metadata collection step.

// prefetcher_pipe.cpp
void ValidatePrefetcherPipeParameter(const experimental::PrefetcherPipeParameter& pipe, uint32_t l1_alignment);
void ValidatePrefetcherPipeBindings(const KernelSpec& kernel);
void ValidatePrefetcherPipesUsed(const ValidationContext& ctx);
struct PrefetcherPipeRoles {
    std::unordered_map<experimental::PrefetcherPipeParamName, NodeRangeSet> pipe_receiver_set;
    std::unordered_map<experimental::PrefetcherPipeParamName, const KernelSpec*> receiver_kernel_of;
};
PrefetcherPipeRoles ValidatePrefetcherPipeRoles(const ValidationContext& ctx);
void ValidatePrefetcherPipeLanesAndRelays(
    const ValidationContext& ctx, const PrefetcherPipeRoles& roles, tt::ARCH arch);

// sram_arena.cpp
namespace experimental {
void ValidateSRAMArenaParameter(const SRAMArenaParameter& parameter);
void ValidateSRAMArenaParametersUsed(const ValidationContext& ctx);
void ValidateSRAMArenaAllocation(
    const SRAMArenaSource& source,
    const CollectedSpecData& collected,
    std::string_view resource,
    const NodeRangeSet& occupied_nodes,
    uint64_t size_per_node,
    uint32_t l1_alignment);
}  // namespace experimental

// scratchpad.cpp
void ValidateScratchpadSpec(
    const ScratchpadSpec& scratchpad, const CollectedSpecData& collected, uint32_t l1_alignment, tt::ARCH arch);
void ValidateScratchpadBindings(const KernelSpec& kernel);
void ValidateScratchpadsUsed(const ValidationContext& ctx);

// semaphore.cpp
void ValidateSemaphoreSpec(const SemaphoreSpec& sem, tt::ARCH arch);
void ValidateSemaphoreBindings(const KernelSpec& kernel, tt::ARCH arch);
void ValidateComputeSemaphores(const ValidationContext& ctx);
// no all-used requirement for semaphore
void ValidateGlobalSemaphoreBindings(const KernelSpec& kernel, tt::ARCH arch);
void ValidateGlobalSemaphoreParametersUsed(const ValidationContext& ctx);

// fabric_connection.cpp
void ValidateFabricConnectionsSpec(
    const experimental::FabricConnectionsSpec& connection, tt::ARCH arch, bool uses_flat_addressing);
void ValidateFabricConnectionBindings(const KernelSpec& kernel);
void ValidateFabricConnectionsUsed(const ValidationContext& ctx);

// socket.cpp
void ValidateSocketBindings(const KernelSpec& kernel, tt::ARCH arch);
void ValidateSocketParametersUsed(const ValidationContext& ctx);

// fabric_mux.cpp
void ValidateFabricMuxSpec(const experimental::FabricMuxSpec& mux);
void ValidateFabricMuxBindings(const KernelSpec& kernel, tt::ARCH arch);
void ValidateFabricMuxesUsed(const ValidationContext& ctx);
// No kernel, semaphore or DataflowBuffer of the Program is on a mux node, and each mux has a node of its own.
void ValidateFabricMuxNodes(const ValidationContext& ctx);

// tensor.cpp
void ValidateTensorBindings(const KernelSpec& kernel);
void ValidateTensorParametersUsed(const ValidationContext& ctx);
void ValidatePerNodeTensorPlacement(const ValidationContext& ctx);

// ----------------------------------------------------------------------------
// Shared by every resource's binding checks
// ----------------------------------------------------------------------------

template <typename KernelId>
inline void ValidateAccessorNameLength(const KernelId& kernel_id, std::string_view kind, std::string_view name) {
    TT_FATAL(
        name.size() <= MAX_ACCESSOR_NAME_LENGTH,
        "Kernel '{}' {} accessor_name '{}' is {} characters; an accessor_name must be at most {} characters",
        kernel_id,
        kind,
        name,
        name.size(),
        MAX_ACCESSOR_NAME_LENGTH);
}

}  // namespace tt::tt_metal

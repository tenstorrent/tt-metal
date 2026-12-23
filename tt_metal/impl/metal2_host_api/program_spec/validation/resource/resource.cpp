// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/metal2_host_api/program_spec/validation/resource/resource.hpp"

namespace tt::tt_metal {

void ValidateResourceBindings(const KernelSpec& kernel, const ValidationContext& ctx, tt::ARCH arch) {
    ValidateDFBBindings(kernel, ctx);
    ValidateSemaphoreBindings(kernel, arch);
    ValidateScratchpadBindings(kernel);
    ValidateTensorBindings(kernel);
    ValidateGlobalSemaphoreBindings(kernel, arch);
    ValidateFabricConnectionBindings(kernel);
    ValidateMeshSocketBindings(kernel);
    ValidateFabricMuxBindings(kernel, arch);
    ValidatePrefetcherPipeBindings(kernel);
}

void ValidateResourceSpecs(
    const ValidationContext& ctx,
    tt::ARCH arch,
    uint32_t l1_alignment,
    const NumBanksFromBufferType& num_banks_from_buffer_type) {
    const ProgramSpec& spec = ctx.spec;
    const CollectedSpecData& collected = ctx.collected;
    for (const auto& parameter : spec.advanced_options.sram_arena_parameters) {
        experimental::ValidateSRAMArenaParameter(parameter);
    }
    for (const auto& dfb : spec.dataflow_buffers) {
        ValidateDFBSpec(dfb, collected, l1_alignment, arch, num_banks_from_buffer_type);
    }
    for (const auto& scratchpad : spec.scratchpads) {
        ValidateScratchpadSpec(scratchpad, collected, l1_alignment, arch);
    }
    for (const auto& sem : spec.semaphores) {
        ValidateSemaphoreSpec(sem, arch);
    }
    for (const auto& pipe : spec.advanced_options.prefetcher_pipe_parameters) {
        ValidatePrefetcherPipeParameter(pipe, l1_alignment);
    }
    for (const auto& connection : spec.advanced_options.fabric_connections) {
        ValidateFabricConnectionsSpec(connection, arch, ctx.uses_flat_addressing);
    }
    for (const auto& mux : spec.advanced_options.fabric_muxes) {
        ValidateFabricMuxSpec(mux);
    }
}

void ValidateResourceUsage(const ValidationContext& ctx, tt::ARCH arch) {
    // Pipe credit lanes rely on the relay DFBs' PRODUCER kernels being uniform (ValidateDFBEndpoints).
    ValidateComputeSemaphores(ctx);
    ValidateDFBEndpoints(ctx, arch);
    const PrefetcherPipeRoles pipe_roles = ValidatePrefetcherPipeRoles(ctx);
    ValidatePrefetcherPipeLanesAndRelays(ctx, pipe_roles, arch);
    ValidateDFBAliasing(ctx);

    ValidateScratchpadsUsed(ctx);
    ValidateTensorParametersUsed(ctx);
    ValidatePerNodeTensorPlacement(ctx);
    ValidateGlobalSemaphoreParametersUsed(ctx);
    ValidateFabricConnectionsUsed(ctx);
    ValidateMeshSocketParametersUsed(ctx);
    ValidateFabricMuxesUsed(ctx);
    ValidateFabricMuxNodes(ctx);
    ValidatePrefetcherPipesUsed(ctx);
    experimental::ValidateSRAMArenaParametersUsed(ctx);
}

}  // namespace tt::tt_metal

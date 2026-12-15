// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "impl/metal2_host_api/helpers.hpp"
#include "impl/metal2_host_api/program_spec/validation/resource/resource.hpp"

namespace tt::tt_metal {

namespace {

// The most clients that a V1 fabric mux has: one stream register of the mux node per channel.
constexpr size_t kMaxV1FabricMuxClients = 64;

// The most clients that a V2 fabric mux has: one stream register of the mux node per channel.
constexpr size_t kMaxV2FabricMuxClients = 64;

// The number of clients of `mux`: one for each node of each kernel that binds it.
size_t NumFabricMuxClients(const ValidationContext& ctx, const experimental::FabricMuxSpec& mux) {
    size_t num_clients = 0;
    for (const KernelSpec* kernel : ctx.collected.fabric_mux_binders.at(mux.unique_id)) {
        num_clients += ctx.collected.kernel_node_set.at(kernel->unique_id).num_cores();
    }
    return num_clients;
}

// Checks that the termination master of the V1 mux `mux` is a node of a kernel that binds the mux.
void ValidateFabricMuxTerminationMaster(
    const ValidationContext& ctx,
    const experimental::FabricMuxSpec& mux,
    const experimental::FabricMuxSpecV1Config& config) {
    const auto& master = config.termination_master;
    const auto& binders = ctx.collected.fabric_mux_binders.at(mux.unique_id);
    TT_FATAL(
        std::ranges::any_of(binders, [&](const KernelSpec* kernel) { return kernel->unique_id == master.kernel; }),
        "FabricMuxSpec '{}' has termination master kernel '{}', which does not bind the mux",
        mux.unique_id,
        master.kernel);
    TT_FATAL(
        ctx.collected.kernel_node_set.at(master.kernel).contains(master.node),
        "FabricMuxSpec '{}' has termination master node {}, which is not a node of kernel '{}'",
        mux.unique_id,
        master.node.str(),
        master.kernel);
}

}  // namespace

void ValidateFabricMuxSpec(const experimental::FabricMuxSpec& mux) {
    TT_FATAL(mux.num_buffers_per_client > 0, "FabricMuxSpec '{}' has 0 buffers per client", mux.unique_id);
}

void ValidateFabricMuxBindings(const KernelSpec& kernel, tt::ARCH arch) {
    if (kernel.advanced_options.fabric_mux_bindings.empty()) {
        return;
    }
    TT_FATAL(
        !is_gen2_arch(arch),
        "Kernel '{}' binds a FabricMuxSpec, but fabric mux bindings are not supported on 2nd-gen architectures yet",
        kernel.unique_id);
    TT_FATAL(
        kernel.is_data_movement_kernel(),
        "Kernel '{}' binds a FabricMuxSpec, but only data-movement kernels can bind a FabricMuxSpec",
        kernel.unique_id);

    std::unordered_set<std::string> accessor_names;
    std::unordered_set<experimental::FabricMuxSpecName> mux_names;
    for (const auto& binding : kernel.advanced_options.fabric_mux_bindings) {
        TT_FATAL(
            mux_names.insert(binding.fabric_mux_spec_name).second,
            "Kernel '{}' binds FabricMuxSpec '{}' more than once",
            kernel.unique_id,
            binding.fabric_mux_spec_name);
        TT_FATAL(
            accessor_names.insert(binding.accessor_name).second,
            "Kernel '{}' has duplicate fabric mux accessor_name '{}'",
            kernel.unique_id,
            binding.accessor_name);
        TT_FATAL(
            IsValidCppIdentifier(binding.accessor_name),
            "Kernel '{}' fabric mux accessor_name '{}' must be a valid C++ identifier",
            kernel.unique_id,
            binding.accessor_name);
        ValidateAccessorNameLength(kernel.unique_id, "fabric mux", binding.accessor_name);
    }
}

void ValidateFabricMuxesUsed(const ValidationContext& ctx) {
    for (const auto& mux : ctx.spec.advanced_options.fabric_muxes) {
        TT_FATAL(
            ctx.collected.fabric_mux_binders.contains(mux.unique_id),
            "FabricMuxSpec '{}' is defined but not bound by any kernel",
            mux.unique_id);
        const size_t num_clients = NumFabricMuxClients(ctx, mux);
        if (std::holds_alternative<experimental::FabricMuxSpecV2Config>(mux.version_specific_config)) {
            TT_FATAL(
                num_clients <= kMaxV2FabricMuxClients,
                "FabricMuxSpec '{}' has {} clients, but a V2 fabric mux has at most {}. Each node of each kernel that "
                "binds the mux is one client",
                mux.unique_id,
                num_clients,
                kMaxV2FabricMuxClients);
        } else {
            ValidateFabricMuxTerminationMaster(
                ctx, mux, std::get<experimental::FabricMuxSpecV1Config>(mux.version_specific_config));
            TT_FATAL(
                num_clients <= kMaxV1FabricMuxClients,
                "FabricMuxSpec '{}' has {} clients, but a V1 fabric mux has at most {}. Each node of each kernel that "
                "binds the mux is one client",
                mux.unique_id,
                num_clients,
                kMaxV1FabricMuxClients);
        }
    }
}

void ValidateFabricMuxNodes(const ValidationContext& ctx) {
    std::unordered_map<NodeCoord, experimental::FabricMuxSpecName> mux_on_node;
    for (const auto& mux : ctx.spec.advanced_options.fabric_muxes) {
        const auto [other, inserted] = mux_on_node.try_emplace(mux.node, mux.unique_id);
        TT_FATAL(
            inserted,
            "FabricMuxSpecs '{}' and '{}' run on the same node {}; each fabric mux runs on a node of its own",
            other->second,
            mux.unique_id,
            mux.node.str());
        const std::string_view hint =
            "Hint: the mux server assumes exclusive access to its node, so the Program places nothing of its own there";
        for (const auto& [kernel_name, nodes] : ctx.collected.kernel_node_set) {
            TT_FATAL(
                !nodes.contains(mux.node),
                "FabricMuxSpec '{}' runs on node {}, but kernel '{}' also runs there. {}",
                mux.unique_id,
                mux.node.str(),
                kernel_name,
                hint);
        }
        for (const auto& semaphore : ctx.spec.semaphores) {
            TT_FATAL(
                !to_node_range_set(semaphore.target_nodes).contains(mux.node),
                "FabricMuxSpec '{}' runs on node {}, but semaphore '{}' is also placed there. {}",
                mux.unique_id,
                mux.node.str(),
                semaphore.unique_id,
                hint);
        }
        for (const auto& [dfb_name, placement] : ctx.collected.dfb_placements) {
            TT_FATAL(
                !placement.configuration.contains(mux.node) && !placement.allocation.contains(mux.node),
                "FabricMuxSpec '{}' runs on node {}, but DataflowBuffer '{}' is also placed there. {}",
                mux.unique_id,
                mux.node.str(),
                dfb_name,
                hint);
        }
    }
}

}  // namespace tt::tt_metal

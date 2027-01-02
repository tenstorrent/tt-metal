// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/metal2_host_api/program_spec/construction/resource/resource.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "fabric/fabric_host_utils.hpp"
#include "fabric/fabric_mux_v2_kernels.hpp"
#include "fabric/metal2_fabric_mux_config_access.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel_source.hpp"

namespace tt::tt_metal {

namespace {

using tt::tt_fabric::FabricNodeId;
using tt::tt_fabric::RoutingDirection;

constexpr const char* kFabricMuxV1KernelPath = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp";

// One client of a mux: a node of a kernel that binds it. Its channel is its index among the mux's clients.
struct FabricMuxClient {
    KernelSpecName kernel;
    NodeCoord node;
};

// The name of `mux` at the start of its error messages.
std::string MuxOwner(const experimental::FabricMuxSpec& mux) {
    return fmt::format("FabricMuxSpec '{}'", mux.unique_id);
}

// The clients of `mux`: each node of each kernel that binds it, in kernel order and then node order.
std::vector<FabricMuxClient> MuxClients(const experimental::FabricMuxSpec& mux, const CollectedSpecData& collected) {
    std::vector<FabricMuxClient> clients;
    for (const KernelSpec* kernel : collected.fabric_mux_binders.at(mux.unique_id)) {
        for (const NodeCoord& node : corerange_to_cores(collected.kernel_node_set.at(kernel->unique_id))) {
            clients.push_back(FabricMuxClient{.kernel = kernel->unique_id, .node = node});
        }
    }
    return clients;
}

// The target of `mux` on device `device_index` of `fabric_devices`, resolved there.
ResolvedFabricTarget ResolveMuxTarget(
    const FabricDevices& fabric_devices, size_t device_index, const experimental::FabricMuxSpec& mux) {
    const std::string owner = MuxOwner(mux);
    const FabricNodeId& src = fabric_devices.srcs[device_index];
    const auto own_target = mux.device_targets.find(fabric_devices.coords[device_index]);
    const experimental::FabricTarget& target = own_target != mux.device_targets.end() ? own_target->second : mux.target;
    if (const auto* direction = std::get_if<RoutingDirection>(&target)) {
        TT_FATAL(!fabric_devices.is_2d_fabric, "{} has a direction target, but the fabric is not in a 1D mode", owner);
        return ResolveDirectionTarget(*fabric_devices.control_plane, src, *direction, owner);
    }
    TT_FATAL(fabric_devices.is_2d_fabric, "{} has a peer target, but the fabric is not in a 2D mode", owner);
    return ResolvePeerTarget(*fabric_devices.control_plane, src, std::get<FabricNodeId>(target), owner);
}

// A semaphore with initial value 0 on `node`.
// side-effect: adds the semaphore to `program_impl`.
uint32_t CreateNodeSemaphore(detail::ProgramImpl& program_impl, const NodeCoord& node) {
    return program_impl.create_semaphore(CoreRangeSet(CoreRange(node, node)), 0, CoreType::WORKER);
}

// The router connection of `mux`: its words on each device, as append_fabric_connection_rt_args gives a worker:
// [router ethernet channel, teardown semaphore id, buffer index semaphore id].
// side-effect: adds the connection's two semaphores on the mux node to `program_impl`, and claims the link.
FabricConnectionWordsByDevice RegisterMuxRouterConnection(
    const FabricDevices& fabric_devices,
    const experimental::FabricMuxSpec& mux,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl) {
    const std::string owner = MuxOwner(mux);
    const uint32_t teardown_id = CreateNodeSemaphore(program_impl, mux.node);
    const uint32_t buffer_index_id = CreateNodeSemaphore(program_impl, mux.node);
    FabricConnectionWordsByDevice words_by_device;
    for (size_t device_index = 0; device_index < fabric_devices.srcs.size(); ++device_index) {
        const FabricNodeId& src = fabric_devices.srcs[device_index];
        const ResolvedFabricTarget target = ResolveMuxTarget(fabric_devices, device_index, mux);
        CheckFabricLinkExists(*fabric_devices.control_plane, src, target.direction, mux.link, mux.node, owner);
        link_usage.claim(device_index, src, target.direction, mux.link, owner);
        const auto eth_channel = tt::tt_fabric::get_worker_fabric_router_channel(
            *fabric_devices.control_plane, src, target.dst, target.direction, mux.link);
        tt::tt_fabric::record_worker_fabric_connection_for_emule(src, target.dst, mux.node, target.direction);
        words_by_device.emplace_back(
            fabric_devices.coords[device_index],
            std::unordered_map<CoreCoord, std::vector<uint32_t>>{
                {mux.node, {static_cast<uint32_t>(eth_channel), teardown_id, buffer_index_id}}});
    }
    return words_by_device;
}

// The handle of the router connection words of a mux kernel, from word `rta_word` of its runtime args.
FabricConnectionBindingHandle MuxRouterConnectionHandle(
    FabricConnectionWordsByDevice words_by_device, uint32_t rta_word) {
    return FabricConnectionBindingHandle{
        .accessor_name = "fabric_mux_router",
        .rta_word = rta_word,
        .num_targets = 1,
        .words_per_target = FabricConnectionBindingHandle::kWordsPerTarget1D,
        .words_by_device = std::move(words_by_device)};
}

// A V1 mux of `mux` with `clients`. The words of a client are, in order:
//   [mux NOC x, mux NOC y, channel id, buffers per client, channel buffer size, l1 base semaphore id,
//    channel base offset, connection info offset, connection handshake offset, flow control offset,
//    buffer index offset, local flow control semaphore id, local teardown semaphore id,
//    local buffer index semaphore id, local scratch semaphore id, termination signal offset,
//    termination master NOC x, termination master NOC y, termination count semaphore id on the master,
//    number of clients, 1 for the termination master and 0 for every other client]
// The termination master is the client that config.termination_master names.
// side-effect: adds the mux and client semaphores to `program_impl`, and claims the mux's link in `link_usage`.
ResolvedFabricMux ResolveV1Mux(
    distributed::MeshDevice& mesh_device,
    const FabricDevices& fabric_devices,
    const experimental::FabricMuxSpec& mux,
    const experimental::FabricMuxSpecV1Config& config,
    const std::vector<FabricMuxClient>& clients,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl) {
    using tt::tt_fabric::FabricMuxChannelType;
    constexpr auto kFull = FabricMuxChannelType::FULL_SIZE_CHANNEL;
    const auto num_clients = static_cast<uint8_t>(clients.size());
    tt::tt_fabric::FabricMuxConfig mux_config(
        mesh_device,
        num_clients,
        /*num_header_only_channels=*/0,
        mux.num_buffers_per_client,
        /*num_buffers_header_only_channel=*/0,
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(mesh_device),
        /*base_l1_address=*/0);

    FabricConnectionWordsByDevice router_words =
        RegisterMuxRouterConnection(fabric_devices, mux, link_usage, program_impl);
    const uint32_t l1_base_semaphore_id = CreateNodeSemaphore(program_impl, mux.node);

    ResolvedFabricMux resolved{.version = 1, .num_buffers_per_client = mux.num_buffers_per_client};
    resolved.map_size_bytes = tt::tt_fabric::detail::Metal2FabricMuxConfigAccess::place_in_caller_reserved_l1(
        mux_config, l1_base_semaphore_id);

    FabricMuxKernel kernel{
        .source_path = kFabricMuxV1KernelPath,
        .config = DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = config.noc,
            .compile_args = mux_config.get_fabric_mux_compile_time_args(),
            .opt_level = KernelBuildOptLevel::O3}};
    const auto regions_to_clear = mux_config.get_memory_regions_to_clear();
    kernel.runtime_args.push_back(static_cast<uint32_t>(regions_to_clear.size()));
    for (const auto& [address, size] : regions_to_clear) {
        kernel.runtime_args.push_back(static_cast<uint32_t>(address));
        kernel.runtime_args.push_back(static_cast<uint32_t>(size));
    }
    const auto router_rta_word = static_cast<uint32_t>(kernel.runtime_args.size());
    const std::vector<uint32_t>& first_router_words = router_words.front().second.at(mux.node);
    kernel.runtime_args.insert(kernel.runtime_args.end(), first_router_words.begin(), first_router_words.end());
    kernel.router_connection = MuxRouterConnectionHandle(std::move(router_words), router_rta_word);
    resolved.kernels.push_back(std::move(kernel));

    const CoreCoord mux_virtual = mesh_device.worker_core_from_logical_core(mux.node);
    const auto is_master = [&config](const FabricMuxClient& client) {
        return client.kernel == config.termination_master.kernel && client.node == config.termination_master.node;
    };
    const CoreCoord master_virtual = mesh_device.worker_core_from_logical_core(config.termination_master.node);
    const uint32_t termination_count_semaphore_id = CreateNodeSemaphore(program_impl, config.termination_master.node);
    for (uint8_t channel = 0; channel < num_clients; ++channel) {
        const FabricMuxClient& client = clients[channel];
        const uint32_t flow_control_id = CreateNodeSemaphore(program_impl, client.node);
        const uint32_t teardown_id = CreateNodeSemaphore(program_impl, client.node);
        const uint32_t buffer_index_id = CreateNodeSemaphore(program_impl, client.node);
        const uint32_t scratch_id = CreateNodeSemaphore(program_impl, client.node);
        resolved.client_words[client.kernel][client.node] = {
            static_cast<uint32_t>(mux_virtual.x),
            static_cast<uint32_t>(mux_virtual.y),
            channel,
            mux_config.get_num_buffers(kFull),
            static_cast<uint32_t>(mux_config.get_buffer_size_bytes(kFull)),
            mux_config.get_l1_base_semaphore_id(),
            static_cast<uint32_t>(mux_config.get_channel_base_address(kFull, channel)),
            static_cast<uint32_t>(mux_config.get_connection_info_address(kFull, channel)),
            static_cast<uint32_t>(mux_config.get_connection_handshake_address(kFull, channel)),
            static_cast<uint32_t>(mux_config.get_flow_control_address(kFull, channel)),
            static_cast<uint32_t>(mux_config.get_buffer_index_address(kFull, channel)),
            flow_control_id,
            teardown_id,
            buffer_index_id,
            scratch_id,
            static_cast<uint32_t>(mux_config.get_termination_signal_address()),
            static_cast<uint32_t>(master_virtual.x),
            static_cast<uint32_t>(master_virtual.y),
            termination_count_semaphore_id,
            num_clients,
            is_master(client) ? 1u : 0u};
    }
    resolved.client_words_per_node =
        static_cast<uint32_t>(resolved.client_words.begin()->second.begin()->second.size());
    return resolved;
}

// A V2 mux of `mux` with `clients`. The words of a client are those of
// FabricMuxV2Config::append_client_connection_rt_args.
// side-effect: adds the mux and client semaphores to `program_impl`, and claims the mux's link in `link_usage`.
ResolvedFabricMux ResolveV2Mux(
    distributed::MeshDevice& mesh_device,
    const FabricDevices& fabric_devices,
    const experimental::FabricMuxSpec& mux,
    const experimental::FabricMuxSpecV2Config& config,
    const std::vector<FabricMuxClient>& clients,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl) {
    const auto num_clients = static_cast<uint8_t>(clients.size());
    tt::tt_fabric::FabricMuxV2Config mux_config(
        mesh_device,
        num_clients,
        mux.num_buffers_per_client,
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(mesh_device),
        /*base_l1_address=*/0);

    FabricConnectionWordsByDevice router_words =
        RegisterMuxRouterConnection(fabric_devices, mux, link_usage, program_impl);
    const uint32_t l1_base_semaphore_id = CreateNodeSemaphore(program_impl, mux.node);
    const uint32_t forwarder_ready_semaphore_id = CreateNodeSemaphore(program_impl, mux.node);
    const uint32_t manager_init_done_semaphore_id = CreateNodeSemaphore(program_impl, mux.node);

    ResolvedFabricMux resolved{.version = 2, .num_buffers_per_client = mux.num_buffers_per_client};
    resolved.map_size_bytes = tt::tt_fabric::detail::Metal2FabricMuxConfigAccess::place_in_caller_reserved_l1(
        mux_config, l1_base_semaphore_id);
    const tt::tt_fabric::detail::FabricMuxV2Kernels kernels = tt::tt_fabric::detail::describe_fabric_mux_v2_kernels(
        tt::tt_fabric::detail::Metal2FabricMuxConfigAccess::get_fabric_mux_v2_named_compile_time_args(mux_config),
        forwarder_ready_semaphore_id,
        manager_init_done_semaphore_id,
        config.forwarder_noc);
    const std::unordered_map<std::string, uint32_t> named_compile_args(
        kernels.named_compile_time_args.begin(), kernels.named_compile_time_args.end());

    FabricMuxKernel forwarder{
        .source_path = kernels.kernel_source,
        .config = DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = kernels.forwarder_noc,
            .named_compile_args = named_compile_args,
            .opt_level = KernelBuildOptLevel::O3}};
    forwarder.runtime_args = router_words.front().second.at(mux.node);
    forwarder.router_connection = MuxRouterConnectionHandle(std::move(router_words), /*rta_word=*/0);
    resolved.kernels.push_back(std::move(forwarder));
    resolved.kernels.push_back(FabricMuxKernel{
        .source_path = kernels.kernel_source,
        .config = DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = kernels.manager_noc,
            .named_compile_args = named_compile_args,
            .opt_level = KernelBuildOptLevel::O3}});

    const CoreCoord mux_virtual = mesh_device.worker_core_from_logical_core(mux.node);
    for (uint8_t channel = 0; channel < num_clients; ++channel) {
        const FabricMuxClient& client = clients[channel];
        const tt::tt_fabric::FabricMuxV2Config::ClientSemaphores semaphores{
            .flow_control_sem_id = CreateNodeSemaphore(program_impl, client.node),
            .teardown_sem_id = CreateNodeSemaphore(program_impl, client.node)};
        std::vector<uint32_t>& words = resolved.client_words[client.kernel][client.node];
        mux_config.append_client_connection_rt_args(mux_virtual, channel, semaphores, words);
    }
    resolved.client_words_per_node =
        static_cast<uint32_t>(resolved.client_words.begin()->second.begin()->second.size());
    return resolved;
}

}  // namespace

FabricMuxesBySpec RegisterFabricMuxes(
    distributed::MeshDevice& mesh_device,
    const distributed::MeshCoordinateRange& devices,
    const ProgramSpec& spec,
    const CollectedSpecData& collected,
    FabricLinkUsage& link_usage,
    detail::ProgramImpl& program_impl) {
    FabricMuxesBySpec muxes;
    if (spec.advanced_options.fabric_muxes.empty()) {
        return muxes;
    }
    const FabricDevices fabric_devices = ResolveFabricDevices(mesh_device, devices, "fabric muxes");
    for (const auto& mux : spec.advanced_options.fabric_muxes) {
        const std::vector<FabricMuxClient> clients = MuxClients(mux, collected);
        muxes.emplace(
            mux.unique_id,
            std::visit(
                [&](const auto& config) {
                    if constexpr (std::is_same_v<std::decay_t<decltype(config)>, experimental::FabricMuxSpecV1Config>) {
                        return ResolveV1Mux(
                            mesh_device, fabric_devices, mux, config, clients, link_usage, program_impl);
                    } else {
                        return ResolveV2Mux(
                            mesh_device, fabric_devices, mux, config, clients, link_usage, program_impl);
                    }
                },
                mux.version_specific_config));
    }
    return muxes;
}

FabricMuxBindingsForKernel ResolveFabricMuxBindingsForKernel(
    const KernelSpec& kernel, const FabricMuxesBySpec& muxes, uint32_t fabric_mux_base_rta_word) {
    FabricMuxBindingsForKernel out;
    uint32_t rta_word = fabric_mux_base_rta_word;
    for (const auto& binding : kernel.advanced_options.fabric_mux_bindings) {
        const ResolvedFabricMux& resolved = muxes.at(binding.fabric_mux_spec_name);
        out.handles.push_back(FabricMuxBindingHandle{
            .accessor_name = binding.accessor_name,
            .version = resolved.version,
            .rta_word = rta_word,
            .num_words = resolved.client_words_per_node,
            .num_buffers_per_client = resolved.num_buffers_per_client,
            .words_by_node = resolved.client_words.at(kernel.unique_id),
        });
        rta_word += resolved.client_words_per_node;
    }
    out.section_words = rta_word - fabric_mux_base_rta_word;
    return out;
}

void AddFabricMuxKernels(const ProgramSpec& spec, const FabricMuxesBySpec& muxes, detail::ProgramImpl& program_impl) {
    const ContextId context_id = program_impl.get_context_id();
    const auto fabric_defines = MetalContext::instance(context_id).get_control_plane().get_fabric_kernel_defines();
    for (const auto& mux : spec.advanced_options.fabric_muxes) {
        const ResolvedFabricMux& resolved = muxes.at(mux.unique_id);
        const CoreRangeSet mux_node(CoreRange(mux.node, mux.node));
        for (const FabricMuxKernel& mux_kernel : resolved.kernels) {
            auto kernel = std::make_shared<DataMovementKernel>(
                context_id, KernelSource::from_path(context_id, mux_kernel.source_path), mux_node, mux_kernel.config);
            if (!fabric_defines.empty()) {
                kernel->add_defines(fabric_defines);
            }
            if (!mux_kernel.runtime_args.empty()) {
                kernel->set_runtime_args(mux.node, mux_kernel.runtime_args);
            }
            if (mux_kernel.router_connection.has_value()) {
                kernel->set_fabric_connection_binding_handles({*mux_kernel.router_connection});
            }
            // The map's address goes into the kernel's first common runtime arg when the Program allocates its
            // program-local L1; the kernels of one mux share the map.
            const std::vector<uint32_t> unallocated_map_address = {0};
            kernel->set_common_runtime_args(unallocated_map_address);
            kernel->set_scratchpad_binding_handles({ScratchpadBindingHandle{
                .accessor_name = "fabric_mux_map",
                .size_bytes = resolved.map_size_bytes,
                .addr_crta_word = 0,
                .shared_allocation_identifier = mux.unique_id,
                .placement = mux_node}});
            program_impl.add_kernel(kernel, HalProgrammableCoreType::TENSIX);
        }
    }
}

}  // namespace tt::tt_metal

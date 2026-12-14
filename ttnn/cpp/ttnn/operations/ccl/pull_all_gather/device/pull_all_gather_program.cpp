// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// tt-metalium only (no ttnn headers): also compiled into test_saturn_router_sim, which drives the mocked-module gather.

#include "pull_all_gather_program.hpp"

#include <algorithm>
#include <bit>
#include <filesystem>
#include <functional>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt_stl/assert.hpp>

#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/hw/inc/hostdev/saturn_packet_header.hpp"

namespace ttnn::operations::ccl::pull_all_gather {

namespace m2 = tt::tt_metal;
using tt::tt_fabric::Topology;
using namespace tt::tt_fabric::saturn;

namespace {

constexpr const char* kProducerSource = "ttnn/cpp/ttnn/operations/ccl/pull_all_gather/device/kernels/producer.cpp";
constexpr const char* kSenderSource = "ttnn/cpp/ttnn/operations/ccl/pull_all_gather/device/kernels/sender.cpp";

// How many request sets: one per packet state the sender keeps live -- the payload multicast and the completion
// atomic. Two NocSendTypes, two sticky headers; set-state for one would clobber the other.
constexpr uint32_t kNumRequestSets = 2;

// A forwarding route block: h[0..3] + port + dst_dev_id + dst_mesh_id.
constexpr uint32_t kForwardingRouteWords = 7;

uint32_t max_routes(Topology topology) {
    switch (topology) {
        case Topology::AllToAll: return tt::tt_fabric::fabric_max_routes<Topology::AllToAll>;
        case Topology::Mesh: return tt::tt_fabric::fabric_max_routes<Topology::Mesh>;
        case Topology::Torus: return tt::tt_fabric::fabric_max_routes<Topology::Torus>;
        case Topology::NeighborExchange:
        case Topology::Linear:
        case Topology::Ring: return tt::tt_fabric::fabric_max_routes<Topology::Linear>;
        default: TT_THROW("pull_all_gather: unsupported topology {}", static_cast<uint32_t>(topology));
    }
}

// sizeof(FabricPullRequestSet<header, max_routes>). AllToAll carries the 64 B Saturn header; the forwarding topologies
// carry PACKET_HEADER_TYPE, a kernel-side define, so only its size is known here.
uint32_t request_set_bytes(Topology topology) {
    const uint32_t header_bytes = topology == Topology::AllToAll
                                      ? static_cast<uint32_t>(sizeof(tt::tt_fabric::SaturnPacketHeader))
                                      : static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_packet_header_size_bytes());
    return tt::tt_fabric::fabric_pull_request_set_bytes(header_bytes, max_routes(topology));
}

std::string named(const char* base, const GatherNode& node) { return std::string(base) + node.tag; }

}  // namespace

ChunkGeometry make_chunk_geometry(
    const tt::tt_metal::TensorSpec& input, const tt::tt_metal::TensorSpec& output, size_t max_payload_bytes) {
    ChunkGeometry g{};
    const auto& tile = input.tile();
    const uint32_t tile_h = tile.get_height();
    const uint32_t tile_w = tile.get_width();
    g.tile_bytes = static_cast<uint32_t>(input.compute_page_size_bytes());

    const auto& shape = input.logical_shape();
    const uint32_t rows = shape[-2];  // M, the gather dim
    const uint32_t cols = shape[-1];  // N
    TT_FATAL(rows % tile_h == 0 && cols % tile_w == 0, "Shape must be tile aligned");
    const uint32_t tile_cols = cols / tile_w;
    g.tiles_per_device = (rows / tile_h) * tile_cols;

    // Both height sharded, so each shard is one contiguous byte range. Only the output's shard has to divide the
    // block; the input's last shard per block may be ragged.
    TT_FATAL(
        input.memory_config().nd_shard_spec().has_value() && output.memory_config().nd_shard_spec().has_value(),
        "Input and output must be ND sharded");
    const auto& in_shard_shape = input.memory_config().nd_shard_spec()->shard_shape;
    const auto& out_shard_shape = output.memory_config().nd_shard_spec()->shard_shape;
    g.in_shard_tiles = (in_shard_shape[-2] / tile_h) * tile_cols;
    g.out_shard_tiles = (out_shard_shape[-2] / tile_h) * tile_cols;
    g.in_shard_bytes = g.in_shard_tiles * g.tile_bytes;
    g.out_shard_bytes = g.out_shard_tiles * g.tile_bytes;
    g.block_bytes = g.tiles_per_device * g.tile_bytes;
    TT_FATAL(g.block_bytes % g.out_shard_bytes == 0, "A device block must be a whole number of output shards");

    // Entry = the largest chunk the rule can produce. Nothing is tile quantised.
    g.bytes_per_dma_txn =
        static_cast<uint32_t>(std::min<size_t>(max_payload_bytes, std::min(g.in_shard_bytes, g.out_shard_bytes)));

    // The same walk both kernels run, to get the chunk count.
    auto txn_bytes_at = [&](uint32_t cursor) {
        const uint32_t in_end = std::min((cursor / g.in_shard_bytes + 1) * g.in_shard_bytes, g.block_bytes);
        const uint32_t out_left = g.out_shard_bytes - (cursor % g.out_shard_bytes);
        return std::min(g.bytes_per_dma_txn, std::min(in_end - cursor, out_left));
    };
    for (uint32_t cursor = 0; cursor < g.block_bytes; cursor += txn_bytes_at(cursor)) {
        ++g.txns_per_device;
    }
    return g;
}

uint32_t route_arg_words(Topology topology) {
    // A peer topology's route is the mask plus the sender's own node id; a forwarding topology's block is num_routes
    // plus the fixed max_routes route blocks, so the vararg count does not vary per device.
    return topology == Topology::AllToAll ? 2u : 1u + max_routes(topology) * kForwardingRouteWords;
}

std::vector<uint32_t> peer_route_args(uint32_t peer_mask, uint32_t self_node) {
    TT_FATAL(self_node < 32, "Peer mask holds 32 nodes; node {} does not fit", self_node);
    TT_FATAL((peer_mask & (1u << self_node)) == 0, "The peer mask must not name the sender's own node");
    return {peer_mask, self_node};
}

std::vector<uint32_t> sender_runtime_args(const GatherConfig& config, const GatherNode& node) {
    //   device_idx, num_peers | route block | sem addr, x, y | AllToAll: done addr
    TT_FATAL(
        node.route_args.size() == route_arg_words(config.topology),
        "Route block is {} words, the sender reads {}",
        node.route_args.size(),
        route_arg_words(config.topology));
    std::vector<uint32_t> args = {node.device_idx, node.num_peers};
    args.insert(args.end(), node.route_args.begin(), node.route_args.end());
    args.insert(
        args.end(),
        {node.barrier_sem_addr, static_cast<uint32_t>(node.barrier_noc.x), static_cast<uint32_t>(node.barrier_noc.y)});
    if (config.topology == Topology::AllToAll) {
        args.push_back(node.done_addr);
    }
    return args;
}

m2::KernelSpecName sender_kernel_name(const GatherNode& node) {
    return m2::KernelSpecName{named("pull_all_gather_sender", node)};
}

m2::TensorParamName input_param_name(const GatherNode& node) {
    return m2::TensorParamName{named("input_tensor", node)};
}

m2::TensorParamName output_param_name(const GatherNode& node) {
    return m2::TensorParamName{named("output_tensor", node)};
}

void add_gather_node(
    m2::ProgramSpec& spec, m2::ProgramRunArgs& run_args, const GatherConfig& config, const GatherNode& node) {
    TT_FATAL(node.input != nullptr && node.output != nullptr, "Gather node needs an input and an output tensor");
    TT_FATAL(config.dfb_depth % config.num_producers == 0, "STRIDED producers must divide the DFB ring");
    TT_FATAL(node.barrier_sem_addr % 16 == 0, "NoC atomics only hit word 0 of a 16 B block");
    const ChunkGeometry& g = config.geometry;
    const bool all_to_all = config.topology == Topology::AllToAll;
    TT_FATAL(
        !all_to_all || node.done_addr != 0,
        "AllToAll: the sender needs a done word for the host to poll before it raises router teardown");

    const m2::DFBSpecName payload_dfb{named("payload", node)};
    const m2::KernelSpecName producer_name{named("pull_all_gather_producer", node)};
    const m2::KernelSpecName sender_name = sender_kernel_name(node);
    const m2::TensorParamName input_param = input_param_name(node);
    const m2::TensorParamName output_param = output_param_name(node);
    const m2::ScratchpadSpecName requests{named("fabric_requests", node)};

    m2::KernelSpec producer{
        .unique_id = producer_name,
        .source = std::filesystem::path(kProducerSource),
        .num_threads = config.num_producers,
        // Explicit credits (reserve_back / push_back) for every chunk; see producer.cpp.
        .hw_config =
            m2::DataMovementHardwareConfig{
                .config_2xx =
                    m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for = {payload_dfb}}},
    };
    producer.dfb_bindings = {m2::ProducerOf(payload_dfb, "payload")};
    producer.tensor_bindings = {{.tensor_parameter_name = input_param, .accessor_name = "input_tensor"}};
    // No per-producer count: each thread walks the whole chunk sequence and acts on the entries it owns.
    producer.compile_time_args = {
        {"txns_per_device", g.txns_per_device},
        {"num_producers", config.num_producers},
        {"bytes_per_dma_txn", g.bytes_per_dma_txn},
        {"in_shard_bytes", g.in_shard_bytes},
        {"in_shard_tiles", g.in_shard_tiles},
        {"out_shard_bytes", g.out_shard_bytes},
        {"block_bytes", g.block_bytes},
    };

    m2::KernelSpec sender{
        .unique_id = sender_name,
        .source = std::filesystem::path(kSenderSource),
        .num_threads = 1,
        .hw_config =
            m2::DataMovementHardwareConfig{
                .config_2xx =
                    m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for = {payload_dfb}}},
    };
    sender.dfb_bindings = {m2::ConsumerOf(payload_dfb, "payload")};
    // Request slots only. The transaction-counter bank is reserved L1, so it has no scratchpad.
    sender.scratchpad_bindings = {{.scratchpad_spec_name = requests, .accessor_name = "fabric_requests"}};
    sender.tensor_bindings = {{.tensor_parameter_name = output_param, .accessor_name = "output_tensor"}};
    sender.compile_time_args = {
        {"txns_per_device", g.txns_per_device},
        {"bytes_per_dma_txn", g.bytes_per_dma_txn},
        {"in_shard_bytes", g.in_shard_bytes},
        {"out_shard_bytes", g.out_shard_bytes},
        {"out_shard_tiles", g.out_shard_tiles},
        {"block_bytes", g.block_bytes},
        {"tiles_per_device", g.tiles_per_device},
    };
    // The kernels' route shape, request-set type and arg layout are compile time.
    sender.compiler_options.defines["PULL_ALL_GATHER_TOPOLOGY"] =
        std::to_string(static_cast<uint32_t>(config.topology));
    if (all_to_all) {
        // R14: Fabric publishes through the Saturn dedicated-queue sender.
        for (const auto& [k, v] : saturn_worker_defines()) {
            sender.compiler_options.defines[k] = v;
        }
    }
    const std::vector<uint32_t> sender_args = sender_runtime_args(config, node);
    sender.advanced_options.num_runtime_varargs = static_cast<uint32_t>(sender_args.size());

    spec.kernels.push_back(std::move(producer));
    spec.kernels.push_back(std::move(sender));
    spec.dataflow_buffers.push_back({
        .unique_id = payload_dfb,
        .entry_size = g.bytes_per_dma_txn,  // a DMA transfer, not a tensor page
        .num_entries = config.dfb_depth,
        .data_format_metadata = tt::tt_metal::datatype_to_dataformat_converter(node.input->tensor_spec().data_type()),
    });
    spec.scratchpads.push_back({
        .unique_id = requests,
        .size_per_node = kNumRequestSets * request_set_bytes(config.topology),
    });
    spec.tensor_parameters.push_back({.unique_id = input_param, .spec = node.input->tensor_spec()});
    spec.tensor_parameters.push_back({.unique_id = output_param, .spec = node.output->tensor_spec()});
    spec.work_units.push_back(m2::WorkUnitSpec{
        .name = named("pull_all_gather_worker", node),
        .kernels = {producer_name, sender_name},
        .target_nodes = node.worker,
    });

    m2::KernelRunArgs sender_run{.kernel = sender_name};
    sender_run.advanced_options.runtime_varargs[node.worker] = sender_args;
    run_args.kernel_run_args.push_back(std::move(sender_run));
    run_args.tensor_args.insert({input_param, std::cref(*node.input)});
    run_args.tensor_args.insert({output_param, std::cref(*node.output)});
}

SaturnRouterBuildResult build_gather_router(tt::tt_metal::IDevice* device, MockModuleAxis axis, uint32_t num_modules) {
    SaturnRouterBuildResult router = build_saturn_router(device, axis, num_modules, /*common_queue_enabled=*/false);
    // Every replica sits at the same address on the same module-relative cores, so one multicast NoC address must
    // name the same core in every destination module.
    for (uint32_t m = 0; m < num_modules; m++) {
        set_saturn_mock_options(device, router, m, SaturnMockOptions{.module_relative_cores = true});
    }
    return router;
}

void add_gather_router(m2::ProgramSpec& spec, m2::ProgramRunArgs& run_args, const SaturnRouterBuildResult& router) {
    spec.kernels.insert(spec.kernels.end(), router.kernels.begin(), router.kernels.end());
    spec.work_units.insert(spec.work_units.end(), router.work_units.begin(), router.work_units.end());
    run_args.kernel_run_args.insert(run_args.kernel_run_args.end(), router.run_args.begin(), router.run_args.end());
}

GatherNode saturn_module_node(
    const SaturnRouterBuildResult& router,
    uint32_t module,
    const tt::tt_metal::MeshTensor& input,
    const tt::tt_metal::MeshTensor& output,
    uint32_t barrier_sem_addr,
    uint32_t done_addr) {
    const uint32_t num_modules = static_cast<uint32_t>(router.modules.size());
    TT_FATAL(module < num_modules, "Module {} of {}", module, num_modules);
    const SaturnModuleDe& de = router.modules[module];
    TT_FATAL(!de.workers.empty(), "Module {} has no worker core", module);
    // Node id = module index (the router's NodeRouteTable); every other module is a peer.
    const uint32_t all_modules = (num_modules == 32) ? ~0u : ((1u << num_modules) - 1u);
    return GatherNode{
        .tag = "_m" + std::to_string(module),
        .worker = de.workers[0].logical,
        .input = &input,
        .output = &output,
        .device_idx = module,
        .num_peers = num_modules - 1,
        .route_args = peer_route_args(all_modules & ~(1u << module), module),
        .barrier_sem_addr = barrier_sem_addr,
        .barrier_noc = de.workers[0].noc,
        .done_addr = done_addr,
    };
}

tt::tt_metal::Program make_saturn_mock_gather_program(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const SaturnRouterBuildResult& router,
    const GatherConfig& config,
    std::span<const tt::tt_metal::MeshTensor* const> inputs,
    std::span<const tt::tt_metal::MeshTensor* const> outputs,
    uint32_t barrier_sem_addr,
    uint32_t done_addr) {
    TT_FATAL(config.topology == Topology::AllToAll, "The Saturn mock gather is an AllToAll gather");
    const size_t num_modules = router.modules.size();
    TT_FATAL(
        inputs.size() == num_modules && outputs.size() == num_modules,
        "One input and one output per module ({}), got {} and {}",
        num_modules,
        inputs.size(),
        outputs.size());
    for (size_t m = 1; m < num_modules; m++) {
        TT_FATAL(
            outputs[m]->address() == outputs[0]->address(),
            "Module {}'s replica is at {:#x}, module 0's at {:#x}: a multicast address must name the same bytes in "
            "every module",
            m,
            outputs[m]->address(),
            outputs[0]->address());
    }

    m2::ProgramSpec spec{.name = "pull_all_gather_saturn_mock"};
    m2::ProgramRunArgs run_args;
    add_gather_router(spec, run_args, router);
    for (uint32_t m = 0; m < num_modules; m++) {
        add_gather_node(
            spec,
            run_args,
            config,
            saturn_module_node(router, m, *inputs[m], *outputs[m], barrier_sem_addr, done_addr));
    }
    tt::tt_metal::Program program(mesh_device, spec);
    program.set_program_run_args(run_args);
    return program;
}

std::vector<std::pair<tt::tt_metal::CoreCoord, uint32_t>> saturn_gather_done_words(
    const SaturnRouterBuildResult& router, uint32_t done_addr) {
    std::vector<std::pair<tt::tt_metal::CoreCoord, uint32_t>> out;
    for (const SaturnModuleDe& de : router.modules) {
        TT_FATAL(!de.workers.empty(), "Saturn module has no worker core");
        out.emplace_back(de.workers[0].logical, done_addr);
    }
    return out;
}

}  // namespace ttnn::operations::ccl::pull_all_gather

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The pull all-gather's program, built from tt-metalium pieces only so it is shared by the ttnn factory
// (PullAllGatherFactory, one program per mesh device) and by the Yukon TT-sim test, where every participant is a
// mocked module of one chip and all of them share one program.
//
// A participant ("gather node") is one producer/sender work unit on one worker core: the producers fill the payload
// DFB from the participant's input block, the sender multicasts each entry to every peer's output replica (and to its
// own, include_self), then a completion atomic, then waits on the barrier. With Topology::AllToAll the sender
// publishes to the Yukon router (owner decision R14), which this program also runs: build_gather_router() is the
// factory's router step. Router teardown is host-issued only: each AllToAll sender sets its done word once all its
// requests are credited, and the host, after seeing every participant's done word, calls raise_yukon_router_teardown().

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/metal2_host_api/program.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_run_args.hpp>
#include <tt-metalium/experimental/metal2_host_api/program_spec.hpp>
#include <tt-metalium/experimental/tensor/mesh_tensor.hpp>

#include "tt_metal/fabric/yukon/yukon_router_builder.hpp"

namespace tt::tt_metal {
class IDevice;
namespace distributed {
class MeshDevice;
}
}  // namespace tt::tt_metal

namespace ttnn::operations::ccl::pull_all_gather {

// The chunk walk both kernels run, derived from the two tensor specs. A chunk is
// min(payload cap, rest of the input shard, rest of the output shard).
struct ChunkGeometry {
    uint32_t tile_bytes = 0;
    uint32_t tiles_per_device = 0;
    uint32_t in_shard_tiles = 0;
    uint32_t out_shard_tiles = 0;
    uint32_t in_shard_bytes = 0;
    uint32_t out_shard_bytes = 0;
    uint32_t block_bytes = 0;
    uint32_t bytes_per_dma_txn = 0;  // DFB entry: the largest chunk the walk produces
    uint32_t txns_per_device = 0;
};

ChunkGeometry make_chunk_geometry(
    const tt::tt_metal::TensorSpec& input, const tt::tt_metal::TensorSpec& output, size_t max_payload_bytes);

struct GatherConfig {
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear;
    ChunkGeometry geometry;
    uint32_t num_producers = 4;
    uint32_t dfb_depth = 8;
};

// One participant: a mesh device, or a mocked Yukon module of one chip.
struct GatherNode {
    std::string tag;                         // keeps spec names unique when participants share one program
    tt::tt_metal::CoreCoord worker;          // logical core running the producers and the sender
    const tt::tt_metal::MeshTensor* input;   // this participant's block
    const tt::tt_metal::MeshTensor* output;  // this participant's replica; the same layout on every participant
    uint32_t device_idx = 0;                 // block index in the output
    uint32_t num_peers = 0;                  // barrier fan-in minus self
    std::vector<uint32_t> route_args;        // forwarding_route_args() / peer_route_args()
    uint32_t barrier_sem_addr = 0;           // 16 B aligned (NoC atomic target)
    tt::tt_metal::CoreCoord barrier_noc;     // this participant's barrier core (NoC coordinates)
    // AllToAll only: L1 word on `worker` (16 B aligned, 0 before the run) that the sender sets to 1 once every request
    // it published has been credited. The host polls it on every participant before it raises router teardown.
    uint32_t done_addr = 0;
};

// Route block words in the sender's runtime args.
uint32_t route_arg_words(tt::tt_fabric::Topology topology);

// AllToAll: the peer mask (bit i = fabric node i, own bit clear) and this node's id, which the worker API strips.
std::vector<uint32_t> peer_route_args(uint32_t peer_mask, uint32_t self_node);

// The sender's runtime varargs for `node`, in kernel order.
std::vector<uint32_t> sender_runtime_args(const GatherConfig& config, const GatherNode& node);

// The sender's kernel spec name for `node` (the override path re-binds its args).
tt::tt_metal::experimental::KernelSpecName sender_kernel_name(const GatherNode& node);

// Tensor parameter names for `node` (the override path re-binds the tensors).
tt::tt_metal::experimental::TensorParamName input_param_name(const GatherNode& node);
tt::tt_metal::experimental::TensorParamName output_param_name(const GatherNode& node);

// Adds one participant's work unit, DFB, request scratchpad and tensor parameters to `spec`, and its run args.
void add_gather_node(
    tt::tt_metal::experimental::ProgramSpec& spec,
    tt::tt_metal::experimental::ProgramRunArgs& run_args,
    const GatherConfig& config,
    const GatherNode& node);

// AllToAll: builds the Yukon router and mock DMA of `num_modules` mocked modules on `device` (writes their L1 state)
// with module-relative cores on, so one multicast NoC address names the same core in every module.
tt::tt_fabric::yukon::YukonRouterBuildResult build_gather_router(
    tt::tt_metal::IDevice* device, tt::tt_fabric::yukon::MockModuleAxis axis, uint32_t num_modules);

// Adds the router build's kernels, work units and run args to `spec` / `run_args`.
void add_gather_router(
    tt::tt_metal::experimental::ProgramSpec& spec,
    tt::tt_metal::experimental::ProgramRunArgs& run_args,
    const tt::tt_fabric::yukon::YukonRouterBuildResult& router);

// The gather node of mocked module `module`: node id = module index, worker = the module's first worker core,
// barrier and done word on that core, peers = every other module.
GatherNode yukon_module_node(
    const tt::tt_fabric::yukon::YukonRouterBuildResult& router,
    uint32_t module,
    const tt::tt_metal::MeshTensor& input,
    const tt::tt_metal::MeshTensor& output,
    uint32_t barrier_sem_addr,
    uint32_t done_addr);

// AllToAll on TT-sim: every participant is a mocked module of one chip, so the whole gather is one program: the
// router build plus one gather node per module. inputs[m] / outputs[m] belong to module m; every output must sit at
// the same L1 address on its module's cores. The program never completes on its own: the router runs until the host
// raises its teardown. Enqueue it non-blocking, poll yukon_gather_done_words() until every word reads 1, then call
// raise_yukon_router_teardown(device, router) and wait for the program.
tt::tt_metal::Program make_yukon_mock_gather_program(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const tt::tt_fabric::yukon::YukonRouterBuildResult& router,
    const GatherConfig& config,
    std::span<const tt::tt_metal::MeshTensor* const> inputs,
    std::span<const tt::tt_metal::MeshTensor* const> outputs,
    uint32_t barrier_sem_addr,
    uint32_t done_addr);

// The done words of make_yukon_mock_gather_program's participants: (worker core, L1 address) per module. Each reads
// 1 once that module's sender is done; clear them to 0 before the run.
std::vector<std::pair<tt::tt_metal::CoreCoord, uint32_t>> yukon_gather_done_words(
    const tt::tt_fabric::yukon::YukonRouterBuildResult& router, uint32_t done_addr);

}  // namespace ttnn::operations::ccl::pull_all_gather

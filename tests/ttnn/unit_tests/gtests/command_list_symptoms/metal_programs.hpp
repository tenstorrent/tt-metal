// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The hand-written Metal programs the tests record. Record side only: tt-metalium and the Metal test helpers.

#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

namespace command_list_symptoms {

// The simplest program: output = abs(input), a tile at a time on node (0, 0). Its TensorParameters are "input_tensor" and
// "output_tensor".
tt::tt_metal::distributed::MeshWorkload make_abs_workload(
    tt::tt_metal::distributed::MeshDevice& device,
    const std::string& name,
    const tt::tt_metal::MeshTensor& input,
    const tt::tt_metal::MeshTensor& output);

// The program the tests record: dst = abs(src), or dst = src + weights, over bfloat16 tile tensors of one spec.
// On every node a reader feeds a compute kernel, which feeds a writer. Its TensorParameters are "src", "dst" and
// "weights".
struct Stage {
    // Node (i, 0) takes the next tiles_per_node[i] tiles of the tensors: its start and count are per-node runtime
    // arguments of all three kernels.
    std::vector<uint32_t> tiles_per_node;
    // Each node reads its tiles last to first, so dst holds them in reverse order. Run in place, on src == dst, this
    // gives a wrong result.
    bool reversed = false;
    // dst = src + weights instead of abs(src).
    bool add_weights = false;
    // The DFBs borrow the tensors' own L1 shards, the way sharded TTNN ops are built, instead of copying through
    // TensorAccessors. Node (i, 0) must hold shard i, of tiles_per_node[i] tiles.
    bool borrowed = false;
    // Compiled into the reader, so stages with different salts are different binaries.
    uint32_t salt = 0;
};

struct StageTensors {
    StageTensors(
        const tt::tt_metal::MeshTensor& input_tensor,
        const tt::tt_metal::MeshTensor& output_tensor,
        const tt::tt_metal::MeshTensor* weights_tensor = nullptr) :
        input(input_tensor), output(output_tensor), weights(weights_tensor) {}

    const tt::tt_metal::MeshTensor& input;
    const tt::tt_metal::MeshTensor& output;
    // Set exactly when the stage adds weights.
    const tt::tt_metal::MeshTensor* weights;
};

tt::tt_metal::ProgramRunArgs stage_run_args(const Stage& stage, const StageTensors& tensors);

tt::tt_metal::distributed::MeshWorkload make_stage_workload(
    tt::tt_metal::distributed::MeshDevice& device,
    const std::string& name,
    const Stage& stage,
    const StageTensors& tensors);

}  // namespace command_list_symptoms

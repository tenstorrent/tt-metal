// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

#include <tuple>
#include <vector>

namespace ttnn::experimental::prim {

// Whether every core computes at most one M block, so the output buffer holds only one row. Keyed in the program hash.
inline bool agmm_single_m_block(uint32_t M_tiles, uint32_t M_block_tiles, uint32_t in0_parallel_axis_cores) {
    return M_block_tiles > 0 && in0_parallel_axis_cores > 0 &&
           (M_tiles + in0_parallel_axis_cores - 1) / in0_parallel_axis_cores <= M_block_tiles;
}

// Block and subblock sizes the factory picks when no config is given: (M, K, N block tiles, subblock_h, subblock_w).
std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t> default_block_sizes(
    uint32_t M, uint32_t K, uint32_t N, bool fp32_dest_acc_en);

// swiglu_last_chunk's grouped N split: group A = the chunks before the last, group B = the SwiGLU (last) chunk. Each of
// the in1_parallel_axis_cores N cores gets a_per_core tiles of A and b_per_core of B. Checks the layout the kernels
// need; validation and the factory share it.
struct AgmmGroupedNSplit {
    uint32_t a_tiles = 0;
    uint32_t a_per_core = 0;
    uint32_t b_per_core = 0;
};
AgmmGroupedNSplit agmm_grouped_n_split(
    const std::vector<uint32_t>& chunk_sizes,
    bool transpose_core_grid,
    bool fabric_2d,
    bool mcast,
    bool linear,
    uint32_t M_tiles,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t in0_parallel_axis_cores,
    uint32_t in1_parallel_axis_cores);

// The mesh workload: one program per block of devices whose programs differ only in the rank, the routes (per-device
// run args) and the muxes' targets: a whole ring, or each end and the middle of a line. A cache hit re-applies the
// call's tensors, semaphores, row count and ternary scalar, which are the same on every device.
struct AllGatherMinimalMatmulAsyncProgramFactory {
    static constexpr bool uses_per_device_run_args = true;
    static constexpr bool fixed_per_device_run_args = true;

    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const AllGatherMinimalMatmulAsyncParams& operation_attributes,
        const AllGatherMinimalMatmulAsyncInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const AllGatherMinimalMatmulAsyncParams& operation_attributes,
        const AllGatherMinimalMatmulAsyncInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim

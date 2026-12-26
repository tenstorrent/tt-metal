// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "strided_all_gather_async_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"

namespace ttnn::experimental::prim {

// One program per coordinate: the ring index and the fabric neighbours differ per device.
struct StridedAllGatherAsyncProgramFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const StridedAllGatherAsyncParams& operation_attributes,
        const StridedAllGatherAsyncInputs& tensor_args,
        Tensor& output_tensor,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // StridedAllGatherAsync::compute_program_hash leaves the caller's GlobalSemaphores out of the key: every cache hit
    // rebinds them and the tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const StridedAllGatherAsyncParams& operation_attributes,
        const StridedAllGatherAsyncInputs& tensor_args,
        Tensor& output_tensor,
        const ttnn::MeshCoordinateRange& range);
};

// Shared by StridedAllGatherAsyncProgramFactory and strided_all_gather_async_minimal_default_helper.
namespace detail {

inline constexpr uint32_t kStridedAllGatherDirectionsPerLink = 2;
inline constexpr uint32_t kStridedAllGatherMuxCoresPerDirection = 1;

// Workers per direction per link: the caller's count, or a default for the data size and the available cores.
uint32_t strided_all_gather_num_workers_per_direction(
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    uint32_t output_data_size_bytes,
    uint32_t num_links,
    uint32_t ring_size,
    std::optional<uint32_t> num_workers_per_direction_opt);

// Per device, the widths in tiles of the chunks its slice is cut into at the matmul's K-block boundaries.
std::vector<std::vector<uint32_t>> strided_all_gather_device_chunk_widths(
    uint32_t input_tensor_Wt, uint32_t output_tensor_Wt, uint32_t mm_block_wt, uint32_t ring_size);

}  // namespace detail

// Serves the fused strided_all_gather_minimal_matmul_async.
// Appends the strided all-gather kernels, CBs and semaphores to `desc`, which may already hold a parent
// op's entries (the fused matmul). The first appended kernel lands at desc.kernels.size() on entry.
void strided_all_gather_async_minimal_default_helper(
    tt::tt_metal::ProgramDescriptor& desc,
    const Tensor& input_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    Tensor& output_tensor,
    uint32_t dim,
    uint32_t num_links,
    uint32_t ring_size,
    uint32_t ring_index,
    ttnn::ccl::Topology topology,
    const std::vector<GlobalSemaphore>& semaphore,
    std::optional<ttnn::experimental::ccl::StridedAllGatherFusedOpSignaler>& fused_op_signaler,
    bool read_local_slice_from_input,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    std::optional<uint32_t> mm_cores_y,
    std::optional<uint32_t> mm_block_ht,
    std::optional<uint32_t> mm_block_wt,
    CoreCoord core_grid_offset = CoreCoord(0, 0),
    MMSignalAggregatorMode mm_signal_aggregator_mode = MMSignalAggregatorMode::Auto,
    bool transposed_input = false);

// Cache-hit patch for a program built by strided_all_gather_async_minimal_default_helper starting at
// `first_kernel_index`: rewrites the input/output addresses and every caller-supplied semaphore address
// (out-ready semaphores, and on a fused program the per-worker aggregator semaphores).
void strided_all_gather_async_patch_runtime_args(
    tt::tt_metal::Program& program,
    uint32_t first_kernel_index,
    const StridedAllGatherAsyncParams& attributes,
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    bool fused);

}  // namespace ttnn::experimental::prim

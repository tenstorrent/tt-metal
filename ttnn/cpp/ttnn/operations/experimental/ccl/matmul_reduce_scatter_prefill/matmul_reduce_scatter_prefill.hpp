// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

// k_block constrains only the local matmul. deterministic fixes the entire plan for a given
// shape, mesh, placement and headroom, including super-blocks, chunking and ring reduction order.
struct MatmulReduceScatterPrefillProgramConfig {
    std::optional<uint32_t> k_block = std::nullopt;  // positive divisor of the local K tile count
    bool deterministic = false;  // reject a plan that no longer fits instead of adapting it to live L1
};

// Fused multi-device matmul + reduce-scatter (SUM) over one mesh axis: every device holds a K-slice A[g] (..., M, K)
// and W[g] (K, N); the output is the sum over the group, scattered along scatter_dim.
//
//   input_tensor           A, rank 2-4 with leading dims 1, bfloat16 / bfloat8_b, TILE, DRAM or L1 interleaved
//   weight                 W (K, N), bfloat16 / bfloat8_b / bfloat4_b, TILE, DRAM or L1 interleaved
//   cluster_axis           mesh axis of the group (0 or 1)
//   scatter_dim            -1 / -2 (or the matching non-negative dim)
//   topology               Linear or Ring (a 2-device ring is the line)
//   num_links              links per hop (1 or 2); when absent, every usable link up to 2
//   compute_kernel_config  math fidelity and approx mode (fp32 DEST and full sync are forced on); default HiFi2
//   memory_config          interleaved output placement; default DRAM
//   output_tensor          preallocated output; must match the spec the op allocates, never an input
//   l1_headroom            bytes of each core's L1 the plan always leaves free; default 64 KiB. The plan also stays
//                          below every L1 tensor live at the call (L1 operands, resident tensors) and leaves room for
//                          an L1 output it allocates. The op holds no L1 between calls.
//   use_column_major_ccl   put the CCL port cores in the last grid column instead of the first row, so the matmul
//                          keeps every row; default false.
//   program_config         optional K blocking and planning policy. By default both adapt to available L1.
Tensor matmul_reduce_scatter_prefill(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim = -2,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear,
    const std::optional<int32_t>& num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<uint32_t>& l1_headroom = std::nullopt,
    bool use_column_major_ccl = false,
    const std::optional<MatmulReduceScatterPrefillProgramConfig>& program_config = std::nullopt);

// The same op with each device's output split by columns into two tensors: columns [0, split_width) in memory_config
// and the rest in split_memory_config (defaults to memory_config).
std::vector<Tensor> matmul_reduce_scatter_prefill_split(
    const Tensor& input_tensor,
    const Tensor& weight,
    uint32_t split_width,
    int32_t cluster_axis,
    int32_t scatter_dim = -2,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Linear,
    const std::optional<int32_t>& num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<MemoryConfig>& split_memory_config = std::nullopt,
    const std::optional<uint32_t>& l1_headroom = std::nullopt,
    bool use_column_major_ccl = false,
    const std::optional<MatmulReduceScatterPrefillProgramConfig>& program_config = std::nullopt);

}  // namespace ttnn::experimental

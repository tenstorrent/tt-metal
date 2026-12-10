// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/experimental/matmul_decode/packed_weight_spec.hpp"
#include "ttnn/prefetcher_pipe.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>

namespace ttnn::experimental {

using PackedWeightSpec = ttnn::operations::experimental::matmul_decode::PackedWeightSpec;

// Decode-optimized matmul C = A @ B for L1 width-sharded operands (full, partial, or batched B layout).
// Also accepts ROW_MAJOR HEIGHT_SHARDED A whose grid contains B's cores: A is replicated on every
// A core, the shard shape is the actual 2D operand ([M, K], or [batch * M, K] when batched), and
// compute treats A as 1x32 tiles. The output is ROW_MAJOR so a following decode can consume it as A.
// Batched mode is selected from the weight (packed_weight.batch > 1, or a rank-4 folded B together
// with a rank-4 A whose leading dims name the batch), not from HEIGHT_SHARDED A's inflated logical
// height.
// `prefetcher_pipes`: optional PrefetcherPipes (every pipe of one
// create_prefetcher_pipes_for_tensor_prefetcher call) supplying in1 from the tensor prefetcher
// (full width-sharded factory only; the weight must then be a DRAM ND-sharded tensor).
// `prefetch_k_blocks`: how many pipe entries carry one receiver's weight slab. 1 (the default) is
// one entry per slab, so the ring must hold a whole slab. Higher values cut the slab into that many
// K-blocks and stream them, letting the ring be smaller than a slab -- it must equal the
// `block_count` of the prefetch request that fills the pipes or the two sides deadlock.
// `packed_weight`: optional description of where this op's weight lives inside `input_tensor_b`
// when B is a larger fused weight tensor (one HEIGHT_SHARDED L1 tensor packing many weights, one
// equal one-tile-wide shard per core; see packed_weight_spec.hpp). All weight geometry -- grid,
// slab shape, N and the K/batch cut -- then comes from the spec, and `partial_width_sharded` is
// ignored (the spec's k_blocks/batch pick the mode). Mutually exclusive with `prefetcher_pipes`.
// `all_gather`: when true, fabric all-gather of the local N-shard is fused into the same program
// so every device receives `[..., M, N_local * ring_size]`. The ring is the full mesh of A.
// Requires a multi-device mesh; mutually exclusive with `prefetcher_pipes` and the batched factory.
// `ring_gather`: when true, gather in0 over a pipelined closed ring on S ∪ C instead of the
// two-hub gather. Full- and partial-width L1-resident paths only (plain or packed_weight);
// mutually exclusive with `prefetcher_pipes` and the batched factory. Defaults to false.
// A DRAM-resident `input_tensor_b` without `prefetcher_pipes` must be ND-sharded exactly as for
// `prefetcher_pipes` (one slab per weight core); each weight core then reads its own slab from DRAM into
// L1 inside the op, overlapped with the in0 gather. `weight_core_grid` names those cores (slab p
// on the p-th core, row-major) and defaults to the first num_shards cores of the compute grid,
// row-wise. Not supported with `ring_gather` or `all_gather`.
Tensor matmul_decode(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool partial_width_sharded = false,
    std::optional<const DataType> dtype = std::nullopt,
    const std::optional<MemoryConfig>& output_mem_config = std::nullopt,
    const ttnn::PrefetcherPipeList& prefetcher_pipes = {},
    uint32_t prefetch_k_blocks = 1,
    const std::optional<PackedWeightSpec>& packed_weight = std::nullopt,
    bool all_gather = false,
    const std::optional<std::vector<ttnn::MeshCoordinate>>& mesh_coords = std::nullopt,
    bool ring_gather = false,
    const std::optional<tt::tt_metal::CoreRangeSet>& output_core_grid = std::nullopt,
    bool output_mcast_two_hub = false,
    bool rms_norm = false,
    const std::optional<std::variant<float, Tensor>>& rms_norm_gamma = std::nullopt,
    float rms_norm_epsilon = 1.0e-6F,
    uint32_t rms_norm_group_size = 0,
    const std::optional<tt::tt_metal::CoreRangeSet>& weight_core_grid = std::nullopt,
    bool swiglu = false,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity = std::nullopt,
    const std::optional<std::vector<uint32_t>>& weight_shard_order = std::nullopt);

// Decode matmul C = A @ B for large K and small N, with no activation gather and no global
// synchronization. A is ROW_MAJOR WIDTH_SHARDED [M, K] (shard [M, Kc], M <= 32); B is TILE
// HEIGHT_SHARDED [K, N] on the same cores (shard [Kc, N]), so core i holds the i-th K-slice of
// both. Each core computes its [M, N] partial locally, and the partials are summed up a tree of
// fan-in `reduce_fan_in` in which every core synchronizes only with its own parent and children.
// The ROW_MAJOR [M, N] result lands on the first core of A's grid (row-major order), as a
// single-core WIDTH_SHARDED L1 tensor.
// `rms_norm`: unweighted RMSNorm of each row of A over the full K before the multiply,
// C = (A / sqrt(mean(A^2) + `rms_norm_epsilon`)) @ B. Blackhole only.
// `fold_rows`: A [..., R, W] with R a multiple of `fold_rows` is consumed as [R / fold_rows, W * fold_rows],
// each group of `fold_rows` consecutive rows forming one row, and core i's K-slice being its whole shard
// [fold_rows * M, Kc / fold_rows] read row by row. B's K must be ordered to match.
Tensor matmul_decode_large_k(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    std::optional<const DataType> dtype = std::nullopt,
    uint32_t reduce_fan_in = 2,
    bool rms_norm = false,
    float rms_norm_epsilon = 1.0e-6F,
    uint32_t fold_rows = 1);

}  // namespace ttnn::experimental

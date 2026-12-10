// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdlib>
#include <optional>
#include <variant>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/core.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/types.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/experimental/matmul_decode/packed_weight_spec.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include "ttnn/prefetcher_pipe.hpp"
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/tile.hpp>

namespace ttnn::operations::experimental::matmul_decode {

// Whether custom_mm runs on this device: Blackhole, or -- opt-in, TT_MATMUL_DECODE_WH_CUSTOM_MM=1 -- Wormhole through
// the Wormhole port of its LLKs (no split accumulators: the SplitAcc layouts the kernels use place tiles as their plain
// layouts there; [32, 32] in1 only; LoFi for ct_dim > 1, the fidelity every custom_mm program here runs at). Opt-in
// because LoFi with a 16-bit DEST costs accuracy against the HiFi4 / fp32-DEST block matmul: GLM-5.3's dense gate/up
// (K 6144, bf8 weights, [2, 32] A tiles) goes from PCC 0.99999 to ~0.998 per row, for ~8% less time (175 -> 161 us),
// the op being DRAM-bound there.
inline bool custom_mm_arch(tt::ARCH arch) {
    if (arch == tt::ARCH::BLACKHOLE) {
        return true;
    }
    const char* env = std::getenv("TT_MATMUL_DECODE_WH_CUSTOM_MM");
    return arch == tt::ARCH::WORMHOLE_B0 && env != nullptr && env[0] == '1';
}

// ROW_MAJOR activations are consumed as 1x32 faces (one row). TILE A uses its native tile.
inline tt::tt_metal::Tile in0_tile_for_compute(const Tensor& input_tensor_a) {
    if (input_tensor_a.layout() == Layout::ROW_MAJOR) {
        return tt::tt_metal::Tile({1, tt::constants::TILE_WIDTH}, false);
    }
    return input_tensor_a.tensor_spec().tile();
}

// A ROW_MAJOR output spec cannot carry Tile(1, 32). Compute still packs those faces; for BF16
// (and other dense dtypes) a 1x32 face is 32 contiguous row elements and writes straight into
// the ROW_MAJOR buffer. Take the packing tile from A, not from the output spec.
inline tt::tt_metal::Tile out_tile_for_compute(const Tensor& input_tensor_a, const Tensor& output_tensor) {
    if (output_tensor.layout() == Layout::ROW_MAJOR) {
        return in0_tile_for_compute(input_tensor_a);
    }
    return output_tensor.tensor_spec().tile();
}

// custom_mm in0 tiles are [{1,2,4,8}, 32]. 16- and 32-high TILE A stays on matmul_block.
inline bool is_custom_mm_in0_tile_height(uint32_t tile_height) {
    return tile_height == 1 || tile_height == 2 || tile_height == 4 || tile_height == 8;
}

// A replicated A (the full [M, K] on every core, HEIGHT_SHARDED): ROW_MAJOR (1x32 rows), or a TILE
// row block whose tile is [h, 32] with h a custom_mm in0 height, so that h rows are one in0 tile per K
// step. A TILE replica's shard is [M_tiles * h, K] (batched: [batch * M_tiles * h, K]), its tile rows
// ordered like the ROW_MAJOR rows ([M][batch]).
inline bool is_replicated_in0(const Tensor& input_tensor_a) {
    if (input_tensor_a.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        return false;
    }
    if (input_tensor_a.layout() == Layout::ROW_MAJOR) {
        return true;
    }
    const auto& tile = input_tensor_a.tensor_spec().tile();
    return input_tensor_a.layout() == Layout::TILE && tile.get_width() == tt::constants::TILE_WIDTH &&
           is_custom_mm_in0_tile_height(tile.get_height());
}

inline bool is_custom_mm_kt_dim(uint32_t kt_dim) { return kt_dim >= 2 && kt_dim <= 256 && (kt_dim % 2u) == 0; }

inline bool is_custom_mm_ct_dim(uint32_t ct_dim) { return ct_dim >= 1 && ct_dim <= 16; }

// Wire contract with reader_*_width_sharded.cpp kernels.
enum class HubRole : uint32_t {
    Plain = 0,
    Hub0 = 1,
    Hub1 = 2,
};

struct MatmulDecodeDeviceOperation {
    struct operation_attributes_t {
        int M;
        int N;
        int K;
        std::optional<MemoryConfig> output_mem_config;
        std::optional<DataType> output_dtype;
        bool partial_width_sharded = false;
        int batch = 1;
        int b_blocks = 1;
        int n_blocks = 1;
        // Prefetcher pipes feeding in1 from the tensor prefetcher, one per DRAM bank. When set, the
        // weight is a DRAM ND-sharded tensor (one slab per receiver) and the receiver grid is the
        // union of the pipes' receivers, not a legacy shard spec. Full width-sharded only for now.
        ttnn::PrefetcherPipeList prefetcher_pipes;
        // Pipe entries per receiver slab. 1 keeps the whole slab in one entry (the ring must then
        // hold a slab); > 1 cuts the slab into that many K-blocks and streams them, so the ring only
        // has to hold a couple of entries. Must equal the prefetch request's block_count.
        uint32_t prefetch_k_blocks = 1;
        // Fused-weight path (see packed_weight_spec.hpp): input tensor B is one large
        // HEIGHT_SHARDED L1 tensor packing many weights, and this describes where this op's
        // weight lives inside it. When set, all weight geometry (grid, slab shape, N, the
        // K/batch cut) comes from here rather than from B's shard spec, and the in1 CB is bound
        // to B's buffer at the region's byte offset. Mutually exclusive with prefetcher_pipes.
        std::optional<PackedWeightSpec> packed_weight = std::nullopt;
        // Fuse a fabric all-gather of the local N-shard into the same program. ring_size is
        // derived from A's mesh (not a user argument).
        bool all_gather = false;
        uint32_t ring_size = 1;
        // Gather in0 over a pipelined closed ring on S ∪ C instead of the two-hub gather.
        // Full- and partial-width L1-resident paths only; ignored unless requested.
        bool ring_gather = false;
        // Optional subset of mesh coordinates on which to dispatch the
        // matmul. Output storage is still allocated on the complete mesh so a
        // later point-to-point broadcast can populate the inactive ranks.
        std::optional<std::vector<ttnn::MeshCoordinate>> mesh_coords = std::nullopt;
        // A is HEIGHT_SHARDED on a grid that contains B's cores, with the full activation
        // replica on every A core (see is_replicated_in0): ROW_MAJOR, each row a 1x32 tile, or
        // TILE with an [h, 32] tile (h in {1, 2, 4, 8}), h rows per in0 tile. Shard shape is the
        // actual 2D operand: [M, K] when batch == 1, [batch * M, K] when batched (M a multiple
        // of h for TILE). Mutually exclusive with ring_gather and partial.
        bool in0_row_major_height_sharded = false;
        // Full-width only: multicast a replica of [M, N] onto every core of this filled rectangle.
        // Absent: width-sharded [M, Nc] on the weight grid (legacy).
        std::optional<CoreRangeSet> output_core_grid = std::nullopt;
        // When output_core_grid is set, true selects the two-hub gather+mcast (hub0 NOC0, hub1
        // NOC1). False mcasts each producer's [M, Nc] shard directly (producers must sit on the
        // dest grid).
        bool output_mcast_two_hub = false;
        // Full-width only: normalize each output row using stats reduced over the producer
        // shards. Scalar gamma is folded into the multicast scale; vector gamma is a
        // WIDTH_SHARDED tensor on the weight grid (tensor_args.rms_norm_gamma).
        bool rms_norm = false;
        std::optional<float> rms_norm_gamma = std::nullopt;
        float rms_norm_epsilon = 1.0e-6F;
        uint32_t rms_norm_group_size = 0;
        // Set when input tensor B is a DRAM ND-sharded weight read by the op itself (no GCB):
        // the cores that each load one weight shard into L1, shard p going to the p-th core in
        // row-major order. The shard layout is the one prefetcher_pipes expects. Mutually exclusive
        // with prefetcher_pipes and packed_weight.
        std::optional<CoreRangeSet> dram_weight_grid = std::nullopt;
        // Full-width only: fuse SwiGLU into the epilogue. Each weight core's [K, Nc] slab is its
        // [gate | up] column halves; the core writes silu(gate) * up, so the output is [M, N / 2]
        // with Nc / 2 columns per core.
        bool swiglu = false;
        // The block-matmul fallback's (non-custom_mm) FPU fidelity; unset: HiFi4.
        std::optional<tt::tt_metal::MathFidelity> math_fidelity = std::nullopt;
        // With dram_weight_grid: weight core p reads DRAM shard weight_shard_order[p] (a permutation) instead of
        // shard p, so the host can put each core's slab in a bank near it.
        std::optional<std::vector<uint32_t>> weight_shard_order = std::nullopt;
    };

    struct tensor_args_t {
        const Tensor& input_tensor_a;
        const Tensor& input_tensor_b;
        std::optional<Tensor> rms_norm_gamma = std::nullopt;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    // Two-hub gather, on Metal 2.0. A cache hit rebinds the tensors and pipes from the new call.
    struct FullWidthSharded {
        static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    // Full width-sharded with `ring_gather`. Shares its kernels with AllGatherFullWidth, so it stays
    // a ProgramDescriptor factory.
    struct FullWidthRingGather {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    struct AllGatherFullWidth {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    struct PartialWidthSharded {
        static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    // Partial width-sharded with `ring_gather`, on L1-resident weights only. Kept a
    // ProgramDescriptor factory alongside FullWidthRingGather.
    struct PartialWidthRingGather {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    struct BatchedWidthSharded {
        static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };

    using program_factory_t = std::variant<
        FullWidthSharded,
        FullWidthRingGather,
        AllGatherFullWidth,
        PartialWidthSharded,
        PartialWidthRingGather,
        BatchedWidthSharded>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The mesh coordinates a Metal 2.0 factory dispatches its program to: the whole of tensor_coords, or
// the part of it in mesh_coords.
std::vector<ttnn::MeshCoordinateRange> dispatch_ranges(
    const MatmulDecodeDeviceOperation::operation_attributes_t& operation_attributes,
    const ttnn::MeshCoordinateRangeSet& tensor_coords);

}  // namespace ttnn::operations::experimental::matmul_decode

namespace ttnn::prim {
ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::tensor_return_value_t matmul_decode(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool partial_width_sharded = false,
    std::optional<const DataType> dtype = std::nullopt,
    const std::optional<MemoryConfig>& output_mem_config = std::nullopt,
    const ttnn::PrefetcherPipeList& prefetcher_pipes = {},
    uint32_t prefetch_k_blocks = 1,
    const std::optional<ttnn::operations::experimental::matmul_decode::PackedWeightSpec>& packed_weight = std::nullopt,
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
}  // namespace ttnn::prim

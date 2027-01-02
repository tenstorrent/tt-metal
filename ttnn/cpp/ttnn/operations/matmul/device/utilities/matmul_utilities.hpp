// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <optional>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/matmul/shared_with_host/activation_type.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config_types.hpp"

namespace tt::tt_metal {
struct KernelSpec;
}  // namespace tt::tt_metal

namespace ttnn::operations::matmul::utilities {

// Define the buffering depth for input CBs (0 and 1) for mcast variants.
// 2 = double buffer, 3 = triple buffer, etc.
// Allows easily changing buffering strategy in one place for relevant factories.
constexpr uint32_t MCAST_INPUT_BUFFERING_DEPTH = 2;

inline bool fused_matmul_bias_row_broadcastable(const std::optional<const Tensor>& bias) {
    if (!bias.has_value()) {
        return false;
    }
    const auto& shape = bias->logical_shape();
    if (shape.rank() < 2) {
        return true;
    }
    return shape[-2] == 1;
}

// True when a fused bias is DRAM WIDTH_SHARDED exactly like a DRAM WIDTH_SHARDED in1: same bank grid, orientation and
// shard width, with tiles of the same width. Each bank then holds, from offset 0, the bias tiles of the in1 columns
// stored in that bank, so the in1 readers of the DRAM-sharded and 2D mcast factories can fetch the bias bank by bank at
// in1's offsets. Any other bias (DRAM interleaved, the ttnn.from_torch default; L1; another sharding) has to be read by
// page id.
bool fused_bias_sharded_like_dram_width_sharded_in1(
    const tt::tt_metal::TensorSpec& bias_spec, const tt::tt_metal::TensorSpec& in1_spec);

// Sharded out CB is the shard buffer, which holds the output of one batch. With B>1 the compute kernel would wait
// forever for space for the second batch.
inline void validate_block_sharded_output_batch(
    bool output_is_sharded, uint32_t B, uint32_t per_core_M, uint32_t per_core_N) {
    TT_FATAL(
        !(output_is_sharded && B > 1),
        "Sharded output is incompatible with batch > 1 (B={}). The output CB is backed by the shard buffer "
        "which only holds per_core_M * per_core_N = {} tiles, but the kernel would produce B * per_core_M * per_core_N "
        "= {} tiles without draining. Use fuse_batch=True.",
        B,
        per_core_M * per_core_N,
        B * per_core_M * per_core_N);
}

uint32_t get_estimated_size_of_cbs(
    uint32_t per_core_M,
    uint32_t per_core_N,
    uint32_t in0_block_w,
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool transpose_a,
    bool transpose_b,
    uint32_t interm_single_tile_size,
    uint32_t bias_single_tile_size);

uint32_t estimate_interm_tile_size(
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    tt::tt_metal::DataType output_dtype);

uint32_t get_max_l1_space(const ttnn::Tensor& input_tensor_a);

bool is_input_batched(const ttnn::Shape& shape);

/**
 * @brief Computes the output shape of a matmul operation given two input tensors
 *
 * Determines the output shape based on the broadcasting rules for matrix multiplication:
 * - For 2D tensors: [m, k] @ [k, n] -> [m, n]
 * - For tensors with batch dimensions, the batch dimensions are broadcast
 * - For vector-matrix multiplication (rank 1 @ rank 2), the result is a vector
 *  Takes into account the transpose flags for the input tensors.
 *
 * @param input_tensor_a First input tensor
 * @param input_tensor_b Second input tensor
 * @param transpose_a Whether to transpose the first input tensor
 * @param transpose_b Whether to transpose the second input tensor
 * @return Shape of the resulting tensor after matmul
 */
ttnn::Shape compute_matmul_output_shape(
    const Tensor& input_tensor_a, const Tensor& input_tensor_b, bool transpose_a, bool transpose_b);

ttnn::Shape compute_matmul_with_bias_output_shape(const ttnn::Shape& matmul_shape, const ttnn::Shape& bias_shape);

// Batch dims of the matmul output, torch-style: aligned from the right, a size-1 dim takes the other's size.
ttsl::SmallVector<uint32_t> get_output_batch_dims(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape);

// Batch count of the matmul output: the product of get_output_batch_dims.
uint32_t get_output_batch_size(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape);

// Batch dims the matmul readers broadcast: the output batch dims (size-1 dims dropped, neighbours that broadcast alike
// merged) and each input's stride per dim, counted in that input's batches and 0 where it broadcasts.
struct BatchBroadcast {
    std::vector<uint32_t> dims;
    std::vector<uint32_t> in0_strides;
    std::vector<uint32_t> in1_strides;
};

// nullopt unless A and B have the same rank, B is batched and their batch dims differ.
std::optional<BatchBroadcast> get_batch_broadcast(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape);

// Turns on a reader's batch broadcasting: the BATCH_BROADCAST define, batch_dims, and the tile strides of each input
// it reads (in0/in1_batch_strides), given that input's tiles per batch.
void add_batch_broadcast_args(
    tt::tt_metal::KernelSpec& kernel,
    const BatchBroadcast& broadcast,
    std::optional<uint32_t> in0_tiles_per_batch,
    std::optional<uint32_t> in1_tiles_per_batch);

// Whether the config's readers broadcast size-1 batch dims: every config on non-sharded tensors except a fused batch,
// gather_in0 and the DRAM-sharded configs.
bool supports_batch_broadcast(
    const MatmulProgramConfig& program_config,
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const tt::tt_metal::MemoryConfig& output_mem_config);

using Activation = std::variant<std::string, ttnn::operations::unary::UnaryWithParam>;
std::optional<ttnn::operations::unary::UnaryWithParam> get_fused_activation(
    const std::optional<const Activation>& activation);

tt::tt_metal::Tile get_output_tile(
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    const std::optional<const tt::tt_metal::Tile>& optional_output_tensor_tile);

/**
 * @brief Calculate the M dimension for matmul operations
 *
 * @param padded_shape The padded shape of the tensor
 * @param tile The tile for the tensor (optional)
 * @param fuse_batch Whether to fuse batch dimensions
 * @return uint32_t The calculated M dimension
 */
inline uint32_t get_M_dim(
    const tt::tt_metal::Shape& padded_shape, const std::optional<tt::tt_metal::Tile>& tile, const bool fuse_batch) {
    uint32_t tile_height = tile.has_value() ? tile.value().get_height() : 1;
    if (fuse_batch) {
        return padded_shape.volume() / padded_shape[-1] / tile_height;
    }

    // Batch dims not fused, so take the height dimension
    return padded_shape[-2] / tile_height;
}

/**
 * @brief Calculate the K dimension for matmul operations
 *
 * @param padded_shape The padded shape of the tensor
 * @param tile The tile for the tensor (optional)
 * @return uint32_t The calculated K dimension
 */
inline uint32_t get_K_dim(const tt::tt_metal::Shape& padded_shape, const std::optional<tt::tt_metal::Tile>& tile) {
    return padded_shape[-1] / (tile.has_value() ? tile.value().get_width() : 1);
}

/**
 * @brief Calculate the N dimension for matmul operations
 *
 * @param padded_shape The padded shape of the tensor
 * @param tile The tile for the tensor (optional)
 * @return uint32_t The calculated N dimension
 */
inline uint32_t get_N_dim(const tt::tt_metal::Shape& padded_shape, const std::optional<tt::tt_metal::Tile>& tile) {
    return padded_shape[-1] / (tile.has_value() ? tile.value().get_width() : 1);
}

struct In0TransposeStrides {
    uint32_t stride_w;
    uint32_t stride_h;
};

/**
 * @brief Compute in0 tensor strides for the reader kernel, handling transpose_a with fuse_batch.
 *
 * When transpose_a is true and batches are not fused (M == M_per_batch), the tile traversal
 * order must be transposed: stride_w = M_per_batch, stride_h = 1. When batches are fused
 * (M != M_per_batch) or transpose_a is false, normal strides apply: stride_w = 1, stride_h = K.
 *
 * The caller must ensure that transpose_a + fuse_batch + M_per_batch > 1 is not used; this
 * unsupported combination is validated in MatmulDeviceOperation::validate_on_program_cache_miss.
 *
 * @param M Total M dimension in tiles (possibly fused across batches)
 * @param M_per_batch M dimension in tiles for a single batch
 * @param transpose_a Whether the A tensor is logically transposed
 * @param K K dimension in tiles
 * @return In0TransposeStrides with stride_w and stride_h
 */
inline In0TransposeStrides get_in0_transpose_strides(uint32_t M, uint32_t M_per_batch, bool transpose_a, uint32_t K) {
    const bool batch_fused = (M != M_per_batch);
    return {
        .stride_w = (transpose_a && !batch_fused) ? M_per_batch : 1u,
        .stride_h = (transpose_a && !batch_fused) ? 1u : K,
    };
}

/**
 * @brief Get the padded shape of a tensor, with optional transpose.
 *
 * Returns the padded shape of the tensor. If transpose is true, the padded shape dimensions are swapped.
 *
 * @param input_tensor The tensor whose padded shape is queried.
 * @param transpose Whether to return the padded shape after transposing (swap height and width).
 * @return ttnn::Shape The padded shape of the tensor, possibly transposed.
 */
inline ttnn::Shape get_matmul_tensor_padded_shape(const Tensor& input_tensor, bool transpose) {
    auto padded_shape = input_tensor.padded_shape();
    if (transpose) {
        std::swap(padded_shape[-2], padded_shape[-1]);
    }
    return padded_shape;
}

/**
 * @brief Get the tile shape of a tensor, with optional transpose.
 *
 * Returns a tuple representing the height and width of the tensor's tile. If transpose is true,
 * the tile shape dimensions are swapped.
 *
 * @param input_tensor The tensor whose tile shape is queried.
 * @param transpose Whether to return the tile shape after transposing (swap height and width).
 * @return tt::tt_metal::Tile The tile shape of the tensor, possibly transposed.
 */
tt::tt_metal::Tile get_matmul_tile(const Tensor& input_tensor, bool transpose);

/**
 * @brief Get the shape of a tensor, with optional transpose.
 *
 * Returns the shape of the tensor. If transpose is true, the shape dimensions are swapped.
 *
 * @param input_tensor The tensor whose shape is queried.
 * @param transpose Whether to return the shape after transposing (swap height and width).
 * @return ttnn::Shape The shape of the tensor, possibly transposed.
 */
inline ttnn::Shape get_matmul_tensor_logical_shape(const Tensor& input_tensor, bool transpose) {
    auto shape = input_tensor.logical_shape();
    if (transpose) {
        std::swap(shape[-2], shape[-1]);
    }
    return shape;
}

inline KernelActivation get_activation_type(ttnn::operations::unary::UnaryOpType opType) {
    using ttnn::operations::unary::UnaryOpType;
    switch (opType) {
        case UnaryOpType::GELU: return KernelActivation::GELU;
        case UnaryOpType::GELU_TANH: return KernelActivation::GELU_TANH;
        case UnaryOpType::TANH: return KernelActivation::TANH;
        case UnaryOpType::SILU: return KernelActivation::SILU;
        case UnaryOpType::RELU6: return KernelActivation::RELU6;
        case UnaryOpType::SIGMOID: return KernelActivation::SIGMOID;
        case UnaryOpType::HARDSIGMOID: return KernelActivation::HARDSIGMOID;
        case UnaryOpType::HARDTANH: return KernelActivation::HARDTANH;
        case UnaryOpType::SELU: return KernelActivation::SELU;
        case UnaryOpType::SOFTPLUS: return KernelActivation::SOFTPLUS;
        default: TT_THROW("Unsupported UnaryOpType for fused activation: {}", opType);
    };
}

/**
 * @brief Consolidated activation parameters structure
 *
 * Contains the activation type and its associated parameters in a single struct
 * These values are passed as compile time arguments to the kernel
 */
struct ActivationParams {
    KernelActivation type = KernelActivation::NONE;
    uint32_t param0 = 0;
    uint32_t param1 = 0;
    uint32_t param2 = 0;
};

// The parameters get_activation_params defaults for HARDTANH, SELU and SOFTPLUS when they are left out, filled in so
// the same activation can run as a unary op instead of in the matmul kernel. Parameters given are kept.
inline ttnn::operations::unary::UnaryWithParam with_fused_activation_defaults(
    ttnn::operations::unary::UnaryWithParam activation) {
    using ttnn::operations::unary::UnaryOpType;
    const auto fill = [&activation](std::initializer_list<float> defaults) {
        std::size_t index = 0;
        for (const float value : defaults) {
            if (activation.params.size() <= index) {
                activation.params.push_back(value);
            }
            ++index;
        }
    };
    switch (activation.op_type) {
        case UnaryOpType::HARDTANH: fill({-1.0f, 1.0f}); break;
        case UnaryOpType::SELU: fill({std::bit_cast<float>(0x3f867d5fu), std::bit_cast<float>(0x3fd62d7du)}); break;
        case UnaryOpType::SOFTPLUS: fill({1.0f, 20.0f}); break;
        default: break;
    }
    return activation;
}

/**
 * @brief Extract activation parameters
 *
 * Extracts the activation type and both parameters. Prepares parameter values for the kernel.
 *
 * @param activation The UnaryWithParam containing the activation operation and parameters
 * @param output_data_format The output's data format; a bf16 output gets its clamp bounds rounded to bf16
 * @return ActivationParams struct with type and activation specific param0, param1, param2
 */
inline ActivationParams get_activation_params(
    const ttnn::operations::unary::UnaryWithParam& activation,
    tt::DataFormat output_data_format = tt::DataFormat::Invalid) {
    using ttnn::operations::unary::UnaryOpType;

    // A clamp bound can be written to the output as is: round it to the nearest bf16 for a bf16 output, as the
    // standalone unary ops do, since a 16-bit DEST keeps only the upper half of the float.
    const auto output_bound_bits = [output_data_format](float value) {
        return std::bit_cast<uint32_t>(
            output_data_format == tt::DataFormat::Float16_b ? static_cast<float>(::bfloat16(value)) : value);
    };

    // Activation parameters provided by the ttnn op.
    std::span<const float> params = activation.get_params();
    TT_FATAL(
        params.size() <= 2, "Invalid number of activation parameters: {}. Expected no more than 2.", params.size());
    const bool has_first = !params.empty();
    const bool has_second = params.size() > 1;

    // Activation parameters to be given to the kernel
    ActivationParams result;

    switch (activation.op_type) {
        case UnaryOpType::GELU:
            result.type = KernelActivation::GELU;
            // param0 is vector mode (0=RC, 1=R, 2=C) or fast mode
            result.param0 = has_first ? static_cast<uint32_t>(params[0]) : 0;
            break;

        case UnaryOpType::GELU_TANH:
            result.type = KernelActivation::GELU_TANH;
            // param0: 0 = accurate (FP32 tanh), any non-zero value = fast (BF16-grade); normalized like the unary path.
            result.param0 = has_first && params[0] != 0.0f ? 1u : 0u;
            break;

        case UnaryOpType::TANH:
            result.type = KernelActivation::TANH;
            // param0 is vector mode or fast mode
            result.param0 = has_first ? static_cast<uint32_t>(params[0]) : 0;
            break;

        case UnaryOpType::SILU:
            result.type = KernelActivation::SILU;
            // No parameters currently
            break;

        case UnaryOpType::RELU6:
            result.type = KernelActivation::RELU6;
            // param0 is max value (default 6.0)
            result.param0 = has_first ? output_bound_bits(params[0]) : 0x40c00000u;
            // The kernel reads a max of +0 as its 6.0 default, so a max that rounds to +0 keeps its given bits.
            if (has_first && result.param0 == 0) {
                result.param0 = std::bit_cast<uint32_t>(params[0]);
            }
            break;
        case UnaryOpType::SIGMOID: {
            result.type = KernelActivation::SIGMOID;
            const uint32_t param0 = has_first ? static_cast<uint32_t>(params[0]) : 0;
            TT_FATAL(param0 <= 4, "Invalid Vector mode value: {}", param0);
            result.param0 = param0;
            // param1 is fast_approximate flag
            result.param1 = has_second ? static_cast<uint32_t>(params[1]) : 0;
            break;
        }

        case UnaryOpType::HARDSIGMOID:
            result.type = KernelActivation::HARDSIGMOID;
            // param0 could support approximation mode
            result.param0 = has_first ? static_cast<uint32_t>(params[0]) : 0;
            break;

        case UnaryOpType::HARDTANH:
            result.type = KernelActivation::HARDTANH;
            // param0 is min value (default -1.0)
            result.param0 = has_first ? output_bound_bits(params[0]) : 0xbf800000u;
            // param1 is max value (default 1.0)
            result.param1 = has_second ? output_bound_bits(params[1]) : 0x3f800000u;
            break;

        case UnaryOpType::SELU:
            result.type = KernelActivation::SELU;
            // selu(x) is scale * x for x >= 0, and scale * alpha * (exp(x) - 1) for x < 0.
            // selu_tile_pack takes the scale first and alpha second.
            //
            // Each default is the nearest float to the published SELU constant. Shown below as
            // the published value and the exact value of the float it rounds to, which is what
            // the bit patterns hold:
            //   scale  1.0507009873554804934193349852946 -> 1.05070102214813232421875
            //   alpha  1.6732632423543772848170429916717 -> 1.67326319217681884765625
            // param0 is scale
            result.param0 = has_first ? std::bit_cast<uint32_t>(params[0]) : 0x3f867d5fu;
            // param1 is alpha
            result.param1 = has_second ? std::bit_cast<uint32_t>(params[1]) : 0x3fd62d7du;
            break;

        case UnaryOpType::SOFTPLUS:
            result.type = KernelActivation::SOFTPLUS;
            // param0 is beta (default 1.0)
            // param1 is threshold (default 20.0)
            // we also prepare beta reciprocal as a kernel compile arg,
            // which is passed as param2
            if (has_first) {
                float beta = params[0];
                TT_FATAL(beta != 0, "SOFTPLUS activation beta parameter cannot be zero");
                float beta_reciprocal = 1.0f / params[0];
                result.param0 = std::bit_cast<uint32_t>(beta);
                result.param2 = std::bit_cast<uint32_t>(beta_reciprocal);
            } else {
                result.param0 = 0x3f800000u;
                result.param2 = 0x3f800000u;
            }
            result.param1 = has_second ? std::bit_cast<uint32_t>(params[1]) : 0x41a00000u;
            break;

        default: TT_THROW("Unsupported UnaryOpType for fused activation: {}", activation.op_type);
    }

    return result;
}

void validate_matmul_reuse_work_split(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const ttnn::Shape& a_shape_padded,
    const ttnn::Shape& b_shape_padded,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    const MatmulMultiCoreReuseProgramConfig& program_config,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& core_range_set = std::nullopt);

}  // namespace ttnn::operations::matmul::utilities

namespace ttnn::prim::dram_sharded_helpers {
struct DramBankReaderAssignment {
    tt::tt_metal::CoreCoord worker_core;
    uint32_t bank_id;
    uint32_t worker_index;
};

void validate_num_workers_per_dram_bank(std::size_t workers_per_bank);

// use_multicore_pipeline with num_workers_per_dram_bank >= 2 runs the multi-core pipeline
// (create_program_dram_sharded_multicore_spec) when the call has no bias, no fused activation and no untilize_out, both
// operands use 32x32 untransposed tiles, K is a whole number of tiles, A is in L1 and the output is L1 width-sharded
// ROW_MAJOR; any other call, and every call without use_multicore_pipeline, keeps the single-reader program with its
// multi-reader conditions.
bool use_dram_sharded_multicore(
    bool use_multicore_pipeline,
    std::size_t workers_per_bank,
    bool has_bias,
    bool has_fused_activation,
    bool untilize_out,
    const tt::tt_metal::Tile& in0_tile,
    const tt::tt_metal::Tile& in1_tile,
    uint32_t k_logical,
    tt::tt_metal::BufferType a_buffer_type,
    const tt::tt_metal::MemoryConfig& output_mem_config);

// Cores for the multi-core pipeline (num_workers_per_dram_bank >= 2): cores_per_bank logical worker cores
// per bank for the first num_banks banks, each the nearest free core (Manhattan distance in logical
// coordinates, ties to the same row first) to that bank's NOC-optimal worker, taken round-robin over
// the banks so every bank gets its nearest core first. coord: the chip the cores run on (its own per-bank
// optimal workers: the chips of a mesh can be harvested differently).
std::vector<std::vector<tt::tt_metal::CoreCoord>> get_dram_bank_adjacent_workers(
    tt::tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::NOC noc,
    uint32_t cores_per_bank,
    uint32_t num_banks,
    const tt::tt_metal::distributed::MeshCoordinate& coord);

// This type of access pattern cannot be copied.
// Treat it as a one off patch to restore functionality that
// was adjusted to fix one P0 causing another P0.
// TODO: Proper fix will be implemented in Issue #32205
tt::tt_metal::IDevice* get_device_for_dram_banks(const ttnn::Tensor& a, const ttnn::MeshCoordinate& coord);

void get_max_page_size_and_num_pages(
    const tt::tt_metal::distributed::MeshDevice& device,
    uint32_t num_tiles,
    uint32_t tile_size,
    uint32_t& page_size,
    uint32_t& num_pages);

void move_common_entries(
    std::vector<tt::tt_metal::CoreCoord>& v1,
    std::vector<tt::tt_metal::CoreCoord>& v2,
    std::vector<tt::tt_metal::CoreCoord>& commons);

void get_optimal_dram_bank_to_reader_assignment(
    const tt::tt_metal::distributed::MeshDevice& device,
    std::vector<tt::tt_metal::CoreCoord>& all_worker_cores_ordered,
    tt::tt_metal::CoreRangeSet& all_worker_cores,
    tt::tt_metal::NOC noc);

// coord: the mesh coordinate of the chip the readers run on (its own bank-to-worker placement: chips of one mesh can
// be harvested differently).
std::vector<DramBankReaderAssignment> get_dram_bank_reader_assignments(
    tt::tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::NOC noc,
    uint32_t workers_per_bank,
    const tt::tt_metal::CoreRangeSet& secondary_reader_excluded_cores,
    const tt::tt_metal::distributed::MeshCoordinate& coord);

}  // namespace ttnn::prim::dram_sharded_helpers

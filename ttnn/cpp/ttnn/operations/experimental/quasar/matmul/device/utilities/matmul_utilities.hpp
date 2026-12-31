// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/workload/specification/kernel_spec.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/experimental/quasar/matmul/shared_with_host/activation_type.hpp"
#include "ttnn/operations/experimental/quasar/matmul/device/config/matmul_program_config_types.hpp"

namespace ttnn::operations::experimental::quasar::matmul::utilities {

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

// Format of the partial-sum (interm0) ring. Float32 with fp32 accumulation, Float16_b with packer L1
// accumulation, else the output format -- except an MX output, which is kept in Float16_b: an MX partials ring
// would re-quantize the running sum on every K block, and the reload path (copy_block of the partials into Dest)
// has only been run with bf16 / fp32 partials.
tt::DataFormat get_interm_data_format(bool packer_l1_acc_en, bool fp32_dest_acc_en, tt::DataFormat output_data_format);

// Whether the fused-bias compute kernel packs partials: when K is split into chunks, and for one chunk with a Float32
// bias at a 32-bit Dest (its bias pass). The partials then need one output block, else the scratchpad is one tile.
inline bool packs_partials(
    uint32_t num_k_blocks, bool has_bias, bool fp32_dest_acc_en, tt::DataFormat bias_data_format) {
    return num_k_blocks > 1 || (has_bias && fp32_dest_acc_en && bias_data_format == tt::DataFormat::Float32);
}

/**
 * L1 stride of an interleaved operand's tiles in the reader buffers: the tile size rounded up to the NOC's DRAM
 * read alignment, so every tile's L1 offset matches its DRAM page offset modulo that alignment. 64 B on Blackhole
 * (a bfp8 32x16 tile is 544 B and is laid out at 576 B), 32 B on Wormhole (544 B stays 544 B) and 1 B on Quasar,
 * whose NOC shifts unaligned data: an 8-bit MX tile keeps its 1056 B stride, which is what the Quasar unpacker
 * walks the ring at (an entry padded to the 64 B DRAM page of 1088 B would put every tile after the first where
 * it does not look). Tensor-backed sharded operands keep their natural stride. The readers compute the same value
 * from NOC_DRAM_READ_ALIGNMENT_BYTES.
 */
uint32_t get_interleaved_tile_stride(const tt::tt_metal::distributed::MeshDevice& device, uint32_t tile_size);

/**
 * Engines per node the fused-bias matmul compute kernel (bmm_large_block_zm_fused_bias_activation_metal2.cpp) runs
 * on: every engine of a Quasar node, one elsewhere. One also where the kernel cannot deal its output subblocks to
 * the engines: it untilizes into a DFB (whole rows of a block, not subblocks), or it transposes in0 through a DFB
 * that only it reads and writes. One as well where a ring in `shared_ring_tiles` (the entries of each DFB the kernel
 * consumes from a data-movement kernel) is too large to share between engines: see engines_for_shared_rings.
 */
uint32_t get_compute_num_threads(
    tt::ARCH arch, bool untilize_into_dfb, bool in0_transpose_tile, std::initializer_list<uint32_t> shared_ring_tiles);

/**
 * The largest ring, in tiles, shared by several engines (an ALL binding from a data-movement producer) measured to
 * work on the Quasar emulator: 255 passes, 256 does not (the program does not finish, with no error). ttsim runs
 * any ring size, so it does not show this.
 * Mirrors DFB_SHARED_RING_MAX_TILES (tt_metal/hw/ckernels/quasar/metal/llk_io/llk_io.h), which a kernel built with
 * LLK asserts checks on its first wait.
 */
constexpr uint32_t QUASAR_SHARED_RING_MAX_TILES = 255;

/**
 * The weights block, in tiles, a height-sharded 1x1 conv's matmul splits K into on Quasar. A choice for speed, not
 * a limit: blocks of this size measured faster than larger ones on one engine, and their two-block ring (128 tiles)
 * is the one run on every engine of a node on the emulator. K is left whole when the whole weights fit two blocks.
 */
constexpr uint32_t QUASAR_CONV_1X1_K_BLOCK_TILES = 64;

/**
 * The engines per node a compute kernel can run on when it reads the listed rings through an ALL binding from a
 * data-movement producer: `engines` when every ring holds at most QUASAR_SHARED_RING_MAX_TILES tiles, one
 * otherwise (one engine has run with larger rings). A property of the binding,
 * not of an op: for any factory that binds several engines ALL on a data-movement kernel's ring (the Quasar matmul
 * and conv2d). List each ring's entries; 0 for a ring the program does not have.
 */
uint32_t engines_for_shared_rings(uint32_t engines, std::initializer_list<uint32_t> shared_ring_tiles);

/**
 * Sets the KernelSpec of that kernel, or of the blank kernel that stands in for it on a node without work, to
 * `num_threads` engines. Nothing changes for one engine. For more:
 *   - every DFB it consumes is bound ALL: one copy in L1, each engine reads every entry through its own cursor;
 *   - `out_dfb`, where it produces it, is bound BLOCKED by `out_subblock_num_tiles`: the engines fill one subblock
 *     each in turn, so the consumer still sees the subblocks in order.
 */
void bind_compute_engines(
    tt::tt_metal::KernelSpec& compute,
    uint32_t num_threads,
    const tt::tt_metal::DFBSpecName& out_dfb,
    uint32_t out_subblock_num_tiles);

/**
 * The spec names the compute kernel description of the multicast (1d and 2d) factories binds. The factories name
 * their DFBs, tensors, the partials scratchpad and the compute semaphore with them.
 */
namespace mcast_names {
inline const tt::tt_metal::DFBSpecName RO_IN0_DFB{"cb_in0"};
inline const tt::tt_metal::DFBSpecName RO_IN1_DFB{"cb_in1"};
inline const tt::tt_metal::DFBSpecName RO_BIAS_DFB{"cb_bias"};
inline const tt::tt_metal::DFBSpecName RO_OUT_DFB{"cb_out"};
inline const tt::tt_metal::DFBSpecName RO_IN0_TRANSPOSE_DFB{"cb_in0_transposed"};
// The K-chunk partials: L1 only the compute kernel's PACK and UNPACK threads touch, so a scratchpad ordered by the
// compute semaphore RO_PACKED_SEM (not a self-loop DFB).
inline const tt::tt_metal::ScratchpadSpecName RO_INTERM0_SCRATCH{"cb_intermed0"};
inline const tt::tt_metal::SemaphoreSpecName RO_PACKED_SEM{"packed"};  // partials packed -> reload, capacity 1
inline const tt::tt_metal::TensorParamName RO_IN0_TENSOR{"in0"};
inline const tt::tt_metal::TensorParamName RO_OUT_TENSOR{"out"};
inline const tt::tt_metal::KernelSpecName RO_COMPUTE_KERNEL{"compute"};
inline constexpr const char* COMPUTE_KERNEL_PATH =
    "ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/compute/"
    "bmm_large_block_zm_fused_bias_activation_metal2.cpp";
}  // namespace mcast_names

// std::map<string,string> defines -> Metal 2.0 Defines (Table<string,string>).
tt::tt_metal::KernelSpec::CompilerOptions::Defines to_m2_defines(const std::map<std::string, std::string>& m);

/**
 * The compute KernelSpec of the multicast (1d and 2d) factories, with the names of mcast_names. in0_transpose is the
 * IN0_TRANSPOSE_TILE_PATH define plus the self-loop transposed DFB bindings (not a compile-time arg).
 *   - in0_resident / out_resident: the kernel reads in0 / packs out in this node's shard of the tensor (a
 *     LocalTensorAccessor), with no cb_in0 / cb_out DFB.
 *   - partials_on_out: the K-chunk partials live on the resident out shard's own tiles (no scratchpad).
 *   - num_threads > 1 (engines per node): see bind_compute_engines.
 */
tt::tt_metal::KernelSpec make_mcast_compute_kernel(
    uint32_t in0_block_w,
    uint32_t in0_num_subblocks,
    uint32_t in0_block_num_tiles,
    uint32_t in0_subblock_num_tiles,
    uint32_t in1_num_subblocks,
    uint32_t in1_block_num_tiles,
    uint32_t in1_per_core_w,
    uint32_t num_blocks,
    uint32_t out_num_blocks_x,
    uint32_t out_num_blocks_y,
    uint32_t out_subblock_h,
    uint32_t out_subblock_w,
    uint32_t out_subblock_num_tiles,
    uint32_t batch,
    uint32_t out_block_tiles,
    bool untilize_out,
    bool in0_transpose_tile,
    bool has_bias,
    uint32_t bias_ntiles,
    bool row_broadcast_bias,
    const std::map<std::string, std::string>& mm_kernel_defines,
    const std::optional<ttnn::operations::unary::UnaryWithParam>& fused_activation,
    const tt::tt_metal::ComputeHardwareConfig& compute_hw_config,
    uint32_t num_threads,
    bool in0_resident,
    bool out_resident,
    bool partials_on_out);

/**
 * The partials scratchpad of the fused-bias compute kernel: `tiles` tiles when the kernel packs partials (see
 * packs_partials), one tile otherwise (the kernel names it either way), and none when the partials are on the out
 * shard.
 */
tt::tt_metal::Group<tt::tt_metal::ScratchpadSpec> make_partials_scratchpad(
    const tt::tt_metal::ScratchpadSpecName& name,
    bool partials_on_out,
    bool packs_partials,
    uint32_t tiles,
    uint32_t tile_size,
    tt::DataFormat format,
    const tt::tt_metal::Tile& tile);

// The compute semaphore that orders the partials' PACK writes before the UNPACK reload (capacity 1).
tt::tt_metal::SemaphoreSpec make_packed_semaphore(
    const tt::tt_metal::SemaphoreSpecName& name, const tt::tt_metal::CoreRangeSet& nodes);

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

/**
 * @brief Extract activation parameters
 *
 * Extracts the activation type and both parameters. Prepares parameter values for the kernel.
 *
 * @param activation The UnaryWithParam containing the activation operation and parameters
 * @return ActivationParams struct with type and activation specific param0, param1, param2
 */
inline ActivationParams get_activation_params(const ttnn::operations::unary::UnaryWithParam& activation) {
    using ttnn::operations::unary::UnaryOpType;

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
            result.param0 = has_first ? std::bit_cast<uint32_t>(params[0]) : 0x40c00000u;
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
            result.param0 = has_first ? std::bit_cast<uint32_t>(params[0]) : 0xbf800000u;
            // param1 is max value (default 1.0)
            result.param1 = has_second ? std::bit_cast<uint32_t>(params[1]) : 0x3f800000u;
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

}  // namespace ttnn::operations::experimental::quasar::matmul::utilities

namespace ttnn::prim::qsr::dram_sharded_helpers {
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

}  // namespace ttnn::prim::qsr::dram_sharded_helpers

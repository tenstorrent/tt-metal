// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul.hpp"

#include <algorithm>
#include <functional>
#include <numeric>
#include <variant>

#include "device/config/matmul_program_config_types.hpp"
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"

#include "ttnn/config.hpp"
#include "ttnn/operations/matmul/device/config/matmul_program_config.hpp"
#include "ttnn/operations/matmul/device/config/model/matmul_model_hook.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation.hpp"
#include "ttnn/operations/matmul/device/utilities/matmul_utilities.hpp"
#include "ttnn/operations/matmul/device/utilities/activation_conflict.hpp"
#include "ttnn/operations/matmul/device/sparse/sparse_matmul_device_operation.hpp"

namespace ttnn::operations::matmul {

namespace detail {

bool is_input_batched(const ttnn::Shape& shape) {
    if (shape.rank() < 2) [[unlikely]] {
        return false;
    }

    auto is_batched = false;
    for (auto i = 0; i < shape.rank() - 2; ++i) {
        if (shape[i] > 1) {
            is_batched = true;
            break;
        }
    }
    return is_batched;
}

/**
 * @brief Handles matmul operations with zero volume inputs by creating a zero-filled output tensor
 *
 * When one of the input tensors has zero volume (a dimension with size 0), this function:
 * 1. Computes the correct output shape using compute_matmul_output_shape
 * 2. Creates an output tensor with that shape, filled with zeros
 * 3. Optionally adds bias to the output tensor
 *
 * @param input_tensor_a First input tensor
 * @param input_tensor_b Second input tensor
 * @param transpose_a Whether to transpose the first input tensor
 * @param transpose_b Whether to transpose the second input tensor
 * @param memory_config Memory configuration for the output tensor
 * @param dtype Data type for the output tensor
 * @param bias Optional bias tensor to add to the result
 * @return Zero-filled tensor with the appropriate output shape, with bias applied if provided
 */
Tensor handle_zero_volume_matmul(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const MemoryConfig& memory_config,
    const std::optional<DataType>& dtype,
    const bool transpose_a,
    const bool transpose_b,
    const std::optional<const ttnn::Tensor>& bias = std::nullopt) {
    // Calculate the expected output shape
    ttnn::Shape output_shape =
        utilities::compute_matmul_output_shape(input_tensor_a, input_tensor_b, transpose_a, transpose_b);

    // Use the appropriate data type (either from parameters or from input tensor)
    DataType output_dtype = dtype.value_or(input_tensor_a.dtype());

    // Create a tensor filled with zeros
    auto output_tensor =
        ttnn::full(output_shape, 0.0f, output_dtype, input_tensor_a.layout(), *input_tensor_a.device(), memory_config);

    // Apply bias if provided
    if (bias.has_value()) {
        output_tensor = ttnn::add(output_tensor, bias.value(), std::nullopt, memory_config);
    }

    return output_tensor;
}

// Sets `reshaped`'s mesh label to `source`'s with each Shard's dim renumbered by `renumber`, which maps a dim as
// `source` spells it to the dim it becomes in `reshaped` (nullopt: no dim). ttnn::reshape copies its input's label
// without renumbering (#64322), but the wrapper's own rank-changing reshapes below know where each dim goes. The label
// is computed from `source`, not from the one reshape gave `reshaped`, so it stays right once reshape renumbers labels
// itself. When `renumber` declines a Shard, `reshaped` keeps the label reshape gave it. Only called when the rank
// changes: a reshape to the same shape may return its input, whose label must not change.
static void relabel_reshaped(
    Tensor& reshaped, const Tensor& source, const std::function<std::optional<int>(int)>& renumber) {
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    const auto& topology = source.tensor_topology();
    auto placements = topology.placements();
    bool moved = false;
    for (auto& placement : placements) {
        auto* shard = std::get_if<Shard>(&placement);
        if (shard == nullptr) {
            continue;
        }
        const auto dim = renumber(shard->dim);
        if (!dim.has_value()) {
            return;
        }
        moved = moved || *dim != shard->dim;
        shard->dim = *dim;
    }
    if (!moved) {
        return;
    }
    reshaped.update_tensor_topology(tt::tt_metal::TensorTopology(
        topology.distribution_shape(), std::move(placements), reshaped.tensor_topology().mesh_coords()));
}

// Renumbering for a reshape that adds `count` leading dims of size 1 to a tensor of rank `rank`: a dim counted from the
// front moves up by `count`, one counted from the end stays.
static std::function<std::optional<int>(int)> after_leading_dims_added(int rank, int count) {
    return [rank, count](int dim) -> std::optional<int> {
        if (dim < -rank || dim >= rank) {
            return std::nullopt;
        }
        return dim < 0 ? dim : dim + count;
    };
}

// Renumbering for a reshape that appends (`delta` 1) or removes (`delta` -1) a trailing dim of size 1 of a tensor of
// rank `rank`: a dim counted from the end moves by `delta`, one counted from the front stays. A Shard on the removed
// dim has no dim to go to.
static std::function<std::optional<int>(int)> after_trailing_dim_changed(int rank, int delta) {
    return [rank, delta](int dim) -> std::optional<int> {
        if (dim < -rank || dim >= rank || (delta < 0 && (dim == -1 || dim == rank - 1))) {
            return std::nullopt;
        }
        return dim < 0 ? dim - delta : dim;
    };
}

// Sets `result`'s mesh label after a bias was added to a product: `product` is the product's label taken before the
// add (of a tensor of rank `product_rank`), `bias` the bias's (rank `bias_rank`). The result's rank is at least both:
// a bias of higher rank broadcasts the product, adding leading dims. Each mesh axis gets the bias's Shard,
// right-aligned to the result's dims, else the product's, its dims counted from the front moved up by the dims added,
// else Replicate.
//
// The add's default label, the union of its inputs' labels by dim number, calls a second mesh axis Replicate when its
// Shard names a dim another axis already names, which drops the placeholder of an axis that splits K (#62347) when N is
// split on another axis, and keeps the product's dim numbers when the bias adds leading dims. The product's label
// cannot simply be renumbered either: an axis only the bias shards would lose its Shard. A valid add can shard the
// product and the bias along one axis only on the same dim; when they name different dims, the product's Shard is the
// bias's (a fused bias's Shard is in the matmul's default label, numbered as the bias numbers its dims), so the bias's
// wins. With both sharded and labels of different mesh ranks, `result` keeps the label it has.
static void relabel_with_bias(
    Tensor& result,
    const tt::tt_metal::TensorTopology& product,
    int product_rank,
    const tt::tt_metal::TensorTopology& bias,
    int bias_rank) {
    using Placement = tt::tt_metal::distributed::MeshMapperConfig::Placement;
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    using Replicate = tt::tt_metal::distributed::MeshMapperConfig::Replicate;
    const int result_rank = static_cast<int>(result.logical_shape().rank());
    auto into_result = [result_rank](int dim, int rank) -> std::optional<int> {
        if (dim < -rank || dim >= rank || rank > result_rank) {
            return std::nullopt;
        }
        return dim < 0 ? dim : dim + (result_rank - rank);
    };
    auto normalized = [result_rank](int dim) { return dim < 0 ? dim + result_rank : dim; };
    auto sharded = [](const tt::tt_metal::TensorTopology& topology) {
        return std::ranges::any_of(
            topology.placements(), [](const Placement& placement) { return std::holds_alternative<Shard>(placement); });
    };
    const bool product_sharded = sharded(product);
    const bool bias_sharded = sharded(bias);
    if (product_sharded && bias_sharded && product.distribution_shape().dims() != bias.distribution_shape().dims()) {
        return;
    }
    ttsl::SmallVector<uint32_t> extents;
    const auto& shape_from =
        bias_sharded && !product_sharded ? bias.distribution_shape() : product.distribution_shape();
    for (size_t axis = 0; axis < shape_from.dims(); ++axis) {
        extents.push_back(shape_from[axis]);
        if (product_sharded && bias_sharded) {
            extents.back() = std::max(extents.back(), bias.distribution_shape()[axis]);
        }
    }
    ttsl::SmallVector<Placement> placements(extents.size(), Replicate{});
    for (size_t axis = 0; axis < extents.size(); ++axis) {
        const auto* product_shard = product_sharded ? std::get_if<Shard>(&product.placements()[axis]) : nullptr;
        const auto* bias_shard = bias_sharded ? std::get_if<Shard>(&bias.placements()[axis]) : nullptr;
        // Out of range only when it came from a fused bias of higher rank, whose own Shard then labels the axis.
        const auto from_product =
            product_shard != nullptr ? into_result(product_shard->dim, product_rank) : std::nullopt;
        if (bias_shard != nullptr) {
            const auto from_bias = into_result(bias_shard->dim, bias_rank);
            if (!from_bias.has_value()) {
                return;
            }
            // Same dim: keep the product's spelling.
            const bool same = from_product.has_value() && normalized(*from_product) == normalized(*from_bias);
            placements[axis] = Shard{same ? *from_product : *from_bias};
        } else if (product_shard != nullptr) {
            if (!from_product.has_value()) {
                return;
            }
            placements[axis] = Shard{*from_product};
        }
    }
    result.update_tensor_topology(tt::tt_metal::TensorTopology(
        tt::tt_metal::distributed::MeshShape(extents), std::move(placements), result.tensor_topology().mesh_coords()));
}

// Torch-style batch broadcasting with a batched B: gives the lower-rank input leading size-1 dims (a view).
std::optional<std::pair<Tensor, Tensor>> align_batch_ranks(const Tensor& input_tensor_a, const Tensor& input_tensor_b) {
    const auto& a_shape = input_tensor_a.logical_shape();
    const auto& b_shape = input_tensor_b.logical_shape();
    const bool ranks_differ_with_batched_b =
        a_shape.rank() >= 2 && b_shape.rank() >= 2 && a_shape.rank() != b_shape.rank() && is_input_batched(b_shape);
    if (!ranks_differ_with_batched_b) {
        return std::nullopt;
    }
    const auto rank = std::max(a_shape.rank(), b_shape.rank());
    auto to_rank = [rank](const Tensor& tensor) {
        auto with_leading_ones = [rank](const ttnn::Shape& shape) {
            ttsl::SmallVector<uint32_t> dims(rank - shape.rank(), 1);
            dims.insert(dims.end(), shape.cbegin(), shape.cend());
            return ttnn::Shape(dims);
        };
        const int old_rank = static_cast<int>(tensor.logical_shape().rank());
        if (old_rank == static_cast<int>(rank)) {
            return tensor;
        }
        auto reshaped =
            ttnn::reshape(tensor, with_leading_ones(tensor.logical_shape()), with_leading_ones(tensor.padded_shape()));
        relabel_reshaped(reshaped, tensor, after_leading_dims_added(old_rank, static_cast<int>(rank) - old_rank));
        return reshaped;
    };
    return std::make_pair(to_rank(input_tensor_a), to_rank(input_tensor_b));
}

}  // namespace detail

std::optional<UnaryWithParam> get_fused_activation(const std::optional<const Activation>& activation) {
    if (!activation.has_value()) {
        return std::nullopt;
    }
    const auto& act = activation.value();
    if (std::holds_alternative<std::string>(act)) {
        return ttnn::operations::unary::utils::string_to_unary_with_param(std::get<std::string>(act));
    }
    return std::get<UnaryWithParam>(act);
}

// The reuse-optimized program factory can fuse a full [M, N] elementwise bias,
// but only when each batch element's matrix is a single block.
// Returns true if and only if `bias` matches that precondition exactly for the given reuse config; every
// other bias (row-vector, etc.) returns false and falls through to a post-processed add.
static bool reuse_config_fuses_full_block_bias(
    const std::optional<const MatmulProgramConfig>& program_config,
    const ttnn::Tensor& input_tensor_a_adjusted,
    const ttnn::Tensor& input_tensor_b_adjusted,
    const ttnn::Tensor& bias,
    const bool transpose_a,
    const bool transpose_b) {
    // The fused reader assumes untransposed operands and an explicit reuse program config.
    if (transpose_a || transpose_b || !program_config.has_value() ||
        !std::holds_alternative<MatmulMultiCoreReuseProgramConfig>(program_config.value())) {
        return false;
    }
    // Bias must broadcast over the batch dim: a single [M, N] block reused across batch elements.
    if (detail::is_input_batched(bias.logical_shape())) {
        return false;
    }
    const auto& cfg = std::get<MatmulMultiCoreReuseProgramConfig>(program_config.value());
    const auto a_tile = utilities::get_matmul_tile(input_tensor_a_adjusted, transpose_a);
    const auto b_tile = utilities::get_matmul_tile(input_tensor_b_adjusted, transpose_b);
    const uint32_t M_t = utilities::get_M_dim(
        utilities::get_matmul_tensor_padded_shape(input_tensor_a_adjusted, transpose_a), a_tile, /*fuse_batch=*/false);
    const uint32_t N_t =
        utilities::get_N_dim(utilities::get_matmul_tensor_padded_shape(input_tensor_b_adjusted, transpose_b), b_tile);
    const uint32_t per_core_M_per_batch = cfg.per_core_M > M_t ? M_t : cfg.per_core_M;

    // Single block per element (N and each element's M fit one block).
    if (N_t != cfg.per_core_N || per_core_M_per_batch != M_t) {
        return false;
    }
    // The bias must be the *full* [M, N] block. Use the LOGICAL shape so a row-vector [1, N] (which
    // pads up to a full tile) is excluded and falls through to a broadcast/post-processed add.
    const auto& bias_logical = bias.logical_shape();
    return static_cast<uint32_t>(bias_logical[-2]) == M_t * a_tile.get_height() &&
           static_cast<uint32_t>(bias_logical[-1]) == N_t * b_tile.get_width();
}

static bool get_post_process_bias(
    const std::optional<const ttnn::Tensor>& bias,
    const std::optional<const MatmulProgramConfig>& program_config,
    const std::optional<const CoreCoord>& user_core_coord,
    const MemoryConfig& output_mem_config,
    const ttnn::Tensor& input_tensor_a_adjusted,
    const ttnn::Tensor& input_tensor_b_adjusted,
    const bool transpose_a,
    const bool transpose_b) {
    // Determine if we should post-process bias based on the program config
    // MatmulMultiCoreProgramConfig doesn't support bias fusion, so we need to apply it as a post-process
    bool post_process_bias = false;
    if (bias.has_value()) {
        // The reuse-optimized factory fuses a full [M, N] bias (broadcast over batch) for a
        // single-block-per-element config; route exactly those to fusion. Everything else (including
        // batched weights with any other bias) falls through to a post-processed add.
        const bool is_reuse_config = program_config.has_value() &&
                                     std::holds_alternative<MatmulMultiCoreReuseProgramConfig>(program_config.value());
        if (reuse_config_fuses_full_block_bias(
                program_config,
                input_tensor_a_adjusted,
                input_tensor_b_adjusted,
                bias.value(),
                transpose_a,
                transpose_b)) {
            return false;
        }
        // A row-broadcastable ([1, N]) bias on the reuse config must be post-processed.
        if (is_reuse_config && utilities::fused_matmul_bias_row_broadcastable(bias)) {
            return true;
        }
        // Fused matmul+bias does not support batched weights; apply bias via add().
        if (detail::is_input_batched(input_tensor_b_adjusted.logical_shape())) {
            return true;
        }
        const auto& bias_tensor = bias.value();
        // Fused matmul+bias does not support batched bias; apply bias via add().
        if (detail::is_input_batched(bias_tensor.logical_shape())) {
            return true;
        }
        // Fused matmul+bias needs a full row of N values; a narrower bias (e.g. [1]) is broadcast via add().
        const auto& bias_logical_shape = bias_tensor.logical_shape();
        const auto& b_logical_shape = input_tensor_b_adjusted.logical_shape();
        const uint32_t bias_width = bias_logical_shape.rank() == 0 ? 1 : bias_logical_shape[-1];
        const uint32_t N = transpose_b ? b_logical_shape[-2] : b_logical_shape[-1];
        if (bias_width < N) {
            return true;
        }
        // Check if bias shape is compatible with kernel fusion
        // Bias fusion requires bias_shape_aligned[-2] == tile_height
        const auto& bias_padded_shape = bias_tensor.padded_shape();
        const auto& tile_shape = input_tensor_a_adjusted.tensor_spec().tile().get_tile_shape();
        uint32_t tile_height = transpose_a ? tile_shape[1] : tile_shape[0];

        // If bias second-to-last dimension doesn't match tile height, must post-process
        if (bias_padded_shape[-2] != tile_height) {
            post_process_bias = true;
        } else if (program_config.has_value()) {
            // Check if the provided program config is MatmulMultiCoreProgramConfig
            post_process_bias = std::holds_alternative<MatmulMultiCoreProgramConfig>(program_config.value());
        } else if (!user_core_coord.has_value()) {
            // When program_config and user_core_coord are not provided, config is auto-generated

            // Special case: L1 memory often leads to MatmulMultiCoreProgramConfig
            // Be conservative and post-process bias for non-DRAM outputs
            if (output_mem_config.buffer_type() != BufferType::DRAM) {
                post_process_bias = true;
            } else if (!input_tensor_a_adjusted.is_sharded()) {
                // For DRAM output, check if all tensors are DRAM interleaved
                bool all_dram_interleaved =
                    input_tensor_a_adjusted.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                    input_tensor_b_adjusted.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                    output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                    input_tensor_a_adjusted.memory_config().buffer_type() == BufferType::DRAM &&
                    input_tensor_b_adjusted.memory_config().buffer_type() == BufferType::DRAM;

                // If not all DRAM interleaved, MatmulMultiCoreProgramConfig is more likely
                if (!all_dram_interleaved) {
                    post_process_bias = true;
                }
            }
        }
    }
    return post_process_bias;
}

// Of the auto-selected program configs, only 2D multicast reads an ND-sharded B, and only from DRAM.
// With a sharded A, or a batched B and a user core grid, the config lookup itself reads B's 2D shard spec.
static bool auto_config_reads_nd_dram_b(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    const std::optional<const ttnn::Tensor>& bias,
    const ttnn::prim::MatmulParams& parameters,
    const std::optional<ttnn::Tensor>& optional_output_tensor) {
    if (input_tensor_b.memory_config().buffer_type() != BufferType::DRAM || input_tensor_a.is_sharded() ||
        (detail::is_input_batched(input_tensor_b.logical_shape()) && parameters.user_core_coord.has_value())) {
        return false;
    }
    auto matmul_struct =
        ttnn::prim::create_matmul_attributes(input_tensor_a, input_tensor_b, parameters, {optional_output_tensor});
    const uint32_t bias_single_tile_size =
        bias.has_value() ? tt::tile_size(datatype_to_dataformat_converter(bias->dtype())) : 0;
    return std::holds_alternative<MatmulMultiCoreReuseMultiCastProgramConfig>(get_program_config(
        input_tensor_a,
        input_tensor_b,
        parameters.transpose_a,
        parameters.transpose_b,
        bias_single_tile_size,
        matmul_struct));
}

static bool has_tiles_past_default_grid(const ttnn::Tensor& tensor) {
    if (tensor.layout() != Layout::TILE) {
        return false;
    }
    const auto default_padded_shape =
        tt::tt_metal::TensorSpec(
            tensor.logical_shape(),
            tt::tt_metal::TensorLayout(tensor.dtype(), tensor.tensor_spec().page_config(), MemoryConfig{}))
            .padded_shape();
    return tensor.padded_shape() != default_padded_shape;
}

// The rebuild goes through the default-tile tilize of an interleaved device tensor, so a sharded, host or tiny-tile
// operand stays as it is.
static bool can_rebuild_on_default_tile_grid(const ttnn::Tensor& tensor) {
    return tensor.layout() == Layout::TILE && tensor.storage_type() == StorageType::DEVICE && !tensor.is_sharded() &&
           tensor.tensor_spec().tile().get_height() == tt::constants::TILE_HEIGHT &&
           tensor.tensor_spec().tile().get_width() == tt::constants::TILE_WIDTH;
}

// Matmul walks an interleaved TILE operand's tiles on the default tile grid of its logical shape and takes its
// tile counts from the padded shape. An operand whose padded shape has whole tiles past that grid (e.g. from
// tilize_with_val_padding) is returned rebuilt on it; nullopt means the operand can be used as is.
static std::optional<ttnn::Tensor> rebuilt_on_default_tile_grid(
    const ttnn::Tensor& tensor, const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    if (!can_rebuild_on_default_tile_grid(tensor)) {
        return std::nullopt;
    }
    const auto& logical = tensor.logical_shape();
    const auto& padded = tensor.padded_shape();
    const auto& tile = tensor.tensor_spec().tile();
    const auto within_one_tile = [&] {
        if (logical.rank() < 2 || padded.rank() != logical.rank() || padded[-1] - logical[-1] >= tile.get_width() ||
            padded[-2] - logical[-2] >= tile.get_height()) {
            return false;
        }
        for (int i = 0; i < static_cast<int>(logical.rank()) - 2; ++i) {
            if (padded[i] != logical[i]) {
                return false;
            }
        }
        return true;
    };
    if (within_one_tile()) {
        return std::nullopt;
    }
    if (!has_tiles_past_default_grid(tensor)) {
        return std::nullopt;
    }
    // The rebuild folds dims 0..rank-4 into one batch, which only keeps the logical batches in order when the dims
    // between the first and the last four are unpadded.
    for (int i = 1; i + 4 <= static_cast<int>(logical.rank()); ++i) {
        TT_FATAL(
            padded[i] == logical[i],
            "matmul: an operand padded in batch dim {} (padded shape {}, logical shape {}) is not supported; only the "
            "first batch dim and the last three dims may carry whole padding tiles at rank > 4",
            i,
            padded,
            logical);
    }
    // The rebuild's kernels run on the matmul's sub-device.
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grid;
    if (sub_device_id.has_value()) {
        auto* device = tensor.device();
        TT_FATAL(device != nullptr, "matmul: rebuilding an operand requires an allocated device tensor");
        sub_core_grid = device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, *sub_device_id);
    }
    return ttnn::reshape(
        tensor, tensor.logical_shape(), std::nullopt, std::nullopt, ttnn::TileReshapeMapMode::CACHE, sub_core_grid);
}

static ttnn::Tensor bound_matmul(
    const ttnn::Tensor& input_tensor_a,
    const ttnn::Tensor& input_tensor_b,
    const std::optional<const ttnn::Tensor>& bias,
    ttnn::prim::MatmulParams& parameters,
    std::optional<ttnn::Tensor>& optional_output_tensor) {
    utilities::resolve_activation_conflict(parameters);

    if (input_tensor_a.logical_shape().rank() == 0 || input_tensor_b.logical_shape().rank() == 0) [[unlikely]] {
        TT_THROW(
            "ttnn.matmul: Both arguments to matmul need to be at least 1D, but got shapes {} and {}",
            input_tensor_a.logical_shape(),
            input_tensor_b.logical_shape());
    }

    // An operand that can't be rebuilt keeps its tile grid, so its peers keep theirs too: rebuilding only one side of
    // the shared K (or N, for the bias) dim would leave the operands with different tile counts along it. An explicit
    // program config is sized for the operands' padded shapes, so with one they are all used as given too.
    const auto kept_past_default_grid = [](const ttnn::Tensor& tensor) {
        return !can_rebuild_on_default_tile_grid(tensor) && has_tiles_past_default_grid(tensor);
    };
    // The rebuild goes through untilize and tilize, which read and write a tile as if it were not transposed. Kept as
    // it is, a transposed-tile operand would be read on the wrong tile grid. Either way the product would be wrong.
    const auto check_not_transposed_past_default_grid = [](const ttnn::Tensor& tensor, const char* name) {
        const auto& tile = tensor.tensor_spec().tile();
        TT_FATAL(
            !(tensor.layout() == Layout::TILE && (tile.get_transpose_within_face() || tile.get_transpose_of_faces()) &&
              has_tiles_past_default_grid(tensor)),
            "matmul: {} has transposed tiles and whole padding tiles past its logical shape (padded shape {}, logical "
            "shape {}), which is not supported; give it the default padding",
            name,
            tensor.padded_shape(),
            tensor.logical_shape());
    };
    if (!parameters.program_config.has_value()) {
        check_not_transposed_past_default_grid(input_tensor_a, "input_tensor_a");
        check_not_transposed_past_default_grid(input_tensor_b, "input_tensor_b");
        if (bias.has_value()) {
            check_not_transposed_past_default_grid(*bias, "bias");
        }
    }
    if (!parameters.program_config.has_value() && !kept_past_default_grid(input_tensor_a) &&
        !kept_past_default_grid(input_tensor_b) && !(bias.has_value() && kept_past_default_grid(*bias))) {
        const auto a = rebuilt_on_default_tile_grid(input_tensor_a, parameters.sub_device_id);
        const auto b = rebuilt_on_default_tile_grid(input_tensor_b, parameters.sub_device_id);
        const auto c = bias.has_value() ? rebuilt_on_default_tile_grid(*bias, parameters.sub_device_id) : std::nullopt;
        if (a.has_value() || b.has_value() || c.has_value()) {
            return bound_matmul(
                a.value_or(input_tensor_a),
                b.value_or(input_tensor_b),
                c.has_value() ? std::optional<const Tensor>(*c) : bias,
                parameters,
                optional_output_tensor);
        }
    }

    // Auto-generated program configs read a sharded operand's 2D shard spec, which an ND shard spec
    // only has when its shards flatten to a height-, width- or block-sharded layout.
    if (!parameters.program_config.has_value()) {
        const auto lacks_2d_shard_spec = [](const Tensor& t) { return t.is_sharded() && !t.shard_spec().has_value(); };
        if (lacks_2d_shard_spec(input_tensor_a) || lacks_2d_shard_spec(input_tensor_b)) {
            const auto to_dram = [](const Tensor& t) {
                return ttnn::to_memory_config(t, ttnn::DRAM_MEMORY_CONFIG, std::nullopt);
            };
            const bool move_a = lacks_2d_shard_spec(input_tensor_a);
            const Tensor a = move_a ? to_dram(input_tensor_a) : input_tensor_a;
            const bool move_b =
                lacks_2d_shard_spec(input_tensor_b) &&
                !auto_config_reads_nd_dram_b(a, input_tensor_b, bias, parameters, optional_output_tensor);
            if (move_a || move_b) {
                return bound_matmul(
                    a, move_b ? to_dram(input_tensor_b) : input_tensor_b, bias, parameters, optional_output_tensor);
            }
        }
    }

    if (input_tensor_a.is_sharded() || input_tensor_b.is_sharded()) {
        TT_FATAL(
            !parameters.user_fused_activation.has_value(),
            "Sharded matmul run with {} activation: this should be placed in the program config's fused_activation "
            "field",
            parameters.user_fused_activation.value().op_type);
    }

    // Check for zero volume tensors
    if (input_tensor_a.logical_volume() == 0 || input_tensor_b.logical_volume() == 0) [[unlikely]] {
        return detail::handle_zero_volume_matmul(
            input_tensor_a,
            input_tensor_b,
            parameters.output_mem_config,
            parameters.output_dtype,
            parameters.transpose_a,
            parameters.transpose_b,
            bias);
    }

    if (auto aligned = detail::align_batch_ranks(input_tensor_a, input_tensor_b)) {
        return bound_matmul(aligned->first, aligned->second, bias, parameters, optional_output_tensor);
    }

    //----------------------------------------------------------------------------------------------
    // The following code is replicated from matmul_op.cpp and helps determine the program config
    auto matmul_struct =
        ttnn::prim::create_matmul_attributes(input_tensor_a, input_tensor_b, parameters, {optional_output_tensor});

    uint32_t bias_single_tile_size = 0;
    if (bias.has_value()) {
        auto bias_data_format = datatype_to_dataformat_converter(bias.value().dtype());
        bias_single_tile_size = tt::tile_size(bias_data_format);
    }
    MatmulProgramConfig chosen_program_config = get_program_config(
        input_tensor_a,
        input_tensor_b,
        parameters.transpose_a,
        parameters.transpose_b,
        bias_single_tile_size,
        matmul_struct);
    //----------------------------------------------------------------------------------------------

    // Decide if we need to manually transpose or if the program config will handle it
    bool needs_manual_transpose =
        !(std::holds_alternative<MatmulMultiCoreReuseMultiCast1DProgramConfig>(chosen_program_config) ||
          std::holds_alternative<MatmulMultiCoreReuseMultiCastProgramConfig>(chosen_program_config) ||
          std::holds_alternative<MatmulMultiCoreReuseProgramConfig>(chosen_program_config));
    bool needs_manual_transpose_a = parameters.transpose_a && needs_manual_transpose;
    bool needs_manual_transpose_b = parameters.transpose_b && needs_manual_transpose;

    const auto& input_tensor_a_adjusted = needs_manual_transpose_a
                                              ? ttnn::transpose(input_tensor_a, -1, -2, input_tensor_a.memory_config())
                                              : input_tensor_a;

    ttnn::Tensor input_tensor_b_adjusted = input_tensor_b;
    if (input_tensor_b.logical_shape().rank() == 1) {
        input_tensor_b_adjusted = ttnn::reshape(input_tensor_b, ttnn::Shape({input_tensor_b.logical_shape()[-1], 1}));
        detail::relabel_reshaped(
            input_tensor_b_adjusted, input_tensor_b, detail::after_trailing_dim_changed(/*rank=*/1, /*delta=*/1));
    } else if (needs_manual_transpose_b) {
        input_tensor_b_adjusted = ttnn::transpose(input_tensor_b, -1, -2, input_tensor_b.memory_config());
    }

    // The output shape below is computed from the untransposed inputs, so it needs the caller's flags.
    const bool transpose_a_requested = parameters.transpose_a;
    const bool transpose_b_requested = parameters.transpose_b;
    // We need to change the transpose_a and transpose_b flags if we manually transposed
    // the input tensors
    if (needs_manual_transpose_a) {
        parameters.transpose_a = false;
    }
    if (needs_manual_transpose_b) {
        parameters.transpose_b = false;
    }

    bool post_process_bias = get_post_process_bias(
        bias,
        parameters.program_config,
        parameters.user_core_coord,
        parameters.output_mem_config,
        input_tensor_a_adjusted,
        input_tensor_b_adjusted,
        parameters.transpose_a,
        parameters.transpose_b);
    // A 1D b is reshaped to [K, 1], so the output's meaningful dim is M, not N; the fused kernel would
    // add bias[0] to every element. Apply a multi-element bias after the output is reshaped back instead.
    if (bias.has_value() && input_tensor_b.logical_shape().rank() == 1) {
        const auto& bias_shape = bias->logical_shape();
        if (bias_shape.rank() > 0 && bias_shape[-1] > 1) {
            post_process_bias = true;
        }
    }

    // A fused activation runs in the kernel, before a post-processed bias. With a post-processed bias, take
    // the program config's fused_activation out of the kernel and apply it after the bias, followed by the
    // activation argument, which a user core grid would also fuse.
    std::vector<unary::EltwiseUnaryWithParam> trailing_activations;
    if (post_process_bias && parameters.program_config.has_value()) {
        MatmulProgramConfig program_config = parameters.program_config.value();
        std::visit(
            [&](auto& config) {
                if constexpr (requires { config.fused_activation; }) {
                    if (config.fused_activation.has_value()) {
                        trailing_activations.push_back(
                            utilities::with_fused_activation_defaults(config.fused_activation.value()));
                        config.fused_activation = std::nullopt;
                    }
                }
            },
            program_config);
        parameters.program_config = program_config;
    }
    if (parameters.user_fused_activation.has_value() &&
        (!parameters.user_core_coord.has_value() || post_process_bias)) {
        trailing_activations.push_back(
            utilities::with_fused_activation_defaults(parameters.user_fused_activation.value()));
        parameters.user_fused_activation = std::nullopt;
    }

    std::optional<Tensor> matmul_output_tensor = optional_output_tensor;
    if (post_process_bias && optional_output_tensor.has_value() &&
        optional_output_tensor->logical_shape().volume() !=
            utilities::compute_matmul_output_shape(
                input_tensor_a_adjusted, input_tensor_b_adjusted, parameters.transpose_a, parameters.transpose_b)
                .volume()) {
        matmul_output_tensor = std::nullopt;
    }

    auto attributes = ttnn::prim::create_matmul_attributes(
        input_tensor_a_adjusted, input_tensor_b_adjusted, parameters, {matmul_output_tensor});

    // Opt-in (ttnn.CONFIG.matmul_model_config): the matmul config model chooses the program config, once per matmul,
    // for the inputs, bias and attributes the device op gets. The compute kernel config stays the one resolved above
    // without a program config; nullopt keeps the default selection (prim::matmul's get_program_config). With the
    // flag off nothing but the flag is read.
    if (ttnn::CONFIG.get<"matmul_model_config">() && !attributes.program_config.has_value()) {
        attributes.program_config = model::model_program_config(
            input_tensor_a_adjusted,
            input_tensor_b_adjusted,
            post_process_bias ? std::nullopt : bias,
            matmul_output_tensor,
            attributes);
    }

    auto output_tensor = ttnn::prim::matmul(
                             input_tensor_a_adjusted,
                             input_tensor_b_adjusted,
                             post_process_bias ? std::nullopt : bias,
                             matmul_output_tensor,
                             attributes)
                             .at(0);

    if (input_tensor_b.logical_shape().rank() == 1) [[unlikely]] {
        const Tensor matmul_result = output_tensor;
        output_tensor = ttnn::reshape(
            output_tensor,
            utilities::compute_matmul_output_shape(
                input_tensor_a, input_tensor_b, transpose_a_requested, transpose_b_requested));
        // [..., M, 1] -> [..., M]: an M Shard counted from the end moves from -2 to -1.
        const int result_rank = static_cast<int>(matmul_result.logical_shape().rank());
        if (static_cast<int>(output_tensor.logical_shape().rank()) == result_rank - 1) {
            detail::relabel_reshaped(
                output_tensor, matmul_result, detail::after_trailing_dim_changed(result_rank, /*delta=*/-1));
        }
    }

    // Apply bias as post-processing if needed
    if (post_process_bias) {
        // binary_ng broadcasts only up to rank 6, so for an unbatched bias the batch dims are folded into one.
        auto fold_batch = [](const Tensor& tensor) {
            const auto& logical = tensor.logical_shape();
            const auto& padded = tensor.padded_shape();
            const uint32_t batch = logical.volume() / (logical[-2] * logical[-1]);
            return ttnn::reshape(
                tensor, ttnn::Shape({batch, logical[-2], logical[-1]}), ttnn::Shape({batch, padded[-2], padded[-1]}));
        };
        const bool fold = output_tensor.logical_shape().rank() > 6 && !detail::is_input_batched(bias->logical_shape());
        // A copy of the product's label: the add may write into a buffer that shares it.
        const tt::tt_metal::TensorTopology product_topology = output_tensor.tensor_topology();
        const int product_rank = static_cast<int>(output_tensor.logical_shape().rank());
        std::optional<Tensor> add_output_tensor = optional_output_tensor;
        Tensor add_bias = bias.value();
        if (fold) {
            output_tensor = fold_batch(output_tensor);
            if (add_output_tensor.has_value()) {
                add_output_tensor = fold_batch(*add_output_tensor);
            }
            if (add_bias.logical_shape().rank() > 2) {
                add_bias = fold_batch(add_bias);
            }
        }
        output_tensor = ttnn::add(
            output_tensor,
            add_bias,
            /*output_dtype=*/std::nullopt,
            optional_output_tensor.has_value() ? optional_output_tensor->memory_config()
                                               : output_tensor.memory_config(),
            add_output_tensor);
        // The add's default label renumbers nothing and drops a repeated dim (see relabel_with_bias). The batch dims
        // folded for a rank above 6 have no per-dim label to merge, so that case keeps it.
        if (!fold) {
            detail::relabel_with_bias(
                output_tensor,
                product_topology,
                product_rank,
                bias->tensor_topology(),
                static_cast<int>(bias->logical_shape().rank()));
        }
    }

    const auto& matmul_shape = utilities::compute_matmul_output_shape(
        input_tensor_a, input_tensor_b, transpose_a_requested, transpose_b_requested);

    ttnn::Shape result_shape = (bias.has_value()) ? utilities::compute_matmul_with_bias_output_shape(
                                                        matmul_shape, bias.value().logical_shape())
                                                  : matmul_shape;

    if (optional_output_tensor.has_value()) {
        const auto& desired_shape = optional_output_tensor->logical_shape();
        uint64_t desired_vol = optional_output_tensor->logical_shape().volume();
        uint64_t current_vol = std::accumulate(result_shape.begin(), result_shape.end(), 1ULL, std::multiplies<>());

        TT_FATAL(desired_vol == current_vol, "Invalid optional output tensor");

        output_tensor = ttnn::reshape(output_tensor, desired_shape);

    } else if (bias.has_value()) {
        const Tensor unreshaped = output_tensor;
        output_tensor = ttnn::reshape(output_tensor, result_shape);
        // A bias of higher rank than the product adds leading dims of size 1. A fused bias's Shards are already in the
        // product's label, numbered as the bias numbers its dims, so the label is merged from the product's and the
        // bias's, not shifted (a post-processed bias already left the result at this rank).
        const auto& before = unreshaped.logical_shape();
        const int added = static_cast<int>(result_shape.rank()) - static_cast<int>(before.rank());
        if (added > 0 && std::equal(before.cbegin(), before.cend(), result_shape.cbegin() + added)) {
            detail::relabel_with_bias(
                output_tensor,
                unreshaped.tensor_topology(),
                static_cast<int>(before.rank()),
                bias->tensor_topology(),
                static_cast<int>(bias->logical_shape().rank()));
        }
    }

    // One op each: some activations run in a dedicated kernel and cannot share a unary chain.
    for (const auto& activation : trailing_activations) {
        output_tensor =
            ttnn::unary_chain(output_tensor, {activation}, output_tensor.memory_config(), optional_output_tensor);
    }

    return output_tensor;
}

Tensor matmul(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const bool transpose_a,
    const bool transpose_b,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const DataType> dtype,
    const std::optional<const MatmulProgramConfig>& program_config,
    const std::optional<const Activation>& activation,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const CoreGrid> core_grid,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    std::optional<Tensor> optional_output_tensor,
    const std::optional<const GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const PrefetcherPipeList& prefetcher_pipes) {
    std::optional<CoreCoord> user_core_coord;
    if (core_grid.has_value()) {
        user_core_coord = CoreCoord(core_grid->x, core_grid->y);
    }
    bool user_run_batched = detail::is_input_batched(input_tensor_b.logical_shape());
    const bool untilize_out =
        program_config.has_value() &&
                std::holds_alternative<MatmulMultiCoreReuseMultiCast1DProgramConfig>(program_config.value())
            ? std::get<MatmulMultiCoreReuseMultiCast1DProgramConfig>(program_config.value()).untilize_out
            : false;
    auto matmul_params = ttnn::prim::MatmulParams{
        program_config,
        /*bcast_batch=*/std::nullopt,
        memory_config.has_value() ? memory_config.value() : ttnn::DRAM_MEMORY_CONFIG,
        dtype,
        compute_kernel_config,
        untilize_out,
        user_core_coord,
        get_fused_activation(activation),
        user_run_batched,
        transpose_a,
        transpose_b,
        output_tile,
        global_cb,
        sub_device_id,
        prefetcher_pipes};

    return bound_matmul(
        input_tensor_a,
        input_tensor_b,
        /*bias=*/std::nullopt,
        matmul_params,
        optional_output_tensor);
}

Tensor linear(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const std::optional<const Tensor>& bias,
    const bool transpose_a,
    const bool transpose_b,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const DataType> dtype,
    const std::optional<const MatmulProgramConfig>& program_config,
    const std::optional<const Activation>& activation,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const CoreGrid> core_grid,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    std::optional<ttnn::Tensor> optional_output_tensor,
    const std::optional<const GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const PrefetcherPipeList& prefetcher_pipes,
    std::optional<uint32_t> in0_column_offset) {
    // Checked before the program config is chosen: an auto-selected config would see mismatched K.
    TT_FATAL(
        !in0_column_offset.has_value() ||
            (program_config.has_value() &&
             std::holds_alternative<MatmulMultiCoreReuseMultiCastProgramConfig>(program_config.value())),
        "in0_column_offset requires a MatmulMultiCoreReuseMultiCastProgramConfig");
    std::optional<CoreCoord> user_core_coord;
    if (core_grid.has_value()) {
        user_core_coord = CoreCoord(core_grid->x, core_grid->y);
    }
    bool user_run_batched = detail::is_input_batched(input_tensor_b.logical_shape());

    auto matmul_params = ttnn::prim::MatmulParams{
        program_config,
        /*bcast_batch=*/std::nullopt,
        memory_config.has_value() ? memory_config.value() : ttnn::DRAM_MEMORY_CONFIG,
        dtype,
        compute_kernel_config,
        /*untilize_out=*/false,
        user_core_coord,
        get_fused_activation(activation),
        user_run_batched,
        transpose_a,
        transpose_b,
        output_tile,
        global_cb,
        sub_device_id,
        prefetcher_pipes,
        in0_column_offset};
    return bound_matmul(input_tensor_a, input_tensor_b, bias, matmul_params, optional_output_tensor);
}

std::vector<Tensor> matmul_batched_weights(
    const Tensor& input_tensor_a,
    const std::vector<Tensor>& input_tensors_b,
    const bool transpose_a,
    const bool transpose_b,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const DataType> dtype,
    const std::optional<const MatmulProgramConfig>& program_config,
    const std::optional<const Activation>& activation,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const CoreGrid> core_grid,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<const GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    TT_FATAL(transpose_a == false, "cannot transpose A in batched matmul");
    TT_FATAL(transpose_b == false, "cannot transpose B in batched matmul");
    TT_FATAL(memory_config.has_value(), "memory_config must be provided");
    TT_FATAL(program_config.has_value(), "program_config must be provided");
    TT_FATAL(!activation.has_value(), "activation must not be provided");
    TT_FATAL(!core_grid.has_value(), "core_grid must not be provided");
    TT_FATAL(!output_tile.has_value(), "output_tile must not be provided");
    TT_FATAL(!optional_output_tensor.has_value(), "optional_output_tensor must not be provided");
    TT_FATAL(global_cb.has_value(), "global_cb must be provided");
    TT_FATAL(sub_device_id.has_value(), "sub_device_id must be provided");

    std::vector<Tensor> input_tensors = input_tensors_b;
    input_tensors.insert(input_tensors.begin(), input_tensor_a);

    auto parameters = ttnn::prim::MatmulParams{
        program_config,
        /*bcast_batch=*/std::nullopt,
        memory_config.has_value() ? memory_config.value() : ttnn::DRAM_MEMORY_CONFIG,
        dtype,
        compute_kernel_config,
        /*untilize_out=*/false,
        /*user_core_coord*/ std::nullopt,
        get_fused_activation(activation),
        /*user_run_batched=*/false,
        transpose_a,
        transpose_b,
        output_tile,
        global_cb,
        sub_device_id};

    return ttnn::prim::matmul(
        input_tensors,
        optional_output_tensor,
        ttnn::prim::create_matmul_attributes(input_tensor_a, input_tensors_b[0], parameters, {optional_output_tensor}));
}

void addmm_validate(
    const Tensor& input_tensor, const Tensor& mat1_tensor, const Tensor& mat2_tensor, float alpha, float beta) {
    TT_FATAL(alpha != 0.0, "alpha parameter cannot be 0");

    if (beta != 0.0) {
        const auto& input_shape = input_tensor.logical_shape();
        const auto& mat1_shape = mat1_tensor.logical_shape();
        const auto& mat2_shape = mat2_tensor.logical_shape();

        TT_FATAL(
            input_shape[0] == mat1_shape[0] && input_shape[1] == mat2_shape[1],
            "input_tensor must have shape matching one of result of mat1_tensor @ mat2_tensor");

        auto idtype = input_tensor.dtype();
        TT_FATAL(
            idtype == DataType::BFLOAT16 || idtype == DataType::FLOAT32 || idtype == DataType::BFLOAT8_B,
            "only ttnn.bfloat16, ttnn.float32 and ttnn.bfloat8_b types are supported for input_tensor");
    }

    auto m1type = mat1_tensor.dtype();
    TT_FATAL(
        m1type == DataType::BFLOAT16 || m1type == DataType::FLOAT32 || m1type == DataType::BFLOAT8_B,
        "only ttnn.bfloat16, ttnn.float32 and ttnn.bfloat8_b types are supported for mat1_tensor");

    auto m2type = mat2_tensor.dtype();
    TT_FATAL(
        m2type == DataType::BFLOAT16 || m2type == DataType::FLOAT32 || m2type == DataType::BFLOAT8_B,
        "only ttnn.bfloat16, ttnn.float32 and ttnn.bfloat8_b types are supported for mat2_tensor");
}

Tensor addmm(
    const Tensor& input_tensor,
    const Tensor& mat1_tensor,
    const Tensor& mat2_tensor,
    float alpha,
    float beta,
    const std::optional<const MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    const std::optional<const MatmulProgramConfig>& program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    std::optional<const CoreGrid> core_grid,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    std::optional<Tensor> optional_output_tensor) {
    TT_FATAL(!output_tile.has_value(), "output_tile must not be provided");

    std::optional<CoreCoord> user_core_coord;
    if (core_grid.has_value()) {
        user_core_coord = CoreCoord(core_grid->x, core_grid->y);
    }

    addmm_validate(input_tensor, mat1_tensor, mat2_tensor, alpha, beta);

    auto matmul_params = ttnn::prim::MatmulParams{
        program_config,
        std::nullopt,
        memory_config.has_value() ? memory_config.value() : ttnn::DRAM_MEMORY_CONFIG,
        dtype,
        compute_kernel_config,
        /*untilize_out=*/false,
        /*user_core_coord=*/user_core_coord,
        /*user_fused_activation=*/std::nullopt,
        /*user_run_batched=*/false,
        /*transpose_a=*/false,
        /*transpose_b=*/false,
        output_tile,
        /*global_cb=*/std::nullopt,
        /*sub_device_id=*/std::nullopt};
    auto out_tensor = bound_matmul(mat1_tensor, mat2_tensor, std::nullopt, matmul_params, optional_output_tensor);

    if (alpha != 1.0) {
        multiply_(out_tensor, alpha);
    }

    if (beta != 0.0) {
        auto add_tensor = beta != 1.0 ? multiply(input_tensor, beta, out_tensor.dtype()) : input_tensor;
        // The matmul output dtype can differ from input_tensor's dtype when `dtype` overrides it.
        // binary_ng's in-place add requires both operands to share a dtype
        if (add_tensor.dtype() != out_tensor.dtype()) {
            add_tensor = ttnn::typecast(add_tensor, out_tensor.dtype());
        }
        add_(out_tensor, add_tensor);
    }

    return out_tensor;
}

std::string matmul_model_last_pick() { return model::last_pick(); }

Tensor sparse_matmul(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const Tensor& sparsity,
    const MatmulProgramConfig& program_config,
    const std::optional<uint32_t> nnz,
    bool is_input_a_sparse,
    bool is_input_b_sparse,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<const DataType> dtype,
    const std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<const CoreGrid> core_grid,
    const std::optional<const tt::tt_metal::Tile>& output_tile,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<const GlobalCircularBuffer>& global_cb,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    const std::optional<Tensor>& indices,
    const std::optional<Tensor>& bias,
    const PrefetcherPipeList& prefetcher_pipes) {
    std::optional<CoreCoord> user_core_coord =
        core_grid.has_value() ? std::make_optional(CoreCoord(core_grid->x, core_grid->y)) : std::nullopt;

    return ttnn::prim::sparse_matmul(
               input_tensor_a,
               input_tensor_b,
               sparsity,
               optional_output_tensor,
               nnz,
               is_input_a_sparse,
               is_input_b_sparse,
               memory_config,
               dtype,
               program_config,
               compute_kernel_config,
               user_core_coord,
               output_tile,
               global_cb,
               sub_device_id,
               indices,
               bias,
               prefetcher_pipes)
        .at(0);
}

}  // namespace ttnn::operations::matmul

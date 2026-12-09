// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/ternary/ternary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/experimental/reduction/fast_reduce_nc/fast_reduce_nc.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op.hpp"
#include "ttnn/operations/reduction/reduction_common/reduction_common.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/reduction/generic/device/welford_reduce_device_operation.hpp"
#include "ttnn/operations/data_movement/permute/permute.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

#include <tt_stl/small_vector.hpp>

#include <algorithm>
#include <bit>
#include <iterator>
#include <cmath>
#include <numeric>

namespace ttnn::operations::reduction {

// Does not support ReduceType::Prod (handled separately in prod.cpp) or ReduceType::Std/Var (handled by std_var_impl).
template <reduction_common::ReduceType reduce_type>
Tensor reduce(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg = std::nullopt,
    bool keepdim = false,
    const std::optional<MemoryConfig>& memory_config_arg = std::nullopt,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    float scalar = 1.0f,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    bool fast_and_approximate_mode = false,
    const std::optional<Layout>& output_layout = std::nullopt);


static void validate_output_layout(DataType dtype, const std::optional<Layout>& output_layout) {
    TT_FATAL(
        output_layout != Layout::ROW_MAJOR || (!tt::tt_metal::is_block_float(dtype) && !tt::tt_metal::is_mx(dtype)),
        "output_layout=ROW_MAJOR is not supported for a {} result: block-float formats only exist in "
        "TILE layout (as do the MX formats), so honoring the request would silently widen the dtype to "
        "BFLOAT16. Reduce to TILE and typecast explicitly if a row-major result is needed.",
        dtype);
}

// Honor an output-layout request the device path could not satisfy natively (e.g. a tilized reduce
// asked for ROW_MAJOR); a no-op when the path already emitted the requested layout.
static Tensor convert_output_layout(const Tensor& tensor, const std::optional<Layout>& output_layout) {
    if (!output_layout.has_value() || tensor.layout() == *output_layout) {
        return tensor;
    }
    validate_output_layout(tensor.dtype(), output_layout);
    return ttnn::to_layout(tensor, *output_layout);
}

static Tensor write_to_output(
    const Tensor& result,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const char* op_name) {
    if (!output.has_value()) {
        return result;
    }
    // The copy into output runs on the full grid.
    TT_FATAL(!sub_core_grids.has_value(), "{} does not support output together with sub_core_grids", op_name);
    TT_FATAL(
        output->logical_shape() == result.logical_shape(),
        "{} output shape {} does not match the reduced shape {}",
        op_name,
        output->logical_shape(),
        result.logical_shape());
    TT_FATAL(
        output->layout() == result.layout(),
        "{} output layout {} does not match the result layout {}",
        op_name,
        output->layout(),
        result.layout());
    return ttnn::assign(result, *output);
}

// input_shape has original shape while output_shape has reduction applied and last 2 dims padded.
// Need to get slice parameters based on the minimum of the two shapes.
std::tuple<ttsl::SmallVector<int>, ttsl::SmallVector<int>, ttsl::SmallVector<int>> get_slice_parameters(
    Shape input_shape, Shape output_shape) {
    ttsl::SmallVector<int> start{}, end{}, step{};
    TT_FATAL(
        input_shape.size() == output_shape.size(),
        "Input shape size {} and output shape size {} need to be equal.",
        input_shape.size(),
        output_shape.size());
    for (int i = 0; i < input_shape.size(); i++) {
        start.push_back(0);
        end.push_back(std::min(input_shape[i], output_shape[i]));
        step.push_back(1);
    }
    return {start, end, step};
}

std::pair<ttsl::SmallVector<int>, ttsl::SmallVector<int>> split_height_width_dims(
    const ttsl::SmallVector<int>& dim, const Tensor& input_tensor_arg) {
    ttsl::SmallVector<int> non_height_width_dims{}, height_width_dims{};
    const auto& input_shape = input_tensor_arg.logical_shape();
    int rank = input_shape.size();
    for (int d : dim) {
        if (d >= (rank - 2)) {
            height_width_dims.push_back(d);
        } else {
            non_height_width_dims.push_back(d);
        }
    }
    return {non_height_width_dims, height_width_dims};
}

float get_pad_value(
    reduction_common::ReduceType reduce_type, tt::tt_metal::DataType dtype = tt::tt_metal::DataType::FLOAT32) {
    // Prod reduction is handled separately in prod.cpp.
    TT_FATAL(reduce_type != reduction_common::ReduceType::Prod, "Prod reduction is not supported");

    // INT32 max/min: pad_value flows through float-typed pad APIs (transpose / permute /
    // tilize_with_val_padding / fill_pad), and static_cast<uint32_t>(±inf) is UB.
    // We therefore carry the int32 sentinel as the float's bit pattern; the data-movement
    // ops use bit_cast<uint32_t> on the INT32 branch to recover the original int32 bits.
    if (dtype == tt::tt_metal::DataType::INT32) {
        if (reduce_type == reduction_common::ReduceType::Max) {
            // SFPU int32 MAX reduce can return an incorrect maximum when the INT32_MIN bit pattern (0x80000000)
            // appears in padded lanes; use INT32_MIN + 1 instead.
            return std::bit_cast<float>(static_cast<uint32_t>(0x80000001u));  // INT32_MIN + 1
        }
        if (reduce_type == reduction_common::ReduceType::Min) {
            return std::bit_cast<float>(static_cast<uint32_t>(0x7FFFFFFFu));  // INT32_MAX
        }
        return 0.0f;
    }
    // For UINT32, Max and Sum pad with 0. Min pads with UINT32_MAX, carried as a bit pattern like INT32.
    if (dtype == tt::tt_metal::DataType::UINT32) {
        if (reduce_type == reduction_common::ReduceType::Min) {
            return std::bit_cast<float>(static_cast<uint32_t>(0xFFFFFFFFu));  // UINT32_MAX
        }
        return 0.0f;
    }

    return reduce_type == reduction_common::ReduceType::Max
               ? -std::numeric_limits<float>::infinity()
               : (reduce_type == reduction_common::ReduceType::Min ? std::numeric_limits<float>::infinity() : 0);
}

Tensor adjust_shape(
    const Tensor& tensor,
    const Shape& input_shape,
    bool keepdim,
    const ttsl::SmallVector<int>& height_width_dims,
    const ttsl::SmallVector<int>& non_height_width_dims) {
    ttsl::SmallVector<uint32_t> output_shape;
    for (int axis = 0; axis < input_shape.size(); axis++) {
        bool in_height_width_dims =
            std::find(height_width_dims.begin(), height_width_dims.end(), axis) != height_width_dims.end();
        bool in_non_height_width_dims =
            std::find(non_height_width_dims.begin(), non_height_width_dims.end(), axis) != non_height_width_dims.end();
        if (in_height_width_dims || in_non_height_width_dims) {
            if (keepdim) {
                output_shape.push_back(1);
            }
        } else {
            // Get the shape for the output tensor
            output_shape.push_back(input_shape[axis]);
        }
    }
    auto output_tensor = ttnn::reshape(tensor, ttnn::Shape{output_shape});
    return output_tensor;
}

template <reduction_common::ReduceType reduce_type>
constexpr std::string_view reduce_op_name() {
    switch (reduce_type) {
        case reduction_common::ReduceType::Sum: return "ttnn.sum";
        case reduction_common::ReduceType::Mean: return "ttnn.mean";
        case reduction_common::ReduceType::Max: return "ttnn.max";
        case reduction_common::ReduceType::Min: return "ttnn.min";
        case reduction_common::ReduceType::Std: return "ttnn.std";
        case reduction_common::ReduceType::Var: return "ttnn.var";
        case reduction_common::ReduceType::Prod: return "ttnn.prod";
    }
    return "Reduction";
}

template <reduction_common::ReduceType reduce_type>
static Tensor reduce_impl(
    const Tensor& input_tensor_arg,
    const ttsl::SmallVector<int>& dim,
    const bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const ttsl::SmallVector<int>& non_height_width_dims,
    const std::optional<CoreRangeSet>& sub_core_grids,
    // Sum/Mean precision chain: when set, intermediate stages stay FP32 and only
    // the stage with is_last_in_chain=true packs *chain_final_dtype.
    const std::optional<DataType>& chain_final_dtype = std::nullopt,
    bool is_last_in_chain = false,
    bool fast_and_approximate_mode = false,
    // Only forwarded to the single-step W/H/HW dispatch, where the device op can honor it natively.
    // The multi-axis loop passes std::nullopt for its intermediates and the caller converts.
    const std::optional<Layout>& output_layout = std::nullopt) {
    auto input_shape = input_tensor_arg.logical_shape();
    auto rank = input_shape.rank();
    auto memory_config = memory_config_arg.value_or(input_tensor_arg.memory_config());

    Tensor output_tensor;

    // If the input is a rank 0 tensor (scalar), return a copy of it
    if (rank == 0) {
        // Return a copy of the input tensor.
        return ttnn::clone(input_tensor_arg, /*dtype=*/std::nullopt, memory_config, compute_kernel_config);
    }

    // If the input is a zero volume tensor, return output with shape adjusted for keepdim
    if (input_tensor_arg.logical_volume() == 0) {
        return reduction_common::zero_volume_reduce<reduce_type>(input_tensor_arg, dim, keepdim, memory_config);
    }

    float pad_value = get_pad_value(reduce_type, input_tensor_arg.dtype());
    bool single_reduce_op = (dim.empty()) || (dim.size() == 1 && (dim[0] == rank - 1 || dim[0] == rank - 2)) ||
                            (dim.size() == 2 && dim[1] == rank - 1 && dim[0] == rank - 2);
    if (!single_reduce_op) {
        // Multi-axis reduces run one axis at a time. Every decomposition here is exact (a sum of
        // partial sums, a max of maxes, a min of mins) and the intermediates stay fp32, so each
        // sub-step carries the caller's fast_and_approximate_mode rather than being pinned.
        const bool is_int_input = ttnn::prim::is_int_reduce_dtype(input_tensor_arg.dtype());
        const bool is_uint32_input = input_tensor_arg.dtype() == DataType::UINT32;
        // transpose converts a UINT32 pad value numerically and the UINT32_MAX bit pattern is a NaN.
        // UINT32 transposes therefore pad with 0. Min refills the padding with UINT32_MAX after each transpose.
        const float transpose_pad_value = is_uint32_input ? 0.0f : pad_value;
        auto reduce_nd_loop = [&](const bool use_reduce_type, float scalar) -> Tensor {
            Tensor output_tensor = input_tensor_arg;
            bool first = true;
            const int min_reduce_axis = *std::min_element(dim.begin(), dim.end());
            for (int i_dim = rank - 1; i_dim >= 0; i_dim--) {
                bool found = std::find(dim.begin(), dim.end(), i_dim) != dim.end();
                if (found) {
                    // Only apply the scalar once when reducing dim-by-dim,
                    // otherwise the result will be scaled multiple times.
                    float effective_scalar = first ? scalar : 1.0;
                    if (reduce_type == reduction_common::ReduceType::Max ||
                        reduce_type == reduction_common::ReduceType::Min || is_int_input) {
                        // Sum/Mean: scale once on the first partial reduction. Min/Max: only on the last
                        // partial step (min_reduce_axis) so the result is scalar * global op(x).
                        // Integer Sum also scales on the last step. Its multiply truncates the result.
                        // Truncated partial sums would not add up to the truncated scaled total.
                        effective_scalar = (i_dim == min_reduce_axis) ? scalar : 1.0;
                    }
                    first = false;

                    bool transpose = i_dim < rank - 2;
                    int reduce_dim = i_dim;
                    if (transpose) {
                        output_tensor = ttnn::transpose(output_tensor, i_dim, -2, memory_config, transpose_pad_value);
                        reduce_dim = rank - 2;
                        if (reduce_type == reduction_common::ReduceType::Min && is_uint32_input &&
                            output_tensor.layout() == Layout::TILE &&
                            output_tensor.logical_shape()[-2] % tt::constants::TILE_HEIGHT != 0) {
                            // The transpose padded the reduced rows with 0. Refill them with the Min identity.
                            // A ROW_MAJOR tensor has no tile padding yet. The reduce tilizes it with UINT32_MAX.
                            output_tensor = ttnn::fill_implicit_tile_padding(
                                output_tensor, ttnn::PadValue{std::bit_cast<uint32_t>(pad_value)});
                        }
                    }
                    // Only the smallest-axis sub-step ends the chain; earlier sub-steps stay in fp32.
                    const bool sub_is_last =
                        chain_final_dtype.has_value() && is_last_in_chain && (i_dim == min_reduce_axis);
                    if (use_reduce_type) {
                        output_tensor = reduce_impl<reduce_type>(
                            output_tensor,
                            {reduce_dim},
                            /*keepdim=*/true,
                            memory_config,
                            compute_kernel_config,
                            effective_scalar,
                            non_height_width_dims,
                            sub_core_grids,
                            chain_final_dtype,
                            sub_is_last,
                            /*fast_and_approximate_mode=*/fast_and_approximate_mode);
                    } else {
                        output_tensor = reduce_impl<reduction_common::ReduceType::Sum>(
                            output_tensor,
                            {reduce_dim},
                            /*keepdim=*/true,
                            memory_config,
                            compute_kernel_config,
                            effective_scalar,
                            non_height_width_dims,
                            sub_core_grids,
                            chain_final_dtype,
                            sub_is_last,
                            /*fast_and_approximate_mode=*/fast_and_approximate_mode);
                    }
                    if (transpose) {
                        output_tensor = ttnn::transpose(output_tensor, i_dim, -2, memory_config, transpose_pad_value);
                    }
                }
            }
            return output_tensor;
        };
        constexpr bool linear_type = reduce_type == reduction_common::ReduceType::Sum ||
                                     reduce_type == reduction_common::ReduceType::Max ||
                                     reduce_type == reduction_common::ReduceType::Min;
        if (dim.size() == 1 || linear_type) {
            output_tensor = reduce_nd_loop(/*use_reduce_type=*/true, scalar);
        } else if constexpr (reduce_type == reduction_common::ReduceType::Mean) {
            // 64-bit, as in the single-step path below: an int overflows from 2^31 elements and flips the mean's sign.
            uint64_t reduced_volume = 1;
            for (int axis : dim) {
                reduced_volume *= input_shape[axis];
            }
            output_tensor = reduce_nd_loop(
                /*use_reduce_type=*/false, scalar / reduced_volume);
        } else {
            TT_THROW("Unsupported reduction operation");
        }
    } else {
        tt::tt_metal::ReduceOpDim reduce_op_dim;
        if ((dim.empty()) || (dim.size() == 1 and dim[0] == rank - 1)) {
            reduce_op_dim = tt::tt_metal::ReduceOpDim::W;
        } else if (dim.size() == 1 and dim[0] == rank - 2) {
            reduce_op_dim = tt::tt_metal::ReduceOpDim::H;
        } else if (dim.size() == 2 and dim[0] == rank - 2 and dim[1] == rank - 1) {
            reduce_op_dim = tt::tt_metal::ReduceOpDim::HW;
        } else {
            TT_THROW("Unsupported dim");
        }

        uint64_t reduced_volume = 1;
        for (int axis : dim) {
            reduced_volume *= input_shape[axis];
        }

        auto input_tensor = (rank > 4)   ? data_movement::squeeze_from_ND_to_4D(input_tensor_arg)
                            : (rank < 4) ? ttnn::unsqueeze_to_4D(input_tensor_arg)
                                         : input_tensor_arg;

        // In the chain, pack FP32 except on the last stage, which packs the chain's final dtype.
        std::optional<tt::tt_metal::DataType> chain_output_dtype;
        if (chain_final_dtype.has_value()) {
            chain_output_dtype = is_last_in_chain ? *chain_final_dtype : tt::tt_metal::DataType::FLOAT32;
        }

        if constexpr (reduce_type == reduction_common::ReduceType::Sum) {
            output_tensor = ttnn::operations::reduction::generic::detail::reduce(
                input_tensor,
                tt::tt_metal::ReduceOpMath::SUM,
                reduce_op_dim,
                scalar,
                memory_config,
                chain_output_dtype,
                compute_kernel_config,
                sub_core_grids,
                /*negate=*/false,
                /*fast_and_approximate_mode=*/fast_and_approximate_mode,
                output_layout);
        } else if constexpr (reduce_type == reduction_common::ReduceType::Mean) {
            output_tensor = ttnn::operations::reduction::generic::detail::reduce(
                input_tensor,
                tt::tt_metal::ReduceOpMath::AVG,
                reduce_op_dim,
                scalar / reduced_volume,
                memory_config,
                chain_output_dtype,
                compute_kernel_config,
                sub_core_grids,
                /*negate=*/false,
                /*fast_and_approximate_mode=*/fast_and_approximate_mode,
                output_layout);
        } else if constexpr (reduce_type == reduction_common::ReduceType::Max) {
            output_tensor = ttnn::operations::reduction::generic::detail::reduce(
                input_tensor,
                tt::tt_metal::ReduceOpMath::MAX,
                reduce_op_dim,
                scalar,
                memory_config,
                std::nullopt,
                compute_kernel_config,
                sub_core_grids,
                /*negate=*/false,
                /*fast_and_approximate_mode=*/fast_and_approximate_mode,
                output_layout);
        } else if constexpr (reduce_type == reduction_common::ReduceType::Min) {
            output_tensor = ttnn::operations::reduction::generic::detail::reduce(
                input_tensor,
                tt::tt_metal::ReduceOpMath::MIN,
                reduce_op_dim,
                scalar,
                memory_config,
                std::nullopt,
                compute_kernel_config,
                sub_core_grids,
                /*negate=*/false,
                /*fast_and_approximate_mode=*/fast_and_approximate_mode,
                output_layout);
        } else {
            TT_THROW("Unsupported reduction operation");
        }
    }
    return adjust_shape(output_tensor, input_shape, keepdim, dim, non_height_width_dims);
}

template <reduction_common::ReduceType reduce_type>
static Tensor std_var_impl(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    const bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    bool correction,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    ttsl::SmallVector<int> dim = reduction_common::generate_reduce_dim(input_tensor_arg, dim_arg);
    // Std/Var never pre-reduce non-H/W dims, so there is nothing for adjust_shape to compensate for.
    const ttsl::SmallVector<int> non_height_width_dims{};
    auto input_shape = input_tensor_arg.logical_shape();
    auto rank = input_shape.size();
    auto memory_config = memory_config_arg.value_or(input_tensor_arg.memory_config());

    uint64_t reduced_volume = 1;
    if (rank != 0) {
        for (int axis : dim) {
            reduced_volume *= input_shape[axis];
        }
    }

    if (rank == 0 || reduced_volume == 1) {
        // If the input tensor is a rank 0 tensor (i.e. scalar), or reduction would produce a scalar,
        // return NaN with correction. Without correction, return 0.0 for a finite element and NaN for inf or NaN.
        // This matches PyTorch behavior.
        if (!correction && is_floating_point(input_tensor_arg.dtype())) {
            auto output_tensor = ttnn::where(
                ttnn::isfinite(input_tensor_arg, memory_config),
                0.0f,
                std::numeric_limits<float>::quiet_NaN(),
                memory_config);
            if (output_tensor.layout() != Layout::TILE) {
                output_tensor = ttnn::to_layout(output_tensor, Layout::TILE);
            }
            return adjust_shape(output_tensor, input_shape, keepdim, dim, non_height_width_dims);
        }
        float fill_value = correction ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
        // Create an output tensor with same shape and attributes as input tensor
        // Cannot use ttnn::full_like because it will not return a NaN tensor. Issue #40503
        auto output_tensor = ttnn::full(
            input_tensor_arg.logical_shape(),
            fill_value,
            input_tensor_arg.dtype(),
            Layout::TILE,
            std::ref(*input_tensor_arg.device()),
            memory_config);

        return adjust_shape(output_tensor, input_shape, keepdim, dim, non_height_width_dims);
    }

    // If the input is a zero volume tensor, return output with shape adjusted for keepdim
    if (input_tensor_arg.logical_volume() == 0) {
        return reduction_common::zero_volume_reduce<reduce_type>(input_tensor_arg, dim, keepdim, memory_config);
    }

    // Validate that the divisor is positive (Bessel's correction subtracts 1).
    // This could fail if e.g. there is only one element across the reduction dimensions and correction is true.
    uint64_t divisor = correction ? (reduced_volume - 1) : reduced_volume;
    TT_FATAL(divisor > 0, "Reduction is performed on too few elements, yielding divisor of {}", divisor);

    // Numerically stable statistics reductions use an SFPU two-pass algorithm for all supported input dtypes.
    bool single_h = (dim.size() == 1 && dim[0] == rank - 2);
    bool single_w = (dim.size() == 1 && dim[0] == rank - 1);

    // Determine the reduce dimension and prepare the input tensor.
    //   single H or W:      direct H-reduce or W-reduce kernel
    //   single non-H/W dim: permute to H position, H-reduce, inverse permute
    //   2+ dims:            unified HW path with reduce_batch_size
    tt::tt_metal::ReduceOpDim reduce_dim;
    ttnn::Tensor input_tensor = input_tensor_arg;
    uint32_t reduce_batch_size = 1;
    bool needs_inverse_permute = false;
    ttsl::SmallVector<int64_t> permute_swap;

    if (single_h || single_w) {
        reduce_dim = single_w ? tt::tt_metal::ReduceOpDim::W : tt::tt_metal::ReduceOpDim::H;
        // 1D tensors need reshaping to 2D because the kernel requires at least 2 dimensions.
        if (rank == 1) {
            input_tensor = ttnn::reshape(input_tensor, ttnn::Shape{1, input_shape[0]});
        }
    } else if (dim.size() == 1) {
        // Single non-H/W dim: permute to H position, H-reduce, inverse permute.
        reduce_dim = tt::tt_metal::ReduceOpDim::H;
        int target_dim = dim[0];
        permute_swap.resize(rank);
        std::iota(permute_swap.begin(), permute_swap.end(), 0);
        std::swap(permute_swap[target_dim], permute_swap[rank - 2]);
        input_tensor = ttnn::permute(input_tensor, permute_swap, memory_config);
        needs_inverse_permute = true;  // swap is its own inverse
    } else {
        // 2+ dims: unified HW path.  Permute all reduction dims to the end,
        // last two become H and W.  Extra reduction dims (if any) fold into
        // the NC batch dimension; reduce_batch_size tells the writer kernel
        // how many consecutive NC slices to group per output element.
        reduce_dim = tt::tt_metal::ReduceOpDim::HW;

        // Build permutation: kept dims first (in original order), then all
        // reduction dims.  dim is already sorted ascending by generate_reduce_dim.
        ttsl::SmallVector<int64_t> perm;
        perm.reserve(rank);
        for (uint32_t i = 0; i < rank; ++i) {
            if (std::find(dim.begin(), dim.end(), static_cast<int>(i)) == dim.end()) {
                perm.push_back(static_cast<int64_t>(i));
            }
        }
        for (int d : dim) {
            perm.push_back(static_cast<int64_t>(d));
        }

        // ttnn::permute checks for identity internally and skips data movement if not needed.
        input_tensor = ttnn::permute(input_tensor, perm, memory_config);

        // Extra reduction dims beyond the last two contribute to reduce_batch_size.
        for (size_t i = 0; i < dim.size() - 2; ++i) {
            reduce_batch_size *= input_shape[dim[i]];
        }
    }

    if (input_tensor.layout() != Layout::TILE) {
        ttnn::Shape padded_shape = data_movement::pad_to_tile_shape(input_tensor.padded_shape());
        input_tensor = ttnn::tilize_with_val_padding(
            input_tensor, padded_shape, 0.0f, memory_config, std::nullopt, /*use_multicore=*/true, sub_core_grids);
    }

    auto reduce_math = (reduce_type == reduction_common::ReduceType::Std) ? tt::tt_metal::ReduceOpMath::STD
                                                                          : tt::tt_metal::ReduceOpMath::VAR;
    ttnn::Tensor output_tensor = ttnn::prim::welford_reduce(
        input_tensor,
        reduce_math,
        reduce_dim,
        scalar,
        memory_config,
        std::nullopt,
        compute_kernel_config,
        correction,
        sub_core_grids,
        reduce_batch_size);

    if (needs_inverse_permute) {
        output_tensor = ttnn::permute(output_tensor, permute_swap, memory_config);
    }

    // Compensate for any shape adjustments applied to the input tensor.
    return adjust_shape(output_tensor, input_shape, keepdim, dim, non_height_width_dims);
}

template <reduction_common::ReduceType reduce_type>
bool call_fast_nc(DataType dtype, float scalar) {
    const bool float_dtype = dtype == DataType::BFLOAT16 || dtype == DataType::BFLOAT8_B || dtype == DataType::FLOAT32;
    if constexpr (reduce_type == reduction_common::ReduceType::Sum) {
        // fast_reduce_nc scales with a float multiply, so an INT32 sum takes it only unscaled.
        return float_dtype || (dtype == DataType::INT32 && scalar == 1.0f);
    } else if constexpr (reduce_type == reduction_common::ReduceType::Mean) {
        return float_dtype;
    }
    return false;
}

Tensor non_height_width_reduce(
    const ttnn::Tensor& input_tensor,
    ttsl::SmallVector<int> dims,
    const std::optional<MemoryConfig>& memory_config_arg,
    std::optional<const ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<DataType>& output_dtype = std::nullopt,
    bool fp32_intermediate_stages = false,
    bool fast_and_approximate_mode = false,
    float post_mul_scaler = 1.0f) {
    auto memory_config = memory_config_arg.value_or(input_tensor.memory_config());
    const auto& input_shape = input_tensor.logical_shape();
    // Due to hardware bug (#38306), HiFi4 + fp32_dest_acc_en can sometime produce incorrect results on Wormhole.
    // fp32_dest_acc_en defaults to True here, so always use HiFi3 as default on Wormhole B0.
    const auto arch = input_tensor.device()->arch();
    const auto is_wormhole = arch == tt::ARCH::WORMHOLE_B0;
    ttnn::DeviceComputeKernelConfig config = compute_kernel_config.value_or(ttnn::init_device_compute_kernel_config(
        arch,
        std::nullopt,
        is_wormhole ? tt::tt_metal::MathFidelity::HiFi3 : tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true));
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);
    auto tensor_to_reduce = input_tensor;
    if (tensor_to_reduce.layout() != Layout::TILE) {
        auto padded_shape = data_movement::pad_to_tile_shape(tensor_to_reduce.padded_shape());
        tensor_to_reduce = ttnn::tilize_with_val_padding(
            tensor_to_reduce, padded_shape, 0.0f, memory_config, std::nullopt, /*use_multicore=*/true, sub_core_grids);
    }
    Tensor output_tensor = ttnn::experimental::reduction::fast_reduce_nc(
        tensor_to_reduce,
        dims,
        /*output=*/std::nullopt,
        memory_config,
        config,
        sub_core_grids,
        output_dtype,
        fp32_intermediate_stages,
        fast_and_approximate_mode,
        post_mul_scaler);
    auto [start, end, step] = get_slice_parameters(input_shape, output_tensor.logical_shape());
    // fast_reduce_nc keeps the input's padded H/W as logical, so trimming them back only relabels tile
    // padding. Block-float output keeps the slice, which leaves its shared-exponent padding clean.
    if (!tt::tt_metal::is_block_float(output_tensor.dtype()) && !output_tensor.is_sharded()) {
        const ttsl::SmallVector<uint32_t> logical_shape(end.begin(), end.end());
        return ttnn::experimental::view(output_tensor, ttnn::Shape{logical_shape}, output_tensor.padded_shape());
    }
    output_tensor = ttnn::slice(output_tensor, start, end, step);
    return output_tensor;
}

// Does not support ReduceType::Prod (handled separately in prod.cpp).
template <reduction_common::ReduceType reduce_type>
Tensor reduce(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    const bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool fast_and_approximate_mode,
    const std::optional<Layout>& output_layout) {
    ttnn::prim::validate_reduce_op_default_tile(input_tensor_arg, reduce_op_name<reduce_type>(), "the input");
    // ttnn.mean does not support integer inputs. Remove once integer AVG is implemented.
    if constexpr (reduce_type == reduction_common::ReduceType::Mean) {
        const auto dt = input_tensor_arg.dtype();
        TT_FATAL(
            dt != DataType::INT32 && dt != DataType::UINT32, "ttnn.mean does not support integer inputs - got {}.", dt);
    }

    // MX (Quasar) tiles run the H / W reduce kernels natively only for tile-aligned H and W, an H or W axis and
    // keepdim=True (see the checks below); Min lowers through a bf16 scratch ring that packs zeros for MX. Anything
    // else (a squeezing reshape, the fill kernel for implicit tile padding, transpose / permute for N / C axes) is not
    // wired for MX tiles, so reduce those in bfloat16, where all of it exists, and pack the result back to MX.
    if (tt::tt_metal::is_mx(input_tensor_arg.dtype()) && input_tensor_arg.layout() == TILE_LAYOUT) {
        // MX exists in TILE layout only: a ROW_MAJOR result would come back as BFLOAT16, so reject it up front.
        TT_FATAL(
            !output_layout.has_value() || *output_layout != Layout::ROW_MAJOR,
            "output_layout=ROW_MAJOR is not supported for an MX input ({}): MX formats only exist in TILE layout, so "
            "the result would silently be BFLOAT16. Reduce to TILE and typecast explicitly if a row-major result is "
            "needed.",
            input_tensor_arg.dtype());
        const auto& mx_shape = input_tensor_arg.logical_shape();
        const int mx_rank = static_cast<int>(mx_shape.rank());
        const auto mx_dims = reduction_common::generate_reduce_dim(input_tensor_arg, dim_arg);
        const bool mx_hw_axes_only = std::all_of(mx_dims.begin(), mx_dims.end(), [&](int d) {
            const int axis = d < 0 ? d + mx_rank : d;
            return axis == mx_rank - 1 || axis == mx_rank - 2;
        });
        // One axis per native call: a single call over both H and W is wrong on Quasar for bfloat16 as well (issue
        // #62742), so it takes the bfloat16 route below, which reduces the two axes in separate calls.
        const bool mx_native = keepdim && mx_rank >= 2 && mx_hw_axes_only && mx_dims.size() == 1 &&
                               mx_shape[-2] % tt::constants::TILE_HEIGHT == 0 &&
                               mx_shape[-1] % tt::constants::TILE_WIDTH == 0 &&
                               reduce_type != reduction_common::ReduceType::Min;
        if (!mx_native) {
            const DataType mx_dtype = input_tensor_arg.dtype();
            Tensor as_bf16 =
                ttnn::typecast(input_tensor_arg, DataType::BFLOAT16, std::nullopt, std::nullopt, sub_core_grids);
            // Exactly H and W: a single call over both axes is wrong on Quasar for bfloat16 as well (issue #62742),
            // so reduce W and then H, each a single-axis bfloat16 call. Sum, Mean, Max and Min all compose over the
            // two axes; the scalar is applied once, by the second stage. A rank-2 keepdim=False call would need a
            // rank-0 reshape and keeps the single call.
            if (mx_hw_axes_only && mx_dims.size() == 2 && (keepdim || mx_rank > 2)) {
                using DimArg = std::variant<int, int64_t, ttsl::SmallVector<int>>;
                const Tensor w_reduced = reduce<reduce_type>(
                    as_bf16,
                    DimArg{mx_rank - 1},
                    /*keepdim=*/true,
                    memory_config_arg,
                    compute_kernel_config,
                    /*scalar=*/1.0f,
                    sub_core_grids,
                    fast_and_approximate_mode,
                    output_layout);
                Tensor hw_reduced = reduce<reduce_type>(
                    w_reduced,
                    DimArg{mx_rank - 2},
                    /*keepdim=*/true,
                    memory_config_arg,
                    compute_kernel_config,
                    scalar,
                    sub_core_grids,
                    fast_and_approximate_mode,
                    output_layout);
                if (!keepdim) {
                    ttsl::SmallVector<uint32_t> squeezed_shape;
                    for (int axis = 0; axis < mx_rank - 2; ++axis) {
                        squeezed_shape.push_back(mx_shape[axis]);
                    }
                    hw_reduced = ttnn::reshape(hw_reduced, ttnn::Shape{squeezed_shape});
                }
                return ttnn::typecast(hw_reduced, mx_dtype, std::nullopt, std::nullopt, sub_core_grids);
            }
            Tensor result = reduce<reduce_type>(
                as_bf16,
                dim_arg,
                keepdim,
                memory_config_arg,
                compute_kernel_config,
                scalar,
                sub_core_grids,
                fast_and_approximate_mode,
                output_layout);
            // The ROW_MAJOR request is rejected above, so the result is TILE and converts back to the input's MX dtype.
            return ttnn::typecast(result, mx_dtype, std::nullopt, std::nullopt, sub_core_grids);
        }
    }

    // Checked before path selection: the H-split and BFLOAT16-widening paths would otherwise bypass it.
    validate_output_layout(input_tensor_arg.dtype(), output_layout);

    // A BFLOAT8_B tile shares one exponent per 16-lane block of a row. The -inf / +inf Max / Min pad written into the
    // tile padding below ends up in blocks that also hold real lanes (the last block of each input row when the width
    // is not a multiple of 16, and the Min-over-W results of a partial tile row), sets their exponent, and the real
    // lanes are packed as 0. Reduce in BFLOAT16, where every lane has its own exponent; the typecast back zeroes the
    // result's padding before packing it.
    if constexpr (
        reduce_type == reduction_common::ReduceType::Max || reduce_type == reduction_common::ReduceType::Min) {
        const auto& shape = input_tensor_arg.logical_shape();
        if (input_tensor_arg.dtype() == DataType::BFLOAT8_B && input_tensor_arg.layout() == TILE_LAYOUT &&
            (shape[-2] % tt::constants::TILE_HEIGHT != 0 || shape[-1] % tt::constants::TILE_WIDTH != 0)) {
            const DataType block_dtype = input_tensor_arg.dtype();
            Tensor as_bf16 =
                ttnn::typecast(input_tensor_arg, DataType::BFLOAT16, std::nullopt, std::nullopt, sub_core_grids);
            Tensor result = reduce<reduce_type>(
                as_bf16,
                dim_arg,
                keepdim,
                memory_config_arg,
                compute_kernel_config,
                scalar,
                sub_core_grids,
                fast_and_approximate_mode,
                output_layout);
            return ttnn::typecast(result, block_dtype, std::nullopt, std::nullopt, sub_core_grids);
        }
    }

    ttsl::SmallVector<int> dim = reduction_common::generate_reduce_dim(input_tensor_arg, dim_arg);
    const auto& arg_shape = input_tensor_arg.logical_shape();
    const int rank = static_cast<int>(arg_shape.rank());

    // Reducing a size-1 axis is the identity, so drop it rather than pay a launch or a transpose round-trip
    // for it. Full reductions keep every axis, which leaves their precision chain unchanged.
    ttsl::SmallVector<int> non_unit_dims;
    if (rank > 0) {
        std::copy_if(
            dim.begin(), dim.end(), std::back_inserter(non_unit_dims), [&](int d) { return arg_shape[d] != 1; });
    }
    if (!non_unit_dims.empty() && non_unit_dims.size() < dim.size() && static_cast<int>(dim.size()) < rank) {
        Tensor output_tensor = reduce<reduce_type>(
            input_tensor_arg,
            non_unit_dims,
            /*keepdim=*/true,
            memory_config_arg,
            compute_kernel_config,
            scalar,
            sub_core_grids,
            fast_and_approximate_mode,
            output_layout);
        if (keepdim) {
            return output_tensor;
        }
        ttsl::SmallVector<uint32_t> output_shape;
        for (int axis = 0; axis < rank; ++axis) {
            if (std::find(dim.begin(), dim.end(), axis) == dim.end()) {
                output_shape.push_back(arg_shape[axis]);
            }
        }
        return ttnn::reshape(output_tensor, ttnn::Shape{output_shape});
    }

    float pad_value = get_pad_value(reduce_type, input_tensor_arg.dtype());
    // TODO: generalize to support all types, parameters, and formats. Issue #18566
    ttsl::SmallVector<int> non_height_width_dims{}, height_width_dims{};

    bool is_tiled = input_tensor_arg.layout() == TILE_LAYOUT;
    // For INT32/UINT32 the pad sentinel is carried as a raw bit pattern (see get_pad_value); pass it through
    // PadValue's integer arm so fill_pad reinterprets the bits rather than decoding numerically.
    const ttnn::PadValue fill_pad_value = ttnn::prim::is_int_reduce_dtype(input_tensor_arg.dtype())
                                              ? ttnn::PadValue{std::bit_cast<uint32_t>(pad_value)}
                                              : ttnn::PadValue{pad_value};
    auto input_tensor = input_tensor_arg;
    // MX inputs never get here: the MX block at the top of this function returns for every MX TILE input, and MX
    // tensors cannot exist in ROW_MAJOR.
    // Tile padding only reaches valid outputs when H or W is reduced, or through a block-float shared exponent.
    const bool reduces_h_or_w =
        dim.empty() || std::any_of(dim.begin(), dim.end(), [&](int d) { return d >= rank - 2; });
    if (is_tiled && (reduces_h_or_w || tt::tt_metal::is_block_float(input_tensor.dtype())) &&
        (input_tensor.logical_shape()[-2] % tt::constants::TILE_HEIGHT != 0 ||
         input_tensor.logical_shape()[-1] % tt::constants::TILE_WIDTH != 0)) {
        // fill_pad writes in place. A reduction must not rewrite its caller's tensor.
        // Both ops stay on sub_core_grids: on the full grid they can land in another sub-device,
        // where nothing orders them against the producer of the input or the reduce.
        input_tensor = ttnn::clone(input_tensor, std::nullopt, std::nullopt, std::nullopt, sub_core_grids);
        input_tensor = ttnn::fill_implicit_tile_padding(input_tensor, fill_pad_value, std::nullopt, sub_core_grids);
    }

    // bf16 / bf8_b multi-axis Sum/Mean precision chain: carry wide partial sums between stages and pack the input
    // dtype only on the final stage.
    const auto& in_shape = input_tensor.logical_shape();
    const bool chain_active =
        (reduce_type == reduction_common::ReduceType::Sum || reduce_type == reduction_common::ReduceType::Mean) &&
        dim.size() > 1 && (input_tensor.dtype() == DataType::BFLOAT16 || input_tensor.dtype() == DataType::BFLOAT8_B) &&
        (dim.size() < static_cast<size_t>(in_shape.rank()) ||
         input_tensor.logical_volume() > static_cast<uint64_t>(in_shape[-2]) * in_shape[-1]);
    const std::optional<DataType> chain_final_dtype =
        chain_active ? std::optional<DataType>(input_tensor.dtype()) : std::nullopt;

    if constexpr (reduce_type == reduction_common::ReduceType::Sum) {
        // INT32 accumulates in a 32-bit DEST; with no config, both reduce paths default fp32_dest_acc_en on.
        TT_FATAL(
            input_tensor.dtype() != DataType::INT32 || !compute_kernel_config.has_value() ||
                std::get<2>(
                    ttnn::get_compute_kernel_config_args(input_tensor.device()->arch(), *compute_kernel_config)),
            "ttnn.sum with INT32 input requires fp32_dest_acc_en=true in the compute kernel config");
    }
    if (call_fast_nc<reduce_type>(input_tensor.dtype(), scalar)) {
        auto dims = split_height_width_dims(dim, input_tensor);
        non_height_width_dims = dims.first;
        height_width_dims = dims.second;

        if (!non_height_width_dims.empty()) {
            auto memory_config = memory_config_arg.value_or(input_tensor_arg.memory_config());

            // If the input is a rank 0 tensor (scalar), return a copy of it
            if (rank == 0) {
                // Return a copy of the input tensor.
                return ttnn::clone(input_tensor_arg, /*dtype=*/std::nullopt, memory_config, compute_kernel_config);
            }

            // If the input is a zero volume tensor, return output with shape adjusted for keepdim
            if (input_tensor_arg.logical_volume() == 0) {
                return reduction_common::zero_volume_reduce<reduce_type>(input_tensor_arg, dim, keepdim, memory_config);
            }

            // Final fast_nc stage packs the input dtype only when no H/W stage follows. Inner stages (only with
            // multiple non-H/W axes) stay FP32 for bf16; fast_reduce_nc keeps bf8_b inner stages in bf16.
            std::optional<DataType> fast_nc_final_dtype;
            bool fast_nc_intermediate_fp32 = false;
            if (chain_active) {
                fast_nc_final_dtype = height_width_dims.empty() ? *chain_final_dtype : DataType::FLOAT32;
                fast_nc_intermediate_fp32 =
                    non_height_width_dims.size() > 1 && *chain_final_dtype == DataType::BFLOAT16;
            }
            // The scale is applied once, by the last stage. An H/W stage divides a mean by its own H/W volume, so the
            // scale takes only the N/C share of 1/N.
            float nc_volume = 1.0f;
            for (int d : non_height_width_dims) {
                nc_volume *= static_cast<float>(input_tensor.logical_shape()[d]);
            }
            const float nc_scalar = reduce_type == reduction_common::ReduceType::Mean ? scalar / nc_volume : scalar;

            // With H and W both reduced, the second stage reads what the first leaves: the non-H/W volume in tiles
            // after H/W, or the kept non-H/W dims times Ht * Wt after N/C. Go H/W first when it leaves fewer.
            const auto& shape = input_tensor.logical_shape();
            uint64_t hw_first_tiles = 1;
            uint64_t nc_first_tiles = static_cast<uint64_t>(tt::div_up(shape[-2], tt::constants::TILE_HEIGHT)) *
                                      tt::div_up(shape[-1], tt::constants::TILE_WIDTH);
            for (int axis = 0; axis < rank - 2; ++axis) {
                hw_first_tiles *= shape[axis];
                if (std::find(non_height_width_dims.begin(), non_height_width_dims.end(), axis) ==
                    non_height_width_dims.end()) {
                    nc_first_tiles *= shape[axis];
                }
            }
            if (height_width_dims.size() == 2 && !ttnn::prim::is_int_reduce_dtype(input_tensor.dtype()) &&
                hw_first_tiles < nc_first_tiles) {
                const Tensor hw_reduced = reduce_impl<reduce_type>(
                    input_tensor,
                    height_width_dims,
                    /*keepdim=*/true,
                    memory_config_arg,
                    compute_kernel_config,
                    /*scalar=*/1.0f,
                    /*non_height_width_dims=*/{},
                    sub_core_grids,
                    chain_final_dtype,
                    /*is_last_in_chain=*/false,
                    fast_and_approximate_mode);
                const Tensor output_tensor = non_height_width_reduce(
                    hw_reduced,
                    non_height_width_dims,
                    memory_config_arg,
                    compute_kernel_config,
                    sub_core_grids,
                    chain_final_dtype,
                    fast_nc_intermediate_fp32,
                    fast_and_approximate_mode,
                    nc_scalar);
                return adjust_shape(
                    output_tensor, input_tensor_arg.logical_shape(), keepdim, height_width_dims, non_height_width_dims);
            }

            input_tensor = non_height_width_reduce(
                input_tensor,
                non_height_width_dims,
                memory_config_arg,
                compute_kernel_config,
                sub_core_grids,
                fast_nc_final_dtype,
                fast_nc_intermediate_fp32,
                fast_and_approximate_mode,
                height_width_dims.empty() ? nc_scalar : 1.0f);

            if (height_width_dims.empty()) {
                return adjust_shape(
                    input_tensor, input_tensor_arg.logical_shape(), keepdim, height_width_dims, non_height_width_dims);
            }
            dim = height_width_dims;
            if constexpr (reduce_type == reduction_common::ReduceType::Mean) {
                scalar = nc_scalar;
            }
        }
    }
    return reduce_impl<reduce_type>(
        input_tensor,
        dim,
        keepdim,
        memory_config_arg,
        compute_kernel_config,
        scalar,
        non_height_width_dims,
        sub_core_grids,
        chain_final_dtype,
        /*is_last_in_chain=*/chain_active,
        /*fast_and_approximate_mode=*/fast_and_approximate_mode,
        output_layout);
}

Tensor pool_sum(
    const Tensor& input_tensor_arg,
    int dim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const std::optional<Layout>& output_layout) {
    ttnn::prim::validate_reduce_op_default_tile(input_tensor_arg, "ttnn.pool_sum", "the input");
    return convert_output_layout(
        reduce_impl<reduction_common::ReduceType::Sum>(
            input_tensor_arg,
            ttsl::SmallVector<int>({dim}),
            /*keepdim=*/true,
            memory_config_arg,
            compute_kernel_config,
            scalar,
            /*non_height_width_dims=*/{},
            /*sub_core_grids=*/std::nullopt,
            /*chain_final_dtype=*/std::nullopt,
            /*is_last_in_chain=*/false,
            /*fast_and_approximate_mode=*/false,
            output_layout),
        output_layout);
}

}  // namespace ttnn::operations::reduction

namespace ttnn {

Tensor sum(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool fast_and_approximate_mode,
    const std::optional<Layout>& output_layout,
    const std::optional<Tensor>& output) {
    const auto memory_config =
        output.has_value() ? memory_config_arg.value_or(output->memory_config()) : memory_config_arg;
    auto result = operations::reduction::convert_output_layout(
        operations::reduction::reduce<reduction_common::ReduceType::Sum>(
            input_tensor_arg,
            dim_arg,
            keepdim,
            memory_config,
            compute_kernel_config,
            scalar,
            sub_core_grids,
            fast_and_approximate_mode,
            output_layout),
        output_layout);
    return operations::reduction::write_to_output(result, output, sub_core_grids, "ttnn.sum");
}

Tensor mean(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool fast_and_approximate_mode,
    const std::optional<Layout>& output_layout,
    const std::optional<Tensor>& output) {
    const auto memory_config =
        output.has_value() ? memory_config_arg.value_or(output->memory_config()) : memory_config_arg;
    auto result = operations::reduction::convert_output_layout(
        operations::reduction::reduce<reduction_common::ReduceType::Mean>(
            input_tensor_arg,
            dim_arg,
            keepdim,
            memory_config,
            compute_kernel_config,
            scalar,
            sub_core_grids,
            fast_and_approximate_mode,
            output_layout),
        output_layout);
    return operations::reduction::write_to_output(result, output, sub_core_grids, "ttnn.mean");
}

Tensor max(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool fast_and_approximate_mode,
    const std::optional<Layout>& output_layout) {
    /* Scaling is applied after reduction, so flip the op for negative scalars:
     * max(s * x) = s * min(x) when s < 0.*/
    if (scalar < 0.0f) {
        return operations::reduction::convert_output_layout(
            operations::reduction::reduce<reduction_common::ReduceType::Min>(
                input_tensor_arg,
                dim_arg,
                keepdim,
                memory_config_arg,
                compute_kernel_config,
                scalar,
                sub_core_grids,
                fast_and_approximate_mode,
                output_layout),
            output_layout);
    }
    return operations::reduction::convert_output_layout(
        operations::reduction::reduce<reduction_common::ReduceType::Max>(
            input_tensor_arg,
            dim_arg,
            keepdim,
            memory_config_arg,
            compute_kernel_config,
            scalar,
            sub_core_grids,
            fast_and_approximate_mode,
            output_layout),
        output_layout);
}

Tensor min(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool fast_and_approximate_mode,
    const std::optional<Layout>& output_layout) {
    TT_FATAL(
        !(fast_and_approximate_mode && input_tensor_arg.dtype() == DataType::FLOAT32),
        "ttnn.min does not support fast_and_approximate_mode=True on Float32 input: the FPU has no min, so SFPU path "
        "is both more accurate and faster.");

    /* Scaling is applied after reduction, so flip the op for negative scalars:
     * min(s * x) = s * max(x) when s < 0.*/
    if (scalar < 0.0f) {
        return operations::reduction::convert_output_layout(
            operations::reduction::reduce<reduction_common::ReduceType::Max>(
                input_tensor_arg,
                dim_arg,
                keepdim,
                memory_config_arg,
                compute_kernel_config,
                scalar,
                sub_core_grids,
                fast_and_approximate_mode,
                output_layout),
            output_layout);
    }
    return operations::reduction::convert_output_layout(
        operations::reduction::reduce<reduction_common::ReduceType::Min>(
            input_tensor_arg,
            dim_arg,
            keepdim,
            memory_config_arg,
            compute_kernel_config,
            scalar,
            sub_core_grids,
            fast_and_approximate_mode,
            output_layout),
        output_layout);
}

Tensor std(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    bool correction,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return operations::reduction::std_var_impl<reduction_common::ReduceType::Std>(
        input_tensor_arg,
        dim_arg,
        keepdim,
        memory_config_arg,
        compute_kernel_config,
        scalar,
        correction,
        sub_core_grids);
}

Tensor var(
    const Tensor& input_tensor_arg,
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>>& dim_arg,
    bool keepdim,
    const std::optional<MemoryConfig>& memory_config_arg,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    float scalar,
    bool correction,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return operations::reduction::std_var_impl<reduction_common::ReduceType::Var>(
        input_tensor_arg,
        dim_arg,
        keepdim,
        memory_config_arg,
        compute_kernel_config,
        scalar,
        correction,
        sub_core_grids);
}

}  // namespace ttnn

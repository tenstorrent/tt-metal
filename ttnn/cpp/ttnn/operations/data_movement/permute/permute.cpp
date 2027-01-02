// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "permute.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/data_movement/transpose/device/transpose_utils.hpp"
#include "ttnn/operations/data_movement/permute/device/permute_device_operation.hpp"

#include <algorithm>
#include <string>
#include "ttnn/tensor/tensor_utils.hpp"

#include "ttnn/operations/core/core.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include <tt-metalium/memory/tensor/tensor_types.hpp>

namespace ttnn::operations::data_movement::detail {

inline bool is_rm_block_or_width_sharded(const ttnn::Tensor& t) {
    if (t.layout() != Layout::ROW_MAJOR || !t.is_sharded()) {
        return false;
    }
    auto ml = t.memory_config().memory_layout();
    return ml == tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED ||
           ml == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED;
}

ttnn::Tensor permute_impl(
    const ttnn::Tensor& a,
    const ttsl::SmallVector<uint32_t>& dims,
    const std::optional<MemoryConfig>& output_mem_config,
    float pad_value = 0.0f) {
    uint32_t rank = a.logical_shape().rank();

    // Irregular RM block/width sharded hits a pages_per_shard misread in noc_async_*_sharded.
    // Input-side guard only; irregular output shapes are safe (writers emit full rows, compute_output_specs synthesises
    // a valid spec).
    const auto& input_logical = a.logical_shape();
    const bool irregular_hw = input_logical.rank() >= 2 && (input_logical[-1] % tt::constants::TILE_WIDTH != 0 ||
                                                            input_logical[-2] % tt::constants::TILE_HEIGHT != 0);
    if (is_rm_block_or_width_sharded(a) && irregular_hw) {
        // Snapshot orientation before the L1-interleaved staging hop strips it.
        std::optional<tt::tt_metal::ShardOrientation> input_orientation_hint;
        if (a.shard_spec().has_value()) {
            input_orientation_hint = a.shard_spec()->orientation;
        }
        auto resolved_mc = output_mem_config;
        if (output_mem_config.has_value() && output_mem_config->is_sharded() &&
            !output_mem_config->shard_spec().has_value()) {
            const auto& padded_in = a.padded_shape();
            ttsl::SmallVector<uint32_t> out_padded_vec(padded_in.rank());
            for (size_t i = 0; i < dims.size(); ++i) {
                out_padded_vec[i] = padded_in[dims[i]];
            }
            auto output_padded_shape = ttnn::Shape(std::move(out_padded_vec));
            auto spec = ttnn::operations::data_movement::transpose::generate_transpose_shard_spec(
                a,
                output_padded_shape,
                output_mem_config->memory_layout(),
                output_mem_config->buffer_type(),
                input_orientation_hint);
            resolved_mc =
                MemoryConfig(output_mem_config->memory_layout(), output_mem_config->buffer_type(), std::move(spec));
        }
        const auto interleaved_l1 =
            MemoryConfig(tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1);
        auto x = ttnn::to_memory_config(a, interleaved_l1, std::nullopt);
        return permute_impl(x, dims, resolved_mc, pad_value);
    }

    auto prim_permute = [&](const ttnn::Tensor& input) -> ttnn::Tensor {
        return ttnn::prim::permute(input, dims, output_mem_config.value_or(a.memory_config()), std::nullopt, pad_value);
    };

    // An MX tile (Quasar) is not a flat element array: only the 4D CN permute moves whole tiles. Every other MX
    // permute, including rank > 4, runs in bfloat16 and is packed back to MX. The bfloat16 copy is 2x the MX size (more
    // for a padded dim), so it is staged in DRAM rather than in the L1 the caller asked for. Sharded MX tensors are
    // rejected for those permutes: the bfloat16 detour is interleaved, so a sharded input or output would silently
    // change placement. Identity and CN permutes keep their native (sharded-capable) paths.
    if (tt::tt_metal::is_mx(a.dtype())) {
        bool identity = true;
        for (uint32_t i = 0; i < dims.size(); ++i) {
            identity = identity && dims[i] == i;
        }
        const bool is_cn_permute = rank == 4 && dims[0] == 1 && dims[1] == 0 && dims[2] == 2 && dims[3] == 3;
        if (!(identity && rank == 4) && !is_cn_permute) {
            TT_FATAL(
                !a.is_sharded() && !(output_mem_config.has_value() && output_mem_config->is_sharded()),
                "permute of an MX tensor ({}) supports interleaved input and output only; convert with "
                "ttnn.to_memory_config first.",
                a.dtype());
            const auto dram = ttnn::DRAM_MEMORY_CONFIG;
            auto as_bf16 = ttnn::typecast(a, DataType::BFLOAT16, dram);
            auto permuted = permute_impl(as_bf16, dims, dram, pad_value);
            return ttnn::typecast(permuted, a.dtype(), output_mem_config.value_or(a.memory_config()));
        }
    }

    if (rank > 4) {
        if (a.is_sharded()) {
            // Preserve input's shard layout; compute_output_specs derives a valid spec.
            const auto& input_memory_config = a.memory_config();
            auto effective_config = output_mem_config.value_or(
                input_memory_config.created_with_nd_shard_spec()
                    ? MemoryConfig(input_memory_config.buffer_type(), input_memory_config.nd_shard_spec())
                    : MemoryConfig(input_memory_config.memory_layout(), input_memory_config.buffer_type()));
            return ttnn::prim::permute(a, dims, effective_config, std::nullopt, pad_value);
        }
        return prim_permute(a);
    }

    TT_FATAL(dims.size() == 4, "Only 4D tensor are supported for permute.");
    uint32_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];

    auto formatted_input_tensor = a;
    // WH and CN should be supported without typecast.
    bool wh = N == 0 && C == 1 && H == 3 && W == 2;
    bool cn = N == 1 && C == 0 && H == 2 && W == 3;
    bool cnwh = N == 1 && C == 0 && H == 3 && W == 2;
    bool bfloat8_supported = wh || cn || cnwh;
    // Only the WH and CN kernels handle block-float tiles, so bfloat8_b and bfloat4_b go through bfloat16 elsewhere.
    // A sharded permute that keeps dim 0 runs as transposes, and ttnn::transpose does its own block-float conversion:
    // only its WH and CN kernels take block-float tiles, and HC converts to bfloat16 and back around the transpose.
    // So the conversion still happens for such a permute, just inside transpose, not here.
    const bool sharded_transpose_chain = a.is_sharded() && N == 0;
    const DataType input_dtype = formatted_input_tensor.dtype();
    bool typecast = (input_dtype == DataType::BFLOAT8_B || input_dtype == DataType::BFLOAT4_B) and !bfloat8_supported &&
                    !sharded_transpose_chain;
    // A sharded input stages its bfloat16 detour in DRAM, so the bfloat16 copies don't take L1 next to the input.
    const bool stage_in_dram = typecast && a.is_sharded();
    formatted_input_tensor = typecast && !stage_in_dram ? ttnn::typecast(formatted_input_tensor, DataType::BFLOAT16)
                                                        : formatted_input_tensor;

    auto output = formatted_input_tensor;
    auto transpose_wh = [&](const ttnn::Tensor& input,
                            const std::optional<MemoryConfig>& mem_config = std::nullopt) -> ttnn::Tensor {
        return ttnn::transpose(input, -2, -1, mem_config, 0.0f);
    };

    auto transpose_hc = [&](const ttnn::Tensor& input,
                            const std::optional<MemoryConfig>& mem_config = std::nullopt) -> ttnn::Tensor {
        return ttnn::transpose(input, 1, -2, mem_config, pad_value);
    };

    auto transpose_cn = [&](const ttnn::Tensor& input) -> ttnn::Tensor {
        return ttnn::transpose(input, 0, 1, output_mem_config, 0.0f);
    };

    // Sharded: decompose into transpose chains or fall back to prim::permute.
    if (a.is_sharded()) {
        if (N == 0 && C == 1 && H == 2 && W == 3) {
            output = formatted_input_tensor;
        } else if (N == 0 && C == 1 && H == 3 && W == 2) {
            output = transpose_wh(formatted_input_tensor, output_mem_config);
        } else if (N == 0 && C == 2 && H == 1 && W == 3) {
            output = transpose_hc(formatted_input_tensor, output_mem_config);
        } else if (N == 0 && C == 2 && H == 3 && W == 1) {
            output = transpose_wh(transpose_hc(formatted_input_tensor), output_mem_config);
        } else if (N == 0 && C == 3 && H == 1 && W == 2) {
            output = transpose_hc(transpose_wh(formatted_input_tensor), output_mem_config);
        } else if (N == 0 && C == 3 && H == 2 && W == 1) {
            output = transpose_wh(transpose_hc(transpose_wh(formatted_input_tensor)), output_mem_config);
        } else if (N == 1 && C == 0 && H == 2 && W == 3) {
            output = transpose_cn(formatted_input_tensor);
        } else {
            // Preserve input's shard layout; compute_output_specs derives a valid spec.
            const auto& input_memory_config = a.memory_config();
            auto effective_config = output_mem_config.value_or(
                input_memory_config.created_with_nd_shard_spec()
                    ? MemoryConfig(input_memory_config.buffer_type(), input_memory_config.nd_shard_spec())
                    : MemoryConfig(input_memory_config.memory_layout(), input_memory_config.buffer_type()));
            if (stage_in_dram) {
                // typecast can't change the memory layout, so the moves to and from DRAM are explicit. The conversion
                // back runs on the interleaved tensor, whose padding fill has no single-slice limit.
                const auto target_config =
                    PermuteDeviceOperation::compute_output_specs({dims, effective_config, pad_value}, {a, std::nullopt})
                        .memory_config();
                const auto dram = ttnn::DRAM_MEMORY_CONFIG;
                auto as_bf16 = ttnn::typecast(ttnn::to_memory_config(a, dram, std::nullopt), DataType::BFLOAT16);
                auto permuted = ttnn::prim::permute(as_bf16, dims, dram, std::nullopt, pad_value);
                return ttnn::to_memory_config(ttnn::typecast(permuted, input_dtype), target_config, std::nullopt);
            }
            output = ttnn::prim::permute(formatted_input_tensor, dims, effective_config, std::nullopt, pad_value);
        }
    } else {
        if (N == 0 && C == 1 && H == 2 && W == 3) {
            output = formatted_input_tensor;
        } else if (N == 0 && C == 1 && H == 3 && W == 2) {
            output = transpose_wh(formatted_input_tensor, output_mem_config);
        } else if (N == 0 && C == 2 && H == 1 && W == 3) {
            output = transpose_hc(formatted_input_tensor, output_mem_config);
        } else if (N == 1 && C == 0 && H == 2 && W == 3) {
            output = transpose_cn(formatted_input_tensor);
        } else {
            output = prim_permute(formatted_input_tensor);
        }
    }
    // Convert back to original dtype if typecast was performed.
    output = typecast && !stage_in_dram ? ttnn::typecast(output, input_dtype) : output;
    return output;
}

bool is_permute_nop(const ttnn::Tensor& a, const ttsl::SmallVector<uint32_t>& dims) {
    // Rank <= 1 is always a no-op.
    const auto rank = a.logical_shape().rank();
    if (rank <= 1) {
        return true;
    }

    // Identity permutation.
    ttsl::SmallVector<uint32_t> seq_dims(rank);
    std::iota(seq_dims.begin(), seq_dims.end(), 0);
    if (dims == seq_dims) {
        return true;
    }

    // TILE: last two dims must stay; RM: last dim must stay.
    if ((a.layout() == Layout::TILE && (dims[rank - 1] != rank - 1 || dims[rank - 2] != rank - 2)) ||
        (a.layout() == Layout::ROW_MAJOR && dims[rank - 1] != rank - 1)) {
        return false;
    }

    // Shape change → not a no-op.
    const auto& shape = a.logical_shape();
    ttsl::SmallVector<uint32_t> perm_shape(rank);
    for (uint32_t i = 0; i < rank; ++i) {
        perm_shape[i] = shape[dims[i]];
    }

    if (perm_shape != shape) {
        return false;
    }

    // Moving a dim with size > 1 changes physical layout.
    for (uint32_t i = 0; i < rank; ++i) {
        const uint32_t j = dims[i];
        if (i != j && shape[i] > 1) {
            return false;
        }
    }

    return true;
}

}  // namespace ttnn::operations::data_movement::detail

namespace ttnn {

ttnn::Tensor permute(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<int64_t>& dims,
    const std::optional<MemoryConfig>& memory_config,
    float pad_value) {
    const auto input_rank = input_tensor.logical_shape().rank();
    TT_FATAL(
        input_rank == dims.size(),
        "The number of dimensions in the tensor input does not match the length of the desired ordering");
    TT_FATAL(is_device_tensor(input_tensor), "Tensor must already be on device");

    ttsl::SmallVector<uint32_t> normalized_dims(dims.size());
    std::transform(dims.begin(), dims.end(), normalized_dims.begin(), [input_tensor](std::int64_t idx) {
        return input_tensor.logical_shape().get_normalized_index(idx);
    });
    // A permutation repeats no dimension. Torch rejects one ("repeated dim in permute"), and with a
    // repeated entry some dimension is dropped, so the output has the same volume as the input but
    // values from the wrong places, with nothing to catch it: the check above only counts the
    // entries, and get_normalized_index only bounds each one independently.
    {
        ttsl::SmallVector<uint32_t> sorted_dims(normalized_dims);
        std::sort(sorted_dims.begin(), sorted_dims.end());
        const bool has_duplicate_dims = std::adjacent_find(sorted_dims.begin(), sorted_dims.end()) != sorted_dims.end();
        if (has_duplicate_dims) {
            std::string dims_string;
            for (const int64_t dim : dims) {
                dims_string += std::to_string(dim);
                dims_string += ",";
            }
            dims_string.pop_back();
            TT_FATAL(
                false,
                "permute dims [{}] must be a permutation of the tensor's {} dimensions, but they repeat one",
                dims_string,
                input_rank);
        }
    }
    if (operations::data_movement::detail::is_permute_nop(input_tensor, normalized_dims)) {
        return ttnn::to_memory_config(input_tensor, memory_config.value_or(input_tensor.memory_config()));
    }
    operations::data_movement::validate_default_tile(input_tensor, "ttnn.permute");

    auto adjust_order = [](const ttsl::SmallVector<uint32_t>& dims) {
        ttsl::SmallVector<uint32_t> new_order;
        TT_FATAL(dims.size() <= 4, "Minimum rank of tensor required is 4");
        int additional_ranks = 4 - dims.size();
        for (int i = 0; i < additional_ranks; i++) {
            new_order.push_back(i);
        }
        for (unsigned int dim : dims) {
            new_order.push_back(dim + additional_ranks);
        }
        return new_order;
    };
    auto itensor = (input_tensor.logical_shape().rank() < 4) ? ttnn::unsqueeze_to_4D(input_tensor) : input_tensor;
    auto iorder = normalized_dims.size() < 4 ? adjust_order(normalized_dims) : normalized_dims;

    const auto input_layout = input_tensor.layout();

    // prim::permute stages a row-major output whose sharded rows are not aligned, so any shard width works here.
    auto output_tensor = operations::data_movement::detail::permute_impl(itensor, iorder, memory_config, pad_value);
    output_tensor = ttnn::to_layout(output_tensor, input_layout);

    if (input_rank < 4) {
        output_tensor = ttnn::squeeze_from_4D(output_tensor, input_rank);
    }

    return output_tensor;
}

ttnn::Tensor permute(const ttnn::Tensor& input_tensor, const ttsl::SmallVector<int64_t>& dims, float pad_value) {
    return permute(input_tensor, dims, std::nullopt, pad_value);
}

}  // namespace ttnn

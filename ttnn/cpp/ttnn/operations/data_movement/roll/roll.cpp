// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "roll.hpp"

#include <algorithm>
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/tilize/tilize.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/data_movement/roll/device/roll_device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <enchantum/enchantum.hpp>

namespace ttnn {

ttnn::Tensor roll(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<int>& shifts,
    const ttsl::SmallVector<int>& input_dims,
    const std::optional<MemoryConfig>& memory_config) {
    ttnn::Tensor result = input_tensor;
    auto size = result.logical_shape();
    int num_dims = size.rank();

    TT_FATAL(
        !shifts.empty() && shifts.size() == input_dims.size(),
        "Roll expects shifts {} and dims {} to have the same length",
        shifts.size(),
        input_dims.size());

    for (int dim : input_dims) {
        TT_FATAL(
            dim >= -num_dims && dim < num_dims,
            "Invalid dimension index {}. The dimension must be within the range [{}, {}].",
            dim,
            -num_dims,
            num_dims - 1);
    }

    if (input_tensor.logical_volume() == 0) {
        return memory_config.has_value() ? ttnn::to_memory_config(input_tensor, *memory_config, std::nullopt)
                                         : input_tensor;
    }

    std::vector<int> adjusted_shifts(shifts.begin(), shifts.end());

    for (size_t i = 0; i < adjusted_shifts.size(); ++i) {
        int shift = adjusted_shifts[i];
        int dim = input_dims[i];

        int shift_size = input_tensor.logical_shape()[dim];
        adjusted_shifts[i] = ((shift % shift_size) + shift_size) % shift_size;
    }

    // A block-float (BFLOAT8_B or BFLOAT4_B) roll keeps its dtype and values only when it moves whole tiles in the
    // last two dims. A dim whose shift is a multiple of its size moves nothing, so it needs no check.
    if (is_block_float(input_tensor.dtype())) {
        for (size_t i = 0; i < shifts.size(); ++i) {
            const int dim = input_dims[i] < 0 ? input_dims[i] + num_dims : input_dims[i];
            if (dim < num_dims - 2 || adjusted_shifts[i] == 0) {
                continue;
            }
            const int tile_dim = static_cast<int>(
                dim == num_dims - 1 ? tt::constants::TILE_WIDTH : tt::constants::TILE_HEIGHT);
            const int dim_size = static_cast<int>(size[dim]);
            TT_FATAL(
                dim_size % tile_dim == 0 && adjusted_shifts[i] % tile_dim == 0,
                "Roll of a {} tensor needs each rolled dimension among the last two to have a size and a shift "
                "that are multiples of {}; got size {} and shift {} for dimension {}",
                enchantum::to_string(input_tensor.dtype()),
                tile_dim,
                dim_size,
                shifts[i],
                input_dims[i]);
        }
    }

    // An MX tile (Quasar) carries per-block shared exponents, so a roll can only move it as whole tiles: a shift
    // along a leading dim, or a shift along one of the last two dims that is a multiple of the tile size (the
    // slices below then copy whole tiles and the concat joins tile-aligned pieces). Any other roll runs in bfloat16
    // (staged in DRAM) and is packed back to the input's MX format. The detour is interleaved, so a sharded input
    // or output would silently change placement: reject it.
    if (tt::tt_metal::is_mx(input_tensor.dtype())) {
        bool moves_whole_tiles = num_dims >= 2;
        for (size_t i = 0; i < adjusted_shifts.size(); ++i) {
            const int dim = input_dims[i] < 0 ? input_dims[i] + num_dims : input_dims[i];
            if (dim >= num_dims - 2) {
                constexpr int tile_dim = 32;
                moves_whole_tiles = moves_whole_tiles && (adjusted_shifts[i] % tile_dim == 0) &&
                                    (input_tensor.logical_shape()[dim] % tile_dim == 0);
            }
        }
        if (!moves_whole_tiles) {
            TT_FATAL(
                !input_tensor.is_sharded() && !(memory_config.has_value() && memory_config->is_sharded()),
                "roll of an MX tensor ({}) by a shift that is not a whole number of tiles supports interleaved input "
                "and output only; convert with ttnn.to_memory_config first.",
                input_tensor.dtype());
            auto as_bf16 = ttnn::typecast(input_tensor, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
            auto rolled = roll(as_bf16, shifts, input_dims, ttnn::DRAM_MEMORY_CONFIG);
            return ttnn::typecast(rolled, input_tensor.dtype(), memory_config.value_or(input_tensor.memory_config()));
        }
    }

    const ttsl::SmallVector<int> stride_vector(num_dims, 1);

    // Sharded inputs use the native sharded roll device op, applied one dim at a time. A
    // tilized roll is native only when shifts on the last two dims are tile-aligned (a
    // whole-tile permutation); otherwise untilize/roll/tilize while staying sharded.
    const bool is_sharded = input_tensor.is_sharded();
    const bool is_tile = input_tensor.layout() == ttnn::TILE_LAYOUT;
    // Preserve input layout by default; caller may override with an explicit memory_config.
    const auto& native_mem_config = input_tensor.memory_config();
    const auto output_mem_config = memory_config.value_or(native_mem_config);

    // A zero shift never reaches the device op below, so padding only matters for non-zero shifts.
    const bool has_shift = std::any_of(adjusted_shifts.begin(), adjusted_shifts.end(), [](int s) { return s != 0; });
    if (is_sharded && has_shift &&
        (!input_tensor.shard_spec().has_value() || ttnn::prim::sharded_roll_input_has_padding(input_tensor))) {
        // The native roll needs a 2D shard spec, which an ND shard spec does not always flatten to, and
        // would move padding into real data, so roll the logical shape in DRAM.
        const ttnn::Tensor interleaved = ttnn::to_memory_config(input_tensor, ttnn::DRAM_MEMORY_CONFIG, std::nullopt);
        return ttnn::to_memory_config(roll(interleaved, shifts, input_dims), output_mem_config, std::nullopt);
    }

    if (is_sharded) {
        bool native_ok = true;
        if (is_tile) {
            constexpr int tile_dim = 32;
            for (size_t i = 0; i < adjusted_shifts.size(); ++i) {
                int dim = input_dims[i];
                if (dim < 0) {
                    dim += num_dims;
                }
                if ((dim == num_dims - 1 || dim == num_dims - 2) && (adjusted_shifts[i] % tile_dim) != 0) {
                    native_ok = false;
                    break;
                }
            }
        } else {
            // DRAM RM reader stages sources in `src_base[2]`; higher-dim rolls whose shard band
            // straddles an outer-dim period can need 3+ sources → route via interleaved.
            for (size_t i = 0; i < adjusted_shifts.size(); ++i) {
                int dim = input_dims[i];
                if (dim < 0) {
                    dim += num_dims;
                }
                if (ttnn::prim::dram_rm_roll_needs_extra_source_shards(
                        input_tensor,
                        static_cast<uint32_t>(adjusted_shifts[i]),
                        static_cast<int32_t>(dim))) {
                    native_ok = false;
                    break;
                }
            }
        }

        if (native_ok) {
            for (size_t i = 0; i < adjusted_shifts.size(); ++i) {
                int dim = input_dims[i];
                if (dim < 0) {
                    dim += num_dims;
                }
                // adjusted_shifts[i] is already normalized to [0, shape[dim]).
                const int shift = adjusted_shifts[i];
                if (shift == 0) {
                    continue;
                }
                result = ttnn::prim::roll_sharded(
                    result, static_cast<uint32_t>(shift), static_cast<int32_t>(dim), native_mem_config);
            }
            // Apply requested output memory config if different from the input's.
            if (output_mem_config != native_mem_config) {
                result = ttnn::to_memory_config(result, output_mem_config, std::nullopt);
            }
            return result;
        }

        ttnn::Tensor rolled;
        if (is_tile) {
            // Sub-tile rotation must move elements inside tiles: untilize, roll, tilize, all
            // staying sharded in L1.
            ttnn::Tensor rm = ttnn::untilize(input_tensor, native_mem_config);
            ttnn::Tensor rolled_rm = roll(rm, shifts, input_dims);
            rolled = ttnn::tilize(rolled_rm, native_mem_config, input_tensor.dtype());
        } else {
            // RM sharded fallback: interleaved DRAM round-trip. Recurses into the interleaved
            // slice+concat branch below, then reshards back to the caller's requested config.
            ttnn::Tensor interleaved = ttnn::to_memory_config(input_tensor, ttnn::DRAM_MEMORY_CONFIG, std::nullopt);
            rolled = roll(interleaved, shifts, input_dims);
        }
        if (output_mem_config != rolled.memory_config()) {
            return ttnn::to_memory_config(rolled, output_mem_config, std::nullopt);
        }
        return rolled;
    }

    for (size_t i = 0; i < adjusted_shifts.size(); ++i) {
        int dim = input_dims[i];

        if (dim < 0) {
            dim += num_dims;
        }

        // adjusted_shifts[i] is already normalized to [0, shape[dim]).
        const int shift = adjusted_shifts[i];
        if (shift == 0) {
            continue;
        }

        ttsl::SmallVector<int> start_left(num_dims, 0), end_left;
        ttsl::SmallVector<int> start_right(num_dims, 0), end_right;

        for (int j = 0; j < num_dims; ++j) {
            end_left.push_back(size[j]);
            end_right.push_back(size[j]);
        }

        start_left[dim] = size[dim] - shift;
        start_right[dim] = 0;
        end_right[dim] = size[dim] - shift;

        ttnn::Tensor left_part = ttnn::slice(result, start_left, end_left, stride_vector);
        ttnn::Tensor right_part = ttnn::slice(result, start_right, end_right, stride_vector);

        std::vector<ttnn::Tensor> tensors_to_concat = {left_part, right_part};
        result = ttnn::concat(tensors_to_concat, dim);
    }

    if (output_mem_config != result.memory_config()) {
        result = ttnn::to_memory_config(result, output_mem_config, std::nullopt);
    }
    return result;
}

ttnn::Tensor roll(const ttnn::Tensor& input_tensor, const int shift, const std::optional<MemoryConfig>& memory_config) {
    // Rolling the flattened tensor moves values across tile rows, which a block-float tensor can't keep.
    TT_FATAL(
        !is_block_float(input_tensor.dtype()),
        "Roll of a {0} tensor needs dim; roll without dim does not support {0}",
        enchantum::to_string(input_tensor.dtype()));
    // The flatten reshape to [1, total_elements] does not preserve sharding.
    TT_FATAL(
        !input_tensor.is_sharded(),
        "ttnn::roll without dims does not support sharded inputs. Convert to interleaved first.");

    // Flattening re-cuts every tile, which an MX tile (Quasar, per-block shared exponents) cannot take: roll the
    // bfloat16 copy and pack the result back to the input's MX format.
    if (tt::tt_metal::is_mx(input_tensor.dtype())) {
        TT_FATAL(
            !(memory_config.has_value() && memory_config->is_sharded()),
            "roll of an MX tensor ({}) without dims supports interleaved output only.",
            input_tensor.dtype());
        auto as_bf16 = ttnn::typecast(input_tensor, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
        auto rolled = roll(as_bf16, shift, ttnn::DRAM_MEMORY_CONFIG);
        return ttnn::typecast(rolled, input_tensor.dtype(), memory_config.value_or(input_tensor.memory_config()));
    }

    ttsl::SmallVector<int> shifts = {shift};
    ttsl::SmallVector<int> dims = {1};  // Rolling will happen on dimension 1 after flattening

    auto original_shape = input_tensor.logical_shape();

    // Calculate total number of elements for flattening
    int total_elements = 1;
    for (int i = 0; i < original_shape.rank(); ++i) {
        total_elements *= original_shape[i];
    }

    // Flatten the input tensor to shape [1, total_elements]
    ttnn::Tensor result = ttnn::reshape(input_tensor, ttnn::Shape({1, total_elements}));

    result = roll(result, shifts, dims, memory_config);
    // Reshape back to the original shape
    result = ttnn::reshape(result, ttnn::Shape(original_shape));

    return result;
}

ttnn::Tensor roll(
    const ttnn::Tensor& input_tensor,
    const int shift,
    const int dim,
    const std::optional<MemoryConfig>& memory_config) {
    ttsl::SmallVector<int> shifts = {shift};
    ttsl::SmallVector<int> dims = {dim};

    return roll(input_tensor, shifts, dims, memory_config);
}

}  // namespace ttnn

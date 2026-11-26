// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <functional>
#include <type_traits>
#include <utility>
#include <variant>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <ttnn/tensor/layout/tensor_layout.hpp>
#include <ttnn/tensor/tensor_spec.hpp>

#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/reshape_on_device/reshape.hpp"
#include "ttnn/operations/data_movement/sharded/sharded_to_interleaved/sharded_to_interleaved.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/functions.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/experimental/tensor_apis_with_pad_values.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>

#include <algorithm>
#include <cmath>

#include "reshape.hpp"
#include "reshape_common.hpp"
#include "reshape_host_retile.hpp"
#include "device/reshape_device_operation.hpp"
#include "reshape_force.hpp"
#include "codegen/reshape_codegen_device_operation.hpp"
#include "codegen/reshape_codegen_supported.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::operations::data_movement {
namespace detail {

static uint32_t collapse_second_dim(const ttnn::Shape& shape) {
    TT_FATAL((shape.rank() != 0), "Can't collapse rank 0 tensor shape");
    uint32_t second_dim = 1;
    for (int64_t i = 0; i < static_cast<int64_t>(shape.rank()) - 1; ++i) {
        second_dim = second_dim * shape[i];
    }
    return second_dim;
}

// Largest n in [1, max_n] with dim % n == 0 and (dim / n) % align == 0, else 0.
static uint32_t find_best_n_1d(uint32_t dim, uint32_t max_n, uint32_t align) {
    for (uint32_t n = max_n; n > 0; n--) {
        if (dim % n == 0 && (dim / n) % align == 0) {
            return n;
        }
    }
    return 0;
}

// Flatten PadValue to float for fill_implicit_tile_padding.
//   - uint32 + FLOAT32: caller-supplied uint32 is the bit pattern of the desired float, use bit_cast.
//   - Otherwise: caller-supplied value is a numeric integer or float, use static_cast.
// Note: integer pad values > 2^24 lose precision through this float bottleneck.
static float pad_value_as_float(const PadValue& pad_value, DataType dtype) {
    return std::visit(
        [dtype](auto v) -> float {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, uint32_t>) {
                if (dtype == DataType::FLOAT32) {
                    return std::bit_cast<float>(v);
                }
            }
            return static_cast<float>(v);
        },
        pad_value);
}

// fill_implicit_tile_padding for an interleaved rank-3 tensor. fill_pad has no UINT8 kernel, so UINT8 is filled
// in BFLOAT16 (every value 0..255 is exact there) and cast back, which leaves the logical data untouched.
static ttnn::Tensor fill_tile_padding_interleaved(const ttnn::Tensor& tensor, float fill_value) {
    // typecast needs interleaved tensors, so callers with a sharded tensor convert it first.
    TT_FATAL(!tensor.memory_config().is_sharded(), "fill_tile_padding_interleaved requires an interleaved tensor");
    if (tensor.dtype() != DataType::UINT8) {
        return ttnn::fill_implicit_tile_padding(tensor, fill_value, std::nullopt);
    }
    // Normalize first so a fractional or out-of-range pad_value ends up as the same uint8 every other
    // data-movement op writes (truncated, saturated), not whatever BFLOAT16 rounds it to.
    const float uint8_fill_value = static_cast<float>(pack_scalar_into_uint32(DataType::UINT8, fill_value) & 0xFFu);
    auto as_bf16 = ttnn::typecast(tensor, DataType::BFLOAT16);
    as_bf16 = ttnn::fill_implicit_tile_padding(as_bf16, uint8_fill_value, std::nullopt);
    return ttnn::typecast(as_bf16, DataType::UINT8);
}

// True if the inner-2D of `shape` is not tile-aligned, i.e. the tiled output has implicit padding lanes.
static bool has_inner_2d_tile_padding(const ttnn::Shape& shape) {
    TT_FATAL(shape.rank() >= 2, "has_inner_2d_tile_padding requires rank at least 2 but rank is {}", shape.rank());
    return (shape[-1] % tt::constants::TILE_WIDTH != 0) || (shape[-2] % tt::constants::TILE_HEIGHT != 0);
}

// Returns a sharded output MemoryConfig, or INTERLEAVED if no valid grid exists.
// Callers must check is_sharded() before calling interleaved_to_sharded.
//
// `explicit_memory_config`: caller passed `memory_config` to the public API; honor
// a supplied BLOCK spec when tile-aligned and its grid covers the output.
//
// `input_shard_spec`: when `memory_config` is sharded but has no shard_spec, seed
// derivation from the input tensor's spec (layout should match the input).
MemoryConfig recompute_shard_spec_for_output(
    const MemoryConfig& memory_config,
    const tt::tt_metal::TensorSpec& output_shape,
    bool explicit_memory_config = false,
    const std::optional<tt::tt_metal::ShardSpec>& input_shard_spec = std::nullopt) {
    // Auto-derive: caller asked for a sharded output but didn't pin a shard_spec. Seed
    // from input_shard_spec (typically the input tensor's) and re-enter. The caller's
    // layout and buffer_type are preserved; the full ShardSpec (grid, orientation, and
    // per-core shape) comes from the input and will be re-derived for the output shape.
    if (!memory_config.shard_spec().has_value() && input_shard_spec.has_value()) {
        MemoryConfig seeded{memory_config.memory_layout(), memory_config.buffer_type(), input_shard_spec};
        // Layout-only request: re-derive shard_spec for output_shape; skip BLOCK explicit override.
        return recompute_shard_spec_for_output(seeded, output_shape, /*explicit_memory_config=*/false, std::nullopt);
    }
    auto output_mem_config = memory_config;
    TT_FATAL(
        memory_config.shard_spec().has_value(),
        "ttnn.reshape: sharded output memory_config (layout={}) was supplied without a shard_spec, "
        "and no input_shard_spec is available (input is likely interleaved). Either provide a "
        "shard_spec on memory_config or omit memory_config to inherit it from the input tensor.",
        memory_config.memory_layout());
    const auto& source_shard_spec = memory_config.shard_spec().value();
    auto orientation = source_shard_spec.orientation;

    auto alignment = output_shape.page_config().get_recommended_shard_shape_alignment(output_shape.data_type());
    uint32_t align_h = alignment.size() >= 2 ? alignment[-2] : 1;
    uint32_t align_w = alignment.size() >= 1 ? alignment[-1] : 1;
    auto phys_h = output_shape.physical_shape().height();
    auto phys_w = output_shape.physical_shape().width();

    // Reject non-rectangular grids; bounding_box() would silently include extra cores.
    // TODO: search for a rectangular sub-grid inside the input before falling back.
    auto input_bbox = source_shard_spec.grid.bounding_box();
    if (input_bbox.size() != source_shard_spec.grid.num_cores()) {
        log_warning(
            tt::LogOp,
            "ttnn.reshape: shard grid is non-rectangular "
            "(bbox cores={}, grid cores={}); falling back to INTERLEAVED",
            input_bbox.size(),
            source_shard_spec.grid.num_cores());
        return MemoryConfig{TensorMemoryLayout::INTERLEAVED, memory_config.buffer_type()};
    }

    const auto start = input_bbox.start_coord;
    const uint32_t grid_x = input_bbox.grid_size().x;
    const uint32_t grid_y = input_bbox.grid_size().y;
    const auto layout = memory_config.memory_layout();

    // Caller-explicit override: keep the supplied spec when it tile-aligns and its
    // grid covers the output's physical extent. Lets callers preserve a layout their
    // downstream ops are tuned for, even when our derived sub-grid would be smaller.
    if (explicit_memory_config && layout == TensorMemoryLayout::BLOCK_SHARDED) {
        const auto& shard_shape = source_shard_spec.shape;
        uint32_t shard_h = shard_shape[0];
        uint32_t shard_w = shard_shape[1];
        bool is_rm = (orientation == ShardOrientation::ROW_MAJOR);
        uint32_t cores_h = is_rm ? grid_y : grid_x;
        uint32_t cores_w = is_rm ? grid_x : grid_y;
        bool tile_aligned = (align_h == 0 || shard_h % align_h == 0) && (align_w == 0 || shard_w % align_w == 0);
        bool covers_output = ((uint64_t)cores_h * shard_h >= phys_h) && ((uint64_t)cores_w * shard_w >= phys_w);
        if (tile_aligned && covers_output) {
            return memory_config;
        }
    }

    if (layout == TensorMemoryLayout::BLOCK_SHARDED) {
        bool is_rm = (orientation == ShardOrientation::ROW_MAJOR);
        uint32_t max_ny = is_rm ? grid_y : grid_x;
        uint32_t max_nx = is_rm ? grid_x : grid_y;
        uint32_t ny = find_best_n_1d(phys_h, max_ny, align_h);
        uint32_t nx = find_best_n_1d(phys_w, max_nx, align_w);

        // Unreachable when phys dims are aligned (n=1 always valid); kept as a safety net.
        if (ny == 0 || nx == 0) {
            log_warning(
                tt::LogOp,
                "ttnn.reshape: cannot find valid BLOCK_SHARDED grid for output "
                "(phys_h={}, phys_w={}, align_h={}, align_w={}); falling back to INTERLEAVED",
                phys_h,
                phys_w,
                align_h,
                align_w);
            return MemoryConfig{TensorMemoryLayout::INTERLEAVED, memory_config.buffer_type()};
        }

        CoreCoord new_end =
            is_rm ? CoreCoord{start.x + nx - 1, start.y + ny - 1} : CoreCoord{start.x + ny - 1, start.y + nx - 1};
        output_mem_config = output_shape.block_sharded(CoreRange{start, new_end}, orientation).memory_config();
    } else if (layout == TensorMemoryLayout::HEIGHT_SHARDED || layout == TensorMemoryLayout::WIDTH_SHARDED) {
        const bool is_height = (layout == TensorMemoryLayout::HEIGHT_SHARDED);
        const uint32_t num_cores = source_shard_spec.grid.num_cores();
        const uint32_t phys_dim = is_height ? phys_h : phys_w;

        // Preserve the input grid; height/width_sharded() rounds the per-core shape up
        // to tile alignment without changing the grid itself.
        output_mem_config = is_height ? output_shape.height_sharded(source_shard_spec.grid, orientation).memory_config()
                                      : output_shape.width_sharded(source_shard_spec.grid, orientation).memory_config();

        // Warn when each core's shard slot is much larger than the data slice it actually backs.
        // 4x threshold skips the benign 2x case (e.g. 16-row data in a 32-row tile slot) and
        // only flags genuinely over-padded shards (e.g. UFLD V2's ~6.4x case).
        constexpr uint32_t kOverpadWarnThreshold = 4;
        if (output_mem_config.shard_spec().has_value()) {
            const auto& out_shape = output_mem_config.shard_spec().value().shape;
            const uint32_t shard_dim = is_height ? out_shape[0] : out_shape[1];
            const uint32_t data_per_core = (phys_dim + num_cores - 1) / num_cores;
            if (data_per_core > 0 && shard_dim / data_per_core >= kOverpadWarnThreshold) {
                log_warning(
                    tt::LogOp,
                    "ttnn.reshape: {} output per-core shard ({} {}) is {}x its per-core data "
                    "slice ({} {}) for phys_{}={} on {} cores. Per-core L1 is dominated by "
                    "padding; consider a smaller core grid or INTERLEAVED.",
                    layout,
                    shard_dim,
                    is_height ? "rows" : "cols",
                    shard_dim / data_per_core,
                    data_per_core,
                    is_height ? "rows" : "cols",
                    is_height ? 'h' : 'w',
                    phys_dim,
                    num_cores);
            }
        }
    } else {
        TT_FATAL(
            false, "Unsupported memory layout {}: expected BLOCK_SHARDED, HEIGHT_SHARDED, or WIDTH_SHARDED", layout);
    }
    return output_mem_config;
}

ttnn::Tensor perform_reshape_on_2D_RM(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const MemoryConfig& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    // RM kernel assumes linear page ordering; use s2i/i2s for sharded buffers.
    auto temp_tensor = tensor;
    auto intermediate_out_memory_config = memory_config;

    if (tensor.memory_config().is_sharded()) {
        TT_FATAL(!sub_core_grid.has_value(), "Sharded reshape does not support sub core grid specification\n");
        MemoryConfig temp_memory_config{TensorMemoryLayout::INTERLEAVED, tensor.memory_config().buffer_type()};
        temp_tensor = ttnn::sharded_to_interleaved(tensor, temp_memory_config, std::nullopt);
    }
    if (memory_config.is_sharded()) {
        intermediate_out_memory_config =
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, intermediate_out_memory_config.buffer_type()};
    }

    auto temp_tensor2 = ttnn::prim::reshape_view(
        temp_tensor, logical_shape, padded_shape, intermediate_out_memory_config, false, sub_core_grid);

    if (memory_config.is_sharded()) {
        TT_FATAL(!sub_core_grid.has_value(), "Sharded reshape does not support sub core grid specification\n");
        auto output_mem_config = recompute_shard_spec_for_output(
            memory_config,
            temp_tensor2.tensor_spec(),
            /*explicit_memory_config=*/false,
            tensor.memory_config().shard_spec());
        if (output_mem_config.is_sharded()) {
            return ttnn::interleaved_to_sharded(temp_tensor2, output_mem_config, std::nullopt);
        }
    }
    return temp_tensor2;
}

ttnn::Tensor fix_shape_and_perform_reshape_on_2D_RM(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const uint32_t tile_first_dim,
    const uint32_t tile_second_dim,
    const MemoryConfig& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    // This function turns a RM 2D->MD into an equivalent 2D->2D conversion and then turns the 2D output back to MD
    // using a 0 cost view
    TT_FATAL((logical_shape.rank() != 0), "Can't do reshape to rank 0 tensor");
    const uint32_t logical_second_dim = collapse_second_dim(logical_shape);
    const uint32_t padded_second_dim = collapse_second_dim(padded_shape);
    return PerformView(
        perform_reshape_on_2D_RM(
            tensor,
            ttnn::Shape({logical_second_dim, logical_shape[-1]}),
            ttnn::Shape({padded_second_dim, padded_shape[-1]}),
            memory_config,
            sub_core_grid),
        logical_shape,
        padded_shape,
        tile_first_dim,
        tile_second_dim);
}

// Wrapper to turn the ND-> MD problem into 3D->3D for tiled and 2D->2D for Row Major
ttnn::Tensor reshape_rm(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const uint32_t tile_first_dim,
    const uint32_t tile_second_dim,
    const MemoryConfig& memory_config,
    const PadValue& /*pad_value*/,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    // This function turns ND -> MD into 2D->MD for row major and 3D->MD for tiled using a 0 cost view
    TT_FATAL((tensor.logical_shape().rank() != 0), "Can't do reshape from rank 0 tensor");
    TT_FATAL(tensor.layout() == ttnn::ROW_MAJOR_LAYOUT, "Wrong layout in `reshape_rm` `");

    const auto& tensor_logical_shape = tensor.logical_shape();
    const auto& tensor_padded_shape = tensor.padded_shape();
    const uint32_t logical_second_dim = collapse_second_dim(tensor_logical_shape);
    const uint32_t padded_second_dim = collapse_second_dim(tensor_padded_shape);

    // Call reshape with the equivalent data 2D Row Major input tensor
    return fix_shape_and_perform_reshape_on_2D_RM(
        PerformView(
            tensor,
            Shape({logical_second_dim, tensor_logical_shape[-1]}),
            Shape({padded_second_dim, tensor_padded_shape[-1]}),
            tile_first_dim,
            tile_second_dim),
        logical_shape,
        padded_shape,
        tile_first_dim,
        tile_second_dim,
        memory_config,
        sub_core_grid);
}
}  // namespace detail

ttnn::Tensor PerformView(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const uint32_t tile_first_dim = tt::constants::TILE_HEIGHT,
    const uint32_t tile_second_dim = tt::constants::TILE_WIDTH,
    const bool keep_input_tiles) {
    if (tensor.logical_shape() == logical_shape && tensor.padded_shape() == padded_shape) {
        return tensor;
    }
    if (logical_shape.rank() == 1) {
        return ttnn::experimental::view(tensor, logical_shape);
    }
    // A TILE tensor padded past the next tile multiple (e.g. by tilize_with_val_padding) keeps its tiles where they are
    // in a view. When the last two dims don't change, the view keeps the input's padded last two dims and so reads the
    // same tiles; a padded shape rebuilt from the logical shape would read one slice's padding as the next slice.
    // Only view-style callers (ttnn.view and ttnn.reshape's view paths) ask for this: reshape_tiled's 3D view must
    // keep the tight padded shape it asks for, since the reshape program it feeds assumes tight tiles.
    const auto& input_logical_shape = tensor.logical_shape();
    if (keep_input_tiles && detail::is_padded_past_next_tile(tensor) && logical_shape[-1] == input_logical_shape[-1] &&
        logical_shape[-2] == input_logical_shape[-2]) {
        const auto& input_padded_shape = tensor.padded_shape();
        ttsl::SmallVector<uint32_t> view_padded_shape(logical_shape.cbegin(), logical_shape.cend());
        view_padded_shape[view_padded_shape.size() - 2] = input_padded_shape[-2];
        view_padded_shape[view_padded_shape.size() - 1] = input_padded_shape[-1];
        return ttnn::experimental::view(tensor, logical_shape, ttnn::Shape(view_padded_shape));
    }
    if (tensor.layout() == ttnn::TILE_LAYOUT &&
        (logical_shape[-1] % tile_first_dim != 0 || logical_shape[-2] % tile_second_dim != 0)) {
        return ttnn::experimental::view(tensor, logical_shape, compute_padded_shape(logical_shape));
    }
    // Perform a reshape (view)
    return ttnn::experimental::view(tensor, logical_shape, padded_shape);
}

std::pair<ttnn::Shape, ttnn::Shape> shape_corrector(
    const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape, const ttnn::Shape& padded_shape) {
    // Correct the shape to account for inferred dimensions
    uint32_t input_volume = tensor.logical_volume();
    uint32_t output_volume = 1;
    uint32_t inferred_dim = -1;
    for (uint32_t i = 0; i < logical_shape.rank(); i++) {
        if ((static_cast<int>(logical_shape[i])) == -1) {
            if (inferred_dim != -1) {
                TT_FATAL(false, "Only one dimension can be inferred in reshape");
            }
            inferred_dim = i;
        } else {
            output_volume = output_volume * logical_shape[i];
        }
    }
    if (inferred_dim == -1) {
        return {logical_shape, padded_shape};
    }

    uint32_t implied_dim_value = (output_volume == 0) ? 0 : input_volume / output_volume;
    ttnn::Shape new_shape = logical_shape;
    new_shape[inferred_dim] = implied_dim_value;
    return {new_shape, new_shape};
}

ttnn::Tensor reshape_tiled(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const MemoryConfig& memory_config,
    const PadValue& pad_value,
    const bool recreate_mapping_tensor,
    const std::optional<CoreRangeSet>& sub_core_grid,
    bool explicit_memory_config,
    const bool skip_padding_fill,
    const bool pad_value_explicit) {
    // fill_implicit_tile_padding takes float; integer pad is not bit-exact for all dtypes/values.
    const float fill_value = detail::pad_value_as_float(pad_value, tensor.dtype());
    // squeeze input tensor and requested shape to 3D
    auto transform_to_3d = [](const auto& shape) -> ttnn::Shape {
        if (shape.rank() > 3) {
            return squeeze_shape_to_3D(shape);
        }
        if (shape.rank() < 3) {
            return unsqueeze_shape_to_3D(shape);
        }
        return shape;
    };

    const auto input_tensor_shape_3d = transform_to_3d(tensor.logical_shape());
    const auto requested_shape_3d = transform_to_3d(logical_shape);

    const auto requested_padded_shape_3d = compute_padded_shape(requested_shape_3d);
    const auto input_padded_shape_3d = compute_padded_shape(input_tensor_shape_3d);
    auto tensor3d = PerformView(tensor, input_tensor_shape_3d, input_padded_shape_3d);

    if (memory_config.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED ||
        memory_config.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED ||
        memory_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        TT_FATAL(!sub_core_grid.has_value(), "Sharded reshape does not support sub core grid specification\n");

        // Block-float (BFLOAT8_B / BFLOAT4_B): typecast kernels require interleaved inputs, so keep
        // both typecasts on interleaved tensors and only convert to sharded at the very end.
        if (is_block_float(tensor.dtype())) {
            if (tensor.memory_config().is_sharded()) {
                MemoryConfig working_input_memory_config{
                    TensorMemoryLayout::INTERLEAVED, tensor.memory_config().buffer_type()};
                tensor3d = ttnn::sharded_to_interleaved(tensor3d, working_input_memory_config, std::nullopt);
            }
            tensor3d = ttnn::typecast(tensor3d, DataType::BFLOAT16);

            MemoryConfig working_output_memory_config = memory_config;
            if (memory_config.is_sharded()) {
                working_output_memory_config =
                    MemoryConfig{TensorMemoryLayout::INTERLEAVED, working_output_memory_config.buffer_type()};
            }
            auto output_tensor_3d = ttnn::prim::reshape_view(
                tensor3d,
                requested_shape_3d,
                requested_padded_shape_3d,
                working_output_memory_config,
                recreate_mapping_tensor,
                sub_core_grid);
            // Fill in BF16 (rank-3, non-recursive). skip_padding_fill is *intentionally*
            // ignored for block-float: shared exponent over 16-elem sub-blocks would otherwise
            // let unfilled padding corrupt logical lanes. See skip_padding_fill docstring.
            if (detail::has_inner_2d_tile_padding(requested_shape_3d)) {
                output_tensor_3d = ttnn::fill_implicit_tile_padding(output_tensor_3d, fill_value, std::nullopt);
            }
            output_tensor_3d = ttnn::typecast(output_tensor_3d, tensor.dtype());
            if (memory_config.is_sharded()) {
                auto output_mem_config = detail::recompute_shard_spec_for_output(
                    memory_config,
                    output_tensor_3d.tensor_spec(),
                    explicit_memory_config,
                    tensor.memory_config().shard_spec());
                if (output_mem_config.is_sharded()) {
                    output_tensor_3d = ttnn::interleaved_to_sharded(output_tensor_3d, output_mem_config, std::nullopt);
                }
            }
            return PerformView(output_tensor_3d, logical_shape, compute_padded_shape(logical_shape));
        }

        // Direct sharded path: TILED factories use TensorAccessorArgs for transparent sharded I/O.
        // Temporary interleaved tt::tt_metal::TensorSpec provides physical dims and alignment to
        // recompute_shard_spec_for_output.
        MemoryConfig target_output_mem_config = memory_config;
        if (memory_config.is_sharded()) {
            MemoryConfig interleaved_output_mem_config{TensorMemoryLayout::INTERLEAVED, memory_config.buffer_type()};
            auto interleaved_output_spec = tt::tt_metal::TensorSpec(
                requested_shape_3d,
                tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                    tensor3d.dtype(),
                    tensor3d.tensor_spec().page_config(),
                    interleaved_output_mem_config,
                    requested_shape_3d,
                    requested_padded_shape_3d));
            target_output_mem_config = detail::recompute_shard_spec_for_output(
                memory_config, interleaved_output_spec, explicit_memory_config, tensor.memory_config().shard_spec());
        }

        // If recompute fell back to INTERLEAVED, un-shard the input so
        // prim::reshape_view sees matching layouts.
        if (tensor3d.memory_config().is_sharded() && !target_output_mem_config.is_sharded()) {
            MemoryConfig interleaved_input{TensorMemoryLayout::INTERLEAVED, tensor3d.memory_config().buffer_type()};
            tensor3d = ttnn::sharded_to_interleaved(tensor3d, interleaved_input, std::nullopt);
        }

        auto output_tensor_3d = ttnn::prim::reshape_view(
            tensor3d,
            requested_shape_3d,
            requested_padded_shape_3d,
            target_output_mem_config,
            recreate_mapping_tensor,
            sub_core_grid);

        // Fill implicit tile padding only when the caller explicitly asked for it (pad_value_explicit).
        // Default-on fill would write into "padding" lanes of prim::reshape_view, which can be a zero-cost
        // alias of the input buffer; in extreme low-rank cases (e.g. inner-2D (1, 1)) this clobbers
        // logical lanes of aliased tensors. Output may be sharded (typical) or INTERLEAVED if
        // recompute fell back; handle both. Tensors here are rank-3, so the fill stays
        // on its non-recursive path and cannot loop back into ttnn::reshape.
        if (pad_value_explicit && !skip_padding_fill && detail::has_inner_2d_tile_padding(requested_shape_3d)) {
            if (output_tensor_3d.memory_config().is_sharded()) {
                // TODO(#43090): drop this s2i/i2s detour once prim::fill_pad supports sharded buffers
                // without overflowing fill_pad_writer's per-core runtime-arg cap (341).
                const auto sharded_mem_config = output_tensor_3d.memory_config();
                MemoryConfig interleaved_mem{TensorMemoryLayout::INTERLEAVED, sharded_mem_config.buffer_type()};
                auto interleaved = ttnn::sharded_to_interleaved(output_tensor_3d, interleaved_mem, std::nullopt);
                interleaved = detail::fill_tile_padding_interleaved(interleaved, fill_value);
                output_tensor_3d = ttnn::interleaved_to_sharded(interleaved, sharded_mem_config, std::nullopt);
            } else {
                output_tensor_3d = detail::fill_tile_padding_interleaved(output_tensor_3d, fill_value);
            }
        }

        return PerformView(output_tensor_3d, logical_shape, compute_padded_shape(logical_shape));
    }

    // Interleaved (DRAM / L1) tensors: call prim::reshape_view directly.
    if (is_block_float(tensor.dtype())) {
        TT_FATAL(!sub_core_grid.has_value(), "Block-float reshape does not support sub core grid specification\n");
        tensor3d = ttnn::typecast(tensor3d, DataType::BFLOAT16);
    }

    auto updated_mem_config = memory_config;
    // If block/height-sharded output, compute the correct shard spec
    if (updated_mem_config.is_sharded()) {
        // Synthesize TensorLayout from the requested padded shape, but with an interleaved
        // MemoryConfig (no shard_spec). Dropping the shard_spec is what lets the tt::tt_metal::TensorSpec
        // constructor below skip its shape-fits-shard-grid validation, which would otherwise
        // apply the *input* shard_spec to the *output* shape and fatal. The padded shape
        // passed here ends up baked into the layout's alignment, so synthetic_spec.physical_shape()
        // exactly matches the requested padded shape, even if compute_padded_shape ever produced
        // dimensions that exceed tile alignment (e.g., due to shard-aware padding).
        auto synthetic_layout = tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            tensor3d.dtype(),
            tensor3d.tensor_spec().page_config(),
            MemoryConfig(updated_mem_config.buffer_type()),
            requested_shape_3d,
            requested_padded_shape_3d);

        // Construct synthetic tt::tt_metal::TensorSpec
        tt::tt_metal::TensorSpec synthetic_spec(requested_shape_3d, synthetic_layout);

        // Recompute the shard spec for the output tensor shape
        updated_mem_config = detail::recompute_shard_spec_for_output(
            updated_mem_config, synthetic_spec, explicit_memory_config, tensor.memory_config().shard_spec());
    }

    auto output_tensor_3d = ttnn::prim::reshape_view(
        tensor3d,
        requested_shape_3d,
        requested_padded_shape_3d,
        updated_mem_config,
        recreate_mapping_tensor,
        sub_core_grid);

    // Fill rules:
    //   - Block-float (BFLOAT8_B / BFLOAT4_B): ALWAYS fill (skip_padding_fill is ignored). The downstream
    //     typecast's 16-elem shared exponent would otherwise let unfilled padding corrupt logical lanes in
    //     the same block.
    //   - Otherwise (BF16/FP32/int): fill only when the caller EXPLICITLY passed pad_value. A default-on
    //     fill writes into "padding" lanes of prim::reshape_view, which can be a zero-cost alias of the
    //     input buffer; in extreme low-rank cases (e.g. inner-2D (1, 1)) this clobbers logical lanes of
    //     aliased tensors and silently corrupts unrelated callers (e.g. tt-train AdamW / ColumnParallel).
    //   - skip_padding_fill (when caller did pass pad_value) still suppresses non-block-float fills.
    const bool is_block_float_output = is_block_float(tensor.dtype());
    const bool should_fill = is_block_float_output || (pad_value_explicit && !skip_padding_fill);
    if (should_fill && detail::has_inner_2d_tile_padding(requested_shape_3d)) {
        output_tensor_3d = detail::fill_tile_padding_interleaved(output_tensor_3d, fill_value);
    }

    if (is_block_float(tensor.dtype())) {
        TT_FATAL(!sub_core_grid.has_value(), "Block-float reshape does not support sub core grid specification\n");
        output_tensor_3d = ttnn::typecast(output_tensor_3d, tensor.dtype());
    }

    return PerformView(output_tensor_3d, logical_shape, compute_padded_shape(logical_shape));
}

}  // namespace ttnn::operations::data_movement

namespace ttnn::operations::data_movement::detail {
namespace {

// The fill value as the decode type T, converted as the device fills convert it: integers are truncated and
// saturated (pack_scalar_into_uint32).
template <typename T>
T host_pad_value(float fill, tt::tt_metal::DataType dtype) {
    if constexpr (std::is_same_v<T, float>) {
        return fill;
    } else if constexpr (std::is_same_v<T, bfloat16>) {
        return bfloat16(fill);
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return std::isnan(fill) ? int8_t{0} : static_cast<int8_t>(std::clamp(std::trunc(fill), -128.0f, 127.0f));
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return std::bit_cast<int32_t>(pack_scalar_into_uint32(dtype, fill));
    } else {
        // UINT16 and UINT8 come back repeated in every lane; the low lane is the value.
        return static_cast<T>(pack_scalar_into_uint32(dtype, fill));
    }
}

// Decodes the host data as T and encodes it into spec, with fill in the tile padding when given (else 0).
template <typename T>
ttnn::Tensor host_encode(
    const tt::tt_metal::HostTensor& host,
    const tt::tt_metal::TensorSpec& spec,
    tt::tt_metal::DataType decode_dtype,
    std::optional<float> fill) {
    if (!fill.has_value()) {
        return ttnn::Tensor(tt::tt_metal::to_tensor_spec<T>(host, spec));
    }
    return ttnn::Tensor(
        tt::tt_metal::host_tensor_to_tensor_spec_with_pad_value<T>(host, spec, host_pad_value<T>(*fill, decode_dtype)));
}

// to_tensor_spec decodes the host data as T: FLOAT32 when a block format is on either side, else the source dtype.
ttnn::Tensor host_tensor_to_spec(
    const ttnn::Tensor& tensor, const tt::tt_metal::TensorSpec& spec, std::optional<float> fill = std::nullopt) {
    using tt::tt_metal::DataType;
    const DataType decode_dtype =
        tt::tt_metal::is_block_float(tensor.dtype()) || tt::tt_metal::is_block_float(spec.data_type())
            ? DataType::FLOAT32
            : tensor.dtype();
    const auto& host = tensor.host_tensor();
    switch (decode_dtype) {
        case DataType::FLOAT32: return host_encode<float>(host, spec, decode_dtype, fill);
        case DataType::BFLOAT16: return host_encode<bfloat16>(host, spec, decode_dtype, fill);
        case DataType::INT32: return host_encode<int32_t>(host, spec, decode_dtype, fill);
        case DataType::UINT32: return host_encode<uint32_t>(host, spec, decode_dtype, fill);
        case DataType::UINT16: return host_encode<uint16_t>(host, spec, decode_dtype, fill);
        case DataType::UINT8: return host_encode<uint8_t>(host, spec, decode_dtype, fill);
        case DataType::INT8: return host_encode<int8_t>(host, spec, decode_dtype, fill);
        default: TT_THROW("reshape: cannot re-tile a host tensor of dtype {}", tensor.dtype());
    }
}

// A host TILE buffer is stored in tile order, so giving it a new shape is a reshape only when the tiles keep
// their order: the this_is_view conditions minus the memory-config clauses, since a host tensor has no
// placement. The input must also have the standard tile padding for its shape: with a caller-chosen padded
// shape, the buffer holds more tiles than the new shape's spec describes. An ND-only readback is never kept as a
// view: the host view of an ND-sharded tensor takes no change of padded shape.
bool host_tile_view_keeps_order(const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape) {
    const auto& tensor_shape = tensor.logical_shape();
    // Only the padding matters here, so an interleaved config: a shard spec the tensor inherited may not fit the
    // standard padded shape and would make the spec throw.
    const tt::tt_metal::TensorSpec standard_spec(
        tensor_shape,
        tt::tt_metal::TensorLayout(
            tensor.dtype(),
            tt::tt_metal::PageConfig(ttnn::TILE_LAYOUT, tensor.tensor_spec().tile()),
            tt::tt_metal::MemoryConfig(tensor.memory_config().buffer_type())));
    const uint32_t tile_height = tensor.tensor_spec().tile().get_height();
    const uint32_t shape_last_dim = logical_shape.rank() >= 1 ? logical_shape[-1] : 1;
    const uint32_t tensor_shape_last_dim = tensor_shape.rank() >= 1 ? tensor_shape[-1] : 1;
    const uint32_t shape_second_last_dim = logical_shape.rank() >= 2 ? logical_shape[-2] : 1;
    const uint32_t tensor_shape_second_last_dim = tensor_shape.rank() >= 2 ? tensor_shape[-2] : 1;
    return !is_nd_sharded_memory_config(tensor.memory_config()) &&
           tensor.padded_shape() == standard_spec.padded_shape() && tensor_shape_last_dim == shape_last_dim &&
           (tensor_shape_second_last_dim == shape_second_last_dim ||
            (shape_second_last_dim % tile_height == 0 && tensor_shape_second_last_dim % tile_height == 0));
}

// Goes through row-major on the host and tiles the data again with the input's dtype and tile shape. Block formats
// have no row-major form, so that copy is FLOAT32. fill is the value for the new shape's tile padding;
// without it the padding is 0. A host readback keeps its device memory config, whose shard spec is sized for the old
// shape. So the row-major copy is interleaved, and a sharded output gets a shard spec derived for the new shape, as
// the device reshape derives an inherited one.
ttnn::Tensor retile_host_tensor(
    const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape, std::optional<float> fill) {
    using tt::tt_metal::DataType;
    using tt::tt_metal::PageConfig;
    using tt::tt_metal::TensorLayout;
    using tt::tt_metal::TensorSpec;
    const DataType dtype = tensor.dtype();
    const DataType row_major_dtype = tt::tt_metal::is_block_float(dtype) ? DataType::FLOAT32 : dtype;
    const MemoryConfig interleaved(tensor.memory_config().buffer_type());
    const TensorSpec row_major_spec(
        tensor.logical_shape(), TensorLayout(row_major_dtype, PageConfig(ttnn::ROW_MAJOR_LAYOUT), interleaved));
    const ttnn::Tensor reshaped =
        ttnn::experimental::view(host_tensor_to_spec(tensor, row_major_spec), logical_shape, logical_shape);
    const PageConfig tile_page(ttnn::TILE_LAYOUT, tensor.tensor_spec().tile());
    const TensorSpec interleaved_tile_spec(logical_shape, TensorLayout(dtype, tile_page, interleaved));
    MemoryConfig output_mem_config = drop_normalized_nd_shard_spec(tensor.memory_config());
    if (is_nd_sharded_memory_config(output_mem_config)) {
        output_mem_config = derive_nd_shard_spec_for_reshaped_output(
            output_mem_config, tensor.padded_shape(), interleaved_tile_spec.padded_shape(), /*is_tiled=*/true);
    } else if (output_mem_config.is_sharded()) {
        output_mem_config = recompute_shard_spec_for_output(
            output_mem_config, interleaved_tile_spec, /*explicit_memory_config=*/false, output_mem_config.shard_spec());
    }
    return host_tensor_to_spec(
        reshaped, TensorSpec(logical_shape, TensorLayout(dtype, tile_page, output_mem_config)), fill);
}

}  // namespace

std::optional<ttnn::Tensor> retile_host_reshape(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const std::optional<PadValue>& pad_value,
    bool skip_padding_fill) {
    if (tensor.layout() != ttnn::TILE_LAYOUT || padded_shape != logical_shape ||
        logical_shape.volume() != tensor.logical_volume() || host_tile_view_keeps_order(tensor, logical_shape)) {
        return std::nullopt;
    }
    // MX tensors take only views, on the host as on device.
    TT_FATAL(
        !tt::tt_metal::is_mx(tensor.dtype()),
        "reshape of a host MX tensor ({}) supports only views that keep its tiles in order; {} -> {} would re-tile it",
        tensor.dtype(),
        tensor.logical_shape(),
        logical_shape);
    std::optional<float> fill;
    if (pad_value.has_value() && (!skip_padding_fill || tt::tt_metal::is_block_float(tensor.dtype()))) {
        fill = pad_value_as_float(*pad_value, tensor.dtype());
    }
    return retile_host_tensor(tensor, logical_shape, fill);
}

namespace {

enum class ReshapeImpl { ROUTED, NATIVE, CODEGEN };

// A tiled reshape that keeps the last dim runs natively on
// ReshapeViewTiledRowsProgramFactory. Its kernels take the shapes as runtime
// args, so they compile once for every shape, and it keeps no page map. On a
// Wormhole chip it beat codegen's tile-rows program on most such shapes (median
// 0.78x of codegen's device time, 0.27x to 1.45x over 68 shapes), while
// codegen's tile-rows program compiles per shape. So routing leaves these calls
// to native. The worst case was a large unflatten with whole-tile C,
// [1,1,4800,256] to [1,64,75,256], at 1.45x. This function must accept only
// calls that reshape_view_tiled_keeps_last_dim accepts after the squeeze to
// rank 3, or they land on the page-map factory.
bool native_takes_row_factory(const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    const auto dtype = tensor.dtype();
    const bool native_dtype = dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || dtype == DataType::INT32 ||
                              dtype == DataType::UINT32 || is_block_float(dtype);
    if (tensor.layout() != Layout::TILE || !native_dtype || logical_shape.rank() < 2 ||
        tensor.logical_shape().rank() < 2 || tensor.logical_shape()[-1] != logical_shape[-1]) {
        return false;
    }
    const auto& tile = tensor.tensor_spec().tile();
    const auto tile_shape = tile.get_tile_shape();
    const auto face_shape = tile.get_face_shape();
    const auto& in = tensor.logical_shape();
    const auto& padded = tensor.padded_shape();
    return tile_shape[0] == TILE_HEIGHT && tile_shape[1] == TILE_WIDTH && face_shape[0] == 16 && face_shape[1] == 16 &&
           padded.rank() == in.rank() && padded[-1] == tt::round_up(in[-1], TILE_WIDTH) &&
           padded[-2] == tt::round_up(in[-2], TILE_HEIGHT);
}

// The codegen plan when routing should take it. The padded shape and pad_value are free-function arguments the prim
// never sees, so call_contract_violation checks them here.
std::optional<reshape_codegen::LaunchPlan> routed_codegen_plan(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const std::optional<PadValue>& pad_value,
    const MemoryConfig& mem_config,
    const std::optional<CoreRangeSet>& sub_core_grid) {
    if (!operations::data_movement::codegen_supported_on_arch(tensor) ||
        native_takes_row_factory(tensor, logical_shape) ||
        reshape_codegen::call_contract_violation(tensor, logical_shape, padded_shape, pad_value) != nullptr) {
        return std::nullopt;
    }
    auto planned = reshape_codegen::plan_codegen(tensor, logical_shape, mem_config, sub_core_grid);
    if (!planned.has_value()) {
        return std::nullopt;
    }
    const uint32_t num_cores = reshape_codegen::reshape_core_grid(tensor, sub_core_grid).num_cores();
    if (reshape_codegen::is_demoted(tensor, logical_shape, mem_config, num_cores, *planned)) {
        return std::nullopt;
    }
    return planned;
}

// Row-major copy of the logical values of a TILE tensor whose padded shape has whole padding tiles. The untilize
// rank adapter reshapes its input to 4D, which on this tensor would re-enter reshape's padding normalization, so a
// higher-rank input is collapsed to 4D here with a view that keeps its padding.
ttnn::Tensor untilize_whole_padding_tiles(
    const ttnn::Tensor& tensor, const std::optional<CoreRangeSet>& sub_core_grid) {
    const auto& logical = tensor.logical_shape();
    const auto& padded = tensor.padded_shape();
    const size_t rank = logical.rank();
    ttnn::Shape last_index = logical;
    for (size_t i = 0; i < rank; ++i) {
        last_index[i] -= 1;
    }
    if (rank <= 4) {
        return ttnn::untilize_with_unpadding(
            tensor, last_index, tensor.memory_config(), /*use_multicore=*/true, sub_core_grid);
    }
    for (size_t i = 1; i < rank - 3; ++i) {
        TT_FATAL(
            logical[i] == padded[i],
            "reshape: padding in dim {} of logical shape {} padded shape {} is not supported",
            i,
            logical,
            padded);
    }
    uint32_t outer_logical = 1;
    uint32_t outer_padded = 1;
    for (size_t i = 0; i < rank - 3; ++i) {
        outer_logical *= logical[i];
        outer_padded *= padded[i];
    }
    const ttnn::Shape logical_4d({outer_logical, logical[-3], logical[-2], logical[-1]});
    const ttnn::Shape padded_4d({outer_padded, padded[-3], padded[-2], padded[-1]});
    const ttnn::Shape last_index_4d({outer_logical - 1, last_index[-3], last_index[-2], last_index[-1]});
    const Tensor row_major = ttnn::untilize_with_unpadding(
        ttnn::experimental::view(tensor, logical_4d, padded_4d),
        last_index_4d,
        tensor.memory_config(),
        /*use_multicore=*/true,
        sub_core_grid);
    return ttnn::experimental::view(row_major, logical, logical);
}

ttnn::Tensor reshape_dispatch(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_input_shape,
    const ttnn::Shape& padded_input_shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill,
    const ReshapeImpl impl) {
    MemoryConfig mem_config = memory_config.value_or(tensor.memory_config());
    const bool explicit_memory_config = memory_config.has_value();
    auto layout = tensor.layout();
    auto tensor_shape = tensor.logical_shape();

    const auto [logical_shape, padded_shape] =
        operations::data_movement::shape_corrector(tensor, logical_input_shape, padded_input_shape);

    // Skips the arch gate like the gather/repeat/untilize forced entries, so a caller can force codegen on any arch.
    if (impl == ReshapeImpl::CODEGEN) {
        const char* violation =
            reshape_codegen::call_contract_violation(tensor, logical_shape, padded_shape, pad_value);
        TT_FATAL(violation == nullptr, "reshape_force_codegen: outside the codegen scope: {}", violation);
        auto planned = reshape_codegen::plan_codegen(tensor, logical_shape, mem_config, sub_core_grid);
        TT_FATAL(
            planned.has_value(),
            "reshape_force_codegen: outside the codegen scope: {}",
            reshape_codegen::unsupported_reason(tensor, logical_shape, mem_config, sub_core_grid, nullptr));
        return ttnn::prim::reshape_codegen(tensor, logical_shape, mem_config, sub_core_grid, std::move(*planned));
    }

    // No reshape required only when the shape AND the memory config are unchanged. A same-shape
    // request with a different config is a pure config conversion, handled by the short-circuit
    // below. Default callers pass the input's own config, so they still take this no-op. Compared
    // functionally rather than with operator==, which is provenance-sensitive: a tensor whose ND
    // spec normalized to 2D carries both specs and so never compares equal to an explicit 2D config
    // describing the same distribution, and to_memory_config's own no-op check uses that same
    // operator==, so nothing downstream would catch it -- the request would reshard into a
    // byte-identical layout on every call. Still stricter than the is_sharded()/is_l1() parity
    // this_is_view uses below: returning here skips to_memory_config entirely, so a genuinely
    // different explicit shard spec must go through it and reshard, unlike this_is_view, which
    // keeps the input's own buffer/config regardless.
    const bool same_logical_and_padded =
        tensor.logical_shape() == logical_shape && tensor.padded_shape() == padded_shape;
    const bool output_config_differs =
        !operations::data_movement::is_functionally_same_memory_config(mem_config, tensor.memory_config());
    if (same_logical_and_padded && !output_config_differs) {
        return tensor;
    }
    PadValue default_pad_value;
    if (tensor.dtype() == DataType::BFLOAT8_B or tensor.dtype() == DataType::BFLOAT4_B or
        tensor.dtype() == DataType::BFLOAT16 or tensor.dtype() == DataType::FLOAT32) {
        default_pad_value = 0.0f;
    } else {
        default_pad_value = (uint32_t)0;
    }

    const uint32_t tile_first_dim = tt::constants::TILE_HEIGHT;
    const uint32_t tile_second_dim = tt::constants::TILE_WIDTH;

    // The following case should only be called for the device storage case, the rest is a bandaid
    // for issue 15317

    const uint32_t shape_last_dim = logical_shape.rank() >= 1 ? logical_shape[-1] : 1;
    const uint32_t tensor_shape_last_dim = tensor_shape.rank() >= 1 ? tensor_shape[-1] : 1;
    const uint32_t shape_second_last_dim = logical_shape.rank() >= 2 ? logical_shape[-2] : 1;
    const uint32_t tensor_shape_second_last_dim = tensor_shape.rank() >= 2 ? tensor_shape[-2] : 1;

    // Just edit shape if shape has a 0 dimension. Zero-volume tensors are metadata-only: a pure view,
    // so a requested ND/sharded output config is not applied.
    if (tensor.logical_volume() == 0) {
        TT_FATAL(logical_shape.volume() == 0, "Tensor volume is 0, but shape's volume is not");
        return ttnn::experimental::view(tensor, logical_shape, padded_shape);
    }
    TT_FATAL(logical_shape.volume() != 0, "Tensor volume is not 0, but shape volume is 0");

    if (!is_device_tensor(tensor)) {
        if (auto retiled = retile_host_reshape(tensor, logical_shape, padded_shape, pad_value, skip_padding_fill)) {
            return *retiled;
        }
        // This case has been allowed in the past though it means introducing padding values to the data.
        // Host tensors can't be device-sharded, so this is a pure view and a requested ND/sharded
        // output config is not applied here.
        return ttnn::experimental::view(tensor, logical_shape, padded_shape);
    }

    // Views and the tiled reshape kernels address the input's tiles on the default tile grid of its logical
    // shape. Whole padding tiles past it (e.g. from tilize_with_val_padding) shift every later tile off that
    // grid, so such an input is first rebuilt on it. The rebuild costs an untilize and a tilize (plus a typecast
    // for bfloat4_b) where a view would have read the wrong tiles, and its intermediates take the input's memory
    // config, so an L1 input briefly needs about twice its size in L1. A caller asking for a non-default output
    // padding manages the padding itself, so its request is left as it was.
    // The rebuild's untilize and tilize take 32x32 tiles only, so a tensor of smaller tiles keeps the view.
    const auto& input_tile = tensor.tensor_spec().tile();
    const bool default_tile =
        input_tile.get_height() == tt::constants::TILE_HEIGHT && input_tile.get_width() == tt::constants::TILE_WIDTH;
    if (layout == ttnn::TILE_LAYOUT && default_tile && !tensor.is_sharded() && !same_logical_and_padded) {
        // The padded shape a tensor of this layout gets by default. TensorLayout lays out ranks 0 and 1 as one
        // 2D tile row, which compute_padded_shape does not model.
        const auto default_tile_padded_shape = [&](const ttnn::Shape& shape) {
            return tt::tt_metal::TensorSpec(
                       shape,
                       tt::tt_metal::TensorLayout(tensor.dtype(), tensor.tensor_spec().page_config(), MemoryConfig{}))
                .padded_shape();
        };
        const auto& tile = tensor.tensor_spec().tile();
        const bool default_output_padding = padded_shape == logical_shape ||
                                            padded_shape == operations::data_movement::compute_padded_shape(
                                                                logical_shape, tile.get_height(), tile.get_width()) ||
                                            padded_shape == default_tile_padded_shape(logical_shape);
        const auto default_padded_shape = default_tile_padded_shape(tensor_shape);
        // Two reshapes keep their view: one that only regroups unpadded leading dims and keeps the last two dims,
        // whose pages are already in order, and one that changes the volume, which asks for the padding pages. The
        // first needs the output where the input is, as this_is_view does below; otherwise the reshape kernels run.
        // A reshape to the same shape still rebuilds: it is how with_default_tile_padding normalizes a tensor.
        bool regroups_leading_dims = !mem_config.is_sharded() && mem_config.is_l1() == tensor.memory_config().is_l1() &&
                                     logical_shape != tensor_shape && logical_shape.rank() >= 2 &&
                                     tensor_shape.rank() >= 2 && shape_last_dim == tensor_shape_last_dim &&
                                     shape_second_last_dim == tensor_shape_second_last_dim;
        for (int i = 0; regroups_leading_dims && i < static_cast<int>(tensor_shape.rank()) - 2; ++i) {
            regroups_leading_dims = tensor.padded_shape()[i] == tensor_shape[i];
        }
        const bool changes_volume = logical_shape.volume() != tensor_shape.volume();
        if (default_output_padding && tensor.padded_shape() != default_padded_shape && !regroups_leading_dims &&
            !changes_volume) {
            // tilize_with_val_padding takes neither bfloat4_b nor an 8-bit integer: bfloat4_b goes through bfloat16,
            // and an 8-bit integer through INT32, which holds every value exactly (Quasar's typecast has no UINT32
            // output, so UINT8 does not go through UINT32). A bfloat16 tensor is read as UINT16 (#31406: packing
            // bfloat16 turns a NaN into an infinity), which moves its bits unchanged.
            const bool int8 = tensor.dtype() == DataType::UINT8 || tensor.dtype() == DataType::INT8;
            const bool bf16_bits = tensor.dtype() == DataType::BFLOAT16;
            const DataType rebuild_dtype = tensor.dtype() == DataType::BFLOAT4_B ? DataType::BFLOAT16
                                           : int8                                ? DataType::INT32
                                           : bf16_bits                           ? DataType::UINT16
                                                                                 : tensor.dtype();
            const Tensor widened =
                bf16_bits ? ttnn::unchecked_reinterpret_dtype(tensor, DataType::UINT16)
                : rebuild_dtype != tensor.dtype()
                    ? ttnn::typecast(tensor, rebuild_dtype, std::nullopt, std::nullopt, sub_core_grid)
                    : tensor;
            const PadValue rebuild_pad_value = [&]() -> PadValue {
                const PadValue value = pad_value.value_or(default_pad_value);
                if (!bf16_bits) {
                    return value;
                }
                const float as_float = std::visit([](auto v) { return static_cast<float>(v); }, value);
                return static_cast<uint32_t>(fp32_to_bf16_bits_round_to_nearest_even(as_float));
            }();
            const Tensor row_major = untilize_whole_padding_tiles(widened, sub_core_grid);
            Tensor retiled = ttnn::tilize_with_val_padding(
                row_major,
                default_padded_shape,
                rebuild_pad_value,
                tensor.memory_config(),
                (int8 || bf16_bits) ? rebuild_dtype : tensor.dtype(),
                /*use_multicore=*/true,
                sub_core_grid);
            if (int8) {
                retiled = ttnn::typecast(retiled, tensor.dtype(), std::nullopt, std::nullopt, sub_core_grid);
            } else if (bf16_bits) {
                retiled = ttnn::unchecked_reinterpret_dtype(retiled, DataType::BFLOAT16);
            }
            return reshape_dispatch(
                retiled,
                logical_input_shape,
                padded_input_shape,
                memory_config,
                pad_value,
                reshape_map_mode,
                sub_core_grid,
                skip_padding_fill,
                impl);
        }
    }

    // Same-shape config change: a pure memory-config conversion (ND, 2D-sharded, or DRAM<->L1), so
    // apply it directly instead of routing identical shapes through the reshape kernels. A layout-only
    // sharded config (no shard_spec/nd_shard_spec) is left to the auto-derive reshape path.
    if (same_logical_and_padded) {
        const bool layout_only_sharded =
            mem_config.is_sharded() && !mem_config.shard_spec().has_value() && !mem_config.nd_shard_spec().has_value();
        if (!layout_only_sharded) {
            return ttnn::to_memory_config(tensor, mem_config);
        }
    }

    // A config normalized from an NdShardSpec carries both specs, and buffer creation always prefers
    // the nd one, so a shape-changing reshape must drop the spec sized for the old shape or
    // allocation aborts on its rank. Done here, at the one choke point every shape-changing path
    // flows through, rather than in each: the explicit-config override below returns the caller's
    // config verbatim, and the ND branch forwards it verbatim too. Deliberately after both no-op
    // gates above -- stripping earlier would make a provenance-sensitive operator== report a
    // difference and turn a free same-shape call into a reshard.
    mem_config = operations::data_movement::drop_normalized_nd_shard_spec(mem_config);

    // ND-sharded input or output (shape-changing only; same-shape is handled above). The 2D sharded
    // paths can't express an ND spec, and view_device rejects an ND input outright, so reshape through
    // a DRAM interleaved intermediate and lay out the result via to_memory_config. Keying on both ends
    // keeps them symmetric: an ND input reaches an explicit non-ND output the same way an ND output is
    // reached, rather than aborting in PerformView. DRAM staging (not the L1 output's buffer type)
    // avoids OOMing an L1-only ND output.
    const bool nd_output = operations::data_movement::is_nd_sharded_memory_config(mem_config);
    const bool nd_input = operations::data_movement::is_nd_sharded_memory_config(tensor.memory_config());

    // view_device does a logical-only update (padded shape unchanged) on an ND tensor zero-copy, so
    // don't spend an L1->DRAM->L1 round trip on it. Compared against the padded shape PerformView
    // would actually view with, not the requested one: for a TILE tensor whose logical inner dims
    // are not tile multiples it substitutes compute_padded_shape, so comparing padded_shape here
    // misses the common reduction output [N, C, 1, W] and sends a free view through the staging
    // path instead. The last dim must match too, as this_is_view requires below: an equal padded
    // shape alone does not make this a reinterpretation, and a view would return stale values.
    const ttnn::Shape effective_view_padded_shape =
        (tensor.layout() == ttnn::TILE_LAYOUT && logical_shape.rank() >= 2 &&
         (logical_shape[-1] % tile_first_dim != 0 || logical_shape[-2] % tile_second_dim != 0))
            ? operations::data_movement::compute_padded_shape(logical_shape, tile_first_dim, tile_second_dim)
            : padded_shape;
    if (nd_input && !output_config_differs && logical_shape.rank() > 1 &&
        tensor.memory_config().nd_shard_spec().has_value() && effective_view_padded_shape == tensor.padded_shape() &&
        shape_last_dim == tensor_shape_last_dim) {
        return operations::data_movement::PerformView(
            tensor, logical_shape, padded_shape, tile_first_dim, tile_second_dim, /*keep_input_tiles=*/true);
    }

    if (nd_output || nd_input) {
        // A genuinely ND-sharded input is first moved to interleaved so the intermediate reshape's
        // rank-normalizing view accepts it.
        Tensor working = tensor;
        if (nd_input) {
            working = ttnn::to_memory_config(tensor, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
        }
        MemoryConfig interleaved_mem_config{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        auto interleaved_result = reshape_dispatch(
            working,
            logical_input_shape,
            padded_input_shape,
            interleaved_mem_config,
            pad_value,
            reshape_map_mode,
            sub_core_grid,
            skip_padding_fill,
            impl);

        // Explicit config: honor the caller's exact ND spec. Inherited config: re-derive a spec for
        // the output shape rather than reusing the input's literal per-core shard (which over-pads).
        MemoryConfig output_mem_config = mem_config;
        if (!explicit_memory_config && mem_config.nd_shard_spec().has_value()) {
            output_mem_config = operations::data_movement::derive_nd_shard_spec_for_reshaped_output(
                mem_config,
                tensor.padded_shape(),
                interleaved_result.padded_shape(),
                tensor.layout() == ttnn::TILE_LAYOUT);
        }
        return ttnn::to_memory_config(interleaved_result, output_mem_config);
    }

    // A TILE tensor padded past the next tile multiple holds padding between the values of consecutive slices. A view
    // reads it in place only when the last two dims don't change (PerformView keeps the input's tiles then), and the
    // reshape programs read tight tiles, so any other reshape first copies the input into tight tiles.
    if ((shape_last_dim != tensor_shape_last_dim || shape_second_last_dim != tensor_shape_second_last_dim) &&
        is_padded_past_next_tile(tensor)) {
        // A sharded input's shard spec describes its over-padded tiles, not the tight ones, so it first moves to DRAM
        // interleaved, as an ND-sharded input does above, and its copy and reshape run there. The result then goes
        // where the reshape of a sharded input puts its output: the caller's config, or the input's sharding
        // re-derived for the new shape.
        const bool stage_in_dram = tensor.memory_config().is_sharded();
        const MemoryConfig dram_interleaved{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        const Tensor working = stage_in_dram ? ttnn::to_memory_config(tensor, dram_interleaved) : tensor;
        const auto tight_tensor = ttnn::to_layout(
            ttnn::to_layout(working, ttnn::ROW_MAJOR_LAYOUT, std::nullopt, std::nullopt, sub_core_grid),
            ttnn::TILE_LAYOUT,
            tensor.dtype(),
            std::nullopt,
            sub_core_grid);
        auto result = reshape_dispatch(
            tight_tensor,
            logical_input_shape,
            padded_input_shape,
            stage_in_dram ? std::optional<MemoryConfig>(dram_interleaved) : memory_config,
            pad_value,
            reshape_map_mode,
            sub_core_grid,
            skip_padding_fill,
            impl);
        if (!stage_in_dram) {
            return result;
        }
        if (!mem_config.is_sharded()) {
            return ttnn::to_memory_config(result, mem_config);
        }
        // As in reshape_tiled: the spec handed to recompute_shard_spec_for_output is interleaved in the output's
        // buffer type, which the derived shard spec takes.
        const auto output_spec = tt::tt_metal::TensorSpec(
            result.logical_shape(),
            tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                result.dtype(),
                result.tensor_spec().page_config(),
                MemoryConfig{TensorMemoryLayout::INTERLEAVED, mem_config.buffer_type()},
                result.logical_shape(),
                result.padded_shape()));
        return ttnn::to_memory_config(
            result,
            recompute_shard_spec_for_output(
                mem_config, output_spec, explicit_memory_config, tensor.memory_config().shard_spec()));
    }

    // A metadata-only view keeps the input's buffer, so it only needs matching sharded-ness and
    // L1/DRAM placement. Full MemoryConfig equality is deliberately avoided: operator== is
    // provenance-sensitive and would force needless reshards on functionally-identical configs.
    bool this_is_view =
        (tensor_shape_last_dim == shape_last_dim) && (mem_config.is_sharded() == tensor.memory_config().is_sharded()) &&
        (mem_config.is_l1() == tensor.memory_config().is_l1()) &&
        ((tensor.layout() == ttnn::ROW_MAJOR_LAYOUT) ||              // Its row major
         (tensor_shape_second_last_dim == shape_second_last_dim) ||  // Second last dimension is the same
         (shape_second_last_dim % tile_second_dim == 0 &&
          tensor_shape_second_last_dim % tile_first_dim == 0));  // There is no padding on the second last dimension

    if (this_is_view) {
        return operations::data_movement::PerformView(
            tensor, logical_shape, padded_shape, tile_first_dim, tile_second_dim, /*keep_input_tiles=*/true);
    }
    if (impl == ReshapeImpl::ROUTED) {
        if (auto plan =
                routed_codegen_plan(tensor, logical_shape, padded_shape, pad_value, mem_config, sub_core_grid)) {
            return ttnn::prim::reshape_codegen(tensor, logical_shape, mem_config, sub_core_grid, std::move(*plan));
        }
    }
    if (logical_shape.volume() != tensor.logical_volume()) {
        // This is completely incorrect but it is due to issue 15137 or issue 15558
        const auto& tile = tensor.tensor_spec().tile();
        bool tile_tensor_view_reshape_possible =
            (layout == ttnn::Layout::TILE and padded_shape.rank() >= 2 and padded_shape[-2] % tile.get_height() == 0 and
             padded_shape[-1] % tile.get_width() == 0 and tensor.padded_shape()[-1] == padded_shape[-1]);

        if (tile_tensor_view_reshape_possible) {
            // This case has been allowed in the past though it means introducing padding values to the data
            return ttnn::experimental::view(tensor, logical_shape, padded_shape);
        }
        // This is a completely incorrect test but it is due to issue 15558
        TT_FATAL(false, "Attempting to reshape between two shapes with different volumes");
    }
    // Do the reshape in row-major
    if (tensor.layout() == ttnn::ROW_MAJOR_LAYOUT) {
        return operations::data_movement::detail::reshape_rm(
            tensor,
            logical_shape,
            padded_shape,
            tile_first_dim,
            tile_second_dim,
            mem_config,
            pad_value.value_or(default_pad_value),
            sub_core_grid);
    }
    // Preserve whether the caller explicitly passed pad_value. value_or(default_pad_value) below
    // collapses that signal, but reshape_tiled needs it to gate the default-off fill for non-BF8.
    const bool pad_value_explicit = pad_value.has_value();
    return operations::data_movement::reshape_tiled(
        tensor,
        logical_shape,
        mem_config,
        pad_value.value_or(default_pad_value),
        reshape_map_mode == TileReshapeMapMode::RECREATE,
        sub_core_grid,
        explicit_memory_config,
        skip_padding_fill,
        pad_value_explicit);
}

}  // namespace

ttnn::Tensor reshape_force_native(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<int32_t>& shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const bool skip_padding_fill) {
    const auto logical_shape = infer_dims_for_reshape(input_tensor, shape);
    return reshape_dispatch(
        input_tensor,
        logical_shape,
        logical_shape,
        memory_config,
        pad_value,
        reshape_map_mode,
        sub_core_grids,
        skip_padding_fill,
        ReshapeImpl::NATIVE);
}

ttnn::Tensor reshape_force_codegen(
    const ttnn::Tensor& input_tensor,
    const ttsl::SmallVector<int32_t>& shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const bool skip_padding_fill) {
    const auto logical_shape = infer_dims_for_reshape(input_tensor, shape);
    return reshape_dispatch(
        input_tensor,
        logical_shape,
        logical_shape,
        memory_config,
        pad_value,
        reshape_map_mode,
        sub_core_grids,
        skip_padding_fill,
        ReshapeImpl::CODEGEN);
}

}  // namespace ttnn::operations::data_movement::detail

// Free function implementations
ttnn::Tensor ttnn::reshape(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_input_shape,
    const ttnn::Shape& padded_input_shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill) {
    return operations::data_movement::detail::reshape_dispatch(
        tensor,
        logical_input_shape,
        padded_input_shape,
        memory_config,
        pad_value,
        reshape_map_mode,
        sub_core_grid,
        skip_padding_fill,
        operations::data_movement::detail::ReshapeImpl::ROUTED);
}

ttnn::Tensor ttnn::reshape(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill) {
    return reshape(tensor, shape, shape, memory_config, pad_value, reshape_map_mode, sub_core_grid, skip_padding_fill);
}

ttnn::Tensor ttnn::reshape(
    const ttnn::Tensor& tensor,
    ttsl::Span<const int32_t> shape_vector,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill) {
    return reshape(
        tensor,
        operations::data_movement::detail::infer_dims_for_reshape(tensor, shape_vector),
        memory_config,
        pad_value,
        reshape_map_mode,
        sub_core_grid,
        skip_padding_fill);
}

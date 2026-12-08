// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <functional>
#include <type_traits>
#include <utility>
#include <variant>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <ttnn/tensor/layout/tensor_layout.hpp>
#include <ttnn/tensor/tensor_spec.hpp>

#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/reshape_on_device/reshape.hpp"
#include "ttnn/operations/experimental/quasar/sharded_to_interleaved/sharded_to_interleaved.hpp"
#include "ttnn/operations/experimental/quasar/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include "ttnn/operations/experimental/quasar/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include "ttnn/operations/functions.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/experimental/tensor_apis_with_pad_values.hpp>
#include <tt-metalium/memory/tensor/tensor_apis.hpp>

#include <algorithm>
#include <cmath>

#include "reshape.hpp"
#include "reshape_common.hpp"
#include "device/reshape_device_operation.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

namespace ttnn::operations::experimental::quasar {

// Shared data-movement helpers (declared in data_movement/common/common.hpp) used bare by this op;
// they previously resolved via the enclosing data_movement namespace.
using ttnn::operations::data_movement::compute_padded_shape;
using ttnn::operations::data_movement::squeeze_shape_to_3D;
using ttnn::operations::data_movement::unsqueeze_shape_to_3D;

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
        temp_tensor =
            ttnn::operations::experimental::quasar::sharded_to_interleaved(tensor, temp_memory_config, std::nullopt);
    }
    if (memory_config.is_sharded()) {
        intermediate_out_memory_config =
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, intermediate_out_memory_config.buffer_type()};
    }

    auto temp_tensor2 = ttnn::prim::qsr::reshape_view(
        temp_tensor, logical_shape, padded_shape, intermediate_out_memory_config, false, sub_core_grid);

    if (memory_config.is_sharded()) {
        TT_FATAL(!sub_core_grid.has_value(), "Sharded reshape does not support sub core grid specification\n");
        auto output_mem_config = recompute_shard_spec_for_output(
            memory_config,
            temp_tensor2.tensor_spec(),
            /*explicit_memory_config=*/false,
            tensor.memory_config().shard_spec());
        if (output_mem_config.is_sharded()) {
            return ttnn::operations::experimental::quasar::interleaved_to_sharded(
                temp_tensor2, output_mem_config, std::nullopt);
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
    const uint32_t tile_second_dim = tt::constants::TILE_WIDTH) {
    if (tensor.logical_shape() == logical_shape && tensor.padded_shape() == padded_shape) {
        return tensor;
    }
    if (logical_shape.rank() == 1) {
        return ttnn::experimental::view(tensor, logical_shape);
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
    TT_FATAL(
        !tt::tt_metal::is_mx(tensor.dtype()),
        "Quasar reshape of MX tensors ({}) supports only metadata-only views (unchanged last dim and a "
        "tile-aligned or unchanged second-to-last dim); reshapes that change the tile structure copy sub-tile "
        "face rows and need an MX-aware kernel. Got {} -> {}.",
        tensor.dtype(),
        tensor.logical_shape(),
        logical_shape);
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

        // BFLOAT8_B: typecast kernels require interleaved inputs, so keep both typecasts
        // on interleaved tensors and only convert to sharded at the very end.
        if (tensor.dtype() == DataType::BFLOAT8_B) {
            if (tensor.memory_config().is_sharded()) {
                MemoryConfig working_input_memory_config{
                    TensorMemoryLayout::INTERLEAVED, tensor.memory_config().buffer_type()};
                tensor3d = ttnn::operations::experimental::quasar::sharded_to_interleaved(
                    tensor3d, working_input_memory_config, std::nullopt);
            }
            tensor3d = ttnn::typecast(tensor3d, DataType::BFLOAT16);

            MemoryConfig working_output_memory_config = memory_config;
            if (memory_config.is_sharded()) {
                working_output_memory_config =
                    MemoryConfig{TensorMemoryLayout::INTERLEAVED, working_output_memory_config.buffer_type()};
            }
            auto output_tensor_3d = ttnn::prim::qsr::reshape_view(
                tensor3d,
                requested_shape_3d,
                requested_padded_shape_3d,
                working_output_memory_config,
                recreate_mapping_tensor,
                sub_core_grid);
            // Fill in BF16 (rank-3, non-recursive). skip_padding_fill is *intentionally*
            // ignored for BF8: shared exponent over 16-elem sub-blocks would otherwise let
            // unfilled padding corrupt logical lanes. See skip_padding_fill docstring.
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
                    output_tensor_3d = ttnn::operations::experimental::quasar::interleaved_to_sharded(
                        output_tensor_3d, output_mem_config, std::nullopt);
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
            tensor3d = ttnn::operations::experimental::quasar::sharded_to_interleaved(
                tensor3d, interleaved_input, std::nullopt);
        }

        auto output_tensor_3d = ttnn::prim::qsr::reshape_view(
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
                auto interleaved = ttnn::operations::experimental::quasar::sharded_to_interleaved(
                    output_tensor_3d, interleaved_mem, std::nullopt);
                interleaved = ttnn::fill_implicit_tile_padding(interleaved, fill_value, std::nullopt);
                output_tensor_3d = ttnn::operations::experimental::quasar::interleaved_to_sharded(
                    interleaved, sharded_mem_config, std::nullopt);
            } else {
                output_tensor_3d = ttnn::fill_implicit_tile_padding(output_tensor_3d, fill_value, std::nullopt);
            }
        }

        return PerformView(output_tensor_3d, logical_shape, compute_padded_shape(logical_shape));
    }

    // Interleaved (DRAM / L1) tensors: call prim::reshape_view directly.
    if (tensor.dtype() == DataType::BFLOAT8_B) {
        TT_FATAL(!sub_core_grid.has_value(), "Bfloat8 reshape does not support sub core grid specification\n");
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

    auto output_tensor_3d = ttnn::prim::qsr::reshape_view(
        tensor3d,
        requested_shape_3d,
        requested_padded_shape_3d,
        updated_mem_config,
        recreate_mapping_tensor,
        sub_core_grid);

    // Fill rules:
    //   - BFLOAT8_B: ALWAYS fill (skip_padding_fill is ignored). The downstream typecast's 16-elem
    //     shared exponent would otherwise let unfilled padding corrupt logical lanes in the same block.
    //   - Otherwise (BF16/FP32/int): fill only when the caller EXPLICITLY passed pad_value. A default-on
    //     fill writes into "padding" lanes of prim::reshape_view, which can be a zero-cost alias of the
    //     input buffer; in extreme low-rank cases (e.g. inner-2D (1, 1)) this clobbers logical lanes of
    //     aliased tensors and silently corrupts unrelated callers (e.g. tt-train AdamW / ColumnParallel).
    //   - skip_padding_fill (when caller did pass pad_value) still suppresses non-BF8 fills.
    const bool is_bfloat8_b_output = (tensor.dtype() == DataType::BFLOAT8_B);
    const bool should_fill = is_bfloat8_b_output || (pad_value_explicit && !skip_padding_fill);
    if (should_fill && detail::has_inner_2d_tile_padding(requested_shape_3d)) {
        output_tensor_3d = ttnn::fill_implicit_tile_padding(output_tensor_3d, fill_value, std::nullopt);
    }

    if (tensor.dtype() == DataType::BFLOAT8_B) {
        TT_FATAL(!sub_core_grid.has_value(), "Bfloat8 reshape does not support sub core grid specification\n");
        output_tensor_3d = ttnn::typecast(output_tensor_3d, tensor.dtype());
    }

    return PerformView(output_tensor_3d, logical_shape, compute_padded_shape(logical_shape));
}

namespace {

// A host TILE buffer is stored in tile order, so giving it a new shape is a reshape only when the tiles keep
// their order: the this_is_view conditions minus the memory-config clauses, since a host tensor has no
// placement. The input must also have the standard tile padding for its shape: with a caller-chosen padded
// shape, the buffer holds more tiles than the new shape's spec describes. An ND-only readback is never kept as a
// view: the host view of an ND-sharded tensor takes no change of padded shape. Otherwise the data goes through
// row-major on the host and is tiled again with the input's dtype and tile shape. Block and MX formats have no
// row-major form, so that copy is FLOAT32.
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
    return !ttnn::operations::data_movement::is_nd_sharded_memory_config(tensor.memory_config()) &&
           tensor.padded_shape() == standard_spec.padded_shape() && tensor_shape_last_dim == shape_last_dim &&
           (tensor_shape_second_last_dim == shape_second_last_dim ||
            (shape_second_last_dim % tile_height == 0 && tensor_shape_second_last_dim % tile_height == 0));
}

bool is_packed_block_format(tt::tt_metal::DataType dtype) {
    return tt::tt_metal::is_block_float(dtype) || tt::tt_metal::is_mx(dtype);
}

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
        return std::bit_cast<int32_t>(ttnn::operations::data_movement::pack_scalar_into_uint32(dtype, fill));
    } else {
        // UINT16 and UINT8 come back repeated in every lane; the low lane is the value.
        return static_cast<T>(ttnn::operations::data_movement::pack_scalar_into_uint32(dtype, fill));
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
    const DataType decode_dtype = is_packed_block_format(tensor.dtype()) || is_packed_block_format(spec.data_type())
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

// fill is the value for the new shape's tile padding (see the call site); without it the padding is 0. A host
// readback keeps its device memory config, whose shard spec is sized for the old shape. So the row-major copy is
// interleaved, and a sharded output gets a shard spec derived for the new shape, as the device reshape derives an
// inherited one.
ttnn::Tensor retile_host_tensor(
    const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape, std::optional<float> fill) {
    using tt::tt_metal::DataType;
    using tt::tt_metal::PageConfig;
    using tt::tt_metal::TensorLayout;
    using tt::tt_metal::TensorSpec;
    const DataType dtype = tensor.dtype();
    const DataType row_major_dtype = is_packed_block_format(dtype) ? DataType::FLOAT32 : dtype;
    const MemoryConfig interleaved(tensor.memory_config().buffer_type());
    const TensorSpec row_major_spec(
        tensor.logical_shape(), TensorLayout(row_major_dtype, PageConfig(ttnn::ROW_MAJOR_LAYOUT), interleaved));
    const ttnn::Tensor reshaped =
        ttnn::experimental::view(host_tensor_to_spec(tensor, row_major_spec), logical_shape, logical_shape);
    const PageConfig tile_page(ttnn::TILE_LAYOUT, tensor.tensor_spec().tile());
    const TensorSpec interleaved_tile_spec(logical_shape, TensorLayout(dtype, tile_page, interleaved));
    MemoryConfig output_mem_config =
        ttnn::operations::data_movement::drop_normalized_nd_shard_spec(tensor.memory_config());
    if (ttnn::operations::data_movement::is_nd_sharded_memory_config(output_mem_config)) {
        output_mem_config = ttnn::operations::data_movement::derive_nd_shard_spec_for_reshaped_output(
            output_mem_config, tensor.padded_shape(), interleaved_tile_spec.padded_shape(), /*is_tiled=*/true);
    } else if (output_mem_config.is_sharded()) {
        output_mem_config = detail::recompute_shard_spec_for_output(
            output_mem_config, interleaved_tile_spec, /*explicit_memory_config=*/false, output_mem_config.shard_spec());
    }
    return host_tensor_to_spec(
        reshaped, TensorSpec(logical_shape, TensorLayout(dtype, tile_page, output_mem_config)), fill);
}

}  // namespace

}  // namespace ttnn::operations::experimental::quasar

// Free function implementations
ttnn::Tensor ttnn::operations::experimental::quasar::reshape(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_input_shape,
    const ttnn::Shape& padded_input_shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill) {
    MemoryConfig mem_config = memory_config.value_or(tensor.memory_config());
    const bool explicit_memory_config = memory_config.has_value();
    auto layout = tensor.layout();
    auto tensor_shape = tensor.logical_shape();

    const auto [logical_shape, padded_shape] = shape_corrector(tensor, logical_input_shape, padded_input_shape);
    // First Case, No reshape Required. Only a true no-op when the effective output config also
    // matches the input's; a differing (e.g. ND) requested config must still be applied below.
    // mem_config == tensor.memory_config() by construction for default callers, so defaults are
    // unaffected. Returning the input here is a genuine no-op (shape and config unchanged).
    // Compared functionally, not with operator==, which is provenance-sensitive and would report a
    // difference for a config describing the input's own distribution -- see the data_movement copy.
    const bool same_logical_and_padded =
        tensor.logical_shape() == logical_shape && tensor.padded_shape() == padded_shape;
    const bool output_config_differs =
        !ttnn::operations::data_movement::is_functionally_same_memory_config(mem_config, tensor.memory_config());
    if (same_logical_and_padded && !output_config_differs) {
        return tensor;
    }
    PadValue default_pad_value;
    if (tensor.dtype() == DataType::BFLOAT8_B or tensor.dtype() == DataType::BFLOAT16 or
        tensor.dtype() == DataType::FLOAT32) {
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

    // Just edit shape if shape has a 0 dimension.
    // Exception to the no-op guard's contract: zero-volume tensors return a pure view, so a
    // requested ND/sharded output config is not applied here.
    if (tensor.logical_volume() == 0) {
        TT_FATAL(logical_shape.volume() == 0, "Tensor volume is 0, but shape's volume is not");
        return ttnn::experimental::view(tensor, logical_shape, padded_shape);
    }
    TT_FATAL(logical_shape.volume() != 0, "Tensor volume is not 0, but shape volume is 0");

    if (!is_device_tensor(tensor)) {
        // Re-tile only a plain reshape: a caller that passes its own padded shape relabels the logical shape
        // inside the existing padding (conv weight preparation does), which only a view does.
        if (tensor.layout() == ttnn::TILE_LAYOUT && padded_shape == logical_shape &&
            logical_shape.volume() == tensor.logical_volume() && !host_tile_view_keeps_order(tensor, logical_shape)) {
            // The new tile padding gets pad_value as on device: when given and not skipped, and always for a
            // BFLOAT8_B or BFLOAT4_B output.
            std::optional<float> fill;
            if (pad_value.has_value() && (!skip_padding_fill || tt::tt_metal::is_block_float(tensor.dtype()))) {
                fill = detail::pad_value_as_float(*pad_value, tensor.dtype());
            }
            return retile_host_tensor(tensor, logical_shape, fill);
        }
        // This case has been allowed in the past though it means introducing padding values to the data.
        // Exception to the no-op guard's contract: host tensors cannot be device-sharded, so a
        // requested ND/sharded output config is not applied here.
        return ttnn::experimental::view(tensor, logical_shape, padded_shape);
    }

    // Same-shape config change: a pure memory-config conversion (ND, 2D-sharded, or DRAM<->L1), so
    // apply it directly instead of routing identical shapes through the reshape kernels. A layout-only
    // sharded config (no shard_spec/nd_shard_spec) is left to the auto-derive reshape path.
    // Mirrors data_movement/reshape_view/reshape.cpp:627-634.
    if (same_logical_and_padded) {
        const bool layout_only_sharded =
            mem_config.is_sharded() && !mem_config.shard_spec().has_value() && !mem_config.nd_shard_spec().has_value();
        if (!layout_only_sharded) {
            return ttnn::operations::experimental::quasar::to_memory_config(tensor, mem_config);
        }
    }

    // A config normalized from an NdShardSpec carries both specs, and buffer creation always prefers
    // the nd one, so a shape-changing reshape must drop the spec sized for the old shape or
    // allocation aborts on its rank. Deliberately after both no-op gates above -- stripping earlier
    // would make a provenance-sensitive operator== report a difference and turn a free same-shape
    // call into a reshard. Mirrors the data_movement copy.
    mem_config = ttnn::operations::data_movement::drop_normalized_nd_shard_spec(mem_config);

    // ND-sharded input or output. Reshape through a DRAM interleaved intermediate (safe staging that
    // avoids OOMing an L1-only ND output), then lay out the result via to_memory_config; a genuinely
    // ND-sharded input is first moved to interleaved so the intermediate reshape's rank-normalizing
    // view accepts it. Keying on both ends keeps them symmetric: an ND input reaches an explicit
    // non-ND output rather than aborting in PerformView. Inherited configs re-derive a spec for the
    // output shape; explicit configs are honored verbatim. Uses the shared helpers in
    // data_movement/common so this stays in sync with the data_movement copy.
    const bool nd_output = ttnn::operations::data_movement::is_nd_sharded_memory_config(mem_config);
    const bool nd_input = ttnn::operations::data_movement::is_nd_sharded_memory_config(tensor.memory_config());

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
            ? compute_padded_shape(logical_shape, tile_first_dim, tile_second_dim)
            : padded_shape;
    if (nd_input && !output_config_differs && logical_shape.rank() > 1 &&
        tensor.memory_config().nd_shard_spec().has_value() && effective_view_padded_shape == tensor.padded_shape() &&
        shape_last_dim == tensor_shape_last_dim) {
        return PerformView(tensor, logical_shape, padded_shape, tile_first_dim, tile_second_dim);
    }

    if (nd_output || nd_input) {
        Tensor working = tensor;
        if (nd_input) {
            working = ttnn::operations::experimental::quasar::to_memory_config(
                tensor, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
        }
        MemoryConfig interleaved_mem_config{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        auto interleaved_result = reshape(
            working,
            logical_input_shape,
            padded_input_shape,
            interleaved_mem_config,
            pad_value,
            reshape_map_mode,
            sub_core_grid,
            skip_padding_fill);
        MemoryConfig output_mem_config = mem_config;
        if (!explicit_memory_config && mem_config.nd_shard_spec().has_value()) {
            output_mem_config = ttnn::operations::data_movement::derive_nd_shard_spec_for_reshaped_output(
                mem_config,
                tensor.padded_shape(),
                interleaved_result.padded_shape(),
                tensor.layout() == ttnn::TILE_LAYOUT);
        }
        return ttnn::operations::experimental::quasar::to_memory_config(interleaved_result, output_mem_config);
    }

    // A metadata-only view keeps the input's buffer, so it only needs matching sharded-ness and
    // L1/DRAM placement (not full MemoryConfig equality, which is provenance-sensitive and would
    // force needless reshards) — matches the data_movement copy.
    bool this_is_view =
        (tensor_shape_last_dim == shape_last_dim) && (mem_config.is_sharded() == tensor.memory_config().is_sharded()) &&
        (mem_config.is_l1() == tensor.memory_config().is_l1()) &&
        ((tensor.layout() == ttnn::ROW_MAJOR_LAYOUT) ||              // Its row major
         (tensor_shape_second_last_dim == shape_second_last_dim) ||  // Second last dimension is the same
         (shape_second_last_dim % tile_second_dim == 0 &&
          tensor_shape_second_last_dim % tile_first_dim == 0));  // There is no padding on the second last dimension

    if (this_is_view) {
        return PerformView(tensor, logical_shape, padded_shape, tile_first_dim, tile_second_dim);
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
        return detail::reshape_rm(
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
    return reshape_tiled(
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

ttnn::Tensor ttnn::operations::experimental::quasar::reshape(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill) {
    return reshape(tensor, shape, shape, memory_config, pad_value, reshape_map_mode, sub_core_grid, skip_padding_fill);
}

ttnn::Tensor ttnn::operations::experimental::quasar::reshape(
    const ttnn::Tensor& tensor,
    ttsl::Span<const int32_t> shape_vector,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<PadValue>& pad_value,
    const TileReshapeMapMode reshape_map_mode,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid,
    const bool skip_padding_fill) {
    return reshape(
        tensor,
        detail::infer_dims_for_reshape(tensor, shape_vector),
        memory_config,
        pad_value,
        reshape_map_mode,
        sub_core_grid,
        skip_padding_fill);
}

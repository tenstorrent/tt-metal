// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "device/argmax_device_operation.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"
#include "device/argmax_nc_device_operation.hpp"
#include "device/argmax_utils.hpp"
#include "ttnn/operations/reduction/argmax/argmax.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/core/to_layout/to_layout_op.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

#include <utility>

namespace ttnn {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;

namespace {

// Returns true if we should dispatch the reduction to the register-based NC path (compute kernel +
// DST accumulation), which reduces BFLOAT16 / FLOAT32 values element-wise across the reduced dim:
//   TILE input:      any non-HW dim (dim < rank - 2), tile against tile.
//   ROW_MAJOR input: any dim but the last (dim < rank - 1), row against row.
bool should_use_nc_path(const Tensor& input, const std::optional<int>& dim, const MemoryConfig& output_memory_config) {
    if (!dim.has_value()) {
        return false;
    }
    const auto rank = static_cast<int32_t>(input.logical_shape().rank());
    // The dims that cannot be reduced element-wise: H and W of a tile, W of a row.
    const int32_t inner_dims = input.layout() == Layout::ROW_MAJOR ? 1 : 2;
    const int32_t normalized_dim = dim.value() < 0 ? dim.value() + rank : dim.value();
    if (normalized_dim < 0 || normalized_dim >= rank - inner_dims) {
        return false;
    }
    const auto dtype = input.dtype();
    if (dtype != tt::tt_metal::DataType::BFLOAT16 && dtype != tt::tt_metal::DataType::FLOAT32) {
        return false;
    }
    if (input.memory_config().memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        return false;
    }
    if (output_memory_config.memory_layout() != tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        return false;
    }
    return true;
}

// A ROW_MAJOR input whose padded shape differs from its logical shape, reduced along a dim other than the last.
bool is_padded_row_major_off_last_dim(const Tensor& input, const std::optional<int>& dim) {
    if (!dim.has_value() || input.layout() != Layout::ROW_MAJOR || input.padded_shape() == input.logical_shape()) {
        return false;
    }
    const auto rank = static_cast<int32_t>(input.logical_shape().rank());
    const int32_t normalized_dim = dim.value() < 0 ? dim.value() + rank : dim.value();
    return normalized_dim >= 0 && normalized_dim < rank - 1;
}

// Run the register-based argmax (see should_use_nc_path). Returns a ROW_MAJOR UINT32
// tensor with the user-visible logical output shape.
Tensor run_argmax_nc(
    const Tensor& input_tensor,
    int dim,
    bool keepdim,
    const MemoryConfig& output_memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<Tensor>& row_major_output) {
    auto compute_kernel_config = init_device_compute_kernel_config(
        input_tensor.device()->arch(), std::nullopt, tt::tt_metal::MathFidelity::HiFi4);

    // A ROW_MAJOR input is not tilized first. The device tilize takes BFLOAT16 through SrcA, which
    // has no NaN encoding: a NaN comes out as an infinity of the same sign, and argmax would then
    // rank it below an earlier +inf (or, for -NaN, below everything). The NC device op reads the
    // rows as they are stored instead, and writes the ROW_MAJOR result in its final shape
    // (into `row_major_output` if given).
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        return ttnn::prim::argmax_nc(
            input_tensor,
            /*dim=*/dim,
            keepdim,
            /*preallocated_output=*/row_major_output,
            /*output_mem_config=*/output_memory_config,
            compute_kernel_config,
            sub_core_grids);
    }

    // 1) Run the NC device op. Returns a TILE UINT32 tensor with the reduced
    //    dim's logical size collapsed to 1 (keepdim=True semantics).
    Tensor tile_out = ttnn::prim::argmax_nc(
        input_tensor,
        /*dim=*/dim,
        /*keepdim=*/true,
        /*preallocated_output=*/std::nullopt,
        /*output_mem_config=*/output_memory_config,
        compute_kernel_config,
        sub_core_grids);

    // 2) Convert the TILE UINT32 output back to ROW_MAJOR UINT32.
    Tensor row_major_out = ttnn::to_layout(tile_out, Layout::ROW_MAJOR);

    // 3) Apply keepdim semantics: if keepdim=false, remove the reduced dim.
    if (!keepdim) {
        const auto& logical_shape = row_major_out.logical_shape();
        const int32_t rank = static_cast<int32_t>(logical_shape.rank());
        const int32_t normalized_dim = dim < 0 ? dim + rank : dim;
        ttsl::SmallVector<uint32_t> new_shape;
        new_shape.reserve(rank - 1);
        for (int32_t i = 0; i < rank; ++i) {
            if (i == normalized_dim) {
                continue;
            }
            new_shape.push_back(logical_shape[i]);
        }
        row_major_out = ttnn::reshape(row_major_out, ttnn::Shape(new_shape));
    }

    return row_major_out;
}

}  // namespace

static Tensor zero_volume_argmax(
    const Tensor& input_tensor,
    const std::optional<int>& dim,
    bool keepdim,
    const MemoryConfig& memory_config,
    std::optional<Tensor> optional_output_tensor) {
    auto output_shape = ttnn::Shape(ttnn::prim::get_output_shape(input_tensor, dim, keepdim));
    if (!optional_output_tensor.has_value()) {
        return ttnn::full(
            output_shape,
            0,  // fill_value doesn't matter for zero-volume tensor.
            tt::tt_metal::DataType::UINT32,
            input_tensor.layout(),
            *input_tensor.device(),
            memory_config);
    }

    Tensor& preallocated_tensor = optional_output_tensor.value();
    TT_FATAL(
        preallocated_tensor.logical_shape() == output_shape,
        "Preallocated output tensor has incorrect shape! Got : {}, expected: {}",
        preallocated_tensor.logical_shape(),
        output_shape);

    // Creating result tensor on host and copying to device (there is no direct way to write
    // to a device tensor with a scalar value).
    // Unspecified contents are fine here because the tensor is 0-volume (i.e., it has no elements).
    const tt::tt_metal::TensorSpec& tensor_spec = preallocated_tensor.tensor_spec();
    Tensor host_tensor(tt::tt_metal::HostTensor::allocate_for_overwrite(tensor_spec));
    copy_to_device(host_tensor, preallocated_tensor);

    return preallocated_tensor;
}

Tensor argmax(
    const Tensor& input_tensor,
    const std::optional<int>& dim,
    bool keepdim,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<Tensor> optional_output_tensor,
    std::optional<bool> enable_secondary_dm) {
    auto output_memory_config = memory_config.value_or(input_tensor.memory_config());

    TT_FATAL(is_device_tensor(input_tensor), "Input tensor must be on device");
    ttnn::prim::validate_reduce_op_default_tile(input_tensor, "ttnn.argmax", "the input");
    if (optional_output_tensor.has_value()) {
        ttnn::prim::validate_reduce_op_default_tile(*optional_output_tensor, "ttnn.argmax", "the output");
    }
    TT_FATAL(
        !optional_output_tensor.has_value() || is_device_tensor(optional_output_tensor.value()),
        "Preallocated output tensor must be on device");

    const auto& input_shape = input_tensor.logical_shape();
    const auto rank = input_shape.size();
    if (dim.has_value()) {
        if (rank > 0) {
            const int32_t r = static_cast<int32_t>(rank);
            TT_FATAL(
                dim.value() >= -r && dim.value() < r,
                "argmax: Dimension out of range (expected to be in range of [{}, {}], but got {})",
                -r,
                r - 1,
                dim.value());
        } else {
            // Rank 0 (scalar): only the virtual axis 0 / -1 is valid.
            TT_FATAL(
                dim.value() == 0 || dim.value() == -1,
                "argmax: Dimension out of range for scalar tensor (expected 0 or -1, but got {})",
                dim.value());
        }
    }

    // Only the ROW_MAJOR multicore factory reads this, so anywhere else it would be a silent no-op.
    if (enable_secondary_dm.has_value()) {
        const int32_t r = static_cast<int32_t>(rank);
        const bool last_dim = !dim.has_value() || (dim.value() < 0 ? dim.value() + r : dim.value()) == r - 1;
        TT_FATAL(
            input_tensor.layout() == Layout::ROW_MAJOR && last_dim,
            "enable_secondary_dm applies only to ROW_MAJOR argmax over the last dim (or dim=None)");
    }

    if (input_tensor.logical_volume() == 0) [[unlikely]] {
        return zero_volume_argmax(input_tensor, dim, keepdim, output_memory_config, optional_output_tensor);
    }

    if (rank == 0) [[unlikely]] {
        if (!optional_output_tensor.has_value()) {
            return full(
                input_shape,
                /*fill_value=*/0,
                tt::tt_metal::DataType::UINT32,
                input_tensor.layout(),
                *input_tensor.device(),
                output_memory_config);
        }

        Tensor& preallocated_tensor = optional_output_tensor.value();
        TT_FATAL(
            preallocated_tensor.logical_shape() == input_shape,
            "Preallocated output tensor has incorrect shape! Got : {}, expected: {}",
            preallocated_tensor.logical_shape(),
            input_shape);
        // Creating result tensor on host and copying to device (there is no direct way to write
        // to a device tensor with a scalar value).
        const tt::tt_metal::TensorSpec& preallocated_spec = preallocated_tensor.tensor_spec();
        TT_FATAL(
            preallocated_spec.data_type() == DataType::UINT32,
            "Preallocated output tensor must be UINT32 for rank 0 input tensor");
        // Although we only need to store one value, have to account for extra padding
        // in possible tile layout. So host buffer size needs to match device buffer size.
        auto result_vec = std::vector<uint32_t>(
            preallocated_spec.physical_shape().height() * preallocated_spec.physical_shape().width(), 0);
        Tensor host_indices(
            tt::tt_metal::HostBuffer(std::move(result_vec)), input_shape, DataType::UINT32, preallocated_spec.layout());
        copy_to_device(host_indices, preallocated_tensor);

        return preallocated_tensor;
    }

    // A ROW_MAJOR input that carries padding (ttnn.untilize can keep a tile's) cannot be reduced as it is stored
    // off the last dim: the padding would be reduced as data. It is tilized first, as every ROW_MAJOR input was
    // before the NC path read rows directly. The tilize takes BFLOAT16 through SrcA, so on this path a BFLOAT16
    // NaN is still ranked as an infinity of its sign.
    if (is_padded_row_major_off_last_dim(input_tensor, dim)) {
        return argmax(
            ttnn::to_layout(input_tensor, Layout::TILE),
            dim,
            keepdim,
            sub_core_grids,
            output_memory_config,
            std::move(optional_output_tensor),
            enable_secondary_dm);
    }

    // Register-based NC path: any non-HW dim of a TILE input, any dim but the last of a ROW_MAJOR
    // input. Uses DST accumulation (similar to fast_reduce_nc). Supports sub_core_grids.
    if (should_use_nc_path(input_tensor, dim, output_memory_config)) {
        // The in-place write below does not go through ttnn::copy, which is where a preallocated output on
        // another device would otherwise be refused: its address would be handed to a program on the input's
        // device.
        TT_FATAL(
            !optional_output_tensor.has_value() || optional_output_tensor->device() == input_tensor.device(),
            "argmax: the preallocated output tensor must be on the same device as the input");
        // For a ROW_MAJOR input the device op can fill a preallocated output whose pages match the
        // result's directly. Anything else goes through a copy.
        const bool write_in_place =
            optional_output_tensor.has_value() && input_tensor.layout() == Layout::ROW_MAJOR &&
            optional_output_tensor->layout() == Layout::ROW_MAJOR &&
            optional_output_tensor->dtype() == DataType::UINT32 &&
            optional_output_tensor->memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
            ttnn::prim::is_page_compatible_row_major_output(
                input_tensor, dim.value(), keepdim, *optional_output_tensor);
        Tensor nc_result = run_argmax_nc(
            input_tensor,
            dim.value(),
            keepdim,
            output_memory_config,
            sub_core_grids,
            write_in_place ? optional_output_tensor : std::nullopt);
        if (optional_output_tensor.has_value() && !write_in_place) {
            // nc_result is already on device; copy_to_device is host → device only.
            ttnn::copy(nc_result, optional_output_tensor.value());
            return optional_output_tensor.value();
        }
        return nc_result;
    }

    return prim::argmax(
        input_tensor,
        tt::tt_metal::DataType::UINT32,
        dim,
        keepdim,
        sub_core_grids,
        output_memory_config,
        std::move(optional_output_tensor),
        enable_secondary_dm);
}

}  // namespace ttnn

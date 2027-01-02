// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/pool/generic/generic_pools_nanobind.hpp"
#include "ttnn/operations/pool/generic/generic_pools.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::pool {

// Helper function for max_pool2d nanobind that handles the return type conversion.
// Returns a std::variant whose nanobind caster does the Python conversion at the
// wrapper boundary (GIL held); the body runs with the GIL released (call_guard
// applied by bind_function) and returns only C++ values.
static std::variant<ttnn::Tensor, std::vector<ttnn::Tensor>> max_pool2d_nanobind_wrapper(
    const ttnn::Tensor& input_tensor,
    uint32_t batch_size,
    uint32_t input_h,
    uint32_t input_w,
    uint32_t channels,
    std::array<uint32_t, 2> kernel_size,
    std::array<uint32_t, 2> stride,
    std::variant<std::array<uint32_t, 2>, std::array<uint32_t, 4>> padding,
    std::array<uint32_t, 2> dilation,
    bool ceil_mode,
    const std::optional<const MemoryConfig>& memory_config,
    const std::optional<Op2DSliceConfig>& dram_slice_config,
    const std::optional<const tt::tt_metal::TensorMemoryLayout> applied_shard_scheme,
    bool deallocate_input,
    bool reallocate_halo_output,
    bool return_indices,
    const DataType dtype,
    const Layout output_layout,
    bool config_tensor_in_dram) {
    auto result = ttnn::max_pool2d(
        input_tensor,
        batch_size,
        input_h,
        input_w,
        channels,
        kernel_size,
        stride,
        padding,
        dilation,
        ceil_mode,
        memory_config,
        dram_slice_config,
        applied_shard_scheme,
        deallocate_input,
        reallocate_halo_output,
        return_indices,
        dtype,
        output_layout,
        config_tensor_in_dram);

    if (result.size() == 1) {
        return std::move(result[0]);
    }
    return std::move(result);
}

void bind_max_pool2d_operation(nb::module_& mod) {
    ttnn::bind_function<"max_pool2d">(
        mod,
        R"doc(
        Applies max pooling to the input tensor. Each output element contains the maximum value within a
        sliding kernel window per channel. The input tensor is expected to be in [NHW, C] or [N, H, W, C]
        format and should be on the device. Height, width and block sharding schemes are supported.

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            batch_size (int): the number of batches (N).
            input_h (int): the height of the input tensor (H).
            input_w (int): the width of the input tensor (W).
            channels (int): the number of channels (C).
            kernel_size (List of [int]): the (h, w) size of the kernel window.
            stride (List of [int]): the (h, w) stride of the kernel window.
            padding (List of [int]): the (h, w) or (top, bottom, left, right) padding.
            dilation (List of [int]): the (h, w) dilation of the kernel window.
            ceil_mode (bool): whether to use ceil mode for the output shape. Defaults to `False`.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration for the output tensor. Defaults to `None`.
            dram_slice_config (ttnn.Op2DSliceConfig, optional): the 2D slice configuration for the operation; the input and output are sliced along the height or width dimension into ``num_slices`` pieces to bound peak memory usage. When omitted, the slice configuration is determined automatically. Defaults to `None`.
            applied_shard_scheme (ttnn.TensorMemoryLayout, optional): the sharding scheme to apply to a non-pre-sharded input tensor. Defaults to `None`, which should be used with pre-sharded input tensors.
            deallocate_input (bool, optional): whether to deallocate the input tensor after the operation. Defaults to `False`.
            reallocate_halo_output (bool, optional): whether to reallocate the halo output tensor after the operation, ideally used with deallocate_activation = true. Defaults to `True`.
            return_indices (bool, optional): whether to return both values and indices. When True, returns a tuple (values, indices). Defaults to `False`.
            dtype (ttnn.DataType, optional): the data format for the output tensor. Defaults to `ttnn.bfloat16`.
            output_layout (ttnn.Layout, optional): the layout for the output tensor. Defaults to `ttnn.ROW_MAJOR_LAYOUT`.
            config_tensor_in_dram (bool, optional): whether to place the operation's config tensor (per-core reader indices and kernel configuration scalars) in DRAM instead of L1, trading DRAM reads for L1 space. Defaults to `False`.

        Returns:
            ttnn.Tensor or tuple[ttnn.Tensor, ttnn.Tensor]: the output tensor, or a tuple of (values, indices) if return_indices is True.
        )doc",
        &max_pool2d_nanobind_wrapper,
        nb::arg("input_tensor"),
        nb::arg("batch_size"),
        nb::arg("input_h"),
        nb::arg("input_w"),
        nb::arg("channels"),
        nb::arg("kernel_size"),
        nb::arg("stride"),
        nb::arg("padding"),
        nb::arg("dilation"),
        nb::arg("ceil_mode") = false,
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("applied_shard_scheme") = nb::none(),
        nb::arg("deallocate_input") = false,
        nb::arg("reallocate_halo_output") = true,
        nb::arg("return_indices") = false,
        nb::arg("dtype") = nb::cast(DataType::BFLOAT16),
        nb::arg("output_layout") = nb::cast(Layout::ROW_MAJOR),
        nb::arg("config_tensor_in_dram") = false);
}

void bind_avg_pool2d_operation(nb::module_& mod) {
    ttnn::bind_function<"avg_pool2d">(
        mod,
        R"doc(
        Applies average pooling to the input tensor. Each output element contains the average value within a
        sliding kernel window per channel. The input tensor is expected to be in [NHW, C] or [N, H, W, C]
        format and should be on the device. Height, width and block sharding schemes are supported.

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            batch_size (int): the number of batches (N).
            input_h (int): the height of the input tensor (H).
            input_w (int): the width of the input tensor (W).
            channels (int): the number of channels (C).
            kernel_size (List of [int]): the (h, w) size of the kernel window.
            stride (List of [int]): the (h, w) stride of the kernel window.
            padding (List of [int]): the (h, w) or (top, bottom, left, right) padding.
            ceil_mode (bool): When True, uses 'ceiling' instead of 'floor' to compute output shape. Default: False.
            count_include_pad (bool): When True, includes zero-padding in the avg calculation. Default: True.
            divisor_override (int, optional): If specified, it will be used as a divisor, otherwise size of the pooling region will be used. Default: None.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration for the output tensor. Defaults to `None`.
            dram_slice_config (ttnn.Op2DSliceConfig, optional): the 2D slice configuration for the operation; the input and output are sliced along the height or width dimension into ``num_slices`` pieces to bound peak memory usage. When omitted, the slice configuration is determined automatically. Defaults to `None`.
            applied_shard_scheme (ttnn.TensorMemoryLayout, optional): the sharding scheme to apply to a non-pre-sharded input tensor. Defaults to `None`, which should be used with pre-sharded input tensors.
            deallocate_input (bool, optional): whether to deallocate the input tensor after the operation. Defaults to `False`.
            reallocate_halo_output (bool, optional): whether to reallocate the halo output tensor after the operation, ideally used with deallocate_activation = true. Defaults to `True`.
            dtype (ttnn.DataType, optional): the data format for the output tensor. Defaults to `ttnn.bfloat16`.
            output_layout (ttnn.Layout, optional): the layout for the output tensor. Defaults to `ttnn.ROW_MAJOR_LAYOUT`.
            config_tensor_in_dram (bool, optional): store the config tensors in DRAM instead of L1_SMALL. Defaults to `False`.
            compute_kernel_config (DeviceComputeKernelConfig, optional): the device compute kernel configuration. Defaults to `None`.
            config_tensor_in_dram (bool, optional): whether to place the operation's config tensor (per-core reader indices and kernel configuration scalars) in DRAM instead of L1, trading DRAM reads for L1 space. Defaults to `False`.

        Returns:
            ttnn.Tensor: the output tensor.
        )doc",
        &ttnn::avg_pool2d,
        nb::arg("input_tensor"),
        nb::arg("batch_size"),
        nb::arg("input_h"),
        nb::arg("input_w"),
        nb::arg("channels"),
        nb::arg("kernel_size"),
        nb::arg("stride"),
        nb::arg("padding"),
        nb::arg("ceil_mode") = false,
        nb::arg("count_include_pad") = true,
        nb::arg("divisor_override") = nb::none(),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("dram_slice_config") = nb::none(),
        nb::arg("applied_shard_scheme") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("deallocate_input") = false,
        nb::arg("reallocate_halo_output") = true,
        nb::arg("dtype") = nb::cast(DataType::BFLOAT16),
        nb::arg("output_layout") = nb::cast(Layout::ROW_MAJOR),
        nb::arg("config_tensor_in_dram") = false);
}

void py_module(nb::module_& mod) {
    bind_max_pool2d_operation(mod);
    bind_avg_pool2d_operation(mod);
}

}  // namespace ttnn::operations::pool

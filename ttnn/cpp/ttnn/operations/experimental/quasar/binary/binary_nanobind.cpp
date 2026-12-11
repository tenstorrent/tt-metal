// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_nanobind.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>

#include <array>
#include <string>
#include <optional>
#include <utility>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/operators.h>  // testing
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/variant.h>

#include <ttnn-nanobind/small_vector_caster.hpp>
#include <ttnn-nanobind/span_caster.hpp>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/export_enum.hpp"
#include "ttnn/operations/experimental/quasar/binary/binary.hpp"
#include "ttnn/operations/experimental/quasar/binary/binary_composite.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::quasar::binary {

namespace unary = operations::unary;

namespace detail {

Tensor hypot_composite_wrapper(const Tensor& a, const Tensor& b, const std::optional<MemoryConfig>& m) {
    return hypot(a, b, m, std::nullopt);
}

// Common broadcasting and performance documentation for binary operations
constexpr auto BINARY_BROADCAST_DOC = R"doc(
        Binary elementwise operations, C=op(A,B), support input tensors A and B in row major and tile layout, in interleaved or sharded format (height, width or block sharded), in DRAM or L1. A and B are completely independent, and can have different tensor specs.

        Broadcast of A and B operands is supported up to dimension 5 (DNCHW). Any dimensions of size 1 in either A or B will be expanded to match the other input, and data will be duplicated along that dimension. For example, if the shape of A is [2,1,1,32] and B is [1,16,8,1], the output shape will be [2,16,8,32]. The size of dimensions higher than 5 must match between A and B.

        The output C also supports row major and tile layout, interleaved or sharded format (height, width or block sharded), in DRAM or L1. The tensor spec of C is independent of A and B, and can be explicitly set using the optional output tensor input; if not provided, the operation will attempt a best decision at an appropriate tensor spec. The dimensions of C, or equivalently the optional output tensor, must match the broadcast-matched size of A and B.

        Performance considerations:
        Elementwise operations operate natively in tile format, tiled tensors are preferred as an input, and row-major tensors are tilized and untilized during the operation.
        L1 sharded layout is preferred, with no broadcast and matching tensor specs for A, B and C.
)doc";

// Function pointer types for binary operation overload disambiguation
using BinaryOpTensorScalarFn = Tensor (*)(
    const Tensor&,
    unary::ScalarVariant,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
using BinaryOpTensorTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);

using InplaceScalarFn = Tensor (*)(
    const Tensor&,
    unary::ScalarVariant,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);

using InplaceTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);

using BitwiseScalarFn = Tensor (*)(
    const Tensor&,
    int32_t,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
using BitwiseTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
using BinaryUnaryScalarFn = Tensor (*)(
    const Tensor&,
    unary::ScalarVariant,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>);
using BinaryUnaryTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>);
using BinaryUnaryMaxScalarFn = Tensor (*)(
    const Tensor&,
    unary::ScalarVariant,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>);
using BinaryUnaryMaxTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>);
using BinaryCompositeTensorTensorFn = Tensor (*)(const Tensor&, const Tensor&, const std::optional<MemoryConfig>&);
using BinaryCompositeTensorScalarFn =
    Tensor (*)(const Tensor&, unary::ScalarVariant, const std::optional<MemoryConfig>&);
using BinaryOverloadScalarFn = Tensor (*)(
    const Tensor&,
    unary::ScalarVariant,
    const std::optional<MemoryConfig>&,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
using BinaryOverloadTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    const std::optional<MemoryConfig>&,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
using PreluTensorArrayFn = Tensor (*)(const Tensor&, const std::array<float, 1>&, const std::optional<MemoryConfig>&);
using InplaceFastApproxScalarFn = Tensor (*)(
    const Tensor&,
    unary::ScalarVariant,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    std::optional<bool>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
using InplaceFastApproxTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    std::optional<bool>,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_binary_inplace_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword args:
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.
            input_tensor_a_activations (List[str], optional): list of activation functions to apply to input_a. Defaults to `None`.
            input_tensor_b_activations (List[str], optional): list of activation functions to apply to input_b. Defaults to `None`.
            sub_core_grids (CoreRangeSet, optional): sub core grids. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to `None`.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_binary_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& info = ". ",
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {7}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {5}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {6}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        info,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

template <ttnn::unique_string Name, typename Fn>
void bind_binary_gcd_lcm_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    Fn fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}));
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_binary_unary_max_operation(
    nb::module_& mod,
    const std::string& description,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& note = " ",
    const std::string& supported_dtype = "BFLOAT16, FLOAT32, INT32") {
    auto doc = fmt::format(
        R"doc(
        {2}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {5}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {4}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    auto scalar_overload = ttnn::overload_t(
        tensor_scalar_fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_b"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}));
    auto tensor_overload = ttnn::overload_t(
        tensor_tensor_fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}));
    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(mod, doc.c_str(), scalar_overload, tensor_overload);
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_binary_unary_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& info = ". ",
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {7}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {5}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {6}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        info,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{})),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{})));
}

template <ttnn::unique_string Name, typename Fn>
void bind_binary_with_float_param(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    Fn fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.
            alpha (float): the value to be multiplied.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::arg("alpha"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_bitwise_binary_ops_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& info = ". ",
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Integer): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): restrict execution to a subset of cores (e.g. for subdevice use). Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID — the op resolves cores internally. Mutually exclusive with sub_core_grids. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {7}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {5}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {6}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        info,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

template <ttnn::unique_string Name, typename Fn>
void bind_binary_composite(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    Fn fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

template <ttnn::unique_string Name, typename Fn>
void bind_binary_composite_with_rtol_atol(
    nb::module_& mod, const std::string& description, const std::string& math, Fn fn) {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.

        Keyword args:
            rtol (float): relative tolerance. Defaults to `1e-05f`.
            atol (float): absolute tolerance. Defaults to `1e-08f`.
            equal_nan (bool): if NaN values should be treated as equal during comparison. Defaults to `False`.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {4}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.
        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("rtol") = 1e-05f,
        nb::arg("atol") = 1e-08f,
        nb::arg("equal_nan") = false,
        nb::arg("memory_config") = nb::none());
}

// https://nanobind.readthedocs.io/en/latest/api_extra.html

template <ttnn::unique_string Name, typename TensorTensorFn, typename TensorScalarFn>
void bind_binary_composite_overload(
    nb::module_& mod,
    const std::string& description,
    TensorTensorFn tensor_tensor_fn,
    TensorScalarFn tensor_scalar_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            \mathrm{{output\_tensor}} = \verb|{0}|(\mathrm{{input\_tensor\_a,input\_tensor\_b}})

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {5}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {4}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("value"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

template <ttnn::unique_string Name, typename TensorTensorFn, typename TensorScalarFn, typename TensorArrayFn>
void bind_prelu(
    nb::module_& mod,
    const std::string& description,
    TensorTensorFn tensor_tensor_fn,
    TensorScalarFn tensor_scalar_fn,
    TensorArrayFn tensor_array_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            \mathrm{{output\_tensor}} = \verb|{0}|(\mathrm{{input\_tensor\_a,input\_tensor\_b}})

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or List[float] of length 1 or Number): weight.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {5}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {4}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("weight"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("weight"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            tensor_array_fn,
            nb::arg("input_tensor_a"),
            nb::arg("weight"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

template <ttnn::unique_string Name, typename TensorTensorFn, typename TensorScalarFn>
void bind_div(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorTensorFn tensor_tensor_fn,
    TensorScalarFn tensor_scalar_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            fast_and_approximate_mode (bool, optional): `true` if input_tensor_b is non-zero for fast approximation, else `false` for accurate division (Only if the input tensor is not ComplexTensor). Defaults to `false`.
            rounding_mode (string, optional): can be `None`, `floor` and `trunc` (only if the input tensor is not ComplexTensor). Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    auto tensor_tensor_overload = ttnn::overload_t(
        tensor_tensor_fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("fast_and_approximate_mode") = false,
        nb::arg("rounding_mode") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("sub_device_id") = nb::none());
    auto tensor_scalar_overload = ttnn::overload_t(
        tensor_scalar_fn,
        nb::arg("input_tensor_a"),
        nb::arg("value"),
        nb::kw_only(),
        nb::arg("fast_and_approximate_mode") = false,
        nb::arg("rounding_mode") = nb::none(),
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("sub_device_id") = nb::none());
    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod, doc.c_str(), tensor_tensor_overload, tensor_scalar_overload);
}

// Free functions for multiply and divide with fast_and_approximate_mode
Tensor bias_gelu_fast_approx_tensor_scalar(
    const Tensor& input_tensor_a,
    unary::ScalarVariant value,
    bool fast_and_approximate_mode,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {
    return bias_gelu(
        input_tensor_a,
        value,
        dtype,
        memory_config,
        output_tensor,
        ttsl::Span<const unary::EltwiseUnaryWithParam>(activations.data(), activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_a_activations.data(), input_tensor_a_activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_b_activations.data(), input_tensor_b_activations.size()),
        sub_core_grids,
        sub_device_id,
        fast_and_approximate_mode);
}

Tensor bias_gelu_fast_approx_tensor_tensor(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool fast_and_approximate_mode,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {
    return bias_gelu(
        input_tensor_a,
        input_tensor_b,
        dtype,
        memory_config,
        output_tensor,
        ttsl::Span<const unary::EltwiseUnaryWithParam>(activations.data(), activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_a_activations.data(), input_tensor_a_activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_b_activations.data(), input_tensor_b_activations.size()),
        sub_core_grids,
        sub_device_id,
        fast_and_approximate_mode);
}

Tensor multiply_fast_approx_tensor_scalar(
    const Tensor& input_tensor_a,
    unary::ScalarVariant value,
    bool fast_and_approximate_mode,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {
    return multiply(
        input_tensor_a,
        value,
        dtype,
        memory_config,
        output_tensor,
        ttsl::Span<const unary::EltwiseUnaryWithParam>(activations.data(), activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_a_activations.data(), input_tensor_a_activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_b_activations.data(), input_tensor_b_activations.size()),
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}

Tensor multiply_fast_approx_tensor_tensor(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool fast_and_approximate_mode,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {
    return multiply(
        input_tensor_a,
        input_tensor_b,
        dtype,
        memory_config,
        output_tensor,
        ttsl::Span<const unary::EltwiseUnaryWithParam>(activations.data(), activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_a_activations.data(), input_tensor_a_activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_b_activations.data(), input_tensor_b_activations.size()),
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}

Tensor divide_fast_approx_tensor_scalar(
    const Tensor& input_tensor_a,
    unary::ScalarVariant value,
    bool fast_and_approximate_mode,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {
    return divide(
        input_tensor_a,
        value,
        dtype,
        memory_config,
        output_tensor,
        ttsl::Span<const unary::EltwiseUnaryWithParam>(activations.data(), activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_a_activations.data(), input_tensor_a_activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_b_activations.data(), input_tensor_b_activations.size()),
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}

Tensor divide_fast_approx_tensor_tensor(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool fast_and_approximate_mode,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,
    ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {
    return divide(
        input_tensor_a,
        input_tensor_b,
        dtype,
        memory_config,
        output_tensor,
        ttsl::Span<const unary::EltwiseUnaryWithParam>(activations.data(), activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_a_activations.data(), input_tensor_a_activations.size()),
        ttsl::Span<const unary::EltwiseUnaryWithParam>(
            input_tensor_b_activations.data(), input_tensor_b_activations.size()),
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_binary_operation_with_fast_approx(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword args:
            fast_and_approximate_mode (bool, optional): Use the fast and approximate mode. Defaults to `False`.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("fast_and_approximate_mode") = false,
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("fast_and_approximate_mode") = false,
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

template <ttnn::unique_string Name, typename Fn>
void bind_polyval(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    Fn fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor (ttnn.Tensor): the input tensor.
            Coeffs (Vector of floats): coefficients of the polynomial.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        fn,
        nb::arg("input_tensor_a"),
        nb::arg("coeffs"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_binary_overload_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to ``None``.

        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_inplace_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.

        Keyword Args:
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to ``None``.

        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - {4}
                  - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn>
void bind_inplace_operation_with_fast_approx(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.

        Keyword args:
            fast_and_approximate_mode (bool, optional): Use the fast and approximate mode. Defaults to `False`.
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to ``None``.

        Returns:
            ttnn.Tensor: the output tensor.

        {6}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {5}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<Name, "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg("input_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("fast_and_approximate_mode") = false,
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg("input_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("fast_and_approximate_mode") = false,
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()));
}

void bind_power(nb::module_& mod, const std::string& note = "") {
    auto doc = fmt::format(
        R"doc(
        Perform element-wise {0} operation on :attr:`input_tensor` with :attr:`exponent`.

        .. math::
            \mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor}}_i ** \mathrm{{exponent}}_i)

        Args:
            input_tensor (ttnn.Tensor, float): the input tensor.
            exponent (float, int, ttnn.Tensor): the exponent value.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.


        Returns:
            ttnn.Tensor: the output tensor.

        {3}

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, BFLOAT8_B, FLOAT32
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {2}
        )doc",
        "pow",
        "ttnn.pow",
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<"pow", "ttnn.experimental.quasar.">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, int32_t, const std::optional<MemoryConfig>&, const std::optional<Tensor>&>(
                &pow),
            nb::arg("input_tensor"),
            nb::arg("exponent"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, float, const std::optional<MemoryConfig>&, const std::optional<Tensor>&>(
                &pow),
            nb::arg("input_tensor"),
            nb::arg("exponent"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const std::optional<const DataType>&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                ttsl::Span<const unary::EltwiseUnaryWithParam>,
                ttsl::Span<const unary::EltwiseUnaryWithParam>,
                ttsl::Span<const unary::EltwiseUnaryWithParam>>(&pow),
            nb::arg("input_tensor"),
            nb::arg("exponent"),
            nb::kw_only(),
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{})),
        ttnn::overload_t(
            nb::overload_cast<
                float,
                const Tensor&,
                const std::optional<const DataType>&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                ttsl::Span<const unary::EltwiseUnaryWithParam>,
                ttsl::Span<const unary::EltwiseUnaryWithParam>,
                ttsl::Span<const unary::EltwiseUnaryWithParam>>(&pow),
            nb::arg("input_tensor"),
            nb::arg("exponent"),
            nb::kw_only(),
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{})));
}

void bind_where(nb::module_& mod) {
    const auto* doc = R"doc(
        Selects each element from :attr:`true_value` where :attr:`predicate` is not zero, and from :attr:`false_value`
        elsewhere. It takes the arguments of ``ttnn.where``. It has no separate int32 and uint32 forms, so an int scalar
        outside the int32 range becomes a float.

        Args:
            predicate (ttnn.Tensor): the condition.
            true_value (ttnn.Tensor or Number): the value where the condition is not zero.
            false_value (ttnn.Tensor or Number): the value where the condition is zero.

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): the memory configuration of the output. Defaults to `None`:
                with one scalar, the output then takes the memory configuration of the tensor value, with its 2D shard
                spec resized to the output's shape; in the other forms, ``ttnn.where`` sets it.
            output_tensor (ttnn.Tensor, optional): a preallocated output tensor. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): the cores that run the operation. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            With two tensors and one scalar, ``where(c, s, t)`` or ``where(c, t, s)``, the operation runs the Quasar-native
            binary_ng, in TILE layout. The condition c, the tensor value t and the output are all FLOAT32, or each is
            BFLOAT16 or an MX format: c and t are in one format, or one is BFLOAT16 and the other MX, and the output
            takes t's dtype. A preallocated MX output may stand beside a BFLOAT16 c and t. c or t may broadcast in an
            outer dim, or as a row, a column or a scalar of a tile. Each tensor may be interleaved or 2D-sharded, in L1
            or DRAM, and :attr:`sub_core_grids` applies. Beside a FLOAT32 t the scalar stays FLOAT32; beside a BFLOAT16
            or MX t, it rounds to BFLOAT16, to nearest even. The operation raises "not supported" for a BFLOAT16 and
            FLOAT32 mix, two MX formats, MX beside FLOAT32, any other output dtype, INT32, the block floats, ROW_MAJOR
            layout and an ND-sharded tensor. With three tensors, or with one tensor and two scalars, it calls
            ``ttnn.where``.

            On Quasar, a -0 condition selects :attr:`true_value`, and so does a negative subnormal BFLOAT16 one. A
            positive subnormal BFLOAT16 condition selects :attr:`false_value`. A subnormal tensor value or scalar
            becomes a zero of its sign.
        )doc";

    ttnn::bind_function<"where", "ttnn.experimental.quasar.">(
        mod,
        doc,
        ttnn::overload_t(
            &where,
            nb::arg("predicate"),
            nb::arg("true_value"),
            nb::arg("false_value"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none()));
}
}  // namespace detail

void py_module(nb::module_& mod) {
    export_enum<BinaryOpType>(mod, "BinaryOpType");
    detail::bind_binary_operation<"remainder">(
        mod,
        R"doc(Computes the remainder of :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i \mod \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&remainder),
        static_cast<detail::BinaryOpTensorTensorFn>(&remainder),
        R"doc(: :code:`'None'` | :code:`'relu'`. )doc",
        R"doc(BFLOAT16, FLOAT32, INT32)doc");

    detail::bind_binary_operation<"add">(
        mod,
        R"doc(Adds :attr:`input_tensor_a` to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i + \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&add),
        static_cast<detail::BinaryOpTensorTensorFn>(&add),
        R"doc(: :code:`'None'` | :code:`'relu'`. )doc",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295]), UINT16 (range: [0, 65535]))doc",
        R"doc(MX formats (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) on Quasar: a and b may be tensors in the same MX format, or one bfloat16 and one MX tensor (TILE layout). The output is bfloat16 or an MX format. A scalar operand and activations are not supported with MX; a subtile broadcast (ROW, COL, SCALAR) is.)doc");

    detail::bind_binary_inplace_operation<"add_">(
        mod,
        R"doc(Adds :attr:`input_tensor_a` to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a` in-place)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i + \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceScalarFn>(&add_),
        static_cast<detail::InplaceTensorFn>(&add_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295]), UINT16 (range: [0, 65535]))doc");

    detail::bind_binary_operation<"subtract">(
        mod,
        R"doc(Subtracts :attr:`input_tensor_b` from :attr:`input_tensor_a` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i - \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&subtract),
        static_cast<detail::BinaryOpTensorTensorFn>(&subtract),
        R"doc(: :code:`'None'` | :code:`'relu'`. )doc",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT16 (range: 0 - 65535), UINT32 (range: 0 - 4294967295))doc",
        R"doc(MX formats (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) on Quasar: a and b may be tensors in the same MX format, or one bfloat16 and one MX tensor (TILE layout). The output is bfloat16 or an MX format. A scalar operand and activations are not supported with MX; a subtile broadcast (ROW, COL, SCALAR) is.)doc");

    detail::bind_binary_inplace_operation<"subtract_">(
        mod,
        R"doc(Subtracts :attr:`input_tensor_b` from :attr:`input_tensor_a` and returns the tensor with the same layout as :attr:`input_tensor_a` in-place)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i - \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceScalarFn>(&subtract_),
        static_cast<detail::InplaceTensorFn>(&subtract_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT16 (range: 0 - 65535), UINT32 (range: 0 - 4294967295))doc");

    detail::bind_binary_operation<"eq">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i == \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&eq),
        static_cast<detail::BinaryOpTensorTensorFn>(&eq),
        ". ",
        R"doc(Float32, BFLOAT16, BFLOAT8_B, INT32, UINT32, UINT16, UINT8 (cast to UINT16))doc");

    detail::bind_binary_operation<"ne">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is not equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i != \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ne),
        static_cast<detail::BinaryOpTensorTensorFn>(&ne),
        ". ",
        R"doc(Float32, BFLOAT16, BFLOAT8_B, INT32, UINT32, UINT16, UINT8 (cast to UINT16))doc");

    detail::bind_binary_operation<"lt">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is less than :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i < \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&lt),
        static_cast<detail::BinaryOpTensorTensorFn>(&lt),
        ". ",
        R"doc(Float32, BFLOAT16, BFLOAT8_B, INT32, UINT16, UINT8 (cast to UINT16))doc",
        "INT32 supported only for tensor-tensor.");

    detail::bind_binary_operation<"le">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is less than or equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i <= \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&le),
        static_cast<detail::BinaryOpTensorTensorFn>(&le),
        ". ",
        R"doc(Float32, BFLOAT16, BFLOAT8_B, INT32, UINT16, UINT8 (cast to UINT16))doc",
        "INT32 supported only for tensor-tensor.");

    detail::bind_binary_operation<"gt">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is greater than :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i > \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&gt),
        static_cast<detail::BinaryOpTensorTensorFn>(&gt),
        ". ",
        R"doc(Float32, BFLOAT16, BFLOAT8_B, INT32, UINT16, UINT8 (cast to UINT16))doc",
        "INT32 supported only for tensor-tensor.");

    detail::bind_binary_operation<"ge">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is greater than or equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i >= \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ge),
        static_cast<detail::BinaryOpTensorTensorFn>(&ge),
        ". ",
        R"doc(Float32, BFLOAT16, BFLOAT8_B, INT32, UINT16, UINT8 (cast to UINT16))doc",
        "INT32 supported only for tensor-tensor.");

    detail::bind_binary_operation<"logical_and">(
        mod,
        R"doc(Computes logical AND of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i \, \& \, \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&logical_and),
        static_cast<detail::BinaryOpTensorTensorFn>(&logical_and),
        ". ",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT16)doc",
        "INT32 supported only for tensor-tensor.");

    detail::bind_binary_operation<"logical_or">(
        mod,
        R"doc(Computes logical OR of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i \, | \, \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&logical_or),
        static_cast<detail::BinaryOpTensorTensorFn>(&logical_or),
        ". ",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_binary_operation<"ldexp">(
        mod,
        R"doc(Computes ldexp of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|ldexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ldexp),
        static_cast<detail::BinaryOpTensorTensorFn>(&ldexp),
        ". ",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_operation<"logaddexp">(
        mod,
        R"doc(Computes logaddexp of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|logaddexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&logaddexp),
        static_cast<detail::BinaryOpTensorTensorFn>(&logaddexp),
        ". ",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_operation<"logaddexp2">(
        mod,
        R"doc(Computes logaddexp2 of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|logaddexp2|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&logaddexp2),
        static_cast<detail::BinaryOpTensorTensorFn>(&logaddexp2),
        ". ",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_operation<"squared_difference">(
        mod,
        R"doc(Computes squared difference of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|squared_difference|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&squared_difference),
        static_cast<detail::BinaryOpTensorTensorFn>(&squared_difference),
        ". ",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_binary_operation_with_fast_approx<"bias_gelu">(
        mod,
        R"doc(Computes bias_gelu of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|bias_gelu|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        &detail::bias_gelu_fast_approx_tensor_scalar,
        &detail::bias_gelu_fast_approx_tensor_tensor,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc",
        R"doc(When :attr:`fast_and_approximate_mode` is `True`, the gelu uses the fast lookup-table approximation.
        When it is `False` (default), the accurate gelu is used, matching the default of :attr:`ttnn.gelu`.)doc");

    detail::bind_binary_operation_with_fast_approx<"multiply">(
        mod,
        R"doc(Multiplies :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i * \mathrm{{input\_tensor\_b}}_i)doc",
        &detail::multiply_fast_approx_tensor_scalar,
        &detail::multiply_fast_approx_tensor_tensor,
        R"doc(BFLOAT16, FLOAT32, INT32, UINT16, UINT32)doc",
        R"doc(
        When :attr:`fast_and_approximate_mode` is `True` for bfloat16 datatype, the operation uses FPU implementation for better performance.
        When :attr:`fast_and_approximate_mode` is `False` for bfloat16 datatype, the operation uses SFPU with the result rounded to nearest even (RNE).

        MX formats (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) on Quasar: a and b may be tensors in the same MX format, or one bfloat16 and one MX tensor (TILE layout). The output is bfloat16 or an MX format. A scalar operand and activations are not supported with MX; a subtile broadcast (ROW, COL, SCALAR) is.
        )doc");
    detail::bind_binary_operation_with_fast_approx<"divide">(
        mod,
        R"doc(Divides :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i / \mathrm{{input\_tensor\_b}}_i))doc",
        &detail::divide_fast_approx_tensor_scalar,
        &detail::divide_fast_approx_tensor_tensor,
        R"doc(BFLOAT16, FLOAT32, INT32, UINT16)doc",
        R"doc(
        When :attr:`fast_and_approximate_mode` is `True`, operation assumes that :attr:`input_tensor_b` is not zero.
        When :attr:`fast_and_approximate_mode` is `False` (default), operation properly handle division by zero.
        When the inputs are INT32, the outputs are FLOAT32 and output datatype conversion is not supported.

        MX formats (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) on Quasar: a and b may be tensors in the same MX format, or one bfloat16 and one MX tensor (TILE layout). The output is bfloat16 or an MX format. A scalar operand and activations are not supported with MX; a subtile broadcast (ROW, COL, SCALAR) is.
        )doc");

    detail::bind_binary_operation<"xlogy">(
        mod,
        R"doc(Computes xlogy :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = \mathrm{input\_tensor\_a}_i \cdot \log(\mathrm{input\_tensor\_b}_i)
        )doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&xlogy),
        static_cast<detail::BinaryOpTensorTensorFn>(&xlogy));

    detail::bind_binary_unary_operation<"rsub">(
        mod,
        R"doc(Subtracts :attr:`input_tensor_a` from :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_b}}_i - \mathrm{{input\_tensor\_a}}_i)doc",
        static_cast<detail::BinaryUnaryScalarFn>(&rsub),
        static_cast<detail::BinaryUnaryTensorFn>(&rsub),
        ". ",
        R"doc(FLOAT32,BFLOAT16, BFLOAT8_B, INT32, UINT32, UINT16)doc");

    detail::bind_bitwise_binary_ops_operation<"bitwise_and">(
        mod,
        R"doc(Perform bitwise_and operation on :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_and|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&bitwise_and),
        static_cast<detail::BitwiseTensorFn>(&bitwise_and),
        ". ",
        R"doc(INT32, UINT16 (range: 0 - 65535), UINT32)doc");

    detail::bind_bitwise_binary_ops_operation<"bitwise_or">(
        mod,
        R"doc(Perform bitwise_or operation on :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_or|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&bitwise_or),
        static_cast<detail::BitwiseTensorFn>(&bitwise_or),
        ". ",
        R"doc(INT32, UINT16 (range: 0 - 65535), UINT32)doc");

    detail::bind_bitwise_binary_ops_operation<"bitwise_xor">(
        mod,
        R"doc(Perform bitwise_xor operation on :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_xor|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&bitwise_xor),
        static_cast<detail::BitwiseTensorFn>(&bitwise_xor),
        ". ",
        R"doc(INT32, UINT16 (range: 0 - 65535), UINT32)doc");

    detail::bind_bitwise_binary_ops_operation<"bitwise_left_shift">(
        mod,
        R"doc(Perform bitwise_left_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. :attr:`input_tensor_b` has shift_bits which are integers within range (0, 31))doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_and|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&bitwise_left_shift),
        static_cast<detail::BitwiseTensorFn>(&bitwise_left_shift),
        ". ",
        R"doc(INT32, UINT32, UINT16)doc");

    detail::bind_bitwise_binary_ops_operation<"bitwise_right_shift">(
        mod,
        R"doc(Perform bitwise_right_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. Int32 uses an arithmetic shift; uint32 uses a logical shift. For uint32, shift counts >= 32 saturate to 31 for both scalar and tensor counts, matching scalar `right_shift_tile`. For int32, counts outside [0, 31] produce 0.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_and|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&bitwise_right_shift),
        static_cast<detail::BitwiseTensorFn>(&bitwise_right_shift),
        ". ",
        R"doc(INT32, UINT32, UINT16)doc");

    detail::bind_bitwise_binary_ops_operation<"logical_left_shift">(
        mod,
        R"doc(Perform logical_left_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. :attr:`input_tensor_b` has shift_bits which are integers within range (0, 31). Equivalent to multiplying by 2^shift_amt.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|logical_left_shift|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&logical_left_shift),
        static_cast<detail::BitwiseTensorFn>(&logical_left_shift),
        ". ",
        R"doc(INT32, UINT32)doc");

    detail::bind_binary_operation<"logical_right_shift">(
        mod,
        R"doc(Perform logical_right_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. Vacated bits are filled with zeros. Shift counts outside [0, 31] produce 0. Equivalent to integer division by 2^shift_amt for in-range counts.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|logical_right_shift|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&logical_right_shift),
        static_cast<detail::BinaryOpTensorTensorFn>(&logical_right_shift),
        ". ",
        R"doc(INT32, UINT32)doc");

    detail::bind_binary_composite<"hypot">(
        mod,
        R"doc(Computes hypot :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = \sqrt{(\mathrm{input\_tensor\_a}_i^2 + \mathrm{input\_tensor\_b}_i^2)})doc",
        &detail::hypot_composite_wrapper,
        R"doc(FLOAT32, BFLOAT16, BFLOAT8_B)doc");

    detail::bind_binary_composite<"nextafter">(
        mod,
        R"doc(Computes nextafter :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = \begin{cases} \mathrm{next\_float}(\mathrm{input\_tensor\_a}_i, \mathrm{input\_tensor\_b}_i), & \text{if } \mathrm{input\_tensor\_a}_i \neq \mathrm{input\_tensor\_b}_i \\ \mathrm{input\_tensor\_a}_i, & \text{if } \mathrm{input\_tensor\_a}_i = \mathrm{input\_tensor\_b}_i \end{cases}
        )doc",
        &nextafter,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_unary_max_operation<"minimum">(
        mod,
        R"doc(Computes minimum for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryUnaryMaxScalarFn>(&minimum),
        static_cast<detail::BinaryUnaryMaxTensorFn>(&minimum),
        R"doc(MX formats (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) on Quasar: a and b may be tensors in the same MX format, or one bfloat16 and one MX tensor (TILE layout). The output is bfloat16 or an MX format. A scalar operand and activations are not supported with MX; a subtile broadcast (ROW, COL, SCALAR) is.)doc");

    detail::bind_binary_composite<"atan2">(
        mod,
        R"doc(Element-wise arctangent of :attr:`input_tensor_a_i` / :attr:`input_tensor_b_i` with consideration of the quadrant. Returns signed angles in radians between the vector (:attr:`input_tensor_b_i`, :attr:`input_tensor_a_i`) and the vector (1, 0).)doc",
        R"doc(\mathrm{output\_tensor}_i = \operatorname{atan2}(\mathrm{input\_tensor\_a}_i, \mathrm{input\_tensor\_b}_i))doc",
        &atan2,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc",
        R"doc(The second parameter, :attr:`input_tensor_b`, is the x-coordinate, while the first parameter, :attr:`input_tensor_a`, is the y-coordinate.)doc");

    detail::bind_binary_operation<"logical_xor">(
        mod,
        R"doc(Compute logical_xor :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = (\mathrm{input\_tensor\_a}_i \land \lnot \mathrm{input\_tensor\_b}_i) \lor (\lnot \mathrm{input\_tensor\_a}_i \land \mathrm{input\_tensor\_b}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&logical_xor),
        static_cast<detail::BinaryOpTensorTensorFn>(&logical_xor),
        ".",
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_inplace_operation<"logical_or_">(
        mod,
        R"doc(Computes inplace logical OR of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i | \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceScalarFn>(&logical_or_),
        static_cast<detail::InplaceTensorFn>(&logical_or_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_inplace_operation<"logical_xor_">(
        mod,
        R"doc(Computes inplace logical XOR of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{input\_tensor\_a}_i \land \lnot \mathrm{input\_tensor\_b}_i) \lor (\lnot \mathrm{input\_tensor\_a}_i \land \mathrm{input\_tensor\_b}_i)doc",
        static_cast<detail::InplaceScalarFn>(&logical_xor_),
        static_cast<detail::InplaceTensorFn>(&logical_xor_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_inplace_operation<"logical_and_">(
        mod,
        R"doc(Computes inplace logical AND of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i \& \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceScalarFn>(&logical_and_),
        static_cast<detail::InplaceTensorFn>(&logical_and_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_binary_gcd_lcm_operation<"gcd">(
        mod,
        R"doc(Computes Greatest common divisor of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`.
        [supported range [-2147483648, 2147483647]].)doc",
        R"doc(\mathrm{output\_tensor}_i = \verb|gcd|\left(\mathrm{input\_tensor\_a}_i , \mathrm{input\_tensor\_b}_i\right)
        )doc",
        &gcd,
        R"doc(INT32)doc");

    detail::bind_binary_gcd_lcm_operation<"lcm">(
        mod,
        R"doc(Computes Least common multiple of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`.
        [supported range [-32768, 32767]].)doc",
        R"doc(\mathrm{output\_tensor}_i = \verb|lcm|\left(\mathrm{input\_tensor\_a}_i , \mathrm{input\_tensor\_b}_i\right)
        )doc",
        &lcm,
        R"doc(INT32)doc");

    detail::bind_binary_with_float_param<"addalpha">(
        mod,
        R"doc(Computes addalpha for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \mathrm{{input\_tensor\_a\ + input\_tensor\_b\ * \alpha}})doc",
        &addalpha,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_with_float_param<"subalpha">(
        mod,
        R"doc(Computes subalpha for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \mathrm{{input\_tensor\_a\ - input\_tensor\_b\ * \alpha}})doc",
        &subalpha,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_composite_with_rtol_atol<"isclose">(
        mod,
        R"doc(Computes isclose for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. INT32 tensors are typecast to FLOAT32 on device; for integers with magnitude much larger than 2^24 (~1.67e7), that cast can round distinct values to the same float, so the result may differ from ``torch.isclose`` on the original integer tensors.)doc",
        R"doc(\mathrm{output\_tensor} = \begin{cases} 1, & \text{if } |\mathrm{input\_tensor\_a} - \mathrm{input\_tensor\_b}| \leq (\mathrm{atol} + \mathrm{rtol} \times |\mathrm{input\_tensor\_b}|) \\ 0, & \text{otherwise} \end{cases}
        )doc",
        &isclose);

    detail::bind_div<"div">(
        mod,
        R"doc(Divides :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns a tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output}_i = \begin{cases} \mathrm{\left(\frac{\mathrm{input\_tensor\_a}_i}{\mathrm{input\_tensor\_b}_i}\right)}, & \text{if } \mathrm{round\_mode} = \mathrm{None} \\ \mathrm{\text{floor}\left(\frac{\mathrm{input\_tensor\_a}_i}{\mathrm{input\_tensor\_b}_i}\right)}, & \text{if } \mathrm{round\_mode} = \mathrm{floor} \\ \mathrm{\text{trunc}\left(\frac{\mathrm{input\_tensor\_a}_i}{\mathrm{input\_tensor\_b}_i}\right)}, & \text{if } \mathrm{round\_mode} = \mathrm{trunc} \end{cases}
        )doc",
        nb::overload_cast<
            const Tensor&,
            const Tensor&,
            bool,
            const std::optional<std::string>&,
            const std::optional<const DataType>&,
            const std::optional<MemoryConfig>&,
            const std::optional<Tensor>&,
            ttsl::Span<const unary::EltwiseUnaryWithParam>,
            ttsl::Span<const unary::EltwiseUnaryWithParam>,
            ttsl::Span<const unary::EltwiseUnaryWithParam>,
            const std::optional<CoreRangeSet>&,
            const std::optional<tt::tt_metal::SubDeviceId>&>(&div),
        nb::overload_cast<
            const Tensor&,
            unary::ScalarVariant,
            bool,
            const std::optional<std::string>&,
            const std::optional<const DataType>&,
            const std::optional<MemoryConfig>&,
            const std::optional<Tensor>&,
            ttsl::Span<const unary::EltwiseUnaryWithParam>,
            ttsl::Span<const unary::EltwiseUnaryWithParam>,
            ttsl::Span<const unary::EltwiseUnaryWithParam>,
            const std::optional<CoreRangeSet>&,
            const std::optional<tt::tt_metal::SubDeviceId>&>(&div),
        R"doc(BFLOAT16, FLOAT32, INT32, UINT16)doc",
        R"doc(
        With INT32 inputs, rounding_mode `None` produces a FLOAT32 output, while `floor` and `trunc` produce an INT32 output.
        When :attr:`fast_and_approximate_mode` is `True`, operation assumes that :attr:`input_tensor_b` is not zero for fast approximation.
        When :attr:`fast_and_approximate_mode` is `False` (default), operation properly handles division by zero (accurate mode).
        )doc");

    detail::bind_binary_composite_overload<"div_no_nan">(
        mod,
        R"doc(Computes div_no_nan for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryCompositeTensorTensorFn>(&div_no_nan),
        static_cast<detail::BinaryCompositeTensorScalarFn>(&div_no_nan));

    detail::bind_binary_composite_overload<"floor_div">(
        mod,
        R"doc(Computes floor division for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryCompositeTensorTensorFn>(&floor_div),
        static_cast<detail::BinaryCompositeTensorScalarFn>(&floor_div));

    detail::bind_binary_unary_max_operation<"maximum">(
        mod,
        R"doc(Computes maximum for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryUnaryMaxScalarFn>(&maximum),
        static_cast<detail::BinaryUnaryMaxTensorFn>(&maximum),
        R"doc(Supported range for :attr:`input_tensor_b` when its of scalar type is [-16777216, 16777216]. MX formats (``ttnn.MX_DTYPES``: ``ttnn.mxfp8_e4m3``, ``ttnn.mxfp8_e5m2``, ``ttnn.mxfp6_e2m3``, ``ttnn.mxfp6_e3m2``, ``ttnn.mxfp4``, ``ttnn.mxint8``, ``ttnn.mxint4``, ``ttnn.mxint2``) on Quasar: a and b may be tensors in the same MX format, or one bfloat16 and one MX tensor (TILE layout). The output is bfloat16 or an MX format. A scalar operand and activations are not supported with MX; a subtile broadcast (ROW, COL, SCALAR) is.)doc");

    detail::bind_prelu<"prelu">(
        mod,
        R"doc(Perform an eltwise-prelu operation.)doc",
        static_cast<detail::BinaryCompositeTensorTensorFn>(&prelu),
        static_cast<detail::BinaryCompositeTensorScalarFn>(&prelu),
        static_cast<detail::PreluTensorArrayFn>(&prelu),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc",
        R"doc(PReLU supports the case where weight is a scalar or 1D list/array of size=1 or a 1D tensor :attr:`input_tensor_b` of size = the second dimension in :attr:`input_tensor_a`)doc");

    detail::bind_binary_composite<"outer">(
        mod,
        R"doc(Computes outer for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor} = \mathrm{input\_tensor\_a} \text{ } \otimes \text{ } \mathrm{input\_tensor\_b})doc",
        &outer,
        R"doc(BFLOAT16, FLOAT32)doc");

    detail::bind_polyval<"polyval">(
        mod,
        R"doc(Computes polyval of all elements of :attr:`input_tensor_a` with coefficients :attr:`coeffs` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor} = \sum_{i=0}^{n} (\mathrm{coeffs}_i) (\mathrm{input\_tensor}^i)
        )doc",
        &polyval,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_overload_operation<"fmod">(
        mod,
        R"doc(Performs an eltwise-fmod operation.)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|fmod|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOverloadScalarFn>(&fmod),
        static_cast<detail::BinaryOverloadTensorFn>(&fmod),
        R"doc(BFLOAT16, FLOAT32, INT32)doc");

    detail::bind_inplace_operation<"gt_">(
        mod,
        R"doc(Performs Greater than in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} > \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&gt_),
        static_cast<detail::InplaceTensorFn>(&gt_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"ge_">(
        mod,
        R"doc(Performs Greater than or equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} >= \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ge_),
        static_cast<detail::InplaceTensorFn>(&ge_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"lt_">(
        mod,
        R"doc(Performs Less than in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} < \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&lt_),
        static_cast<detail::InplaceTensorFn>(&lt_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"le_">(
        mod,
        R"doc(Performs Less than or equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} <= \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&le_),
        static_cast<detail::InplaceTensorFn>(&le_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"eq_">(
        mod,
        R"doc(Performs Equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} == \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&eq_),
        static_cast<detail::InplaceTensorFn>(&eq_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"ne_">(
        mod,
        R"doc(Performs Not equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}}\: != \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ne_),
        static_cast<detail::InplaceTensorFn>(&ne_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"ldexp_">(
        mod,
        R"doc(Performs ldexp in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|ldexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&ldexp_),
        static_cast<detail::InplaceTensorFn>(&ldexp_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"logaddexp_">(
        mod,
        R"doc(Performs logaddexp in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|logaddexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&logaddexp_),
        static_cast<detail::InplaceTensorFn>(&logaddexp_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"logaddexp2_">(
        mod,
        R"doc(Performs logaddexp2 in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|logaddexp2|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&logaddexp2_),
        static_cast<detail::InplaceTensorFn>(&logaddexp2_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_inplace_operation<"squared_difference_">(
        mod,
        R"doc(Performs squared_difference in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|squared_difference|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&squared_difference_),
        static_cast<detail::InplaceTensorFn>(&squared_difference_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16)doc");

    detail::bind_inplace_operation_with_fast_approx<"multiply_">(
        mod,
        R"doc(Performs in-place multiplication operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|multiply|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&multiply_),
        static_cast<detail::InplaceFastApproxTensorFn>(&multiply_),
        R"doc(BFLOAT16, FLOAT32, UINT16)doc",
        R"doc(
        When :attr:`fast_and_approximate_mode` is `True` for bfloat16 datatype, the operation uses FPU implementation for better performance.
        When :attr:`fast_and_approximate_mode` is `False` for bfloat16 datatype, the operation uses SFPU with the result rounded to nearest even (RNE).
        The operation is not supported for INT32 inputs since the outputs are returned as FLOAT32.
        )doc");
    detail::bind_inplace_operation_with_fast_approx<"divide_">(
        mod,
        R"doc(Performs in-place division operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|divide|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&divide_),
        static_cast<detail::InplaceFastApproxTensorFn>(&divide_),
        R"doc(BFLOAT16, FLOAT32, UINT16)doc",
        R"doc(
        When :attr:`fast_and_approximate_mode` is `True`, the operation uses FPU+SFPU implementation for better performance.
        When :attr:`fast_and_approximate_mode` is `False` (default), the operation uses SFPU implementation for better accuracy.
        The operation is not supported for INT32 inputs since the outputs are returned as FLOAT32.
        )doc");

    detail::bind_inplace_operation<"rsub_">(
        mod,
        R"doc(Subtracts :attr:`input_a` from :attr:`input_b` in-place and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_b}} - \mathrm{{input\_tensor\_a}})doc",
        static_cast<detail::InplaceScalarFn>(&rsub_),
        static_cast<detail::InplaceTensorFn>(&rsub_),
        R"doc(FLOAT32, BFLOAT16, BFLOAT8_B, INT32, UINT32, UINT16)doc");

    detail::bind_inplace_operation<"bias_gelu_">(
        mod,
        R"doc(Performs bias_gelu in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|bias_gelu|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&bias_gelu_),
        static_cast<detail::InplaceTensorFn>(&bias_gelu_),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_power(
        mod,
        R"doc(When :attr:`exponent` is a Tensor, supported dtypes are: BFLOAT16, FLOAT32. Both input tensors should be of same dtype.)doc");

    detail::bind_where(mod);
}

}  // namespace ttnn::operations::experimental::quasar::binary

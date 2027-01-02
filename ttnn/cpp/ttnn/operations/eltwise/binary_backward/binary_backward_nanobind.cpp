// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_backward_nanobind.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/common/constants.hpp"
#include "ttnn/operations/eltwise/binary_backward/binary_backward.hpp"
#include "ttnn/operations/eltwise/ternary_backward/ternary_backward.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::binary_backward {

namespace {

template <ttnn::unique_string Name, typename Func>
void bind_binary_backward_ops(
    nb::module_& mod,
    Func func,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16",
    const std::string_view note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.

        Returns:
            List of ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT

            {4}
        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        func,
        nb::arg("grad_tensor"),
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

template <ttnn::unique_string Name>
void bind_binary_backward_concat(
    nb::module_& mod,
    const std::string& parameter_name,
    const std::string& parameter_doc,
    int parameter_value,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
        {5}

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.
            {2} (int): {3}. Defaults to `{4}`.


        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_a_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            input_b_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.



        Returns:
            List of ttnn.Tensor: the output tensor.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {6}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        parameter_name,
        parameter_doc,
        parameter_value,
        description,
        supported_dtype);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        &ttnn::concat_bw,
        nb::arg("grad_tensor"),
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::arg(parameter_name.c_str()) = parameter_value,
        nb::kw_only(),
        nb::arg("are_required_outputs") = std::vector<bool>{true, true},
        nb::arg("memory_config") = nb::none(),
        nb::arg("input_a_grad") = nb::none(),
        nb::arg("input_b_grad") = nb::none());
}

template <ttnn::unique_string Name>
void bind_binary_backward_addalpha(
    nb::module_& mod,
    const std::string& parameter_name,
    const std::string& parameter_doc,
    float parameter_value,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
        {5}


        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.
            {2} (float): {3}. Defaults to `{4}`.


        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_a_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            input_b_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.



        Returns:
            List of ttnn.Tensor: the output tensor.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {6}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        parameter_name,
        parameter_doc,
        parameter_value,
        description,
        supported_dtype);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        &ttnn::addalpha_bw,
        nb::arg("grad_tensor"),
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::arg(parameter_name.c_str()) = parameter_value,
        nb::kw_only(),
        nb::arg("are_required_outputs") = std::vector<bool>{true, true},
        nb::arg("memory_config") = nb::none(),
        nb::arg("input_a_grad") = nb::none(),
        nb::arg("input_b_grad") = nb::none());
}

template <ttnn::unique_string Name>
void bind_binary_backward_bias_gelu(
    nb::module_& mod, const std::string_view description, const std::string_view note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}

        Supported call forms:

            - ``ttnn.bias_gelu_bw(grad_tensor, input_tensor_a, input_tensor_b, ...)``
            - ``ttnn.bias_gelu_bw(grad_tensor, input_tensor, bias, ...)``

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the first input tensor for the tensor-bias overload.
            input_tensor_b (ttnn.Tensor): the bias tensor for the tensor-bias overload.
            input_tensor (ttnn.Tensor): the input tensor for the scalar-bias overload.
            bias (float): the scalar bias for the scalar-bias overload.

        Keyword args:
            variant (ttnn.GeluVariant, optional): Selects the GELU implementation. Defaults to `GeluVariant.Accurate`.
                - `Accurate`: piecewise-CDF (BF16) or FP32-erf derivative.
                - `Tanh`: derivative of the FP32 Hendrycks tanh approximation.
                - `FastLut`: not supported because no matching backward kernel is available.
            approximate (string): Legacy approximation mode (`"none"` or `"tanh"`). A separate overload: pass either `variant` or `approximate`, not both; it has no default when used.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the output tensor. Defaults to `None`.

        Returns:
            List of ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B
                 - TILE

            {3}

        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        note);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const ttnn::Tensor&,
                const ttnn::Tensor&,
                const ttnn::Tensor&,
                ttnn::operations::unary::GeluVariant,
                const std::optional<MemoryConfig>&>(&ttnn::bias_gelu_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("variant") = ttnn::operations::unary::GeluVariant::ACCURATE,
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const ttnn::Tensor&,
                const ttnn::Tensor&,
                const ttnn::Tensor&,
                const std::string&,
                const std::optional<MemoryConfig>&>(&ttnn::bias_gelu_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("approximate"),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const ttnn::Tensor&,
                const ttnn::Tensor&,
                float,
                ttnn::operations::unary::GeluVariant,
                const std::optional<MemoryConfig>&>(&ttnn::bias_gelu_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::arg("bias"),
            nb::kw_only(),
            nb::arg("variant") = ttnn::operations::unary::GeluVariant::ACCURATE,
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const ttnn::Tensor&,
                const ttnn::Tensor&,
                float,
                const std::string&,
                const std::optional<MemoryConfig>&>(&ttnn::bias_gelu_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::arg("bias"),
            nb::kw_only(),
            nb::arg("approximate"),
            nb::arg("memory_config") = nb::none()));
}

template <ttnn::unique_string Name>
void bind_binary_backward_sub_alpha(
    nb::module_& mod,
    const std::string& parameter_name,
    const std::string& parameter_doc,
    float parameter_value,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
        {5}

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.
            {2} (float): {3}. Defaults to `{4}`.

        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            other_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {6}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        parameter_name,
        parameter_doc,
        parameter_value,
        description,
        supported_dtype);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        &ttnn::subalpha_bw,
        nb::arg("grad_tensor"),
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::arg(parameter_name.c_str()) = parameter_value,
        nb::kw_only(),
        nb::arg("are_required_outputs") = std::vector<bool>{true, true},
        nb::arg("memory_config") = nb::none(),
        nb::arg("input_grad") = nb::none(),
        nb::arg("other_grad") = nb::none());
}

template <ttnn::unique_string Name>
void bind_binary_backward_rsub(
    nb::module_& mod, const std::string_view description, const std::string_view supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
        {2}

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the input tensor.

        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            other_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        &ttnn::rsub_bw,
        nb::arg("grad_tensor"),
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("are_required_outputs") = std::vector<bool>{true, true},
        nb::arg("memory_config") = nb::none(),
        nb::arg("input_grad") = nb::none(),
        nb::arg("other_grad") = nb::none());
}

template <ttnn::unique_string Name>
void bind_binary_bw_mul(
    nb::module_& mod, const std::string_view description, const std::string_view supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
        {2}

        Args:
            grad_tensor (ComplexTensor or ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ComplexTensor or ttnn.Tensor): the input tensor, passed as `input_tensor` with a tensor `input_tensor_b` and as `input_tensor_a` with a number or a ComplexTensor.
            input_tensor_b (ComplexTensor or ttnn.Tensor or Number): the input tensor, passed as `other_tensor` for a ttnn.Tensor, `scalar` for a number and `input_tensor_b` for a ComplexTensor.

        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            other_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.


        Returns:
            List of ttnn.Tensor: gradients shaped as their respective operands (PyTorch parity).
            Preallocated `input_grad`/`other_grad` must match `input_tensor_a`/`input_tensor_b` shape,
            not `grad_tensor` — differs from the pre-#56601 grad-shape contract on broadcast.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                float,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>>(&ttnn::mul_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::vector<bool>&,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>,
                std::optional<Tensor>>(&ttnn::mul_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::arg("other_tensor"),
            nb::kw_only(),
            nb::arg("are_required_outputs") = std::vector<bool>{true, true},
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none(),
            nb::arg("other_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const ComplexTensor&, const ComplexTensor&, const ComplexTensor&, const MemoryConfig&>(
                &ttnn::mul_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

template <ttnn::unique_string Name>
void bind_binary_bw_add(
    nb::module_& mod,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16",
    const std::string_view note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}
        Supports broadcasting.

        Args:
            grad_tensor (ComplexTensor or ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ComplexTensor or ttnn.Tensor): the input tensor, passed as `input_tensor` with a tensor `input_tensor_b` and as `input_tensor_a` with a number or a ComplexTensor.
            input_tensor_b (ComplexTensor or ttnn.Tensor or Number): the input tensor, passed as `other_tensor` for a ttnn.Tensor, `scalar` for a number and `input_tensor_b` for a ComplexTensor.
            alpha (float): the alpha value, required by the ComplexTensor overload.

        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            other_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT

            {4}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                float,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>>(&ttnn::add_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::vector<bool>&,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>,
                std::optional<Tensor>>(&ttnn::add_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::arg("other_tensor"),
            nb::kw_only(),
            nb::arg("are_required_outputs") = std::vector<bool>{true, true},
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none(),
            nb::arg("other_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const ComplexTensor&,
                const ComplexTensor&,
                const ComplexTensor&,
                float,
                const std::optional<MemoryConfig>&>(&ttnn::add_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::arg("alpha"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

template <ttnn::unique_string Name>
void bind_binary_bw_sub(
    nb::module_& mod,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16",
    const std::string_view note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}
        Supports broadcasting.

        Args:
            grad_tensor (ComplexTensor or ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ComplexTensor or ttnn.Tensor): the input tensor, passed as `input_tensor` with a tensor `input_tensor_b` and as `input_tensor_a` with a number or a ComplexTensor.
            input_tensor_b (ComplexTensor or ttnn.Tensor or Number): the input tensor, passed as `other_tensor` for a ttnn.Tensor, `scalar` for a number and `input_tensor_b` for a ComplexTensor.
            alpha (float): the alpha value, required by the ComplexTensor overload.

        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            other_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT

            {4}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                float,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>>(&ttnn::sub_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::vector<bool>&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                const std::optional<Tensor>&>(&ttnn::sub_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::arg("other_tensor"),
            nb::kw_only(),
            nb::arg("are_required_outputs") = std::vector<bool>{true, true},
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none(),
            nb::arg("other_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const ComplexTensor&,
                const ComplexTensor&,
                const ComplexTensor&,
                float,
                const std::optional<MemoryConfig>&>(&ttnn::sub_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::arg("alpha"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

template <ttnn::unique_string Name>
void bind_binary_bw_div(
    nb::module_& mod,
    const std::string_view description,
    const std::string_view supported_dtype = "BFLOAT16",
    const std::string_view note = "") {
    auto doc = fmt::format(
        R"doc(
        {2}
        Supports broadcasting.

        Args:
            grad_tensor (ComplexTensor or ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ComplexTensor or ttnn.Tensor): the input tensor, passed as `input_tensor` with a tensor `input_tensor_b` and as `input_tensor_a` with a number or a ComplexTensor.
            input_tensor_b (ComplexTensor or ttnn.Tensor or Number): the input tensor, passed as `other_tensor` for a ttnn.Tensor, `scalar` for a number and `input_tensor_b` for a ComplexTensor.

        Keyword args:
            are_required_outputs (List[bool], optional): List of required outputs. Defaults to `[True, True]`.
            rounding_mode (string, optional): Rounding mode. Defaults to `None`.
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.
            input_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_a`. Defaults to `None`.
            other_grad (ttnn.Tensor, optional): Preallocated output tensor for gradient of `input_tensor_b`. Defaults to `None`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {3}
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT

            {4}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        supported_dtype,
        note);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                float,
                const std::optional<std::string>&,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>>(&ttnn::div_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::arg("rounding_mode") = nb::none(),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::optional<std::string>&,
                const std::vector<bool>&,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>,
                std::optional<Tensor>>(&ttnn::div_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::arg("other_tensor"),
            nb::kw_only(),
            nb::arg("rounding_mode") = nb::none(),
            nb::arg("are_required_outputs") = std::vector<bool>{true, true},
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_grad") = nb::none(),
            nb::arg("other_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const ComplexTensor&, const ComplexTensor&, const ComplexTensor&, const MemoryConfig&>(
                &ttnn::div_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

void bind_binary_backward_assign(nb::module_& mod) {
    ttnn::bind_function<"assign_bw">(
        mod,
        R"doc(Returns the gradient of assign operation.)doc",
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, const std::optional<MemoryConfig>&, std::optional<Tensor>>(
                &ttnn::assign_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_a_grad") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::vector<bool>&,
                const std::optional<MemoryConfig>&,
                std::optional<Tensor>,
                std::optional<Tensor>>(&ttnn::assign_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("are_required_outputs") = std::vector<bool>{true, true},
            nb::arg("memory_config") = nb::none(),
            nb::arg("input_a_grad") = nb::none(),
            nb::arg("input_b_grad") = nb::none()));
}

}  // namespace

void py_module(nb::module_& module) {
    bind_binary_bw_mul<"mul_bw">(
        module,
        R"doc(Performs backward operations for multiply on :attr:`input_tensor_a`, :attr:`input_tensor_b`, with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    bind_binary_bw_add<"add_bw">(
        module,
        R"doc(Performs backward operations for add of :attr:`input_tensor_a` and :attr:`input_tensor_b` or :attr:`scalar` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc",
        R"doc(Sharding is not supported if both inputs are tensors.)doc");

    bind_binary_bw_sub<"sub_bw">(
        module,
        R"doc(Performs backward operations for subtract of :attr:`input_tensor_a` and :attr:`input_tensor_b` or :attr:`scalar` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    bind_binary_bw_div<"div_bw">(
        module,
        R"doc(Performs backward operations for divide on :attr:`input_tensor`, :attr:`alpha` or :attr:`input_tensor_a`, :attr:`input_tensor_b`, :attr:`rounding_mode`,  with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    ttnn::bind_function<"remainder_bw">(
        module,
        R"doc(
        Performs backward operations for remainder of :attr:`input_tensor_a`, :attr:`scalar` or :attr:`input_tensor_b` with given :attr:`grad_tensor`.

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the divisor tensor (tensor overload).
            scalar (float): the divisor (scalar overload, passed instead of input_tensor_b).

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.

        Returns:
            List of ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, const Tensor&, const std::optional<MemoryConfig>&>(
                &ttnn::remainder_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, float, const std::optional<MemoryConfig>&>(
                &ttnn::remainder_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));

    ttnn::bind_function<"fmod_bw">(
        module,
        R"doc(
        Performs backward operations for fmod of :attr:`input_tensor_a`, :attr:`scalar` or :attr:`input_tensor_b` with given :attr:`grad_tensor`.

        Args:
            grad_tensor (ttnn.Tensor): the input gradient tensor.
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor): the divisor tensor (tensor overload).
            scalar (float): the divisor (scalar overload, passed instead of input_tensor_b).

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): Memory configuration for the operation. Defaults to `None`.

        Returns:
            List of ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16
                 - TILE, ROW_MAJOR

            bfloat8_b/bfloat4_b is only supported on TILE_LAYOUT
        )doc",
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, const Tensor&, const std::optional<MemoryConfig>&>(
                &ttnn::fmod_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, float, const std::optional<MemoryConfig>&>(&ttnn::fmod_bw),
            nb::arg("grad_tensor"),
            nb::arg("input_tensor_a"),
            nb::arg("scalar"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));

    bind_binary_backward_assign(module);

    bind_binary_backward_ops<"atan2_bw">(
        module,
        &ttnn::atan2_bw,
        R"doc(Performs backward operations for atan2 of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16)doc");

    bind_binary_backward_sub_alpha<"subalpha_bw">(
        module,
        "alpha",
        "Alpha value",
        1.0f,
        R"doc(Performs backward operations for subalpha of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    bind_binary_backward_addalpha<"addalpha_bw">(
        module,
        "alpha",
        "Alpha value",
        1.0f,
        R"doc(Performs backward operations for addalpha on :attr:`input_tensor_b` , :attr:`input_tensor_a` and :attr:`alpha` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    bind_binary_backward_ops<"xlogy_bw">(
        module,
        &ttnn::xlogy_bw,
        R"doc(Performs backward operations for xlogy of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc",
        R"doc(For more details about BFLOAT8_B, refer to the `BFLOAT8_B limitations <../tensor.html#limitation-of-bfloat8-b>`_.)doc");

    bind_binary_backward_ops<"hypot_bw">(
        module,
        &ttnn::hypot_bw,
        R"doc(Performs backward operations for hypot of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16)doc",
        R"doc(Performance of the PCC may degrade when using BFLOAT8_B. For more details, refer to the `BFLOAT8_B limitations <../tensor.html#limitation-of-bfloat8-b>`_.)doc");

    bind_binary_backward_ops<"ldexp_bw">(
        module,
        &ttnn::ldexp_bw,
        R"doc(Performs backward operations for ldexp of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16)doc",
        R"doc(Recommended input range : [-80, 80]. Performance of the PCC may degrade if the input falls outside this range.)doc");

    bind_binary_backward_ops<"logaddexp_bw">(
        module,
        &ttnn::logaddexp_bw,
        R"doc(Performs backward operations for logaddexp of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16)doc",
        R"doc(For more details about BFLOAT8_B, refer to the `BFLOAT8_B limitations <../tensor.html#limitation-of-bfloat8-b>`_.)doc");

    bind_binary_backward_ops<"logaddexp2_bw">(
        module,
        &ttnn::logaddexp2_bw,
        R"doc(Performs backward operations for logaddexp2 of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16)doc",
        R"doc(For more details about BFLOAT8_B, refer to the `BFLOAT8_B limitations <../tensor.html#limitation-of-bfloat8-b>`_.)doc");

    bind_binary_backward_ops<"squared_difference_bw">(
        module,
        &ttnn::squared_difference_bw,
        R"doc(Performs backward operations for squared_difference of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    bind_binary_backward_concat<"concat_bw">(
        module,
        "dim",
        "Dimension to concatenate",
        0,
        R"doc(Performs backward operations for concat on :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc",
        R"doc(BFLOAT16)doc");

    bind_binary_backward_rsub<"rsub_bw">(
        module,
        R"doc(Performs backward operations for subtraction of :attr:`input_tensor_a` from :attr:`input_tensor_b` with given :attr:`grad_tensor` (reversed order of subtraction operator).)doc",
        R"doc(BFLOAT16, BFLOAT8_B)doc");

    bind_binary_backward_ops<"min_bw">(
        module,
        &ttnn::min_bw,
        R"doc(Performs backward operations for minimum of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc");

    bind_binary_backward_ops<"max_bw">(
        module,
        &ttnn::max_bw,
        R"doc(Performs backward operations for maximum of :attr:`input_tensor_a` and :attr:`input_tensor_b` with given :attr:`grad_tensor`.)doc");

    bind_binary_backward_bias_gelu<"bias_gelu_bw">(
        module,
        R"doc(Performs backward operations for bias GELU on :attr:`input_tensor_a` and :attr:`input_tensor_b` or :attr:`input_tensor` and :attr:`bias`, with given :attr:`grad_tensor` and :attr:`variant`.)doc",
        R"doc(For more details about BFLOAT8_B, refer to the `BFLOAT8_B limitations <../tensor.html#limitation-of-bfloat8-b>`_.)doc");
}

}  // namespace ttnn::operations::binary_backward

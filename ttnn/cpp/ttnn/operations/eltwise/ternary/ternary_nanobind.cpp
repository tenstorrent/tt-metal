// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ternary_nanobind.hpp"

#include <string>
#include <optional>
#include <variant>

#include <fmt/format.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/eltwise/ternary/ternary_composite_op.hpp"
#include "ttnn/operations/eltwise/ternary/ternary.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::ternary {

namespace {

void bind_ternary_where(nb::module_& mod, const std::string& description) {
    auto doc = fmt::format(
        R"doc(
            {2}

        Args:
            predicate (ttnn.Tensor): the predicate tensor must contain only 0's or 1's.
            true_value (ttnn.Tensor or Number): The value selected if the corresponding element in predicate is 1.
            false_value (ttnn.Tensor or Number): The value selected if the corresponding element in predicate is 0.


        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295])
                 - TILE

            bfloat8_b/bfloat4_b supports only on TILE_LAYOUT

            On Quasar the tensors can also be MX (one of ``ttnn.MX_DTYPES``, one MX dtype per call, optionally
            mixed with BFLOAT16), with equal shapes or a broadcast over the outer dims only.
            A where with exactly one scalar value does not take MX tensors.
        )doc",
        "where",
        "ttnn.where",
        description);

    ttnn::bind_function<"where">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            // using static cast to disambiguate the template `where` and
            // `where` with the fixed argument types.
            static_cast<Tensor (*)(
                const Tensor&,
                const TensorScalarVariant&,
                const TensorScalarVariant&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                const std::optional<CoreRangeSet>&)>(&ttnn::where),
            nb::arg("predicate"),
            nb::arg("true_value"),
            nb::arg("false_value"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none()),
        ttnn::overload_t(
            &ttnn::where<int32_t>,
            nb::arg("predicate"),
            nb::arg("true_value"),
            nb::arg("false_value"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none()),
        ttnn::overload_t(
            &ttnn::where<uint32_t>,
            nb::arg("predicate"),
            nb::arg("true_value"),
            nb::arg("false_value"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none()));
}

void bind_ternary_lerp(nb::module_& mod, const std::string& description) {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            \mathrm{{output\_tensor}} = \verb|{0}|(\mathrm{{input, end, weight}})

        Args:
            input  (ttnn.Tensor): the input tensor with the starting points.
            end    (ttnn.Tensor): the tensor with the ending points.
            weight (ttnn.Tensor or float): the weight for the interpolation formula.


        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            fast_interpolate (bool, optional): the caller guarantees every weight is in [0, 1]. This is not
                checked, and the result is undefined for a weight outside [0, 1]. On Blackhole it selects a
                faster kernel, (input - weight * input) + weight * end: no intermediate overflows, weight 0
                returns input and weight 1 returns end bit-exact. Other architectures, and the composite
                fallback (INT32, an unsupported broadcast, or block float inputs with a sub-tile broadcast),
                ignore it with a warning and compute the default result. Defaults to `False`.


        Note:
            Supported dtypes and layouts:

            .. list-table::
                :header-rows: 1

                * - Dtypes
                  - Layouts
                * - BFLOAT16, BFLOAT8_B, FLOAT32
                  - TILE

            bfloat8_b/bfloat4_b supports only on TILE_LAYOUT

            end, weight tensors should have same dtype as input

            On Quasar the tensors can also be MX (one of ``ttnn.MX_DTYPES``, one MX dtype per call, optionally
            mixed with BFLOAT16), with equal shapes or a broadcast over the outer dims only.

            output_tensor dtype must match input dtype, or be FLOAT32 when inputs are BFLOAT16, or be BFLOAT16 when inputs are FLOAT32
        )doc",
        "lerp",
        "ttnn.lerp",
        description);

    ttnn::bind_function<"lerp">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                bool>(&ttnn::lerp),
            nb::arg("input"),
            nb::arg("end"),
            nb::arg("weight"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("fast_interpolate") = false),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                float,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                bool>(&ttnn::lerp),
            nb::arg("input"),
            nb::arg("end"),
            nb::arg("weight"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("fast_interpolate") = false));
}

void bind_ternary_addcmul(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    const std::string& supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
            {2}

        .. math::
            {3}

        Args:
            input_a (ttnn.Tensor): the first input tensor.
            input_b (ttnn.Tensor): the second input tensor.
            input_c (ttnn.Tensor): the third input tensor.

        Keyword Args:
            value (float, optional): scalar value used in the operation. Defaults to 1.0.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - {4}
                 - TILE

            Only TTT (tensor-tensor-tensor) variant is supported.

            On Quasar the tensors can also be MX (one of ``ttnn.MX_DTYPES``, one MX dtype per call, optionally
            mixed with BFLOAT16), with equal shapes or a broadcast over the outer dims only.
        )doc",
        "addcmul",
        "ttnn.addcmul",
        description,
        math,
        supported_dtype);

    ttnn::bind_function<"addcmul">(
        mod,
        doc.c_str(),
        &ttnn::addcmul,
        nb::arg("input_a"),
        nb::arg("input_b"),
        nb::arg("input_c"),
        nb::kw_only(),
        nb::arg("value") = 1.0f,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

void bind_ternary_addcdiv(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    const std::string& supported_dtype = "BFLOAT16") {
    auto doc = fmt::format(
        R"doc(
            {2}

        .. math::
            {3}

        Args:
            input_a (ttnn.Tensor): the first input tensor.
            input_b (ttnn.Tensor): the second input tensor.
            input_c (ttnn.Tensor): the third input tensor.

        Keyword Args:
            value (float, optional): scalar value used in the operation. Defaults to 1.0.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - FLOAT32, BFLOAT16, BFLOAT8_B
                 - TILE

            Only TTT (tensor-tensor-tensor) variant is supported.

            On Quasar the tensors can also be MX (one of ``ttnn.MX_DTYPES``, one MX dtype per call, optionally
            mixed with BFLOAT16), with equal shapes or a broadcast over the outer dims only.
        )doc",
        "addcdiv",
        "ttnn.addcdiv",
        description,
        math,
        supported_dtype);

    ttnn::bind_function<"addcdiv">(
        mod,
        doc.c_str(),
        &ttnn::addcdiv,
        nb::arg("input_a"),
        nb::arg("input_b"),
        nb::arg("input_c"),
        nb::kw_only(),
        nb::arg("value") = 1.0f,
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

void bind_ternary_mac(nb::module_& mod, const std::string& description) {
    auto doc = fmt::format(
        R"doc(
            {2}

        Supported call signatures (all return ``a * b + c``):

        .. code-block:: python

            # TTT — all tensors
            ttnn.mac(a, b, c, *, memory_config=None, output_tensor=None, sub_core_grids=None)
            # TTS — a * b + scalar
            ttnn.mac(a, b, value, *, memory_config=None)
            # TST — a * scalar + c
            ttnn.mac(a, value, c, *, memory_config=None)
            # TSS — a * scalar1 + scalar2
            ttnn.mac(a, value1, value2, *, memory_config=None)

        Args:
            input_tensor_a (ttnn.Tensor): the first input tensor (always a tensor).
            input_tensor_b (ttnn.Tensor or float): the second input — tensor (TTT/TTS) or scalar (TST/TSS).
            input_tensor_c (ttnn.Tensor or float): the third input — tensor (TTT/TST) or scalar (TTS/TSS).

        Keyword Args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor to write into. TTT only. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): restrict execution to this set of cores. TTT only. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, BFLOAT8_B, FLOAT32
                 - TILE

            bfloat8_b/bfloat4_b supports only on TILE_LAYOUT.

            ``output_tensor`` and ``sub_core_grids`` are only supported on the TTT native LLK path.

            On Quasar the tensors can also be MX (one of ``ttnn.MX_DTYPES``, one MX dtype per call, optionally
            mixed with BFLOAT16), with equal shapes or a broadcast over the outer dims only.
        )doc",
        "mac",
        "ttnn.mac",
        description);

    ttnn::bind_function<"mac">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<
                const Tensor&,
                const Tensor&,
                const Tensor&,
                const std::optional<MemoryConfig>&,
                const std::optional<Tensor>&,
                const std::optional<CoreRangeSet>&>(&ttnn::mac),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::arg("input_tensor_c"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("sub_core_grids") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, const Tensor&, float, const std::optional<MemoryConfig>&>(&ttnn::mac),
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::arg("value"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, float, const Tensor&, const std::optional<MemoryConfig>&>(&ttnn::mac),
            nb::arg("input_tensor_a"),
            nb::arg("value"),
            nb::arg("input_tensor_c"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, float, float, const std::optional<MemoryConfig>&>(&ttnn::mac),
            nb::arg("input_tensor_a"),
            nb::arg("value1"),
            nb::arg("value2"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none()));
}

void bind_ternary_snake_beta(nb::module_& mod, const std::string& description) {
    auto doc = std::string(R"doc(
Computes the SnakeBeta activation element-wise on :attr:`input_tensor`:

.. math::

    \text{output}_i = \text{input}_i + \frac{\sin^2(\text{alpha}_i \cdot \text{input}_i)}{\text{beta}_i}

This is the BigVGAN-style Snake activation with separate learnable ``alpha`` and ``beta`` parameters.

Args:
    input_tensor (ttnn.Tensor): the input tensor. Must be rank >= 2 and in TILE layout.
    alpha (ttnn.Tensor): the frequency parameter tensor. Broadcastable on the last dimension.
    beta (ttnn.Tensor): the denominator parameter tensor. Same shape as ``alpha``.
        Caller is responsible for ensuring ``beta != 0`` (no internal epsilon).

Keyword Args:
    memory_config (ttnn.MemoryConfig, optional): memory configuration for the output. Defaults to ``None``.
    output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to ``None``.

Note:
    - ``alpha``, ``beta``, and ``input_tensor`` must all be TILE layout and share the same dtype (BFLOAT16 or FLOAT32).
    - ``alpha.shape == beta.shape``; both may only have non-1 size on the last dimension, which must equal ``input_tensor.shape[-1]``.

Example:
    >>> input_tensor = ttnn.from_torch(torch.ones(1, 1, 48, 48, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    >>> alpha = ttnn.from_torch(torch.ones(48, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    >>> beta = ttnn.from_torch(torch.ones(48, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    >>> output = ttnn.snake_beta(input_tensor, alpha, beta)
)doc") + description;

    ttnn::bind_function<"snake_beta">(
        mod,
        doc.c_str(),
        &ttnn::snake_beta,
        nb::arg("input_tensor"),
        nb::arg("alpha"),
        nb::arg("beta"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());
}

}  // namespace

void py_module(nb::module_& mod) {
    // new imported
    bind_ternary_addcmul(
        mod,
        R"doc(Multiplies :attr:`input_tensor_b` by a scalar, multiplies the result
            element-wise by :attr:`input_tensor_c`, and adds it to
            :attr:`input_tensor_a`.
            Returns a tensor with the same layout as :attr:`input_tensor_a`.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i + (value * \mathrm{input\_tensor\_b}_i * \mathrm{input\_tensor\_c}_i))doc",
        "FLOAT32, BFLOAT16, BFLOAT8_B, INT32, UINT32");

    bind_ternary_addcdiv(
        mod,
        R"doc(Multiplies :attr:`input_tensor_b` by a scalar, divides the result
            element-wise by :attr:`input_tensor_c`, and adds it to
            :attr:`input_tensor_a`.
            Returns a tensor with the same layout as :attr:`input_tensor_a`.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i + \frac{(value * \mathrm{input\_tensor\_b}_i)}{\mathrm{input\_tensor\_c}_i})doc",
        "FLOAT32, BFLOAT16, BFLOAT8_B");
    bind_ternary_where(
        mod,
        R"doc(Selects elements from :attr:`true_value` or :attr:`false_value` depending on the corresponding value in :attr:`predicate`. For each element, if the corresponding entry in :attr:`predicate` is 1, the output element is taken from :attr:`true_value`; otherwise, it is taken from :attr:`false_value`.)doc");

    bind_ternary_lerp(
        mod,
        R"doc(Computes Lerp on :attr:`input`, :attr:`end` and :attr:`weight` and returns the tensor with the same layout as :attr:`input`)doc");

    bind_ternary_mac(
        mod,
        R"doc(Computes Mac on :attr:`input_tensor_a`, :attr:`input_tensor_b` and :attr:`input_tensor_c` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc");

    bind_ternary_snake_beta(
        mod,
        R"doc(Computes the SnakeBeta activation `y = x + sin^2(alpha * x) / beta` element-wise on :attr:`input_tensor` with broadcastable per-channel :attr:`alpha` and :attr:`beta`, and returns a tensor with the same layout as :attr:`input_tensor`.)doc");
}

}  // namespace ttnn::operations::ternary

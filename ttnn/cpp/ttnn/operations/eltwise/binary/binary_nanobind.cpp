// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_nanobind.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>

#include <array>
#include <string>
#include <optional>
#include <type_traits>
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
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/binary/binary_composite.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::binary {

namespace unary = operations::unary;

namespace detail {

Tensor hypot_composite_wrapper(const Tensor& a, const Tensor& b, const std::optional<MemoryConfig>& m) {
    return ttnn::hypot(a, b, m, std::nullopt);
}

// Common broadcasting and performance documentation for binary operations
constexpr auto BINARY_BROADCAST_DOC = R"doc(
        Binary elementwise operations, C=op(A,B), support input tensors A and B in tile and row major layouts (unless dtype requires specific layout, e.g. BFLOAT8_B or BFLOAT4_B), in interleaved or sharded format (height, width or block sharded), in DRAM or L1. A and B are independent, and can have different tensor specs, with restrictions as in notes below.

        Broadcast of A and B operands is supported up to dimension 5 (DNCHW). Any dimensions of size 1 in either A or B will be expanded to match the other input, and data will be duplicated along that dimension. For example, if the shape of A is [2,1,1,32] and B is [1,16,8,1], the output shape will be [2,16,8,32]. The size of dimensions higher than 5 must match between A and B.

        The output C supports the same layouts and formats as A and B, under the same dtype restriction. For operations that return a new tensor, the layout and memory configuration of C are independent of A and B. The memory configuration can be set with memory_config, and the full tensor spec with output_tensor where the operation takes one; if neither is given, the operation will attempt a best decision at an appropriate tensor spec. The dimensions of C, or of output_tensor if given, must match the broadcast-matched size of A and B. By default, C takes the dtype of A unless an operation-specific rule applies: comparison ops return a boolean mask, and a mixed float pair follows A rather than the wider dtype. There is no boolean dtype, so the mask is carried as 1 for true and 0 for false in the output dtype. Where supported, the output dtype can be overridden by the dtype argument or output_tensor. In-place operations write into A, so C is A and keeps its layout, memory configuration and dtype.

        Performance considerations:
        Elementwise operations operate natively in tile format, tiled tensors are preferred as an input, and row-major tensors are tilized and untilized during the operation.
        L1 sharded layout is preferred, with no broadcast and matching tensor specs for A, B and C.
)doc";

constexpr auto kArithmeticFpuDtypes =
    "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295]), UINT16 (range: [0, 65535])";
constexpr auto kRelationalDtypes =
    "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295]), UINT16 (range: [0, 65535]), "
    "UINT8 "
    "(cast to UINT16)";
constexpr auto kAddSubtractDtypes =
    "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295]), UINT16 (range: [0, 65535]), "
    "UINT8 (range: [0, 255]), INT8 (range: [-128, 127])";
constexpr auto kMultiplyDtypes =
    "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295]), UINT16 (range: [0, 65535]), "
    "UINT8 (range: [0, 255]), INT8 (range: [-128, 127])";
constexpr auto kFloatAndInt32Dtypes = "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32";
constexpr auto kFloatAndInt32UInt32Dtypes =
    "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, INT32, UINT32 (range: [0, 4294967295])";
constexpr auto kFloatOnlyDtypes = "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32";
// NEXTAFTER steps one ULP of the destination format, which a block-float tile packed against a
// shared exponent cannot represent: the step rounds away and the op returns its input.
constexpr auto kUlpStepFloatDtypes = "BFLOAT16, FLOAT32";
constexpr auto kBitwiseShiftDtypes = "INT32, UINT16 (range: [0, 65535]), UINT32 (range: [0, 4294967295])";
constexpr auto kLogicalRightShiftDtypes = "INT32, UINT32 (range: [0, 4294967295])";
constexpr auto kMultiplyInplaceDtypes =
    "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32, UINT16 (range: [0, 65535]), UINT32 (range: [0, 4294967295]), "
    "UINT8 (range: [0, 255]), INT8 (range: [-128, 127])";
// DIV policy is float_and_int32 (no UINT16); INT32 is omitted because in-place output keeps the
// input dtype and INT32 division yields FLOAT32, so only the float-family dtypes are writable in place.
constexpr auto kDivideInplaceDtypes = "BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32";

constexpr auto kMixedFloatFamilyFootnote =
    R"doc(Operands may mix float-family dtypes (BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32); all other dtype pairs must match.)doc";
constexpr auto kAddSubtractDtypeFootnote =
    R"doc(Operands may mix float-family dtypes (BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32); all other dtype pairs must match.

            UINT8 and INT8 results are returned in the input dtype and wrap modulo 256 on overflow. A scalar operand must be an integer within the dtype's range. Output activations run on the wrapped result and must end in an integer dtype. A cast among them is accepted only to the input dtype, or through FLOAT32 or BFLOAT16 and back to INT32 with only casts in between. Input activations are not supported for these dtypes.)doc";
constexpr auto kSameDtypeRequiredFootnote = R"doc(Operands must have the same dtype.)doc";
constexpr auto kBitwiseScalarFootnote = R"doc(Operands must have the same dtype.

            The scalar :attr:`input_b` must be representable in the input dtype: [-2147483648, 2147483647] for INT32, [0, 4294967295] for UINT32, and [0, 65535] for UINT16.)doc";
constexpr auto kInt32FloatScalarPromotionNote =
    R"doc(An INT32 tensor with a floating-point scalar is promoted to FLOAT32 before computation, including integral-valued floats such as `2.0`. The default output dtype is FLOAT32. Use an integer scalar (for example, `2` instead of `2.0`) to retain integer-scalar semantics.)doc";
constexpr auto kIscloseMixedDtypeFootnote = R"doc(The only allowed mixed-dtype pair is FLOAT32 with BFLOAT16.)doc";
constexpr auto kRelationalDtypeFootnote =
    R"doc(Operands may mix float-family dtypes (BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32); all other dtype pairs must match.

            UINT8 inputs are cast to UINT16 before device execution and the output follows that dtype. The in-place comparison ops do not cast, so they keep A's dtype.)doc";
constexpr auto kMulDtypeFootnote =
    R"doc(Operands may mix float-family dtypes (BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32); all other dtype pairs must match.

            When one operand is float-family and the other is INT32 or UINT32 (range: [0, 4294967295]), the integer operand is automatically typecast to the float operand's dtype before device execution; output dtype follows the promoted float dtype.

            UINT8 and INT8 results are returned in the input dtype and wrap modulo 256 on overflow. A scalar operand must be an integer within the dtype's range. Output activations run on the wrapped result and must end in an integer dtype. A cast among them is accepted only to the input dtype, or through FLOAT32 or BFLOAT16 and back to INT32 with only casts in between. Input activations are not supported for these dtypes.)doc";
constexpr auto kDivideDtypeFootnote =
    R"doc(Operands may mix float-family dtypes (BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32); all other dtype pairs must match.

            UINT32 (range: [0, 4294967295]) is not a natively supported operand dtype. When one operand is float-family and the other is INT32 or UINT32, the integer operand is automatically typecast to the float operand's dtype before device execution; output dtype follows the promoted float dtype.)doc";
constexpr auto kAdditiveFastApproxPostNote =
    R"doc(When :attr:`fast_and_approximate_mode` is `True` (default) for bfloat16 datatype, the operation uses the FPU implementation for better performance, with a max error of 1 ULP.
        When :attr:`fast_and_approximate_mode` is `False` for bfloat16 datatype, the operation uses the SFPU with the result rounded to nearest even (RNE), which matches the golden exactly at a slight perf cost.
        `False` is only accepted when the output dtype is BFLOAT16, since the accurate path exists to round the bfloat16 result; requesting it for any other output dtype raises an error. Leave the flag unset (or pass `True`) for those.)doc";
constexpr auto kMultiplyFastApproxPostNote =
    R"doc(When :attr:`fast_and_approximate_mode` is `True` for bfloat16 datatype, the operation uses FPU implementation for better performance.
        When :attr:`fast_and_approximate_mode` is `False` for bfloat16 datatype, the operation uses SFPU with the result rounded to nearest even (RNE).)doc";
constexpr auto kBiasGeluFastApproxPostNote =
    R"doc(When :attr:`fast_and_approximate_mode` is `True`, the gelu is computed with the fast lookup-table approximation.
        When it is `False` (default), the accurate gelu is used, matching the default of :attr:`ttnn.gelu`.)doc";
constexpr auto kDivideFastApproxPostNote =
    R"doc(When :attr:`fast_and_approximate_mode` is `True`, operation assumes that :attr:`input_tensor_b` is not zero.
        When :attr:`fast_and_approximate_mode` is `False` (default), operation properly handles division by zero.
        When the inputs are INT32, the outputs are FLOAT32 and output datatype conversion is not supported.)doc";
constexpr auto kDivFastApproxPostNote =
    R"doc(With INT32 tensor operands or an INT32 tensor and an integer scalar, rounding_mode `None` produces a FLOAT32 output and output datatype conversion is not supported, while `floor` and `trunc` produce an INT32 output.
        For these INT32 operands with rounding_mode `floor` or `trunc`, division by zero is undefined and INT32_MIN / -1 wraps to INT32_MIN, regardless of :attr:`fast_and_approximate_mode`.
        For floating-point division (including promoted INT32 inputs), when :attr:`fast_and_approximate_mode` is `True`, operation assumes that :attr:`input_tensor_b` is not zero for fast approximation.
        When :attr:`fast_and_approximate_mode` is `False` (default), floating-point division properly handles division by zero (accurate mode).)doc";
constexpr auto kMultiplyInplaceFastApproxPostNote =
    R"doc(When :attr:`fast_and_approximate_mode` is `True` for bfloat16 datatype, the operation uses FPU implementation for better performance.
        When :attr:`fast_and_approximate_mode` is `False` for bfloat16 datatype, the operation uses SFPU with the result rounded to nearest even (RNE).
        The operation is not supported for INT32 inputs since the outputs are returned as FLOAT32.)doc";
constexpr auto kDivideInplaceFastApproxPostNote =
    R"doc(When :attr:`fast_and_approximate_mode` is `True`, the operation uses FPU+SFPU implementation for better performance.
        When :attr:`fast_and_approximate_mode` is `False` (default), the operation uses SFPU implementation for better accuracy.
        The operation is not supported for INT32 inputs since the outputs are returned as FLOAT32.)doc";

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
using BitwiseUInt32ScalarFn = Tensor (*)(
    const Tensor&,
    uint32_t,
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
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<bool>&);
using BinaryUnaryTensorFn = Tensor (*)(
    const Tensor&,
    const Tensor&,
    const std::optional<const DataType>&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    ttsl::Span<const unary::EltwiseUnaryWithParam>,
    const std::optional<bool>&);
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
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Defaults to `[]`.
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

    ttnn::bind_function<Name>(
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
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Defaults to `[]`.
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to `None`.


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

    ttnn::bind_function<Name>(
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
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Defaults to `[]`.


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

    ttnn::bind_function<Name>(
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
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `input_b` when it is a number.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Ignored when input_b is a scalar. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Ignored when input_b is a scalar. Defaults to `[]`.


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
    ttnn::bind_function<Name>(mod, doc.c_str(), scalar_overload, tensor_overload);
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
    const std::string& note = " ",
    const std::string& post_note = " ",
    bool fast_approx_default = false) {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `input_b` when it is a number.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Ignored when input_b is a scalar. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Ignored when input_b is a scalar. Defaults to `[]`.
            fast_and_approximate_mode (bool, optional): Use the fast and approximate mode. Defaults to `{9}`.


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

        {8}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        info,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC,
        post_note,
        fast_approx_default ? "True" : "False");

    ttnn::bind_function<Name>(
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
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("fast_and_approximate_mode") = fast_approx_default),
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
            nb::arg("fast_and_approximate_mode") = fast_approx_default));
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

    ttnn::bind_function<Name>(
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

template <
    ttnn::unique_string Name,
    typename TensorScalarFn,
    typename TensorTensorFn,
    typename TensorUInt32ScalarFn = std::nullptr_t>
void bind_bitwise_binary_ops_operation(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    const std::string& info = ". ",
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ",
    TensorUInt32ScalarFn tensor_uint32_scalar_fn = nullptr) {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Integer): the input tensor, passed as `input_b` when it is a number.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Defaults to `[]`.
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

    auto scalar_overload = [](auto fn) {
        return ttnn::overload_t(
            fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_b"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none());
    };
    auto tensor_overload = ttnn::overload_t(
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
        nb::arg("sub_device_id") = nb::none());

    // The uint32 overload must follow the int32 one so negative and small scalars keep the int32 path.
    if constexpr (std::is_same_v<TensorUInt32ScalarFn, std::nullptr_t>) {
        ttnn::bind_function<Name>(mod, doc.c_str(), scalar_overload(tensor_scalar_fn), tensor_overload);
    } else {
        ttnn::bind_function<Name>(
            mod,
            doc.c_str(),
            scalar_overload(tensor_scalar_fn),
            scalar_overload(tensor_uint32_scalar_fn),
            tensor_overload);
    }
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

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none());
}

template <ttnn::unique_string Name, typename Fn>
void bind_situ_glu(nb::module_& mod, const std::string& description, const std::string& math, Fn fn) {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            gate (ttnn.Tensor): the gate input tensor.
            up (ttnn.Tensor): the up input tensor.
            beta1 (float): the softcap beta applied to the gate half. Must be non-zero.
            beta2 (float): the softcap beta applied to the up half. Must be non-zero.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): the cores every composed step runs on. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub-device whose worker cores to run on, as an alternative to
                spelling them out in :attr:`sub_core_grids`. Mutually exclusive with it. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, BFLOAT8_B
                 - TILE

            Implemented for Blackhole only.

            Restricting the cores forces the intermediates to the output's memory space, because the
            L1 placement this picks on a full grid is unsafe next to a concurrently running op. For
            the same reason a core restriction rejects an interleaved-L1 output, whether asked for
            through :attr:`memory_config` or inherited from an interleaved-L1 :attr:`input_tensor_a`:
            such a buffer takes L1 on the cores restricted away. Sharded L1 is accepted -- its shard
            spec confines it.
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        fn,
        nb::arg("gate"),
        nb::arg("up"),
        nb::arg("beta1"),
        nb::arg("beta2"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("sub_device_id") = nb::none());
}

template <ttnn::unique_string Name, typename Fn>
void bind_clamped_silu_glu(nb::module_& mod, const std::string& description, const std::string& math, Fn fn) {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            gate (ttnn.Tensor): the gate input tensor.
            up (ttnn.Tensor): the up input tensor.
            limit (float): the clamp limit. Bounds the gate half from above only and the up half at
                both ends. Must be positive.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): the cores to run on. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub-device whose worker cores to run on, as an alternative to
                spelling them out in :attr:`sub_core_grids`. Mutually exclusive with it. Defaults to `None`.

        Returns:
            ttnn.Tensor: the output tensor.

        Note:
            Supported dtypes and layouts:

            .. list-table::
               :header-rows: 1

               * - Dtypes
                 - Layouts
               * - BFLOAT16, BFLOAT8_B
                 - TILE

            Runs as a single multiply with no intermediates, so any output memory config is
            accepted alongside a core restriction. An interleaved-L1 output still spans every
            bank: :attr:`sub_core_grids` scopes the compute, not that allocation.
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math);

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        fn,
        nb::arg("gate"),
        nb::arg("up"),
        nb::arg("limit"),
        nb::kw_only(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("sub_device_id") = nb::none());
}

template <ttnn::unique_string Name, typename Fn>
void bind_binary_composite_with_rtol_atol(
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
               * - {5}
                 - TILE, ROW_MAJOR

            If the input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.

            {6}
        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        BINARY_BROADCAST_DOC,
        supported_dtype,
        note);

    ttnn::bind_function<Name>(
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
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `value` when it is a number.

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

    ttnn::bind_function<Name>(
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

    ttnn::bind_function<Name>(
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

template <ttnn::unique_string Name, typename TensorTensorFn, typename TensorScalarFn, typename ScalarTensorFn>
void bind_div(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorTensorFn tensor_tensor_fn,
    TensorScalarFn tensor_scalar_fn,
    ScalarTensorFn scalar_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ",
    const std::string& post_note = " ") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor or Number): the input tensor, or the numerator when a Number.
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `value` when it is a number. At least one of the two operands must be a tensor; there is no scalar-scalar overload.

        Keyword args:
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            fast_and_approximate_mode (bool, optional): `true` if input_tensor_b is non-zero for fast approximation, else `false` for accurate division (Only if the input tensor is not ComplexTensor). Defaults to `false`.
            rounding_mode (string, optional): can be `None`, `floor` and `trunc` (only if the input tensor is not ComplexTensor). Defaults to `None`.
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.
            input_tensor_a_activations (List[str], optional): list of activation functions to apply to input_a before the operation. A Number in that position takes this list. Defaults to `None`.
            input_tensor_b_activations (List[str], optional): list of activation functions to apply to input_b before the operation. Defaults to `None`.
            dtype (ttnn.DataType, optional): dtype of the output tensor. Defaults to the dtype of the tensor operand, or `ttnn.float32` when an INT32 input is promoted by a floating-point scalar. Integer division with `rounding_mode=None` only accepts `None` or `ttnn.float32`, and always yields `ttnn.float32`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to `None`.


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

        {7}
        )doc",

        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC,
        post_note);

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
    auto scalar_tensor_overload = ttnn::overload_t(
        scalar_tensor_fn,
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
    ttnn::bind_function<Name>(mod, doc.c_str(), tensor_tensor_overload, tensor_scalar_overload, scalar_tensor_overload);
}

// Free functions for add, subtract, multiply and divide with fast_and_approximate_mode.
// They exist purely to move fast_and_approximate_mode to the front of the keyword arguments,
// matching the binding order used by bind_binary_operation_with_fast_approx.
#define TTNN_FAST_APPROX_BINDING_WRAPPERS(NAME, TTNN_OP)                                \
    Tensor NAME##_fast_approx_tensor_scalar(                                            \
        const Tensor& input_tensor_a,                                                   \
        unary::ScalarVariant value,                                                     \
        bool fast_and_approximate_mode,                                                 \
        const std::optional<const DataType>& dtype,                                     \
        const std::optional<MemoryConfig>& memory_config,                               \
        const std::optional<ttnn::Tensor>& output_tensor,                               \
        ttsl::Span<const unary::EltwiseUnaryWithParam> activations,                     \
        ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,      \
        ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,      \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) { \
        return TTNN_OP(                                                                 \
            input_tensor_a,                                                             \
            value,                                                                      \
            dtype,                                                                      \
            memory_config,                                                              \
            output_tensor,                                                              \
            activations,                                                                \
            input_tensor_a_activations,                                                 \
            input_tensor_b_activations,                                                 \
            fast_and_approximate_mode,                                                  \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }                                                                                   \
    Tensor NAME##_fast_approx_scalar_tensor(                                            \
        unary::ScalarVariant value,                                                     \
        const Tensor& input_tensor_b,                                                   \
        bool fast_and_approximate_mode,                                                 \
        const std::optional<const DataType>& dtype,                                     \
        const std::optional<MemoryConfig>& memory_config,                               \
        const std::optional<ttnn::Tensor>& output_tensor,                               \
        ttsl::Span<const unary::EltwiseUnaryWithParam> activations,                     \
        ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,      \
        ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,      \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) { \
        return TTNN_OP(                                                                 \
            value,                                                                      \
            input_tensor_b,                                                             \
            dtype,                                                                      \
            memory_config,                                                              \
            output_tensor,                                                              \
            activations,                                                                \
            input_tensor_a_activations,                                                 \
            input_tensor_b_activations,                                                 \
            fast_and_approximate_mode,                                                  \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }                                                                                   \
    Tensor NAME##_fast_approx_tensor_tensor(                                            \
        const Tensor& input_tensor_a,                                                   \
        const Tensor& input_tensor_b,                                                   \
        bool fast_and_approximate_mode,                                                 \
        const std::optional<const DataType>& dtype,                                     \
        const std::optional<MemoryConfig>& memory_config,                               \
        const std::optional<ttnn::Tensor>& output_tensor,                               \
        ttsl::Span<const unary::EltwiseUnaryWithParam> activations,                     \
        ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_a_activations,      \
        ttsl::Span<const unary::EltwiseUnaryWithParam> input_tensor_b_activations,      \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) { \
        return TTNN_OP(                                                                 \
            input_tensor_a,                                                             \
            input_tensor_b,                                                             \
            dtype,                                                                      \
            memory_config,                                                              \
            output_tensor,                                                              \
            activations,                                                                \
            input_tensor_a_activations,                                                 \
            input_tensor_b_activations,                                                 \
            fast_and_approximate_mode,                                                  \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }

TTNN_FAST_APPROX_BINDING_WRAPPERS(add, ttnn::add)
TTNN_FAST_APPROX_BINDING_WRAPPERS(subtract, ttnn::subtract)

#undef TTNN_FAST_APPROX_BINDING_WRAPPERS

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
    return ttnn::multiply(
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

Tensor multiply_fast_approx_scalar_tensor(
    unary::ScalarVariant value,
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
    return ttnn::multiply(
        value,
        input_tensor_b,
        dtype,
        memory_config,
        output_tensor,
        activations,
        input_tensor_a_activations,
        input_tensor_b_activations,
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
    return ttnn::multiply(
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
    return ttnn::bias_gelu(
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
    return ttnn::bias_gelu(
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
    return ttnn::divide(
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

Tensor divide_fast_approx_scalar_tensor(
    unary::ScalarVariant value,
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
    return ttnn::divide(
        value,
        input_tensor_b,
        dtype,
        memory_config,
        output_tensor,
        activations,
        input_tensor_a_activations,
        input_tensor_b_activations,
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
    return ttnn::divide(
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

// An op with no scalar-first form passes nullptr as scalar_tensor_fn: that overload, and the
// Args text describing it, are then dropped at compile time.
template <ttnn::unique_string Name, typename TensorScalarFn, typename TensorTensorFn, typename ScalarTensorFn>
void bind_binary_operation_with_fast_approx(
    nb::module_& mod,
    const std::string& description,
    const std::string& math,
    TensorScalarFn tensor_scalar_fn,
    TensorTensorFn tensor_tensor_fn,
    [[maybe_unused]] ScalarTensorFn scalar_tensor_fn,
    const std::string& supported_dtype = "BFLOAT16",
    const std::string& note = " ",
    const std::string& post_note = " ",
    bool fast_approx_default = false) {
    constexpr bool has_scalar_first = !std::is_null_pointer_v<ScalarTensorFn>;
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            {9}

        Keyword args:
            fast_and_approximate_mode (bool, optional): Use the fast and approximate mode. Defaults to `{8}`.
            dtype (ttnn.DataType, optional): data type for the output tensor. Defaults to `None`.
            memory_config (ttnn.MemoryConfig, optional): memory configuration for the operation. Defaults to `None`.
            output_tensor (ttnn.Tensor, optional): preallocated output tensor. Defaults to `None`.
            activations (List[str], optional): list of activation functions to apply to the output tensor. Defaults to `None`.
            input_tensor_a_activations (List[str], optional): list of activation functions to apply to input_a before the operation. A Number in that position takes this list. Defaults to `None`.
            input_tensor_b_activations (List[str], optional): list of activation functions to apply to input_b before the operation. Defaults to `None`.
            sub_core_grids (ttnn.CoreRangeSet, optional): sub core grids for the operation. Defaults to `None`.
            sub_device_id (ttnn.SubDeviceId, optional): sub device ID for core resolution. Mutually exclusive with sub_core_grids. Defaults to `None`.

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

        {7}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC,
        post_note,
        fast_approx_default ? "True" : "False",
        has_scalar_first
            ? R"doc(input_tensor_a (ttnn.Tensor or Number): the input tensor, or the left operand when a Number.
            input_tensor_b (ttnn.Tensor or Number): the input tensor. At least one of the two operands must be a tensor; there is no scalar-scalar overload.)doc"
            : R"doc(input_tensor_a (ttnn.Tensor): the input tensor.
            input_tensor_b (ttnn.Tensor or Number): the input tensor.)doc");

    auto tensor_scalar_overload = ttnn::overload_t(
        tensor_scalar_fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("fast_and_approximate_mode") = fast_approx_default,
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("sub_device_id") = nb::none());
    auto tensor_tensor_overload = ttnn::overload_t(
        tensor_tensor_fn,
        nb::arg("input_tensor_a"),
        nb::arg("input_tensor_b"),
        nb::kw_only(),
        nb::arg("fast_and_approximate_mode") = fast_approx_default,
        nb::arg("dtype") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
        nb::arg("sub_core_grids") = nb::none(),
        nb::arg("sub_device_id") = nb::none());

    if constexpr (has_scalar_first) {
        // Declared inside the branch: overload_t(nullptr, ...) compiles but cannot be bound.
        auto scalar_tensor_overload = ttnn::overload_t(
            scalar_tensor_fn,
            nb::arg("input_tensor_a"),
            nb::arg("input_tensor_b"),
            nb::kw_only(),
            nb::arg("fast_and_approximate_mode") = fast_approx_default,
            nb::arg("dtype") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none());
        ttnn::bind_function<Name>(
            mod, doc.c_str(), tensor_scalar_overload, tensor_tensor_overload, scalar_tensor_overload);
    } else {
        ttnn::bind_function<Name>(mod, doc.c_str(), tensor_scalar_overload, tensor_tensor_overload);
    }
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

    ttnn::bind_function<Name>(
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
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `scalar` when it is a number.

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

    ttnn::bind_function<Name>(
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
            input_tensor_a (ttnn.Tensor): the input tensor, passed as `input_a`.
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `input_b`.

        Keyword Args:
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Defaults to `[]`.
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

    ttnn::bind_function<Name>(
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
    const std::string& note = " ",
    const std::string& post_note = " ",
    bool fast_approx_default = false,
    // Operand keyword names differ across the ops bound here; they are parameterized so each op
    // keeps the names it already exposed to Python.
    const char* lhs_arg_name = "input_a",
    const char* rhs_arg_name = "input_b") {
    auto doc = fmt::format(
        R"doc(
        {2}

        .. math::
            {3}

        Args:
            input_tensor_a (ttnn.Tensor): the input tensor, passed as `input_a` or `input_tensor_a` depending on the operation.
            input_tensor_b (ttnn.Tensor or Number): the input tensor, passed as `input_b` or `input_tensor_b` depending on the operation.

        Keyword args:
            fast_and_approximate_mode (bool, optional): Use the fast and approximate mode. Defaults to `{8}`.
            activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to the output tensor. Defaults to `[]`.
            input_tensor_a_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_a. Defaults to `[]`.
            input_tensor_b_activations (Sequence[ttnn.UnaryOpType | ttnn.UnaryWithParam], optional): list of activation functions to apply to input_b. Defaults to `[]`.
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

        {7}
        )doc",
        std::string(Name),
        "ttnn." + std::string(Name),
        description,
        math,
        supported_dtype,
        note,
        BINARY_BROADCAST_DOC,
        post_note,
        fast_approx_default ? "True" : "False");

    ttnn::bind_function<Name>(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            tensor_scalar_fn,
            nb::arg(lhs_arg_name),
            nb::arg(rhs_arg_name),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("fast_and_approximate_mode") = fast_approx_default,
            nb::arg("sub_core_grids") = nb::none(),
            nb::arg("sub_device_id") = nb::none()),
        ttnn::overload_t(
            tensor_tensor_fn,
            nb::arg(lhs_arg_name),
            nb::arg(rhs_arg_name),
            nb::kw_only(),
            nb::arg("activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_a_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("input_tensor_b_activations") = nb::cast(ttsl::Span<const unary::EltwiseUnaryWithParam>{}),
            nb::arg("fast_and_approximate_mode") = fast_approx_default,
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
               * - BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32
                 - TILE, ROW_MAJOR
               * - INT32, UINT32, UINT16 (non-negative integer scalar exponent)
                 - TILE

            If a floating-point input tensor is ROW_MAJOR layout, it will be internally converted to TILE layout.
            Integer inputs with exponent 0 or 1 may use ROW_MAJOR or TILE layout. For larger exponents, integer inputs
            must use the default 32x32 TILE layout. Integer inputs require a scalar exponent with an integral value;
            tensor exponents and non-integral exponents are rejected for them.
            Integer exponents larger than 1 are not supported on Quasar.
            Integer results wrap modulo 2^32 (2^16 for UINT16) on overflow.

            {2}
        )doc",
        "pow",
        "ttnn.pow",
        note,
        BINARY_BROADCAST_DOC);

    ttnn::bind_function<"pow">(
        mod,
        doc.c_str(),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, int32_t, const std::optional<MemoryConfig>&, const std::optional<Tensor>&>(
                &ttnn::pow),
            nb::arg("input_tensor"),
            nb::arg("exponent"),
            nb::kw_only(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none()),
        ttnn::overload_t(
            nb::overload_cast<const Tensor&, float, const std::optional<MemoryConfig>&, const std::optional<Tensor>&>(
                &ttnn::pow),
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
                ttsl::Span<const unary::EltwiseUnaryWithParam>>(&ttnn::pow),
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
                ttsl::Span<const unary::EltwiseUnaryWithParam>>(&ttnn::pow),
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
}  // namespace detail

void py_module(nb::module_& mod) {
    export_enum<BinaryOpType>(mod, "BinaryOpType");
    detail::bind_binary_operation<"remainder">(
        mod,
        R"doc(Computes the remainder of :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i \mod \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::remainder),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::remainder),
        R"doc(: :code:`'None'` | :code:`'relu'`. )doc",
        detail::kFloatAndInt32UInt32Dtypes,
        fmt::format("{}\n\n{}", detail::kSameDtypeRequiredFootnote, detail::kInt32FloatScalarPromotionNote));

    detail::bind_binary_operation_with_fast_approx<"add">(
        mod,
        R"doc(Adds :attr:`input_tensor_a` to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`, or as the tensor operand when :attr:`input_tensor_a` is a Number)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i + \mathrm{{input\_tensor\_b}}_i)doc",
        &detail::add_fast_approx_tensor_scalar,
        &detail::add_fast_approx_tensor_tensor,
        &detail::add_fast_approx_scalar_tensor,
        detail::kAddSubtractDtypes,
        detail::kAddSubtractDtypeFootnote,
        detail::kAdditiveFastApproxPostNote,
        /*fast_approx_default*/ true);

    detail::bind_inplace_operation_with_fast_approx<"add_">(
        mod,
        R"doc(Adds :attr:`input_tensor_a` to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a` in-place)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i + \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&ttnn::add_),
        static_cast<detail::InplaceFastApproxTensorFn>(&ttnn::add_),
        detail::kAddSubtractDtypes,
        detail::kAddSubtractDtypeFootnote,
        detail::kAdditiveFastApproxPostNote,
        /*fast_approx_default*/ true,
        /*lhs_arg_name*/ "input_tensor_a",
        /*rhs_arg_name*/ "input_tensor_b");

    detail::bind_binary_operation_with_fast_approx<"subtract">(
        mod,
        R"doc(Subtracts :attr:`input_tensor_b` from :attr:`input_tensor_a` and returns the tensor with the same layout as :attr:`input_tensor_a`, or as the tensor operand when :attr:`input_tensor_a` is a Number)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i - \mathrm{{input\_tensor\_b}}_i)doc",
        &detail::subtract_fast_approx_tensor_scalar,
        &detail::subtract_fast_approx_tensor_tensor,
        &detail::subtract_fast_approx_scalar_tensor,
        detail::kAddSubtractDtypes,
        detail::kAddSubtractDtypeFootnote,
        detail::kAdditiveFastApproxPostNote,
        /*fast_approx_default*/ true);

    detail::bind_inplace_operation_with_fast_approx<"subtract_">(
        mod,
        R"doc(Subtracts :attr:`input_tensor_b` from :attr:`input_tensor_a` and returns the tensor with the same layout as :attr:`input_tensor_a` in-place)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i - \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&ttnn::subtract_),
        static_cast<detail::InplaceFastApproxTensorFn>(&ttnn::subtract_),
        detail::kAddSubtractDtypes,
        detail::kAddSubtractDtypeFootnote,
        detail::kAdditiveFastApproxPostNote,
        /*fast_approx_default*/ true,
        /*lhs_arg_name*/ "input_tensor_a",
        /*rhs_arg_name*/ "input_tensor_b");

    detail::bind_binary_operation<"eq">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i == \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::eq),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::eq),
        ". ",
        detail::kRelationalDtypes,
        detail::kRelationalDtypeFootnote);

    detail::bind_binary_operation<"ne">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is not equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i != \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::ne),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::ne),
        ". ",
        detail::kRelationalDtypes,
        detail::kRelationalDtypeFootnote);

    detail::bind_binary_operation<"lt">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is less than :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i < \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::lt),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::lt),
        ". ",
        detail::kRelationalDtypes,
        detail::kRelationalDtypeFootnote);

    detail::bind_binary_operation<"le">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is less than or equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i <= \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::le),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::le),
        ". ",
        detail::kRelationalDtypes,
        detail::kRelationalDtypeFootnote);

    detail::bind_binary_operation<"gt">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is greater than :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i > \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::gt),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::gt),
        ". ",
        detail::kRelationalDtypes,
        detail::kRelationalDtypeFootnote);

    detail::bind_binary_operation<"ge">(
        mod,
        R"doc(Compares if :attr:`input_tensor_a` is greater than or equal to :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i >= \mathrm{{input\_tensor\_b}}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::ge),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::ge),
        ". ",
        detail::kRelationalDtypes,
        detail::kRelationalDtypeFootnote);

    detail::bind_binary_operation<"logical_and">(
        mod,
        R"doc(Computes logical AND of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i \, \& \, \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::logical_and),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::logical_and),
        ". ",
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_binary_operation<"logical_or">(
        mod,
        R"doc(Computes logical OR of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i \, | \, \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::logical_or),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::logical_or),
        ". ",
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_binary_operation<"ldexp">(
        mod,
        R"doc(Computes ldexp of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|ldexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::ldexp),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::ldexp),
        ". ",
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_operation<"logaddexp">(
        mod,
        R"doc(Computes logaddexp of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|logaddexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::logaddexp),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::logaddexp),
        ". ",
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_operation<"logaddexp2">(
        mod,
        R"doc(Computes logaddexp2 of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|logaddexp2|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::logaddexp2),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::logaddexp2),
        ". ",
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_operation<"squared_difference">(
        mod,
        R"doc(Computes squared difference of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|squared_difference|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::squared_difference),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::squared_difference),
        ". ",
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_binary_operation_with_fast_approx<"bias_gelu">(
        mod,
        R"doc(Computes bias_gelu of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|bias_gelu|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        &detail::bias_gelu_fast_approx_tensor_scalar,
        &detail::bias_gelu_fast_approx_tensor_tensor,
        /*scalar_tensor_fn*/ nullptr,
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote,
        detail::kBiasGeluFastApproxPostNote);

    detail::bind_binary_operation_with_fast_approx<"multiply">(
        mod,
        R"doc(Multiplies :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`, or as the tensor operand when :attr:`input_tensor_a` is a Number)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_a}}_i * \mathrm{{input\_tensor\_b}}_i)doc",
        &detail::multiply_fast_approx_tensor_scalar,
        &detail::multiply_fast_approx_tensor_tensor,
        &detail::multiply_fast_approx_scalar_tensor,
        detail::kMultiplyDtypes,
        detail::kMulDtypeFootnote,
        detail::kMultiplyFastApproxPostNote);
    detail::bind_binary_operation_with_fast_approx<"divide">(
        mod,
        R"doc(Divides :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`, or as the tensor operand when :attr:`input_tensor_a` is a Number)doc",
        R"doc(\mathrm{{output\_tensor}}_i = (\mathrm{{input\_tensor\_a}}_i / \mathrm{{input\_tensor\_b}}_i))doc",
        &detail::divide_fast_approx_tensor_scalar,
        &detail::divide_fast_approx_tensor_tensor,
        &detail::divide_fast_approx_scalar_tensor,
        detail::kFloatAndInt32Dtypes,
        detail::kDivideDtypeFootnote,
        detail::kDivideFastApproxPostNote);

    detail::bind_binary_operation<"xlogy">(
        mod,
        R"doc(Computes xlogy :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = \mathrm{input\_tensor\_a}_i \cdot \log(\mathrm{input\_tensor\_b}_i)
        )doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::xlogy),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::xlogy),
        ". ",
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_unary_operation<"rsub">(
        mod,
        R"doc(Subtracts :attr:`input_tensor_a` from :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \mathrm{{input\_tensor\_b}}_i - \mathrm{{input\_tensor\_a}}_i)doc",
        static_cast<detail::BinaryUnaryScalarFn>(&ttnn::rsub),
        static_cast<detail::BinaryUnaryTensorFn>(&ttnn::rsub),
        ". ",
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote,
        detail::kAdditiveFastApproxPostNote,
        /*fast_approx_default*/ true);

    detail::bind_bitwise_binary_ops_operation<"bitwise_and">(
        mod,
        R"doc(Perform bitwise_and operation on :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_and|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&ttnn::bitwise_and),
        static_cast<detail::BitwiseTensorFn>(&ttnn::bitwise_and),
        ". ",
        detail::kBitwiseShiftDtypes,
        detail::kBitwiseScalarFootnote,
        static_cast<detail::BitwiseUInt32ScalarFn>(&ttnn::detail::bitwise_and_uint32_scalar));

    detail::bind_bitwise_binary_ops_operation<"bitwise_or">(
        mod,
        R"doc(Perform bitwise_or operation on :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_or|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&ttnn::bitwise_or),
        static_cast<detail::BitwiseTensorFn>(&ttnn::bitwise_or),
        ". ",
        detail::kBitwiseShiftDtypes,
        detail::kBitwiseScalarFootnote,
        static_cast<detail::BitwiseUInt32ScalarFn>(&ttnn::detail::bitwise_or_uint32_scalar));

    detail::bind_bitwise_binary_ops_operation<"bitwise_xor">(
        mod,
        R"doc(Perform bitwise_xor operation on :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_xor|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&ttnn::bitwise_xor),
        static_cast<detail::BitwiseTensorFn>(&ttnn::bitwise_xor),
        ". ",
        detail::kBitwiseShiftDtypes,
        detail::kBitwiseScalarFootnote,
        static_cast<detail::BitwiseUInt32ScalarFn>(&ttnn::detail::bitwise_xor_uint32_scalar));

    detail::bind_bitwise_binary_ops_operation<"bitwise_left_shift">(
        mod,
        R"doc(Perform bitwise_left_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. :attr:`input_tensor_b` has shift_bits which are integers within range (0, 31))doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_and|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&ttnn::bitwise_left_shift),
        static_cast<detail::BitwiseTensorFn>(&ttnn::bitwise_left_shift),
        ". ",
        detail::kBitwiseShiftDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_bitwise_binary_ops_operation<"bitwise_right_shift">(
        mod,
        R"doc(Perform bitwise_right_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. Int32 uses an arithmetic shift; uint32 uses a logical shift. For uint32, shift counts >= 32 saturate to 31 for both scalar and tensor counts, matching scalar `right_shift_tile`. For int32, counts outside [0, 31] produce 0.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|bitwise_and|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&ttnn::bitwise_right_shift),
        static_cast<detail::BitwiseTensorFn>(&ttnn::bitwise_right_shift),
        ". ",
        detail::kBitwiseShiftDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_bitwise_binary_ops_operation<"logical_left_shift">(
        mod,
        R"doc(Perform logical_left_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. :attr:`input_tensor_b` has shift_bits which are integers within range (0, 31). Equivalent to multiplying by 2^shift_amt.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|logical_left_shift|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BitwiseScalarFn>(&ttnn::logical_left_shift),
        static_cast<detail::BitwiseTensorFn>(&ttnn::logical_left_shift),
        ". ",
        detail::kBitwiseShiftDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_operation<"logical_right_shift">(
        mod,
        R"doc(Perform logical_right_shift operation on :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. Vacated bits are filled with zeros. Shift counts outside [0, 31] produce 0. Equivalent to integer division by 2^shift_amt for in-range counts.)doc",
        R"doc(\mathrm{{output\_tensor}}_i = \verb|logical_right_shift|(\mathrm{{input\_tensor\_a, input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::logical_right_shift),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::logical_right_shift),
        ". ",
        detail::kLogicalRightShiftDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_composite<"hypot">(
        mod,
        R"doc(Computes hypot :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = \sqrt{(\mathrm{input\_tensor\_a}_i^2 + \mathrm{input\_tensor\_b}_i^2)})doc",
        &detail::hypot_composite_wrapper,
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_situ_glu<"situ_glu">(
        mod,
        R"doc(Computes Moonshot's SiTU-GLU activation over the pre-split :attr:`gate` and :attr:`up` tensors.)doc",
        R"doc(\mathrm{output\_tensor}_i = \left(\verb|beta1| \cdot \tanh(\mathrm{gate}_i / \verb|beta1|) \cdot \sigma(\mathrm{gate}_i)\right) \cdot \left(\verb|beta2| \cdot \tanh(\mathrm{up}_i / \verb|beta2|)\right))doc",
        &ttnn::situ_glu);

    detail::bind_clamped_silu_glu<"clamped_silu_glu">(
        mod,
        R"doc(Computes DeepSeek-V4's clamped SiLU-GLU activation over the pre-split :attr:`gate` and :attr:`up` tensors.)doc",
        R"doc(\mathrm{output\_tensor}_i = \mathrm{silu}\left(\min(\mathrm{gate}_i, \verb|limit|)\right) \cdot \mathrm{clamp}(\mathrm{up}_i, -\verb|limit|, \verb|limit|))doc",
        &ttnn::clamped_silu_glu);

    detail::bind_binary_composite<"nextafter">(
        mod,
        R"doc(Computes nextafter :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = \begin{cases} \mathrm{next\_float}(\mathrm{input\_tensor\_a}_i, \mathrm{input\_tensor\_b}_i), & \text{if } \mathrm{input\_tensor\_a}_i \neq \mathrm{input\_tensor\_b}_i \\ \mathrm{input\_tensor\_a}_i, & \text{if } \mathrm{input\_tensor\_a}_i = \mathrm{input\_tensor\_b}_i \end{cases}
        )doc",
        &ttnn::nextafter,
        detail::kUlpStepFloatDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_binary_unary_max_operation<"minimum">(
        mod,
        R"doc(Computes minimum for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryUnaryMaxScalarFn>(&ttnn::minimum),
        static_cast<detail::BinaryUnaryMaxTensorFn>(&ttnn::minimum),
        " ",
        detail::kFloatAndInt32UInt32Dtypes);

    detail::bind_binary_composite<"atan2">(
        mod,
        R"doc(Element-wise arctangent of :attr:`input_tensor_a_i` / :attr:`input_tensor_b_i` with consideration of the quadrant. Returns signed angles in radians between the vector (:attr:`input_tensor_b_i`, :attr:`input_tensor_a_i`) and the vector (1, 0).)doc",
        R"doc(\mathrm{output\_tensor}_i = \operatorname{atan2}(\mathrm{input\_tensor\_a}_i, \mathrm{input\_tensor\_b}_i))doc",
        &ttnn::atan2,
        detail::kFloatOnlyDtypes,
        R"doc(The second parameter, :attr:`input_tensor_b`, is the x-coordinate, while the first parameter, :attr:`input_tensor_a`, is the y-coordinate. Operands must have the same dtype.)doc");

    detail::bind_binary_operation<"logical_xor">(
        mod,
        R"doc(Compute logical_xor :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor}_i = (\mathrm{input\_tensor\_a}_i \land \lnot \mathrm{input\_tensor\_b}_i) \lor (\lnot \mathrm{input\_tensor\_a}_i \land \mathrm{input\_tensor\_b}_i))doc",
        static_cast<detail::BinaryOpTensorScalarFn>(&ttnn::logical_xor),
        static_cast<detail::BinaryOpTensorTensorFn>(&ttnn::logical_xor),
        ".",
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"logical_or_">(
        mod,
        R"doc(Computes inplace logical OR of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i | \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::logical_or_),
        static_cast<detail::InplaceTensorFn>(&ttnn::logical_or_),
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"logical_xor_">(
        mod,
        R"doc(Computes inplace logical XOR of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{input\_tensor\_a}_i \land \lnot \mathrm{input\_tensor\_b}_i) \lor (\lnot \mathrm{input\_tensor\_a}_i \land \mathrm{input\_tensor\_b}_i)doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::logical_xor_),
        static_cast<detail::InplaceTensorFn>(&ttnn::logical_xor_),
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"logical_and_">(
        mod,
        R"doc(Computes inplace logical AND of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{input\_tensor\_a}}_i \& \mathrm{{input\_tensor\_b}}_i)doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::logical_and_),
        static_cast<detail::InplaceTensorFn>(&ttnn::logical_and_),
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_binary_gcd_lcm_operation<"gcd">(
        mod,
        R"doc(Computes Greatest common divisor of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`.
        [supported range [-2147483648, 2147483647]].)doc",
        R"doc(\mathrm{output\_tensor}_i = \verb|gcd|\left(\mathrm{input\_tensor\_a}_i , \mathrm{input\_tensor\_b}_i\right)
        )doc",
        &ttnn::gcd,
        R"doc(INT32)doc");

    detail::bind_binary_gcd_lcm_operation<"lcm">(
        mod,
        R"doc(Computes Least common multiple of :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`.
        [supported range [-32768, 32767]].)doc",
        R"doc(\mathrm{output\_tensor}_i = \verb|lcm|\left(\mathrm{input\_tensor\_a}_i , \mathrm{input\_tensor\_b}_i\right)
        )doc",
        &ttnn::lcm,
        R"doc(INT32)doc");

    detail::bind_binary_with_float_param<"addalpha">(
        mod,
        R"doc(Computes addalpha for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \mathrm{{input\_tensor\_a\ + input\_tensor\_b\ * \alpha}})doc",
        &ttnn::addalpha,
        detail::kFloatOnlyDtypes);

    detail::bind_binary_with_float_param<"subalpha">(
        mod,
        R"doc(Computes subalpha for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{{output\_tensor}} = \mathrm{{input\_tensor\_a\ - input\_tensor\_b\ * \alpha}})doc",
        &ttnn::subalpha,
        detail::kFloatOnlyDtypes);

    detail::bind_binary_composite_with_rtol_atol<"isclose">(
        mod,
        R"doc(Computes isclose for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`. INT32 tensors are typecast to FLOAT32 on device; for integers with magnitude much larger than 2^24 (~1.67e7), that cast can round distinct values to the same float, so the result may differ from ``torch.isclose`` on the original integer tensors.)doc",
        R"doc(\mathrm{output\_tensor} = \begin{cases} 1, & \text{if } |\mathrm{input\_tensor\_a} - \mathrm{input\_tensor\_b}| \leq (\mathrm{atol} + \mathrm{rtol} \times |\mathrm{input\_tensor\_b}|) \\ 0, & \text{otherwise} \end{cases}
        )doc",
        &ttnn::isclose,
        detail::kFloatAndInt32Dtypes,
        detail::kIscloseMixedDtypeFootnote);

    detail::bind_div<"div">(
        mod,
        R"doc(Divides :attr:`input_tensor_a` by :attr:`input_tensor_b` and returns a tensor with the same layout as :attr:`input_tensor_a`, or as the tensor operand when :attr:`input_tensor_a` is a Number)doc",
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
            const std::optional<tt::tt_metal::SubDeviceId>&>(&ttnn::div),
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
            const std::optional<tt::tt_metal::SubDeviceId>&>(&ttnn::div),
        nb::overload_cast<
            unary::ScalarVariant,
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
            const std::optional<tt::tt_metal::SubDeviceId>&>(&ttnn::div),
        detail::kFloatAndInt32Dtypes,
        detail::kDivideDtypeFootnote,
        fmt::format("{}\n\n{}", detail::kDivFastApproxPostNote, detail::kInt32FloatScalarPromotionNote));

    detail::bind_binary_composite_overload<"div_no_nan">(
        mod,
        R"doc(Computes div_no_nan for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryCompositeTensorTensorFn>(&ttnn::div_no_nan),
        static_cast<detail::BinaryCompositeTensorScalarFn>(&ttnn::div_no_nan),
        detail::kFloatAndInt32Dtypes,
        detail::kDivideDtypeFootnote);

    detail::bind_binary_composite_overload<"floor_div">(
        mod,
        R"doc(Computes floor division for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryCompositeTensorTensorFn>(&ttnn::floor_div),
        static_cast<detail::BinaryCompositeTensorScalarFn>(&ttnn::floor_div),
        detail::kFloatAndInt32Dtypes,
        detail::kDivideDtypeFootnote);

    detail::bind_binary_unary_max_operation<"maximum">(
        mod,
        R"doc(Computes maximum for :attr:`input_tensor_a` and :attr:`input_tensor_b` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        static_cast<detail::BinaryUnaryMaxScalarFn>(&ttnn::maximum),
        static_cast<detail::BinaryUnaryMaxTensorFn>(&ttnn::maximum),
        R"doc(Supported range for :attr:`input_tensor_b` when its of scalar type is [-16777216, 16777216])doc",
        detail::kFloatAndInt32UInt32Dtypes);

    detail::bind_prelu<"prelu">(
        mod,
        R"doc(Perform an eltwise-prelu operation.)doc",
        static_cast<detail::BinaryCompositeTensorTensorFn>(&ttnn::prelu),
        static_cast<detail::BinaryCompositeTensorScalarFn>(&ttnn::prelu),
        static_cast<detail::PreluTensorArrayFn>(&ttnn::prelu),
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc",
        R"doc(PReLU supports the case where weight is a scalar or 1D list/array of size=1 or a 1D tensor :attr:`input_tensor_b` of size = the second dimension in :attr:`input_tensor_a`)doc");

    detail::bind_binary_composite<"outer">(
        mod,
        R"doc(Computes the outer product of :attr:`input_tensor_a` and :attr:`input_tensor_b`. The last dim of each input is treated as the vector; any leading dims are batch dims that are right-aligned and broadcast against each other (missing leading dims are treated as 1, and a dim of size 1 expands to match the other input). For inputs of shape :math:`[\ldots, N]` and :math:`[\ldots, M]` the output has shape :math:`[\ldots, N, M]`, equivalent to ``a.unsqueeze(-1) * b.unsqueeze(-2)``.)doc",
        R"doc(\mathrm{output\_tensor} = \mathrm{input\_tensor\_a} \text{ } \otimes \text{ } \mathrm{input\_tensor\_b})doc",
        &ttnn::outer,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32)doc");

    detail::bind_polyval<"polyval">(
        mod,
        R"doc(Computes polyval of all elements of :attr:`input_tensor_a` with coefficients :attr:`coeffs` and returns the tensor with the same layout as :attr:`input_tensor_a`)doc",
        R"doc(\mathrm{output\_tensor} = \sum_{i=0}^{n} (\mathrm{coeffs}_i) (\mathrm{input\_tensor}^i)
        )doc",
        &ttnn::polyval,
        R"doc(BFLOAT16, BFLOAT8_B, FLOAT32)doc");

    detail::bind_binary_overload_operation<"fmod">(
        mod,
        R"doc(Performs an eltwise-fmod operation.)doc",
        R"doc(\mathrm{{output\_tensor}} = \verb|fmod|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::BinaryOverloadScalarFn>(&ttnn::fmod),
        static_cast<detail::BinaryOverloadTensorFn>(&ttnn::fmod),
        detail::kFloatAndInt32Dtypes,
        fmt::format("{}\n\n{}", detail::kSameDtypeRequiredFootnote, detail::kInt32FloatScalarPromotionNote));

    detail::bind_inplace_operation<"gt_">(
        mod,
        R"doc(Performs Greater than in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} > \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::gt_),
        static_cast<detail::InplaceTensorFn>(&ttnn::gt_),
        detail::kRelationalDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"ge_">(
        mod,
        R"doc(Performs Greater than or equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} >= \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::ge_),
        static_cast<detail::InplaceTensorFn>(&ttnn::ge_),
        detail::kRelationalDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"lt_">(
        mod,
        R"doc(Performs Less than in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} < \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::lt_),
        static_cast<detail::InplaceTensorFn>(&ttnn::lt_),
        detail::kRelationalDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"le_">(
        mod,
        R"doc(Performs Less than or equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} <= \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::le_),
        static_cast<detail::InplaceTensorFn>(&ttnn::le_),
        detail::kRelationalDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"eq_">(
        mod,
        R"doc(Performs Equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}} == \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::eq_),
        static_cast<detail::InplaceTensorFn>(&ttnn::eq_),
        detail::kRelationalDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"ne_">(
        mod,
        R"doc(Performs Not equal to in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_a}}\: != \mathrm{{input\_tensor\_b}})doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::ne_),
        static_cast<detail::InplaceTensorFn>(&ttnn::ne_),
        detail::kRelationalDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation<"ldexp_">(
        mod,
        R"doc(Performs ldexp in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|ldexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::ldexp_),
        static_cast<detail::InplaceTensorFn>(&ttnn::ldexp_),
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_inplace_operation<"logaddexp_">(
        mod,
        R"doc(Performs logaddexp in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|logaddexp|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::logaddexp_),
        static_cast<detail::InplaceTensorFn>(&ttnn::logaddexp_),
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_inplace_operation<"logaddexp2_">(
        mod,
        R"doc(Performs logaddexp2 in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|logaddexp2|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::logaddexp2_),
        static_cast<detail::InplaceTensorFn>(&ttnn::logaddexp2_),
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_inplace_operation<"squared_difference_">(
        mod,
        R"doc(Performs squared_difference in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|squared_difference|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::squared_difference_),
        static_cast<detail::InplaceTensorFn>(&ttnn::squared_difference_),
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote);

    detail::bind_inplace_operation_with_fast_approx<"multiply_">(
        mod,
        R"doc(Performs in-place multiplication operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|multiply|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&ttnn::multiply_),
        static_cast<detail::InplaceFastApproxTensorFn>(&ttnn::multiply_),
        detail::kMultiplyInplaceDtypes,
        detail::kMulDtypeFootnote,
        detail::kMultiplyInplaceFastApproxPostNote);
    detail::bind_inplace_operation_with_fast_approx<"divide_">(
        mod,
        R"doc(Performs in-place division operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|divide|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&ttnn::divide_),
        static_cast<detail::InplaceFastApproxTensorFn>(&ttnn::divide_),
        detail::kDivideInplaceDtypes,
        detail::kDivideDtypeFootnote,
        detail::kDivideInplaceFastApproxPostNote);

    detail::bind_inplace_operation_with_fast_approx<"rsub_">(
        mod,
        R"doc(Subtracts :attr:`input_a` from :attr:`input_b` in-place and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\mathrm{{input\_tensor\_b}} - \mathrm{{input\_tensor\_a}})doc",
        static_cast<detail::InplaceFastApproxScalarFn>(&ttnn::rsub_),
        static_cast<detail::InplaceFastApproxTensorFn>(&ttnn::rsub_),
        detail::kArithmeticFpuDtypes,
        detail::kMixedFloatFamilyFootnote,
        detail::kAdditiveFastApproxPostNote,
        /*fast_approx_default*/ true);

    detail::bind_inplace_operation<"bias_gelu_">(
        mod,
        R"doc(Performs bias_gelu in-place operation on :attr:`input_a` and :attr:`input_b` and returns the tensor with the same layout as :attr:`input_tensor`)doc",
        R"doc(\verb|bias_gelu|(\mathrm{{input\_tensor\_a,input\_tensor\_b}}))doc",
        static_cast<detail::InplaceScalarFn>(&ttnn::bias_gelu_),
        static_cast<detail::InplaceTensorFn>(&ttnn::bias_gelu_),
        detail::kFloatOnlyDtypes,
        detail::kSameDtypeRequiredFootnote);

    detail::bind_power(
        mod,
        R"doc(When :attr:`exponent` is a Tensor, both input tensors must have the same dtype from: BFLOAT16, BFLOAT8_B, BFLOAT4_B, FLOAT32.)doc");
}

}  // namespace ttnn::operations::binary

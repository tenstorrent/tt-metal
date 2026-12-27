// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_types.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>

#include <concepts>

// Macros for binary operations with identical argument signatures and implementation.
// Each macro generates function declaration(s). Use the corresponding TTNN_*_IMPL macro in .cpp.

// Tensor-Tensor binary op (calls invoke_binary_ng)
#define TTNN_BINARY_OP_TENSOR_TENSOR(NAME, OP_TYPE)                                       \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        const std::optional<const DataType>& output_dtype = std::nullopt,                 \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Tensor-scalar binary op (calls invoke_binary_ng)
#define TTNN_BINARY_OP_TENSOR_SCALAR(NAME, OP_TYPE)                                       \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        operations::unary::ScalarVariant rhs,                                             \
        const std::optional<const DataType>& output_dtype = std::nullopt,                 \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Tensor-Tensor binary op exposing fast_and_approximate_mode (calls invoke_binary_ng).
// Used by ops whose accurate variant is an SFPU kernel; see resolve_fast_and_approximate_mode
// for how an unset flag is defaulted.
#define TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX(NAME, OP_TYPE)                           \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        const std::optional<const DataType>& output_dtype = std::nullopt,                 \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<bool>& fast_and_approximate_mode = std::nullopt,              \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Tensor-scalar binary op exposing fast_and_approximate_mode (calls invoke_binary_ng)
#define TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX(NAME, OP_TYPE)                           \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        operations::unary::ScalarVariant rhs,                                             \
        const std::optional<const DataType>& output_dtype = std::nullopt,                 \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<bool>& fast_and_approximate_mode = std::nullopt,              \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// scalar OP tensor. The tensor still occupies operand slot a on the device; the compute
// kernel reads the scalar as the mathematical left operand, so this runs the same LLK as
// the tensor-scalar form and keeps its dtype coverage.
//
// One macro serves all four ops because the declarations are identical,
// fast_and_approximate_mode included; the ops differ only in how the impl defaults it, each
// matching its own tensor-first overload: add and subtract resolve unset to the FPU kernel,
// divide passes it through, and multiply passes it through except on block float, which runs
// on the FPU only and so forces the mode regardless of the argument.
#define TTNN_BINARY_OP_SCALAR_TENSOR(NAME, OP_TYPE)                                       \
    Tensor NAME(                                                                          \
        operations::unary::ScalarVariant lhs,                                             \
        const Tensor& rhs,                                                                \
        const std::optional<const DataType>& output_dtype = std::nullopt,                 \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<bool>& fast_and_approximate_mode = std::nullopt,              \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Inplace binary op exposing fast_and_approximate_mode (Tensor-Tensor and Tensor-scalar,
// calls invoke_binary_ng with output=lhs)
#define TTNN_BINARY_OP_INPLACE_FAST_APPROX(NAME, OP_TYPE)                                 \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        std::optional<bool> fast_and_approximate_mode = std::nullopt,                     \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);    \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        operations::unary::ScalarVariant rhs,                                             \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        std::optional<bool> fast_and_approximate_mode = std::nullopt,                     \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Inplace binary op (Tensor-Tensor and Tensor-scalar, calls invoke_binary_ng with output=lhs)
#define TTNN_BINARY_OP_INPLACE(NAME, OP_TYPE)                                             \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);    \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        operations::unary::ScalarVariant rhs,                                             \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Inplace relational binary op (Tensor-Tensor and Tensor-scalar, calls inplace_relational_binary)
#define TTNN_BINARY_OP_INPLACE_RELATIONAL(NAME, OP_TYPE)                                  \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);    \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        operations::unary::ScalarVariant rhs,                                             \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Tensor-Tensor bitwise binary op (no output_dtype, calls invoke_binary_ng)
#define TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(NAME, OP_TYPE)                               \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Tensor-int32_t bitwise binary op (no output_dtype, calls invoke_binary_ng)
#define TTNN_BINARY_OP_TENSOR_INT32_BITWISE(NAME, OP_TYPE)                                \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        int32_t rhs,                                                                      \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

// Scalars must be in the range of the input dtype.
// The public overload only accepts exactly uint32_t so that other integer types (int64_t, long, ...) still resolve
// unambiguously to the int32_t overload. Those are narrowed to int32_t before the range check, so a wider scalar above
// INT32_MAX (including the literal 3000000000, which is a long) must be passed as a uint32_t to reach this overload.
#define TTNN_BINARY_OP_TENSOR_UINT32_BITWISE(NAME, OP_TYPE)                               \
    namespace detail {                                                                    \
    Tensor NAME##_uint32_scalar(                                                          \
        const Tensor& lhs,                                                                \
        uint32_t rhs,                                                                     \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);    \
    }                                                                                     \
    template <std::same_as<uint32_t> T>                                                   \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        T rhs,                                                                            \
        const std::optional<MemoryConfig>& memory_config = std::nullopt,                  \
        const std::optional<Tensor>& output = std::nullopt,                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt) {   \
        return detail::NAME##_uint32_scalar(                                              \
            lhs,                                                                          \
            rhs,                                                                          \
            memory_config,                                                                \
            output,                                                                       \
            post_activations,                                                             \
            lhs_activations,                                                              \
            rhs_activations,                                                              \
            sub_core_grids,                                                               \
            sub_device_id);                                                               \
    }

// Inplace binary op that calls invoke_binary_ng (logical_and_, logical_or_, logical_xor_, rsub_, bias_gelu_)
#define TTNN_BINARY_OP_INPLACE_INVOKE(NAME, OP_TYPE)                                      \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        const Tensor& rhs,                                                                \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);    \
    Tensor NAME(                                                                          \
        const Tensor& lhs,                                                                \
        operations::unary::ScalarVariant rhs,                                             \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {}, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},  \
        const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

namespace ttnn {
namespace operations::binary {

template <BinaryOpType binary_op_type>
Tensor where_operation_with_scalar(
    const Tensor& condition,
    const Tensor& true_false_tensor,
    unary::ScalarVariant scalar_value,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

}  // namespace operations::binary

namespace detail {

Tensor invoke_binary_ng(
    const Tensor& lhs,
    const Tensor& rhs,
    operations::binary::BinaryOpType binary_op_type,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode = false,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);

Tensor invoke_binary_ng(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    operations::binary::BinaryOpType binary_op_type,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode = false,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt,
    bool scalar_is_lhs = false);

// Resolves the user-facing fast_and_approximate_mode flag for ADD/SUB/RSUB. These ops keep the
// faster FPU kernel as their default, so an unset flag means `true`; passing `false` routes
// bfloat16 through the SFPU kernel, which rounds the result to nearest even. Requesting `false`
// for a non-bfloat16 output is rejected in binary_ng, so nothing is coerced here.
bool resolve_fast_and_approximate_mode(const std::optional<bool>& fast_and_approximate_mode);

Tensor invoke_binary_ng_isclose(
    const Tensor& lhs,
    const Tensor& rhs,
    float rtol,
    float atol,
    bool equal_nan,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

}  // namespace detail

TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX(add, ADD)
TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX(add, ADD)
TTNN_BINARY_OP_SCALAR_TENSOR(add, ADD)
TTNN_BINARY_OP_INPLACE_FAST_APPROX(add_, ADD)
TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX(subtract, SUB)
TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX(subtract, SUB)
TTNN_BINARY_OP_SCALAR_TENSOR(subtract, SUB)
TTNN_BINARY_OP_INPLACE_FAST_APPROX(subtract_, SUB)
TTNN_BINARY_OP_TENSOR_TENSOR(eq, EQ)
Tensor eq(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor eq(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(ne, NE)
Tensor ne(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor ne(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(ge, GE)
Tensor ge(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor ge(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(gt, GT)
Tensor gt(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor gt(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(le, LE)
Tensor le(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor le(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(lt, LT)
Tensor lt(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor lt(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(logical_and, LOGICAL_AND)
TTNN_BINARY_OP_TENSOR_SCALAR(logical_and, LOGICAL_AND)
TTNN_BINARY_OP_TENSOR_TENSOR(logical_or, LOGICAL_OR)
TTNN_BINARY_OP_TENSOR_SCALAR(logical_or, LOGICAL_OR)
TTNN_BINARY_OP_TENSOR_TENSOR(logical_xor, LOGICAL_XOR)
TTNN_BINARY_OP_TENSOR_SCALAR(logical_xor, LOGICAL_XOR)
TTNN_BINARY_OP_TENSOR_TENSOR(ldexp, LDEXP)
TTNN_BINARY_OP_TENSOR_SCALAR(ldexp, LDEXP)
TTNN_BINARY_OP_INPLACE(ldexp_, LDEXP)
TTNN_BINARY_OP_TENSOR_TENSOR(logaddexp, LOGADDEXP)
TTNN_BINARY_OP_TENSOR_SCALAR(logaddexp, LOGADDEXP)
TTNN_BINARY_OP_INPLACE(logaddexp_, LOGADDEXP)
TTNN_BINARY_OP_TENSOR_TENSOR(logaddexp2, LOGADDEXP2)
TTNN_BINARY_OP_TENSOR_SCALAR(logaddexp2, LOGADDEXP2)
TTNN_BINARY_OP_INPLACE(logaddexp2_, LOGADDEXP2)
TTNN_BINARY_OP_TENSOR_TENSOR(squared_difference, SQUARED_DIFFERENCE)
TTNN_BINARY_OP_TENSOR_SCALAR(squared_difference, SQUARED_DIFFERENCE)
TTNN_BINARY_OP_INPLACE(squared_difference_, SQUARED_DIFFERENCE)
Tensor divide(
    const Tensor& lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<bool>& fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor divide(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<bool>& fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
TTNN_BINARY_OP_SCALAR_TENSOR(divide, DIV)
Tensor divide_(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    std::optional<bool> fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor divide_(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    std::optional<bool> fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor multiply(
    const Tensor& lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<bool>& fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor multiply(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& output_dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    const std::optional<bool>& fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor multiply(const Tensor& lhs, const Tensor& rhs, bool fast_and_approximate_mode);
Tensor multiply(const Tensor& lhs, operations::unary::ScalarVariant rhs, bool fast_and_approximate_mode);
TTNN_BINARY_OP_SCALAR_TENSOR(multiply, MUL)
Tensor multiply_(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    std::optional<bool> fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
Tensor multiply_(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations = {},
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations = {},
    std::optional<bool> fast_and_approximate_mode = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id = std::nullopt);
TTNN_BINARY_OP_INPLACE_RELATIONAL(gt_, GT)
TTNN_BINARY_OP_INPLACE_RELATIONAL(ge_, GE)
TTNN_BINARY_OP_INPLACE_RELATIONAL(le_, LE)
TTNN_BINARY_OP_INPLACE_RELATIONAL(lt_, LT)
TTNN_BINARY_OP_INPLACE_INVOKE(logical_and_, LOGICAL_AND)
TTNN_BINARY_OP_INPLACE_INVOKE(logical_or_, LOGICAL_OR)
TTNN_BINARY_OP_INPLACE_INVOKE(logical_xor_, LOGICAL_XOR)
TTNN_BINARY_OP_INPLACE_RELATIONAL(eq_, EQ)
TTNN_BINARY_OP_INPLACE_RELATIONAL(ne_, NE)
TTNN_BINARY_OP_INPLACE_FAST_APPROX(rsub_, RSUB)
TTNN_BINARY_OP_INPLACE_INVOKE(bias_gelu_, BIAS_GELU)
Tensor addalpha(
    const Tensor& lhs,
    const Tensor& rhs,
    float alpha,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
Tensor subalpha(
    const Tensor& lhs,
    const Tensor& rhs,
    float alpha,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt);
TTNN_BINARY_OP_TENSOR_TENSOR(logical_right_shift, LOGICAL_RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_SCALAR(logical_right_shift, LOGICAL_RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(bitwise_and, BITWISE_AND)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE(bitwise_and, BITWISE_AND)
TTNN_BINARY_OP_TENSOR_UINT32_BITWISE(bitwise_and, BITWISE_AND)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(bitwise_or, BITWISE_OR)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE(bitwise_or, BITWISE_OR)
TTNN_BINARY_OP_TENSOR_UINT32_BITWISE(bitwise_or, BITWISE_OR)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(bitwise_xor, BITWISE_XOR)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE(bitwise_xor, BITWISE_XOR)
TTNN_BINARY_OP_TENSOR_UINT32_BITWISE(bitwise_xor, BITWISE_XOR)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(bitwise_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE(bitwise_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(bitwise_right_shift, RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE(bitwise_right_shift, RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE(logical_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE(logical_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR(xlogy, XLOGY)
TTNN_BINARY_OP_TENSOR_SCALAR(xlogy, XLOGY)
Tensor hypot(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt);
Tensor isclose(
    const Tensor& input_a,
    const Tensor& input_b,
    float rtol,
    float atol,
    bool equal_nan,
    const std::optional<MemoryConfig>& output_mem_config = std::nullopt);

template <typename InputBType>
ttnn::Tensor operator+(const ttnn::Tensor& lhs, InputBType rhs) {
    return add(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator-(const ttnn::Tensor& lhs, InputBType rhs) {
    return subtract(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator*(const ttnn::Tensor& lhs, InputBType rhs) {
    return multiply(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator==(const ttnn::Tensor& lhs, InputBType rhs) {
    return eq(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator!=(const ttnn::Tensor& lhs, InputBType rhs) {
    return ne(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator>(const ttnn::Tensor& lhs, InputBType rhs) {
    return gt(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator>=(const ttnn::Tensor& lhs, InputBType rhs) {
    return ge(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator<(const ttnn::Tensor& lhs, InputBType rhs) {
    return lt(lhs, rhs);
}

template <typename InputBType>
ttnn::Tensor operator<=(const ttnn::Tensor& lhs, InputBType rhs) {
    return le(lhs, rhs);
}

}  // namespace ttnn

#undef TTNN_BINARY_OP_TENSOR_TENSOR
#undef TTNN_BINARY_OP_TENSOR_SCALAR
#undef TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE
#undef TTNN_BINARY_OP_TENSOR_INT32_BITWISE
#undef TTNN_BINARY_OP_TENSOR_UINT32_BITWISE
#undef TTNN_BINARY_OP_INPLACE
#undef TTNN_BINARY_OP_INPLACE_RELATIONAL
#undef TTNN_BINARY_OP_INPLACE_INVOKE

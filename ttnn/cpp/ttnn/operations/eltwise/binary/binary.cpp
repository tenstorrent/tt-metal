
// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <enchantum/enchantum.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-logger/tt-logger.hpp>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/repeat/repeat.hpp"
#include "ttnn/operations/data_movement/squeeze/squeeze.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/binary_ng_utils.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"

// Implementation macros for binary operations (must match declarations in binary.hpp)
#define TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(NAME, OP_TYPE)                             \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        const Tensor& rhs,                                                           \
        const std::optional<const DataType>& output_dtype,                           \
        const std::optional<MemoryConfig>& memory_config,                            \
        const std::optional<Tensor>& output,                                         \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            output_dtype,                                                            \
            memory_config,                                                           \
            output,                                                                  \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }

#define TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(NAME, OP_TYPE)                                                \
    Tensor NAME(                                                                                              \
        const Tensor& lhs,                                                                                    \
        const Tensor& rhs,                                                                                    \
        const std::optional<const DataType>& output_dtype,                                                    \
        const std::optional<MemoryConfig>& memory_config,                                                     \
        const std::optional<Tensor>& output,                                                                  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,                          \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,                           \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,                           \
        const std::optional<CoreRangeSet>& sub_core_grids,                                                    \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                                      \
        const std::optional<Tensor> lhs_cast =                                                                \
            lhs.dtype() == DataType::UINT8 ? ttnn::typecast(lhs, DataType::UINT16) : std::optional<Tensor>{}; \
        const Tensor& a = lhs_cast.has_value() ? *lhs_cast : lhs;                                             \
        const std::optional<Tensor> rhs_cast =                                                                \
            rhs.dtype() == DataType::UINT8 ? ttnn::typecast(rhs, DataType::UINT16) : std::optional<Tensor>{}; \
        const Tensor& b = rhs_cast.has_value() ? *rhs_cast : rhs;                                             \
        return ttnn::detail::invoke_binary_ng(                                                                \
            a,                                                                                                \
            b,                                                                                                \
            operations::binary::BinaryOpType::OP_TYPE,                                                        \
            output_dtype,                                                                                     \
            memory_config,                                                                                    \
            output,                                                                                           \
            post_activations,                                                                                 \
            lhs_activations,                                                                                  \
            rhs_activations,                                                                                  \
            /*fast_and_approximate_mode*/ false,                                                              \
            sub_core_grids,                                                                                   \
            sub_device_id);                                                                                   \
    }

#define TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(NAME, OP_TYPE)                                                \
    Tensor NAME(                                                                                              \
        const Tensor& lhs,                                                                                    \
        operations::unary::ScalarVariant rhs,                                                                 \
        const std::optional<const DataType>& output_dtype,                                                    \
        const std::optional<MemoryConfig>& memory_config,                                                     \
        const std::optional<Tensor>& output,                                                                  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,                          \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,                           \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,                           \
        const std::optional<CoreRangeSet>& sub_core_grids,                                                    \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                                      \
        const std::optional<Tensor> lhs_cast =                                                                \
            lhs.dtype() == DataType::UINT8 ? ttnn::typecast(lhs, DataType::UINT16) : std::optional<Tensor>{}; \
        const Tensor& a = lhs_cast.has_value() ? *lhs_cast : lhs;                                             \
        return ttnn::detail::invoke_binary_ng(                                                                \
            a,                                                                                                \
            rhs,                                                                                              \
            operations::binary::BinaryOpType::OP_TYPE,                                                        \
            output_dtype,                                                                                     \
            memory_config,                                                                                    \
            output,                                                                                           \
            post_activations,                                                                                 \
            lhs_activations,                                                                                  \
            rhs_activations,                                                                                  \
            /*fast_and_approximate_mode*/ false,                                                              \
            sub_core_grids,                                                                                   \
            sub_device_id);                                                                                   \
    }

// Scalar-first compares use the unary integer kernels, which accept INT32 and UINT32 only.
// Tensor-tensor and tensor-scalar uint8 compares still cast to uint16 and run through binary_ng.
#define TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(NAME, OP_TYPE)                                    \
    Tensor NAME(                                                                                 \
        operations::unary::ScalarVariant lhs,                                                    \
        const Tensor& rhs,                                                                       \
        const std::optional<const DataType>& dtype,                                              \
        const std::optional<MemoryConfig>& memory_config,                                        \
        const std::optional<Tensor>& output) {                                                   \
        TT_FATAL(                                                                                \
            rhs.dtype() != DataType::UINT8 && rhs.dtype() != DataType::UINT16,                   \
            "Scalar-first {} does not support {}; integer tensors must be INT32 or UINT32.",     \
            #NAME,                                                                               \
            enchantum::to_string(rhs.dtype()));                                                  \
        return operations::binary::relational_binary<operations::binary::BinaryOpType::OP_TYPE>( \
            lhs, rhs, dtype, memory_config, output);                                             \
    }

// scalar OP tensor. Operands are passed to the primitive swapped, because slot a must hold a
// tensor, and scalar_is_lhs tells the kernel to read them in the caller's order. MODE is the op's own
// fast_and_approximate_mode policy, spelled at each instantiation rather than baked into two
// near-identical macros: it is the one thing that differs per op, and the one thing that has
// drifted from the tensor-first overloads before.
#define TTNN_BINARY_OP_SCALAR_TENSOR_IMPL(NAME, OP_TYPE, MODE)                       \
    Tensor NAME(                                                                     \
        operations::unary::ScalarVariant lhs,                                        \
        const Tensor& rhs,                                                           \
        const std::optional<const DataType>& output_dtype,                           \
        const std::optional<MemoryConfig>& memory_config,                            \
        const std::optional<Tensor>& output,                                         \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<bool>& fast_and_approximate_mode,                        \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            rhs,                                                                     \
            lhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            output_dtype,                                                            \
            memory_config,                                                           \
            output,                                                                  \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            MODE,                                                                    \
            sub_core_grids,                                                          \
            sub_device_id,                                                           \
            /*scalar_is_lhs=*/true);                                                 \
    }

#define TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(NAME, OP_TYPE)                             \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        operations::unary::ScalarVariant rhs,                                        \
        const std::optional<const DataType>& output_dtype,                           \
        const std::optional<MemoryConfig>& memory_config,                            \
        const std::optional<Tensor>& output,                                         \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            output_dtype,                                                            \
            memory_config,                                                           \
            output,                                                                  \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }

#define TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX_IMPL(NAME, OP_TYPE)                    \
    Tensor NAME(                                                                        \
        const Tensor& lhs,                                                              \
        const Tensor& rhs,                                                              \
        const std::optional<const DataType>& output_dtype,                              \
        const std::optional<MemoryConfig>& memory_config,                               \
        const std::optional<Tensor>& output,                                            \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,    \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,     \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,     \
        const std::optional<bool>& fast_and_approximate_mode,                           \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                \
        return ttnn::detail::invoke_binary_ng(                                          \
            lhs,                                                                        \
            rhs,                                                                        \
            operations::binary::BinaryOpType::OP_TYPE,                                  \
            output_dtype,                                                               \
            memory_config,                                                              \
            output,                                                                     \
            post_activations,                                                           \
            lhs_activations,                                                            \
            rhs_activations,                                                            \
            ttnn::detail::resolve_fast_and_approximate_mode(fast_and_approximate_mode), \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }

#define TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX_IMPL(NAME, OP_TYPE)                    \
    Tensor NAME(                                                                        \
        const Tensor& lhs,                                                              \
        operations::unary::ScalarVariant rhs,                                           \
        const std::optional<const DataType>& output_dtype,                              \
        const std::optional<MemoryConfig>& memory_config,                               \
        const std::optional<Tensor>& output,                                            \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,    \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,     \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,     \
        const std::optional<bool>& fast_and_approximate_mode,                           \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                \
        return ttnn::detail::invoke_binary_ng(                                          \
            lhs,                                                                        \
            rhs,                                                                        \
            operations::binary::BinaryOpType::OP_TYPE,                                  \
            output_dtype,                                                               \
            memory_config,                                                              \
            output,                                                                     \
            post_activations,                                                           \
            lhs_activations,                                                            \
            rhs_activations,                                                            \
            ttnn::detail::resolve_fast_and_approximate_mode(fast_and_approximate_mode), \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }

#define TTNN_BINARY_OP_INPLACE_FAST_APPROX_IMPL(NAME, OP_TYPE)                          \
    Tensor NAME(                                                                        \
        const Tensor& lhs,                                                              \
        const Tensor& rhs,                                                              \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,    \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,     \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,     \
        std::optional<bool> fast_and_approximate_mode,                                  \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                \
        return ttnn::detail::invoke_binary_ng(                                          \
            lhs,                                                                        \
            rhs,                                                                        \
            operations::binary::BinaryOpType::OP_TYPE,                                  \
            std::nullopt,                                                               \
            std::nullopt,                                                               \
            lhs,                                                                        \
            post_activations,                                                           \
            lhs_activations,                                                            \
            rhs_activations,                                                            \
            ttnn::detail::resolve_fast_and_approximate_mode(fast_and_approximate_mode), \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }                                                                                   \
    Tensor NAME(                                                                        \
        const Tensor& lhs,                                                              \
        operations::unary::ScalarVariant rhs,                                           \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,    \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,     \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,     \
        std::optional<bool> fast_and_approximate_mode,                                  \
        const std::optional<CoreRangeSet>& sub_core_grids,                              \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                \
        return ttnn::detail::invoke_binary_ng(                                          \
            lhs,                                                                        \
            rhs,                                                                        \
            operations::binary::BinaryOpType::OP_TYPE,                                  \
            std::nullopt,                                                               \
            std::nullopt,                                                               \
            lhs,                                                                        \
            post_activations,                                                           \
            lhs_activations,                                                            \
            rhs_activations,                                                            \
            ttnn::detail::resolve_fast_and_approximate_mode(fast_and_approximate_mode), \
            sub_core_grids,                                                             \
            sub_device_id);                                                             \
    }

#define TTNN_BINARY_OP_INPLACE_IMPL(NAME, OP_TYPE)                                   \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        const Tensor& rhs,                                                           \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            std::nullopt,                                                            \
            std::nullopt,                                                            \
            lhs,                                                                     \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }                                                                                \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        operations::unary::ScalarVariant rhs,                                        \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            std::nullopt,                                                            \
            std::nullopt,                                                            \
            lhs,                                                                     \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }

#define TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(NAME, OP_TYPE)                                             \
    Tensor NAME(                                                                                          \
        const Tensor& lhs,                                                                                \
        const Tensor& rhs,                                                                                \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,                      \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,                       \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,                       \
        const std::optional<CoreRangeSet>& sub_core_grids,                                                \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                                  \
        return operations::binary::inplace_relational_binary<operations::binary::BinaryOpType::OP_TYPE>(  \
            lhs, rhs, post_activations, lhs_activations, rhs_activations, sub_core_grids, sub_device_id); \
    }                                                                                                     \
    Tensor NAME(                                                                                          \
        const Tensor& lhs,                                                                                \
        operations::unary::ScalarVariant rhs,                                                             \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,                      \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,                       \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,                       \
        const std::optional<CoreRangeSet>& sub_core_grids,                                                \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                                  \
        return operations::binary::inplace_relational_binary<operations::binary::BinaryOpType::OP_TYPE>(  \
            lhs, rhs, post_activations, lhs_activations, rhs_activations, sub_core_grids, sub_device_id); \
    }

#define TTNN_BINARY_OP_INPLACE_INVOKE_IMPL(NAME, OP_TYPE)                            \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        const Tensor& rhs,                                                           \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            std::nullopt,                                                            \
            std::nullopt,                                                            \
            lhs,                                                                     \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }                                                                                \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        operations::unary::ScalarVariant rhs,                                        \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            std::nullopt,                                                            \
            std::nullopt,                                                            \
            lhs,                                                                     \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }

#define TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(NAME, OP_TYPE)                     \
    Tensor NAME(                                                                     \
        const Tensor& lhs,                                                           \
        const Tensor& rhs,                                                           \
        const std::optional<MemoryConfig>& memory_config,                            \
        const std::optional<Tensor>& output,                                         \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations, \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,  \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,  \
        const std::optional<CoreRangeSet>& sub_core_grids,                           \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {             \
        return ttnn::detail::invoke_binary_ng(                                       \
            lhs,                                                                     \
            rhs,                                                                     \
            operations::binary::BinaryOpType::OP_TYPE,                               \
            std::nullopt,                                                            \
            memory_config,                                                           \
            output,                                                                  \
            post_activations,                                                        \
            lhs_activations,                                                         \
            rhs_activations,                                                         \
            /*fast_and_approximate_mode*/ false,                                     \
            sub_core_grids,                                                          \
            sub_device_id);                                                          \
    }

#define TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(NAME, OP_TYPE)                                            \
    Tensor NAME(                                                                                           \
        const Tensor& lhs,                                                                                 \
        int32_t rhs,                                                                                       \
        const std::optional<MemoryConfig>& memory_config,                                                  \
        const std::optional<Tensor>& output,                                                               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,                       \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,                        \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,                        \
        const std::optional<CoreRangeSet>& sub_core_grids,                                                 \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                                   \
        ttnn::detail::validate_bitwise_scalar(operations::unary::UnaryOpType::OP_TYPE, lhs, rhs);          \
        /* Fast path: unary SFPU handles scalar bitwise/shift directly with no activations. */             \
        if (!sub_device_id.has_value() && post_activations.empty() && lhs_activations.empty() &&           \
            rhs_activations.empty()) {                                                                     \
            return ttnn::unary_with_int32_param(                                                           \
                operations::unary::UnaryOpType::OP_TYPE, lhs, rhs, memory_config, output, sub_core_grids); \
        }                                                                                                  \
        /* Fallback: binary_ng tensor-scalar variant supports activations and sub_device_id. */            \
        return ttnn::detail::invoke_binary_ng(                                                             \
            lhs,                                                                                           \
            rhs,                                                                                           \
            operations::binary::BinaryOpType::OP_TYPE,                                                     \
            std::nullopt,                                                                                  \
            memory_config,                                                                                 \
            output,                                                                                        \
            post_activations,                                                                              \
            lhs_activations,                                                                               \
            rhs_activations,                                                                               \
            /*fast_and_approximate_mode*/ false,                                                           \
            sub_core_grids,                                                                                \
            sub_device_id);                                                                                \
    }

#define TTNN_BINARY_OP_TENSOR_UINT32_BITWISE_IMPL(NAME, OP_TYPE)                                  \
    Tensor detail::NAME##_uint32_scalar(                                                          \
        const Tensor& lhs,                                                                        \
        uint32_t rhs,                                                                             \
        const std::optional<MemoryConfig>& memory_config,                                         \
        const std::optional<Tensor>& output,                                                      \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,              \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,               \
        ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,               \
        const std::optional<CoreRangeSet>& sub_core_grids,                                        \
        const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {                          \
        if (rhs <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {                  \
            return ttnn::NAME(                                                                    \
                lhs,                                                                              \
                static_cast<int32_t>(rhs),                                                        \
                memory_config,                                                                    \
                output,                                                                           \
                post_activations,                                                                 \
                lhs_activations,                                                                  \
                rhs_activations,                                                                  \
                sub_core_grids,                                                                   \
                sub_device_id);                                                                   \
        }                                                                                         \
        ttnn::detail::validate_bitwise_scalar(operations::unary::UnaryOpType::OP_TYPE, lhs, rhs); \
        if (!sub_device_id.has_value() && post_activations.empty() && lhs_activations.empty() &&  \
            rhs_activations.empty()) {                                                            \
            return ttnn::unary_with_int32_param(                                                  \
                operations::unary::UnaryOpType::OP_TYPE,                                          \
                lhs,                                                                              \
                std::bit_cast<int32_t>(rhs),                                                      \
                memory_config,                                                                    \
                output,                                                                           \
                sub_core_grids);                                                                  \
        }                                                                                         \
        return ttnn::detail::invoke_binary_ng(                                                    \
            lhs,                                                                                  \
            rhs,                                                                                  \
            operations::binary::BinaryOpType::OP_TYPE,                                            \
            std::nullopt,                                                                         \
            memory_config,                                                                        \
            output,                                                                               \
            post_activations,                                                                     \
            lhs_activations,                                                                      \
            rhs_activations,                                                                      \
            /*fast_and_approximate_mode*/ false,                                                  \
            sub_core_grids,                                                                       \
            sub_device_id);                                                                       \
    }

namespace ttnn::operations::binary::detail {

inline Tensor to_dtype(const Tensor& input, DataType dtype) {
    if (input.dtype() == dtype) {
        return input;
    }

    return ttnn::typecast(input, dtype);
}

inline float to_dtype(float input, [[maybe_unused]] DataType dtype) { return input; }
inline unary::ScalarVariant to_dtype(unary::ScalarVariant input, [[maybe_unused]] DataType dtype) { return input; }

inline bool is_block_format(DataType dtype) {
    using enum DataType;
    switch (dtype) {
        case BFLOAT4_B:
        case BFLOAT8_B: return true;
        default: return false;
    }
}

inline bool is_layout_or_scalar(const Tensor& input, Layout layout) { return input.layout() == layout; }

inline bool is_layout_or_scalar([[maybe_unused]] float input, [[maybe_unused]] Layout layout) { return true; }
inline bool is_layout_or_scalar([[maybe_unused]] unary::ScalarVariant input, [[maybe_unused]] Layout layout) {
    return true;
}

inline Tensor to_layout(
    const Tensor& input, Layout layout, const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt) {
    if (detail::is_layout_or_scalar(input, layout)) {
        return input;
    }

    // A sharded tensor is converted where its shards live; the tilize/untilize factories reject a grid for it.
    return ttnn::to_layout(
        input, layout, std::nullopt, std::nullopt, input.is_sharded() ? std::nullopt : sub_core_grids);
}

inline float to_layout(
    float input,
    [[maybe_unused]] Layout layout,
    [[maybe_unused]] const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt) {
    return input;
}
inline unary::ScalarVariant to_layout(
    unary::ScalarVariant input,
    [[maybe_unused]] Layout layout,
    [[maybe_unused]] const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt) {
    return input;
}

constexpr bool is_associative(BinaryOpType op) {
    return op == BinaryOpType::ADD || op == BinaryOpType::MUL || op == BinaryOpType::EQ || op == BinaryOpType::NE ||
           op == BinaryOpType::LOGICAL_AND || op == BinaryOpType::LOGICAL_OR || op == BinaryOpType::LOGADDEXP ||
           op == BinaryOpType::LOGADDEXP2 || op == BinaryOpType::LOGICAL_XOR || op == BinaryOpType::MAXIMUM ||
           op == BinaryOpType::MINIMUM || op == BinaryOpType::GCD || op == BinaryOpType::LCM;
}

// Tensor - Scalar
inline Tensor binary_impl(
    operations::binary::BinaryOpType binary_op_type,
    const ttnn::Tensor& lhs,
    const float rhs,
    const std::optional<const DataType>& dtype = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt) {
    auto output_tensor = lhs;
    if (binary_op_type == BinaryOpType::GT) {
        output_tensor = ttnn::gt_unary(lhs, rhs, memory_config, output);
    } else if (binary_op_type == BinaryOpType::LT) {
        output_tensor = ttnn::lt_unary(lhs, rhs, memory_config, output);
    } else if (binary_op_type == BinaryOpType::NE) {
        output_tensor = ttnn::ne_unary(lhs, rhs, memory_config, output);
    } else if (binary_op_type == BinaryOpType::GE) {
        output_tensor = ttnn::ge_unary(lhs, rhs, memory_config, output);
    } else if (binary_op_type == BinaryOpType::LE) {
        output_tensor = ttnn::le_unary(lhs, rhs, memory_config, output);
    } else if (binary_op_type == BinaryOpType::EQ) {
        output_tensor = ttnn::eq_unary(lhs, rhs, memory_config, output);
    } else {
        TT_THROW("Unsupported operation");
    }
    if (dtype.has_value()) {
        output_tensor = ttnn::typecast(output_tensor, *dtype, std::nullopt, output);
    }
    return output_tensor;
}

// Scalar - Tensor. Flip to the tensor-scalar compare so an integer subtract cannot wrap.
// s >= t is t <= s, s <= t is t >= s, and s == t is t == s.
inline Tensor binary_impl(
    operations::binary::BinaryOpType binary_op_type,
    const unary::ScalarVariant lhs,
    const ttnn::Tensor& rhs,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output = std::nullopt) {
    if (binary_op_type == BinaryOpType::GE) {
        return ttnn::le_unary(rhs, lhs, memory_config, output);
    }
    if (binary_op_type == BinaryOpType::LE) {
        return ttnn::ge_unary(rhs, lhs, memory_config, output);
    }
    if (binary_op_type == BinaryOpType::EQ) {
        return ttnn::eq_unary(rhs, lhs, memory_config, output);
    }
    // s > t is t < s.
    if (binary_op_type == BinaryOpType::GT) {
        return ttnn::lt_unary(rhs, lhs, memory_config, output);
    }
    if (binary_op_type == BinaryOpType::LT) {
        return ttnn::gt_unary(rhs, lhs, memory_config, output);
    }
    if (binary_op_type == BinaryOpType::NE) {
        return ttnn::ne_unary(rhs, lhs, memory_config, output);
    }

    TT_THROW("Unsupported operation");
}

inline auto preprocess_inputs(BinaryOpType binary_op_type, Tensor a, Tensor b) {
    // TODO: #7731 (Remove calls to repeat)
    constexpr auto repeat_smaller = [](const Tensor& first, Tensor& second) {
        const auto& first_shape = first.logical_shape();
        const auto& second_shape = second.logical_shape();
        // repeats second if it is smaller
        if (first_shape.rank() == 4 and second_shape.rank() == 4 and first_shape[0] > second_shape[0]) {
            TT_FATAL(second_shape[0] == 1, "Dimension trying to broadcast is not equal to 1");
            Shape repeats(std::array<uint32_t, 4>{first_shape[0], 1, 1, 1});
            second = ttnn::repeat(second, repeats);
        }
        // repeats second if it is smaller
        if (first_shape.rank() >= 3 and second_shape.rank() >= 3 and first_shape[-3] > second_shape[-3]) {
            TT_FATAL(second_shape[-3] == 1, "Dimension trying to broadcast is not equal to 1");
            int rank_a = first_shape.rank();
            std::vector<uint32_t> repeat_dim(rank_a, 1);
            repeat_dim[rank_a - 3] = first_shape[rank_a - 3];
            Shape repeats(repeat_dim);
            second = ttnn::repeat(second, repeats);
        }
    };

    repeat_smaller(a, b);
    repeat_smaller(b, a);

    // Swap tensors if a needs to be broadcasted to b
    if (detail::is_associative(binary_op_type) and a.logical_volume() < b.logical_volume()) {
        return std::make_tuple(b, a);
    }

    return std::make_tuple(a, b);
}

inline auto any_sharded_block_format(const Tensor& a, const auto& b) {
    if (a.is_sharded() and is_block_format(a.dtype())) {
        return true;
    }

    if constexpr (requires { b.is_sharded(); }) {
        if (b.is_sharded() and is_block_format(b.dtype())) {
            return true;
        }
    }

    return false;
}

inline auto any_subtile_broadcasted_block_format(const Tensor& a, const auto& b) {
    if constexpr (requires { b.logical_shape(); }) {
        const auto& a_shape = a.logical_shape();
        const auto& b_shape = b.logical_shape();

        if (is_block_format(a.dtype()) &&
            ((a_shape[-2] == 1 && b_shape[-2] > 1) || (a_shape[-1] == 1 && b_shape[-1] > 1))) {
            return true;
        }

        if (is_block_format(b.dtype()) &&
            ((b_shape[-2] == 1 && a_shape[-2] > 1) || (b_shape[-1] == 1 && a_shape[-1] > 1))) {
            return true;
        }
    }

    return false;
}

}  // namespace ttnn::operations::binary::detail

namespace ttnn::detail {

inline auto invoke_binary_ng_impl(
    const Tensor& lhs,
    const auto& rhs,
    operations::binary::BinaryOpType binary_op_type,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    bool scalar_is_lhs = false) {
    const auto a_dtype = lhs.dtype();
    const DataType b_dtype = [&] {
        if constexpr (requires { rhs.dtype(); }) {
            return rhs.dtype();
        } else {
            return a_dtype;
        }
    }();
    const auto output_preallocated = output.has_value();
    const auto is_32bit_int = [](DataType dt) { return dt == DataType::INT32 || dt == DataType::UINT32; };
    const bool is_float_arith = (binary_op_type == operations::binary::BinaryOpType::DIV) ||
                                (binary_op_type == operations::binary::BinaryOpType::MUL);
    // pack_scalar_runtime_arg encodes the scalar with a static_cast to int32_t/uint32_t, which is
    // faithful only for a finite integer inside the destination's range. Fractional values are
    // truncated, and out-of-range or non-finite ones are undefined: measured before this check,
    // inf reached an int32 kernel as INT32_MIN and 2^32 reached a uint32 one as 0, both silently.

    // A float scalar cannot survive pack_scalar_runtime_arg against a 32-bit integer tensor: it is
    // cast to int32/uint32 there, so 2.5 arrives as 2 and 0.5 as 0, silently. The tensor-tensor path
    // below already handles the equivalent mismatch by promoting for DIV/MUL and rejecting for the
    // rest; do the same for a scalar rather than truncating it.
    //
    // Promotion keys off the scalar's type, not its value, which is what torch does and what
    // ttnn::div already does for its rounding modes (promote_int32_scalar_input). Deciding by value
    // would keep 2.0 on the integer path and so keep int32 results exact past 2^24, where float32's
    // 24-bit mantissa cannot represent them -- but it would also make the output dtype depend on a
    // runtime value, and it costs nothing to give up: an integer scalar stays on the integer path
    // in either scheme, so multiply(int32_tensor, 2) is still exact above 2^24. 2.0 says float, and
    // returning float is the honest answer to it.
    const bool scalar_needs_promotion = [&] {
        if constexpr (requires { rhs.dtype(); }) {
            return false;
        } else {
            return is_float_arith && is_32bit_int(a_dtype) && std::holds_alternative<float>(rhs);
        }
    }();

    const auto is_integer_division = (binary_op_type == operations::binary::BinaryOpType::DIV) &&
                                     (a_dtype == DataType::INT32) && (b_dtype == DataType::INT32) &&
                                     !scalar_needs_promotion;
    if (is_integer_division) {
        // For integer division, output dtype should be float32
        if (dtype.has_value() || output_preallocated) {
            auto temp_dtype = output_preallocated ? output->dtype() : *dtype;
            TT_FATAL(temp_dtype == DataType::FLOAT32, "For integer division, supported output dtype is FLOAT32");
        }
    }

    // The promoted result is floating point. Writing it into an integer output (an in-place op such as
    // multiply_(int32_tensor, 1.5), or an explicit integer dtype / output_tensor) would truncate it
    // silently; torch refuses the same call ("result type Float can't be cast to the desired output type").
    if (scalar_needs_promotion) {
        const auto is_integer_dtype = [](DataType dt) { return !tt::tt_metal::is_floating_point(dt); };
        std::optional<DataType> requested_output_dtype;
        if (output_preallocated) {
            requested_output_dtype = output->dtype();
        } else if (dtype.has_value()) {
            requested_output_dtype = *dtype;
        }
        TT_FATAL(
            !requested_output_dtype.has_value() || !is_integer_dtype(*requested_output_dtype),
            "Binary: an integer {} tensor with a floating scalar gives a floating result, which cannot be written to "
            "an integer {} output; pass an integer scalar or a floating output",
            a_dtype,
            *requested_output_dtype);
    }

    // Mixed float x 32-bit-integer arithmetic: binary_ng has no value conversion for a mismatched
    // integer operand, so its raw bits are reinterpreted as float when the integer CB is unpacked in
    // fp32 mode, producing inf / garbage (e.g. div(bf16, uint32) -> inf). Promote the integer operand
    // to the floating compute dtype, matching PyTorch type promotion and the existing UINT8->UINT16 and
    // integer-division handling. Scoped to DIV/MUL, the arithmetic ops where this corruption occurs.
    const auto float_promote_target = [](DataType float_dtype) {
        return float_dtype == DataType::FLOAT32 ? DataType::FLOAT32 : DataType::BFLOAT16;
    };
    std::optional<Tensor> lhs_promoted;
    std::optional<Tensor> rhs_promoted;
    if constexpr (!requires { rhs.dtype(); }) {
        if (scalar_needs_promotion) {
            log_debug(
                tt::LogOp,
                "Binary: typecasting lhs from integer dtype {} to {} to match the floating scalar operand",
                a_dtype,
                DataType::FLOAT32);
            lhs_promoted = ttnn::typecast(lhs, DataType::FLOAT32);
        } else if (is_32bit_int(a_dtype) && std::holds_alternative<float>(rhs)) {
            // ADD/SUB and friends reject a mixed int/float tensor pair rather than promoting, so a
            // scalar they cannot represent has to be rejected too instead of being truncated.
            const float scalar_value = std::get<float>(rhs);
            TT_FATAL(
                operations::binary::utils::scalar_fits_integer_dtype(scalar_value, a_dtype),
                "Binary operation {} with a {} tensor cannot represent the scalar {}: only a finite integer within "
                "the range of {} survives being packed as one, and this value would be changed silently. Typecast "
                "the input to a floating-point dtype first.",
                binary_op_type,
                a_dtype,
                scalar_value,
                a_dtype);
        } else if (operations::binary::utils::is_8bit_wrapping_op(binary_op_type, a_dtype)) {
            const float scalar_value = std::visit([](auto v) { return static_cast<float>(v); }, rhs);
            TT_FATAL(
                operations::binary::utils::scalar_fits_integer_dtype(scalar_value, a_dtype),
                "Binary operation {} with a {} tensor cannot represent the scalar {}: only an integer within the "
                "range of {} is accepted. Typecast the input to a wider or floating-point dtype first.",
                binary_op_type,
                a_dtype,
                scalar_value,
                a_dtype);
        }
    }
    if constexpr (requires { rhs.dtype(); }) {
        if (is_float_arith) {
            if (is_32bit_int(a_dtype) && tt::tt_metal::is_floating_point(b_dtype)) {
                const auto target = float_promote_target(b_dtype);
                log_debug(
                    tt::LogOp,
                    "Binary: typecasting lhs from integer dtype {} to {} to match floating rhs dtype {}",
                    a_dtype,
                    target,
                    b_dtype);
                lhs_promoted = ttnn::typecast(lhs, target);
            } else if (is_32bit_int(b_dtype) && tt::tt_metal::is_floating_point(a_dtype)) {
                const auto target = float_promote_target(a_dtype);
                log_debug(
                    tt::LogOp,
                    "Binary: typecasting rhs from integer dtype {} to {} to match floating lhs dtype {}",
                    b_dtype,
                    target,
                    a_dtype);
                rhs_promoted = ttnn::typecast(rhs, target);
            }
        }
    }
    const std::optional<DataType> requested_dtype =
        output_preallocated ? std::optional<DataType>{output->dtype()} : std::optional<DataType>{dtype};
    const bool widen_uint16 = [&] {
        using enum operations::binary::BinaryOpType;
        switch (binary_op_type) {
            case ADD:
            case SUB:
            case MUL:
            case EQ:
            case NE:
            case GT:
            case GE:
            case LT:
            case LE:
            case LOGICAL_AND:
            case LOGICAL_OR:
            case LOGICAL_XOR:
            case MAXIMUM:
            case MINIMUM: return true;
            default: return false;
        }
    }();
    if (widen_uint16 && a_dtype == DataType::UINT16 && b_dtype == DataType::UINT16 && requested_dtype.has_value() &&
        (is_32bit_int(*requested_dtype) || *requested_dtype == DataType::FLOAT32)) {
        const bool unsigned_result =
            *requested_dtype == DataType::UINT32 ||
            (*requested_dtype == DataType::FLOAT32 && (binary_op_type == operations::binary::BinaryOpType::MUL ||
                                                       binary_op_type == operations::binary::BinaryOpType::ADD));
        const auto wide = unsigned_result ? DataType::UINT32 : DataType::INT32;
        lhs_promoted = ttnn::typecast(lhs, wide);
        if constexpr (requires { rhs.dtype(); }) {
            rhs_promoted = ttnn::typecast(rhs, wide);
        }
    }
    const Tensor& lhs_eff = lhs_promoted.has_value() ? *lhs_promoted : lhs;
    decltype(auto) rhs_eff = [&]() -> decltype(auto) {
        if constexpr (requires { rhs.dtype(); }) {
            return (rhs_promoted.has_value() ? *rhs_promoted : rhs);
        } else {
            return (rhs);
        }
    }();

    // When an integer operand is promoted and no explicit output dtype is requested, the result should
    // follow the promoted (floating) type rather than the original integer dtype of lhs.
    const auto out_dtype = output_preallocated ? output->dtype() : dtype.value_or(lhs_eff.dtype());

    if (dtype.has_value() && output_preallocated) {
        TT_FATAL(*dtype == out_dtype, "If both output dtype and output tensor are provided, their dtypes should match");
    }

    // RM is never BFLOAT8 or BFLOAT4 so we can assume it goes in here.

    const auto input_a_rm = operations::binary::detail::is_layout_or_scalar(lhs_eff, Layout::ROW_MAJOR);
    const auto input_b_rm = operations::binary::detail::is_layout_or_scalar(rhs_eff, Layout::ROW_MAJOR);
    const auto input_a_sharded = lhs_eff.memory_config().is_sharded();
    const auto input_b_sharded = [&]() {
        if constexpr (requires { rhs_eff.memory_config(); }) {
            return rhs_eff.memory_config().is_sharded();
        } else {
            return false;
        }
    }();
    // we don't support to_layout with optional output tensor
    TT_FATAL(
        !(output_preallocated && input_a_rm && input_b_rm),
        "Optional output tensor with Row Major input is not supported right now for Elementwise operations");
    // The two prim::binary_ng overloads take different trailing parameters: the tensor-tensor one
    // ends with isclose's rtol/atol/equal_nan, the scalar one with scalar_is_lhs. No single call
    // can satisfy both, and while these were two separate call sites the flag was passed on one and
    // forgotten on the other. This lambda is the only place either overload is invoked.
    auto dispatch = [&](const auto& a,
                        const auto& b,
                        DataType dispatch_dtype,
                        const std::optional<Tensor>& out,
                        const std::optional<MemoryConfig>& dispatch_memory_config) {
        if constexpr (requires { b.dtype(); }) {
            return ttnn::prim::binary_ng(
                a,
                b,
                binary_op_type,
                dispatch_dtype,
                dispatch_memory_config,
                out,
                fast_and_approximate_mode,
                lhs_activations,
                rhs_activations,
                post_activations,
                std::nullopt,
                sub_core_grids,
                sub_device_id);
        } else {
            return ttnn::prim::binary_ng(
                a,
                b,
                binary_op_type,
                dispatch_dtype,
                dispatch_memory_config,
                out,
                fast_and_approximate_mode,
                lhs_activations,
                rhs_activations,
                post_activations,
                std::nullopt,
                sub_core_grids,
                sub_device_id,
                scalar_is_lhs);
        }
    };

    // A 32-bit output turns on the 32-bit Dest, and on the way there a bfloat16 NaN becomes the infinity of its
    // sign, so the comparison sees +-inf. Compare at bfloat16 and cast the 0/1 result instead.
    const bool bf16_compare_to_32bit = [&] {
        using enum operations::binary::BinaryOpType;
        const bool is_compare = binary_op_type == EQ || binary_op_type == NE || binary_op_type == GT ||
                                binary_op_type == GE || binary_op_type == LT || binary_op_type == LE;
        // A scalar is packed in lhs's dtype, so it is bfloat16 here too.
        const bool rhs_bf16 = [&] {
            if constexpr (requires { rhs_eff.dtype(); }) {
                return rhs_eff.dtype() == DataType::BFLOAT16;
            } else {
                return true;
            }
        }();
        // Without explicit grids, binary_ng runs on the first sub-device and typecast on the whole grid, so the
        // cast must not run when those differ.
        const auto default_grids_match = [&] {
            if (sub_core_grids.has_value() || sub_device_id.has_value()) {
                return true;
            }
            auto* device = lhs_eff.device();
            const auto grid = device->compute_with_storage_grid_size();
            const auto workers = device->worker_cores(
                tt::tt_metal::HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().front());
            return workers.num_cores() == grid.x * grid.y;
        };
        // typecast writes a preallocated output page by page, so it must have the intermediate's exact logical
        // shape, default tile and default padding. binary_ng also accepts extra leading 1s, other tiles and
        // custom padding; those keep the direct path.
        const auto output_fits_cast = [&] {
            if (!output_preallocated) {
                return true;
            }
            const auto rhs_shape = [&] {
                if constexpr (requires { rhs_eff.logical_shape(); }) {
                    return rhs_eff.logical_shape();
                } else {
                    return ttnn::Shape{};
                }
            }();
            const tt::tt_metal::TensorSpec default_spec(
                output->logical_shape(),
                tt::tt_metal::TensorLayout(out_dtype, tt::tt_metal::PageConfig(Layout::TILE), output->memory_config()));
            return output->layout() == Layout::TILE && output->tensor_spec().tile() == tt::tt_metal::Tile() &&
                   output->padded_shape() == default_spec.padded_shape() &&
                   output->logical_shape() ==
                       operations::binary_ng::compute_broadcasted_output(lhs_eff.logical_shape(), rhs_shape);
        };
        return is_compare && lhs_eff.dtype() == DataType::BFLOAT16 && rhs_bf16 &&
               (out_dtype == DataType::FLOAT32 || is_32bit_int(out_dtype)) && lhs_activations.empty() &&
               rhs_activations.empty() && post_activations.empty() && default_grids_match() && output_fits_cast();
    }();
    // The cast takes the intermediate's memory config, which carries the shard spec binary_ng resolved. A
    // preallocated output gives the intermediate its memory config and receives the cast.
    const auto compare_then_cast = [&](const auto& a, const auto& b, const std::optional<CoreRangeSet>& cast_grids) {
        const auto intermediate = dispatch(
            a,
            b,
            DataType::BFLOAT16,
            std::nullopt,
            output_preallocated ? std::optional<MemoryConfig>{output->memory_config()} : memory_config);
        const auto cast_memory_config =
            output_preallocated ? std::nullopt : std::optional<MemoryConfig>{intermediate.memory_config()};
        return ttnn::typecast(intermediate, out_dtype, cast_memory_config, output, cast_grids);
    };

    if (input_a_rm and input_b_rm and not input_a_sharded and not input_b_sharded) {
        // is_layout_or_scalar reports a scalar as row-major, so a scalar first operand reaches here too.
        // typecast takes no sub_core_grids for a row-major input.
        if (bf16_compare_to_32bit && !sub_core_grids.has_value() && !sub_device_id.has_value()) {
            return compare_then_cast(lhs_eff, rhs_eff, std::nullopt);
        }
        return dispatch(lhs_eff, rhs_eff, out_dtype, output, memory_config);
    }
    // A BFLOAT8_B / BFLOAT4_B pack shares one exponent per 16-lane block of a row, padding included. When a logical
    // width is not a multiple of 16 and the op is inf or nan at the zero padding (a division by it, or an activation
    // such as reciprocal), that value sets the exponent of the last block and its real lanes are packed as 0.
    // Input activations (and the reciprocal fast DIV applies to b) are packed into intermediates in the input's
    // format, so such an input is widened to BFLOAT16 first.
    const auto tiled_a = operations::binary::detail::to_layout(lhs_eff, Layout::TILE, sub_core_grids);
    auto cast_sub_core_grids = sub_core_grids;
    if (sub_device_id.has_value()) {
        cast_sub_core_grids =
            tiled_a.device()->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, *sub_device_id);
    }
    const bool is_div = binary_op_type == operations::binary::BinaryOpType::DIV;
    const auto widen_if_non_finite_at_padding = [&](const auto& t, bool non_finite) {
        if constexpr (requires { t.dtype(); }) {
            if (non_finite && t.layout() == Layout::TILE && is_block_float(t.dtype()) &&
                t.logical_shape()[-1] % tt::constants::FACE_WIDTH != 0) {
                return ttnn::typecast(t, DataType::BFLOAT16, std::nullopt, std::nullopt, cast_sub_core_grids);
            }
        }
        return t;
    };
    // Unset resolves to false for DIV, as in binary_ng's kernel selection.
    const bool fast_div = is_div && fast_and_approximate_mode.value_or(false);
    const auto input_a = widen_if_non_finite_at_padding(
        tiled_a,
        (fast_div && scalar_is_lhs) ||
            std::ranges::any_of(lhs_activations, operations::unary::utils::is_non_finite_at_zero));
    const auto input_b = widen_if_non_finite_at_padding(
        operations::binary::detail::to_layout(rhs_eff, Layout::TILE, sub_core_grids),
        (fast_div && !scalar_is_lhs) ||
            std::ranges::any_of(rhs_activations, operations::unary::utils::is_non_finite_at_zero));

    // The output is packed the same way, so it is produced as BFLOAT16 (FLOAT32 for an FLOAT32 input) and the
    // typecast zeroes the padding first.
    // DIV_FLOOR / DIV_TRUNC also divide by b but are INT32 only.
    const bool divides_by_rhs = is_div || binary_op_type == operations::binary::BinaryOpType::REMAINDER ||
                                binary_op_type == operations::binary::BinaryOpType::FMOD;
    const bool divides_by_padding = divides_by_rhs && ((requires { input_b.logical_shape(); }) || scalar_is_lhs);
    const bool non_finite_at_padding =
        divides_by_padding || std::ranges::any_of(lhs_activations, operations::unary::utils::is_non_finite_at_zero) ||
        std::ranges::any_of(rhs_activations, operations::unary::utils::is_non_finite_at_zero) ||
        std::ranges::any_of(post_activations, operations::unary::utils::is_non_finite_at_zero);
    const uint32_t out_width = [&] {
        const uint32_t a_width = input_a.logical_shape()[-1];
        if constexpr (requires { input_b.logical_shape(); }) {
            return a_width == 1 ? input_b.logical_shape()[-1] : a_width;
        } else {
            return a_width;
        }
    }();
    auto result = [&] {
        if (bf16_compare_to_32bit) {
            return compare_then_cast(input_a, input_b, cast_sub_core_grids);
        }
        if (non_finite_at_padding && is_block_float(out_dtype) && out_width % tt::constants::FACE_WIDTH != 0) {
            const auto intermediate_memory_config =
                output.has_value() ? std::optional<MemoryConfig>{output->memory_config()} : memory_config;
            const bool fp32_input = input_a.dtype() == DataType::FLOAT32 || [&] {
                if constexpr (requires { input_b.dtype(); }) {
                    return input_b.dtype() == DataType::FLOAT32;
                } else {
                    return false;
                }
            }();
            const auto intermediate = dispatch(
                input_a,
                input_b,
                fp32_input ? DataType::FLOAT32 : DataType::BFLOAT16,
                std::nullopt,
                intermediate_memory_config);
            return ttnn::typecast(intermediate, out_dtype, memory_config, output, cast_sub_core_grids);
        }
        return dispatch(input_a, input_b, out_dtype, output, memory_config);
    }();

    // if both inputs are in row major, convert the output to row major
    // since there's no consensus here, avoiding the conversion if we have an excuse to is likely the best option
    // since it leads to better perf
    if (input_a_rm and input_b_rm) {
        return operations::binary::detail::to_layout(result, Layout::ROW_MAJOR, sub_core_grids);
    }

    return result;
}

Tensor invoke_binary_ng(
    const Tensor& lhs,
    const Tensor& rhs,
    operations::binary::BinaryOpType binary_op_type,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return invoke_binary_ng_impl(
        lhs,
        rhs,
        binary_op_type,
        dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}

Tensor invoke_binary_ng(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    operations::binary::BinaryOpType binary_op_type,
    const std::optional<const DataType>& dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    bool scalar_is_lhs) {
    return invoke_binary_ng_impl(
        lhs,
        rhs,
        binary_op_type,
        dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id,
        scalar_is_lhs);
}

bool resolve_fast_and_approximate_mode(const std::optional<bool>& fast_and_approximate_mode) {
    // ADD/SUB/RSUB keep the FPU kernel as their default, so an unset flag means `true`.
    return fast_and_approximate_mode.value_or(true);
}

Tensor invoke_binary_ng_isclose(
    const Tensor& lhs,
    const Tensor& rhs,
    float rtol,
    float atol,
    bool equal_nan,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    const auto fa = lhs.dtype() == DataType::INT32 ? ttnn::typecast(lhs, DataType::FLOAT32) : lhs;
    const auto fb = rhs.dtype() == DataType::INT32 ? ttnn::typecast(rhs, DataType::FLOAT32) : rhs;

    const auto input_a_rm = fa.layout() == Layout::ROW_MAJOR;
    const auto input_b_rm = fb.layout() == Layout::ROW_MAJOR;
    const auto input_a_sharded = fa.memory_config().is_sharded();
    const auto input_b_sharded = fb.memory_config().is_sharded();

    using BinaryOpType = ttnn::operations::binary_ng::BinaryOpType;

    if (input_a_rm && input_b_rm && !input_a_sharded && !input_b_sharded) {
        return ttnn::prim::binary_ng(
            fa,
            fb,
            BinaryOpType::ISCLOSE,
            std::nullopt,
            memory_config,
            output,
            std::nullopt,
            {},
            {},
            {},
            std::nullopt,
            sub_core_grids,
            std::nullopt,
            rtol,
            atol,
            equal_nan);
    }

    const auto input_a = operations::binary::detail::to_layout(fa, Layout::TILE, sub_core_grids);
    const auto input_b = operations::binary::detail::to_layout(fb, Layout::TILE, sub_core_grids);
    auto result = ttnn::prim::binary_ng(
        input_a,
        input_b,
        BinaryOpType::ISCLOSE,
        std::nullopt,
        memory_config,
        output,
        std::nullopt,
        {},
        {},
        {},
        std::nullopt,
        sub_core_grids,
        std::nullopt,
        rtol,
        atol,
        equal_nan);

    // if both inputs are in row major, convert the output to row major
    // since there's no consensus here, avoiding the conversion if we have an excuse to is likely the best option
    // since it leads to better perf
    if (input_a_rm && input_b_rm) {
        return operations::binary::detail::to_layout(result, Layout::ROW_MAJOR, sub_core_grids);
    }
    return result;
}

// The scalar of bitwise_and/or/xor must be representable in the input dtype; shift amounts are not checked here.
static void validate_bitwise_scalar(operations::unary::UnaryOpType op_type, const Tensor& lhs, int64_t rhs) {
    using operations::unary::UnaryOpType;
    if (op_type != UnaryOpType::BITWISE_AND && op_type != UnaryOpType::BITWISE_OR &&
        op_type != UnaryOpType::BITWISE_XOR) {
        return;
    }
    if (lhs.dtype() == DataType::INT32) {
        TT_FATAL(
            rhs >= std::numeric_limits<int32_t>::min() && rhs <= std::numeric_limits<int32_t>::max(),
            "{} on an INT32 tensor requires a scalar in [-2147483648, 2147483647], got {}.",
            enchantum::to_string(op_type),
            rhs);
    } else if (lhs.dtype() == DataType::UINT32) {
        TT_FATAL(
            rhs >= 0 && rhs <= std::numeric_limits<uint32_t>::max(),
            "{} on a UINT32 tensor requires a scalar in [0, 4294967295], got {}.",
            enchantum::to_string(op_type),
            rhs);
    } else if (lhs.dtype() == DataType::UINT16) {
        TT_FATAL(
            rhs >= 0 && rhs <= std::numeric_limits<uint16_t>::max(),
            "{} on a UINT16 tensor requires a scalar in [0, 65535], got {}.",
            enchantum::to_string(op_type),
            rhs);
    }
}

}  // namespace ttnn::detail

namespace ttnn::operations::binary {

template <BinaryOpType binary_op_type>
Tensor relational_binary(
    const ttnn::Tensor& lhs,
    unary::ScalarVariant rhs,
    const std::optional<const DataType>& dtype,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        binary_op_type,
        dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        /*fast_and_approximate_mode*/ false,
        sub_core_grids,
        sub_device_id);
}

// scalar - tensor combination not available on Pytorch for this op
template <BinaryOpType binary_op_type>
Tensor relational_binary(
    const unary::ScalarVariant lhs,
    const ttnn::Tensor& rhs,
    const std::optional<const DataType>& /*dtype*/,
    const std::optional<ttnn::MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    return detail::binary_impl(binary_op_type, lhs, rhs, memory_config, output);
}

namespace {

std::optional<CoreRangeSet> resolve_inplace_comparison_cores(
    const Tensor& lhs,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    if (sub_device_id.has_value()) {
        TT_FATAL(!sub_core_grids.has_value(), "Specify either sub_core_grids or sub_device_id");
        return lhs.device()->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, *sub_device_id);
    }
    return sub_core_grids;
}

Tensor widen_uint8_comparison_input(const Tensor& input, const std::optional<CoreRangeSet>& cores) {
    // Sharded typecast executes on the input's shard grid.
    return ttnn::typecast(
        input, DataType::UINT16, input.memory_config(), std::nullopt, input.is_sharded() ? std::nullopt : cores);
}

Tensor write_uint8_comparison_result(Tensor result, const Tensor& lhs, const std::optional<CoreRangeSet>& cores) {
    while (result.logical_shape().rank() > lhs.logical_shape().rank() && result.logical_shape()[0] == 1) {
        result = ttnn::squeeze(result, 0);
    }
    result = detail::to_layout(result, lhs.layout(), cores);
    return ttnn::typecast(result, DataType::UINT8, std::nullopt, lhs, lhs.is_sharded() ? std::nullopt : cores);
}

}  // namespace

template <BinaryOpType binary_op_type>
Tensor inplace_relational_binary(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    const bool widen_lhs = lhs.dtype() == DataType::UINT8;
    const bool widen_rhs = rhs.dtype() == DataType::UINT8;
    const auto cores =
        widen_lhs || widen_rhs ? resolve_inplace_comparison_cores(lhs, sub_core_grids, sub_device_id) : std::nullopt;
    const std::optional<Tensor> rhs_cast =
        widen_rhs ? widen_uint8_comparison_input(rhs, cores) : std::optional<Tensor>{};
    const Tensor& comparison_rhs = rhs_cast.has_value() ? *rhs_cast : rhs;
    if (widen_lhs) {
        const Tensor result = ttnn::detail::invoke_binary_ng(
            widen_uint8_comparison_input(lhs, cores),
            comparison_rhs,
            binary_op_type,
            std::nullopt,
            lhs.memory_config(),
            std::nullopt,
            post_activations,
            lhs_activations,
            rhs_activations,
            /*fast_and_approximate_mode*/ false,
            sub_core_grids,
            sub_device_id);
        return write_uint8_comparison_result(result, lhs, cores);
    }
    return ttnn::detail::invoke_binary_ng(
        lhs,
        comparison_rhs,
        binary_op_type,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        /*fast_and_approximate_mode*/ false,
        sub_core_grids,
        sub_device_id);
}

template <BinaryOpType binary_op_type>
Tensor inplace_relational_binary(
    const ttnn::Tensor& lhs,
    unary::ScalarVariant rhs,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    if (lhs.dtype() == DataType::UINT8) {
        const auto value = std::visit([](auto v) { return static_cast<double>(v); }, rhs);
        TT_FATAL(
            std::isfinite(value) && value >= 0.0 && value <= std::numeric_limits<uint16_t>::max() &&
                std::trunc(value) == value,
            "In-place UINT8 comparison requires a scalar exactly representable as UINT16");
        const auto cores = resolve_inplace_comparison_cores(lhs, sub_core_grids, sub_device_id);
        const Tensor result = relational_binary<binary_op_type>(
            widen_uint8_comparison_input(lhs, cores),
            rhs,
            std::nullopt,
            lhs.memory_config(),
            std::nullopt,
            post_activations,
            lhs_activations,
            rhs_activations,
            sub_core_grids,
            sub_device_id);
        return write_uint8_comparison_result(result, lhs, cores);
    }
    return relational_binary<binary_op_type>(
        lhs,
        rhs,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        sub_core_grids,
        sub_device_id);
}

template <BinaryOpType binary_op_type>
Tensor inplace_mul_operation_with_fast_approx(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    std::optional<bool> fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    bool is_block_fmt_inp = (is_block_float(lhs.dtype()) || is_block_float(rhs.dtype()));
    bool fast_and_approx = is_block_fmt_inp ? true : fast_and_approximate_mode.value_or(false);
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        binary_op_type,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approx,
        sub_core_grids,
        sub_device_id);
}

template <BinaryOpType binary_op_type>
Tensor inplace_mul_operation_with_fast_approx(
    const ttnn::Tensor& lhs,
    unary::ScalarVariant rhs,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    std::optional<bool> fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    bool is_block_fmt_inp = (is_block_float(lhs.dtype()));
    bool fast_and_approx = is_block_fmt_inp ? true : fast_and_approximate_mode.value_or(false);
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        binary_op_type,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approx,
        sub_core_grids,
        sub_device_id);
}

template <BinaryOpType binary_op_type>
Tensor binary_operation_addalpha(
    const Tensor& lhs,
    const Tensor& rhs,
    float alpha,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    TT_FATAL(
        tt::tt_metal::is_floating_point(lhs.dtype()) && tt::tt_metal::is_floating_point(rhs.dtype()),
        "addalpha requires floating-point inputs, got {} and {}",
        lhs.dtype(),
        rhs.dtype());
    ttsl::SmallVector<unary::EltwiseUnaryWithParam> rhs_activations{{unary::UnaryOpType::MUL_UNARY_SFPU, alpha}};
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::ADD,
        std::nullopt,
        memory_config,
        output,
        {},
        {},
        rhs_activations,
        // Keep the FPU kernel: ADD/SUB honour this flag, and addalpha/subalpha do not expose it.
        /*fast_and_approximate_mode*/ true,
        std::nullopt);
}

template <BinaryOpType binary_op_type>
Tensor binary_operation_subalpha(
    const Tensor& lhs,
    const Tensor& rhs,
    float alpha,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    TT_FATAL(
        tt::tt_metal::is_floating_point(lhs.dtype()) && tt::tt_metal::is_floating_point(rhs.dtype()),
        "subalpha requires floating-point inputs, got {} and {}",
        lhs.dtype(),
        rhs.dtype());
    ttsl::SmallVector<unary::EltwiseUnaryWithParam> rhs_activations{{unary::UnaryOpType::MUL_UNARY_SFPU, alpha}};
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::SUB,
        std::nullopt,
        memory_config,
        output,
        {},
        {},
        rhs_activations,
        // Keep the FPU kernel: ADD/SUB honour this flag, and addalpha/subalpha do not expose it.
        /*fast_and_approximate_mode*/ true,
        std::nullopt);
}

template <BinaryOpType binary_op_type>
Tensor where_operation_with_scalar(
    const Tensor& condition,
    const Tensor& true_false_tensor,
    unary::ScalarVariant scalar_value,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    constexpr ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> none{};
    return ttnn::prim::binary_ng(
        condition,
        true_false_tensor,
        binary_op_type,
        std::nullopt,
        memory_config,
        optional_output_tensor,
        false,         // fast_and_approximate_mode
        none,          // lhs_activations
        none,          // rhs_activations
        none,          // post_activations
        scalar_value,  // scalar
        sub_core_grids,
        sub_device_id);
}

template Tensor where_operation_with_scalar<BinaryOpType::WHERE_TST>(
    const Tensor&,
    const Tensor&,
    unary::ScalarVariant,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);
template Tensor where_operation_with_scalar<BinaryOpType::WHERE_TTS>(
    const Tensor&,
    const Tensor&,
    unary::ScalarVariant,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    const std::optional<CoreRangeSet>&,
    const std::optional<tt::tt_metal::SubDeviceId>&);

}  // namespace ttnn::operations::binary

namespace ttnn {

TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX_IMPL(add, ADD)
TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX_IMPL(add, ADD)
TTNN_BINARY_OP_SCALAR_TENSOR_IMPL(add, ADD, ttnn::detail::resolve_fast_and_approximate_mode(fast_and_approximate_mode))
TTNN_BINARY_OP_INPLACE_FAST_APPROX_IMPL(add_, ADD)
TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX_IMPL(subtract, SUB)
TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX_IMPL(subtract, SUB)
TTNN_BINARY_OP_SCALAR_TENSOR_IMPL(
    subtract, SUB, ttnn::detail::resolve_fast_and_approximate_mode(fast_and_approximate_mode))
TTNN_BINARY_OP_INPLACE_FAST_APPROX_IMPL(subtract_, SUB)
TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(eq, EQ)
TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(eq, EQ)
TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(eq, EQ)
TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(ne, NE)
TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(ne, NE)
TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(ne, NE)
TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(ge, GE)
TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(ge, GE)
TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(ge, GE)
TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(gt, GT)
TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(gt, GT)
TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(gt, GT)
TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(le, LE)
TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(le, LE)
TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(le, LE)
TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL(lt, LT)
TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL(lt, LT)
TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL(lt, LT)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(logical_and, LOGICAL_AND)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(logical_and, LOGICAL_AND)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(logical_or, LOGICAL_OR)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(logical_or, LOGICAL_OR)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(logical_xor, LOGICAL_XOR)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(logical_xor, LOGICAL_XOR)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(ldexp, LDEXP)

namespace {
// A scalar exponent s in [-126, 127] makes 2^s a normal multiplier, so ldexp(a, s) = a * 2^s is a host-side multiply,
// as cheap as the EXP2-and-multiply it replaces; an integer s is exact, a fractional one rounds 2^s once more. Returns
// nothing where the fused kernel, which rounds once, is used instead: an s outside that range or non-finite, a 2^s
// that rounds to 1 in the tensor's format although s is not 0 (the multiply would then drop the scale entirely, and
// with it the overflow of a near-maximal a), a non-floating-point tensor, activations, or a float32 output from a
// narrower input.
std::optional<float> ldexp_scalar_multiplier(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const DataType output_dtype,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations) {
    if (!tt::tt_metal::is_floating_point(lhs.dtype()) || !post_activations.empty() || !lhs_activations.empty() ||
        !rhs_activations.empty() || (output_dtype == DataType::FLOAT32 && lhs.dtype() != DataType::FLOAT32)) {
        return std::nullopt;
    }
    const double s = std::visit([](auto value) { return static_cast<double>(value); }, rhs);
    if (!(s >= -126.0 && s <= 127.0)) {
        return std::nullopt;
    }
    // A block-float multiply runs on the FPU, which turns an overflowing product into 0 instead of inf.
    if (is_block_float(lhs.dtype()) && s > 0.0) {
        return std::nullopt;
    }
    // A non-integer s > 0 has an inexact multiplier, whose rounding can put a product on the wrong side of the
    // overflow boundary: (207/128) * 2^127 * 2^0.3 rounds to the largest bfloat16, but times bfloat16(2^0.3) it
    // overflows. The fused kernel rounds those products once.
    if (s > 0.0 && s != std::floor(s)) {
        return std::nullopt;
    }
    const auto multiplier = static_cast<float>(std::exp2(s));
    // The multiplier is packed as float32 for a float32 tensor and as bfloat16 (round to nearest even) otherwise.
    const uint32_t bits = std::bit_cast<uint32_t>(multiplier);
    const uint32_t packed =
        lhs.dtype() == DataType::FLOAT32 ? bits : (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    if (s != 0.0 && packed == std::bit_cast<uint32_t>(1.0f)) {
        return std::nullopt;
    }
    return multiplier;
}

}  // namespace

Tensor ldexp(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    const DataType result_dtype = output.has_value() ? output->dtype() : output_dtype.value_or(lhs.dtype());
    if (const auto multiplier =
            ldexp_scalar_multiplier(lhs, rhs, result_dtype, post_activations, lhs_activations, rhs_activations)) {
        return ttnn::multiply(
            lhs,
            *multiplier,
            output_dtype,
            memory_config,
            output,
            {},
            {},
            {},
            std::nullopt,
            sub_core_grids,
            sub_device_id);
    }
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::LDEXP,
        output_dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        /*fast_and_approximate_mode*/ false,
        sub_core_grids,
        sub_device_id);
}

Tensor ldexp_(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::LDEXP,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        /*fast_and_approximate_mode*/ false,
        sub_core_grids,
        sub_device_id);
}

Tensor ldexp_(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    if (const auto multiplier =
            ldexp_scalar_multiplier(lhs, rhs, lhs.dtype(), post_activations, lhs_activations, rhs_activations)) {
        return ttnn::multiply_(lhs, *multiplier, {}, {}, {}, std::nullopt, sub_core_grids, sub_device_id);
    }
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::LDEXP,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        /*fast_and_approximate_mode*/ false,
        sub_core_grids,
        sub_device_id);
}
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(logaddexp, LOGADDEXP)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(logaddexp, LOGADDEXP)
TTNN_BINARY_OP_INPLACE_IMPL(logaddexp_, LOGADDEXP)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(logaddexp2, LOGADDEXP2)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(logaddexp2, LOGADDEXP2)
TTNN_BINARY_OP_INPLACE_IMPL(logaddexp2_, LOGADDEXP2)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(squared_difference, SQUARED_DIFFERENCE)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(squared_difference, SQUARED_DIFFERENCE)
TTNN_BINARY_OP_INPLACE_IMPL(squared_difference_, SQUARED_DIFFERENCE)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(logical_right_shift, LOGICAL_RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(logical_right_shift, LOGICAL_RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(bitwise_and, BITWISE_AND)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(bitwise_and, BITWISE_AND)
TTNN_BINARY_OP_TENSOR_UINT32_BITWISE_IMPL(bitwise_and, BITWISE_AND)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(bitwise_or, BITWISE_OR)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(bitwise_or, BITWISE_OR)
TTNN_BINARY_OP_TENSOR_UINT32_BITWISE_IMPL(bitwise_or, BITWISE_OR)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(bitwise_xor, BITWISE_XOR)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(bitwise_xor, BITWISE_XOR)
TTNN_BINARY_OP_TENSOR_UINT32_BITWISE_IMPL(bitwise_xor, BITWISE_XOR)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(bitwise_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(bitwise_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(bitwise_right_shift, RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(bitwise_right_shift, RIGHT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL(logical_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL(logical_left_shift, LEFT_SHIFT)
TTNN_BINARY_OP_TENSOR_TENSOR_IMPL(xlogy, XLOGY)
TTNN_BINARY_OP_TENSOR_SCALAR_IMPL(xlogy, XLOGY)

Tensor divide(
    const Tensor& lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::DIV,
        output_dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}
Tensor divide(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::DIV,
        output_dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}
Tensor divide_(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    std::optional<bool> fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::DIV,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}
Tensor divide_(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    std::optional<bool> fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::DIV,
        std::nullopt,
        std::nullopt,
        lhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}
namespace {

// Fused SFPU ops for multiply(activation(gate), up), one row per op, board and form of the activation's call.
struct FusedActivationRoute {
    operations::unary::UnaryOpType gate_activation;
    // The activation's one parameter, where it selects a mode of the same function (GELU_TANH's fast form); none
    // for the plain call.
    std::optional<float> gate_parameter;
    operations::binary::BinaryOpType op;
    tt::ARCH arch;
};

constexpr std::array fused_activation_routes{
    FusedActivationRoute{
        operations::unary::UnaryOpType::GELU_TANH,
        std::nullopt,
        operations::binary::BinaryOpType::GEGLU_TANH,
        tt::ARCH::BLACKHOLE},
    FusedActivationRoute{
        operations::unary::UnaryOpType::GELU_TANH,
        0.0f,
        operations::binary::BinaryOpType::GEGLU_TANH,
        tt::ARCH::BLACKHOLE},
    FusedActivationRoute{
        operations::unary::UnaryOpType::GELU_TANH,
        1.0f,
        operations::binary::BinaryOpType::GEGLU_TANH,
        tt::ARCH::BLACKHOLE},
    FusedActivationRoute{
        operations::unary::UnaryOpType::SILU,
        std::nullopt,
        operations::binary::BinaryOpType::SILU_GLU,
        tt::ARCH::BLACKHOLE},
};

struct FusedActivationOperands {
    operations::binary::BinaryOpType op;
    bool lhs_is_gate;
};

std::optional<FusedActivationOperands> fused_activation_operands(
    const Tensor& lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode) {
    // The kernels read BF16 data in DEST: BFLOAT16 tiles, and BFLOAT8_B tiles, which unpack to BF16. The packer
    // stores the BF16 result in either.
    const auto bf16_dest = [](DataType dtype) { return dtype == DataType::BFLOAT16 || dtype == DataType::BFLOAT8_B; };
    if (lhs.device() == nullptr || lhs.dtype() != rhs.dtype() || !bf16_dest(lhs.dtype()) ||
        !bf16_dest(output_dtype.value_or(lhs.dtype())) || output.has_value() || !post_activations.empty() ||
        fast_and_approximate_mode.value_or(false)) {
        return std::nullopt;
    }
    const auto arch = lhs.device()->arch();
    const auto routed = [arch](
                            ttsl::Span<const operations::unary::EltwiseUnaryWithParam> gate,
                            ttsl::Span<const operations::unary::EltwiseUnaryWithParam> up)
        -> std::optional<operations::binary::BinaryOpType> {
        if (gate.size() != 1 || !up.empty()) {
            return std::nullopt;
        }
        const auto parameter = gate[0].get_param_as<float>(0);
        const bool one_parameter = parameter.has_value() && !gate[0].get_param_as<float>(1).has_value();
        for (const auto& route : fused_activation_routes) {
            const bool same_call = route.gate_parameter.has_value()
                                       ? one_parameter && *parameter == *route.gate_parameter
                                       : !gate[0].has_parameter();
            if (route.gate_activation == gate[0].type() && route.arch == arch && same_call) {
                return route.op;
            }
        }
        return std::nullopt;
    };
    if (const auto op = routed(lhs_activations, rhs_activations)) {
        return FusedActivationOperands{*op, true};
    }
    // Operand A sets the output's placement when memory_config is unset, so the swapped order needs equal ones.
    if (memory_config.has_value() || lhs.memory_config() == rhs.memory_config()) {
        if (const auto op = routed(rhs_activations, lhs_activations)) {
            return FusedActivationOperands{*op, false};
        }
    }
    return std::nullopt;
}

}  // namespace

Tensor multiply(
    const Tensor& lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    if (const auto fused = fused_activation_operands(
            lhs,
            rhs,
            output_dtype,
            memory_config,
            output,
            post_activations,
            lhs_activations,
            rhs_activations,
            fast_and_approximate_mode)) {
        return ttnn::detail::invoke_binary_ng(
            fused->lhs_is_gate ? lhs : rhs,
            fused->lhs_is_gate ? rhs : lhs,
            fused->op,
            output_dtype,
            memory_config,
            std::nullopt,
            {},
            {},
            {},
            std::nullopt,
            sub_core_grids,
            sub_device_id);
    }
    bool is_block_fmt_inp = (is_block_float(lhs.dtype()) || is_block_float(rhs.dtype()));
    bool fast_and_approx = is_block_fmt_inp ? true : fast_and_approximate_mode.value_or(false);
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::MUL,
        output_dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approx,
        sub_core_grids,
        sub_device_id);
}
Tensor multiply(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    bool is_block_fmt_inp = (is_block_float(lhs.dtype()));
    bool fast_and_approx = is_block_fmt_inp ? true : fast_and_approximate_mode.value_or(false);
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::MUL,
        output_dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approx,
        sub_core_grids,
        sub_device_id);
}
Tensor multiply(const Tensor& lhs, const Tensor& rhs, bool fast_and_approximate_mode) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::MUL,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        {},
        {},
        {},
        fast_and_approximate_mode,
        std::nullopt);
}
Tensor multiply(const Tensor& lhs, operations::unary::ScalarVariant rhs, bool fast_and_approximate_mode) {
    return ttnn::detail::invoke_binary_ng(
        lhs,
        rhs,
        operations::binary::BinaryOpType::MUL,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        {},
        {},
        {},
        fast_and_approximate_mode,
        std::nullopt);
}
Tensor multiply(
    operations::unary::ScalarVariant lhs,
    const Tensor& rhs,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    const std::optional<bool>& fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    // Block-float arithmetic runs on the FPU only, so the tensor's format forces the mode
    // here exactly as it does for the other operand orders. Not shared with the scalar-first
    // macro because MUL is the only op with this override.
    bool is_block_fmt_inp = (is_block_float(rhs.dtype()));
    bool fast_and_approx = is_block_fmt_inp ? true : fast_and_approximate_mode.value_or(false);
    return ttnn::detail::invoke_binary_ng(
        rhs,
        lhs,
        operations::binary::BinaryOpType::MUL,
        output_dtype,
        memory_config,
        output,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approx,
        sub_core_grids,
        sub_device_id,
        /*scalar_is_lhs=*/true);
}
TTNN_BINARY_OP_SCALAR_TENSOR_IMPL(divide, DIV, fast_and_approximate_mode)
Tensor multiply_(
    const Tensor& lhs,
    const Tensor& rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    std::optional<bool> fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return operations::binary::inplace_mul_operation_with_fast_approx<operations::binary::BinaryOpType::MUL>(
        lhs,
        rhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}
Tensor multiply_(
    const Tensor& lhs,
    operations::unary::ScalarVariant rhs,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> post_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const operations::unary::EltwiseUnaryWithParam> rhs_activations,
    std::optional<bool> fast_and_approximate_mode,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    return operations::binary::inplace_mul_operation_with_fast_approx<operations::binary::BinaryOpType::MUL>(
        lhs,
        rhs,
        post_activations,
        lhs_activations,
        rhs_activations,
        fast_and_approximate_mode,
        sub_core_grids,
        sub_device_id);
}
TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(gt_, GT)
TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(ge_, GE)
TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(le_, LE)
TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(lt_, LT)
TTNN_BINARY_OP_INPLACE_INVOKE_IMPL(logical_and_, LOGICAL_AND)
TTNN_BINARY_OP_INPLACE_INVOKE_IMPL(logical_or_, LOGICAL_OR)
TTNN_BINARY_OP_INPLACE_INVOKE_IMPL(logical_xor_, LOGICAL_XOR)
TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(eq_, EQ)
TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL(ne_, NE)
TTNN_BINARY_OP_INPLACE_FAST_APPROX_IMPL(rsub_, RSUB)
TTNN_BINARY_OP_INPLACE_INVOKE_IMPL(bias_gelu_, BIAS_GELU)
#undef TTNN_BINARY_OP_TENSOR_TENSOR_IMPL
#undef TTNN_BINARY_OP_FLOAT_TENSOR_UINT8_IMPL
#undef TTNN_BINARY_OP_TENSOR_SCALAR_UINT8_IMPL
#undef TTNN_BINARY_OP_TENSOR_TENSOR_UINT8_IMPL
#undef TTNN_BINARY_OP_TENSOR_SCALAR_IMPL
#undef TTNN_BINARY_OP_TENSOR_TENSOR_BITWISE_IMPL
#undef TTNN_BINARY_OP_TENSOR_INT32_BITWISE_IMPL
#undef TTNN_BINARY_OP_TENSOR_UINT32_BITWISE_IMPL
#undef TTNN_BINARY_OP_INPLACE_IMPL
#undef TTNN_BINARY_OP_INPLACE_RELATIONAL_IMPL
#undef TTNN_BINARY_OP_INPLACE_INVOKE_IMPL
#undef TTNN_BINARY_OP_TENSOR_TENSOR_FAST_APPROX_IMPL
#undef TTNN_BINARY_OP_TENSOR_SCALAR_FAST_APPROX_IMPL
#undef TTNN_BINARY_OP_INPLACE_FAST_APPROX_IMPL
Tensor addalpha(
    const Tensor& lhs,
    const Tensor& rhs,
    float alpha,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    return operations::binary::binary_operation_addalpha<operations::binary::BinaryOpType::ADDALPHA>(
        lhs, rhs, alpha, memory_config, output);
}
Tensor subalpha(
    const Tensor& lhs,
    const Tensor& rhs,
    float alpha,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    return operations::binary::binary_operation_subalpha<operations::binary::BinaryOpType::SUBALPHA>(
        lhs, rhs, alpha, memory_config, output);
}
Tensor hypot(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor) {
    return ttnn::detail::invoke_binary_ng(
        input_tensor_a,
        input_tensor_b,
        operations::binary::BinaryOpType::HYPOT,
        std::nullopt,
        memory_config,
        optional_output_tensor,
        {},
        {},
        {},
        /*fast_and_approximate_mode*/ false,
        std::nullopt);
}

Tensor isclose(
    const Tensor& input_a,
    const Tensor& input_b,
    float rtol,
    float atol,
    bool equal_nan,
    const std::optional<MemoryConfig>& output_mem_config) {
    return ttnn::detail::invoke_binary_ng_isclose(
        input_a, input_b, rtol, atol, equal_nan, output_mem_config, std::nullopt);
}

}  // namespace ttnn

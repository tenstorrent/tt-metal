// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ternary.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <span>
#include <utility>
#include <variant>
#include <cstdint>
#include <limits>
#include <mutex>

#include <enchantum/enchantum.hpp>
#include <fmt/ranges.h>

#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/binary_ng_utils.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "device/ternary_device_operation.hpp"
#include "device/ternary_op_utils.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/unsqueeze/unsqueeze.hpp"
#include "ternary_composite_op.hpp"

using namespace ttnn::operations::ternary;

namespace ttnn::operations::ternary {

namespace ternary_utils {

inline bool have_same_shape(const Tensor& a, const Tensor& b) { return (a.logical_shape() == b.logical_shape()); }

inline bool typecast_predicate(const Tensor& predicate, const Tensor& t_true, const Tensor& t_false) {
    return !is_floating_point(predicate.dtype()) && is_floating_point(t_true.dtype()) &&
           is_floating_point(t_false.dtype());
}

inline bool typecast_predicate(const Tensor& predicate, const Tensor& b) {
    return !is_floating_point(predicate.dtype()) && is_floating_point(b.dtype());
}

// Helper function to determine output dtype
inline std::optional<DataType> determine_output_dtype(
    const std::optional<Tensor>& output, const std::optional<DataType>& default_dtype) {
    return output.has_value() ? std::optional<DataType>(output->dtype()) : default_dtype;
}

// Helper function to determine memory config
inline MemoryConfig determine_memory_config(
    const std::optional<MemoryConfig>& memory_config, const MemoryConfig& default_config) {
    return memory_config.value_or(default_config);
}

// Helper function to determine memory config for broadcast operations
// This properly adjusts the shard spec when the output shape differs from the input tensor's shape
inline MemoryConfig determine_memory_config_for_broadcast(
    const std::optional<MemoryConfig>& memory_config, const Tensor& sharded_tensor, const ttnn::Shape& other_shape) {
    if (memory_config.has_value()) {
        return *memory_config;
    }
    // If the sharded tensor's memory config is sharded, adjust the shard spec for the broadcast output shape
    if (sharded_tensor.memory_config().is_sharded()) {
        return ttnn::operations::binary_ng::compute_mem_config_actual(sharded_tensor, other_shape);
    }
    return sharded_tensor.memory_config();
}

// Single entry point for the native ternary LLK path.  The ops on that path differ only in
// the TernaryOpType they dispatch with and in which of the two trailing operands is a
// scalar, so `where`, `mac` and anything ported later share this call instead of spelling
// out prim::ternary once per variant.
template <TernaryOpType op_type, typename ValueB, typename ValueC>
Tensor invoke_ternary_llk(
    const Tensor& input_tensor_a,
    const ValueB& value_b,
    const ValueC& value_c,
    const std::optional<DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return ttnn::prim::ternary(
        op_type, input_tensor_a, value_b, value_c, output_dtype, memory_config, output, sub_core_grids);
}

}  // namespace ternary_utils

namespace {

// Functions will be enabled in future when porting more ops to the ternary infra
// inline bool is_sharded(const Tensor& t) { return t.memory_config().is_sharded(); }
// inline bool is_sharded(const std::optional<MemoryConfig>& mc) { return mc.has_value() && mc->is_sharded(); }
// inline bool is_sharded(const std::optional<Tensor>& t) { return t.has_value() && t->memory_config().is_sharded(); }
inline bool is_invalid_bcast(const ttnn::operations::ternary::TernaryBroadcastType& broadcast_type) {
    return broadcast_type == ttnn::operations::ternary::TernaryBroadcastType::INVALID_BCAST;
}

inline bool is_integer_dtype(DataType dtype) {
    return dtype == DataType::INT32 || dtype == DataType::UINT32 || dtype == DataType::UINT16 ||
           dtype == DataType::UINT8;
}

// Dtypes each op computes correctly on, through either its LLK kernel or its composite fallback.
// Kernels without an integer path read integer data as float bit patterns instead of failing,
// so anything not listed here must be rejected before dispatch.
std::span<const DataType> supported_dtypes(TernaryOpType op_type) {
    using enum DataType;
    static constexpr std::array where_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B, INT32, UINT32, UINT16, UINT8};
    // The LERP kernel has no UINT32 path: a UINT32 dispatch compiles but returns zeros.
    static constexpr std::array lerp_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B, INT32, UINT16, UINT8};
    static constexpr std::array addcmul_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, INT32, UINT32};
    static constexpr std::array addcdiv_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B};
    static constexpr std::array snake_beta_dtypes{BFLOAT16, FLOAT32};
    static constexpr std::array mac_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B, INT32, UINT32, UINT16, UINT8};
    switch (op_type) {
        case TernaryOpType::WHERE: return where_dtypes;
        case TernaryOpType::LERP: return lerp_dtypes;
        case TernaryOpType::ADDCMUL: return addcmul_dtypes;
        case TernaryOpType::ADDCDIV: return addcdiv_dtypes;
        case TernaryOpType::SNAKE_BETA: return snake_beta_dtypes;
        case TernaryOpType::MAC: return mac_dtypes;
    }
    TT_THROW("Unknown TernaryOpType {}", static_cast<int>(op_type));
}

// Block-float conversion happens when packing the result, so a float op can write BFLOAT8_B and
// BFLOAT4_B into a preallocated output even when it does not accept them as inputs.
std::span<const DataType> supported_output_dtypes(TernaryOpType op_type) {
    using enum DataType;
    static constexpr std::array addcmul_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B, INT32, UINT32};
    static constexpr std::array snake_beta_dtypes{BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B};
    switch (op_type) {
        case TernaryOpType::ADDCMUL: return addcmul_dtypes;
        case TernaryOpType::SNAKE_BETA: return snake_beta_dtypes;
        default: return supported_dtypes(op_type);
    }
}

void validate_dtypes(
    TernaryOpType op_type, std::initializer_list<DataType> input_dtypes, const std::optional<Tensor>& output) {
    auto check = [&](DataType dtype, std::span<const DataType> supported, const char* role) {
        TT_FATAL(
            std::ranges::find(supported, dtype) != supported.end(),
            "{} does not support {} {}. Supported {} dtypes: {}",
            enchantum::to_string(op_type),
            dtype,
            role,
            role,
            fmt::format("{}", fmt::join(supported, ", ")));
    };
    for (DataType dtype : input_dtypes) {
        check(dtype, supported_dtypes(op_type), "input");
    }
    if (output.has_value()) {
        check(output->dtype(), supported_output_dtypes(op_type), "output");
    }
}

void validate_where_scalar_for_integer_tensor(float scalar, DataType tensor_dtype) {
    if (tensor_dtype != DataType::INT32 && tensor_dtype != DataType::UINT32) {
        return;
    }
    TT_FATAL(
        ttnn::operations::binary::utils::scalar_fits_integer_dtype(scalar, tensor_dtype),
        "ttnn.where with a {} tensor cannot represent the scalar {}: only a finite integer within the range of {} "
        "survives being packed as one, and this value would be changed silently. Typecast the tensor to a "
        "floating-point dtype first.",
        tensor_dtype,
        scalar,
        tensor_dtype);
}

// python ints arrive as int64 and have to survive packing into the tensor's dtype exactly,
// which for a 32 bit int tensor just means being inside its range
bool int_scalar_fits(std::int64_t scalar, DataType tensor_dtype) {
    if (tensor_dtype == DataType::INT32) {
        return scalar >= std::numeric_limits<std::int32_t>::min() &&
               scalar <= std::numeric_limits<std::int32_t>::max();
    }
    if (tensor_dtype == DataType::UINT32) {
        return scalar >= 0 && scalar <= static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max());
    }
    return false;
}

operations::unary::ScalarVariant pack_int_scalar(std::int64_t scalar, DataType tensor_dtype) {
    if (tensor_dtype == DataType::INT32) {
        return operations::unary::ScalarVariant{static_cast<std::int32_t>(scalar)};
    }
    return operations::unary::ScalarVariant{static_cast<std::uint32_t>(scalar)};
}


// A where with one scalar, float values and an integer output: select in floating point, then convert into the
// caller's buffer, as TTT does. The select runs in FLOAT32 so a scalar the value dtype cannot hold (257 in BFLOAT16)
// still reaches the conversion unchanged.
template <operations::binary::BinaryOpType where_op>
Tensor select_in_float32_then_cast(
    const Tensor& predicate,
    const Tensor& values,
    float scalar,
    const Tensor& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    const auto to_float32 = [&](const Tensor& tensor) {
        return tensor.dtype() == DataType::FLOAT32
                   ? tensor
                   : ttnn::typecast(tensor, DataType::FLOAT32, std::nullopt, std::nullopt, sub_core_grids);
    };
    auto selected = operations::binary::where_operation_with_scalar<where_op>(
        to_float32(predicate), to_float32(values), scalar, output.memory_config(), std::nullopt, sub_core_grids);
    return ttnn::typecast(selected, output.dtype(), output.memory_config(), output, sub_core_grids);
}

// TTT: tensor, tensor, tensor
Tensor invoke_impl(
    const Tensor& predicate,
    const Tensor& t_true,
    const Tensor& t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    validate_dtypes(TernaryOpType::WHERE, {predicate.dtype(), t_true.dtype(), t_false.dtype()}, output);
    Tensor condition = predicate;
    auto broadcast_type = ttnn::operations::ternary::get_broadcast_type(
        condition.logical_shape(), t_true.logical_shape(), t_false.logical_shape());
    bool typecast_needed = ternary_utils::typecast_predicate(predicate, t_true, t_false);
    if (typecast_needed) {
        condition = ttnn::typecast(predicate, t_true.dtype(), std::nullopt, std::nullopt, sub_core_grids);
    }

    // A composite of gtz, lez, two multiplies and an add stood here for this
    // case. It never returned: every shape that reaches it is one the multiply
    // inside it rejects too, so all it did was report the rejection from an op
    // the caller did not write. Say which shapes and which op instead.
    TT_FATAL(
        !is_invalid_bcast(broadcast_type),
        "ttnn.where: shapes {}, {} and {} do not broadcast in a pattern the ternary kernel supports",
        condition.logical_shape(),
        t_true.logical_shape(),
        t_false.logical_shape());

    std::optional<DataType> output_dtype = ternary_utils::determine_output_dtype(output, t_true.dtype());
    if (output.has_value() && is_floating_point(t_true.dtype()) && is_floating_point(t_false.dtype()) &&
        !is_floating_point(output->dtype())) {
        // where selects the floating-point value bits; packing them into an integer
        // buffer does not convert them. Convert after selection into the caller's buffer.
        auto selected = ternary_utils::invoke_ternary_llk<TernaryOpType::WHERE>(
            condition, t_true, t_false, DataType::FLOAT32, output->memory_config(), std::nullopt, sub_core_grids);
        return ttnn::typecast(selected, output->dtype(), output->memory_config(), output, sub_core_grids);
    }
    log_debug(tt::LogOp, "Where LLK - TTT");
    return ternary_utils::invoke_ternary_llk<TernaryOpType::WHERE>(
        condition, t_true, t_false, output_dtype, memory_config, output, sub_core_grids);
}

// TTS: tensor, tensor, scalar
Tensor invoke_impl(
    const Tensor& predicate,
    const Tensor& t_true,
    float scalar_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    validate_dtypes(TernaryOpType::WHERE, {predicate.dtype(), t_true.dtype()}, output);
    validate_where_scalar_for_integer_tensor(scalar_false, t_true.dtype());
    if (output.has_value() && is_floating_point(t_true.dtype()) && !is_floating_point(output->dtype())) {
        return select_in_float32_then_cast<operations::binary::BinaryOpType::WHERE_TTS>(
            predicate, t_true, scalar_false, *output, sub_core_grids);
    }

    Tensor condition = predicate;
    bool typecast_needed = ternary_utils::typecast_predicate(predicate, t_true);
    if (typecast_needed) {
        condition = ttnn::typecast(predicate, t_true.dtype(), std::nullopt, std::nullopt, sub_core_grids);
    }
    return operations::binary::where_operation_with_scalar<operations::binary::BinaryOpType::WHERE_TTS>(
        condition,
        t_true,
        scalar_false,
        ternary_utils::determine_memory_config_for_broadcast(memory_config, t_true, condition.logical_shape()),
        output,
        sub_core_grids);
}

// TTS with an integer scalar: on int32/uint32 tensors the scalar goes into the kernel as an
// actual int, so values past float32's 24 bit mantissa stay exact. float tensors keep the
// old float path.
Tensor invoke_impl(
    const Tensor& predicate,
    const Tensor& t_true,
    std::int64_t scalar_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    if (t_true.dtype() != DataType::INT32 && t_true.dtype() != DataType::UINT32) {
        return invoke_impl(predicate, t_true, static_cast<float>(scalar_false), memory_config, output, sub_core_grids);
    }
    TT_FATAL(
        int_scalar_fits(scalar_false, t_true.dtype()),
        "ttnn.where with a {} tensor cannot represent the scalar {}: it is outside the range of {}. "
        "Typecast the tensor to a floating-point dtype first.",
        t_true.dtype(),
        scalar_false,
        t_true.dtype());

    Tensor condition = predicate;
    bool typecast_needed = ternary_utils::typecast_predicate(predicate, t_true);
    if (typecast_needed) {
        condition = ttnn::typecast(predicate, t_true.dtype(), std::nullopt, std::nullopt, sub_core_grids);
    }

    return operations::binary::where_operation_with_scalar<operations::binary::BinaryOpType::WHERE_TTS>(
        condition,
        t_true,
        pack_int_scalar(scalar_false, t_true.dtype()),
        ternary_utils::determine_memory_config_for_broadcast(memory_config, t_true, condition.logical_shape()),
        output,
        sub_core_grids);
}

// TST: tensor, scalar, tensor
Tensor invoke_impl(
    const Tensor& predicate,
    float scalar_true,
    const Tensor& t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    validate_dtypes(TernaryOpType::WHERE, {predicate.dtype(), t_false.dtype()}, output);
    validate_where_scalar_for_integer_tensor(scalar_true, t_false.dtype());
    if (output.has_value() && is_floating_point(t_false.dtype()) && !is_floating_point(output->dtype())) {
        return select_in_float32_then_cast<operations::binary::BinaryOpType::WHERE_TST>(
            predicate, t_false, scalar_true, *output, sub_core_grids);
    }

    Tensor condition = predicate;
    bool typecast_needed = ternary_utils::typecast_predicate(predicate, t_false);
    if (typecast_needed) {
        condition = ttnn::typecast(predicate, t_false.dtype(), std::nullopt, std::nullopt, sub_core_grids);
    }
    return operations::binary::where_operation_with_scalar<operations::binary::BinaryOpType::WHERE_TST>(
        condition,
        t_false,
        scalar_true,
        ternary_utils::determine_memory_config_for_broadcast(memory_config, t_false, condition.logical_shape()),
        output,
        sub_core_grids);
}

// TST with an integer scalar, same story as the TTS overload above
Tensor invoke_impl(
    const Tensor& predicate,
    std::int64_t scalar_true,
    const Tensor& t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    if (t_false.dtype() != DataType::INT32 && t_false.dtype() != DataType::UINT32) {
        return invoke_impl(predicate, static_cast<float>(scalar_true), t_false, memory_config, output, sub_core_grids);
    }
    TT_FATAL(
        int_scalar_fits(scalar_true, t_false.dtype()),
        "ttnn.where with a {} tensor cannot represent the scalar {}: it is outside the range of {}. "
        "Typecast the tensor to a floating-point dtype first.",
        t_false.dtype(),
        scalar_true,
        t_false.dtype());

    Tensor condition = predicate;
    bool typecast_needed = ternary_utils::typecast_predicate(predicate, t_false);
    if (typecast_needed) {
        condition = ttnn::typecast(predicate, t_false.dtype(), std::nullopt, std::nullopt, sub_core_grids);
    }

    return operations::binary::where_operation_with_scalar<operations::binary::BinaryOpType::WHERE_TST>(
        condition,
        t_false,
        pack_int_scalar(scalar_true, t_false.dtype()),
        ternary_utils::determine_memory_config_for_broadcast(memory_config, t_false, condition.logical_shape()),
        output,
        sub_core_grids);
}

// TSS: tensor, scalar, scalar
Tensor invoke_impl(
    const Tensor& condition,
    float t_true,
    float t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    log_debug(tt::LogOp, "Where LLK - TSS");
    return ttnn::where_tss(condition, t_true, t_false, memory_config, output, sub_core_grids);
}

// TSS with integer scalars: an int condition keeps them as ints and rejects
// out of range ones like the TTS/TST overloads do, anything else promotes to
// float like torch (the float path typecasts an int condition anyway)
Tensor invoke_impl(
    const Tensor& condition,
    std::int64_t t_true,
    std::int64_t t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    log_debug(tt::LogOp, "Where LLK - TSS");
    if (condition.dtype() == DataType::INT32 || condition.dtype() == DataType::UINT32) {
        TT_FATAL(
            int_scalar_fits(t_true, condition.dtype()),
            "ttnn.where with a {} tensor cannot represent the scalar {}: it is outside the range of {}. "
            "Typecast the tensor to a floating-point dtype first.",
            condition.dtype(),
            t_true,
            condition.dtype());
        TT_FATAL(
            int_scalar_fits(t_false, condition.dtype()),
            "ttnn.where with a {} tensor cannot represent the scalar {}: it is outside the range of {}. "
            "Typecast the tensor to a floating-point dtype first.",
            condition.dtype(),
            t_false,
            condition.dtype());
        return ttnn::where_tss(
            condition,
            pack_int_scalar(t_true, condition.dtype()),
            pack_int_scalar(t_false, condition.dtype()),
            memory_config,
            output,
            sub_core_grids);
    }
    return invoke_impl(
        condition, static_cast<float>(t_true), static_cast<float>(t_false), memory_config, output, sub_core_grids);
}

// the two mixed scalar pairs: without these the int64/int64 and float/float overloads are
// both one conversion away from each call and overload resolution can't pick. a mixed pair
// promotes to float anyway, which is what torch does
Tensor invoke_impl(
    const Tensor& condition,
    std::int64_t t_true,
    float t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return invoke_impl(condition, static_cast<float>(t_true), t_false, memory_config, output, sub_core_grids);
}

Tensor invoke_impl(
    const Tensor& condition,
    float t_true,
    std::int64_t t_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return invoke_impl(condition, t_true, static_cast<float>(t_false), memory_config, output, sub_core_grids);
}

// A native mac needs float operands the SFPU can consume and a broadcast the ternary
// kernels can express.  Only the tensor operands take part in the check, so the caller
// passes whichever of b and c are tensors.
template <typename... Tensors>
bool mac_needs_composite(const TernaryBroadcastType& broadcast_type, const Tensors&... tensors) {
    bool is_any_input_block_format = (is_block_float(tensors.dtype()) || ...);
    // The SFPU mac path multiplies and accumulates in the FP32 SFPU registers, so integer
    // inputs would be reinterpreted as floats. Keep them on the composite path.
    bool is_any_input_integer = (is_integer_dtype(tensors.dtype()) || ...);
    bool is_subtile_bcast = (broadcast_type == TernaryBroadcastType::ROW_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::COL_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::SCALAR_BCAST);

    return is_invalid_bcast(broadcast_type) || (is_any_input_block_format && is_subtile_bcast) || is_any_input_integer;
}

// TTT, TTS and TST share this body: which of b and c is a scalar only changes the operands
// that take part in the broadcast and dtype checks, because prim::ternary and the composite
// _mac both already have an overload per scalar position.
template <typename ValueB, typename ValueC>
    requires(std::same_as<ValueB, Tensor> || std::same_as<ValueC, Tensor>)
Tensor mac_impl(
    const Tensor& input_tensor_a,
    const ValueB& value_b,
    const ValueC& value_c,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    constexpr bool b_is_tensor = std::same_as<ValueB, Tensor>;
    constexpr bool c_is_tensor = std::same_as<ValueC, Tensor>;
    constexpr auto variant = b_is_tensor && c_is_tensor ? "TTT" : (b_is_tensor ? "TTS" : "TST");

    if constexpr (b_is_tensor && c_is_tensor) {
        validate_dtypes(TernaryOpType::MAC, {input_tensor_a.dtype(), value_b.dtype(), value_c.dtype()}, output);
    } else if constexpr (b_is_tensor) {
        validate_dtypes(TernaryOpType::MAC, {input_tensor_a.dtype(), value_b.dtype()}, output);
    } else {
        validate_dtypes(TernaryOpType::MAC, {input_tensor_a.dtype(), value_c.dtype()}, output);
    }

    const auto broadcast_type = [&] {
        if constexpr (b_is_tensor && c_is_tensor) {
            return get_broadcast_type(input_tensor_a.logical_shape(), value_b.logical_shape(), value_c.logical_shape());
        } else if constexpr (b_is_tensor) {
            return get_broadcast_type(input_tensor_a.logical_shape(), value_b.logical_shape());
        } else {
            return get_broadcast_type(input_tensor_a.logical_shape(), value_c.logical_shape());
        }
    }();

    const bool needs_composite = [&] {
        if constexpr (b_is_tensor && c_is_tensor) {
            return mac_needs_composite(broadcast_type, input_tensor_a, value_b, value_c);
        } else if constexpr (b_is_tensor) {
            return mac_needs_composite(broadcast_type, input_tensor_a, value_b);
        } else {
            return mac_needs_composite(broadcast_type, input_tensor_a, value_c);
        }
    }();

    if (needs_composite) {
        TT_FATAL(
            !output.has_value(),
            "ttnn::mac: output_tensor is not supported when the operation falls back to the composite path "
            "(unsupported broadcast shape, block-float subtile broadcast, or integer input dtype). "
            "Remove output_tensor or use shapes/dtypes that are supported by the native LLK path.");
        TT_FATAL(
            !sub_core_grids.has_value(),
            "ttnn::mac: sub_core_grids is not supported when the operation falls back to the composite path. "
            "Remove sub_core_grids or use shapes/dtypes that are supported by the native LLK path.");
        log_debug(tt::LogOp, "Mac Fallback - {}", variant);
        return _mac(input_tensor_a, value_b, value_c, memory_config);
    }

    log_debug(tt::LogOp, "Mac LLK - {}", variant);
    return ternary_utils::invoke_ternary_llk<TernaryOpType::MAC>(
        input_tensor_a,
        value_b,
        value_c,
        ternary_utils::determine_output_dtype(output, input_tensor_a.dtype()),
        ternary_utils::determine_memory_config(memory_config, input_tensor_a.memory_config()),
        output,
        sub_core_grids);
}

}  // namespace

}  // namespace ttnn::operations::ternary

namespace ttnn {

Tensor where(
    const Tensor& predicate,
    const TensorScalarVariant& value_true,
    const TensorScalarVariant& value_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return std::visit(
        [&](const auto& true_val, const auto& false_val) {
            return invoke_impl(predicate, true_val, false_val, memory_config, output, sub_core_grids);
        },
        value_true,
        value_false);
}

template <typename T>
    requires std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>
Tensor where(
    const Tensor& predicate,
    const T& value_true,
    const T& value_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return ttnn::where_tss(predicate, value_true, value_false, memory_config, output, sub_core_grids);
}

template Tensor where<std::int32_t>(
    const Tensor&,
    const std::int32_t&,
    const std::int32_t&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    const std::optional<CoreRangeSet>&);
template Tensor where<std::uint32_t>(
    const Tensor&,
    const std::uint32_t&,
    const std::uint32_t&,
    const std::optional<MemoryConfig>&,
    const std::optional<Tensor>&,
    const std::optional<CoreRangeSet>&);

Tensor addcmul(
    const Tensor& input_a,
    const Tensor& input_b,
    const Tensor& input_c,
    operations::ternary::ScalarVariant value,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    log_debug(tt::LogOp, "Addcmul LLK - TTT");

    validate_dtypes(TernaryOpType::ADDCMUL, {input_a.dtype(), input_b.dtype(), input_c.dtype()}, output);
    TT_FATAL(
        input_b.dtype() == input_a.dtype() && input_c.dtype() == input_a.dtype(),
        "Addcmul TTT requires all input tensors to have the same dtype. Got input_a={}, input_b={}, input_c={}",
        input_a.dtype(),
        input_b.dtype(),
        input_c.dtype());

    // Only TTT variant is supported for addcmul
    auto broadcast_type = get_broadcast_type(input_a.logical_shape(), input_b.logical_shape(), input_c.logical_shape());

    bool is_any_input_block_format =
        is_block_float(input_a.dtype()) || is_block_float(input_b.dtype()) || is_block_float(input_c.dtype());
    bool is_subtile_bcast = (broadcast_type == TernaryBroadcastType::ROW_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::COL_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::SCALAR_BCAST);

    if (is_invalid_bcast(broadcast_type) || (is_any_input_block_format && is_subtile_bcast)) {
        log_debug(tt::LogOp, "Addcmul Fallback - TTT");
        // Fall back to composite implementation for unsupported cases
        float value_f = std::visit([](auto&& v) { return static_cast<float>(v); }, value);
        return _addcmul(input_a, input_b, input_c, value_f, memory_config, output);
    }

    // Use LLK implementation - pass value as scalar parameter
    log_debug(tt::LogOp, "Addcmul LLK - TTT");
    return ttnn::prim::ternary(
        TernaryOpType::ADDCMUL,
        input_a,
        input_b,
        input_c,
        value,
        ternary_utils::determine_output_dtype(output, input_a.dtype()),
        memory_config,
        output,
        std::nullopt);
}

Tensor addcdiv(
    const Tensor& input_a,
    const Tensor& input_b,
    const Tensor& input_c,
    float value,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output) {
    log_debug(tt::LogOp, "Addcdiv LLK - TTT");

    validate_dtypes(TernaryOpType::ADDCDIV, {input_a.dtype(), input_b.dtype(), input_c.dtype()}, output);

    // Only TTT variant is supported for addcdiv
    auto broadcast_type = get_broadcast_type(input_a.logical_shape(), input_b.logical_shape(), input_c.logical_shape());

    bool is_any_input_block_format =
        is_block_float(input_a.dtype()) || is_block_float(input_b.dtype()) || is_block_float(input_c.dtype());

    if (is_invalid_bcast(broadcast_type) || is_any_input_block_format) {
        log_debug(tt::LogOp, "Addcdiv Fallback - TTT");
        // Fall back to composite implementation for unsupported cases
        return _addcdiv(input_a, input_b, input_c, value, memory_config, output);
    }

    // Use LLK implementation - pass value as scalar parameter
    log_debug(tt::LogOp, "Addcdiv LLK - TTT");
    return ttnn::prim::ternary(
        TernaryOpType::ADDCDIV,
        input_a,
        input_b,
        input_c,
        value,
        ternary_utils::determine_output_dtype(output, input_a.dtype()),
        memory_config,
        output,
        std::nullopt);
}

namespace {
// The composite fallback has no fast_interpolate kernel; it ignores the flag with a one-time warning.
void warn_lerp_fast_interpolate_fallback(const bool fast_interpolate) {
    if (fast_interpolate) {
        static std::once_flag flag;
        std::call_once(flag, [] {
            log_warning(
                tt::LogOp,
                "lerp: fast_interpolate is not supported by the composite fallback (INT32, invalid broadcast, or "
                "block float with a sub-tile broadcast); ignored, using the default computation");
        });
    }
}

// fast_interpolate has a kernel on Blackhole only; elsewhere it is ignored with a one-time warning.
bool resolve_lerp_fast_interpolate(const Tensor& input, const bool fast_interpolate) {
    if (fast_interpolate && input.device()->arch() != tt::ARCH::BLACKHOLE) {
        static std::once_flag flag;
        std::call_once(flag, [] {
            log_warning(
                tt::LogOp,
                "lerp: fast_interpolate is implemented on Blackhole only; ignored, using the default kernel");
        });
        return false;
    }
    return fast_interpolate;
}
}  // namespace

Tensor lerp(
    const Tensor& input,
    const Tensor& end,
    float weight,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const bool fast_interpolate) {
    validate_dtypes(TernaryOpType::LERP, {input.dtype(), end.dtype()}, output);
    auto broadcast_type = get_broadcast_type(input.logical_shape(), end.logical_shape());

    bool is_any_input_block_format = is_block_float(input.dtype()) || is_block_float(end.dtype());
    bool is_subtile_bcast = (broadcast_type == TernaryBroadcastType::ROW_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::COL_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::SCALAR_BCAST);
    bool is_input_int32 = (input.dtype() == DataType::INT32) && (end.dtype() == DataType::INT32);

    if (is_invalid_bcast(broadcast_type) || (is_any_input_block_format && is_subtile_bcast) || is_input_int32) {
        log_debug(tt::LogOp, "Lerp Fallback - TTS (scalar weight)");
        warn_lerp_fast_interpolate_fallback(fast_interpolate);
        return _lerp_overload(input, end, weight, memory_config, output);
    }

    log_debug(tt::LogOp, "Lerp LLK - TTS (scalar weight)");
    return ttnn::prim::ternary(
        TernaryOpType::LERP,
        input,
        end,
        weight,
        ternary_utils::determine_output_dtype(output, input.dtype()),
        ternary_utils::determine_memory_config(memory_config, input.memory_config()),
        output,
        std::nullopt,
        resolve_lerp_fast_interpolate(input, fast_interpolate));
}

Tensor lerp(
    const Tensor& input,
    const Tensor& end,
    const Tensor& weight,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const bool fast_interpolate) {
    validate_dtypes(TernaryOpType::LERP, {input.dtype(), end.dtype(), weight.dtype()}, output);
    auto broadcast_type = get_broadcast_type(input.logical_shape(), end.logical_shape(), weight.logical_shape());

    bool is_any_input_block_format =
        is_block_float(input.dtype()) || is_block_float(end.dtype()) || is_block_float(weight.dtype());
    bool is_subtile_bcast = (broadcast_type == TernaryBroadcastType::ROW_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::COL_BCAST) ||
                            (broadcast_type == TernaryBroadcastType::SCALAR_BCAST);
    bool is_input_int32 =
        (input.dtype() == DataType::INT32) && (end.dtype() == DataType::INT32) && (weight.dtype() == DataType::INT32);

    if (is_invalid_bcast(broadcast_type) || (is_any_input_block_format && is_subtile_bcast) || is_input_int32) {
        log_debug(tt::LogOp, "Lerp Fallback - TTT (tensor weight)");
        warn_lerp_fast_interpolate_fallback(fast_interpolate);
        return _lerp(input, end, weight, memory_config, output);
    }

    log_debug(tt::LogOp, "Lerp LLK - TTT (tensor weight)");
    return ttnn::prim::ternary(
        TernaryOpType::LERP,
        input,
        end,
        weight,
        ternary_utils::determine_output_dtype(output, input.dtype()),
        ternary_utils::determine_memory_config(memory_config, input.memory_config()),
        output,
        std::nullopt,
        resolve_lerp_fast_interpolate(input, fast_interpolate));
}

Tensor snake_beta(
    const Tensor& input_tensor,
    const Tensor& alpha,
    const Tensor& beta,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor) {
    validate_dtypes(
        TernaryOpType::SNAKE_BETA, {input_tensor.dtype(), alpha.dtype(), beta.dtype()}, optional_output_tensor);
    auto lift_to_rank2 = [](const Tensor& t) { return t.logical_shape().rank() < 2 ? ttnn::unsqueeze(t, 0) : t; };
    return ttnn::prim::ternary(
        TernaryOpType::SNAKE_BETA,
        input_tensor,
        lift_to_rank2(alpha),
        lift_to_rank2(beta),
        ternary_utils::determine_output_dtype(optional_output_tensor, input_tensor.dtype()),
        ternary_utils::determine_memory_config(memory_config, input_tensor.memory_config()),
        optional_output_tensor,
        std::nullopt);
}

Tensor mac(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const Tensor& input_tensor_c,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return mac_impl(input_tensor_a, input_tensor_b, input_tensor_c, memory_config, output, sub_core_grids);
}

// TTS: a * b + scalar — native LLK path via prim::ternary
Tensor mac(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    float value,
    const std::optional<MemoryConfig>& memory_config) {
    return mac_impl(input_tensor_a, input_tensor_b, value, memory_config, std::nullopt, std::nullopt);
}

// TST: a * scalar + c — native LLK path via prim::ternary
Tensor mac(
    const Tensor& input_tensor_a,
    float value,
    const Tensor& input_tensor_c,
    const std::optional<MemoryConfig>& memory_config) {
    return mac_impl(input_tensor_a, value, input_tensor_c, memory_config, std::nullopt, std::nullopt);
}

// TSS: a * scalar1 + scalar2 — native unary SFPU kernel (single pass, no intermediate tensor)
Tensor mac(const Tensor& input_tensor_a, float value1, float value2, const std::optional<MemoryConfig>& memory_config) {
    validate_dtypes(TernaryOpType::MAC, {input_tensor_a.dtype()}, std::nullopt);
    // The unary mac_tss kernel packs both scalars as floats and computes in the FP32 SFPU
    // registers, so integer inputs stay on the composite path (which preserves the integer
    // output dtype the pre-LLK implementation produced).
    if (is_integer_dtype(input_tensor_a.dtype())) {
        log_debug(tt::LogOp, "Mac Fallback - TSS");
        return _mac(input_tensor_a, value1, value2, memory_config);
    }

    log_debug(tt::LogOp, "Mac LLK - TSS");
    return ttnn::mac_tss(input_tensor_a, value1, value2, memory_config);
}

}  // namespace ttnn

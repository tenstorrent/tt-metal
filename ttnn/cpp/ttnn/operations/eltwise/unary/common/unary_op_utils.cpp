// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "unary_op_utils.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <variant>
#include <tt_stl/assert.hpp>
#include "ttnn/tensor/types.hpp"
#include <tt-metalium/data_formats/bfloat16.hpp>
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"

using namespace tt::tt_metal;

namespace ttnn::operations::unary::utils {

namespace {

uint32_t float_scalar_bits(float value, std::optional<DataType> input_dtype) {
    return std::bit_cast<uint32_t>(input_dtype == DataType::BFLOAT16 ? static_cast<float>(bfloat16(value)) : value);
}

// A scalar function argument of an SFPU call: a literal, or the expression that reads it at runtime.
class ScalarArg {
public:
    explicit ScalarArg(RuntimeScalars* runtime_scalars) : runtime_scalars_(runtime_scalars) {}

    std::string operator()(uint32_t bits) const {
        if (runtime_scalars_ == nullptr) {
            return fmt::format("{:#x}u", bits);
        }
        const auto index = runtime_scalars_->first_index + static_cast<uint32_t>(runtime_scalars_->values.size());
        runtime_scalars_->values.push_back(bits);
        return fmt::format(fmt::runtime(runtime_scalars_->arg_format), index);
    }

private:
    RuntimeScalars* runtime_scalars_;
};

std::string get_macro_definition(UnaryOpType op_type) {
    switch (op_type) {
        case UnaryOpType::EXP: return "SFPU_OP_EXP_INCLUDE";
        case UnaryOpType::GELU:
        case UnaryOpType::GELU_TANH: return "SFPU_OP_GELU_INCLUDE";
        case UnaryOpType::QUICK_GELU: return "SFPU_OP_QUICK_GELU_INCLUDE";
        case UnaryOpType::RECIP: return "SFPU_OP_RECIP_INCLUDE";
        case UnaryOpType::SQRT: return "SFPU_OP_SQRT_INCLUDE";
        case UnaryOpType::RSQRT: return "SFPU_OP_RSQRT_INCLUDE";
        case UnaryOpType::CBRT: return "SFPU_OP_CBRT_INCLUDE";
        case UnaryOpType::ERFINV: return "SFPU_OP_ERFINV_INCLUDE";
        case UnaryOpType::ERFC:
        case UnaryOpType::ERF: return "SFPU_OP_ERF_ERFC_INCLUDE";
        case UnaryOpType::ELU: return "SFPU_OP_ELU_INCLUDE";
        case UnaryOpType::RELU:
        case UnaryOpType::RELU6:
        case UnaryOpType::RELU_MAX:
        case UnaryOpType::RELU_MIN:
        case UnaryOpType::LEAKY_RELU: return "SFPU_OP_RELU_FAMILY_INCLUDE";
        case UnaryOpType::ADD_UNARY_SFPU:
        case UnaryOpType::SUB_UNARY_SFPU:
        case UnaryOpType::MUL_UNARY_SFPU:
        case UnaryOpType::DIV_UNARY_SFPU: return "SFPU_OP_BINOP_WITH_SCALAR_INCLUDE";
        case UnaryOpType::FLOOR:
        case UnaryOpType::CEIL:
        case UnaryOpType::TRUNC:
        case UnaryOpType::FRAC:
        case UnaryOpType::ROUND: return "SFPU_OP_ROUND_FAMILY_INCLUDE";
        case UnaryOpType::RSUB: return "SFPU_OP_RSUB_INCLUDE";
        case UnaryOpType::ISINF:
        case UnaryOpType::ISNAN:
        case UnaryOpType::ISNEGINF:
        case UnaryOpType::ISPOSINF:
        case UnaryOpType::ISFINITE: return "SFPU_OP_ISINF_ISNAN_INCLUDE";
        case UnaryOpType::LOGICAL_NOT_UNARY: return "SFPU_OP_LOGICAL_NOT_INCLUDE";
        case UnaryOpType::I0: return "SFPU_OP_I0_INCLUDE";
        case UnaryOpType::I1: return "SFPU_OP_I1_INCLUDE";
        case UnaryOpType::ACOS:
        case UnaryOpType::ACOSH:
        case UnaryOpType::ASIN:
        case UnaryOpType::ASINH:
        case UnaryOpType::ATAN:
        case UnaryOpType::ATANH:
        case UnaryOpType::COS:
        case UnaryOpType::COSH:
        case UnaryOpType::SIN:
        case UnaryOpType::SINH:
        case UnaryOpType::TAN: return "SFPU_OP_TRIG_FAMILY_INCLUDE";
        case UnaryOpType::NEG: return "SFPU_OP_NEG_INCLUDE";
        case UnaryOpType::SOFTPLUS: return "SFPU_OP_SOFTPLUS_INCLUDE";
        case UnaryOpType::XIELU: return "SFPU_OP_XIELU_INCLUDE";
        case UnaryOpType::LOGSIGMOID: return "SFPU_OP_LOGSIGMOID_INCLUDE";
        case UnaryOpType::SELU: return "SFPU_OP_SELU_INCLUDE";
        case UnaryOpType::PRELU_SFPU: return "SFPU_OP_PRELU_INCLUDE";
        case UnaryOpType::TYPECAST: return "SFPU_OP_TYPECAST_INCLUDE";
        case UnaryOpType::BITWISE_AND:
        case UnaryOpType::BITWISE_OR:
        case UnaryOpType::BITWISE_XOR: return "SFPU_OP_BITWISE_INCLUDE";
        case UnaryOpType::BITWISE_NOT: return "SFPU_OP_BITWISE_NOT_INCLUDE";
        case UnaryOpType::LEFT_SHIFT:
        case UnaryOpType::RIGHT_SHIFT: return "SFPU_OP_SHIFT_INCLUDE";
        case UnaryOpType::REMAINDER: return "SFPU_OP_REMAINDER_INCLUDE";
        case UnaryOpType::FMOD: return "SFPU_OP_FMOD_INCLUDE";
        case UnaryOpType::FILL: return "SFPU_OP_FILL_INCLUDE";
        case UnaryOpType::LOG1P: return "SFPU_OP_LOG1P_INCLUDE";
        case UnaryOpType::UNARY_NE:
        case UnaryOpType::UNARY_EQ:
        case UnaryOpType::UNARY_GT:
        case UnaryOpType::UNARY_LT:
        case UnaryOpType::UNARY_GE:
        case UnaryOpType::UNARY_LE:
        case UnaryOpType::GTZ:
        case UnaryOpType::LTZ:
        case UnaryOpType::EQZ:
        case UnaryOpType::LEZ:
        case UnaryOpType::GEZ:
        case UnaryOpType::NEZ: return "SFPU_OP_UNARY_COMP_INCLUDE";
        case UnaryOpType::WHERE_TSS: return "SFPU_OP_WHERE_INCLUDE";
        case UnaryOpType::MAC_TSS: return "SFPU_OP_MAC_INCLUDE";
        case UnaryOpType::CLAMP_TSS: return "SFPU_OP_CLAMP_INCLUDE";
        case UnaryOpType::SOFTSHRINK:
        case UnaryOpType::HARDSHRINK:
        case UnaryOpType::SOFTSIGN:
        case UnaryOpType::HARDSIGMOID:
        case UnaryOpType::CELU: return "SFPU_OP_ACTIVATIONS_INCLUDE";
        case UnaryOpType::THRESHOLD: return "SFPU_OP_THRESHOLD_INCLUDE";
        case UnaryOpType::HARDTANH: return "SFPU_OP_HARDTANH_INCLUDE";
        case UnaryOpType::RPOW: return "SFPU_OP_RPOW_INCLUDE";
        case UnaryOpType::HARDMISH: return "SFPU_OP_HARDMISH_INCLUDE";
        case UnaryOpType::SOFTCAP: return "SFPU_OP_SOFTCAP_INCLUDE";
        case UnaryOpType::LGAMMA: return "SFPU_OP_LGAMMA_INCLUDE";
        case UnaryOpType::DIGAMMA: return "SFPU_OP_DIGAMMA_INCLUDE";
        case UnaryOpType::TANHSHRINK: return "SFPU_OP_TANHSHRINK_INCLUDE";
        case UnaryOpType::POLYGAMMA: return "SFPU_OP_POLYGAMMA_INCLUDE";
        case UnaryOpType::MISH: return "SFPU_OP_MISH_INCLUDE";
        default: return "SFPU_OP_COMPUTE_KERNEL_API_INCLUDE";
    };
}

const char* bitwise_shift_data_format_str(UnaryOpType op_type, std::optional<DataType> input_dtype) {
    TT_FATAL(
        input_dtype.has_value(),
        "Missing input dtype for op_type {}: a valid integer input dtype (Int32/UInt32/UInt16) is required.",
        op_type);
    if (*input_dtype == DataType::INT32) {
        return "Int32";
    }
    if (*input_dtype == DataType::UINT32) {
        return "UInt32";
    }
    if (*input_dtype == DataType::UINT16) {
        return "UInt16";
    }
    TT_THROW("Unsupported input dtype for bitwise/shift op_type {}: expected Int32, UInt32, or UInt16.", op_type);
}

// 2^31: the first uint32_t value an int32_t cannot hold.
constexpr uint32_t kInt32SignBit = 0x80000000u;

// Whether the scalar is an INT32 value (see int32_scalar_word).
template <typename T>
bool scalar_fits_int32(T scalar) {
    if constexpr (std::is_same_v<T, float>) {
        return binary::utils::scalar_fits_integer_dtype(scalar, DataType::INT32);
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return true;
    } else {
        return scalar < kInt32SignBit;
    }
}

// Scalar word for the *_int32 kernels, which run on INT32 data (an INT32 tensor, or the INT32 target of
// a TYPECAST earlier in the chain). The scalar must be an INT32 value: a fractional, non-finite or
// out-of-range float has no exact integer image (and its conversion is undefined), and a uint32_t at or
// above 2^31 would be read as a negative number by the kernel, so both are rejected. The word is the
// value's two's-complement bits. UINT32 data takes uint32_scalar_word instead.
template <typename T>
uint32_t int32_scalar_word(T scalar, UnaryOpType op_type) {
    TT_FATAL(
        scalar_fits_int32(scalar),
        "Unary: {} on INT32 data requires an integer scalar in [-2147483648, 2147483647], got {}",
        op_type,
        scalar);
    return std::bit_cast<uint32_t>(static_cast<int32_t>(scalar));
}

// Scalar word for the *_uint32 kernels. The scalar must be a UINT32 value: a negative integer, or a
// fractional, non-finite or out-of-range float, is rejected rather than wrapped or truncated.
template <typename T>
std::uint32_t uint32_scalar_word(UnaryOpType op_type, T param) {
    bool fits = true;
    if constexpr (std::is_floating_point_v<T>) {
        fits = param >= 0.0f && param < 4294967296.0f && std::trunc(param) == param;
    } else if constexpr (std::is_signed_v<T>) {
        fits = param >= 0;
    }
    TT_FATAL(fits, "Unary: {} on UINT32 data requires an integer scalar in [0, 4294967295], got {}", op_type, param);
    return static_cast<std::uint32_t>(param);
}

// Integer data takes a fractional float scalar truncated toward zero, as FILL, the ReLU clamps and MAXIMUM/MINIMUM
// always have; the *_scalar_word checks then reject only what has no integer image (NaN, infinity, out of range).
template <typename T>
T truncated(T scalar) {
    if constexpr (std::is_floating_point_v<T>) {
        return std::trunc(scalar);
    } else {
        return scalar;
    }
}

// Scalars passed through `scalar` are read at runtime for the ops takes_runtime_scalars lists, so in those cases every
// other parameter use must stay one without_runtime_scalars keeps. The rest are literals: ELU and HARDSHRINK pick
// their BF16 fast path by comparing the scalar, and the compiler folds ROUND's power-of-ten table.
template <typename T>
std::pair<std::string, std::string> get_op_init_and_func_parameterized(
    UnaryOpType op_type,
    std::span<const T> params,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars) {
    TT_FATAL(
        is_parametrized_type(op_type),
        "operator should support at least one parameter but op_type {} does not",
        op_type);
    const ScalarArg scalar(takes_runtime_scalars(op_type) ? runtime_scalars : nullptr);
    // TODO don't cast T to float when precision needs to be preserved
    const T param0_raw = params[0];
    float param0 = static_cast<float>(params[0]);
    switch (op_type) {
        case UnaryOpType::FILL:
            if (input_dtype == DataType::INT32 || input_dtype == DataType::UINT32 || input_dtype == DataType::UINT16) {
                // Validate and convert fill value
                std::uint32_t fill_val;
                if (input_dtype == DataType::UINT16) {
                    const auto as_int = static_cast<std::int32_t>(param0_raw);
                    TT_FATAL(
                        as_int >= 0 && as_int <= std::numeric_limits<std::uint16_t>::max(),
                        "FILL value {} out of range for UInt16",
                        as_int);
                    fill_val = static_cast<std::uint32_t>(as_int);
                } else if (input_dtype == DataType::INT32) {
                    fill_val = int32_scalar_word(truncated(param0_raw), op_type);
                } else {
                    fill_val = uint32_scalar_word(op_type, truncated(param0_raw));
                }
                // select data format based on input dtype
                const char* data_format;
                if (input_dtype == DataType::INT32) {
                    data_format = "Int32";
                } else if (input_dtype == DataType::UINT32) {
                    data_format = "UInt32";
                } else {
                    data_format = "UInt16";
                }
                return {
                    "fill_tile_init();",
                    fmt::format("fill_tile_int<DataFormat::{}>({}, {});", data_format, idst, scalar(fill_val))};
            }
            return {
                "fill_tile_init();",
                fmt::format("fill_tile_bitcast({}, {});", idst, scalar(float_scalar_bits(param0, input_dtype)))};
        case UnaryOpType::ROUND:
            return {"rounding_op_tile_init();", fmt::format("round_tile({}, {});", idst, (int)params[0])};
        case UnaryOpType::RELU_MAX:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::UINT16) {
                const auto as_int = static_cast<std::int32_t>(param0_raw);
                TT_FATAL(
                    as_int >= 0 && as_int <= std::numeric_limits<std::uint16_t>::max(),
                    "RELU_MAX upper_limit {} out of range for UInt16",
                    as_int);
                return {
                    "relu_max_tile_init();",
                    fmt::format("relu_max_tile_uint16({}, {});", idst, scalar(static_cast<uint32_t>(param0_raw)))};
            }
            // UINT8 is zero-extended to 32 bits in DST by the unpacker (high bits = 0), so the
            // U32-layout kernel clamps it correctly with the same unsigned compare logic.
            if (input_dtype == DataType::UINT32 || input_dtype == DataType::UINT8) {
                if (input_dtype == DataType::UINT8) {
                    const auto as_int = static_cast<std::int32_t>(param0_raw);
                    TT_FATAL(
                        as_int >= 0 && as_int <= std::numeric_limits<std::uint8_t>::max(),
                        "RELU_MAX upper_limit {} out of range for UInt8",
                        as_int);
                }
                return {
                    "relu_max_tile_init();",
                    fmt::format(
                        "relu_max_tile_uint32({}, {});",
                        idst,
                        scalar(uint32_scalar_word(op_type, truncated(param0_raw))))};
            }
            if (input_dtype == DataType::INT32) {
                return {
                    "relu_max_tile_init();",
                    fmt::format(
                        "relu_max_tile_int32({}, {});",
                        idst,
                        scalar(int32_scalar_word(truncated(param0_raw), op_type)))};
            }
            return {
                "relu_max_tile_init();",
                fmt::format("relu_max_tile({}, {});", idst, scalar(float_scalar_bits(param0, input_dtype)))};

        case UnaryOpType::RELU_MIN:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::UINT16) {
                const auto as_int = static_cast<std::int32_t>(param0_raw);
                TT_FATAL(
                    as_int >= 0 && as_int <= std::numeric_limits<std::uint16_t>::max(),
                    "RELU_MIN lower_limit {} out of range for UInt16",
                    as_int);
                return {
                    "relu_min_tile_init();",
                    fmt::format("relu_min_tile_uint16({}, {});", idst, scalar(static_cast<uint32_t>(param0_raw)))};
            }
            // UINT8 is zero-extended to 32 bits in DST by the unpacker (high bits = 0), so the
            // U32-layout kernel clamps it correctly with the same unsigned compare logic.
            if (input_dtype == DataType::UINT32 || input_dtype == DataType::UINT8) {
                if (input_dtype == DataType::UINT8) {
                    const auto as_int = static_cast<std::int32_t>(param0_raw);
                    TT_FATAL(
                        as_int >= 0 && as_int <= std::numeric_limits<std::uint8_t>::max(),
                        "RELU_MIN lower_limit {} out of range for UInt8",
                        as_int);
                }
                return {
                    "relu_min_tile_init();",
                    fmt::format(
                        "relu_min_tile_uint32({}, {});",
                        idst,
                        scalar(uint32_scalar_word(op_type, truncated(param0_raw))))};
            }
            if (input_dtype == DataType::INT32) {
                return {
                    "relu_min_tile_init();",
                    fmt::format(
                        "relu_min_tile_int32({}, {});",
                        idst,
                        scalar(int32_scalar_word(truncated(param0_raw), op_type)))};
            }
            return {
                "relu_min_tile_init();",
                fmt::format("relu_min_tile({}, {});", idst, scalar(float_scalar_bits(param0, input_dtype)))};

        case UnaryOpType::POWER:
            return {
                "power_tile_init();",
                fmt::format("power_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
        case UnaryOpType::POWER_ITERATIVE:
            // For exponents 0, 1, 2, 3: use iterative approach
            TT_FATAL(
                param0 >= 0.0f && param0 == std::floor(param0),
                "POWER_ITERATIVE requires non-negative integer exponent, got {}",
                param0);
            return {"power_iterative_tile_init();", fmt::format("power_iterative_tile({}, {});", idst, param0_raw)};
        case UnaryOpType::LEAKY_RELU:
            // For unsigned inputs, leaky_relu is the identity. Emit an empty op so the tile is just copied.
            if (input_dtype == DataType::UINT32 || input_dtype == DataType::UINT16 || input_dtype == DataType::UINT8) {
                return {};
            }
            return {
                "leaky_relu_tile_init();",
                fmt::format("leaky_relu_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
        case UnaryOpType::ELU:
            return {"elu_tile_init();", fmt::format("elu_tile({}, {:#x}u);", idst, std::bit_cast<uint32_t>(param0))};
        case UnaryOpType::GELU:
            return {
                fmt::format("gelu_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("gelu_tile<{1}u>({0});", idst, (uint32_t)param0)};
        case UnaryOpType::GELU_TANH:
            // param0: 0 = accurate (FP32 tanh), non-zero = fast (BF16-grade)
            return {
                fmt::format("gelu_tanh_tile_init<{}u>();", (uint32_t)(param0 != 0)),
                fmt::format("gelu_tanh_tile<DST_ACCUM_MODE, {1}u>({0});", idst, (uint32_t)(param0 != 0))};
        case UnaryOpType::LOG:
            return {
                fmt::format("log_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("log_tile<{1}u>({0});", idst, (uint32_t)param0)};
        case UnaryOpType::LOG10:
            // log10[x] = log[x]/log[10] = log[x]*0.4342944819032518; FP32@U32 0x3ede5bd9; FP16@U16 0x36f3;
            return {
                fmt::format("log_with_base_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("log_with_base_tile<{1}u>({0}, 0x3ede5bd9u);", idst, (uint32_t)param0)};

        case UnaryOpType::LOG2:  // log2[x] = log[x]*1.4426950408889634f; FP32@U32 0x3fb8aa3b; FP16@U16 0x3dc5;
            return {
                fmt::format("log_with_base_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("log_with_base_tile<{1}u, true>({0}, 0x3fb8aa3bu);", idst, (uint32_t)param0)};
        case UnaryOpType::LOG1P:
            return {
                fmt::format("log1p_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("log1p_tile<{1}u>({0});", idst, (uint32_t)param0)};
        case UnaryOpType::TANH:
            return {
                fmt::format("tanh_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("tanh_tile<{1}u>({0});", idst, (uint32_t)param0)};
        case UnaryOpType::HEAVISIDE:
            return {
                "heaviside_tile_init();",
                fmt::format("heaviside_tile({}, {});", idst, scalar(float_scalar_bits(param0, input_dtype)))};
        case UnaryOpType::BITWISE_XOR:
            return {
                "bitwise_xor_tile_init();",
                fmt::format(
                    "bitwise_xor_tile<DataFormat::{}>({}, {});",
                    bitwise_shift_data_format_str(op_type, input_dtype),
                    idst,
                    scalar((uint)params[0]))};
        case UnaryOpType::BITWISE_AND:
            return {
                "bitwise_and_tile_init();",
                fmt::format(
                    "bitwise_and_tile<DataFormat::{}>({}, {});",
                    bitwise_shift_data_format_str(op_type, input_dtype),
                    idst,
                    scalar((uint)params[0]))};
        case UnaryOpType::BITWISE_OR:
            return {
                "bitwise_or_tile_init();",
                fmt::format(
                    "bitwise_or_tile<DataFormat::{}>({}, {});",
                    bitwise_shift_data_format_str(op_type, input_dtype),
                    idst,
                    scalar((uint)params[0]))};
        case UnaryOpType::RIGHT_SHIFT:
            return {
                "right_shift_tile_init();",
                fmt::format(
                    "right_shift_tile<DataFormat::{}>({}, {});",
                    bitwise_shift_data_format_str(op_type, input_dtype),
                    idst,
                    scalar((uint)params[0]))};
        case UnaryOpType::LEFT_SHIFT:
            return {
                "left_shift_tile_init();",
                fmt::format(
                    "left_shift_tile<DataFormat::{}>({}, {});",
                    bitwise_shift_data_format_str(op_type, input_dtype),
                    idst,
                    scalar((uint)params[0]))};
        case UnaryOpType::REMAINDER: {
            if (input_dtype == DataType::UINT32) {
                if constexpr (std::is_floating_point_v<T>) {
                    TT_FATAL(false, "Expected integer scalar divisor (uint32 or int32)");
                } else {
                    TT_FATAL(param0_raw > 0, "Divisor must be positive, got {}", param0_raw);
                }
                return {
                    "remainder_tile_uint32_init();",
                    fmt::format("remainder_tile_uint32({}, {});", idst, scalar(static_cast<uint32_t>(param0_raw)))};
            }
            // Named, so the two scalars take their indices in this order whatever the compiler's argument order.
            const std::string value = scalar(std::bit_cast<uint32_t>(param0));
            const std::string recip = scalar(std::bit_cast<uint32_t>(1.0f / param0));
            return {
                fmt::format("remainder_tile_init({}, {});", value, recip), fmt::format("remainder_tile({});", idst)};
        }
        case UnaryOpType::FMOD: {
            const std::string value = scalar(std::bit_cast<uint32_t>(param0));
            const std::string recip = scalar(std::bit_cast<uint32_t>(1.0f / param0));
            return {fmt::format("fmod_tile_init({}, {});", value, recip), fmt::format("fmod_tile({});", idst)};
        }
        case UnaryOpType::EXP:
            return {
                fmt::format("exp_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("exp_tile<{1}u>({0});", idst, (uint32_t)param0)};
        case UnaryOpType::SIGMOID: {
            uint32_t param1 = (uint32_t)params[1];
            TT_FATAL(
                (int32_t)param0 == (int32_t)VecMode::C || (int32_t)param0 == (int32_t)VecMode::RC,
                "Invalid Vector mode value. Expected vector mode C (2) or RC (4) for sigmoid");
            const char* vec_mode_sym = (int32_t)param0 == (int32_t)VecMode::C ? "VectorMode::C" : "VectorMode::RC";
            return {
                fmt::format("sigmoid_tile_init<{}u>();", param1),
                fmt::format("sigmoid_tile<{}, {}u>({});", vec_mode_sym, param1, idst)};
        }
        case UnaryOpType::ERF:
            return {
                fmt::format("erf_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("erf_tile<{1}u>({0});", idst, (uint32_t)param0)};
        case UnaryOpType::ERFC: return {"erfc_tile_init();", fmt::format("erfc_tile({0});", idst)};
        case UnaryOpType::RDIV: {
            TT_FATAL(params.size() == 2, "Expected rdiv to take 2 parameters (divisor, rounding mode)");
            static constexpr const char* rounding_mode_strs[] = {
                "ckernel::RoundingMode::None", "ckernel::RoundingMode::Trunc", "ckernel::RoundingMode::Floor"};
            // RoundingMode None / Trunc / Floor. The mode shares the params vector with the
            // float divisor, so it arrives as T; comparing before converting also rejects NaN
            // and out-of-range values, which a check on the converted value cannot.
            const T rounding_mode_raw = params[1];
            TT_FATAL(
                rounding_mode_raw == T{0} || rounding_mode_raw == T{1} || rounding_mode_raw == T{2},
                "Invalid rdiv rounding mode {} (expected 0, 1 or 2)",
                rounding_mode_raw);
            const auto rounding_mode_value = static_cast<uint32_t>(rounding_mode_raw);
            return {
                "rdiv_tile_init();",
                fmt::format(
                    "rdiv_tile<{}>({}, {});",
                    rounding_mode_strs[rounding_mode_value],
                    idst,
                    scalar(std::bit_cast<uint32_t>(param0)))};
        }
        case UnaryOpType::RSUB:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::UINT16 || input_dtype == DataType::UINT8) {
                TT_THROW("Unsupported data type");
            } else if (input_dtype == DataType::INT32) {
                return {
                    "rsub_unary_int32_tile_init();",
                    fmt::format(
                        "rsub_unary_int32_tile({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            } else if (input_dtype == DataType::UINT32) {
                // Two's-complement subtraction gives the same 32-bit result for unsigned operands.
                return {
                    "rsub_unary_int32_tile_init();",
                    fmt::format(
                        "rsub_unary_int32_tile({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            } else {
                return {
                    "rsub_tile_init();",
                    fmt::format("rsub_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
            }
        case UnaryOpType::RPOW:
            return {
                "rpow_tile_init();", fmt::format("rpow_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
        case UnaryOpType::SUB_UNARY_SFPU:
            if (input_dtype == DataType::INT32) {
                return {
                    "binop_with_scalar_tile_init();",
                    fmt::format("sub_unary_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            } else if (input_dtype == DataType::UINT32) {
                return {
                    "binop_with_scalar_tile_init();",
                    fmt::format(
                        "sub_unary_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            } else {
                return {
                    "binop_with_scalar_tile_init();",
                    fmt::format("sub_unary_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
            }
        case UnaryOpType::ADD_UNARY_SFPU:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "binop_with_scalar_tile_init();",
                    fmt::format("add_unary_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "binop_with_scalar_tile_init();",
                    fmt::format(
                        "add_unary_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "binop_with_scalar_tile_init();",
                fmt::format("add_unary_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::MUL_UNARY_SFPU:
            if (input_dtype == DataType::INT32) {
                return {
                    "mul_unary_int32_tile_init();",
                    fmt::format("mul_unary_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "mul_unary_int32_tile_init();",
                    fmt::format(
                        "mul_unary_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "binop_with_scalar_tile_init();",
                fmt::format("mul_unary_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
        case UnaryOpType::DIV_UNARY_SFPU:
            return {
                "binop_with_scalar_tile_init();",
                fmt::format("div_unary_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(1.0f / param0)))};
        case UnaryOpType::UNARY_NE:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_ne_tile_init();",
                    fmt::format("unary_ne_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_ne_tile_init();",
                    fmt::format(
                        "unary_ne_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "unary_ne_tile_init();",
                fmt::format("unary_ne_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::UNARY_EQ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_eq_tile_init();",
                    fmt::format("unary_eq_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_eq_tile_init();",
                    fmt::format(
                        "unary_eq_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "unary_eq_tile_init();",
                fmt::format("unary_eq_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::UNARY_GT:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_gt_tile_init();",
                    fmt::format("unary_gt_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_gt_tile_init();",
                    fmt::format(
                        "unary_gt_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "unary_gt_tile_init();",
                fmt::format("unary_gt_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::UNARY_LT:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_lt_tile_init();",
                    fmt::format("unary_lt_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_lt_tile_init();",
                    fmt::format(
                        "unary_lt_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "unary_lt_tile_init();",
                fmt::format("unary_lt_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::UNARY_GE:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_ge_tile_init();",
                    fmt::format("unary_ge_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_ge_tile_init();",
                    fmt::format(
                        "unary_ge_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "unary_ge_tile_init();",
                fmt::format("unary_ge_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::UNARY_LE:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_le_tile_init();",
                    fmt::format("unary_le_tile_int32({}, {});", idst, scalar(int32_scalar_word(param0_raw, op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_le_tile_init();",
                    fmt::format(
                        "unary_le_tile_uint32({}, {});", idst, scalar(uint32_scalar_word(op_type, param0_raw)))};
            }
            return {
                "unary_le_tile_init();",
                fmt::format("unary_le_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};

        case UnaryOpType::SOFTPLUS: {
            TT_ASSERT(params.size() == 2, "Expected softplus to take 2 parameters");
            float param1 = params[1];
            return {
                "softplus_tile_init();",
                fmt::format(
                    "softplus_tile({}, {}, {}, {});",
                    idst,
                    scalar(std::bit_cast<uint32_t>(param0)),
                    scalar(std::bit_cast<uint32_t>(1.0f / param0)),  // Pass reciprocal to avoid doing it on device
                    scalar(std::bit_cast<uint32_t>(param1)))};
        }
        case UnaryOpType::XIELU: {
            TT_ASSERT(params.size() == 2, "Expected xielu to take 2 parameters (alpha_p, alpha_n)");
            float param1 = static_cast<float>(params[1]);
            return {
                "xielu_tile_init();",
                fmt::format(
                    "xielu_tile({}, {}, {});",
                    idst,
                    scalar(std::bit_cast<uint32_t>(param0)),
                    scalar(std::bit_cast<uint32_t>(param1)))};
        }
        case UnaryOpType::PRELU_SFPU: {
            return {
                "prelu_tile_init();",
                fmt::format("prelu_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
        }
        case UnaryOpType::TYPECAST:
            TT_ASSERT(params.size() == 2, "Expected eltwise_typecast to take 2 parameters");
            return {
                fmt::format(
                    "typecast_tile_init<{0}u, {1}u>();",
                    static_cast<uint32_t>(datatype_to_dataformat_converter((DataType)params[0])),
                    static_cast<uint32_t>(datatype_to_dataformat_converter((DataType)params[1]))),
                fmt::format(
                    "typecast_tile<{1}u, {2}u>({0});",
                    idst,
                    static_cast<uint32_t>(datatype_to_dataformat_converter((DataType)params[0])),
                    static_cast<uint32_t>(datatype_to_dataformat_converter((DataType)params[1])))};
        case UnaryOpType::BITCAST:
            // Bitcast uses identity kernel (copy_tile + pack_tile) - no LLK needed
            [[fallthrough]];
        case UnaryOpType::LOGIT:
            // Logit uses its own kernel (logit_kernel.cpp); scalars are passed via runtime args
            return {};
        case UnaryOpType::MAXIMUM:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_max_int32_tile_init();",
                    fmt::format(
                        "unary_max_int32_tile({}, {});",
                        idst,
                        scalar(int32_scalar_word(truncated(param0_raw), op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_max_uint32_tile_init();",
                    fmt::format(
                        "unary_max_uint32_tile({}, {});",
                        idst,
                        scalar(uint32_scalar_word(op_type, truncated(param0_raw))))};
            }
            return {
                "unary_max_tile_init();",
                fmt::format("unary_max_tile({}, {});", idst, scalar(float_scalar_bits(param0, input_dtype)))};

        case UnaryOpType::MINIMUM:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "unary_min_int32_tile_init();",
                    fmt::format(
                        "unary_min_int32_tile({}, {});",
                        idst,
                        scalar(int32_scalar_word(truncated(param0_raw), op_type)))};
            }
            if (input_dtype == DataType::UINT32) {
                return {
                    "unary_min_uint32_tile_init();",
                    fmt::format(
                        "unary_min_uint32_tile({}, {});",
                        idst,
                        scalar(uint32_scalar_word(op_type, truncated(param0_raw))))};
            }
            return {
                "unary_min_tile_init();",
                fmt::format("unary_min_tile({}, {});", idst, scalar(float_scalar_bits(param0, input_dtype)))};

        case UnaryOpType::CELU:
            return {
                "celu_tile_init();",
                fmt::format(
                    "celu_tile({}, {}, {});",
                    idst,
                    scalar(std::bit_cast<uint32_t>(param0)),
                    scalar(std::bit_cast<uint32_t>(1.0f / param0)))};
        // softcap takes beta with 1/beta precomputed here, so the kernel never divides. The
        // check is repeated from UnaryDeviceOperation::validate because fused activation chains
        // (ttnn::multiply's lhs/rhs/post_activations) reach this emitter without going through it.
        case UnaryOpType::SOFTCAP:
            TT_FATAL(param0 != 0.0f, "SOFTCAP requires a non-zero beta");
            return {
                "softcap_tile_init();",
                fmt::format(
                    "softcap_tile({}, {:#x}u, {:#x}u);",
                    idst,
                    std::bit_cast<uint32_t>(param0),
                    std::bit_cast<uint32_t>(1.0f / param0))};
        case UnaryOpType::POLYGAMMA: {
            TT_ASSERT(params.size() == 2, "Expected polygamma to take 2 parameters (n, scale)");
            float param1 = static_cast<float>(params[1]);
            return {
                "polygamma_tile_init();",
                fmt::format(
                    "polygamma_tile({}, {:#x}u, {:#x}u);",
                    idst,
                    std::bit_cast<uint32_t>(param0),
                    std::bit_cast<uint32_t>(param1))};
        }
        case UnaryOpType::HARDSHRINK: {
            uint32_t lambda_bits = std::bit_cast<uint32_t>(param0);
            if (input_dtype.has_value() && *input_dtype == DataType::BFLOAT16) {
                // For BF16 inputs, pre-round lambda to BF16 precision (RNE) then
                // re-expand to FP32. This ensures the SFPU's FP32→FP19b truncation
                // preserves the BF16 value exactly, matching the input's precision.
                uint32_t bf16 = (lambda_bits + 0x7FFFu + ((lambda_bits >> 16) & 1u)) >> 16;
                lambda_bits = bf16 << 16;
            }
            return {"hardshrink_tile_init();", fmt::format("hardshrink_tile({}, {}u);", idst, lambda_bits)};
        }
        case UnaryOpType::SOFTSHRINK:
            return {
                "softshrink_tile_init();",
                fmt::format("softshrink_tile({}, {});", idst, scalar(std::bit_cast<uint32_t>(param0)))};
        case UnaryOpType::WHERE_TSS: {
            const char* data_format = (input_dtype == DataType::INT32)     ? "Int32"
                                      : (input_dtype == DataType::UINT32)  ? "UInt32"
                                      : (input_dtype == DataType::FLOAT32) ? "Float32"
                                                                           : "Float16_b";
            std::string where_call =
                fmt::format("where_tile<DataFormat::{0}>({1}, {2}, {3}, {1});", data_format, idst, 1, 2);
            return std::make_pair("where_tile_init();", where_call);
        }
        case UnaryOpType::MAC_TSS: {
            const char* data_format = (input_dtype == DataType::FLOAT32) ? "Float32" : "Float16_b";
            std::string mac_call =
                fmt::format("mac_tile<DataFormat::{0}>({1}, {2}, {3}, {1});", data_format, idst, 1, 2);
            return std::make_pair(fmt::format("mac_tile_init<DataFormat::{0}>();", data_format), mac_call);
        }
        case UnaryOpType::CLAMP_TSS: {
            float param1 = params[1];
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {
                    "clamp_tile_init();",
                    fmt::format(
                        "clamp_tile_int32({}, {}, {});",
                        idst,
                        scalar(static_cast<uint32_t>(static_cast<int32_t>(params[0]))),
                        scalar(static_cast<uint32_t>(static_cast<int32_t>(params[1]))))};
            }
            return {
                "clamp_tile_init();",
                fmt::format(
                    "clamp_tile({}, {}, {});",
                    idst,
                    scalar(float_scalar_bits(param0, input_dtype)),
                    scalar(float_scalar_bits(param1, input_dtype)))};
        }
        case UnaryOpType::HARDTANH: {
            float param1 = params[1];
            return {
                "hardtanh_tile_init();",
                fmt::format(
                    "hardtanh_tile({}, {}, {});",
                    idst,
                    scalar(float_scalar_bits(param0, input_dtype)),
                    scalar(float_scalar_bits(param1, input_dtype)))};
        }
        case UnaryOpType::THRESHOLD: {
            float param1 = params[1];
            return {
                "threshold_tile_init();",
                fmt::format(
                    "threshold_tile({}, {}, {});",
                    idst,
                    scalar(std::bit_cast<uint32_t>(param0)),
                    scalar(float_scalar_bits(param1, input_dtype)))};
        }
        case UnaryOpType::SELU: {
            TT_FATAL(params.size() == 2, "Expected selu to take 2 parameters");
            float param1 = params[1];
            return {
                "selu_tile_init();",
                fmt::format(
                    "selu_tile({}, {}, {});",
                    idst,
                    scalar(std::bit_cast<uint32_t>(param0)),
                    scalar(std::bit_cast<uint32_t>(param1)))};
        }
        case UnaryOpType::MISH: {
            return {
                fmt::format("mish_tile_init<{}u>();", (uint32_t)param0),
                fmt::format("mish_tile<{1}u>({0});", idst, (uint32_t)param0)};
        }
        case UnaryOpType::RSQRT: {
            return {
                "rsqrt_tile_init();",
                fmt::format("rsqrt_tile<RsqrtMode::{1}>({0});", idst, param0_raw ? "Fast" : "Default")};
        }
        case UnaryOpType::SQRT: {
            return {"sqrt_tile_init();", fmt::format("sqrt_tile<{1}>({0});", idst, param0_raw)};
        }
        default: TT_THROW("unexpected parameterized op type {}", op_type);
    };
}

std::pair<std::string, std::string> get_op_init_and_func_default(
    UnaryOpType op_type, std::string idst, std::optional<DataType> input_dtype) {
    switch (op_type) {
        case UnaryOpType::BITWISE_NOT: return {"bitwise_not_tile_init();", fmt::format("bitwise_not_tile({});", idst)};
        case UnaryOpType::RECIP: return {"recip_tile_init();", fmt::format("recip_tile({});", idst)};
        case UnaryOpType::GELU: return {"gelu_tile_init<0u>();", fmt::format("gelu_tile<0u>({});", idst)};
        case UnaryOpType::GELU_TANH: return {"gelu_tanh_tile_init();", fmt::format("gelu_tanh_tile({});", idst)};
        case UnaryOpType::LOG: return {"log_tile_init();", fmt::format("log_tile({});", idst)};
        case UnaryOpType::LOG1P: return {"log1p_tile_init();", fmt::format("log1p_tile({});", idst)};
        case UnaryOpType::TANH: return {"tanh_tile_init();", fmt::format("tanh_tile({});", idst)};
        case UnaryOpType::RELU:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            // For unsigned inputs, relu is the identity. Emit an empty op so the tile is just copied.
            if (input_dtype == DataType::UINT32 || input_dtype == DataType::UINT16 || input_dtype == DataType::UINT8) {
                return {};
            }
            if (input_dtype == DataType::INT32) {
                return {"relu_tile_init();", fmt::format("relu_tile_int32({});", idst)};
            }
            return {"relu_tile_init();", fmt::format("relu_tile({});", idst)};

        case UnaryOpType::SIGNBIT:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"signbit_tile_int32_init();", fmt::format("signbit_tile_int32({});", idst)};
            }
            return {"signbit_tile_init();", fmt::format("        signbit_tile({});", idst)};

        case UnaryOpType::SIN: return {"sin_tile_init();", fmt::format("sin_tile({});", idst)};
        case UnaryOpType::COS: return {"cos_tile_init();", fmt::format("cos_tile({});", idst)};
        case UnaryOpType::COSH: return {"cosh_tile_init();", fmt::format("cosh_tile({});", idst)};
        case UnaryOpType::SINH: return {"sinh_tile_init();", fmt::format("sinh_tile({});", idst)};
        case UnaryOpType::ISFINITE: return {"isfinite_tile_init();", fmt::format("isfinite_tile({});", idst)};
        case UnaryOpType::ISINF: return {"isinf_tile_init();", fmt::format("isinf_tile({});", idst)};
        case UnaryOpType::ISPOSINF: return {"isposinf_tile_init();", fmt::format("isposinf_tile({});", idst)};
        case UnaryOpType::ISNEGINF: return {"isneginf_tile_init();", fmt::format("isneginf_tile({});", idst)};
        case UnaryOpType::ISNAN: return {"isnan_tile_init();", fmt::format("isnan_tile({});", idst)};
        case UnaryOpType::LOGICAL_NOT_UNARY: {
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            const char* data_format;
            switch (input_dtype.value()) {
                case DataType::INT32: data_format = "Int32"; break;
                case DataType::UINT32: data_format = "UInt32"; break;
                case DataType::UINT16: data_format = "UInt16"; break;
                case DataType::FLOAT32: data_format = "Float32"; break;
                case DataType::BFLOAT16: data_format = "Float16_b"; break;
                case DataType::BFLOAT8_B: data_format = "Bfp8_b"; break;
                case DataType::BFLOAT4_B: data_format = "Bfp4_b"; break;
                default: TT_THROW("Unsupported data format for logical not unary: {}", input_dtype);
            }
            return {
                "logical_not_tile_init();", fmt::format("logical_not_tile<DataFormat::{0}>({1});", data_format, idst)};
        }
        case UnaryOpType::I0: return {"i0_tile_init();", fmt::format("i0_tile({});", idst)};
        case UnaryOpType::I1: return {"i1_tile_init();", fmt::format("i1_tile({});", idst)};
        case UnaryOpType::EXP: return {"exp_tile_init();", fmt::format("exp_tile({});", idst)};
        case UnaryOpType::SIGMOID: return {"sigmoid_tile_init();", fmt::format("sigmoid_tile({});", idst)};
        case UnaryOpType::ERF: return {"erf_tile_init<0u>();", fmt::format("erf_tile<0u>({0});", idst)};
        case UnaryOpType::ERFC: return {"erfc_tile_init();", fmt::format("erfc_tile({});", idst)};
        case UnaryOpType::ERFINV: return {"erfinv_tile_init();", fmt::format("erfinv_tile({});", idst)};
        case UnaryOpType::LOG10:
            // log10[x] = log[x]/log[10] = log[x]*0.4342944819032518; FP32@U32 0x3ede5bd9; FP16@U16 0x36f3;
            return {"log_with_base_tile_init();", fmt::format("log_with_base_tile({}, 0x3ede5bd9u);", idst)};
        case UnaryOpType::LOG2:  // log2[x] = log[x]*1.4426950408889634f; FP32@U32 0x3fb8aa3b; FP16@U16 0x3dc5;
            return {
                "log_with_base_tile_init();", fmt::format("log_with_base_tile<false, true>({}, 0x3fb8aa3bu);", idst)};
        case UnaryOpType::ABS:
            if (input_dtype == DataType::UINT32 || input_dtype == DataType::UINT16 || input_dtype == DataType::UINT8) {
                return {};
            }
            return {"abs_tile_init();", fmt::format("abs_tile({});", idst)};
        case UnaryOpType::ABS_INT32: return {"abs_tile_init();", fmt::format("abs_tile_int32({});", idst)};
        case UnaryOpType::SIGN: return {"sign_tile_init();", fmt::format("sign_tile({});", idst)};
        case UnaryOpType::SQUARE:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype.value() == DataType::INT32) {
                return {
                    "mul_int_tile_init<DataFormat::Int32>();",
                    fmt::format("mul_int_tile<DataFormat::Int32>({0}, {0}, {0});", idst)};
            }
            if (input_dtype.value() == DataType::UINT32) {
                return {
                    "mul_int_tile_init<DataFormat::UInt32>();",
                    fmt::format("mul_int_tile<DataFormat::UInt32>({0}, {0}, {0});", idst)};
            }
            if (input_dtype.value() == DataType::UINT16) {
                return {
                    "mul_int_tile_init<DataFormat::UInt16>();",
                    fmt::format("mul_int_tile<DataFormat::UInt16>({0}, {0}, {0});", idst)};
            }
            return {"square_tile_init();", fmt::format("square_tile({});", idst)};
        case UnaryOpType::TILED_PROD: return {"tiled_prod_tile_init();", fmt::format("tiled_prod_tile({});", idst)};
        case UnaryOpType::EQZ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype.value() == DataType::INT32) {
                return {"eqz_tile_init();", fmt::format("eqz_tile_int32({});", idst)};
            }
            if (input_dtype.value() == DataType::UINT16) {
                return {"eqz_tile_init();", fmt::format("eqz_tile_uint16({});", idst)};
            }
            if (input_dtype.value() == DataType::UINT32) {
                return {"eqz_tile_init();", fmt::format("eqz_tile_uint32({});", idst)};
            }
            return {"eqz_tile_init();", fmt::format("eqz_tile({});", idst)};
        case UnaryOpType::NEZ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"nez_tile_init();", fmt::format("nez_tile_int32({});", idst)};
            }
            if (input_dtype == DataType::UINT16) {
                return {"nez_tile_init();", fmt::format("nez_tile_uint16({});", idst)};
            }
            if (input_dtype.value() == DataType::UINT32) {
                return {"nez_tile_init();", fmt::format("nez_tile_uint32({});", idst)};
            }
            return {"nez_tile_init();", fmt::format("nez_tile({});", idst)};
        case UnaryOpType::LTZ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"ltz_tile_init();", fmt::format("ltz_tile_int32({});", idst)};
            }
            if (input_dtype == DataType::UINT32) {
                // No unsigned value is below zero, so the result is always 0.
                return {"fill_tile_init();", fmt::format("fill_tile_int<DataFormat::UInt32>({}, 0u);", idst)};
            }
            return {"ltz_tile_init();", fmt::format("        ltz_tile({});", idst)};

        case UnaryOpType::GTZ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"gtz_tile_init();", fmt::format("gtz_tile_int32({});", idst)};
            }
            if (input_dtype == DataType::UINT32) {
                // For unsigned x, x > 0 is x != 0.
                return {"nez_tile_init();", fmt::format("nez_tile_uint32({});", idst)};
            }
            return {"gtz_tile_init();", fmt::format("        gtz_tile({});", idst)};

        case UnaryOpType::GEZ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"gez_tile_init();", fmt::format("gez_tile_int32({});", idst)};
            }
            if (input_dtype == DataType::UINT32) {
                // Every unsigned value is at least zero, so the result is always 1.
                return {"fill_tile_init();", fmt::format("fill_tile_int<DataFormat::UInt32>({}, 1u);", idst)};
            }
            return {"gez_tile_init();", fmt::format("        gez_tile({});", idst)};

        case UnaryOpType::LEZ:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"lez_tile_init();", fmt::format("lez_tile_int32({});", idst)};
            }
            if (input_dtype == DataType::UINT32) {
                // For unsigned x, x <= 0 is x == 0.
                return {"eqz_tile_init();", fmt::format("eqz_tile_uint32({});", idst)};
            }
            return {"lez_tile_init();", fmt::format("        lez_tile({});", idst)};

        case UnaryOpType::SQRT: return {"sqrt_tile_init();", fmt::format("sqrt_tile({});", idst)};
        case UnaryOpType::RSQRT: return {"rsqrt_tile_init();", fmt::format("rsqrt_tile({});", idst)};
        case UnaryOpType::CBRT: return {"cbrt_tile_init();", fmt::format("cbrt_tile({});", idst)};
        case UnaryOpType::EXP2: return {"exp2_tile_init();", fmt::format("exp2_tile({});", idst)};
        case UnaryOpType::EXPM1: return {"expm1_tile_init();", fmt::format("expm1_tile({});", idst)};
        case UnaryOpType::ASIN: return {"asin_tile_init();", fmt::format("asin_tile({});", idst)};
        case UnaryOpType::ASINH: return {"asinh_tile_init();", fmt::format("asinh_tile({});", idst)};
        case UnaryOpType::ACOS: return {"acos_tile_init();", fmt::format("acos_tile({});", idst)};
        case UnaryOpType::ACOSH: return {"acosh_tile_init();", fmt::format("acosh_tile({});", idst)};
        case UnaryOpType::ATAN: return {"atan_tile_init();", fmt::format("atan_tile({});", idst)};
        case UnaryOpType::ATANH: return {"atanh_tile_init();", fmt::format("atanh_tile({});", idst)};
        case UnaryOpType::TAN: return {"tan_tile_init();", fmt::format("tan_tile({});", idst)};
        case UnaryOpType::SILU: return {"silu_tile_init();", fmt::format("silu_tile({});", idst)};
        case UnaryOpType::FLOOR:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            return {"rounding_op_tile_init();", fmt::format("floor_tile({});", idst)};
        case UnaryOpType::CEIL:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            return {"rounding_op_tile_init();", fmt::format("ceil_tile({});", idst)};
        case UnaryOpType::TRUNC:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            return {"rounding_op_tile_init();", fmt::format("trunc_tile({});", idst)};
        case UnaryOpType::FRAC:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            return {"rounding_op_tile_init();", fmt::format("frac_tile({});", idst)};
        case UnaryOpType::QUICK_GELU: return {"quick_gelu_tile_init();", fmt::format("quick_gelu_tile({});", idst)};
        case UnaryOpType::RELU6:
            if (input_dtype == DataType::UINT16) {
                return {"relu_max_tile_init();", fmt::format("relu_max_tile_uint16({}, 6u);", idst)};
            }
            // UINT8 is zero-extended to 32 bits in DST by the unpacker (high bits = 0), so the
            // U32-layout kernel clamps it correctly with the same unsigned compare logic.
            if (input_dtype == DataType::UINT32 || input_dtype == DataType::UINT8) {
                return {"relu_max_tile_init();", fmt::format("relu_max_tile_uint32({}, 6u);", idst)};
            }
            if (input_dtype == DataType::INT32) {
                return {"relu_max_tile_init();", fmt::format("relu_max_tile_int32({}, 6u);", idst)};
            }
            return {"relu_max_tile_init();", fmt::format("relu_max_tile({}, 0x40c00000u);", idst)};
        case UnaryOpType::NEG:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");
            if (input_dtype == DataType::INT32) {
                return {"negative_tile_init();", fmt::format("negative_tile_int32({});", idst)};
            }
            return {"negative_tile_init();", fmt::format("        negative_tile({});", idst)};

        case UnaryOpType::ALT_COMPLEX_ROTATE90:
            return {"alt_complex_rotate90_tile_init();", fmt::format("alt_complex_rotate90_tile({});", idst)};
        case UnaryOpType::HARDSIGMOID: return {"hardsigmoid_tile_init();", fmt::format("hardsigmoid_tile({});", idst)};
        case UnaryOpType::SOFTSIGN: return {"softsign_tile_init();", fmt::format("softsign_tile({});", idst)};
        case UnaryOpType::LGAMMA:
        case UnaryOpType::IDENTITY:
        case UnaryOpType::BITCAST:
            // Bitcast uses identity kernel (copy_tile + pack_tile) - no LLK needed
            // Parameters are input_dtype and output_dtype, but we don't need them for the kernel
        case UnaryOpType::HARDSWISH:
        case UnaryOpType::LOGSIGMOID: return {};
        case UnaryOpType::HARDMISH: return {"hardmish_tile_init();", fmt::format("hardmish_tile({});", idst)};
        case UnaryOpType::DIGAMMA: return {"digamma_tile_init();", fmt::format("digamma_tile({});", idst)};
        case UnaryOpType::TANHSHRINK: return {"tanhshrink_tile_init();", fmt::format("tanhshrink_tile({});", idst)};
        default: TT_THROW("Undefined non-parametrized op type {}", op_type);
    }
}

template <typename T>
std::map<std::string, std::string> get_defines_impl(
    UnaryOpType op_type,
    std::span<const T> params,
    const std::string& idst,
    std::string init_def,
    std::string func_def,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars) {
    std::pair<std::string, std::string> op_init_and_name =
        get_op_init_and_func(op_type, params, idst, input_dtype, runtime_scalars);
    std::map<std::string, std::string> defines = {
        {init_def, op_init_and_name.first}, {func_def, op_init_and_name.second}};
    update_macro_defines(op_type, defines);
    return defines;
}
}  // namespace

UnaryWithParam string_to_unary_with_param(const std::string& name) {
    if (name == "relu") {
        return UnaryWithParam(UnaryOpType::RELU);
    }
    if (name == "relu6") {
        return UnaryWithParam(UnaryOpType::RELU6);
    }
    if (name == "gelu") {
        return UnaryWithParam(UnaryOpType::GELU, static_cast<float>(false));
    }
    if (name == "gelu_approx") {
        return UnaryWithParam(UnaryOpType::GELU, static_cast<float>(true));
    }
    if (name == "gelu_tanh") {
        return UnaryWithParam(UnaryOpType::GELU_TANH);
    }
    if (name == "silu") {
        return UnaryWithParam(UnaryOpType::SILU);
    }
    if (name == "sigmoid") {
        return UnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(VecMode::RC), static_cast<float>(false)});
    }
    if (name == "sigmoid_approx") {
        return UnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(VecMode::RC), static_cast<float>(true)});
    }
    if (name == "hardsigmoid") {
        return UnaryWithParam(UnaryOpType::HARDSIGMOID);
    }
    if (name == "hardtanh") {
        return UnaryWithParam(UnaryOpType::HARDTANH, {-1.0f, 1.0f});  // min=-1, max=1 (default values)
    }
    if (name == "sqrt") {
        return UnaryWithParam(UnaryOpType::SQRT, {static_cast<float>(false)});
    }
    if (name == "rsqrt") {
        return UnaryWithParam(UnaryOpType::RSQRT, {static_cast<float>(false)});
    }
    if (name == "exp") {
        return UnaryWithParam(UnaryOpType::EXP, static_cast<float>(true));
    }
    if (name == "recip") {
        return UnaryWithParam(UnaryOpType::RECIP);
    }
    if (name == "log") {
        return UnaryWithParam(UnaryOpType::LOG, static_cast<float>(true));
    }
    if (name == "log1p") {
        return UnaryWithParam(UnaryOpType::LOG1P, static_cast<float>(true));
    }
    if (name == "tanh") {
        return UnaryWithParam(UnaryOpType::TANH, static_cast<float>(false));
    }
    if (name == "log2") {
        return UnaryWithParam(UnaryOpType::LOG2, static_cast<float>(true));
    }
    if (name == "log10") {
        return UnaryWithParam(UnaryOpType::LOG10, static_cast<float>(true));
    }
    if (name == "sin") {
        return UnaryWithParam(UnaryOpType::SIN);
    }
    if (name == "cos") {
        return UnaryWithParam(UnaryOpType::COS);
    }
    if (name == "cosh") {
        return UnaryWithParam(UnaryOpType::COSH);
    }
    if (name == "sinh") {
        return UnaryWithParam(UnaryOpType::SINH);
    }
    if (name == "abs") {
        return UnaryWithParam(UnaryOpType::ABS);
    }
    if (name == "abs_int32") {
        return UnaryWithParam(UnaryOpType::ABS_INT32);
    }
    if (name == "sign") {
        return UnaryWithParam(UnaryOpType::SIGN);
    }
    if (name == "square") {
        return UnaryWithParam(UnaryOpType::SQUARE);
    }
    if (name == "softplus") {
        return UnaryWithParam(UnaryOpType::SOFTPLUS, {1.0f, 20.0f});  // beta=1, threshold=20
    }
    if (name == "xielu") {
        return UnaryWithParam(UnaryOpType::XIELU, {0.8f, 0.8f});  // alpha_p=0.8, alpha_n=0.8
    }
    if (name == "selu") {
        // selu_tile takes the scale first and alpha second, the same order ttnn::selu exposes
        // them in. Values below are the exact values of the nearest floats to the published SELU
        // constants: 1.0507009873554804934193349852946 and 1.6732632423543772848170429916717.
        float scale = 1.05070102214813232421875f;
        float alpha = 1.67326319217681884765625f;
        return UnaryWithParam(UnaryOpType::SELU, {scale, alpha});
    }
    if (name == "alt_complex_rotate90") {
        return UnaryWithParam(UnaryOpType::ALT_COMPLEX_ROTATE90);
    }
    if (name == "hardmish") {
        // hardmish_tile takes no parameter; a parameter would route it to the parameterized
        // generator, which has no HARDMISH case and rejects it at the host.
        return UnaryWithParam(UnaryOpType::HARDMISH);
    }
    if (name == "mish") {
        return UnaryWithParam(UnaryOpType::MISH, static_cast<float>(false));
    }
    if (name == "mish_approx") {
        return UnaryWithParam(UnaryOpType::MISH, static_cast<float>(true));
    }
    TT_THROW("Unknown unary op: {}", name);
}

template <typename T>
std::map<std::string, std::string> get_defines(
    UnaryOpType op_type,
    std::optional<std::span<const std::type_identity_t<T>>> params,
    const std::string& id,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars) {
    std::string init_def = fmt::format("SFPU_OP_INIT_{}", id);
    std::string func_def = fmt::format("SFPU_OP_FUNC_{}", id);
    return get_defines_impl(
        op_type, params.value_or(std::span<const T>{}), idst, init_def, func_def, input_dtype, runtime_scalars);
}

template std::map<std::string, std::string> get_defines<float>(
    UnaryOpType op_type,
    std::optional<std::span<const float>> params,
    const std::string& id,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars);

template std::map<std::string, std::string> get_defines<std::int32_t>(
    UnaryOpType op_type,
    std::optional<std::span<const std::int32_t>> params,
    const std::string& id,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars);

template std::map<std::string, std::string> get_defines<std::uint32_t>(
    UnaryOpType op_type,
    std::optional<std::span<const std::uint32_t>> params,
    const std::string& id,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars);

template <typename T>
std::pair<std::string, std::string> get_op_init_and_func(
    UnaryOpType op_type,
    std::span<const T> params,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars) {
    return !params.empty() ? get_op_init_and_func_parameterized(op_type, params, idst, input_dtype, runtime_scalars)
                           : get_op_init_and_func_default(op_type, idst, input_dtype);
}

template std::pair<std::string, std::string> get_op_init_and_func<float>(
    UnaryOpType op_type,
    std::span<const float> params,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars);

template std::pair<std::string, std::string> get_op_init_and_func<std::int32_t>(
    UnaryOpType op_type,
    std::span<const std::int32_t> params,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars);

template std::pair<std::string, std::string> get_op_init_and_func<std::uint32_t>(
    UnaryOpType op_type,
    std::span<const std::uint32_t> params,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars);

// The source dtype of a TYPECAST or BITCAST is its first parameter and the target dtype is its second.
// They may be float, int32_t or uint32_t backed (EltwiseUnaryWithParam constructed with integers); read
// the active alternative. nullopt if the op has too few parameters.
static std::optional<DataType> typecast_dtype_param(const EltwiseUnaryWithParam& op, std::size_t param_index) {
    return std::visit(
        [param_index](auto params) -> std::optional<DataType> {
            if (params.size() <= param_index) {
                return std::nullopt;
            }
            return static_cast<DataType>(params[param_index]);
        },
        op.get_params());
}

std::optional<DataType> typecast_source_dtype(const EltwiseUnaryWithParam& op) {
    constexpr std::size_t kSourceDtypeParam = 0;
    return typecast_dtype_param(op, kSourceDtypeParam);
}

std::optional<DataType> typecast_target_dtype(const EltwiseUnaryWithParam& op) {
    constexpr std::size_t kTargetDtypeParam = 1;
    return typecast_dtype_param(op, kTargetDtypeParam);
}

std::optional<std::map<std::string, std::string>> get_bf16_kernel_defines(
    const std::vector<EltwiseUnaryWithParam>& op_chain,
    DataType input_dtype,
    DataType output_dtype,
    bool fp32_dest_acc_en,
    tt::ARCH arch) {
    // The generated kernels are fitted for BF16 data in a 16-bit DEST and exist for Blackhole and
    // Wormhole only.
    if (op_chain.size() != 1 || input_dtype != DataType::BFLOAT16 || output_dtype != DataType::BFLOAT16 ||
        fp32_dest_acc_en || (arch != tt::ARCH::BLACKHOLE && arch != tt::ARCH::WORMHOLE_B0)) {
        return std::nullopt;
    }
    const auto& op = op_chain[0];
    // Each case names its op where its kernel serves the call: on the boards it installs on, with the
    // parameters it is fitted for.
    std::string op_name;
    switch (op.type()) {
        case UnaryOpType::QUICK_GELU: op_name = arch == tt::ARCH::BLACKHOLE ? "quick_gelu" : ""; break;
        default: return std::nullopt;
    }
    if (op_name.empty()) {
        return std::nullopt;
    }
    return std::map<std::string, std::string>{
        {"SFPU_OP_CHAIN_0", "SFPU_OP_CHAIN_0_INIT_0 SFPU_OP_CHAIN_0_FUNC_0"},
        {"SFPU_OP_CHAIN_0_INIT_0", fmt::format("{}_tile_init();", op_name)},
        {"SFPU_OP_CHAIN_0_FUNC_0", fmt::format("{}_tile(0);", op_name)},
        {get_macro_definition(op.type()), "1"},
    };
}

std::map<std::string, std::string> get_block_defines(
    const std::vector<EltwiseUnaryWithParam>& op_chain,
    const std::string& block_id,
    const std::string& idst,
    std::optional<DataType> input_dtype,
    RuntimeScalars* runtime_scalars) {
    std::map<std::string, std::string> block_defines;
    std::string block_define;
    // A TYPECAST changes the dtype of the tile the ops after it see, so their kernel text is generated for
    // the cast's target dtype (its second parameter), not for the tensor's dtype: a dtype-dispatched op
    // such as UNARY_GT after an INT32->FLOAT32 cast must get the float compare, not the int32 one.
    std::optional<DataType> op_dtype = input_dtype;
    for (uint32_t i = 0; i < op_chain.size(); i++) {
        std::string init_def = fmt::format("SFPU_OP_CHAIN_{}_INIT_{}", block_id, i);
        std::string func_def = fmt::format("SFPU_OP_CHAIN_{}_FUNC_{}", block_id, i);
        block_define += init_def + " " + func_def + " ";
        block_defines.merge(std::visit(
            [&](auto params) {
                return get_defines_impl(
                    op_chain[i].type(), params, idst, init_def, func_def, op_dtype, runtime_scalars);
            },
            op_chain[i].get_params()));
        if (op_chain[i].type() == UnaryOpType::TYPECAST) {
            if (const auto target_dtype = typecast_target_dtype(op_chain[i])) {
                op_dtype = target_dtype;
            }
        }
    }
    block_defines[fmt::format("SFPU_OP_CHAIN_{}", block_id)] = block_define;
    return block_defines;
}

bool takes_runtime_scalars(UnaryOpType op_type) {
    switch (op_type) {
        case UnaryOpType::FILL:
        case UnaryOpType::RELU_MAX:
        case UnaryOpType::RELU_MIN:
        case UnaryOpType::POWER:
        case UnaryOpType::LEAKY_RELU:
        case UnaryOpType::HEAVISIDE:
        case UnaryOpType::BITWISE_XOR:
        case UnaryOpType::BITWISE_AND:
        case UnaryOpType::BITWISE_OR:
        case UnaryOpType::RIGHT_SHIFT:
        case UnaryOpType::LEFT_SHIFT:
        case UnaryOpType::REMAINDER:
        case UnaryOpType::FMOD:
        case UnaryOpType::RDIV:
        case UnaryOpType::RSUB:
        case UnaryOpType::RPOW:
        case UnaryOpType::ADD_UNARY_SFPU:
        case UnaryOpType::SUB_UNARY_SFPU:
        case UnaryOpType::MUL_UNARY_SFPU:
        case UnaryOpType::DIV_UNARY_SFPU:
        case UnaryOpType::UNARY_NE:
        case UnaryOpType::UNARY_EQ:
        case UnaryOpType::UNARY_GT:
        case UnaryOpType::UNARY_LT:
        case UnaryOpType::UNARY_GE:
        case UnaryOpType::UNARY_LE:
        case UnaryOpType::SOFTPLUS:
        case UnaryOpType::XIELU:
        case UnaryOpType::PRELU_SFPU:
        case UnaryOpType::MAXIMUM:
        case UnaryOpType::MINIMUM:
        case UnaryOpType::CELU:
        case UnaryOpType::SOFTSHRINK:
        case UnaryOpType::CLAMP_TSS:
        case UnaryOpType::HARDTANH:
        case UnaryOpType::THRESHOLD:
        case UnaryOpType::SELU:
        // Their kernels read the scalars from the unary program's packed_scalar args; the generated code has none.
        case UnaryOpType::WHERE_TSS:
        case UnaryOpType::MAC_TSS: return true;
        default: return false;
    }
}

EltwiseUnaryWithParam without_runtime_scalars(const EltwiseUnaryWithParam& op) {
    if (!takes_runtime_scalars(op.type())) {
        return op;
    }
    return std::visit(
        [&](auto params) -> EltwiseUnaryWithParam {
            using T = std::remove_const_t<typename decltype(params)::element_type>;
            std::vector<T> kept(params.size(), T{0});
            // RDIV's rounding mode is a template argument of rdiv_tile.
            if (op.type() == UnaryOpType::RDIV && params.size() > 1) {
                kept[1] = params[1];
            }
            return EltwiseUnaryWithParam(op.type(), kept);
        },
        op.get_params());
}

std::string unary_runtime_scalar_name(uint32_t index) { return fmt::format("sfpu_scalar{}", index); }

std::optional<QuasarSfpuOp> get_quasar_sfpu_op(const EltwiseUnaryWithParam& op, DataType dtype) {
    // The dtypes whose tiles are float in Dest (every MX format is unpacked to Float16_b), and INT32.
    const bool is_float = dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || is_mx(dtype);
    if (!is_float && dtype != DataType::INT32) {
        return std::nullopt;
    }
    // Parameter `index` of the op, or none.
    const auto param = [&](size_t index) {
        return std::visit(
            [&](auto params) -> std::optional<float> {
                if (index < params.size()) {
                    return static_cast<float>(params[index]);
                }
                return std::nullopt;
            },
            op.get_params());
    };
    // The tag on float tiles and the tag on INT32 tiles; an empty tag is none.
    const auto tags =
        [&](std::string float_tag, std::string int32_tag = {}, std::string values = {}) -> std::optional<QuasarSfpuOp> {
        std::string& tag = is_float ? float_tag : int32_tag;
        if (tag.empty()) {
            return std::nullopt;
        }
        return QuasarSfpuOp{.tag = std::move(tag), .values = std::move(values)};
    };
    // One tag for float and for INT32 tiles.
    const auto both = [&](const std::string& tag, std::string values = {}) {
        return tags(tag, tag, std::move(values));
    };
    // A float op whose parameter is the template flag of its tag: none or 0 is false, 1 is true.
    const auto with_flag = [&](std::string_view name) -> std::optional<QuasarSfpuOp> {
        const float flag = param(0).value_or(0.0f);
        if (flag != 0.0f && flag != 1.0f) {
            return std::nullopt;
        }
        return tags(fmt::format("{}<{}>", name, flag == 1.0f));
    };
    switch (op.type()) {
        case UnaryOpType::ABS: return tags("op::Abs");
        case UnaryOpType::ABS_INT32: return tags("", "op::Abs");
        case UnaryOpType::NEG: return both("op::Negative");
        case UnaryOpType::SIGN: return tags("op::Sign");
        case UnaryOpType::SIGNBIT: return both("op::Signbit");
        case UnaryOpType::SQUARE: return tags("op::Square");
        // APPROX is the kernel's approximation mode, which the *_tile call passes.
        case UnaryOpType::RECIP: return tags("op::Recip<APPROX>");
        case UnaryOpType::SQRT:
            // A parameter other than 0 asks for the fast variant, which has no tag.
            return param(0).value_or(0.0f) == 0.0f ? tags("op::Sqrt") : std::nullopt;
        case UnaryOpType::RSQRT: return param(0).value_or(0.0f) == 0.0f ? tags("op::Rsqrt<APPROX>") : std::nullopt;
        case UnaryOpType::CBRT: return tags("op::Cbrt");
        case UnaryOpType::FLOOR: return tags("op::Floor");
        case UnaryOpType::CEIL: return tags("op::Ceil");
        case UnaryOpType::TRUNC: return tags("op::Trunc");
        case UnaryOpType::FRAC: return tags("op::Frac");
        case UnaryOpType::ROUND: return tags("op::Round");

        case UnaryOpType::EXP: return with_flag("op::Exp");
        case UnaryOpType::EXP2: return tags("op::Exp2");
        case UnaryOpType::EXPM1: return tags("op::Expm1");
        case UnaryOpType::LOG: return with_flag("op::Log");
        case UnaryOpType::LOG10: return with_flag("op::LogWithBase");
        case UnaryOpType::LOG2: return with_flag("op::Log2");
        // log1p_tile ignores its flag on Quasar.
        case UnaryOpType::LOG1P: return tags("op::Log1p");
        case UnaryOpType::POWER_ITERATIVE: return tags("op::UnaryPowerIterative");
        case UnaryOpType::RPOW: return tags("op::Rpow");

        case UnaryOpType::SIN: return tags("op::Sine");
        case UnaryOpType::COS: return tags("op::Cosine");
        case UnaryOpType::TAN: return tags("op::Tangent");
        case UnaryOpType::ASIN: return tags("op::Asin");
        case UnaryOpType::ACOS: return tags("op::Acos");
        case UnaryOpType::ATAN: return tags("op::Atan");
        case UnaryOpType::SINH: return tags("op::Sinh");
        case UnaryOpType::COSH: return tags("op::Cosh");
        // tanh_tile ignores its flag on Quasar.
        case UnaryOpType::TANH: return tags("op::Tanh");
        case UnaryOpType::ASINH: return tags("op::Asinh");
        case UnaryOpType::ACOSH: return tags("op::Acosh");
        case UnaryOpType::ATANH: return tags("op::Atanh");

        // relu_tile is max(x, 0); the tag takes the 0 as a value.
        case UnaryOpType::RELU: return both("op::UnaryMax", "0u");
        case UnaryOpType::RELU6:
        case UnaryOpType::RELU_MAX: return tags("op::ReluMax");
        case UnaryOpType::RELU_MIN: return both("op::UnaryMax");
        case UnaryOpType::LEAKY_RELU:
        case UnaryOpType::PRELU_SFPU: return tags("op::LeakyRelu");
        case UnaryOpType::ELU: return tags("op::Elu");
        case UnaryOpType::CELU: return tags("op::Celu");
        case UnaryOpType::SELU: return tags("op::Selu");
        case UnaryOpType::GELU: return with_flag("op::Gelu");
        case UnaryOpType::SIGMOID:
            // The parameters are the vector mode and a flag Quasar ignores; a mode other than RC keeps the call.
            return param(0).value_or(static_cast<float>(VecMode::RC)) == static_cast<float>(VecMode::RC)
                       ? tags("op::Sigmoid")
                       : std::nullopt;
        case UnaryOpType::HARDSIGMOID: return tags("op::Hardsigmoid");
        case UnaryOpType::SILU: return tags("op::Silu");
        case UnaryOpType::MISH: return with_flag("op::Mish");
        case UnaryOpType::HARDMISH: return tags("op::Hardmish");
        case UnaryOpType::SOFTPLUS: return tags("op::Softplus");
        case UnaryOpType::SOFTSIGN: return tags("op::Softsign<APPROX>");
        case UnaryOpType::SOFTCAP: return tags("op::Softcap");
        case UnaryOpType::SOFTSHRINK: return tags("op::Softshrink");
        case UnaryOpType::HARDSHRINK: return tags("op::Hardshrink");
        case UnaryOpType::TANHSHRINK: return tags("op::Tanhshrink");
        case UnaryOpType::XIELU: return tags("op::Xielu");
        case UnaryOpType::THRESHOLD: return tags("op::Threshold");
        case UnaryOpType::HEAVISIDE: return tags("op::Heaviside");
        case UnaryOpType::CLAMP_TSS:
        case UnaryOpType::HARDTANH: return tags("op::Clamp");
        case UnaryOpType::MAXIMUM: return both("op::UnaryMax");
        case UnaryOpType::MINIMUM: return both("op::UnaryMin");

        case UnaryOpType::ERF: return with_flag("op::Erf");
        case UnaryOpType::ERFC: return tags("op::Erfc");
        case UnaryOpType::ERFINV: return tags("op::Erfinv");
        case UnaryOpType::DIGAMMA: return tags("op::Digamma");
        case UnaryOpType::POLYGAMMA: return tags("op::Polygamma<APPROX>");
        case UnaryOpType::I0: return tags("op::I0");
        case UnaryOpType::I1: return tags("op::I1<APPROX>");

        case UnaryOpType::ADD_UNARY_SFPU: return both("op::BinopWithScalar<sfpu::ADD>");
        case UnaryOpType::SUB_UNARY_SFPU: return both("op::BinopWithScalar<sfpu::SUB>");
        case UnaryOpType::MUL_UNARY_SFPU: return tags("op::BinopWithScalar<sfpu::MUL>");
        case UnaryOpType::DIV_UNARY_SFPU: return tags("op::BinopWithScalar<sfpu::DIV>");
        case UnaryOpType::RSUB: return tags("op::BinopWithScalar<sfpu::RSUB>", "op::RsubScalarInt");
        case UnaryOpType::RDIV: {
            // The second parameter is the rounding mode, a template argument of rdiv_tile.
            static constexpr const char* rounding_modes[] = {"None", "Trunc", "Floor"};
            const auto mode = param(1);
            if (mode != 0.0f && mode != 1.0f && mode != 2.0f) {
                return std::nullopt;
            }
            return tags(
                fmt::format("op::Rdiv<APPROX, ckernel::RoundingMode::{}>", rounding_modes[static_cast<int>(*mode)]));
        }
        case UnaryOpType::REMAINDER: return tags("op::Remainder");
        case UnaryOpType::FMOD: return tags("op::Fmod");

        case UnaryOpType::BITWISE_NOT: return tags("", "op::BitwiseNot");
        case UnaryOpType::BITWISE_AND: return tags("", "op::UnaryBitwise<sfpu::UnaryBitwiseOp::AND>");
        case UnaryOpType::BITWISE_OR: return tags("", "op::UnaryBitwise<sfpu::UnaryBitwiseOp::OR>");
        case UnaryOpType::BITWISE_XOR: return tags("", "op::UnaryBitwise<sfpu::UnaryBitwiseOp::XOR>");
        case UnaryOpType::LEFT_SHIFT: return tags("", "op::LeftShift");
        case UnaryOpType::RIGHT_SHIFT: return tags("", "op::RightShift");

        case UnaryOpType::EQZ: return both("op::ZeroComp<SfpuType::equal_zero>");
        case UnaryOpType::NEZ: return both("op::ZeroComp<SfpuType::not_equal_zero>");
        case UnaryOpType::LTZ: return both("op::ZeroComp<SfpuType::less_than_zero>");
        case UnaryOpType::GTZ: return both("op::ZeroComp<SfpuType::greater_than_zero>");
        case UnaryOpType::LEZ: return both("op::ZeroComp<SfpuType::less_than_equal_zero>");
        case UnaryOpType::GEZ: return both("op::ZeroComp<SfpuType::greater_than_equal_zero>");
        case UnaryOpType::UNARY_EQ:
            return tags("op::UnaryCompFloat<SfpuType::unary_eq>", "op::CompUnaryInt<SfpuType::unary_eq>");
        case UnaryOpType::UNARY_NE:
            return tags("op::UnaryCompFloat<SfpuType::unary_ne>", "op::CompUnaryInt<SfpuType::unary_ne>");
        case UnaryOpType::UNARY_GT:
            return tags("op::UnaryCompFloat<SfpuType::unary_gt>", "op::CompUnaryInt<SfpuType::unary_gt>");
        case UnaryOpType::UNARY_LT:
            return tags("op::UnaryCompFloat<SfpuType::unary_lt>", "op::CompUnaryInt<SfpuType::unary_lt>");
        case UnaryOpType::UNARY_GE:
            return tags("op::UnaryCompFloat<SfpuType::unary_ge>", "op::CompUnaryInt<SfpuType::unary_ge>");
        case UnaryOpType::UNARY_LE:
            return tags("op::UnaryCompFloat<SfpuType::unary_le>", "op::CompUnaryInt<SfpuType::unary_le>");
        case UnaryOpType::ISFINITE: return tags("op::IsinfIsnan<SfpuType::isfinite>");
        case UnaryOpType::ISINF: return tags("op::IsinfIsnan<SfpuType::isinf>");
        case UnaryOpType::ISPOSINF: return tags("op::IsinfIsnan<SfpuType::isposinf>");
        case UnaryOpType::ISNEGINF: return tags("op::IsinfIsnan<SfpuType::isneginf>");
        case UnaryOpType::ISNAN: return tags("op::IsinfIsnan<SfpuType::isnan>");
        case UnaryOpType::LOGICAL_NOT_UNARY: return both("op::LogicalNot");

        case UnaryOpType::FILL: return tags("op::FillBitcast", "op::Fill");
        default: return std::nullopt;
    }
}

// The arguments of the one call `text` holds, written `name<...>(arguments);`.
static std::string call_arguments(const std::string& text) {
    const auto open = text.find('(');
    TT_FATAL(
        open != std::string::npos && text.ends_with(");") && text.find(';') == text.size() - 1,
        "Expected one call, got \"{}\"",
        text);
    return text.substr(open + 1, text.size() - open - 3);
}

std::map<std::string, std::string> get_unary_chain_defines(
    const std::vector<EltwiseUnaryWithParam>& op_chain,
    DataType input_dtype,
    std::vector<uint32_t>& scalars,
    bool quasar_sfpu_op_types) {
    RuntimeScalars runtime_scalars{.arg_format = "get_arg(args::sfpu_scalar{})"};
    auto defines = get_block_defines(op_chain, "0", "0", input_dtype, &runtime_scalars);
    scalars = std::move(runtime_scalars.values);
    if (!quasar_sfpu_op_types) {
        return defines;
    }
    // The Dest tiles keep the input's dtype up to the first cast.
    std::vector<std::optional<QuasarSfpuOp>> sfpu_ops(op_chain.size());
    for (size_t i = 0; i < op_chain.size(); ++i) {
        if (op_chain[i].type() == UnaryOpType::TYPECAST || op_chain[i].type() == UnaryOpType::BITCAST) {
            break;
        }
        sfpu_ops[i] = get_quasar_sfpu_op(op_chain[i], input_dtype);
    }
    // Dest<in_id> takes the layout of float tiles from the input DFB; INT32 tiles are two's complement in Dest.
    const std::string_view dest = input_dtype == DataType::INT32 ? "Dest<sfpi::DataLayout::I32>" : "Dest<in_id>";
    for (size_t i = 0; i < op_chain.size(); ++i) {
        if (!sfpu_ops[i]) {
            continue;
        }
        std::string& init = defines.at(fmt::format("SFPU_OP_CHAIN_0_INIT_{}", i));
        std::string& func = defines.at(fmt::format("SFPU_OP_CHAIN_0_FUNC_{}", i));
        const std::string init_values = call_arguments(init);
        // The *_tile call takes the tile index, then the values.
        const std::string tile_arguments = call_arguments(func);
        TT_FATAL(
            tile_arguments == "0" || tile_arguments.starts_with("0, "), "Expected a call on tile 0, got \"{}\"", func);
        std::string values = tile_arguments == "0" ? "" : tile_arguments.substr(3);
        if (!sfpu_ops[i]->values.empty()) {
            values += (values.empty() ? "" : ", ") + sfpu_ops[i]->values;
        }
        // The SFPU TRISC borrows Dest for the op, init() included. Ops in a row share one loan.
        const bool opens_loan = i == 0 || !sfpu_ops[i - 1];
        const bool closes_loan = i + 1 == op_chain.size() || !sfpu_ops[i + 1];
        const std::string sfpu_op = fmt::format("SfpuOp<{}, SfpuReg::Dest, {}>", sfpu_ops[i]->tag, dest);
        init = fmt::format(
            "{}{}::init({});",
            opens_loan ? "tile_regs_borrow<DstClient::MATH, DstClient::SFPU>(); " : "",
            sfpu_op,
            init_values);
        func = fmt::format(
            "{}::tile(0{}{});{}",
            sfpu_op,
            values.empty() ? "" : ", VectorMode::RC, ",
            values,
            closes_loan ? " tile_regs_return<DstClient::MATH, DstClient::SFPU>();" : "");
        if (op_chain.size() == 1) {
            // The SrcS route reads the op and its values from these.
            defines["SFPU_OP_TAG_0"] = sfpu_ops[i]->tag;
            defines["SFPU_OP_INIT_VALUES_0"] = init_values;
            defines["SFPU_OP_VALUES_0"] = values;
        }
    }
    return defines;
}

// update split eltwise ops include macros
void update_macro_defines(UnaryOpType op_type, std::map<std::string, std::string>& defines) {
    defines[get_macro_definition(op_type)] = "1";
    // UInt32 GEZ / LTZ are emitted as fill_tile_int; the include does not depend on the dtype, so add it always.
    if (op_type == UnaryOpType::GEZ || op_type == UnaryOpType::LTZ) {
        defines["SFPU_OP_FILL_INCLUDE"] = "1";
    }
}

void add_input_dtype_defines(DataType dtype, std::map<std::string, std::string>& defines) {
    // Exactly one tag survives: the caller's dtype, except that an earlier float32 operand keeps INP_FLOAT32
    // over a later bf16-class one (the float32 SFPU variants are the accurate ones for both).
    const bool keep_float32 = defines.contains("INP_FLOAT32") && dtype != DataType::INT32 && dtype != DataType::UINT32;
    for (const char* tag : {"INP_FLOAT32", "INP_INT32", "INP_UINT32", "INP_FLOAT"}) {
        defines.erase(tag);
    }
    switch (dtype) {
        case DataType::INT32: defines["INP_INT32"] = "1"; break;
        case DataType::UINT32: defines["INP_UINT32"] = "1"; break;
        case DataType::FLOAT32: defines["INP_FLOAT32"] = "1"; break;
        default: defines[keep_float32 ? "INP_FLOAT32" : "INP_FLOAT"] = "1"; break;
    }
}

namespace {
constexpr std::string_view kGenericChainKernel = "eltwise_sfpu_metal2.cpp";
}  // namespace

std::string_view get_compute_kernel_path(UnaryOpType op_type, std::optional<DataType> input_dtype) {
    switch (op_type) {
        case UnaryOpType::LGAMMA:
            TT_FATAL(
                input_dtype.has_value(), "Missing input dtype: Expected a valid input dtype, but none was provided.");

            if (input_dtype.value() == DataType::BFLOAT16) {
                return "lgamma_fast_kernel.cpp";
            }
            return "lgamma_kernel.cpp";
        case UnaryOpType::IDENTITY: return "eltwise_identity_kernel.cpp";
        case UnaryOpType::WHERE_TSS: return "where_tss_kernel.cpp";
        case UnaryOpType::MAC_TSS: return "mac_tss_kernel.cpp";
        case UnaryOpType::LOGIT: return "logit_kernel.cpp";
        case UnaryOpType::HARDSWISH: return "hardswish_kernel.cpp";
        case UnaryOpType::LOGSIGMOID: return "logsigmoid_kernel.cpp";
        default: return kGenericChainKernel;
    }
}

bool uses_dedicated_compute_kernel(UnaryOpType op_type, std::optional<DataType> input_dtype) {
    return get_compute_kernel_path(op_type, input_dtype) != kGenericChainKernel;
}

bool compute_kernel_supports_work_queue(UnaryOpType op_type, std::optional<DataType> input_dtype) {
    const std::string_view kernel = get_compute_kernel_path(op_type, input_dtype);
    return kernel == kGenericChainKernel || kernel == "eltwise_identity_kernel.cpp" || kernel == "hardswish_kernel.cpp";
}

std::uint32_t pack_scalar_runtime_arg_impl(float param, DataType dtype) {
    if (dtype == DataType::UINT32 || dtype == DataType::INT32) {
        return std::bit_cast<std::uint32_t>(static_cast<std::int32_t>(param));
    }
    // This handles the case where dtype is not an integer type
    return std::bit_cast<std::uint32_t>(param);
}

std::uint32_t pack_scalar_runtime_arg_impl(std::uint32_t param, DataType dtype) {
    if (dtype == DataType::INT32 || dtype == DataType::UINT32) {
        return param;
    }
    return std::bit_cast<std::uint32_t>(static_cast<float>(param));
}

std::uint32_t pack_scalar_runtime_arg_impl(std::int32_t param, DataType dtype) {
    if (dtype == DataType::INT32 || dtype == DataType::UINT32) {
        return std::bit_cast<std::uint32_t>(param);
    }
    return std::bit_cast<std::uint32_t>(static_cast<float>(param));
}

std::optional<std::string> get_pack_relu_config(
    const std::vector<EltwiseUnaryWithParam>& op_chain,
    DataType input_dtype,
    DataType output_dtype,
    bool fp32_dest_acc_en,
    bool sharded) {
    // The packer compares BF16 bit patterns as it writes a 16-bit DEST tile out. Unsharded, the reader
    // and writer bound the program and the SFPU pass hides under them, so the route gains nothing.
    if (op_chain.size() != 1 || input_dtype != DataType::BFLOAT16 || output_dtype != DataType::BFLOAT16 ||
        fp32_dest_acc_en || !sharded) {
        return std::nullopt;
    }
    const auto& op = op_chain[0];
    switch (op.type()) {
        case UnaryOpType::RELU: return "ReluConfig::zero()";
        case UnaryOpType::RELU_MIN:
            if (op.get_param_as<float>(0) == 0.0f) {
                return "ReluConfig::zero()";
            }
            return std::nullopt;
        case UnaryOpType::THRESHOLD:
            if (op.get_param_as<float>(0) == 0.0f && op.get_param_as<float>(1) == 0.0f) {
                return "ReluConfig::zero()";
            }
            return std::nullopt;
        case UnaryOpType::RELU6: return "ReluConfig::max_threshold(0x40c0)";
        case UnaryOpType::RELU_MAX:
            if (op.get_param_as<float>(0) == 6.0f) {
                return "ReluConfig::max_threshold(0x40c0)";
            }
            return std::nullopt;
        default: return std::nullopt;
    }
}

uint32_t pack_scalar_runtime_arg(const EltwiseUnaryWithParam& op, size_t index, DataType dtype) {
    return std::visit(
        [index, dtype](const auto& op_specialization) -> uint32_t {
            if (auto param = op_specialization.get_param_if(index)) {
                return pack_scalar_runtime_arg_impl(*param, dtype);
            }
            TT_THROW("Unsupported parameter type for index {}", index);
        },
        op.base);
}

bool is_non_finite_at_zero(const EltwiseUnaryWithParam& op) {
    switch (op.type()) {
        case UnaryOpType::RECIP:
        case UnaryOpType::RSQRT:
        case UnaryOpType::LOG:
        case UnaryOpType::LOG2:
        case UnaryOpType::LOG10:
        case UnaryOpType::ACOSH:
        case UnaryOpType::LGAMMA:
        case UnaryOpType::DIGAMMA:
        case UnaryOpType::POLYGAMMA:
        case UnaryOpType::RDIV: return true;
        case UnaryOpType::POWER: return op.get_param_as<float>(0).value_or(0.0f) < 0.0f;
        case UnaryOpType::LOGIT: {
            // eps < 0 (None) skips the clamp, and a clamp range reaching 0 keeps it: log(0 / (1 - 0)) is -inf.
            const float eps = op.get_param_as<float>(0).value_or(-1.0f);
            return std::min(eps, 1.0f - eps) <= 0.0f;
        }
        default: return false;
    }
}
}  // namespace ttnn::operations::unary::utils

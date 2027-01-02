// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_ng_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/assert.hpp>
// log_info / log_warning in native_tuning(). Included explicitly rather than left to arrive
// transitively: this target is a unity build, so a missing include here still compiles.
#include <tt-logger/tt-logger.hpp>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <type_traits>

#include <fmt/core.h>
#include <fmt/format.h>
#include <enchantum/enchantum.hpp>

namespace ttnn::operations::experimental::quasar::binary_ng {

struct Lowercase {
    std::string_view view;
};

}  // namespace ttnn::operations::experimental::quasar::binary_ng

template <>
struct fmt::formatter<ttnn::operations::experimental::quasar::binary_ng::Lowercase> : fmt::formatter<std::string_view> {
    auto format(
        const ttnn::operations::experimental::quasar::binary_ng::Lowercase& value, fmt::format_context& ctx) const {
        auto out = ctx.out();
        for (char c : value.view) {
            *out++ = std::tolower(static_cast<unsigned char>(c));
        }
        return out;
    }
};

namespace ttnn::operations::experimental::quasar::binary_ng {

//  EnumT can either be FpuBinaryOp or SfpuBinaryOp
template <class EnumT>
OpConfig::OpConfig(
    BinaryOpType binary_op_type,
    std::in_place_type_t<EnumT>,
    std::optional<DataType> dtype,
    const std::optional<binary::BinaryOpParams>& op_params) :
    binary_op(EnumT::SUB) {
    switch (binary_op_type) {
        case BinaryOpType::ADD: binary_op = EnumT::ADD; break;
        case BinaryOpType::SUB: break;
        case BinaryOpType::MUL: binary_op = EnumT::MUL; break;
        case BinaryOpType::DIV:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::DIV;
            } else {
                process_rhs = unary::UnaryOpType::RECIP;
                binary_op = FpuBinaryOp::MUL;
            }
            break;
        case BinaryOpType::DIV_FLOOR: binary_op = SfpuBinaryOp::DIV_FLOOR; break;
        case BinaryOpType::DIV_TRUNC: binary_op = SfpuBinaryOp::DIV_TRUNC; break;
        case BinaryOpType::REMAINDER: binary_op = SfpuBinaryOp::REMAINDER; break;
        case BinaryOpType::FMOD: binary_op = SfpuBinaryOp::FMOD; break;
        // b - a
        case BinaryOpType::RSUB:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::RSUB;
            } else {
                process_lhs = unary::UnaryOpType::NEG;
                binary_op = FpuBinaryOp::ADD;
            }
            break;
        case BinaryOpType::LT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LT;
            } else {
                postprocess = unary::UnaryOpType::LTZ;
            }
            break;
        case BinaryOpType::GT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::GT;
            } else {
                postprocess = unary::UnaryOpType::GTZ;
            }
            break;
        case BinaryOpType::GE:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::GE;
            } else {
                postprocess = unary::UnaryOpType::GEZ;
            }
            break;
        case BinaryOpType::LE:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LE;
            } else {
                postprocess = unary::UnaryOpType::LEZ;
            }
            break;
        case BinaryOpType::EQ:
            if (is_sfpu_op() && (dtype == DataType::FLOAT32 || dtype == DataType::BFLOAT16)) {
                binary_op = SfpuBinaryOp::EQ;
            } else {
                postprocess = unary::UnaryOpType::EQZ;
            }
            break;
        case BinaryOpType::NE:
            if (is_sfpu_op() && (dtype == DataType::FLOAT32 || dtype == DataType::BFLOAT16)) {
                binary_op = SfpuBinaryOp::NE;
            } else {
                postprocess = unary::UnaryOpType::NEZ;
            }
            break;
        // (a-b)**2
        case BinaryOpType::SQUARED_DIFFERENCE: postprocess = unary::UnaryOpType::SQUARE; break;
        // gelu(a+b)
        case BinaryOpType::BIAS_GELU: {
            binary_op = EnumT::ADD;
            const auto* gelu_params =
                op_params.has_value() ? std::get_if<binary::BiasGeluParams>(&op_params.value()) : nullptr;
            const bool fast_and_approximate = gelu_params != nullptr && gelu_params->fast_and_approximate;
            // The parameter is required: without it this reaches gelu_tile's default template
            // argument, which is the approximate variant, where ttnn.gelu defaults to exact.
            postprocess = unary::EltwiseUnaryWithParam{unary::UnaryOpType::GELU, fast_and_approximate ? 1.0f : 0.0f};
            break;
        }
        case BinaryOpType::LOGICAL_AND:
            process_lhs = unary::UnaryOpType::NEZ;
            process_rhs = unary::UnaryOpType::NEZ;
            binary_op = EnumT::MUL;
            postprocess = unary::UnaryOpType::NEZ;
            break;
        case BinaryOpType::LOGICAL_OR:
            process_lhs = unary::UnaryOpType::NEZ;
            process_rhs = unary::UnaryOpType::NEZ;
            binary_op = EnumT::ADD;
            postprocess = unary::UnaryOpType::NEZ;
            break;
        case BinaryOpType::LOGICAL_XOR:
            process_lhs = unary::UnaryOpType::NEZ;
            process_rhs = unary::UnaryOpType::NEZ;
            postprocess = unary::UnaryOpType::NEZ;
            break;
        // a * (2**b)
        case BinaryOpType::LDEXP:
            process_rhs = unary::UnaryOpType::EXP2;
            binary_op = EnumT::MUL;
            break;
        // log( exp(a) + exp(b) )
        case BinaryOpType::LOGADDEXP:
            process_lhs = unary::UnaryOpType::EXP;
            process_rhs = unary::UnaryOpType::EXP;
            binary_op = EnumT::ADD;
            postprocess = unary::UnaryOpType::LOG;
            break;
        // log2( 2**a + 2**b )
        case BinaryOpType::LOGADDEXP2:
            process_lhs = unary::UnaryOpType::EXP2;
            process_rhs = unary::UnaryOpType::EXP2;
            binary_op = EnumT::ADD;
            postprocess = unary::UnaryOpType::LOG2;
            break;
        case BinaryOpType::BITWISE_AND:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::BITWISE_AND;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::BITWISE_OR:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::BITWISE_OR;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::BITWISE_XOR:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::BITWISE_XOR;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::LEFT_SHIFT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LEFT_SHIFT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::RIGHT_SHIFT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::RIGHT_SHIFT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::LOGICAL_RIGHT_SHIFT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LOGICAL_RIGHT_SHIFT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::POWER:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::POWER;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::QUANT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::QUANT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::REQUANT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::REQUANT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::DEQUANT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::DEQUANT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::MAXIMUM:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::MAXIMUM;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::MINIMUM:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::MINIMUM;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::GCD:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::GCD;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::LCM:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LCM;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::XLOGY:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::XLOGY;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::ATAN2:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::ATAN2;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::WHERE_TTS:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::WHERE;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::WHERE_TST:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::WHERE;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        // sqrt(a^2 + b^2)
        case BinaryOpType::HYPOT:
            process_lhs = unary::UnaryOpType::SQUARE;
            process_rhs = unary::UnaryOpType::SQUARE;
            binary_op = EnumT::ADD;
            postprocess = unary::UnaryOpType::SQRT;
            break;
        case BinaryOpType::ISCLOSE: binary_op = SfpuBinaryOp::ISCLOSE; break;
        default: TT_THROW("Unsupported binary op {}", binary_op_type);
    }
}

std::pair<std::string, std::string> get_sfpu_init_fn(OpConfig::SfpuBinaryOp sfpu_binary_op, DataType dtype) {
    using enum OpConfig::SfpuBinaryOp;

    std::optional<std::string> int_data_format;
    if (dtype == DataType::INT32 || dtype == DataType::UINT32 || dtype == DataType::UINT16) {
        int_data_format = (dtype == DataType::INT32) ? "Int32" : (dtype == DataType::UINT32) ? "UInt32" : "UInt16";
    }
    switch (sfpu_binary_op) {
        case ADD:
            if (int_data_format) {
                return {"add_int_tile_init();", fmt::format("add_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"add_binary_tile_init();", "add_binary_tile"};
        case SUB:
            if (int_data_format) {
                return {"sub_int_tile_init();", fmt::format("sub_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"sub_binary_tile_init();", "sub_binary_tile"};
        case MUL:
            if (int_data_format) {
                return {
                    fmt::format("mul_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("mul_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"mul_binary_tile_init();", "mul_binary_tile"};
        case DIV:
            if (dtype == DataType::INT32) {
                return {"div_int32_tile_init();", "div_int32_tile"};
            } else {
                return {"div_binary_tile_init();", "div_binary_tile"};
            }
        case DIV_FLOOR: return {"div_int32_floor_tile_init();", "div_int32_floor_tile"};
        case DIV_TRUNC: return {"div_int32_trunc_tile_init();", "div_int32_trunc_tile"};
        case REMAINDER:
            if (dtype == DataType::UINT32 || dtype == DataType::UINT16 || dtype == DataType::UINT8) {
                TT_THROW("Unsupported data type for remainder {}", dtype);
            } else if (dtype == DataType::INT32) {
                return {"remainder_int32_tile_init();", "remainder_int32_tile"};
            } else {
                return {"remainder_binary_tile_init();", "remainder_binary_tile"};
            }
        case FMOD:
            if (dtype == DataType::INT32) {
                return {"fmod_int32_tile_init();", "fmod_int32_tile"};
            } else {
                return {"fmod_binary_tile_init();", "fmod_binary_tile"};
            }
        case POWER: return {"power_binary_tile_init();", "power_binary_tile"};
        case RSUB:
            if (int_data_format) {
                return {"rsub_int_tile_init();", fmt::format("rsub_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"rsub_binary_tile_init();", "rsub_binary_tile"};
        case GCD: return {"gcd_tile_init();", "gcd_tile"};
        case LCM: return {"lcm_tile_init();", "lcm_tile"};
        case LEFT_SHIFT:
            return {
                "binary_shift_tile_init();",
                fmt::format("binary_left_shift_tile<DataFormat::{}>", int_data_format.value_or("Int32"))};
        case RIGHT_SHIFT:
            return {
                "binary_shift_tile_init();",
                fmt::format("binary_right_shift_tile<DataFormat::{}>", int_data_format.value_or("Int32"))};
        case LOGICAL_RIGHT_SHIFT:
            return {
                "binary_shift_tile_init();",
                fmt::format("binary_logical_right_shift_tile<DataFormat::{}>", int_data_format.value_or("Int32"))};
        case BITWISE_AND:
            return {
                "binary_bitwise_tile_init();",
                fmt::format("bitwise_and_binary_tile<DataFormat::{}>", int_data_format.value_or("UInt16"))};
        case BITWISE_OR:
            return {
                "binary_bitwise_tile_init();",
                fmt::format("bitwise_or_binary_tile<DataFormat::{}>", int_data_format.value_or("UInt16"))};
        case BITWISE_XOR:
            return {
                "binary_bitwise_tile_init();",
                fmt::format("bitwise_xor_binary_tile<DataFormat::{}>", int_data_format.value_or("UInt16"))};
        case MAXIMUM:
            if (dtype == DataType::INT32) {
                return {"binary_max_int32_tile_init();", "binary_max_int32_tile"};
            } else if (dtype == DataType::UINT32) {
                return {"binary_max_uint32_tile_init();", "binary_max_uint32_tile"};
            } else {
                return {"binary_max_tile_init();", "binary_max_tile"};
            }
        case MINIMUM:
            if (dtype == DataType::INT32) {
                return {"binary_min_int32_tile_init();", "binary_min_int32_tile"};
            } else if (dtype == DataType::UINT32) {
                return {"binary_min_uint32_tile_init();", "binary_min_uint32_tile"};
            } else {
                return {"binary_min_tile_init();", "binary_min_tile"};
            }
        case QUANT: return {"quant_tile_init(get_arg_val<uint32_t>(QUANT_ZERO_POINT_RT_ARGS_IDX));", "quant_tile"};
        case REQUANT:
            return {"requant_tile_init(get_arg_val<uint32_t>(QUANT_ZERO_POINT_RT_ARGS_IDX));", "requant_tile"};
        case DEQUANT:
            return {"dequant_tile_init(get_arg_val<uint32_t>(QUANT_ZERO_POINT_RT_ARGS_IDX));", "dequant_tile"};
        case XLOGY: return {"xlogy_binary_tile_init();", "xlogy_binary_tile"};
        case ATAN2: return {"atan2_binary_tile_init();", "atan2_binary_tile"};
        case LT:
            if (int_data_format) {
                return {
                    fmt::format("lt_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("lt_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"lt_binary_tile_init();", "lt_binary_tile"};
        case GT:
            if (int_data_format) {
                return {
                    fmt::format("gt_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("gt_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"gt_binary_tile_init();", "gt_binary_tile"};
        case GE:
            if (int_data_format) {
                return {
                    fmt::format("ge_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("ge_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"ge_binary_tile_init();", "ge_binary_tile"};
        case LE:
            if (int_data_format) {
                return {
                    fmt::format("le_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("le_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"le_binary_tile_init();", "le_binary_tile"};
        case EQ:
            if (dtype == DataType::FLOAT32 || dtype == DataType::BFLOAT16) {
                return {"eq_binary_tile_init();", "eq_binary_tile"};
            }
            TT_THROW("SFPU EQ binary tile is only defined for Float32");
        case NE:
            if (dtype == DataType::FLOAT32 || dtype == DataType::BFLOAT16) {
                return {"ne_binary_tile_init();", "ne_binary_tile"};
            }
            TT_THROW("SFPU NE binary tile is only defined for Float32");
        case WHERE: {
            const char* data_format = (dtype == DataType::INT32)     ? "Int32"
                                      : (dtype == DataType::UINT32)  ? "UInt32"
                                      : (dtype == DataType::FLOAT32) ? "Float32"
                                                                     : "Float16_b";
            return {"where_tile_init();", fmt::format("where_tile<DataFormat::{}>", data_format)};
        }
        case ISCLOSE: return {"isclose_binary_tile_init();", "isclose_binary_tile<(bool)ISCLOSE_EQUAL_NAN>"};
        default: TT_THROW("Unsupported sfpu binary op {}", sfpu_binary_op);
    }
}

// The Quasar SFPU op tag (ckernel::op) of a binary op on tiles of `dtype`, or none: the op then keeps its *_tile call.
std::optional<std::string> get_sfpu_op_tag(OpConfig::SfpuBinaryOp sfpu_binary_op, DataType dtype) {
    using enum OpConfig::SfpuBinaryOp;

    if (dtype == DataType::INT32) {
        return sfpu_binary_op == ADD ? std::optional<std::string>{"op::Add<>"} : std::nullopt;
    }
    if (dtype != DataType::FLOAT32 && dtype != DataType::BFLOAT16 && !is_mx(dtype)) {
        return std::nullopt;
    }
    switch (sfpu_binary_op) {
        case ADD: return "op::Add<>";
        case SUB: return "op::Sub";
        case MUL: return "op::Mul";
        case DIV: return "op::Div";
        case RSUB: return "op::Rsub";
        case POWER: return "op::BinaryPow";
        case REMAINDER: return "op::BinaryRemainder";
        case MAXIMUM: return "op::BinaryMax";
        case MINIMUM: return "op::BinaryMin";
        case ATAN2: return "op::Atan2<APPROX>";
        case LT: return "op::CompFloat<SfpuType::lt>";
        case GT: return "op::CompFloat<SfpuType::gt>";
        case LE: return "op::CompFloat<SfpuType::le>";
        case GE: return "op::CompFloat<SfpuType::ge>";
        case EQ: return "op::CompFloat<SfpuType::eq>";
        case NE: return "op::CompFloat<SfpuType::ne>";
        default: return std::nullopt;
    }
}

// in0 OP in1 == in1 OP in0.
bool is_commutative(OpConfig::SfpuBinaryOp sfpu_binary_op) {
    using enum OpConfig::SfpuBinaryOp;
    return sfpu_binary_op == ADD || sfpu_binary_op == MUL || sfpu_binary_op == MAXIMUM || sfpu_binary_op == MINIMUM ||
           sfpu_binary_op == EQ || sfpu_binary_op == NE;
}

std::map<std::string, std::string> OpConfig::as_defines(DataType dtype) const {
    std::map<std::string, std::string> defines;

    if (!is_sfpu_op()) {
        auto fpu_binary_op = std::get<FpuBinaryOp>(binary_op);
        auto binary_op_str = enchantum::to_string(fpu_binary_op);
        defines["BINARY_OP"] = fmt::format("{}_tiles", Lowercase{binary_op_str});
        defines["BINARY_OP_TYPE"] = fmt::format("EltwiseBinaryType::ELW{}", binary_op_str);
        return defines;
    }
    auto&& [tile_init, tile_fn] = get_sfpu_init_fn(std::get<SfpuBinaryOp>(binary_op), dtype);
    defines["BINARY_SFPU_INIT"] = std::move(tile_init);
    defines["BINARY_SFPU_OP"] = std::move(tile_fn);
    if (auto tag = get_sfpu_op_tag(std::get<SfpuBinaryOp>(binary_op), dtype)) {
        defines["BINARY_SFPU_OP_TAG"] = std::move(*tag);
        if (is_commutative(std::get<SfpuBinaryOp>(binary_op))) {
            defines["BINARY_SFPU_COMMUTATIVE"] = "1";
        }
    }
    return defines;
}

void add_activation_defines(
    std::map<std::string, std::string>& defines,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    std::string_view operand,
    std::optional<DataType> dtype) {
    // As in unary::utils::get_block_defines, the ops after a TYPECAST are generated for its target dtype.
    std::optional<DataType> op_dtype = dtype;
    defines[fmt::format("PROCESS_{}_ACTIVATIONS(i)", operand)] = std::accumulate(
        activations.begin(),
        activations.end(),
        std::string{},
        [&](std::string&& process, const unary::EltwiseUnaryWithParam& a) {
            const auto& [op_init, op_func] = std::visit(
                [&](auto params) { return unary::utils::get_op_init_and_func(a.type(), params, "i", op_dtype); },
                a.get_params());
            process += op_init;
            process += op_func;
            unary::utils::update_macro_defines(a.type(), defines);
            if (a.type() == unary::UnaryOpType::TYPECAST) {
                if (const auto target_dtype = unary::utils::typecast_target_dtype(a)) {
                    op_dtype = target_dtype;
                }
            }
            return std::move(process);
        });
}

std::map<std::string, std::string> make_dataflow_defines(
    const DataType dtype, const std::optional<DataType> b_dtype_opt) {
    std::map<std::string, std::string> defines;
    const auto b_dtype = b_dtype_opt.value_or(dtype);
    // to maintain backward compatibility, we need to support both dtype and b_dtype
    if (dtype == DataType::FLOAT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM"] = "fill_tile_with_first_column_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_RM"] = "fill_tile_with_first_row_rm";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element<float>";
        defines["FILL_WITH_VALUE_FLOAT"] = "fill_with_val<1024, float>";
    } else if (dtype == DataType::INT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM"] = "fill_tile_with_first_column_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_RM"] = "fill_tile_with_first_row_rm";
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element<int32_t>";
        defines["FILL_WITH_VALUE"] = "fill_with_val<1024, int32_t>";
    } else if (dtype == DataType::UINT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM"] = "fill_tile_with_first_column_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_RM"] = "fill_tile_with_first_row_rm";
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element<uint32_t>";
        defines["FILL_WITH_VALUE"] = "fill_with_val<1024, uint32_t>";
    } else if (dtype == DataType::BFLOAT8_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_bfp8";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_bfp8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_bfp8";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    } else if (dtype == DataType::BFLOAT4_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_bfp4";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_bfp4";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_bfp4";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    } else {
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM"] = "fill_tile_with_first_column_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_RM"] = "fill_tile_with_first_row_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_bfloat16";
        defines["FILL_WITH_VALUE"] = "fill_with_val_bfloat16";
    }

    if (b_dtype == DataType::FLOAT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<float>";
        defines["FILL_WITH_VALUE_FLOAT_B"] = "fill_with_val<1024, float>";
    } else if (b_dtype == DataType::INT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<int32_t>";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val<1024, int32_t>";
    } else if (b_dtype == DataType::UINT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<uint32_t>";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val<1024, uint32_t>";
    } else if (b_dtype == DataType::BFLOAT8_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfp8";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfp8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfp8";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else if (b_dtype == DataType::BFLOAT4_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfp4";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfp4";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfp4";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfloat16";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    }
    return defines;
}

bool OpConfig::is_sfpu_op() const { return std::holds_alternative<SfpuBinaryOp>(binary_op); }

uint32_t pack_scalar_runtime_arg(const unary::ScalarVariant scalar, const DataType dtype, const bool is_quant_op) {
    // std::visit([&](auto v) {
    //     std::cout << "pack_scalar_runtime_arg: " << v << std::endl;
    // }, scalar);
    return std::visit(
        [&](auto v) -> uint32_t {
            // Always pass the more accurate fp32 when the quantization scale is passed as a scalar
            if ((dtype == DataType::FLOAT32) || is_quant_op) {
                return std::bit_cast<uint32_t>(static_cast<float>(v));
            }
            if (dtype == DataType::INT32) {
                return std::bit_cast<uint32_t>(static_cast<int32_t>(v));
            }
            if (dtype == DataType::UINT32) {
                return static_cast<uint32_t>(v);
            }
            if (dtype == DataType::UINT16) {
                // Integer scalars convert modulo 2^16. Going through float would round values above 2^24 and make
                // the narrowing conversion undefined for anything outside [0, 65535].
                uint16_t val;
                if constexpr (std::is_integral_v<decltype(v)>) {
                    val = static_cast<uint16_t>(v);
                } else {
                    val = static_cast<uint16_t>(static_cast<float>(v));
                }
                // The low 16 bits are packed into both halves of the word
                // e.g. 0x12345 -> 0x2345 -> 0x23452345; -1 -> 0xFFFF -> 0xFFFFFFFF; 0x1000001 -> 0x0001 -> 0x00010001
                return (static_cast<uint32_t>(val) << 16) | val;
            }
            auto scalar_bf16 = bfloat16(static_cast<float>(v));
            return pack_two_bfloat16_into_uint32({scalar_bf16, scalar_bf16});
        },
        scalar);
}

template OpConfig::OpConfig(
    BinaryOpType binary_op_type,
    std::in_place_type_t<FpuBinaryOp>,
    std::optional<DataType>,
    const std::optional<binary::BinaryOpParams>&);
template OpConfig::OpConfig(
    BinaryOpType binary_op_type,
    std::in_place_type_t<SfpuBinaryOp>,
    std::optional<DataType>,
    const std::optional<binary::BinaryOpParams>&);

tt::tt_metal::ShardSpec adjust_to_shape(
    const tt::tt_metal::ShardSpec& shard_spec, const ttnn::Shape& from_shape, const ttnn::Shape& to_shape) {
    auto ret = shard_spec;

    // Calculate volume of all dimensions EXCEPT the last (width)
    // This is the "collapsed height" for sharding purposes
    uint32_t from_volume_except_width = 1;
    uint32_t to_volume_except_width = 1;

    const auto from_rank = static_cast<int>(from_shape.rank());
    const auto to_rank = static_cast<int>(to_shape.rank());

    for (int i = 0; i < from_rank - 1; ++i) {
        from_volume_except_width *= from_shape[i];
    }

    for (int i = 0; i < to_rank - 1; ++i) {
        to_volume_except_width *= to_shape[i];
    }

    // Get width dimensions
    uint32_t from_width = from_shape[-1];
    uint32_t to_width = to_shape[-1];

    // Adjust shard shape based on full volume ratios
    TT_FATAL(from_volume_except_width > 0, "Invalid from_shape: volume is zero");
    TT_FATAL(from_width > 0, "Invalid from_shape: width dimension is zero");
    ret.shape[0] = std::max((ret.shape[0] * to_volume_except_width) / from_volume_except_width, 32u);
    ret.shape[1] = std::max((ret.shape[1] * to_width) / from_width, 32u);
    return ret;
}

const std::optional<tt::tt_metal::ShardSpec>& get_shard_spec(const tt::tt_metal::TensorSpec& tensor_spec) {
    return tensor_spec.memory_config().shard_spec();
}

bool is_uneven(const tt::tt_metal::TensorSpec& t) {
    if (not t.memory_config().is_sharded()) {
        return false;
    }

    const auto& shape = t.padded_shape();
    const auto& shard = get_shard_spec(t)->shape;
    const auto rank = shape.rank();

    TT_FATAL(rank >= 2, "Rank must be at least 2");
    // Compute product of all dimensions except the last
    uint64_t volume_except_last = 1;
    for (int i = 0; i < static_cast<int>(rank) - 1; ++i) {
        volume_except_last *= shape[i];
    }

    return (volume_except_last % shard[0]) != 0 or (shape[-1] % shard[1]) != 0;
}

// the check is based on user facing information, input tensors and output memory config
// more info may be checked in other places, such as actual output is uneven or not
// this function is called in both earlier and later stages of the program execution
bool is_native_L1_sharding(
    const tt::tt_metal::TensorSpec& a, const std::optional<tt::tt_metal::TensorSpec>& b, const MemoryConfig& c) {
    if (!c.is_sharded()) {
        return false;
    }

    // The native path sizes per-core work from the 2D shard specs, which an ND_SHARDED config lacks. This also
    // keeps is_uneven(), which dereferences shard_spec() after testing only is_sharded(), off such an operand.
    const auto lacks_2d_shard_spec = [](const MemoryConfig& config) {
        return config.is_sharded() && !config.shard_spec().has_value();
    };
    if (lacks_2d_shard_spec(c) || lacks_2d_shard_spec(a.memory_config()) ||
        (b.has_value() && lacks_2d_shard_spec(b->memory_config()))) {
        return false;
    }

    // Native sharding aliases operand buffers as circular buffers, which Metal permits only for L1. This
    // predicate is a router, not a validator: declining sends the op to the TensorAccessor path, which
    // serves DRAM-sharded tensors.
    const bool a_is_l1 = a.memory_config().buffer_type() == BufferType::L1;
    const bool c_is_l1 = c.buffer_type() == BufferType::L1;

    // An interleaved `a` has no shard spec to compare with the output's.
    const bool shard_specs_comparable = a.memory_config().shard_spec().has_value() && c.shard_spec().has_value();
    // Per-core work comes from a's shard while the output buffer is aliased as a CB, so a and c must
    // agree or the output is addressed on cores where it is not allocated -- which hangs the device. An
    // unsupplied output config is derived from a's, so the common case still matches. ShardSpec equality
    // covers grid, shape and orientation but not the memory layout, and HEIGHT and BLOCK sharding place
    // shard i on different cores for the same spec, so the layouts must match as well.
    const bool c_shard_matches_a = shard_specs_comparable && c.memory_layout() == a.memory_config().memory_layout() &&
                                   *c.shard_spec() == *a.memory_config().shard_spec();

    // Scalar value path (b is not a tensor)
    if (!b.has_value() && a.memory_config().is_sharded()) {
        return a_is_l1 && c_is_l1 && c_shard_matches_a && !is_uneven(a);
    }

    if (!b.has_value()) {
        return false;
    }

    // enable a few more conditions for faster performance
    auto output_shape = compute_broadcasted_output(a.logical_shape(), b->logical_shape());
    bool a_is_sharded = a.memory_config().is_sharded();
    bool b_is_sharded = b->memory_config().is_sharded();
    bool a_not_broadcast = (output_shape == a.logical_shape());
    // Gates the subtile-broadcast branch below, its only consumer.
    bool a_native_cb_eligible =
        a_is_sharded && a_not_broadcast && a_is_l1 && c_is_l1 && c_shard_matches_a && !is_uneven(a);

    // avoid complex case when a and b are both sharded
    if (a_native_cb_eligible && !b_is_sharded) {
        auto subtile_bcast = get_subtile_broadcast_type(
            a.logical_shape()[-2], a.logical_shape()[-1], b->logical_shape()[-2], b->logical_shape()[-1]);
        [[maybe_unused]] bool is_height = a.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;

        switch (subtile_bcast) {
            case SubtileBroadcastType::COL_A:
            case SubtileBroadcastType::COL_B:
            case SubtileBroadcastType::SCALAR_A:
            case SubtileBroadcastType::SCALAR_B: return is_height;
            case SubtileBroadcastType::ROW_A:
            case SubtileBroadcastType::ROW_B:
            case SubtileBroadcastType::ROW_A_COL_B:
            case SubtileBroadcastType::ROW_B_COL_A:
            case SubtileBroadcastType::NONE: break;
            default: TT_THROW("Unsupported subtile broadcast type");
        }
    }

    // Both tensors have identical shape and memory config (no broadcast on any dimension)
    if ((a.logical_shape() == b->logical_shape()) && (a.memory_config() == b->memory_config())) {
        // A sharded input must carry the output's exact memory config: the factories borrow the shards in
        // place, so another layout, shard spec or orientation maps core i's inputs to tiles its output shard
        // does not hold. b needs no check of its own: the condition above makes its memory config a's.
        if (a.memory_config().is_sharded() && c.is_sharded() && a.memory_config() != c) {
            return false;
        }
        if (is_uneven(a) || is_uneven(*b)) {
            // Uneven shards are safe when all tensors (a, b, c) are L1 sharded with identical
            // shard specs -- each core sees the same tile counts for all tensors, matching legacy
            // binary behavior. a.memory_config() == b->memory_config() already guarantees a == b.
            bool all_l1 = a.memory_config().buffer_type() == BufferType::L1 &&
                          b->memory_config().buffer_type() == BufferType::L1 && c.buffer_type() == BufferType::L1;
            bool c_shard_matches = c.is_sharded() && c.shard_spec().has_value() &&
                                   a.memory_config().shard_spec().has_value() &&
                                   *c.shard_spec() == *a.memory_config().shard_spec();
            return all_l1 && c_shard_matches;
        }
        if (a.memory_config().buffer_type() == BufferType::DRAM ||
            b->memory_config().buffer_type() == BufferType::DRAM || c.buffer_type() == BufferType::DRAM) {
            return false;
        }

        if ((a.memory_config().is_sharded() && a.memory_config().buffer_type() == BufferType::L1)) {
            return true;
        }
        if (b->memory_config().is_sharded() && b->memory_config().buffer_type() == BufferType::L1) {
            return true;
        }
        if (c.is_sharded() && c.buffer_type() == BufferType::L1) {
            return true;
        }
    }

    return false;
}

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

std::optional<AllShardSpecs> get_shard_specs(
    const tt::tt_metal::TensorSpec& a,
    const std::optional<tt::tt_metal::TensorSpec>& b,
    const tt::tt_metal::TensorSpec& c) {
    bool a_sharded = a.memory_config().is_sharded();
    bool b_sharded = b.has_value() && b->memory_config().is_sharded();
    bool c_sharded = c.memory_config().is_sharded();

    if ((!a_sharded && !b_sharded) && !c_sharded) {
        return std::nullopt;
    }

    if (!is_native_L1_sharding(a, b, c.memory_config())) {
        return std::nullopt;
    }

    // If the output is unevenly sharded, only allow when all tensors share the same shard spec
    // (each core sees identical tile counts for a, b, c -- no deadlock risk).
    if (is_uneven(c)) {
        bool all_specs_match =
            b.has_value() && a_sharded && b_sharded && c_sharded && a.memory_config().shard_spec().has_value() &&
            b->memory_config().shard_spec().has_value() && c.memory_config().shard_spec().has_value() &&
            *a.memory_config().shard_spec() == *b->memory_config().shard_spec() &&
            *a.memory_config().shard_spec() == *c.memory_config().shard_spec();
        if (!all_specs_match) {
            return std::nullopt;
        }
    }

    const auto& a_shape = a.padded_shape();
    auto b_shape = b.has_value() ? b->padded_shape() : ttnn::Shape{1, 1};
    const auto& c_shape = c.padded_shape();

    TT_FATAL(get_shard_spec(c).has_value(), "C must have a shard spec");
    return AllShardSpecs{
        a_sharded ? *get_shard_spec(a) : adjust_to_shape(*get_shard_spec(c), c_shape, a_shape),
        b_sharded ? *get_shard_spec(*b) : adjust_to_shape(*get_shard_spec(c), c_shape, b_shape),
        *get_shard_spec(c)};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

std::optional<AllShardVolumes> get_shard_volumes(
    const tt::tt_metal::TensorSpec& a,
    const std::optional<tt::tt_metal::TensorSpec>& b,
    const tt::tt_metal::TensorSpec& c) {
    const auto shard_specs = CMAKE_UNIQUE_NAMESPACE::get_shard_specs(a, b, c);

    if (not shard_specs.has_value()) {
        return std::nullopt;
    }

    const auto a_sharded = a.memory_config().is_sharded();
    const auto b_sharded = b.has_value() and b->memory_config().is_sharded();
    const auto c_sharded = c.memory_config().is_sharded();
    const auto tile_hw = c.tile().get_tile_hw();

    return AllShardVolumes{
        .a_shard_volume = a_sharded ? shard_specs->a_shard_spec.numel() / tile_hw : std::optional<std::uint32_t>{},
        .b_shard_volume = b_sharded ? shard_specs->b_shard_spec.numel() / tile_hw : std::optional<std::uint32_t>{},
        .c_shard_volume = c_sharded ? shard_specs->c_shard_spec.numel() / tile_hw : std::optional<std::uint32_t>{},
    };
}

ttnn::Shape compute_broadcasted_output(const ttnn::Shape& shape_a, const ttnn::Shape& shape_b) {
    // Broadcasting Rules Overview:
    // - If the two tensors have different ranks, we virtually pad the smaller-rank tensor's shape
    //   with ones on the left (i.e., higher-order dimensions) until both shapes have the same length.
    // - For each dimension (starting from the rightmost), the sizes are compatible if:
    //     - They are equal, or
    //     - One of them is 1 (the dimension can be broadcast to match the other size).

    const int rank_a = shape_a.rank();
    const int rank_b = shape_b.rank();
    const int larger_rank = std::max(rank_a, rank_b);
    ttsl::SmallVector<uint32_t> output_shape(larger_rank, 1);
    for (int i = -1; i >= -larger_rank; --i) {
        auto dim_a = (i >= -rank_a) ? shape_a[i] : 1;
        auto dim_b = (i >= -rank_b) ? shape_b[i] : 1;
        if (dim_a != 1 && dim_b != 1) {
            output_shape[i + larger_rank] = dim_a;
        } else {
            output_shape[i + larger_rank] = dim_a + dim_b - 1;
        }
    }
    return ttnn::Shape(output_shape);
}

MemoryConfig compute_mem_config_actual(const ttnn::Tensor& input_tensor_a, const ttnn::Shape& shape_b) {
    // An ND_SHARDED config has no 2D shard spec to adjust; its nd_shard_spec applies to any shape as is.
    if (!input_tensor_a.memory_config().shard_spec().has_value()) {
        return input_tensor_a.memory_config();
    }
    // Compute adjusted shard spec for output shape
    const auto& padded_a_shape = input_tensor_a.padded_shape();
    const auto& logical_out_shape = operations::experimental::quasar::binary_ng::compute_broadcasted_output(
        input_tensor_a.logical_shape(), shape_b);
    const auto& padded_out_shape = input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(logical_out_shape);

    auto adjusted_shard_spec = ttnn::operations::experimental::quasar::binary_ng::adjust_to_shape(
        *input_tensor_a.memory_config().shard_spec(), padded_a_shape, padded_out_shape);

    return MemoryConfig(
        input_tensor_a.memory_config().memory_layout(),
        input_tensor_a.memory_config().buffer_type(),
        adjusted_shard_spec);
}

uint32_t native_compute_threads(const NativeTuning& tuning) {
    // The rule: all four Neos compute.
    constexpr uint32_t kRuleComputeThreads = 4;
    return tuning.compute_threads.env.value_or(kRuleComputeThreads);
}

uint32_t native_max_tiles_per_cycle(uint32_t dst_slots_per_tile, bool dst_32bit) {
    TT_FATAL(dst_slots_per_tile > 0, "binary_ng Quasar-native: a tile takes at least one DST slot");
    // The factory's compute config runs half sync, the default, so a section is half of the DST.
    return ttnn::get_dest_reg_count(ttnn::ComputeKernelConfig{.fp32_dest_acc_en = dst_32bit}) / dst_slots_per_tile;
}

NativeConfig resolve_native_config(const NativeTuning& tuning, NativeMoves moves) {
    // The rule: a reader thread per compute thread where an input moves, a writer thread per compute thread where the
    // output moves, within the 6 user DM cores that the readers leave; a role that moves nothing runs one thread. The
    // batch size is one DST section's tiles; the compute batches only where a compute thread owns one counter per ring.
    const uint32_t max_batch = native_max_tiles_per_cycle(moves.dst_slots_per_tile, moves.dst_32bit);
    NativeConfig config;
    config.compute_threads = native_compute_threads(tuning);
    config.reader_threads = moves.inputs ? tuning.reader_threads.env.value_or(config.compute_threads) : 1u;
    // At least one writer thread: W = 0 would pass the R + W check and make the gate's ratio check divide by
    // zero. A set R that leaves no DM core then fails that check instead.
    const uint32_t writer_room =
        config.reader_threads < kNativeUserDmCores ? kNativeUserDmCores - config.reader_threads : 1u;
    config.writer_threads =
        moves.output ? tuning.writer_threads.env.value_or(std::min(config.compute_threads, writer_room)) : 1u;
    config.dm_batch = tuning.dm_batch.env.value_or(max_batch);
    // A compute thread beside more reader or writer threads owns several tile counters of that ring, and a
    // batch reads or fills one counter, not the thread's own tile sequence. So the rule batches only where
    // each compute thread owns one counter of each ring. On SrcS the batch is 1, whatever is set.
    const bool one_counter_per_compute_thread =
        config.reader_threads <= config.compute_threads && config.writer_threads <= config.compute_threads;
    config.tiles_per_cycle =
        moves.srcs ? 1u : tuning.tiles_per_cycle.env.value_or(one_counter_per_compute_thread ? max_batch : 1u);
    // Two batches of either kind per thread, so a batch is double-buffered, and a multiple of each, so no batch
    // straddles the ring end: twice the rule's batch size, so 16, 8 or 4 entries.
    const uint32_t batch_lcm = std::lcm(config.dm_batch, config.tiles_per_cycle);
    const uint32_t two_batches = 2 * std::max(config.dm_batch, config.tiles_per_cycle);
    config.entries_per_thread = tuning.entries_per_thread.env.value_or(tt::round_up(two_batches, batch_lcm));
    return config;
}

std::string describe_native_value(const NativeKnob& knob, uint32_t value) {
    return fmt::format("{} ({})", value, knob.env.has_value() ? knob.name : "rule");
}

const NativeTuning& native_tuning() {
    // Lambdas, not file-scope helpers: this is a unity build, so `env_bool`/`read_knob` at file scope
    // would collide with any sibling in the same blob (an anonymous namespace does not help).
    static const NativeTuning tuning = [] {
        // Unset, empty and "0" all mean OFF.
        const auto env_bool = [](const char* name) {
            const char* v = std::getenv(name);
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        };
        // An on/off switch: unset, empty or "1" is on and "0" is off. Any other value is refused, so that a spelling
        // such as "false" cannot leave it on. TTNN_QSR_NATIVE=0 runs the Metal 2.0 factory as the A/B reference arm.
        const auto read_switch = [](const char* name) {
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0' || std::string_view(v) == "1") {
                return true;
            }
            TT_FATAL(std::string_view(v) == "0", "{} must be 0 or 1, got '{}'", name, v);
            return false;
        };
        // max_value is per-knob and required: strtol returns long, so 4294967296 passes `> 0` and then
        // truncates to 0, and the gate's max(p,c) % min(p,c) then divides by zero. Depth 40 is a normal
        // sweep point; 40 reader threads is not -- hence different bounds. Unset or empty leaves the rule.
        const auto read_knob = [](NativeKnob& knob, uint32_t max_value) {
            const char* v = std::getenv(knob.name);
            if (v == nullptr || v[0] == '\0') {
                return;
            }
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            TT_FATAL(
                end != nullptr && *end == '\0' && parsed > 0 && parsed <= static_cast<long>(max_value),
                "{} must be a decimal integer in [1, {}], got '{}'",
                knob.name,
                max_value,
                v);
            knob.env = static_cast<uint32_t>(parsed);
        };
        // 8 covers every legal thread count and the 8 tiles of a 16-bit DST section; depth's ceiling is the platform's
        // uint8_t cliff at 255.
        constexpr uint32_t kMaxThreads = 8;
        constexpr uint32_t kMaxBatch = 8;
        constexpr uint32_t kMaxEntriesPerThread = 255;

        NativeTuning t;
        t.enabled = read_switch("TTNN_QSR_NATIVE");
        t.implicit_sync = env_bool("TTNN_QSR_IMPLICIT_SYNC");
        read_knob(t.reader_threads, kMaxThreads);
        read_knob(t.compute_threads, kMaxThreads);
        read_knob(t.writer_threads, kMaxThreads);
        read_knob(t.entries_per_thread, kMaxEntriesPerThread);
        read_knob(t.dm_batch, kMaxBatch);
        read_knob(t.tiles_per_cycle, kMaxBatch);

        // Only when enabled: with the native path off nothing reads these, so an unconditional throw
        // would have no protective value and would kill the fallback reference arm.
        if (!t.enabled) {
            const bool any_knob_set = t.implicit_sync || t.reader_threads.env.has_value() ||
                                      t.compute_threads.env.has_value() || t.writer_threads.env.has_value() ||
                                      t.entries_per_thread.env.has_value() || t.dm_batch.env.has_value() ||
                                      t.tiles_per_cycle.env.has_value();
            if (any_knob_set) {
                log_warning(
                    tt::LogOp,
                    "TTNN_QSR_* tuning knobs are set but TTNN_QSR_NATIVE=0 turns the native factory off, so they "
                    "have NO effect and the fallback factory will run. Unset TTNN_QSR_NATIVE to use them.");
            }
            return t;
        }
        // Inert today (the factory hardcodes explicit sync), and it cannot simply be switched on: under
        // implicit sync a thread that drew zero tiles skips handle_final_credits' barrier while its
        // siblings enter it, which deadlocks. Uneven tile counts are now admitted, so that is reachable.
        TT_FATAL(
            !t.implicit_sync,
            "TTNN_QSR_IMPLICIT_SYNC is parsed but not consumed. Enabling it requires restoring the "
            "guarantee that no thread draws zero tiles, which the uneven-tile-count support removed.");
        // The NoC path runs the most DM threads; a borrowed input or output runs one reader or writer thread.
        const NativeConfig noc = resolve_native_config(t, {.inputs = true, .output = true});
        // Also enforced in program_spec.cpp, but a throw here names the knob. The rule's value, 4, passes.
        TT_FATAL(
            noc.compute_threads == 1 || noc.compute_threads == 2 || noc.compute_threads == 4,
            "TTNN_QSR_COMPUTE_THREADS must be 1, 2 or 4, got {}",
            noc.compute_threads);
        TT_FATAL(
            noc.reader_threads + noc.writer_threads <= kNativeUserDmCores,
            "binary_ng Quasar-native: R + W must be <= 6 (Quasar has 6 user DM cores), got R={} + W={}",
            describe_native_value(t.reader_threads, noc.reader_threads),
            describe_native_value(t.writer_threads, noc.writer_threads));
        // Once, so an A/B log is self-describing: each value names its source, the knob or the rule.
        // num_entries is DERIVED (entries_per_thread x the endpoint's max(producers, consumers)), so the
        // depth reaching the credit register is not this number.
        // The program shapes can differ in their threads, batches and depth, so each gives its own.
        const NativeConfig output_borrowed = resolve_native_config(t, {.inputs = true, .output = false});
        const NativeConfig inputs_borrowed = resolve_native_config(t, {.inputs = false, .output = true});
        const NativeConfig all_borrowed = resolve_native_config(t, {});
        const NativeConfig noc_sfpu =
            resolve_native_config(t, {.inputs = true, .output = true, .dst_slots_per_tile = kNativeSfpuDstSlots});
        const NativeConfig noc_sfpu_32bit = resolve_native_config(
            t, {.inputs = true, .output = true, .dst_slots_per_tile = kNativeSfpuDstSlots, .dst_32bit = true});
        // where runs bf16 operands only, so its DST is 16-bit.
        const NativeConfig noc_where =
            resolve_native_config(t, {.inputs = true, .output = true, .dst_slots_per_tile = kNativeWhereDstSlots});
        log_info(
            tt::LogOp,
            "binary_ng Quasar-native ENABLED. Where the operands move over the NoC: R={} C={} W={} "
            "entries_per_thread={} dm_batch={} tiles_per_cycle={}. Where the output is borrowed and an input moves: "
            "R={} W=1 tiles_per_cycle={}. Where the inputs are borrowed and the output moves: R=1 W={} "
            "tiles_per_cycle={}. Where all of them are borrowed: R=1 W=1 tiles_per_cycle={}. Where the SFPU kernel "
            "runs over the NoC: entries_per_thread={} dm_batch={} tiles_per_cycle={} in a 16-bit DST, "
            "entries_per_thread={} dm_batch={} tiles_per_cycle={} in a 32-bit DST. Where the where branch of the SFPU "
            "kernel runs over the NoC: entries_per_thread={} dm_batch={} tiles_per_cycle={}. Sync is EXPLICIT.",
            describe_native_value(t.reader_threads, noc.reader_threads),
            describe_native_value(t.compute_threads, noc.compute_threads),
            describe_native_value(t.writer_threads, noc.writer_threads),
            describe_native_value(t.entries_per_thread, noc.entries_per_thread),
            describe_native_value(t.dm_batch, noc.dm_batch),
            describe_native_value(t.tiles_per_cycle, noc.tiles_per_cycle),
            describe_native_value(t.reader_threads, output_borrowed.reader_threads),
            describe_native_value(t.tiles_per_cycle, output_borrowed.tiles_per_cycle),
            describe_native_value(t.writer_threads, inputs_borrowed.writer_threads),
            describe_native_value(t.tiles_per_cycle, inputs_borrowed.tiles_per_cycle),
            describe_native_value(t.tiles_per_cycle, all_borrowed.tiles_per_cycle),
            describe_native_value(t.entries_per_thread, noc_sfpu.entries_per_thread),
            describe_native_value(t.dm_batch, noc_sfpu.dm_batch),
            describe_native_value(t.tiles_per_cycle, noc_sfpu.tiles_per_cycle),
            describe_native_value(t.entries_per_thread, noc_sfpu_32bit.entries_per_thread),
            describe_native_value(t.dm_batch, noc_sfpu_32bit.dm_batch),
            describe_native_value(t.tiles_per_cycle, noc_sfpu_32bit.tiles_per_cycle),
            describe_native_value(t.entries_per_thread, noc_where.entries_per_thread),
            describe_native_value(t.dm_batch, noc_where.dm_batch),
            describe_native_value(t.tiles_per_cycle, noc_where.tiles_per_cycle));
        return t;
    }();
    return tuning;
}
}  // namespace ttnn::operations::experimental::quasar::binary_ng

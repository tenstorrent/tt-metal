// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_ng_utils.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <numeric>
#include <tt_stl/assert.hpp>

#include <fmt/core.h>
#include <fmt/format.h>
#include <enchantum/enchantum.hpp>
#include <cstdint>
#include <type_traits>

namespace ttnn::operations::binary_ng {

struct Lowercase {
    std::string_view view;
};

}  // namespace ttnn::operations::binary_ng

template <>
struct fmt::formatter<ttnn::operations::binary_ng::Lowercase> : fmt::formatter<std::string_view> {
    auto format(const ttnn::operations::binary_ng::Lowercase& value, fmt::format_context& ctx) const {
        auto out = ctx.out();
        for (char c : value.view) {
            *out++ = std::tolower(static_cast<unsigned char>(c));
        }
        return out;
    }
};

namespace ttnn::operations::binary_ng {

BinaryNgKernelConfig::BinaryNgKernelConfig(SubtileBroadcastType subtile_broadcast_type) {
    switch (subtile_broadcast_type) {
        case SubtileBroadcastType::NONE:
            reader_kernel = KernelName::ReaderNoBcast;
            compute_kernel = KernelName::ComputeNoBcast;
            writer_kernel = KernelName::WriterScalar;
            bcast_input = std::nullopt;
            break;

        case SubtileBroadcastType::SCALAR_A:;
            compute_kernel = KernelName::ComputeBcast;
            bcast_input = 0;
            break;

        case SubtileBroadcastType::SCALAR_B:
            compute_kernel = KernelName::ComputeBcast;
            bcast_input = 1;
            break;

        case SubtileBroadcastType::ROW_A:
        case SubtileBroadcastType::ROW_B:
            compute_kernel = KernelName::ComputeNoBcast;
            bcast_input = std::nullopt;
            break;

        case SubtileBroadcastType::COL_A:
        case SubtileBroadcastType::ROW_B_COL_A:
            compute_kernel = KernelName::ComputeBcast;
            bcast_input = 0;
            break;

        case SubtileBroadcastType::COL_B:
        case SubtileBroadcastType::ROW_A_COL_B:
            compute_kernel = KernelName::ComputeBcast;
            bcast_input = 1;
            break;
        default: TT_THROW("Unsupported subtile broadcast type");
    }
}

std::string BinaryNgKernelConfig::bcast_input_str() const {
    if (bcast_input.has_value()) {
        return std::to_string(*bcast_input);
    }
    return "";
}

std::string get_kernel_file_path(KernelName kernel_name, bool is_sfpu, bool is_where_op) {
    constexpr std::string_view root = "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels";
    constexpr std::string_view root_ng = "ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/kernels_ng";
    constexpr std::string_view dataflow = "{}/dataflow/{}";
    constexpr std::string_view compute = "{}/compute/{}";

    switch (kernel_name) {
        case KernelName::ReaderNoBcastNg: return fmt::format(dataflow, root_ng, "reader_interleaved_no_bcast.cpp");
        case KernelName::ReaderRowBcastNg: return fmt::format(dataflow, root_ng, "reader_interleaved_row_bcast.cpp");
        case KernelName::ReaderColBcastNg: return fmt::format(dataflow, root_ng, "reader_interleaved_col_bcast.cpp");
        case KernelName::ReaderRowBColABcastNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_row_col_mixed_bcast.cpp");
        case KernelName::ReaderScalarBcastNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_scalar_bcast.cpp");
        case KernelName::ReaderRmNoBcastNg: return fmt::format(dataflow, root_ng, "reader_interleaved_rm_no_bcast.cpp");
        case KernelName::ReaderRmRowBcastNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_rm_row_bcast.cpp");
        case KernelName::ReaderRmColBcastNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_rm_col_bcast.cpp");
        case KernelName::ReaderRmRowBColABcastNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_rm_row_col_mixed_bcast.cpp");
        case KernelName::ReaderRmScalarBcastNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_rm_scalar_bcast.cpp");
        case KernelName::ReaderRmScalarOpNg:
            return fmt::format(dataflow, root_ng, "reader_interleaved_rm_scalar_op.cpp");
        case KernelName::WriterRmNoBcastNg: return fmt::format(dataflow, root_ng, "writer_interleaved_rm_no_bcast.cpp");
        case KernelName::WriterNoBcastNg: return fmt::format(dataflow, root_ng, "writer_interleaved_no_bcast.cpp");
        case KernelName::ReaderNoBcast: return fmt::format(dataflow, root, "reader_interleaved_no_bcast.cpp");
        case KernelName::WriterScalar: return fmt::format(dataflow, root, "writer_interleaved_scalar.cpp");
        case KernelName::ComputeNoBcast:
            return fmt::format(
                compute,
                root,
                is_where_op ? "eltwise_where_no_bcast.cpp"
                            : (is_sfpu ? "eltwise_binary_sfpu_no_bcast.cpp" : "eltwise_binary_no_bcast.cpp"));
        case KernelName::ComputeBcast:
            return fmt::format(
                compute,
                root,
                is_where_op ? "eltwise_where_sfpu.cpp" : (is_sfpu ? "eltwise_binary_sfpu.cpp" : "eltwise_binary.cpp"));
        case KernelName::ComputeScalar:
            return fmt::format(
                compute,
                root,
                is_where_op ? "eltwise_where_sfpu_scalar.cpp"
                            : (is_sfpu ? "eltwise_binary_sfpu_scalar.cpp" : "eltwise_binary_scalar.cpp"));
        case KernelName::ComputeRowBcastNg:
            return fmt::format(
                compute,
                root_ng,
                is_where_op ? "eltwise_where_sfpu_row_bcast.cpp"
                            : (is_sfpu ? "eltwise_binary_sfpu_row_bcast.cpp" : "eltwise_binary_row_bcast.cpp"));
        case KernelName::ComputeColBcastNg:
            return fmt::format(
                compute, root_ng, is_sfpu ? "eltwise_binary_sfpu_col_bcast.cpp" : "eltwise_binary_col_bcast.cpp");
        case KernelName::ComputeScalarBcastNg:
            return fmt::format(
                compute, root_ng, is_sfpu ? "eltwise_binary_sfpu_scalar_bcast.cpp" : "eltwise_binary_scalar_bcast.cpp");
        case KernelName::ComputeRowColBcastNg:
            return fmt::format(
                compute,
                root_ng,
                is_where_op ? "eltwise_where_sfpu_row_col_bcast.cpp"
                            : (is_sfpu ? "eltwise_binary_sfpu_row_col_bcast.cpp" : "eltwise_binary_row_col_bcast.cpp"));
        default: __builtin_unreachable();  // GCC 12 doesn't compile even though we exhaustively match
    }
}

//  EnumT can either be FpuBinaryOp or SfpuBinaryOp
template <class EnumT>
OpConfig::OpConfig(
    BinaryOpType binary_op_type,
    std::in_place_type_t<EnumT>,
    [[maybe_unused]] std::optional<DataType> dtype,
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
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::EQ;
            } else {
                postprocess = unary::UnaryOpType::EQZ;
            }
            break;
        case BinaryOpType::NE:
            if (is_sfpu_op()) {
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
        // a * (2**b), in the fused SFPU kernel, which adds b to a's exponent so that 2**b is never formed on its own.
        // There is no FPU form: EXP2 of b and then a multiply is 0 below b = -126 and saturated from 128 even where
        // a * 2**b is a normal value. LDEXP takes same-dtype float pairs only, all of which the SFPU gate accepts, so
        // the throw keeps a future widening of either set from bringing that chain back.
        case BinaryOpType::LDEXP:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LDEXP;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        // max(a, b) + log1p(exp(-|a - b|)), in the fused SFPU kernel. There is no FPU form:
        // the composed log(exp(a) + exp(b)) overflows at |x| > 88.7 even though the result
        // is bounded by its inputs, so the FPU arm refuses instead of building it. Today that
        // arm is unreachable -- LOGADDEXP is float_only, supports_mixed_float_inputs is false
        // for it, and the SFPU gate accepts exactly that set -- and the throw keeps a future
        // widening of either set from silently bringing the overflow back.
        case BinaryOpType::LOGADDEXP:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LOGADDEXP;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        // max(a, b) + log2(1 + 2**-|a - b|): same reasoning, the composed log2(2**a + 2**b)
        // overflowing at |x| > 127.
        case BinaryOpType::LOGADDEXP2:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::LOGADDEXP2;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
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
        case BinaryOpType::NEXTAFTER:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::NEXTAFTER;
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
        // sqrt(a^2 + b^2), in the fused SFPU kernel, which scales both operands by a power of two before squaring
        // them. There is no FPU form: the composed SQUARE, ADD, SQRT flushes an operand below 2^-63 and overflows one
        // from 2^64. HYPOT takes same-dtype float pairs only, all of which the SFPU gate accepts, so the throw keeps a
        // future widening of either set from bringing that chain back.
        case BinaryOpType::HYPOT:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::HYPOT;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::ISCLOSE: binary_op = SfpuBinaryOp::ISCLOSE; break;
        // situ_glu(gate=lhs, up=rhs) with Kimi K3's betas compiled into the LLK; see api/compute/situ_glu.h.
        case BinaryOpType::SITU_GLU: binary_op = SfpuBinaryOp::SITU_GLU; break;
        case BinaryOpType::GEGLU_TANH:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::GEGLU_TANH;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        case BinaryOpType::SILU_GLU:
            if (is_sfpu_op()) {
                binary_op = SfpuBinaryOp::SILU_GLU;
            } else {
                TT_THROW("Unsupported binary op for FPU {}", binary_op_type);
            }
            break;
        default: TT_THROW("Unsupported binary op {}", binary_op_type);
    }
}

// With 16-bit operands, ADD/SUB/RSUB only reach the SFPU when the caller asked for the accurate
// path (fast_and_approximate_mode = false), so the bf16 narrowing is always RNE, matching what
// mul_binary_tile/div_binary_tile do. The LLK guards this on !is_fp32_dest_acc_en, and
// binary_ng always enables fp32 dest accumulation for FLOAT32 operands, so the routes with a
// FLOAT32 operand are unaffected.
constexpr auto kRneDstRoundingMode = "ckernel::DstRoundingMode::NearestEven";

const char* where_data_format(DataType dtype, bool fp32_dest_acc_en) {
    // where_tile reads its operands in DEST's format: with fp32 DEST (e.g. a float32 output), bf16 inputs are
    // held as Float32.
    if (dtype == DataType::INT32) {
        return "Int32";
    }
    if (dtype == DataType::UINT32) {
        return "UInt32";
    }
    return (dtype == DataType::FLOAT32 || fp32_dest_acc_en) ? "Float32" : "Float16_b";
}

std::pair<std::string, std::string> get_sfpu_init_fn(
    OpConfig::SfpuBinaryOp sfpu_binary_op, DataType dtype, bool fp32_dest_acc_en) {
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
            if (dtype == DataType::UINT8 || dtype == DataType::INT8) {
                return {"add_int_tile_init();", "add_int_tile<DataFormat::Int32>"};
            }
            return {"add_binary_tile_init();", fmt::format("add_binary_tile<{}>", kRneDstRoundingMode)};
        case SUB:
            if (int_data_format) {
                return {"sub_int_tile_init();", fmt::format("sub_int_tile<DataFormat::{}>", *int_data_format)};
            }
            if (dtype == DataType::UINT8 || dtype == DataType::INT8) {
                return {"sub_int_tile_init();", "sub_int_tile<DataFormat::Int32>"};
            }
            return {"sub_binary_tile_init();", fmt::format("sub_binary_tile<{}>", kRneDstRoundingMode)};
        case MUL:
            if (int_data_format) {
                return {
                    fmt::format("mul_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("mul_int_tile<DataFormat::{}>", *int_data_format)};
            }
            if (dtype == DataType::UINT8 || dtype == DataType::INT8) {
                return {"mul_int_tile_init<DataFormat::Int32>();", "mul_int_tile<DataFormat::Int32>"};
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
            if (dtype == DataType::INT32) {
                return {"remainder_int32_tile_init();", "remainder_int32_tile"};
            } else if (dtype == DataType::UINT32) {
                return {"remainder_uint32_tile_init();", "remainder_uint32_tile"};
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
            return {"rsub_binary_tile_init();", fmt::format("rsub_binary_tile<{}>", kRneDstRoundingMode)};
        case GCD: return {"gcd_tile_init();", "gcd_tile"};
        case LCM: return {"lcm_tile_init();", "lcm_tile"};
        case LOGADDEXP: return {"logaddexp_binary_tile_init();", "logaddexp_binary_tile"};
        case LOGADDEXP2: return {"logaddexp2_binary_tile_init();", "logaddexp2_binary_tile"};
        case HYPOT: return {"hypot_binary_tile_init();", "hypot_binary_tile"};
        case LDEXP: return {"ldexp_binary_tile_init();", "ldexp_binary_tile"};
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
        case QUANT: return {"quant_tile_init(get_arg(args::zero_point));", "quant_tile"};
        case REQUANT:
            return {"requant_tile_init(get_arg(args::zero_point), get_arg(args::out_zero_point));", "requant_tile"};
        case DEQUANT: return {"dequant_tile_init(get_arg(args::zero_point));", "dequant_tile"};
        case XLOGY: return {"xlogy_binary_tile_init();", "xlogy_binary_tile"};
        case ATAN2: return {"atan2_binary_tile_init();", "atan2_binary_tile"};
        case NEXTAFTER:
            // One ULP of bfloat16 is a wider step in the fp32 dest register than one ULP of
            // float32, so the destination format picks the entry point.
            if (dtype == DataType::FLOAT32) {
                return {"nextafter_binary_tile_init();", "nextafter_binary_tile"};
            } else {
                return {"nextafter_bf16_binary_tile_init();", "nextafter_bf16_binary_tile"};
            }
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
            if (int_data_format) {
                return {
                    fmt::format("eq_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("eq_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"eq_binary_tile_init();", "eq_binary_tile"};
        case NE:
            if (int_data_format) {
                return {
                    fmt::format("ne_int_tile_init<DataFormat::{}>();", *int_data_format),
                    fmt::format("ne_int_tile<DataFormat::{}>", *int_data_format)};
            }
            return {"ne_binary_tile_init();", "ne_binary_tile"};
        case WHERE:
            return {
                "where_tile_init();",
                fmt::format("where_tile<DataFormat::{}>", where_data_format(dtype, fp32_dest_acc_en))};
        case ISCLOSE: return {"isclose_binary_tile_init();", "isclose_binary_tile<(bool)ISCLOSE_EQUAL_NAN>"};
        case SITU_GLU: return {"situ_glu_tile_init();", "situ_glu_tile"};
        case GEGLU_TANH: return {"geglu_tanh_tile_init();", "geglu_tanh_tile"};
        case SILU_GLU: return {"silu_glu_tile_init();", "silu_glu_tile"};
        default: TT_THROW("Unsupported sfpu binary op {}", sfpu_binary_op);
    }
}

std::map<std::string, std::string> OpConfig::as_defines(DataType dtype, bool fp32_dest_acc_en) const {
    std::map<std::string, std::string> defines;

    if (!is_sfpu_op()) {
        auto fpu_binary_op = std::get<FpuBinaryOp>(binary_op);
        auto binary_op_str = enchantum::to_string(fpu_binary_op);
        defines["BINARY_OP"] = fmt::format("{}_tiles", Lowercase{binary_op_str});
        defines["BINARY_OP_TYPE"] = fmt::format("EltwiseBinaryType::ELW{}", binary_op_str);
        return defines;
    }
    auto&& [tile_init, tile_fn] = get_sfpu_init_fn(std::get<SfpuBinaryOp>(binary_op), dtype, fp32_dest_acc_en);
    defines["BINARY_SFPU_INIT"] = std::move(tile_init);
    defines["BINARY_SFPU_OP"] = std::move(tile_fn);
    // A fused activation's compute API is included through its split-include macro, so the binary SFPU
    // kernels compile it only for the op that calls it.
    switch (std::get<SfpuBinaryOp>(binary_op)) {
        case SfpuBinaryOp::GEGLU_TANH: defines["SFPU_OP_GEGLU_TANH_INCLUDE"] = "1"; break;
        case SfpuBinaryOp::SILU_GLU: defines["SFPU_OP_SILU_GLU_INCLUDE"] = "1"; break;
        default: break;
    }
    return defines;
}

void add_activation_defines(
    std::map<std::string, std::string>& defines,
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations,
    std::string_view operand,
    std::optional<DataType> dtype,
    unary::utils::RuntimeScalars* runtime_scalars) {
    // As in unary::utils::get_block_defines, the ops after a TYPECAST are generated for its target dtype.
    std::optional<DataType> op_dtype = dtype;
    defines[fmt::format("PROCESS_{}_ACTIVATIONS(i)", operand)] = std::accumulate(
        activations.begin(),
        activations.end(),
        std::string{},
        [&](std::string&& process, const unary::EltwiseUnaryWithParam& a) {
            const auto& [op_init, op_func] = std::visit(
                [&](auto params) {
                    return unary::utils::get_op_init_and_func(a.type(), params, "i", op_dtype, runtime_scalars);
                },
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
    // The activations run in the SFPU kernels the unary op uses; give them the same input-dtype define so the
    // float32 variants are compiled for float32 operands.
    if (!activations.empty() && dtype.has_value()) {
        unary::utils::add_input_dtype_defines(*dtype, defines);
    }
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
    } else if (dtype == DataType::UINT8 || dtype == DataType::INT8) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM"] = "fill_tile_with_first_column_rm_uint8";
        defines["FILL_TILE_WITH_FIRST_ROW_RM"] = "fill_tile_with_first_row_rm_uint8";
        defines["FILL_TILE_WITH_FIRST_COLUMN"] = "fill_tile_with_first_column_uint8";
        defines["FILL_TILE_WITH_FIRST_ROW"] = "fill_tile_with_first_row_uint8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT"] = "fill_tile_with_first_element_uint8";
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
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<float>";
        defines["FILL_WITH_VALUE_FLOAT_B"] = "fill_with_val<1024, float>";
    } else if (b_dtype == DataType::INT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<int32_t>";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val<1024, int32_t>";
    } else if (b_dtype == DataType::UINT32) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column";
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element<uint32_t>";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val<1024, uint32_t>";
    } else if (b_dtype == DataType::UINT8 || b_dtype == DataType::INT8) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_uint8";
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm_uint8";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm_uint8";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_uint8";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_uint8";
    } else if (b_dtype == DataType::BFLOAT8_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfp8";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfp8";
        // Block float is not a flat row-major element type. These kernels pass
        // (ptr, width[, rows]); keep the bf16 row-major helpers so the call compiles.
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfp8";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else if (b_dtype == DataType::BFLOAT4_B) {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfp4";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfp4";
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfp4";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    } else {
        defines["FILL_TILE_WITH_FIRST_COLUMN_B"] = "fill_tile_with_first_column_bfloat16";
        defines["FILL_TILE_WITH_FIRST_COLUMN_RM_B"] = "fill_tile_with_first_column_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_RM_B"] = "fill_tile_with_first_row_rm_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ROW_B"] = "fill_tile_with_first_row_bfloat16";
        defines["FILL_TILE_WITH_FIRST_ELEMENT_B"] = "fill_tile_with_first_element_bfloat16";
        defines["FILL_WITH_VALUE_B"] = "fill_with_val_bfloat16";
    }
    return defines;
}

bool OpConfig::is_sfpu_op() const { return std::holds_alternative<SfpuBinaryOp>(binary_op); }

std::uint32_t pack_scalar_runtime_arg(const unary::ScalarVariant scalar, const DataType dtype, const bool is_quant_op) {
    return std::visit(
        [&](auto v) -> std::uint32_t {
            // Always pass the more accurate fp32 when the quantization scale is passed as a scalar
            if ((dtype == DataType::FLOAT32) || is_quant_op) {
                return std::bit_cast<std::uint32_t>(static_cast<float>(v));
            }
            if (dtype == DataType::INT32) {
                return std::bit_cast<std::uint32_t>(static_cast<std::int32_t>(v));
            }
            if (dtype == DataType::UINT32) {
                return static_cast<std::uint32_t>(v);
            }
            if (dtype == DataType::UINT16) {
                // Integer scalars convert modulo 2^16. Going through float would round values above 2^24 and make
                // the narrowing conversion undefined for anything outside [0, 65535].
                std::uint16_t val;
                if constexpr (std::is_integral_v<decltype(v)>) {
                    val = static_cast<std::uint16_t>(v);
                } else {
                    val = static_cast<std::uint16_t>(static_cast<float>(v));
                }
                // The low 16 bits are packed into both halves of the word
                // e.g. 0x12345 -> 0x2345 -> 0x23452345; -1 -> 0xFFFF -> 0xFFFFFFFF; 0x1000001 -> 0x0001 -> 0x00010001
                return (static_cast<std::uint32_t>(val) << 16) | val;
            }
            // There is no 8-bit packing. A caller with an 8-bit tensor must pass INT32.
            TT_FATAL(
                dtype != DataType::UINT8 && dtype != DataType::INT8,
                "Cannot pack a scalar for dtype {}. Pass INT32 for an 8-bit tensor.",
                dtype);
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
    std::uint32_t from_volume_except_width = 1;
    std::uint32_t to_volume_except_width = 1;

    const auto from_rank = static_cast<int>(from_shape.rank());
    const auto to_rank = static_cast<int>(to_shape.rank());

    for (int i = 0; i < from_rank - 1; ++i) {
        from_volume_except_width *= from_shape[i];
    }

    for (int i = 0; i < to_rank - 1; ++i) {
        to_volume_except_width *= to_shape[i];
    }

    // Get width dimensions
    std::uint32_t from_width = from_shape[-1];
    std::uint32_t to_width = to_shape[-1];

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
    std::uint64_t volume_except_last = 1;
    for (int i = 0; i < static_cast<int>(rank) - 1; ++i) {
        volume_except_last *= shape[i];
    }

    return (volume_except_last % shard[0]) != 0 or (shape[-1] % shard[1]) != 0;
}

// Native sharding aliases each sharded operand's buffer as a circular buffer and pairs the input shard
// resident on a core with the output shard resident on that same core, with no data movement in
// between. The two configs must therefore place the same tensor region on every core: same grid, shard
// shape and orientation (all held by ShardSpec) and the same memory layout, which ShardSpec does not
// hold -- HEIGHT and BLOCK shards with one spec put different tiles on each core. A ShardSpec-only or
// grid-only match returned a permuted result (#58467).
//
// Both shard specs must be present. An ND_SHARDED config carries nd_shard_spec instead of shard_spec,
// so there is nothing to compare and we decline rather than compare across representations. This also
// keeps is_uneven() -- which dereferences shard_spec() after testing only is_sharded() -- off an
// ND-sharded operand.
bool sharded_layout_matches(const MemoryConfig& input, const MemoryConfig& output) {
    return input.is_sharded() && output.is_sharded() && input.shard_spec().has_value() &&
           output.shard_spec().has_value() && *input.shard_spec() == *output.shard_spec() &&
           input.memory_layout() == output.memory_layout();
}

static bool has_empty_shards(const tt::tt_metal::TensorSpec& t, const MemoryConfig& c) {
    if (not c.shard_spec().has_value()) {
        return false;
    }
    const auto& shape = t.padded_shape();
    const auto& spec = *c.shard_spec();
    std::uint64_t volume_except_last = 1;
    for (int i = 0; i < static_cast<int>(shape.rank()) - 1; ++i) {
        volume_except_last *= shape[i];
    }
    const std::uint64_t shards_h = (volume_except_last + spec.shape[0] - 1) / spec.shape[0];
    const std::uint64_t shards_w = (shape[-1] + spec.shape[1] - 1) / spec.shape[1];
    std::uint64_t num_shards = shards_h * shards_w;
    if (c.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED) {
        num_shards = shards_h;
    } else if (c.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED) {
        num_shards = shards_w;
    }
    return num_shards < spec.grid.num_cores();
}

RmRowSplit get_rm_row_split(
    const tt::tt_metal::TensorSpec& a, const tt::tt_metal::TensorSpec* b, const tt::tt_metal::TensorSpec& c) {
    auto element_size = [](const tt::tt_metal::TensorSpec& spec) {
        return tt::datum_size(tt::tt_metal::datatype_to_dataformat_converter(spec.data_type()));
    };
    auto page_width = [&](const tt::tt_metal::TensorSpec& spec) {
        return static_cast<uint32_t>(spec.compute_page_size_bytes() / element_size(spec));
    };
    const uint32_t a_width = page_width(a);
    const uint32_t b_width = b != nullptr ? page_width(*b) : a_width;
    const uint32_t c_width = page_width(c);
    if (a_width == c_width && b_width == c_width) {
        return {};
    }

    const auto& c_shape = c.padded_shape();
    const uint32_t row_width = c_shape[-1];
    const uint32_t unit_width = std::gcd(std::gcd(a_width, b_width), c_width);
    RmRowSplit split{
        .units_per_row = unit_width == 0 ? 1 : row_width / unit_width,
        .unit_width = unit_width,
        .units_per_page = {a_width / unit_width, b_width / unit_width, c_width / unit_width},
    };
    auto same_rows = [&](const tt::tt_metal::TensorSpec& spec) {
        return spec.padded_shape()[-1] == row_width && spec.padded_shape()[-2] == c_shape[-2];
    };
    auto addressable = [&](const tt::tt_metal::TensorSpec& spec, uint32_t width, uint32_t units_per_page) {
        const uint32_t alignment = spec.memory_config().buffer_type() == BufferType::DRAM
                                       ? tt::tt_metal::hal::get_dram_alignment()
                                       : tt::tt_metal::hal::get_l1_alignment();
        return row_width % width == 0 && (units_per_page == 1 || (unit_width * element_size(spec)) % alignment == 0);
    };
    split.supported = unit_width != 0 && same_rows(a) && (b == nullptr || same_rows(*b)) &&
                      addressable(a, a_width, split.units_per_page[0]) &&
                      (b == nullptr || addressable(*b, b_width, split.units_per_page[1])) &&
                      addressable(c, c_width, split.units_per_page[2]);
    return split;
}

// the check is based on user facing information, input tensors and output memory config
// more info may be checked in other places, such as actual output is uneven or not
// this function is called in both earlier and later stages of the program execution
bool is_native_L1_sharding(
    const tt::tt_metal::TensorSpec& a, const tt::tt_metal::TensorSpec* b, const MemoryConfig& c) {
    if (!c.is_sharded()) {
        return false;
    }
    if (a.layout() == Layout::ROW_MAJOR && !a.memory_config().is_sharded() &&
        (b == nullptr || !b->memory_config().is_sharded())) {
        return false;
    }

    // The native path sizes per-core work from the legacy 2D shard specs, which an ND_SHARDED config lacks.
    auto lacks_2d_shard_spec = [](const MemoryConfig& config) {
        return config.is_sharded() && !config.shard_spec().has_value();
    };
    if (lacks_2d_shard_spec(c) || lacks_2d_shard_spec(a.memory_config()) ||
        (b != nullptr && lacks_2d_shard_spec(b->memory_config()))) {
        return false;
    }

    // Native sharding aliases operand buffers as circular buffers, which Metal permits only for L1. This
    // predicate is a router, not a validator: declining sends the op to the TensorAccessor path, which
    // serves DRAM-sharded tensors.
    const bool a_is_l1 = a.memory_config().buffer_type() == BufferType::L1;
    const bool c_is_l1 = c.buffer_type() == BufferType::L1;

    // Per-core work comes from a's shard while the output buffer is aliased as a CB, so a and c must
    // agree or the output is addressed on cores where it is not allocated -- which hangs the device --
    // or, with the same cores but another layout, holds the wrong tiles. An unsupplied output config is
    // derived from a's, so the common case still matches.
    const bool c_shard_matches_a = sharded_layout_matches(a.memory_config(), c);

    // Scalar value path (b is not a tensor)
    if (b == nullptr && a.memory_config().is_sharded()) {
        return a_is_l1 && c_is_l1 && c_shard_matches_a && !is_uneven(a);
    }

    if (b == nullptr) {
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
        if (is_uneven(a) || is_uneven(*b)) {
            // Uneven shards are safe when all tensors (a, b, c) are L1 sharded with identical
            // shard specs -- each core sees the same tile counts for all tensors, matching legacy
            // binary behavior. a.memory_config() == b->memory_config() already guarantees a == b.
            bool all_l1 = a.memory_config().buffer_type() == BufferType::L1 &&
                          b->memory_config().buffer_type() == BufferType::L1 && c.buffer_type() == BufferType::L1;
            return all_l1 && c_shard_matches_a;
        }
        if (a.memory_config().buffer_type() == BufferType::DRAM ||
            b->memory_config().buffer_type() == BufferType::DRAM || c.buffer_type() == BufferType::DRAM) {
            return false;
        }

        // A sharded input must place the same tensor region on each core as the output; a mismatch --
        // another grid, shard shape, orientation or layout -- declines the alias. The host then moves those
        // L1 inputs to interleaved DRAM before launch. b needs no check of its own: the condition above
        // makes its memory config a's.
        if (a.memory_config().is_sharded() && !c_shard_matches_a) {
            return false;
        }

        if ((a.memory_config().is_sharded() && a.memory_config().buffer_type() == BufferType::L1)) {
            return true;
        }
        if (b->memory_config().is_sharded() && b->memory_config().buffer_type() == BufferType::L1) {
            return true;
        }
        if (c.is_sharded() && c.buffer_type() == BufferType::L1 && !has_empty_shards(a, c)) {
            return true;
        }
    }

    return false;
}

namespace {
bool has_outer_dim_padding(const Tensor& tensor) {
    const auto& logical = tensor.logical_shape();
    const auto& padded = tensor.padded_shape();
    return data_movement::has_non_default_tile_padding(tensor) && logical.rank() == padded.rank() &&
           !std::equal(logical.cbegin(), logical.cend() - 2, padded.cbegin());
}
}  // namespace

bool operand_needs_rebuild(const Tensor& operand, const ttnn::Shape& output_shape, const OperandGrid grid) {
    if (grid == OperandGrid::Own) {
        return has_outer_dim_padding(operand);
    }
    // Tiles of an operand of the output's shape are read right when its padding tiles all come after them. The dims a
    // smaller operand broadcasts are taken from its padded shape, so any padding tile matters.
    return operand.logical_shape() == output_shape ? data_movement::padding_tiles_precede_data(operand)
                                                   : data_movement::has_non_default_tile_padding(operand);
}

bool output_needs_temporary(const std::optional<Tensor>& output, const std::initializer_list<const Tensor*> operands) {
    return output.has_value() && data_movement::has_non_default_tile_padding(*output) &&
           !std::all_of(operands.begin(), operands.end(), [&](const Tensor* operand) {
               return operand->logical_shape() == output->logical_shape() &&
                      operand->padded_shape() == output->padded_shape();
           });
}

Tensor write_padded_output(
    const Tensor& output,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::function<Tensor(const Tensor&)>& launch) {
    TT_FATAL(
        !sub_core_grids.has_value(),
        "An output with whole padding tiles, padded shape {} for the logical shape {}, is not supported with "
        "sub_core_grids or sub_device_id here: the result is copied into it on the whole device grid",
        output.padded_shape(),
        output.logical_shape());
    data_movement::copy_into_padded_output(launch(data_movement::allocate_with_default_padding(output)), output);
    return output;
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
    ttsl::SmallVector<std::uint32_t> output_shape(larger_rank, 1);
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
    const auto& logical_out_shape =
        operations::binary_ng::compute_broadcasted_output(input_tensor_a.logical_shape(), shape_b);
    const auto& padded_out_shape = input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(logical_out_shape);

    auto adjusted_shard_spec = ttnn::operations::binary_ng::adjust_to_shape(
        *input_tensor_a.memory_config().shard_spec(), padded_a_shape, padded_out_shape);

    return MemoryConfig(
        input_tensor_a.memory_config().memory_layout(),
        input_tensor_a.memory_config().buffer_type(),
        adjusted_shard_spec);
}
}  // namespace ttnn::operations::binary_ng

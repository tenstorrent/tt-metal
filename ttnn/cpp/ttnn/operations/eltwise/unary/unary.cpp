// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "unary.hpp"
#include "device/unary_device_operation.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/eltwise/complex/complex.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_utils.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

#include <algorithm>

#include <tt-metalium/data_formats/tile_constants.hpp>

namespace ttnn::operations::unary::detail {

namespace {
// Mixed-dtype preallocated output is only validated for these formats.
bool is_supported_mixed_float_dtype(DataType dtype) {
    switch (dtype) {
        case DataType::BFLOAT16:
        case DataType::FLOAT32:
        case DataType::BFLOAT8_B: return true;
        default: return false;
    }
}
}  // namespace

Tensor unary_impl(
    const Tensor& input_tensor,
    const std::vector<unary::EltwiseUnaryWithParam>& op_chain,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    TT_FATAL(!op_chain.empty(), "Op chain cannot be empty");
    DataType input_dtype = input_tensor.dtype();
    DataType output_dtype = input_dtype;
    if (op_chain.back().type() == unary::UnaryOpType::TYPECAST ||
        op_chain.back().type() == unary::UnaryOpType::BITCAST) {
        // The cast's parameters may be float, int32_t or uint32_t backed; a float-only read would
        // dereference an empty optional for an integer-backed cast.
        const auto target_dtype = unary::utils::typecast_target_dtype(op_chain.back());
        TT_FATAL(
            target_dtype.has_value(),
            "Unary: {} needs two parameters (input and target dtype).",
            op_chain.back().type());
        output_dtype = *target_dtype;
        if (optional_output_tensor.has_value()) {
            TT_FATAL(
                output_dtype == optional_output_tensor->dtype(),
                "Preallocated output tensor dtype {} does not match the typecast/bitcast target dtype {}.",
                optional_output_tensor->dtype(),
                output_dtype);
        }
    } else if (optional_output_tensor.has_value()) {
        output_dtype = optional_output_tensor->dtype();
        // An MX operand (Quasar) is unpacked to and packed from Float16_b, so it pairs with BFLOAT16 as well.
        const bool mx_with_bf16 = (is_mx(output_dtype) && input_dtype == DataType::BFLOAT16) ||
                                  (is_mx(input_dtype) && output_dtype == DataType::BFLOAT16);
        TT_FATAL(
            (output_dtype == input_dtype) || mx_with_bf16 ||
                (is_supported_mixed_float_dtype(output_dtype) && is_supported_mixed_float_dtype(input_dtype)),
            "Preallocated output dtype {} is not compatible with input dtype {}. "
            "Integer and float dtypes cannot be mixed; mixed floating-point output is limited to "
            "BFLOAT16, FLOAT32, and BFLOAT8_B, and to an MX dtype with BFLOAT16.",
            output_dtype,
            input_dtype);
    }
    bool preserve_fp32_precision = (input_dtype == DataType::FLOAT32);
    bool fp32_dest_acc_en = preserve_fp32_precision || output_dtype == DataType::UINT32 ||
                            output_dtype == DataType::INT32 || output_dtype == DataType::FLOAT32 ||
                            is_8_bit_int(output_dtype) || is_8_bit_int(input_dtype) ||
                            input_dtype == DataType::UINT32 || input_dtype == DataType::INT32;
    bool bfp8_pack_precise =
        (op_chain.back().type() == unary::UnaryOpType::TYPECAST && output_dtype == DataType::BFLOAT8_B);

    auto output_memory_config = optional_output_tensor.has_value()
                                    ? optional_output_tensor.value().memory_config()
                                    : memory_config.value_or(input_tensor.memory_config());

    // The LOGIT kernel packs its temporary in the input format with the packer set up for the output, so an MX
    // operand (Quasar) on either side runs in BFLOAT16 and is converted at the ends.
    if (op_chain.front().type() == unary::UnaryOpType::LOGIT && (is_mx(input_dtype) || is_mx(output_dtype))) {
        TT_FATAL(
            input_tensor.layout() == Layout::TILE,
            "Unary: LOGIT with an MX operand (input {}, output {}) requires TILE layout, got {}",
            input_dtype,
            output_dtype,
            input_tensor.layout());
        unary::validate_mx_tile_padding(op_chain, input_tensor.logical_shape(), output_dtype);
        const Tensor widened_input =
            is_mx(input_dtype)
                ? ttnn::typecast(input_tensor, DataType::BFLOAT16, std::nullopt, std::nullopt, sub_core_grids)
                : input_tensor;
        const bool mx_output = is_mx(output_dtype);
        Tensor result = prim::unary(
            widened_input,
            op_chain,
            mx_output ? DataType::BFLOAT16 : output_dtype,
            output_memory_config,
            fp32_dest_acc_en,
            preserve_fp32_precision,
            /*bfp8_pack_precise=*/false,
            mx_output ? std::nullopt : optional_output_tensor,
            sub_core_grids);
        if (!mx_output) {
            return result;
        }
        return ttnn::typecast(result, output_dtype, output_memory_config, optional_output_tensor, sub_core_grids);
    }

    // An MX pack derives one scale per 32-element block (two rows of a 16x16 face), implicit tile padding included,
    // and the chain leaves f(padding) there: exp gives 1, reciprocal gives inf. Either would set the scale of every
    // block the padding shares with real elements and coarsen or erase them. So with tile padding the whole chain is
    // evaluated into BFLOAT16, the padding is zeroed, and only then is the result packed to MX.
    if (is_mx(output_dtype) && input_tensor.layout() == Layout::TILE && input_tensor.logical_volume() != 0) {
        const auto& shape = input_tensor.logical_shape();
        const bool has_tile_padding = (shape.rank() >= 1 && shape[-1] % tt::constants::TILE_WIDTH != 0) ||
                                      (shape.rank() >= 2 && shape[-2] % tt::constants::TILE_HEIGHT != 0);
        if (has_tile_padding) {
            TT_FATAL(
                shape.rank() >= 2,
                "Unary: an {} output of shape {} needs at least two dims: its tile padding cannot be cleared before "
                "the MX pack. Reshape the input to [1, N] or compute in BFLOAT16.",
                output_dtype,
                shape);
            Tensor result = prim::unary(
                input_tensor,
                op_chain,
                DataType::BFLOAT16,
                output_memory_config,
                fp32_dest_acc_en,
                preserve_fp32_precision,
                /*bfp8_pack_precise=*/false,
                std::nullopt,
                sub_core_grids);
            result = ttnn::fill_implicit_tile_padding(result, 0.0f, std::nullopt, sub_core_grids);
            return ttnn::typecast(result, output_dtype, output_memory_config, optional_output_tensor, sub_core_grids);
        }
    }

    // A BFLOAT8_B / BFLOAT4_B pack shares one exponent per 16-lane block of a row, padding included. When the logical
    // width is not a multiple of 16 and the op is inf or nan at the zero padding (reciprocal / rsqrt / log of 0), that
    // value sets the exponent of the last block and its real lanes are packed as 0. Produce BFLOAT16 and let the
    // typecast zero the padding before packing.
    if (is_block_float(output_dtype) && input_tensor.layout() == Layout::TILE &&
        input_tensor.logical_shape()[-1] % tt::constants::FACE_WIDTH != 0 &&
        std::ranges::any_of(op_chain, unary::utils::is_non_finite_at_zero)) {
        // The LOGIT kernel packs its temporary in the input format with the packer set up for the output, so a
        // block-float input must be widened to match the BFLOAT16 output.
        const Tensor widened_input =
            op_chain.front().type() == unary::UnaryOpType::LOGIT && is_block_float(input_dtype)
                ? ttnn::typecast(input_tensor, DataType::BFLOAT16, std::nullopt, std::nullopt, sub_core_grids)
                : input_tensor;
        Tensor result = prim::unary(
            widened_input,
            op_chain,
            DataType::BFLOAT16,
            output_memory_config,
            fp32_dest_acc_en,
            preserve_fp32_precision,
            /*bfp8_pack_precise=*/false,
            std::nullopt,
            sub_core_grids);
        return ttnn::typecast(result, output_dtype, output_memory_config, optional_output_tensor, sub_core_grids);
    }

    if (input_tensor.layout() == Layout::ROW_MAJOR &&
        (input_tensor.memory_config().is_sharded() || output_memory_config.is_sharded())) {
        auto sharded_memory_config = output_memory_config;
        if (output_memory_config.is_sharded() && !output_memory_config.shard_spec().has_value() &&
            !output_memory_config.nd_shard_spec().has_value()) {
            const auto element_size = tt::datum_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype));
            sharded_memory_config = MemoryConfig(
                output_memory_config.memory_layout(),
                output_memory_config.buffer_type(),
                generate_output_shard_spec(
                    input_tensor, input_tensor.padded_shape(), output_memory_config.memory_layout(), element_size));
        }
        const auto output_spec =
            optional_output_tensor.has_value()
                ? optional_output_tensor->tensor_spec()
                : tt::tt_metal::TensorSpec(
                      input_tensor.logical_shape(),
                      tt::tt_metal::TensorLayout(
                          output_dtype, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), sharded_memory_config));
        const uint32_t l1_alignment =
            tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment();
        if (!get_shard_specs(input_tensor.tensor_spec(), output_spec, l1_alignment).has_value() &&
            !get_rm_page_units(input_tensor.tensor_spec(), output_spec).aligned) {
            const auto input_interleaved =
                input_tensor.memory_config().is_sharded()
                    ? ttnn::to_memory_config(
                          input_tensor,
                          MemoryConfig(TensorMemoryLayout::INTERLEAVED, input_tensor.memory_config().buffer_type()))
                    : input_tensor;
            const bool output_pages_by_row = !output_memory_config.is_sharded() ||
                                             output_memory_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
            auto interleaved = prim::unary(
                input_interleaved,
                op_chain,
                output_dtype,
                output_pages_by_row ? output_memory_config
                                    : MemoryConfig(TensorMemoryLayout::INTERLEAVED, output_memory_config.buffer_type()),
                fp32_dest_acc_en,
                preserve_fp32_precision,
                bfp8_pack_precise,
                output_pages_by_row ? optional_output_tensor : std::nullopt,
                sub_core_grids);
            if (output_pages_by_row) {
                return interleaved;
            }
            if (optional_output_tensor.has_value()) {
                return ttnn::interleaved_to_sharded(
                    interleaved, sharded_memory_config, std::nullopt, std::nullopt, optional_output_tensor);
            }
            return ttnn::to_memory_config(interleaved, sharded_memory_config);
        }
    }

    return prim::unary(
        input_tensor,
        op_chain,
        output_dtype,
        output_memory_config,
        fp32_dest_acc_en,
        preserve_fp32_precision,
        bfp8_pack_precise,
        optional_output_tensor,
        sub_core_grids);
}

}  // namespace ttnn::operations::unary::detail

namespace ttnn {

Tensor abs(
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    UnaryOpType op_type = UnaryOpType::ABS;
    if (input_tensor.dtype() == DataType::INT32) {
        op_type = UnaryOpType::ABS_INT32;
    }
    return operations::unary::detail::unary_impl(
        input_tensor, {UnaryWithParam{op_type}}, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor abs(const ComplexTensor& input_tensor, const MemoryConfig& output_mem_config) {
    return ttnn::hypot(input_tensor[0], input_tensor[1], output_mem_config);
}

ComplexTensor reciprocal(const ComplexTensor& input, const MemoryConfig& output_mem_config) {
    Tensor a_plus_b = ttnn::add(input[0], input[1], std::nullopt, output_mem_config);
    Tensor a_minus_b = ttnn::subtract(input[0], input[1], std::nullopt, output_mem_config);
    Tensor asqr_plus_bsqr = ttnn::add(
        ttnn::square(input[0], output_mem_config),
        ttnn::square(input[1], output_mem_config),
        std::nullopt,
        output_mem_config);
    Tensor inv_dr = ttnn::reciprocal(asqr_plus_bsqr, output_mem_config);
    Tensor conj_im = ttnn::multiply(ttnn::neg(input[1], output_mem_config), inv_dr, std::nullopt, output_mem_config);
    Tensor conj_re = ttnn::multiply(input[0], inv_dr, std::nullopt, output_mem_config);
    return operations::complex::ComplexTensor({conj_re, conj_im});
}

// Helper macro: most basic ops just forward a single UnaryOpType to unary_impl.
#define DEFINE_UNARY_OP(op_name, OP_TYPE)                    \
    Tensor op_name(                                          \
        const Tensor& input_tensor,                          \
        const std::optional<MemoryConfig>& memory_config,    \
        const std::optional<Tensor>& optional_output_tensor, \
        const std::optional<CoreRangeSet>& sub_core_grids) { \
        using namespace operations::unary;                   \
        return operations::unary::detail::unary_impl(        \
            input_tensor,                                    \
            {UnaryWithParam{UnaryOpType::OP_TYPE}},          \
            memory_config,                                   \
            optional_output_tensor,                          \
            sub_core_grids);                                 \
    }

DEFINE_UNARY_OP(neg, NEG)
DEFINE_UNARY_OP(acos, ACOS)
DEFINE_UNARY_OP(asin, ASIN)
DEFINE_UNARY_OP(asinh, ASINH)
DEFINE_UNARY_OP(atan, ATAN)
DEFINE_UNARY_OP(atanh, ATANH)
DEFINE_UNARY_OP(cos, COS)
DEFINE_UNARY_OP(acosh, ACOSH)
DEFINE_UNARY_OP(cosh, COSH)
DEFINE_UNARY_OP(sinh, SINH)
DEFINE_UNARY_OP(erfinv, ERFINV)
DEFINE_UNARY_OP(exp2, EXP2)
DEFINE_UNARY_OP(expm1, EXPM1)
DEFINE_UNARY_OP(gez, GEZ)
DEFINE_UNARY_OP(gtz, GTZ)
DEFINE_UNARY_OP(i0, I0)
DEFINE_UNARY_OP(i1, I1)
DEFINE_UNARY_OP(isfinite, ISFINITE)
DEFINE_UNARY_OP(isinf, ISINF)
DEFINE_UNARY_OP(isnan, ISNAN)
DEFINE_UNARY_OP(isneginf, ISNEGINF)
DEFINE_UNARY_OP(isposinf, ISPOSINF)
DEFINE_UNARY_OP(lez, LEZ)
DEFINE_UNARY_OP(logical_not, LOGICAL_NOT_UNARY)
DEFINE_UNARY_OP(ltz, LTZ)
DEFINE_UNARY_OP(nez, NEZ)
DEFINE_UNARY_OP(reciprocal, RECIP)
DEFINE_UNARY_OP(relu, RELU)
DEFINE_UNARY_OP(relu6, RELU6)
DEFINE_UNARY_OP(sign, SIGN)
DEFINE_UNARY_OP(signbit, SIGNBIT)
DEFINE_UNARY_OP(silu, SILU)
DEFINE_UNARY_OP(sin, SIN)
DEFINE_UNARY_OP(square, SQUARE)
DEFINE_UNARY_OP(tan, TAN)
DEFINE_UNARY_OP(tiled_prod, TILED_PROD)
DEFINE_UNARY_OP(bitwise_not, BITWISE_NOT)
DEFINE_UNARY_OP(alt_complex_rotate90, ALT_COMPLEX_ROTATE90)
DEFINE_UNARY_OP(floor, FLOOR)
DEFINE_UNARY_OP(ceil, CEIL)
DEFINE_UNARY_OP(trunc, TRUNC)
DEFINE_UNARY_OP(frac, FRAC)
DEFINE_UNARY_OP(hardsigmoid, HARDSIGMOID)
DEFINE_UNARY_OP(hardswish, HARDSWISH)
DEFINE_UNARY_OP(softsign, SOFTSIGN)
DEFINE_UNARY_OP(cbrt, CBRT)
DEFINE_UNARY_OP(lgamma, LGAMMA)
DEFINE_UNARY_OP(digamma, DIGAMMA)
DEFINE_UNARY_OP(eqz, EQZ)
DEFINE_UNARY_OP(hardmish, HARDMISH)
DEFINE_UNARY_OP(identity, IDENTITY)
DEFINE_UNARY_OP(log_sigmoid, LOGSIGMOID)
DEFINE_UNARY_OP(swish, SILU)
DEFINE_UNARY_OP(tanhshrink, TANHSHRINK)
DEFINE_UNARY_OP(erfc, ERFC)

#undef DEFINE_UNARY_OP

#define DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(op_name, OP_TYPE)                           \
    Tensor op_name(                                                                                \
        const Tensor& input_tensor,                                                                \
        bool fast_and_approximate_mode,                                                            \
        const std::optional<MemoryConfig>& memory_config,                                          \
        const std::optional<Tensor>& optional_output_tensor,                                       \
        const std::optional<CoreRangeSet>& sub_core_grids) {                                       \
        using namespace operations::unary;                                                         \
        return operations::unary::detail::unary_impl(                                              \
            input_tensor,                                                                          \
            {UnaryWithParam{UnaryOpType::OP_TYPE, static_cast<float>(fast_and_approximate_mode)}}, \
            memory_config,                                                                         \
            optional_output_tensor,                                                                \
            sub_core_grids);                                                                       \
    }

DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(exp, EXP)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(erf, ERF)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(log, LOG)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(log10, LOG10)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(log2, LOG2)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(log1p, LOG1P)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(rsqrt, RSQRT)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(sqrt, SQRT)
DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE(mish, MISH)

#undef DEFINE_UNARY_OP_WITH_FAST_AND_APPROXIMATE_MODE

#define DEFINE_UNARY_OP_WITH_FLOAT_PARAM(op_name, OP_TYPE)                         \
    Tensor op_name(                                                                \
        const Tensor& input_tensor,                                                \
        float parameter,                                                           \
        const std::optional<MemoryConfig>& memory_config,                          \
        const std::optional<Tensor>& optional_output_tensor,                       \
        const std::optional<CoreRangeSet>& sub_core_grids) {                       \
        using namespace operations::unary;                                         \
        return operations::unary::detail::unary_impl(                              \
            input_tensor,                                                          \
            {UnaryWithParam{UnaryOpType::OP_TYPE, static_cast<float>(parameter)}}, \
            memory_config,                                                         \
            optional_output_tensor,                                                \
            sub_core_grids);                                                       \
    }

DEFINE_UNARY_OP_WITH_FLOAT_PARAM(heaviside, HEAVISIDE)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(leaky_relu, LEAKY_RELU)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(celu, CELU)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(rpow, RPOW)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(unary_fmod, FMOD)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(prelu_sfpu, PRELU_SFPU)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(hardshrink, HARDSHRINK)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(elu, ELU)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(softshrink, SOFTSHRINK)
DEFINE_UNARY_OP_WITH_FLOAT_PARAM(softcap, SOFTCAP)

#undef DEFINE_UNARY_OP_WITH_FLOAT_PARAM

#define DEFINE_UNARY_OP_WITH_TWO_FLOAT_PARAMS(op_name, OP_TYPE)                 \
    Tensor op_name(                                                             \
        const Tensor& input_tensor,                                             \
        float parameter_a,                                                      \
        float parameter_b,                                                      \
        const std::optional<MemoryConfig>& memory_config,                       \
        const std::optional<Tensor>& optional_output_tensor,                    \
        const std::optional<CoreRangeSet>& sub_core_grids) {                    \
        using namespace operations::unary;                                      \
        return operations::unary::detail::unary_impl(                           \
            input_tensor,                                                       \
            {UnaryWithParam{UnaryOpType::OP_TYPE, {parameter_a, parameter_b}}}, \
            memory_config,                                                      \
            optional_output_tensor,                                             \
            sub_core_grids);                                                    \
    }

DEFINE_UNARY_OP_WITH_TWO_FLOAT_PARAMS(threshold, THRESHOLD)
DEFINE_UNARY_OP_WITH_TWO_FLOAT_PARAMS(softplus, SOFTPLUS)
DEFINE_UNARY_OP_WITH_TWO_FLOAT_PARAMS(hardtanh, HARDTANH)
DEFINE_UNARY_OP_WITH_TWO_FLOAT_PARAMS(selu, SELU)

#undef DEFINE_UNARY_OP_WITH_TWO_FLOAT_PARAMS

#define DEFINE_UNARY_OP_SCALAR_VARIANT(op_name, OP_TYPE)                    \
    Tensor op_name(                                                         \
        const Tensor& input_tensor,                                         \
        operations::unary::ScalarVariant parameter,                         \
        const std::optional<MemoryConfig>& memory_config,                   \
        const std::optional<Tensor>& optional_output_tensor,                \
        const std::optional<CoreRangeSet>& sub_core_grids) {                \
        return std::visit(                                                  \
            [&](auto param) {                                               \
                using namespace operations::unary;                          \
                return operations::unary::detail::unary_impl(               \
                    input_tensor,                                           \
                    {EltwiseUnaryWithParam{UnaryOpType::OP_TYPE, (param)}}, \
                    memory_config,                                          \
                    optional_output_tensor,                                 \
                    sub_core_grids);                                        \
            },                                                              \
            parameter);                                                     \
    }

DEFINE_UNARY_OP_SCALAR_VARIANT(fill, FILL)
DEFINE_UNARY_OP_SCALAR_VARIANT(unary_remainder, REMAINDER)
DEFINE_UNARY_OP_SCALAR_VARIANT(relu_max, RELU_MAX)
DEFINE_UNARY_OP_SCALAR_VARIANT(relu_min, RELU_MIN)
DEFINE_UNARY_OP_SCALAR_VARIANT(power, POWER)
DEFINE_UNARY_OP_SCALAR_VARIANT(gt_unary, UNARY_GT)
DEFINE_UNARY_OP_SCALAR_VARIANT(lt_unary, UNARY_LT)
DEFINE_UNARY_OP_SCALAR_VARIANT(ne_unary, UNARY_NE)
DEFINE_UNARY_OP_SCALAR_VARIANT(eq_unary, UNARY_EQ)
DEFINE_UNARY_OP_SCALAR_VARIANT(ge_unary, UNARY_GE)
DEFINE_UNARY_OP_SCALAR_VARIANT(le_unary, UNARY_LE)

#undef DEFINE_UNARY_OP_SCALAR_VARIANT

// -----------------------------------------------------------------------------
// Ops with unique parameter signatures
// -----------------------------------------------------------------------------

Tensor xielu(
    const Tensor& input,
    float alpha_p,
    float alpha_n,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input,
        {UnaryWithParam{UnaryOpType::XIELU, {alpha_p, alpha_n}}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor round(
    const Tensor& input_tensor,
    const std::optional<int32_t>& parameter,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {EltwiseUnaryWithParam{UnaryOpType::ROUND, parameter.value_or(0)}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor logit(
    const Tensor& input_tensor,
    std::optional<float> eps,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {UnaryWithParam{UnaryOpType::LOGIT, {eps.value_or(-1.0f)}}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor deg2rad(
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    TT_FATAL(
        is_floating_point(input_tensor.dtype()),
        "deg2rad requires a floating-point input, got {}",
        input_tensor.dtype());
    constexpr float DEG_TO_RAD = 0.017453292519943295f;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {EltwiseUnaryWithParam(UnaryOpType::MUL_UNARY_SFPU, DEG_TO_RAD)},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor rad2deg(
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    TT_FATAL(
        is_floating_point(input_tensor.dtype()),
        "rad2deg requires a floating-point input, got {}",
        input_tensor.dtype());
    constexpr float RAD_TO_DEG = 57.29577951308232f;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {EltwiseUnaryWithParam(UnaryOpType::MUL_UNARY_SFPU, RAD_TO_DEG)},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor clamp_tss(
    const Tensor& input_tensor,
    float min_val,
    float max_val,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {UnaryWithParam{UnaryOpType::CLAMP_TSS, {min_val, max_val}}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor clamp_tss(
    const Tensor& input_tensor,
    int32_t min_val,
    int32_t max_val,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {EltwiseUnaryWithParam{UnaryOpType::CLAMP_TSS, {min_val, max_val}}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor tanh(
    const Tensor& input,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    bool approx,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input,
        {UnaryWithParam{UnaryOpType::TANH, static_cast<float>(approx)}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor where_tss(
    const Tensor& condition,
    const operations::unary::ScalarVariant& value_true,
    const operations::unary::ScalarVariant& value_false,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    Tensor input = condition;
    bool has_float_scalar = std::holds_alternative<float>(value_true) || std::holds_alternative<float>(value_false);

    if ((condition.dtype() == DataType::INT32 || condition.dtype() == DataType::UINT32) && has_float_scalar) {
        input = ttnn::typecast(condition, DataType::FLOAT32, std::nullopt, std::nullopt, sub_core_grids);
    }
    UnaryOpType op_type = UnaryOpType::WHERE_TSS;
    auto param = std::visit(
        [op_type](const auto& val_true, const auto& val_false) {
            using T = std::decay_t<decltype(val_true)>;
            return EltwiseUnaryWithParam{op_type, std::vector<T>{val_true, val_false}};
        },
        value_true,
        value_false);

    return operations::unary::detail::unary_impl(input, {param}, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor mac_tss(
    const Tensor& input_tensor_a,
    float value1,
    float value2,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    // Both scalars are packed as raw floats and the kernel computes in the FP32 SFPU
    // registers, so integer inputs cannot be served here. ttnn::mac routes them to the
    // composite path instead; fail loudly if anything else reaches this.
    TT_FATAL(
        input_tensor_a.dtype() != DataType::INT32 && input_tensor_a.dtype() != DataType::UINT32,
        "ttnn::mac_tss does not support integer input dtypes. Got {}. Use ttnn::mac, which falls back to the "
        "composite path for integer inputs.",
        input_tensor_a.dtype());
    return operations::unary::detail::unary_impl(
        input_tensor_a,
        {EltwiseUnaryWithParam{UnaryOpType::MAC_TSS, std::vector<float>{value1, value2}}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor bitcast(
    const Tensor& input_tensor,
    const DataType& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    if (optional_output_tensor.has_value()) {
        TT_FATAL(
            output_dtype == optional_output_tensor.value().dtype(),
            "If both output dtype and output tensor provided dtype should match");
    }
    EltwiseUnaryWithParam bitcast_op(
        UnaryOpType::BITCAST, {static_cast<float>(input_tensor.dtype()), static_cast<float>(output_dtype)});
    return operations::unary::detail::unary_impl(
        input_tensor, {bitcast_op}, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor rdiv(
    const Tensor& input_tensor,
    float value,
    const std::optional<std::string>& rounding_mode,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    TT_FATAL(
        (rounding_mode == std::nullopt || rounding_mode == "trunc" || rounding_mode == "floor"),
        "Incorrect rounding mode (expected None, 'trunc', or 'floor')");
    uint32_t rounding_mode_value = !rounding_mode ? 0 : (*rounding_mode == "trunc" ? 1 : 2);
    return operations::unary::detail::unary_impl(
        input_tensor,
        {UnaryWithParam{UnaryOpType::RDIV, {value, rounding_mode_value}}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor power_iterative(
    const Tensor& input_tensor,
    uint32_t exponent,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {EltwiseUnaryWithParam{UnaryOpType::POWER_ITERATIVE, exponent}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor gelu(
    const Tensor& input_tensor,
    operations::unary::GeluVariant variant,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    std::vector<EltwiseUnaryWithParam> op_chain;
    switch (variant) {
        case GeluVariant::FAST_LUT: op_chain = {UnaryWithParam(UnaryOpType::GELU, 1.0f)}; break;
        case GeluVariant::TANH: op_chain = {UnaryWithParam(UnaryOpType::GELU_TANH)}; break;
        case GeluVariant::ACCURATE: [[fallthrough]];
        default: op_chain = {UnaryWithParam(UnaryOpType::GELU, 0.0f)};
    }
    return operations::unary::detail::unary_impl(
        input_tensor, op_chain, memory_config, optional_output_tensor, sub_core_grids);
}

// Legacy bool overload — kept so existing callers (e.g. ttnn::glu in
// unary_composite_op.cpp and Python callers using fast_and_approximate_mode)
// continue to compile. New code should use the GeluVariant overload.
Tensor gelu(
    const Tensor& input_tensor,
    bool fast_and_approximate_mode,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return gelu(
        input_tensor,
        fast_and_approximate_mode ? operations::unary::GeluVariant::FAST_LUT : operations::unary::GeluVariant::ACCURATE,
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor sigmoid(
    const Tensor& input,
    int vector_mode,
    operations::unary::SigmoidMode mode,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    std::vector<EltwiseUnaryWithParam> op_chain;
    switch (mode) {
        case SigmoidMode::FAST_APPROXIMATE:
            op_chain = {UnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(vector_mode), 1.0f})};
            break;
        case SigmoidMode::ACCURATE_FAST_EXP:
            op_chain = {
                UnaryWithParam(UnaryOpType::NEG),
                UnaryWithParam(UnaryOpType::EXP, 1.0f),
                UnaryWithParam(UnaryOpType::ADD_UNARY_SFPU, 1.0f),
                UnaryWithParam(UnaryOpType::RECIP)};
            break;
        case SigmoidMode::ACCURATE: [[fallthrough]];
        default: op_chain = {UnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(vector_mode), 0.0f})};
    }
    return operations::unary::detail::unary_impl(
        input, op_chain, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor sigmoid_accurate(
    const Tensor& input,
    bool fast_and_approximate_mode,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    auto op_chain =
        fast_and_approximate_mode
            ? std::vector<
                  EltwiseUnaryWithParam>{UnaryWithParam(UnaryOpType::NEG), UnaryWithParam(UnaryOpType::EXP, 1.0f), UnaryWithParam(UnaryOpType::ADD_UNARY_SFPU, 1.0f), UnaryWithParam(UnaryOpType::RECIP)}
            : std::vector<EltwiseUnaryWithParam>{
                  UnaryWithParam(UnaryOpType::SIGMOID, {static_cast<float>(VecMode::RC), 0.0f})};
    return operations::unary::detail::unary_impl(
        input, op_chain, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor unary_chain(
    const Tensor& input_tensor,
    const std::vector<operations::unary::EltwiseUnaryWithParam>& ops_chain,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return operations::unary::detail::unary_impl(
        input_tensor, ops_chain, memory_config, optional_output_tensor, sub_core_grids);
}

namespace {

Tensor unary_with_scalar_variant(
    operations::unary::UnaryOpType op_type,
    const Tensor& input_tensor,
    operations::unary::ScalarVariant param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    // Floating-point codegen casts the scalar to float, so normalizing here keeps add_sfpu(t, 128) and
    // add_sfpu(t, 128.0f) on one program cache entry. Integer dtypes keep the exact scalar.
    if (is_floating_point(input_tensor.dtype())) {
        param = std::visit([](auto value) { return static_cast<float>(value); }, param);
    }
    return std::visit(
        [&](auto value) {
            return operations::unary::detail::unary_impl(
                input_tensor,
                {operations::unary::EltwiseUnaryWithParam{op_type, value}},
                memory_config,
                optional_output_tensor,
                sub_core_grids);
        },
        param);
}

}  // namespace

Tensor rsub_sfpu(
    const Tensor& input_tensor,
    operations::unary::ScalarVariant param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return unary_with_scalar_variant(
        operations::unary::UnaryOpType::RSUB,
        input_tensor,
        param,
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor add_sfpu(
    const Tensor& input_tensor,
    operations::unary::ScalarVariant param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return unary_with_scalar_variant(
        operations::unary::UnaryOpType::ADD_UNARY_SFPU,
        input_tensor,
        param,
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor add_sfpu(
    operations::unary::ScalarVariant param,
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return add_sfpu(input_tensor, param, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor mul_sfpu(
    const Tensor& input_tensor,
    operations::unary::ScalarVariant param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return unary_with_scalar_variant(
        operations::unary::UnaryOpType::MUL_UNARY_SFPU,
        input_tensor,
        param,
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor mul_sfpu(
    operations::unary::ScalarVariant param,
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return mul_sfpu(input_tensor, param, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor sub_sfpu(
    const Tensor& input_tensor,
    operations::unary::ScalarVariant param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return unary_with_scalar_variant(
        operations::unary::UnaryOpType::SUB_UNARY_SFPU,
        input_tensor,
        param,
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor sub_sfpu(
    operations::unary::ScalarVariant param,
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return rsub_sfpu(input_tensor, param, memory_config, optional_output_tensor, sub_core_grids);
}

Tensor div_sfpu(
    const Tensor& input_tensor,
    float param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        {EltwiseUnaryWithParam{UnaryOpType::DIV_UNARY_SFPU, param}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor div_sfpu(
    float param,
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor,
        // RDIV codegen reads params[1] as the rounding mode; 0 is RoundingMode::None
        {EltwiseUnaryWithParam{UnaryOpType::RDIV, param, 0.0f}},
        memory_config,
        optional_output_tensor,
        sub_core_grids);
}

Tensor unary_with_int32_param(
    operations::unary::UnaryOpType op_type,
    const Tensor& input_tensor,
    int32_t param,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using namespace operations::unary;
    return operations::unary::detail::unary_impl(
        input_tensor, {EltwiseUnaryWithParam{op_type, param}}, memory_config, optional_output_tensor, sub_core_grids);
}

}  // namespace ttnn

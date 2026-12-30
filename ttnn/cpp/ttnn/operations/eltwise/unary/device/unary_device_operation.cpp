// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "unary_device_operation.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>

#include <bit>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>

using namespace tt::tt_metal;

namespace ttnn::operations::unary {
namespace {

// No unary op has a native INT8 implementation yet, so INT8 is accepted only by the dtype-agnostic
// copy/typecast ops in unary_op_supports_integer_dtype.
bool is_integer_dtype(DataType dtype) {
    return dtype == DataType::INT32 || dtype == DataType::UINT32 || dtype == DataType::UINT16 ||
           dtype == DataType::UINT8 || dtype == DataType::INT8;
}

bool is_int32(DataType dtype) { return dtype == DataType::INT32; }
bool is_uint32(DataType dtype) { return dtype == DataType::UINT32; }
bool is_unsigned_int(DataType dtype) {
    return dtype == DataType::UINT32 || dtype == DataType::UINT16 || dtype == DataType::UINT8;
}
bool is_int32_uint32(DataType dtype) { return is_int32(dtype) || is_uint32(dtype); }
bool is_int32_uint32_uint16(DataType dtype) { return is_int32_uint32(dtype) || dtype == DataType::UINT16; }
bool is_relu_family_int(DataType dtype) { return is_int32(dtype) || is_unsigned_int(dtype); }

// Integer dtypes that unary_op_utils.cpp maps to a distinct init/LLK (or a dtype-agnostic kernel).
bool unary_op_supports_integer_dtype(UnaryOpType op_type, DataType dtype) {
    switch (op_type) {
        case UnaryOpType::ABS: return is_unsigned_int(dtype);
        case UnaryOpType::ABS_INT32:
        case UnaryOpType::CLAMP_TSS:
        case UnaryOpType::NEG:
        case UnaryOpType::SIGNBIT: return is_int32(dtype);

        case UnaryOpType::REMAINDER: return is_uint32(dtype);

        case UnaryOpType::LEAKY_RELU: return is_unsigned_int(dtype);

        case UnaryOpType::ADD_UNARY_SFPU:
        case UnaryOpType::GEZ:
        case UnaryOpType::GTZ:
        case UnaryOpType::LEZ:
        case UnaryOpType::LTZ:
        case UnaryOpType::MAXIMUM:
        case UnaryOpType::MINIMUM:
        case UnaryOpType::MUL_UNARY_SFPU:
        case UnaryOpType::RSUB:
        case UnaryOpType::SUB_UNARY_SFPU:
        case UnaryOpType::UNARY_EQ:
        case UnaryOpType::UNARY_GE:
        case UnaryOpType::UNARY_GT:
        case UnaryOpType::UNARY_LE:
        case UnaryOpType::UNARY_LT:
        case UnaryOpType::UNARY_NE:
        case UnaryOpType::WHERE_TSS: return is_int32_uint32(dtype);

        case UnaryOpType::BITWISE_AND:
        case UnaryOpType::BITWISE_OR:
        case UnaryOpType::BITWISE_XOR:
        case UnaryOpType::EQZ:
        case UnaryOpType::FILL:
        case UnaryOpType::LEFT_SHIFT:
        case UnaryOpType::LOGICAL_NOT_UNARY:
        case UnaryOpType::NEZ:
        case UnaryOpType::RIGHT_SHIFT:
        case UnaryOpType::SQUARE: return is_int32_uint32_uint16(dtype);

        case UnaryOpType::BITWISE_NOT: return is_int32_uint32(dtype);

        case UnaryOpType::RELU:
        case UnaryOpType::RELU6:
        case UnaryOpType::RELU_MAX:
        case UnaryOpType::RELU_MIN: return is_relu_family_int(dtype);

        // Copy / typecast kernels; valid on integer tiles without a separate integer LLK.
        case UnaryOpType::BITCAST:
        case UnaryOpType::IDENTITY:
        case UnaryOpType::TYPECAST:
        // Only carries the quant/requant zero points to binary_ng's QUANT/REQUANT/DEQUANT kernels; it never runs as
        // a unary op, and quant and requant outputs are integer.
        case UnaryOpType::ZERO_POINT: return true;

        default: return false;
    }
}

// Why an op cannot take an MX operand, or nullopt when it can. The unpacker expands an MX tile to Float16_b and the
// packer encodes MX from a 16-bit Dest, so every op that runs the bfloat16 SFPU text between the two works as it does
// for bfloat16. The ops below do not: they are integer-only, name a tensor format in their kernel text, or keep an
// intermediate buffer in the operand's own format.
std::optional<std::string_view> mx_unsupported_reason(UnaryOpType op_type) {
    switch (op_type) {
        case UnaryOpType::ABS_INT32:
        case UnaryOpType::BITWISE_AND:
        case UnaryOpType::BITWISE_OR:
        case UnaryOpType::BITWISE_XOR:
        case UnaryOpType::BITWISE_NOT:
        case UnaryOpType::LEFT_SHIFT:
        case UnaryOpType::RIGHT_SHIFT:
        case UnaryOpType::ZERO_POINT: return "it is an integer op";
        case UnaryOpType::TYPECAST: return "the unary chain cast is not wired for MX; use ttnn.typecast";
        case UnaryOpType::BITCAST: return "an MX tile has no per-element bit pattern to reinterpret";
        case UnaryOpType::LOGICAL_NOT_UNARY: return "its kernel is selected by tensor format and has no MX variant";
        case UnaryOpType::LOGIT:
            return "its kernel keeps an intermediate buffer in the operand format; ttnn.logit runs MX through bfloat16";
        case UnaryOpType::LGAMMA: return "it requires BFLOAT16 or FLOAT32";
        case UnaryOpType::QUICK_GELU:
        case UnaryOpType::SOFTCAP: return "it is implemented for Blackhole only";
        default: return std::nullopt;
    }
}

// MX (Quasar only) operands: TILE layout, the same MX dtype or BFLOAT16 on the other side, and only the ops
// mx_unsupported_reason admits.
void validate_mx_operands(
    const std::vector<EltwiseUnaryWithParam>& op_chain, const Tensor& input_tensor, DataType output_dtype) {
    const DataType input_dtype = input_tensor.dtype();
    if (!is_mx(input_dtype) && !is_mx(output_dtype)) {
        return;
    }
    TT_FATAL(
        input_tensor.layout() == Layout::TILE,
        "Unary: an MX operand (input {}, output {}) requires TILE layout, got {}",
        input_dtype,
        output_dtype,
        input_tensor.layout());
    TT_FATAL(
        input_dtype == output_dtype || input_dtype == DataType::BFLOAT16 || output_dtype == DataType::BFLOAT16,
        "Unary: an MX operand pairs only with the same MX dtype or BFLOAT16 (input {}, output {}); the other "
        "conversions are not validated, use ttnn.typecast",
        input_dtype,
        output_dtype);
    for (const auto& op : op_chain) {
        const auto reason = mx_unsupported_reason(op.type());
        TT_FATAL(
            !reason.has_value(),
            "Unary: {} does not support an MX operand (input {}, output {}): {}",
            op.type(),
            input_dtype,
            output_dtype,
            reason.value_or(""));
    }
    validate_mx_tile_padding(op_chain, input_tensor.logical_shape(), output_dtype);
}

}  // namespace

void validate_mx_tile_padding(
    const std::vector<EltwiseUnaryWithParam>& op_chain, const ttnn::Shape& logical_shape, DataType output_dtype) {
    if (!is_mx(output_dtype)) {
        return;
    }
    // An MX pack derives one scale per 32-element block, implicit tile padding included. An op that is inf or nan at
    // the zero padding would set the scale of every block that also holds real elements and collapse them. The
    // ttnn unary entry point (unary_impl) never gets here with padding: it evaluates the chain into BFLOAT16, zeroes
    // the padding and then packs to MX. This guards the callers that run the device op directly with an MX output.
    // Tile-aligned shapes have no padding.
    const auto rank = logical_shape.rank();
    const bool padded = (rank >= 1 && logical_shape[-1] % tt::constants::TILE_WIDTH != 0) ||
                        (rank >= 2 && logical_shape[-2] % tt::constants::TILE_HEIGHT != 0);
    if (!padded) {
        return;
    }
    for (const auto& op : op_chain) {
        TT_FATAL(
            !utils::is_non_finite_at_zero(op),
            "Unary: {} with an {} output requires a shape whose last two dims are multiples of the 32x32 tile, got "
            "{}: the op is not finite at the zero tile padding, which would corrupt the shared MX block scale. "
            "Compute in BFLOAT16 instead",
            op.type(),
            output_dtype,
            logical_shape);
    }
}

void validate_integer_input_dtype(const std::vector<EltwiseUnaryWithParam>& op_chain, DataType input_dtype) {
    if (!is_integer_dtype(input_dtype)) {
        return;
    }
    // A TYPECAST changes the dtype for the ops after it; this checker only knows the original
    // tensor dtype, so it stops there rather than reject a valid post-cast float op. The ops
    // before the cast still run on the integer input and are checked.
    for (const auto& op : op_chain) {
        if (op.type() == UnaryOpType::TYPECAST) {
            break;
        }
        TT_FATAL(
            unary_op_supports_integer_dtype(op.type(), input_dtype),
            "Unary: {} does not support integer input dtype {}",
            op.type(),
            input_dtype);
    }
}

namespace {

bool unary_op_requires_integer_dtype(UnaryOpType op_type) {
    switch (op_type) {
        case UnaryOpType::BITWISE_NOT:
        case UnaryOpType::BITWISE_AND:
        case UnaryOpType::BITWISE_OR:
        case UnaryOpType::BITWISE_XOR:
        case UnaryOpType::LEFT_SHIFT:
        case UnaryOpType::RIGHT_SHIFT: return true;
        default: return false;
    }
}

void validate_float_input_dtype(const std::vector<EltwiseUnaryWithParam>& op_chain, DataType input_dtype) {
    if (is_integer_dtype(input_dtype)) {
        return;
    }
    // The original dtype applies only to operations before the first typecast.
    for (const auto& op : op_chain) {
        if (op.type() == UnaryOpType::TYPECAST) {
            break;
        }
        TT_FATAL(
            !unary_op_requires_integer_dtype(op.type()),
            "Unary: {} requires an integer input dtype, got {}",
            op.type(),
            input_dtype);
    }
}

}  // namespace

ttsl::hash::hash_t UnaryDeviceOperation::operation_attributes_t::to_hash() const {
    // Params are embedded bit-for-bit in kernel defines, but std::hash<float> equates +0.0 and -0.0. Those the
    // compute kernel reads as runtime args are left out, so a new value reuses the program.
    auto hash = ttsl::hash::hash_objects_with_default_seed(op_chain.size());
    for (const auto& op_with_runtime_scalars : op_chain) {
        const auto op = utils::without_runtime_scalars(op_with_runtime_scalars);
        hash = ttsl::hash::hash_objects(hash, op.type(), op.base.index());
        std::visit(
            [&hash](auto params) {
                hash = ttsl::hash::hash_objects(hash, params.size());
                for (const auto param : params) {
                    hash = ttsl::hash::hash_objects(hash, std::bit_cast<std::uint32_t>(param));
                }
            },
            op.get_params());
    }
    return ttsl::hash::hash_objects(
        hash,
        output_dtype,
        memory_config,
        fp32_dest_acc_en,
        preserve_fp32_precision,
        bfp8_pack_precise,
        sub_core_grids,
        worker_grid);
}

void UnaryDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto& output_tensor = tensor_args.output_tensor;

    auto out_memory_config = args.memory_config;
    if (output_tensor.has_value()) {
        out_memory_config = output_tensor->memory_config();
    }

    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "Unary operation requires input to be on Device. Input storage type: {}",
        static_cast<int>(input_tensor.storage_type()));

    TT_FATAL(
        input_tensor.is_allocated(), "Unary: Operands need to be allocated in buffers on the device. Buffer is null.");

    // A constant fill writes the same value to every element, so it is independent of the tile shape.
    // zeros_like/full_like rely on this to clear tiny-tile outputs (e.g. sparse_matmul with 16x32 tiles).
    const bool is_fill_only = args.op_chain.size() == 1 && args.op_chain[0].type() == UnaryOpType::FILL;
    auto validate_tile_shape = [is_fill_only](const Tensor& tensor, const char* name) {
        if (is_fill_only || tensor.layout() != Layout::TILE) {
            return;
        }
        const auto tile_shape = tensor.tensor_spec().tile().get_tile_shape();
        TT_FATAL(
            tile_shape[0] == tt::constants::TILE_HEIGHT && tile_shape[1] == tt::constants::TILE_WIDTH,
            "Unary supports only {}x{} tiles, but {} has a {}x{} tile",
            tt::constants::TILE_HEIGHT,
            tt::constants::TILE_WIDTH,
            name,
            tile_shape[0],
            tile_shape[1]);
    };
    validate_tile_shape(input_tensor, "the input tensor");
    if (output_tensor.has_value()) {
        validate_tile_shape(*output_tensor, "the output tensor");
    }

    validate_integer_input_dtype(args.op_chain, input_tensor.dtype());
    validate_float_input_dtype(args.op_chain, input_tensor.dtype());
    validate_mx_operands(
        args.op_chain, input_tensor, output_tensor.has_value() ? output_tensor->dtype() : args.output_dtype);

    // The compute kernel and its scalar runtime args come from op_chain[0] alone, and dedicated kernels
    // hard-code their op and never expand SFPU_OP_CHAIN_0, while those same ops emit an empty init/func
    // into eltwise_sfpu_metal2.cpp. Either way, one of them in a longer chain is silently dropped. MAC_TSS is the
    // exception only in first position: mac_tss_kernel.cpp expands the chain after filling the DST
    // registers mac_tile reads, which eltwise_sfpu_metal2.cpp never fills. BITCAST runs on the generic kernel but
    // emits no init/func: the factory reinterprets the input CB only when it is op_chain[0], while the output
    // dtype comes from op_chain.back(), so it is only correct on its own.
    if (args.op_chain.size() > 1) {
        for (size_t i = 0; i < args.op_chain.size(); ++i) {
            const auto type = args.op_chain[i].type();
            const bool leading_mac = i == 0 && type == operations::unary::UnaryOpType::MAC_TSS;
            const bool chainable = type != operations::unary::UnaryOpType::BITCAST &&
                                   !utils::uses_dedicated_compute_kernel(type, input_tensor.dtype());
            TT_FATAL(
                leading_mac || type != operations::unary::UnaryOpType::BITCAST,
                "Unary: BITCAST cannot share a chain with other ops (chain has {} ops)",
                args.op_chain.size());
            TT_FATAL(
                leading_mac || chainable,
                "Unary: {} uses a dedicated compute kernel and must be {} in the chain (chain has {} ops)",
                type,
                type == operations::unary::UnaryOpType::MAC_TSS ? "the first op" : "the only op",
                args.op_chain.size());
        }
    }

    for (const auto& op : args.op_chain) {
        if (op.type() == operations::unary::UnaryOpType::LGAMMA) {
            TT_FATAL(
                input_tensor.dtype() == DataType::BFLOAT16 || input_tensor.dtype() == DataType::FLOAT32,
                "Unary: LGAMMA requires BFLOAT16 or FLOAT32 input, got dtype {}",
                static_cast<int>(input_tensor.dtype()));
            const DataType effective_out = output_tensor.has_value() ? output_tensor->dtype() : args.output_dtype;
            TT_FATAL(
                effective_out == DataType::BFLOAT16 || effective_out == DataType::FLOAT32,
                "Unary: LGAMMA requires BFLOAT16 or FLOAT32 output, got dtype {}",
                static_cast<int>(effective_out));
            break;
        }
    }

    // QUICK_GELU exists only as a generated kernel, which the unary program selects for a lone op on
    // BFLOAT16 input and output with FP32 DEST off; it has no kernel of its own for any other call.
    for (const auto& op : args.op_chain) {
        if (op.type() == operations::unary::UnaryOpType::QUICK_GELU) {
            const DataType effective_out = output_tensor.has_value() ? output_tensor->dtype() : args.output_dtype;
            TT_FATAL(
                utils::get_bf16_kernel_defines(
                    args.op_chain,
                    input_tensor.dtype(),
                    effective_out,
                    args.fp32_dest_acc_en,
                    input_tensor.device()->arch())
                    .has_value(),
                "Unary: QUICK_GELU runs only as the only op of its chain, on BFLOAT16 input and output with FP32 "
                "DEST off, on Blackhole (chain has {} ops, "
                "input dtype {}, output dtype {})",
                args.op_chain.size(),
                input_tensor.dtype(),
                effective_out);
        }
    }

    // No early exit: beta is per-op, so every SOFTCAP entry in the chain has to be checked.
    for (const auto& op : args.op_chain) {
        if (op.type() == operations::unary::UnaryOpType::SOFTCAP) {
            // ckernel_sfpu_softcap.h and the SfpuType registration it needs exist only
            // under hw/ckernels/blackhole. Without this the kernel reaches JIT and
            // dies on a missing header, which points nowhere useful.
            TT_FATAL(
                input_tensor.device()->arch() == tt::ARCH::BLACKHOLE,
                "Unary: SOFTCAP is implemented for Blackhole only, got arch {}",
                input_tensor.device()->arch());
            // The op always runs the Sollya polynomial tanh, whose ~2.3e-3 relative error is
            // below half a bf16 ULP but far coarser than fp32 would imply. Refuse fp32 rather
            // than hand back a wide fp32 tensor; tanh_tile is the fp32-grade path.
            TT_FATAL(
                input_tensor.dtype() == DataType::BFLOAT16 || input_tensor.dtype() == DataType::BFLOAT8_B,
                "Unary: SOFTCAP supports BFLOAT16 and BFLOAT8_B inputs, got dtype {}",
                input_tensor.dtype());
            // beta reaches the kernel as (beta, 1/beta), so zero would hand the SFPU inf and
            // return something that is not beta * tanh(x / beta).
            const auto beta = op.get_param_as<float>(0);
            TT_FATAL(beta.has_value(), "Unary: SOFTCAP requires a beta parameter");
            TT_FATAL(*beta != 0.0f, "Unary: SOFTCAP requires a non-zero beta");
        }
    }

    if (!input_tensor.is_sharded()) {
        TT_FATAL(
            input_tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Unary: Non-sharded input must be interleaved. Input memory layout: {}",
            static_cast<int>(input_tensor.memory_config().memory_layout()));
    }

    if (!out_memory_config.is_sharded()) {
        TT_FATAL(
            out_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Unary: Non-sharded output must be interleaved. Output memory layout: {}",
            static_cast<int>(out_memory_config.memory_layout()));
    }

    if (output_tensor.has_value()) {
        // The preallocated output's shape is checked inside compute_output_specs (binary_ng
        // pattern), which also covers the program-cache-hit path. Call it here so the check still
        // runs when the program cache is disabled and compute_program_hash is never reached.
        compute_output_specs(args, tensor_args);

        TT_FATAL(
            output_tensor->layout() == input_tensor.layout(),
            "Unary: Output format (tile/row-major) must match input when preallocated. Output: {}, Input: {}",
            static_cast<int>(output_tensor->layout()),
            static_cast<int>(input_tensor.layout()));
    }
}

tt::tt_metal::TensorSpec UnaryDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // Unary is elementwise, so the shape the op produces is the input's logical shape.
    const auto output_shape = tensor_args.input.logical_shape();

    if (tensor_args.output_tensor.has_value()) {
        // Check before returning the preallocated spec: taking the expected shape from the return
        // value instead would compare the preallocated tensor against itself.
        const auto preallocated_output_shape = tensor_args.output_tensor->logical_shape();
        TT_FATAL(
            preallocated_output_shape == output_shape,
            "Unary: Preallocated output shape must match computed shape. Computed: {}, Preallocated: {}",
            output_shape,
            preallocated_output_shape);
        return tensor_args.output_tensor->tensor_spec();
    }

    if (args.memory_config.is_sharded()) {
        const auto output_layout = tensor_args.input.layout();
        const auto& memory_layout = args.memory_config.memory_layout();
        const auto& buffer_type = args.memory_config.buffer_type();

        // ND_SHARDED does not carry a 2D shard_spec to reconstruct from. Reusing it is safe and the input's
        // ND distribution still describes the output.
        if (!args.memory_config.shard_spec().has_value() && args.memory_config.nd_shard_spec().has_value()) {
            return tt::tt_metal::TensorSpec(
                output_shape, TensorLayout(args.output_dtype, PageConfig(output_layout), args.memory_config));
        }

        auto shard_spec_opt = args.memory_config.shard_spec();

        if (!shard_spec_opt.has_value()) {
            const auto& padded_out_shape = tensor_args.input.padded_shape();
            if (tensor_args.input.memory_config().shard_spec().has_value()) {
                shard_spec_opt = adjust_to_shape(
                    *tensor_args.input.memory_config().shard_spec(),
                    tensor_args.input.padded_shape(),
                    padded_out_shape);
            } else {
                // typecast can pick a different output dtype (e.g. bf16→uint8); use output dtype for RM page alignment.
                const auto output_element_size_bytes = [&]() -> uint32_t {
                    switch (args.output_dtype) {
                        case DataType::BFLOAT16: return sizeof(bfloat16);
                        case DataType::FLOAT32: return sizeof(float);
                        case DataType::INT32: return sizeof(int32_t);
                        case DataType::UINT32: return sizeof(uint32_t);
                        case DataType::UINT16: return sizeof(uint16_t);
                        case DataType::FP8_E4M3: return sizeof(float8_e4m3);
                        case DataType::UINT8: return sizeof(uint8_t);
                        case DataType::INT8: return sizeof(int8_t);
                        case DataType::BFLOAT8_B:
                        case DataType::BFLOAT4_B: return sizeof(std::byte);
                        default:
                            TT_THROW(
                                "Unary: output dtype {} is not supported for a sharded output without a shard spec",
                                args.output_dtype);
                    }
                }();
                shard_spec_opt = generate_output_shard_spec(
                    tensor_args.input, padded_out_shape, memory_layout, output_element_size_bytes);
            }
        }

        return tt::tt_metal::TensorSpec(
            output_shape,
            TensorLayout(
                args.output_dtype,
                PageConfig(output_layout),
                MemoryConfig(memory_layout, buffer_type, shard_spec_opt)));
    }

    const auto output_layout = tensor_args.input.layout();
    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            args.output_dtype,
            PageConfig(output_layout),
            args.memory_config,
            output_shape,
            tensor_args.input.padded_shape()));
}

Tensor UnaryDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.output_tensor.has_value()) {
        return *tensor_args.output_tensor;
    }
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input.device());
}

ttsl::hash::hash_t UnaryDeviceOperation::compute_program_hash(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    TT_FATAL(ttnn::is_device_tensor(input_tensor), "Unary: Unexpected tensor type {}", input_tensor.storage_type());

    const auto output_spec = compute_output_specs(attributes, tensor_args);
    const auto shard_specs = get_shard_specs(
        input_tensor.tensor_spec(),
        output_spec,
        tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment());
    std::optional<uint32_t> src_shard_vol = std::nullopt;
    std::optional<uint32_t> dst_shard_vol = std::nullopt;
    if (shard_specs.has_value()) {
        const auto tile_hw = input_tensor.tensor_spec().tile().get_tile_hw();
        if (input_tensor.is_sharded()) {
            src_shard_vol = shard_specs->input_shard_spec.numel() / tile_hw;
        }
        const auto out_tile_hw = output_spec.tile().get_tile_hw();
        dst_shard_vol = shard_specs->output_shard_spec.numel() / out_tile_hw;
    }

    // On cache hit, the program is not rebuilt. The TensorParameter relaxations let shape and rank vary
    // and nothing else: the dispatched tensor_layout must be the same as the one built for the cached
    // program. Anything omitted from this key that the relaxed match compares exactly fails validation
    // with a hard TT_FATAL on the hit. The output layout needs its own term because
    // compute_output_specs can hand back a caller-supplied preallocated spec and validation only
    // compares its Layout enum against the input's.
    //
    // Hashing tensor_layout does not ignore shape. Alignment is part of tensor_layout and since
    // legacyShapeToAlignment returns {padded_h, padded_w} for an overpadded TILE tensor instead of tile
    // dims, differently padded H/W values produce different keys. Tile-aligned tensors are unaffected.
    //
    // Sharded distribution needs its own term. Since shape and shard squeeze together, one shard spec resolves
    // per shape ({64,64} over two cores: [64,64] -> [4], [64,128] -> [2,2]) and GRID_2D trims the bank list
    // from the unsqueezed shape ([64,128] and [64,192] over two and three banks). The accessor passes both as
    // compile-time args. The cache key uses the TensorSpec resolution. Reject a tensor when its buffer distribution
    // differs from that resolution. A reshaped view keeps its parent buffer's sharding_args under a new spec
    // causing this mismatch. Since the resolution is already computed for the cache key, the check adds no work
    // on cache hits. The factory repeats the check on cache misses when the hash is not computed.
    const auto distribution_key = [](const tt::tt_metal::TensorSpec& spec,
                                     const Tensor* tensor,
                                     const char* slot) -> std::optional<std::pair<Shape, std::vector<CoreCoord>>> {
        if (!spec.memory_config().is_sharded()) {
            return std::nullopt;
        }
        const auto sharding_args = spec.compute_buffer_sharding_args();
        const auto& distribution = sharding_args.buffer_distribution_spec();
        if (tensor != nullptr) {
            require_buffer_distribution_matches_spec(*tensor, distribution, slot);
        }
        if (!distribution.has_value()) {
            return std::nullopt;
        }
        return std::pair{distribution->shard_shape_in_pages(), distribution->cores()};
    };

    // The packer route replaces the SFPU chain and compiles in a threshold picked from the scalar, which the
    // attributes' hash leaves out (relu_max(x, 6) must not share a program with relu_max(x, 4)).
    const auto pack_relu_config = utils::get_pack_relu_config(
        attributes.op_chain,
        input_tensor.dtype(),
        output_spec.data_type(),
        attributes.fp32_dest_acc_en,
        shard_specs.has_value() && input_tensor.is_sharded() && output_spec.memory_config().is_sharded());

    return operation::hash_operation<UnaryDeviceOperation>(
        attributes,
        pack_relu_config,
        input_tensor.tensor_spec().tensor_layout(),
        output_spec.tensor_layout(),
        // TODO: For ROW_MAJOR, page size depends on width. Hashing padded_shape ensures
        // different widths get separate cache entries. Consider hashing only the last
        // dimension to allow cache reuse when only height differs
        input_tensor.layout() == Layout::ROW_MAJOR ? std::optional{input_tensor.padded_shape()} : std::nullopt,
        distribution_key(input_tensor.tensor_spec(), &input_tensor, "input"),
        // A preallocated output is checked against its own spec. A new output has no buffer yet; it is allocated from
        // output_spec.
        distribution_key(
            output_spec, tensor_args.output_tensor.has_value() ? &*tensor_args.output_tensor : nullptr, "output"),
        src_shard_vol,
        dst_shard_vol,
        // The DRAM read flow selects kernel defines, dataflow buffers and semaphores.
        get_dram_read_plan(attributes.op_chain, input_tensor, output_spec, attributes.worker_grid).flow);
}

bool UnaryDeviceOperation::skip_launch(
    const operation_attributes_t& /*attributes*/,
    const tensor_args_t& /*tensor_args*/,
    const tensor_return_value_t& tensor_return_value) {
    return tensor_return_value.logical_shape().volume() == 0;
}

}  // namespace ttnn::operations::unary

namespace ttnn::prim {

Tensor unary(
    const Tensor& input,
    const std::vector<ttnn::operations::unary::EltwiseUnaryWithParam>& op_chain,
    DataType output_dtype,
    const MemoryConfig& output_memory_config,
    bool fp32_dest_acc_en,
    bool preserve_fp32_precision,
    bool bfp8_pack_precise,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using OperationType = ttnn::operations::unary::UnaryDeviceOperation;

    auto mem_config_actual =
        optional_output_tensor.has_value() ? optional_output_tensor->memory_config() : (output_memory_config);

    auto worker_grid = ttnn::operations::unary::get_worker_grid(
        op_chain, input, optional_output_tensor, std::optional<MemoryConfig>(output_memory_config), sub_core_grids);

    auto operation_attributes = OperationType::operation_attributes_t{
        .op_chain = op_chain,
        .output_dtype = output_dtype,
        .memory_config = mem_config_actual,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .preserve_fp32_precision = preserve_fp32_precision,
        .bfp8_pack_precise = bfp8_pack_precise,
        .worker_grid = worker_grid,
        .sub_core_grids = sub_core_grids,
    };

    auto tensor_args = OperationType::tensor_args_t{.input = input, .output_tensor = optional_output_tensor};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

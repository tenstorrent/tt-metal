// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_ng_device_operation.hpp"
#include <bit>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/synthesize_output_shard_spec.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_dtype_policy.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"
#include "binary_ng_utils.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/eltwise/unary/device/unary_device_operation.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/core/to_layout/to_layout_op.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <cmath>
#include <cstdint>

using namespace tt::tt_metal;

namespace ttnn::operations::binary_ng {

namespace utils {
// ADD/SUB/RSUB take fast_and_approximate_mode=false to opt into the accurate SFPU kernel, whose
// only benefit is rounding the bfloat16 result to nearest even. Reject the flag when the result is
// not bfloat16 rather than silently accepting a request we cannot honour.
void validate_fast_and_approximate_mode(
    BinaryOpType binary_op_type, const std::optional<bool>& fast_and_approximate_mode, DataType output_dtype) {
    using enum BinaryOpType;
    const bool accurate_mode_requested = fast_and_approximate_mode.has_value() && !*fast_and_approximate_mode;
    if (!accurate_mode_requested) {
        return;
    }
    if (binary_op_type != ADD && binary_op_type != SUB && binary_op_type != RSUB) {
        return;
    }
    TT_FATAL(
        output_dtype == DataType::BFLOAT16,
        "fast_and_approximate_mode=false is only supported for a BFLOAT16 output on binary operation {}, got output "
        "dtype {}. The accurate path exists to round the bfloat16 result to nearest even, so it has no effect for "
        "other output dtypes; leave the flag unset (or pass true) for those.",
        binary_op_type,
        output_dtype);
}

bool is_binary_sfpu_op(BinaryOpType val, DataType a, DataType b, bool fast_and_approximate_mode = false) {
    using enum BinaryOpType;
    using enum DataType;
    // The FPU reads a float32 operand through a source register with 10 mantissa bits. When the other operand is a
    // narrower float, the SFPU keeps the float32 operand exact.
    const bool mixed_fp32 = binary::dtype_policy::is_mixed_float_pair(a, b) && (a == FLOAT32 || b == FLOAT32);
    switch (val) {
        case RSUB:
            return !fast_and_approximate_mode || mixed_fp32 ||
                   (a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16));
        case ADD:
        case SUB:
            return !fast_and_approximate_mode || mixed_fp32 ||
                   (a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16 || a == UINT8 || a == INT8));
        case LOGICAL_AND:
        case LOGICAL_OR:
        case LOGICAL_XOR: return a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16);
        case SQUARED_DIFFERENCE:
            return mixed_fp32 || (a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16));
        case MUL:
            return !fast_and_approximate_mode ||
                   (a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16 || a == UINT8 || a == INT8));
        case DIV: return !fast_and_approximate_mode || (a == FLOAT32 && b == FLOAT32) || (a == INT32 && b == INT32);
        // logaddexp and logaddexp2 are fused SFPU kernels templated on the destination
        // precision, so the 16-bit formats route to them as well as float32. Which body they
        // get is decided by fp32_dest_acc_en, and binary_ng_program_factory.cpp derives that
        // from the OUTPUT format as well as the inputs, so bfloat16 operands with an fp32
        // output take the fp32 body rather than the narrow one. Left on the composed
        // EXP/ADD/LOG route, all of them overflow exactly where the fused kernels do not.
        case LOGADDEXP:
        case LOGADDEXP2:
        // hypot is a fused SFPU kernel that scales both operands before squaring them, in fp32 whatever the
        // destination; the FPU route's squares flush below 2^-63 and overflow from 2^64.
        case HYPOT:
        // ldexp is a fused SFPU kernel templated on the destination precision too. On the FPU route EXP2 forms 2**b
        // on its own, which is 0 below b = -126 and saturated from 128 even where a * 2**b is a normal value.
        case LDEXP: return a == b && (a == FLOAT32 || a == BFLOAT16 || a == BFLOAT8_B || a == BFLOAT4_B);
        case BIAS_GELU: return (a == FLOAT32 && b == FLOAT32);
        case EQ:
        case NE:
        case GT:
        case LT:
        case GE:
        case LE:
            return mixed_fp32 || (a == b && (a == FLOAT32 || a == BFLOAT16 || a == INT32 || a == UINT16 || a == UINT32));
        case LCM:
        case GCD: return (a == INT32 && b == INT32);
        case LEFT_SHIFT:
        case RIGHT_SHIFT:
            return ((a == INT32 || a == UINT32 || a == UINT16) && (b == INT32 || b == UINT32 || b == UINT16));
        case LOGICAL_RIGHT_SHIFT: return ((a == INT32 || a == UINT32) && (b == INT32 || b == UINT32));
        case BITWISE_XOR:
        case BITWISE_OR:
        case BITWISE_AND: return a == b && (a == INT32 || a == UINT32 || a == UINT16);
        case DIV_FLOOR:
        case DIV_TRUNC:
        case REMAINDER:
        case FMOD:
        case QUANT:
        case REQUANT:
        case DEQUANT:
        case MAXIMUM:
        case MINIMUM:
        case XLOGY:
        case ATAN2:
        case NEXTAFTER:
        case POWER:
        case WHERE_TST:
        case WHERE_TTS:
        case ISCLOSE:
        // Fused SFPU kernel only: there is no FPU form, so every float dtype routes here.
        case SITU_GLU: return true;
        case SILU_GLU:
        case GEGLU_TANH: return a == b && (a == BFLOAT16 || a == BFLOAT8_B);
        default: return false;
    }
    return false;
}

ShardSpec generate_shard_spec_specless(
    const Tensor& input_tensor_a,
    const Shape& padded_out_shape,
    const TensorMemoryLayout& memory_layout,
    Layout output_layout) {
    // Zero-volume specless-sharded is absorbed by the synthesizer's layout-aware degenerate-spec return.
    return ttnn::operations::data_movement::common::synthesize_output_shard_spec(
        input_tensor_a.device()->compute_with_storage_grid_size(),
        padded_out_shape,
        memory_layout,
        {.is_tile = (output_layout == Layout::TILE),
         .orientation_hint = ShardOrientation::ROW_MAJOR,
         .caller_tag = "BinaryNg"});
}
}  // namespace utils

// A sharded operand keeps every shard on its own shard-grid core, and when the native L1 path is taken the
// factory splits the per-core work over the input's shard grid while the kernels go on the worker grid.
// A worker grid that misses any shard core leaves that shard without a kernel, so its output is never
// written (silently wrong values), and a worker grid with fewer cores than shards deadlocks the program.
// The composite eltwise path rejects exactly this configuration, so the native path must too. The output's
// shard volume is recorded only when the program factory takes that path, so an op that reads its operands
// through the TensorAccessor path is unaffected no matter what grid it is given.
void validate_sub_core_grids_contain_shard_cores(
    const BinaryNgDeviceOperation::operation_attributes_t& attributes,
    const BinaryNgDeviceOperation::tensor_args_t& tensor_args) {
    if (not attributes.sub_core_grids.has_value()) {
        return;
    }
    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto& input_tensor_b = tensor_args.input_tensor_b;

    if (!attributes.c_shard_volume.has_value()) {
        return;
    }

    const auto& worker_grid = attributes.sub_core_grids.value();

    auto check = [&worker_grid](const MemoryConfig& memory_config, const char* name) {
        if (!memory_config.is_sharded()) {
            return;
        }
        const auto& shard_spec = memory_config.shard_spec();
        TT_FATAL(shard_spec.has_value(), "Native L1 sharding requires a 2-D shard spec for {}", name);
        const auto& shard_grid = shard_spec->grid;
        TT_FATAL(
            worker_grid.contains(shard_grid),
            "sub_core_grids {} must contain all shard cores of {} ({}); a grid that misses a shard core leaves "
            "that shard without a kernel, so its output is never written",
            worker_grid.str(),
            name,
            shard_grid.str());
    };

    check(input_tensor_a.memory_config(), "the LHS operand");
    if (input_tensor_b.has_value()) {
        check(input_tensor_b->memory_config(), "the RHS operand");
    }
    if (tensor_args.output_tensor.has_value()) {
        check(tensor_args.output_tensor->memory_config(), "the output tensor");
    } else {
        check(attributes.memory_config, "the output memory config");
    }
}

CoreRangeSet get_worker_grid(
    const Tensor& input_tensor_a,
    const Tensor* input_tensor_b,
    const std::optional<Tensor>& output_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const MemoryConfig& memory_config_actual) {
    // If sub_core_grids is provided, use it directly
    if (sub_core_grids.has_value()) {
        log_debug(tt::LogOp, "Using provided sub_core_grids for worker grid {}", sub_core_grids->str());
        return sub_core_grids.value();
    }

    auto* device = input_tensor_a.device();
    // An ND_SHARDED config is_sharded() with an empty shard_spec(); its grid is in nd_shard_spec().
    auto get_sub_device_workers = [device](const MemoryConfig& config) -> std::optional<CoreRangeSet> {
        std::optional<CoreRangeSet> grid;
        if (config.shard_spec().has_value()) {
            grid = config.shard_spec()->grid;
        } else if (config.nd_shard_spec().has_value()) {
            grid = config.nd_shard_spec()->grid;
        } else {
            return std::nullopt;
        }
        for (const auto& sub_device_id : device->get_sub_device_ids()) {
            const auto& sub_device_workers = device->worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id);
            if (sub_device_workers.intersects(*grid)) {
                return sub_device_workers;
            }
        }
        return std::nullopt;
    };

    if (output_tensor.has_value() && output_tensor->is_sharded()) {
        if (auto workers = get_sub_device_workers(output_tensor->memory_config())) {
            log_debug(tt::LogOp, "Using output tensor grid for worker grid {}", workers->str());
            return *workers;
        }
    }

    if (memory_config.has_value()) {
        if (memory_config->is_sharded()) {
            if (auto workers = get_sub_device_workers(*memory_config)) {
                log_debug(tt::LogOp, "Using memory config shard grid for worker grid {}", workers->str());
                return *workers;
            }
        } else {
            log_debug(tt::LogOp, "Memory config not sharded");
        }
    } else {
        log_debug(tt::LogOp, "No memory config provided");
    }
    if (output_tensor.has_value() || memory_config.has_value()) {
        // If output tensor or memory config is provided but not sharded, use all worker cores
        log_debug(
            tt::LogOp, "Using all worker cores of the device for worker grid, output or memory config not sharded");
        return device->worker_cores(HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().front());
    }

    if (is_native_L1_sharding(
            input_tensor_a.tensor_spec(),
            input_tensor_b ? &input_tensor_b->tensor_spec() : nullptr,
            memory_config_actual)) {
        for (const Tensor* input : {&input_tensor_a, input_tensor_b}) {
            if (input && input->is_sharded()) {
                if (auto workers = get_sub_device_workers(input->memory_config())) {
                    log_debug(
                        tt::LogOp, "Native L1 sharding using input tensor grid for worker grid {}", workers->str());
                    return *workers;
                }
            }
        }
    }

    // An output config inferred from a sharded input (ND, or 2D with inputs the native path declines) is written
    // through the TensorAccessor path, so it runs on the sub-device holding the output shards, as an explicit
    // sharded memory_config does.
    if (memory_config_actual.is_sharded()) {
        if (auto workers = get_sub_device_workers(memory_config_actual)) {
            log_debug(tt::LogOp, "Using shard grid of the output memory config for worker grid {}", workers->str());
            return *workers;
        }
    }
    // use all worker cores of the device
    log_debug(tt::LogOp, "Using all worker cores of the device for worker grid");
    return device->worker_cores(HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().front());
}

SubtileBroadcastType get_subtile_broadcast_type(
    std::uint32_t a_h, std::uint32_t a_w, std::uint32_t b_h, std::uint32_t b_w) {
    if (a_h == b_h && a_w == b_w) {
        return SubtileBroadcastType::NONE;
    }
    if (a_h == 1 && a_w == 1) {
        return SubtileBroadcastType::SCALAR_A;
    }
    if (b_h == 1 && b_w == 1) {
        return SubtileBroadcastType::SCALAR_B;
    }
    if (a_h == 1 /* && a_w != 1 */ && b_w == 1 /* && b_h != 1 */) {
        return SubtileBroadcastType::ROW_A_COL_B;
    }
    if (a_w == 1 /* && a_h != 1 */ && b_h == 1 /* && b_w != 1 */) {
        return SubtileBroadcastType::ROW_B_COL_A;
    }
    if (a_h == 1) {
        return SubtileBroadcastType::ROW_A;
    }
    if (a_w == 1) {
        return SubtileBroadcastType::COL_A;
    }
    if (b_h == 1) {
        return SubtileBroadcastType::ROW_B;
    }
    if (b_w == 1) {
        return SubtileBroadcastType::COL_B;
    }

    TT_THROW("Invalid subtile broadcast type");  // codespell:ignore subtile
}

ttsl::SmallVector<unary::EltwiseUnaryWithParam> without_runtime_scalars(
    ttsl::Span<const unary::EltwiseUnaryWithParam> activations) {
    ttsl::SmallVector<unary::EltwiseUnaryWithParam> projected;
    projected.reserve(activations.size());
    for (const auto& activation : activations) {
        projected.push_back(unary::utils::without_runtime_scalars(activation));
    }
    return projected;
}

DataType BinaryNgDeviceOperation::operation_attributes_t::get_dtype() const {
    return this->dtype.value_or(this->input_dtype);
}

namespace {
// Key material for a sharded operand: the radix its TensorAccessor decomposes page ids with, baked at
// build time and never refreshed. Nullopt for interleaved operands, which keeps their shape-blind cache
// reuse. Squeezed, so shapes that share an accessor still share a cache entry.
std::optional<tt::tt_metal::Shape> sharded_tensor_shape_in_pages(const tt::tt_metal::TensorSpec& spec) {
    if (!spec.memory_config().is_sharded()) {
        return std::nullopt;
    }
    // By value: buffer_distribution_spec() returns a reference INTO this temporary, and binding it
    // directly dangles (lifetime extension does not cover it) and silently reads as empty.
    const auto sharding_args = spec.compute_buffer_sharding_args();
    const auto& distribution_spec = sharding_args.buffer_distribution_spec();
    if (!distribution_spec.has_value()) {
        return std::nullopt;
    }
    return distribution_spec->tensor_shape_in_pages();
}

// Prefers the Buffer, which is the faithful record of what the accessor was built from: set_page_size
// and set_shard_spec reset buffer_distribution_spec_ while the spec keeps it. Falls back to the spec
// when the Buffer is unreadable -- to_hash() runs before validate_on_program_cache_miss, and buffer()
// throws on host storage or a deallocated tensor -- so a sharded operand never contributes an empty
// shape to the key, which would be indistinguishable from an interleaved one and would collide.
std::optional<tt::tt_metal::Shape> sharded_tensor_shape_in_pages(const Tensor& tensor) {
    if (!tensor.memory_config().is_sharded()) {
        return std::nullopt;
    }
    if (tensor.is_allocated() && tensor.storage_type() == StorageType::DEVICE) {
        const auto& distribution_spec =
            tensor.mesh_buffer().device_local_config().sharding_args.buffer_distribution_spec();
        if (distribution_spec.has_value()) {
            return distribution_spec->tensor_shape_in_pages();
        }
    }
    return sharded_tensor_shape_in_pages(tensor.tensor_spec());
}
// A preallocated output's alignment, when it is not the default for the output's dtype, page config and memory
// config. Such an output (e.g. one tilize_with_val_padding padded past its tile) pads its shape differently from an
// output the op allocates, which compute_output_specs always gives the default alignment, so it needs its own
// program. A default alignment keys nothing, so in-place and out-of-place calls still share one.
std::optional<tt::tt_metal::Alignment> nondefault_output_alignment(const std::optional<Tensor>& output) {
    if (!output.has_value()) {
        return std::nullopt;
    }
    const auto& layout = output->tensor_spec().tensor_layout();
    const auto default_alignment =
        TensorLayout(layout.get_data_type(), layout.get_page_config(), layout.get_memory_config()).get_alignment();
    return layout.get_alignment() == default_alignment ? std::nullopt : std::optional{layout.get_alignment()};
}
}  // namespace

ttsl::hash::hash_t BinaryNgDeviceOperation::tensor_args_t::to_hash() const {
    return ttsl::hash::hash_objects_with_default_seed(
        input_tensor_a.dtype(),
        input_tensor_a.memory_config(),
        input_tensor_a.tensor_spec().tensor_layout().get_alignment(),
        input_tensor_a.tensor_spec().tile(),
        input_tensor_b.has_value() ? std::optional<DataType>{input_tensor_b->dtype()} : std::nullopt,
        input_tensor_b.has_value() ? std::optional<MemoryConfig>{input_tensor_b->memory_config()} : std::nullopt,
        input_tensor_b.has_value() ? std::optional{input_tensor_b->tensor_spec().tensor_layout().get_alignment()}
                                   : std::nullopt,
        input_tensor_b.has_value() ? std::optional{input_tensor_b->tensor_spec().tile()} : std::nullopt,
        sharded_tensor_shape_in_pages(input_tensor_a),
        input_tensor_b.has_value() ? sharded_tensor_shape_in_pages(*input_tensor_b) : std::nullopt,
        // Output dtype can change the program (fp32 DEST). Falls back to a's dtype so in-place calls still share.
        output_tensor.has_value() ? output_tensor->dtype() : input_tensor_a.dtype(),
        nondefault_output_alignment(output_tensor));
}

void BinaryNgDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto& input_tensor_b = tensor_args.input_tensor_b;
    const auto& output_tensor = tensor_args.output_tensor;

    // Validate storage type for input tensors
    TT_FATAL(
        input_tensor_a.storage_type() == StorageType::DEVICE,
        "Input tensor A must be on device, got storage type: {}",
        input_tensor_a.storage_type());

    if (input_tensor_b.has_value()) {
        TT_FATAL(
            input_tensor_b->storage_type() == StorageType::DEVICE,
            "Input tensor B must be on device, got storage type: {}",
            input_tensor_b->storage_type());
    }
    if (attributes.binary_op_type == BinaryOpType::WHERE_TST || attributes.binary_op_type == BinaryOpType::WHERE_TTS) {
        TT_FATAL(
            input_tensor_b.has_value() && attributes.scalar.has_value(), "Input tensor B and scalar value must be set");
    } else {
        TT_FATAL(
            input_tensor_b.has_value() != attributes.scalar.has_value(), "Either the tensor b or scalar should be set");
    }
    if (attributes.binary_op_type == BinaryOpType::SITU_GLU) {
        // situ_glu_tile builds on softcap and approx_recip, which only Blackhole and Quasar have.
        const auto arch = input_tensor_a.device()->arch();
        TT_FATAL(
            arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::QUASAR,
            "situ_glu: the fused SFPU kernel is Blackhole/Quasar only, got arch {}",
            arch);
        TT_FATAL(input_tensor_b.has_value(), "situ_glu: the up operand must be a tensor, not a scalar");
        TT_FATAL(
            input_tensor_a.dtype() == input_tensor_b->dtype(),
            "situ_glu: gate and up must share a dtype, got {} and {}",
            input_tensor_a.dtype(),
            input_tensor_b->dtype());
    }

    TT_FATAL(
        ttnn::operations::binary::dtype_policy::is_supported(attributes.binary_op_type, input_tensor_a.dtype()),
        "Input tensor A dtype {} is not supported for binary operation {}",
        input_tensor_a.dtype(),
        attributes.binary_op_type);

    if (input_tensor_b.has_value()) {
        const auto dtype_b = input_tensor_b->dtype();
        if (ttnn::operations::binary::utils::is_quant_op(attributes.binary_op_type)) {
            TT_FATAL(
                dtype_b == DataType::FLOAT32,
                "Scale tensor B must be float32 for binary operation {}, got {}",
                attributes.binary_op_type,
                dtype_b);
        } else {
            TT_FATAL(
                ttnn::operations::binary::dtype_policy::is_supported(attributes.binary_op_type, dtype_b),
                "Input tensor B dtype {} is not supported for binary operation {}",
                dtype_b,
                attributes.binary_op_type);
        }

        TT_FATAL(
            ttnn::operations::binary::utils::is_dtype_combination_supported(
                attributes.binary_op_type, input_tensor_a.dtype(), dtype_b),
            "Mixed dtype is not supported for binary operation {}, dtype A: {}, dtype B: {}",
            attributes.binary_op_type,
            input_tensor_a.dtype(),
            dtype_b);
    }

    const bool is_8bit_wrapping_op =
        ttnn::operations::binary::utils::is_8bit_wrapping_op(attributes.binary_op_type, input_tensor_a.dtype());
    if (is_8bit_wrapping_op) {
        TT_FATAL(
            input_tensor_a.device()->arch() != tt::ARCH::QUASAR,
            "8-bit add, subtract and multiply are not supported on Quasar");
        const auto output_dtype =
            output_tensor.has_value() ? output_tensor->dtype() : attributes.dtype.value_or(input_tensor_a.dtype());
        TT_FATAL(
            output_dtype == input_tensor_a.dtype(),
            "Output dtype {} must match the input dtype {} for 8-bit add, subtract and multiply",
            output_dtype,
            input_tensor_a.dtype());
        TT_FATAL(
            attributes.lhs_activations.empty() && attributes.rhs_activations.empty(),
            "Input activations are not supported for 8-bit add, subtract and multiply (including addalpha and "
            "subalpha)");

        std::optional<DataType> lane_dtype;
        for (const auto& activation : attributes.post_activations) {
            if (activation.type() == unary::UnaryOpType::TYPECAST) {
                const auto target_dtype = unary::utils::typecast_target_dtype(activation);
                const bool lane_is_float = lane_dtype.has_value() && tt::tt_metal::is_floating_point(*lane_dtype);
                const bool to_float = target_dtype == DataType::FLOAT32 || target_dtype == DataType::BFLOAT16;
                TT_FATAL(
                    to_float || target_dtype == (lane_is_float ? DataType::INT32 : input_tensor_a.dtype()),
                    "Post activation cast to {} is not supported for 8-bit add, subtract and multiply. A cast is "
                    "accepted only to the input dtype {}, or through FLOAT32 or BFLOAT16 and back to INT32.",
                    target_dtype.value_or(DataType::INVALID),
                    input_tensor_a.dtype());
                if (target_dtype != input_tensor_a.dtype()) {
                    const auto source_dtype = unary::utils::typecast_source_dtype(activation);
                    TT_FATAL(
                        source_dtype.has_value() &&
                            (lane_is_float
                                 ? (*source_dtype == DataType::FLOAT32 || *source_dtype == DataType::BFLOAT16)
                                 : (*source_dtype == DataType::INT32 || *source_dtype == input_tensor_a.dtype())),
                        "Post activation cast from {} is not valid here for 8-bit add, subtract and multiply. The "
                        "value is {} at this point. A cast must read {}.",
                        source_dtype.value_or(DataType::INVALID),
                        lane_is_float ? "floating-point" : "an integer",
                        lane_is_float ? std::string{"FLOAT32 or BFLOAT16"}
                                      : fmt::format("INT32 or the input dtype {}", input_tensor_a.dtype()));
                }
                lane_dtype = target_dtype;
            } else {
                TT_FATAL(
                    !lane_dtype.has_value() || !tt::tt_metal::is_floating_point(*lane_dtype),
                    "Post activation {} cannot run on a {} value of 8-bit add, subtract and multiply. Only casts are "
                    "accepted between a cast to a floating-point dtype and the cast back to an integer dtype.",
                    activation.type(),
                    lane_dtype.value_or(DataType::INT32));
                unary::validate_integer_input_dtype({activation}, DataType::INT32);
            }
        }
        TT_FATAL(
            !lane_dtype.has_value() || !tt::tt_metal::is_floating_point(*lane_dtype),
            "Post activations of 8-bit add, subtract and multiply must end in an integer dtype, but they end in {}. "
            "A cast to a floating-point dtype is accepted only when a later cast brings the value back to an integer "
            "dtype.",
            lane_dtype.value_or(DataType::INT32));
    }

    // These pairs have no conversion into a UINT8 output yet, so the packer would write DEST's raw bits.
    const auto output_dtype =
        output_tensor.has_value() ? output_tensor->dtype() : attributes.dtype.value_or(input_tensor_a.dtype());
    if (output_dtype == DataType::UINT8) {
        TT_FATAL(
            input_tensor_a.dtype() != DataType::UINT16,
            "A UINT8 output is not supported for UINT16 inputs of binary operation {}",
            attributes.binary_op_type);
        TT_FATAL(
            !(attributes.binary_op_type == BinaryOpType::DIV && input_tensor_a.dtype() == DataType::INT32 &&
              input_tensor_b.has_value() && input_tensor_b->dtype() == DataType::INT32),
            "A UINT8 output is not supported for INT32 integer division");
    }

    BinaryNgDeviceOperation::validate_on_program_cache_hit(attributes, tensor_args);

    auto validate_activations = [](const auto& activations, DataType dtype) {
        unary::validate_integer_input_dtype({activations.begin(), activations.end()}, dtype);
    };
    validate_activations(attributes.lhs_activations, input_tensor_a.dtype());
    if (input_tensor_b.has_value()) {
        validate_activations(attributes.rhs_activations, input_tensor_b->dtype());
    }
    validate_activations(
        attributes.post_activations,
        is_8bit_wrapping_op ? DataType::INT32 : attributes.dtype.value_or(input_tensor_a.dtype()));

    if (attributes.dtype.has_value() && output_tensor.has_value()) {
        TT_FATAL(
            *attributes.dtype == output_tensor->dtype(),
            "If both output dtype and output tensor provided dtype should match");
    }

    TT_FATAL(
        input_tensor_a.layout() == Layout::TILE || input_tensor_a.layout() == Layout::ROW_MAJOR,
        "First operand to eltwise binary must have TILE or ROW_MAJOR layout, got {}",
        input_tensor_a.layout());

    bool tensor_a_sharded = input_tensor_a.memory_config().is_sharded();
    if (not tensor_a_sharded) {
        TT_FATAL(
            input_tensor_a.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "LHS operand must be either sharded or interleaved");
    }

    bool output_sharded = attributes.memory_config.is_sharded();
    if (not output_sharded) {
        TT_FATAL(
            attributes.memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Output must be interleaved or sharded");
    }

    bool tensor_b_sharded = false;

    if (input_tensor_b.has_value()) {
        tensor_b_sharded = input_tensor_b->memory_config().is_sharded();
        TT_FATAL(
            input_tensor_a.device() == input_tensor_b->device(),
            "Operands to eltwise binary need to be on the same device!");
        TT_FATAL(
            input_tensor_b->layout() == Layout::TILE || input_tensor_b->layout() == Layout::ROW_MAJOR,
            "Second operand to eltwise binary must have TILE or ROW_MAJOR layout, got {}",
            input_tensor_b->layout());

        if (not tensor_b_sharded) {
            TT_FATAL(
                input_tensor_b->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "RHS operand must be either sharded or interleaved");
        }
    }
}

void BinaryNgDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    validate_sub_core_grids_contain_shard_cores(attributes, tensor_args);

    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto& input_tensor_b = tensor_args.input_tensor_b;
    const auto& output_tensor = tensor_args.output_tensor;

    bool has_shard_spec = input_tensor_a.memory_config().is_sharded() ||
                          (input_tensor_b.has_value() && input_tensor_b->memory_config().is_sharded()) ||
                          attributes.memory_config.is_sharded();

    if (output_tensor.has_value() && !has_shard_spec) {
        compute_output_specs(attributes, tensor_args);
    }

    const auto& input_shape_a = input_tensor_a.logical_shape();
    const auto& input_shape_b = input_tensor_b.has_value() ? input_tensor_b->logical_shape() : input_shape_a;

    const int rank_a = input_shape_a.rank();
    const int rank_b = input_shape_b.rank();
    const int larger_rank = std::max(rank_a, rank_b);

    for (int i = -1; i >= -larger_rank; --i) {
        auto a_dim = (i >= -rank_a) ? input_shape_a[i] : 1;
        auto b_dim = (i >= -rank_b) ? input_shape_b[i] : 1;
        TT_FATAL(
            a_dim == b_dim || a_dim == 1 || b_dim == 1,
            "Broadcasting rule violation at dimension index {} (output rank {}), dim a: {}, dim b: {}",
            i,
            larger_rank,
            a_dim,
            b_dim);

        if (i <= -7) {
            TT_FATAL(
                a_dim == b_dim,
                "Broadcasting rule violation for rank >= 7 at dimension index {} (output rank {}). "
                "Broadcast is supported up to rank 6. dim a: {}, dim b: {}",
                i,
                larger_rank,
                a_dim,
                b_dim);
        }
    }
    if (attributes.binary_op_type == BinaryOpType::ISCLOSE) {
        TT_FATAL(
            std::isfinite(attributes.rtol) && attributes.rtol >= 0.0f,
            "isclose: rtol must be a finite, non-negative value, got {}",
            attributes.rtol);
        TT_FATAL(
            std::isfinite(attributes.atol) && attributes.atol >= 0.0f,
            "isclose: atol must be a finite, non-negative value, got {}",
            attributes.atol);
    }

    // Circular buffers and the subtile fill helpers are sized for a 32x32 tile. codespell:ignore subtile
    // Checked here because the program hash does not include the preallocated output's tile.
    auto validate_tile_shape = [](const Tensor& tensor, const char* name) {
        if (tensor.layout() != Layout::TILE) {
            return;
        }
        const auto tile_shape = tensor.tensor_spec().tile().get_tile_shape();
        TT_FATAL(
            tile_shape[0] == tt::constants::TILE_HEIGHT && tile_shape[1] == tt::constants::TILE_WIDTH,
            "Eltwise binary supports only {}x{} tiles, but {} has a {}x{} tile",
            tt::constants::TILE_HEIGHT,
            tt::constants::TILE_WIDTH,
            name,
            tile_shape[0],
            tile_shape[1]);
    };
    validate_tile_shape(input_tensor_a, "input tensor A");
    if (input_tensor_b.has_value()) {
        validate_tile_shape(*input_tensor_b, "input tensor B");
    }
    if (output_tensor.has_value()) {
        validate_tile_shape(*output_tensor, "the output tensor");
    }
}

BinaryNgDeviceOperation::spec_return_value_t BinaryNgDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& output_tensor = tensor_args.output_tensor;

    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto input_shape_a = input_tensor_a.logical_shape();
    const auto& tensor_b = tensor_args.input_tensor_b;
    const auto input_shape_b = tensor_b.has_value() ? tensor_b->logical_shape() : ttnn::Shape{};

    auto output_dtype = attributes.get_dtype();

    // Integer division results in FP32 outputs.
    if (attributes.binary_op_type == BinaryOpType::DIV && input_tensor_a.dtype() == DataType::INT32) {
        if (!tensor_b.has_value() || tensor_b->dtype() == DataType::INT32) {
            output_dtype = DataType::FLOAT32;
        }
    }

    auto output_shape = compute_broadcasted_output(input_shape_a, input_shape_b);

    if (output_tensor.has_value()) {
        auto shapes_equal = [=](const auto& shape_a, const auto& shape_b) {
            const auto smaller_rank = std::min(shape_a.rank(), shape_b.rank());
            for (int i = 0; i < smaller_rank; ++i) {
                auto dim = -1 - i;
                if (shape_a[dim] != shape_b[dim]) {
                    return false;
                }
            }
            const auto& larger_shape = shape_a.rank() > shape_b.rank() ? shape_a : shape_b;
            for (int i = smaller_rank; i < larger_shape.rank(); ++i) {
                auto dim = -1 - i;
                if (larger_shape[dim] != 1) {
                    return false;
                }
            }
            return true;
        };
        auto shape = output_tensor.value().logical_shape();
        TT_FATAL(
            shapes_equal(shape, output_shape),
            "Shape of Output tensor {} provided does not match the broadcasted output shape {}",
            shape,
            output_shape);
        return output_tensor->tensor_spec();
    }

    if (attributes.memory_config.is_sharded() && !attributes.memory_config.shard_spec().has_value() &&
        attributes.memory_config.nd_shard_spec().has_value()) {
        return tt::tt_metal::TensorSpec(
            output_shape, TensorLayout(output_dtype, PageConfig(attributes.output_layout), attributes.memory_config));
    }

    if (attributes.memory_config.is_sharded()) {
        const auto& memory_layout = attributes.memory_config.memory_layout();
        const auto& buffer_type = attributes.memory_config.buffer_type();
        auto shard_spec_opt = attributes.memory_config.shard_spec();

        // If no shard spec is provided, inherit from input tensor
        if (!shard_spec_opt.has_value()) {
            const auto& padded_out_shape =
                input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(output_shape);
            if (input_tensor_a.is_sharded()) {
                // Adjust shard spec from input A to match output shape
                const auto& padded_a_shape = input_tensor_a.padded_shape();

                shard_spec_opt = ttnn::operations::binary_ng::adjust_to_shape(
                    *input_tensor_a.memory_config().shard_spec(), padded_a_shape, padded_out_shape);
            } else if (tensor_b.has_value() && tensor_b->is_sharded()) {
                // Adjust shard spec from input B to match output shape
                const auto& padded_b_shape = tensor_b->padded_shape();
                shard_spec_opt = ttnn::operations::binary_ng::adjust_to_shape(
                    *tensor_b->memory_config().shard_spec(), padded_b_shape, padded_out_shape);
            } else {
                shard_spec_opt = utils::generate_shard_spec_specless(
                    input_tensor_a, padded_out_shape, memory_layout, attributes.output_layout);
            }
        }

        return tt::tt_metal::TensorSpec(
            output_shape,
            TensorLayout(
                output_dtype,
                PageConfig(attributes.output_layout),
                MemoryConfig(memory_layout, buffer_type, shard_spec_opt)));
    }

    // If not sharded, use the memory config from input a that is interleaved
    return tt::tt_metal::TensorSpec(
        output_shape, TensorLayout(output_dtype, PageConfig(attributes.output_layout), attributes.memory_config));
}

BinaryNgDeviceOperation::tensor_return_value_t BinaryNgDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& output_tensor = tensor_args.output_tensor;
    if (output_tensor.has_value()) {
        return output_tensor.value();
    }

    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor_a.device());
}

bool BinaryNgDeviceOperation::skip_launch(
    const operation_attributes_t& /*attributes*/,
    const tensor_args_t& /*tensor_args*/,
    const tensor_return_value_t& tensor_return_value) {
    return tensor_return_value.logical_shape().volume() == 0;
}

}  // namespace ttnn::operations::binary_ng

namespace ttnn::prim {

namespace {

bool is_2d_l1_sharded(const MemoryConfig& config) {
    return config.buffer_type() == BufferType::L1 && config.is_sharded() && config.shard_spec().has_value();
}

// Reading one L1 shard layout and writing another in the same kernel returns a permuted or non-finite
// result (#58467). The native path only aliases when the layouts match. A mismatch moves the sharded
// inputs to interleaved DRAM so the requested output layout is written directly. Native sharding is
// also declined for other reasons, such as an uneven shard whose layout still matches the output;
// those stay on the TensorAccessor path. Copying them would compile an extra program the caller did
// not ask for.
Tensor unshard_incompatible_l1_input(const Tensor& input, const MemoryConfig& output, bool native_path) {
    if (native_path || !is_2d_l1_sharded(output) || !is_2d_l1_sharded(input.memory_config()) ||
        ttnn::operations::binary_ng::sharded_layout_matches(input.memory_config(), output)) {
        return input;
    }
    return ttnn::to_memory_config(input, MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
}

bool needs_rm_interleaved_detour(
    const Tensor& a,
    const Tensor* b,
    const MemoryConfig& mem_config,
    const ttnn::Shape& output_shape,
    DataType output_dtype,
    const std::optional<Tensor>& output_tensor) {
    if (a.layout() != Layout::ROW_MAJOR || (b != nullptr && b->layout() != Layout::ROW_MAJOR) ||
        !operations::binary_ng::any_memory_config_sharded(
            {&a.memory_config(), b != nullptr ? &b->memory_config() : nullptr, &mem_config})) {
        return false;
    }
    const auto b_spec = b != nullptr ? std::optional<TensorSpec>(b->tensor_spec()) : std::nullopt;
    if (operations::binary_ng::is_native_L1_sharding(a.tensor_spec(), b_spec, mem_config)) {
        return false;
    }
    // Detour only helps when a sharded operand or a sub-row-paged output can be moved; an unaligned
    // full-row case with interleaved operands would re-enter here, so leave it to the direct path.
    const bool output_pages_by_row =
        !mem_config.is_sharded() || mem_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
    const bool any_operand_sharded =
        a.memory_config().is_sharded() || (b != nullptr && b->memory_config().is_sharded());
    if (output_pages_by_row && !any_operand_sharded) {
        return false;
    }
    const auto c_spec =
        output_tensor.has_value()
            ? output_tensor->tensor_spec()
            : TensorSpec(output_shape, TensorLayout(output_dtype, PageConfig(Layout::ROW_MAJOR), mem_config));
    const auto split =
        operations::binary_ng::get_rm_row_split(a.tensor_spec(), b_spec.has_value() ? &*b_spec : nullptr, c_spec);
    return split.units_per_row > 1 && !split.supported;
}

Tensor to_interleaved(const Tensor& t) {
    return t.is_sharded() ? ttnn::to_memory_config(
                                t, MemoryConfig(TensorMemoryLayout::INTERLEAVED, t.memory_config().buffer_type()))
                          : t;
}

bool pages_by_row(const MemoryConfig& mem_config) {
    return !mem_config.is_sharded() || mem_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
}

Tensor reshard_into(
    const Tensor& interleaved, const MemoryConfig& mem_config, const std::optional<Tensor>& output_tensor) {
    if (output_tensor.has_value()) {
        return ttnn::interleaved_to_sharded(interleaved, mem_config, std::nullopt, std::nullopt, output_tensor);
    }
    return ttnn::to_memory_config(interleaved, mem_config);
}
}  // namespace

ttnn::operations::binary_ng::BinaryNgDeviceOperation::tensor_return_value_t binary_ng(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    ttnn::operations::binary_ng::BinaryOpType binary_op_type,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<bool>& fast_and_approximate_mode,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    std::optional<ttnn::operations::unary::ScalarVariant> scalar_value,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    float rtol,
    float atol,
    bool equal_nan) {
    using OperationType = ttnn::operations::binary_ng::BinaryNgDeviceOperation;

    // Validate storage type for input tensors
    TT_FATAL(
        input_tensor_a.storage_type() == StorageType::DEVICE,
        "Input tensor A must be on device, got storage type: {}",
        input_tensor_a.storage_type());

    TT_FATAL(
        input_tensor_b.storage_type() == StorageType::DEVICE,
        "Input tensor B must be on device, got storage type: {}",
        input_tensor_b.storage_type());

    // Valid input is allocated
    TT_FATAL(input_tensor_a.is_allocated(), "Input Tensor A is not allocated");
    TT_FATAL(input_tensor_b.is_allocated(), "Input Tensor B is not allocated");

    // Resolve sub_device_id to sub_core_grids if provided (after device validation)
    auto resolved_sub_core_grids = sub_core_grids;
    if (sub_device_id.has_value()) {
        TT_FATAL(!sub_core_grids.has_value(), "Cannot specify both sub_core_grids and sub_device_id");
        auto* device = input_tensor_a.device();
        resolved_sub_core_grids =
            device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id.value());
    }

    // A ROW_MAJOR/TILE pair takes the tile path, whose readers treat the row-major buffer as tiles.
    // Tile both, as ttnn::detail::invoke_binary_ng_impl does for the public ops.
    if (input_tensor_a.layout() != input_tensor_b.layout()) {
        const auto tiled = [&](const Tensor& t) {
            if (t.layout() == Layout::TILE) {
                return t;
            }
            return ttnn::to_layout(
                t, Layout::TILE, std::nullopt, std::nullopt, t.is_sharded() ? std::nullopt : resolved_sub_core_grids);
        };
        return binary_ng(
            tiled(input_tensor_a),
            tiled(input_tensor_b),
            binary_op_type,
            output_dtype,
            memory_config,
            output_tensor,
            fast_and_approximate_mode,
            lhs_activations,
            rhs_activations,
            post_activations,
            scalar_value,
            sub_core_grids,
            sub_device_id,
            rtol,
            atol,
            equal_nan);
    }

    auto subtile_broadcast_type = ttnn::operations::binary_ng::get_subtile_broadcast_type(
        input_tensor_a.logical_shape()[-2],
        input_tensor_a.logical_shape()[-1],
        input_tensor_b.logical_shape()[-2],
        input_tensor_b.logical_shape()[-1]);

    DataType dtype_a = input_tensor_a.dtype();
    DataType dtype_b = input_tensor_b.dtype();
    ttnn::operations::binary_ng::utils::validate_fast_and_approximate_mode(
        binary_op_type,
        fast_and_approximate_mode,
        output_tensor ? output_tensor->dtype() : output_dtype.value_or(dtype_a));
    bool is_sfpu_op = (ttnn::operations::binary_ng::utils::is_binary_sfpu_op(
        binary_op_type, dtype_a, dtype_b, fast_and_approximate_mode.value_or(false)));
    bool is_quant_op = ttnn::operations::binary::utils::is_quant_op(binary_op_type);
    bool is_where_op =
        (binary_op_type == ttnn::operations::binary_ng::BinaryOpType::WHERE_TTS ||
         binary_op_type == ttnn::operations::binary_ng::BinaryOpType::WHERE_TST);

    auto output_layout = output_tensor ? output_tensor->layout() : Layout::TILE;
    if (!output_tensor.has_value() && input_tensor_a.layout() == Layout::ROW_MAJOR &&
        input_tensor_b.layout() == Layout::ROW_MAJOR) {
        output_layout = Layout::ROW_MAJOR;
    }

    MemoryConfig mem_config_actual = input_tensor_a.memory_config();
    if (input_tensor_a.is_sharded()) {
        mem_config_actual =
            operations::binary_ng::compute_mem_config_actual(input_tensor_a, input_tensor_b.logical_shape());
    }
    // A preallocated output buffer's config describes where the writer stores and it takes precedence over any
    // memory_config
    if (output_tensor.has_value()) {
        mem_config_actual = output_tensor->memory_config();
        log_debug(tt::LogOp, "BinaryNgDeviceOperation: Using memory config from output tensor since it is provided");
    } else if (!memory_config.has_value()) {
        if (input_tensor_b.memory_config().is_sharded()) {
            // if a is interleaved but in L1 (not DRAM), still use a's memory config
            if (!input_tensor_a.memory_config().is_sharded()) {
                if (input_tensor_a.memory_config().buffer_type() == BufferType::DRAM) {
                    mem_config_actual = operations::binary_ng::compute_mem_config_actual(
                        input_tensor_b, input_tensor_a.logical_shape());
                    log_debug(
                        tt::LogOp,
                        "BinaryNgDeviceOperation: Using memory config from input tensor B since it is sharded");
                }
            } else if (
                input_tensor_a.shard_spec().has_value() && input_tensor_b.shard_spec().has_value() &&
                input_tensor_b.shard_spec()->num_cores() > input_tensor_a.shard_spec()->num_cores()) {
                mem_config_actual =
                    operations::binary_ng::compute_mem_config_actual(input_tensor_b, input_tensor_a.logical_shape());
                log_debug(
                    tt::LogOp,
                    "BinaryNgDeviceOperation: Using memory config from input tensor B since it has a larger shard "
                    "grid");
            }
        }
    } else {
        mem_config_actual = *memory_config;
        // If the provided memory config is sharded but doesn't have a shard spec, inherit from input.
        // An ND_SHARDED config has no 2D shard spec either, but already carries its own geometry.
        if (mem_config_actual.is_sharded() && !mem_config_actual.shard_spec().has_value() &&
            !mem_config_actual.nd_shard_spec().has_value()) {
            if (input_tensor_a.is_sharded()) {
                mem_config_actual =
                    operations::binary_ng::compute_mem_config_actual(input_tensor_a, input_tensor_b.logical_shape());
                log_debug(tt::LogOp, "BinaryNgDeviceOperation: Inheriting shard spec from input tensor A");
            } else if (input_tensor_b.is_sharded()) {
                mem_config_actual =
                    operations::binary_ng::compute_mem_config_actual(input_tensor_b, input_tensor_a.logical_shape());
                log_debug(tt::LogOp, "BinaryNgDeviceOperation: Inheriting shard spec from input tensor B");
            } else {
                auto memory_layout = mem_config_actual.memory_layout();
                auto output_shape = operations::binary_ng::compute_broadcasted_output(
                    input_tensor_a.logical_shape(), input_tensor_b.logical_shape());
                const auto& padded_out_shape =
                    input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(output_shape);
                mem_config_actual = MemoryConfig(
                    memory_layout,
                    mem_config_actual.buffer_type(),
                    operations::binary_ng::utils::generate_shard_spec_specless(
                        input_tensor_a, padded_out_shape, memory_layout, output_layout));
            }
        } else {
            log_debug(tt::LogOp, "BinaryNgDeviceOperation: Using provided memory config from function argument");
        }
    }

    if (needs_rm_interleaved_detour(
            input_tensor_a,
            &input_tensor_b,
            mem_config_actual,
            operations::binary_ng::compute_broadcasted_output(
                input_tensor_a.logical_shape(), input_tensor_b.logical_shape()),
            output_tensor.has_value() ? output_tensor->dtype() : output_dtype.value_or(input_tensor_a.dtype()),
            output_tensor)) {
        const bool direct = pages_by_row(mem_config_actual);
        auto interleaved = binary_ng(
            to_interleaved(input_tensor_a),
            to_interleaved(input_tensor_b),
            binary_op_type,
            output_dtype,
            direct ? mem_config_actual : MemoryConfig(TensorMemoryLayout::INTERLEAVED, mem_config_actual.buffer_type()),
            direct ? output_tensor : std::nullopt,
            fast_and_approximate_mode,
            lhs_activations,
            rhs_activations,
            post_activations,
            scalar_value,
            sub_core_grids,
            sub_device_id,
            rtol,
            atol,
            equal_nan);
        return direct ? interleaved : reshard_into(interleaved, mem_config_actual, output_tensor);
    }

    const bool native_l1_sharding = ttnn::operations::binary_ng::is_native_L1_sharding(
        input_tensor_a.tensor_spec(), &input_tensor_b.tensor_spec(), mem_config_actual);
    Tensor tensor_a = unshard_incompatible_l1_input(input_tensor_a, mem_config_actual, native_l1_sharding);
    Tensor tensor_b = unshard_incompatible_l1_input(input_tensor_b, mem_config_actual, native_l1_sharding);

    auto operation_attributes = OperationType::operation_attributes_t{
        binary_op_type,
        {lhs_activations.begin(), lhs_activations.end()},
        {rhs_activations.begin(), rhs_activations.end()},
        {post_activations.begin(), post_activations.end()},
        scalar_value,
        mem_config_actual,
        is_where_op ? dtype_b : dtype_a,  // TODO: For mixed dtypes we need to set this value to the appropriate
                                          // dtype depending on which LLK is meant to be used.
        output_dtype,
        ttnn::operations::binary_ng::get_worker_grid(
            tensor_a, &tensor_b, output_tensor, memory_config, resolved_sub_core_grids, mem_config_actual),
        std::nullopt,
        resolved_sub_core_grids,
        sub_device_id,
        subtile_broadcast_type,
        /*scalar_is_lhs=*/false,
        is_sfpu_op,
        is_quant_op,
        is_where_op,
        rtol,
        atol,
        equal_nan,
        tensor_a.layout(),
        tensor_b.layout(),
        output_layout,
        std::nullopt,
        std::nullopt,
        std::nullopt};

    if (binary_op_type == ttnn::operations::binary_ng::BinaryOpType::BIAS_GELU) {
        operation_attributes.op_params =
            ttnn::operations::binary::BiasGeluParams{.fast_and_approximate = fast_and_approximate_mode.value_or(false)};
    }

    auto tensor_args = OperationType::tensor_args_t{tensor_a, tensor_b, output_tensor};
    // With nothing sharded, get_shard_volumes() and the output's shape in pages are both nullopt, so the
    // attributes stay as initialized. A preallocated output needs no entry of its own: its memory config
    // takes precedence, so mem_config_actual is alreadythat config whenever one was supplied and
    // compute_output_specs returns its spec verbatim.
    if (operations::binary_ng::any_memory_config_sharded(
            {&tensor_a.memory_config(), &tensor_b.memory_config(), &mem_config_actual})) {
        const auto output_spec = OperationType::compute_output_specs(operation_attributes, tensor_args);
        const auto shard_volumes =
            ttnn::operations::binary_ng::get_shard_volumes(tensor_a.tensor_spec(), tensor_b.tensor_spec(), output_spec);
        if (shard_volumes.has_value()) {
            operation_attributes.a_shard_volume = shard_volumes->a_shard_volume;
            operation_attributes.b_shard_volume = shard_volumes->b_shard_volume;
            operation_attributes.c_shard_volume = shard_volumes->c_shard_volume;
        } else {
            // Accessor regime: the output is reached through the writer's TensorAccessor, so its shape in
            // pages must enter the key -- attributes.memory_config carries the shard spec but not the shape.
            operation_attributes.c_tensor_shape_in_pages =
                output_tensor.has_value() ? operations::binary_ng::sharded_tensor_shape_in_pages(*output_tensor)
                                          : operations::binary_ng::sharded_tensor_shape_in_pages(output_spec);
        }
    }
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

ttnn::operations::binary_ng::BinaryNgDeviceOperation::tensor_return_value_t binary_ng(
    const Tensor& input_tensor_a,
    ttnn::operations::unary::ScalarVariant scalar,
    ttnn::operations::binary_ng::BinaryOpType binary_op_type,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<bool>& fast_and_approximate_mode,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    std::optional<ttnn::operations::unary::ScalarVariant> /*scalar_value*/,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    bool scalar_is_lhs) {
    using OperationType = ttnn::operations::binary_ng::BinaryNgDeviceOperation;

    // Validate storage type
    TT_FATAL(
        input_tensor_a.storage_type() == StorageType::DEVICE,
        "Input tensor A must be on device, got storage type: {}",
        input_tensor_a.storage_type());

    // Valid input is allocated
    TT_FATAL(input_tensor_a.is_allocated(), "Input Tensor is not allocated");

    // Resolve sub_device_id to sub_core_grids if provided (after device validation)
    auto resolved_sub_core_grids = sub_core_grids;
    if (sub_device_id.has_value()) {
        TT_FATAL(!sub_core_grids.has_value(), "Cannot specify both sub_core_grids and sub_device_id");
        auto* device = input_tensor_a.device();
        resolved_sub_core_grids =
            device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id.value());
    }

    DataType dtype_a = input_tensor_a.dtype();
    ttnn::operations::binary_ng::utils::validate_fast_and_approximate_mode(
        binary_op_type,
        fast_and_approximate_mode,
        output_tensor ? output_tensor->dtype() : output_dtype.value_or(dtype_a));
    bool is_sfpu_op = (ttnn::operations::binary_ng::utils::is_binary_sfpu_op(
        binary_op_type, dtype_a, dtype_a, fast_and_approximate_mode.value_or(false)));
    bool is_quant_op = ttnn::operations::binary::utils::is_quant_op(binary_op_type);
    // A preallocated output's own config takes precedence over any memory_config passed alongside it
    MemoryConfig mem_config_actual = output_tensor.has_value() ? output_tensor->memory_config()
                                                               : memory_config.value_or(input_tensor_a.memory_config());
    const bool native_l1_sharding =
        ttnn::operations::binary_ng::is_native_L1_sharding(input_tensor_a.tensor_spec(), nullptr, mem_config_actual);
    Tensor tensor_a = unshard_incompatible_l1_input(input_tensor_a, mem_config_actual, native_l1_sharding);

    auto output_layout = output_tensor ? output_tensor->layout() : Layout::TILE;
    if (!output_tensor.has_value() && input_tensor_a.layout() == Layout::ROW_MAJOR) {
        output_layout = Layout::ROW_MAJOR;
    }

    if (input_tensor_a.layout() == Layout::ROW_MAJOR) {
        auto sharded_mem_config = mem_config_actual;
        if (mem_config_actual.is_sharded() && !mem_config_actual.shard_spec().has_value() &&
            !mem_config_actual.nd_shard_spec().has_value()) {
            sharded_mem_config = MemoryConfig(
                mem_config_actual.memory_layout(),
                mem_config_actual.buffer_type(),
                operations::binary_ng::utils::generate_shard_spec_specless(
                    input_tensor_a, input_tensor_a.padded_shape(), mem_config_actual.memory_layout(), output_layout));
        }
        if (needs_rm_interleaved_detour(
                input_tensor_a,
                nullptr,
                sharded_mem_config,
                input_tensor_a.logical_shape(),
                output_tensor.has_value() ? output_tensor->dtype() : output_dtype.value_or(dtype_a),
                output_tensor)) {
            const bool direct = pages_by_row(sharded_mem_config);
            auto interleaved = binary_ng(
                to_interleaved(input_tensor_a),
                scalar,
                binary_op_type,
                output_dtype,
                direct ? mem_config_actual
                       : MemoryConfig(TensorMemoryLayout::INTERLEAVED, mem_config_actual.buffer_type()),
                direct ? output_tensor : std::nullopt,
                fast_and_approximate_mode,
                lhs_activations,
                rhs_activations,
                post_activations,
                std::nullopt,
                sub_core_grids,
                sub_device_id,
                scalar_is_lhs);
            return direct ? interleaved : reshard_into(interleaved, sharded_mem_config, output_tensor);
        }
    }

    auto operation_attributes = OperationType::operation_attributes_t{
        binary_op_type,
        {lhs_activations.begin(), lhs_activations.end()},
        {rhs_activations.begin(), rhs_activations.end()},
        {post_activations.begin(), post_activations.end()},
        scalar,
        mem_config_actual,
        input_tensor_a.dtype(),
        output_dtype,
        ttnn::operations::binary_ng::get_worker_grid(
            tensor_a, nullptr, output_tensor, memory_config, resolved_sub_core_grids, mem_config_actual),
        std::nullopt,
        resolved_sub_core_grids,
        sub_device_id,
        ttnn::operations::binary_ng::SubtileBroadcastType::NONE,
        scalar_is_lhs,
        is_sfpu_op,
        is_quant_op,
        false,
        /*rtol=*/0.0f,
        /*atol=*/0.0f,
        /*equal_nan=*/false,
        tensor_a.layout(),
        Layout::INVALID,
        output_layout,
        std::nullopt,
        std::nullopt,
        std::nullopt};

    if (binary_op_type == ttnn::operations::binary_ng::BinaryOpType::BIAS_GELU) {
        operation_attributes.op_params =
            ttnn::operations::binary::BiasGeluParams{.fast_and_approximate = fast_and_approximate_mode.value_or(false)};
    }
    if (binary_op_type == ttnn::operations::binary_ng::BinaryOpType::LDEXP) {
        const float value = std::visit([](auto v) { return static_cast<float>(v); }, scalar);
        // A FLOAT32 input takes a FLOAT32 exponent tile either way, so only other inputs depend on the flag. The flag
        // puts a bfloat16 a in a 32-bit DST, whose copy changes values below about 2^-115 until #69727 (#68872): with
        // such an exponent, ldexp of a bfloat16 that small is off by up to 50%.
        operation_attributes.ldexp_fp32_exponent =
            dtype_a != DataType::FLOAT32 && (!std::isfinite(value) || (std::bit_cast<uint32_t>(value) & 0xFFFFu) != 0);
    }

    auto tensor_args = OperationType::tensor_args_t{tensor_a, std::nullopt, output_tensor};
    // Same predicate as the tensor-tensor overload. A preallocated output needs no entry of its own: its
    // memory config takes precedence, so mem_config_actual is already that config whenever one was supplied
    // and compute_output_specs returns its spec verbatim.
    if (operations::binary_ng::any_memory_config_sharded({&tensor_a.memory_config(), &mem_config_actual})) {
        const auto output_spec = OperationType::compute_output_specs(operation_attributes, tensor_args);
        const auto shard_volumes =
            ttnn::operations::binary_ng::get_shard_volumes(tensor_a.tensor_spec(), std::nullopt, output_spec);
        if (shard_volumes.has_value()) {
            // Redundant with the input's shape in pages above (evenness and page count move together),
            // but kept so the two overloads stay symmetric.
            operation_attributes.a_shard_volume = shard_volumes->a_shard_volume;
            operation_attributes.b_shard_volume = shard_volumes->b_shard_volume;
            operation_attributes.c_shard_volume = shard_volumes->c_shard_volume;
        } else {
            // Accessor regime: see the tensor-tensor overload above.
            operation_attributes.c_tensor_shape_in_pages =
                output_tensor.has_value() ? operations::binary_ng::sharded_tensor_shape_in_pages(*output_tensor)
                                          : operations::binary_ng::sharded_tensor_shape_in_pages(output_spec);
        }
    }
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "binary_ng_device_operation.hpp"
// device.hpp is needed for IDevice::arch() in matches_quasar_native_slice. Do NOT rely on it arriving
// transitively: this target is a unity build, so a missing include here compiles clean in build_Release
// and only breaks with TT_UNITY_BUILDS=OFF.
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/common/synthesize_output_shard_spec.hpp"
#include "binary_ng_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <enchantum/enchantum.hpp>
#include <algorithm>
#include <cmath>

using namespace tt::tt_metal;

namespace ttnn::operations::experimental::quasar::binary_ng {

namespace utils {
bool is_fp32_bf16_pair(DataType a, DataType b) {
    return (a == DataType::FLOAT32 && b == DataType::BFLOAT16) || (a == DataType::BFLOAT16 && b == DataType::FLOAT32);
}

bool is_binary_sfpu_op(BinaryOpType val, DataType a, DataType b, bool fast_and_approximate_mode = false) {
    using enum BinaryOpType;
    using enum DataType;
    // The SFPU kernel keeps the float32 operand of a float32/bfloat16 pair at full precision in Dest.
    if (is_fp32_bf16_pair(a, b) && (val == ADD || val == SUB || val == MUL || val == DIV)) {
        return true;
    }
    switch (val) {
        case ADD:
        case SUB:
        case LOGICAL_AND:
        case LOGICAL_OR:
        case LOGICAL_XOR:
        case SQUARED_DIFFERENCE:
        case RSUB: return a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16);
        case MUL:
            return !fast_and_approximate_mode || (a == b && (a == FLOAT32 || a == INT32 || a == UINT32 || a == UINT16));
        case DIV: return !fast_and_approximate_mode || (a == FLOAT32 && b == FLOAT32) || (a == INT32 && b == INT32);
        case LOGADDEXP:
        case LOGADDEXP2:
        case LDEXP:
        case BIAS_GELU:
        case HYPOT: return (a == FLOAT32 && b == FLOAT32);
        case EQ:
        case NE:
        case GT:
        case LT:
        case GE:
        case LE: return a == b && (a == FLOAT32 || a == BFLOAT16 || a == INT32 || a == UINT16 || a == UINT32);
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
        case POWER:
        case WHERE_TST:
        case WHERE_TTS:
        case ISCLOSE: return true;
        default: return false;
    }
    return false;
}

bool is_quant_op(const BinaryOpType val) {
    return (val == BinaryOpType::QUANT) || (val == BinaryOpType::DEQUANT) || (val == BinaryOpType::REQUANT);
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
         .caller_tag = "QuasarBinaryNg"});
}
}  // namespace utils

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
            input_tensor_b ? std::optional<tt::tt_metal::TensorSpec>{input_tensor_b->tensor_spec()} : std::nullopt,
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

SubtileBroadcastType get_subtile_broadcast_type(uint32_t a_h, uint32_t a_w, uint32_t b_h, uint32_t b_w) {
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

    TT_THROW("Invalid subtile broadcast type");
}

DataType BinaryNgDeviceOperation::operation_attributes_t::get_dtype() const {
    return this->dtype.value_or(this->input_dtype);
}

void BinaryNgDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // We don't support sharding for now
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

    BinaryNgDeviceOperation::validate_on_program_cache_hit(attributes, tensor_args);

    if (attributes.dtype.has_value() && output_tensor.has_value()) {
        TT_FATAL(
            *attributes.dtype == output_tensor->dtype(),
            "If both output dtype and output tensor provided dtype should match");
    }

    // MX is unpacked to and packed from Float16_b, so pairing it with an integer dtype needs a numeric cast on top,
    // and no factory wires one: MX -> Int32 packs Float16_b bits as Int32, and other pairs fail deep in the stack.
    {
        const DataType a_dtype = input_tensor_a.dtype();
        const std::optional<DataType> b_dtype =
            input_tensor_b.has_value() ? std::optional<DataType>(input_tensor_b->dtype()) : std::nullopt;
        const DataType output_dtype = output_tensor.has_value() ? output_tensor->dtype() : attributes.get_dtype();
        const bool has_mx = is_mx(a_dtype) || (b_dtype.has_value() && is_mx(*b_dtype)) || is_mx(output_dtype);
        const bool has_integer = !is_floating_point(a_dtype) || (b_dtype.has_value() && !is_floating_point(*b_dtype)) ||
                                 !is_floating_point(output_dtype);
        TT_FATAL(
            !(has_mx && has_integer),
            "MX/integer conversions are not supported yet (a: {}, b: {}, output: {}); convert through bfloat16 first",
            a_dtype,
            b_dtype.has_value() ? fmt::format("{}", *b_dtype) : std::string("scalar"),
            output_dtype);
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

    // An ND_SHARDED config is_sharded() with an empty shard_spec(), but its nd_shard_spec applies to any shape
    // as is, so keep it instead of treating the missing legacy spec as unspecified and dereferencing it below.
    if (attributes.memory_config.is_sharded() && !attributes.memory_config.shard_spec().has_value() &&
        attributes.memory_config.nd_shard_spec().has_value()) {
        return tt::tt_metal::TensorSpec(
            output_shape, TensorLayout(output_dtype, PageConfig(attributes.output_layout), attributes.memory_config));
    }

    if (attributes.memory_config.is_sharded()) {
        const auto& memory_layout = attributes.memory_config.memory_layout();
        const auto& buffer_type = attributes.memory_config.buffer_type();
        auto shard_spec_opt = attributes.memory_config.shard_spec();

        // If no shard spec is provided, inherit from input tensor. An ND-sharded input has no 2D shard spec to
        // inherit, so it counts as an interleaved one here.
        if (!shard_spec_opt.has_value()) {
            const auto& padded_out_shape =
                input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(output_shape);
            if (input_tensor_a.memory_config().shard_spec().has_value()) {
                // Adjust shard spec from input A to match output shape
                const auto& padded_a_shape = input_tensor_a.padded_shape();

                shard_spec_opt = ttnn::operations::experimental::quasar::binary_ng::adjust_to_shape(
                    *input_tensor_a.memory_config().shard_spec(), padded_a_shape, padded_out_shape);
            } else if (tensor_b.has_value() && tensor_b->memory_config().shard_spec().has_value()) {
                // Adjust shard spec from input B to match output shape
                const auto& padded_b_shape = tensor_b->padded_shape();
                shard_spec_opt = ttnn::operations::experimental::quasar::binary_ng::adjust_to_shape(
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

namespace {
// CMAKE_UNIQUE_NAMESPACE keeps these helpers' names from colliding with a sibling's in the unity build.
namespace CMAKE_UNIQUE_NAMESPACE {
// Height, block or width sharding with a 2D shard spec. The factories' shard helpers (is_uneven)
// dereference the spec of a sharded operand, so this check also keeps ND-only shards out of them.
bool is_2d_shard_layout(const tt::tt_metal::MemoryConfig& mc) {
    const bool layout_2d = mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED ||
                           mc.memory_layout() == TensorMemoryLayout::BLOCK_SHARDED ||
                           mc.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED;
    return layout_2d && mc.shard_spec().has_value();
}

// Passes an interleaved operand, or an L1 shard with a 2D spec, which a factory can borrow in place. A DRAM
// shard, an ND-only shard and a shard in another buffer type fail.
bool sharded_operand_ok(const tt::tt_metal::MemoryConfig& mc) {
    if (!mc.is_sharded()) {
        return true;
    }
    return mc.buffer_type() == BufferType::L1 && is_2d_shard_layout(mc);
}

// Passes an interleaved operand, or a DRAM shard with a 2D spec. Only L1 backs a DFB, so the native factory
// moves a DRAM shard over the NoC; its sharding-aware TensorAccessor maps each page id to a bank.
bool noc_operand_ok(const tt::tt_metal::MemoryConfig& mc) {
    if (!mc.is_sharded()) {
        return true;
    }
    return mc.buffer_type() == BufferType::DRAM && is_2d_shard_layout(mc);
}

bool is_32x32_tile(const tt::tt_metal::Tile& tile) {
    return tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH;
}

// A zero-volume output has no work to place, and an empty worker grid has nowhere to place it.
bool has_work_to_place(const tt::tt_metal::TensorSpec& out_spec, const CoreRangeSet& worker_grid) {
    return out_spec.padded_shape().volume() != 0 && worker_grid.num_cores() != 0;
}

// Mirrors dataflow_buffer.cpp's two directional STRIDED asserts; reject rather than trip them. The counts are the NoC
// path's, the most DM threads a program runs. The rule's values always pass, so only a set R or W beside the compute
// count can fail. A COL, SCALAR or VALUE operand (`one_entry_operand`) needs each compute thread to own one tile
// counter of its input ring, so R <= C. The rule never sets R above C; a set R can.
bool native_thread_counts_ok(const NativeTuning& tuning, bool one_entry_operand) {
    const NativeConfig noc = resolve_native_config(tuning, {.inputs = true, .output = true});
    const auto ratio_ok = [](uint32_t p, uint32_t c) { return std::max(p, c) % std::min(p, c) == 0; };
    return ratio_ok(noc.reader_threads, noc.compute_threads) && ratio_ok(noc.compute_threads, noc.writer_threads) &&
           (!one_entry_operand || noc.reader_threads <= noc.compute_threads);
}

// where(c, s, t) (WHERE_TST) and where(c, t, s) (WHERE_TTS), with a the condition and b the tensor value, are
// validated on Quasar only for a bf16 condition, value and output of one shape, in 32x32 tiles, each interleaved in L1
// or DRAM, with no activation.
bool where_with_a_scalar_ok(
    const BinaryNgDeviceOperation::operation_attributes_t& attributes,
    const BinaryNgDeviceOperation::tensor_args_t& tensor_args) {
    if (!tensor_args.input_tensor_b.has_value() || !attributes.scalar.has_value()) {
        return false;
    }
    const Tensor& c = tensor_args.input_tensor_a;
    const Tensor& t = *tensor_args.input_tensor_b;
    // One logical shape: no subtile broadcast and no outer-dim broadcast.
    if (c.dtype() != DataType::BFLOAT16 || t.dtype() != DataType::BFLOAT16 || c.logical_shape() != t.logical_shape()) {
        return false;
    }
    if (attributes.input_layout_a != Layout::TILE || attributes.input_layout_b != Layout::TILE ||
        attributes.output_layout != Layout::TILE) {
        return false;
    }
    if (!attributes.lhs_activations.empty() || !attributes.rhs_activations.empty() ||
        !attributes.post_activations.empty()) {
        return false;
    }
    const auto interleaved = [](const tt::tt_metal::MemoryConfig& mc) {
        return mc.memory_layout() == TensorMemoryLayout::INTERLEAVED &&
               (mc.buffer_type() == BufferType::L1 || mc.buffer_type() == BufferType::DRAM);
    };
    // The factory splits work off the output, so its spec decides the output's checks.
    const tt::tt_metal::TensorSpec out_spec = BinaryNgDeviceOperation::compute_output_specs(attributes, tensor_args);
    const bool all_32x32 = is_32x32_tile(c.tensor_spec().tile()) && is_32x32_tile(t.tensor_spec().tile()) &&
                           is_32x32_tile(out_spec.tile());
    const bool all_interleaved =
        interleaved(c.memory_config()) && interleaved(t.memory_config()) && interleaved(out_spec.memory_config());
    const bool bf16_output = out_spec.data_type() == DataType::BFLOAT16;
    return all_32x32 && all_interleaved && bf16_output && has_work_to_place(out_spec, attributes.worker_grid);
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

bool BinaryNgDeviceOperation::matches_metal_v2_slice(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // Deprecated on Quasar, where it runs only with TTNN_QSR_NATIVE=0, as the reference arm. The arch goes first, so
    // that off Quasar the knobs are never parsed. The list below is what this gate admits, not what Quasar validates.
    if (tensor_args.input_tensor_a.device()->arch() == tt::ARCH::QUASAR && native_tuning().enabled) {
        return false;
    }
    // The Metal 2.0 / DataflowBuffer factory (binary_ng_metal_v2_factory.cpp) covers the whole
    // SubtileBroadcastType::NONE, tensor-tensor, TILE slice — FPU and SFPU, any dtype (lhs/rhs must match), full
    // lhs/rhs/post activations. Each of input_a / input_b / output may INDEPENDENTLY be interleaved (DRAM or L1,
    // read/written over the NoC) OR L1-sharded (height/block/width). The DFB kernels are per-operand
    // capable (reader: SRC_SHARDED / SRC_SHARDED_B; writer: DST_SHARDED). The factory borrows
    // all-or-nothing: only when all three operands are L1-sharded with one memory config are their resident
    // L1 shards borrowed to back the DFBs (no NoC work); otherwise — any interleaved operand or a
    // different shard spec — NONE are borrowed and every operand is read/written over the NoC via a
    // sharding-aware TensorAccessor.
    // This predicate is the correctness boundary: an op outside it and outside the Quasar-native slice is not
    // supported. Not supported here, for example: where-op, quantization, row-major (non-TILE), and mixed lhs/rhs
    // dtype.
    using tt::tt_metal::BufferType;
    using tt::tt_metal::TensorMemoryLayout;

    // Tensor-SCALAR admission. The DFB path handles tensor-scalar by having the writer fill the RHS
    // input DFB (in1) once with the packed scalar (coherent uncached-L1-alias store on Quasar DM cores)
    // and the compute wait on it once / reuse tile index 0. Admitted for {bf16, fp32} FPU/SFPU, TILE
    // 32x32, no-broadcast, interleaved or sharded a (int32 is not supported — see the dtype block
    // below; row-major, where-with-scalar and quantization are not supported either).
    // Early-return so the tensor-tensor checks below (which dereference input_tensor_b and require
    // input_layout_b == TILE, INVALID for a scalar) are skipped.
    const bool is_scalar = !tensor_args.input_tensor_b.has_value() && attributes.scalar.has_value();
    if (is_scalar) {
        if (attributes.is_where_op || attributes.is_quant_op) {
            return false;  // where-with-scalar / quantization: not supported
        }
        if (attributes.subtile_broadcast_type != SubtileBroadcastType::NONE) {
            return false;  // a python scalar never subtile-broadcasts, but stay defensive
        }
        if (attributes.input_layout_a != Layout::TILE || attributes.output_layout != Layout::TILE) {
            return false;  // row-major scalar: not supported
        }
        if (tensor_args.input_tensor_a.logical_shape().volume() == 0) {
            return false;  // zero-volume: not supported (the factory would derive an empty core set)
        }
        // Scalar dtype admission. There is no b tensor, so the RHS tile's data format is DERIVED exactly
        // as the factory derives it: b_dtype = (is_sfpu && !is_block_float(a)) ? a : bf16. The
        // DFB compute unpacks lhs and rhs with a SINGLE shared data format (on Quasar the per-operand
        // copy_tile data-format reconfig is a no-op), so a scalar is correct only when the derived
        // b_dtype == a. is_binary_sfpu_op is dtype-aware: bf16 add/subtract are FPU (is_sfpu false) but
        // still derive b_dtype = bf16 == a, so every bf16 op is admitted; fp32 add/subtract/multiply/
        // divide are all SFPU (is_sfpu true, so b_dtype = fp32 = a) and route the ported fp32 SFPU tile
        // ops. An fp32 FPU-only op keeps b_dtype = bf16 != fp32 and is not supported.
        //
        // int32 is refused: the Metal 2.0 factory sets unpack-to-Dest only for Float32, so it unpacks Int32
        // through SrcA, and Quasar cannot do that (32-bit data unpacks only to Dest or SrcS).
        using DT = tt::tt_metal::DataType;
        const DT adt = tensor_args.input_tensor_a.dtype();
        if (adt != DT::BFLOAT16 && adt != DT::FLOAT32) {
            return false;  // int32 (no SrcA unpack on Quasar) + block-float: not supported
        }
        const DT b_dtype = (attributes.is_sfpu && !is_block_float(adt)) ? adt : DT::BFLOAT16;
        if (b_dtype != adt) {
            return false;  // derived scalar RHS format != a (e.g. an fp32 FPU-only op): not supported
        }
        const auto& a_tile = tensor_args.input_tensor_a.tensor_spec().tile();
        // 32x32 tiles only, as in the tensor-tensor path; anything else is not supported.
        return a_tile.get_height() == tt::constants::TILE_HEIGHT && a_tile.get_width() == tt::constants::TILE_WIDTH;
    }
    // No b and no scalar: not supported (validation should already preclude this).
    if (!tensor_args.input_tensor_b.has_value()) {
        return false;
    }
    // where-op / quantization: not supported.
    if (attributes.is_where_op || attributes.is_quant_op) {
        return false;
    }
    // Zero-volume (degenerate) tensors are not supported: the factory would derive an empty core set.
    if (tensor_args.input_tensor_a.logical_shape().volume() == 0 ||
        tensor_args.input_tensor_b->logical_shape().volume() == 0) {
        return false;
    }
    // Subtile broadcast admission. The DFB path drives the LLK unary_bcast primitive through an
    // intermediate DFB. ROW_A / ROW_B (unary_bcast<ROW>), COL_A / COL_B (unary_bcast<COL>), and
    // SCALAR_A / SCALAR_B (unary_bcast<SCALAR>) are wired -- all three lower to the same MOVB2D LLK
    // datacopy, differentiated only by broadcast constants. The MIXED ROW_A_COL_B / ROW_B_COL_A types are
    // also wired, as a HYBRID: the ROW operand goes through compute unary_bcast<ROW> while the COL operand
    // is software-filled by the reader (a deliberate reader/compute load-balance keeping compute at 2 LLK
    // passes). The reader fill uses a COHERENT store (non-cacheable L1 alias) because the Quasar DM core's
    // write-back L1 D$ is incoherent with the TL1 SRAM the compute consumer reads -- a plain cacheable fill
    // is invisible to the consumer and corrupts the neighbor DFB (see reader_row_col_mixed_bcast_dfb.cpp).
    // All are admitted only for bf16, on both the FPU (add/subtract) and SFPU
    // (multiply/divide/maximum/minimum) compute kernels (the fp32 and int broadcast paths are not wired here; on
    // Quasar the native factory runs fp32 broadcast). Admitting a type here without a matching factory kernel would
    // route it to an unwired factory path, so a not-yet-wired type stays unsupported.
    switch (attributes.subtile_broadcast_type) {
        case SubtileBroadcastType::NONE: break;  // whole no-broadcast slice (FPU/SFPU, any dtype)
        case SubtileBroadcastType::ROW_A:
        case SubtileBroadcastType::ROW_B:
        case SubtileBroadcastType::COL_A:
        case SubtileBroadcastType::COL_B:
        case SubtileBroadcastType::SCALAR_A:
        case SubtileBroadcastType::SCALAR_B:
        case SubtileBroadcastType::ROW_A_COL_B:
        case SubtileBroadcastType::ROW_B_COL_A:
            if (tensor_args.input_tensor_a.dtype() != tt::tt_metal::DataType::BFLOAT16) {
                return false;  // bf16 only (FPU + SFPU)
            }
            break;
    }
    // TILE layout (32x32) in and out (row-major is not supported).
    if (attributes.input_layout_a != Layout::TILE || attributes.input_layout_b != Layout::TILE ||
        attributes.output_layout != Layout::TILE) {
        return false;
    }
    const auto& a = tensor_args.input_tensor_a;
    const auto& b = *tensor_args.input_tensor_b;
    const auto& a_tile = a.tensor_spec().tile();
    const auto& b_tile = b.tensor_spec().tile();
    if (a_tile.get_height() != tt::constants::TILE_HEIGHT || a_tile.get_width() != tt::constants::TILE_WIDTH ||
        b_tile.get_height() != tt::constants::TILE_HEIGHT || b_tile.get_width() != tt::constants::TILE_WIDTH) {
        return false;
    }

    // Not an unpacker limitation: the compute kernel switches between the two operands with
    // reconfig_data_format_srca + copy_init on every arch (Quasar included).
    if (a.dtype() != b.dtype()) {
        return false;
    }

    // int32 is refused, as in the tensor-scalar branch: the Metal 2.0 factory sets unpack-to-Dest only for
    // Float32, so it unpacks Int32 through SrcA, and Quasar cannot do that (32-bit data unpacks only to Dest or SrcS).
    if (a.dtype() == tt::tt_metal::DataType::INT32) {
        return false;
    }

    // Per-operand layout: each of a, b, and the output may INDEPENDENTLY be interleaved OR L1-sharded.
    // The decisive per-operand property the factory acts on is BORROWED (resident L1 shard backs the
    // DFB) vs NoC-READ (sharding-aware TensorAccessor) — not "sharded" — so mixed combinations are
    // admitted. The only restriction on a sharded operand is sharded_operand_ok above.
    if (!CMAKE_UNIQUE_NAMESPACE::sharded_operand_ok(a.memory_config()) ||
        !CMAKE_UNIQUE_NAMESPACE::sharded_operand_ok(b.memory_config()) ||
        !CMAKE_UNIQUE_NAMESPACE::sharded_operand_ok(attributes.memory_config)) {
        return false;
    }
    // When a pre-allocated output tensor is supplied, validate its memory_config the same per-operand
    // way (its shard spec, if any, must be L1-sharded-tiled and present).
    return !tensor_args.output_tensor.has_value() ||
           CMAKE_UNIQUE_NAMESPACE::sharded_operand_ok(tensor_args.output_tensor->memory_config());
}

bool BinaryNgDeviceOperation::matches_quasar_native_slice(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // On the default path of Quasar this gate is the only way in: a program that it refuses raises in
    // select_program_factory. Its refusals by broadcast type are also preconditions of create_native_artifacts, which
    // asserts them. The others keep the slice to what has been validated on Quasar.

    // Cheap checks first: this predicate runs on EVERY dispatch, cache hits included. The arch goes before
    // native_tuning(), so that off Quasar the knobs are never parsed and the settings line is never logged.
    const auto& a = tensor_args.input_tensor_a;
    // device()->arch(), not the host arch-name helper: that returns "invalid" under the simulator.
    if (a.device()->arch() != tt::ARCH::QUASAR) {
        return false;
    }
    const NativeTuning& tuning = native_tuning();
    if (!tuning.enabled) {
        return false;
    }
    // A missing b is tensor-scalar: b is the scalar argument, one value for the whole op (VALUE). Its subtile broadcast
    // type is NONE, and every use of b checks is_scalar.
    const bool is_scalar = !tensor_args.input_tensor_b.has_value();
    if (is_scalar &&
        (!attributes.scalar.has_value() || attributes.subtile_broadcast_type != SubtileBroadcastType::NONE)) {
        return false;
    }
    const auto* b = is_scalar ? nullptr : &*tensor_args.input_tensor_b;

    // Quantization needs its own kernels, and the native factory has none.
    if (attributes.is_quant_op) {
        return false;
    }
    // where with two tensors and one scalar runs the where branch of the SFPU kernel, on a slice of its own. Its scalar
    // is filled in DST, not read from a ring, so it is no one-entry operand.
    if (attributes.is_where_op) {
        return CMAKE_UNIQUE_NAMESPACE::where_with_a_scalar_ok(attributes, tensor_args) &&
               CMAKE_UNIQUE_NAMESPACE::native_thread_counts_ok(tuning, /*one_entry_operand=*/false);
    }
    // Subtile broadcast runs in bf16 and fp32. In bf16 the compute expands ROW, COL and SCALAR with unary_bcast. In
    // fp32 the reader expands them in software and the compute copies them; Quasar's unary_bcast takes a 32-bit
    // operand that unpacks to Dest, but this path does not use it yet.

    // In bf16 and MX, add and subtract run the FPU kernel; multiply, divide, maximum and minimum run the SFPU kernel.
    // In fast and approximate mode multiply runs the FPU kernel, and in bf16 divide does too. In fp32 all six run the
    // SFPU kernel.
    const BinaryOpType op_type = attributes.binary_op_type;
    // a and b in one format: bf16, fp32 or one MX format; one bf16 and one MX operand, either way round (the
    // unpacker expands each operand to Float16_b on its own, so the compute never sees the mix); or one fp32 and one
    // bf16 operand, either way round, which follow the fp32 rules. Other mixes are not validated on Quasar. The
    // output's format is checked below.
    const DataType dtype = a.dtype();
    const DataType b_dtype = is_scalar ? dtype : b->dtype();
    const bool mixed_bf16_mx =
        !is_scalar && b_dtype != dtype &&
        ((dtype == DataType::BFLOAT16 && is_mx(b_dtype)) || (is_mx(dtype) && b_dtype == DataType::BFLOAT16));
    const bool mixed_fp32_bf16 = !is_scalar && utils::is_fp32_bf16_pair(dtype, b_dtype);
    const bool mx_in = is_mx(dtype) || is_mx(b_dtype);
    const bool fp32 = dtype == DataType::FLOAT32 || mixed_fp32_bf16;
    const bool compare = op_type == BinaryOpType::EQ || op_type == BinaryOpType::NE || op_type == BinaryOpType::LT ||
                         op_type == BinaryOpType::LE || op_type == BinaryOpType::GT || op_type == BinaryOpType::GE;
    bool base_op = false;
    switch (op_type) {
        case BinaryOpType::ADD:
        case BinaryOpType::SUB:
        case BinaryOpType::MUL:
        case BinaryOpType::DIV:
        case BinaryOpType::MAXIMUM:
        case BinaryOpType::MINIMUM: base_op = true; break;
        // In fp32, the chains of bias_gelu and hypot are not validated on Quasar.
        case BinaryOpType::BIAS_GELU:
        case BinaryOpType::HYPOT:
            if (fp32) {
                return false;
            }
            break;
        // In bf16 OpConfig chains these around an FPU op, and in fp32 around an SFPU op. rsub in fp32, and pow, atan2
        // and the compares in both formats, are one SFPU op.
        case BinaryOpType::RSUB:
        case BinaryOpType::LOGICAL_AND:
        case BinaryOpType::LOGICAL_OR:
        case BinaryOpType::LOGICAL_XOR:
        case BinaryOpType::LDEXP:
        case BinaryOpType::LOGADDEXP:
        case BinaryOpType::LOGADDEXP2:
        case BinaryOpType::SQUARED_DIFFERENCE:
        case BinaryOpType::POWER:
        case BinaryOpType::ATAN2:
        case BinaryOpType::EQ:
        case BinaryOpType::NE:
        case BinaryOpType::LT:
        case BinaryOpType::LE:
        case BinaryOpType::GT:
        case BinaryOpType::GE: break;
        // Remainder beside a tensor b is not validated on Quasar.
        case BinaryOpType::REMAINDER:
            if (!is_scalar) {
                return false;
            }
            break;
        // The native factory runs no other op on Quasar.
        case BinaryOpType::DIV_FLOOR:
        case BinaryOpType::DIV_TRUNC:
        case BinaryOpType::FMOD:
        case BinaryOpType::BITWISE_XOR:
        case BinaryOpType::BITWISE_AND:
        case BinaryOpType::BITWISE_OR:
        case BinaryOpType::LEFT_SHIFT:
        case BinaryOpType::RIGHT_SHIFT:
        case BinaryOpType::LOGICAL_RIGHT_SHIFT:
        case BinaryOpType::QUANT:
        case BinaryOpType::REQUANT:
        case BinaryOpType::DEQUANT:
        case BinaryOpType::GCD:
        case BinaryOpType::LCM:
        case BinaryOpType::ADDALPHA:
        case BinaryOpType::SUBALPHA:
        case BinaryOpType::XLOGY:
        case BinaryOpType::WHERE_TST:
        case BinaryOpType::WHERE_TTS:
        case BinaryOpType::ISCLOSE: return false;
    }
    // In fp32 the reader fills a broadcast a in software, and no op but the six base ops is validated on a filled a.
    const SubtileBroadcastType bcast = attributes.subtile_broadcast_type;
    if (fp32 && !base_op && bcast != SubtileBroadcastType::NONE && bcast != SubtileBroadcastType::ROW_B &&
        bcast != SubtileBroadcastType::COL_B && bcast != SubtileBroadcastType::SCALAR_B) {
        return false;
    }
    // Plain int32 add runs the SFPU op type on SrcS (L1 to L1). No other int32 path is validated on Quasar.
    const bool user_activation = !attributes.lhs_activations.empty() || !attributes.rhs_activations.empty() ||
                                 !attributes.post_activations.empty();
    const bool int32_add = dtype == DataType::INT32 && op_type == BinaryOpType::ADD && !is_scalar &&
                           bcast == SubtileBroadcastType::NONE && !user_activation;
    if ((dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && !is_mx(dtype) && !int32_add) ||
        (!is_scalar && b_dtype != dtype && !mixed_bf16_mx && !mixed_fp32_bf16)) {
        return false;
    }
    // The factory packs a scalar in a's format into the ring of b, whose format is derived: a's on the SFPU kernel,
    // else bf16. The two must agree, as in the Metal 2.0 slice. The kernel check and the MX check below imply it today.
    if (is_scalar && ((attributes.is_sfpu && !is_block_float(dtype)) ? dtype : DataType::BFLOAT16) != dtype) {
        return false;
    }
    // Implied by the format, but checked, so that a routing change is refused instead of running untested: fp32 runs
    // only the SFPU kernel, and bf16 and MX run only multiply, divide, maximum, minimum, pow, remainder, atan2 and the
    // compares on the SFPU kernel. A compare runs only the SFPU kernel: its FPU chain (subtract, then a compare with
    // zero) is not validated on Quasar.
    if ((fp32 || compare) && !attributes.is_sfpu) {
        return false;
    }
    if (!fp32 && !int32_add && attributes.is_sfpu && op_type != BinaryOpType::MUL && op_type != BinaryOpType::DIV &&
        op_type != BinaryOpType::MAXIMUM && op_type != BinaryOpType::MINIMUM && op_type != BinaryOpType::POWER &&
        op_type != BinaryOpType::REMAINDER && op_type != BinaryOpType::ATAN2 && !compare) {
        return false;
    }
    // Only the six base ops are validated with MX. Divide in fast and approximate mode on the FPU kernel is a
    // reciprocal chain on b before a multiply, which MX does not validate.
    const bool mx_validated_op = base_op && (attributes.is_sfpu || op_type != BinaryOpType::DIV);
    // Attributes, not tensor.layout(): output_layout has no tensor when none was supplied.
    if (attributes.input_layout_a != Layout::TILE || (!is_scalar && attributes.input_layout_b != Layout::TILE) ||
        attributes.output_layout != Layout::TILE) {
        return false;
    }
    if (!CMAKE_UNIQUE_NAMESPACE::is_32x32_tile(a.tensor_spec().tile()) ||
        (!is_scalar && !CMAKE_UNIQUE_NAMESPACE::is_32x32_tile(b->tensor_spec().tile()))) {
        return false;
    }

    // The factory splits work off the OUTPUT, so the output spec is the authority for every check below.
    const spec_return_value_t out_spec = compute_output_specs(attributes, tensor_args);

    // is_binary_sfpu_op sees only the INPUT dtypes, so add(bf16, bf16, dtype=float32) reaches here with
    // is_sfpu false. data_type(), not dtype(), on TensorSpec.
    // A narrowing output (fp32 in, bf16 out) runs the fp32 program, and the packer narrows its result to bf16.
    // A widening output (bf16 in, fp32 out) runs with a 32-bit DST, where no bf16 rounding hides an error of the chain,
    // so it takes only the ops validated with it, multiply and divide only on the SFPU kernel, and no user activation.
    // A compare writes 0 or 1, which each format holds exactly.
    // The unpacker decodes MX to Float16_b, and the packer encodes MX from a 16-bit or a 32-bit DST. MX in with an
    // fp32 output is a widening output.
    const DataType out_dtype = out_spec.data_type();
    const bool mx_out = is_mx(out_dtype);
    const bool mx_conversion = mx_out || (mx_in && out_dtype == DataType::BFLOAT16);
    const bool narrowing = fp32 && out_dtype == DataType::BFLOAT16;
    const bool widening_op = op_type == BinaryOpType::ADD || op_type == BinaryOpType::SUB ||
                             op_type == BinaryOpType::RSUB || (op_type == BinaryOpType::MUL && attributes.is_sfpu) ||
                             (op_type == BinaryOpType::DIV && attributes.is_sfpu) ||
                             op_type == BinaryOpType::REMAINDER || op_type == BinaryOpType::LOGICAL_AND ||
                             op_type == BinaryOpType::LOGICAL_OR || op_type == BinaryOpType::LOGICAL_XOR ||
                             op_type == BinaryOpType::LDEXP || op_type == BinaryOpType::SQUARED_DIFFERENCE || compare;
    const bool widening =
        (dtype == DataType::BFLOAT16 || mx_in) && out_dtype == DataType::FLOAT32 && widening_op && !user_activation;
    if (out_dtype != dtype && !narrowing && !widening && !mx_conversion && !mixed_fp32_bf16) {
        return false;
    }
    // Int32 add runs on SrcS, which writes the operands' format.
    if (int32_add && out_dtype != dtype) {
        return false;
    }
    // One fp32 and one bf16 operand are validated for the six base ops, with no activation, into an fp32 or a bf16
    // output. The reader fills a broadcast fp32 operand; a broadcast bf16 one would need unary_bcast in a kernel that
    // unpacks to Dest.
    if (mixed_fp32_bf16) {
        const bool a_is_fp32 = dtype == DataType::FLOAT32;
        const bool bcast_of_fp32 =
            bcast == SubtileBroadcastType::NONE ||
            (a_is_fp32 && (bcast == SubtileBroadcastType::ROW_A || bcast == SubtileBroadcastType::COL_A ||
                           bcast == SubtileBroadcastType::SCALAR_A)) ||
            (!a_is_fp32 && (bcast == SubtileBroadcastType::ROW_B || bcast == SubtileBroadcastType::COL_B ||
                            bcast == SubtileBroadcastType::SCALAR_B));
        if (!base_op || user_activation || (out_dtype != DataType::FLOAT32 && out_dtype != DataType::BFLOAT16) ||
            !bcast_of_fp32) {
            return false;
        }
    }
    // MX takes only the validated ops and no scalar beside an MX input: those paths are not validated with MX on
    // Quasar. An activation runs after the MX decode and before the MX encode, so it is admitted. A subtile broadcast
    // (ROW, COL, SCALAR and the mixes) is admitted: the compute expands it with unary_bcast, which the LLK supports
    // for MX sources (the unpacker expands the MX tile to Float16_b), and the expansion rings stay in Float16_b in
    // the factory. An outer-dim broadcast only maps whole tiles.
    if ((mx_in || mx_out) && (!mx_validated_op || (is_scalar && mx_in))) {
        return false;
    }
    // A subtile broadcast with MX is validated without an activation. One bf16 and one MX operand are validated with
    // one: the unpacker expands each operand to Float16_b, where the activation runs. Both take only a's format, bf16
    // from an MX input, or MX from a bf16 a as the output.
    const bool mx_subtile_broadcast = (mx_in || mx_out) && bcast != SubtileBroadcastType::NONE;
    const bool mixed_format_out =
        out_dtype == dtype || (mx_in && out_dtype == DataType::BFLOAT16) || (dtype == DataType::BFLOAT16 && mx_out);
    if ((mx_subtile_broadcast && user_activation) || ((mx_subtile_broadcast || mixed_bf16_mx) && !mixed_format_out)) {
        return false;
    }
    // get_shard_volumes counts every operand's shard in the output's tiles, so those must be 32x32 too.
    if (!CMAKE_UNIQUE_NAMESPACE::is_32x32_tile(out_spec.tile())) {
        return false;
    }

    // NONE covers H and W only, so it also holds an outer-dim broadcast, which the kernels read through each operand's
    // Map. Each operand is interleaved (L1 or DRAM), an L1 shard or a DRAM shard with a 2D spec, in any mix. The
    // factory borrows what sits in its anchor and moves the rest over the NoC. A supplied output sets out_spec.
    const auto placement_ok = [](const tt::tt_metal::MemoryConfig& mc) {
        return CMAKE_UNIQUE_NAMESPACE::sharded_operand_ok(mc) || CMAKE_UNIQUE_NAMESPACE::noc_operand_ok(mc);
    };
    if (!placement_ok(a.memory_config()) || (!is_scalar && !placement_ok(b->memory_config())) ||
        !placement_ok(out_spec.memory_config())) {
        return false;
    }

    // Beyond the work to place there is NO divisibility requirement: every kernel derives its own share from
    // thread_id and num_threads, so a remainder just gives the low thread ids one extra tile, and
    // split_work_to_cores already hands each core its own count. Threads that draw zero tiles are fine.
    if (!CMAKE_UNIQUE_NAMESPACE::has_work_to_place(out_spec, attributes.worker_grid)) {
        return false;
    }
    // A scalar is a one-entry operand, and so is an operand of every subtile broadcast type but NONE and ROW.
    const SubtileBroadcastType type = attributes.subtile_broadcast_type;
    const bool one_entry_operand =
        is_scalar || (type != SubtileBroadcastType::NONE && type != SubtileBroadcastType::ROW_A &&
                      type != SubtileBroadcastType::ROW_B);
    return CMAKE_UNIQUE_NAMESPACE::native_thread_counts_ok(tuning, one_entry_operand);
}

BinaryNgDeviceOperation::program_factory_t BinaryNgDeviceOperation::select_program_factory(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // Order matters for the hot path: this runs on EVERY dispatch, cache hits included, and the native
    // gate's first checks are the arch and a cached bool, false when TTNN_QSR_NATIVE=0.
    if (matches_quasar_native_slice(attributes, tensor_args)) {
        return ProgramFactoryQuasarNative{};
    }
    // DFB / Metal 2.0 for the matching slice (arch-portable: CB-backed on WH/BH, overlay-backed on Quasar).
    // On Quasar this factory is deprecated: it runs only with TTNN_QSR_NATIVE=0.
    if (matches_metal_v2_slice(attributes, tensor_args)) {
        return ProgramFactoryMetalV2{};
    }
    const auto& a = tensor_args.input_tensor_a;
    const auto& b = tensor_args.input_tensor_b;
    TT_THROW(
        "ttnn.experimental.quasar binary op {} is not supported for a {} {}, b {}, broadcast {}. On Quasar the native "
        "factory runs what its gate admits; TTNN_QSR_NATIVE=0 selects the deprecated Metal 2.0 factory instead, which "
        "refuses a float32 subtile broadcast and a DRAM shard. Unsupported cases include mixed a and b dtypes (except "
        "bf16 with MX, and float32 with bf16 in add, subtract, multiply, divide, maximum and minimum, where only the "
        "float32 operand may take a subtile broadcast), int32 other than a plain add, row-major layout, where with a "
        "scalar unless its condition and value are bf16 of one shape and interleaved, "
        "quantization, zero volume, an op or format that the native gate does not admit, and "
        "TTNN_QSR_* thread counts that break a ring's ratio, or that put more reader than compute threads beside a "
        "COL, SCALAR or scalar operand. On Wormhole or Blackhole, use the production ttnn op.",
        enchantum::to_string(attributes.binary_op_type),
        a.dtype(),
        attributes.input_layout_a,
        b.has_value() ? fmt::format("{} {}", b->dtype(), attributes.input_layout_b) : std::string{"a scalar"},
        enchantum::to_string(attributes.subtile_broadcast_type));
}

}  // namespace ttnn::operations::experimental::quasar::binary_ng

namespace ttnn::prim::qsr {

ttnn::operations::experimental::quasar::binary_ng::BinaryNgDeviceOperation::tensor_return_value_t binary_ng(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    ttnn::operations::experimental::quasar::binary_ng::BinaryOpType binary_op_type,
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
    using OperationType = ttnn::operations::experimental::quasar::binary_ng::BinaryNgDeviceOperation;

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

    auto subtile_broadcast_type = ttnn::operations::experimental::quasar::binary_ng::get_subtile_broadcast_type(
        input_tensor_a.logical_shape()[-2],
        input_tensor_a.logical_shape()[-1],
        input_tensor_b.logical_shape()[-2],
        input_tensor_b.logical_shape()[-1]);

    DataType dtype_a = input_tensor_a.dtype();
    DataType dtype_b = input_tensor_b.dtype();
    bool is_sfpu_op = (ttnn::operations::experimental::quasar::binary_ng::utils::is_binary_sfpu_op(
        binary_op_type, dtype_a, dtype_b, fast_and_approximate_mode.value_or(false)));
    bool is_quant_op = ttnn::operations::experimental::quasar::binary_ng::utils::is_quant_op(binary_op_type);
    bool is_where_op =
        (binary_op_type == ttnn::operations::experimental::quasar::binary_ng::BinaryOpType::WHERE_TTS ||
         binary_op_type == ttnn::operations::experimental::quasar::binary_ng::BinaryOpType::WHERE_TST);

    auto output_layout = output_tensor ? output_tensor->layout() : Layout::TILE;
    if (!output_tensor.has_value() && input_tensor_a.layout() == Layout::ROW_MAJOR &&
        input_tensor_b.layout() == Layout::ROW_MAJOR) {
        output_layout = Layout::ROW_MAJOR;
    }

    MemoryConfig mem_config_actual = input_tensor_a.memory_config();
    if (input_tensor_a.is_sharded()) {
        mem_config_actual = operations::experimental::quasar::binary_ng::compute_mem_config_actual(
            input_tensor_a, input_tensor_b.logical_shape());
    }
    if (!memory_config.has_value() && !output_tensor.has_value()) {
        if (input_tensor_b.memory_config().is_sharded()) {
            // if a is interleaved but in L1 (not DRAM), still use a's memory config
            if (!input_tensor_a.memory_config().is_sharded()) {
                if (input_tensor_a.memory_config().buffer_type() == BufferType::DRAM) {
                    mem_config_actual = operations::experimental::quasar::binary_ng::compute_mem_config_actual(
                        input_tensor_b, input_tensor_a.logical_shape());
                    log_debug(
                        tt::LogOp,
                        "BinaryNgDeviceOperation: Using memory config from input tensor B since it is sharded");
                }
            } else if (
                input_tensor_a.shard_spec().has_value() && input_tensor_b.shard_spec().has_value() &&
                input_tensor_b.shard_spec()->num_cores() > input_tensor_a.shard_spec()->num_cores()) {
                mem_config_actual = operations::experimental::quasar::binary_ng::compute_mem_config_actual(
                    input_tensor_b, input_tensor_a.logical_shape());
                log_debug(
                    tt::LogOp,
                    "BinaryNgDeviceOperation: Using memory config from input tensor B since it has a larger shard "
                    "grid");
            }
        }
    } else if (memory_config.has_value()) {
        mem_config_actual = *memory_config;
        // If the provided memory config is sharded but doesn't have a shard spec, inherit from input.
        // An ND_SHARDED config has no 2D shard spec either, but already carries its own geometry.
        if (mem_config_actual.is_sharded() && !mem_config_actual.shard_spec().has_value() &&
            !mem_config_actual.nd_shard_spec().has_value()) {
            if (input_tensor_a.is_sharded()) {
                mem_config_actual = operations::experimental::quasar::binary_ng::compute_mem_config_actual(
                    input_tensor_a, input_tensor_b.logical_shape());
                log_debug(tt::LogOp, "BinaryNgDeviceOperation: Inheriting shard spec from input tensor A");
            } else if (input_tensor_b.is_sharded()) {
                mem_config_actual = operations::experimental::quasar::binary_ng::compute_mem_config_actual(
                    input_tensor_b, input_tensor_a.logical_shape());
                log_debug(tt::LogOp, "BinaryNgDeviceOperation: Inheriting shard spec from input tensor B");
            } else {
                auto memory_layout = mem_config_actual.memory_layout();
                auto output_shape = operations::experimental::quasar::binary_ng::compute_broadcasted_output(
                    input_tensor_a.logical_shape(), input_tensor_b.logical_shape());
                const auto& padded_out_shape =
                    input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(output_shape);
                mem_config_actual = MemoryConfig(
                    memory_layout,
                    mem_config_actual.buffer_type(),
                    operations::experimental::quasar::binary_ng::utils::generate_shard_spec_specless(
                        input_tensor_a, padded_out_shape, memory_layout, output_layout));
            }
        } else {
            log_debug(tt::LogOp, "BinaryNgDeviceOperation: Using provided memory config from function argument");
        }
    } else {
        mem_config_actual = output_tensor->memory_config();
        log_debug(tt::LogOp, "BinaryNgDeviceOperation: Using memory config from output tensor since it is provided");
    }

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
        ttnn::operations::experimental::quasar::binary_ng::get_worker_grid(
            input_tensor_a, &input_tensor_b, output_tensor, memory_config, resolved_sub_core_grids, mem_config_actual),
        std::nullopt,
        resolved_sub_core_grids,
        sub_device_id,
        subtile_broadcast_type,
        is_sfpu_op,
        is_quant_op,
        is_where_op,
        rtol,
        atol,
        equal_nan,
        input_tensor_a.layout(),
        input_tensor_b.layout(),
        output_layout};

    if (binary_op_type == ttnn::operations::experimental::quasar::binary_ng::BinaryOpType::BIAS_GELU) {
        operation_attributes.op_params = ttnn::operations::experimental::quasar::binary::BiasGeluParams{
            .fast_and_approximate = fast_and_approximate_mode.value_or(false)};
    }

    auto tensor_args = OperationType::tensor_args_t{input_tensor_a, input_tensor_b, output_tensor};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

ttnn::operations::experimental::quasar::binary_ng::BinaryNgDeviceOperation::tensor_return_value_t binary_ng(
    const Tensor& input_tensor_a,
    ttnn::operations::unary::ScalarVariant scalar,
    ttnn::operations::experimental::quasar::binary_ng::BinaryOpType binary_op_type,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<bool>& fast_and_approximate_mode,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> lhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> rhs_activations,
    ttsl::Span<const ttnn::operations::unary::EltwiseUnaryWithParam> post_activations,
    std::optional<ttnn::operations::unary::ScalarVariant> /*scalar_value*/,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id) {
    using OperationType = ttnn::operations::experimental::quasar::binary_ng::BinaryNgDeviceOperation;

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
    bool is_sfpu_op = (ttnn::operations::experimental::quasar::binary_ng::utils::is_binary_sfpu_op(
        binary_op_type, dtype_a, dtype_a, fast_and_approximate_mode.value_or(false)));
    bool is_quant_op = ttnn::operations::experimental::quasar::binary_ng::utils::is_quant_op(binary_op_type);
    MemoryConfig mem_config_actual = memory_config.value_or(
        output_tensor.has_value() ? output_tensor->memory_config() : input_tensor_a.memory_config());

    auto output_layout = output_tensor ? output_tensor->layout() : Layout::TILE;
    if (!output_tensor.has_value() && input_tensor_a.layout() == Layout::ROW_MAJOR) {
        output_layout = Layout::ROW_MAJOR;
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
        ttnn::operations::experimental::quasar::binary_ng::get_worker_grid(
            input_tensor_a, nullptr, output_tensor, memory_config, resolved_sub_core_grids, mem_config_actual),
        std::nullopt,
        resolved_sub_core_grids,
        sub_device_id,
        ttnn::operations::experimental::quasar::binary_ng::SubtileBroadcastType::NONE,
        is_sfpu_op,
        is_quant_op,
        false,
        /*rtol=*/0.0f,
        /*atol=*/0.0f,
        /*equal_nan=*/false,
        input_tensor_a.layout(),
        Layout::INVALID,
        output_layout};

    if (binary_op_type == ttnn::operations::experimental::quasar::binary_ng::BinaryOpType::BIAS_GELU) {
        operation_attributes.op_params = ttnn::operations::experimental::quasar::binary::BiasGeluParams{
            .fast_and_approximate = fast_and_approximate_mode.value_or(false)};
    }

    auto tensor_args = OperationType::tensor_args_t{input_tensor_a, std::nullopt, output_tensor};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim::qsr

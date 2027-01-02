// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ternary_device_operation.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/eltwise/binary_ng/device/binary_ng_utils.hpp"
#include "ttnn/device_operation.hpp"
#include "ternary_op_utils.hpp"
#include "ttnn/operations/cb_utils.hpp"
#include "ttnn/operations/data_movement/common/synthesize_output_shard_spec.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include <tt-metalium/utils/work_split.hpp>

using namespace tt::tt_metal;
namespace ttnn::operations::ternary {

CoreRangeSet get_worker_grid(
    const Tensor& input_tensor_a,
    const Tensor* input_tensor_b,
    const Tensor* input_tensor_c,
    const std::optional<Tensor>& output_tensor,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const MemoryConfig& memory_config_actual) {
    // If sub_core_grids is provided, use it directly
    if (sub_core_grids.has_value()) {
        log_debug(tt::LogOp, "Using provided sub_core_grids for worker grid {}", sub_core_grids->str());
        return sub_core_grids.value();
    }

    // Runs before the device op validates; device() below is null for host/unallocated input.
    TT_FATAL(
        input_tensor_a.storage_type() == StorageType::DEVICE,
        "Ternary: input tensor must be on device, got storage type: {}",
        input_tensor_a.storage_type());
    TT_FATAL(input_tensor_a.is_allocated(), "Ternary: input tensor is not allocated");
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
        log_debug(
            tt::LogOp, "Using all worker cores of the device for worker grid, output or memory config not sharded");
        return device->worker_cores(HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().front());
    }

    if (is_native_L1_sharding(
            input_tensor_a.tensor_spec(),
            input_tensor_b ? std::optional<tt::tt_metal::TensorSpec>{input_tensor_b->tensor_spec()} : std::nullopt,
            input_tensor_c ? std::optional<tt::tt_metal::TensorSpec>{input_tensor_c->tensor_spec()} : std::nullopt,
            memory_config_actual)) {
        for (const Tensor* input : {&input_tensor_a, input_tensor_b, input_tensor_c}) {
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
    log_debug(tt::LogOp, "Using all worker cores of the device for worker grid");
    return device->worker_cores(HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().front());
}

static ttnn::Shape compute_broadcasted_output_binary(const ttnn::Shape& a_shape, const ttnn::Shape& b_shape) {
    const int rank_a = a_shape.rank();
    const int rank_b = b_shape.rank();
    const int largest_rank = std::max(rank_a, rank_b);
    ttsl::SmallVector<uint32_t> output_shape(largest_rank, 1);

    for (int i = -1; i >= -largest_rank; --i) {
        auto a_dim = (i >= -rank_a) ? a_shape[i] : 1;
        auto b_dim = (i >= -rank_b) ? b_shape[i] : 1;

        TT_FATAL(
            a_dim == b_dim || a_dim == 1 || b_dim == 1,
            "Broadcasting rule violation at dimension index {} (output rank {}), dim a: {}, dim b: {}",
            i,
            largest_rank,
            a_dim,
            b_dim);

        if (i <= -7) {
            TT_FATAL(
                a_dim == b_dim,
                "Broadcasting rule violation for rank >= 7 at dimension index {} (output rank {}). "
                "Broadcast is supported up to rank 6. dim a: {}, dim b: {}",
                i,
                largest_rank,
                a_dim,
                b_dim);
        }

        uint32_t out_dim = (a_dim == 1) ? b_dim : a_dim;
        output_shape[i + largest_rank] = out_dim;
    }
    return ttnn::Shape(output_shape);
}

static ttnn::Shape compute_output_logical_shape(
    const TernaryDeviceOperation::operation_attributes_t& args,
    const TernaryDeviceOperation::tensor_args_t& tensor_args) {
    const auto& a_shape = tensor_args.input_tensor_a.logical_shape();
    if (args.broadcast_type == TernaryBroadcastType::NONE) {
        return a_shape;
    }
    switch (args.ternary_variant) {
        case TernaryVariant::TTT:
            return compute_broadcasted_output_ternary(
                a_shape,
                tensor_args.input_tensor_b.value().logical_shape(),
                tensor_args.input_tensor_c.value().logical_shape());
        case TernaryVariant::TTS:
            return compute_broadcasted_output_binary(a_shape, tensor_args.input_tensor_b.value().logical_shape());
        case TernaryVariant::TST:
            return compute_broadcasted_output_binary(a_shape, tensor_args.input_tensor_c.value().logical_shape());
        case TernaryVariant::TSS: return a_shape;
    }
    TT_THROW("Unknown ternary variant");
}

static ShardSpec generate_shard_spec_specless(
    const Tensor& input_tensor_a,
    const Shape& padded_out_shape,
    const TensorMemoryLayout& memory_layout,
    Layout output_layout) {
    // Output shapes with a zero dim reach here, so the synthesizer's zero-vol guard fires.
    return ttnn::operations::data_movement::common::synthesize_output_shard_spec(
        input_tensor_a.device()->compute_with_storage_grid_size(),
        padded_out_shape,
        memory_layout,
        {.is_tile = (output_layout == Layout::TILE),
         .orientation_hint = ShardOrientation::ROW_MAJOR,
         .caller_tag = "Ternary"});
}

// An ND_SHARDED tensor is_sharded() with an empty shard_spec(); its grid is in nd_shard_spec().
static uint32_t sharded_num_cores(const Tensor& tensor) {
    if (tensor.shard_spec().has_value()) {
        return tensor.shard_spec()->num_cores();
    }
    if (tensor.nd_shard_spec().has_value()) {
        return tensor.nd_shard_spec()->grid.num_cores();
    }
    return 0;
}

static MemoryConfig resolve_mem_config_actual(
    const Tensor& input_a,
    const Tensor* input_b,
    const Tensor* input_c,
    const ttnn::Shape& output_shape,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor) {
    // A preallocated output buffer's config describes where the writer stores and it takes precedence over any
    // memory_config, keeping this value in step with compute_output_specs.
    if (optional_output_tensor.has_value()) {
        log_debug(tt::LogOp, "TernaryDeviceOperation: Using memory config from output tensor since it is provided");
        return optional_output_tensor->memory_config();
    }

    MemoryConfig mem_config_actual = input_a.memory_config();
    if (input_a.is_sharded()) {
        mem_config_actual = compute_mem_config_actual(input_a, output_shape);
    }

    if (!memory_config.has_value()) {
        // Resolve from inputs: pick the input (A, B, or C) with the largest shard grid
        const Tensor* best_input = nullptr;
        uint32_t best_num_cores = 0;
        if (input_a.is_sharded()) {
            best_input = &input_a;
            best_num_cores = sharded_num_cores(input_a);
        }
        if (input_b && input_b->is_sharded()) {
            const uint32_t num_cores = sharded_num_cores(*input_b);
            if (num_cores > best_num_cores) {
                best_input = input_b;
                best_num_cores = num_cores;
            }
        }
        if (input_c && input_c->is_sharded()) {
            const uint32_t num_cores = sharded_num_cores(*input_c);
            if (num_cores > best_num_cores) {
                best_input = input_c;
                best_num_cores = num_cores;
            }
        }
        if (best_input != nullptr) {
            mem_config_actual = compute_mem_config_actual(*best_input, output_shape);
            log_debug(
                tt::LogOp,
                "TernaryDeviceOperation: Using memory config from input with largest num_cores (num_cores {})",
                best_num_cores);
        }
    } else if (memory_config.has_value()) {
        mem_config_actual = *memory_config;
        // An ND_SHARDED config has no 2D shard spec either, but already carries its own geometry.
        if (mem_config_actual.is_sharded() && !mem_config_actual.shard_spec().has_value() &&
            !mem_config_actual.nd_shard_spec().has_value()) {
            const auto& memory_layout = mem_config_actual.memory_layout();
            const auto& buffer_type = mem_config_actual.buffer_type();
            const auto& padded_out_shape = input_a.tensor_spec().tensor_layout().compute_padded_shape(output_shape);
            std::optional<ShardSpec> shard_spec_opt;
            if (input_a.shard_spec().has_value()) {
                shard_spec_opt =
                    adjust_to_shape(*input_a.memory_config().shard_spec(), input_a.padded_shape(), padded_out_shape);
                log_debug(tt::LogOp, "TernaryDeviceOperation: Inheriting shard spec from input tensor A");
            } else if (input_b && input_b->shard_spec().has_value()) {
                shard_spec_opt =
                    adjust_to_shape(*input_b->memory_config().shard_spec(), input_b->padded_shape(), padded_out_shape);
                log_debug(tt::LogOp, "TernaryDeviceOperation: Inheriting shard spec from input tensor B");
            } else if (input_c && input_c->shard_spec().has_value()) {
                shard_spec_opt =
                    adjust_to_shape(*input_c->memory_config().shard_spec(), input_c->padded_shape(), padded_out_shape);
                log_debug(tt::LogOp, "TernaryDeviceOperation: Inheriting shard spec from input tensor C");
            } else {
                shard_spec_opt =
                    generate_shard_spec_specless(input_a, padded_out_shape, memory_layout, input_a.layout());
            }
            mem_config_actual = MemoryConfig(memory_layout, buffer_type, shard_spec_opt);
        } else {
            log_debug(tt::LogOp, "TernaryDeviceOperation: Using provided memory config from function argument");
        }
    }
    return mem_config_actual;
}

DataType TernaryDeviceOperation::operation_attributes_t::get_dtype() const { return dtype.value_or(input_dtype); }

ttsl::hash::hash_t TernaryDeviceOperation::operation_attributes_t::to_hash() const {
    return ttsl::hash::hash_objects_with_default_seed(
        ternary_op_type,
        ternary_variant,
        broadcast_type,
        memory_config,
        get_dtype(),
        compute_kernel_config,
        sub_core_grids,
        worker_grid,
        fast_interpolate);
}

void TernaryDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_a = tensor_args.input_tensor_a;
    const auto& input_b = tensor_args.input_tensor_b;
    const auto& input_c = tensor_args.input_tensor_c;
    const auto& optional_output_tensor = tensor_args.optional_output_tensor;

    auto out_memory_config = args.memory_config;
    auto broadcast_type = args.broadcast_type;

    if (optional_output_tensor.has_value()) {
        out_memory_config = optional_output_tensor->memory_config();
    }

    TT_FATAL(
        input_a.storage_type() == StorageType::DEVICE,
        "Ternary operation requires input to be on Device. Input storage type: {}",
        static_cast<int>(input_a.storage_type()));

    if (input_b.has_value()) {
        TT_FATAL(
            input_b->storage_type() == StorageType::DEVICE,
            "Ternary operation requires input to be on Device. Input storage type: {}",
            static_cast<int>(input_b->storage_type()));
    }
    if (input_c.has_value()) {
        TT_FATAL(
            input_c->storage_type() == StorageType::DEVICE,
            "Ternary operation requires input to be on Device. Input storage type: {}",
            static_cast<int>(input_c->storage_type()));
    }

    TT_FATAL(
        input_a.is_allocated(),
        "Operands to eltwise ternary operation need to be allocated in buffers on the device. Buffer is null.");

    // Validate each tensor individually
    bool input_a_sharded = input_a.memory_config().is_sharded();
    if (not input_a_sharded) {
        TT_FATAL(
            input_a.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Input A must be either sharded or interleaved");
    }

    bool output_sharded = out_memory_config.is_sharded();
    if (not output_sharded) {
        TT_FATAL(
            out_memory_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Output must be either sharded or interleaved");
    }

    // Validate tensor shapes based on variant
    if (args.ternary_variant == TernaryVariant::TTT) {
        TT_FATAL(input_b.has_value() && input_c.has_value(), "TTT variant requires both input_b and input_c tensors");

        // Validate input_b (true tensor)
        bool input_b_sharded = input_b->memory_config().is_sharded();
        if (not input_b_sharded) {
            TT_FATAL(
                input_b->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "Input B must be either sharded or interleaved");
        }

        // Validate input_c (false tensor)
        bool input_c_sharded = input_c->memory_config().is_sharded();
        if (not input_c_sharded) {
            TT_FATAL(
                input_c->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "Input C must be either sharded or interleaved");
        }

        TT_FATAL(
            ((broadcast_type != TernaryBroadcastType::SCALAR_A_BCAST) &&
             (broadcast_type != TernaryBroadcastType::SCALAR_B_BCAST)),
            "Unsupported broadcast type for TTT operation. scalar broadcast for TTT requires SCALAR_BCAST");

    } else if (args.ternary_variant == TernaryVariant::TTS) {
        TT_FATAL(input_b.has_value() && !input_c.has_value(), "TTS variant requires input_b tensor and input_c scalar");
        TT_FATAL(
            args.scalar_input_b.has_value(),
            "Ternary TTS operation requires scalar_input_b to be set in operation attributes");

        TT_FATAL(
            (broadcast_type != TernaryBroadcastType::SCALAR_BCAST),
            "Unsupported broadcast type for TTS operation. scalar broadcast for TTS requires SCALAR_A_BCAST or "
            "SCALAR_B_BCAST");

    } else if (args.ternary_variant == TernaryVariant::TST) {
        TT_FATAL(!input_b.has_value() && input_c.has_value(), "TST variant requires input_b scalar and input_c tensor");
        TT_FATAL(
            args.scalar_input_a.has_value(),
            "Ternary TST operation requires scalar_input_a to be set in operation attributes");

        TT_FATAL(
            (broadcast_type != TernaryBroadcastType::SCALAR_BCAST),
            "Unsupported broadcast type for TST operation. scalar broadcast for TST requires SCALAR_A_BCAST or "
            "SCALAR_B_BCAST");
    }

    if (!input_a.is_sharded()) {
        TT_FATAL(
            input_a.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Ternary operation requires Interleaved memory layout when working with non-sharded input tensor. Input "
            "memory layout: `{}`",
            static_cast<int>(input_a.memory_config().memory_layout()));
    }

    const auto require_tile = [](const Tensor& tensor, const char* name) {
        TT_FATAL(
            tensor.layout() == Layout::TILE,
            "Ternary operation requires {} to be in Tile layout. {} layout: {}",
            name,
            name,
            tensor.layout());
    };
    require_tile(input_a, "input_a");
    if (input_b.has_value()) {
        require_tile(*input_b, "input_b");
    }
    if (input_c.has_value()) {
        require_tile(*input_c, "input_c");
    }

    if (optional_output_tensor.has_value()) {
        const auto computed_output_shape = compute_output_logical_shape(args, tensor_args);
        const auto optional_output_tensor_shape = optional_output_tensor.value().logical_shape();
        TT_FATAL(
            optional_output_tensor_shape == computed_output_shape,
            "When preallocted output tensor is used, Ternary operation requires its shape to match the computed "
            "shape. Computed shape: {}, Shape in preallocated output tensor: {}",
            computed_output_shape,
            optional_output_tensor_shape);

        require_tile(*optional_output_tensor, "the output tensor");
    }

    // SNAKE_BETA-specific validation
    if (args.ternary_op_type == TernaryOpType::SNAKE_BETA) {
        const auto& a = tensor_args.input_tensor_a;
        TT_FATAL(
            tensor_args.input_tensor_b.has_value() && tensor_args.input_tensor_c.has_value(),
            "snake_beta requires alpha and beta tensors");
        const auto& alpha = tensor_args.input_tensor_b.value();
        const auto& beta = tensor_args.input_tensor_c.value();

        TT_FATAL(
            args.ternary_variant == TernaryVariant::TTT,
            "snake_beta v1 supports only TTT variant (tensor alpha and tensor beta)");

        TT_FATAL(
            a.dtype() == DataType::BFLOAT16 || a.dtype() == DataType::FLOAT32,
            "snake_beta supports only BFLOAT16 or FLOAT32, got {}",
            a.dtype());
        TT_FATAL(
            alpha.dtype() == a.dtype() && beta.dtype() == a.dtype(),
            "snake_beta requires alpha.dtype == beta.dtype == input.dtype");

        TT_FATAL(
            a.layout() == Layout::TILE && alpha.layout() == Layout::TILE && beta.layout() == Layout::TILE,
            "snake_beta requires tile layout for all inputs");

        TT_FATAL(
            a.logical_shape().rank() >= 2,
            "snake_beta requires input rank >= 2, got rank {} (shape {})",
            a.logical_shape().rank(),
            a.logical_shape());

        TT_FATAL(
            alpha.logical_shape() == beta.logical_shape(),
            "snake_beta requires alpha.shape == beta.shape, got {} vs {}",
            alpha.logical_shape(),
            beta.logical_shape());

        const auto& a_shape = a.logical_shape();
        const auto& ab_shape = alpha.logical_shape();
        TT_FATAL(
            a_shape[-1] == ab_shape[-1],
            "snake_beta requires input.W == alpha.W, got {} vs {}",
            a_shape[-1],
            ab_shape[-1]);

        // v1: alpha/beta must match input exactly, or have non-1 size only on the last dim.
        const bool ab_matches_input = (ab_shape == a_shape);
        if (!ab_matches_input) {
            for (int i = 0; i + 1 < static_cast<int>(ab_shape.rank()); ++i) {
                TT_FATAL(
                    ab_shape[i] == 1,
                    "snake_beta v1 requires alpha/beta to either match input shape exactly or have non-1 size only on "
                    "the last dim (got dim {} = {})",
                    i,
                    ab_shape[i]);
            }
        }

        using BT = TernaryBroadcastType;
        TT_FATAL(
            args.broadcast_type == BT::NONE || args.broadcast_type == BT::ROW_BCAST ||
                args.broadcast_type == BT::OUTER_BCAST,
            "snake_beta v1 supports only NONE/ROW_BCAST/OUTER_BCAST, got {}",
            static_cast<int>(args.broadcast_type));
    }
}

tt::tt_metal::TensorSpec TernaryDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.optional_output_tensor.has_value()) {
        return tensor_args.optional_output_tensor->tensor_spec();
    }

    auto output_layout = Layout::TILE;
    if (args.memory_config.is_sharded()) {
        output_layout = tensor_args.input_tensor_a.layout();
    }

    const auto output_shape = compute_output_logical_shape(args, tensor_args);

    if (args.broadcast_type == TernaryBroadcastType::NONE && !args.memory_config.is_sharded()) {
        // Early return for NONE broadcast with non-sharded memory config
        return tt::tt_metal::TensorSpec(
            output_shape, tt::tt_metal::TensorLayout(args.dtype.value(), output_layout, args.memory_config));
    }

    if (args.memory_config.is_sharded() && !args.memory_config.shard_spec().has_value() &&
        args.memory_config.nd_shard_spec().has_value()) {
        return tt::tt_metal::TensorSpec(
            output_shape, TensorLayout(args.dtype.value(), PageConfig(output_layout), args.memory_config));
    }

    if (args.memory_config.is_sharded()) {
        const auto& memory_layout = args.memory_config.memory_layout();
        const auto& buffer_type = args.memory_config.buffer_type();
        auto shard_spec_opt = args.memory_config.shard_spec();

        // If no shard spec is provided, inherit from input tensor
        if (!shard_spec_opt.has_value()) {
            const auto& padded_out_shape =
                tensor_args.input_tensor_a.tensor_spec().tensor_layout().compute_padded_shape(output_shape);
            if (tensor_args.input_tensor_a.shard_spec().has_value()) {
                // Adjust shard spec from input A to match output shape
                shard_spec_opt = adjust_to_shape(
                    *tensor_args.input_tensor_a.memory_config().shard_spec(),
                    tensor_args.input_tensor_a.padded_shape(),
                    padded_out_shape);
            } else if (tensor_args.input_tensor_b.has_value() && tensor_args.input_tensor_b->shard_spec().has_value()) {
                // Adjust shard spec from input B to match output shape
                shard_spec_opt = adjust_to_shape(
                    *tensor_args.input_tensor_b->memory_config().shard_spec(),
                    tensor_args.input_tensor_b->padded_shape(),
                    padded_out_shape);
            } else if (tensor_args.input_tensor_c.has_value() && tensor_args.input_tensor_c->shard_spec().has_value()) {
                // Adjust shard spec from input C to match output shape
                shard_spec_opt = adjust_to_shape(
                    *tensor_args.input_tensor_c->memory_config().shard_spec(),
                    tensor_args.input_tensor_c->padded_shape(),
                    padded_out_shape);
            } else {
                shard_spec_opt = generate_shard_spec_specless(
                    tensor_args.input_tensor_a, padded_out_shape, memory_layout, output_layout);
            }
        }

        return tt::tt_metal::TensorSpec(
            output_shape,
            TensorLayout(
                args.dtype.value(),
                PageConfig(output_layout),
                MemoryConfig(memory_layout, buffer_type, shard_spec_opt)));
    }

    // If not sharded, use the memory config from attributes
    return tt::tt_metal::TensorSpec(
        output_shape, tt::tt_metal::TensorLayout(args.dtype.value(), output_layout, args.memory_config));
}

Tensor TernaryDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.optional_output_tensor.has_value()) {
        return *tensor_args.optional_output_tensor;
    }
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input_tensor_a.device());
}

namespace {
// Sharded common_runtime_args bake tensor_shape_in_pages at build and are never rewritten on hit.
std::optional<tt::tt_metal::Shape> sharded_tensor_shape_in_pages(const tt::tt_metal::TensorSpec& spec) {
    if (!spec.memory_config().is_sharded()) {
        return std::nullopt;
    }
    // By value: buffer_distribution_spec() returns a ref INTO this temporary; binding it dangles.
    const auto sharding_args = spec.compute_buffer_sharding_args();
    const auto& distribution_spec = sharding_args.buffer_distribution_spec();
    if (!distribution_spec.has_value()) {
        return std::nullopt;
    }
    return distribution_spec->tensor_shape_in_pages();
}

// Prefer Buffer's spec (set_page_size/set_shard_spec reset it while TensorSpec keeps a stale copy).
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
}  // namespace

// Shape-blind key: interleaved reuses one entry (per-core args re-derive on hit); sharded keys on accessor radix.
// scalar_input_a/b are excluded here and re-applied via get_dynamic_runtime_args on cache hit.
// One call, variant rides in `args`; std::nullopt for the absent operand distinguishes TTS/TST from TTT.
ttsl::hash::hash_t TernaryDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_a = tensor_args.input_tensor_a;
    const auto& input_b = tensor_args.input_tensor_b;
    const auto& input_c = tensor_args.input_tensor_c;

    TT_FATAL(is_device_tensor(input_a), "Unexpected Tensor type {}", input_a.storage_type());
    if (input_b.has_value()) {
        TT_FATAL(is_device_tensor(*input_b), "Unexpected Tensor type {}", input_b->storage_type());
    }
    if (input_c.has_value()) {
        TT_FATAL(is_device_tensor(*input_c), "Unexpected Tensor type {}", input_c->storage_type());
    }

    const auto output_spec = compute_output_specs(args, tensor_args);
    const auto shard_volumes = get_shard_volumes(
        input_a.tensor_spec(),
        input_b.has_value() ? std::optional{input_b->tensor_spec()} : std::nullopt,
        input_c.has_value() ? std::optional{input_c->tensor_spec()} : std::nullopt,
        output_spec);

    // Broadcast key of an input: its logical W, and whether its logical H is 1. A single row is broadcast along H;
    // any other H runs the same program, so the row count itself stays out of the hash.
    const auto broadcast_key = [](const Tensor& t) {
        const auto& s = t.logical_shape();
        const uint32_t h = s.rank() >= 2 ? s[-2] : 1u;
        return std::pair<uint32_t, uint32_t>{h == 1 ? 1u : 0u, s[-1]};
    };

    // Same broadcast key can still differ in alignment or tile.
    const auto alignment = [](const Tensor& t) { return t.tensor_spec().tensor_layout().get_alignment(); };

    return tt::tt_metal::operation::hash_operation<TernaryDeviceOperation>(
        args,
        input_a.dtype(),
        input_a.memory_config(),
        broadcast_key(input_a),
        alignment(input_a),
        input_a.tensor_spec().tile(),
        input_b.has_value() ? std::optional<DataType>{input_b->dtype()} : std::nullopt,
        input_b.has_value() ? std::optional<MemoryConfig>{input_b->memory_config()} : std::nullopt,
        input_b.has_value() ? std::optional{broadcast_key(*input_b)} : std::nullopt,
        input_b.has_value() ? std::optional{alignment(*input_b)} : std::nullopt,
        input_b.has_value() ? std::optional{input_b->tensor_spec().tile()} : std::nullopt,
        input_c.has_value() ? std::optional<DataType>{input_c->dtype()} : std::nullopt,
        input_c.has_value() ? std::optional<MemoryConfig>{input_c->memory_config()} : std::nullopt,
        input_c.has_value() ? std::optional{broadcast_key(*input_c)} : std::nullopt,
        input_c.has_value() ? std::optional{alignment(*input_c)} : std::nullopt,
        input_c.has_value() ? std::optional{input_c->tensor_spec().tile()} : std::nullopt,
        shard_volumes,
        sharded_tensor_shape_in_pages(input_a),
        input_b.has_value() ? sharded_tensor_shape_in_pages(*input_b) : std::nullopt,
        input_c.has_value() ? sharded_tensor_shape_in_pages(*input_c) : std::nullopt,
        sharded_tensor_shape_in_pages(output_spec),
        output_spec.data_type(),
        output_spec.tensor_layout().get_alignment(),
        output_spec.tile());
}

bool TernaryDeviceOperation::skip_launch(
    const operation_attributes_t& /*attributes*/,
    const tensor_args_t& /*tensor_args*/,
    const tensor_return_value_t& tensor_return_value) {
    return tensor_return_value.logical_shape().volume() == 0;
}

}  // namespace ttnn::operations::ternary

namespace ttnn::prim {

namespace {

using ttnn::operations::binary_ng::OperandGrid;

// The ternary readers walk every operand by the output's tile grid, broadcast or not. Called once
// output_needs_temporary is false, so an output with whole padding tiles has the same grid as every operand.
Tensor rebuild_if_needed(
    const Tensor& operand,
    const ttnn::Shape& output_shape,
    const std::optional<Tensor>& output,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    namespace dm = ttnn::operations::data_movement;
    if (output.has_value() && dm::has_non_default_tile_padding(*output)) {
        return operand;
    }
    return ttnn::operations::binary_ng::operand_needs_rebuild(operand, output_shape, OperandGrid::Output)
               ? dm::with_default_tile_padding(operand, sub_core_grids)
               : operand;
}

}  // namespace

ttnn::operations::ternary::TernaryDeviceOperation::tensor_return_value_t ternary(
    ttnn::operations::ternary::TernaryOpType op_type,
    const Tensor& input_a_arg,
    const Tensor& input_b_arg,
    const Tensor& input_c_arg,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const bool fast_interpolate) {
    if (ttnn::operations::binary_ng::output_needs_temporary(
            optional_output_tensor, {&input_a_arg, &input_b_arg, &input_c_arg})) {
        return ttnn::operations::binary_ng::write_padded_output(
            *optional_output_tensor, sub_core_grids, [&](const Tensor& temporary) {
                return ternary(
                    op_type,
                    input_a_arg,
                    input_b_arg,
                    input_c_arg,
                    output_dtype,
                    memory_config,
                    temporary,
                    sub_core_grids,
                    fast_interpolate);
            });
    }
    const auto output_shape = ttnn::operations::ternary::compute_broadcasted_output_ternary(
        input_a_arg.logical_shape(), input_b_arg.logical_shape(), input_c_arg.logical_shape());
    const Tensor input_a = rebuild_if_needed(input_a_arg, output_shape, optional_output_tensor, sub_core_grids);
    const Tensor input_b = rebuild_if_needed(input_b_arg, output_shape, optional_output_tensor, sub_core_grids);
    const Tensor input_c = rebuild_if_needed(input_c_arg, output_shape, optional_output_tensor, sub_core_grids);
    using OperationType = ttnn::operations::ternary::TernaryDeviceOperation;

    ttnn::operations::ternary::TernaryBroadcastType broadcast_type = ttnn::operations::ternary::get_broadcast_type(
        input_a.logical_shape(), input_b.logical_shape(), input_c.logical_shape());

    MemoryConfig mem_config_actual = ttnn::operations::ternary::resolve_mem_config_actual(
        input_a, &input_b, &input_c, output_shape, memory_config, optional_output_tensor);

    OperationType::operation_attributes_t attributes{
        .ternary_op_type = op_type,
        .ternary_variant = ttnn::operations::ternary::TernaryVariant::TTT,
        .broadcast_type = broadcast_type,
        .memory_config = mem_config_actual,
        .input_dtype = input_a.dtype(),
        .worker_grid = ttnn::operations::ternary::get_worker_grid(
            input_a, &input_b, &input_c, optional_output_tensor, memory_config, sub_core_grids, mem_config_actual),
        .dtype = op_type == ttnn::operations::ternary::TernaryOpType::WHERE ? output_dtype.value_or(input_b.dtype())
                                                                            : output_dtype.value_or(input_a.dtype()),
        .compute_kernel_config = std::nullopt,
        .sub_core_grids = sub_core_grids,
        .scalar_input_a = std::nullopt,
        .scalar_input_b = std::nullopt,
        .fast_interpolate = fast_interpolate,
    };

    OperationType::tensor_args_t args{
        .input_tensor_a = input_a,
        .input_tensor_b = input_b,
        .input_tensor_c = input_c,
        .optional_output_tensor = optional_output_tensor};

    return ttnn::device_operation::launch<OperationType>(attributes, args);
}

ttnn::operations::ternary::TernaryDeviceOperation::tensor_return_value_t ternary(
    ttnn::operations::ternary::TernaryOpType op_type,
    const Tensor& input_a_arg,
    const Tensor& input_b_arg,
    const Tensor& input_c_arg,
    ttnn::operations::ternary::ScalarVariant scalar,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    if (ttnn::operations::binary_ng::output_needs_temporary(
            optional_output_tensor, {&input_a_arg, &input_b_arg, &input_c_arg})) {
        return ttnn::operations::binary_ng::write_padded_output(
            *optional_output_tensor, sub_core_grids, [&](const Tensor& temporary) {
                return ternary(
                    op_type,
                    input_a_arg,
                    input_b_arg,
                    input_c_arg,
                    scalar,
                    output_dtype,
                    memory_config,
                    temporary,
                    sub_core_grids);
            });
    }
    const auto output_shape = ttnn::operations::ternary::compute_broadcasted_output_ternary(
        input_a_arg.logical_shape(), input_b_arg.logical_shape(), input_c_arg.logical_shape());
    const Tensor input_a = rebuild_if_needed(input_a_arg, output_shape, optional_output_tensor, sub_core_grids);
    const Tensor input_b = rebuild_if_needed(input_b_arg, output_shape, optional_output_tensor, sub_core_grids);
    const Tensor input_c = rebuild_if_needed(input_c_arg, output_shape, optional_output_tensor, sub_core_grids);
    using OperationType = ttnn::operations::ternary::TernaryDeviceOperation;

    TT_FATAL(
        op_type == ttnn::operations::ternary::TernaryOpType::ADDCMUL ||
            op_type == ttnn::operations::ternary::TernaryOpType::ADDCDIV,
        "This variant with scalar parameter is only supported for ADDCMUL and ADDCDIV operations");

    ttnn::operations::ternary::TernaryBroadcastType broadcast_type = ttnn::operations::ternary::get_broadcast_type(
        input_a.logical_shape(), input_b.logical_shape(), input_c.logical_shape());

    MemoryConfig mem_config_actual = ttnn::operations::ternary::resolve_mem_config_actual(
        input_a, &input_b, &input_c, output_shape, memory_config, optional_output_tensor);

    OperationType::operation_attributes_t attributes{
        .ternary_op_type = op_type,
        .ternary_variant = ttnn::operations::ternary::TernaryVariant::TTT,
        .broadcast_type = broadcast_type,
        .memory_config = mem_config_actual,
        .input_dtype = input_a.dtype(),
        .worker_grid = ttnn::operations::ternary::get_worker_grid(
            input_a, &input_b, &input_c, optional_output_tensor, memory_config, sub_core_grids, mem_config_actual),
        .dtype = op_type == ttnn::operations::ternary::TernaryOpType::WHERE ? output_dtype.value_or(input_b.dtype())
                                                                            : output_dtype.value_or(input_a.dtype()),
        .compute_kernel_config = std::nullopt,
        .sub_core_grids = sub_core_grids,
        .scalar_input_a = scalar,
        .scalar_input_b = std::nullopt,
    };

    OperationType::tensor_args_t args{
        .input_tensor_a = input_a,
        .input_tensor_b = input_b,
        .input_tensor_c = input_c,
        .optional_output_tensor = optional_output_tensor};

    return ttnn::device_operation::launch<OperationType>(attributes, args);
}

ttnn::operations::ternary::TernaryDeviceOperation::tensor_return_value_t ternary(
    ttnn::operations::ternary::TernaryOpType op_type,
    const Tensor& input_a_arg,
    const Tensor& input_b_arg,
    float scalar_c,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const bool fast_interpolate) {
    if (ttnn::operations::binary_ng::output_needs_temporary(optional_output_tensor, {&input_a_arg, &input_b_arg})) {
        return ttnn::operations::binary_ng::write_padded_output(
            *optional_output_tensor, sub_core_grids, [&](const Tensor& temporary) {
                return ternary(
                    op_type,
                    input_a_arg,
                    input_b_arg,
                    scalar_c,
                    output_dtype,
                    memory_config,
                    temporary,
                    sub_core_grids,
                    fast_interpolate);
            });
    }
    const auto output_shape = ttnn::operations::ternary::compute_broadcasted_output_binary(
        input_a_arg.logical_shape(), input_b_arg.logical_shape());
    const Tensor input_a = rebuild_if_needed(input_a_arg, output_shape, optional_output_tensor, sub_core_grids);
    const Tensor input_b = rebuild_if_needed(input_b_arg, output_shape, optional_output_tensor, sub_core_grids);
    using OperationType = ttnn::operations::ternary::TernaryDeviceOperation;

    ttnn::operations::ternary::TernaryBroadcastType broadcast_type =
        ttnn::operations::ternary::get_broadcast_type(input_a.logical_shape(), input_b.logical_shape());

    MemoryConfig mem_config_actual = ttnn::operations::ternary::resolve_mem_config_actual(
        input_a, &input_b, nullptr, output_shape, memory_config, optional_output_tensor);

    OperationType::operation_attributes_t attributes{
        .ternary_op_type = op_type,
        .ternary_variant = ttnn::operations::ternary::TernaryVariant::TTS,
        .broadcast_type = broadcast_type,
        .memory_config = mem_config_actual,
        .input_dtype = input_a.dtype(),
        .worker_grid = ttnn::operations::ternary::get_worker_grid(
            input_a, &input_b, nullptr, optional_output_tensor, memory_config, sub_core_grids, mem_config_actual),
        .dtype = output_dtype.value_or(input_b.dtype()),
        .compute_kernel_config = std::nullopt,
        .sub_core_grids = sub_core_grids,
        .scalar_input_b = ttnn::operations::ternary::ScalarVariant(scalar_c),
        .fast_interpolate = fast_interpolate,
    };

    OperationType::tensor_args_t args{
        .input_tensor_a = input_a,
        .input_tensor_b = input_b,
        .input_tensor_c = std::nullopt,
        .optional_output_tensor = optional_output_tensor};

    return ttnn::device_operation::launch<OperationType>(attributes, args);
}

ttnn::operations::ternary::TernaryDeviceOperation::tensor_return_value_t ternary(
    ttnn::operations::ternary::TernaryOpType op_type,
    const Tensor& input_a_arg,
    float scalar_b,
    const Tensor& input_c_arg,
    const std::optional<const DataType>& output_dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    if (ttnn::operations::binary_ng::output_needs_temporary(optional_output_tensor, {&input_a_arg, &input_c_arg})) {
        return ttnn::operations::binary_ng::write_padded_output(
            *optional_output_tensor, sub_core_grids, [&](const Tensor& temporary) {
                return ternary(
                    op_type,
                    input_a_arg,
                    scalar_b,
                    input_c_arg,
                    output_dtype,
                    memory_config,
                    temporary,
                    sub_core_grids);
            });
    }
    const auto output_shape = ttnn::operations::ternary::compute_broadcasted_output_binary(
        input_a_arg.logical_shape(), input_c_arg.logical_shape());
    const Tensor input_a = rebuild_if_needed(input_a_arg, output_shape, optional_output_tensor, sub_core_grids);
    const Tensor input_c = rebuild_if_needed(input_c_arg, output_shape, optional_output_tensor, sub_core_grids);
    using OperationType = ttnn::operations::ternary::TernaryDeviceOperation;

    ttnn::operations::ternary::TernaryBroadcastType broadcast_type =
        ttnn::operations::ternary::get_broadcast_type(input_a.logical_shape(), input_c.logical_shape());

    MemoryConfig mem_config_actual = ttnn::operations::ternary::resolve_mem_config_actual(
        input_a, nullptr, &input_c, output_shape, memory_config, optional_output_tensor);

    OperationType::operation_attributes_t attributes{
        .ternary_op_type = op_type,
        .ternary_variant = ttnn::operations::ternary::TernaryVariant::TST,
        .broadcast_type = broadcast_type,
        .memory_config = mem_config_actual,
        .input_dtype = input_a.dtype(),
        .worker_grid = ttnn::operations::ternary::get_worker_grid(
            input_a, nullptr, &input_c, optional_output_tensor, memory_config, sub_core_grids, mem_config_actual),
        .dtype = output_dtype.value_or(input_c.dtype()),
        .compute_kernel_config = std::nullopt,
        .sub_core_grids = sub_core_grids,
        .scalar_input_a = ttnn::operations::ternary::ScalarVariant(scalar_b),
    };

    OperationType::tensor_args_t args{
        .input_tensor_a = input_a,
        .input_tensor_b = std::nullopt,
        .input_tensor_c = input_c,
        .optional_output_tensor = optional_output_tensor};

    return ttnn::device_operation::launch<OperationType>(attributes, args);
}

}  // namespace ttnn::prim

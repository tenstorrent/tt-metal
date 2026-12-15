// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "minimal_matmul_device_operation.hpp"
#include "minimal_matmul_program_factory.hpp"

#include <tt-metalium/math.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {
void MinimalMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& act_tensor = tensor_args.input_tensor;
    const auto& weight_tensor = tensor_args.weight_tensor;
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const Tensor* bias_ptr = has_bias ? &tensor_args.bias_tensor.value() : nullptr;
    const auto& config = operation_attributes.config;

    // Basic device/storage checks
    TT_FATAL(
        act_tensor.storage_type() == StorageType::DEVICE && weight_tensor.storage_type() == StorageType::DEVICE,
        "minimal_matmul operands must be on device");
    TT_FATAL(act_tensor.device() == weight_tensor.device(), "minimal_matmul inputs must reside on the same device");
    TT_FATAL(
        act_tensor.buffer() != nullptr && weight_tensor.buffer() != nullptr,
        "minimal_matmul inputs must be allocated in device buffers");
    if (has_bias) {
        const auto& bias_tensor = *bias_ptr;
        TT_FATAL(bias_tensor.storage_type() == StorageType::DEVICE, "minimal_matmul bias must be on device");
        TT_FATAL(bias_tensor.device() == act_tensor.device(), "minimal_matmul bias must be on the same device");
        TT_FATAL(bias_tensor.buffer() != nullptr, "minimal_matmul bias must be allocated in a device buffer");
    }

    // Layout requirements: all inputs must be TILE layout
    TT_FATAL(
        act_tensor.layout() == Layout::TILE && weight_tensor.layout() == Layout::TILE,
        "minimal_matmul requires TILE layout for activation and weight");
    if (has_bias) {
        TT_FATAL(bias_ptr->layout() == Layout::TILE, "minimal_matmul requires TILE layout for bias");
    }

    // DType constraints: support BFLOAT16, BFLOAT8_B, BFLOAT4_B and FLOAT32
    auto dtype_supported = [](tt::tt_metal::DataType dt) {
        return dt == DataType::BFLOAT16 || dt == DataType::BFLOAT8_B || dt == DataType::BFLOAT4_B ||
               dt == DataType::FLOAT32;
    };
    TT_FATAL(
        dtype_supported(act_tensor.dtype()) && dtype_supported(weight_tensor.dtype()),
        "minimal_matmul supports only BFLOAT16, BFLOAT8_B, BFLOAT4_B, and FLOAT32 for inputs");

    // Bias dtype constraint, if present
    if (has_bias) {
        TT_FATAL(
            dtype_supported(bias_ptr->dtype()),
            "minimal_matmul supports only BFLOAT16, BFLOAT8_B, and BFLOAT4_B for bias");
    }

    // Shape constraints
    const auto& a_logical = act_tensor.logical_shape();
    const auto& w_logical = weight_tensor.logical_shape();
    TT_FATAL(a_logical.rank() >= 2 && w_logical.rank() >= 2, "minimal_matmul expects rank >= 2 tensors");

    // Allow upper-dim broadcasting on activation (LHS): activation may have arbitrary upper dims
    for (int i = 0; i < static_cast<int>(w_logical.rank()) - 2; ++i) {
        TT_FATAL(w_logical[i] == 1, "minimal_matmul weight must have 1 in all dims < -2");
    }

    const uint32_t M = a_logical[-2];
    const uint32_t K_raw = a_logical[-1];
    const uint32_t K_w = w_logical[-2];
    const uint32_t N = w_logical[-1];
    const bool fuse_concat_heads =
        (!tensor_args.optional_input_tensor.has_value() && a_logical.rank() == 4 && a_logical[1] > 1 &&
         K_raw * a_logical[1] == K_w);
    const uint32_t K = fuse_concat_heads ? K_w : K_raw;

    if (tensor_args.optional_input_tensor.has_value()) {
        // Fused concat: in0's K = input_tensor (prefix) + optional_input_tensor (suffix); the split
        // point is input_tensor's K width. The two sources must be concatenable on K (differ only on
        // the last axis) and their K's must sum to the weight's K (weight stacked [W_prefix; W_suffix]).
        const auto& second_input = tensor_args.optional_input_tensor.value();
        TT_FATAL(
            second_input.device() == act_tensor.device(),
            "minimal_matmul fused concat: second input must be on the same device as activation");
        // The suffix is read tile-by-tile through the same in0 path (in3), so it must be TILE layout
        // and share the activation's dtype (the in0 reads use the activation's tile size for both
        // sources — a differing dtype would read the wrong number of bytes per tile).
        TT_FATAL(
            second_input.layout() == Layout::TILE, "minimal_matmul fused concat requires TILE layout for second input");
        TT_FATAL(
            dtype_supported(second_input.dtype()),
            "minimal_matmul fused concat supports only BFLOAT16, BFLOAT8_B, BFLOAT4_B, and FLOAT32 for second input");
        TT_FATAL(
            second_input.dtype() == act_tensor.dtype(),
            "minimal_matmul fused concat: second-input dtype ({}) must match activation dtype ({})",
            second_input.dtype(),
            act_tensor.dtype());
        const auto& opt_logical = second_input.logical_shape();
        TT_FATAL(
            opt_logical.rank() == a_logical.rank(),
            "minimal_matmul fused concat: second-input rank ({}) must match input rank ({})",
            opt_logical.rank(),
            a_logical.rank());
        for (int i = 0; i < static_cast<int>(a_logical.rank()) - 1; ++i) {
            TT_FATAL(
                opt_logical[i] == a_logical[i],
                "minimal_matmul fused concat: inputs must differ only on the K (last) axis; dim {} "
                "differs (input={}, second={})",
                i,
                a_logical[i],
                opt_logical[i]);
        }
        // Seam lands at prefix's padded-K tile boundary: weight must be per-segment tile-padded.
        const uint32_t prefix_padded_K = act_tensor.padded_shape()[-1];
        const uint32_t suffix_padded_K = second_input.padded_shape()[-1];
        const uint32_t weight_padded_K = weight_tensor.padded_shape()[-2];
        TT_FATAL(
            prefix_padded_K + suffix_padded_K == weight_padded_K,
            "minimal_matmul fused concat: prefix_padded_K({}) + suffix_padded_K({}) must equal "
            "weight_padded_K({}) — use prepare_weight_for_concatenated_input to build the weight.",
            prefix_padded_K,
            suffix_padded_K,
            weight_padded_K);
    } else {
        TT_FATAL(K == K_w, "minimal_matmul inner dimensions must match, got K={} and K_w={}", K, K_w);
    }
    TT_FATAL(M > 0 && K > 0 && N > 0, "minimal_matmul dimensions must be positive");

    // Validate chunks and dim parameters
    const int32_t chunks = operation_attributes.chunks;
    const int32_t dim = operation_attributes.dim;
    TT_FATAL(chunks >= 1, "minimal_matmul requires chunks >= 1, got chunks={}", chunks);
    // dim == -1: standard split along last dim; dim < -1: fused split-heads with H = -dim
    TT_FATAL(dim <= -1, "minimal_matmul currently only supports dim<=-1, got dim={}", dim);

    // Validate fused SwiGLU constraints. The weight packs gate/up tile-pairs along N, so
    // its width must be an even number of tiles; the matmul output collapses each pair to
    // one tile (silu(gate)*up).
    if (operation_attributes.fuse_swiglu) {
        TT_FATAL(
            !operation_attributes.fused_activation.has_value(),
            "minimal_matmul cannot combine fuse_swiglu with a unary fused_activation");
        TT_FATAL(
            !operation_attributes.fused_ternary_scalar.has_value(),
            "minimal_matmul cannot combine fuse_swiglu with fused ternary (addcmul)");
        TT_FATAL(
            N % (2 * tt::constants::TILE_WIDTH) == 0,
            "minimal_matmul fuse_swiglu requires weight width N={} to be a multiple of 2*TILE_WIDTH={}",
            N,
            2 * tt::constants::TILE_WIDTH);
        // For chunked split each chunk must hold whole gate/up pairs, so the per-chunk weight
        // width must be a multiple of 2 tiles (the output per-chunk width is a multiple of 1 tile).
        TT_FATAL(
            (N / chunks) % (2 * tt::constants::TILE_WIDTH) == 0,
            "minimal_matmul fuse_swiglu requires per-chunk weight width N/chunks={} to be a multiple of "
            "2*TILE_WIDTH={}",
            N / chunks,
            2 * tt::constants::TILE_WIDTH);
    }

    if (chunks > 1) {
        // Validate N is divisible by chunks
        TT_FATAL(N % chunks == 0, "Output width N={} must be divisible by chunks={}", N, chunks);

        // Validate each chunk is tile-aligned
        const uint32_t N_per_chunk = N / chunks;
        TT_FATAL(
            N_per_chunk % tt::constants::TILE_WIDTH == 0,
            "Each chunk size N/chunks={} must be a multiple of TILE_WIDTH={}",
            N_per_chunk,
            tt::constants::TILE_WIDTH);
    }

    if (has_bias) {
        const auto& b_logical = bias_ptr->logical_shape();
        TT_FATAL(b_logical.rank() >= 1, "minimal_matmul bias must have rank >= 1");
        // All dims except the last must be 1 (i.e., shape is [..., 1, N])
        for (int i = 0; i < static_cast<int>(b_logical.rank()) - 1; ++i) {
            TT_FATAL(b_logical[i] == 1, "minimal_matmul bias must be 1 in all dims except the last");
        }
        TT_FATAL(b_logical[-1] == N, "minimal_matmul bias last dimension must equal N ({}), got {}", N, b_logical[-1]);
    }

    // Tile alignment checks (implicitly guaranteed by TILE layout, but assert inner two dims are tile-aligned)
    const auto& a_padded = act_tensor.padded_shape();
    const auto& w_padded = weight_tensor.padded_shape();
    TT_FATAL(
        a_padded[-2] % TILE_HEIGHT == 0 && a_padded[-1] % TILE_WIDTH == 0,
        "minimal_matmul activation must be tile-aligned");
    TT_FATAL(
        w_padded[-2] % TILE_HEIGHT == 0 && w_padded[-1] % TILE_WIDTH == 0,
        "minimal_matmul weight must be tile-aligned");
    if (has_bias) {
        const auto& b_padded = bias_ptr->padded_shape();
        TT_FATAL(b_padded[-1] % TILE_WIDTH == 0, "minimal_matmul bias last dimension must be tile-aligned");
    }

    // Validate fused ternary tensors if present
    bool has_fused_ternary = operation_attributes.fused_ternary_scalar.has_value();
    if (has_fused_ternary) {
        TT_FATAL(
            tensor_args.fused_ternary_input_a.has_value() && tensor_args.fused_ternary_input_b.has_value(),
            "If fused_ternary_scalar is provided, both fused_ternary_input_a and fused_ternary_input_b must be "
            "provided");

        TT_FATAL(
            !operation_attributes.fused_activation.has_value(),
            "minimal_matmul does not support using fused_activation together with ternary inputs "
            "(dit_minimal_matmul_addcmul_fused). "
            "Please use either fused_activation or ternary inputs, not both.");

        const auto& ternary_a = tensor_args.fused_ternary_input_a.value();
        const auto& ternary_b = tensor_args.fused_ternary_input_b.value();

        TT_FATAL(ternary_a.storage_type() == StorageType::DEVICE, "fused_ternary_input_a must be on device");
        TT_FATAL(ternary_b.storage_type() == StorageType::DEVICE, "fused_ternary_input_b must be on device");
        TT_FATAL(ternary_a.device() == act_tensor.device(), "fused_ternary_input_a must be on same device");
        TT_FATAL(ternary_b.device() == act_tensor.device(), "fused_ternary_input_b must be on same device");
        TT_FATAL(ternary_a.buffer() != nullptr, "fused_ternary_input_a must be allocated");
        TT_FATAL(ternary_b.buffer() != nullptr, "fused_ternary_input_b must be allocated");

        TT_FATAL(ternary_a.layout() == Layout::TILE, "fused_ternary_input_a must be TILE layout");
        TT_FATAL(ternary_b.layout() == Layout::TILE, "fused_ternary_input_b must be TILE layout");

        TT_FATAL(
            dtype_supported(ternary_a.dtype()) && dtype_supported(ternary_b.dtype()),
            "fused_ternary tensors must have supported dtypes");

        const auto& ternary_a_logical = ternary_a.logical_shape();
        const auto& ternary_b_logical = ternary_b.logical_shape();

        // ternary_a matches output [M, N], ternary_b is broadcast [1, N]
        TT_FATAL(
            ternary_a_logical[-2] == M && ternary_a_logical[-1] == N,
            "fused_ternary_input_a shape must match output [M={}, N={}], got [{}, {}]",
            M,
            N,
            ternary_a_logical[-2],
            ternary_a_logical[-1]);
        TT_FATAL(
            (ternary_b_logical[-2] == 1 || ternary_b_logical[-2] == M) && ternary_b_logical[-1] == N,
            "fused_ternary_input_b shape must be [1, N={}] (broadcast) or [M={}, N={}] (full), got [{}, {}]",
            N,
            M,
            N,
            ternary_b_logical[-2],
            ternary_b_logical[-1]);
    } else if (tensor_args.fused_ternary_input_a.has_value()) {
        TT_FATAL(
            !tensor_args.fused_ternary_input_b.has_value(),
            "fused_ternary_input_b cannot be set without fused_ternary_scalar");
        TT_FATAL(
            !operation_attributes.fused_activation.has_value() && !operation_attributes.fuse_swiglu,
            "minimal_matmul fused residual cannot be combined with fused_activation or fuse_swiglu");
        TT_FATAL(chunks == 1, "minimal_matmul fused residual requires chunks == 1");
        const auto& res = tensor_args.fused_ternary_input_a.value();
        TT_FATAL(res.storage_type() == StorageType::DEVICE && res.buffer() != nullptr, "residual_tensor must be on device");
        TT_FATAL(res.device() == act_tensor.device(), "residual_tensor must be on same device");
        TT_FATAL(res.layout() == Layout::TILE, "residual_tensor must be TILE layout");
        TT_FATAL(dtype_supported(res.dtype()), "residual_tensor must have supported dtype");
        const auto& res_logical = res.logical_shape();
        TT_FATAL(
            res_logical[-2] == M && res_logical[-1] == N,
            "residual_tensor shape must match output [..., M={}, N={}], got [..., {}, {}]",
            M,
            N,
            res_logical[-2],
            res_logical[-1]);
    }

    if (operation_attributes.fuse_rmsnorm) {
        TT_FATAL(tensor_args.norm_weight.has_value(), "minimal_matmul fuse_rmsnorm requires norm_weight");
        TT_FATAL(chunks == 1 && !operation_attributes.fuse_swiglu && !operation_attributes.fused_activation.has_value() &&
                     !operation_attributes.fused_ternary_scalar.has_value(),
                 "minimal_matmul fuse_rmsnorm requires chunks==1 and no activation/swiglu/ternary");
        const auto& nw = tensor_args.norm_weight.value();
        TT_FATAL(nw.storage_type() == StorageType::DEVICE && nw.buffer() != nullptr && nw.layout() == Layout::TILE,
                 "norm_weight must be a TILE tensor on device");
        TT_FATAL(nw.logical_shape()[-1] == N, "norm_weight width must equal N ({}), got {}", N, nw.logical_shape()[-1]);
    }

    // Config constraints
    if (config.has_value()) {
        const auto& cfg = config.value();
        TT_FATAL(cfg.M_block_size > 0 && cfg.K_block_size > 0 && cfg.N_block_size > 0, "Block sizes must be > 0");
        TT_FATAL(cfg.subblock_h > 0 && cfg.subblock_w > 0, "Subblock sizes must be > 0");
        TT_FATAL(
            (cfg.M_block_size % cfg.subblock_h) == 0,
            "M_block_size ({}) must be divisible by subblock_h ({})",
            cfg.M_block_size,
            cfg.subblock_h);
        TT_FATAL(
            (cfg.N_block_size % cfg.subblock_w) == 0,
            "N_block_size ({}) must be divisible by subblock_w ({})",
            cfg.N_block_size,
            cfg.subblock_w);

        // Grid must be at least 1x1
        TT_FATAL(
            cfg.compute_with_storage_grid_size.x >= 2 && cfg.compute_with_storage_grid_size.y >= 2,
            "compute_with_storage_grid_size must be >= 2x2");

        // Additional grid checks are performed when creating the program
        auto device_grid = act_tensor.device()->compute_with_storage_grid_size();
        TT_FATAL(
            cfg.compute_with_storage_grid_size.x <= device_grid.x &&
                cfg.compute_with_storage_grid_size.y <= device_grid.y,
            "compute_with_storage_grid_size must be <= device grid size");

        const uint32_t max_dest_volume = get_dest_reg_count(operation_attributes.compute_kernel_config);
        TT_FATAL(
            cfg.subblock_h * cfg.subblock_w <= max_dest_volume, "subblock_h * subblock_w must be <= max_dest_volume");
    }
}

MinimalMatmulDeviceOperation::spec_return_value_t MinimalMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& in0_input_tensor = tensor_args.input_tensor;
    const auto& in1_input_tensor = tensor_args.weight_tensor;
    const auto& in0_input_tensor_shape = in0_input_tensor.logical_shape();
    const auto& in1_input_tensor_shape = in1_input_tensor.logical_shape();
    // For SwiGLU the weight is a [gate|up] matrix of width 2*N; the op emits silu(gate)*up
    // of width N, so the output along the last dim is half the weight width.
    const uint32_t N = operation_attributes.fuse_swiglu ? (in1_input_tensor_shape[-1] / 2) : in1_input_tensor_shape[-1];
    const int32_t chunks = operation_attributes.chunks;

    const auto& memory_config = operation_attributes.output_mem_config.value_or(in0_input_tensor.memory_config());
    auto dtype = operation_attributes.output_dtype.value_or(in0_input_tensor.dtype());

    // Create specs for output tensors
    std::vector<tt::tt_metal::TensorSpec> output_specs;
    output_specs.reserve(chunks);

    const bool fuse_concat_heads =
        (!tensor_args.optional_input_tensor.has_value() && in0_input_tensor_shape.rank() == 4 &&
         in0_input_tensor_shape[1] > 1 && in0_input_tensor_shape[-1] * in0_input_tensor_shape[1] == in1_input_tensor_shape[-2]);
    if (operation_attributes.fuse_rmsnorm) {
        ttnn::Shape output_shape = fuse_concat_heads
                                       ? ttnn::Shape({in0_input_tensor_shape[0], 1, in0_input_tensor_shape[2], N})
                                       : ttnn::Shape(in0_input_tensor_shape);
        output_shape[-1] = N;
        auto h_dtype = operation_attributes.norm_output_dtype.value_or(DataType::BFLOAT8_B);
        output_specs.push_back(
            tt::tt_metal::TensorSpec(output_shape, TensorLayout(dtype, PageConfig(Layout::TILE), memory_config)));
        output_specs.push_back(
            tt::tt_metal::TensorSpec(output_shape, TensorLayout(h_dtype, PageConfig(Layout::TILE), memory_config)));
        return output_specs;
    }

    const uint32_t N_per_chunk = N / chunks;
    const uint32_t split_heads_h = (operation_attributes.dim < -1) ? static_cast<uint32_t>(-operation_attributes.dim) : 1u;
    for (int32_t i = 0; i < chunks; ++i) {
        ttnn::Shape output_shape = fuse_concat_heads
                                       ? ttnn::Shape({in0_input_tensor_shape[0], 1, in0_input_tensor_shape[2], N_per_chunk})
                                       : ttnn::Shape(in0_input_tensor_shape);
        if (split_heads_h > 1u && output_shape.rank() == 4 && output_shape[1] == 1) {
            output_shape[1] = split_heads_h;
            output_shape[-1] = N_per_chunk / split_heads_h;
        } else {
            output_shape[-1] = N_per_chunk;
        }
        output_specs.push_back(
            tt::tt_metal::TensorSpec(output_shape, TensorLayout(dtype, PageConfig(Layout::TILE), memory_config)));
    }

    return output_specs;
}

MinimalMatmulDeviceOperation::tensor_return_value_t MinimalMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto output_specs = compute_output_specs(operation_attributes, tensor_args);
    auto* device = tensor_args.input_tensor.device();

    std::vector<Tensor> output_tensors;
    output_tensors.reserve(output_specs.size());

    for (const auto& spec : output_specs) {
        output_tensors.push_back(create_device_tensor(spec, device));
    }

    return output_tensors;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

std::vector<Tensor> minimal_matmul(
    const Tensor& input_tensor,
    const Tensor& weight_tensor,
    const std::optional<Tensor>& bias_tensor,
    std::optional<operations::unary::UnaryWithParam> fused_activation,
    const std::optional<const experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t chunks,
    int32_t dim,
    std::optional<float> fused_ternary_scalar,
    const std::optional<Tensor>& fused_ternary_input_a,
    const std::optional<Tensor>& fused_ternary_input_b,
    bool fuse_swiglu,
    const std::optional<Tensor>& optional_input_tensor,
    bool fuse_rmsnorm,
    const std::optional<Tensor>& norm_weight,
    float norm_eps,
    std::optional<const DataType> norm_output_dtype) {
    using OperationType = experimental::prim::MinimalMatmulDeviceOperation;
    const auto arch = input_tensor.device()->arch();
    auto kernel_config_val = init_device_compute_kernel_config(
        arch,
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi2,
        false /*approx_mode*/,
        true /*fp32_acc*/,
        true /*packer_acc*/);
    ttnn::verify_numerical_configuration(arch, compute_kernel_config);

    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .config = config,
            .fused_activation = std::move(fused_activation),
            .output_mem_config = memory_config,
            .output_dtype = dtype,
            .fused_ternary_scalar = fused_ternary_scalar,
            .compute_kernel_config = kernel_config_val,
            .chunks = chunks,
            .dim = dim,
            .fuse_swiglu = fuse_swiglu,
            .fuse_rmsnorm = fuse_rmsnorm,
            .norm_eps = norm_eps,
            .norm_output_dtype = norm_output_dtype},
        OperationType::tensor_args_t{
            .input_tensor = input_tensor,
            .weight_tensor = weight_tensor,
            .bias_tensor = bias_tensor,
            .optional_input_tensor = optional_input_tensor,
            .fused_ternary_input_a = fused_ternary_input_a,
            .fused_ternary_input_b = fused_ternary_input_b,
            .norm_weight = norm_weight});
}

}  // namespace ttnn::prim

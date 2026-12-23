// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sol_threshold_device_operation.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::prim {

namespace sol_threshold_detail {

constexpr uint32_t kSupportedBlockSize = 64;

inline void check_allocated_device_tensor(const Tensor& t, const char* name) {
    TT_FATAL(
        t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.buffer() != nullptr,
        "sol_threshold: {} must be allocated on device",
        name);
}

}  // namespace sol_threshold_detail

void SolThresholdDeviceOperation::validate_on_program_cache_miss(
    const SolThresholdParams& args, const SolThresholdInputs& tensor_args) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;

    TT_FATAL(
        args.block_size == sol_threshold_detail::kSupportedBlockSize,
        "sol_threshold: only block_size == {} is supported, got {}",
        sol_threshold_detail::kSupportedBlockSize,
        args.block_size);
    TT_FATAL(args.ring_size >= 1, "sol_threshold: ring_size must be >= 1, got {}", args.ring_size);
    TT_FATAL(
        args.local_seq_len > 0 && args.local_seq_len % tt::constants::TILE_HEIGHT == 0,
        "sol_threshold: local_seq_len must be a positive multiple of {}, got {}",
        tt::constants::TILE_HEIGHT,
        args.local_seq_len);
    TT_FATAL(std::isfinite(args.tau), "sol_threshold: tau must be finite, got {}", args.tau);
    TT_FATAL(
        std::isfinite(args.scale) && args.scale > 0.0f,
        "sol_threshold: scale must be finite and positive, got {}",
        args.scale);
    TT_FATAL(
        args.thresh_type == "diag" || args.thresh_type == "exact",
        "sol_threshold: thresh_type must be \"diag\" or \"exact\", got \"{}\"",
        args.thresh_type);

    const auto& q_bar = tensor_args.q_bar;
    const auto& kc = tensor_args.kc;

    sol_threshold_detail::check_allocated_device_tensor(q_bar, "q_bar");
    sol_threshold_detail::check_allocated_device_tensor(kc, "kc");
    TT_FATAL(q_bar.device() == kc.device(), "sol_threshold: q_bar and kc must reside on the same device");

    for (const auto& [tensor, name] : {std::pair{&q_bar, "q_bar"}, std::pair{&kc, "kc"}}) {
        TT_FATAL(tensor->layout() == Layout::TILE, "sol_threshold: {} must be in TILE layout", name);
        TT_FATAL(
            tensor->buffer()->buffer_type() == BufferType::DRAM,
            "sol_threshold: {} must be in DRAM",
            name);
        TT_FATAL(
            tensor->logical_shape().rank() == 4,
            "sol_threshold: {} must be 4D, got rank {}",
            name,
            tensor->logical_shape().rank());
        TT_FATAL(
            tensor->logical_shape() == tensor->padded_shape(),
            "sol_threshold: {} must not have unaligned tile padding (logical {} vs padded {})",
            name,
            tensor->logical_shape(),
            tensor->padded_shape());
    }

    TT_FATAL(
        q_bar.dtype() == DataType::BFLOAT16,
        "sol_threshold: q_bar must be BFLOAT16, got {}",
        q_bar.dtype());
    TT_FATAL(
        kc.dtype() == DataType::BFLOAT16 || kc.dtype() == DataType::BFLOAT8_B,
        "sol_threshold: kc must be BFLOAT16 or BFLOAT8_B, got {}",
        kc.dtype());

    const auto& q_shape = q_bar.logical_shape();
    const auto& k_shape = kc.logical_shape();
    const uint32_t B = q_shape[0];
    const uint32_t H = q_shape[1];
    const uint32_t nb_pad_q = q_shape[2];
    const uint32_t D = q_shape[3];

    const uint32_t nb = tt::div_up(static_cast<uint32_t>(args.local_seq_len), args.block_size);
    const uint32_t expected_nb_pad = tt::round_up(nb, tt::constants::TILE_HEIGHT);
    const uint32_t expected_k_blocks = args.ring_size * expected_nb_pad;

    TT_FATAL(B == 1, "sol_threshold: only batch size 1 is supported, got {}", B);
    TT_FATAL(H > 0, "sol_threshold: num_heads must be > 0");
    TT_FATAL(
        D == 64 || D == 96 || D == 128,
        "sol_threshold: head_dim D must be in {{64, 96, 128}}, got {}",
        D);
    TT_FATAL(
        nb_pad_q == expected_nb_pad,
        "sol_threshold: q_bar seq dim ({}) must match nb_pad ({}) for local_seq_len={} block_size={}",
        nb_pad_q,
        expected_nb_pad,
        args.local_seq_len,
        args.block_size);
    TT_FATAL(
        k_shape == ttnn::Shape({1, H, expected_k_blocks, D}) ||
            k_shape == ttnn::Shape({1, 2 * H, expected_k_blocks, D}),
        "sol_threshold: kc must have shape [1, {}, {}, {}] or packed [1, {}, {}, {}], got {}",
        H,
        expected_k_blocks,
        D,
        2 * H,
        expected_k_blocks,
        D,
        k_shape);

    auto* device = q_bar.device();
    if (args.compute_grid_size.has_value()) {
        const CoreCoord dev_grid = device->compute_with_storage_grid_size();
        const CoreCoord grid = *args.compute_grid_size;
        TT_FATAL(
            grid.x > 0 && grid.y > 0 && grid.x <= dev_grid.x && grid.y <= dev_grid.y,
            "sol_threshold: compute_grid_size ({}, {}) exceeds device grid ({}, {})",
            grid.x,
            grid.y,
            dev_grid.x,
            dev_grid.y);
    }

    if (tensor_args.logical_n_tensor.has_value()) {
        const auto& n_tensor = *tensor_args.logical_n_tensor;
        sol_threshold_detail::check_allocated_device_tensor(n_tensor, "logical_n_tensor");
        TT_FATAL(
            n_tensor.device() == device,
            "sol_threshold: logical_n_tensor must reside on the same device as q_bar");
        TT_FATAL(
            n_tensor.buffer()->buffer_type() == BufferType::DRAM,
            "sol_threshold: logical_n_tensor must be in DRAM");
        TT_FATAL(
            n_tensor.dtype() == DataType::UINT32 || n_tensor.dtype() == DataType::INT32,
            "sol_threshold: logical_n_tensor must be UINT32 or INT32, got {}",
            n_tensor.dtype());
        TT_FATAL(
            n_tensor.logical_volume() == 1,
            "sol_threshold: logical_n_tensor must hold exactly 1 scalar, got volume {}",
            n_tensor.logical_volume());
    }
}

void SolThresholdDeviceOperation::validate_on_program_cache_hit(
    const SolThresholdParams& /*args*/, const SolThresholdInputs& tensor_args) {
    sol_threshold_detail::check_allocated_device_tensor(tensor_args.q_bar, "q_bar");
    sol_threshold_detail::check_allocated_device_tensor(tensor_args.kc, "kc");
    if (tensor_args.logical_n_tensor.has_value()) {
        sol_threshold_detail::check_allocated_device_tensor(*tensor_args.logical_n_tensor, "logical_n_tensor");
    }
}

tt::tt_metal::TensorSpec SolThresholdDeviceOperation::compute_output_specs(
    const SolThresholdParams& /*args*/, const SolThresholdInputs& tensor_args) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    using tt::tt_metal::MemoryConfig;
    using tt::tt_metal::PageConfig;
    using tt::tt_metal::TensorLayout;
    using tt::tt_metal::TensorMemoryLayout;
    using tt::tt_metal::TensorSpec;

    const auto& q_shape = tensor_args.q_bar.logical_shape();
    const uint32_t H = q_shape[1];
    const uint32_t nb_pad = q_shape[2];

    // [1, H, 1, nb_pad] ROW_MAJOR FLOAT32 in DRAM: H pages of nb_pad * 4 bytes (always 128-byte aligned).
    const ttnn::Shape out_shape({1, H, 1, nb_pad});
    const MemoryConfig out_mem_config{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    return TensorSpec(out_shape, TensorLayout(DataType::FLOAT32, PageConfig(Layout::ROW_MAJOR), out_mem_config));
}

ttnn::Tensor SolThresholdDeviceOperation::create_output_tensors(
    const SolThresholdParams& args, const SolThresholdInputs& tensor_args) {
    return create_device_tensor(
        compute_output_specs(args, tensor_args), tensor_args.q_bar.device());
}

ttsl::hash::hash_t SolThresholdDeviceOperation::compute_program_hash(
    const SolThresholdParams& args, const SolThresholdInputs& tensor_args) {
    std::vector<Tensor> input_tensors = {tensor_args.q_bar, tensor_args.kc};
    if (tensor_args.logical_n_tensor.has_value()) {
        input_tensors.push_back(*tensor_args.logical_n_tensor);
    }
    // When logical_n_tensor is provided, logical_n is read on device and leaves the program hash.
    const std::size_t keyed_logical_n = tensor_args.logical_n_tensor.has_value() ? 0 : args.logical_n;
    return tt::tt_metal::operation::hash_operation<SolThresholdDeviceOperation>(
        input_tensors,
        args.local_seq_len,
        keyed_logical_n,
        args.ring_size,
        std::bit_cast<uint32_t>(args.tau),
        std::bit_cast<uint32_t>(args.scale),
        args.is_exact(),
        args.block_size,
        args.compute_grid_size,
        tensor_args.logical_n_tensor.has_value());
}

ttnn::Tensor sol_threshold(
    const ttnn::Tensor& q_bar,
    const ttnn::Tensor& kc,
    std::size_t local_seq_len,
    std::size_t logical_n,
    uint32_t ring_size,
    float tau,
    float scale,
    const std::string& thresh_type,
    uint32_t block_size,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    std::optional<CoreCoord> compute_grid_size) {
    using OperationType = ttnn::prim::SolThresholdDeviceOperation;
    auto operation_attributes = SolThresholdParams{
        .local_seq_len = local_seq_len,
        .logical_n = logical_n,
        .ring_size = ring_size,
        .tau = tau,
        .scale = scale,
        .thresh_type = thresh_type,
        .block_size = block_size,
        .compute_grid_size = compute_grid_size,
    };
    auto tensor_args = SolThresholdInputs{
        .q_bar = q_bar,
        .kc = kc,
        .logical_n_tensor = logical_n_tensor,
    };
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

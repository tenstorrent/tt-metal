// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/device/sol_pool_device_operation.hpp"

#include <cstddef>
#include <cstdint>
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

namespace sol_pool_detail {

constexpr uint32_t kSupportedBlockSize = 64;

inline void check_allocated_device_tensor(const Tensor& t, const char* name) {
    TT_FATAL(
        t.storage_type() == StorageType::DEVICE && t.is_allocated() && t.buffer() != nullptr,
        "sol_pool: {} must be allocated on device",
        name);
}

}  // namespace sol_pool_detail

void SolPoolDeviceOperation::validate_on_program_cache_miss(
    const SolPoolParams& args, const SolPoolInputs& tensor_args) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;

    TT_FATAL(
        args.block_size == sol_pool_detail::kSupportedBlockSize,
        "sol_pool: only block_size == {} is supported, got {}",
        sol_pool_detail::kSupportedBlockSize,
        args.block_size);

    const auto& q = tensor_args.input_q;
    const auto& k = tensor_args.input_k;
    const auto& v = tensor_args.input_v;

    sol_pool_detail::check_allocated_device_tensor(q, "input_q");
    sol_pool_detail::check_allocated_device_tensor(k, "input_k");
    sol_pool_detail::check_allocated_device_tensor(v, "input_v");

    TT_FATAL(
        q.device() == k.device() && q.device() == v.device(),
        "sol_pool: input_q, input_k, and input_v must reside on the same device");

    for (const auto& [tensor, name] :
         {std::pair{&q, "input_q"}, std::pair{&k, "input_k"}, std::pair{&v, "input_v"}}) {
        TT_FATAL(tensor->layout() == Layout::TILE, "sol_pool: {} must be in TILE layout", name);
        TT_FATAL(
            tensor->buffer()->buffer_type() == BufferType::DRAM,
            "sol_pool: {} must be in DRAM",
            name);
        TT_FATAL(
            tensor->logical_shape().rank() == 4,
            "sol_pool: {} must be 4D [1, H, R, D], got rank {}",
            name,
            tensor->logical_shape().rank());
        TT_FATAL(
            tensor->logical_shape() == tensor->padded_shape(),
            "sol_pool: {} must not have unaligned tile padding (logical {} vs padded {})",
            name,
            tensor->logical_shape(),
            tensor->padded_shape());
    }

    TT_FATAL(
        q.dtype() == DataType::BFLOAT16,
        "sol_pool: input_q must be BFLOAT16, got {}",
        q.dtype());
    TT_FATAL(
        k.dtype() == DataType::BFLOAT16 || k.dtype() == DataType::BFLOAT8_B,
        "sol_pool: input_k must be BFLOAT16 or BFLOAT8_B, got {}",
        k.dtype());
    TT_FATAL(
        v.dtype() == k.dtype(),
        "sol_pool: input_v dtype ({}) must match input_k dtype ({})",
        v.dtype(),
        k.dtype());

    const auto& q_shape = q.logical_shape();
    TT_FATAL(
        k.logical_shape() == q_shape && v.logical_shape() == q_shape,
        "sol_pool: input_q ({}), input_k ({}), and input_v ({}) must have identical shapes",
        q_shape,
        k.logical_shape(),
        v.logical_shape());

    const uint32_t B = q_shape[0];
    const uint32_t H = q_shape[1];
    const uint32_t R = q_shape[2];
    const uint32_t D = q_shape[3];

    TT_FATAL(B == 1, "sol_pool: only batch size 1 is supported, got {}", B);
    TT_FATAL(H > 0, "sol_pool: num_heads must be > 0");
    TT_FATAL(
        R > 0 && R % tt::constants::TILE_HEIGHT == 0,
        "sol_pool: shard sequence length R must be a positive multiple of {}, got {}",
        tt::constants::TILE_HEIGHT,
        R);
    TT_FATAL(
        D == 64 || D == 96 || D == 128,
        "sol_pool: head_dim D must be in {{64, 96, 128}}, got {}",
        D);

    auto* device = q.device();
    if (args.cluster_axis.has_value()) {
        const auto& mesh_shape = device->shape();
        TT_FATAL(
            *args.cluster_axis < mesh_shape.dims(),
            "sol_pool: cluster_axis {} out of range for mesh shape {}",
            *args.cluster_axis,
            mesh_shape);
    }

    if (args.compute_grid_size.has_value()) {
        const CoreCoord dev_grid = device->compute_with_storage_grid_size();
        const CoreCoord grid = *args.compute_grid_size;
        TT_FATAL(
            grid.x > 0 && grid.y > 0 && grid.x <= dev_grid.x && grid.y <= dev_grid.y,
            "sol_pool: compute_grid_size ({}, {}) exceeds device grid ({}, {})",
            grid.x,
            grid.y,
            dev_grid.x,
            dev_grid.y);
    }

    if (tensor_args.logical_n_tensor.has_value()) {
        const auto& n_tensor = *tensor_args.logical_n_tensor;
        sol_pool_detail::check_allocated_device_tensor(n_tensor, "logical_n_tensor");
        TT_FATAL(
            n_tensor.device() == device,
            "sol_pool: logical_n_tensor must reside on the same device as input_q");
        TT_FATAL(
            n_tensor.buffer()->buffer_type() == BufferType::DRAM,
            "sol_pool: logical_n_tensor must be in DRAM");
        TT_FATAL(
            n_tensor.dtype() == DataType::UINT32 || n_tensor.dtype() == DataType::INT32,
            "sol_pool: logical_n_tensor must be UINT32 or INT32, got {}",
            n_tensor.dtype());
        TT_FATAL(
            n_tensor.logical_volume() == 1,
            "sol_pool: logical_n_tensor must hold exactly 1 scalar, got volume {}",
            n_tensor.logical_volume());
    }
}

void SolPoolDeviceOperation::validate_on_program_cache_hit(
    const SolPoolParams& /*args*/, const SolPoolInputs& tensor_args) {
    sol_pool_detail::check_allocated_device_tensor(tensor_args.input_q, "input_q");
    sol_pool_detail::check_allocated_device_tensor(tensor_args.input_k, "input_k");
    sol_pool_detail::check_allocated_device_tensor(tensor_args.input_v, "input_v");
    if (tensor_args.logical_n_tensor.has_value()) {
        sol_pool_detail::check_allocated_device_tensor(*tensor_args.logical_n_tensor, "logical_n_tensor");
    }
}

SolPoolResultSpec SolPoolDeviceOperation::compute_output_specs(
    const SolPoolParams& args, const SolPoolInputs& tensor_args) {
    using tt::tt_metal::BufferType;
    using tt::tt_metal::DataType;
    using tt::tt_metal::Layout;
    using tt::tt_metal::MemoryConfig;
    using tt::tt_metal::PageConfig;
    using tt::tt_metal::TensorLayout;
    using tt::tt_metal::TensorMemoryLayout;
    using tt::tt_metal::TensorSpec;

    const auto& q_shape = tensor_args.input_q.logical_shape();
    const uint32_t H = q_shape[1];
    const uint32_t R = q_shape[2];
    const uint32_t D = q_shape[3];

    const uint32_t nb = tt::div_up(R, args.block_size);
    const uint32_t nb_pad = tt::round_up(nb, tt::constants::TILE_HEIGHT);
    const ttnn::Shape out_shape({1, H, nb_pad, D});
    const MemoryConfig out_mem_config{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    const TensorSpec q_bar_spec(out_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), out_mem_config));
    if (args.pack_kvc) {
        const ttnn::Shape kvc_shape({1, 2 * H, nb_pad, D});
        const TensorSpec kvc_spec(
            kvc_shape, TensorLayout(tensor_args.input_k.dtype(), PageConfig(Layout::TILE), out_mem_config));
        return {q_bar_spec, kvc_spec};
    }
    const TensorSpec kc_spec(
        out_shape, TensorLayout(tensor_args.input_k.dtype(), PageConfig(Layout::TILE), out_mem_config));
    const TensorSpec vc_spec(
        out_shape, TensorLayout(tensor_args.input_v.dtype(), PageConfig(Layout::TILE), out_mem_config));

    return {q_bar_spec, kc_spec, vc_spec};
}

SolPoolResult SolPoolDeviceOperation::create_output_tensors(
    const SolPoolParams& args, const SolPoolInputs& tensor_args) {
    auto output_specs = compute_output_specs(args, tensor_args);
    auto* device = tensor_args.input_q.device();
    if (args.pack_kvc) {
        return {
            create_device_tensor(output_specs[SOL_POOL_Q_BAR_IDX], device),
            create_device_tensor(output_specs[SOL_POOL_KVC_IDX], device),
        };
    }
    return {
        create_device_tensor(output_specs[SOL_POOL_Q_BAR_IDX], device),
        create_device_tensor(output_specs[SOL_POOL_KC_IDX], device),
        create_device_tensor(output_specs[SOL_POOL_VC_IDX], device),
    };
}

ttsl::hash::hash_t SolPoolDeviceOperation::compute_program_hash(
    const SolPoolParams& args, const SolPoolInputs& tensor_args) {
    std::vector<Tensor> input_tensors = {tensor_args.input_q, tensor_args.input_k, tensor_args.input_v};
    if (tensor_args.logical_n_tensor.has_value()) {
        input_tensors.push_back(*tensor_args.logical_n_tensor);
    }
    // When logical_n_tensor is provided, logical_n is read on device and leaves the program hash.
    const std::size_t keyed_logical_n = tensor_args.logical_n_tensor.has_value() ? 0 : args.logical_n;
    return tt::tt_metal::operation::hash_operation<SolPoolDeviceOperation>(
        input_tensors,
        keyed_logical_n,
        args.block_size,
        args.cluster_axis,
        args.compute_grid_size,
        args.pack_kvc,
        tensor_args.logical_n_tensor.has_value());
}

SolPoolResult sol_pool(
    const ttnn::Tensor& input_q,
    const ttnn::Tensor& input_k,
    const ttnn::Tensor& input_v,
    std::size_t logical_n,
    uint32_t block_size,
    std::optional<uint32_t> cluster_axis,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    std::optional<CoreCoord> compute_grid_size,
    bool pack_kvc) {
    using OperationType = ttnn::prim::SolPoolDeviceOperation;
    auto operation_attributes = SolPoolParams{
        .logical_n = logical_n,
        .block_size = block_size,
        .cluster_axis = cluster_axis,
        .compute_grid_size = compute_grid_size,
        .pack_kvc = pack_kvc,
    };
    auto tensor_args = SolPoolInputs{
        .input_q = input_q,
        .input_k = input_k,
        .input_v = input_v,
        .logical_n_tensor = logical_n_tensor,
    };
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

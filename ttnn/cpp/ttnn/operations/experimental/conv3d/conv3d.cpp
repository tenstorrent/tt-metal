// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv3d.hpp"
#include "device/conv3d_device_operation.hpp"
#include "ttnn/operations/experimental/conv3d/prepare_conv3d_weights.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include "ttnn/common/constants.hpp"
#include <numeric>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental {

static Tensor prepare_and_check_weight_tensor(
    const Tensor& weight_tensor,
    uint32_t groups_,
    const ttnn::experimental::prim::Conv3dConfig& config,
    std::optional<ttnn::MeshDevice*> device) {
    Tensor prepared_weight_tensor = weight_tensor;
    switch (prepared_weight_tensor.logical_shape().rank()) {
        case 5:
            TT_FATAL(prepared_weight_tensor.device() == nullptr, "Unprepared weight tensor must be on host");
            TT_FATAL(device.has_value(), "Device must be provided when weight tensor is unprepared (rank 5)");
            prepared_weight_tensor = ttnn::operations::experimental::conv3d::prepare_conv3d_weights(
                prepared_weight_tensor, groups_, config.C_in_block, config.alignment, device.value());
            break;
        case 2: break;
        default: TT_THROW("Unsupported weight tensor rank: {}", prepared_weight_tensor.logical_shape().rank());
    }

    if (prepared_weight_tensor.layout() != Layout::TILE) {
        prepared_weight_tensor = ttnn::to_layout(prepared_weight_tensor, ttnn::Layout::TILE);
    }

    return prepared_weight_tensor;
}

ttnn::Tensor conv3d(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    std::optional<ttnn::MeshDevice*> device,
    const std::optional<ttnn::Tensor>& bias_tensor,
    const std::optional<ttnn::experimental::prim::Conv3dConfig>& config_opt,
    tt::tt_metal::DataType dtype_,
    uint32_t output_channels_,
    const std::array<uint32_t, 3>& kernel_size_,
    const std::array<uint32_t, 3>& stride_,
    const std::array<uint32_t, 3>& padding_,
    const std::array<uint32_t, 3>& dilation_,
    const std::string& padding_mode_,
    uint32_t groups_,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<ttnn::Tensor>& halo_buffer,
    uint32_t logical_h_mask,
    uint32_t logical_w_mask,
    const std::optional<ttnn::Tensor>& pad_offset_tensor,
    uint32_t output_pad_h,
    uint32_t output_pad_w,
    const std::optional<ttnn::Tensor>& weight_lo_tensor) {
    // Shared with prepare_conv3d_weights so the prepared weight's K-row blocking always matches the
    // conv compute -- a mismatch is near-zero PCC (#47316) -- and the minimal block keeps large
    // kernels within L1 (#42146).
    const uint32_t default_c_in_block = ttnn::operations::experimental::conv3d::default_c_in_block(
        kernel_size_[0] * kernel_size_[1] * kernel_size_[2],
        tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).node_local_mem_alignment());

    auto config = config_opt.value_or(ttnn::experimental::prim::Conv3dConfig(
        tt::tt_metal::DataType::BFLOAT16,                        // weights_dtype
        tt::tt_metal::Layout::ROW_MAJOR,                         // output_layout
        1,                                                       // T_out_block
        1,                                                       // W_out_block
        1,                                                       // H_out_block
        tt::constants::TILE_WIDTH,                               // C_out_block (one tile width)
        default_c_in_block,                                      // C_in_block (match weight blocking)
        dilation_,                                               // dilation (match the op's dilation)
        32,                                                      // alignment
        input_tensor.device()->compute_with_storage_grid_size()  // use full device grid
        ));

    // An explicitly-provided config may still carry C_in_block == 0 ("auto"); resolve it here so
    // prepare_conv3d_weights and the device op cannot disagree on the K-row blocking (#47316).
    if (config.C_in_block == 0) {
        config.C_in_block = default_c_in_block;
    }

    Tensor prepared_weight_tensor = prepare_and_check_weight_tensor(weight_tensor, groups_, config, device);
    std::optional<Tensor> prepared_weight_lo_tensor;
    if (weight_lo_tensor.has_value()) {
        prepared_weight_lo_tensor = prepare_and_check_weight_tensor(weight_lo_tensor.value(), groups_, config, device);
    }

    // The writer writes one output position's channels at a page per N*T*H*W position, which only holds when
    // a page is the whole channel row. A sharded output whose shard is narrower than the channels pages by
    // sub-row, so compute interleaved and reshard into the requested layout.
    bool rm_sharded_detour = false;
    if (memory_config.has_value() && memory_config->is_sharded()) {
        uint32_t page_width = 0;
        if (memory_config->shard_spec().has_value()) {
            page_width = memory_config->shard_spec()->shape[1];
        } else if (memory_config->nd_shard_spec().has_value()) {
            const auto& shard_shape = memory_config->nd_shard_spec()->shard_shape;
            page_width = shard_shape[shard_shape.rank() - 1];
        }
        rm_sharded_detour = page_width != 0 && page_width < output_channels_;
    }
    const std::optional<MemoryConfig> prim_memory_config =
        rm_sharded_detour ? std::optional<MemoryConfig>(MemoryConfig(
                                tt::tt_metal::TensorMemoryLayout::INTERLEAVED, memory_config->buffer_type()))
                          : memory_config;

    auto output = ttnn::prim::conv3d(
        input_tensor,
        prepared_weight_tensor,
        bias_tensor,
        config,
        dtype_,
        output_channels_,
        kernel_size_,
        stride_,
        padding_,
        dilation_,
        padding_mode_,
        groups_,
        prim_memory_config,
        compute_kernel_config,
        halo_buffer,
        logical_h_mask,
        logical_w_mask,
        pad_offset_tensor,
        output_pad_h,
        output_pad_w,
        prepared_weight_lo_tensor);
    if (rm_sharded_detour) {
        output = ttnn::to_memory_config(output, *memory_config, std::nullopt);
    }
    return output;
}

}  // namespace ttnn::experimental

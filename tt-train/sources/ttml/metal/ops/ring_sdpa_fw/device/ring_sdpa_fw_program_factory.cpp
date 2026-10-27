// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_fw_program_factory.hpp"

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "metal/common/program_utils.hpp"
#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_device_operation_types.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_program_factory.hpp"
#include "ring_sdpa_fw_device_operation.hpp"
#include "ring_sdpa_fw_device_operation_types.hpp"

namespace ttml::metal::ops::ring_sdpa_fw {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(RingSDPAFwDeviceOperation, RingSDPAFwProgramFactory);

// Ring SDPA keeps the chunking main ran: one query tile-row per item and, as main's pick_sk_chunk_t, the
// largest of four, two or one K/V tiles per step that divides the per-device sequence (a ring shard can be
// a tile or two long), and never cuts an item: a split schedule needs a partials scratch, which only sdpa_fw's
// own workload (create_workload_descriptor) owns, so create_descriptor rejects it. With that, the causal pairs
// land on the cores exactly as on main. The kernels it runs are the shared sdpa_fw ones, so sdpa_fw_op_test
// drives this config through the ring steps on one device; the multi-device coverage is GalaxyRingSDPATest
// (Galaxy) and Mesh1x2RingSDPATest (two chips), both in ring_sdpa_test.cpp.
SDPAForwardProgramConfig ring_chunking(uint32_t seq_len) {
    const uint32_t St = seq_len / tt::constants::TILE_HEIGHT;
    uint32_t Sk_chunk_t = 4U;
    while (Sk_chunk_t > 1U && St % Sk_chunk_t != 0U) {
        Sk_chunk_t /= 2U;
    }
    return SDPAForwardProgramConfig{
        .q_chunk_size = tt::constants::TILE_HEIGHT,
        .k_chunk_size = Sk_chunk_t * tt::constants::TILE_HEIGHT,
        .heads_per_item = 1U,
        .max_pieces = 1U};
}

namespace {

namespace sdpa_fw = ttml::metal::ops::sdpa_fw::device;

// Calls `fn(attrs, tensor_args, return_value)` with the SDPA forward arguments for one device at this ring step. No
// explicit mask tensor is needed: the SDPA kernel generates the causal mask internally.
template <typename Fn>
decltype(auto) with_sdpa_fw_args(
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    AttentionMaskType mask_type,
    Fn&& fn) {
    auto& output = std::get<0>(tensor_return_value);
    auto& intermediates = std::get<1>(tensor_return_value);
    const std::optional<ttnn::Tensor> no_tensor = std::nullopt;
    const sdpa_fw::operation_attributes_t sdpa_attrs{
        .return_intermediates = true,
        .mask_type = mask_type,
        .dropout_probability = 0.0F,
        .program_config = ring_chunking(tensor_args.query.padded_shape()[-2])};
    const sdpa_fw::tensor_args_t sdpa_tensor_args{
        .query = tensor_args.query,
        .key = tensor_args.key,
        .value = tensor_args.value,
        .mask = no_tensor,
        .preallocated_intermediate = intermediates,
        .preallocated_output = output,
        .gate = no_tensor};
    sdpa_fw::tensor_return_value_t sdpa_return_value{output, intermediates};
    return fn(sdpa_attrs, sdpa_tensor_args, sdpa_return_value);
}

}  // namespace

tt::tt_metal::ProgramDescriptor RingSDPAFwProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    TT_FATAL(mesh_coordinate.has_value(), "Ring SDPA forward builds one program per device and needs its coordinate");
    const auto mask_type = mask_for_device_at_step(operation_attributes, *mesh_coordinate);
    if (!mask_type.has_value()) {
        return {};
    }
    return with_sdpa_fw_args(
        tensor_args, tensor_return_value, *mask_type, [](const auto& attrs, const auto& args, auto& return_value) {
            return sdpa_fw::SDPAForwardProgramFactory::create_descriptor(attrs, args, return_value);
        });
}

void RingSDPAFwProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    TT_FATAL(mesh_coordinate.has_value(), "Ring SDPA forward builds one program per device and needs its coordinate");
    // Only devices that run this step have a program.
    const auto mask_type = mask_for_device_at_step(operation_attributes, *mesh_coordinate);
    TT_FATAL(mask_type.has_value(), "Ring SDPA forward has a program on a device that sits this step out");
    with_sdpa_fw_args(
        tensor_args, tensor_return_value, *mask_type, [&](const auto& attrs, const auto& args, auto& return_value) {
            sdpa_fw::SDPAForwardProgramFactory::override_runtime_arguments(
                program, attrs, args, return_value, mesh_coordinate);
        });
}

}  // namespace ttml::metal::ops::ring_sdpa_fw

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_fw_program_factory.hpp"

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "metal/common/program_utils.hpp"
#include "metal/common/sdpa_seq_range.hpp"
#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_device_operation_types.hpp"
#include "metal/ops/sdpa_fw/device/sdpa_fw_program_factory.hpp"
#include "ring_sdpa_fw_device_operation.hpp"
#include "ring_sdpa_fw_device_operation_types.hpp"

namespace ttml::metal::ops::ring_sdpa_fw {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(RingSDPAFwDeviceOperation, RingSDPAFwProgramFactory);

// One Q tile row per head keeps causal work spread across cores; use the largest 4/2/1 K step that fits evenly.
SDPAForwardProgramConfig ring_chunking(uint32_t key_seq_len) {
    const uint32_t Kt = key_seq_len / tt::constants::TILE_HEIGHT;
    uint32_t Sk_chunk_t = 4U;
    while (Sk_chunk_t > 1U && Kt % Sk_chunk_t != 0U) {
        Sk_chunk_t /= 2U;
    }
    return SDPAForwardProgramConfig{
        .q_chunk_size = tt::constants::TILE_HEIGHT,
        .k_chunk_size = Sk_chunk_t * tt::constants::TILE_HEIGHT,
        .heads_per_item = 1U};
}

namespace {

namespace sdpa_fw = ttml::metal::ops::sdpa_fw::device;

template <typename Fn>
decltype(auto) with_sdpa_fw_args(
    const RingSDPAFwInputs& tensor_args, const RingLoadBalancing load_balancing, const RingStepWork& work, Fn&& fn) {
    const std::optional<ttnn::Tensor> no_tensor = std::nullopt;
    const uint32_t seq_tiles = tensor_args.key.padded_shape()[-2] / tt::constants::TILE_HEIGHT;
    const SDPASequenceRange seq_range = seq_range_for_work(load_balancing, work.chunk, seq_tiles);
    const auto range = resolve_and_validate_seq_range(seq_tiles, seq_tiles, seq_range, work.mask_type);
    const sdpa_fw::operation_attributes_t sdpa_attrs{
        .return_intermediates = true,
        .mask_type = work.mask_type,
        .dropout_probability = 0.0F,
        .program_config = ring_chunking(range.Kt_active * tt::constants::TILE_HEIGHT),
        .seq_range = seq_range};
    const sdpa_fw::tensor_args_t sdpa_tensor_args{
        .query = tensor_args.query,
        .key = tensor_args.key,
        .value = tensor_args.value,
        .mask = no_tensor,
        .preallocated_intermediate = tensor_args.intermediates,
        .preallocated_output = tensor_args.output,
        .gate = no_tensor};
    sdpa_fw::tensor_return_value_t sdpa_return_value{tensor_args.output, tensor_args.intermediates};
    return fn(sdpa_attrs, sdpa_tensor_args, sdpa_return_value);
}

}  // namespace

tt::tt_metal::ProgramDescriptor RingSDPAFwProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    TT_FATAL(mesh_coordinate.has_value(), "Ring SDPA forward builds one program per device and needs its coordinate");
    const auto work = work_for_device_at_step(operation_attributes, *mesh_coordinate);
    if (!work.execute) {
        return {};
    }
    return with_sdpa_fw_args(
        tensor_args,
        operation_attributes.load_balancing,
        work,
        [](const auto& attrs, const auto& args, auto& return_value) {
            return sdpa_fw::SDPAForwardProgramFactory::create_descriptor(attrs, args, return_value);
        });
}

void RingSDPAFwProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    TT_FATAL(mesh_coordinate.has_value(), "Ring SDPA forward builds one program per device and needs its coordinate");
    const auto work = work_for_device_at_step(operation_attributes, *mesh_coordinate);
    TT_FATAL(work.execute, "Ring SDPA forward has a program on a device that sits this step out");
    with_sdpa_fw_args(
        tensor_args,
        operation_attributes.load_balancing,
        work,
        [&](const auto& attrs, const auto& args, auto& return_value) {
            sdpa_fw::SDPAForwardProgramFactory::override_runtime_arguments(
                program, attrs, args, return_value, mesh_coordinate);
        });
}

}  // namespace ttml::metal::ops::ring_sdpa_fw

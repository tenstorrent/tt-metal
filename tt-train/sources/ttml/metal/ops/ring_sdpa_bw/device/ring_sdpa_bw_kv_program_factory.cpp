// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_bw_kv_program_factory.hpp"

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "metal/common/program_utils.hpp"
#include "metal/ops/common/ring_sdpa_utils.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_kv_device_operation_types.hpp"
#include "metal/ops/sdpa_bw/device/sdpa_bw_kv_program_factory.hpp"
#include "ring_sdpa_bw_kv_device_operation.hpp"
#include "ring_sdpa_bw_kv_device_operation_types.hpp"

namespace ttml::metal::ops::ring_sdpa_bw::kv {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(RingSDPABwKVDeviceOperation, RingSDPABwKVProgramFactory);

namespace {

namespace sdpa_kv = ttml::metal::ops::sdpa_bw::device::kv;
using ttml::metal::ops::sdpa_bw::device::SDPABackwardKVProgramFactory;

template <typename Fn>
decltype(auto) with_sdpa_bw_kv_args(
    const RingSDPABwKVChunk& chunk,
    const ttnn::Tensor& u_scaler,
    const RingLoadBalancing load_balancing,
    const RingStepWork& work,
    Fn&& fn) {
    const std::optional<ttnn::Tensor> no_tensor = std::nullopt;
    const uint32_t seq_tiles = chunk.key.padded_shape()[-2] / tt::constants::TILE_HEIGHT;
    const SDPASequenceRange seq_range = seq_range_for_work(load_balancing, work.chunk, seq_tiles);
    const sdpa_kv::operation_attributes_t sdpa_attrs{
        .mask_type = work.mask_type, .dropout_probability = 0.0F, .seq_range = seq_range};
    const sdpa_kv::tensor_args_t sdpa_tensor_args{
        .grad_output = chunk.grad_output,
        .query = chunk.query,
        .key = chunk.key,
        .value = chunk.value,
        .attn_mask = no_tensor,
        .intermediates = chunk.intermediates,
        .u_scaler = u_scaler,
        .preallocated_grad_key = chunk.grad_key,
        .preallocated_grad_value = chunk.grad_value};
    sdpa_kv::tensor_return_value_t sdpa_return_value{chunk.grad_key, chunk.grad_value};
    return fn(sdpa_attrs, sdpa_tensor_args, sdpa_return_value);
}

}  // namespace

tt::tt_metal::ProgramDescriptor RingSDPABwKVProgramFactory::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    TT_FATAL(mesh_coordinate.has_value(), "Ring SDPA backward builds one program per device and needs its coordinate");
    const auto work = work_for_device_at_step(operation_attributes, *mesh_coordinate);
    if (!work.execute) {
        return {};
    }
    return with_sdpa_bw_kv_args(
        tensor_args.chunk,
        tensor_args.u_scaler,
        operation_attributes.load_balancing,
        work,
        [](const auto& attrs, const auto& args, auto& return_value) {
            return SDPABackwardKVProgramFactory::create_descriptor(attrs, args, return_value);
        });
}

void RingSDPABwKVProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    TT_FATAL(mesh_coordinate.has_value(), "Ring SDPA backward builds one program per device and needs its coordinate");
    const auto work = work_for_device_at_step(operation_attributes, *mesh_coordinate);
    TT_FATAL(work.execute, "Ring SDPA backward has a program on a device that sits this step out");
    with_sdpa_bw_kv_args(
        tensor_args.chunk,
        tensor_args.u_scaler,
        operation_attributes.load_balancing,
        work,
        [&](const auto& attrs, const auto& args, auto& return_value) {
            SDPABackwardKVProgramFactory::override_runtime_arguments(
                program, attrs, args, return_value, mesh_coordinate);
        });
}

}  // namespace ttml::metal::ops::ring_sdpa_bw::kv

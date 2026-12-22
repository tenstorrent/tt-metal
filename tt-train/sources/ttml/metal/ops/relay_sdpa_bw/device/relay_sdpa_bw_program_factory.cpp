// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "relay_sdpa_bw_program_factory.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <utility>
#include <vector>

#include "hostdevcommon/kernel_structs.h"
#include "metal/common/program_utils.hpp"
#include "relay_layout.hpp"
#include "relay_schedule.hpp"
#include "relay_sdpa_bw_device_operation.hpp"

namespace ttml::metal::ops::relay_sdpa_bw::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(RelaySDPABackwardDeviceOperation, RelaySDPABackwardProgramFactory);

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/kernels/dataflow/relay_sdpa_bw_reader.cpp";
constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/kernels/dataflow/relay_sdpa_bw_writer.cpp";
constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/kernels/compute/relay_sdpa_bw_compute.cpp";

// Kernel handles in the built Program: the push order of ProgramDescriptor::kernels.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;
constexpr uint32_t kComputeKernel = 2U;

constexpr uint32_t kReady0SemId = 0U;
constexpr uint32_t kReady1SemId = 1U;
constexpr uint32_t kCreditFromPrevSemId = 2U;
constexpr uint32_t kCreditFromNextSemId = 3U;
constexpr uint32_t kEndpoint1SemId = 4U;
constexpr uint32_t kEndpoint2SemId = 5U;
constexpr uint32_t kSpillDoneSemId = 6U;
constexpr uint32_t kPublishSrcSemId = 7U;
constexpr uint32_t kNumSemaphores = 8U;

// Common runtime arg slots, rewritten by override_runtime_arguments().
constexpr uint32_t kQueryAddrIdx = 0U;
constexpr uint32_t kGradOutputAddrIdx = 1U;
constexpr uint32_t kScoreSeedAddrIdx = 2U;
constexpr uint32_t kRowScalarAddrIdx = 3U;
constexpr uint32_t kGradQueryAddrIdx = 4U;
constexpr uint32_t kGradQueryPartialAddrIdx = 5U;
constexpr uint32_t kKeyAddrIdx = 0U;
constexpr uint32_t kValueAddrIdx = 1U;
constexpr uint32_t kGradKeyAddrIdx = 2U;
constexpr uint32_t kGradValueAddrIdx = 3U;
constexpr uint32_t kGradKeyPartialAddrIdx = 4U;
constexpr uint32_t kGradValuePartialAddrIdx = 5U;

// Half of Blackhole's 8-tile FP32 DST in half-sync mode: bounds the matmul output block width.
constexpr uint32_t kFp32DstHalfSyncTiles = 4U;

tt::tt_metal::CBDescriptor make_cb(const tt::tt_metal::CoreRangeSet& region, const RelayCbSpec& spec) {
    auto cb = make_cb_descriptor_bytes(region, spec.index, spec.format, spec.pages * spec.page_bytes, spec.page_bytes);
    if (spec.alias_index != kNoAlias) {
        cb.format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(spec.alias_index),
            .data_format = spec.format,
            .page_size = spec.page_bytes,
        });
    }
    if (spec.bf16_view_index != kNoAlias) {
        cb.format_descriptors.push_back(tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(spec.bf16_view_index),
            .data_format = tt::DataFormat::Float16_b,
            .page_size = tt::tile_size(tt::DataFormat::Float16_b),
        });
    }
    return cb;
}

std::vector<uint32_t> reader_compile_args(const RelayPlan& plan, const tensor_args_t& t, const ttnn::Tensor& dq) {
    std::vector<uint32_t> args = {
        plan.cores,
        plan.head_dim_tiles,
        plan.block_tiles,
        kReady0SemId,
        kReady1SemId,
        kCreditFromPrevSemId,
        kCreditFromNextSemId,
        kEndpoint1SemId,
        kEndpoint2SemId,
        kSpillDoneSemId};
    for (const auto* tensor : {&t.query, &t.grad_output, &t.score_seed, &t.row_scalar, &dq, &t.grad_query_partial}) {
        tt::tt_metal::TensorAccessorArgs(tensor->buffer()).append_to(args);
    }
    return args;
}

std::vector<uint32_t> writer_compile_args(
    const RelayPlan& plan, const tensor_args_t& t, const ttnn::Tensor& dk, const ttnn::Tensor& dv) {
    std::vector<uint32_t> args = {
        plan.cores,
        plan.head_dim_tiles,
        plan.block_tiles,
        kReady0SemId,
        kReady1SemId,
        kEndpoint1SemId,
        kEndpoint2SemId,
        kSpillDoneSemId,
        kPublishSrcSemId};
    for (const auto* tensor : {&t.key, &t.value, &dk, &dv, &t.grad_key_partial, &t.grad_value_partial}) {
        tt::tt_metal::TensorAccessorArgs(tensor->buffer()).append_to(args);
    }
    return args;
}

tt::tt_metal::KernelDescriptor compute_kernel(
    const tt::tt_metal::CoreRangeSet& region, const RelayPlan& plan, uint32_t d) {
    const auto head_dim = static_cast<float>(d);
    const std::vector<uint32_t> args = {
        plan.cores,
        plan.head_dim_tiles,
        plan.block_tiles,
        get_block_size(plan.head_dim_tiles, kFp32DstHalfSyncTiles),
        std::bit_cast<uint32_t>(1.0F / std::sqrt(head_dim)),
        std::bit_cast<uint32_t>(std::sqrt(head_dim))};
    // The running dQ, dK and dV sums are only copied through DST, so they keep all 32 bits.
    std::vector<tt::tt_metal::UnpackToDestMode> unpack_modes(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    unpack_modes[cb::kGradQuerySeed] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    unpack_modes[cb::kGradKeyAccum] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    unpack_modes[cb::kGradValueAccum] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    unpack_modes[cb::kGradKeySeed] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    unpack_modes[cb::kGradValueSeed] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    return make_compute_kernel_descriptor(
        region,
        args,
        /*defines=*/{},
        kComputeKernelPath,
        /*fp32_dest_acc_en=*/true,
        std::move(unpack_modes),
        tt::tt_metal::MathFidelity::HiFi4,
        /*math_approx_mode=*/false,
        /*dst_full_sync_en=*/false);
}

void add_kernels(
    tt::tt_metal::ProgramDescriptor& desc,
    const tt::tt_metal::CoreRangeSet& region,
    const RelayPlan& plan,
    const tensor_args_t& t,
    const tensor_return_value_t& output) {
    const auto& [dq, dk, dv] = output;
    const uint32_t d = t.query.logical_shape()[-1];
    // Writer takes RISCV_0/NOC_0 so its loopback endpoint multicast uses the default NOC_0 coordinate order while
    // reader takes RISCV_1/NOC_1.
    auto reader = make_kernel_descriptor(
        kReaderKernelPath,
        region,
        reader_compile_args(plan, t, dq),
        /*defines=*/{},
        tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_1, .noc = tt::tt_metal::NOC::NOC_1});
    reader.emplace_common_runtime_args(
        {t.query.buffer(),
         t.grad_output.buffer(),
         t.score_seed.buffer(),
         t.row_scalar.buffer(),
         dq.buffer(),
         t.grad_query_partial.buffer()});
    auto writer = make_kernel_descriptor(
        kWriterKernelPath,
        region,
        writer_compile_args(plan, t, dk, dv),
        /*defines=*/{},
        tt::tt_metal::DataMovementConfigDescriptor{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0, .noc = tt::tt_metal::NOC::NOC_0});
    writer.emplace_common_runtime_args(
        {t.key.buffer(),
         t.value.buffer(),
         dk.buffer(),
         dv.buffer(),
         t.grad_key_partial.buffer(),
         t.grad_value_partial.buffer()});
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(compute_kernel(region, plan, d));
}

void add_group_runtime_args(
    tt::tt_metal::ProgramDescriptor& desc,
    const ttnn::distributed::MeshDevice& device,
    const RelayPlan& plan,
    uint32_t g,
    const RelayGroupHeads& heads) {
    const RelaySchedule sched(plan.cores);
    const auto noc_of = [&](uint32_t c) { return device.worker_core_from_logical_core(relay_core_of(plan, g, c)); };
    const auto range = relay_group_range(plan, g);
    const auto mcast_start = device.worker_core_from_logical_core(range.start_coord);
    const auto mcast_end = device.worker_core_from_logical_core(range.end_coord);
    for (uint32_t c = 1U; c <= plan.cores; ++c) {
        const uint32_t prev_core = sched.prev_neighbor(c);
        const uint32_t next_core = sched.next_neighbor(c);
        const auto prev = noc_of(prev_core == kNoCore ? c : prev_core);
        const auto next = noc_of(next_core == kNoCore ? c : next_core);
        std::vector<uint32_t> reader = {
            c,
            static_cast<uint32_t>(prev.x),
            static_cast<uint32_t>(prev.y),
            static_cast<uint32_t>(next.x),
            static_cast<uint32_t>(next.y),
            heads.first_kv,
            heads.num_kv,
            heads.kv_stride,
            heads.group_size};
        std::vector<uint32_t> writer = {
            c,
            static_cast<uint32_t>(mcast_start.x),
            static_cast<uint32_t>(mcast_start.y),
            static_cast<uint32_t>(mcast_end.x),
            static_cast<uint32_t>(mcast_end.y),
            heads.first_kv,
            heads.num_kv,
            heads.kv_stride,
            heads.group_size};
        std::vector<uint32_t> compute = {c, heads.num_kv, heads.group_size};
        const auto core = relay_core_of(plan, g, c);
        desc.kernels[kReaderKernel].runtime_args.emplace_back(core, std::move(reader));
        desc.kernels[kWriterKernel].runtime_args.emplace_back(core, std::move(writer));
        desc.kernels[kComputeKernel].runtime_args.emplace_back(core, std::move(compute));
    }
}

}  // namespace

tt::tt_metal::ProgramDescriptor RelaySDPABackwardProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    const auto& query = tensor_args.query;
    const auto& device = *query.device();
    const auto [B, H, S, d] = query.logical_shape().to_array_4D();
    const uint32_t Hk = tensor_args.key.logical_shape()[1];
    const RelayPlan plan = plan_relay_layout(device, S, d, args.block_tiles);
    const auto group_heads = relay_assign_groups(plan.capacity, B, H, Hk);
    const auto groups = static_cast<uint32_t>(group_heads.size());
    const auto region = relay_plan_region(plan, groups);

    tt::tt_metal::ProgramDescriptor desc;
    for_each_relay_cb(plan.block_tiles, plan.head_dim_tiles, [&](const RelayCbSpec& spec) {
        desc.cbs.push_back(make_cb(region, spec));
    });
    for (uint32_t id = 0U; id < kNumSemaphores; ++id) {
        desc.semaphores.push_back(make_semaphore_descriptor(id, region, 0U));
    }
    add_kernels(desc, region, plan, tensor_args, output);
    for (uint32_t g = 0U; g < groups; ++g) {
        add_group_runtime_args(desc, device, plan, g, group_heads[g]);
    }
    return desc;
}

void RelaySDPABackwardProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const auto& [dq, dk, dv] = output;
    auto& reader = tt::tt_metal::GetCommonRuntimeArgs(program, kReaderKernel);
    reader[kQueryAddrIdx] = tensor_args.query.buffer()->address();
    reader[kGradOutputAddrIdx] = tensor_args.grad_output.buffer()->address();
    reader[kScoreSeedAddrIdx] = tensor_args.score_seed.buffer()->address();
    reader[kRowScalarAddrIdx] = tensor_args.row_scalar.buffer()->address();
    reader[kGradQueryAddrIdx] = dq.buffer()->address();
    reader[kGradQueryPartialAddrIdx] = tensor_args.grad_query_partial.buffer()->address();

    auto& writer = tt::tt_metal::GetCommonRuntimeArgs(program, kWriterKernel);
    writer[kKeyAddrIdx] = tensor_args.key.buffer()->address();
    writer[kValueAddrIdx] = tensor_args.value.buffer()->address();
    writer[kGradKeyAddrIdx] = dk.buffer()->address();
    writer[kGradValueAddrIdx] = dv.buffer()->address();
    writer[kGradKeyPartialAddrIdx] = tensor_args.grad_key_partial.buffer()->address();
    writer[kGradValuePartialAddrIdx] = tensor_args.grad_value_partial.buffer()->address();
}

}  // namespace ttml::metal::ops::relay_sdpa_bw::device

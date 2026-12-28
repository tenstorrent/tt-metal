// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_combine_program_factory.hpp"

#include <algorithm>
#include <string>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operations/experimental/deepseek_prefill/combine/device/combine_program_factory.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_program_factory.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

combine::CombineInputs combine_inputs(const RoutedExpertCombineInputs& tensor_args) {
    return {
        .dispatched_buffer = tensor_args.experts.output,
        .dispatched_metadata = tensor_args.dispatched_metadata,
        .expert_token_counts = tensor_args.experts.counts,
        .expert_region_offsets = tensor_args.experts.expert_region_offsets.value(),
        .norm_scales = tensor_args.norm_scales};
}

tt::tt_metal::WorkloadDescriptor RoutedExpertCombineProgramFactory::create_workload_descriptor(
    const RoutedExpertCombineParams& operation_attributes,
    const RoutedExpertCombineInputs& tensor_args,
    ttnn::Tensor& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    combine::ExpertDoneTargets targets;
    auto workload = combine::CombineProgramFactory::create_workload_descriptor(
        operation_attributes.combine, combine_inputs(tensor_args), tensor_return_value, tensor_coords, &targets);

    ttnn::Tensor expert_output = tensor_args.experts.output;
    auto experts = unified_routed_expert_ffn::UnifiedRoutedExpertFfnProgramFactory::create_descriptor(
        operation_attributes.experts, tensor_args.experts, expert_output);
    // The writers report each expert to every untilizer.
    auto writer = std::find_if(experts.kernels.begin(), experts.kernels.end(), [](const auto& kernel) {
        return kernel.kernel_source.ends_with("unified_routed_expert_ffn_writer.cpp");
    });
    TT_FATAL(writer != experts.kernels.end(), "The routed experts' program has no writer kernel");
    TT_FATAL(
        writer->core_ranges.num_cores() == operation_attributes.combine.num_expert_writers,
        "Combine waits for {} expert writers, the experts have {}",
        operation_attributes.combine.num_expert_writers,
        writer->core_ranges.num_cores());
    writer->defines.emplace_back("EXPERT_DONE_COMMON_RT", std::to_string(writer->common_runtime_args.size()));
    writer->named_compile_time_args.emplace_back("expert_done_cores", static_cast<uint32_t>(targets.cores.size()));
    for (const uint32_t semaphore_id : targets.semaphore_ids) {
        writer->common_runtime_args.push_back(semaphore_id);
    }
    auto* mesh_device = tensor_args.experts.x.device();
    for (const auto& core : targets.cores) {
        const auto noc_core = mesh_device->worker_core_from_logical_core(core);
        writer->common_runtime_args.push_back(static_cast<uint32_t>(noc_core.x));
        writer->common_runtime_args.push_back(static_cast<uint32_t>(noc_core.y));
    }

    for (auto& program : workload.programs) {
        program.descriptor = tt::tt_metal::merge_program_descriptors({program.descriptor, experts});
    }
    return workload;
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine

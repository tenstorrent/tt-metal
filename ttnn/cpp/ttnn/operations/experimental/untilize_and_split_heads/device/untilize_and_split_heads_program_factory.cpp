// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <string>
#include <string_view>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "untilize_and_split_heads_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

namespace {

constexpr std::string_view kKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/untilize_and_split_heads/device/kernels/";

// Output pages (of D/32 tiles each) in flight per DFB, so reading page p+1
// overlaps untilizing page p and writing page p-1.
constexpr uint32_t kPagesPerCb = 2;

}  // namespace

ttnn::device_operation::ProgramArtifacts
UntilizeAndSplitHeadsDeviceOperation::UntilizeAndSplitHeadsProgramFactory::create_program_artifacts(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args, Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName IN{"in"};
    const DFBSpecName OUT{"out"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const auto& input = tensor_args.input;
    const auto& in_shape = input.logical_shape();
    const uint32_t batch = in_shape[0];
    const uint32_t pages_per_head = tt::div_up(in_shape[1], tt::constants::TILE_HEIGHT);
    const uint32_t head_dim = in_shape[2] / attrs.num_heads;
    const uint32_t tiles_per_page = head_dim / tt::constants::TILE_WIDTH;
    const uint32_t num_pages = batch * attrs.num_heads * pages_per_head;

    const auto data_format = datatype_to_dataformat_converter(DataType::BFLOAT16);
    const uint32_t tile_nbytes = tt::tile_size(data_format);
    const uint32_t page_nbytes = tiles_per_page * tile_nbytes;  // 32 rows of D bf16

    auto* device = input.device();
    auto [num_cores, all_cores, core_group_1, core_group_2, pages_per_core_group_1, pages_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(device->compute_with_storage_grid_size(), num_pages);

    ProgramSpec spec;
    spec.name = "untilize_and_split_heads";
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()});
    for (const auto& name : {IN, OUT}) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_nbytes,
            .num_entries = kPagesPerCb * tiles_per_page,
            .data_format_metadata = data_format,
        });
    }

    KernelSpec reader{
        .unique_id = READER,
        .source = std::string(kKernelDir) + "reader_untilize_and_split_heads.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {
                {"tiles_per_page", tiles_per_page},
                {"num_heads", attrs.num_heads},
                {"pages_per_head", pages_per_head},
                {"tile_nbytes", tile_nbytes},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"first_page", "num_pages"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = std::string(kKernelDir) + "compute_untilize_and_split_heads.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .compile_time_args = {{"tiles_per_page", tiles_per_page}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages"}},
        .hw_config = ComputeHardwareConfig{},
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(kKernelDir) + "writer_untilize_and_split_heads.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = {{"tiles_per_page", tiles_per_page}, {"page_nbytes", page_nbytes}},
        .runtime_arg_schema = {.runtime_arg_names = {"first_page", "num_pages"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    uint32_t page_cursor = 0;
    for (const auto& core : corerange_to_cores(all_cores, num_cores, /*row_wise=*/true)) {
        uint32_t pages_here = 0;
        if (core_group_1.contains(core)) {
            pages_here = pages_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            pages_here = pages_per_core_group_2;
        } else {
            continue;
        }
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"first_page", page_cursor}, {"num_pages", pages_here}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_pages", pages_here}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"first_page", page_cursor}, {"num_pages", pages_here}});
        page_cursor += pages_here;
    }

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(compute));
    spec.kernels.push_back(std::move(writer));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "untilize_and_split_heads",
        .kernels = {READER, COMPUTE, WRITER},
        .target_nodes = all_cores,
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_run_args),
        std::move(compute_run_args),
        std::move(writer_run_args),
    };
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim

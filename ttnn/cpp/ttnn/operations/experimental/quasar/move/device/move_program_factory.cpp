// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// Metal 2.0 resource names (ProgramSpec scope).
const m2::KernelSpecName READER{"reader"};
const m2::KernelSpecName WRITER{"writer"};
const m2::DFBSpecName STAGING{"staging"};
const m2::TensorParamName INPUT{"input"};
const m2::TensorParamName OUTPUT{"output"};

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

uint32_t MoveProgramFactory::staging_entry_size(const Tensor& input, const Tensor& output) {
    // Each staging entry is the target of a src read and the source of a dst write, so keep the stricter of the
    // src/dst alignments (64 B for DRAM on Blackhole), not just the L1 alignment.
    const uint32_t page_alignment =
        std::max({tt::tt_metal::hal::get_l1_alignment(), input.buffer()->alignment(), output.buffer()->alignment()});
    return tt::align(input.mesh_buffer().page_size(), page_alignment);
}

ttnn::device_operation::ProgramArtifacts MoveProgramFactory::create_program_artifacts(
    const MoveOperationAttributes& operation_attributes,
    const MoveTensorArgs& tensor_args,
    Tensor& tensor_return_value) {
    using namespace CMAKE_UNIQUE_NAMESPACE;  // resolve the file-local ids below
    using namespace tt::constants;

    const Tensor& input = tensor_args.input_tensor;
    const Tensor& output = tensor_return_value;
    const bool backwards = operation_attributes.backwards;

    TT_FATAL(
        input.dtype() == output.dtype() && input.layout() == output.layout(),
        "ttnn.move: input and output must have the same dtype and layout");

    // A page of an interleaved tensor is a tile (TILE layout) or a stick (ROW_MAJOR), so one page-by-page
    // program covers both layouts.
    const tt::DataFormat data_format = datatype_to_dataformat_converter(input.dtype());
    const bool tilized = input.layout() == Layout::TILE;
    const uint32_t page_size = input.mesh_buffer().page_size();
    TT_FATAL(
        page_size == output.mesh_buffer().page_size(),
        "ttnn.move: input and output page sizes differ ({} vs {})",
        page_size,
        output.mesh_buffer().page_size());
    const uint32_t num_pages =
        tilized ? (output.physical_volume() / TILE_HW) : (output.physical_volume() / output.padded_shape()[-1]);

    const auto* device = output.device();
    // An overlapping move (one that could not take the MULTI_CORE_OVERLAP path) runs on a single core: walking
    // the pages in order (backwards when dst is above src) is then enough to read each src page before any dst
    // write reaches it.
    const CoreCoord grid =
        operation_attributes.single_core ? CoreCoord{1, 1} : device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = grid.y;
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_pages_per_core_group_1, num_pages_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(grid, num_pages);

    const uint32_t aligned_page_size = staging_entry_size(input, output);

    //
    // -------- Build the ProgramSpec --------
    //

    m2::ProgramSpec spec;
    spec.name = "move";

    // Staging DFB: the reader produces into it and the writer consumes from it (two kernels, so no
    // data-movement self-loop).
    spec.dataflow_buffers.push_back(m2::DataflowBufferSpec{
        .unique_id = STAGING,
        .entry_size = aligned_page_size,
        .num_entries = num_staging_entries,
        .data_format_metadata = data_format,
    });

    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    const m2::KernelSpec::CompileTimeArgs ctas = {
        {"page_size", page_size},
        {"backwards", static_cast<uint32_t>(backwards)},
    };
    const m2::Group<std::string> rta_names = {"start_id", "num_pages"};

    m2::KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/move/device/kernels/dataflow/"
            "move_interleaved_reader.cpp",
        .dfb_bindings =
            {
                m2::DFBBinding{
                    .dfb_spec_name = STAGING,
                    .accessor_name = "staging",
                    .endpoint_type = m2::DFBEndpointType::PRODUCER},
            },
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    reader.compile_time_args = ctas;
    reader.runtime_arg_schema.runtime_arg_names = rta_names;
    spec.kernels.push_back(reader);

    m2::KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/quasar/move/device/kernels/dataflow/"
            "move_interleaved_writer.cpp",
        .dfb_bindings =
            {
                m2::DFBBinding{
                    .dfb_spec_name = STAGING,
                    .accessor_name = "staging",
                    .endpoint_type = m2::DFBEndpointType::CONSUMER},
            },
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    writer.compile_time_args = ctas;
    writer.runtime_arg_schema.runtime_arg_names = rta_names;
    spec.kernels.push_back(writer);

    spec.work_units.push_back(m2::WorkUnitSpec{
        .name = "wu",
        .kernels = {READER, WRITER},
        .target_nodes = all_cores,
    });

    //
    // -------- Build the ProgramRunArgs --------
    //

    m2::ProgramRunArgs run_args;
    m2::KernelRunArgs reader_run_args;
    reader_run_args.kernel = READER;
    m2::KernelRunArgs writer_run_args;
    writer_run_args.kernel = WRITER;

    // Same core order and page split as the legacy copy program (column-major over the grid). Moving
    // backwards, the first core takes the last pages and each core walks its range downwards.
    uint32_t start_id = backwards ? num_pages - 1 : 0;
    for (uint32_t i = 0; i < num_cores; i++) {
        const CoreCoord core = {i / num_cores_y, i % num_cores_y};
        uint32_t num_pages_per_core = 0;
        if (core_group_1.contains(core)) {
            num_pages_per_core = num_pages_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_pages_per_core = num_pages_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }

        m2::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"start_id", start_id}, {"num_pages", num_pages_per_core}});
        m2::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"start_id", start_id}, {"num_pages", num_pages_per_core}});

        if (backwards) {
            start_id -= num_pages_per_core;
        } else {
            start_id += num_pages_per_core;
        }
    }

    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));

    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim::qsr

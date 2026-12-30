// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "move_program_factory.hpp"

#include <algorithm>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/mesh/allocator.hpp>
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

uint32_t MoveProgramFactory::staging_entry_size(
    uint32_t page_size, uint32_t l1_alignment, uint32_t input_alignment, uint32_t output_alignment) {
    // Each staging entry is the target of a src read and the source of a dst write, so keep the stricter of the
    // src/dst alignments (64 B for DRAM on Blackhole), not just the L1 alignment.
    return tt::align(page_size, std::max({l1_alignment, input_alignment, output_alignment}));
}

std::optional<std::pair<uint64_t, uint64_t>> MoveProgramFactory::staging_range_over_input(const Tensor& input) {
    if (input.memory_config().is_sharded() ||
        input.mesh_buffer().device_local_config().buffer_type != tt::tt_metal::BufferType::L1) {
        return std::nullopt;
    }
    // The staging DFB is the program's only DFB, so it sits at the start of the program-local L1 region. That region
    // starts at the L1 allocator base, aligned to the DRAM alignment (allocate_dfb), unless persistent L1 (e.g.
    // prefetcher pipes or a sub-device's local L1) has raised it; that is not visible here, so this check assumes
    // none. The output's alignment is not known yet, so take the stricter of the L1 and DRAM ones.
    const auto& allocator = *input.device()->allocator();
    const uint32_t dram_alignment = allocator.get_alignment(tt::tt_metal::BufferType::DRAM);
    const uint32_t entry_size = staging_entry_size(
        input.mesh_buffer().page_size(),
        tt::tt_metal::experimental::get_device_properties(*input.device()).node_local_mem_alignment(),
        input.buffer()->alignment(),
        std::max(allocator.get_alignment(tt::tt_metal::BufferType::L1), dram_alignment));
    const uint64_t staging_start =
        tt::align(allocator.get_base_allocator_addr(tt::tt_metal::HalMemType::L1), dram_alignment);
    const uint64_t staging_end = staging_start + (static_cast<uint64_t>(num_staging_entries) * entry_size);
    if (input.mesh_buffer().address() >= staging_end) {
        return std::nullopt;
    }
    return std::make_pair(staging_start, staging_end);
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

    const uint32_t aligned_page_size = staging_entry_size(
        page_size,
        tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment(),
        input.buffer()->alignment(),
        output.buffer()->alignment());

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

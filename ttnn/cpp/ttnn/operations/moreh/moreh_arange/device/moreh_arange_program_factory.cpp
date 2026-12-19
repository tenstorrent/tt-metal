// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_arange_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <bit>

namespace ttnn::operations::moreh::moreh_arange {

using namespace tt::tt_metal;

static constexpr const char* WRITER_KERNEL_TILE =
    "ttnn/cpp/ttnn/operations/moreh/moreh_arange/device/kernels/writer_moreh_arange.cpp";
static constexpr const char* WRITER_KERNEL_RM =
    "ttnn/cpp/ttnn/operations/moreh/moreh_arange/device/kernels/writer_moreh_arange_rm.cpp";

ttnn::device_operation::ProgramArtifacts MorehArangeOperation::MorehArangeProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& /*tensor_args*/,
    tensor_return_value_t& output) {
    auto dtype = output.dtype();
    auto W = output.padded_shape()[-1];
    auto Wt = tt::div_up(W, tt::constants::TILE_WIDTH);

    // INT32 outputs are generated with integer arithmetic on device: the host passes int32 start/step
    // (validated to be integral), so values above 2^24 are not rounded through float.
    uint32_t start_bits;
    uint32_t step_bits;
    if (dtype == DataType::INT32) {
        start_bits = std::bit_cast<uint32_t>(static_cast<int32_t>(operation_attributes.start));
        step_bits = std::bit_cast<uint32_t>(static_cast<int32_t>(operation_attributes.step));
    } else {
        start_bits = std::bit_cast<uint32_t>(static_cast<float>(operation_attributes.start));
        step_bits = std::bit_cast<uint32_t>(static_cast<float>(operation_attributes.step));
    }

    auto* device = output.device();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        split_work_to_cores(grid, Wt);

    const KernelSpecName WRITER{"writer"};
    const ScratchpadSpecName OUT_SCRATCH{"out"};
    const TensorParamName OUTPUT{"output"};

    // The writer fills one tile of values at a time and writes it out from L1: scratch, never a FIFO.
    auto out_data_format = datatype_to_dataformat_converter(dtype);
    const uint32_t out_tile_size = tile_size(out_data_format);

    ScratchpadSpec out_scratch{
        .unique_id = OUT_SCRATCH,
        .size_per_node = out_tile_size,
    };

    // Writer kernel
    KernelSpec::CompilerOptions::Defines writer_defines;
    switch (dtype) {
        case DataType::BFLOAT16: writer_defines["OUTPUT_DTYPE_BFLOAT16"] = "1"; break;
        case DataType::INT32: writer_defines["OUTPUT_DTYPE_INT32"] = "1"; break;
        case DataType::FLOAT32: writer_defines["OUTPUT_DTYPE_FLOAT32"] = "1"; break;
        default: TT_THROW("moreh_arange: unsupported output dtype {}", dtype);
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source = operation_attributes.untilize_out ? WRITER_KERNEL_RM : WRITER_KERNEL_TILE,
        .compiler_options = {.defines = std::move(writer_defines)},
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = OUT_SCRATCH, .accessor_name = "out"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"tile_offset", "num_tiles", "start", "step", "element_size", "last_chunk_bytes"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Runtime args per core
    // A ROW_MAJOR output is exactly W elements long (no tile padding in the last dim), so
    // the last chunk a core writes must be clamped to the logical width: a fixed
    // TILE_WIDTH-wide chunk would otherwise write past the end of the output buffer into
    // whatever tensor is allocated next in DRAM. The width of that last chunk is computed
    // here and handed to the kernel as a runtime argument.
    KernelRunArgs writer_run{.kernel = WRITER};
    const uint32_t element_size = output.element_size();
    const uint32_t last_chunk_width = ((W - 1) % tt::constants::TILE_WIDTH) + 1;
    uint32_t core_h = grid.y;
    for (uint32_t i = 0, tile_offset = 0; i < num_cores; i++) {
        CoreCoord core = {i / core_h, i % core_h};
        uint32_t num_tiles_per_core;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_2;
        } else {
            TT_FATAL(false, "Core not in specified core ranges");
        }

        // Only the very last chunk of the very last core can be partial: every core's
        // chunk range is a contiguous tile span, and tile_offset counts whole tiles.
        const bool writes_last_chunk = (tile_offset + num_tiles_per_core) == Wt;
        const uint32_t last_chunk_bytes =
            (writes_last_chunk ? last_chunk_width : tt::constants::TILE_WIDTH) * element_size;

        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            core,
            {{"tile_offset", tile_offset},
             {"num_tiles", num_tiles_per_core},
             {"start", start_bits},
             {"step", step_bits},
             {"element_size", element_size},
             {"last_chunk_bytes", last_chunk_bytes}});

        tile_offset += num_tiles_per_core;
    }

    ProgramSpec spec{
        .name = "moreh_arange",
        .kernels = {writer},
        .scratchpads = {out_scratch},
        .tensor_parameters = {TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()}},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {WRITER}, .target_nodes = all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(writer_run)};
    run_args.tensor_args = {{OUTPUT, TensorArgument{output.mesh_tensor()}}};

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::moreh::moreh_arange

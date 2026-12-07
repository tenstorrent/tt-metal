// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/non_zero_indices/device/non_zero_indices_program_factory.hpp"

#include <string>
#include <utility>

#include <ttnn/tensor/types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t TILE_H = 32;
constexpr uint32_t TILE_W = 32;

// Compute geometry parameters for the given input tensor.
// Returns the input DFB entry size and fills:
//   - geom_args: the reader's named runtime args (name, value); the set depends on the input layout
//   - aligned_output_bytes: aligned byte size of the output indices buffer page
uint32_t compute_geometry(
    const Tensor& input,
    const Tensor& out_indices,
    std::vector<std::pair<std::string, uint32_t>>& geom_args,
    uint32_t& aligned_output_bytes) {
    const bool is_tile = (input.layout() == Layout::TILE);
    const auto& lshape = input.logical_shape();
    const auto& pshape = input.padded_shape();
    aligned_output_bytes = out_indices.mesh_buffer().aligned_page_size();

    if (!is_tile) {
        // Use the buffer's physical page size so TensorAccessor gets the correct page size for
        // all layouts (interleaved, HEIGHT/WIDTH/BLOCK sharded). For HEIGHT_SHARDED this equals
        // last_dim * elem_size; for WIDTH/BLOCK_SHARDED it equals shard_width * elem_size.
        const uint32_t phys_page_bytes = input.mesh_buffer().page_size();
        const uint32_t elements_per_page = phys_page_bytes / input.element_size();
        // Use the buffer's allocator-aligned page size for the NOC transfer and interleaved
        // TensorAccessor stride, matching the buffer's actual per-page footprint in DRAM/L1.
        const uint32_t aligned_page_size = input.mesh_buffer().aligned_page_size();

        // For WIDTH/BLOCK_SHARDED each logical row is split across shards_per_row column shards,
        // so a row spans that many consecutive logical page ids. This is a page-count, not a core
        // grid width: under COL_MAJOR the shard grid is transposed onto the core grid, so the two
        // differ. TensorAccessor maps logical page ids to the physical bank and offset itself, so
        // neither core geometry nor shard orientation may enter the page-id math.
        const uint32_t logical_last_dim = lshape[3];
        const uint32_t shards_per_row =
            (elements_per_page < logical_last_dim) ? (logical_last_dim / elements_per_page) : 1;
        // Logical rows only: num_dev_pages() also counts shard padding pages, which must not be scanned.
        const uint32_t num_rows = lshape[0] * lshape[1] * lshape[2];

        geom_args = {
            {"aligned_output_bytes", aligned_output_bytes},
            {"total_rows", num_rows},
            {"elements_per_page", elements_per_page},
            {"aligned_page_size", aligned_page_size},
            {"shards_per_row", shards_per_row},
            {"logical_N", lshape[1]},  // N-dimension for (b,n,h,c) index decomposition
            {"logical_H", lshape[2]},  // H-dimension for (b,n,h,c) index decomposition
        };
        return aligned_page_size;
    }
    const uint32_t tile_page_size = input.mesh_buffer().aligned_page_size();

    const uint32_t B = lshape[0];
    const uint32_t N = lshape[1];
    const uint32_t logical_H = lshape[2];
    const uint32_t logical_C = lshape[3];
    const uint32_t num_tile_rows = pshape[2] / TILE_H;
    const uint32_t num_tile_cols = pshape[3] / TILE_W;

    geom_args = {
        {"aligned_output_bytes", aligned_output_bytes},
        {"B", B},
        {"N", N},
        {"logical_H", logical_H},
        {"logical_C", logical_C},
        {"num_tile_rows", num_tile_rows},
        {"num_tile_cols", num_tile_cols},
        {"tile_page_size", tile_page_size},
    };
    return tile_page_size;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts NonZeroIndicesProgramFactory::create_program_artifacts(
    const NonzeroParams& /*operation_attributes*/, const NonzeroInputs& tensor_args, NonzeroResult& output_tensors) {
    const auto& input = tensor_args.input;
    const auto& out_num_indices = std::get<0>(output_tensors);
    const auto& out_indices = std::get<1>(output_tensors);
    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& out_num_indices_mesh_tensor = out_num_indices.mesh_tensor();
    const auto& out_indices_mesh_tensor = out_indices.mesh_tensor();

    const bool is_tile = (input.layout() == Layout::TILE);

    std::vector<std::pair<std::string, uint32_t>> geom_args;
    uint32_t aligned_output_bytes = 0;
    const uint32_t input_page_size = compute_geometry(input, out_indices, geom_args, aligned_output_bytes);

    const NodeCoord node = {0, 0};

    const tt::DataFormat input_dfb_data_format = datatype_to_dataformat_converter(input.dtype());
    const tt::DataFormat output_dfb_data_format = datatype_to_dataformat_converter(DataType::UINT32);

    // Resource names
    const KernelSpecName READER{"reader"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName OUTPUT_DFB_0{"output_0"};
    const DFBSpecName OUTPUT_DFB_1{"output_1"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUT_NUM_INDICES{"out_num_indices"};
    const TensorParamName OUT_INDICES{"out_indices"};

    // The reader is the only kernel that touches each of the three DFBs: it fills each one and is its only
    // user. So each is self-looped (bound to the reader as both PRODUCER and CONSUMER).

    // Input DFB: single-buffered (barrier is issued after each read, no overlap benefit from double-buffering)
    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = input_page_size,
        .num_entries = 1,
        .data_format_metadata = input_dfb_data_format,
    };

    // Output DFB 0: count tensor (32 bytes fixed)
    DataflowBufferSpec output_dfb_0{
        .unique_id = OUTPUT_DFB_0,
        .entry_size = 32,
        .num_entries = 2,
        .data_format_metadata = output_dfb_data_format,
    };

    // Output DFB 1: indices staging buffer (worst case: all elements non-zero → volume × 4 × 4 bytes)
    DataflowBufferSpec output_dfb_1{
        .unique_id = OUTPUT_DFB_1,
        .entry_size = aligned_output_bytes,
        .num_entries = 2,
        .data_format_metadata = output_dfb_data_format,
    };

    KernelSpec::CompilerOptions::Defines defines = {{"NUM_BYTES", std::to_string(input.element_size())}};
    if (is_tile) {
        defines.insert({"INPUT_IS_TILE", "1"});
    }
    // IS_FLOAT: -0.0 has a non-zero bit pattern (sign bit set, all others clear).
    // The kernel must mask the sign bit before the != 0 check so that -0.0 is
    // treated as zero, matching torch.nonzero() semantics.
    if (is_floating_point(input.dtype())) {
        defines.insert({"IS_FLOAT", "1"});
    }

    // The runtime-arg set follows the INPUT_IS_TILE define: the ROW_MAJOR and TILE kernel paths read
    // different geometry args.
    // Geometry args are fixed by the tensor spec (part of the program cache key).
    KernelSpec::RuntimeArgSchema runtime_arg_schema;
    KernelRunArgs reader_run_args{.kernel = READER};
    for (const auto& [name, value] : geom_args) {
        runtime_arg_schema.runtime_arg_names.push_back(name);
        reader_run_args.runtime_arg_values[name][node] = value;
    }

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/non_zero_indices/device/kernels/dataflow/"
            "non_zero_indices_sc_reader.cpp",
        .compiler_options =
            {
                .defines = std::move(defines),
            },
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB_0,
                    .accessor_name = "output_0",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB_0,
                    .accessor_name = "output_0",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB_1,
                    .accessor_name = "output_1",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB_1,
                    .accessor_name = "output_1",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = OUT_NUM_INDICES, .accessor_name = "out_num_indices"},
                TensorBinding{.tensor_parameter_name = OUT_INDICES, .accessor_name = "out_indices"},
            },
        .runtime_arg_schema = std::move(runtime_arg_schema),
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    ProgramSpec spec{
        .name = "non_zero_indices",
        .kernels = {std::move(reader)},
        .dataflow_buffers = {input_dfb, output_dfb_0, output_dfb_1},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUT_NUM_INDICES, .spec = out_num_indices_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUT_INDICES, .spec = out_indices_mesh_tensor.tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{.name = "main", .kernels = {READER}, .target_nodes = node},
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args)};
    run_args.tensor_args = {
        {INPUT, input_mesh_tensor},
        {OUT_NUM_INDICES, out_num_indices_mesh_tensor},
        {OUT_INDICES, out_indices_mesh_tensor},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim

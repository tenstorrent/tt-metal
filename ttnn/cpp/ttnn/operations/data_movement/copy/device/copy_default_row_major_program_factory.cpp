// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "copy_device_operation.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <cstdint>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"

namespace ttnn::prim {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace m2 = tt::tt_metal;

namespace {

constexpr const char* KERNEL_READER =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/redistribute_pages_row_major_reader.cpp";
constexpr const char* KERNEL_WRITER =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/redistribute_pages_row_major_writer.cpp";
constexpr const char* KERNEL_PARALLEL_READER =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/redistribute_pages_row_major_parallel_reader.cpp";
constexpr const char* KERNEL_PARALLEL_WRITER =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/redistribute_pages_row_major_parallel_writer.cpp";
constexpr const char* KERNEL_WHOLE_ROWS_READER =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/copy_whole_rows_batched_reader.cpp";
constexpr const char* KERNEL_WHOLE_ROWS_WRITER =
    "ttnn/cpp/ttnn/operations/data_movement/copy/device/kernels/copy_whole_rows_batched_writer.cpp";

// A batch of the whole-row path is at most this many rows and bytes, so the transfers behind one barrier stay
// bounded in count and in bytes.
constexpr std::uint32_t WHOLE_ROWS_MAX_ROWS_PER_BATCH = 32;
constexpr std::uint32_t WHOLE_ROWS_MAX_BATCH_BYTES = 32 * 1024;

}  // namespace

CopyDeviceOperation::DefaultRowMajor::WholeRowPlan CopyDeviceOperation::DefaultRowMajor::whole_row_plan(
    const Tensor& input, const tt::tt_metal::MemoryConfig& output_memory_config, tt::tt_metal::DataType output_dtype) {
    auto* device = input.device();
    if (device->arch() != tt::ARCH::QUASAR || input.is_sharded() || output_memory_config.is_sharded() ||
        input.dtype() != output_dtype) {
        return {};
    }
    // A ring entry is the row rounded up to the stricter of the two buffer alignments, so that a row keeps its
    // low address bits from the source page through the ring to the destination page. The output's alignment
    // comes from the allocator by buffer type, which is the value its buffer gets, because the program hash asks
    // before it has an output tensor to look at.
    const std::uint32_t alignment = std::max<std::uint32_t>(
        input.mesh_buffer().alignment(), device->allocator()->get_alignment(output_memory_config.buffer_type()));
    const std::uint64_t row_bytes = std::uint64_t{input.logical_shape()[-1]} * input.element_size();
    if (row_bytes == 0 || row_bytes > WHOLE_ROWS_MAX_BATCH_BYTES) {
        return {};
    }
    const std::uint32_t entry_bytes = tt::round_up(static_cast<std::uint32_t>(row_bytes), alignment);
    if (entry_bytes > WHOLE_ROWS_MAX_BATCH_BYTES) {
        return {};
    }
    const std::uint32_t rows_per_batch =
        std::min(WHOLE_ROWS_MAX_BATCH_BYTES / entry_bytes, WHOLE_ROWS_MAX_ROWS_PER_BATCH);
    // L1 is asked last, so that the answer, and with it the program hash, does not change with L1 for a copy
    // that keeps the page-by-page path anyway.
    const std::uint64_t ring_bytes = std::uint64_t{2} * rows_per_batch * entry_bytes;
    if (ring_bytes > ttnn::operations::core::usable_program_l1_capacity(device)) {
        return {};
    }
    return {.entry_bytes = entry_bytes, .rows_per_batch = rows_per_batch};
}

ttnn::device_operation::ProgramArtifacts CopyDeviceOperation::DefaultRowMajor::create_program_artifacts(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& output_tensor) {
    const auto& input = tensor_args.input;
    const auto& output = output_tensor;

    const auto bytes_per_element = input.element_size();
    const auto elements_per_tensor_row = input.logical_shape()[-1];
    std::uint32_t num_input_pages_in_row = 1;
    std::uint32_t num_output_pages_in_row = 1;
    std::uint32_t elements_per_output_page = output.logical_shape()[-1];
    std::uint32_t elements_per_input_page = input.logical_shape()[-1];

    if (input.is_sharded() && input.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        std::uint32_t input_shard_width =
            (input.shard_spec().has_value() ? input.shard_spec().value().shape[1]
                                            : input.nd_shard_spec().value().shard_shape[-1]);
        num_input_pages_in_row = tt::div_up(elements_per_tensor_row, input_shard_width);
        elements_per_input_page = input_shard_width;
    }
    if (output.is_sharded() && output.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED) {
        std::uint32_t output_shard_width =
            (output.shard_spec().has_value() ? output.shard_spec().value().shape[1]
                                             : output.nd_shard_spec().value().shard_shape[-1]);
        num_output_pages_in_row = tt::div_up(elements_per_tensor_row, output_shard_width);
        elements_per_output_page = output_shard_width;
    }

    auto* device = input.device();

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();

    const std::uint32_t total_logical_rows = input.logical_volume() / input.logical_shape()[-1];

    // Chosen empirically to prevent large row OOM DFB error; also caps the per-unit DFB entry below.
    constexpr std::uint32_t MAX_SUBBLOCK_SIZE_BYTES = 65536 * 4;
    // Wide, short tensors otherwise assign work by logical row and leave most cores idle (a [1, 3, W]
    // row-major state redistributed into 128-byte ND pages ran on three cores). When there are fewer
    // rows than cores and both endpoint page boundaries share an aligned unit, distribute those units
    // independently across the compute grid instead. Tall tensors keep the per-row path: one unit per
    // NoC transaction would cost them far more round trips than the row split.
    const std::uint32_t num_compute_cores = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    const std::uint32_t common_page_elements = std::gcd(elements_per_input_page, elements_per_output_page);
    const std::uint32_t common_page_bytes = common_page_elements * bytes_per_element;
    const std::uint32_t required_alignment =
        std::max(input.mesh_buffer().alignment(), output.mesh_buffer().alignment());
    const bool can_parallelize_pages =
        total_logical_rows < num_compute_cores && common_page_elements < elements_per_tensor_row &&
        common_page_bytes <= MAX_SUBBLOCK_SIZE_BYTES && common_page_bytes % required_alignment == 0;

    if (can_parallelize_pages) {
        const std::uint32_t units_per_row = tt::div_up(elements_per_tensor_row, common_page_elements);
        const std::uint32_t total_units = total_logical_rows * units_per_row;
        auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, total_units);
        std::vector<CoreCoord> ordered_cores = corerange_to_cores(all_cores, num_cores, true);

        const m2::DFBSpecName UNIT{"unit"};
        const m2::TensorParamName INPUT{"input"};
        const m2::TensorParamName OUTPUT{"output"};
        const m2::KernelSpecName READER{"reader"};
        const m2::KernelSpecName WRITER{"writer"};

        m2::DataflowBufferSpec unit_dfb{
            .unique_id = UNIT,
            .entry_size = common_page_bytes,
            .num_entries = 2,
            .data_format_metadata = tt::tt_metal::datatype_to_dataformat_converter(input.dtype()),
        };

        m2::KernelSpec reader{
            .unique_id = READER,
            .source = KERNEL_PARALLEL_READER,
            .dfb_bindings =
                {
                    m2::DFBBinding{
                        .dfb_spec_name = UNIT,
                        .accessor_name = "unit",
                        .endpoint_type = m2::DFBEndpointType::PRODUCER,
                    },
                },
            .tensor_bindings =
                {
                    m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
                },
            .compile_time_args =
                {
                    {"units_per_row", units_per_row},
                    {"input_pages_per_row", num_input_pages_in_row},
                    {"input_page_elements", elements_per_input_page},
                    {"row_elements", elements_per_tensor_row},
                    {"unit_elements", common_page_elements},
                    {"element_bytes", bytes_per_element},
                },
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"start_unit", "num_units"},
                },
            .hw_config = ttnn::create_reader_datamovement_config(),
        };

        m2::KernelSpec writer{
            .unique_id = WRITER,
            .source = KERNEL_PARALLEL_WRITER,
            .dfb_bindings =
                {
                    m2::DFBBinding{
                        .dfb_spec_name = UNIT,
                        .accessor_name = "unit",
                        .endpoint_type = m2::DFBEndpointType::CONSUMER,
                    },
                },
            .tensor_bindings =
                {
                    m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
                },
            .compile_time_args =
                {
                    {"units_per_row", units_per_row},
                    {"output_pages_per_row", num_output_pages_in_row},
                    {"output_page_elements", elements_per_output_page},
                    {"row_elements", elements_per_tensor_row},
                    {"unit_elements", common_page_elements},
                    {"element_bytes", bytes_per_element},
                },
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"start_unit", "num_units"},
                },
            .hw_config = ttnn::create_writer_datamovement_config(),
        };

        m2::KernelRunArgs reader_run_args{.kernel = READER};
        m2::KernelRunArgs writer_run_args{.kernel = WRITER};
        std::uint32_t start_unit = 0;
        for (const auto& core : ordered_cores) {
            std::uint32_t units_to_process = units_per_core_group_1;
            if (core_group_2.contains(core)) {
                units_to_process = units_per_core_group_2;
            }
            m2::AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"start_unit", start_unit}, {"num_units", units_to_process}});
            m2::AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"start_unit", start_unit}, {"num_units", units_to_process}});
            start_unit += units_to_process;
        }

        m2::ProgramSpec spec{
            .name = "copy_default_row_major_parallel",
            .kernels = {std::move(reader), std::move(writer)},
            .dataflow_buffers = {std::move(unit_dfb)},
            .tensor_parameters =
                {
                    m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                    m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
                },
            .work_units =
                {
                    m2::WorkUnitSpec{
                        .name = "main",
                        .kernels = {READER, WRITER},
                        .target_nodes = all_cores,
                    },
                },
        };

        m2::ProgramRunArgs run_params;
        run_params.kernel_run_args.push_back(std::move(reader_run_args));
        run_params.kernel_run_args.push_back(std::move(writer_run_args));
        run_params.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
        run_params.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

        return ttnn::device_operation::ProgramArtifacts{
            .spec = std::move(spec),
            .run_params = std::move(run_params),
        };
    }

    auto [num_cores, all_cores, core_group_1, core_group_2, num_rows_per_core_group_1, num_rows_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, total_logical_rows);
    std::vector<CoreCoord> ordered_cores = corerange_to_cores(all_cores, num_cores, true);

    // On Quasar an interleaved row-major tensor whose rows fit a batch needs no re-cutting: a row is one page on
    // both sides, so it is read straight into the ring the writer drains, a batch of rows per barrier. The ring
    // holds two batches, 64 KB at most, and the copy keeps the general path when tensors leave too little L1 for
    // it (whole_row_plan()). Reader and writer sync the ring explicitly, which needs implicit sync off. The rows
    // are moved as bytes, so the data type must not change. Sharded tensors, rows larger than a batch and WH/BH
    // keep the general path. The path is reached only when the page split above was not taken.
    const WholeRowPlan whole_rows = whole_row_plan(input, output.memory_config(), output.dtype());
    if (whole_rows.rows_per_batch != 0) {
        const std::uint32_t bytes_per_tensor_row = elements_per_tensor_row * bytes_per_element;
        const std::uint32_t entry_bytes = whole_rows.entry_bytes;
        const std::uint32_t rows_per_batch = whole_rows.rows_per_batch;

        const m2::DFBSpecName ROWS{"rows"};
        const m2::TensorParamName INPUT{"input"};
        const m2::TensorParamName OUTPUT{"output"};
        const m2::KernelSpecName READER{"reader"};
        const m2::KernelSpecName WRITER{"writer"};

        m2::DataflowBufferSpec rows_dfb{
            .unique_id = ROWS,
            .entry_size = entry_bytes,
            .num_entries = 2 * rows_per_batch,
            .data_format_metadata = tt::tt_metal::datatype_to_dataformat_converter(output.dtype()),
        };

        m2::KernelSpec reader{
            .unique_id = READER,
            .source = KERNEL_WHOLE_ROWS_READER,
            .dfb_bindings = {m2::DFBBinding{
                .dfb_spec_name = ROWS,
                .accessor_name = "rows",
                .endpoint_type = m2::DFBEndpointType::PRODUCER,
            }},
            .tensor_bindings = {m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
            .compile_time_args = {{"rows_per_batch", rows_per_batch}, {"bytes_per_row", bytes_per_tensor_row}},
            .runtime_arg_schema = {.runtime_arg_names = {"start_row", "num_rows_to_process"}},
            .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
        };

        m2::KernelSpec writer{
            .unique_id = WRITER,
            .source = KERNEL_WHOLE_ROWS_WRITER,
            .dfb_bindings = {m2::DFBBinding{
                .dfb_spec_name = ROWS,
                .accessor_name = "rows",
                .endpoint_type = m2::DFBEndpointType::CONSUMER,
            }},
            .tensor_bindings = {m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
            .compile_time_args = {{"rows_per_batch", rows_per_batch}, {"bytes_per_row", bytes_per_tensor_row}},
            .runtime_arg_schema = {.runtime_arg_names = {"start_row", "num_rows_to_process"}},
            .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
        };

        m2::KernelRunArgs reader_run_args{.kernel = READER};
        m2::KernelRunArgs writer_run_args{.kernel = WRITER};
        std::uint32_t start_row_id = 0;
        for (const auto& core : ordered_cores) {
            const std::uint32_t rows =
                core_group_2.contains(core) ? num_rows_per_core_group_2 : num_rows_per_core_group_1;
            m2::AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values, core, {{"start_row", start_row_id}, {"num_rows_to_process", rows}});
            m2::AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values, core, {{"start_row", start_row_id}, {"num_rows_to_process", rows}});
            start_row_id += rows;
        }

        m2::ProgramSpec spec{
            .name = "copy_default_row_major_whole_rows",
            .kernels = {std::move(reader), std::move(writer)},
            .dataflow_buffers = {std::move(rows_dfb)},
            .tensor_parameters =
                {
                    m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                    m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
                },
            .work_units =
                {
                    m2::WorkUnitSpec{
                        .name = "main",
                        .kernels = {READER, WRITER},
                        .target_nodes = all_cores,
                    },
                },
        };

        m2::ProgramRunArgs run_params;
        run_params.kernel_run_args.push_back(std::move(reader_run_args));
        run_params.kernel_run_args.push_back(std::move(writer_run_args));
        run_params.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
        run_params.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

        return ttnn::device_operation::ProgramArtifacts{
            .spec = std::move(spec),
            .run_params = std::move(run_params),
        };
    }

    std::uint32_t input_page_size = input.mesh_buffer().page_size();
    // Since we are double buffering, the output page_size must be aligned so
    // the noc_write reads from an aligned address in the DFB
    std::uint32_t aligned_output_page_size = output.mesh_buffer().aligned_page_size();
    std::uint32_t input_subblock_size_bytes = elements_per_input_page * bytes_per_element;
    std::uint32_t output_subblock_size_bytes =
        elements_per_output_page *
        bytes_per_element;  // If the input/output row size is not too large, we can just set the subblock to be the
    // page and reduce the number of NoC reads/writes from/to pages.

    if (input_page_size >
        MAX_SUBBLOCK_SIZE_BYTES) {  // If the input/output row size is too large, the page size will be too large for
        // the DFB, so we process data in subblock units of MAX_SUBBLOCK_SIZE_BYTES instead
        input_page_size = MAX_SUBBLOCK_SIZE_BYTES;
        input_subblock_size_bytes = MAX_SUBBLOCK_SIZE_BYTES;
    }
    if (aligned_output_page_size > MAX_SUBBLOCK_SIZE_BYTES) {
        aligned_output_page_size = MAX_SUBBLOCK_SIZE_BYTES;
        output_subblock_size_bytes = MAX_SUBBLOCK_SIZE_BYTES;
    }

    // Dataflow buffer identities and tensor parameters.
    const m2::ScratchpadSpecName INPUT_PAGES{"input_pages"};  // reader-private L1 scratchpad
    const m2::DFBSpecName OUTPUT_PAGE{"output_page"};  // legacy c_1 — reader->writer output-page FIFO (double buffered)
    const m2::TensorParamName INPUT{"input"};
    const m2::TensorParamName OUTPUT{"output"};
    const m2::KernelSpecName READER{"reader"};
    const m2::KernelSpecName WRITER{"writer"};

    // Reader-private scratchpad for staging input pages (single entry). Formerly a self-loop DFB:
    // the reader both filled and drained it, so the FIFO machinery synchronized nothing — a shape
    // Quasar rejects. Converted to Scratchpad.
    m2::ScratchpadSpec input_pages_scratch{
        .unique_id = INPUT_PAGES,
        .size_per_node = input_page_size * 1,  // entry_size * num_entries
    };

    // The DFB that stores output pages. This one is double buffered, since it is shared between the reader
    // and writer kernels.
    const auto output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    m2::DataflowBufferSpec output_page_dfb{
        .unique_id = OUTPUT_PAGE,
        .entry_size = aligned_output_page_size,
        .num_entries = 2,
        .data_format_metadata = output_data_format,
    };

    m2::KernelSpec reader{
        .unique_id = READER,
        .source = KERNEL_READER,
        .dfb_bindings =
            {
                m2::DFBBinding{
                    .dfb_spec_name = OUTPUT_PAGE,
                    .accessor_name = "in1",
                    .endpoint_type = m2::DFBEndpointType::PRODUCER,
                },
            },
        // input_pages is touched by the reader alone (fill + drain): a private scratchpad.
        .scratchpad_bindings =
            {
                m2::ScratchpadBinding{.scratchpad_spec_name = INPUT_PAGES, .accessor_name = "in0"},
            },
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
            },
        .compile_time_args =
            {
                {"num_output_pages_in_row", num_output_pages_in_row},
                {"num_input_pages_in_row", num_input_pages_in_row},
                {"elements_per_output_page", elements_per_output_page},
                {"bytes_per_element", bytes_per_element},
                {"elements_per_input_page", elements_per_input_page},
                {"elements_per_tensor_row", elements_per_tensor_row},
                {"bytes_per_input_subblock", input_subblock_size_bytes},
                {"bytes_per_output_subblock", output_subblock_size_bytes},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_row", "num_rows_to_process"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    m2::KernelSpec writer{
        .unique_id = WRITER,
        .source = KERNEL_WRITER,
        .dfb_bindings =
            {
                m2::DFBBinding{
                    .dfb_spec_name = OUTPUT_PAGE,
                    .accessor_name = "in1",
                    .endpoint_type = m2::DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                m2::TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
            },
        .compile_time_args =
            {
                {"num_output_pages_in_row", num_output_pages_in_row},
                {"elements_per_output_page", elements_per_output_page},
                {"bytes_per_element", bytes_per_element},
                {"elements_per_tensor_row", elements_per_tensor_row},
                {"bytes_per_output_subblock", output_subblock_size_bytes},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_row", "num_rows_to_process"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Runtime args: each core owns a contiguous span of logical rows.
    m2::KernelRunArgs reader_run_args{.kernel = READER};
    m2::KernelRunArgs writer_run_args{.kernel = WRITER};
    std::uint32_t start_row_id = 0;
    for (const auto& core : ordered_cores) {
        std::uint32_t num_rows_to_process = num_rows_per_core_group_1;
        if (core_group_2.contains(core)) {
            num_rows_to_process = num_rows_per_core_group_2;
        }
        m2::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"start_row", start_row_id}, {"num_rows_to_process", num_rows_to_process}});
        m2::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"start_row", start_row_id}, {"num_rows_to_process", num_rows_to_process}});
        start_row_id += num_rows_to_process;
    }

    m2::ProgramSpec spec{
        .name = "copy_default_row_major",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {std::move(output_page_dfb)},
        .scratchpads = {std::move(input_pages_scratch)},
        .tensor_parameters =
            {
                m2::TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                m2::TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units =
            {
                m2::WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    m2::ProgramRunArgs run_params;
    run_params.kernel_run_args.push_back(std::move(reader_run_args));
    run_params.kernel_run_args.push_back(std::move(writer_run_args));
    run_params.tensor_args.emplace(INPUT, m2::TensorArgument{input.mesh_tensor()});
    run_params.tensor_args.emplace(OUTPUT, m2::TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_params),
    };
}

}  // namespace ttnn::prim

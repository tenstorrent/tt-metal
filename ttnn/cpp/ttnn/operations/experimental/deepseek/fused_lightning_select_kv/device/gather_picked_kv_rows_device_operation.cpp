// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "gather_picked_kv_rows_device_operation.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "fused_lightning_select_kv_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv {

using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

GatherPickedKvRowsDeviceOperation::program_factory_t GatherPickedKvRowsDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return ProgramFactory{};
}

void GatherPickedKvRowsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& picks = tensor_args.picks;
    const auto& kv_cache = tensor_args.kv_cache;
    const auto& page_table = tensor_args.page_table_tensor;
    const auto& output = tensor_args.output_tensor;
    for (const Tensor* t : {&picks, &kv_cache, &page_table, &output}) {
        TT_FATAL(
            t->storage_type() == StorageType::DEVICE && t->layout() == Layout::ROW_MAJOR,
            "gather_picked_kv_rows: every tensor must be ROW_MAJOR on device");
    }
    TT_FATAL(
        picks.dtype() == DataType::UINT32 && picks.logical_shape().rank() == 4 &&
            picks.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
            picks.buffer()->buffer_type() == BufferType::L1,
        "gather_picked_kv_rows: picks must be [num_cores, 1, Sq, 4 + k] UINT32 HEIGHT_SHARDED in L1, got {} {}",
        picks.logical_shape(),
        picks.memory_config());
    const uint32_t num_queries = picks.logical_shape()[-2];
    const uint32_t row_words = picks.logical_shape()[-1];
    const auto& shard = picks.memory_config().shard_spec().value();
    TT_FATAL(
        shard.shape[0] == num_queries && shard.shape[1] == row_words && row_words > kPicksHeaderWords &&
            row_words % 4 == 0 && num_queries <= kMaxQueryRows,
        "gather_picked_kv_rows: every core must hold one [Sq, 4 + k] replica of the picks (k a multiple of 4), got {}",
        picks.memory_config());
    TT_FATAL(
        kv_cache.logical_shape().rank() == 4 && kv_cache.logical_shape()[1] == 1 && !kv_cache.is_sharded() &&
            !output.is_sharded() && output.logical_shape().rank() == 4 && output.dtype() == kv_cache.dtype() &&
            output.logical_shape()[-1] == kv_cache.logical_shape()[-1],
        "gather_picked_kv_rows: kv_cache [num_blocks, 1, block_size, Dh] and output_tensor [1, 1, rows, Dh] must be "
        "interleaved with one dtype, got {} and {}",
        kv_cache.logical_shape(),
        output.logical_shape());
    TT_FATAL(
        page_table.dtype() == DataType::INT32 && page_table.logical_shape().rank() == 2 &&
            page_table.logical_shape()[0] == 1 && !page_table.is_sharded(),
        "gather_picked_kv_rows: page_table_tensor must be [1, max_blocks] INT32 interleaved, got {}",
        page_table.logical_shape());
    const uint32_t k = row_words - kPicksHeaderWords;
    TT_FATAL(
        (num_queries == 1 || args.output_row_stride >= k) &&
            args.output_row_offset + (num_queries - 1) * args.output_row_stride + k <=
                output.logical_shape()[0] * output.logical_shape()[1] * output.logical_shape()[2],
        "gather_picked_kv_rows: {} query rows of {} picks at row {}, {} apart, do not fit output_tensor {}",
        num_queries,
        k,
        args.output_row_offset,
        args.output_row_stride,
        output.logical_shape());
}

GatherPickedKvRowsDeviceOperation::spec_return_value_t GatherPickedKvRowsDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.output_tensor.tensor_spec();
}

GatherPickedKvRowsDeviceOperation::tensor_return_value_t GatherPickedKvRowsDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return tensor_args.output_tensor;
}

ttnn::device_operation::ProgramArtifacts GatherPickedKvRowsDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    constexpr const char* kSource =
        "ttnn/cpp/ttnn/operations/experimental/deepseek/fused_lightning_select_kv/device/kernels/dataflow/"
        "gather_picked_kv_rows.cpp";
    // Rows staged per kernel: one half is read while the other half's writes drain.
    constexpr uint32_t kStageRows = 32;

    const TensorParamName PICKS{"picks"};
    const TensorParamName KV_CACHE{"kv_cache"};
    const TensorParamName PAGE_TABLE{"page_table"};
    const TensorParamName OUTPUT{"output"};
    const CoreRangeSet& grid = tensor_args.picks.memory_config().shard_spec()->grid;
    const auto cores = corerange_to_cores(grid, std::nullopt, /*row_wise=*/true);
    const uint32_t num_queries = tensor_args.picks.logical_shape()[-2];
    const uint32_t table_bytes = static_cast<uint32_t>(tensor_args.page_table_tensor.buffer()->page_size());

    ProgramSpec spec{.name = "gather_picked_kv_rows"};
    spec.tensor_parameters = {
        TensorParameter{.unique_id = PICKS, .spec = tensor_args.picks.tensor_spec()},
        TensorParameter{.unique_id = KV_CACHE, .spec = tensor_args.kv_cache.tensor_spec()},
        TensorParameter{.unique_id = PAGE_TABLE, .spec = tensor_args.page_table_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
    };
    ProgramRunArgs run_args;
    WorkUnitSpec work{.name = "gather_picked_kv_rows", .target_nodes = grid};

    // Both data-movement RISCs run the same kernel, each on its own NoC and its own share of the picks: worker
    // 2 * core + r.
    for (uint32_t r = 0; r < 2; ++r) {
        const KernelSpecName name{r == 0 ? "reader" : "writer"};
        const DFBSpecName stage{r == 0 ? "stage0" : "stage1"};
        const DFBSpecName table{r == 0 ? "table0" : "table1"};
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = stage,
            .entry_size = static_cast<uint32_t>(tensor_args.kv_cache.buffer()->page_size()),
            .num_entries = kStageRows,
            .data_format_metadata = datatype_to_dataformat_converter(tensor_args.kv_cache.dtype()),
        });
        // Room for the slice of the page table a worker's picks span, read from a 64 B boundary.
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = table,
            .entry_size = tt::round_up(table_bytes, 64u) + 64,
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::UInt32,
        });
        KernelSpec kernel{
            .unique_id = name,
            .source = kSource,
            .dfb_bindings =
                {DFBBinding{
                     .dfb_spec_name = stage, .accessor_name = "stage", .endpoint_type = DFBEndpointType::PRODUCER},
                 DFBBinding{
                     .dfb_spec_name = stage, .accessor_name = "stage", .endpoint_type = DFBEndpointType::CONSUMER},
                 DFBBinding{
                     .dfb_spec_name = table, .accessor_name = "table", .endpoint_type = DFBEndpointType::PRODUCER},
                 DFBBinding{
                     .dfb_spec_name = table, .accessor_name = "table", .endpoint_type = DFBEndpointType::CONSUMER}},
            .tensor_bindings =
                {TensorBinding{.tensor_parameter_name = PICKS, .accessor_name = "picks"},
                 TensorBinding{.tensor_parameter_name = KV_CACHE, .accessor_name = "kv_cache"},
                 TensorBinding{.tensor_parameter_name = PAGE_TABLE, .accessor_name = "page_table"},
                 TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
            .compile_time_args =
                {{"num_queries", num_queries},
                 {"picks_row_words", static_cast<uint32_t>(tensor_args.picks.logical_shape()[-1])},
                 {"block_size", static_cast<uint32_t>(tensor_args.kv_cache.logical_shape()[-2])},
                 {"stage_rows", kStageRows},
                 {"num_workers", static_cast<uint32_t>(2 * cores.size())},
                 {"output_row_offset", args.output_row_offset},
                 {"output_row_stride", args.output_row_stride}},
            .runtime_arg_schema = {.runtime_arg_names = {"worker"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        };
        if (r == 1) {
            kernel.hw_config = ttnn::create_writer_datamovement_config();
        }
        spec.kernels.push_back(std::move(kernel));
        work.kernels.push_back(name);

        KernelRunArgs kernel_args{.kernel = name};
        for (uint32_t i = 0; i < cores.size(); ++i) {
            AddRuntimeArgsForNode(kernel_args.runtime_arg_values, cores[i], {{"worker", 2 * i + r}});
        }
        run_args.kernel_run_args.push_back(std::move(kernel_args));
    }
    spec.work_units = {std::move(work)};
    run_args.tensor_args = {
        {PICKS, tensor_args.picks.mesh_tensor()},
        {KV_CACHE, tensor_args.kv_cache.mesh_tensor()},
        {PAGE_TABLE, tensor_args.page_table_tensor.mesh_tensor()},
        {OUTPUT, output.mesh_tensor()},
    };
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv

namespace ttnn::prim {

ttnn::Tensor gather_picked_kv_rows(
    const ttnn::Tensor& picks,
    const ttnn::Tensor& kv_cache,
    const ttnn::Tensor& page_table_tensor,
    const ttnn::Tensor& output_tensor,
    uint32_t output_row_offset,
    std::optional<uint32_t> output_row_stride) {
    namespace op = ttnn::operations::experimental::deepseek::fused_lightning_select_kv;
    using OperationType = op::GatherPickedKvRowsDeviceOperation;
    const uint32_t row_words = picks.logical_shape()[-1];
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .output_row_offset = output_row_offset,
            .output_row_stride = output_row_stride.value_or(row_words - op::kPicksHeaderWords)},
        OperationType::tensor_args_t{
            .picks = picks,
            .kv_cache = kv_cache,
            .page_table_tensor = page_table_tensor,
            .output_tensor = output_tensor});
}

}  // namespace ttnn::prim

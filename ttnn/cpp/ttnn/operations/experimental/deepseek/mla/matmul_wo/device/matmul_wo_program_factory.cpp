// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_wo_device_operation.hpp"

#include <tt_stl/assert.hpp>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::operations::experimental::deepseek::mla {

using namespace tt::tt_metal;

namespace {

std::vector<CoreCoord> find_collector_core_coords(
    const CoreCoord& full_grid_size, const std::set<CoreCoord>& dram_cores_set, size_t num_collectors) {
    std::vector<CoreCoord> collector_core_coords;
    collector_core_coords.reserve(num_collectors);
    for (int32_t y = full_grid_size.y - 1; y >= 0; --y) {
        for (int32_t x = full_grid_size.x - 1; x >= 0; --x) {
            const auto core_coord = CoreCoord(x, y);
            if (!dram_cores_set.contains(core_coord)) {
                collector_core_coords.push_back(core_coord);
                if (collector_core_coords.size() == num_collectors) {
                    return collector_core_coords;
                }
            }
        }
    }

    // We come here if we did not find enough collector cores; TT_FATAL is expected not to return.
    TT_FATAL(false, "Failed to find {} cores", num_collectors);
    return {};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts MatmulWOProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& partials_tensor = std::get<1>(tensor_return_value);
    auto* device = input_tensor.device();

    // Get the cores for the program
    const auto dram_bank2core_coords =
        device->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::RISCV_0_default);

    const uint32_t num_cores = dram_bank2core_coords.size();
    auto dram_cores = CoreRangeSet(dram_bank2core_coords);

    // Let us find 7 cores that are not taken by the DRAM reader/writer kernels
    const auto full_grid_size = device->compute_with_storage_grid_size();

    // Let us create a set of DRAM cores so we can do an easy find operation
    const auto dram_cores_set = std::set<CoreCoord>(dram_bank2core_coords.begin(), dram_bank2core_coords.end());

    const auto collector_core_coords = find_collector_core_coords(full_grid_size, dram_cores_set, 7);
    const auto collector_cores = CoreRangeSet(collector_core_coords);

    // Collector i reduces output column i of every iteration into its own output shard and gathers the partials in
    // its shard of the partials tensor, which the DRAM cores address by shard id.
    const auto& output_shard_spec = tensor_args.output_tensor.shard_spec().value();
    const bool output_shards_row_major = output_shard_spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR;
    const auto output_shard_cores =
        corerange_to_cores(output_shard_spec.grid, output_shard_spec.grid.num_cores(), output_shards_row_major);
    TT_FATAL(
        output_shard_cores == collector_core_coords,
        "matmul_wo output must be sharded on the 7 collector cores in the order the op picks them (bottom-right "
        "first, skipping the DRAM reader cores), got output shard grid {}",
        output_shard_spec.grid.str());

    // Convert the collector core coordinates to physical coordinates
    std::vector<uint32_t> collector_core_physical_coords;
    collector_core_physical_coords.reserve(2 * collector_core_coords.size());
    for (const auto& core_coord : collector_core_coords) {
        const auto physical_core_coord = device->worker_core_from_logical_core(core_coord);
        collector_core_physical_coords.push_back(physical_core_coord.x);
        collector_core_physical_coords.push_back(physical_core_coord.y);
    }

    const KernelSpecName DM0{"dm0"};
    const KernelSpecName DM1{"dm1"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName DM1_COLLECTOR{"dm1_collector"};
    const KernelSpecName COMPUTE_COLLECTOR{"compute_collector"};

    const DFBSpecName R2C_W_DFB{"r2c_w"};
    const DFBSpecName S2C_IN_DFB{"s2c_in"};
    const DFBSpecName C2W_OUT_DFB{"c2w_out"};
    const DFBSpecName S2C_IN2_DFB{"s2c_in2"};
    const DFBSpecName S2C_OUT_DFB{"s2c_out"};

    const SemaphoreSpecName REDUCE_SEM{"reduce"};

    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName W_TENSOR{"w"};
    const TensorParamName OUTPUT_TENSOR{"output"};
    const TensorParamName PARTIALS_TENSOR{"partials"};

    ProgramSpec spec;
    spec.name = "matmul_wo";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_TENSOR, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = W_TENSOR, .spec = tensor_args.w_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT_TENSOR, .spec = tensor_args.output_tensor.tensor_spec()},
        TensorParameter{.unique_id = PARTIALS_TENSOR, .spec = partials_tensor.tensor_spec()},
    };

    // Dataflow buffers used in the Matmul WO operation
    /*
        ------------------------------------------------------------------------------------
        |     Name       |   Cores      |   Dtype    | Tile? | Tiles/DFB|  Total size (B) |
        ------------------------------------------------------------------------------------
        | r2c_w          | DRAM         | Bfp8_b     | true  |    7*3*2 |      45696      |
        | s2c_in(sh)     | DRAM         | Float16_b  | true  |    512   |      1048576    |
        | c2w_out        | DRAM         | Float16_b  | true  |    28    |      57344      |
        | s2c_in2(sh)    | collector    | Float16_b  | true  |    48    |      98304      |
        | s2c_out(sh)    | collector    | Float16_b  | true  |    4     |      8192       |
        ------------------------------------------------------------------------------------
    */
    const uint32_t w_tile_size = tt::tile_size(tt::DataFormat::Bfp8_b);
    const uint32_t bf16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    auto add_dfb = [&](const DFBSpecName& name,
                       tt::DataFormat data_format,
                       uint32_t entry_size,
                       uint32_t num_entries,
                       std::optional<TensorParamName> borrowed_from = std::nullopt) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = data_format,
            .borrowed_from = std::move(borrowed_from),
        });
    };
    add_dfb(R2C_W_DFB, tt::DataFormat::Bfp8_b, w_tile_size, 7 * 3 * 2);
    add_dfb(C2W_OUT_DFB, tt::DataFormat::Float16_b, bf16_tile_size, 28);
    add_dfb(S2C_IN2_DFB, tt::DataFormat::Float16_b, bf16_tile_size, kPartialTilesPerCollector, PARTIALS_TENSOR);
    add_dfb(S2C_IN_DFB, tt::DataFormat::Float16_b, bf16_tile_size, 512, INPUT_TENSOR);
    add_dfb(S2C_OUT_DFB, tt::DataFormat::Float16_b, bf16_tile_size, 4, OUTPUT_TENSOR);

    // The reduce semaphore is counted on the collectors and bumped from the DRAM cores.
    spec.semaphores.push_back(
        SemaphoreSpec{.unique_id = REDUCE_SEM, .target_nodes = dram_cores.merge(collector_cores)});

    const std::string kernel_dir = "ttnn/cpp/ttnn/operations/experimental/deepseek/mla/matmul_wo/device/kernels/";

    // s2c_in is the input's shard, read in place by the compute (never pushed); dm0 is its producer only so the
    // DFB has one on every DRAM core.
    KernelSpec dm0_kernel{
        .unique_id = DM0,
        .source = kernel_dir + "dm0.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = R2C_W_DFB, .accessor_name = "r2c_w", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = S2C_IN_DFB, .accessor_name = "s2c_in", .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = W_TENSOR, .accessor_name = "w"}},
        .compile_time_args = {{"layer_id", operation_attributes.layer_id}},
        .runtime_arg_schema = {.runtime_arg_names = {"dram_bank_id", "vchannel"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec dm1_kernel{
        .unique_id = DM1,
        .source = kernel_dir + "dm1.cpp",
        .compiler_options =
            {.defines =
                 {{"COLLECTOR_CORE_COORDS", ttnn::operations::ccl::common::stringify(collector_core_physical_coords)}}},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = C2W_OUT_DFB,
                    .accessor_name = "c2w_out",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .semaphore_bindings = {SemaphoreBinding{.semaphore_spec_name = REDUCE_SEM, .accessor_name = "reduce"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = PARTIALS_TENSOR, .accessor_name = "partials"}},
        .compile_time_args = {{"num_cores", num_cores}},
        .runtime_arg_schema = {.runtime_arg_names = {"dram_bank_id", "vchannel"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // math_approx_mode, no fp32 dest, double-buffered dest, bfp8 pack not precise: the legacy settings.
    const ComputeHardwareConfig compute_hw{
        .fpu_math_fidelity = MathFidelity::LoFi,
        .sfpu_precision_mode = Precision::Approximate,
        .enable_32_bit_dest = false,
        .double_buffer_dest = true,
    };

    KernelSpec compute_kernel{
        .unique_id = COMPUTE,
        .source = kernel_dir + "compute.cpp",
        // A compute kernel's legacy default optimization level is O3; the Metal 2.0 default is O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = R2C_W_DFB, .accessor_name = "r2c_w", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = S2C_IN_DFB, .accessor_name = "s2c_in", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = C2W_OUT_DFB,
                    .accessor_name = "c2w_out",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"dram_bank_id"}},
        .hw_config = compute_hw,
    };

    //-------------------------------------------------------------------------
    // Collector cores - these collect all data and reduce them.
    //-------------------------------------------------------------------------
    // s2c_out is the output's shard, packed by the compute and never popped; dm1_collector is its consumer only so
    // the DFB has one on every collector.
    KernelSpec dm1_collector_kernel{
        .unique_id = DM1_COLLECTOR,
        .source = kernel_dir + "dm1_collector.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = S2C_IN2_DFB,
                    .accessor_name = "s2c_in2",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = S2C_OUT_DFB,
                    .accessor_name = "s2c_out",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .semaphore_bindings = {SemaphoreBinding{.semaphore_spec_name = REDUCE_SEM, .accessor_name = "reduce"}},
        .compile_time_args = {{"num_cores", num_cores}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelSpec compute_collector_kernel{
        .unique_id = COMPUTE_COLLECTOR,
        .source = kernel_dir + "compute_collector.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = S2C_IN2_DFB,
                    .accessor_name = "s2c_in2",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = S2C_OUT_DFB,
                    .accessor_name = "s2c_out",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .compile_time_args = {{"num_cores", num_cores}},
        .hw_config = compute_hw,
    };

    // Set the runtime arguments for the kernels
    KernelRunArgs dm0_run_args{.kernel = DM0};
    KernelRunArgs dm1_run_args{.kernel = DM1};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    std::vector<uint32_t> vchannels;
    vchannels.reserve(dram_bank2core_coords.size());
    uint32_t dram_bank = 0;
    for (auto core : dram_bank2core_coords) {
        uint32_t vchannel = dram_bank & 0x3;

        // Check if there is any core with the same row
        auto it = std::find_if(
            dram_bank2core_coords.begin(), dram_bank2core_coords.begin() + dram_bank, [&](const auto& core_prev) {
                return core_prev.y == core.y;
            });

        // If there is any core with the same row, make sure the VChannel is different
        if (it != dram_bank2core_coords.begin() + dram_bank) {
            size_t j = std::distance(dram_bank2core_coords.begin(), it);
            if (vchannel == vchannels[j]) {
                vchannel = (vchannel + 1) & 0x3;
            }
        }
        vchannels.push_back(vchannel);

        AddRuntimeArgsForNode(
            dm0_run_args.runtime_arg_values, core, {{"dram_bank_id", dram_bank}, {"vchannel", vchannel}});
        AddRuntimeArgsForNode(
            dm1_run_args.runtime_arg_values, core, {{"dram_bank_id", dram_bank}, {"vchannel", vchannel}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"dram_bank_id", dram_bank}});
        dram_bank++;
    }

    spec.kernels.push_back(std::move(dm0_kernel));
    spec.kernels.push_back(std::move(dm1_kernel));
    spec.kernels.push_back(std::move(compute_kernel));
    spec.kernels.push_back(std::move(dm1_collector_kernel));
    spec.kernels.push_back(std::move(compute_collector_kernel));
    spec.work_units.push_back(WorkUnitSpec{.name = "dram", .kernels = {DM0, DM1, COMPUTE}, .target_nodes = dram_cores});
    spec.work_units.push_back(WorkUnitSpec{
        .name = "collector", .kernels = {DM1_COLLECTOR, COMPUTE_COLLECTOR}, .target_nodes = collector_cores});

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(dm0_run_args));
    run_args.kernel_run_args.push_back(std::move(dm1_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = DM1_COLLECTOR});
    run_args.kernel_run_args.push_back(KernelRunArgs{.kernel = COMPUTE_COLLECTOR});
    run_args.tensor_args = {
        {INPUT_TENSOR, input_tensor.mesh_tensor()},
        {W_TENSOR, tensor_args.w_tensor.mesh_tensor()},
        {OUTPUT_TENSOR, tensor_args.output_tensor.mesh_tensor()},
        {PARTIALS_TENSOR, partials_tensor.mesh_tensor()},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::deepseek::mla

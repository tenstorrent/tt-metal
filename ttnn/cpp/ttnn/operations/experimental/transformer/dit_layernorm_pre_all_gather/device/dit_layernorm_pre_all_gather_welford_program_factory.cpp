// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dit_layernorm_pre_all_gather_device_operation.hpp"

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using uint32_t = std::uint32_t;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts PreAllGatherWelfordProgramFactory::create_program_artifacts(
    const DitLayernormPreAllGatherParams& operation_attributes,
    const DitLayernormPreAllGatherInputs& tensor_args,
    Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INP_DFB{"inp"};
    const DFBSpecName X2_DFB{"x2"};
    const DFBSpecName OUT_DFB{"out"};
    const TensorParamName INPUT_PARAM{"input"};
    const TensorParamName OUTPUT_PARAM{"output"};
    const TensorParamName RECIP_PARAM{"recip"};

    const auto& a = tensor_args.input;
    const auto& input_mesh = a.mesh_tensor();
    const auto& output_mesh = output.mesh_tensor();
    const auto& shape = a.padded_shape();
    const uint32_t W = a.logical_shape()[-1];
    const uint32_t padded_W = shape[-1], H = shape[-2];
    const uint32_t HW = H * padded_W;
    const uint32_t NC = a.physical_volume() / HW;

    const uint32_t Wt = padded_W / TILE_WIDTH;
    const uint32_t Ht = H / TILE_HEIGHT;

    MeshDevice* device = a.device();
    auto grid_size = device->compute_with_storage_grid_size();

    uint32_t num_tile_rows = NC * Ht;

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    uint32_t block_size = get_dest_reg_count(operation_attributes.compute_kernel_config);
    uint32_t output_tiles_per_row = 2;

    tt::DataFormat in_data_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());
    tt::DataFormat out_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    uint32_t out_single_tile_size = tt::tile_size(out_data_format);

    constexpr uint32_t double_buffer = 2;
    const uint32_t in0_tiles = block_size * double_buffer;
    const uint32_t out0_tiles = output_tiles_per_row * double_buffer;

    auto
        [num_cores,
         all_cores,
         core_group_1,
         core_group_2,
         num_tile_rows_per_core_group_1,
         num_tile_rows_per_core_group_2] = tt::tt_metal::split_work_to_cores(grid_size, num_tile_rows, true);

    const auto* compute_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_pre_all_gather/device/kernels/compute/"
        "layernorm_pre_allgather_welford.cpp";

    // The reciprocal LUT is read in place from the reciprocals tensor's local L1 shard.
    const auto& recip_mesh = tensor_args.recip_tensor.mesh_tensor();

    // Reader kernel
    KernelSpec reader_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_pre_all_gather/device/kernels/dataflow/"
            "reader_layernorm_preallgather_dit.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = INP_DFB, .accessor_name = "inp", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_PARAM, .accessor_name = "src"}},
        .compile_time_args = {{"input_block_size", block_size}},
        .runtime_arg_schema = {.runtime_arg_names = {"NCHt", "Wt", "tile_offset"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Writer kernel
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_pre_all_gather/device/kernels/dataflow/"
            "writer_layernorm_preallgather_dit.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_PARAM, .accessor_name = "dst"}},
        .compile_time_args = {{"output_block_size", output_tiles_per_row}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows", "tile_offset"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    // Float32 input on the welford path requires fp32_dest_acc_en=true as a prerequisite for
    // UnpackToDestFp32 (set below). UnpackToDestFp32 is what bypasses the unpacker's
    // Float32 → TF32 truncation in SrcA; fp32_dest_acc_en provides the 32-bit DEST that
    // UnpackToDestFp32 writes into. Without fp32 DEST, UnpackToDestFp32 can't be enabled
    // and inputs are silently truncated to TF32 (10 mantissa bits) on the way through SrcA.
    TT_FATAL(
        !(in_data_format == tt::DataFormat::Float32 && !fp32_dest_acc_en),
        "dit_layernorm_pre_all_gather with Float32 input requires fp32_dest_acc_en=true in the "
        "compute kernel config; otherwise precision is silently lost in the unpacker format "
        "conversion.");

    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !dst_full_sync_en,
    };

    // For Float32 input with fp32_dest_acc_en, force unpack-to-dest in fp32 mode so the
    // unpacker writes full fp32 to DEST instead of routing through SrcA which would downcast
    // to TF32 (10 mantissa bits). Without this, the Welford recurrence sees TF32-truncated
    // inputs and catastrophically loses precision when |mean| >> std.
    const bool welford_unpack_fp32_active = (in_data_format == tt::DataFormat::Float32 && fp32_dest_acc_en);
    if (welford_unpack_fp32_active) {
        compute_hw_config.unpack_modes.emplace(INP_DFB, UnpackMode::UnpackToDest);
    }

    // Intermediate scratch DFB (x2) holds data only for the final transpose operation,
    // so its format mirrors out_data_format. When both that format is Float32 and DEST
    // is in fp32 mode, force fp32 unpack on x2 too so the read-back doesn't truncate to
    // TF32. For non-fp32 outputs the final pack to out truncates anyway, so unpacking to
    // fp32 would not be useful.
    if (out_data_format == tt::DataFormat::Float32 && fp32_dest_acc_en) {
        compute_hw_config.unpack_modes.emplace(X2_DFB, UnpackMode::UnpackToDest);
    }

    // Compute kernel
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = compute_kernel_file,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = INP_DFB, .accessor_name = "inp", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = X2_DFB, .accessor_name = "x2", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{.dfb_spec_name = X2_DFB, .accessor_name = "x2", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = RECIP_PARAM, .accessor_name = "recip"}},
        // welford_unpack_fp32_active gates the post-transpose welford state re-establishment in the kernel,
        // which is only needed when unpacking to fp32.
        .compile_time_args =
            {{"Wt", Wt},
             {"W", W},
             {"block_size", block_size},
             {"welford_unpack_fp32_active", welford_unpack_fp32_active ? 1u : 0u}},
        .runtime_arg_schema = {.runtime_arg_names = {"NCHt"}},
        .hw_config = std::move(compute_hw_config),
    };

    // Build runtime args per core
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t curr_row = 0;
    for (uint32_t i = 0; i < num_cores; ++i) {
        CoreCoord core = {i % grid_size.x, i / grid_size.x};

        uint32_t num_tile_rows_per_core = 0;
        if (core_group_1.contains(core)) {
            num_tile_rows_per_core = num_tile_rows_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tile_rows_per_core = num_tile_rows_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }

        uint32_t in_tile_offset = curr_row * Wt;
        uint32_t out_tile_offset = curr_row * output_tiles_per_row;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"NCHt", num_tile_rows_per_core}, {"Wt", Wt}, {"tile_offset", in_tile_offset}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"NCHt", num_tile_rows_per_core}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_rows", num_tile_rows_per_core}, {"tile_offset", out_tile_offset}});

        curr_row += num_tile_rows_per_core;
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Build DataflowBufferSpecs
    ////////////////////////////////////////////////////////////////////////////
    // inp -> a
    DataflowBufferSpec inp_dfb{
        .unique_id = INP_DFB,
        .entry_size = in_single_tile_size,
        .num_entries = in0_tiles,
        .data_format_metadata = in_data_format};

    // Intermediate scratch for the post-Welford transpose round-trip (x2). Used only for
    // the last transpose operation before copying data into the output DFB, which is why its
    // data format is tied to the output format. Anything wider would waste SRAM and gain no
    // precision (the read-back unpack truncates to TF32 unless the output is Float32, in
    // which case UnpackToDest above preserves it).
    DataflowBufferSpec x2_dfb{
        .unique_id = X2_DFB,
        .entry_size = out_single_tile_size,
        .num_entries = in0_tiles,
        .data_format_metadata = out_data_format};

    // Output
    DataflowBufferSpec out_dfb{
        .unique_id = OUT_DFB,
        .entry_size = out_single_tile_size,
        .num_entries = out0_tiles,
        .data_format_metadata = out_data_format};

    ProgramSpec spec{
        .name = "dit_layernorm_pre_all_gather_welford",
        .kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)},
        .dataflow_buffers = {std::move(inp_dfb), std::move(x2_dfb), std::move(out_dfb)},
        .tensor_parameters =
            {TensorParameter{.unique_id = INPUT_PARAM, .spec = input_mesh.tensor_spec()},
             TensorParameter{.unique_id = OUTPUT_PARAM, .spec = output_mesh.tensor_spec()},
             TensorParameter{.unique_id = RECIP_PARAM, .spec = recip_mesh.tensor_spec()}},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.emplace(INPUT_PARAM, input_mesh);
    run_args.tensor_args.emplace(OUTPUT_PARAM, output_mesh);
    run_args.tensor_args.emplace(RECIP_PARAM, recip_mesh);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim

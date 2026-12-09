// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "dit_layernorm_post_all_gather_welford_program_factory.hpp"

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/math.hpp"
#include "ttnn/distributed/types.hpp"

#include <optional>
#include <string>

using uint32_t = std::uint32_t;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts PostAllGatherWelfordProgramFactory::create_program_artifacts(
    const DitLayernormPostAllGatherParams& operation_attributes,
    const DitLayernormPostAllGatherInputs& tensor_args,
    Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INP_DFB{"inp"};
    const DFBSpecName STATS_DFB{"stats"};
    const DFBSpecName GAMMA_DFB{"gamma"};
    const DFBSpecName BETA_DFB{"beta"};
    const DFBSpecName EPS_DFB{"eps"};
    const DFBSpecName STATS_REDUCED_DFB{"stats_reduced"};
    const DFBSpecName RECIP_SQRT_VAR_DFB{"recip_sqrt_var"};
    const DFBSpecName INTERMEDIATE_DFB{"intermediate"};
    const DFBSpecName OUT_DFB{"out"};
    const TensorParamName INPUT_PARAM{"input"};
    const TensorParamName STATS_PARAM{"stats"};
    const TensorParamName GAMMA_PARAM{"gamma"};
    const TensorParamName BETA_PARAM{"beta"};
    const TensorParamName OUTPUT_PARAM{"output"};

    const auto& a = tensor_args.input;
    const auto& stats = tensor_args.stats;
    const auto& gamma = tensor_args.gamma;
    const auto& beta = tensor_args.beta;
    const auto& input_mesh = a.mesh_tensor();
    const auto& stats_mesh = stats.mesh_tensor();
    const auto& output_mesh = output.mesh_tensor();

    const auto& shape = a.padded_shape();
    const uint32_t W = shape[-1], H = shape[-2];
    const uint32_t HW = H * W;
    const uint32_t NC = a.physical_volume() / HW;

    const uint32_t Wt = W / TILE_WIDTH;
    const uint32_t Ht = H / TILE_HEIGHT;
    const uint32_t stats_tiles_cols = stats.padded_shape()[-1] / TILE_WIDTH;
    const uint32_t tile_cols_per_device = 2;  // sum and sumsq
    const uint32_t num_devices = stats_tiles_cols / tile_cols_per_device;
    TT_FATAL(num_devices > 0, "Number of devices must be greater than 0");
    TT_FATAL(
        num_devices * tile_cols_per_device == stats_tiles_cols, "Number of devices must divide number of stats tiles");

    uint32_t num_tile_rows = NC * Ht;

    MeshDevice* device = a.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    const uint32_t dst_reg_count = get_dest_reg_count(operation_attributes.compute_kernel_config);
    uint32_t block_size = dst_reg_count;  // stride by dest regs, like fused rmsnorm

    tt::DataFormat in_data_format = datatype_to_dataformat_converter(a.dtype());
    tt::DataFormat stats_data_format = datatype_to_dataformat_converter(stats.dtype());
    tt::DataFormat out_data_format = datatype_to_dataformat_converter(output.dtype());
    tt::DataFormat cb_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat gamma_cb_data_format =
        gamma.has_value() ? datatype_to_dataformat_converter(gamma.value().dtype()) : tt::DataFormat::Float16_b;
    tt::DataFormat beta_cb_data_format =
        beta.has_value() ? datatype_to_dataformat_converter(beta.value().dtype()) : tt::DataFormat::Float16_b;
    uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    uint32_t stats_single_tile_size = tt::tile_size(stats_data_format);
    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    uint32_t out_single_tile_size = tt::tile_size(out_data_format);
    uint32_t bfloat16_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    uint32_t gamma_single_tile_size = tt::tile_size(gamma_cb_data_format);
    uint32_t beta_single_tile_size = tt::tile_size(beta_cb_data_format);

    uint32_t Wt_round_up_block_size = tt::round_up(Wt, block_size);

    // Size DFBs in terms of dst_reg_count (like fused rmsnorm)
    const uint32_t double_buffer = 2;
    const uint32_t in0_tiles = dst_reg_count * double_buffer;
    const uint32_t in1_tiles = stats_tiles_cols * double_buffer;
    const uint32_t in2_tiles = gamma.has_value() ? Wt_round_up_block_size : 0;
    const uint32_t in3_tiles = beta.has_value() ? Wt_round_up_block_size : 0;
    const uint32_t in4_tiles = 1;  // epsilon

    const uint32_t intermed0_tiles = tile_cols_per_device;
    const uint32_t intermed1_tiles = 1;
    const uint32_t intermed2_tiles = dst_reg_count;
    const uint32_t out0_tiles = dst_reg_count * double_buffer;

    auto grid_size = device->compute_with_storage_grid_size();
    auto
        [num_cores,
         all_cores,
         core_group_1,
         core_group_2,
         num_tile_rows_per_core_group_1,
         num_tile_rows_per_core_group_2] = tt::tt_metal::split_work_to_cores(grid_size, num_tile_rows, true);

    auto cores = corerange_to_cores(all_cores, std::nullopt);

    uint32_t gamma_page_size = 0;
    uint32_t gamma_is_row_major = 0;
    uint32_t beta_is_row_major = 0;
    if (gamma.has_value() and gamma.value().layout() == Layout::ROW_MAJOR) {
        gamma_page_size = gamma.value().padded_shape()[-1] * gamma.value().element_size();
        bool gamma_page_size_is_power_of_two = tt::tt_metal::is_power_of_two_at_least_32(gamma_page_size);
        TT_FATAL(gamma_page_size_is_power_of_two, "Only power of 2 gammas are supported");
        gamma_is_row_major = 1;
    } else if (gamma.has_value() and gamma.value().layout() == Layout::TILE) {
        gamma_page_size = gamma_single_tile_size;
    }
    uint32_t beta_page_size = 0;
    if (beta.has_value() and beta.value().layout() == Layout::ROW_MAJOR) {
        beta_page_size = beta.value().padded_shape()[-1] * beta.value().element_size();
        bool beta_page_size_is_power_of_two = tt::tt_metal::is_power_of_two_at_least_32(beta_page_size);
        TT_FATAL(beta_page_size_is_power_of_two, "Only power of 2 betas are supported");
        beta_is_row_major = 1;
    } else if (beta.has_value() and beta.value().layout() == Layout::TILE) {
        beta_page_size = beta_single_tile_size;
    }
    uint32_t gamma_element_size = gamma.has_value() ? gamma.value().element_size() : 0;
    uint32_t beta_element_size = beta.has_value() ? beta.value().element_size() : 0;

    // Determine if gamma/beta are batched (have batch dimension > 1)
    // Gamma/beta can have shapes: [W], [1, W], [1, 1, W], or [batch, 1, W]
    // When batch > 1, we need to re-read gamma/beta for each batch
    // Note: Batch broadcasting is only supported for TILE layout (validated in device_operation.cpp)
    uint32_t gamma_is_batched = 0;
    uint32_t gamma_batch_stride_tiles = 0;
    if (gamma.has_value() && gamma.value().layout() == Layout::TILE) {
        const auto& gamma_shape = gamma.value().padded_shape();
        if (gamma_shape.rank() >= 3 && gamma_shape[-3] > 1) {
            gamma_is_batched = 1;
            // Stride in tiles between batches = Wt (one row of tiles per batch)
            gamma_batch_stride_tiles = Wt;
        }
    }
    uint32_t beta_is_batched = 0;
    uint32_t beta_batch_stride_tiles = 0;
    if (beta.has_value() && beta.value().layout() == Layout::TILE) {
        const auto& beta_shape = beta.value().padded_shape();
        if (beta_shape.rank() >= 3 && beta_shape[-3] > 1) {
            beta_is_batched = 1;
            beta_batch_stride_tiles = Wt;
        }
    }

    // gamma/beta DFBs and tensors are bound only when present (FUSE_GAMMA / FUSE_BETA).
    KernelSpec::CompilerOptions::Defines reader_defines;
    KernelSpec::CompilerOptions::Defines compute_defines;
    if (gamma.has_value()) {
        reader_defines["FUSE_GAMMA"] = "1";
        compute_defines["FUSE_GAMMA"] = "1";
    }
    if (beta.has_value()) {
        reader_defines["FUSE_BETA"] = "1";
        compute_defines["FUSE_BETA"] = "1";
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_post_all_gather/device/kernels/dataflow/"
            "reader_layernorm_postallgather_dit.cpp",
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = INP_DFB, .accessor_name = "inp", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = STATS_DFB, .accessor_name = "stats", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{.dfb_spec_name = EPS_DFB, .accessor_name = "eps", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = INPUT_PARAM, .accessor_name = "src"},
             TensorBinding{.tensor_parameter_name = STATS_PARAM, .accessor_name = "stats"}},
        .compile_time_args =
            {{"block_size", block_size},
             {"stats_tiles_cols", stats_tiles_cols},
             {"gamma_is_row_major", gamma_is_row_major},
             {"beta_is_row_major", beta_is_row_major},
             {"Wt", Wt},
             {"gamma_element_size", gamma_element_size},
             {"beta_element_size", beta_element_size},
             {"gamma_is_batched", gamma_is_batched},
             {"beta_is_batched", beta_is_batched},
             {"gamma_batch_stride_tiles", gamma_batch_stride_tiles},
             {"beta_batch_stride_tiles", beta_batch_stride_tiles},
             {"Ht", Ht},
             {"num_affine_batches", static_cast<uint32_t>(a.padded_shape()[-3])}},
        .runtime_arg_schema = {.runtime_arg_names = {"tile_row_start", "tile_row_end", "eps"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_post_all_gather/device/kernels/dataflow/"
            "writer_layernorm_postallgather_dit.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_PARAM, .accessor_name = "dst"}},
        .compile_time_args = {{"Wt", Wt}, {"block_size", block_size}},
        .runtime_arg_schema = {.runtime_arg_names = {"tile_row_start", "tile_row_end"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    KernelSpec::CompileTimeArgs compute_args = {
        {"Wt", Wt},
        {"W", W},
        {"block_size", block_size},
        {"num_devices", num_devices},
        {"do_gamma", static_cast<uint32_t>(gamma.has_value())},
        {"do_beta", static_cast<uint32_t>(beta.has_value())},
        {"gamma_is_batched", gamma_is_batched},
        {"beta_is_batched", beta_is_batched},
        {"Ht", Ht},
        {"Wt_round_up_block_sizes", Wt_round_up_block_size}};

    // Float32 input on the welford path requires fp32_dest_acc_en=true as a prerequisite for
    // UnpackToDestFp32 (set below). UnpackToDestFp32 is what bypasses the unpacker's
    // Float32 → TF32 truncation in SrcA; fp32_dest_acc_en provides the 32-bit DEST that
    // UnpackToDestFp32 writes into. Without fp32 DEST, UnpackToDestFp32 can't be enabled
    // and inputs are silently truncated to TF32 (10 mantissa bits) on the way through SrcA.
    TT_FATAL(
        !(in_data_format == tt::DataFormat::Float32 && !fp32_dest_acc_en),
        "dit_layernorm_post_all_gather with Float32 input requires fp32_dest_acc_en=true in the "
        "compute kernel config; otherwise precision is silently lost in the unpacker format "
        "conversion.");

    // The legacy compute config never set dst_full_sync_en; DEST stays double-buffered.
    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };

    // UnpackToDest only helps for DFBs whose only consumer is an op that supports the
    // unpack-to-DEST path (copy_tile or transpose_tile in fp32 mode). For those, setting
    // the flag preserves the full 23-mantissa fp32 by bypassing SrcA.
    // stats is consumed only by copy_tile inside combine_welford_partials.
    // Set the flag so the per-row mean/M2 recombine reads full mantissa.
    //
    // Note that setting the flag on a DFB consumed by any FPU op (mul_tiles, add_tiles,*_bcast_*, ...)
    // is unsafe: per base_types.hpp the DFB is "incompatible with unpacking to SRCA/B", and
    // on Wormhole/Blackhole that combination produces garbage in SrcA (not silent TF32
    // truncation as one might assume).
    // inp (input) is consumed only by sub_tiles_bcast_cols (FPU), so we must not enable the flag on it.
    if (fp32_dest_acc_en && stats_data_format == tt::DataFormat::Float32) {
        compute_hw_config.unpack_modes.emplace(STATS_DFB, UnpackMode::UnpackToDest);
    }
    // Every other Float32 DFB the compute kernel consumes under fp32_dest_acc_en keeps the SrcA/B path.
    if (fp32_dest_acc_en) {
        if (in_data_format == tt::DataFormat::Float32) {
            compute_hw_config.unpack_modes.emplace(INP_DFB, UnpackMode::UnpackToSrc);
        }
        if (gamma.has_value() && gamma_cb_data_format == tt::DataFormat::Float32) {
            compute_hw_config.unpack_modes.emplace(GAMMA_DFB, UnpackMode::UnpackToSrc);
        }
        if (beta.has_value() && beta_cb_data_format == tt::DataFormat::Float32) {
            compute_hw_config.unpack_modes.emplace(BETA_DFB, UnpackMode::UnpackToSrc);
        }
        compute_hw_config.unpack_modes.emplace(STATS_REDUCED_DFB, UnpackMode::UnpackToSrc);
        compute_hw_config.unpack_modes.emplace(RECIP_SQRT_VAR_DFB, UnpackMode::UnpackToSrc);
        compute_hw_config.unpack_modes.emplace(INTERMEDIATE_DFB, UnpackMode::UnpackToSrc);
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/dit_layernorm_post_all_gather/device/kernels/compute/"
            "layernorm_post_allgather_welford.cpp",
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = INP_DFB, .accessor_name = "inp", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = STATS_DFB, .accessor_name = "stats", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = EPS_DFB, .accessor_name = "eps", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = STATS_REDUCED_DFB,
                 .accessor_name = "stats_reduced",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = STATS_REDUCED_DFB,
                 .accessor_name = "stats_reduced",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = RECIP_SQRT_VAR_DFB,
                 .accessor_name = "recip_sqrt_var",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = RECIP_SQRT_VAR_DFB,
                 .accessor_name = "recip_sqrt_var",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = INTERMEDIATE_DFB,
                 .accessor_name = "intermediate",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = INTERMEDIATE_DFB,
                 .accessor_name = "intermediate",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args = std::move(compute_args),
        .runtime_arg_schema = {.runtime_arg_names = {"num_tile_rows", "tile_row_start"}},
        .hw_config = std::move(compute_hw_config),
    };

    ProgramSpec spec{
        .name = "dit_layernorm_post_all_gather_welford",
    };
    ProgramRunArgs run_args;
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT_PARAM, .spec = input_mesh.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = STATS_PARAM, .spec = stats_mesh.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT_PARAM, .spec = output_mesh.tensor_spec()});
    run_args.tensor_args.emplace(INPUT_PARAM, input_mesh);
    run_args.tensor_args.emplace(STATS_PARAM, stats_mesh);
    run_args.tensor_args.emplace(OUTPUT_PARAM, output_mesh);

    /**
     * inp -> a
     * stats -> stats
     * gamma -> gamma
     * beta -> beta
     * eps -> epsilon
     * stats_reduced -> [mean(x**2), mean(x)] stats reduced
     * recip_sqrt_var -> 1/sqrt(var + epsilon)
     * intermediate -> a intermediate
     * out -> output
     */

    // A input
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INP_DFB,
        .entry_size = in_single_tile_size,
        .num_entries = in0_tiles,
        .data_format_metadata = in_data_format,
    });
    // Stats input
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = STATS_DFB,
        .entry_size = stats_single_tile_size,
        .num_entries = in1_tiles,
        .data_format_metadata = stats_data_format,
    });
    if (gamma.has_value()) {
        // Gamma input
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = GAMMA_DFB,
            .entry_size = gamma_single_tile_size,
            .num_entries = in2_tiles,
            .data_format_metadata = gamma_cb_data_format,
        });
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GAMMA_DFB, .accessor_name = "gamma", .endpoint_type = DFBEndpointType::PRODUCER});
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = GAMMA_DFB, .accessor_name = "gamma", .endpoint_type = DFBEndpointType::CONSUMER});
        const auto& gamma_mesh = gamma.value().mesh_tensor();
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = GAMMA_PARAM, .spec = gamma_mesh.tensor_spec()});
        reader_spec.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = GAMMA_PARAM, .accessor_name = "gamma"});
        run_args.tensor_args.emplace(GAMMA_PARAM, gamma_mesh);
    }
    if (beta.has_value()) {
        // Beta input
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = BETA_DFB,
            .entry_size = beta_single_tile_size,
            .num_entries = in3_tiles,
            .data_format_metadata = beta_cb_data_format,
        });
        reader_spec.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = BETA_DFB, .accessor_name = "beta", .endpoint_type = DFBEndpointType::PRODUCER});
        compute_spec.dfb_bindings.push_back(
            DFBBinding{.dfb_spec_name = BETA_DFB, .accessor_name = "beta", .endpoint_type = DFBEndpointType::CONSUMER});
        const auto& beta_mesh = beta.value().mesh_tensor();
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = BETA_PARAM, .spec = beta_mesh.tensor_spec()});
        reader_spec.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = BETA_PARAM, .accessor_name = "beta"});
        run_args.tensor_args.emplace(BETA_PARAM, beta_mesh);
    }
    // Epsilon input
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = EPS_DFB,
        .entry_size = bfloat16_tile_size,
        .num_entries = in4_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    });
    // stats reduced
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = STATS_REDUCED_DFB,
        .entry_size = single_tile_size,
        .num_entries = intermed0_tiles,
        .data_format_metadata = cb_data_format,
    });
    // recip_sqrt_var
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = RECIP_SQRT_VAR_DFB,
        .entry_size = single_tile_size,
        .num_entries = intermed1_tiles,
        .data_format_metadata = cb_data_format,
    });
    // a intermediate
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INTERMEDIATE_DFB,
        .entry_size = single_tile_size,
        .num_entries = intermed2_tiles,
        .data_format_metadata = cb_data_format,
    });
    // output
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = out_single_tile_size,
        .num_entries = out0_tiles,
        .data_format_metadata = out_data_format,
    });

    union {
        float f;
        uint32_t u;
    } e{};
    e.f = operation_attributes.eps;  // epsilon

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t curr_row = 0;
    for (const auto& core : cores) {
        uint32_t num_tile_rows_per_core = 0;
        if (core_group_1.contains(core)) {
            num_tile_rows_per_core = num_tile_rows_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tile_rows_per_core = num_tile_rows_per_core_group_2;
        } else {
            TT_THROW("Core not in specified core ranges");
        }

        uint32_t tile_row_start = curr_row;
        uint32_t tile_row_end = tile_row_start + num_tile_rows_per_core;

        TT_FATAL(tile_row_start < tile_row_end, "Tile row start must be less than tile row end");
        TT_FATAL(tile_row_end <= num_tile_rows, "Tile row end must be less than or equal to number of tile rows");

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"tile_row_start", tile_row_start}, {"tile_row_end", tile_row_end}, {"eps", e.u}});
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"num_tile_rows", num_tile_rows_per_core}, {"tile_row_start", tile_row_start}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"tile_row_start", tile_row_start}, {"tile_row_end", tile_row_end}});
        curr_row += num_tile_rows_per_core;
    }

    spec.kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)};
    spec.work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}};
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim

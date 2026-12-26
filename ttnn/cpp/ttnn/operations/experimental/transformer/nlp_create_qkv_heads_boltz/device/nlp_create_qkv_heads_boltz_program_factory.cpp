// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "nlp_create_qkv_heads_boltz_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::transformer {
using namespace tt::constants;
using namespace tt;
using namespace tt::tt_metal;

namespace {

// The Interleaved factory's per-core layout: the work split and the cores in the exact order
// create_program_artifacts() emits runtime args.
struct InterleavedWorkSplit {
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t num_blocks_per_core_group_1 = 0;
    uint32_t num_blocks_per_core_group_2 = 0;
    std::vector<CoreCoord> cores;
};

InterleavedWorkSplit interleaved_work_split(
    const NlpCreateHeadsBoltzDeviceOperation::operation_attributes_t& /*operation_attributes*/,
    const NlpCreateHeadsBoltzDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor_q;
    const auto& input_shape = input_tensor.padded_shape();
    const CoreCoord grid_size = input_tensor.device()->compute_with_storage_grid_size();

    // Block is a unit of work; ie. num of in0_w_tiles per core
    const uint32_t num_blocks = input_shape[0] * input_shape[1] * input_shape[2] / TILE_HEIGHT;
    auto [num_cores, all_cores, core_group_1, core_group_2, num_blocks_per_core_group_1, num_blocks_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid_size, num_blocks);

    InterleavedWorkSplit split;
    split.all_cores = std::move(all_cores);
    split.core_group_1 = std::move(core_group_1);
    split.core_group_2 = std::move(core_group_2);
    split.num_blocks_per_core_group_1 = num_blocks_per_core_group_1;
    split.num_blocks_per_core_group_2 = num_blocks_per_core_group_2;
    split.cores.reserve(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        split.cores.push_back({i / grid_size.y, i % grid_size.y});
    }
    return split;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts NlpCreateHeadsBoltzDeviceOperation::Interleaved::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_1{"compute_1"};
    const KernelSpecName COMPUTE_2{"compute_2"};
    const DFBSpecName QV{"qv"};
    const DFBSpecName K_IN{"k_in"};
    const DFBSpecName K_OUT{"k_out"};
    const TensorParamName INPUT_Q{"input_q"};
    const TensorParamName INPUT_KV{"input_kv"};
    const TensorParamName Q{"q"};
    const TensorParamName K{"k"};
    const TensorParamName V{"v"};

    const Tensor& input_tensor = tensor_args.input_tensor_q;
    std::optional<const Tensor> input_tensor_kv = tensor_args.input_tensor_kv;
    const uint32_t num_q_heads = operation_attributes.num_q_heads;
    const uint32_t num_kv_heads = operation_attributes.num_kv_heads;
    const uint32_t head_dim = operation_attributes.head_dim;
    const bool transpose_k_heads = operation_attributes.transpose_k_heads;
    auto& output = tensor_return_value;

    const auto& input_shape = input_tensor.padded_shape();

    tt::DataFormat cb_data_format = tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    const bool read_from_input_tensor_kv = input_tensor_kv.has_value();

    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    const auto& in0_tensor = input_tensor.mesh_tensor();
    TT_ASSERT(in0_tensor.mesh_buffer().device_local_size() % single_tile_size == 0);

    tt_metal::Buffer* in1_buffer = nullptr;
    if (read_from_input_tensor_kv) {
        in1_buffer = input_tensor_kv.value().buffer();
        TT_ASSERT(in1_buffer->size() % single_tile_size == 0);
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      TM Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    uint32_t in0_w_tiles = input_shape[3] / TILE_WIDTH;
    uint32_t in1_w_tiles = 0;
    if (read_from_input_tensor_kv) {
        in1_w_tiles = input_tensor_kv.value().padded_shape()[3] / TILE_WIDTH;
    }

    // Per output tensor args
    // Output shape for Q is: [num_q_heads, s, s, head_dim], shuffled from [1, s, s, num_q_heads * head_dim]
    // Output shape for K/V is: [num_kv_heads, s, s, head_dim], shuffled from [1, s, s, num_kv_heads * head_dim]
    // NOTE: Output h and w dims are identical for Q, K, V, so any arg that is related to these dims for q_* can be
    // shared for K, V
    uint32_t q_out_h_tiles = input_shape[1] * input_shape[2] / TILE_HEIGHT;
    uint32_t q_out_w_tiles = head_dim / TILE_WIDTH;  // tiles along head_dim
    uint32_t q_out_HtWt = q_out_h_tiles * q_out_w_tiles;
    uint32_t q_out_CHtWt = num_q_heads * q_out_HtWt;
    uint32_t kv_out_CHtWt = num_kv_heads * q_out_HtWt;
    uint32_t q_num_tiles = num_q_heads * q_out_w_tiles;
    uint32_t kv_num_tiles = num_kv_heads * q_out_w_tiles;

    const auto split = interleaved_work_split(operation_attributes, tensor_args);

    ////////////////////////////////////////////////////////////////////////////
    //                      Grayskull Device Setup
    ////////////////////////////////////////////////////////////////////////////
    ttnn::Tensor& q = std::get<0>(output);
    ttnn::Tensor& k = std::get<1>(output);
    ttnn::Tensor& v = std::get<2>(output);

    tt_metal::Buffer* q_buffer = q.buffer();
    TT_ASSERT(q_buffer != nullptr, "Output q buffer should be allocated on device!");
    tt_metal::Buffer* k_buffer = k.buffer();
    TT_ASSERT(k_buffer != nullptr, "Output k buffer should be allocated on device!");
    tt_metal::Buffer* v_buffer = v.buffer();
    TT_ASSERT(v_buffer != nullptr, "Output v buffer should be allocated on device!");

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    ProgramSpec spec;
    spec.name = "nlp_create_qkv_heads_boltz_interleaved";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_Q, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = Q, .spec = q.tensor_spec()},
        TensorParameter{.unique_id = K, .spec = k.tensor_spec()},
        TensorParameter{.unique_id = V, .spec = v.tensor_spec()},
    };
    if (read_from_input_tensor_kv) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = INPUT_KV, .spec = input_tensor_kv.value().tensor_spec()});
    }

    // Compile-time args must match kernel expectations exactly.
    KernelSpec::CompileTimeArgs reader_compile_time_args = {
        {"q_num_tiles", (std::uint32_t)q_num_tiles},
        {"kv_num_tiles", (std::uint32_t)kv_num_tiles},
    };

    KernelSpec::CompileTimeArgs writer_compile_time_args = {
        {"q_out_h_tiles", (std::uint32_t)q_out_h_tiles},
        {"q_out_w_tiles", (std::uint32_t)q_out_w_tiles},
        {"q_out_HtWt", (std::uint32_t)q_out_HtWt},
        {"q_out_c", (std::uint32_t)num_q_heads},
        {"kv_out_c", (std::uint32_t)num_kv_heads},
    };

    WorkUnitSpec work_unit_1{
        .name = "core_group_1",
        .kernels = {READER, WRITER},
        .target_nodes = split.core_group_1,
    };
    WorkUnitSpec work_unit_2{
        .name = "core_group_2",
        .kernels = {READER, WRITER},
        .target_nodes = split.core_group_2,
    };

    KernelSpec::CompilerOptions::Defines reader_defines;
    KernelSpec::CompilerOptions::Defines writer_defines;
    if (transpose_k_heads) {
        const bool fp32_dest_acc_en = input_tensor.dtype() == DataType::FLOAT32;
        ComputeHardwareConfig compute_hw{.enable_32_bit_dest = fp32_dest_acc_en};
        if (fp32_dest_acc_en) {
            // Unpack K straight to a 32-bit Dest (as ttnn.transpose does): through SrcA the values would
            // lose their low 13 mantissa bits.
            compute_hw.unpack_modes.emplace(K_IN, UnpackMode::UnpackToDest);
        }
        KernelSpec::CompileTimeArgs compute_args_core_group_1 = {
            {"NHtWt", split.num_blocks_per_core_group_1 * kv_num_tiles}};
        KernelSpec compute_1{
            .unique_id = COMPUTE_1,
            .source = "ttnn/cpp/ttnn/kernel/compute/transpose_wh_metal2.cpp",
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {
                    DFBBinding{
                        .dfb_spec_name = K_IN,
                        .accessor_name = "in",
                        .endpoint_type = DFBEndpointType::CONSUMER,
                    },
                    DFBBinding{
                        .dfb_spec_name = K_OUT,
                        .accessor_name = "out",
                        .endpoint_type = DFBEndpointType::PRODUCER,
                    },
                },
            .compile_time_args = std::move(compute_args_core_group_1),
            .hw_config = compute_hw,
        };
        spec.kernels.push_back(std::move(compute_1));
        work_unit_1.kernels.push_back(COMPUTE_1);

        if (split.core_group_2.num_cores() > 0) {
            KernelSpec::CompileTimeArgs compute_args_core_group_2 = {
                {"NHtWt", split.num_blocks_per_core_group_2 * kv_num_tiles}};
            KernelSpec compute_2{
                .unique_id = COMPUTE_2,
                .source = "ttnn/cpp/ttnn/kernel/compute/transpose_wh_metal2.cpp",
                .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
                .dfb_bindings =
                    {
                        DFBBinding{
                            .dfb_spec_name = K_IN,
                            .accessor_name = "in",
                            .endpoint_type = DFBEndpointType::CONSUMER,
                        },
                        DFBBinding{
                            .dfb_spec_name = K_OUT,
                            .accessor_name = "out",
                            .endpoint_type = DFBEndpointType::PRODUCER,
                        },
                    },
                .compile_time_args = std::move(compute_args_core_group_2),
                .hw_config = compute_hw,
            };
            spec.kernels.push_back(std::move(compute_2));
            work_unit_2.kernels.push_back(COMPUTE_2);
        }

        reader_defines.emplace("TRANSPOSE_K_HEADS", "1");
        writer_defines.emplace("TRANSPOSE_K_HEADS", "1");
    }
    if (read_from_input_tensor_kv) {
        reader_defines.emplace("READ_FROM_INPUT_TENSOR_KV", "1");
    }

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/nlp_create_qkv_heads_boltz/device/kernels/dataflow/"
            "reader_tm_tile_layout_nlp_create_qkv_heads_boltz.cpp",
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = QV,
                    .accessor_name = "qv",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT_Q,
                    .accessor_name = "input_q",
                },
            },
        .compile_time_args = std::move(reader_compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = {"num_blocks", "in0_tensor_tile_id", "in1_tensor_tile_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (read_from_input_tensor_kv) {
        reader.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUT_KV,
            .accessor_name = "input_kv",
        });
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/nlp_create_qkv_heads_boltz/device/kernels/dataflow/"
            "writer_tm_tile_layout_nlp_create_qkv_heads_boltz.cpp",
        .compiler_options = {.defines = std::move(writer_defines)},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = QV,
                    .accessor_name = "qv",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = Q,
                    .accessor_name = "q",
                },
                TensorBinding{
                    .tensor_parameter_name = K,
                    .accessor_name = "k",
                },
                TensorBinding{
                    .tensor_parameter_name = V,
                    .accessor_name = "v",
                },
            },
        .compile_time_args = std::move(writer_compile_time_args),
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"num_blocks", "q_out_h_dim", "q_out_tensor_tile_id", "k_out_tensor_tile_id", "v_out_tensor_tile_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Create dataflow buffers
    uint32_t micro_block_size = 1;                 // Num tiles to read/wait for in reader and writer
    uint32_t cb_num_tiles = micro_block_size * 4;  // Quadruple buffer everything

    // TODO: Investigate perf allocating full in0_w_tiles with double buffer
    // uint32_t cb1_num_tiles = in0_w_tiles * 2; // double buffer; this runs out of space for generic shapes
    uint32_t cb1_num_tiles = cb_num_tiles;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = QV,
        .entry_size = single_tile_size,
        .num_entries = cb1_num_tiles,
        .data_format_metadata = cb_data_format,
    });

    // If we transpose_k_heads:
    // - reader will write to k_in, instead of qv
    // - compute will wait on k_in and write to k_out
    // - writer will wait on k_out, instead of qv
    if (transpose_k_heads) {
        uint32_t cb0_num_tiles = cb_num_tiles;
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = K_IN,
            .entry_size = single_tile_size,
            .num_entries = cb0_num_tiles,
            .data_format_metadata = cb_data_format,
        });

        uint32_t out_cb_num_tiles = cb_num_tiles;
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = K_OUT,
            .entry_size = single_tile_size,
            .num_entries = out_cb_num_tiles,
            .data_format_metadata = cb_data_format,
        });

        reader.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = K_IN,
            .accessor_name = "k",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        writer.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = K_OUT,
            .accessor_name = "k",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    uint32_t num_blocks_written = 0;
    for (const CoreCoord& core : split.cores) {
        uint32_t num_blocks_per_core = 0;
        if (split.core_group_1.contains(core)) {
            num_blocks_per_core = split.num_blocks_per_core_group_1;
        } else if (split.core_group_2.contains(core)) {
            num_blocks_per_core = split.num_blocks_per_core_group_2;
        } else {
            TT_ASSERT(false, "Core not in specified core ranges");
        }

        uint32_t q_out_h_dim = num_blocks_written % q_out_h_tiles;
        uint32_t q_out_tensor_tile_id =
            (num_blocks_written / q_out_h_tiles * q_out_CHtWt) + (q_out_h_dim * q_out_w_tiles);
        uint32_t v_out_tensor_tile_id =
            (num_blocks_written / q_out_h_tiles * kv_out_CHtWt) + (q_out_h_dim * q_out_w_tiles);
        uint32_t k_out_tensor_tile_id = transpose_k_heads
                                            ? (num_blocks_written / q_out_h_tiles * kv_out_CHtWt) + q_out_h_dim
                                            : v_out_tensor_tile_id;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {
                {"num_blocks", num_blocks_per_core},
                {"in0_tensor_tile_id", num_blocks_written * in0_w_tiles},
                {"in1_tensor_tile_id", num_blocks_written * in1_w_tiles},
            });

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {
                {"num_blocks", num_blocks_per_core},
                {"q_out_h_dim", q_out_h_dim},
                {"q_out_tensor_tile_id", q_out_tensor_tile_id},
                {"k_out_tensor_tile_id", k_out_tensor_tile_id},
                {"v_out_tensor_tile_id", v_out_tensor_tile_id},
            });

        num_blocks_written += num_blocks_per_core;
    }

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.work_units.push_back(std::move(work_unit_1));
    if (split.core_group_2.num_cores() > 0) {
        spec.work_units.push_back(std::move(work_unit_2));
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT_Q, tensor_args.input_tensor_q.mesh_tensor()},
        {Q, q.mesh_tensor()},
        {K, k.mesh_tensor()},
        {V, v.mesh_tensor()},
    };
    if (read_from_input_tensor_kv) {
        run_args.tensor_args.emplace(INPUT_KV, tensor_args.input_tensor_kv->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

namespace {

// The five tensor bindings of both factories (the KV input when present), re-supplied on every cache hit.
decltype(ProgramRunArgs::tensor_args) qkv_tensor_run_args(
    const NlpCreateHeadsBoltzDeviceOperation::tensor_args_t& tensor_args,
    NlpCreateHeadsBoltzDeviceOperation::tensor_return_value_t& output) {
    decltype(ProgramRunArgs::tensor_args) run_tensor_args = {
        {TensorParamName{"input_q"}, tensor_args.input_tensor_q.mesh_tensor()},
        {TensorParamName{"q"}, std::get<0>(output).mesh_tensor()},
        {TensorParamName{"k"}, std::get<1>(output).mesh_tensor()},
        {TensorParamName{"v"}, std::get<2>(output).mesh_tensor()},
    };
    if (tensor_args.input_tensor_kv.has_value()) {
        run_tensor_args.emplace(TensorParamName{"input_kv"}, tensor_args.input_tensor_kv->mesh_tensor());
    }
    return run_tensor_args;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts NlpCreateHeadsBoltzDeviceOperation::Sharded::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    // One kernel source, four specs: the reader-config and writer-config instances, each once for the cores that also
    // hold a K/V output shard and once for the cores that hold a Q output shard only.
    const KernelSpecName READER_KV{"reader_kv"};
    const KernelSpecName WRITER_KV{"writer_kv"};
    const KernelSpecName READER_Q{"reader_q"};
    const KernelSpecName WRITER_Q{"writer_q"};
    const TensorParamName INPUT_Q{"input_q"};
    const TensorParamName INPUT_KV{"input_kv"};
    const TensorParamName Q{"q"};
    const TensorParamName K{"k"};
    const TensorParamName V{"v"};

    const auto& input_tensor = tensor_args.input_tensor_q;
    const auto& input_tensor_kv = tensor_args.input_tensor_kv;
    const bool read_from_input_tensor_kv = input_tensor_kv.has_value();
    auto& output = tensor_return_value;
    auto head_dim = operation_attributes.head_dim;
    auto num_q_heads = operation_attributes.num_q_heads;
    auto num_kv_heads = operation_attributes.num_kv_heads;

    tt::DataFormat cb_data_format = tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    uint32_t head_tiles = head_dim / TILE_WIDTH;
    uint32_t head_size = head_tiles * single_tile_size;

    auto q_cores = std::get<0>(output).shard_spec().value().grid;
    auto k_cores = std::get<1>(output).shard_spec().value().grid;

    uint32_t per_core_out_q_heads = num_q_heads / q_cores.num_cores();
    uint32_t per_risc0_out_q_heads = div_up(per_core_out_q_heads, 2);
    uint32_t per_risc1_out_q_heads = per_core_out_q_heads / 2;
    uint32_t per_core_in_q_heads = num_q_heads / input_tensor.shard_spec().value().num_cores();

    uint32_t per_core_out_kv_heads = num_kv_heads / k_cores.num_cores();
    uint32_t per_core_in_kv_heads =
        num_kv_heads / (read_from_input_tensor_kv ? input_tensor_kv.value().shard_spec().value().num_cores()
                                                  : input_tensor.shard_spec().value().num_cores());

    // Byte offsets of the K and V sections in a source shard: after the Q heads in a fused shard.
    uint32_t k_section_offset = read_from_input_tensor_kv ? 0 : per_core_in_q_heads * head_size;
    uint32_t v_section_offset = k_section_offset + per_core_in_kv_heads * head_size;

    // K/V output cores are a row-major prefix of the Q output grid, so runtime args follow that order.
    // grid_to_cores() always starts at logical (0, 0) and would miss an offset output grid.
    uint32_t num_cores = std::max(q_cores.num_cores(), k_cores.num_cores());
    const auto cores = corerange_to_cores(q_cores, num_cores, /*row_wise=*/true);
    TT_FATAL(
        cores.size() == num_cores,
        "Q shard grid must hold {} cores so K/V cores stay a row-major prefix (found {})",
        num_cores,
        cores.size());

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT_Q, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = Q, .spec = std::get<0>(output).tensor_spec()},
        TensorParameter{.unique_id = K, .spec = std::get<1>(output).tensor_spec()},
        TensorParameter{.unique_id = V, .spec = std::get<2>(output).tensor_spec()},
    };
    if (read_from_input_tensor_kv) {
        tensor_parameters.push_back(TensorParameter{.unique_id = INPUT_KV, .spec = input_tensor_kv->tensor_spec()});
    }

    // Each kernel instance reads its heads straight into this core's output shards, through the output tensors'
    // node-local bindings. The K/V output shards exist on k_cores only (a prefix of q_cores in row-major order), so
    // the K/V outputs are bound from kernel specs placed on k_cores alone; the remaining Q cores bind the Q output
    // only.
    const CoreRangeSet q_only_cores = q_cores.subtract(k_cores);
    const bool has_q_only_cores = q_only_cores.num_cores() > 0;

    auto make_instance = [&](const KernelSpecName& unique_id, bool is_reader_instance, bool reads_kv_heads) {
        KernelSpec instance{
            .unique_id = unique_id,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/transformer/nlp_create_qkv_heads_boltz/device/kernels/dataflow/"
                "reader_tm_tile_layout_nlp_create_qkv_heads_boltz_sharded.cpp",
            // Both instances write disjoint head ranges of the Q output shard.
            .tensor_bindings =
                {
                    TensorBinding{
                        .tensor_parameter_name = INPUT_Q,
                        .accessor_name = "input_q",
                    },
                    TensorBinding{
                        .tensor_parameter_name = Q,
                        .accessor_name = "q_out",
                    },
                },
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"remote_q_head_start_idx", "start_q_shard_id"},
                    .common_runtime_arg_names = {"head_size", "num_q_heads", "num_q_heads_per_core", "q_offset"},
                },
            .hw_config = is_reader_instance ? ttnn::create_reader_datamovement_config()
                                            : ttnn::create_writer_datamovement_config(),
        };
        if (reads_kv_heads) {
            instance.compiler_options.defines.emplace("READ_KV_HEADS", "1");
            // The reader instance fills the K output shard, the writer instance the V output shard.
            instance.tensor_bindings.push_back(TensorBinding{
                .tensor_parameter_name = is_reader_instance ? K : V,
                .accessor_name = "kv_out",
            });
            if (read_from_input_tensor_kv) {
                instance.compiler_options.defines.emplace("READ_FROM_INPUT_TENSOR_KV", "1");
                instance.tensor_bindings.push_back(TensorBinding{
                    .tensor_parameter_name = INPUT_KV,
                    .accessor_name = "input_kv",
                });
            }
            for (const char* name : {"remote_kv_head_start_idx", "start_kv_shard_id"}) {
                instance.runtime_arg_schema.runtime_arg_names.push_back(name);
            }
            for (const char* name : {"num_kv_heads", "num_kv_heads_per_core", "kv_section_offset"}) {
                instance.runtime_arg_schema.common_runtime_arg_names.push_back(name);
            }
        }
        return instance;
    };

    Group<KernelSpec> kernels = {
        make_instance(READER_KV, /*is_reader_instance=*/true, /*reads_kv_heads=*/true),
        make_instance(WRITER_KV, /*is_reader_instance=*/false, /*reads_kv_heads=*/true),
    };
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{
            .name = "kv_cores",
            .kernels = {READER_KV, WRITER_KV},
            .target_nodes = k_cores,
        },
    };
    if (has_q_only_cores) {
        kernels.push_back(make_instance(READER_Q, /*is_reader_instance=*/true, /*reads_kv_heads=*/false));
        kernels.push_back(make_instance(WRITER_Q, /*is_reader_instance=*/false, /*reads_kv_heads=*/false));
        work_units.push_back(WorkUnitSpec{
            .name = "q_only_cores",
            .kernels = {READER_Q, WRITER_Q},
            .target_nodes = q_only_cores,
        });
    }

    KernelRunArgs reader_kv_run_args{.kernel = READER_KV};
    KernelRunArgs writer_kv_run_args{.kernel = WRITER_KV};
    KernelRunArgs reader_q_run_args{.kernel = READER_Q};
    KernelRunArgs writer_q_run_args{.kernel = WRITER_Q};

    uint32_t remote_q_head_start_idx = 0;
    uint32_t remote_kv_head_start_idx = 0;
    uint32_t q_shard_id = 0, kv_shard_id = 0;

    uint32_t remote_q_read = 0;
    uint32_t remote_kv_read = 0;

    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        bool read_kv_heads = i < k_cores.num_cores();
        KernelRunArgs& reader_run_args = read_kv_heads ? reader_kv_run_args : reader_q_run_args;
        KernelRunArgs& writer_run_args = read_kv_heads ? writer_kv_run_args : writer_q_run_args;

        // Reader instance: the first per_risc0 heads of this core's Q output shard.
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"remote_q_head_start_idx", remote_q_head_start_idx}, {"start_q_shard_id", q_shard_id}});

        remote_q_read += per_risc0_out_q_heads;
        q_shard_id = remote_q_read / per_core_in_q_heads;
        remote_q_head_start_idx = (remote_q_head_start_idx + per_risc0_out_q_heads) % per_core_in_q_heads;

        // Writer instance: the remaining heads, written after the reader instance's.
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"remote_q_head_start_idx", remote_q_head_start_idx}, {"start_q_shard_id", q_shard_id}});

        if (per_risc1_out_q_heads > 0) {
            remote_q_read += per_risc1_out_q_heads;
            q_shard_id = remote_q_read / per_core_in_q_heads;
            remote_q_head_start_idx = (per_risc1_out_q_heads + remote_q_head_start_idx) % per_core_in_q_heads;
        }

        if (read_kv_heads) {
            // Both instances start at the same K/V head: the reader reads it from the K section, the writer from V.
            for (KernelRunArgs* run_args : {&reader_run_args, &writer_run_args}) {
                AddRuntimeArgsForNode(
                    run_args->runtime_arg_values,
                    core,
                    {{"remote_kv_head_start_idx", remote_kv_head_start_idx}, {"start_kv_shard_id", kv_shard_id}});
            }
            remote_kv_read += per_core_out_kv_heads;
            kv_shard_id = remote_kv_read / per_core_in_kv_heads;
            remote_kv_head_start_idx = (remote_kv_head_start_idx + per_core_out_kv_heads) % per_core_in_kv_heads;
        }
    }

    reader_kv_run_args.common_runtime_arg_values = {
        {"head_size", head_size},
        {"num_q_heads", per_risc0_out_q_heads},
        {"num_q_heads_per_core", per_core_in_q_heads},
        {"q_offset", 0u},
        {"num_kv_heads", per_core_out_kv_heads},
        {"num_kv_heads_per_core", per_core_in_kv_heads},
        {"kv_section_offset", k_section_offset},
    };
    writer_kv_run_args.common_runtime_arg_values = {
        {"head_size", head_size},
        {"num_q_heads", per_risc1_out_q_heads},
        {"num_q_heads_per_core", per_core_in_q_heads},
        {"q_offset", per_risc0_out_q_heads * head_size},
        {"num_kv_heads", per_core_out_kv_heads},
        {"num_kv_heads_per_core", per_core_in_kv_heads},
        {"kv_section_offset", v_section_offset},
    };

    ProgramSpec spec{
        .name = "nlp_create_qkv_heads_boltz_sharded",
        .kernels = std::move(kernels),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_kv_run_args), std::move(writer_kv_run_args)};
    if (has_q_only_cores) {
        reader_q_run_args.common_runtime_arg_values = {
            {"head_size", head_size},
            {"num_q_heads", per_risc0_out_q_heads},
            {"num_q_heads_per_core", per_core_in_q_heads},
            {"q_offset", 0u},
        };
        writer_q_run_args.common_runtime_arg_values = {
            {"head_size", head_size},
            {"num_q_heads", per_risc1_out_q_heads},
            {"num_q_heads_per_core", per_core_in_q_heads},
            {"q_offset", per_risc0_out_q_heads * head_size},
        };
        run_args.kernel_run_args.push_back(std::move(reader_q_run_args));
        run_args.kernel_run_args.push_back(std::move(writer_q_run_args));
    }
    run_args.tensor_args = qkv_tensor_run_args(tensor_args, output);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

// Only per-dispatch state is re-applied: the tensor bindings, which carry the input and output shard bases.  Every
// other runtime arg derives from the operation attributes or the input/output TensorSpecs, which the program hash
// covers.
ProgramRunArgs NlpCreateHeadsBoltzDeviceOperation::Sharded::override_runtime_arguments(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    ProgramRunArgs params;
    params.tensor_args = qkv_tensor_run_args(tensor_args, tensor_return_value);
    return params;
}

// The input/output addresses ride the tensor bindings; every runtime arg derives from hashed shapes and the work
// split.  The Interleaved DFBs are program-local scratch — none is borrowed, so there is nothing to re-point.
ProgramRunArgs NlpCreateHeadsBoltzDeviceOperation::Interleaved::override_runtime_arguments(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const TensorParamName INPUT_Q{"input_q"};
    const TensorParamName INPUT_KV{"input_kv"};
    const TensorParamName Q{"q"};
    const TensorParamName K{"k"};
    const TensorParamName V{"v"};

    ProgramRunArgs params;
    params.tensor_args = {
        {INPUT_Q, tensor_args.input_tensor_q.mesh_tensor()},
        {Q, std::get<0>(tensor_return_value).mesh_tensor()},
        {K, std::get<1>(tensor_return_value).mesh_tensor()},
        {V, std::get<2>(tensor_return_value).mesh_tensor()},
    };
    if (tensor_args.input_tensor_kv.has_value()) {
        params.tensor_args.emplace(INPUT_KV, tensor_args.input_tensor_kv->mesh_tensor());
    }
    return params;
}

}  // namespace ttnn::operations::experimental::transformer

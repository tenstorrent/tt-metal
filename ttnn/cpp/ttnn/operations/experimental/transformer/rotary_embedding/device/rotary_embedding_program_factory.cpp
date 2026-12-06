// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/transformer/rotary_embedding/device/rotary_embedding_program_factory.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding/device/rotary_embedding_device_operation.hpp"

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

// Work distribution shared between create_program_artifacts (cache miss) and override_runtime_arguments
// (cache hit).  Keeping this in one place guarantees the cache-hit path targets exactly the same
// cores the miss path built, so the re-applied decode offsets can't drift from the
// program layout.  `Wt` is the per-row tile count (1 on the single-tile path).
struct RotaryWorkSplit {
    bool row_major = true;
    uint32_t num_cores = 0;
    uint32_t num_rows_per_core_group_1 = 0;
    uint32_t num_rows_per_core_group_2 = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    std::vector<CoreCoord> cores;
    bool in_sharded = false;
    bool out_sharded = false;
    uint32_t num_input_tiles = 0;
    uint32_t num_output_tiles = 0;
};

RotaryWorkSplit compute_rotary_work_split(const Tensor& input, const Tensor& output, uint32_t Wt) {
    RotaryWorkSplit w;
    w.in_sharded = input.shard_spec().has_value();
    w.out_sharded = output.shard_spec().has_value();
    std::optional<ShardSpec> shard_spec = w.in_sharded ? input.shard_spec() : output.shard_spec();

    uint32_t num_rows = input.physical_volume() / input.padded_shape()[-1] / TILE_HEIGHT;

    auto compute_with_storage_grid_size = input.device()->compute_with_storage_grid_size();
    if (shard_spec.has_value()) {
        w.row_major = shard_spec.value().orientation == ShardOrientation::ROW_MAJOR;
        w.all_cores = shard_spec.value().grid;
        w.num_cores = w.all_cores.num_cores();
        w.core_group_1 = w.all_cores;
        w.core_group_2 = CoreRangeSet();
        w.num_rows_per_core_group_1 = shard_spec.value().shape[0] / TILE_HEIGHT;
        w.num_rows_per_core_group_2 = 0;
        w.num_input_tiles = w.in_sharded ? shard_spec.value().shape[0] * shard_spec.value().shape[1] / TILE_HW : 2 * Wt;
        w.num_output_tiles =
            w.out_sharded ? shard_spec.value().shape[0] * shard_spec.value().shape[1] / TILE_HW : 2 * Wt;
        w.cores = corerange_to_cores(w.all_cores, w.num_cores, w.row_major);
    } else {
        w.row_major = true;
        std::tie(
            w.num_cores,
            w.all_cores,
            w.core_group_1,
            w.core_group_2,
            w.num_rows_per_core_group_1,
            w.num_rows_per_core_group_2) =
            tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_rows, w.row_major);
        w.num_input_tiles = 2 * Wt;
        w.num_output_tiles = w.num_input_tiles;
        w.cores =
            grid_to_cores(w.num_cores, compute_with_storage_grid_size.x, compute_with_storage_grid_size.y, w.row_major);
    }
    return w;
}

// Single-tile (Wt == 1) path. The Wt >= 2 path implements HF rotate_half via
// inter-tile half-swap + scalar negation, which collapses when Wt == 1 (half_Wt
// == 0). Here we instead use matmul_tiles(input, trans_mat) with an in-L1
// transformation matrix that encodes [[0, I], [-I, 0]].
ttnn::device_operation::ProgramArtifacts create_single_tile_artifacts(
    const RotaryEmbeddingParams& operation_attributes,
    const RotaryEmbeddingInputs& tensor_args,
    Tensor& tensor_return_value) {
    // Spec resource names (function-local: other ops' factories share this unity translation unit).
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};
    const DFBSpecName INPUT_DFB{"input"};                                // c_0
    const DFBSpecName TRANS_MAT_DFB{"trans_mat"};                        // c_1
    const DFBSpecName COS_DFB{"cos"};                                    // c_2
    const DFBSpecName SIN_DFB{"sin"};                                    // c_3
    const DFBSpecName ROTATED_INPUT_INTERM_DFB{"rotated_input_interm"};  // c_24
    const DFBSpecName COS_INTERM_DFB{"cos_interm"};                      // c_25
    const DFBSpecName SIN_INTERM_DFB{"sin_interm"};                      // c_26
    const DFBSpecName OUTPUT_DFB{"output"};                              // c_16
    const DFBSpecName UNTILIZED_COS_DFB{"untilized_cos"};                // c_27
    const DFBSpecName UNTILIZED_COS_SYNC_DFB{"untilized_cos_sync"};      // c_5
    const DFBSpecName UNTILIZED_SIN_DFB{"untilized_sin"};                // c_28
    const DFBSpecName UNTILIZED_SIN_SYNC_DFB{"untilized_sin_sync"};      // c_6
    const DFBSpecName RETILIZED_COS_DFB{"retilized_cos"};                // c_29
    const DFBSpecName RETILIZED_SIN_DFB{"retilized_sin"};                // c_30
    const TensorParamName INPUT{"input"};
    const TensorParamName COS{"cos"};
    const TensorParamName SIN{"sin"};
    const TensorParamName OUTPUT{"output"};

    const auto& input = tensor_args.input;
    const auto& cos = tensor_args.cos;
    const auto& sin = tensor_args.sin;
    auto& output = tensor_return_value;
    const auto& token_idx = operation_attributes.token_idx;

    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& cos_mesh_tensor = cos.mesh_tensor();
    const auto& sin_mesh_tensor = sin.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);

    tt::DataFormat cos_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(cos.dtype());
    uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);

    tt::DataFormat sin_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(sin.dtype());
    uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);

    // trans_mat is constructed in L1 by the reader and is always bf16.
    tt::DataFormat trans_mat_cb_data_format =
        (input_cb_data_format == tt::DataFormat::Bfp8_b) ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
    uint32_t trans_mat_single_tile_size = tt::tile_size(trans_mat_cb_data_format);

    tt::DataFormat output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    constexpr uint32_t Wt = 1;
    uint32_t Ht = input.padded_shape()[-2] / TILE_HEIGHT;
    uint32_t HtWt = Ht * Wt;
    uint32_t Wbytes = input.padded_shape()[-1] * sizeof(bfloat16);

    tt::tt_metal::distributed::MeshDevice* device = input.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    auto work = compute_rotary_work_split(input, output, Wt);
    uint32_t num_cores = work.num_cores;
    uint32_t num_rows_per_core_group_1 = work.num_rows_per_core_group_1;
    uint32_t num_rows_per_core_group_2 = work.num_rows_per_core_group_2;
    CoreRangeSet core_group_1 = work.core_group_1;
    CoreRangeSet core_group_2 = work.core_group_2;
    bool in_sharded = work.in_sharded;
    bool out_sharded = work.out_sharded;
    uint32_t num_input_tiles = work.num_input_tiles;
    uint32_t num_output_tiles = work.num_output_tiles;

    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = in_sharded ? std::optional<TensorParamName>(INPUT) : std::nullopt,
    });

    // trans_mat DFB in place of the Wt>=2 path's "rotated input" DFB.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = TRANS_MAT_DFB,
        .entry_size = trans_mat_single_tile_size,
        .num_entries = 1,
        .data_format_metadata = trans_mat_cb_data_format,
    });

    uint32_t num_cos_sin_tiles = token_idx.has_value() ? Wt : 2 * Wt;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = COS_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = cos_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SIN_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = sin_cb_data_format,
    });

    uint32_t num_interm_tiles = 1;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = ROTATED_INPUT_INTERM_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = input_cb_data_format,
    });

    // Keep sin/cos intermediates at input format regardless of sincos format.
    // The packer format stays stable across matmul / mul / add, avoiding
    // fragile pack_reconfig sequences after the matmul init for mixed precision.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = COS_INTERM_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = input_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SIN_INTERM_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = input_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUTPUT_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = output_cb_data_format,
        .borrowed_from = out_sharded ? std::optional<TensorParamName>(OUTPUT) : std::nullopt,
    });

    tt::DataFormat scalar_cb_data_format = tt::DataFormat::Float16_b;
    uint32_t scalar_single_tile_size = tt::tile_size(scalar_cb_data_format);
    KernelSpec::CompilerOptions::Defines reader_kernel_defines, writer_kernel_defines, compute_kernel_defines;
    if (token_idx.has_value()) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RETILIZED_COS_DFB,
            .entry_size = cos_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = cos_cb_data_format,
        });

        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RETILIZED_SIN_DFB,
            .entry_size = sin_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = sin_cb_data_format,
        });

        // Aliased pair sharing one L1 region; compute and the writer both bind the untilized DFB.
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_COS_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_COS_SYNC_DFB}, .allow_instance_multi_binding = true},
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_COS_SYNC_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_COS_DFB}},
        });

        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_SIN_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_SIN_SYNC_DFB}, .allow_instance_multi_binding = true},
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_SIN_SYNC_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_SIN_DFB}},
        });
        reader_kernel_defines.emplace("DECODE_MODE", "1");
        writer_kernel_defines.emplace("DECODE_MODE", "1");
        compute_kernel_defines.emplace("DECODE_MODE", "1");
    }

    KernelSpec::CompileTimeArgs reader_compile_time_args;
    Group<TensorBinding> reader_tensor_bindings;
    Group<std::string> reader_runtime_arg_names;
    if (in_sharded) {
        reader_compile_time_args = {
            {"Ht", Ht},
            {"HtWt", HtWt},
        };
        reader_tensor_bindings = {
            TensorBinding{.tensor_parameter_name = COS, .accessor_name = "cos"},
            TensorBinding{.tensor_parameter_name = SIN, .accessor_name = "sin"},
        };
        reader_runtime_arg_names = {"num_rows", "start_row_id", "cos_sin_start_id"};
    } else {
        reader_compile_time_args = {
            {"Ht", Ht},
            {"HtWt", HtWt},
        };
        reader_tensor_bindings = {
            TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
            TensorBinding{.tensor_parameter_name = COS, .accessor_name = "cos"},
            TensorBinding{.tensor_parameter_name = SIN, .accessor_name = "sin"},
        };
        reader_runtime_arg_names = {"num_rows", "start_id", "start_row_id", "cos_sin_start_id"};
    }
    Group<DFBBinding> writer_dfb_bindings = {
        DFBBinding{.dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::CONSUMER},
    };
    if (token_idx.has_value()) {
        writer_dfb_bindings.insert(
            writer_dfb_bindings.end(),
            {
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_SYNC_DFB,
                    .accessor_name = "untilized_cos_sync",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_SYNC_DFB,
                    .accessor_name = "untilized_sin_sync",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            });
    }
    if (out_sharded) {
        writer_kernel_defines.emplace("OUT_SHARDED", "1");
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = in_sharded ? std::filesystem::path(
                                   "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/"
                                   "dataflow/reader_rotary_embedding_single_tile_interleaved_start_id_sharded.cpp")
                             : std::filesystem::path(
                                   "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/"
                                   "dataflow/reader_rotary_embedding_single_tile_interleaved_start_id.cpp"),
        .compiler_options = {.defines = std::move(reader_kernel_defines)},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = TRANS_MAT_DFB,
                    .accessor_name = "trans_mat",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = COS_DFB,
                    .accessor_name = "cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SIN_DFB,
                    .accessor_name = "sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args = std::move(reader_compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = std::move(reader_runtime_arg_names)},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/dataflow/"
            "writer_rotary_embedding_interleaved_start_id.cpp"),
        .compiler_options = {.defines = std::move(writer_kernel_defines)},
        .dfb_bindings = std::move(writer_dfb_bindings),
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id", "cos_sin_offset", "Wt", "Wbytes"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{.dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = TRANS_MAT_DFB,
            .accessor_name = "trans_mat",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{.dfb_spec_name = COS_DFB, .accessor_name = "cos", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = SIN_DFB, .accessor_name = "sin", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_INTERM_DFB,
            .accessor_name = "rotated_input_interm",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_INTERM_DFB,
            .accessor_name = "rotated_input_interm",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{
            .dfb_spec_name = COS_INTERM_DFB,
            .accessor_name = "cos_interm",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = COS_INTERM_DFB,
            .accessor_name = "cos_interm",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{
            .dfb_spec_name = SIN_INTERM_DFB,
            .accessor_name = "sin_interm",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = SIN_INTERM_DFB,
            .accessor_name = "sin_interm",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{.dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    if (token_idx.has_value()) {
        compute_dfb_bindings.insert(
            compute_dfb_bindings.end(),
            {
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_SYNC_DFB,
                    .accessor_name = "untilized_cos_sync",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_SYNC_DFB,
                    .accessor_name = "untilized_sin_sync",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_COS_DFB,
                    .accessor_name = "retilized_cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_COS_DFB,
                    .accessor_name = "retilized_cos",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_SIN_DFB,
                    .accessor_name = "retilized_sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_SIN_DFB,
                    .accessor_name = "retilized_sin",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            });
    }

    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    // Float32 DFBs consumed with a 32-bit dest need an explicit unpack mode (UnpackToSrc, the default).
    if (fp32_dest_acc_en && input_cb_data_format == tt::DataFormat::Float32) {
        for (const auto& name : {INPUT_DFB, ROTATED_INPUT_INTERM_DFB, COS_INTERM_DFB, SIN_INTERM_DFB}) {
            compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
        }
    }
    if (fp32_dest_acc_en && cos_cb_data_format == tt::DataFormat::Float32) {
        compute_hw_config.unpack_modes.emplace(COS_DFB, UnpackMode::UnpackToSrc);
        if (token_idx.has_value()) {
            compute_hw_config.unpack_modes.emplace(RETILIZED_COS_DFB, UnpackMode::UnpackToSrc);
        }
    }
    if (fp32_dest_acc_en && sin_cb_data_format == tt::DataFormat::Float32) {
        compute_hw_config.unpack_modes.emplace(SIN_DFB, UnpackMode::UnpackToSrc);
        if (token_idx.has_value()) {
            compute_hw_config.unpack_modes.emplace(RETILIZED_SIN_DFB, UnpackMode::UnpackToSrc);
        }
    }

    KernelSpec compute_spec_g1{
        .unique_id = COMPUTE_G1,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/compute/"
            "rotary_embedding_single_tile.cpp"),
        // KernelSpec defaults to O2; compute kernels build at O3.
        .compiler_options = {.defines = compute_kernel_defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args = {{"num_rows", num_rows_per_core_group_1}},
        .hw_config = compute_hw_config,
    };

    std::optional<KernelSpec> compute_spec_g2;
    if (!core_group_2.ranges().empty()) {
        KernelSpec g2 = compute_spec_g1;
        g2.unique_id = COMPUTE_G2;
        g2.compile_time_args["num_rows"] = num_rows_per_core_group_2;
        compute_spec_g2 = std::move(g2);
    }

    uint32_t cos_sin_offset = 0;
    uint32_t cos_sin_start_id = 0;
    if (token_idx.has_value()) {
        cos_sin_offset = token_idx.value() % TILE_HEIGHT * Wbytes;
        cos_sin_start_id = token_idx.value() / TILE_HEIGHT * Wt;
    }

    uint32_t g1_numcores = core_group_1.num_cores();
    const auto& cores = work.cores;

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    for (uint32_t i = 0, num_tiles_written = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores.at(i);
        uint32_t num_rows_per_core = i < g1_numcores ? num_rows_per_core_group_1 : num_rows_per_core_group_2;
        if (!token_idx.has_value()) {
            cos_sin_start_id = num_tiles_written % HtWt;
        }
        if (in_sharded) {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows_per_core},
                 {"start_row_id", num_tiles_written / Wt % Ht},
                 {"cos_sin_start_id", cos_sin_start_id}});
        } else {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows_per_core},
                 {"start_id", num_tiles_written},
                 {"start_row_id", num_tiles_written / Wt % Ht},
                 {"cos_sin_start_id", cos_sin_start_id}});
        }

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_tiles", num_rows_per_core * Wt},
             {"start_id", num_tiles_written},
             {"cos_sin_offset", cos_sin_offset},
             {"Wt", Wt},
             {"Wbytes", Wbytes}});
        num_tiles_written += num_rows_per_core * Wt;
    }

    Group<KernelSpec> kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec_g1)};
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{.name = "core_group_1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = core_group_1},
    };
    if (compute_spec_g2.has_value()) {
        kernels.push_back(std::move(*compute_spec_g2));
        work_units.push_back(WorkUnitSpec{
            .name = "core_group_2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = core_group_2});
    }

    ProgramSpec spec{
        .name = "rotary_embedding_single_tile",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = COS, .spec = cos_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = SIN, .spec = sin_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args.emplace(INPUT, input_mesh_tensor);
    run_args.tensor_args.emplace(COS, cos_mesh_tensor);
    run_args.tensor_args.emplace(SIN, sin_mesh_tensor);
    run_args.tensor_args.emplace(OUTPUT, output_mesh_tensor);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ttnn::device_operation::ProgramArtifacts create_multi_tile_artifacts(
    const RotaryEmbeddingParams& operation_attributes,
    const RotaryEmbeddingInputs& tensor_args,
    Tensor& tensor_return_value) {
    // Spec resource names (function-local: other ops' factories share this unity translation unit).
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};
    const DFBSpecName INPUT_DFB{"input"};                                // c_0
    const DFBSpecName ROTATED_INPUT_DFB{"rotated_input"};                // c_1
    const DFBSpecName COS_DFB{"cos"};                                    // c_2
    const DFBSpecName SIN_DFB{"sin"};                                    // c_3
    const DFBSpecName SCALAR_DFB{"scalar"};                              // c_4
    const DFBSpecName ROTATED_INPUT_INTERM_DFB{"rotated_input_interm"};  // c_24
    const DFBSpecName COS_INTERM_DFB{"cos_interm"};                      // c_25
    const DFBSpecName SIN_INTERM_DFB{"sin_interm"};                      // c_26
    const DFBSpecName OUTPUT_DFB{"output"};                              // c_16
    const DFBSpecName UNTILIZED_COS_DFB{"untilized_cos"};                // c_27
    const DFBSpecName UNTILIZED_COS_SYNC_DFB{"untilized_cos_sync"};      // c_5
    const DFBSpecName UNTILIZED_SIN_DFB{"untilized_sin"};                // c_28
    const DFBSpecName UNTILIZED_SIN_SYNC_DFB{"untilized_sin_sync"};      // c_6
    const DFBSpecName RETILIZED_COS_DFB{"retilized_cos"};                // c_29
    const DFBSpecName RETILIZED_SIN_DFB{"retilized_sin"};                // c_30
    const TensorParamName INPUT{"input"};
    const TensorParamName COS{"cos"};
    const TensorParamName SIN{"sin"};
    const TensorParamName OUTPUT{"output"};

    const auto& input = tensor_args.input;
    const auto& cos = tensor_args.cos;
    const auto& sin = tensor_args.sin;
    auto& output = tensor_return_value;
    const auto& token_idx = operation_attributes.token_idx;

    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& cos_mesh_tensor = cos.mesh_tensor();
    const auto& sin_mesh_tensor = sin.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);

    tt::DataFormat cos_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(cos.dtype());
    uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);

    tt::DataFormat sin_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(sin.dtype());
    uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);

    tt::DataFormat scalar_cb_data_format = tt::DataFormat::Float16_b;
    uint32_t scalar_single_tile_size = tt::tile_size(scalar_cb_data_format);

    tt::DataFormat output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    uint32_t Ht = input.padded_shape()[-2] / TILE_HEIGHT;
    uint32_t Wt = input.padded_shape()[-1] / TILE_WIDTH;
    uint32_t half_Wt = Wt / 2;
    uint32_t HtWt = Ht * Wt;
    uint32_t Wbytes = input.padded_shape()[-1] * sizeof(bfloat16);

    tt::tt_metal::distributed::MeshDevice* device = input.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    auto work = compute_rotary_work_split(input, output, Wt);
    uint32_t num_cores = work.num_cores;
    uint32_t num_rows_per_core_group_1 = work.num_rows_per_core_group_1;
    uint32_t num_rows_per_core_group_2 = work.num_rows_per_core_group_2;
    CoreRangeSet core_group_1 = work.core_group_1;
    CoreRangeSet core_group_2 = work.core_group_2;
    bool in_sharded = work.in_sharded;
    bool out_sharded = work.out_sharded;
    uint32_t num_input_tiles = work.num_input_tiles;
    uint32_t num_output_tiles = work.num_output_tiles;

    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = in_sharded ? std::optional<TensorParamName>(INPUT) : std::nullopt,
    });

    uint32_t num_rotated_input_tiles = 2 * Wt;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = ROTATED_INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_rotated_input_tiles,
        .data_format_metadata = input_cb_data_format,
    });

    uint32_t num_cos_sin_tiles = token_idx.has_value() ? Wt : 2 * Wt;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = COS_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = cos_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SIN_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = sin_cb_data_format,
    });

    // Used for bcast scalar
    uint32_t num_scalar_tiles = 1;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SCALAR_DFB,
        .entry_size = scalar_single_tile_size,
        .num_entries = num_scalar_tiles,
        .data_format_metadata = scalar_cb_data_format,
    });

    uint32_t num_interm_tiles = 1;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = ROTATED_INPUT_INTERM_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = input_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = COS_INTERM_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = cos_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SIN_INTERM_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = sin_cb_data_format,
    });

    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUTPUT_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = output_cb_data_format,
        .borrowed_from = out_sharded ? std::optional<TensorParamName>(OUTPUT) : std::nullopt,
    });

    KernelSpec::CompilerOptions::Defines reader_kernel_defines, writer_kernel_defines, compute_kernel_defines;
    if (token_idx.has_value()) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RETILIZED_COS_DFB,
            .entry_size = cos_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = cos_cb_data_format,
        });

        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = RETILIZED_SIN_DFB,
            .entry_size = sin_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = sin_cb_data_format,
        });

        // Aliased pair sharing one L1 region; compute and the writer both bind the untilized DFB.
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_COS_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_COS_SYNC_DFB}, .allow_instance_multi_binding = true},
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_COS_SYNC_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_COS_DFB}},
        });

        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_SIN_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_SIN_SYNC_DFB}, .allow_instance_multi_binding = true},
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = UNTILIZED_SIN_SYNC_DFB,
            .entry_size = scalar_single_tile_size,
            .num_entries = Wt,
            .data_format_metadata = scalar_cb_data_format,
            .advanced_options = {.alias_with = {UNTILIZED_SIN_DFB}},
        });
        reader_kernel_defines.emplace("DECODE_MODE", "1");
        writer_kernel_defines.emplace("DECODE_MODE", "1");
        compute_kernel_defines.emplace("DECODE_MODE", "1");
    }

    const uint16_t bfloat16_scalar = std::bit_cast<uint16_t>(bfloat16(-1.0f));

    KernelSpec::CompileTimeArgs reader_compile_time_args;
    Group<TensorBinding> reader_tensor_bindings;
    Group<std::string> reader_runtime_arg_names;
    if (in_sharded) {
        reader_compile_time_args = {
            {"scalar_value", bfloat16_scalar},
            {"Ht", Ht},
            {"Wt", Wt},
            {"HtWt", HtWt},
            {"half_Wt_size", half_Wt * input_single_tile_size},
        };
        reader_tensor_bindings = {
            TensorBinding{.tensor_parameter_name = COS, .accessor_name = "cos"},
            TensorBinding{.tensor_parameter_name = SIN, .accessor_name = "sin"},
        };
        reader_runtime_arg_names = {"num_rows", "start_row_id", "cos_sin_start_id"};
    } else {
        reader_compile_time_args = {
            {"scalar_value", bfloat16_scalar},
            {"Ht", Ht},
            {"Wt", Wt},
            {"HtWt", HtWt},
            {"half_Wt", half_Wt},
        };
        reader_tensor_bindings = {
            TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
            TensorBinding{.tensor_parameter_name = COS, .accessor_name = "cos"},
            TensorBinding{.tensor_parameter_name = SIN, .accessor_name = "sin"},
        };
        reader_runtime_arg_names = {"num_rows", "start_id", "start_row_id", "cos_sin_start_id"};
    }
    Group<DFBBinding> writer_dfb_bindings = {
        DFBBinding{.dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::CONSUMER},
    };

    if (token_idx.has_value()) {
        writer_dfb_bindings.insert(
            writer_dfb_bindings.end(),
            {
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_SYNC_DFB,
                    .accessor_name = "untilized_cos_sync",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_SYNC_DFB,
                    .accessor_name = "untilized_sin_sync",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            });
    }

    if (out_sharded) {
        writer_kernel_defines.emplace("OUT_SHARDED", "1");
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = in_sharded ? std::filesystem::path(
                                   "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/"
                                   "dataflow/reader_rotary_embedding_interleaved_start_id_sharded.cpp")
                             : std::filesystem::path(
                                   "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/"
                                   "dataflow/reader_rotary_embedding_interleaved_start_id.cpp"),
        .compiler_options = {.defines = std::move(reader_kernel_defines)},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = ROTATED_INPUT_DFB,
                    .accessor_name = "rotated_input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = COS_DFB,
                    .accessor_name = "cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SIN_DFB,
                    .accessor_name = "sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = SCALAR_DFB,
                    .accessor_name = "scalar",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args = std::move(reader_compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = std::move(reader_runtime_arg_names)},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/dataflow/"
            "writer_rotary_embedding_interleaved_start_id.cpp"),
        .compiler_options = {.defines = std::move(writer_kernel_defines)},
        .dfb_bindings = std::move(writer_dfb_bindings),
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id", "cos_sin_offset", "Wt", "Wbytes"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{.dfb_spec_name = INPUT_DFB, .accessor_name = "input", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_DFB,
            .accessor_name = "rotated_input",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{.dfb_spec_name = COS_DFB, .accessor_name = "cos", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = SIN_DFB, .accessor_name = "sin", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = SCALAR_DFB, .accessor_name = "scalar", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_INTERM_DFB,
            .accessor_name = "rotated_input_interm",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_INTERM_DFB,
            .accessor_name = "rotated_input_interm",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{
            .dfb_spec_name = COS_INTERM_DFB,
            .accessor_name = "cos_interm",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = COS_INTERM_DFB,
            .accessor_name = "cos_interm",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{
            .dfb_spec_name = SIN_INTERM_DFB,
            .accessor_name = "sin_interm",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = SIN_INTERM_DFB,
            .accessor_name = "sin_interm",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        DFBBinding{.dfb_spec_name = OUTPUT_DFB, .accessor_name = "output", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    if (token_idx.has_value()) {
        compute_dfb_bindings.insert(
            compute_dfb_bindings.end(),
            {
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_DFB,
                    .accessor_name = "untilized_cos",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_COS_SYNC_DFB,
                    .accessor_name = "untilized_cos_sync",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_DFB,
                    .accessor_name = "untilized_sin",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = UNTILIZED_SIN_SYNC_DFB,
                    .accessor_name = "untilized_sin_sync",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_COS_DFB,
                    .accessor_name = "retilized_cos",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_COS_DFB,
                    .accessor_name = "retilized_cos",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_SIN_DFB,
                    .accessor_name = "retilized_sin",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = RETILIZED_SIN_DFB,
                    .accessor_name = "retilized_sin",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            });
    }

    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    // Float32 DFBs consumed with a 32-bit dest need an explicit unpack mode (UnpackToSrc, the default).
    if (fp32_dest_acc_en && input_cb_data_format == tt::DataFormat::Float32) {
        for (const auto& name : {INPUT_DFB, ROTATED_INPUT_DFB, ROTATED_INPUT_INTERM_DFB}) {
            compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
        }
    }
    if (fp32_dest_acc_en && cos_cb_data_format == tt::DataFormat::Float32) {
        compute_hw_config.unpack_modes.emplace(COS_DFB, UnpackMode::UnpackToSrc);
        compute_hw_config.unpack_modes.emplace(COS_INTERM_DFB, UnpackMode::UnpackToSrc);
        if (token_idx.has_value()) {
            compute_hw_config.unpack_modes.emplace(RETILIZED_COS_DFB, UnpackMode::UnpackToSrc);
        }
    }
    if (fp32_dest_acc_en && sin_cb_data_format == tt::DataFormat::Float32) {
        compute_hw_config.unpack_modes.emplace(SIN_DFB, UnpackMode::UnpackToSrc);
        compute_hw_config.unpack_modes.emplace(SIN_INTERM_DFB, UnpackMode::UnpackToSrc);
        if (token_idx.has_value()) {
            compute_hw_config.unpack_modes.emplace(RETILIZED_SIN_DFB, UnpackMode::UnpackToSrc);
        }
    }

    KernelSpec compute_spec_g1{
        .unique_id = COMPUTE_G1,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/compute/"
            "rotary_embedding.cpp"),
        // KernelSpec defaults to O2; compute kernels build at O3.
        .compiler_options = {.defines = compute_kernel_defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args =
            {
                {"num_rows", num_rows_per_core_group_1},
                {"Wt", Wt},
                {"half_Wt", half_Wt},
                {"decode_mode", static_cast<uint32_t>(token_idx.has_value())},
            },
        .hw_config = compute_hw_config,
    };

    std::optional<KernelSpec> compute_spec_g2;
    if (!core_group_2.ranges().empty()) {
        KernelSpec g2 = compute_spec_g1;
        g2.unique_id = COMPUTE_G2;
        g2.compile_time_args["num_rows"] = num_rows_per_core_group_2;
        compute_spec_g2 = std::move(g2);
    }

    uint32_t cos_sin_offset = 0;
    uint32_t cos_sin_start_id = 0;
    if (token_idx.has_value()) {
        cos_sin_offset = token_idx.value() % TILE_HEIGHT * Wbytes;
        cos_sin_start_id = token_idx.value() / TILE_HEIGHT * Wt;
    }

    uint32_t g1_numcores = core_group_1.num_cores();

    const auto& cores = work.cores;

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    for (uint32_t i = 0, num_tiles_written = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores.at(i);
        uint32_t num_rows_per_core = 0;
        if (i < g1_numcores) {
            num_rows_per_core = num_rows_per_core_group_1;
        } else {
            num_rows_per_core = num_rows_per_core_group_2;
        }

        if (!token_idx.has_value()) {
            cos_sin_start_id = num_tiles_written % HtWt;
        }
        if (in_sharded) {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows_per_core},
                 {"start_row_id", num_tiles_written / Wt % Ht},
                 {"cos_sin_start_id", cos_sin_start_id}});
        } else {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows_per_core},
                 {"start_id", num_tiles_written},
                 {"start_row_id", num_tiles_written / Wt % Ht},
                 {"cos_sin_start_id", cos_sin_start_id}});
        }

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_tiles", num_rows_per_core * Wt},
             {"start_id", num_tiles_written},
             {"cos_sin_offset", cos_sin_offset},
             {"Wt", Wt},
             {"Wbytes", Wbytes}});
        num_tiles_written += num_rows_per_core * Wt;
    }

    Group<KernelSpec> kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec_g1)};
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{.name = "core_group_1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = core_group_1},
    };
    if (compute_spec_g2.has_value()) {
        kernels.push_back(std::move(*compute_spec_g2));
        work_units.push_back(WorkUnitSpec{
            .name = "core_group_2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = core_group_2});
    }

    ProgramSpec spec{
        .name = "rotary_embedding",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = COS, .spec = cos_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = SIN, .spec = sin_mesh_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args.emplace(INPUT, input_mesh_tensor);
    run_args.tensor_args.emplace(COS, cos_mesh_tensor);
    run_args.tensor_args.emplace(SIN, sin_mesh_tensor);
    run_args.tensor_args.emplace(OUTPUT, output_mesh_tensor);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts RotaryEmbeddingProgramFactory::create_program_artifacts(
    const RotaryEmbeddingParams& operation_attributes,
    const RotaryEmbeddingInputs& tensor_args,
    Tensor& tensor_return_value) {
    if (tensor_args.input.padded_shape()[-1] / TILE_WIDTH == 1) {
        return create_single_tile_artifacts(operation_attributes, tensor_args, tensor_return_value);
    }
    return create_multi_tile_artifacts(operation_attributes, tensor_args, tensor_return_value);
}

tt::tt_metal::ProgramRunArgs RotaryEmbeddingProgramFactory::override_runtime_arguments(
    const RotaryEmbeddingParams& operation_attributes,
    const RotaryEmbeddingInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const TensorParamName INPUT{"input"};
    const TensorParamName COS{"cos"};
    const TensorParamName SIN{"sin"};
    const TensorParamName OUTPUT{"output"};

    // Refresh the cached program: only buffer addresses (never hashed) and the token_idx-derived
    // decode scalars (deliberately hash-excluded) can change across a cache hit.  Everything else is a
    // function of the shapes / memory configs / seq_len that compute_program_hash keys on, so it is
    // identical by construction.  Rebuilding the artifacts here would pay the whole cache-miss host
    // cost (work split, CoreRangeSet, arch queries, per-core arg tables) on every dispatch.
    const auto& input = tensor_args.input;
    // Wt == 1 on the single-tile path (X == TILE_WIDTH); this expression yields 1 there too.  Both
    // program variants share the reader/writer runtime-arg names below.
    const uint32_t Wt = input.padded_shape()[-1] / TILE_WIDTH;
    const auto work = compute_rotary_work_split(input, output, Wt);
    const auto& cores = work.cores;

    // Buffer addresses, including the borrowed sharded DFBs, ride on the tensor arguments.
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(COS, tensor_args.cos.mesh_tensor());
    run_args.tensor_args.emplace(SIN, tensor_args.sin.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    // Decode mode (token_idx set) derives cos_sin_start_id / cos_sin_offset from token_idx, which
    // compute_program_hash deliberately excludes so successive decode positions cache-hit the same
    // program.  Without re-applying them the cached program keeps the first token's offsets and every
    // later token reads the wrong cos/sin rows.  Both are core-invariant.  Prefill instead derives
    // cos_sin_start_id from the hashed work split (num_tiles_written % HtWt) and leaves cos_sin_offset
    // at 0, so neither argument is touched there.
    const auto& token_idx = operation_attributes.token_idx;
    uint32_t cos_sin_offset = 0;
    uint32_t cos_sin_start_id = 0;
    if (token_idx.has_value()) {
        const uint32_t Wbytes = input.padded_shape()[-1] * sizeof(bfloat16);
        cos_sin_offset = token_idx.value() % TILE_HEIGHT * Wbytes;
        cos_sin_start_id = token_idx.value() / TILE_HEIGHT * Wt;

        KernelRunArgs reader_run_args{.kernel = READER};
        KernelRunArgs writer_run_args{.kernel = WRITER};
        for (const auto& core : cores) {
            AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"cos_sin_start_id", cos_sin_start_id}});
            AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"cos_sin_offset", cos_sin_offset}});
        }
        run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    }

    return run_args;
}

}  // namespace ttnn::experimental::prim

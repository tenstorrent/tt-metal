// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <hostdevcommon/tensor_accessor/arg_config.hpp>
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

// Address-derived reader/writer runtime-arg slot indices for the Sharded factory.  These slots hold
// input-buffer addresses (a raw base and per-core `base + head_offset` start addresses) that a plain
// Buffer* binding cannot express, so they are re-applied on every cache hit by
// override_runtime_arguments().  Kept next to the builder below so the baked layout and the patched
// layout cannot drift.
constexpr uint32_t kShardedReaderKernelIdx = 0;  // reader is pushed first in create_descriptor()
constexpr uint32_t kShardedWriterKernelIdx = 1;  // writer is pushed second
constexpr uint32_t kQBaseAddrIdx = 6;            // q_base_addr
constexpr uint32_t kQStartAddrIdx = 7;           // q_start_addr = q_base_addr + remote_q_head_start_idx * head_size
constexpr uint32_t kKVBaseAddrIdx = 15;          // k_base_addr (reader) / v_base_addr or k_base_addr (writer)
constexpr uint32_t kKVStartAddrIdx = 16;         // k_start_addr (reader) / v_start_addr or k_start_addr (writer)

struct ShardedCoreArgs {
    CoreCoord core;
    std::vector<uint32_t> reader_args;
    std::vector<uint32_t> writer_args;
};

// Single source of truth for the Sharded per-core reader/writer runtime args, INCLUDING the
// address-derived slots (q/k/v base + per-core start addresses).  create_descriptor() emplaces these
// on a cache miss; override_runtime_arguments() re-derives them and patches only the address slots on
// every cache hit.  Both paths share this one builder so the baked and patched addresses cannot drift
// (an off-by-one in a patched index would silently corrupt an address).
std::vector<ShardedCoreArgs> build_sharded_core_args(
    const NlpCreateHeadsBoltzDeviceOperation::operation_attributes_t& operation_attributes,
    const NlpCreateHeadsBoltzDeviceOperation::tensor_args_t& tensor_args,
    NlpCreateHeadsBoltzDeviceOperation::tensor_return_value_t& output) {
    const auto& input_tensor = tensor_args.input_tensor_q;
    const auto& input_tensor_kv = tensor_args.input_tensor_kv;
    auto head_dim = operation_attributes.head_dim;
    auto num_q_heads = operation_attributes.num_q_heads;
    auto num_kv_heads = operation_attributes.num_kv_heads;

    tt_metal::distributed::MeshDevice* device = input_tensor.device();
    tt::DataFormat cb_data_format = tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const bool read_from_input_tensor_kv = input_tensor_kv.has_value();
    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    uint32_t head_tiles = head_dim / TILE_WIDTH;
    uint32_t head_size = head_tiles * single_tile_size;

    auto q_shard_spec = std::get<0>(output).shard_spec().value();
    auto q_cores = q_shard_spec.grid;

    uint32_t per_core_out_q_heads = num_q_heads / q_cores.num_cores();
    uint32_t per_risc0_out_q_heads = div_up(per_core_out_q_heads, 2);
    uint32_t per_risc1_out_q_heads = per_core_out_q_heads / 2;
    uint32_t per_core_in_q_heads = num_q_heads / input_tensor.shard_spec().value().num_cores();

    auto k_shard_spec = std::get<1>(output).shard_spec().value();
    auto k_cores = k_shard_spec.grid;
    auto k_num_tiles = k_shard_spec.shape[0] * k_shard_spec.shape[1] / TILE_HW;

    uint32_t per_core_out_kv_heads = num_kv_heads / k_cores.num_cores();
    uint32_t per_core_in_kv_heads =
        num_kv_heads / (read_from_input_tensor_kv ? input_tensor_kv.value().shard_spec().value().num_cores()
                                                  : input_tensor.shard_spec().value().num_cores());

    uint32_t q_base_addr = input_tensor.mesh_buffer().address();
    uint32_t k_base_addr = 0;
    if (read_from_input_tensor_kv) {
        k_base_addr = input_tensor_kv.value().mesh_buffer().address();
    } else {
        k_base_addr = q_base_addr + per_core_in_q_heads * head_tiles * single_tile_size;
    }
    uint32_t v_base_addr = k_base_addr + (per_core_in_kv_heads * head_tiles * single_tile_size);

    // K/V output cores are a row-major prefix of the Q output grid, so runtime args follow that order.
    // grid_to_cores() always starts at logical (0, 0) and would miss an offset output grid.
    uint32_t num_cores = std::max(q_cores.num_cores(), k_cores.num_cores());
    const auto cores = corerange_to_cores(q_cores, num_cores, /*row_wise=*/true);
    TT_FATAL(
        cores.size() == num_cores,
        "Q shard grid must hold {} cores so K/V cores stay a row-major prefix (found {})",
        num_cores,
        cores.size());

    // q_x/q_y/kv_x/kv_y index the input cores the kernel remote-reads, so the coordinate tables
    // describe the input grid: local 0 is its bounding box origin and the kernel wraps rows at its
    // width. The output grid has no say here: an input narrower than the output (e.g. 2x2 input
    // feeding an 8x1 output) would otherwise map source shard 2 to (2, 0) instead of (0, 1).
    const auto& input_grid = input_tensor.shard_spec().value().grid;
    const auto input_bbox = input_grid.bounding_box();
    const CoreCoord noc_table_origin = input_bbox.start_coord;
    const auto input_extent = input_bbox.grid_size();
    const uint32_t num_cores_x = input_extent.x;
    const uint32_t num_cores_y = input_extent.y;
    // The kernel walks source shards in row-major order over that rectangle, so shard i must sit
    // at (i % width, i / width) from the origin: a row-major fill of the bounding box.
    {
        const auto input_cores = corerange_to_cores(input_grid, std::nullopt, /*row_wise=*/true);
        for (uint32_t i = 0; i < input_cores.size(); ++i) {
            const CoreCoord expected{noc_table_origin.x + (i % num_cores_x), noc_table_origin.y + (i / num_cores_x)};
            TT_FATAL(
                input_cores[i] == expected,
                "Sharded input grid {} must fill its bounding box in row-major order: shard {} is on {} but the "
                "remote reads expect {}",
                input_grid,
                i,
                input_cores[i],
                expected);
        }
    }

    std::vector<uint32_t> noc_x_coords;
    noc_x_coords.reserve(num_cores_x);
    for (uint32_t x = 0; x < num_cores_x; ++x) {
        noc_x_coords.push_back(device->worker_core_from_logical_core({noc_table_origin.x + x, noc_table_origin.y}).x);
    }
    std::vector<uint32_t> noc_y_coords;
    noc_y_coords.reserve(num_cores_y);
    for (uint32_t y = 0; y < num_cores_y; ++y) {
        noc_y_coords.push_back(device->worker_core_from_logical_core({noc_table_origin.x, noc_table_origin.y + y}).y);
    }

    uint32_t remote_q_head_start_idx = 0;
    uint32_t remote_kv_head_start_idx = 0;
    uint32_t q_x = 0, q_y = 0, kv_x = 0, kv_y = 0;
    uint32_t q_start_addr = q_base_addr;
    uint32_t k_start_addr = k_base_addr;
    uint32_t v_start_addr = v_base_addr;

    uint32_t remote_q_read = 0;
    uint32_t remote_kv_read = 0;

    std::vector<ShardedCoreArgs> result;
    result.reserve(num_cores);
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = cores[i];
        bool read_kv_heads = i < k_cores.num_cores();
        std::vector<uint32_t> reader_runtime_args;
        reader_runtime_args.reserve(18 + num_cores_x + num_cores_y);
        reader_runtime_args = {
            head_size,
            per_risc0_out_q_heads,
            per_core_in_q_heads,
            remote_q_head_start_idx,
            q_x,
            q_y,
            q_base_addr,
            q_start_addr,
            0,
            read_kv_heads,
            per_core_out_kv_heads,
            per_core_in_kv_heads,
            remote_kv_head_start_idx,
            kv_x,
            kv_y,
            k_base_addr,
            k_start_addr,
            k_num_tiles,
            num_cores_x,
        };
        reader_runtime_args.insert(reader_runtime_args.end(), noc_x_coords.begin(), noc_x_coords.end());
        reader_runtime_args.insert(reader_runtime_args.end(), noc_y_coords.begin(), noc_y_coords.end());

        remote_q_read += per_risc0_out_q_heads;
        q_y = (remote_q_read / per_core_in_q_heads) / num_cores_x;
        q_x = (remote_q_read / per_core_in_q_heads) % num_cores_x;
        remote_q_head_start_idx = (remote_q_head_start_idx + per_risc0_out_q_heads) % per_core_in_q_heads;
        q_start_addr = q_base_addr + remote_q_head_start_idx * head_size;

        // Reader gets the args as built above (risc0 values); writer gets the same vector with the
        // risc1 q values and (for kv cores) the v addresses patched over slots 15/16.
        std::vector<uint32_t> writer_runtime_args = reader_runtime_args;

        writer_runtime_args[1] = per_risc1_out_q_heads;
        writer_runtime_args[3] = remote_q_head_start_idx;
        writer_runtime_args[4] = q_x;
        writer_runtime_args[5] = q_y;
        writer_runtime_args[7] = q_start_addr;
        writer_runtime_args[8] = per_risc0_out_q_heads * head_size;

        if (per_risc1_out_q_heads > 0) {
            remote_q_read += per_risc1_out_q_heads;
            q_y = (remote_q_read / per_core_in_q_heads) / num_cores_x;
            q_x = (remote_q_read / per_core_in_q_heads) % num_cores_x;
            remote_q_head_start_idx = (per_risc1_out_q_heads + remote_q_head_start_idx) % per_core_in_q_heads;
            q_start_addr = q_base_addr + remote_q_head_start_idx * head_size;
        }

        if (read_kv_heads) {
            writer_runtime_args[15] = v_base_addr;
            writer_runtime_args[16] = v_start_addr;
            remote_kv_read += per_core_out_kv_heads;
            kv_y = (remote_kv_read / per_core_in_kv_heads) / num_cores_x;
            kv_x = (remote_kv_read / per_core_in_kv_heads) % num_cores_x;
            remote_kv_head_start_idx = (remote_kv_head_start_idx + per_core_out_kv_heads) % per_core_in_kv_heads;
            k_start_addr = k_base_addr + remote_kv_head_start_idx * head_size;
            v_start_addr = v_base_addr + remote_kv_head_start_idx * head_size;
        }

        result.push_back({core, std::move(reader_runtime_args), std::move(writer_runtime_args)});
    }

    return result;
}

}  // namespace

ProgramDescriptor NlpCreateHeadsBoltzDeviceOperation::Sharded::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& input_tensor = tensor_args.input_tensor_q;
    auto& output = tensor_return_value;

    ProgramDescriptor desc;

    tt::DataFormat cb_data_format = tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    uint32_t single_tile_size = tt::tile_size(cb_data_format);

    auto q_shard_spec = std::get<0>(output).shard_spec().value();
    auto q_cores = q_shard_spec.grid;
    auto q_num_tiles = q_shard_spec.shape[0] * q_shard_spec.shape[1] / TILE_HW;

    uint32_t q_output_cb_index = CBIndex::c_16;
    desc.cbs.push_back(CBDescriptor{
        .total_size = q_num_tiles * single_tile_size,
        .core_ranges = q_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(q_output_cb_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
        .tensor = &std::get<0>(output).mesh_tensor(),
    });

    auto k_shard_spec = std::get<1>(output).shard_spec().value();
    auto k_cores = k_shard_spec.grid;
    auto k_num_tiles = k_shard_spec.shape[0] * k_shard_spec.shape[1] / TILE_HW;

    uint32_t k_output_cb_index = CBIndex::c_17;
    desc.cbs.push_back(CBDescriptor{
        .total_size = k_num_tiles * single_tile_size,
        .core_ranges = k_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(k_output_cb_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
        .tensor = &std::get<1>(output).mesh_tensor(),
    });

    auto v_shard_spec = std::get<2>(output).shard_spec().value();
    auto v_cores = v_shard_spec.grid;
    auto v_num_tiles = v_shard_spec.shape[0] * v_shard_spec.shape[1] / TILE_HW;

    uint32_t v_output_cb_index = CBIndex::c_18;
    desc.cbs.push_back(CBDescriptor{
        .total_size = v_num_tiles * single_tile_size,
        .core_ranges = v_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(v_output_cb_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
        .tensor = &std::get<2>(output).mesh_tensor(),
    });

    std::vector<uint32_t> reader_compile_time_args = {q_output_cb_index, k_output_cb_index};
    std::vector<uint32_t> writer_compile_time_args = {q_output_cb_index, v_output_cb_index};

    KernelDescriptor reader_desc;
    reader_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/transformer/nlp_create_qkv_heads_boltz/device/kernels/dataflow/"
        "reader_tm_tile_layout_nlp_create_qkv_heads_boltz_sharded.cpp";
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = q_cores;
    reader_desc.compile_time_args = std::move(reader_compile_time_args);
    reader_desc.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_desc;
    writer_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/transformer/nlp_create_qkv_heads_boltz/device/kernels/dataflow/"
        "reader_tm_tile_layout_nlp_create_qkv_heads_boltz_sharded.cpp";
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = q_cores;
    writer_desc.compile_time_args = std::move(writer_compile_time_args);
    writer_desc.config = WriterConfigDescriptor{};

    // Build the per-core reader/writer runtime args (including the address-derived q/k/v base and
    // per-core `base + head_offset` start slots) via the shared builder.  Those address slots cannot be
    // registered as BufferBindings (a binding can only express a bare base), so they are patched in
    // place on every cache hit by override_runtime_arguments(), which re-runs this same builder.
    auto per_core_args = build_sharded_core_args(operation_attributes, tensor_args, tensor_return_value);
    for (auto& e : per_core_args) {
        reader_desc.runtime_args.emplace_back(e.core, std::move(e.reader_args));
        writer_desc.runtime_args.emplace_back(e.core, std::move(e.writer_args));
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));

    return desc;
}

// This override runs on EVERY program-cache hit, so it patches the cached program in place instead of
// rebuilding the descriptor (a rebuild would pay the cache-MISS host cost — work split, kernel sources,
// TensorAccessorArgs, a fresh per-core arg vector for every core — on every hit).
//
// There is no custom compute_program_hash, so shapes/dtypes/layouts/memory configs and all
// operation_attributes are part of the cache key: buffer addresses are the ONLY per-dispatch state.
// This hook supersedes resolve_bindings, so every Buffer* runtime-arg slot AND every tensor-pinned
// CB address is ours to re-apply.
void NlpCreateHeadsBoltzDeviceOperation::Sharded::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The Sharded reader/writer bake raw q/k/v base addresses AND per-core `base + head_offset`
    // start addresses; re-run the shared builder so the patched values are, by construction,
    // identical to the baked ones.  The active core set is fixed by the (hashed) output shard
    // specs, so it never shifts across hits: every core the miss path emplaced args for is here.
    const auto per_core_args = build_sharded_core_args(operation_attributes, tensor_args, tensor_return_value);
    for (const auto& e : per_core_args) {
        auto& reader_args = tt::tt_metal::GetRuntimeArgs(program, kShardedReaderKernelIdx, e.core);
        reader_args[kQBaseAddrIdx] = e.reader_args[kQBaseAddrIdx];
        reader_args[kQStartAddrIdx] = e.reader_args[kQStartAddrIdx];
        reader_args[kKVBaseAddrIdx] = e.reader_args[kKVBaseAddrIdx];
        reader_args[kKVStartAddrIdx] = e.reader_args[kKVStartAddrIdx];

        auto& writer_args = tt::tt_metal::GetRuntimeArgs(program, kShardedWriterKernelIdx, e.core);
        writer_args[kQBaseAddrIdx] = e.writer_args[kQBaseAddrIdx];
        writer_args[kQStartAddrIdx] = e.writer_args[kQStartAddrIdx];
        writer_args[kKVBaseAddrIdx] = e.writer_args[kKVBaseAddrIdx];
        writer_args[kKVStartAddrIdx] = e.writer_args[kKVStartAddrIdx];
    }

    // The q/k/v output tensors ride on globally-allocated CBs, so their addresses live on the CBs
    // rather than in runtime args.  Missing one is a silent stale-address bug.  Positional mapping
    // into desc.cbs (push order q, k, v), the same one resolve_bindings uses.
    const auto cbs = program.circular_buffers();
    tt::tt_metal::UpdateDynamicCircularBufferAddress(
        program, cbs[0]->id(), std::get<0>(tensor_return_value).mesh_tensor());
    tt::tt_metal::UpdateDynamicCircularBufferAddress(
        program, cbs[1]->id(), std::get<1>(tensor_return_value).mesh_tensor());
    tt::tt_metal::UpdateDynamicCircularBufferAddress(
        program, cbs[2]->id(), std::get<2>(tensor_return_value).mesh_tensor());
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

// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <string>

#include "create_qkv_heads_program_factory.hpp"
#include "create_qkv_heads_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

using namespace tt::constants;
using namespace tt;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts CreateQKVHeadsProgramFactory::create_program_artifacts(
    const CreateQKVHeadsParams& operation_attributes,
    const CreateQKVHeadsInputs& tensor_args,
    CreateQKVHeadsResult& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName IN{"in"};
    const DFBSpecName OUT_Q{"out_q"};
    const DFBSpecName OUT_K{"out_k"};
    const DFBSpecName OUT_V{"out_v"};
    const DFBSpecName K_PRE_TRANSPOSE{"k_pre_transpose"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT_Q{"output_q"};
    const TensorParamName OUTPUT_K{"output_k"};
    const TensorParamName OUTPUT_V{"output_v"};

    const auto& input_tensor = tensor_args.input;
    auto& [output_q, output_k, output_v] = output;

    const uint32_t num_q_heads = operation_attributes.num_q_heads;
    const uint32_t num_kv_heads = operation_attributes.num_kv_heads;
    const uint32_t head_dim = operation_attributes.head_dim;
    const bool transpose_k = operation_attributes.transpose_k_heads;

    // Compute heads_per_group
    std::vector<uint32_t> heads_per_group = {num_q_heads / num_kv_heads, 1, 1};
    const uint32_t groups = num_kv_heads;

    // Validation
    TT_FATAL(head_dim % TILE_WIDTH == 0, "head dim {} needs to be a multiple of tile width {}", head_dim, TILE_WIDTH);
    TT_FATAL(heads_per_group.size() == 3, "heads_per_group size ({}) must equal 3", heads_per_group.size());

    const uint32_t total_heads_per_group =
        std::accumulate(heads_per_group.begin(), heads_per_group.end(), 0u);  // num q heads + 2 * num_kv_heads
    const uint32_t elements_per_group =
        head_dim * total_heads_per_group;  // head_dim * (num q heads + 2 * num kv heads)
    const uint32_t tiles_per_group =
        elements_per_group / TILE_WIDTH;  // head_dim % TILE_WIDTH == 0 so guaranteed to fit evenly

    const auto& input_shape = input_tensor.padded_shape();

    TT_FATAL(
        input_shape[3] % elements_per_group == 0,
        "flattened inner tensor dimension {} does not divide evenly into head dim {}, heads per group, and groups {}",
        input_shape[3],
        head_dim,
        groups);
    TT_FATAL(
        input_shape[2] % TILE_HEIGHT == 0,
        "Sequence length {} must divide evenly into Tiles of Tile Height {}",
        input_shape[2],
        TILE_HEIGHT);
    TT_FATAL(input_tensor.shard_spec().has_value() == true, "Unsharded input is invalid for create_qkv_heads");

    auto shard_spec = input_tensor.shard_spec().value();
    auto all_cores = shard_spec.grid;
    auto bbox = all_cores.bounding_box();
    ShardOrientation shard_orientation = shard_spec.orientation;
    bool rm = shard_orientation == ShardOrientation::ROW_MAJOR;
    // grid_size() is the rectangle's own width and height. end_coord + 1 counts from logical (0, 0)
    // and overstates a grid whose bounding box does not start there.
    const auto grid_extent = bbox.grid_size();
    uint32_t num_h_cores = rm ? grid_extent.y : grid_extent.x;
    uint32_t num_w_cores = rm ? grid_extent.x : grid_extent.y;

    TT_FATAL(
        input_shape[3] % (num_w_cores * TILE_WIDTH) == 0,
        "Flattened hidden dimensions of QKV {} must be a multiple of width cores {} times tile width {}",
        input_shape[3],
        num_w_cores,
        TILE_WIDTH);
    TT_FATAL(
        groups % num_w_cores == 0,
        "number of groups {} must be a multiple of the number of width cores {}",
        groups,
        num_w_cores);

    uint32_t groups_per_block = groups / num_w_cores;
    uint32_t M = input_shape[2] * input_shape[0];
    uint32_t K = input_shape[3];
    uint32_t Mt = M / TILE_HEIGHT;
    uint32_t Kt = K / TILE_WIDTH;
    uint32_t block_wt = Kt / num_w_cores;

    TT_FATAL(
        Mt % num_h_cores == 0,
        "Outer dimension of batch {} times sequence length {} must divide evenly across cores {}",
        input_shape[0],
        input_shape[2],
        num_h_cores);
    uint32_t block_ht = Mt / num_h_cores;
    TT_FATAL(
        input_shape[2] % (block_ht * TILE_HEIGHT) == 0,
        "Per core work load must be within a batch. The sequence length {} and elements in each height shard {} must "
        "divide evenly",
        input_shape[2],
        block_ht * TILE_HEIGHT);
    uint32_t per_core_tiles = block_ht * block_wt;

    const uint32_t l1_size = input_tensor.device()->l1_size_per_core();
    auto data_format = tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t single_tile_size = tile_size(data_format);
    TT_FATAL(
        l1_size >= 2 * per_core_tiles * single_tile_size,
        "Workload of Tiles {} at Tile Size {} (times 2 for output) exceeds L1 capacity {}",
        per_core_tiles,
        single_tile_size,
        l1_size);

    std::vector<uint32_t> num_tiles_per_group;
    num_tiles_per_group.reserve(3);
    for (uint32_t heads : heads_per_group) {
        num_tiles_per_group.push_back(heads * head_dim / TILE_WIDTH);
    }

    ProgramSpec spec;
    spec.name = "create_qkv_heads";

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT_Q, .spec = output_q.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT_K, .spec = output_k.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT_V, .spec = output_v.tensor_spec()});

    KernelSpec::CompileTimeArgs reader_compile_time_args = {

        {"q_heads_per_group", (std::uint32_t)heads_per_group[0]},  // q heads in group
        {"k_heads_per_group", (std::uint32_t)heads_per_group[1]},  // k heads in group
        {"v_heads_per_group", (std::uint32_t)heads_per_group[2]},  // v heads in group

        {"q_head_size_bytes", (std::uint32_t)head_dim / TILE_WIDTH * single_tile_size},  // size of a q head
        {"k_head_size_bytes", (std::uint32_t)head_dim / TILE_WIDTH * single_tile_size},  // size of a k head
        {"v_head_size_bytes", (std::uint32_t)head_dim / TILE_WIDTH * single_tile_size},  // size of a v head

        {"group_t_size_bytes",
         (std::uint32_t)tiles_per_group *
             single_tile_size},                 // group size, used to skip past group to the rest of the three tensors
        {"block_ht", (std::uint32_t)block_ht},  // how many tiles to read along sequence dimension
        {"groups_per_block", (std::uint32_t)groups_per_block},  // groups per shard (kv heads per core)

        {"q_num_tiles",
         (std::uint32_t)block_ht * num_tiles_per_group[0] * groups_per_block},  // number of pages in q output tensor
        {"k_num_tiles",
         (std::uint32_t)block_ht * num_tiles_per_group[1] * groups_per_block},  // number of pages in k output tensor
        {"v_num_tiles",
         (std::uint32_t)block_ht * num_tiles_per_group[2] * groups_per_block},  // number of pages in v output tensor

        {"q_size_per_group_t_bytes",
         (std::uint32_t)num_tiles_per_group[0] * single_tile_size},  // size of n*Q tiles in each group, in bytes
        {"k_size_per_group_t_bytes",
         (std::uint32_t)num_tiles_per_group[1] * single_tile_size},  // size of K tiles in each group, in bytes
        {"v_size_per_group_t_bytes",
         (std::uint32_t)num_tiles_per_group[2] * single_tile_size},  // size of V tiles in each group, in bytes
    };

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/create_qkv_heads/device/kernels/"
            "reader_create_qkv_heads_sharded.cpp",
        // Self-loops: the reader alone reads the input shard and fills the Q / V output shards in place.
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = IN,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = IN,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_Q,
                    .accessor_name = "out_q",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_Q,
                    .accessor_name = "out_q",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_V,
                    .accessor_name = "out_v",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_V,
                    .accessor_name = "out_v",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .compile_time_args = std::move(reader_compile_time_args),
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (transpose_k) {
        reader.compiler_options.defines.emplace("TRANSPOSE_K_HEADS", "1");
        reader.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = K_PRE_TRANSPOSE,
            .accessor_name = "k_pre_transpose",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    } else {
        reader.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OUT_K,
            .accessor_name = "out_k",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        reader.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OUT_K,
            .accessor_name = "out_k",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
    }
    spec.kernels.push_back(std::move(reader));

    WorkUnitSpec work_unit{
        .name = "create_qkv_heads",
        .kernels = {READER},
        .target_nodes = all_cores,
    };

    if (transpose_k) {
        KernelSpec::CompileTimeArgs compute_args = {
            {"num_tiles", (std::uint32_t)block_ht * num_tiles_per_group[1] * groups_per_block},  // number of K tiles
        };
        // For FLOAT32 input, enable fp32 dest accumulation so the JIT data-format selection
        // resolves the unpack-dst DFB to Tf32 (10-bit mantissa) instead of Float16_b (7-bit
        // mantissa). Mirrors the per-dtype promotion in eltwise unary/binary primitives.
        const bool fp32_dest_acc_en = input_tensor.dtype() == tt_metal::DataType::FLOAT32;
        ComputeHardwareConfig compute_hw{.enable_32_bit_dest = fp32_dest_acc_en};
        if (fp32_dest_acc_en) {
            // Float32 DFBs consumed with 32-bit Dest need an explicit mode; UnpackToSrc is the legacy default.
            compute_hw.unpack_modes.emplace(K_PRE_TRANSPOSE, UnpackMode::UnpackToSrc);
            compute_hw.unpack_modes.emplace(OUT_K, UnpackMode::UnpackToSrc);
        }
        KernelSpec compute{
            .unique_id = COMPUTE,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/transformer/split_query_key_value_and_split_heads/device/"
                "kernels/compute/transpose_wh_sharded_metal2.cpp",
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {
                    DFBBinding{
                        .dfb_spec_name = K_PRE_TRANSPOSE,
                        .accessor_name = "in",
                        .endpoint_type = DFBEndpointType::CONSUMER,
                    },
                    DFBBinding{
                        .dfb_spec_name = OUT_K,
                        .accessor_name = "out",
                        .endpoint_type = DFBEndpointType::PRODUCER,
                    },
                    DFBBinding{
                        .dfb_spec_name = OUT_K,
                        .accessor_name = "out",
                        .endpoint_type = DFBEndpointType::CONSUMER,
                    },
                },
            .compile_time_args = std::move(compute_args),
            .hw_config = compute_hw,
        };
        spec.kernels.push_back(std::move(compute));
        work_unit.kernels.push_back(COMPUTE);
    }
    spec.work_units.push_back(std::move(work_unit));

    uint32_t input_size = block_ht * block_wt * single_tile_size;
    uint32_t q_size = block_ht * num_tiles_per_group[0] * single_tile_size * groups_per_block;
    uint32_t k_size = block_ht * num_tiles_per_group[1] * single_tile_size * groups_per_block;
    uint32_t v_size = block_ht * num_tiles_per_group[2] * single_tile_size * groups_per_block;

    // qkv tensor
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN,
        .entry_size = single_tile_size,
        .num_entries = input_size / single_tile_size,
        .data_format_metadata = data_format,
        .borrowed_from = INPUT,
    });

    // q sharded
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_Q,
        .entry_size = single_tile_size,
        .num_entries = q_size / single_tile_size,
        .data_format_metadata = data_format,
        .borrowed_from = OUTPUT_Q,
    });
    // k sharded
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_K,
        .entry_size = single_tile_size,
        .num_entries = k_size / single_tile_size,
        .data_format_metadata = data_format,
        .borrowed_from = OUTPUT_K,
    });
    // v sharded
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_V,
        .entry_size = single_tile_size,
        .num_entries = v_size / single_tile_size,
        .data_format_metadata = data_format,
        .borrowed_from = OUTPUT_V,
    });

    if (transpose_k) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = K_PRE_TRANSPOSE,
            .entry_size = single_tile_size,
            .num_entries = k_size / single_tile_size,
            .data_format_metadata = data_format,
        });
    }

    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {OUTPUT_Q, output_q.mesh_tensor()},
        {OUTPUT_K, output_k.mesh_tensor()},
        {OUTPUT_V, output_v.mesh_tensor()},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim

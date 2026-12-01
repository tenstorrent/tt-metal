// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tilize_with_val_padding_multi_core_sharded_program_factory.hpp"

#include <cmath>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/device/factories/tilize_with_val_padding_factory_helper.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

ttnn::device_operation::ProgramArtifacts TilizeWithValPaddingMultiCoreShardedFactory::create_program_artifacts(
    const TilizeWithValPaddingParams& operation_attributes, const Tensor& input_tensor, Tensor& tensor_return_value) {
    const Tensor& a = input_tensor;
    const Tensor& output = tensor_return_value;
    auto pad_value = operation_attributes.pad_value;
    bool src_sharded = a.memory_config().is_sharded();
    bool out_sharded = output.memory_config().is_sharded();

    tt::DataFormat input_dfb_data_format = detail::get_dfb_data_format(a.dtype(), a.device()->arch());
    uint32_t input_single_tile_size = tt::tile_size(input_dfb_data_format);
    tt::DataFormat output_dfb_data_format = detail::get_dfb_data_format(output.dtype(), a.device()->arch());
    uint32_t output_single_tile_size = tt::tile_size(output_dfb_data_format);

    bool fp32_llk_acc = a.dtype() == DataType::FLOAT32 || a.dtype() == DataType::FP8_E4M3 ||
                        output.dtype() == DataType::FP8_E4M3 || output.dtype() == DataType::BFLOAT8_B;

    auto input_shard_spec = a.shard_spec().value();
    auto output_shard_spec = output.shard_spec().value();

    auto all_cores = output_shard_spec.grid;

    uint32_t num_batches = output.physical_volume() / (output.padded_shape()[-2] * output.padded_shape()[-1]);

    uint32_t num_input_rows = input_shard_spec.shape[0];
    uint32_t input_shard_width_bytes = input_shard_spec.shape[1] * a.element_size();
    uint32_t ntiles_per_core = output_shard_spec.shape[0] * output_shard_spec.shape[1] / TILE_HW;
    uint32_t ntiles_per_batch = ntiles_per_core / num_batches;
    uint32_t ntiles_per_block = output_shard_spec.shape[1] / TILE_WIDTH;
    uint32_t nblocks_per_core = output_shard_spec.shape[0] / TILE_HEIGHT;
    uint32_t num_padded_rows = output.padded_shape()[-2] - a.padded_shape()[-2];

    TT_FATAL(output.is_allocated(), "Output buffer should be allocated on device!");

    // ---------------------------------------------------------------------
    // Program-scope resource names (typed handles → generated dfb:: / tensor:: tokens)
    // ---------------------------------------------------------------------
    const DFBSpecName STAGE{"stage"};          // legacy src1 buffer c_0: row-major staging for tilize
    const ScratchpadSpecName PAD{"pad"};       // legacy src2 buffer c_2: one row of pad value
    const DFBSpecName OUT_SHARD{"out_shard"};  // legacy output buffer c_16: the output shard, borrowed
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    ProgramSpec spec;
    spec.name = "tilize_with_val_padding_multi_core_sharded";

    // ---------------------------------------------------------------------
    // Tensor parameters. INPUT backs the reader's LocalTensorAccessor over this core's borrowed input
    // shard (bound as a TensorBinding on the reader). OUTPUT backs the borrowed OUT_SHARD DFB, whose L1
    // address is resolved per enqueue from the TensorArgument (also what patches it on a program-cache
    // hit). Each is declared under the same condition that gated the legacy borrowed-buffer assignment.
    // ---------------------------------------------------------------------
    if (src_sharded) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = a.tensor_spec()});
    }
    if (out_sharded) {
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});
    }

    // ---------------------------------------------------------------------
    // DataflowBufferSpecs (replaces the legacy c_1 / c_0 / c_2 / c_16 buffer descriptors)
    // ---------------------------------------------------------------------
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = STAGE,
            .entry_size = input_single_tile_size,
            .num_entries = ntiles_per_batch * 2,
            .data_format_metadata = input_dfb_data_format,
        },
        // Sharded output DFB — built on the output buffer's borrowed memory.
        DataflowBufferSpec{
            .unique_id = OUT_SHARD,
            .entry_size = output_single_tile_size,
            .num_entries = ntiles_per_core,
            .data_format_metadata = output_dfb_data_format,
            .borrowed_from = out_sharded ? std::optional<TensorParamName>{OUTPUT} : std::nullopt,
        },
    };

    // PAD is reader-private scratch (one row of the pad value), not a FIFO -- a Scratchpad rather than
    // a (Gen2-unsupported) DM self-loop DFB.
    spec.scratchpads.push_back(ScratchpadSpec{
        .unique_id = PAD,
        .size_per_node = input_shard_width_bytes,
    });

    /** reader
     */
    // The input shard is read directly via a LocalTensorAccessor (INPUT TensorBinding, accessor "in0"):
    // the reader takes its L1 base address and NOC-reads its own core, so there is no input DFB. PAD is
    // reader-private scratch (a Scratchpad). STAGE is a normal 1P+1C FIFO into the compute kernel.
    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/tilize_with_val_padding/device/kernels/dataflow/"
                  "reader_unary_pad_height_width_sharded.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = STAGE,
            .accessor_name = "in1",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = PAD,
            .accessor_name = "pad",
        }},
        .tensor_bindings = {TensorBinding{
            .tensor_parameter_name = INPUT,
            .accessor_name = "in0",
        }},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"input_width_bytes",
                  "input_block_size",
                  "num_padded_tiles_per_batch",
                  "num_padded_rows",
                  "num_batches",
                  "packed_pad_value"}},
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    });

    /** writer
     */
    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/"
                  "writer_unary_sharded_metal2.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_SHARD,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .runtime_arg_schema = {.runtime_arg_names = {"num_units"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    });

    /** compute
     */
    // Legacy ComputeConfigDescriptor set only fp32_dest_acc_en and unpack_to_dest_mode; every other
    // field stayed at its default, which ComputeHardwareConfig's defaults reproduce exactly. The legacy
    // unpack_to_dest_mode vector was Default everywhere except v[c_0] = UnpackToDestFp32 when
    // fp32_llk_acc — c_0 is this factory's staging buffer, i.e. the tilize input DFB (Default ==
    // UnpackToSrc is expressed by omitting the entry).
    ComputeHardwareConfig compute_gen1{.enable_32_bit_dest = fp32_llk_acc};
    if (fp32_llk_acc) {
        compute_gen1.unpack_modes = ComputeHardwareConfig::ComputeUnpackModes{{STAGE, UnpackMode::UnpackToDest}};
    }
    // Quasar gets only the common fields set above; WH/BH use compute_gen1 as is.
    ComputeHardwareConfig compute_hw = compute_gen1;
    if (a.device()->arch() == tt::ARCH::QUASAR) {
        ComputeHardwareConfig compute_gen2;
        compute_gen2.enable_32_bit_dest = compute_gen1.enable_32_bit_dest;
        compute_gen2.unpack_modes = compute_gen1.unpack_modes;  // TODO(#52269): copied from WH/BH
        if (ttnn::operations::data_movement::quasar_tilize_needs_32_bit_dest(a.dtype(), output.dtype())) {
            compute_gen2.enable_32_bit_dest = true;
        }
        // Quasar unpacks Int32 only into DEST.
        if (a.dtype() == DataType::INT32) {
            compute_gen2.unpack_modes.insert({STAGE, UnpackMode::UnpackToDest});
        }
        compute_hw = compute_gen2;
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/kernel/compute/tilize_metal2.cpp",
        // O3 explicitly: the legacy ComputeConfigDescriptor set no opt_level and so resolved to O3,
        // but Metal 2.0's type-agnostic CompilerOptions defaults to O2. Leaving it unset would drop
        // a level on this kernel's compile and link.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = STAGE,
                 .accessor_name = "in",
                 .endpoint_type = DFBEndpointType::CONSUMER,
             },
             DFBBinding{
                 .dfb_spec_name = OUT_SHARD,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
             }},
        .compile_time_args = {{"per_core_block_tile_cnt", static_cast<uint32_t>(ntiles_per_block)}},
        .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt"}},
        .hw_config = compute_hw,
    });

    spec.work_units.push_back(
        WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores});

    uint32_t packed_pad_value = detail::get_packed_value(a, pad_value);

    // Sharded readers/writers: the DFBs themselves carry the buffer bindings, so no buffer address is
    // needed in runtime args.
    ProgramRunArgs run_args;
    KernelRunArgs reader_ra{.kernel = READER};
    KernelRunArgs writer_ra{.kernel = WRITER};
    KernelRunArgs compute_ra{.kernel = COMPUTE};
    for (const auto& core : corerange_to_cores(all_cores)) {
        AddRuntimeArgsForNode(
            compute_ra.runtime_arg_values, core, {{"per_core_block_cnt", static_cast<uint32_t>(nblocks_per_core)}});
        AddRuntimeArgsForNode(
            reader_ra.runtime_arg_values,
            core,
            {{"input_width_bytes", input_shard_width_bytes},
             {"input_block_size", (num_input_rows / num_batches) * input_shard_width_bytes},
             {"num_padded_tiles_per_batch", ntiles_per_batch},
             {"num_padded_rows", num_padded_rows},
             {"num_batches", num_batches},
             {"packed_pad_value", packed_pad_value}});
        AddRuntimeArgsForNode(writer_ra.runtime_arg_values, core, {{"num_units", ntiles_per_core}});
    }

    run_args.kernel_run_args.push_back(std::move(reader_ra));
    run_args.kernel_run_args.push_back(std::move(writer_ra));
    run_args.kernel_run_args.push_back(std::move(compute_ra));

    if (src_sharded) {
        run_args.tensor_args.emplace(INPUT, TensorArgument{a.mesh_tensor()});
    }
    if (out_sharded) {
        run_args.tensor_args.emplace(OUTPUT, TensorArgument{output.mesh_tensor()});
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim

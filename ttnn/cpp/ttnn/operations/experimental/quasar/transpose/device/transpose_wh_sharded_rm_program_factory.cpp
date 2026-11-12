// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "transpose_wh_sharded_rm_program_factory.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include <vector>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim::qsr {

ttnn::device_operation::ProgramArtifacts TransposeWHShardedRMProgramFactory::create_program_artifacts(
    const TransposeParams& /*operation_attributes*/, const TransposeInputs& tensor_args, Tensor& output_tensor) {
    // Metal 2.0 named resource handles (locals to avoid unity-build name collisions).
    const DFBSpecName CB_IN{"cb_in"};                // legacy c_24: reader -> compute tile staging
    const DFBSpecName CB_TILIZE{"cb_tilize"};        // legacy c_25: tilize self-loop intermediate
    const DFBSpecName CB_OUT_STAGE{"cb_out_stage"};  // legacy c_27: compute -> writer staging
    const DFBSpecName CB_OUT0{"cb_out0"};            // legacy c_16: output shard (borrowed)

    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName OUTPUT_TENSOR{"output"};

    const KernelSpecName READER_KERNEL{"reader"};
    const KernelSpecName WRITER_KERNEL{"writer"};
    const KernelSpecName COMPUTE_KERNEL{"compute"};

    const auto& input_tensor = tensor_args.input;

    TT_ASSERT(input_tensor.storage_type() == StorageType::DEVICE, "Operand to transpose_wh needs to be on device!");
    TT_ASSERT(input_tensor.is_allocated(), "Operand to transpose_wh needs to be allocated in a buffer on device!");

    const tt::DataFormat src0_cb_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const uint32_t src0_single_tile_size = tt::tile_size(src0_cb_data_format);
    const tt::DataFormat dst_cb_data_format = datatype_to_dataformat_converter(output_tensor.dtype());
    const uint32_t dst_single_tile_size = tt::tile_size(dst_cb_data_format);

    const uint32_t W = input_tensor.logical_shape()[3], H = input_tensor.logical_shape()[2];
    const uint32_t stick_size_bytes = W * input_tensor.element_size();
    const uint32_t ht = (H + TILE_HEIGHT - 1) / TILE_HEIGHT;
    const uint32_t wt = (W + TILE_WIDTH - 1) / TILE_WIDTH;

    // Output page geometry + per-row pack page counts (verbatim from legacy). pack_num_pages and
    // pack_num_pages_last_row were dead in the SHARDED compute kernel and are not forwarded.
    uint32_t output_page_size, pack_num_pages_last_col, pack_num_pages_last_row_col;
    if ((W % TILE_WIDTH) != 0 and (H % TILE_HEIGHT) != 0) {
        output_page_size = (W % TILE_WIDTH) * (H % TILE_HEIGHT) * output_tensor.element_size();
        auto output_page_size_last_col = TILE_WIDTH * (H % TILE_HEIGHT) * output_tensor.element_size();
        pack_num_pages_last_col = dst_single_tile_size / output_page_size_last_col;
        pack_num_pages_last_row_col = 1;
    } else if ((W % TILE_WIDTH) != 0 and (H % TILE_HEIGHT) == 0) {
        output_page_size = (W % TILE_WIDTH) * (TILE_HEIGHT)*output_tensor.element_size();
        pack_num_pages_last_col = dst_single_tile_size / output_page_size;
        pack_num_pages_last_row_col = 1;
    } else if ((W % TILE_WIDTH) == 0 and (H % TILE_HEIGHT) != 0) {
        output_page_size = (TILE_WIDTH) * (H % TILE_HEIGHT) * output_tensor.element_size();
        pack_num_pages_last_col = 1;
        pack_num_pages_last_row_col = 1;
    } else {
        output_page_size = dst_single_tile_size;
        pack_num_pages_last_col = 1;
        pack_num_pages_last_row_col = 1;
    }

    const auto shard_spec = input_tensor.shard_spec().value();
    const uint32_t shard_height = shard_spec.shape[0];
    const uint32_t num_hw_blocks_per_core = shard_height / H;

    const bool fp32_dest_acc_en = src0_cb_data_format == tt::DataFormat::Float32;
    const auto& all_cores = shard_spec.grid;

    // The narrow-row pack_untilize packs H % 32 datums per output row straight into the output shard. It
    // reads one face per row, so it is used only for a single tile column at most one face wide, with rows
    // that fill the output shard's row pitch and whole 32-row tile columns. Every other shape packs full
    // tile rows into the staging DFB, and the writer copies the H datums of each row into the shard at its
    // row pitch. Quasar has no narrow-row pack, so it always stages: compute packs whole tiles and the
    // writer copies each output row out of the padded tile rows.
    const bool is_quasar = input_tensor.device()->arch() == tt::ARCH::QUASAR;
    const uint32_t output_row_bytes = H * output_tensor.element_size();
    const uint32_t output_row_pitch = tt::align(output_row_bytes, tt::tt_metal::hal::get_l1_alignment());
    const uint32_t h_remainder = H % TILE_HEIGHT;
    const bool use_narrow_row = !is_quasar && h_remainder != 0 && ht == 1 && h_remainder <= FACE_WIDTH &&
                                output_row_bytes == output_row_pitch && W % TILE_WIDTH == 0;
    const bool use_out_staging = is_quasar || ht > 8 || W % TILE_WIDTH != 0 || (h_remainder != 0 && !use_narrow_row);

    // Reader/writer geometry (CTAs), verbatim from legacy.
    const uint32_t H_per_tile = H > TILE_HEIGHT ? TILE_HEIGHT : H % TILE_HEIGHT;
    const uint32_t H_per_tile_last = H % TILE_HEIGHT == 0 ? TILE_HEIGHT : H % TILE_HEIGHT;
    const uint32_t W_per_tile = W > TILE_WIDTH ? TILE_WIDTH : W % TILE_WIDTH;
    const uint32_t W_per_tile_last = W % TILE_WIDTH == 0 ? TILE_WIDTH : W % TILE_WIDTH;
    const uint32_t last_output_row_num_datums = H % TILE_HEIGHT == 0 ? TILE_HEIGHT : H % TILE_HEIGHT;

    log_debug(tt::LogOp, "transpose_wh_sharded_rm");
    log_debug(tt::LogOp, "ht: {}, wt: {}, num_hw_blocks_per_core: {}", ht, wt, num_hw_blocks_per_core);
    log_debug(tt::LogOp, "output_page_size: {}", output_page_size);

    // ------------------------------------------------------------------------
    // DataflowBufferSpecs. cb_in0 / cb_out0 are borrowed-memory DFBs aliasing the input/output shard
    // buffers (legacy CBDescriptor::buffer); cb_in / cb_tilize are program-scope L1 intermediates;
    // cb_out_stage exists only on the staging path (compute -> writer).
    // ------------------------------------------------------------------------
    std::vector<DataflowBufferSpec> dfbs;
    dfbs.reserve(3);
    // cb_in0 is gone: the reader reads the resident input shard via tensor::input (local TensorAccessor),
    // not a borrowed self-loop fake-CB.
    dfbs.push_back(DataflowBufferSpec{
        .unique_id = CB_IN,
        .entry_size = src0_single_tile_size,
        .num_entries = wt * 2,  // double buffer
        .data_format_metadata = src0_cb_data_format,
    });
    dfbs.push_back(DataflowBufferSpec{
        .unique_id = CB_TILIZE,
        .entry_size = src0_single_tile_size,
        .num_entries = ht * wt,
        .data_format_metadata = src0_cb_data_format,
    });
    if (!use_out_staging) {
        // No staging: compute writes the output shard in place via a borrowed INTRA self-loop DFB.
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = CB_OUT0,
            .entry_size = output_page_size,
            .num_entries = (stick_size_bytes * shard_height) / output_page_size,
            .data_format_metadata = dst_cb_data_format,
            .borrowed_from = OUTPUT_TENSOR,
        });
    } else {
        // Staging: compute drains to a staging DFB; the writer scatters it to the output shard, which it
        // reaches via tensor::output (local TensorAccessor), not a borrowed self-loop fake-CB.
        dfbs.push_back(DataflowBufferSpec{
            .unique_id = CB_OUT_STAGE,
            .entry_size = dst_single_tile_size,
            .num_entries = ht * 2,  // double buffer
            .data_format_metadata = dst_cb_data_format,
        });
    }

    // ------------------------------------------------------------------------
    // Tensor parameters. Each is used only as a DFB borrowed_from backing store (no kernel-side
    // TensorAccessor on the sharded path), which the framework counts as a legitimate use.
    // ------------------------------------------------------------------------
    TensorParameter input_param{.unique_id = INPUT_TENSOR, .spec = input_tensor.tensor_spec()};
    TensorParameter output_param{.unique_id = OUTPUT_TENSOR, .spec = output_tensor.tensor_spec()};

    // ------------------------------------------------------------------------
    // Kernels. reader gathers rows from the borrowed input shard (cb_in0, read by address) into the
    // tile-staging cb_in; compute tilizes + transposes + pack-untilizes into cb_out (mapped to the
    // borrowed output shard, or to cb_out_stage when staging); the staging writer drains cb_out_stage
    // into the borrowed output shard (cb_out0, written by address).
    // ------------------------------------------------------------------------
    KernelSpec reader_spec{
        .unique_id = READER_KERNEL,
        .source =
            std::filesystem::path{"ttnn/cpp/ttnn/operations/experimental/quasar/transpose/device/kernels/dataflow/"
                                  "reader_unary_transpose_wh_sharded_rm.cpp"},
        // Input shard read via tensor::input (local TensorAccessor); cb_dst is the tile-staging output.
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = CB_IN, .accessor_name = "cb_dst", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "input"}},
        .compile_time_args =
            {{"num_hw_blocks_per_core", num_hw_blocks_per_core},
             {"Ht", ht},
             {"H_per_tile", H_per_tile},
             {"H_per_tile_last", H_per_tile_last},
             {"Wt", wt},
             {"W_size_bytes", stick_size_bytes},
             {"l1_write_offset_bytes", wt * input_tensor.element_size() * TILE_WIDTH}},
        // QSR: CB_IN (cb_dst) uses normal DFB implicit sync. The reader now fills it with a plain CPU
        // local copy (no NOC read into the producer DFB), so there is no sim auto-post double-count to
        // work around, and CB_IN is a real reader->compute handshake (reserve_back/push_back vs the
        // compute's wait_front/pop_front) that needs the credits. (The earlier disable_implicit_sync_for
        // was a workaround for the self/loopback NOC-read auto-post bug, removed with that read.)
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    ttnn::ComputeKernelConfig compute_cfg{
        .math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false, .fp32_dest_acc_en = fp32_dest_acc_en};
    ComputeHardwareConfig compute_hw = ttnn::to_compute_hardware_config(compute_cfg);
    if (src0_cb_data_format == tt::DataFormat::Float32) {
        // Keep both the tilize input (cb_in) and its output (cb_tilize, which feeds the transpose)
        // in full Float32 on the unpack-to-dest path; otherwise the unpacker falls back to tf32.
        compute_hw.unpack_modes.emplace(CB_IN, tt::tt_metal::UnpackMode::UnpackToDest);
        compute_hw.unpack_modes.emplace(CB_TILIZE, tt::tt_metal::UnpackMode::UnpackToDest);
    }

    // Output binding: no staging -> compute self-loops the borrowed output shard directly; staging -> compute
    // is PRODUCER-only of the staging DFB (the compute kernel's producer-side wait_front does not make
    // it a consumer; the writer is the real consumer).
    std::vector<DFBBinding> compute_bindings = {
        DFBBinding{.dfb_spec_name = CB_IN, .accessor_name = "cb_in", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = CB_TILIZE, .accessor_name = "cb_tilize", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = CB_TILIZE, .accessor_name = "cb_tilize", .endpoint_type = DFBEndpointType::CONSUMER}};
    if (use_out_staging) {
        compute_bindings.push_back(DFBBinding{
            .dfb_spec_name = CB_OUT_STAGE, .accessor_name = "cb_out", .endpoint_type = DFBEndpointType::PRODUCER});
    } else {
        compute_bindings.push_back(DFBBinding{
            .dfb_spec_name = CB_OUT0, .accessor_name = "cb_out", .endpoint_type = DFBEndpointType::PRODUCER});
        compute_bindings.push_back(DFBBinding{
            .dfb_spec_name = CB_OUT0, .accessor_name = "cb_out", .endpoint_type = DFBEndpointType::CONSUMER});
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE_KERNEL,
        .source = std::filesystem::path{"ttnn/cpp/ttnn/operations/experimental/quasar/transpose/device/kernels/compute/"
                                        "transpose_wh_rm_sharded.cpp"},
        .dfb_bindings = std::move(compute_bindings),
        .compile_time_args =
            {{"Ht", ht},
             {"Wt", wt},
             {"HtWt", ht * wt},
             {"num_hw_blocks_per_core", num_hw_blocks_per_core},
             {"last_output_row_num_datums", last_output_row_num_datums},
             {"use_narrow_row", static_cast<uint32_t>(use_narrow_row)},
             {"pack_num_pages_last_col", pack_num_pages_last_col},
             {"pack_num_pages_last_row_col", pack_num_pages_last_row_col},
             // No staging: compute holds both ends of the output shard DFB and must pop what it pushes.
             {"out_is_self_loop", static_cast<uint32_t>(!use_out_staging)}},
        .hw_config = compute_hw,
    };

    std::vector<KernelSpec> kernels;
    kernels.reserve(3);
    std::vector<KernelSpecName> wu_kernels;
    wu_kernels.reserve(3);
    kernels.push_back(std::move(reader_spec));
    kernels.push_back(std::move(compute_spec));
    wu_kernels.push_back(READER_KERNEL);
    wu_kernels.push_back(COMPUTE_KERNEL);

    if (use_out_staging) {
        KernelSpec writer_spec{
            .unique_id = WRITER_KERNEL,
            .source =
                std::filesystem::path{"ttnn/cpp/ttnn/operations/experimental/quasar/transpose/device/kernels/dataflow/"
                                      "writer_unary_transpose_wh_sharded_rm.cpp"},
            // cb_out_stage: real consumer of the compute staging output. The output shard is reached via
            // tensor::output (local TensorAccessor), not a borrowed self-loop fake-CB.
            .dfb_bindings = {DFBBinding{
                .dfb_spec_name = CB_OUT_STAGE, .accessor_name = "cb_src", .endpoint_type = DFBEndpointType::CONSUMER}},
            .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "output"}},
            .compile_time_args =
                {{"num_hw_blocks_per_core", num_hw_blocks_per_core},
                 {"Ht", ht},
                 {"Wt", wt},
                 {"W_per_tile", W_per_tile},
                 {"W_per_tile_last", W_per_tile_last},
                 {"H_size_bytes", output_row_bytes},
                 {"output_row_pitch_bytes", output_row_pitch},
                 {"l1_read_offset_bytes", ht * output_tensor.element_size() * TILE_HEIGHT}},
            .hw_config = ttnn::create_writer_datamovement_config(),
        };
        kernels.push_back(std::move(writer_spec));
        wu_kernels.push_back(WRITER_KERNEL);
    }

    WorkUnitSpec wu{
        .name = "transpose_wh_sharded_rm",
        .kernels = std::move(wu_kernels),
        .target_nodes = all_cores,
    };

    ProgramSpec spec{
        .name = "transpose_wh_sharded_rm",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dfbs),
        .tensor_parameters = {input_param, output_param},
        .work_units = {wu},
    };

    // Sharded RM kernels carry no runtime args and no kernel-side TensorAccessor, so no
    // kernel_run_args entries are needed — only the two borrowed tensors flow through tensor_args.
    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT_TENSOR, TensorArgument{std::cref(input_tensor.mesh_tensor())}},
        {OUTPUT_TENSOR, TensorArgument{std::cref(output_tensor.mesh_tensor())}}};

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim::qsr

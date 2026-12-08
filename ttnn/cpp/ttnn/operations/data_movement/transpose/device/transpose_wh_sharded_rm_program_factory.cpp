// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "transpose_wh_sharded_rm_program_factory.hpp"

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>

#include <algorithm>

using namespace tt::constants;
using namespace tt::tt_metal;
using namespace tt::tt_metal::experimental;

namespace ttnn::prim {

namespace {

// Nested so the names cannot collide with the sibling factories' in the unity build (this op's
// factories share one translation unit).
namespace wh_sharded_rm {
const DFBSpecName OUT{"out"};
const DFBSpecName IN{"in"};
const DFBSpecName TILIZE{"tilize"};
const DFBSpecName OUT_STAGING{"out_staging"};
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
}  // namespace wh_sharded_rm

}  // namespace

// The narrow-row pack_untilize packs H % 32 datums per output row straight into the output shard. It reads one
// face per row, so it is used only for a single tile column at most one face wide, with rows that fill the
// output shard's row pitch and whole 32-row tile columns. Every other shape that isn't tile-aligned, and every
// block taller than 8 tiles, packs full tile rows into a staging buffer, and the writer copies the H datums of
// each row into the shard at its row pitch. Quasar has no narrow-row pack, so it always stages and the writer
// drops each row's padding.
// Blocks taller than this many tiles always pack through the staging buffer, as on main. #12278 set the limit as a
// temporary fix until pack_untilize is fully fixed; before it, such blocks couldn't pack_untilize at all, because
// their tiles didn't fit in DEST.
constexpr uint32_t MAX_UNSTAGED_HT = 8;

TransposeWHShardedRMProgramFactory::OutputPath TransposeWHShardedRMProgramFactory::select_output_path(
    const Tensor& input_tensor, uint32_t output_element_size) {
    const uint32_t W = input_tensor.logical_shape()[3], H = input_tensor.logical_shape()[2];
    const uint32_t ht = (H + TILE_HEIGHT - 1) / TILE_HEIGHT;
    const bool is_quasar = input_tensor.device()->arch() == tt::ARCH::QUASAR;
    const uint32_t output_row_bytes = H * output_element_size;
    // This also runs before the output exists (transpose's L1 preflight), so it takes the output's L1 page
    // alignment from the allocator: the alignment Buffer::aligned_page_size rounds an L1 page to.
    const uint32_t l1_page_alignment = input_tensor.device()->allocator()->get_alignment(BufferType::L1);
    const uint32_t h_remainder = H % TILE_HEIGHT;
    const bool use_narrow_row = !is_quasar && h_remainder != 0 && ht == 1 && h_remainder <= FACE_WIDTH &&
                                output_row_bytes == tt::align(output_row_bytes, l1_page_alignment) &&
                                W % TILE_WIDTH == 0;
    const bool use_out_staging = is_quasar || ht > MAX_UNSTAGED_HT || W % TILE_WIDTH != 0 || (h_remainder != 0 && !use_narrow_row);
    return {.use_narrow_row = use_narrow_row, .use_out_staging = use_out_staging};
}

ttnn::device_operation::ProgramArtifacts TransposeWHShardedRMProgramFactory::create_program_artifacts(
    const TransposeParams& /*operation_attributes*/, const TransposeInputs& tensor_args, Tensor& output_tensor) {
    using namespace wh_sharded_rm;

    const auto& input_tensor = tensor_args.input;
    const auto& input = input_tensor.mesh_tensor();
    const auto& output = output_tensor.mesh_tensor();

    TT_ASSERT(input_tensor.storage_type() == StorageType::DEVICE, "Operand to transpose_wh needs to be on device!");
    TT_ASSERT(input_tensor.is_allocated(), "Operand to transpose_wh needs to be allocated in a buffer on device!");

    const tt::ARCH arch = input_tensor.device()->arch();
    tt::DataFormat src0_dfb_data_format =
        ttnn::operations::data_movement::bit_exact_compute_format(cb_dataformat_for(input_tensor.dtype()), arch);
    uint32_t src0_single_tile_size = tt::tile_size(src0_dfb_data_format);
    tt::DataFormat dst_dfb_data_format =
        ttnn::operations::data_movement::bit_exact_compute_format(cb_dataformat_for(output_tensor.dtype()), arch);
    uint32_t dst_single_tile_size = tt::tile_size(dst_dfb_data_format);

    uint32_t W = input_tensor.logical_shape()[3], H = input_tensor.logical_shape()[2];
    uint32_t stick_size_bytes = W * input_tensor.element_size();
    uint32_t ht = (H + TILE_HEIGHT - 1) / TILE_HEIGHT;
    uint32_t wt = (W + TILE_WIDTH - 1) / TILE_WIDTH;

    uint32_t output_page_size, pack_num_pages, pack_num_pages_last_col, pack_num_pages_last_row,
        pack_num_pages_last_row_col;
    if ((W % TILE_WIDTH) != 0 and (H % TILE_HEIGHT) != 0) {
        output_page_size = (W % TILE_WIDTH) * (H % TILE_HEIGHT) * output_tensor.element_size();
        pack_num_pages = dst_single_tile_size / output_page_size;
        auto output_page_size_last_col = TILE_WIDTH * (H % TILE_HEIGHT) * output_tensor.element_size();
        pack_num_pages_last_col = dst_single_tile_size / output_page_size_last_col;
        auto output_page_size_last_row = TILE_HEIGHT * (W % TILE_WIDTH) * output_tensor.element_size();
        pack_num_pages_last_row = dst_single_tile_size / output_page_size_last_row;
        pack_num_pages_last_row_col = 1;
    } else if ((W % TILE_WIDTH) != 0 and (H % TILE_HEIGHT) == 0) {
        output_page_size = (W % TILE_WIDTH) * (TILE_HEIGHT)*output_tensor.element_size();
        pack_num_pages = dst_single_tile_size / output_page_size;
        pack_num_pages_last_col = pack_num_pages;
        pack_num_pages_last_row = 1;
        pack_num_pages_last_row_col = 1;
    } else if ((W % TILE_WIDTH) == 0 and (H % TILE_HEIGHT) != 0) {
        output_page_size = (TILE_WIDTH) * (H % TILE_HEIGHT) * output_tensor.element_size();
        pack_num_pages = dst_single_tile_size / output_page_size;
        pack_num_pages_last_col = 1;
        pack_num_pages_last_row = pack_num_pages;
        pack_num_pages_last_row_col = 1;
    } else {
        output_page_size = dst_single_tile_size;
        pack_num_pages = 1;
        pack_num_pages_last_col = 1;
        pack_num_pages_last_row = 1;
        pack_num_pages_last_row_col = 1;
    }

    log_debug(tt::LogOp, "output_page_size: {}", output_page_size);
    log_debug(tt::LogOp, "pack_num_pages: {}", pack_num_pages);
    log_debug(tt::LogOp, "pack_num_pages_last_col: {}", pack_num_pages_last_col);
    log_debug(tt::LogOp, "pack_num_pages_last_row: {}", pack_num_pages_last_row);
    log_debug(tt::LogOp, "pack_num_pages_last_row_col: {}", pack_num_pages_last_row_col);

    auto shard_spec = input_tensor.shard_spec().value();
    uint32_t shard_height = shard_spec.shape[0];
    uint32_t num_hw_blocks_per_core = shard_height / H;

    log_debug(tt::LogOp, "shard_height: {}", shard_height);
    log_debug(tt::LogOp, "dst_single_tile_size: {}", dst_single_tile_size);

    // 8-bit ints go through 32-bit Dest; UnpackToDest below stays 32-bit-only.
    bool fp32_dest_acc_en = ttnn::operations::data_movement::requires_32bit_dest(src0_dfb_data_format);

    auto& all_cores = shard_spec.grid;
    [[maybe_unused]] uint32_t num_cores = shard_spec.num_cores();

    log_debug(tt::LogOp, "all_cores: {}", all_cores);
    log_debug(tt::LogOp, "num_cores: {}", num_cores);

    // See select_output_path. The compute and writer kernels select the staging path on the OUT_STAGING define,
    // which is emitted exactly when the staging buffer is bound.
    const OutputPath output_path = select_output_path(input_tensor, output_tensor.element_size());
    const bool use_narrow_row = output_path.use_narrow_row;
    const bool use_out_staging = output_path.use_out_staging;
    const uint32_t output_row_bytes = H * output_tensor.element_size();
    const uint32_t output_row_pitch = static_cast<uint32_t>(output_tensor.mesh_buffer().aligned_page_size());
    TT_FATAL(
        !use_narrow_row || output_row_pitch == output_row_bytes,
        "transpose_wh sharded RM: narrow-row pack needs output rows of {} B to be dense, but the output pitch is {} B",
        output_row_bytes,
        output_row_pitch);

    ProgramSpec spec{.name = "transpose_wh_sharded_rm"};

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()});

    // The data-movement kernels reach the resident shards through their tensor accessors: Quasar
    // rejects a buffer that one data-movement kernel both produces and consumes.
    // out: without staging, compute packs straight into the output shard, so it is built on the
    // tensor's own sharded L1 memory; override_runtime_arguments re-points it on a cache hit. It is
    // paged by output_page_size over the whole shard, so the shard must be a whole number of pages
    // (the legacy circular buffer configuration enforced the same divisibility).
    if (!use_out_staging) {
        const uint32_t output_total_bytes = stick_size_bytes * shard_height;
        TT_FATAL(
            output_total_bytes % output_page_size == 0,
            "transpose_wh sharded RM: output shard size {} B must be divisible by output page size {} B",
            output_total_bytes,
            output_page_size);
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = OUT,
            .entry_size = output_page_size,
            .num_entries = output_total_bytes / output_page_size,
            .data_format_metadata = dst_dfb_data_format,
            .borrowed_from = OUTPUT,
        });
    }

    // in (double-buffered intermediate): reader-filled sticks the compute kernel tilizes.
    uint32_t num_in_tiles = wt * 2;  // double buffer
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN,
        .entry_size = src0_single_tile_size,
        .num_entries = num_in_tiles,
        .data_format_metadata = src0_dfb_data_format,
    });

    // tilize intermediate: the compute kernel both fills it (tilize) and drains it (transpose), so
    // it is self-looped onto that one kernel.
    uint32_t num_im_tiles = ht * wt;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = TILIZE,
        .entry_size = src0_single_tile_size,
        .num_entries = num_im_tiles,
        .data_format_metadata = src0_dfb_data_format,
    });

    // Output staging buffer (only on the staging path, which Quasar always takes): compute packs each
    // transposed column here and the writer copies it into the output shard. The legacy factory also
    // allocated an "untilize" intermediate (c_26) on this path that no kernel referenced; it is not
    // re-created here.
    if (use_out_staging) {
        uint32_t num_out_tiles = ht * 2;  // double buffer
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = OUT_STAGING,
            .entry_size = dst_single_tile_size,
            .num_entries = num_out_tiles,
            .data_format_metadata = dst_dfb_data_format,
        });
    }

    KernelSpec::CompilerOptions::Defines out_staging_defines;
    if (use_out_staging) {
        out_staging_defines.insert({"OUT_STAGING", "1"});
    }

    // ---- reader ----
    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/transpose/device/kernels/dataflow/"
                  "reader_unary_transpose_wh_sharded_rm.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"num_hw_blocks_per_core", num_hw_blocks_per_core},
             {"Ht", ht},
             {"H_per_tile", H > TILE_HEIGHT ? TILE_HEIGHT : H % TILE_HEIGHT},
             {"H_per_tile_last", H % TILE_HEIGHT == 0 ? TILE_HEIGHT : H % TILE_HEIGHT},
             {"Wt", wt},
             {"W_size_bytes", stick_size_bytes},
             {"l1_write_offset_bytes", wt * input_tensor.element_size() * TILE_WIDTH}},
        .hw_config = create_reader_datamovement_config(),
    });

    // ---- writer ----
    // The writer drains the staging buffer into the output shard only on the OUT_STAGING path.
    // Without staging, the compute kernel packs into the shard directly and the writer is its
    // (role-free) consumer.
    Group<DFBBinding> writer_dfb_bindings;
    Group<TensorBinding> writer_tensor_bindings;
    if (use_out_staging) {
        writer_dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_STAGING,
            .accessor_name = "out_staging",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
        writer_tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}};
    } else {
        writer_dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
    }
    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/transpose/device/kernels/dataflow/"
                  "writer_unary_transpose_wh_sharded_rm.cpp",
        .compiler_options = {.defines = out_staging_defines},
        .dfb_bindings = std::move(writer_dfb_bindings),
        .tensor_bindings = std::move(writer_tensor_bindings),
        .compile_time_args =
            {{"num_hw_blocks_per_core", num_hw_blocks_per_core},
             {"Ht", ht},
             {"Wt", wt},
             {"W_per_tile", W > TILE_WIDTH ? TILE_WIDTH : W % TILE_WIDTH},
             {"W_per_tile_last", W % TILE_WIDTH == 0 ? TILE_WIDTH : W % TILE_WIDTH},
             {"H_size_bytes", output_row_bytes},
             {"output_row_pitch_bytes", output_row_pitch},
             {"l1_read_offset_bytes", ht * output_tensor.element_size() * TILE_HEIGHT}},
        .hw_config = create_writer_datamovement_config(),
    });

    // ---- compute ----
    KernelSpec::CompilerOptions::Defines compute_defines{{"SHARDED", "1"}};
    for (const auto& define : out_staging_defines) {
        compute_defines.insert(define);
    }

    // Legacy built a ComputeConfigDescriptor directly (no TTNN ComputeKernelConfig feeding it),
    // setting only fp32_dest_acc_en and unpack_to_dest_mode; every other field kept its Metal
    // default, which ComputeHardwareConfig's defaults reproduce.
    ComputeHardwareConfig compute_hw{.enable_32_bit_dest = fp32_dest_acc_en};
    if (src0_dfb_data_format == tt::DataFormat::Float32) {
        // Keep both the tilize input and its output (which feeds the transpose) in full Float32 on
        // the unpack-to-dest path; otherwise the unpacker falls back to tf32 and drops the low
        // mantissa bits.
        compute_hw.unpack_modes.insert({IN, UnpackMode::UnpackToDest});
        compute_hw.unpack_modes.insert({TILIZE, UnpackMode::UnpackToDest});
    }

    // The compute kernel is shared with TransposeWHProgramFactory; this factory compiles it with
    // SHARDED.
    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{
            .dfb_spec_name = IN,
            .accessor_name = "in0",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
        // Self-loop: this kernel tilizes into the intermediate and transposes back out of it.
        DFBBinding{
            .dfb_spec_name = TILIZE,
            .accessor_name = "tilize",
            .endpoint_type = DFBEndpointType::PRODUCER,
        },
        DFBBinding{
            .dfb_spec_name = TILIZE,
            .accessor_name = "tilize",
            .endpoint_type = DFBEndpointType::CONSUMER,
        },
    };
    if (use_out_staging) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OUT_STAGING,
            .accessor_name = "out_staging",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    } else {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = OUT,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/data_movement/transpose/device/kernels/compute/transpose_wh_rm_metal2.cpp",
        // Legacy left opt_level unset on a ComputeConfigDescriptor, which resolves to O3;
        // a Metal 2.0 KernelSpec defaults to O2, so the level is restated explicitly here.
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args =
            {{"Ht", ht},
             {"Wt", wt},
             {"HtWt", ht * wt},
             {"num_hw_blocks_per_core", num_hw_blocks_per_core},
             {"last_output_row_num_datums", H % TILE_HEIGHT == 0 ? TILE_HEIGHT : H % TILE_HEIGHT},
             {"use_narrow_row", static_cast<uint32_t>(use_narrow_row)},
             {"pack_num_pages", pack_num_pages},
             {"pack_num_pages_last_col", pack_num_pages_last_col},
             {"pack_num_pages_last_row", pack_num_pages_last_row},
             {"pack_num_pages_last_row_col", pack_num_pages_last_row_col}},
        .hw_config = compute_hw,
    });

    spec.work_units.push_back(WorkUnitSpec{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = all_cores,
    });

    // ---- run args ----
    // All three kernels take compile-time args only, so the shard addresses are the whole
    // per-dispatch state; they ride on the two tensor arguments.
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input);
    run_args.tensor_args.emplace(OUTPUT, output);

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs TransposeWHShardedRMProgramFactory::override_runtime_arguments(
    const TransposeParams& /*operation_attributes*/,
    const TransposeInputs& tensor_args,
    Tensor& output_tensor,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    using namespace wh_sharded_rm;
    // All three kernels take compile-time args only, so the shard addresses are the whole per-dispatch
    // state; they ride on these tensor arguments (the borrowed out buffer re-resolves its L1 address
    // from them).
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, tensor_args.input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    return run_args;
}

}  // namespace ttnn::prim

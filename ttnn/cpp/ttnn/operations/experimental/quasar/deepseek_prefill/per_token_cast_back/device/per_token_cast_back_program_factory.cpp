// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_token_cast_back_program_factory.hpp"

#include <tuple>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8.hpp"

// per_token_cast_back: Convert (e4m3 input, scale) -> (bfloat16 or float32 output)
// Implementation requires row-major inputs and outputs.
// Internally, it relies on intermediate DFBs for tilization / untilization, as well as for conversion.
// To efficiently perform this tilization, we use a block-based approach with a [32, 128] dataflow buffer ( = 4 tiles).
//
// Two paths share this single program factory (and, via a TOKEN_COUNT_AWARE define, the same reader /
// writer / compute kernels):
//   * plain  (operation_attributes.token_count_aware == false): dequantize the whole [M, H] buffer; the rows are
//            split across the grid host-side (split_work_to_cores).
//   * token_count_aware (== true): from the per-expert token counts, each core works out on-device how
//            many rows of the buffer are valid and dequantizes only that leading part of the tensor.

namespace ttnn::experimental::prim::qsr::per_token_cast_back {

namespace fp8 = ttnn::operations::experimental::quasar::deepseek_prefill::per_token_cast_to_fp8;

namespace {

std::pair<uint32_t, uint32_t> fold_M_H(const ttnn::Shape& shape) {
    uint64_t M = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        M *= static_cast<uint64_t>(shape[i]);
    }
    return {static_cast<uint32_t>(M), static_cast<uint32_t>(shape[shape.size() - 1])};
}

uint32_t rows_for_core_from_split(
    const CoreCoord& core,
    const CoreRangeSet& core_range_set_1,
    const CoreRangeSet& core_range_set_2,
    uint32_t rows_per_core_g1,
    uint32_t rows_per_core_g2) {
    if (core_range_set_1.contains(core)) {
        return rows_per_core_g1;
    }
    if (core_range_set_2.contains(core)) {
        return rows_per_core_g2;
    }
    return 0;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts PerTokenCastBackProgramFactory::create_program_artifacts(
    const PerTokenCastBackParams& operation_attributes,
    const PerTokenCastBackInputs& tensor_args,
    Tensor& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INPUT_E4M3_DFB{"input_e4m3"};
    const DFBSpecName IN_RM_FP32{"in_rm_fp32"};
    const DFBSpecName IN_TILE{"in_tile"};
    const DFBSpecName SCALE_BCAST_BF16{"scale_bcast_bf16"};
    const DFBSpecName SCALE_BCAST_FP32{"scale_bcast_fp32"};
    const DFBSpecName LOOP_COUNT{"loop_count"};
    const DFBSpecName OUT{"out"};
    const ScratchpadSpecName SCALE_SCRATCH{"scale_scratch"};
    const ScratchpadSpecName REGION_SCRATCH_R{"region_scratch_r"};
    const ScratchpadSpecName COUNTS_SCRATCH_R{"counts_scratch_r"};
    const ScratchpadSpecName TABLE_SCRATCH_R{"table_scratch_r"};
    const ScratchpadSpecName REGION_SCRATCH_W{"region_scratch_w"};
    const ScratchpadSpecName COUNTS_SCRATCH_W{"counts_scratch_w"};
    const ScratchpadSpecName TABLE_SCRATCH_W{"table_scratch_w"};
    const TensorParamName INPUT_E4M3{"input_e4m3"};
    const TensorParamName INPUT_SCALE{"input_scale"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName REGION{"region"};
    const TensorParamName COUNTS{"counts"};
    const TensorParamName TABLE{"table"};

    const bool token_count_aware = operation_attributes.token_count_aware;

    const auto& input_e4m3 = tensor_args.input_e4m3;
    const auto& input_scale = tensor_args.input_scale;
    auto& output = tensor_return_value;

    const auto& shape = input_e4m3.logical_shape();
    auto [M, H] = fold_M_H(shape);  // M = rows, H = width (last dim)

    // Tile / face dims come from the tensor's tile spec.
    const auto tile_shape = input_e4m3.tensor_spec().tile().get_tile_shape();
    const auto face_shape = input_e4m3.tensor_spec().tile().get_face_shape();
    const uint32_t tile_h = tile_shape[0];
    const uint32_t tile_w = tile_shape[1];
    const uint32_t face_h = face_shape[0];
    const uint32_t face_w = face_shape[1];

    // A block is exactly one 128-element block per row. The input_e4m3/out DFBs keep one-tile
    // entries, and the reader fills the [tile_h x 128] block as one contiguous run.
    constexpr uint32_t block_w = fp8::BLOCK_W;  // BlockW: 128 elements

    const uint32_t block_wt = block_w / tile_w;  // BlockWt: tiles across the 128-wide block
    constexpr uint32_t block_ht = 1;             // BlockHt: one tile-height batch
    const uint32_t tiles_per_block = block_ht * block_wt;

    const uint32_t input_e4m3_block_bytes = block_w;  // one 128-element row, 1 byte/elem
    const uint32_t out_elem_bytes = output.element_size();
    const uint32_t out_block_bytes = block_w * out_elem_bytes;         // one 128-element row of output
    const uint32_t input_e4m3_tile_bytes = tile_h * tile_w;            // input_e4m3 entry = one e4m3 tile
    const uint32_t out_tile_bytes = tile_h * tile_w * out_elem_bytes;  // out entry = one output tile
    const uint32_t scale_aligned_page_bytes = static_cast<uint32_t>(input_scale.buffer()->aligned_page_size());

    // Token-count-aware-only metadata tensors (unset on the plain path).
    const Tensor* expert_region_offsets = token_count_aware ? &tensor_args.expert_region_offsets.value() : nullptr;
    const Tensor* expert_token_counts = token_count_aware ? &tensor_args.expert_token_counts.value() : nullptr;
    const Tensor* global_expert_idx_table = token_count_aware ? &tensor_args.global_expert_idx_table.value() : nullptr;

    // Offset (in elements) from the start of each metadata entry to that token's H/128 scales.
    // Plain scale tensor -> 0. Metadata entry -> skip the leading routing header:
    //   entry = [ x x x s1 s2 ... sn ]   (x = routing data, not ours; s = scales)
    //   scales_start_offset = scale_entry_length - scales_per_token   (n scales in the tail)
    const uint32_t scales_per_token = H / block_w;  // H/128
    const uint32_t scale_entry_length = static_cast<uint32_t>(input_scale.logical_shape()[-1]);
    const uint32_t scales_start_offset =
        (token_count_aware && operation_attributes.scales_from_metadata) ? (scale_entry_length - scales_per_token) : 0;

    // The whole datapath is fp32; the scale is always fp32 (plain fp32 tensor or the int32-backed metadata tail).
    const uint32_t TILE_BYTES = tile_h * tile_w * sizeof(float);
    const DataFormat fp8_df = DataFormat::Fp8_e4m3;
    const DataFormat fp32_df = DataFormat::Float32;
    const DataFormat output_df = datatype_to_dataformat_converter(operation_attributes.output_dtype);

    auto* device = input_e4m3.device();
    auto compute_grid = device->compute_with_storage_grid_size();

    // Split the work across the cores.
    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_range_set_1;
    CoreRangeSet core_range_set_2;
    uint32_t rows_per_core_g1 = 0;
    uint32_t rows_per_core_g2 = 0;
    if (token_count_aware) {
        // Light up the whole grid; the host commits no per-core work here. Each core decides at runtime,
        // while the kernels run, how much of the work it takes on (from the device-side token counts).
        num_cores = compute_grid.x * compute_grid.y;
        all_cores = CoreRangeSet{CoreRange{{0, 0}, {compute_grid.x - 1, compute_grid.y - 1}}};
    } else {
        // Split on rows (not tile-rows) so horizontal tensors (small M, large H) use the whole grid;
        // the op is DRAM/NoC-bound, so spreading rows across more cores spreads the data movement. Each
        // core's contiguous row range need not be tile-aligned (kernels address by absolute DRAM page).
        // std::tie unpacks the returned tuple into these already-declared variables (a structured
        // binding `auto [...]` can only declare fresh ones, not assign existing).
        std::tie(num_cores, all_cores, core_range_set_1, core_range_set_2, rows_per_core_g1, rows_per_core_g2) =
            split_work_to_cores(compute_grid, M);
    }

    // narrow_scales_to_bf16: perform the multiply in bf16/HiFi2 (vs fp32/HiFi4)
    const bool narrow_scales_to_bf16 = operation_attributes.narrow_scales_to_bf16;
    const DataFormat compute_df = narrow_scales_to_bf16 ? DataFormat::Float16_b : fp32_df;
    const uint32_t compute_tile_bytes = tile_h * tile_w * (narrow_scales_to_bf16 ? 2u : 4u);

    ProgramSpec spec{.name = "per_token_cast_back"};

    // Single-format DFB: num_entries entries of entry_size bytes of data_format.
    auto add_dfb = [&](const DFBSpecName& name, DataFormat data_format, uint32_t num_entries, uint32_t entry_size) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = data_format,
        });
    };

    auto make_fp32_tile_dfb = [&](const DFBSpecName& name, uint32_t num_tiles) {
        add_dfb(name, fp32_df, num_tiles, TILE_BYTES);
    };

    // Compute tiles carry the datapath format (bf16 or fp32) selected by narrow_scales_to_bf16.
    auto make_compute_tile_dfb = [&](const DFBSpecName& name, uint32_t num_tiles) {
        add_dfb(name, compute_df, num_tiles, compute_tile_bytes);
    };

    // input_e4m3: one tile per entry; tiles_per_block entries = one block, double-buffered.
    // The reader fills the [tile_h x 128] block contiguously across these entries.
    add_dfb(INPUT_E4M3_DFB, fp8_df, 2 * tiles_per_block, input_e4m3_tile_bytes);

    // Double-buffered so there is not stalling between the reader/compute/writer.
    make_compute_tile_dfb(IN_TILE, 2 * tiles_per_block);  // reused: tilized input
    make_fp32_tile_dfb(SCALE_BCAST_FP32, 2 * block_ht);   // col0 = scale
    if (narrow_scales_to_bf16) {
        // bf16 datapath: scale narrowed to bf16 by the packer.
        make_compute_tile_dfb(SCALE_BCAST_BF16, 2 * block_ht);
    } else {
        // fp32 datapath: fp8 e4m3 -> fp32 row-major before tilize.
        make_fp32_tile_dfb(IN_RM_FP32, 2 * tiles_per_block);
    }

    // out: row-major output (bf16/fp32), one tile per entry; tiles_per_block entries = one block,
    // double-buffered.
    add_dfb(OUT, output_df, 2 * tiles_per_block, out_tile_bytes);

    // scale_scratch: reader-private staging for 32 tokens' full scale rows (page-aligned stride).
    spec.scratchpads.push_back(
        ScratchpadSpec{.unique_id = SCALE_SCRATCH, .size_per_node = tile_h * scale_aligned_page_bytes});

    if (token_count_aware) {
        const uint32_t region_aligned_page_bytes =
            static_cast<uint32_t>(expert_region_offsets->buffer()->aligned_page_size());
        const uint32_t counts_aligned_page_bytes =
            static_cast<uint32_t>(expert_token_counts->buffer()->aligned_page_size());
        const uint32_t table_aligned_page_bytes =
            static_cast<uint32_t>(global_expert_idx_table->buffer()->aligned_page_size());

        // loop_count: reader -> compute mailbox for the device-computed num_blocks (see read_tile_value).
        // one uint32 (num_blocks), rounded up to the L1 alignment
        const uint32_t loop_count_page_bytes = tt::align(
            sizeof(uint32_t),
            tt::tt_metal::experimental::get_device_properties(*input_e4m3.device()).node_local_mem_alignment());
        add_dfb(LOOP_COUNT, fp32_df, 1, loop_count_page_bytes);

        // Per-kernel private scratch for the three metadata vectors (reader and writer each read them).
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = REGION_SCRATCH_R, .size_per_node = region_aligned_page_bytes});
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = COUNTS_SCRATCH_R, .size_per_node = counts_aligned_page_bytes});
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = TABLE_SCRATCH_R, .size_per_node = table_aligned_page_bytes});
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = REGION_SCRATCH_W, .size_per_node = region_aligned_page_bytes});
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = COUNTS_SCRATCH_W, .size_per_node = counts_aligned_page_bytes});
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = TABLE_SCRATCH_W, .size_per_node = table_aligned_page_bytes});
    }

    KernelSpec::CompilerOptions::Defines defines;
    if (token_count_aware) {
        defines.emplace("TOKEN_COUNT_AWARE", "1");
    }

    // Reader: input_e4m3 blocks + builds the column-0 scale broadcast operands. On the token_count_aware
    // path it first works out how many compute-blocks it must process, then publishes that count (num_blocks) to
    // compute.
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_back/device/kernels/"
            "dataflow/reader_per_token_cast_back.cpp"),
        .compiler_options = {.defines = defines},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_E4M3_DFB,
                    .accessor_name = "input_e4m3",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = SCALE_BCAST_FP32,
                    .accessor_name = "scale_bcast_fp32",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = SCALE_SCRATCH, .accessor_name = "scale_scratch"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT_E4M3, .accessor_name = "input_e4m3"},
                TensorBinding{.tensor_parameter_name = INPUT_SCALE, .accessor_name = "scale"},
            },
        .compile_time_args =
            {
                {"input_e4m3_block_bytes", input_e4m3_block_bytes},
                {"scale_aligned_page_bytes", scale_aligned_page_bytes},
                {"tile_h", tile_h},
                {"tile_w", tile_w},
                {"face_h", face_h},
                {"face_w", face_w},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = token_count_aware
                                      ? Group<std::string>{"core_id", "width"}
                                      : Group<std::string>{"num_blocks", "start_row", "num_rows", "width"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1,
                        .noc = NOC::RISCV_1_default,
                    },
            },
    };

    // Writer: column-block-major writes of the row-major output. On the token_count_aware path it derives
    // the same slice as the reader (identical (core_id, num_cores) formula).
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_back/device/kernels/"
            "dataflow/writer_per_token_cast_back.cpp"),
        .compiler_options = {.defines = defines},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args =
            {
                {"out_block_bytes", out_block_bytes},
                {"tile_h", tile_h},
                {"tiles_per_block", tiles_per_block},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = token_count_aware
                                      ? Group<std::string>{"core_id", "width"}
                                      : Group<std::string>{"num_blocks", "start_row", "num_rows", "width"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };

    if (token_count_aware) {
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = LOOP_COUNT, .accessor_name = "loop_count", .endpoint_type = DFBEndpointType::PRODUCER});
        for (auto* kernel_spec : {&reader_spec, &writer_spec}) {
            kernel_spec->tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = REGION, .accessor_name = "region"});
            kernel_spec->tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = COUNTS, .accessor_name = "counts"});
            kernel_spec->tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = TABLE, .accessor_name = "table"});
            kernel_spec->compile_time_args.emplace("num_cores", num_cores);
            kernel_spec->compile_time_args.emplace("experts_per_chip", operation_attributes.experts_per_chip);
            kernel_spec->compile_time_args.emplace("max_dispatch_buffer_tokens", M);
        }
        reader_spec.compile_time_args.emplace("scale_col_offset", scales_start_offset);
        reader_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = REGION_SCRATCH_R, .accessor_name = "region_scratch"});
        reader_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = COUNTS_SCRATCH_R, .accessor_name = "counts_scratch"});
        reader_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = TABLE_SCRATCH_R, .accessor_name = "table_scratch"});
        writer_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = REGION_SCRATCH_W, .accessor_name = "region_scratch"});
        writer_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = COUNTS_SCRATCH_W, .accessor_name = "counts_scratch"});
        writer_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = TABLE_SCRATCH_W, .accessor_name = "table_scratch"});
    }

    // Compute (TRISC): input_e4m3 -> compute data format tiles -> scale bcast multiply -> untilize to output.
    // Plain: num_blocks arrives as a runtime arg. Token-count-aware: num_blocks arrives via loop_count.
    // The bf16 and fp32 datapaths each round-trip their own intermediate through L1 inside this kernel; a
    // define selects it, since the kernel cannot name a DFB the program does not bind.
    const DFBSpecName& datapath_dfb = narrow_scales_to_bf16 ? SCALE_BCAST_BF16 : IN_RM_FP32;
    const std::string datapath_accessor = narrow_scales_to_bf16 ? "scale_bcast_bf16" : "in_rm_fp32";
    KernelSpec::CompilerOptions::Defines compute_defines = defines;
    if (narrow_scales_to_bf16) {
        compute_defines.emplace("NARROW_SCALES_TO_BF16", "1");
    }
    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{
            .dfb_spec_name = INPUT_E4M3_DFB, .accessor_name = "input_e4m3", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = datapath_dfb,
            .accessor_name = datapath_accessor,
            .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = datapath_dfb,
            .accessor_name = datapath_accessor,
            .endpoint_type = DFBEndpointType::CONSUMER},
        // tilize writes in_tile and the multiply reads it, both inside this kernel.
        DFBBinding{.dfb_spec_name = IN_TILE, .accessor_name = "in_tile", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = IN_TILE, .accessor_name = "in_tile", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = SCALE_BCAST_FP32,
            .accessor_name = "scale_bcast_fp32",
            .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    // HiFi2: bf16 datapath; HiFi4: fp32 datapath.
    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = narrow_scales_to_bf16 ? MathFidelity::HiFi2 : MathFidelity::HiFi4,
        .enable_32_bit_dest = true,
    };
    // Skip trip through srcA register. fp8 goes straight to the DEST.
    compute_hw_config.unpack_modes.emplace(INPUT_E4M3_DFB, UnpackMode::UnpackToDest);
    // On the bf16 path the fp32 scale must unpack losslessly to DEST before the packer rounds it to bf16.
    compute_hw_config.unpack_modes.emplace(
        SCALE_BCAST_FP32, narrow_scales_to_bf16 ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
    compute_hw_config.unpack_modes.emplace(IN_TILE, UnpackMode::UnpackToSrc);
    compute_hw_config.unpack_modes.emplace(datapath_dfb, UnpackMode::UnpackToSrc);
    if (token_count_aware) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = LOOP_COUNT, .accessor_name = "loop_count", .endpoint_type = DFBEndpointType::CONSUMER});
        compute_hw_config.unpack_modes.emplace(LOOP_COUNT, UnpackMode::UnpackToSrc);
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_back/device/kernels/"
            "compute/compute_per_token_cast_back.cpp"),
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args = {{"tile_h", tile_h}, {"tile_w", tile_w}},
        .runtime_arg_schema =
            {.runtime_arg_names = token_count_aware ? Group<std::string>{} : Group<std::string>{"num_blocks"}},
        .hw_config = std::move(compute_hw_config),
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    auto all_cores_vec = corerange_to_cores(all_cores, num_cores, true);
    if (token_count_aware) {
        for (uint32_t i = 0; i < num_cores; ++i) {
            const auto& core = all_cores_vec[i];
            AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"core_id", i}, {"width", H}});
            AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"core_id", i}, {"width", H}});
            // Compute reads num_blocks from the reader via loop_count; no per-core runtime args needed.
        }
    } else {
        // Each core's rows form a flat stream of 128-element scale blocks read/written in tile_h-block batches.
        const uint32_t scale_blocks_per_row = H / fp8::BLOCK_W;  // H / 128
        uint32_t row_offset = 0;
        for (uint32_t i = 0; i < num_cores; ++i) {
            const auto& core = all_cores_vec[i];
            const uint32_t rows_for_core =
                rows_for_core_from_split(core, core_range_set_1, core_range_set_2, rows_per_core_g1, rows_per_core_g2);
            const uint32_t total_scale_blocks = rows_for_core * scale_blocks_per_row;
            const uint32_t num_blocks = tt::div_up(total_scale_blocks, tile_h);  // last block may be partial

            TT_FATAL(
                num_blocks == tt::div_up(rows_for_core * scale_blocks_per_row, tile_h),
                "per_token_cast_back: num_blocks invariant violated on a core");

            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_blocks", num_blocks}, {"start_row", row_offset}, {"num_rows", rows_for_core}, {"width", H}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_blocks", num_blocks}, {"start_row", row_offset}, {"num_rows", rows_for_core}, {"width", H}});
            AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_blocks", num_blocks}});
            row_offset += rows_for_core;
        }
    }

    spec.kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)};
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT_E4M3, .spec = input_e4m3.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = INPUT_SCALE, .spec = input_scale.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
    };
    spec.work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    if (!token_count_aware) {
        run_args.kernel_run_args.push_back(std::move(compute_run_args));
    }
    run_args.tensor_args.emplace(INPUT_E4M3, input_e4m3.mesh_tensor());
    run_args.tensor_args.emplace(INPUT_SCALE, input_scale.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());
    if (token_count_aware) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = REGION, .spec = expert_region_offsets->mesh_tensor().tensor_spec()});
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = COUNTS, .spec = expert_token_counts->mesh_tensor().tensor_spec()});
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = TABLE, .spec = global_expert_idx_table->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(REGION, expert_region_offsets->mesh_tensor());
        run_args.tensor_args.emplace(COUNTS, expert_token_counts->mesh_tensor());
        run_args.tensor_args.emplace(TABLE, global_expert_idx_table->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim::qsr::per_token_cast_back

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_token_cast_to_fp8_program_factory.hpp"

#include <bit>
#include <string>
#include <utility>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_to_fp8/per_token_cast_to_fp8.hpp"

// per_token_cast_to_fp8: LLK implementation. Per tile_h x 128 block, the compute kernel gets the input
// into tiles (tilize for ROW_MAJOR, copy for TILE), computes a per-128-element amax = max(|x|), forms
// scale = clamp(amax, 1e-4) / 448 and 1/scale, divides, and untilizes to output_e4m3. The writer extracts
// column 0 of the scale tiles into the [.., H/128] scale output. A single factory handles both layouts:
// they share the same kernels and DFB layout (built by build_kernels_and_dfbs) and differ only in work-split
// and runtime args. Requires H % 128 == 0.

namespace ttnn::experimental::prim::qsr::per_token_cast_to_fp8 {

namespace fp8 = ttnn::operations::experimental::quasar::deepseek_prefill::per_token_cast_to_fp8;

namespace {

std::pair<uint32_t, uint32_t> fold_M_H(const ttnn::Shape& shape) {
    uint64_t M = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        M *= static_cast<uint64_t>(shape[i]);
    }
    return {static_cast<uint32_t>(M), static_cast<uint32_t>(shape[shape.size() - 1])};
}

// split_work_to_cores returns a per-core unit count split across two core-range groups; this maps a core
// to its group's count. The "unit" is rows on the ROW_MAJOR path and 128-blocks on the TILE path.
uint32_t units_for_core_from_split(
    const CoreCoord& core,
    const CoreRangeSet& core_range_set_1,
    const CoreRangeSet& core_range_set_2,
    uint32_t units_per_core_g1,
    uint32_t units_per_core_g2) {
    if (core_range_set_1.contains(core)) {
        return units_per_core_g1;
    }
    if (core_range_set_2.contains(core)) {
        return units_per_core_g2;
    }
    return 0;
}

const tt::tt_metal::KernelSpecName READER{"reader"};
const tt::tt_metal::KernelSpecName WRITER{"writer"};
const tt::tt_metal::KernelSpecName COMPUTE{"compute"};
const tt::tt_metal::TensorParamName INPUT{"input"};
const tt::tt_metal::TensorParamName OUTPUT_E4M3{"output_e4m3"};
const tt::tt_metal::TensorParamName OUTPUT_SCALE{"output_scale"};

// Shared by both layout paths: describes every dataflow buffer and the three kernels. The kernels and DFB
// layout are layout-agnostic; the tile path is selected via `defines` (INPUT_TILE_LAYOUT) and only the
// scale-scratch footprint differs (one row for ROW_MAJOR, tile_h rows for TILE).
void build_kernels_and_dfbs(
    tt::tt_metal::ProgramSpec& spec,
    const Tensor& input,
    const Tensor& output_scale,
    bool tile_layout,
    uint32_t scale_scratch_bytes,
    bool round_scale_to_power_of_two,
    const tt::tt_metal::KernelSpec::CompilerOptions::Defines& defines) {
    using namespace tt;
    using namespace tt::tt_metal;

    const DFBSpecName IN{"in"};
    const DFBSpecName TILE{"tile"};
    const DFBSpecName SCALER{"scaler"};
    const DFBSpecName ABS{"abs"};
    const DFBSpecName SCALE_TILES{"scale_tiles"};
    const DFBSpecName INV_SCALE_TILES{"inv_scale_tiles"};
    const DFBSpecName OUTPUT_E4M3_DFB{"output_e4m3"};
    const ScratchpadSpecName SCALE_SCRATCH{"scale_scratch"};

    auto [M, H] = fold_M_H(input.logical_shape());  // M = rows, H = width (last dim)
    (void)M;                                        // only H is used here

    // Tile / face dims come from the tensor's tile spec.
    const auto tile_shape = input.tensor_spec().tile().get_tile_shape();
    const auto face_shape = input.tensor_spec().tile().get_face_shape();
    const uint32_t tile_h = tile_shape[0];
    const uint32_t tile_w = tile_shape[1];
    const uint32_t face_h = face_shape[0];
    const uint32_t face_w = face_shape[1];

    // Block geometry: a block is [tile_h x 128] = tiles_per_block tiles wide (BlockWt), one tile tall (BlockHt=1).
    constexpr uint32_t block_w = fp8::BLOCK_W;  // BlockW: 128 elements

    const uint32_t TILE_BYTES_FP32 = tile_h * tile_w * 4;
    const uint32_t block_wt = block_w / tile_w;  // BlockWt: tiles across the 128-wide block
    constexpr uint32_t block_ht = 1;             // BlockHt: one tile-height batch
    const uint32_t tiles_per_block = block_ht * block_wt;

    const uint32_t scale_blocks_per_row = H / fp8::BLOCK_W;  // H / 128
    const uint32_t in_elem_bytes = input.element_size();
    const uint32_t input_block_bytes = block_w * in_elem_bytes;      // reader; ROW_MAJOR-only
    const uint32_t output_e4m3_block_bytes = block_w;                // one 128-element row, 1 byte/elem
    const uint32_t in_tile_bytes = tile_h * tile_w * in_elem_bytes;  // in entry = one input tile
    const uint32_t output_e4m3_page_bytes = tile_h * tile_w;         // output_e4m3 entry = one tile
    const uint32_t scale_aligned_page_bytes = output_scale.mesh_buffer().aligned_page_size();

    const DataFormat input_df = datatype_to_dataformat_converter(input.dtype());
    const DataFormat fp32_df = DataFormat::Float32;
    const DataFormat fp8_df = DataFormat::Fp8_e4m3;

    auto make_dfb = [&](const DFBSpecName& name, DataFormat data_format, uint32_t num_entries, uint32_t entry_size) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = data_format,
        });
    };
    auto make_fp32_tile_dfb = [&](const DFBSpecName& name, uint32_t num_tiles) {
        make_dfb(name, fp32_df, num_tiles, TILE_BYTES_FP32);
    };

    // in: input, one tile per entry; tiles_per_block entries = one 128-wide block, double-buffered.
    // ROW_MAJOR input: the reader fills the block ([tile_h x 128]) contiguously across these entries.
    // TILE input: the reader reads the tiles_per_block tiles individually into these entries.
    make_dfb(IN, input_df, 2 * tiles_per_block, in_tile_bytes);

    // tile: input tiles in fp32. ROW_MAJOR: tilized input; TILE: copied input (already tiles).
    make_fp32_tile_dfb(TILE, tiles_per_block);
    make_fp32_tile_dfb(SCALER, 1);                      // reduce scaler (1.0), reader-filled
    make_fp32_tile_dfb(ABS, 2 * block_wt);              // abs tiles for one block row
    make_fp32_tile_dfb(SCALE_TILES, 2 * block_ht);      // col0 = scale
    make_fp32_tile_dfb(INV_SCALE_TILES, 2 * block_ht);  // col0 = 1/scale

    // output_e4m3: e4m3 output, always row-major, one tile per entry, double-buffered.
    // Identical for both input layouts (ROW_MAJOR and TILE).
    make_dfb(OUTPUT_E4M3_DFB, fp8_df, 2 * tiles_per_block, output_e4m3_page_bytes);

    // scale_scratch: writer-private scale staging. Caller sizes it: one page (ROW_MAJOR, one token's
    // row) or tile_h pages (TILE, one row-tile's rows) — see each layout path in create_program_artifacts.
    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = SCALE_SCRATCH, .size_per_node = scale_scratch_bytes});

    // input_block_bytes is read only on the ROW_MAJOR branch.
    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_to_fp8/device/kernels/"
            "dataflow/reader_per_token_cast_to_fp8.cpp"),
        .compiler_options = {.defines = defines},
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = SCALER, .accessor_name = "scaler", .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {
                {"input_block_bytes", input_block_bytes},
                {"tile_h", tile_h},
                {"tile_w", tile_w},
                {"face_h", face_h},
                {"face_w", face_w},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = tile_layout ? Group<std::string>{"block_offset", "num_blocks"}
                                              : Group<std::string>{"num_blocks", "start_row", "num_rows", "width"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1,
                        .noc = NOC::RISCV_1_default,
                    },
            },
    });

    // Writer (RISCV_0): output_e4m3 block writes + scale extraction (col 0 of scale_tiles) -> scale.
    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_to_fp8/device/kernels/"
            "dataflow/writer_per_token_cast_to_fp8.cpp"),
        .compiler_options = {.defines = defines},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUTPUT_E4M3_DFB,
                    .accessor_name = "output_e4m3",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SCALE_TILES,
                    .accessor_name = "scale_tiles",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = SCALE_SCRATCH, .accessor_name = "scale_scratch"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = OUTPUT_E4M3, .accessor_name = "output_e4m3"},
                TensorBinding{.tensor_parameter_name = OUTPUT_SCALE, .accessor_name = "output_scale"},
            },
        .compile_time_args =
            {
                {"output_e4m3_block_bytes", output_e4m3_block_bytes},
                {"scale_blocks_per_row", scale_blocks_per_row},
                {"scale_aligned_page_bytes", scale_aligned_page_bytes},
                {"tile_h", tile_h},
                {"tile_w", tile_w},
                {"face_h", face_h},
                {"face_w", face_w},
            },
        .runtime_arg_schema =
            {.runtime_arg_names =
                 tile_layout ? Group<std::string>{"block_offset", "num_blocks", "rows_per_batch", "row_tiles_per_batch"}
                             : Group<std::string>{"num_blocks", "start_row", "num_rows", "width"}},
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    });

    // Compute (TRISC): [tilize] -> block amax scale + 1/scale -> divide -> untilize to output_e4m3.
    const uint32_t clamp_min_bits = std::bit_cast<uint32_t>(fp8::SCALE_CLAMP_MIN);
    const uint32_t clamp_max_bits = std::bit_cast<uint32_t>(3.0e38f);
    const uint32_t inv_448_bits = std::bit_cast<uint32_t>(1.0f / fp8::E4M3_MAX_NORMAL);
    // enable_32_bit_dest is required whenever an 8-bit-float DFB (output_e4m3) is on the core (DEST in
    // 32-bit family-agnostic mode); it also gives fp32 precision for the reduce/divide stages. Every consumed
    // DFB unpacks to SrcA/B, as legacy did.
    ComputeHardwareConfig compute_hw_config{.enable_32_bit_dest = true};
    for (const auto& name : {IN, TILE, SCALER, ABS, INV_SCALE_TILES}) {
        compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
    }
    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/per_token_cast_to_fp8/device/kernels/"
            "compute/compute_per_token_cast_to_fp8.cpp"),
        .compiler_options = {.defines = defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{.dfb_spec_name = IN, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
                // tilize/copy writes tile and the abs/divide stages read it, both inside this kernel.
                DFBBinding{.dfb_spec_name = TILE, .accessor_name = "tile", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = TILE, .accessor_name = "tile", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SCALER, .accessor_name = "scaler", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{.dfb_spec_name = ABS, .accessor_name = "abs", .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{.dfb_spec_name = ABS, .accessor_name = "abs", .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = SCALE_TILES,
                    .accessor_name = "scale_tiles",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = INV_SCALE_TILES,
                    .accessor_name = "inv_scale_tiles",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = INV_SCALE_TILES,
                    .accessor_name = "inv_scale_tiles",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = OUTPUT_E4M3_DFB,
                    .accessor_name = "output_e4m3",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .compile_time_args =
            {
                {"clamp_min_bits", clamp_min_bits},
                {"clamp_max_bits", clamp_max_bits},
                {"inv_448_bits", inv_448_bits},
                {"tile_w", tile_w},
                {"round_scale_to_power_of_two", static_cast<uint32_t>(round_scale_to_power_of_two)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_blocks"}},
        .hw_config = std::move(compute_hw_config),
    });
}

}  // namespace

// Shared body for both layout paths. `tile_layout` picks the input layout, which is the only thing that varies:
// it changes the work-split unit, the scale-scratch size, the INPUT_TILE_LAYOUT kernel define, and the per-core
// runtime args. Everything else (kernels, DFBs, the split/build/loop skeleton) is identical.
//
// Cache hits: everything here derives from the program hash (attributes + the input's TensorSpec, which also
// fixes both outputs' specs), so only the three I/O tensors differ between two calls sharing a key, and the
// framework re-binds tensor bindings on a hit.
ttnn::device_operation::ProgramArtifacts PerTokenCastToFp8ProgramFactory::create_program_artifacts(
    const PerTokenCastToFp8Params& operation_attributes,
    const PerTokenCastToFp8Inputs& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input_tensor;
    auto& [output_e4m3, output_scale] = tensor_return_value;
    const bool tile_layout = input.layout() == Layout::TILE;

    const auto& input_shape = input.logical_shape();
    const auto [M, H] = fold_M_H(input_shape);  // M = rows, H = width (last dim)
    const auto tile_shape = input.tensor_spec().tile().get_tile_shape();
    const uint32_t tile_h = tile_shape[0];
    const uint32_t scale_blocks_per_row = H / fp8::BLOCK_W;  // 128-wide column-blocks per row
    const uint32_t scale_page_bytes = output_scale.mesh_buffer().aligned_page_size();

    // Work-split unit, scale-scratch size, and kernel define differ by layout. TILE also needs a bit of
    // extra geometry (computed here) to build its per-core args in the loop below.
    uint32_t total_units = 0;
    uint32_t scale_scratch_bytes = 0;
    KernelSpec::CompilerOptions::Defines defines;
    uint32_t rows_per_plane = 0;
    uint32_t row_tiles_per_plane = 0;
    if (tile_layout) {
        // Example — TILE input [2, 30, 1152], 32x32 tiles:
        //   rows_per_plane          = 30           (the 30, i.e. second-to-last dim)
        //   num_planes              = 2            (M=60 / 30)
        //   row_tiles_per_plane     = 1            (30 rows rounded up to 32 = 1 tile tall)
        //   total_units             = 2*1*9 = 18   (9 = 1152/128 blocks per row)
        // Each 30-row chunk is padded to 32 on its own, so rows 30,31 are padding the writer skips.
        rows_per_plane = static_cast<uint32_t>(input_shape[input_shape.size() - 2]);  // R = rows in one [R,H] plane
        const uint32_t num_planes = M / rows_per_plane;        // trailing [R,H] planes (1 for a 2D input)
        row_tiles_per_plane = div_up(rows_per_plane, tile_h);  // tile-rows per plane (R padded up to tile_h)
        total_units = num_planes * row_tiles_per_plane * scale_blocks_per_row;  // total 128-wide blocks
        scale_scratch_bytes = tile_h * scale_page_bytes;  // one plane's tile-row = tile_h scale rows
        defines = {{"INPUT_TILE_LAYOUT", "1"}};
    } else {
        // Split on rows (not tile-rows) so horizontal tensors (small M, large H) use the whole grid; the op is
        // DRAM/NoC-bound, so spreading rows across more cores spreads the data movement. Each core's
        // contiguous row range need not be tile-aligned (kernels address by absolute DRAM page).
        total_units = M;  // rows
        // scale_scratch: writer-private staging for ONE token's full scale row (page-aligned),
        // accumulated across blocks and flushed when the token's last scale block is emitted.
        scale_scratch_bytes = scale_page_bytes;
    }

    auto compute_grid = input.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, crs1, crs2, upc1, upc2] = split_work_to_cores(compute_grid, total_units);

    ProgramSpec spec{.name = "per_token_cast_to_fp8"};
    build_kernels_and_dfbs(
        spec,
        input,
        output_scale,
        tile_layout,
        scale_scratch_bytes,
        operation_attributes.round_scale_to_power_of_two,
        defines);
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT_E4M3, .spec = output_e4m3.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT_SCALE, .spec = output_scale.mesh_tensor().tensor_spec()},
    };
    spec.work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}};

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    auto all_cores_vec = corerange_to_cores(all_cores, num_cores, true);
    uint32_t offset = 0;  // ROW_MAJOR: first row; TILE: first 128-block. Advances by this core's unit count.
    for (uint32_t i = 0; i < num_cores; ++i) {
        const auto& core = all_cores_vec[i];
        const uint32_t core_units = units_for_core_from_split(core, crs1, crs2, upc1, upc2);
        uint32_t num_blocks = 0;
        if (tile_layout) {
            num_blocks = core_units;  // the work unit is already a 128-block
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values, core, {{"block_offset", offset}, {"num_blocks", num_blocks}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"block_offset", offset},
                 {"num_blocks", num_blocks},
                 {"rows_per_batch", rows_per_plane},
                 {"row_tiles_per_batch", row_tiles_per_plane}});
        } else {
            num_blocks = div_up(core_units * scale_blocks_per_row, tile_h);  // core_units = rows; last may be partial
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_blocks", num_blocks}, {"start_row", offset}, {"num_rows", core_units}, {"width", H}});
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_blocks", num_blocks}, {"start_row", offset}, {"num_rows", core_units}, {"width", H}});
        }
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_blocks", num_blocks}});
        offset += core_units;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT_E4M3, output_e4m3.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT_SCALE, output_scale.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim::qsr::per_token_cast_to_fp8

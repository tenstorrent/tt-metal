// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "argmax_nc_device_operation.hpp"

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::prim {

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

// Returns {inner_tile_size, reduce_tile_size} for a TILE-layout input reducing along `dim`.
//   inner_tile_size  = product of tile counts of dims strictly inside `dim`
//                      (i.e. dims dim+1 .. rank-3) * Ht * Wt
//                    = number of output tiles per "slab" (one value of dim[dim])
//   reduce_tile_size = shape[dim] * inner_tile_size
//                    = stride between input tiles along the reduced dim,
//                      for the base `output_tile_id` inside the slab.
template <typename ShapeT>
std::pair<uint32_t, uint32_t> extract_nc_strides(const ShapeT& padded_shape, int32_t dim) {
    const int32_t rank = static_cast<int32_t>(padded_shape.rank());
    const uint32_t Wt = padded_shape[rank - 1] / TILE_WIDTH;
    const uint32_t Ht = padded_shape[rank - 2] / TILE_HEIGHT;

    uint32_t inner_dims_product = 1;
    for (int32_t i = dim + 1; i < rank - 2; ++i) {
        inner_dims_product *= padded_shape[i];
    }

    const uint32_t inner_tile_size = inner_dims_product * Ht * Wt;
    const uint32_t reduce_dim = padded_shape[dim];
    const uint32_t reduce_tile_size = reduce_dim * inner_tile_size;
    return {inner_tile_size, reduce_tile_size};
}

// How a ROW_MAJOR input reducing along `dim` (any dim but the last) is cut into compute tiles.
// The reduction is element-wise across the slabs of `dim`, so a tile only has to hold the same
// elements of every slab; it does not have to be a 32x32 block of the tensor. A slab is
// `inner_rows` rows (pages) of `width` elements, cut along page boundaries: a tile holds
// `rows_per_tile` whole rows when a row fits in a tile, otherwise one of the `segments_per_row`
// pieces of a row. The reader and writer kernels map a tile id back to rows with
// argmax_nc_row_major_tile() in kernels/argmax_nc_common.hpp.
//
// Row r of a tile starts at tile element r * row_stride_elems. A NOC transfer between a page and L1
// needs both ends equally aligned, and pages start on the NOC alignment, so the stride keeps every
// row on it in the input tile and (4 bytes per index) in the output tile alike.
struct RowMajorTiling {
    uint32_t width = 0;             // elements per row (the last dim)
    uint32_t inner_rows = 0;        // rows per slab: product of the dims between `dim` and the last
    uint32_t outer_size = 0;        // product of the dims before `dim`
    uint32_t rows_per_tile = 0;     // 1 when a row is wider than a tile
    uint32_t segments_per_row = 0;  // 1 when a row fits in a tile
    uint32_t tiles_per_slab = 0;
    uint32_t row_stride_elems = 0;
};

// `noc_alignment_bytes` is the wider of the input's and the output's buffer alignments on this device.
template <typename ShapeT>
RowMajorTiling compute_row_major_tiling(
    const ShapeT& shape, int32_t dim, uint32_t element_bytes, uint32_t noc_alignment_bytes) {
    const int32_t rank = static_cast<int32_t>(shape.rank());
    RowMajorTiling tiling;
    tiling.width = shape[rank - 1];
    tiling.inner_rows = 1;
    for (int32_t i = dim + 1; i < rank - 1; ++i) {
        tiling.inner_rows *= shape[i];
    }
    tiling.outer_size = 1;
    for (int32_t i = 0; i < dim; ++i) {
        tiling.outer_size *= shape[i];
    }
    tiling.row_stride_elems =
        tt::round_up(std::min<uint32_t>(tiling.width, TILE_HW), noc_alignment_bytes / element_bytes);
    if (tiling.width <= TILE_HW) {
        tiling.rows_per_tile = TILE_HW / tiling.row_stride_elems;
        tiling.segments_per_row = 1;
        tiling.tiles_per_slab = tt::div_up(tiling.inner_rows, tiling.rows_per_tile);
    } else {
        tiling.rows_per_tile = 1;
        tiling.segments_per_row = tt::div_up(tiling.width, TILE_HW);
        tiling.tiles_per_slab = tiling.inner_rows * tiling.segments_per_row;
    }
    return tiling;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts ArgMaxNCProgramFactory::create_program_artifacts(
    const ArgMaxNCParams& operation_attributes, const ArgMaxNCInputs& tensor_args, Tensor& tensor_return_value) {
    auto* device = tensor_args.input.device();

    const auto& input = tensor_args.input.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();

    const auto& input_shape = input.padded_shape();
    const int32_t rank = static_cast<int32_t>(input_shape.rank());
    const int32_t normalized_dim =
        operation_attributes.dim < 0 ? operation_attributes.dim + rank : operation_attributes.dim;

    // A ROW_MAJOR input is read as stored and its result written as stored: see RowMajorTiling.
    const bool row_major = input.layout() == Layout::ROW_MAJOR;
    const uint32_t noc_alignment_bytes =
        std::max<uint32_t>(tensor_args.input.mesh_buffer().alignment(), tensor_return_value.mesh_buffer().alignment());
    const RowMajorTiling tiling =
        row_major ? compute_row_major_tiling(input_shape, normalized_dim, input.element_size(), noc_alignment_bytes)
                  : RowMajorTiling{};

    const auto [inner_tile_size, reduce_tile_size] =
        row_major ? std::pair<uint32_t, uint32_t>{0, 0} : extract_nc_strides(input_shape, normalized_dim);
    const uint32_t num_reduce_tiles = input_shape[normalized_dim];
    const uint32_t num_output_tiles =
        row_major ? tiling.outer_size * tiling.tiles_per_slab : output.physical_volume() / TILE_HW;

    // The NaN-aware compare needs each value in Dest bit for bit. Float32 gets there with
    // UnpackToDest. BFLOAT16 cannot: the unpacker takes only 32-bit formats straight to Dest, and as
    // a float through SrcA, which has no NaN encoding, a NaN arrives as an infinity of the same sign
    // (and -0 as +0). So the BFLOAT16 value DFB is declared UInt16: an integer goes through SrcA
    // unchanged, and the compute kernel shifts the 16 bits up into the float32 that has the same
    // value (a bfloat16 is the upper half of that float32).
    const bool widen_bfloat16 = input.dtype() == DataType::BFLOAT16;
    const DataFormat input_data_format =
        widen_bfloat16 ? DataFormat::UInt16 : datatype_to_dataformat_converter(input.dtype());
    // Indices live entirely in DST: the compute kernel materializes them as
    // uint32 via fill_tile_int<UInt32> rather than staging them through a DFB.
    // The uint32 result is packed straight to the UInt32 output DFB (no typecast).
    const DataFormat output_data_format = datatype_to_dataformat_converter(output.dtype());

    const uint32_t input_tile_size = tile_size(input_data_format);
    const uint32_t output_tile_size = tile_size(output_data_format);

    // packer_l1_acc is irrelevant here: argmax packs a single index result per
    // output tile, there is nothing to accumulate across passes.
    [[maybe_unused]] auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);
    // We need 32-bit DST to hold uint32 indices in registers.
    fp32_dest_acc_en = true;

    // Split work across cores.
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores_x = grid.x;
    const bool use_sub_core_grids = operation_attributes.sub_core_grids.has_value();
    auto
        [num_cores_to_be_used,
         all_cores,
         core_group_1,
         core_group_2,
         num_tiles_per_core_group_1,
         num_tiles_per_core_group_2] =
            use_sub_core_grids ? split_work_to_cores(*operation_attributes.sub_core_grids, num_output_tiles)
                               : split_work_to_cores(grid, num_output_tiles, /*row_wise=*/true);

    // Dataflow buffers (double-buffered input so the compute kernel can overlap with reader).
    constexpr uint32_t input_dfb_depth = 2;
    constexpr uint32_t output_dfb_depth = 2;

    // Resource names. Declared function-locally: the argmax factories share a unity-build
    // translation unit, and namespace-scope `const` objects would collide by name there.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_GROUP_1{"compute_group_1"};
    const KernelSpecName COMPUTE_GROUP_2{"compute_group_2"};
    const DFBSpecName SRC{"src"};  // legacy CBIndex::c_0
    const DFBSpecName OUT{"out"};  // legacy CBIndex::c_16
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    DataflowBufferSpec src_dfb{
        .unique_id = SRC,
        .entry_size = input_tile_size,
        .num_entries = input_dfb_depth,
        .data_format_metadata = input_data_format,
    };
    DataflowBufferSpec out_dfb{
        .unique_id = OUT,
        .entry_size = output_tile_size,
        .num_entries = output_dfb_depth,
        .data_format_metadata = output_data_format,
    };

    // Kernels
    const auto* const reader_kernel_file =
        row_major ? "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/reader_argmax_nc_row_major.cpp"
                  : "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/reader_argmax_nc.cpp";
    const auto* const writer_kernel_file =
        row_major ? "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/writer_argmax_nc_row_major.cpp"
                  : "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/writer_argmax_nc.cpp";
    const auto* const compute_kernel_file =
        "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/argmax_nc_compute.cpp";

    // The two reader/writer pairs take different argument sets, matching the kernel sources.
    KernelSpec::CompileTimeArgs reader_ctime_args;
    KernelSpec::CompileTimeArgs writer_ctime_args;
    std::vector<std::string> reader_runtime_arg_names;
    if (row_major) {
        reader_ctime_args = {
            {"width", tiling.width},
            {"inner_rows", tiling.inner_rows},
            {"reduce_size", num_reduce_tiles},
            {"rows_per_tile", tiling.rows_per_tile},
            {"segments_per_row", tiling.segments_per_row},
            {"tiles_per_slab", tiling.tiles_per_slab},
            {"row_stride_elems", tiling.row_stride_elems},
            {"src_element_bytes", input.element_size()},
        };
        writer_ctime_args = {
            {"width", tiling.width},
            {"inner_rows", tiling.inner_rows},
            {"rows_per_tile", tiling.rows_per_tile},
            {"segments_per_row", tiling.segments_per_row},
            {"tiles_per_slab", tiling.tiles_per_slab},
            {"row_stride_elems", tiling.row_stride_elems},
        };
        reader_runtime_arg_names = {"num_output_tiles", "start_id"};
    } else {
        reader_runtime_arg_names = {
            "num_output_tiles", "start_id", "num_reduce_tiles", "reduce_tile_size", "inner_tile_size", "dim_is_zero"};
    }

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = reader_kernel_file,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SRC, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args = std::move(reader_ctime_args),
        .runtime_arg_schema = {.runtime_arg_names = std::move(reader_runtime_arg_names)},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source = writer_kernel_file,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT, .accessor_name = "out0", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = std::move(writer_ctime_args),
        .runtime_arg_schema = {.runtime_arg_names = {"num_output_tiles", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Route the unpacker directly to DST for the fp32 value DFB so all 32 bits reach the compare:
    // through SrcA (bf16 precision) two values that differ only below it would tie, and a NaN would
    // arrive as an infinity. The bf16 value DFB is UInt16 (see above) and goes through SrcA.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (input_data_format == DataFormat::Float32) {
        unpack_modes.emplace(SRC, UnpackMode::UnpackToDest);
    }

    auto make_compute_kernel = [&](const KernelSpecName& id, uint32_t ntiles_per_core) {
        KernelSpec compute_kernel{
            .unique_id = id,
            .source = compute_kernel_file,
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {DFBBinding{.dfb_spec_name = SRC, .accessor_name = "val", .endpoint_type = DFBEndpointType::CONSUMER},
                 DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
            .compile_time_args =
                {{"num_output_tiles", ntiles_per_core},
                 {"num_reduce_tiles", num_reduce_tiles},
                 {"widen_bfloat16", static_cast<uint32_t>(widen_bfloat16)}},
            .hw_config =
                ComputeHardwareConfig{
                    .fpu_math_fidelity = math_fidelity,
                    .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                    .enable_32_bit_dest = fp32_dest_acc_en,
                    // The kernel keeps five 32-bit tiles in Dest (two accumulators, three
                    // scratch); half of Dest holds four. Pack runs once per output tile, after
                    // all of its reduce steps, so there is little for it to overlap with.
                    .double_buffer_dest = false,
                    .unpack_modes = unpack_modes,
                },
        };
        if (fp32_dest_acc_en) {
            compute_kernel.compiler_options.defines.emplace("FP32_DEST_ACC_EN", "1");
        }
        return compute_kernel;
    };

    // Runtime args per core.
    std::vector<CoreCoord> ordered_cores;
    ordered_cores.reserve(num_cores_to_be_used);
    if (use_sub_core_grids) {
        for (const auto& range : all_cores.ranges()) {
            for (auto y = range.start_coord.y; y <= range.end_coord.y; ++y) {
                for (auto x = range.start_coord.x; x <= range.end_coord.x; ++x) {
                    ordered_cores.emplace_back(x, y);
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < num_cores_to_be_used; ++i) {
            ordered_cores.emplace_back(i % num_cores_x, i / num_cores_x);
        }
    }

    const uint32_t dim_is_zero = (normalized_dim == 0) ? 1u : 0u;

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    uint32_t tile_offset = 0;
    for (uint32_t i = 0; i < num_cores_to_be_used; ++i) {
        const CoreCoord& core = ordered_cores[i];
        uint32_t num_tiles_this_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_2;
        } else {
            TT_THROW("argmax_nc: core not in any core group");
        }

        if (row_major) {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_output_tiles", num_tiles_this_core}, {"start_id", tile_offset}});
        } else {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_output_tiles", num_tiles_this_core},
                 {"start_id", tile_offset},
                 {"num_reduce_tiles", num_reduce_tiles},
                 {"reduce_tile_size", reduce_tile_size},
                 {"inner_tile_size", inner_tile_size},
                 {"dim_is_zero", dim_is_zero}});
        }

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_output_tiles", num_tiles_this_core}, {"start_id", tile_offset}});

        tile_offset += num_tiles_this_core;
    }

    Group<KernelSpec> kernels = {std::move(reader_kernel), std::move(writer_kernel)};
    Group<WorkUnitSpec> work_units;
    if (!core_group_1.ranges().empty()) {
        kernels.push_back(make_compute_kernel(COMPUTE_GROUP_1, num_tiles_per_core_group_1));
        work_units.push_back(WorkUnitSpec{
            .name = "argmax_nc_group_1", .kernels = {READER, WRITER, COMPUTE_GROUP_1}, .target_nodes = core_group_1});
    }
    if (!core_group_2.ranges().empty()) {
        kernels.push_back(make_compute_kernel(COMPUTE_GROUP_2, num_tiles_per_core_group_2));
        work_units.push_back(WorkUnitSpec{
            .name = "argmax_nc_group_2", .kernels = {READER, WRITER, COMPUTE_GROUP_2}, .target_nodes = core_group_2});
    }

    ProgramSpec spec{
        .name = "argmax_nc",
        .kernels = std::move(kernels),
        .dataflow_buffers = {std::move(src_dfb), std::move(out_dfb)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };

    // The compute kernels have no runtime args, so they need no KernelRunArgs entry.
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input},
        {OUTPUT, output},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim

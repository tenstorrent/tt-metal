// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "welford_reduce_device_operation.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <cstdint>

namespace ttnn::prim {

WelfordReducePlan WelfordReduceDeviceOperation::WelfordReduceProgramFactory::select_plan(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_arg) {
    using namespace tt;
    using namespace tt::tt_metal;

    WelfordReducePlan plan;
    const Shape& padded_shape = tensor_arg.padded_shape();
    const Shape& logical_shape = tensor_arg.logical_shape();
    plan.W = logical_shape[-1];
    plan.H = logical_shape[-2];
    plan.W_padded = padded_shape[-1];
    plan.H_padded = padded_shape[-2];
    plan.tile_height = tensor_arg.tensor_spec().tile().get_height();
    plan.tile_width = tensor_arg.tensor_spec().tile().get_width();
    TT_FATAL(
        plan.H_padded > 0 && plan.W_padded > 0 && plan.tile_height > 0 && plan.tile_width > 0,
        "Padded and tile H/W dimensions must be non-zero");
    TT_FATAL(operation_attributes.reduce_batch_size > 0, "Reduction batch size must be non-zero");

    plan.Wt = plan.W_padded / plan.tile_width;
    plan.Ht = plan.H_padded / plan.tile_height;
    plan.HtWt = plan.Ht * plan.Wt;
    plan.NC = tensor_arg.physical_volume() / (plan.H_padded * plan.W_padded);
    plan.reduce_w = operation_attributes.reduce_dim == ReduceOpDim::W;
    plan.reduce_h = operation_attributes.reduce_dim == ReduceOpDim::H;
    plan.reduce_hw = operation_attributes.reduce_dim == ReduceOpDim::HW;
    plan.reduce_batch_size = operation_attributes.reduce_batch_size;

    plan.input_format = datatype_to_dataformat_converter(tensor_arg.dtype());
    plan.output_format = datatype_to_dataformat_converter(operation_attributes.output_dtype);
    plan.input_tile_size = tile_size(plan.input_format);
    plan.output_tile_size = tile_size(plan.output_format);
    std::tie(std::ignore, std::ignore, plan.fp32_dest_acc_en, std::ignore, plan.dst_full_sync_en) =
        get_compute_kernel_config_args(tensor_arg.device()->arch(), operation_attributes.compute_kernel_config);
    plan.is_std = operation_attributes.math_op == ReduceOpMath::STD;
    const float post_mul_scaler =
        plan.is_std ? std::abs(operation_attributes.scalar) : operation_attributes.scalar * operation_attributes.scalar;
    plan.post_mul_scaler_bits = std::bit_cast<std::uint32_t>(post_mul_scaler);
    const auto arch = tensor_arg.device()->arch();
    // Compact SFPU combining handles full-width tiles. A partial final tile keeps
    // per-column statistics; the writer accumulates only its valid columns into
    // separate leaves, excluding padding from both the statistics and population.
    // Wormhole and Blackhole measurements favour compact combining even for one full tile.
    plan.use_sfpu_leaf_combine = plan.reduce_hw && (arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::WORMHOLE_B0) &&
                                 plan.fp32_dest_acc_en && plan.W >= plan.tile_width;

    plan.num_work_units =
        plan.reduce_w ? plan.NC * plan.Ht : (plan.reduce_hw ? plan.NC / plan.reduce_batch_size : plan.NC * plan.Wt);
    TT_FATAL(plan.num_work_units > 0, "Reduction must contain at least one work unit");
    if (operation_attributes.sub_core_grids.has_value()) {
        std::tie(
            plan.num_cores,
            plan.all_cores,
            plan.core_group_1,
            plan.core_group_2,
            plan.work_group_1,
            plan.work_group_2) = split_work_to_cores(*operation_attributes.sub_core_grids, plan.num_work_units);
    } else {
        std::tie(
            plan.num_cores,
            plan.all_cores,
            plan.core_group_1,
            plan.core_group_2,
            plan.work_group_1,
            plan.work_group_2) =
            split_work_to_cores(tensor_arg.device()->compute_with_storage_grid_size(), plan.num_work_units);
    }

    const std::uint32_t replay_tiles = plan.reduce_w ? plan.Wt : plan.Ht;
    // Calibrated crossovers: replay amortises its second-pass reads earlier when a core
    // processes multiple outputs than when it processes a single output.
    constexpr std::uint32_t multi_output_replay_min_tiles = 8;
    constexpr std::uint32_t single_output_replay_min_tiles = 24;
    // An HW output can replay multiple columns, including NC slices merged into
    // one output. Ht >= 16 wins across the measured core counts and dtypes on
    // Wormhole and Blackhole; Ht == 8 can lose reader run-ahead and regress
    // single-core workloads on Blackhole.
    constexpr std::uint32_t hw_multi_column_replay_min_tiles = 16;
    const bool hw_multi_column = (arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE) && plan.reduce_hw &&
                                 (plan.reduce_batch_size > 1 || plan.Wt > 1);
    const std::uint32_t replay_min_tiles =
        plan.work_group_1 > 1 || plan.work_group_2 > 1
            ? multi_output_replay_min_tiles
            : (hw_multi_column ? hw_multi_column_replay_min_tiles : single_output_replay_min_tiles);
    // Match the DFB allocations below: two output tiles (double buffering),
    // and, for HW, four FP32 partial tiles (two mean/variance pairs) plus
    // the single combined-result tile produced by the writer.
    std::uint64_t footprint =
        static_cast<std::uint64_t>(replay_tiles) * plan.input_tile_size + 2 * plan.output_tile_size;
    footprint += plan.reduce_hw ? 5 * tile_size(DataFormat::Float32) : 0;

    // Live allocator occupancy intentionally participates in planning. use_l1_replay is included in the operation
    // hash, so the streaming and replay programmes remain distinct cache entries as the available L1 span changes.
    const auto usable_l1 = ttnn::operations::core::usable_program_l1_capacity(tensor_arg.device());
    plan.use_l1_replay = replay_tiles >= replay_min_tiles && footprint < usable_l1;
    // The last tile may contain padding, but every shard needs at least one valid sample.
    const bool width_has_no_empty_tiles = plan.Wt == tt::div_up(plan.W, plan.tile_width);
    // Width groups use consecutive cores from the full grid. A custom manager can split
    // a group across sub-devices or leave some of those workers outside its partitions.
    const auto* device = tensor_arg.device();
    if ((arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::WORMHOLE_B0) && plan.reduce_w &&
        plan.input_format == DataFormat::Float32 && plan.output_format == DataFormat::Float32 &&
        plan.fp32_dest_acc_en && plan.tile_width == 32 && plan.tile_height == 32 && width_has_no_empty_tiles &&
        !operation_attributes.sub_core_grids &&
        device->get_active_sub_device_manager_id() == device->get_default_sub_device_manager_id()) {
        // At higher grid occupancy the gather cost moves the crossover to wider rows.
        constexpr std::uint32_t width_shard_low_occupancy_units = 4;
        constexpr std::uint32_t low_occupancy_min_tiles = 16;
        constexpr std::uint32_t eight_shard_min_tiles = 32;
        constexpr std::uint32_t four_shard_min_tiles = 64;

        const auto grid = device->compute_with_storage_grid_size();
        // Assign a separate core to every shard of every tile row.
        for (auto shards : {8u, 4u}) {
            const std::uint32_t min_tiles = plan.num_work_units <= width_shard_low_occupancy_units
                                                ? low_occupancy_min_tiles
                                                : (shards == 8 ? eight_shard_min_tiles : four_shard_min_tiles);
            if (plan.Wt < min_tiles || grid.x * grid.y / plan.num_work_units < shards) {
                continue;
            }
            // All cores reserve space for the longest shard, anchor, local state and gathered states.
            const auto fp32_pages = static_cast<std::uint64_t>(tt::div_up(plan.Wt, shards)) + 1 + 1 + shards;
            if (fp32_pages * plan.input_tile_size + plan.output_tile_size < usable_l1) {
                plan.width_shards = shards;
                plan.use_l1_replay = true;
                break;
            }
        }
    }
    return plan;
}

ttnn::device_operation::ProgramArtifacts
WelfordReduceDeviceOperation::WelfordReduceProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_arg,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_arg.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();
    const auto plan = select_plan(operation_attributes, tensor_arg);
    if (plan.width_shards > 1) {
        return create_parallel_width_program(plan, operation_attributes, tensor_arg, tensor_return_value);
    }
    const auto W = plan.W;
    const auto H = plan.H;
    const auto Wt = plan.Wt;
    const auto Ht = plan.Ht;
    const auto HtWt = plan.HtWt;
    const auto NC = plan.NC;
    const auto tile_height = plan.tile_height;
    const auto tile_width = plan.tile_width;
    const auto reduce_w = plan.reduce_w;
    const auto reduce_h = plan.reduce_h;
    const auto reduce_hw = plan.reduce_hw;
    const auto fp32_dest_acc_en = plan.fp32_dest_acc_en;
    const auto dst_full_sync_en = plan.dst_full_sync_en;
    const auto input_cb_data_format = plan.input_format;
    const auto input_single_tile_size = plan.input_tile_size;

    // Float32 input on the welford path requires fp32_dest_acc_en=true as a prerequisite for
    // UnpackToDest (set below). UnpackToDest is what bypasses the unpacker's
    // Float32 → TF32 truncation in SrcA; fp32_dest_acc_en provides the 32-bit DEST that
    // UnpackToDest writes into. Without fp32 DEST, UnpackToDest can't be enabled
    // and inputs are silently truncated to TF32 (10 mantissa bits) on the way through SrcA.
    TT_FATAL(
        !(input_cb_data_format == tt::DataFormat::Float32 && !fp32_dest_acc_en),
        "ttnn.std/var with Float32 input requires fp32_dest_acc_en=true in the compute kernel "
        "config; otherwise precision is silently lost in the unpacker format conversion.");

    const auto dst_cb_data_format = plan.output_format;
    const auto dst_single_tile_size = plan.output_tile_size;
    const auto is_std = plan.is_std;
    const auto post_mul_scaler_bits = plan.post_mul_scaler_bits;

    const tt_metal::distributed::MeshDevice& device = input.device();

    // Work division:
    // - W-reduce: Work is split by rows of the tile grid (NC * Ht work units).
    //   Each core processes one or more complete rows of Wt tiles.
    //   Each row of tiles is a contiguous block of Wt tiles along the W dimension (the compute kernel
    //   reduces each row of tiles to one output tile).
    // - Example: 4D tensor with shape (N=2, C=1, H=64, W=128) and assuming 32x32 tile size.
    //     Wt = 4, Ht = 2, so there are in total 2 * 1 * 4 * 2 = 16 tiles.
    //     Tiles are stored in memory in row-major order: tile 0, tile 1, tile 2,..., tile 15.
    //     tile 0 corresponds to N = 0, C = 0, Ht = 0, Wt = 0, which is simply denoted as (0, 0, 0, 0).
    //     tile 1 corresponds to (0, 0, 0, 1), and so on.
    //     Tile grid for each (N,C) slice (2 rows, 4 tiles per row):
    //
    //           Wt (tile index)
    //           0    1    2    3
    //     Ht 0 [0]  [1]  [2]  [3]   ← row 0 of the tile grid (4 tiles → reduce to 1)
    //        1 [4]  [5]  [6]  [7]   ← row 1 of the tile grid (4 tiles → reduce to 1)
    //
    //     The minimum any core will process is Wt = 4 tiles (i.e. one row of the tile grid).
    //     There are Ht = 2 rows of tiles for each (N,C) slice. Since there are N*C = 2 slices,
    //     in total, there are N * C * Ht = 2 * 1 * 2 = 4 rows of tiles to be distributed among cores.

    // - H-reduce: Similar to above, but for the H dimension. Work is split by columns of
    //   the tile grid (NC * Wt work units).
    //   Each core processes one or more complete columns of Ht tiles → 1 output tile per column.
    //
    // - HW-reduce: Work is split by output elements.
    //   An "output element" is a single output tile, which contains one scalar value that is the result
    //   of reducing all dimensions that were requested to be reduced (other tile elements are padding).
    //   Each core produces one or more output elements.
    // - Example: 5D tensor (3, 4, 8, 64, 128), 32×32 tiles, reducing dims {2, 3, 4}.
    //     The host dispatch (generic_reductions.cpp) permutes all reduction dims to the end;
    //     here the permutation is identity since dims 2,3,4 are already trailing.
    //     The last two reduction dims (3,4) become H and W.  The extra reduction dim 2
    //     (size 8) folds into the NC batch → NC = 3 × 4 × 8 = 96, reduce_batch_size = 8.
    //
    //     NC slices are laid out in row-major order of the non-H/W dims:
    //       slice  0: (0,0,0)   slice  1: (0,0,1)  ...  slice  7: (0,0,7)
    //       slice  8: (0,1,0)   slice  9: (0,1,1)  ...  slice 15: (0,1,7)
    //       ...
    //       slice 88: (2,3,0)   slice 89: (2,3,1)  ...  slice 95: (2,3,7)
    //
    //     reduce_batch_size must equal 8 (the product of extra reduction dims) because
    //     each output element must fully reduce dim 2.  Slices 0–7 are the 8 values along
    //     dim 2 for (dim0=0, dim1=0); the writer Welford-combines all 8 and writes a final
    //     variance scalar.  A smaller reduce_batch_size (e.g. 2) would only combine 2 of
    //     the 8 slices, producing a partial result.  The writer applies Bessel's
    //     correction and the compute kernel applies sqrt for std, so the
    //     intermediate Welford state (mean, M2, count) is lost — there is no
    //     way to recombine those final scalars afterwards.
    //
    //     Total work units = NC / reduce_batch_size = 96 / 8 = 12
    //     (one per (dim0, dim1) pair: 3 × 4 = 12).

    const auto reduce_batch_size = plan.reduce_batch_size;
    const auto use_sfpu_leaf_combine = plan.use_sfpu_leaf_combine;
    // Blackhole HW reductions clear DST on MATH acquisition to avoid its cross-half ZEROACC race.
    // Wormhole's normal PACK-side clear cannot race with writes to the other half's 256-row groups.
    // A single unbatched column has no next column to overlap; retain Wormhole's cheaper full sync.
    const bool compact_hw_single_buffer =
        use_sfpu_leaf_combine && device.arch() == tt::ARCH::WORMHOLE_B0 && Wt == 1 && reduce_batch_size == 1;
    const auto num_cores = plan.num_cores;
    const auto& all_cores = plan.all_cores;
    const auto& core_group_1 = plan.core_group_1;
    const auto& core_group_2 = plan.core_group_2;
    const auto num_work_units_per_core_group_1 = plan.work_group_1;
    const auto num_work_units_per_core_group_2 = plan.work_group_2;

    // ---- Program-scope resource names (drive the generated dfb:: / tensor:: tokens) ----
    // Declared function-local: this factory shares a unity-build translation unit with the reduce
    // factories, so no anonymous-namespace constants are introduced.
    const DFBSpecName IN_DFB{"in"};
    const DFBSpecName OUT_DFB{"out"};
    const DFBSpecName PARTIAL_DFB{"partial"};
    const DFBSpecName COMBINED_DFB{"combined"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};
    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName OUTPUT_TENSOR{"output"};

    ProgramSpec spec;
    spec.name = reduce_w ? "welford_reduce_w" : (reduce_hw ? "welford_reduce_hw" : "welford_reduce_h");

    // ---- Dataflow buffers ----
    // Input buffer. The unpack_modes entry below makes it UnpackToDest for FP32 input so the welford
    // SFPU intake (copy_tile / transpose_tile) reads via the precision-preserving unpack-to-DEST path
    // instead of the FPU SrcA path (which would truncate FP32 to TF32). The user scalar is applied as
    // an SFPU post-multiplication on the reduced output, not by pre-scaling the input -- see
    // post_mul_scaler below.
    constexpr std::uint32_t two_pass_streaming_cb_tiles = 8;
    const std::uint32_t two_pass_l1_replay_tiles = reduce_w ? Wt : Ht;
    const bool two_pass_l1_replay = plan.use_l1_replay;
    const std::uint32_t input_tiles_per_cb =
        two_pass_l1_replay ? two_pass_l1_replay_tiles : two_pass_streaming_cb_tiles;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = IN_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = input_tiles_per_cb,
        .data_format_metadata = input_cb_data_format,
    });

    constexpr uint32_t output_tiles_per_cb = 2;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = dst_single_tile_size,
        .num_entries = output_tiles_per_cb,
        .data_format_metadata = dst_cb_data_format,
    });

    // partial: HW-reduce only -- holds per-column mean+var tile pairs
    // from the compute kernel, consumed by the writer kernel.
    // Uses Float32 format to preserve precision from DST accumulators.
    constexpr auto combined_cb_data_format = tt::DataFormat::Float32;
    if (reduce_hw) {
        tt::DataFormat partial_cb_data_format = tt::DataFormat::Float32;
        // Reserve space for 4 tiles to enable double buffering (since compute kernel packs 2 tiles at a time).
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = PARTIAL_DFB,
            .entry_size = tt::tile_size(partial_cb_data_format),
            .num_entries = 4,
            .data_format_metadata = partial_cb_data_format,
        });

        // combined: HW-reduce only -- holds the combined scalar result
        // (one tile per output) written by the writer kernel after W-combining
        // all per-column partials and applying Bessel's correction.
        // The compute kernel reads this tile, applies sqrt_tile for std, and
        // re-packs it to the output buffer in the correct output data format (the packer
        // hardware is required for BFLOAT8_B conversion).
        // Scalars can change on a cache hit. Keep FP32 even for BF16 variance
        // until the runtime post-multiplier has been applied, before output rounding.
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = COMBINED_DFB,
            .entry_size = tt::tile_size(combined_cb_data_format),
            .num_entries = 1,
            .data_format_metadata = combined_cb_data_format,
        });
    }

    // ---- Tensor parameters (replace the buffer-address RTA + TensorAccessorArgs plumbing) ----
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT_TENSOR, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT_TENSOR, .spec = output.tensor_spec()});

    std::map<std::string, std::string> reduce_defines =
        reduce_op_utils::get_defines(operation_attributes.math_op, operation_attributes.reduce_dim);
    reduce_defines["ENABLE_FP32_DEST_ACC"] = fp32_dest_acc_en ? "1" : "0";
    reduce_defines["DST_SYNC_FULL"] = compact_hw_single_buffer || dst_full_sync_en ? "1" : "0";
    reduce_defines["WELFORD_TWO_PASS"] = "1";
    reduce_defines["WELFORD_TWO_PASS_STREAMING_CB_TILES"] = std::to_string(two_pass_streaming_cb_tiles);
    if (two_pass_l1_replay) {
        reduce_defines["WELFORD_TWO_PASS_L1_REPLAY"] = "1";
    }
    if (use_sfpu_leaf_combine) {
        reduce_defines["WELFORD_SFPU_LEAF_COMBINE"] = "1";
    }

    const std::uint32_t two_pass_reduce_size = reduce_w ? W : H;
    TT_FATAL(two_pass_reduce_size > 0, "Two-pass statistics require a non-zero reduction dimension");
    if (operation_attributes.correction) {
        // HW applies Bessel's correction after combining columns and batches;
        // its per-column variance still divides by H, which may validly be 1.
        const std::uint64_t corrected_population =
            reduce_hw ? static_cast<std::uint64_t>(H) * W * reduce_batch_size : two_pass_reduce_size;
        TT_FATAL(
            corrected_population >= 2,
            "Bessel's correction requires at least 2 elements across the reduction dimensions, got {}",
            corrected_population);
    }
    const std::uint32_t two_pass_variance_divisor =
        reduce_hw ? H : (operation_attributes.correction ? two_pass_reduce_size - 1 : two_pass_reduce_size);
    const std::uint32_t two_pass_mean_reciprocal =
        std::bit_cast<std::uint32_t>(1.0f / static_cast<float>(two_pass_reduce_size));
    const std::uint32_t two_pass_variance_reciprocal =
        std::bit_cast<std::uint32_t>(1.0f / static_cast<float>(two_pass_variance_divisor));

    // --- Reader kernel ---
    std::string reader_source;
    KernelSpec::CompileTimeArgs reader_ct_args;
    Group<std::string> reader_rta_names;
    if (reduce_h || reduce_hw) {
        // H-reduce and HW-reduce: column-partitioned reader reads tiles column by column.
        // Welford processes one column at a time (SFPU can only track one running
        // mean/M2 state), so the reader must deliver tiles in strict column-major
        // order: all Ht tiles of column 0, then all Ht tiles of column 1, etc.
        // enable_fp32_sfpu=0: Welford never uses the fp32-SFPU reduce path (use_welford=1 forces
        // row_chunk=1). The arg keeps this reader's CT-arg set in lockstep with the reduce factories.
        reader_source =
            "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/dataflow/"
            "reader_unary_transpose_wh_universal_input_cols_partitioned.cpp";
        reader_ct_args = {
            {"Ht", Ht},
            {"Wt", Wt},
            {"HtWt", HtWt},
            {"use_welford", 1u},
            {"enable_fp32_sfpu", 0u},
            // The two-pass reader uses its own streaming/replay batching policy.
            {"tiles_per_batch", 1u},
            // Two-pass never splits the H axis; {1, Ht} selects the reader's un-split path.
            {"num_h_slices", 1u},
            {"slice_Ht", Ht},
        };
        reader_rta_names = {"col_start_tile_id", "curr_col_in_batch", "num_cols"};
    } else {
        // W-reduce: sequential reader reads tiles row by row.
        reader_source =
            "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/dataflow/"
            "reader_unary_reduce_universal_twopass_start_id.cpp";
        reader_ct_args = {{"Wt", Wt}};
        reader_rta_names = {"num_tiles", "start_id"};
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = reader_source,
        .compiler_options = {.defines = KernelSpec::CompilerOptions::Defines(reduce_defines)},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB,
            .accessor_name = "in0",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT_TENSOR, .accessor_name = "src"}},
        .compile_time_args = std::move(reader_ct_args),
        .runtime_arg_schema = {.runtime_arg_names = std::move(reader_rta_names)},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    // --- Writer kernel ---
    std::string writer_source;
    KernelSpec::CompileTimeArgs writer_ct_args;
    Group<std::string> writer_rta_names;
    Group<DFBBinding> writer_dfb_bindings;
    KernelSpec::CompilerOptions::Defines writer_defines;

    if (reduce_hw) {
        // HW-reduce: custom writer that combines partial stats and constructs the output tile.
        writer_source =
            "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/dataflow/"
            "writer_welford_hw.cpp";
        writer_ct_args = {
            {"Wt", Wt},
            {"W", W},
            {"tile_width", tile_width},
            {"H", H},
            {"correction", static_cast<uint32_t>(operation_attributes.correction)},
            {"reduce_batch_size", reduce_batch_size},
        };
        writer_rta_names = {"NC_per_core", "output_tile_start_id"};
        writer_dfb_bindings = {
            DFBBinding{
                .dfb_spec_name = PARTIAL_DFB,
                .accessor_name = "partial",
                .endpoint_type = DFBEndpointType::CONSUMER,
            },
            // The writer *produces* the combined scalar entry that compute reads back — the reverse
            // of the usual writer direction.
            DFBBinding{
                .dfb_spec_name = COMBINED_DFB,
                .accessor_name = "combined",
                .endpoint_type = DFBEndpointType::PRODUCER,
            },
            DFBBinding{
                .dfb_spec_name = OUT_DFB,
                .accessor_name = "out",
                .endpoint_type = DFBEndpointType::CONSUMER,
            },
        };
        if (use_sfpu_leaf_combine) {
            writer_defines.emplace("WELFORD_SFPU_LEAF_COMBINE", "1");
        }
    } else {
        // W-reduce and H-reduce: generic tile writer — the Metal 2.0 fork of the eltwise/unary
        // writer. Its binding vocabulary (dfb::out, tensor::dst, RTAs num_pages / start_id) is the
        // fork's, not this op's.
        writer_source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_metal2.cpp";
        writer_rta_names = {"num_pages", "start_id"};
        writer_dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }};
        writer_defines = KernelSpec::CompilerOptions::Defines(reduce_defines);
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = writer_source,
        .compiler_options = {.defines = std::move(writer_defines)},
        .dfb_bindings = std::move(writer_dfb_bindings),
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT_TENSOR, .accessor_name = "dst"}},
        .compile_time_args = std::move(writer_ct_args),
        .runtime_arg_schema = {.runtime_arg_names = std::move(writer_rta_names)},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    // --- Compute kernels ---
    std::string compute_kernel;
    KernelSpec::CompileTimeArgs compute_ct_args;
    std::string compute_rta_name;
    const Group<std::string> compute_common_rta_names = {"post_mul_scaler_bits"};

    if (reduce_hw) {
        compute_ct_args = {
            {"Ht", Ht},
            {"H", H},
            {"tile_height", tile_height},
            {"Wt", Wt},
            {"W", W},
            {"tile_width", tile_width},
            {"reduce_batch_size", reduce_batch_size},
            {"is_std", static_cast<uint32_t>(is_std)},
            {"two_pass_mean_reciprocal", two_pass_mean_reciprocal},
            {"two_pass_variance_reciprocal", two_pass_variance_reciprocal},
        };
        compute_kernel = "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_hw.cpp";
        compute_rta_name = "NC_per_core";
    } else {
        compute_ct_args = {
            {reduce_w ? "Wt" : "Ht", reduce_w ? Wt : Ht},
            {reduce_w ? "W" : "H", reduce_w ? W : H},
            {reduce_w ? "tile_width" : "tile_height", reduce_w ? tile_width : tile_height},
            {"is_std", static_cast<uint32_t>(is_std)},
            {"two_pass_mean_reciprocal", two_pass_mean_reciprocal},
            {"two_pass_variance_reciprocal", two_pass_variance_reciprocal},
        };
        // For W-reduce parallel path: add args needed by parallel kernel
        if (reduce_w && num_cores > 1) {
            compute_ct_args["num_cores_in_group"] = num_cores;
            compute_ct_args["total_Wt"] = Wt;
        }
        compute_kernel = reduce_w
                             ? (num_cores > 1
                                  ? "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_w_parallel.cpp"
                                  : "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_w.cpp")
                             : "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/welford_reduce_h.cpp";
        compute_rta_name = reduce_w ? "NCHt" : "NCWt";
    }

    // Legacy resolved a TTNN ComputeKernelConfig but forwarded only math_fidelity,
    // fp32_dest_acc_en and unpack_to_dest_mode onto ComputeConfigDescriptor, leaving
    // math_approx_mode and dst_full_sync_en at the *Metal* descriptor defaults (both false).
    // Preserve that policy outside the compact HW combine: the TTNN helper would otherwise carry the caller's
    // math_approx_mode into sfpu_precision_mode and the caller's dst_full_sync_en into double_buffer_dest, silently
    // changing precision / Dest buffering. (DST_SYNC_FULL is still passed as a *define*, exactly as
    // legacy did.)
    auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
    compute_hw.sfpu_precision_mode = Precision::Precise;  // legacy math_approx_mode = false
    compute_hw.double_buffer_dest = !compact_hw_single_buffer;
    // For Float32 input with fp32_dest_acc_en, force unpack-to-dest so that
    // the unpacker writes full fp32 to DEST instead of routing through SrcA, which would
    // downcast to TF32, losing precision and even leading to large-mean fp32 variance
    // silently collapsing to ~0 due to TF32 truncation wiping the bits that are different
    // between nearby samples.
    //
    // Apply this to every Float32 buffer the compute kernel reads back via copy_tile /
    // transpose_tile:
    //   - Input: needed on all three reduction paths (H, W, HW) with FP32 input. The Welford
    //     SFPU intake reads it directly via copy_tile/transpose_tile, so UnpackToDest
    //     preserves the full FP32 into DEST (there is no input pre-scaling -- see post_mul_scaler).
    //   - HW-reduce only: combined -- the variance tile is read back after the
    //     writer-side cross-core re-reduction.
    if (input_cb_data_format == tt::DataFormat::Float32) {
        compute_hw.unpack_modes.emplace(IN_DFB, UnpackMode::UnpackToDest);
    }
    if (reduce_hw && fp32_dest_acc_en) {
        compute_hw.unpack_modes.emplace(COMBINED_DFB, UnpackMode::UnpackToDest);
    }
    // Legacy left every other entry at Default (= UnpackToSrc). Metal 2.0 nonetheless requires an
    // explicit mode for every Float32 buffer this kernel consumes under a 32-bit Dest register,
    // so state the legacy value for those.
    auto require_explicit_unpack_mode = [&](const DFBSpecName& name, tt::DataFormat format) {
        if (fp32_dest_acc_en && format == tt::DataFormat::Float32) {
            compute_hw.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
        }
    };
    require_explicit_unpack_mode(IN_DFB, input_cb_data_format);
    if (reduce_hw) {
        require_explicit_unpack_mode(COMBINED_DFB, combined_cb_data_format);
    }

    auto make_compute = [&](const KernelSpecName& unique_id) {
        Group<DFBBinding> dfb_bindings = {
            DFBBinding{
                .dfb_spec_name = IN_DFB,
                .accessor_name = "in",
                .endpoint_type = DFBEndpointType::CONSUMER,
            },
            DFBBinding{
                .dfb_spec_name = OUT_DFB,
                .accessor_name = "out",
                .endpoint_type = DFBEndpointType::PRODUCER,
            },
        };
        if (reduce_hw) {
            dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = PARTIAL_DFB,
                .accessor_name = "partial",
                .endpoint_type = DFBEndpointType::PRODUCER,
            });
            dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = COMBINED_DFB,
                .accessor_name = "combined",
                .endpoint_type = DFBEndpointType::CONSUMER,
            });
        }
        return KernelSpec{
            .unique_id = unique_id,
            .source = compute_kernel,
            // O3 is legacy ComputeConfig's default; Metal 2.0's CompilerOptions defaults to O2, so
            // the level has to be stated explicitly to keep the compute kernel where it was.
            .compiler_options =
                {.defines = KernelSpec::CompilerOptions::Defines(reduce_defines),
                 .opt_level = tt::tt_metal::KernelBuildOptLevel::O3},
            .dfb_bindings = std::move(dfb_bindings),
            .compile_time_args = compute_ct_args,
            .runtime_arg_schema =
                {.runtime_arg_names = {compute_rta_name}, .common_runtime_arg_names = compute_common_rta_names},
            .hw_config = compute_hw,
        };
    };

    spec.kernels.push_back(make_compute(COMPUTE_G1));
    const bool has_core_group_2 = !core_group_2.ranges().empty();
    if (has_core_group_2) {
        spec.kernels.push_back(make_compute(COMPUTE_G2));
    }

    // ---- Work units (placement) ----
    // Reader and writer belong to both work units, so their derived node set is the union of the two
    // core groups (the legacy `all_cores`), while each core group hosts its own compute instance.
    spec.work_units.push_back(
        WorkUnitSpec{.name = "wu_g1", .kernels = {READER, WRITER, COMPUTE_G1}, .target_nodes = core_group_1});
    if (has_core_group_2) {
        spec.work_units.push_back(
            WorkUnitSpec{.name = "wu_g2", .kernels = {READER, WRITER, COMPUTE_G2}, .target_nodes = core_group_2});
    }

    // --- Runtime args per node ---
    std::vector<CoreCoord> cores;
    if (operation_attributes.sub_core_grids.has_value()) {
        for (const auto& range : all_cores.ranges()) {
            for (int y = range.start_coord.y; y <= range.end_coord.y; ++y) {
                for (int x = range.start_coord.x; x <= range.end_coord.x; ++x) {
                    cores.emplace_back(x, y);
                }
            }
        }
    } else {
        const auto compute_grid = device.compute_with_storage_grid_size();
        cores = grid_to_cores(num_cores, compute_grid.x, compute_grid.y, false);
    }

    ProgramRunArgs run_args;
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_g1_run_args{.kernel = COMPUTE_G1};
    KernelRunArgs compute_g2_run_args{.kernel = COMPUTE_G2};

    auto add_compute_rta = [&](bool in_g1, const CoreCoord& core, uint32_t value) {
        AddRuntimeArgsForNode(
            (in_g1 ? compute_g1_run_args : compute_g2_run_args).runtime_arg_values, core, {{compute_rta_name, value}});
    };

    if (reduce_w) {
        // W-reduce: each work unit is one row of Wt tiles
        uint32_t input_tiles_offset = 0;
        uint32_t output_tiles_offset = 0;
        // For parallel path: NC slices per core (same for all cores in single-group case)
        const uint32_t nc_slices_per_core = NC / num_cores;
        uint32_t my_Wt_per_core = num_cores == 1 ? Wt : (Wt + num_cores - 1) / num_cores;
        for (uint32_t i = 0; i < num_cores; ++i) {
            const CoreCoord& core = cores[i];
            uint32_t num_work_units_per_core = 0;
            bool in_g1 = core_group_1.contains(core);
            if (in_g1) {
                num_work_units_per_core = num_work_units_per_core_group_1;
            } else if (core_group_2.contains(core)) {
                num_work_units_per_core = num_work_units_per_core_group_2;
            } else {
                TT_THROW("Core not in specified core ranges");
            }
            uint32_t num_input_tiles_per_core = num_work_units_per_core * Wt;
            uint32_t num_output_tiles_per_core = num_work_units_per_core;
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_tiles", num_input_tiles_per_core}, {"start_id", input_tiles_offset}});
            add_compute_rta(in_g1, core, num_work_units_per_core);
            // For parallel W-reduce: add additional RTAs
            if (num_cores > 1) {
                AddRuntimeArgsForNode(
                    (in_g1 ? compute_g1_run_args : compute_g2_run_args).runtime_arg_values,
                    core,
                    {{"NC_per_core", nc_slices_per_core},
                     {"my_Wt", my_Wt_per_core},
                     {"total_Wt", Wt},
                     {"num_cores_in_group", num_cores}});
            }
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_pages", num_output_tiles_per_core}, {"start_id", output_tiles_offset}});
            input_tiles_offset += num_input_tiles_per_core;
            output_tiles_offset += num_output_tiles_per_core;
        }
    } else if (reduce_hw) {
        // HW-reduce: each work unit is one output element, produced from
        // reduce_batch_size consecutive NC slices (Ht * Wt tiles each).
        // Reader uses the column-partitioned reader with
        // num_cols = Wt * nc_slices_per_core so the compute kernel's
        // for wt: for ht: loop order sees column-major tile order.
        TT_FATAL(Wt != 0, "Width in tiles (Wt) must be non-zero (W={}, tile_width={})", W, tile_width);
        TT_FATAL(
            NC % reduce_batch_size == 0, "NC ({}) must be divisible by reduce_batch_size ({})", NC, reduce_batch_size);
        uint32_t nc_slice_offset = 0;
        uint32_t output_offset = 0;
        for (uint32_t i = 0; i < num_cores; ++i) {
            const CoreCoord& core = cores[i];
            uint32_t num_outputs_per_core = 0;
            bool in_g1 = core_group_1.contains(core);
            if (in_g1) {
                num_outputs_per_core = num_work_units_per_core_group_1;
            } else if (core_group_2.contains(core)) {
                num_outputs_per_core = num_work_units_per_core_group_2;
            } else {
                TT_THROW("Core not in specified core ranges");
            }
            // Total NC slices this core will process
            uint32_t nc_slices_per_core = num_outputs_per_core * reduce_batch_size;
            // Reader: read all columns for all NC slices assigned to this core.
            uint32_t num_cols = Wt * nc_slices_per_core;
            uint32_t col_start_tile_id = nc_slice_offset * HtWt;
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"col_start_tile_id", col_start_tile_id}, {"curr_col_in_batch", 0u}, {"num_cols", num_cols}});
            // Compute: runtime arg is total NC slices (not num_outputs).
            add_compute_rta(in_g1, core, nc_slices_per_core);
            // Writer: NC_per_core is total NC slices; the writer uses reduce_batch_size
            // (compile-time) to determine how many to group per output.
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"NC_per_core", nc_slices_per_core}, {"output_tile_start_id", output_offset}});
            nc_slice_offset += nc_slices_per_core;
            output_offset += num_outputs_per_core;
        }
    } else {
        // H-reduce: each work unit is one column of Ht tiles
        TT_FATAL(Wt != 0, "Width in tiles (Wt) must be non-zero (W={}, tile_width={})", W, tile_width);
        uint32_t num_cols_read = 0;
        for (uint32_t i = 0; i < num_cores; ++i) {
            const CoreCoord& core = cores[i];
            uint32_t num_cols_per_core = 0;
            bool in_g1 = core_group_1.contains(core);
            if (in_g1) {
                num_cols_per_core = num_work_units_per_core_group_1;
            } else if (core_group_2.contains(core)) {
                num_cols_per_core = num_work_units_per_core_group_2;
            } else {
                TT_THROW("Core not in specified core ranges");
            }
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"col_start_tile_id", (num_cols_read / Wt * HtWt) + (num_cols_read % Wt)},
                 {"curr_col_in_batch", num_cols_read % Wt},
                 {"num_cols", num_cols_per_core}});
            add_compute_rta(in_g1, core, num_cols_per_core);
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_pages", num_cols_per_core}, {"start_id", num_cols_read}});
            num_cols_read += num_cols_per_core;
        }
    }

    const KernelRunArgs::CommonRuntimeArgValues compute_common_args{{"post_mul_scaler_bits", post_mul_scaler_bits}};
    compute_g1_run_args.common_runtime_arg_values = compute_common_args;
    compute_g2_run_args.common_runtime_arg_values = compute_common_args;

    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_g1_run_args));
    if (has_core_group_2) {
        run_args.kernel_run_args.push_back(std::move(compute_g2_run_args));
    }

    run_args.tensor_args.emplace(INPUT_TENSOR, TensorArgument{input});
    run_args.tensor_args.emplace(OUTPUT_TENSOR, TensorArgument{output});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

tt::tt_metal::ProgramRunArgs WelfordReduceDeviceOperation::WelfordReduceProgramFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_arg,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    using namespace tt::tt_metal;
    const auto& input = tensor_arg.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();

    // Names must match create_program_artifacts.
    const KernelSpecName COMPUTE_G1{"compute_g1"};
    const KernelSpecName COMPUTE_G2{"compute_g2"};
    const TensorParamName INPUT_TENSOR{"input"};
    const TensorParamName OUTPUT_TENSOR{"output"};

    const bool is_std = operation_attributes.math_op == ReduceOpMath::STD;
    const float post_mul_scaler =
        is_std ? std::abs(operation_attributes.scalar) : operation_attributes.scalar * operation_attributes.scalar;

    // compute_program_hash excludes the scalar, so a cache hit must re-apply it.
    ProgramRunArgs params;

    const KernelRunArgs::CommonRuntimeArgValues compute_common_args{
        {"post_mul_scaler_bits", std::bit_cast<uint32_t>(post_mul_scaler)}};
    params.kernel_run_args.push_back(
        KernelRunArgs{.kernel = COMPUTE_G1, .common_runtime_arg_values = compute_common_args});
    const auto plan = select_plan(operation_attributes, tensor_arg);
    if (plan.width_shards == 1 && !plan.core_group_2.ranges().empty()) {
        params.kernel_run_args.push_back(
            KernelRunArgs{.kernel = COMPUTE_G2, .common_runtime_arg_values = compute_common_args});
    }

    params.tensor_args.emplace(INPUT_TENSOR, TensorArgument{input});
    params.tensor_args.emplace(OUTPUT_TENSOR, TensorArgument{output});
    return params;
}

}  // namespace ttnn::prim

// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_device_operation.hpp"
#include "groupnorm_program_utils.hpp"
#include "kernels/groupnorm_constants.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <string>
#include <optional>
#include <vector>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/math.hpp"

using uint32_t = std::uint32_t;
using namespace tt::tt_metal;

namespace ttnn::prim {

ttnn::device_operation::ProgramArtifacts
GroupNormDeviceOperation::GroupNormNoMcastProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& a = tensor_args.input;
    const auto& gamma = tensor_args.gamma;
    const auto& beta = tensor_args.beta;
    const auto& input_mask = tensor_args.input_mask;
    auto& output = tensor_return_value;

    const uint32_t tile_height = a.tensor_spec().tile().get_height();
    const uint32_t tile_width = a.tensor_spec().tile().get_width();
    const uint32_t tile_hw = a.tensor_spec().tile().get_tile_hw();

    const auto& program_config = std::get<GroupNormMultiCoreProgramConfig>(operation_attributes.program_config);
    float eps = operation_attributes.eps;
    uint32_t num_groups = operation_attributes.num_groups;
    uint32_t num_batches = a.padded_shape()[0];
    DataType im_data_format = program_config.im_data_format;
    CoreCoord grid_size = program_config.compute_with_storage_grid_size;
    uint32_t num_out_blocks = program_config.num_out_blocks;
    bool use_welford = operation_attributes.use_welford;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(a.device()->arch(), compute_kernel_config);

    if (gamma.has_value()) {
        TT_FATAL(gamma.value().layout() == Layout::ROW_MAJOR, "Gamma tensor must have ROW_MAJOR layout");
    }
    if (beta.has_value()) {
        TT_FATAL(beta.value().layout() == Layout::ROW_MAJOR, "Beta tensor must have ROW_MAJOR layout");
    }

    uint32_t groupnorm_mode =
        static_cast<uint32_t>(use_welford ? GroupNormMode::TWO_PASS : GroupNormMode::TILE_REDUCTION);

    // convert data format
    tt::DataFormat in_data_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());
    tt::DataFormat out_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    tt::DataFormat dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(im_data_format);
    // fp32 stats DFBs (welford + fp32 DEST): reader kernels combine mean/variance as fp32, not bf16.
    const bool stats_is_fp32 = dfb_data_format == tt::DataFormat::Float32;
    tt::DataFormat gamma_beta_dfb_data_format = tt::DataFormat::Float16_b;
    if (gamma.has_value()) {
        gamma_beta_dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(gamma.value().dtype());
    }
    if (beta.has_value()) {
        gamma_beta_dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(beta.value().dtype());
    }
    tt::DataFormat in_mask_dfb_data_format =
        input_mask.has_value() ? tt::tt_metal::datatype_to_dataformat_converter(input_mask.value().dtype())
                               : tt::DataFormat::Float16_b;
    TT_FATAL(
        out_data_format == in_data_format,
        "input: {} and output: {} must be the same data format",
        in_data_format,
        out_data_format);
    // datum size follows the dtype (out==in, enforced above); a bf16 hardcode would halve fp32 strides.
    uint32_t datum_size_bytes = output.element_size();

    // tile sizes
    uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    uint32_t single_tile_size = tt::tile_size(dfb_data_format);
    uint32_t out_single_tile_size = tt::tile_size(out_data_format);
    uint32_t gamma_beta_single_tile_size = tt::tile_size(gamma_beta_dfb_data_format);
    uint32_t in_mask_single_tile_size = tt::tile_size(in_mask_dfb_data_format);
    // eps is delivered as a bf16 scalar (generate_bcast_col_scalar packs the top 16 bits), so its DFB
    // stays bf16 even with fp32 stats; add_tiles(dfb_ex_global, dfb_eps) then runs mixed fp32/bf16.
    const tt::DataFormat eps_dfb_data_format = tt::DataFormat::Float16_b;
    const uint32_t eps_single_tile_size = tt::tile_size(eps_dfb_data_format);

    MeshDevice* device = a.device();

    // tensor shape
    const auto& shape = a.padded_shape();
    const uint32_t H = shape[1] * shape[2] * num_batches;
    const uint32_t W = shape[3];
    // Logical channel count: defines the groups. W (padded) only sizes the tiles.
    const uint32_t C = a.logical_shape()[3];

    // Compute optimal core grid
    TT_FATAL(W % tile_width == 0, "W (channels): {} must be divisible by {}", W, tile_width);
    TT_FATAL(C % num_groups == 0, "C (channels): {} must be divisible by num_groups: {}", C, num_groups);
    const auto geometry =
        derive_groupnorm_interleaved_geometry(H, W, C, num_batches, num_groups, grid_size, tile_height, tile_width);
    TT_FATAL(
        geometry.num_virtual_cols > 0,
        "No valid virtual column count for W={}, num_groups={}, grid_x={}, and tile_width={}",
        W,
        num_groups,
        grid_size.x,
        tile_width);
    TT_FATAL(geometry.num_virtual_rows > 0, "The GroupNorm core grid must contain at least one virtual row");

    TT_FATAL(
        geometry.height_tiles >= geometry.num_virtual_rows,
        "Height in tiles (Ht={}) must be >= num_virtual_rows ({}). "
        "The core grid (x={}, y={}) is too large for the input spatial dimensions (H={}). "
        "Use a smaller core_grid or increase the input spatial size.",
        geometry.height_tiles,
        geometry.num_virtual_rows,
        grid_size.x,
        grid_size.y,
        H);
    TT_FATAL(
        geometry.height_tiles % geometry.num_virtual_rows == 0,
        "Height in tiles (Ht={}) must be divisible by num_virtual_rows ({}). "
        "Remainder tiles would be silently dropped, producing incorrect results. "
        "core_grid=({},{}), num_virtual_cols={}, rows_per_y={}.",
        geometry.height_tiles,
        geometry.num_virtual_rows,
        grid_size.x,
        grid_size.y,
        geometry.num_virtual_cols,
        grid_size.x / geometry.num_virtual_cols);
    if (!geometry.equal_batches_per_core) {
        TT_FATAL(
            geometry.height_tiles % num_batches == 0,
            "Ht ({}) needs to be divisible by the number of batches ({})",
            geometry.height_tiles,
            num_batches);
    }
    TT_FATAL(geometry.valid, "Failed to derive a valid interleaved GroupNorm geometry");

    const uint32_t Ht = geometry.height_tiles;
    const uint32_t Wt = geometry.width_tiles;
    const uint32_t num_virtual_cols = geometry.num_virtual_cols;
    const uint32_t num_actual_cols = geometry.num_actual_cols;
    const uint32_t num_actual_rows = geometry.num_actual_rows;
    const uint32_t num_virtual_rows = geometry.num_virtual_rows;
    const uint32_t num_cores = geometry.num_cores;
    const uint32_t per_core_Mt_group_1 = geometry.per_core_height_tiles_group_1;
    const uint32_t per_core_M_group_1 = geometry.per_core_height_group_1;
    const uint32_t per_core_Mt_group_2 = geometry.per_core_height_tiles_group_2;
    const uint32_t per_core_M_group_2 = geometry.per_core_height_group_2;
    const uint32_t per_core_N = geometry.per_core_width;
    const uint32_t per_core_Nt = geometry.per_core_width_tiles;
    const uint32_t num_channels_per_group = geometry.channels_per_group;
    const uint32_t num_channels_per_group_mod_tile_w = geometry.channels_per_group_mod_tile_width;
    const uint32_t num_shards_r = geometry.num_row_shards;
    const uint32_t num_cores_per_batch = geometry.num_cores_per_batch;
    const uint32_t num_shards_c = geometry.num_col_shards;
    const uint32_t num_cores_per_group = geometry.num_cores_per_group;
    const uint32_t num_batches_per_core_group_1 = geometry.batches_per_core_group_1;
    const uint32_t num_batches_per_core_group_2 = geometry.batches_per_core_group_2;
    const uint32_t num_groups_per_core = geometry.groups_per_core;
    const bool row_wise = false;
    auto all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, grid_size, row_wise);

    TT_FATAL(
        (!use_welford) || (num_groups_per_core <= 16),
        "num_groups_per_core ({}) must be <= 16 when use_welfords is true. Increase the width of core grid to address "
        "this.",
        num_groups_per_core);

    // -1 sentinel from GroupNormMultiCoreProgramConfig means "auto select".
    // Any other value is taken as an explicit user choice and validated below.
    const bool auto_num_out_blocks = num_out_blocks == static_cast<uint32_t>(-1);
    const auto interleaved_plan = GroupNormDeviceOperation::select_interleaved_plan(operation_attributes, tensor_args);
    if (auto_num_out_blocks) {
        // The Welford plan may raise the heuristic count so that the input fits in L1.
        num_out_blocks = interleaved_plan.num_out_blocks.value_or(
            groupnorm_heuristic_num_out_blocks(shape[1] * shape[2] * shape[3], num_virtual_cols * num_virtual_rows));
    }

    // subblock
    const uint32_t num_rows_per_batch_per_core_group_1 = geometry.rows_per_batch_per_core_group_1;
    const uint32_t num_rows_per_batch_per_core_group_2 = geometry.rows_per_batch_per_core_group_2;
    const uint32_t block_wt = geometry.block_width_tiles;
    const uint32_t num_groups_per_reset = geometry.num_groups_per_reset;
    const uint32_t block_ht_group_1 = geometry.block_height_tiles_group_1;
    const uint32_t block_ht_group_2 = geometry.block_height_tiles_group_2;
    // The statistics loops in the compute kernel fill subblock_wt tiles in one DEST acquire; FP32 DEST
    // has room for four tiles under half sync (same bound as the sharded factory).
    uint32_t subblock_wt = get_max_subblock(block_wt, fp32_dest_acc_en && !dst_full_sync_en ? 4 : 8);
    uint32_t num_subblocks_w = block_wt / subblock_wt;
    const uint32_t block_wt_last = geometry.last_block_width_tiles;
    const bool equal_batches_per_core = geometry.equal_batches_per_core;
    const uint32_t last_row_with_extra_batch = geometry.last_row_with_extra_batch;

    TT_FATAL(
        block_ht_group_1 > 0,
        "block_h (tile height per core per batch) for group 1 is 0. The core grid is too large for the input spatial "
        "dimensions. per_core_Mt={}, num_batches_per_core={}, grid=({},{}), Ht={}.",
        per_core_Mt_group_1,
        num_batches_per_core_group_1,
        grid_size.x,
        grid_size.y,
        Ht);
    if (!equal_batches_per_core) {
        TT_FATAL(
            block_ht_group_2 > 0,
            "block_h (tile height per core per batch) for group 2 is 0. The core grid is too large for the input "
            "spatial dimensions. per_core_Mt={}, num_batches_per_core={}, grid=({},{}), Ht={}.",
            per_core_Mt_group_2,
            num_batches_per_core_group_2,
            grid_size.x,
            grid_size.y,
            Ht);
    }
    if (auto_num_out_blocks && !use_welford && !fp32_dest_acc_en) {
        num_out_blocks = groupnorm_bf16_num_out_blocks(num_out_blocks, block_ht_group_1, block_wt);
    }

    // Groups that straddle tiles need out_block_h == 1, or the untilize corrupts later tile-rows.
    if (!use_welford && output.layout() == Layout::ROW_MAJOR && block_wt_last != block_wt) {
        log_warning(
            tt::LogOp,
            "group_norm: ROW_MAJOR output with tile-straddling groups requires out_block_h==1; overriding "
            "requested num_out_blocks={} with {}.",
            num_out_blocks,
            block_ht_group_1);
        num_out_blocks = block_ht_group_1;
    }

    TT_FATAL(
        num_out_blocks > 0 && num_out_blocks <= block_ht_group_1,
        "num_out_blocks ({}) must be in [1, block_h ({})]. "
        "Reduce num_out_blocks or increase input spatial dimensions.",
        num_out_blocks,
        block_ht_group_1);
    if (!equal_batches_per_core && block_ht_group_2 > 0) {
        TT_FATAL(
            num_out_blocks <= block_ht_group_2,
            "num_out_blocks ({}) must be <= block_h_group_2 ({}).",
            num_out_blocks,
            block_ht_group_2);
    }

    // shard shape per core
    uint32_t per_core_N_bytes_padded = tt::round_up(per_core_N * datum_size_bytes, output.mesh_buffer().alignment());
    bool reader_repack_output = (per_core_N % tile_width) != 0;
    bool tilize_in = a.layout() == Layout::ROW_MAJOR;
    bool untilize_out = output.layout() == Layout::ROW_MAJOR;

    const bool use_sfpu_local_combine =
        groupnorm_use_sfpu_local_combine(use_welford, device->arch(), fp32_dest_acc_en, tile_width);

    // Float32 input requires fp32_dest_acc_en=true on both GroupNorm paths:
    //  - Welford: prerequisite for UnpackToDestFp32 (set below), which bypasses the unpacker's
    //    Float32 → TF32 truncation in SrcA; fp32_dest_acc_en provides the 32-bit DEST that
    //    UnpackToDestFp32 writes into.
    //  - Legacy (non-welford): intermediates are stored fp32 (im_data_format=Float32) and
    //    accumulated in the fp32 DEST register, which requires fp32_dest_acc_en.
    // Without fp32_dest_acc_en the DEST register is bfloat16, so accumulated/intermediate results are
    // silently rounded to bf16 (7 mantissa bits) and UnpackToDestFp32 cannot be enabled. (SrcA's TF32
    // rounding on FPU operands is separate and applies regardless of this flag.)
    TT_FATAL(
        !(in_data_format == tt::DataFormat::Float32 && !fp32_dest_acc_en),
        "group_norm with Float32 input requires fp32_dest_acc_en=true in the compute kernel config; "
        "otherwise the DEST accumulator is bfloat16 and intermediate/accumulated results are silently "
        "rounded to bf16.");

    // FP32 statistics intake uses UnpackToDestFp32 so transpose preserves the full mantissa.
    const bool welford_unpack_fp32_active =
        use_welford && fp32_dest_acc_en && in_data_format == tt::DataFormat::Float32;

    // welford_fp32_alias is the non-TILIZE_IN sub-case (c_19 alias is only useful when
    // c_0 isn't itself the consumer of the FP32 transpose, i.e. when tilize_in is false).
    const bool welford_fp32_alias = welford_unpack_fp32_active && !tilize_in;
    const bool fp32_sfpu_normalizer = welford_unpack_fp32_active;
    const bool enable_fp32_reconfig = groupnorm_needs_fp32_reconfig(
        {in_data_format, out_data_format, dfb_data_format, gamma_beta_dfb_data_format, in_mask_dfb_data_format});

    TT_FATAL(num_channels_per_group > 0, "num_channels_per_group must be > 0 (W={}, num_groups={})", W, num_groups);
    TT_FATAL(
        num_rows_per_batch_per_core_group_1 > 0,
        "num_rows_per_batch_per_core_group_1 must be > 0 (per_core_M={}, num_batches_per_core={})",
        per_core_M_group_1,
        num_batches_per_core_group_1);
    TT_FATAL(
        num_cores_per_batch > 0 && num_cores_per_group > 0,
        "num_cores_per_batch ({}) and num_cores_per_group ({}) must both be > 0",
        num_cores_per_batch,
        num_cores_per_group);
    TT_FATAL(
        geometry.per_core_width % num_channels_per_group == 0 || geometry.num_virtual_cols == 1,
        "per-core width ({}) must be divisible by num_channels_per_group ({})",
        geometry.per_core_width,
        num_channels_per_group);
    TT_FATAL(num_channels_per_group != 0, "num_channels_per_group should not equal 0");
    TT_FATAL(per_core_M_group_1 % tile_height == 0, "per_core_M: {} divides Tile Height", per_core_M_group_1);
    if (per_core_M_group_2 > 0) {
        TT_FATAL(per_core_M_group_2 % tile_height == 0, "per_core_M: {} divides Tile Height", per_core_M_group_2);
    }
    TT_FATAL(per_core_M_group_1 % tile_height == 0, "per_core_M must be divisible by tile_height");
    if (per_core_M_group_2 > 0) {
        TT_FATAL(per_core_M_group_2 % tile_height == 0, "per_core_M must be divisible by tile_height");
    }

    TT_FATAL(C % num_groups == 0, "Tensor C ({}) must be divisible by num_groups ({})", C, num_groups);
    TT_FATAL(W % per_core_N == 0, "W dim ({}) must be divisible by per_core_N ({})", W, per_core_N);
    if (num_batches < num_shards_r) {
        TT_FATAL(per_core_M_group_1 != 0, "per_core_M_group_1 should not equal 0");
        TT_FATAL(H % per_core_M_group_1 == 0, "H dim must be divisible by per_core_M");
        TT_FATAL(num_batches != 0, "num_batches should not equal 0");
        TT_FATAL(num_shards_r % num_batches == 0, "number of cores in a full column must be divisible by num_batches");
    }
    // Non-aligned C split across cores: every core holds the same whole groups, so num_groups need not divide.
    const bool non_aligned_split = num_virtual_cols > 1 && C % tile_width != 0;
    if (non_aligned_split) {
        TT_FATAL(num_shards_c != 0, "num_shards_c should not equal 0");
    } else if (num_groups >= num_shards_c) {
        TT_FATAL(num_shards_c != 0, "num_shards_c should not equal 0");
        TT_FATAL(num_groups % num_shards_c == 0, "num_groups must be divisible by number of cores in a full row");
    } else {
        TT_FATAL(num_groups != 0, "num_group should not equal 0");
        TT_FATAL(num_shards_c % num_groups == 0, "number of cores in a full row must be divisible by num_groups");
    }

    log_debug(tt::LogOp, "num_cores: {}", num_cores);
    log_debug(tt::LogOp, "num_rows_per_batch_per_core_group 1: {}", num_rows_per_batch_per_core_group_1);
    log_debug(tt::LogOp, "num_rows_per_batch_per_core_group 2: {}", num_rows_per_batch_per_core_group_2);
    log_debug(tt::LogOp, "per_core_M_group_1: {}", per_core_M_group_1);
    log_debug(tt::LogOp, "per_core_M_group_2: {}", per_core_M_group_2);
    log_debug(tt::LogOp, "per_core_N: {}", per_core_N);
    log_debug(tt::LogOp, "W: {}", W);
    log_debug(tt::LogOp, "H: {}", H);
    log_debug(tt::LogOp, "num_channels_per_group: {}", num_channels_per_group);
    log_debug(tt::LogOp, "num_batches: {}", num_batches);
    log_debug(tt::LogOp, "num_groups: {}", num_groups);

    TT_FATAL(num_batches_per_core_group_1 != 0, "num_batches_per_core_group_1 should not equal 0");
    TT_FATAL(
        per_core_M_group_1 % num_batches_per_core_group_1 == 0,
        "per_core_M height must be divisible by per_core_batch");
    if (per_core_M_group_2 > 0) {
        TT_FATAL(num_batches_per_core_group_2 != 0, "num_batches_per_core_group_2 should not equal 0");
        TT_FATAL(
            per_core_M_group_2 % num_batches_per_core_group_2 == 0,
            "per_core_M height must be divisible by per_core_batch");
    }
    TT_FATAL(num_groups != 0, "num_groups should not equal 0");
    TT_FATAL(C % num_groups == 0, "tensor width must be divisible by num_groups ({})", num_groups);

    if (input_mask.has_value()) {
        TT_FATAL(
            input_mask.value().padded_shape()[3] == block_wt * tile_width,
            "input mask width ({}) must have the same width as block_wt * tile_width ({})",
            input_mask.value().padded_shape()[3],
            block_wt * tile_width);
    }

    // Non-tile-aligned H*W: corrected reduce scaler + the row-masked mask set. See
    // compute/groupnorm.cpp and GroupNormPadCorrection. Each core group carries its own scaler: reduce_factor_w
    // differs.
    const auto pad = make_group_norm_pad_correction(
        static_cast<uint32_t>(a.logical_shape()[2]),
        static_cast<uint32_t>(a.padded_shape()[2]),
        use_welford,
        tile_height);
    // The mask carries two sets when the correction is active; cores stride through the first, and
    // the row-masked one sits mask_set_tiles beyond it.
    const uint32_t mask_sets = pad.active ? 2 : 1;
    const uint32_t mask_set_tiles =
        input_mask.has_value() ? (input_mask.value().physical_volume() / tile_hw) / mask_sets : 0;

    // Parameters Setup
    uint32_t in0_block_tiles_group_1 = block_ht_group_1 / num_out_blocks * block_wt;
    uint32_t in0_block_tiles_group_2 = 0;
    uint32_t in0_DFB_size_group_1 = in0_block_tiles_group_1 * in_single_tile_size;
    uint32_t in0_DFB_size_group_2 = 0;
    uint32_t in_DFB_size_group_1 = in0_block_tiles_group_1 * in_single_tile_size;
    uint32_t in_DFB_size_group_2 = 0;
    uint32_t in2_DFB_size = single_tile_size;
    uint32_t in3_DFB_size = eps_single_tile_size;
    uint32_t gamma_beta_num_cols_tile_per_core = per_core_Nt;
    uint32_t in5_DFB_size = gamma_beta_num_cols_tile_per_core * gamma_beta_single_tile_size;
    uint32_t in6_DFB_size = gamma_beta_num_cols_tile_per_core * gamma_beta_single_tile_size;
    uint32_t input_mask_num_tiles_per_core = block_wt * num_groups_per_core;
    // Sized from block_wt (a synthesized mask has no tensor to size against). Welford holds all
    // groups' tiles at once; non-Welford double-buffers block_wt tiles per set (mask_sets == 2
    // when the row-masked set is present).
    uint32_t in_mask_DFB_size = use_welford ? input_mask_num_tiles_per_core * in_mask_single_tile_size
                                            : block_wt * in_mask_single_tile_size * 2 * mask_sets;
    uint32_t repack_DFB_size = per_core_Nt * in_single_tile_size * 2;
    uint32_t interm_block_tiles_group_1 = in0_block_tiles_group_1;
    uint32_t interm_block_tiles_group_2 = 0;
    uint32_t x_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t x_DFB_size_group_2 = 0;
    uint32_t xmm_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t xmm_DFB_size_group_2 = 0;
    uint32_t ex_partial_DFB_size = single_tile_size * (use_welford ? 2 : 1);
    uint32_t ex2_partial_DFB_size = single_tile_size;
    uint32_t ex_global_DFB_size = ex_partial_DFB_size * (use_welford ? num_groups_per_core : 1);
    uint32_t ex2_global_DFB_size = ex2_partial_DFB_size;
    uint32_t xmm2_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t xmm2_DFB_size_group_2 = 0;
    uint32_t xmm3_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t xmm3_DFB_size_group_2 = 0;
    uint32_t ex2pe_DFB_size = use_welford ? single_tile_size * num_groups_per_core : ex_partial_DFB_size;
    uint32_t out_DFB_size_group_1 = in0_block_tiles_group_1 * out_single_tile_size;
    uint32_t out_DFB_size_group_2 = 0;

    if (!equal_batches_per_core) {
        in0_block_tiles_group_2 = block_ht_group_2 / num_out_blocks * block_wt;
        in0_DFB_size_group_1 = in0_block_tiles_group_1 * in_single_tile_size;
        in0_DFB_size_group_2 = in0_block_tiles_group_2 * in_single_tile_size;
        in_DFB_size_group_1 = in0_block_tiles_group_1 * in_single_tile_size;
        in_DFB_size_group_2 = in0_block_tiles_group_2 * in_single_tile_size;
        interm_block_tiles_group_1 = in0_block_tiles_group_1;
        interm_block_tiles_group_2 = in0_block_tiles_group_2;
        x_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
        x_DFB_size_group_2 = interm_block_tiles_group_2 * single_tile_size;
        xmm_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
        xmm_DFB_size_group_2 = interm_block_tiles_group_2 * single_tile_size;
        xmm2_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
        xmm2_DFB_size_group_2 = interm_block_tiles_group_2 * single_tile_size;
        xmm3_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
        xmm3_DFB_size_group_2 = interm_block_tiles_group_2 * single_tile_size;
        out_DFB_size_group_1 = in0_block_tiles_group_1 * out_single_tile_size;
        out_DFB_size_group_2 = in0_block_tiles_group_2 * out_single_tile_size;
    }

    if (use_welford) {
        x_DFB_size_group_1 = single_tile_size * 1;
        x_DFB_size_group_2 = single_tile_size * 1;
        // dfb_xmm double buffer. After the Welford mask-multiply reorder
        // (`((x − μ) · rsqrt) · mask`), only one tile is live in dfb_xmm at
        // a time, so the allocation drops from 3 to 2.
        xmm_DFB_size_group_1 = single_tile_size * 2;
        xmm_DFB_size_group_2 = single_tile_size * 2;
    }

    // in_resident holds the whole per-core group, tilized once and reused by all three passes.
    uint32_t in_tilized_DFB_size_group_1 = 0;
    uint32_t in_tilized_DFB_size_group_2 = 0;
    if (!use_welford && tilize_in) {
        in_tilized_DFB_size_group_1 =
            groupnorm_tilized_group_tiles(block_ht_group_1, num_out_blocks, block_wt) * in_single_tile_size;
        if (!equal_batches_per_core) {
            in_tilized_DFB_size_group_2 =
                groupnorm_tilized_group_tiles(block_ht_group_2, num_out_blocks, block_wt) * in_single_tile_size;
        }
    }

    const std::uint32_t replay_input_size_group_1 = block_ht_group_1 * per_core_Nt * in_single_tile_size;
    const std::uint32_t replay_input_size_group_2 = block_ht_group_2 * per_core_Nt * in_single_tile_size;
    const bool sfpu_two_pass_l1_replay_group_1 = interleaved_plan.replay_group_1;
    const bool sfpu_two_pass_l1_replay_group_2 = interleaved_plan.replay_group_2;
    if (sfpu_two_pass_l1_replay_group_1) {
        in0_DFB_size_group_1 = replay_input_size_group_1;
    }
    if (sfpu_two_pass_l1_replay_group_2) {
        in0_DFB_size_group_2 = replay_input_size_group_2;
    }

    // Application Setup
    std::vector<CoreCoord> core_coords = grid_to_cores(num_cores, num_actual_cols, num_actual_rows, row_wise);
    std::vector<CoreCoord> virtual_core_coords = grid_to_cores(num_cores, num_virtual_cols, num_virtual_rows, row_wise);
    std::set<CoreRange> all_cores_group_1_core_ranges;
    std::set<CoreRange> all_cores_group_2_core_ranges;
    for (size_t i = 0; i < num_cores; ++i) {
        CoreCoord virtual_core = virtual_core_coords[i];
        if (equal_batches_per_core || (virtual_core.y <= last_row_with_extra_batch)) {
            all_cores_group_1_core_ranges.insert(CoreRange(core_coords[i]));
        } else {
            all_cores_group_2_core_ranges.insert(CoreRange(core_coords[i]));
        }
    }
    CoreRangeSet all_cores_group_1 = CoreRangeSet(all_cores_group_1_core_ranges);
    CoreRangeSet all_cores_group_2 = CoreRangeSet(all_cores_group_2_core_ranges);

    std::set<CoreRange> mcast_sender_core_ranges_group_1;
    std::set<CoreRange> mcast_sender_core_ranges_group_2;
    std::set<CoreRange> mcast_sender_core_ranges_all;
    uint32_t core_index_offset = 0;
    uint32_t sender_groups_count =
        equal_batches_per_core ? (num_batches / num_batches_per_core_group_1) : num_virtual_rows;
    for (uint32_t i = 0; i < sender_groups_count; ++i) {
        uint32_t core_index = core_index_offset;
        // One sender per channel column.
        for (uint32_t j = 0; j < num_virtual_cols; ++j) {
            mcast_sender_core_ranges_all.insert(CoreRange(core_coords[core_index]));
            if (equal_batches_per_core || (virtual_core_coords[core_index].y <= last_row_with_extra_batch)) {
                mcast_sender_core_ranges_group_1.insert(CoreRange(core_coords[core_index]));
            } else {
                mcast_sender_core_ranges_group_2.insert(CoreRange(core_coords[core_index]));
            }
            core_index += num_virtual_rows;
        }
        core_index_offset += num_cores_per_batch;
    }
    CoreRangeSet mcast_sender_cores_group_1 = CoreRangeSet(mcast_sender_core_ranges_group_1);
    CoreRangeSet mcast_sender_cores_group_2 = CoreRangeSet(mcast_sender_core_ranges_group_2);

    std::vector<std::vector<CoreCoord>> mcast_groups;
    std::vector<std::vector<CoreCoord>> mcast_virtual_groups;
    mcast_groups.reserve(core_coords.size());
    mcast_virtual_groups.reserve(core_coords.size());
    int group_index = -1;
    for (size_t i = 0; i < core_coords.size(); ++i) {
        if (mcast_sender_core_ranges_all.contains(CoreRange(core_coords[i]))) {
            group_index += 1;
        }
        if (group_index >= static_cast<int>(mcast_groups.size())) {
            mcast_groups.push_back(std::vector<CoreCoord>());
            mcast_virtual_groups.push_back(std::vector<CoreCoord>());
        }
        mcast_groups[group_index].push_back(core_coords[i]);
        mcast_virtual_groups[group_index].push_back(virtual_core_coords[i]);
    }

    uint32_t num_cores_per_mcast_group = mcast_groups[0].size();

    // ---- Build ProgramSpec ----
    // Every core is its own mcast group (num_cores_per_mcast_group == 1), so every core runs the
    // sender reader and the sender compute. Cores split into two groups by how many batches they
    // hold; the second group exists only for uneven batch distributions. Each group gets its own
    // KernelSpecs, and its own copy of each DFB whose size depends on the group.
    // The work units below place each group's reader, writer and compute on the same nodes, which
    // holds because every core is a sender.
    TT_FATAL(
        mcast_sender_core_ranges_group_1 == all_cores_group_1_core_ranges &&
            mcast_sender_core_ranges_group_2 == all_cores_group_2_core_ranges,
        "group_norm (no-mcast): every core must be an mcast sender (num_cores_per_mcast_group={})",
        num_cores_per_mcast_group);

    uint32_t reduce_factor_w_group_1 = num_rows_per_batch_per_core_group_1 * num_channels_per_group;
    uint32_t reduce_factor_c_group_1 = num_cores_per_batch * num_cores_per_group;
    // Group 2 is only built when it has cores; the values stay non-zero as before, so they never
    // reach a static_assert as zero.
    uint32_t reduce_factor_w_group_2 = std::max(1u, num_rows_per_batch_per_core_group_2 * num_channels_per_group);
    uint32_t reduce_factor_c_group_2 = std::max(1u, num_cores_per_batch * num_cores_per_group);

    const SemaphoreSpecName REDUCE_SENDER_SEM{"reduce_sender"};

    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName GAMMA{"gamma"};
    const TensorParamName BETA{"beta"};
    const TensorParamName INPUT_MASK{"input_mask"};

    // Kernel-side names of the DFBs. A DFB whose size differs between the two core groups has one
    // DataflowBufferSpec per group, both bound under the same kernel-side name.
    const std::string IN0{"in0"};
    const std::string IN0_WELFORD{"in0_welford"};
    const std::string OUT0{"out0"};
    const std::string IN{"in"};
    const std::string IN_RESIDENT{"in_resident"};
    const std::string OUT_RM{"out_rm"};
    const std::string REREAD_RM{"reread_rm"};
    const std::string SCALER{"scaler"};
    const std::string EPS{"eps"};
    const std::string SCALER_GLOBAL{"scaler_global"};
    const std::string GAMMA_DFB{"gamma"};
    const std::string BETA_DFB{"beta"};
    const std::string INPUT_MASK_DFB{"input_mask"};
    const std::string REPACK{"repack"};
    const std::string REPACK_OUT{"repack_out"};
    const std::string X{"x"};
    const std::string XMM{"xmm"};
    const std::string REREAD_OUT{"reread_out"};
    const std::string REREAD_WRITE_OUT{"reread_write_out"};
    const std::string EX_PARTIAL{"ex_partial"};
    const std::string EX2_PARTIAL{"ex2_partial"};
    const std::string EX_EXTERNAL{"ex_external"};
    const std::string EX_GLOBAL{"ex_global"};
    const std::string EX{"ex"};
    const std::string EX_GLOBAL_FP32{"ex_global_fp32"};
    const std::string EX2_GLOBAL{"ex2_global"};
    const std::string EX2{"ex2"};
    const std::string EX2PE{"ex2pe"};
    const std::string EX2PE_FP32{"ex2pe_fp32"};
    const std::string ROW_STATS{"row_stats"};
    const std::string ROW_AFFINE{"row_affine"};

    const bool has_group_2 = !all_cores_group_2_core_ranges.empty();
    const uint32_t num_core_groups = has_group_2 ? 2 : 1;

    // Per-group values, indexed by core group.
    const std::array<uint32_t, 2> num_batches_per_core_group = {
        num_batches_per_core_group_1, num_batches_per_core_group_2};
    const std::array<uint32_t, 2> per_core_Mt_group = {per_core_Mt_group_1, per_core_Mt_group_2};
    const std::array<uint32_t, 2> block_ht_group = {block_ht_group_1, block_ht_group_2};
    const std::array<uint32_t, 2> num_rows_per_batch_per_core_group = {
        num_rows_per_batch_per_core_group_1, num_rows_per_batch_per_core_group_2};
    const std::array<bool, 2> sfpu_two_pass_l1_replay_group = {
        sfpu_two_pass_l1_replay_group_1, sfpu_two_pass_l1_replay_group_2};
    const std::array<uint32_t, 2> reduce_factor_w_group = {reduce_factor_w_group_1, reduce_factor_w_group_2};
    const std::array<uint32_t, 2> reduce_factor_c_group = {reduce_factor_c_group_1, reduce_factor_c_group_2};
    const std::array<CoreRangeSet, 2> cores_group = {all_cores_group_1, all_cores_group_2};
    const std::array<uint32_t, 2> in0_DFB_size_group = {in0_DFB_size_group_1, in0_DFB_size_group_2};
    const std::array<uint32_t, 2> out_DFB_size_group = {out_DFB_size_group_1, out_DFB_size_group_2};
    const std::array<uint32_t, 2> in_DFB_size_group = {in_DFB_size_group_1, in_DFB_size_group_2};
    const std::array<uint32_t, 2> in_tilized_DFB_size_group = {
        in_tilized_DFB_size_group_1, in_tilized_DFB_size_group_2};
    const std::array<uint32_t, 2> x_DFB_size_group = {x_DFB_size_group_1, x_DFB_size_group_2};
    const std::array<uint32_t, 2> xmm_DFB_size_group = {xmm_DFB_size_group_1, xmm_DFB_size_group_2};
    const std::array<uint32_t, 2> xmm2_DFB_size_group = {xmm2_DFB_size_group_1, xmm2_DFB_size_group_2};
    const std::array<uint32_t, 2> xmm3_DFB_size_group = {xmm3_DFB_size_group_1, xmm3_DFB_size_group_2};

    tt::tt_metal::NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    tt::tt_metal::NOC reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());

    KernelSpec::CompilerOptions::Defines reader_defines;
    if (use_sfpu_local_combine) {
        reader_defines["WELFORD_SFPU_LOCAL_COMBINE"] = "1";
    }
    if (gamma.has_value()) {
        reader_defines["FUSE_GAMMA"] = "1";
    }
    if (beta.has_value()) {
        reader_defines["FUSE_BETA"] = "1";
    }
    if (reader_repack_output) {
        reader_defines["READER_REPACK"] = "1";
    }
    if (tilize_in) {
        reader_defines["TILIZE_IN"] = "1";
    }
    if (untilize_out) {
        reader_defines["UNTILIZE_OUT"] = "1";
    }
    // The welford-fp32 alias selects the reader's in0_welford binding, so it reaches it as a define.
    if (welford_fp32_alias) {
        reader_defines["WELFORD_FP32_ALIAS"] = "1";
    }
    // One semaphore, as legacy: the reader's receiver handle names the sender semaphore.
    reader_defines["SINGLE_REDUCE_SEMAPHORE"] = "1";

    auto make_reader_compile_time_args = [&](uint32_t g) {
        return KernelSpec::CompileTimeArgs{
            {"num_mcast_cores", num_cores_per_mcast_group},
            {"num_batch_group", num_groups_per_core * num_batches_per_core_group[g]},
            {"num_batches", num_batches_per_core_group[g]},
            {"per_core_N", per_core_Nt},
            {"per_core_N_bytes", per_core_N_bytes_padded},
            {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
            {"datum_size_bytes", datum_size_bytes},
            {"per_core_M", per_core_Mt_group[g]},
            {"tile_height", tile_height},
            {"tile_width", tile_width},
            {"block_h", block_ht_group[g]},
            {"block_w", block_wt},
            {"block_hw", block_ht_group[g] * block_wt},
            {"num_cols_per_group", num_channels_per_group_mod_tile_w},
            {"num_tiles_per_batch", per_core_Mt_group[g] * Wt / num_batches_per_core_group[g]},
            {"block_w_last", block_wt_last},
            {"GROUP_SIZE_IS_POWER_OF_2",
             static_cast<uint32_t>((num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
            {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_width)},
            {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_width)},
            {"num_out_blocks", num_out_blocks},
            {"num_channels_per_group", num_channels_per_group},
            {"num_rows_per_group", num_rows_per_batch_per_core_group[g]},
            {"stats_is_fp32", static_cast<uint32_t>(stats_is_fp32)},
            {"sfpu_two_pass_l1_replay", static_cast<uint32_t>(sfpu_two_pass_l1_replay_group[g])},
        };
    };

    // Welford kernels use the _metal2 forks: the legacy files are also bound by
    // experimental/ccl/dit_fused_distributed_groupnorm, which is still on the legacy API.
    const char* reader_kernel_path =
        (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "welford_reader_mcast_sender_unary_gn_metal2.cpp"
                     : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "reader_mcast_sender_unary_gn.cpp");

    auto make_reader_spec = [&](uint32_t g) {
        KernelSpec reader{
            .unique_id = KernelSpecName{g == 0 ? "reader_group_1" : "reader_group_2"},
            .source = reader_kernel_path,
            .compiler_options = {.defines = reader_defines},
            .compile_time_args = make_reader_compile_time_args(g),
            .runtime_arg_schema =
                {
                    .runtime_arg_names =
                        {
                            "start_id",
                            "out_start_id",
                            "num_channels_tiles",
                            "has_mcast_first_group",
                            "has_mcast_last_group",
                            "mcast_dest_noc_start_x",
                            "mcast_dest_noc_start_y",
                            "mcast_dest_noc_end_x",
                            "mcast_dest_noc_end_y",
                            "num_mcast_cores_mid_group",
                            "mcast_first_group_dest_noc_start_x",
                            "mcast_first_group_dest_noc_start_y",
                            "mcast_first_group_dest_noc_end_x",
                            "mcast_first_group_dest_noc_end_y",
                            "num_mcast_cores_first_group",
                            "mcast_last_group_dest_noc_start_x",
                            "mcast_last_group_dest_noc_start_y",
                            "mcast_last_group_dest_noc_end_x",
                            "mcast_last_group_dest_noc_end_y",
                            "num_mcast_cores_last_group",
                        },
                    // NOC x / y of every core in the mcast group (the sender first), read by index.
                    .runtime_array_args =
                        {
                            {.name = "noc_coord_x", .size = num_cores_per_mcast_group},
                            {.name = "noc_coord_y", .size = num_cores_per_mcast_group},
                        },
                },
            // The reader keeps the legacy (RISCV_0, preferred DRAM-read NOC) placement, which
            // matches neither default DM config.
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_0,
                            .noc = reader_noc,
                        },
                    // Quasar: these kernels move data by address and count tiles with explicit push/pop, so
                    // opt their DFBs out of implicit sync (ignored on WH/BH).
                    .config_2xx =
                        DataMovementHardwareConfig::DataMovement2XXConfig{
                            .disable_dfb_implicit_sync_for_all = true,
                        },
                },
        };
        // The no-mcast variant has a single semaphore; under SINGLE_REDUCE_SEMAPHORE the reader's
        // receiver handle aliases it.
        reader.semaphore_bindings = {
            SemaphoreBinding{
                .semaphore_spec_name = REDUCE_SENDER_SEM,
                .accessor_name = "reduce_sender",
            },
        };
        reader.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUT,
            .accessor_name = "src",
        });
        // The non-welford reader also re-reads the output, which it accumulates into across groups.
        if (!use_welford) {
            reader.tensor_bindings.push_back(TensorBinding{
                .tensor_parameter_name = OUTPUT,
                .accessor_name = "out",
            });
        }
        return reader;
    };

    auto make_writer_compile_time_args = [&](uint32_t g) {
        KernelSpec::CompileTimeArgs args = {
            {"is_mcast_sender", 1},
            {"num_cols_tile_gamma_beta", gamma_beta_num_cols_tile_per_core},
            {"per_core_M", per_core_Mt_group[g]},
            {"per_core_N", per_core_Nt},
            {"per_core_N_bytes", per_core_N * datum_size_bytes},
            {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
            {"num_groups_per_core", num_groups_per_core},
            {"num_batches_per_core", num_batches_per_core_group[g]},
            {"num_cols_per_group", num_channels_per_group_mod_tile_w},
            {"num_channels_per_group", num_channels_per_group},
            {"num_tiles_per_batch", per_core_Mt_group[g] * Wt / num_batches_per_core_group[g]},
            {"block_w_last", block_wt_last},
            {"GROUP_SIZE_IS_POWER_OF_2",
             static_cast<uint32_t>((num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
            {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_width)},
            {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_width)},
            {"num_out_blocks", num_out_blocks},
            {"block_h", block_ht_group[g]},
            {"block_w", block_wt},
            {"block_hw", block_ht_group[g] * block_wt},
            {"tile_width", tile_width},
            {"tile_hw", tile_hw},
            {"groupnorm_mode", groupnorm_mode},
            {"reduce_factor_w", reduce_factor_w_group[g]},
            {"reduce_factor_c", reduce_factor_c_group[g]},
            {"logical_hw", pad.kernel_logical_hw},
            {"padded_hw", pad.padded_hw},
            {"pad_scaler_bits", pad.scaler_bits(reduce_factor_w_group[g])},
            {"has_row_mask", static_cast<uint32_t>(pad.active)},
        };
        if (gamma.has_value() && gamma.value().layout() == Layout::ROW_MAJOR) {
            args["page_size"] = gamma.value().padded_shape()[3] * gamma.value().element_size();
        } else if (beta.has_value() && beta.value().layout() == Layout::ROW_MAJOR) {
            args["page_size"] = beta.value().padded_shape()[3] * beta.value().element_size();
        } else {
            args["page_size"] = tile_hw * datum_size_bytes;
        }
        return args;
    };

    KernelSpec::CompilerOptions::Defines writer_defines;
    if (untilize_out) {
        writer_defines["UNTILIZE_OUT"] = "1";
    }
    // Mask data path selection (synthesize / full read): synthesis fires only when the caller did
    // not pass an input_mask tensor.
    const bool synth_mask = !input_mask.has_value();
    if (synth_mask) {
        writer_defines["MASK_SYNTHESIZE"] = "1";
    }
    // Gamma / beta select the writer's gamma / beta bindings, so they reach the kernel as defines.
    if (gamma.has_value()) {
        writer_defines["FUSE_GAMMA"] = "1";
    }
    if (beta.has_value()) {
        writer_defines["FUSE_BETA"] = "1";
    }

    const char* writer_kernel_path =
        (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "welford_writer_unary_gn_rm_gb_metal2.cpp"
                     : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "writer_unary_gn_rm_gb.cpp");

    auto make_writer_spec = [&](uint32_t g) {
        KernelSpec writer{
            .unique_id = KernelSpecName{g == 0 ? "writer_group_1" : "writer_group_2"},
            .source = writer_kernel_path,
            .compiler_options = {.defines = writer_defines},
            .compile_time_args = make_writer_compile_time_args(g),
            .runtime_arg_schema =
                {
                    .runtime_arg_names =
                        {
                            "eps",
                            "out_start_id",
                            "gamma_tile_start_id",
                            "beta_tile_start_id",
                            "input_mask_tile_start_id",
                            "num_channels_tiles",
                            // Only the non-welford writer reads it, and only when has_row_mask.
                            synth_mask ? "mask_rows_valid" : "input_mask_row_tile_start_id",
                        },
                },
            // The writer keeps the legacy (RISCV_1, preferred DRAM-write NOC) placement, which
            // matches neither default DM config.
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_1,
                            .noc = writer_noc,
                        },
                    // Quasar: these kernels move data by address and count tiles with explicit push/pop, so
                    // opt their DFBs out of implicit sync (ignored on WH/BH).
                    .config_2xx =
                        DataMovementHardwareConfig::DataMovement2XXConfig{
                            .disable_dfb_implicit_sync_for_all = true,
                        },
                },
        };
        writer.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = OUTPUT,
            .accessor_name = "out",
        });
        if (gamma.has_value()) {
            writer.tensor_bindings.push_back(TensorBinding{
                .tensor_parameter_name = GAMMA,
                .accessor_name = "gamma",
            });
        }
        if (beta.has_value()) {
            writer.tensor_bindings.push_back(TensorBinding{
                .tensor_parameter_name = BETA,
                .accessor_name = "beta",
            });
        }
        if (input_mask.has_value()) {
            writer.tensor_bindings.push_back(TensorBinding{
                .tensor_parameter_name = INPUT_MASK,
                .accessor_name = "input_mask",
            });
        }
        return writer;
    };

    KernelSpec::CompilerOptions::Defines eltwise_binary_defines;
    if (use_sfpu_local_combine) {
        eltwise_binary_defines["WELFORD_SFPU_LOCAL_COMBINE"] = "1";
    }
    if (reader_repack_output) {
        eltwise_binary_defines["READER_REPACK"] = "1";
    }
    if (tilize_in) {
        eltwise_binary_defines["TILIZE_IN"] = "1";
    }
    if (untilize_out) {
        eltwise_binary_defines["UNTILIZE_OUT"] = "1";
    }
    eltwise_binary_defines["FP32_DEST_ACC"] = fp32_dest_acc_en ? "true" : "false";
    // Gamma / beta and the welford-fp32 aliases select compute's DFB bindings, so they reach the
    // kernel as defines.
    if (gamma.has_value()) {
        eltwise_binary_defines["FUSE_GAMMA"] = "1";
    }
    if (beta.has_value()) {
        eltwise_binary_defines["FUSE_BETA"] = "1";
    }
    if (welford_fp32_alias) {
        eltwise_binary_defines["WELFORD_FP32_ALIAS"] = "1";
    }
    if (fp32_sfpu_normalizer) {
        eltwise_binary_defines["FP32_SFPU_NORMALIZER"] = "1";
    }
    // Welford normalizes every group in a tile at once through the row_stats buffer.
    const bool row_stats_normalize =
        groupnorm_uses_row_stats_cb(use_welford, fp32_sfpu_normalizer, num_channels_per_group, tile_width);
    if (row_stats_normalize) {
        eltwise_binary_defines["ROW_STATS_NORMALIZE"] = "1";
    }
    // The plan leaves row_affine out when the DFBs would not fit in L1 with it.
    const bool row_affine = interleaved_plan.row_affine;
    if (row_affine) {
        eltwise_binary_defines["ROW_AFFINE_FP32"] = "1";
    }

    auto make_compute_compile_time_args = [&](uint32_t g) {
        return KernelSpec::CompileTimeArgs{
            {"is_mcast_sender", 1},
            {"num_cores_per_mcast_group", num_cores_per_mcast_group},
            {"batch", num_batches_per_core_group[g]},
            {"group", num_groups_per_core},
            {"block_h", block_ht_group[g]},
            {"block_w", block_wt},
            {"block_hw", block_ht_group[g] * block_wt},
            {"subblock_w", subblock_wt},
            {"num_subblocks_w", num_subblocks_w},
            {"per_core_M", per_core_Mt_group[g]},
            {"per_core_N", per_core_Nt},
            {"per_core_MN", per_core_Mt_group[g] * per_core_Nt},
            {"per_core_N_tile_bytes", per_core_Nt * tile_hw * datum_size_bytes},
            {"num_groups_per_reset", num_groups_per_reset},
            {"single_tile_size_bytes", single_tile_size},
            {"num_tiles_per_batch", per_core_Mt_group[g] * Wt / num_batches_per_core_group[g]},
            {"num_tiles_input_mask", num_groups_per_core * block_wt * mask_sets},
            {"num_cols_per_group", num_channels_per_group_mod_tile_w},
            {"block_w_last", block_wt_last},
            {"GROUP_SIZE_IS_POWER_OF_2",
             static_cast<uint32_t>((num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
            {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_width)},
            {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_width)},
            {"num_out_blocks", num_out_blocks},
            {"num_channels_per_group", num_channels_per_group},
            {"num_rows_per_group", num_rows_per_batch_per_core_group[g]},
            {"tile_width", tile_width},
            {"logical_hw", pad.kernel_logical_hw},
            {"padded_hw", pad.padded_hw},
            {"has_row_mask", static_cast<uint32_t>(pad.active)},
            {"sfpu_two_pass_l1_replay", static_cast<uint32_t>(sfpu_two_pass_l1_replay_group[g])},
            {"sfpu_two_pass_reciprocal",
             std::bit_cast<uint32_t>(
                 1.0f / static_cast<float>(
                            std::max(1U, num_channels_per_group * num_rows_per_batch_per_core_group[g] / tile_width)))},
            {"welford_unpack_fp32_active", static_cast<uint32_t>(welford_unpack_fp32_active)},
            {"enable_fp32_reconfig", static_cast<uint32_t>(enable_fp32_reconfig)},
        };
    };

    const char* compute_kernel_path =
        (use_welford
             ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/welford_groupnorm_metal2.cpp"
             : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/groupnorm.cpp");

    const KernelBuildOptLevel compute_opt_level = groupnorm_compute_opt_level(device->arch());

    auto make_compute_spec = [&](uint32_t g) {
        return KernelSpec{
            .unique_id = KernelSpecName{g == 0 ? "compute_group_1" : "compute_group_2"},
            .source = compute_kernel_path,
            .compiler_options = {.defines = eltwise_binary_defines, .opt_level = compute_opt_level},
            .compile_time_args = make_compute_compile_time_args(g),
            .hw_config = to_compute_hardware_config(compute_kernel_config),
        };
    };

    std::vector<KernelSpec> readers;
    std::vector<KernelSpec> writers;
    std::vector<KernelSpec> computes;
    for (uint32_t g = 0; g < num_core_groups; ++g) {
        readers.push_back(make_reader_spec(g));
        writers.push_back(make_writer_spec(g));
        computes.push_back(make_compute_spec(g));
    }

    // ---- Dataflow buffers ----
    ProgramSpec spec{.name = "groupnorm_no_mcast"};
    auto add_dfb = [&](const DFBSpecName& name, uint32_t total_size, uint32_t page_size, tt::DataFormat data_format) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = page_size,
            .num_entries = total_size / page_size,
            .data_format_metadata = data_format,
        });
    };
    // Buffers that share one allocation are declared as alias groups.
    auto alias_group = [&](const std::vector<DFBSpecName>& members) {
        for (auto& dfb : spec.dataflow_buffers) {
            if (std::find(members.begin(), members.end(), dfb.unique_id) == members.end()) {
                continue;
            }
            for (const auto& other : members) {
                if (other != dfb.unique_id) {
                    dfb.advanced_options.alias_with.push_back(other);
                }
            }
        }
    };
    // Spec name of a per-group DFB; group 1 keeps the kernel-side name.
    auto group_dfb = [](const std::string& name, uint32_t g) { return DFBSpecName{g == 0 ? name : name + "_group_2"}; };

    auto bind = [](KernelSpec& kernel, const DFBSpecName& dfb, const std::string& accessor, DFBEndpointType type) {
        kernel.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = dfb,
            .accessor_name = accessor,
            .endpoint_type = type,
        });
    };
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    enum class Kind { READER, WRITER, COMPUTE };
    auto kernel_of = [&](Kind kind, uint32_t g) -> KernelSpec& {
        return kind == Kind::READER ? readers[g] : (kind == Kind::WRITER ? writers[g] : computes[g]);
    };
    // One DFB shared by both core groups.
    auto shared_dfb = [&](const std::string& name,
                          uint32_t total_size,
                          uint32_t page_size,
                          tt::DataFormat data_format,
                          Kind producer,
                          Kind consumer) {
        add_dfb(DFBSpecName{name}, total_size, page_size, data_format);
        for (uint32_t g = 0; g < num_core_groups; ++g) {
            bind(kernel_of(producer, g), DFBSpecName{name}, name, PRODUCER);
            bind(kernel_of(consumer, g), DFBSpecName{name}, name, CONSUMER);
        }
    };
    // One DFB per core group, sized per group, all bound under the same kernel-side name.
    auto per_group_dfb = [&](const std::string& name,
                             const std::array<uint32_t, 2>& total_size,
                             uint32_t page_size,
                             tt::DataFormat data_format,
                             Kind producer,
                             Kind consumer) {
        for (uint32_t g = 0; g < num_core_groups; ++g) {
            add_dfb(group_dfb(name, g), total_size[g], page_size, data_format);
            bind(kernel_of(producer, g), group_dfb(name, g), name, PRODUCER);
            bind(kernel_of(consumer, g), group_dfb(name, g), name, CONSUMER);
        }
    };
    auto per_group_alias = [&](const std::vector<std::string>& names) {
        for (uint32_t g = 0; g < num_core_groups; ++g) {
            std::vector<DFBSpecName> members;
            members.reserve(names.size());
            for (const auto& name : names) {
                members.push_back(group_dfb(name, g));
            }
            alias_group(members);
        }
    };

    // in0: the reader streams input tiles (or row-major sticks) in, compute consumes them.
    per_group_dfb(IN0, in0_DFB_size_group, in_single_tile_size, in_data_format, Kind::READER, Kind::COMPUTE);
    if (welford_fp32_alias) {
        // Same allocation as in0, pushed by the reader in lockstep and unpacked to DEST by compute.
        per_group_dfb(
            IN0_WELFORD, in0_DFB_size_group, in_single_tile_size, in_data_format, Kind::READER, Kind::COMPUTE);
        per_group_alias({IN0, IN0_WELFORD});
    }

    // out0: the affine (gamma / beta) result. The writer drains it for TILE output; for ROW_MAJOR
    // output compute untilizes it itself (or, under repack, the reader drains it).
    if (!untilize_out && (gamma.has_value() || beta.has_value())) {
        per_group_dfb(OUT0, out_DFB_size_group, out_single_tile_size, out_data_format, Kind::COMPUTE, Kind::WRITER);
    } else if (untilize_out && reader_repack_output) {
        per_group_dfb(OUT0, out_DFB_size_group, out_single_tile_size, out_data_format, Kind::COMPUTE, Kind::READER);
    } else {
        per_group_dfb(OUT0, out_DFB_size_group, out_single_tile_size, out_data_format, Kind::COMPUTE, Kind::COMPUTE);
    }

    // in: compute-only (tilized input for welford TILIZE_IN; gamma output ahead of beta otherwise).
    per_group_dfb(IN, in_DFB_size_group, in_single_tile_size, in_data_format, Kind::COMPUTE, Kind::COMPUTE);

    // Resident tilized per-core group.
    if (in_tilized_DFB_size_group_1 > 0) {
        per_group_dfb(
            IN_RESIDENT, in_tilized_DFB_size_group, in_single_tile_size, in_data_format, Kind::COMPUTE, Kind::COMPUTE);
    }

    if (untilize_out) {
        // out_rm: compute untilizes the result, the writer drains row-major sticks.
        per_group_dfb(OUT_RM, in_DFB_size_group, in_single_tile_size, in_data_format, Kind::COMPUTE, Kind::WRITER);
        // reread_rm scratch; only the legacy path accumulates across groups.
        if (!use_welford) {
            per_group_dfb(
                REREAD_RM, in_DFB_size_group, in_single_tile_size, in_data_format, Kind::READER, Kind::COMPUTE);
        }
    }

    if (!use_welford) {
        shared_dfb(SCALER, in2_DFB_size, single_tile_size, dfb_data_format, Kind::WRITER, Kind::COMPUTE);
    }

    shared_dfb(EPS, in3_DFB_size, eps_single_tile_size, eps_dfb_data_format, Kind::WRITER, Kind::COMPUTE);

    if (!use_welford) {
        shared_dfb(SCALER_GLOBAL, in2_DFB_size, single_tile_size, dfb_data_format, Kind::WRITER, Kind::COMPUTE);
    }

    if (gamma.has_value()) {
        shared_dfb(
            GAMMA_DFB,
            in5_DFB_size,
            gamma_beta_single_tile_size,
            gamma_beta_dfb_data_format,
            Kind::WRITER,
            Kind::COMPUTE);
    }
    if (beta.has_value()) {
        shared_dfb(
            BETA_DFB,
            in6_DFB_size,
            gamma_beta_single_tile_size,
            gamma_beta_dfb_data_format,
            Kind::WRITER,
            Kind::COMPUTE);
    }
    if (input_mask.has_value() || synth_mask) {
        shared_dfb(
            INPUT_MASK_DFB,
            in_mask_DFB_size,
            in_mask_single_tile_size,
            in_mask_dfb_data_format,
            Kind::WRITER,
            Kind::COMPUTE);
    }
    if (reader_repack_output) {
        // repack (reader fills, compute tilizes) and repack_out (compute untilizes, reader drains)
        // share one allocation.
        shared_dfb(REPACK, repack_DFB_size, in_single_tile_size, in_data_format, Kind::READER, Kind::COMPUTE);
        shared_dfb(REPACK_OUT, repack_DFB_size, in_single_tile_size, in_data_format, Kind::COMPUTE, Kind::READER);
        alias_group({DFBSpecName{REPACK}, DFBSpecName{REPACK_OUT}});
    }

    per_group_dfb(X, x_DFB_size_group, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::COMPUTE);
    per_group_dfb(XMM, xmm_DFB_size_group, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::COMPUTE);

    if (!use_welford) {
        // reread_out: the reader re-reads the output written so far; for ROW_MAJOR output compute
        // tilizes reread_rm into it instead.
        per_group_dfb(
            REREAD_OUT,
            xmm2_DFB_size_group,
            single_tile_size,
            dfb_data_format,
            untilize_out ? Kind::COMPUTE : Kind::READER,
            Kind::COMPUTE);
    }

    // reread_write_out: the normalized block before gamma / beta. The writer drains it directly when
    // there is neither gamma nor beta and the output is TILE; otherwise compute consumes it itself.
    per_group_dfb(
        REREAD_WRITE_OUT,
        xmm3_DFB_size_group,
        single_tile_size,
        dfb_data_format,
        Kind::COMPUTE,
        (!untilize_out && !gamma.has_value() && !beta.has_value()) ? Kind::WRITER : Kind::COMPUTE);

    // ex_partial (and ex2_partial): compute packs the local partial statistics, the reader reads them.
    shared_dfb(EX_PARTIAL, ex_partial_DFB_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::READER);
    if (!use_welford) {
        shared_dfb(EX2_PARTIAL, ex_partial_DFB_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::READER);
    }

    // Welford does not use ex_external. Same sizing as the mcast factory: reader/compute
    // reserve ceil(num_out_blocks_padded * num_mcast_cores * slot_pitch / tile_size) tiles.
    if (!use_welford) {
        uint32_t num_out_blocks_padded = num_out_blocks;
        uint32_t out_block_h_normal = block_ht_group_1 / num_out_blocks;
        if (block_ht_group_1 % num_out_blocks != 0) {
            uint32_t residual = block_ht_group_1 - (num_out_blocks * out_block_h_normal);
            num_out_blocks_padded += (residual / out_block_h_normal + 1);
        }
        uint32_t dfb_ex_external_tiles =
            (num_out_blocks_padded * num_cores_per_mcast_group * dfb_ex_external_slot_pitch_bytes + single_tile_size -
             1) /
            single_tile_size;
        shared_dfb(
            EX_EXTERNAL,
            dfb_ex_external_tiles * single_tile_size,
            single_tile_size,
            dfb_data_format,
            Kind::READER,
            Kind::COMPUTE);
    }

    // ex_global: the welford reader fills it. Without receivers (one core per mcast group) the non-welford
    // compute both fills and drains it, and the reader is not bound to it.
    shared_dfb(
        EX_GLOBAL,
        ex_global_DFB_size,
        single_tile_size,
        dfb_data_format,
        use_welford ? Kind::READER : Kind::COMPUTE,
        Kind::COMPUTE);
    // ex (non-welford): its own one-tile allocation, as legacy. Both kernels name it, but with one core per
    // mcast group neither touches it at run time.
    if (!use_welford) {
        shared_dfb(EX, single_tile_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::READER);
    }
    if (fp32_sfpu_normalizer) {
        shared_dfb(EX_GLOBAL_FP32, ex_global_DFB_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::COMPUTE);
        alias_group({DFBSpecName{EX_GLOBAL}, DFBSpecName{EX_GLOBAL_FP32}});
    }

    if (!use_welford) {
        // ex2_global and ex2: as ex_global and ex, each on its own allocation.
        shared_dfb(EX2_GLOBAL, ex2_global_DFB_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::COMPUTE);
        shared_dfb(EX2, single_tile_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::READER);
    }

    shared_dfb(EX2PE, ex2pe_DFB_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::COMPUTE);
    if (fp32_sfpu_normalizer) {
        shared_dfb(EX2PE_FP32, ex2pe_DFB_size, single_tile_size, dfb_data_format, Kind::COMPUTE, Kind::COMPUTE);
        alias_group({DFBSpecName{EX2PE}, DFBSpecName{EX2PE_FP32}});
    }
    // row_stats: per-channel mean and 1/std rows for each of the core's tile columns.
    if (row_stats_normalize) {
        shared_dfb(
            ROW_STATS,
            2 * per_core_Nt * single_tile_size,
            single_tile_size,
            dfb_data_format,
            Kind::COMPUTE,
            Kind::COMPUTE);
    }
    // row_affine: FP32 per-channel scale and beta tiles for each of the core's tile columns.
    if (row_affine) {
        const uint32_t fp32_tile_size = tt::tile_size(tt::DataFormat::Float32);
        shared_dfb(
            ROW_AFFINE,
            (beta.has_value() ? 2 : 1) * per_core_Nt * fp32_tile_size,
            fp32_tile_size,
            tt::DataFormat::Float32,
            Kind::COMPUTE,
            Kind::COMPUTE);
    }

    // UnpackToDest only helps for DFBs whose only consumer is an op that supports the
    // unpack-to-DEST path (copy_tile or transpose_tile in fp32 mode):
    // in0 (input) has two consumers in the welford kernel: transpose_tile during the
    //   welford intake (non-TILIZE_IN branch) and sub_tiles_bcast_scalar during the final
    //   (x - mean) normalization. The latter is FPU on SrcA, so the mode cannot be set on
    //   in0 directly. Instead in0_welford is a second DFB on the same SRAM allocation, with
    //   UnpackToDest set on that alias only. The compute kernel reads via in0_welford for the
    //   welford intake transpose (UnpackToDest path preserves the full 23-bit mantissa into
    //   DEST, which the SFPU welford then consumes) and via in0 for the final-stage FPU sub.
    // in is the tilized-input DFB used by the welford TILIZE_IN path; its only consumer is
    //   transpose_tile (final normalization reads in0, not in). Pure unary-only path,
    //   so the mode is safe.
    //
    // Other FP32 DFBs were considered and rejected because, even though they pass through an
    // unpack-to-DEST-capable op, the next consumer is a pack into a DFB whose downstream
    // reader is an FPU op reading via SrcA, which truncates to TF32 regardless of what
    // was preserved in DEST. Setting the mode would incur the cost without improving precision:
    //   - xmm: the (x - mean) intermediate. copy_tile into DEST then pack to x;
    //     x is read by add_tiles (FPU on SrcA) for accumulation.
    //   - x: accumulates (x - mean) results across groups via repeated add_tiles,
    //     each of which reads x via SrcA (truncating to TF32) before producing the next
    //     FP32 sum. The final stored value does carry one add_tiles step's worth of FP32
    //     precision, so an UnpackToDest alias on the final copy_tile would
    //     preserve ~ one mantissa-bit step beyond TF32, but the accumulated TF32
    //     errors from previous iteration dominate, so the gain doesn't justify the overhead.
    // Every other Float32 DFB compute consumes keeps the default (unpack to SrcA/B), which Metal 2.0
    // requires to be stated under fp32 DEST.
    for (uint32_t g = 0; g < num_core_groups; ++g) {
        auto& compute_hw = std::get<ComputeHardwareConfig>(computes[g].hw_config);
        if (welford_unpack_fp32_active) {
            compute_hw.unpack_modes[group_dfb(IN, g)] = UnpackMode::UnpackToDest;
        }
        if (welford_fp32_alias) {
            compute_hw.unpack_modes[group_dfb(IN0_WELFORD, g)] = UnpackMode::UnpackToDest;
        }
        if (fp32_sfpu_normalizer) {
            compute_hw.unpack_modes[DFBSpecName{EX_GLOBAL_FP32}] = UnpackMode::UnpackToDest;
            compute_hw.unpack_modes[DFBSpecName{EX2PE_FP32}] = UnpackMode::UnpackToDest;
        }
        if (fp32_dest_acc_en) {
            for (const auto& binding : computes[g].dfb_bindings) {
                if (binding.endpoint_type != CONSUMER) {
                    continue;
                }
                const auto dfb = std::find_if(
                    spec.dataflow_buffers.begin(), spec.dataflow_buffers.end(), [&](const DataflowBufferSpec& d) {
                        return d.unique_id == binding.dfb_spec_name;
                    });
                if (dfb->data_format_metadata == tt::DataFormat::Float32 &&
                    !compute_hw.unpack_modes.contains(binding.dfb_spec_name)) {
                    compute_hw.unpack_modes[binding.dfb_spec_name] = UnpackMode::UnpackToSrc;
                }
            }
        }
    }

    // ---- Tensor parameters ----
    ProgramRunArgs run_args;
    auto add_tensor = [&](const TensorParamName& name, const Tensor& tensor) {
        const auto& mesh_tensor = tensor.mesh_tensor();
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = mesh_tensor.tensor_spec()});
        run_args.tensor_args.emplace(name, mesh_tensor);
    };
    add_tensor(INPUT, a);
    add_tensor(OUTPUT, output);
    if (gamma.has_value()) {
        add_tensor(GAMMA, gamma.value());
    }
    if (beta.has_value()) {
        add_tensor(BETA, beta.value());
    }
    if (input_mask.has_value()) {
        add_tensor(INPUT_MASK, input_mask.value());
    }
    std::vector<KernelSpec*> mean_rstd_writers;
    std::vector<KernelSpec*> mean_rstd_computes;
    for (uint32_t g = 0; g < num_core_groups; ++g) {
        mean_rstd_writers.push_back(&writers[g]);
        mean_rstd_computes.push_back(&computes[g]);
    }
    add_group_norm_mean_rstd_spec(
        spec, run_args, mean_rstd_writers, mean_rstd_computes, tensor_args, single_tile_size, dfb_data_format);

    // Runtime Args
    uint32_t eps_u = std::bit_cast<uint32_t>(eps);

    std::vector<KernelRunArgs> reader_run_args;
    std::vector<KernelRunArgs> writer_run_args;
    for (uint32_t g = 0; g < num_core_groups; ++g) {
        reader_run_args.push_back(KernelRunArgs{.kernel = readers[g].unique_id});
        writer_run_args.push_back(KernelRunArgs{.kernel = writers[g].unique_id});
    }

    for (size_t i = 0; i < mcast_groups.size(); ++i) {
        auto group = mcast_groups[i];
        const auto& virtual_group = mcast_virtual_groups[i];
        bool rectangle_grid = is_rectangle_grid(group);

        for (size_t j = 0; j < group.size(); ++j) {
            CoreCoord core = group[j];
            CoreCoord virtual_core = virtual_group[j];
            const bool in_group_1 = equal_batches_per_core || (virtual_core.y <= last_row_with_extra_batch);
            uint32_t in0_start_id = 0;
            uint32_t out_tile_start_id = 0;
            if (in_group_1) {
                in0_start_id = per_core_Mt_group_1 * Wt * virtual_core.y + per_core_Nt * virtual_core.x;
                out_tile_start_id = per_core_Mt_group_1 * Wt * virtual_core.y + per_core_Nt * virtual_core.x;
            } else {
                in0_start_id = per_core_Mt_group_1 * Wt * (last_row_with_extra_batch + 1) +
                               per_core_Mt_group_2 * Wt * (virtual_core.y - last_row_with_extra_batch - 1) +
                               per_core_Nt * virtual_core.x;
                out_tile_start_id = in0_start_id;
            }

            std::vector<CoreCoord> mcast_group_first;
            std::vector<CoreCoord> mcast_group_mid(group);
            std::vector<CoreCoord> mcast_group_last;
            if (!rectangle_grid) {
                split_and_form_rectangle_grids(group, mcast_group_first, mcast_group_mid, mcast_group_last);
            }

            CoreCoord mcast_start = device->worker_core_from_logical_core(mcast_group_mid.front());
            CoreCoord mcast_end = device->worker_core_from_logical_core(mcast_group_mid.back());

            if (reader_noc == NOC::NOC_1) {
                std::swap(mcast_start, mcast_end);
            }
            auto& reader_args = reader_run_args[in_group_1 ? 0 : 1];
            AddRuntimeArgsForNode(
                reader_args.runtime_arg_values,
                core,
                {
                    {"start_id", in0_start_id},
                    {"out_start_id", out_tile_start_id},
                    {"num_channels_tiles", Wt},
                    {"has_mcast_first_group", static_cast<uint32_t>(!mcast_group_first.empty())},
                    {"has_mcast_last_group", static_cast<uint32_t>(!mcast_group_last.empty())},
                    {"mcast_dest_noc_start_x", mcast_start.x},
                    {"mcast_dest_noc_start_y", mcast_start.y},
                    {"mcast_dest_noc_end_x", mcast_end.x},
                    {"mcast_dest_noc_end_y", mcast_end.y},
                    {"num_mcast_cores_mid_group",
                     static_cast<uint32_t>(
                         !mcast_group_first.empty() ? mcast_group_mid.size() : mcast_group_mid.size() - 1)},
                });

            // The first / last group rectangles are only read when their flag is set; nodes without
            // one get zeros, the value the kernel holds for an absent group.
            uint32_t mcast_first_start_x = 0;
            uint32_t mcast_first_start_y = 0;
            uint32_t mcast_first_end_x = 0;
            uint32_t mcast_first_end_y = 0;
            uint32_t num_mcast_cores_first_group = 0;
            if (!mcast_group_first.empty()) {
                CoreCoord mcast_first_start = device->worker_core_from_logical_core(mcast_group_first.front());
                CoreCoord mcast_first_end = device->worker_core_from_logical_core(mcast_group_first.back());

                if (reader_noc == NOC::NOC_1) {
                    std::swap(mcast_start, mcast_end);
                }
                mcast_first_start_x = mcast_first_start.x;
                mcast_first_start_y = mcast_first_start.y;
                mcast_first_end_x = mcast_first_end.x;
                mcast_first_end_y = mcast_first_end.y;
                num_mcast_cores_first_group = mcast_group_first.size() - 1;
            }
            uint32_t mcast_last_start_x = 0;
            uint32_t mcast_last_start_y = 0;
            uint32_t mcast_last_end_x = 0;
            uint32_t mcast_last_end_y = 0;
            uint32_t num_mcast_cores_last_group = 0;
            if (!mcast_group_last.empty()) {
                CoreCoord mcast_last_start = device->worker_core_from_logical_core(mcast_group_last.front());
                CoreCoord mcast_last_end = device->worker_core_from_logical_core(mcast_group_last.back());

                if (reader_noc == NOC::NOC_1) {
                    std::swap(mcast_start, mcast_end);
                }
                mcast_last_start_x = mcast_last_start.x;
                mcast_last_start_y = mcast_last_start.y;
                mcast_last_end_x = mcast_last_end.x;
                mcast_last_end_y = mcast_last_end.y;
                num_mcast_cores_last_group = mcast_group_last.size();
            }
            AddRuntimeArgsForNode(
                reader_args.runtime_arg_values,
                core,
                {
                    {"mcast_first_group_dest_noc_start_x", mcast_first_start_x},
                    {"mcast_first_group_dest_noc_start_y", mcast_first_start_y},
                    {"mcast_first_group_dest_noc_end_x", mcast_first_end_x},
                    {"mcast_first_group_dest_noc_end_y", mcast_first_end_y},
                    {"num_mcast_cores_first_group", num_mcast_cores_first_group},
                    {"mcast_last_group_dest_noc_start_x", mcast_last_start_x},
                    {"mcast_last_group_dest_noc_start_y", mcast_last_start_y},
                    {"mcast_last_group_dest_noc_end_x", mcast_last_end_x},
                    {"mcast_last_group_dest_noc_end_y", mcast_last_end_y},
                    {"num_mcast_cores_last_group", num_mcast_cores_last_group},
                });

            std::vector<uint32_t> mcast_noc_x;
            std::vector<uint32_t> mcast_noc_y;
            mcast_noc_x.reserve(group.size());
            mcast_noc_y.reserve(group.size());
            for (const auto& gcore : group) {
                CoreCoord coord = device->worker_core_from_logical_core(gcore);
                mcast_noc_x.push_back(coord.x);
            }
            for (const auto& gcore : group) {
                CoreCoord coord = device->worker_core_from_logical_core(gcore);
                mcast_noc_y.push_back(coord.y);
            }
            reader_args.runtime_array_arg_values["noc_coord_x"][core] = mcast_noc_x;
            reader_args.runtime_array_arg_values["noc_coord_y"][core] = mcast_noc_y;
        }
    }

    // writer
    uint32_t gamma_tile_start_id = 0;
    uint32_t beta_tile_start_id = 0;
    uint32_t input_mask_tile_start_id = 0;
    // Non-aligned C split across cores: every core holds the same whole groups, so all cores use the same mask tiles.
    const bool shared_mask_groups = num_virtual_cols > 1 && C % tile_width != 0;
    uint32_t curr_virtual_core_x = 0;
    for (size_t i = 0; i < core_coords.size(); ++i) {
        auto core = core_coords[i];
        auto virtual_core = virtual_core_coords[i];
        const bool in_group_1 = equal_batches_per_core || (virtual_core.y <= last_row_with_extra_batch);
        uint32_t out_tile_start_id = 0;
        if (in_group_1) {
            out_tile_start_id = per_core_Mt_group_1 * Wt * virtual_core.y + per_core_Nt * virtual_core.x;
        } else {
            out_tile_start_id = per_core_Mt_group_1 * Wt * (last_row_with_extra_batch + 1) +
                                per_core_Mt_group_2 * Wt * (virtual_core.y - last_row_with_extra_batch - 1) +
                                per_core_Nt * virtual_core.x;
        }
        if (virtual_core.x > curr_virtual_core_x) {
            curr_virtual_core_x++;
            if (gamma.has_value()) {
                gamma_tile_start_id = (gamma_tile_start_id + gamma_beta_num_cols_tile_per_core) %
                                      (gamma.value().physical_volume() / tile_width);
            }
            if (beta.has_value()) {
                beta_tile_start_id = (beta_tile_start_id + gamma_beta_num_cols_tile_per_core) %
                                     (beta.value().physical_volume() / tile_width);
            }
            if (input_mask.has_value() && !shared_mask_groups) {
                // Wrap on the set size, not the whole tensor: the row-masked set is an offset off this.
                input_mask_tile_start_id = (input_mask_tile_start_id + input_mask_num_tiles_per_core) % mask_set_tiles;
            }
        }

        // Per-core: under synthesis the valid-row count, on the DRAM path where to read the
        // row-masked set from. Cores that do not hold a batch's final row-tile get values that
        // make the second set identical to the first.
        const bool owns_pad_tile = pad.active && group_norm_core_owns_pad_tile(virtual_core.y, num_cores_per_batch);
        AddRuntimeArgsForNode(
            writer_run_args[in_group_1 ? 0 : 1].runtime_arg_values,
            core,
            {
                {"eps", eps_u},
                {"out_start_id", out_tile_start_id},
                {"gamma_tile_start_id", gamma_tile_start_id},
                {"beta_tile_start_id", beta_tile_start_id},
                {"input_mask_tile_start_id", input_mask_tile_start_id},
                {"num_channels_tiles", Wt},
                {synth_mask ? "mask_rows_valid" : "input_mask_row_tile_start_id",
                 synth_mask ? (owns_pad_tile ? pad.rows_in_last_tile : tile_height)
                            : (input_mask_tile_start_id + (owns_pad_tile ? mask_set_tiles : 0))},
            });
        add_group_norm_mean_rstd_writer_args(
            writer_run_args[in_group_1 ? 0 : 1].runtime_arg_values,
            core,
            tensor_args,
            out_tile_start_id,
            Wt,
            a.padded_shape()[1] * a.padded_shape()[2] / tile_height,
            num_channels_per_group,
            tile_width);
    }

    // ---- Assemble ----
    spec.semaphores = {
        SemaphoreSpec{.unique_id = REDUCE_SENDER_SEM, .target_nodes = all_cores},
    };
    for (uint32_t g = 0; g < num_core_groups; ++g) {
        spec.work_units.push_back(WorkUnitSpec{
            .name = g == 0 ? "group_1" : "group_2",
            .kernels = {readers[g].unique_id, writers[g].unique_id, computes[g].unique_id},
            .target_nodes = cores_group[g],
        });
        spec.kernels.push_back(std::move(readers[g]));
        spec.kernels.push_back(std::move(writers[g]));
        spec.kernels.push_back(std::move(computes[g]));
        run_args.kernel_run_args.push_back(std::move(reader_run_args[g]));
        run_args.kernel_run_args.push_back(std::move(writer_run_args[g]));
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim

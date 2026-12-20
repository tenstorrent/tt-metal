// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_device_operation.hpp"
#include "groupnorm_program_utils.hpp"
#include "kernels/groupnorm_constants.hpp"

#include <algorithm>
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
GroupNormDeviceOperation::GroupNormMcastProgramFactory::create_program_artifacts(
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

    std::uint32_t groupnorm_mode =
        static_cast<std::uint32_t>(use_welford ? GroupNormMode::TWO_PASS : GroupNormMode::TILE_REDUCTION);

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

    const auto& shape = a.padded_shape();
    const uint32_t H = shape[1] * shape[2] * num_batches;
    const uint32_t W = shape[3];
    // Logical channel count: defines the groups. W (padded) only sizes the tiles.
    const uint32_t C = a.logical_shape()[3];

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
    const uint32_t per_core_N = geometry.per_core_width;
    const uint32_t per_core_Nt = geometry.per_core_width_tiles;
    const uint32_t num_channels_per_group = geometry.channels_per_group;
    const uint32_t num_channels_per_group_mod_tile_w = geometry.channels_per_group_mod_tile_width;
    const uint32_t num_cores_per_batch = geometry.num_cores_per_batch;
    const uint32_t num_cores_per_group = geometry.num_cores_per_group;
    const uint32_t num_batches_per_core_group_1 = geometry.batches_per_core_group_1;
    const uint32_t num_groups_per_core = geometry.groups_per_core;
    const bool row_wise = false;
    auto all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, grid_size, row_wise);

    TT_FATAL(
        (!use_welford) || (num_groups_per_core <= 16),
        "num_groups_per_core ({}) must be <= 16 when use_welfords is true.",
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

    TT_FATAL(
        num_batches_per_core_group_1 > 0,
        "num_batches_per_core_group_1 must be > 0 (got 0). This indicates an internal grid sizing error.");
    const uint32_t num_rows_per_batch_per_core_group_1 = geometry.rows_per_batch_per_core_group_1;
    const uint32_t block_wt = geometry.block_width_tiles;
    const uint32_t num_groups_per_reset = geometry.num_groups_per_reset;
    const uint32_t block_ht_group_1 = geometry.block_height_tiles_group_1;
    // The statistics loops in the compute kernel fill subblock_wt tiles in one DEST acquire; FP32 DEST
    // has room for four tiles under half sync (same bound as the sharded factory).
    uint32_t subblock_wt = get_max_subblock(block_wt, fp32_dest_acc_en && !dst_full_sync_en ? 4 : 8);
    uint32_t num_subblocks_w = block_wt / subblock_wt;
    const uint32_t block_wt_last = geometry.last_block_width_tiles;

    if (auto_num_out_blocks && !use_welford && !fp32_dest_acc_en) {
        num_out_blocks = groupnorm_bf16_num_out_blocks(num_out_blocks, block_ht_group_1, block_wt);
    }

    TT_FATAL(
        block_ht_group_1 > 0,
        "block_h (tile height per core per batch) is 0. The core grid is too large for the input spatial dimensions. "
        "per_core_Mt={}, num_batches_per_core={}, grid=({},{}), Ht={}.",
        per_core_Mt_group_1,
        num_batches_per_core_group_1,
        grid_size.x,
        grid_size.y,
        Ht);
    TT_FATAL(
        num_out_blocks > 0 && num_out_blocks <= block_ht_group_1,
        "num_out_blocks ({}) must be in [1, block_h ({})]. "
        "Reduce num_out_blocks or increase input spatial dimensions.",
        num_out_blocks,
        block_ht_group_1);

    const bool equal_batches_per_core = geometry.equal_batches_per_core;

    uint32_t per_core_N_bytes_padded = tt::round_up(per_core_N * datum_size_bytes, output.mesh_buffer().alignment());
    bool reader_repack_output = (per_core_N % tile_width) != 0;
    bool tilize_in = a.layout() == Layout::ROW_MAJOR;
    bool untilize_out = output.layout() == Layout::ROW_MAJOR;

    // Groups that straddle tiles need out_block_h == 1, or the untilize corrupts later tile-rows.
    if (!use_welford && untilize_out && block_wt_last != block_wt) {
        log_warning(
            tt::LogOp,
            "group_norm: ROW_MAJOR output with tile-straddling groups requires out_block_h==1; overriding "
            "requested num_out_blocks={} with {}.",
            num_out_blocks,
            block_ht_group_1);
        num_out_blocks = block_ht_group_1;
    }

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
    TT_FATAL(per_core_M_group_1 % tile_height == 0, "per_core_M must be divisible by TILE_HEIGHT");
    TT_FATAL(C % num_groups == 0, "Tensor C ({}) must be divisible by num_groups ({})", C, num_groups);
    TT_FATAL(W % per_core_N == 0, "W dim ({}) must be divisible by per_core_N ({})", W, per_core_N);

    if (input_mask.has_value()) {
        TT_FATAL(
            input_mask.value().padded_shape()[3] == block_wt * tile_width,
            "input mask width ({}) must have the same width as block_wt * TILE_WIDTH ({})",
            input_mask.value().padded_shape()[3],
            block_wt * tile_width);
    }

    // Non-tile-aligned H*W: corrected reduce scaler + the row-masked mask set. See
    // compute/groupnorm.cpp and GroupNormPadCorrection.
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

    uint32_t in0_block_tiles_group_1 = block_ht_group_1 / num_out_blocks * block_wt;
    uint32_t in0_DFB_size_group_1 = in0_block_tiles_group_1 * in_single_tile_size;
    uint32_t in_DFB_size_group_1 = in0_block_tiles_group_1 * in_single_tile_size;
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
    uint32_t x_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t xmm_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t ex_partial_DFB_size = single_tile_size * (use_welford ? 2 : 1);
    uint32_t ex2_partial_DFB_size = single_tile_size;
    uint32_t ex_global_DFB_size = ex_partial_DFB_size * (use_welford ? num_groups_per_core : 1);
    uint32_t ex2_global_DFB_size = ex2_partial_DFB_size;
    uint32_t xmm2_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t xmm3_DFB_size_group_1 = interm_block_tiles_group_1 * single_tile_size;
    uint32_t ex2pe_DFB_size = use_welford ? single_tile_size * num_groups_per_core : ex_partial_DFB_size;
    uint32_t out_DFB_size_group_1 = in0_block_tiles_group_1 * out_single_tile_size;

    if (use_welford) {
        x_DFB_size_group_1 = single_tile_size * 1;
        // dfb_xmm double buffer. After the Welford mask-multiply reorder
        // (`((x − μ) · rsqrt) · mask`), only one tile is live in dfb_xmm at
        // a time, so the allocation drops from 3 to 2.
        xmm_DFB_size_group_1 = single_tile_size * 2;
    }

    // in_resident holds the whole per-core group, tilized once and reused by all three passes.
    uint32_t in_tilized_DFB_size_group_1 = 0;
    if (!use_welford && tilize_in) {
        in_tilized_DFB_size_group_1 =
            groupnorm_tilized_group_tiles(block_ht_group_1, num_out_blocks, block_wt) * in_single_tile_size;
    }

    // When one core-local batch fits in L1, retain it through both statistics
    // traversals and final normalization. The in0/in0_welford aliases share
    // this allocation, so the full FP32 two-pass path then needs one input read
    // instead of three. Keep a 5% margin for non-DFB L1 users.
    const std::uint32_t replay_input_tiles_group_1 = block_ht_group_1 * per_core_Nt;
    const std::uint32_t replay_input_size_group_1 = replay_input_tiles_group_1 * in_single_tile_size;
    const bool sfpu_two_pass_l1_replay = interleaved_plan.replay_group_1;
    if (sfpu_two_pass_l1_replay) {
        in0_DFB_size_group_1 = replay_input_size_group_1;
    }

    std::vector<CoreCoord> core_coords = grid_to_cores(num_cores, num_actual_cols, num_actual_rows, row_wise);
    std::vector<CoreCoord> virtual_core_coords = grid_to_cores(num_cores, num_virtual_cols, num_virtual_rows, row_wise);
    if ((device->arch() == tt::ARCH::BLACKHOLE || device->arch() == tt::ARCH::WORMHOLE_B0) && use_welford &&
        !sfpu_two_pass_l1_replay && a.layout() == Layout::TILE && a.memory_config().buffer_type() == BufferType::DRAM &&
        per_core_Nt == 1 && num_actual_cols == num_virtual_cols && num_virtual_cols == device->num_dram_channels() &&
        Wt == num_virtual_cols && detail::preferred_noc_for_dram_read(device->arch()) == NOC::NOC_0) {
        // Each virtual column reads one DRAM bank. Keep NoC0 responses near their
        // preferred worker columns so banks sharing a NoC row do not wrap over
        // each other's links. Reorder whole columns, preserving multicast groups
        // and the virtual ordering used by input, output, mask and affine offsets.
        const auto preferred = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
        const auto device_columns = device->compute_with_storage_grid_size().x;
        std::vector<uint32_t> column_order(num_actual_cols);
        std::vector<bool> used(num_actual_cols, false);
        for (uint32_t bank = 0; bank < num_virtual_cols; ++bank) {
            for (uint32_t offset = 0; offset < device_columns; ++offset) {
                const uint32_t column = (preferred.at(bank).x + offset) % device_columns;
                if (column < num_actual_cols && !used[column]) {
                    column_order[bank] = column;
                    used[column] = true;
                    break;
                }
            }
        }
        for (auto& core : core_coords) {
            core.x = column_order[core.x];
        }
    }
    std::set<CoreRange> all_cores_group_1_core_ranges;
    for (size_t i = 0; i < num_cores; ++i) {
        all_cores_group_1_core_ranges.insert(CoreRange(core_coords[i]));
    }
    CoreRangeSet all_cores_group_1 = CoreRangeSet(all_cores_group_1_core_ranges);

    std::set<CoreRange> mcast_sender_core_ranges_group_1;
    std::set<CoreRange> mcast_sender_core_ranges_all;
    std::set<CoreRange> mcast_receiver_core_ranges_group_1;
    std::set<CoreRange> mcast_receiver_core_ranges_all;
    uint32_t core_index_offset = 0;
    uint32_t sender_groups_count =
        equal_batches_per_core ? (num_batches / num_batches_per_core_group_1) : num_virtual_rows;
    for (uint32_t i = 0; i < sender_groups_count; ++i) {
        uint32_t core_index = core_index_offset;
        // One sender per channel column.
        for (uint32_t j = 0; j < num_virtual_cols; ++j) {
            mcast_sender_core_ranges_all.insert(CoreRange(core_coords[core_index]));
            mcast_sender_core_ranges_group_1.insert(CoreRange(core_coords[core_index]));
            core_index += num_virtual_rows;
        }
        core_index_offset += num_cores_per_batch;
    }
    for (size_t i = 0; i < num_cores; ++i) {
        if (!mcast_sender_core_ranges_all.contains(CoreRange(core_coords[i]))) {
            mcast_receiver_core_ranges_all.insert(CoreRange(core_coords[i]));
            mcast_receiver_core_ranges_group_1.insert(CoreRange(core_coords[i]));
        }
    }
    CoreRangeSet mcast_sender_cores_group_1 = CoreRangeSet(mcast_sender_core_ranges_group_1);
    CoreRangeSet mcast_receiver_cores_group_1 = CoreRangeSet(mcast_receiver_core_ranges_group_1);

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
    const KernelSpecName READER_SENDER{"reader_sender"};
    const KernelSpecName READER_RECEIVER{"reader_receiver"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_SENDER{"compute_sender"};
    const KernelSpecName COMPUTE_RECEIVER{"compute_receiver"};

    const SemaphoreSpecName REDUCE_SENDER_SEM{"reduce_sender"};
    const SemaphoreSpecName REDUCE_RECEIVER_SEM{"reduce_receiver"};

    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName GAMMA{"gamma"};
    const TensorParamName BETA{"beta"};
    const TensorParamName INPUT_MASK{"input_mask"};

    const DFBSpecName DFB_IN0{"in0"};
    const DFBSpecName DFB_IN0_WELFORD{"in0_welford"};
    const DFBSpecName DFB_OUT0{"out0"};
    const DFBSpecName DFB_IN{"in"};
    const DFBSpecName DFB_IN_RESIDENT{"in_resident"};
    const DFBSpecName DFB_OUT_RM{"out_rm"};
    const DFBSpecName DFB_REREAD_RM{"reread_rm"};
    const DFBSpecName DFB_SCALER{"scaler"};
    const DFBSpecName DFB_EPS{"eps"};
    const DFBSpecName DFB_SCALER_GLOBAL{"scaler_global"};
    const DFBSpecName DFB_GAMMA{"gamma"};
    const DFBSpecName DFB_BETA{"beta"};
    const DFBSpecName DFB_INPUT_MASK{"input_mask"};
    const DFBSpecName DFB_REPACK{"repack"};
    const DFBSpecName DFB_REPACK_OUT{"repack_out"};
    const DFBSpecName DFB_X{"x"};
    const DFBSpecName DFB_XMM{"xmm"};
    const DFBSpecName DFB_REREAD_OUT{"reread_out"};
    const DFBSpecName DFB_REREAD_WRITE_OUT{"reread_write_out"};
    const DFBSpecName DFB_EX_PARTIAL{"ex_partial"};
    const DFBSpecName DFB_EX2_PARTIAL{"ex2_partial"};
    const DFBSpecName DFB_EX_EXTERNAL{"ex_external"};
    const DFBSpecName DFB_EX_GLOBAL{"ex_global"};
    const DFBSpecName DFB_EX{"ex"};
    const DFBSpecName DFB_EX_GLOBAL_FP32{"ex_global_fp32"};
    const DFBSpecName DFB_EX2_GLOBAL{"ex2_global"};
    const DFBSpecName DFB_EX2{"ex2"};
    const DFBSpecName DFB_EX2PE{"ex2pe"};
    const DFBSpecName DFB_EX2PE_FP32{"ex2pe_fp32"};
    const DFBSpecName DFB_ROW_STATS{"row_stats"};
    const DFBSpecName DFB_ROW_AFFINE{"row_affine"};

    // The receiver reader and compute kernels exist only when a mcast group has receivers.
    const bool has_receiver_kernel = !mcast_receiver_cores_group_1.ranges().empty();

    // Non-welford, more than one core per mcast group: the sender compute writes the combined statistics
    // into ex / ex2 and the readers fill ex_global / ex2_global on every core. With one core per group
    // compute fills the global buffers itself and the reader leaves them alone.
    const bool reader_fills_ex_global = num_cores_per_mcast_group > 1;

    KernelSpec::CompilerOptions::Defines reader_defines;
    if (reader_fills_ex_global) {
        reader_defines["READER_FILLS_EX_GLOBAL"] = "1";
    }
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
    // The welford-fp32 alias selects the readers' in0_welford binding, so it reaches them as a define.
    if (welford_fp32_alias) {
        reader_defines["WELFORD_FP32_ALIAS"] = "1";
    }

    KernelSpec::CompileTimeArgs reader_mcast_receiver_compile_time_args = {
        {"num_batch_group", num_groups_per_core * num_batches_per_core_group_1},
        {"num_batches", num_batches_per_core_group_1},
        {"per_core_N", per_core_Nt},
        {"per_core_N_bytes", per_core_N_bytes_padded},
        {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
        {"datum_size_bytes", datum_size_bytes},
        {"per_core_M", per_core_Mt_group_1},
        {"tile_height", tile_height},
        {"tile_width", tile_width},
        {"block_h", block_ht_group_1},
        {"block_w", block_wt},
        {"block_hw", block_ht_group_1 * block_wt},
        {"num_cols_per_group", num_channels_per_group_mod_tile_w},
        {"num_tiles_per_batch", per_core_Mt_group_1 * Wt / num_batches_per_core_group_1},
        {"block_w_last", block_wt_last},
        {"GROUP_SIZE_IS_POWER_OF_2",
         static_cast<uint32_t>((num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
        {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_width)},
        {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_width)},
        {"num_out_blocks", num_out_blocks},
        {"num_channels_per_group", num_channels_per_group},
        {"num_rows_per_group", num_rows_per_batch_per_core_group_1},
        {"stats_is_fp32", static_cast<uint32_t>(stats_is_fp32)},
        {"sfpu_two_pass_l1_replay", static_cast<uint32_t>(sfpu_two_pass_l1_replay)},
    };
    KernelSpec::CompileTimeArgs reader_mcast_sender_compile_time_args = reader_mcast_receiver_compile_time_args;
    reader_mcast_sender_compile_time_args["num_mcast_cores"] = num_cores_per_mcast_group;

    tt::tt_metal::NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    tt::tt_metal::NOC reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());

    // The readers keep the legacy (RISCV_0, preferred DRAM-read NOC) placement, which matches
    // neither default DM config.
    const auto reader_hw_config = DataMovementHardwareConfig{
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
    };

    // Welford readers use the _metal2 forks: the legacy files are also bound by
    // experimental/ccl/dit_fused_distributed_groupnorm, which is still on the legacy API.
    KernelSpec reader_mcast_sender_spec{
        .unique_id = READER_SENDER,
        .source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_reader_mcast_sender_unary_gn_metal2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "reader_mcast_sender_unary_gn.cpp"),
        .compiler_options = {.defines = reader_defines},
        .compile_time_args = reader_mcast_sender_compile_time_args,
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
        .hw_config = reader_hw_config,
    };

    KernelSpec reader_mcast_receiver_spec{
        .unique_id = READER_RECEIVER,
        .source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_reader_mcast_receiver_unary_gn_metal2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "reader_mcast_receiver_unary_gn.cpp"),
        .compiler_options = {.defines = reader_defines},
        .compile_time_args = reader_mcast_receiver_compile_time_args,
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "start_id",
                        "out_start_id",
                        "num_channels_tiles",
                        "mcast_sender_noc_x",
                        "mcast_sender_noc_y",
                    },
            },
        .hw_config = reader_hw_config,
    };

    // Both readers drive the cross-core reduction handshake and read the input. The non-welford
    // readers also re-read the output, which they accumulate into across groups.
    for (KernelSpec* reader : {&reader_mcast_sender_spec, &reader_mcast_receiver_spec}) {
        reader->semaphore_bindings = {
            SemaphoreBinding{
                .semaphore_spec_name = REDUCE_SENDER_SEM,
                .accessor_name = "reduce_sender",
            },
            SemaphoreBinding{
                .semaphore_spec_name = REDUCE_RECEIVER_SEM,
                .accessor_name = "reduce_receiver",
            },
        };
        reader->tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUT,
            .accessor_name = "src",
        });
        if (!use_welford) {
            reader->tensor_bindings.push_back(TensorBinding{
                .tensor_parameter_name = OUTPUT,
                .accessor_name = "out",
            });
        }
    }

    KernelSpec::CompileTimeArgs writer_compile_time_args = {
        {"is_mcast_sender", 1},
        {"num_cols_tile_gamma_beta", gamma_beta_num_cols_tile_per_core},
        {"per_core_M", per_core_Mt_group_1},
        {"per_core_N", per_core_Nt},
        {"per_core_N_bytes", per_core_N * datum_size_bytes},
        {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
        {"num_groups_per_core", num_groups_per_core},
        {"num_batches_per_core", num_batches_per_core_group_1},
        {"num_cols_per_group", num_channels_per_group_mod_tile_w},
        {"num_channels_per_group", num_channels_per_group},
        {"num_tiles_per_batch", per_core_Mt_group_1 * Wt / num_batches_per_core_group_1},
        {"block_w_last", block_wt_last},
        {"GROUP_SIZE_IS_POWER_OF_2",
         static_cast<uint32_t>((num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
        {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_width)},
        {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_width)},
        {"num_out_blocks", num_out_blocks},
        {"block_h", block_ht_group_1},
        {"block_w", block_wt},
        {"block_hw", block_ht_group_1 * block_wt},
        {"groupnorm_mode", groupnorm_mode},
        {"tile_width", tile_width},
        {"tile_hw", tile_hw},
        {"reduce_factor_w", num_rows_per_batch_per_core_group_1 * num_channels_per_group},
        {"reduce_factor_c", num_cores_per_batch * num_cores_per_group},
        {"logical_hw", pad.kernel_logical_hw},
        {"padded_hw", pad.padded_hw},
        {"pad_scaler_bits", pad.scaler_bits(num_rows_per_batch_per_core_group_1 * num_channels_per_group)},
        {"has_row_mask", static_cast<uint32_t>(pad.active)},
    };

    if (gamma.has_value() && gamma.value().layout() == Layout::ROW_MAJOR) {
        auto gamma_stick_size = gamma.value().padded_shape()[3] * gamma.value().element_size();
        writer_compile_time_args["page_size"] = gamma_stick_size;
    } else if (beta.has_value() && beta.value().layout() == Layout::ROW_MAJOR) {
        auto beta_stick_size = beta.value().padded_shape()[3] * beta.value().element_size();
        writer_compile_time_args["page_size"] = beta_stick_size;
    } else {
        writer_compile_time_args["page_size"] = tile_hw * datum_size_bytes;
    }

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

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_writer_unary_gn_rm_gb_metal2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "writer_unary_gn_rm_gb.cpp"),
        .compiler_options = {.defines = writer_defines},
        .compile_time_args = writer_compile_time_args,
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
        // The writer keeps the legacy (RISCV_1, preferred DRAM-write NOC) placement, which matches
        // neither default DM config.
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
    writer_spec.tensor_bindings.push_back(TensorBinding{
        .tensor_parameter_name = OUTPUT,
        .accessor_name = "out",
    });
    if (gamma.has_value()) {
        writer_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = GAMMA,
            .accessor_name = "gamma",
        });
    }
    if (beta.has_value()) {
        writer_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = BETA,
            .accessor_name = "beta",
        });
    }
    if (input_mask.has_value()) {
        writer_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUT_MASK,
            .accessor_name = "input_mask",
        });
    }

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

    auto make_compute_compile_time_args = [&](bool is_mcast_sender) {
        KernelSpec::CompileTimeArgs args = {
            {"is_mcast_sender", static_cast<uint32_t>(is_mcast_sender)},
            {"num_cores_per_mcast_group", num_cores_per_mcast_group},
            {"batch", num_batches_per_core_group_1},
            {"group", num_groups_per_core},
            {"block_h", block_ht_group_1},
            {"block_w", block_wt},
            {"block_hw", block_ht_group_1 * block_wt},
            {"subblock_w", subblock_wt},
            {"num_subblocks_w", num_subblocks_w},
            {"per_core_M", per_core_Mt_group_1},
            {"per_core_N", per_core_Nt},
            {"per_core_MN", per_core_Mt_group_1 * per_core_Nt},
            {"per_core_N_tile_bytes", per_core_Nt * tile_hw * datum_size_bytes},
            {"num_groups_per_reset", num_groups_per_reset},
            {"single_tile_size_bytes", single_tile_size},
            {"num_tiles_per_batch", per_core_Mt_group_1 * Wt / num_batches_per_core_group_1},
            {"num_tiles_input_mask", num_groups_per_core * block_wt * mask_sets},
            {"num_cols_per_group", num_channels_per_group_mod_tile_w},
            {"block_w_last", block_wt_last},
            {"GROUP_SIZE_IS_POWER_OF_2",
             static_cast<uint32_t>((num_channels_per_group_mod_tile_w & (num_channels_per_group_mod_tile_w - 1)) == 0)},
            {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_channels_per_group < tile_width)},
            {"group_row_offset", num_channels_per_group - ((block_wt - 1) * tile_width)},
            {"num_out_blocks", num_out_blocks},
            {"num_channels_per_group", num_channels_per_group},
            {"num_rows_per_group", num_rows_per_batch_per_core_group_1},
            {"tile_width", tile_width},
            {"logical_hw", pad.kernel_logical_hw},
            {"padded_hw", pad.padded_hw},
            {"has_row_mask", static_cast<uint32_t>(pad.active)},
            {"sfpu_two_pass_l1_replay", static_cast<uint32_t>(sfpu_two_pass_l1_replay)},
            {"sfpu_two_pass_reciprocal",
             std::bit_cast<uint32_t>(
                 1.0f / static_cast<float>(
                            std::max(1U, num_channels_per_group * num_rows_per_batch_per_core_group_1 / tile_width)))},
            {"welford_unpack_fp32_active", static_cast<uint32_t>(welford_unpack_fp32_active)},
            {"enable_fp32_reconfig", static_cast<uint32_t>(enable_fp32_reconfig)},
        };
        return args;
    };

    // Welford compute uses the _metal2 fork, for the same reason as the welford readers.
    const char* compute_kernel_path =
        (use_welford
             ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/welford_groupnorm_metal2.cpp"
             : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/groupnorm.cpp");

    // The legacy API built a compute kernel with no explicit level at O3. On Quasar, groupnorm.cpp at O3 overflows
    // TRISC0's 0x6000-byte code region (tenstorrent/tt-metal#70589); at O2 it fits.
    const KernelBuildOptLevel compute_opt_level =
        device->arch() == tt::ARCH::QUASAR ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3;

    KernelSpec compute_sender_spec{
        .unique_id = COMPUTE_SENDER,
        .source = compute_kernel_path,
        .compiler_options = {.defines = eltwise_binary_defines, .opt_level = compute_opt_level},
        .compile_time_args = make_compute_compile_time_args(true),
        .hw_config = to_compute_hardware_config(compute_kernel_config),
    };
    KernelSpec compute_receiver_spec{
        .unique_id = COMPUTE_RECEIVER,
        .source = compute_kernel_path,
        .compiler_options = {.defines = eltwise_binary_defines, .opt_level = compute_opt_level},
        .compile_time_args = make_compute_compile_time_args(false),
        .hw_config = to_compute_hardware_config(compute_kernel_config),
    };

    // ---- Dataflow buffers ----
    ProgramSpec spec{.name = "groupnorm_mcast"};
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

    // Bind a DFB on a kernel kind. The sender / receiver KernelSpecs of one kind cover disjoint
    // nodes, so both take the same role.
    auto bind = [](KernelSpec& kernel, const DFBSpecName& dfb, DFBEndpointType endpoint_type) {
        kernel.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = dfb,
            .accessor_name = dfb.get(),
            .endpoint_type = endpoint_type,
        });
    };
    auto bind_readers = [&](const DFBSpecName& dfb, DFBEndpointType endpoint_type) {
        bind(reader_mcast_sender_spec, dfb, endpoint_type);
        bind(reader_mcast_receiver_spec, dfb, endpoint_type);
    };
    auto bind_computes = [&](const DFBSpecName& dfb, DFBEndpointType endpoint_type) {
        bind(compute_sender_spec, dfb, endpoint_type);
        bind(compute_receiver_spec, dfb, endpoint_type);
    };
    auto self_loop_computes = [&](const DFBSpecName& dfb) {
        bind_computes(dfb, DFBEndpointType::PRODUCER);
        bind_computes(dfb, DFBEndpointType::CONSUMER);
    };
    auto writer_to_computes = [&](const DFBSpecName& dfb) {
        bind(writer_spec, dfb, DFBEndpointType::PRODUCER);
        bind_computes(dfb, DFBEndpointType::CONSUMER);
    };
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;

    // in0: the readers stream input tiles (or row-major sticks) in, compute consumes them.
    add_dfb(DFB_IN0, in0_DFB_size_group_1, in_single_tile_size, in_data_format);
    bind_readers(DFB_IN0, PRODUCER);
    bind_computes(DFB_IN0, CONSUMER);
    if (welford_fp32_alias) {
        // Same allocation as in0, pushed by the readers in lockstep and unpacked to DEST by compute.
        add_dfb(DFB_IN0_WELFORD, in0_DFB_size_group_1, in_single_tile_size, in_data_format);
        bind_readers(DFB_IN0_WELFORD, PRODUCER);
        bind_computes(DFB_IN0_WELFORD, CONSUMER);
        alias_group({DFB_IN0, DFB_IN0_WELFORD});
    }

    // out0: the affine (gamma / beta) result. The writer drains it for TILE output; for ROW_MAJOR
    // output compute untilizes it itself (or, under repack, the readers drain it).
    add_dfb(DFB_OUT0, out_DFB_size_group_1, out_single_tile_size, out_data_format);
    if (!untilize_out && (gamma.has_value() || beta.has_value())) {
        bind_computes(DFB_OUT0, PRODUCER);
        bind(writer_spec, DFB_OUT0, CONSUMER);
    } else if (untilize_out && reader_repack_output) {
        bind_computes(DFB_OUT0, PRODUCER);
        bind_readers(DFB_OUT0, CONSUMER);
    } else {
        self_loop_computes(DFB_OUT0);
    }

    // in: compute-only (tilized input for welford TILIZE_IN; gamma output ahead of beta otherwise).
    add_dfb(DFB_IN, in_DFB_size_group_1, in_single_tile_size, in_data_format);
    self_loop_computes(DFB_IN);

    // Resident tilized per-core group.
    if (in_tilized_DFB_size_group_1 > 0) {
        add_dfb(DFB_IN_RESIDENT, in_tilized_DFB_size_group_1, in_single_tile_size, in_data_format);
        self_loop_computes(DFB_IN_RESIDENT);
    }

    if (untilize_out) {
        // out_rm: compute untilizes the result, the writer drains row-major sticks.
        add_dfb(DFB_OUT_RM, in_DFB_size_group_1, in_single_tile_size, in_data_format);
        bind_computes(DFB_OUT_RM, PRODUCER);
        bind(writer_spec, DFB_OUT_RM, CONSUMER);

        // reread_rm scratch; only the legacy path accumulates across groups.
        if (!use_welford) {
            add_dfb(DFB_REREAD_RM, in_DFB_size_group_1, in_single_tile_size, in_data_format);
            bind_readers(DFB_REREAD_RM, PRODUCER);
            bind_computes(DFB_REREAD_RM, CONSUMER);
        }
    }

    if (!use_welford) {
        add_dfb(DFB_SCALER, in2_DFB_size, single_tile_size, dfb_data_format);
        writer_to_computes(DFB_SCALER);
    }

    add_dfb(DFB_EPS, in3_DFB_size, eps_single_tile_size, eps_dfb_data_format);
    writer_to_computes(DFB_EPS);

    if (!use_welford) {
        // The writer fills scaler_global on every core; only the sender compute uses it, but every compute drains it.
        add_dfb(DFB_SCALER_GLOBAL, in2_DFB_size, single_tile_size, dfb_data_format);
        writer_to_computes(DFB_SCALER_GLOBAL);
    }

    if (gamma.has_value()) {
        add_dfb(DFB_GAMMA, in5_DFB_size, gamma_beta_single_tile_size, gamma_beta_dfb_data_format);
        writer_to_computes(DFB_GAMMA);
    }
    if (beta.has_value()) {
        add_dfb(DFB_BETA, in6_DFB_size, gamma_beta_single_tile_size, gamma_beta_dfb_data_format);
        writer_to_computes(DFB_BETA);
    }
    if (input_mask.has_value() || synth_mask) {
        add_dfb(DFB_INPUT_MASK, in_mask_DFB_size, in_mask_single_tile_size, in_mask_dfb_data_format);
        writer_to_computes(DFB_INPUT_MASK);
    }
    if (reader_repack_output) {
        // repack (readers fill, compute tilizes) and repack_out (compute untilizes, readers drain)
        // share one allocation.
        add_dfb(DFB_REPACK, repack_DFB_size, in_single_tile_size, in_data_format);
        add_dfb(DFB_REPACK_OUT, repack_DFB_size, in_single_tile_size, in_data_format);
        bind_readers(DFB_REPACK, PRODUCER);
        bind_computes(DFB_REPACK, CONSUMER);
        bind_computes(DFB_REPACK_OUT, PRODUCER);
        bind_readers(DFB_REPACK_OUT, CONSUMER);
        alias_group({DFB_REPACK, DFB_REPACK_OUT});
    }

    add_dfb(DFB_X, x_DFB_size_group_1, single_tile_size, dfb_data_format);
    self_loop_computes(DFB_X);

    add_dfb(DFB_XMM, xmm_DFB_size_group_1, single_tile_size, dfb_data_format);
    self_loop_computes(DFB_XMM);

    if (!use_welford) {
        // reread_out: the readers re-read the output written so far; for ROW_MAJOR output compute
        // tilizes reread_rm into it instead.
        add_dfb(DFB_REREAD_OUT, xmm2_DFB_size_group_1, single_tile_size, dfb_data_format);
        if (untilize_out) {
            self_loop_computes(DFB_REREAD_OUT);
        } else {
            bind_readers(DFB_REREAD_OUT, PRODUCER);
            bind_computes(DFB_REREAD_OUT, CONSUMER);
        }
    }

    // reread_write_out: the normalized block before gamma / beta. The writer drains it directly when
    // there is neither gamma nor beta and the output is TILE; otherwise compute consumes it itself.
    add_dfb(DFB_REREAD_WRITE_OUT, xmm3_DFB_size_group_1, single_tile_size, dfb_data_format);
    if (!untilize_out && !gamma.has_value() && !beta.has_value()) {
        bind_computes(DFB_REREAD_WRITE_OUT, PRODUCER);
        bind(writer_spec, DFB_REREAD_WRITE_OUT, CONSUMER);
    } else {
        self_loop_computes(DFB_REREAD_WRITE_OUT);
    }

    // ex_partial (and ex2_partial): compute packs the local partial statistics, the readers read them.
    add_dfb(DFB_EX_PARTIAL, ex_partial_DFB_size, single_tile_size, dfb_data_format);
    bind_computes(DFB_EX_PARTIAL, PRODUCER);
    bind_readers(DFB_EX_PARTIAL, CONSUMER);

    if (!use_welford) {
        add_dfb(DFB_EX2_PARTIAL, ex_partial_DFB_size, single_tile_size, dfb_data_format);
        bind_computes(DFB_EX2_PARTIAL, PRODUCER);
        bind_readers(DFB_EX2_PARTIAL, CONSUMER);
    }

    // ex_external holds packed dfb_ex_external_slot_pitch_bytes-sized partial-reduction
    // scalars gathered from every core in the mcast group, for every out_block. The
    // reader kernel (reader_mcast_sender_unary_gn) and compute kernel (groupnorm) both
    // reserve / wait-for dfb_ex_external_tiles_required tiles at once, where
    //   dfb_ex_external_tiles_required =
    //       ceil(num_out_blocks_padded * num_mcast_cores * dfb_ex_external_slot_pitch_bytes / tile_size)
    // so the DFB must be at least that large. Mirror the kernel's
    // num_out_blocks_padded calculation to get the exact count.
    // Note that Welford does not use ex_external.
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
        // The sender reader gathers every core's partial into it; the receiver reader holds the
        // open role on receiver nodes, where compute names it but does not reduce it.
        add_dfb(DFB_EX_EXTERNAL, dfb_ex_external_tiles * single_tile_size, single_tile_size, dfb_data_format);
        bind_readers(DFB_EX_EXTERNAL, PRODUCER);
        bind_computes(DFB_EX_EXTERNAL, CONSUMER);
    }

    // ex_global: with more than one core per mcast group the readers fill it on every core (the sender
    // reader copies its own ex in and multicasts ex to the receivers at the same write position) and
    // compute only reads it. With one core per group the non-welford compute fills and drains it alone.
    add_dfb(DFB_EX_GLOBAL, ex_global_DFB_size, single_tile_size, dfb_data_format);
    if (use_welford || reader_fills_ex_global) {
        bind_readers(DFB_EX_GLOBAL, PRODUCER);
        bind_computes(DFB_EX_GLOBAL, CONSUMER);
    } else {
        self_loop_computes(DFB_EX_GLOBAL);
    }
    // ex (non-welford): the sender compute writes the combined statistic, the sender reader sends it on.
    // Its own one-tile allocation; welford never names it.
    if (!use_welford) {
        add_dfb(DFB_EX, single_tile_size, single_tile_size, dfb_data_format);
        bind_computes(DFB_EX, PRODUCER);
        bind_readers(DFB_EX, CONSUMER);
    }
    if (fp32_sfpu_normalizer) {
        add_dfb(DFB_EX_GLOBAL_FP32, ex_global_DFB_size, single_tile_size, dfb_data_format);
        self_loop_computes(DFB_EX_GLOBAL_FP32);
        alias_group({DFB_EX_GLOBAL, DFB_EX_GLOBAL_FP32});
    }

    if (!use_welford) {
        // ex2_global and ex2: as ex_global and ex, each on its own allocation.
        add_dfb(DFB_EX2_GLOBAL, ex2_global_DFB_size, single_tile_size, dfb_data_format);
        if (reader_fills_ex_global) {
            bind_readers(DFB_EX2_GLOBAL, PRODUCER);
            bind_computes(DFB_EX2_GLOBAL, CONSUMER);
        } else {
            self_loop_computes(DFB_EX2_GLOBAL);
        }
        add_dfb(DFB_EX2, single_tile_size, single_tile_size, dfb_data_format);
        bind_computes(DFB_EX2, PRODUCER);
        bind_readers(DFB_EX2, CONSUMER);
    }

    add_dfb(DFB_EX2PE, ex2pe_DFB_size, single_tile_size, dfb_data_format);
    self_loop_computes(DFB_EX2PE);
    if (fp32_sfpu_normalizer) {
        add_dfb(DFB_EX2PE_FP32, ex2pe_DFB_size, single_tile_size, dfb_data_format);
        self_loop_computes(DFB_EX2PE_FP32);
        alias_group({DFB_EX2PE, DFB_EX2PE_FP32});
    }
    // row_stats: per-channel mean and 1/std rows for each of the core's tile columns.
    if (row_stats_normalize) {
        add_dfb(DFB_ROW_STATS, 2 * per_core_Nt * single_tile_size, single_tile_size, dfb_data_format);
        self_loop_computes(DFB_ROW_STATS);
    }
    // row_affine: FP32 per-channel scale and beta tiles for each of the core's tile columns.
    if (row_affine) {
        const uint32_t fp32_tile_size = tt::tile_size(tt::DataFormat::Float32);
        const uint32_t row_affine_tiles = (beta.has_value() ? 2 : 1) * per_core_Nt;
        add_dfb(DFB_ROW_AFFINE, row_affine_tiles * fp32_tile_size, fp32_tile_size, tt::DataFormat::Float32);
        self_loop_computes(DFB_ROW_AFFINE);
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
    for (KernelSpec* compute : {&compute_sender_spec, &compute_receiver_spec}) {
        auto& compute_hw = std::get<ComputeHardwareConfig>(compute->hw_config);
        if (welford_unpack_fp32_active) {
            compute_hw.unpack_modes[DFB_IN] = UnpackMode::UnpackToDest;
        }
        if (welford_fp32_alias) {
            compute_hw.unpack_modes[DFB_IN0_WELFORD] = UnpackMode::UnpackToDest;
        }
        if (fp32_sfpu_normalizer) {
            compute_hw.unpack_modes[DFB_EX_GLOBAL_FP32] = UnpackMode::UnpackToDest;
            compute_hw.unpack_modes[DFB_EX2PE_FP32] = UnpackMode::UnpackToDest;
        }
        if (fp32_dest_acc_en) {
            for (const auto& binding : compute->dfb_bindings) {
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
    add_group_norm_mean_rstd_spec(
        spec,
        run_args,
        {&writer_spec},
        {&compute_sender_spec, &compute_receiver_spec},
        tensor_args,
        single_tile_size,
        dfb_data_format);

    // Runtime Args
    uint32_t eps_u = std::bit_cast<uint32_t>(eps);

    KernelRunArgs reader_mcast_sender_run_args{.kernel = READER_SENDER};
    KernelRunArgs reader_mcast_receiver_run_args{.kernel = READER_RECEIVER};
    for (size_t i = 0; i < mcast_groups.size(); ++i) {
        auto group = mcast_groups[i];
        const auto& virtual_group = mcast_virtual_groups[i];
        bool rectangle_grid = is_rectangle_grid(group);

        for (size_t j = 0; j < group.size(); ++j) {
            CoreCoord core = group[j];
            CoreCoord virtual_core = virtual_group[j];
            uint32_t in0_start_id = per_core_Mt_group_1 * Wt * virtual_core.y + per_core_Nt * virtual_core.x;
            uint32_t out_tile_start_id = per_core_Mt_group_1 * Wt * virtual_core.y + per_core_Nt * virtual_core.x;

            if (j == 0) {  // mcast sender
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
                AddRuntimeArgsForNode(
                    reader_mcast_sender_run_args.runtime_arg_values,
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

                // The first / last group rectangles are only read when their flag is set; nodes
                // without one get zeros, the value the kernel holds for an absent group.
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
                    reader_mcast_sender_run_args.runtime_arg_values,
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
                reader_mcast_sender_run_args.runtime_array_arg_values["noc_coord_x"][core] = mcast_noc_x;
                reader_mcast_sender_run_args.runtime_array_arg_values["noc_coord_y"][core] = mcast_noc_y;
            } else {  // mcast receiver
                AddRuntimeArgsForNode(
                    reader_mcast_receiver_run_args.runtime_arg_values,
                    core,
                    {
                        {"start_id", in0_start_id},
                        {"out_start_id", out_tile_start_id},
                        {"num_channels_tiles", Wt},
                        {"mcast_sender_noc_x",
                         static_cast<uint32_t>(device->worker_core_from_logical_core(group.front()).x)},
                        {"mcast_sender_noc_y",
                         static_cast<uint32_t>(device->worker_core_from_logical_core(group.front()).y)},
                    });
            }
        }
    }

    // writer
    uint32_t gamma_tile_start_id = 0;
    uint32_t beta_tile_start_id = 0;
    uint32_t input_mask_tile_start_id = 0;
    // Non-aligned C split across cores: every core holds the same whole groups, so all cores use the same mask tiles.
    const bool shared_mask_groups = num_virtual_cols > 1 && C % tile_width != 0;
    uint32_t curr_virtual_core_x = 0;
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (size_t i = 0; i < core_coords.size(); ++i) {
        auto core = core_coords[i];
        auto virtual_core = virtual_core_coords[i];

        uint32_t out_tile_start_id = per_core_Mt_group_1 * Wt * virtual_core.y + per_core_Nt * virtual_core.x;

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
            writer_run_args.runtime_arg_values,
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
            writer_run_args.runtime_arg_values,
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
        SemaphoreSpec{.unique_id = REDUCE_RECEIVER_SEM, .target_nodes = all_cores},
    };
    spec.kernels = {reader_mcast_sender_spec, writer_spec, compute_sender_spec};
    spec.work_units = {WorkUnitSpec{
        .name = "senders",
        .kernels = {READER_SENDER, WRITER, COMPUTE_SENDER},
        .target_nodes = mcast_sender_cores_group_1,
    }};
    run_args.kernel_run_args = {reader_mcast_sender_run_args, writer_run_args};
    if (has_receiver_kernel) {
        spec.kernels.push_back(reader_mcast_receiver_spec);
        spec.kernels.push_back(compute_receiver_spec);
        spec.work_units.push_back(WorkUnitSpec{
            .name = "receivers",
            .kernels = {READER_RECEIVER, WRITER, COMPUTE_RECEIVER},
            .target_nodes = mcast_receiver_cores_group_1,
        });
        run_args.kernel_run_args.push_back(reader_mcast_receiver_run_args);
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim

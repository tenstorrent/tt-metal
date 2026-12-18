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
#include <tt_stl/fmt.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/math.hpp"

using uint32_t = std::uint32_t;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// NoC coord of the neighbour column's sender, or `self` when that side has no shared group.
CoreCoord split_neighbour_sender_noc(
    MeshDevice* device,
    const std::vector<std::vector<CoreCoord>>& mcast_groups,
    uint32_t neighbour_group,
    uint32_t share_step,
    const CoreCoord& self) {
    if (share_step == kGroupNormNoShare) {
        return self;
    }
    return device->worker_core_from_logical_core(mcast_groups[neighbour_group].front());
}

// Flattened (start, width) pairs of one channel core's segments, in processing order.
std::vector<uint32_t> split_segment_args(const GroupNormSplitLayout& layout, uint32_t channel_core) {
    std::vector<uint32_t> args;
    for (const auto& seg : layout.segments[channel_core]) {
        args.push_back(seg.start);
        args.push_back(seg.width);
    }
    return args;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts
GroupNormDeviceOperation::GroupNormShardedProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const auto& a = tensor_args.input;
    const auto& gamma = tensor_args.gamma;
    const auto& beta = tensor_args.beta;
    const auto& input_mask = tensor_args.input_mask;
    const auto& negative_mask = tensor_args.negative_mask;
    auto& output = tensor_return_value;

    const uint32_t tile_height = a.tensor_spec().tile().get_height();
    const uint32_t tile_width = a.tensor_spec().tile().get_width();
    const uint32_t tile_hw = a.tensor_spec().tile().get_tile_hw();

    const auto& program_config = std::get<GroupNormShardedMultiCoreProgramConfig>(operation_attributes.program_config);
    float eps = operation_attributes.eps;
    uint32_t num_groups = operation_attributes.num_groups;
    uint32_t num_batches = a.padded_shape()[0];
    DataType im_data_format = program_config.im_data_format;
    CoreCoord grid_size = program_config.compute_with_storage_grid_size;
    bool inplace = program_config.inplace;
    bool use_welford = operation_attributes.use_welford;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;

    // Begin sharded implementation
    if (gamma.has_value()) {
        TT_FATAL(
            gamma.value().layout() == Layout::ROW_MAJOR,
            "Gamma tensor must have ROW_MAJOR layout, but has {} layout",
            gamma.value().layout());
    }
    if (beta.has_value()) {
        TT_FATAL(
            beta.value().layout() == Layout::ROW_MAJOR,
            "Beta tensor must have ROW_MAJOR layout, but has {} layout",
            beta.value().layout());
    }

    bool is_height_sharding = a.padded_shape()[3] == a.shard_spec().value().shape[1];
    // convert data format
    tt::DataFormat in_data_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());
    tt::DataFormat out_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    tt::DataFormat dfb_data_format = tt::tt_metal::datatype_to_dataformat_converter(im_data_format);
    // Tells the welford reader kernels to combine mean/variance as fp32 (see welford_reader_*_sharded_gn_v2.cpp).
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
    tt::DataFormat in_negative_mask_dfb_data_format =
        negative_mask.has_value() ? tt::tt_metal::datatype_to_dataformat_converter(negative_mask.value().dtype())
                                  : tt::DataFormat::Float16_b;
    uint32_t datum_size_bytes = output.element_size();  // output datum size (out==in format, enforced below)

    TT_FATAL(
        out_data_format == in_data_format,
        "Input and output must have the same data format, but input has {} and output has {}",
        in_data_format,
        out_data_format);

    // tile sizes
    uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    uint32_t single_tile_size = tt::tile_size(dfb_data_format);
    uint32_t out_single_tile_size = tt::tile_size(out_data_format);
    uint32_t gamma_beta_single_tile_size = tt::tile_size(gamma_beta_dfb_data_format);
    uint32_t in_mask_single_tile_size = tt::tile_size(in_mask_dfb_data_format);
    uint32_t in_negative_mask_single_tile_size = tt::tile_size(in_negative_mask_dfb_data_format);
    // shard shape per core
    uint32_t per_core_M = a.shard_spec().value().shape[0];
    uint32_t per_core_N = a.shard_spec().value().shape[1];
    uint32_t per_core_Mt = per_core_M / tile_height;
    uint32_t per_core_Nt = (per_core_N + tile_width - 1) / tile_width;
    uint32_t per_core_N_bytes_padded = tt::round_up(per_core_N * datum_size_bytes, output.mesh_buffer().alignment());
    bool reader_repack_output = (per_core_N % tile_width) != 0;
    bool tilize_in = a.layout() == Layout::ROW_MAJOR;
    bool untilize_out = output.layout() == Layout::ROW_MAJOR;
    // tensor shape
    const auto& shape = a.padded_shape();
    uint32_t H = shape[2] * num_batches;
    uint32_t W = shape[3];
    // Logical channel count: defines the groups. W (padded) only sizes the tiles and shards.
    const uint32_t C = a.logical_shape()[3];
    // The C tile padding sits in the last core's shard, so channels split across cores would give
    // the cores different logical widths; keep non-tile-aligned C on one core across the channels.
    TT_FATAL(
        C == W || per_core_N == W,
        "group_norm: non-tile-aligned channels (C={}, padded to {}) need all channels on one core: use height "
        "sharding, or a block-sharded grid with one core across the channels (shard width {}).",
        C,
        W,
        per_core_N);
    // Channels on each core, without the tile padding.
    const uint32_t per_core_C = C == W ? per_core_N : C;
    uint32_t num_datum_row_per_group = C / num_groups;
    uint32_t num_datum_row_per_group_mod_tile_w =
        num_datum_row_per_group % tile_width == 0 ? tile_width : num_datum_row_per_group % tile_width;
    uint32_t group_size = C / num_groups;
    auto all_cores = a.shard_spec().value().grid.merge_ranges();
    TT_FATAL(all_cores.ranges().size() == 1, "sharded groupnorm requires a rectangular shard grid");
    uint32_t num_cores = all_cores.num_cores();
    auto shard_orientation = a.shard_spec().value().orientation;
    const auto shard_bbox = all_cores.bounding_box();
    // grid
    uint32_t num_cores_c = shard_bbox.end_coord.x - shard_bbox.start_coord.x + 1;
    uint32_t num_cores_r = shard_bbox.end_coord.y - shard_bbox.start_coord.y + 1;
    TT_FATAL(
        grid_size.x == num_cores_c && grid_size.y == num_cores_r,
        "program_config compute_with_storage_grid_size ({}x{}) must match shard grid dimensions ({}x{})",
        grid_size.x,
        grid_size.y,
        num_cores_c,
        num_cores_r);
    // split each batch into multiple cores
    uint32_t num_shards_r = H / per_core_M;
    uint32_t num_cores_per_batch = num_batches > num_shards_r ? 1 : num_shards_r / num_batches;
    uint32_t num_shards_c = W / per_core_N;
    uint32_t num_cores_per_group = num_groups > num_shards_c ? 1 : num_shards_c / num_groups;
    // each core contains multiple batches
    uint32_t num_batches_per_core = num_batches > num_shards_r ? num_batches / num_shards_r : 1;
    uint32_t num_groups_per_core = num_groups > num_shards_c ? num_groups / num_shards_c : 1;

    // Groups that straddle channel cores (#40280): a channel core whose edges are not group edges. Each
    // core takes its channels as segments (see GroupNormSplitLayout); a group cut by a core edge is
    // reduced in two parts and the two column senders swap their gathered partials. Only layouts the
    // one-group-per-core checks below cannot express take this path; every other layout keeps its path.
    const bool split_groups = groupnorm_sharded_splits_groups(W, per_core_N, num_groups, is_height_sharding);
    GroupNormSplitLayout split_layout;
    if (split_groups) {
        TT_FATAL(
            !use_welford,
            "group_norm: groups that span channel cores (num_groups={}, {} channels per core) are not supported with "
            "use_welford=True yet; use use_welford=False",
            num_groups,
            per_core_N);
        TT_FATAL(
            shard_orientation == ShardOrientation::ROW_MAJOR,
            "group_norm: groups that span channel cores (num_groups={}, {} channels per core) need a ROW_MAJOR shard "
            "orientation (got COL_MAJOR). Shard the input with ShardOrientation.ROW_MAJOR, or use a grid whose channel "
            "cores divide num_groups.",
            num_groups,
            per_core_N);
        TT_FATAL(
            a.logical_shape()[3] == W,
            "group_norm: groups that span channel cores need a tile-aligned channel count (C={}, padded {})",
            a.logical_shape()[3],
            W);
        TT_FATAL(
            !input_mask.has_value(),
            "group_norm: groups that span channel cores (num_groups={}, {} channels per core) need input_mask=None "
            "because the kernel builds the masks. Do not pass a mask from create_group_norm_input_mask for this grid.",
            num_groups,
            per_core_N);
        // The neighbour swap runs in the sender's gather loop, which only exists when a batch spans 2+ row cores.
        // With one, compute uses the core's own partial as the statistic and a shared group would miss its other half.
        TT_FATAL(
            num_cores_per_batch > 1,
            "group_norm: groups that span channel cores need at least 2 cores per batch along the height (got {} row "
            "cores for {} batches). Use a grid with more cores along the height.",
            num_shards_r,
            num_batches);
        split_layout =
            make_groupnorm_split_layout(num_shards_c, per_core_N, num_datum_row_per_group, num_groups, tile_width);
        num_groups_per_core = split_layout.segments[0].size();
        num_cores_per_group = 1;  // every channel core is its own reduction column
        // The compute kernel marks the output tiles it has written with one bit each in a uint32_t.
        constexpr uint32_t max_split_tiles_per_core = 32;
        TT_FATAL(
            per_core_Nt <= max_split_tiles_per_core,
            "group_norm: groups that span channel cores need at most {} tiles per core along the channels (got {}, "
            "{} channels per core). Use more channel cores.",
            max_split_tiles_per_core,
            per_core_Nt,
            per_core_N);
    }

    TT_FATAL(
        split_groups || per_core_C % num_datum_row_per_group == 0,
        "per-core channels ({}) must be divisible by num_datum_row_per_group ({})",
        per_core_C,
        num_datum_row_per_group);
    TT_FATAL(
        per_core_M % tile_height == 0,
        "per_core_M ({}) must be divisible by tile_height ({})",
        per_core_M,
        tile_height);
    if (per_core_N != W) {
        if (shard_orientation == ShardOrientation::COL_MAJOR) {
            TT_FATAL(
                per_core_N * num_cores_r == W,
                "per_core_N ({}) * num_cores_r ({}) must equal total width W ({})",
                per_core_N,
                num_cores_r,
                W);
            TT_FATAL(
                per_core_M * num_cores_c == H,
                "per_core_M ({}) * num_cores_c ({}) must equal total height H ({})",
                per_core_M,
                num_cores_c,
                H);
        } else {
            TT_FATAL(
                per_core_N * num_cores_c == W,
                "per_core_N ({}) * num_cores_c ({}) must equal total width W ({})",
                per_core_N,
                num_cores_c,
                W);
            TT_FATAL(
                per_core_M * num_cores_r == H,
                "per_core_M ({}) * num_cores_r ({}) must equal total height H ({})",
                per_core_M,
                num_cores_r,
                H);
        }
    }

    TT_FATAL(
        per_core_M % tile_height == 0,
        "per_core_M ({}) must be divisible by tile_height ({})",
        per_core_M,
        tile_height);

    TT_FATAL(C % num_groups == 0, "Tensor C ({}) must be divisible by num_groups ({})", C, num_groups);
    TT_FATAL(H % per_core_M == 0, "H dim ({}) must be divisible by per_core_M ({})", H, per_core_M);
    TT_FATAL(W % per_core_N == 0, "W dim ({}) must be divisible by per_core_N ({})", W, per_core_N);
    if (num_batches >= num_shards_r) {
        TT_FATAL(
            num_batches % num_shards_r == 0,
            "num_batches ({}) must be divisible by number of cores in a full column ({})",
            num_batches,
            num_shards_r);
    } else {
        TT_FATAL(
            num_shards_r % num_batches == 0,
            "number of cores in a full column ({}) must be divisible by num_batches ({})",
            num_shards_r,
            num_batches);
    }
    if (!split_groups) {  // split layouts are checked by make_groupnorm_split_layout
        if (num_groups >= num_shards_c) {
            TT_FATAL(
                num_groups % num_shards_c == 0,
                "num_groups ({}) must be divisible by number of cores in a full row ({})",
                num_groups,
                num_shards_c);
        } else {
            TT_FATAL(
                num_shards_c % num_groups == 0,
                "number of cores in a full row ({}) must be divisible by num_groups ({})",
                num_shards_c,
                num_groups);
        }
    }

    TT_FATAL(
        (!use_welford) || (num_groups_per_core <= 16),
        "num_groups_per_core ({}) must be <= 16 when use_welfords is true. Increase the width of shard spec to address "
        "this.",
        num_groups_per_core);

    // subblock
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(a.device()->arch(), compute_kernel_config);
    uint32_t num_rows_per_batch_per_core = per_core_M / num_batches_per_core;
    auto [block_wt, num_groups_per_reset] = find_max_tile_span(per_core_C, group_size);
    if (split_groups) {
        // The widest segment. compute_sharded_gn_static_cb_sizes builds the same layout and sizes the CBs for it.
        block_wt = split_layout.block_width_tiles;
    }
    uint32_t block_ht = per_core_Mt / num_batches_per_core;
    // FullBlock consumers must use the same physical block size as the dataflow kernels.
    // FP32 DEST has room for four tiles under half sync; do not let the chain shrink it.
    uint32_t subblock_wt = get_max_subblock(block_wt, fp32_dest_acc_en && !dst_full_sync_en ? 4 : 8);
    uint32_t num_subblocks_w = block_wt / subblock_wt;
    uint32_t block_wt_last = (per_core_Nt + num_groups_per_core - 1) / num_groups_per_core;

    log_debug(tt::LogOp, "num_cores: {}", num_cores);
    log_debug(tt::LogOp, "num_rows_per_batch_per_core: {}", per_core_M / num_batches_per_core);
    log_debug(tt::LogOp, "per_core_M: {}", per_core_M);
    log_debug(tt::LogOp, "per_core_N: {}", per_core_N);
    log_debug(tt::LogOp, "W: {}", W);
    log_debug(tt::LogOp, "H: {}", H);
    log_debug(tt::LogOp, "num_datum_row_per_group: {}", num_datum_row_per_group);
    log_debug(tt::LogOp, "num_batches: {}", num_batches);
    log_debug(tt::LogOp, "num_groups: {}", num_groups);
    log_debug(tt::LogOp, "num_cores_r: {}", num_cores_r);
    log_debug(tt::LogOp, "num_cores_c: {}", num_cores_c);
    log_debug(tt::LogOp, "num_cores_per_batch: {}", num_cores_per_batch);
    log_debug(tt::LogOp, "num_cores_per_group: {}", num_cores_per_group);
    log_debug(tt::LogOp, "num_batches_per_core: {}", num_batches_per_core);
    log_debug(tt::LogOp, "num_groups_per_core: {}", num_groups_per_core);
    log_debug(tt::LogOp, "block_wt: {}", block_wt);
    log_debug(tt::LogOp, "block_wt_last: {}", block_wt_last);
    log_debug(tt::LogOp, "block_ht: {}", block_ht);
    log_debug(tt::LogOp, "subblock_wt: {}", subblock_wt);
    log_debug(tt::LogOp, "num_subblocks_w: {}", num_subblocks_w);
    log_debug(tt::LogOp, "reader_repack_output: {}", reader_repack_output);

    TT_FATAL(
        per_core_M % num_batches_per_core == 0,
        "shard height ({}) must be divisible by per_core_batch ({})",
        per_core_M,
        num_batches_per_core);
    TT_FATAL(C % num_groups == 0, "tensor width ({}) must be divisible by num_groups ({})", C, num_groups);
    if (!split_groups && shard_orientation == ShardOrientation::ROW_MAJOR && num_groups_per_core == 1) {
        TT_FATAL(
            num_cores_c % num_groups == 0,
            "for RM shard, when each group is split across cores, num_cores_c ({}) must be divisible by num_groups "
            "({})",
            num_cores_c,
            num_groups);
    } else if (shard_orientation == ShardOrientation::COL_MAJOR && num_groups_per_core == 1) {
        TT_FATAL(
            num_cores_r % num_groups == 0,
            "for CM shard, when each group is split across cores, num_cores_r ({}) must be divisible by num_groups "
            "({})",
            num_cores_r,
            num_groups);
    }

    if (per_core_N != W) {  // block sharded
        if (shard_orientation == ShardOrientation::ROW_MAJOR && num_batches_per_core == 1) {
            TT_FATAL(
                num_cores_r % num_batches == 0,
                "for RM shard, when each batch is split across cores, num_cores_r ({}) must be divisible by "
                "num_batches ({})",
                num_cores_r,
                num_batches);
        } else if (shard_orientation == ShardOrientation::COL_MAJOR && num_groups_per_core == 1) {
            TT_FATAL(
                num_cores_c % num_batches == 0,
                "for CM shard, when each batch is split across cores, num_cores_c ({}) must be divisible by "
                "num_batches ({})",
                num_cores_c,
                num_batches);
        }
    } else {  // height sharded
        if (num_batches_per_core == 1) {
            TT_FATAL(
                (num_cores_c * num_cores_r) % num_batches == 0,
                "for height shard, number of cores ({} * {} = {}) must be divisible by num_batches ({})",
                num_cores_c,
                num_cores_r,
                num_cores_c * num_cores_r,
                num_batches);
        }
    }

    if (input_mask.has_value()) {
        TT_FATAL(
            input_mask.value().padded_shape()[3] == block_wt * tile_width,
            "input mask width ({}) must have the same width as block_wt * tile_width ({})",
            input_mask.value().padded_shape()[3],
            block_wt * tile_width);
    }

    // Non-tile-aligned H*W: corrected reduce scaler + on-device row-mask composition (c_18/c_19).
    // See compute/groupnorm.cpp and GroupNormPadCorrection. Unlike the interleaved paths the scaler
    // and the core's valid-row count ship as RUNTIME args (8, 9).
    const auto pad = make_group_norm_pad_correction(
        static_cast<uint32_t>(a.logical_shape()[2]),
        static_cast<uint32_t>(a.padded_shape()[2]),
        use_welford,
        tile_height);
    // Caller-supplied masks still carry a row-masked second set when the correction is active
    // (validation requires it), but the sharded writer never reads it -- the row mask is composed
    // on device instead. mask_sets only scopes the per-core start-id wrap to the first set.
    const uint32_t mask_sets = pad.active ? 2 : 1;
    const uint32_t mask_set_tiles =
        input_mask.has_value() ? (input_mask.value().physical_volume() / tile_hw) / mask_sets : 0;

    ////////////////////////////////////////////////////////////////////////////
    //                      Grayskull Device Setup
    ////////////////////////////////////////////////////////////////////////////
    MeshDevice* device = a.device();

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    // block size for in0 (tensor a)
    uint32_t in0_block_tiles = per_core_Nt * per_core_Mt;
    uint32_t in0_DFB_size = a.mesh_buffer().aligned_size_per_bank();  // use buffer size to handle both RM and Tile
    // Scalar DFBs (scaler, scaler_global, eps, ones) are written as bf16 bit patterns, so
    // they stay bf16 even on the legacy fp32 path where dfb_data_format is Float32.
    const tt::DataFormat eps_dfb_data_format = tt::DataFormat::Float16_b;
    uint32_t eps_single_tile_size = tt::tile_size(eps_dfb_data_format);
    uint32_t scalar_single_tile_size = eps_single_tile_size;
    // Welford repurposes the scaler DFB as the fp32 xmm intermediate; legacy uses it as the bf16 scaler.
    const tt::DataFormat in2_dfb_data_format = use_welford ? dfb_data_format : eps_dfb_data_format;
    const uint32_t in2_single_tile_size = use_welford ? single_tile_size : scalar_single_tile_size;

    const GroupNormShardedStaticCbSizes static_cb = compute_sharded_gn_static_cb_sizes(
        a,
        im_data_format,
        gamma.has_value() ? std::make_optional(gamma.value().dtype()) : std::nullopt,
        beta.has_value() ? std::make_optional(beta.value().dtype()) : std::nullopt,
        input_mask.has_value() ? std::make_optional(input_mask.value().dtype()) : std::nullopt,
        negative_mask.has_value() ? std::make_optional(negative_mask.value().dtype()) : std::nullopt,
        use_welford,
        num_groups);

    uint32_t gamma_beta_num_cols_tile_per_core = per_core_Nt;
    uint32_t input_mask_num_tiles_per_core = block_wt * num_groups_per_core;
    uint32_t out_DFB_size = in0_block_tiles * out_single_tile_size;

    log_debug(tt::LogOp, "per_core_Nt: {}", per_core_Nt);
    log_debug(tt::LogOp, "per_core_Mt: {}", per_core_Mt);
    log_debug(tt::LogOp, "in0_DFB_size: {}", in0_DFB_size);
    log_debug(tt::LogOp, "in_CB_size: {}", static_cb.in_CB_size);
    log_debug(tt::LogOp, "gamma_beta_num_cols_tile_per_core: {}", gamma_beta_num_cols_tile_per_core);
    log_debug(tt::LogOp, "in5_CB_size: {}", static_cb.in5_CB_size);
    log_debug(tt::LogOp, "repack_CB_size: {}", static_cb.repack_CB_size);

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    // define core ranges
    bool use_mcast = num_cores_per_batch > 1 || num_cores_per_group > 1;

    // create a vector of cores, in either RM or CM
    std::vector<CoreCoord> core_coords =
        corerange_to_cores(all_cores, num_cores, shard_orientation == ShardOrientation::ROW_MAJOR);
    for ([[maybe_unused]] const auto& core_coord : core_coords) {
        log_debug(tt::LogOp, "worker coord: {} {}", core_coord.x, core_coord.y);
    }
    std::vector<std::vector<CoreCoord>> core_coords2D;
    if (shard_orientation == ShardOrientation::ROW_MAJOR) {
        core_coords2D.reserve((num_cores_c / num_cores_per_group) * num_cores_r);
        for (uint32_t i = 0; i < num_cores_c / num_cores_per_group; ++i) {
            for (uint32_t j = 0; j < num_cores_r; ++j) {
                std::vector<CoreCoord> temp;
                temp.reserve(num_cores_per_group);
                for (uint32_t k = 0; k < num_cores_per_group; ++k) {
                    const uint32_t idx = j * num_cores_c + i * num_cores_per_group + k;
                    temp.push_back(core_coords[idx]);
                }
                core_coords2D.push_back(std::move(temp));
            }
        }
    } else {
        core_coords2D.reserve((num_cores_r / num_cores_per_group) * num_cores_c);
        for (uint32_t i = 0; i < num_cores_r / num_cores_per_group; ++i) {
            for (uint32_t j = 0; j < num_cores_c; ++j) {
                std::vector<CoreCoord> temp;
                temp.reserve(num_cores_per_group);
                for (uint32_t k = 0; k < num_cores_per_group; ++k) {
                    const uint32_t idx = j * num_cores_r + k + i * num_cores_per_group;
                    temp.push_back(core_coords[idx]);
                }
                core_coords2D.push_back(std::move(temp));
            }
        }
    }

    // one mcast core per batch per group
    std::set<CoreRange> mcast_sender_core_ranges;
    std::set<CoreRange> mcast_receiver_core_ranges;
    uint32_t core_index_offset = 0;
    for (uint32_t i = 0; i < num_batches / num_batches_per_core; ++i) {
        uint32_t core_index = core_index_offset;
        const uint32_t num_sender_cols = split_groups ? num_shards_c : num_groups / num_groups_per_core;
        for (uint32_t j = 0; j < num_sender_cols; ++j) {
            mcast_sender_core_ranges.insert(CoreRange(core_coords[core_index]));
            core_index += num_cores_per_group;
            core_index_offset += num_cores_per_batch * num_cores_per_group;
        }
    }
    for ([[maybe_unused]] const auto& coord : mcast_sender_core_ranges) {
        log_debug(tt::LogOp, "mcast sender coord: {} {}", coord.start_coord.x, coord.start_coord.y);
    }
    for (uint32_t i = 0; i < num_cores; ++i) {
        // not found in mcast sender
        if (!mcast_sender_core_ranges.contains(CoreRange(core_coords[i]))) {
            mcast_receiver_core_ranges.insert(CoreRange(core_coords[i]));
        }
    }
    for ([[maybe_unused]] const auto& coord : mcast_receiver_core_ranges) {
        log_debug(tt::LogOp, "mcast receiver coord: {} {}", coord.start_coord.x, coord.start_coord.y);
    }
    CoreRangeSet mcast_sender_cores = CoreRangeSet(mcast_sender_core_ranges);
    CoreRangeSet mcast_receiver_cores = CoreRangeSet(mcast_receiver_core_ranges);
    // mcast groups
    std::vector<std::vector<CoreCoord>> mcast_groups;
    mcast_groups.reserve(num_cores);
    int group_index = -1;
    if (is_height_sharding) {
        for (uint32_t i = 0; i < num_cores; ++i) {
            if (mcast_sender_core_ranges.contains(CoreRange(core_coords[i]))) {
                group_index += 1;
            }
            if (group_index >= static_cast<int>(mcast_groups.size())) {
                mcast_groups.push_back(std::vector<CoreCoord>());  // Add a new group
            }
            mcast_groups[group_index].push_back(core_coords[i]);
        }
    } else {
        for (const auto& core_group : core_coords2D) {
            for (const auto& core : core_group) {
                if (mcast_sender_core_ranges.contains(CoreRange(core))) {
                    group_index += 1;
                }
                if (group_index >= static_cast<int>(mcast_groups.size())) {
                    mcast_groups.push_back(std::vector<CoreCoord>());  // Add a new group
                }
                mcast_groups[group_index].push_back(core);
            }
        }
    }
    for (size_t i = 0; i < mcast_groups.size(); ++i) {
        for (size_t j = 0; j < mcast_groups[i].size(); ++j) {
            log_debug(tt::LogOp, "mcast group: {} coord: {} {}", i, mcast_groups[i][j].x, mcast_groups[i][j].y);
        }
    }
    // how many cores in a mcast group
    uint32_t num_cores_per_mcast_group = mcast_groups[0].size();
    // Non-Welford with one core per mcast group: compute/groupnorm_sharded_v2.cpp reads ex_partial back as
    // ex_global, so compute both fills and drains ex_partial and the reader must not be bound to it.
    const bool compute_owns_ex_partial = !use_welford && num_cores_per_mcast_group == 1;

    // ---- Build ProgramSpec ----
    const KernelSpecName READER_SENDER{"reader_sender"};
    const KernelSpecName READER_RECEIVER{"reader_receiver"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_SENDER{"compute_sender"};
    const KernelSpecName COMPUTE_RECEIVER{"compute_receiver"};

    const SemaphoreSpecName REDUCE_SENDER_SEM{"reduce_sender"};
    const SemaphoreSpecName REDUCE_RECEIVER_SEM{"reduce_receiver"};
    // Split groups: count of partial sets received from the left / right column sender (never reset).
    const SemaphoreSpecName SPLIT_FROM_LEFT_SEM{"split_from_left"};
    const SemaphoreSpecName SPLIT_FROM_RIGHT_SEM{"split_from_right"};

    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName GAMMA{"gamma"};
    const TensorParamName BETA{"beta"};
    const TensorParamName INPUT_MASK{"input_mask"};
    const TensorParamName NEGATIVE_MASK{"negative_mask"};

    const DFBSpecName DFB_IN0{"in0"};
    const DFBSpecName DFB_IN0_WELFORD{"in0_welford"};
    const DFBSpecName DFB_OUT0{"out0"};
    const DFBSpecName DFB_IN{"in"};
    const DFBSpecName DFB_IN_WELFORD{"in_welford"};
    const DFBSpecName DFB_OUT_RM{"out_rm"};
    const DFBSpecName DFB_SCALER{"scaler"};
    const DFBSpecName DFB_EPS{"eps"};
    const DFBSpecName DFB_SCALER_GLOBAL{"scaler_global"};
    const DFBSpecName DFB_GAMMA{"gamma"};
    const DFBSpecName DFB_BETA{"beta"};
    const DFBSpecName DFB_INPUT_MASK{"input_mask"};
    const DFBSpecName DFB_NEGATIVE_MASK{"negative_mask"};
    const DFBSpecName DFB_REPACK{"repack"};
    const DFBSpecName DFB_REPACK_OUT{"repack_out"};
    const DFBSpecName DFB_X{"x"};
    const DFBSpecName DFB_EX_PARTIAL{"ex_partial"};
    const DFBSpecName DFB_SPLIT_NBR{"split_nbr"};
    const DFBSpecName DFB_EX_EXTERNAL{"ex_external"};
    const DFBSpecName DFB_EX_GLOBAL{"ex_global"};
    const DFBSpecName DFB_EX{"ex"};
    const DFBSpecName DFB_EX_GLOBAL_FP32{"ex_global_fp32"};
    const DFBSpecName DFB_EX2PE{"ex2pe"};
    const DFBSpecName DFB_EX2PE_FP32{"ex2pe_fp32"};
    const DFBSpecName DFB_ONES{"ones"};
    const DFBSpecName DFB_ROWVALID{"rowvalid"};
    const DFBSpecName DFB_MASK_LAST{"mask_last"};

    // The receiver reader and compute kernels exist only when a mcast group has receivers.
    const bool has_receiver_kernel = use_mcast;

    // reader defines
    KernelSpec::CompilerOptions::Defines reader_defines;
    if (split_groups) {
        reader_defines["GN_SPLIT_GROUPS"] = "1";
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
    if (compute_owns_ex_partial) {
        reader_defines["COMPUTE_OWNS_EX_PARTIAL"] = "1";
    }
    if (tilize_in) {
        reader_defines["TILIZE_IN"] = "1";
    }
    if (untilize_out) {
        reader_defines["UNTILIZE_OUT"] = "1";
    }
    // reader compile time args
    KernelSpec::CompileTimeArgs reader_mcast_sender_compile_time_args = {
        {"num_mcast_cores", num_cores_per_mcast_group},
        {use_welford ? "num_batches" : "num_batch_group",
         num_batches_per_core * (use_welford ? 1 : num_groups_per_core)},
        {"per_core_N", per_core_Nt},
        {"per_core_N_bytes", per_core_N_bytes_padded},
        {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
        {"datum_size_bytes", datum_size_bytes},
        {"per_core_M", per_core_Mt},
        {"tile_height", tile_height},
    };
    if (use_welford) {
        reader_mcast_sender_compile_time_args["block_hw"] = block_ht * block_wt;
        reader_mcast_sender_compile_time_args["num_groups"] = num_groups_per_core;
        reader_mcast_sender_compile_time_args["tile_width"] = tile_width;
        reader_mcast_sender_compile_time_args["stats_is_fp32"] = static_cast<uint32_t>(stats_is_fp32);
    }
    KernelSpec::CompileTimeArgs reader_mcast_receiver_compile_time_args = {
        {use_welford ? "num_batches" : "num_batch_group",
         num_batches_per_core * (use_welford ? 1 : num_groups_per_core)},
        {"per_core_N", per_core_Nt},
        {"per_core_N_bytes", per_core_N_bytes_padded},
        {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
        {"per_core_M", per_core_Mt},
        {"tile_height", tile_height},
    };
    if (use_welford) {
        reader_mcast_receiver_compile_time_args["block_hw"] = block_ht * block_wt;
        reader_mcast_receiver_compile_time_args["num_groups"] = num_groups_per_core;
        reader_mcast_receiver_compile_time_args["tile_width"] = tile_width;
        reader_mcast_receiver_compile_time_args["stats_is_fp32"] = static_cast<uint32_t>(stats_is_fp32);
    }
    tt::tt_metal::NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    tt::tt_metal::NOC reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());

    const bool use_sfpu_local_combine =
        groupnorm_use_sfpu_local_combine(use_welford, device->arch(), fp32_dest_acc_en, tile_width);
    if (use_sfpu_local_combine) {
        reader_defines["WELFORD_SFPU_LOCAL_COMBINE"] = "1";
    }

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

    // reader sender kernel
    KernelSpec reader_mcast_sender_spec{
        .unique_id = READER_SENDER,
        .source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_reader_mcast_sender_unary_sharded_gn_v2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "reader_mcast_sender_unary_sharded_gn_v2.cpp"),
        .compiler_options = {.defines = reader_defines},
        .compile_time_args = reader_mcast_sender_compile_time_args,
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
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
    if (split_groups) {
        // Segments per batch, and the neighbour handshake: the step shared with each side and that sender's noc x / y.
        reader_mcast_sender_spec.compile_time_args["split_segments_per_batch"] = num_groups_per_core;
        reader_mcast_sender_spec.runtime_arg_schema.runtime_arg_names.insert(
            reader_mcast_sender_spec.runtime_arg_schema.runtime_arg_names.end(),
            {"split_left_share_step",
             "split_right_share_step",
             "split_left_noc_x",
             "split_left_noc_y",
             "split_right_noc_x",
             "split_right_noc_y"});
    }

    // reader receiver kernel (only when mcast is in use)
    KernelSpec reader_mcast_receiver_spec{
        .unique_id = READER_RECEIVER,
        .source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_reader_mcast_receiver_unary_sharded_gn_v2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "reader_mcast_receiver_unary_sharded_gn_v2.cpp"),
        .compiler_options = {.defines = reader_defines},
        .compile_time_args = reader_mcast_receiver_compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"mcast_sender_noc_x", "mcast_sender_noc_y"}},
        .hw_config = reader_hw_config,
    };

    // Both readers drive the cross-core reduction handshake.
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
    }

    if (split_groups) {
        // The sender readers also count the partial sets their left / right neighbour column sends.
        reader_mcast_sender_spec.semaphore_bindings.push_back(
            SemaphoreBinding{.semaphore_spec_name = SPLIT_FROM_LEFT_SEM, .accessor_name = "split_from_left"});
        reader_mcast_sender_spec.semaphore_bindings.push_back(
            SemaphoreBinding{.semaphore_spec_name = SPLIT_FROM_RIGHT_SEM, .accessor_name = "split_from_right"});
    }

    const uint32_t pad_scaler_bits = pad.scaler_bits(num_rows_per_batch_per_core * num_datum_row_per_group);

    // writer defines
    KernelSpec::CompilerOptions::Defines writer_defines;
    writer_defines["TILE_HW_VAL"] = std::to_string(tile_hw);
    // FUSE_NEGATIVE_MASK enables the compute-side second multiply against a
    // negative mask: either the caller passed one, or the op decided to
    // synthesize one (the L1-fit heuristic in needs_negative_mask_overlap).
    const bool synth_neg_mask = operation_attributes.synthesize_negative_mask && !negative_mask.has_value();
    if (negative_mask.has_value() || synth_neg_mask) {
        writer_defines["FUSE_NEGATIVE_MASK"] = "1";
    }
    if (pad.active) {
        writer_defines["PAD_CORRECTION"] = "1";
    }
    // MASK_SYNTHESIZE: no caller mask, so the writer builds the selector directly in L1
    // (always bf16) instead of NOC-reading a tensor. A caller-supplied mask is always
    // NOC-read.
    const bool synth_mask = !input_mask.has_value();
    if (synth_mask) {
        writer_defines["MASK_SYNTHESIZE"] = "1";
    }
    if (synth_neg_mask) {
        writer_defines["NEGATIVE_MASK_SYNTHESIZE"] = "1";
    }
    // Gamma / beta select the writer's gamma / beta bindings, so they reach the kernel as defines.
    if (gamma.has_value()) {
        writer_defines["FUSE_GAMMA"] = "1";
    }
    if (beta.has_value()) {
        writer_defines["FUSE_BETA"] = "1";
    }
    if (split_groups) {
        TT_FATAL(
            !pad.active,
            "group_norm: groups that span channel cores need H*W to be a multiple of the tile height (got {}). Pad "
            "H*W to a multiple of 32.",
            pad.logical_hw);
        TT_FATAL(
            !negative_mask.has_value(),
            "group_norm: groups that span channel cores need negative_mask=None because the kernel builds the masks. "
            "Do not pass a negative mask for this grid.");
        writer_defines["GN_SPLIT_GROUPS"] = "1";
    }
    // writer compile time args
    KernelSpec::CompileTimeArgs writer_mcast_sender_compile_time_args = {
        {"is_mcast_sender", 1},
        {"num_cols_tile_gamma_beta", gamma_beta_num_cols_tile_per_core},
        {"per_core_N", per_core_N},
        {"per_core_N_bytes", per_core_N * datum_size_bytes},
        {"per_core_N_bytes_with_stride", per_core_Nt * tile_width * datum_size_bytes},
        {"num_groups_per_core", num_groups_per_core},
        {"num_batches_per_core", num_batches_per_core},
        {"block_w", block_wt},
        // Read under MASK_SYNTHESIZE / NEGATIVE_MASK_SYNTHESIZE to drive the per-group
        // start_stride recurrence. Passed unconditionally, as the interleaved factories do.
        {"num_channels_per_group", num_datum_row_per_group},
    };

    if (gamma.has_value() && gamma.value().layout() == Layout::ROW_MAJOR) {
        auto gamma_stick_size = gamma.value().padded_shape()[3] * gamma.value().element_size();
        writer_mcast_sender_compile_time_args["gamma_beta_stick_size"] = gamma_stick_size;
    } else if (beta.has_value() && beta.value().layout() == Layout::ROW_MAJOR) {
        auto beta_stick_size = beta.value().padded_shape()[3] * beta.value().element_size();
        writer_mcast_sender_compile_time_args["gamma_beta_stick_size"] = beta_stick_size;
    } else {
        writer_mcast_sender_compile_time_args["gamma_beta_stick_size"] = tile_hw * datum_size_bytes;
    }
    // Split groups use the sum form: the local scaler divides by the whole batch's count (all row
    // cores of the column) and the global combine is a plain sum, so unequal segments weigh right.
    writer_mcast_sender_compile_time_args["reduce_factor_w"] =
        split_groups ? num_rows_per_batch_per_core * num_cores_per_batch * num_datum_row_per_group
                     : num_rows_per_batch_per_core * num_datum_row_per_group;
    writer_mcast_sender_compile_time_args["reduce_factor_c"] =
        split_groups ? 1u : num_cores_per_batch * num_cores_per_group;

    // writer kernel
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_writer_unary_sharded_gn_rm_gb_v2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "writer_unary_sharded_gn_rm_gb_v2.cpp"),
        .compiler_options = {.defines = writer_defines},
        .compile_time_args = writer_mcast_sender_compile_time_args,
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {
                        "eps",
                        "gamma_tile_start_id",
                        "beta_tile_start_id",
                        "input_mask_tile_start_id",
                        // only read when PAD_CORRECTION.
                        "pad_scaler_bits",
                        "rows_valid_this_core",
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
    if (negative_mask.has_value()) {
        writer_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = NEGATIVE_MASK,
            .accessor_name = "negative_mask",
        });
    }

    // defines
    KernelSpec::CompilerOptions::Defines eltwise_binary_defines;
    if (reader_repack_output) {
        eltwise_binary_defines["READER_REPACK"] = "1";
    }
    if (tilize_in) {
        eltwise_binary_defines["TILIZE_IN"] = "1";
    }
    if (untilize_out) {
        eltwise_binary_defines["UNTILIZE_OUT"] = "1";
    }
    if (negative_mask.has_value() || synth_neg_mask) {
        eltwise_binary_defines["FUSE_NEGATIVE_MASK"] = "1";
    }
    // Gamma / beta / the pad correction select compute's DFB bindings, so they reach the kernel as
    // defines.
    if (gamma.has_value()) {
        eltwise_binary_defines["FUSE_GAMMA"] = "1";
    }
    if (split_groups) {
        eltwise_binary_defines["GN_SPLIT_GROUPS"] = "1";
    }
    if (beta.has_value()) {
        eltwise_binary_defines["FUSE_BETA"] = "1";
    }
    if (pad.active) {
        eltwise_binary_defines["PAD_CORRECTION"] = "1";
    }
    // compute kernel compile time args. The two kernel variants read some slots under different
    // local names, so the names follow the variant.
    auto make_compute_compile_time_args = [&](bool is_mcast_sender) {
        KernelSpec::CompileTimeArgs args = {
            {"is_mcast_sender", static_cast<uint32_t>(is_mcast_sender)},
            {"num_cores_per_mcast_group", num_cores_per_mcast_group},
            {use_welford ? "num_batches" : "batch", num_batches_per_core},
            {use_welford ? "num_groups" : "group", num_groups_per_core},

            {"num_cols_per_group", num_datum_row_per_group_mod_tile_w},

            {"block_h", block_ht},
            {"block_w", block_wt},
            {"block_hw", block_ht * block_wt},

            {"subblock_w", subblock_wt},
            {"num_subblocks_w", num_subblocks_w},

            {"per_core_M", per_core_Mt},
            {"per_core_N", per_core_Nt},
            {"per_core_MN", per_core_Mt * per_core_Nt},

            {"per_core_N_tile_bytes", per_core_Nt * tile_hw * datum_size_bytes},
            {"num_groups_per_reset", num_groups_per_reset},
            {"single_tile_size_bytes", single_tile_size},
            {"num_tiles_per_batch", per_core_Mt * per_core_Nt / num_batches_per_core},
            {"num_tiles_input_mask", num_groups_per_core * block_wt},
            {"block_w_last", block_wt_last},
            {"GROUP_SIZE_IS_POWER_OF_2",
             static_cast<uint32_t>(
                 (num_datum_row_per_group_mod_tile_w & (num_datum_row_per_group_mod_tile_w - 1)) == 0)},
            {"GROUP_SIZE_SMALLER_THAN_TILE_W", static_cast<uint32_t>(num_datum_row_per_group < tile_width)},
            {"group_row_offset", num_datum_row_per_group - ((block_wt - 1) * tile_width)},
        };
        if (use_welford) {
            args["num_channels_per_group"] = num_datum_row_per_group;
        }
        args["tile_width"] = tile_width;
        // Only the two-pass kernel reads these.
        args["logical_hw"] = pad.kernel_logical_hw;
        args["padded_hw"] = pad.padded_hw;
        return args;
    };
    // compute kernel
    eltwise_binary_defines["FP32_DEST_ACC"] = fp32_dest_acc_en ? "true" : "false";
    if (use_sfpu_local_combine) {
        eltwise_binary_defines["WELFORD_SFPU_LOCAL_COMBINE"] = "1";
    }

    // Float32 input requires fp32_dest_acc_en=true on both GroupNorm paths:
    //  - Welford: prerequisite for UnpackToDestFp32 (set below), which bypasses the unpacker's
    //    Float32 → TF32 truncation in SrcA; fp32_dest_acc_en provides the 32-bit DEST that
    //    UnpackToDestFp32 writes into.
    //  - Legacy (non-welford): the reduction is accumulated in the fp32 DEST register, which requires
    //    fp32_dest_acc_en.
    // Without fp32_dest_acc_en the DEST register is bfloat16, so accumulated/intermediate results are
    // silently rounded to bf16 (7 mantissa bits) and UnpackToDestFp32 cannot be enabled. (SrcA's TF32
    // rounding on FPU operands is separate and applies regardless of this flag.)
    TT_FATAL(
        !(in_data_format == tt::DataFormat::Float32 && !fp32_dest_acc_en),
        "group_norm with Float32 input requires fp32_dest_acc_en=true in the compute kernel config; "
        "otherwise the DEST accumulator is bfloat16 and intermediate/accumulated results are silently "
        "rounded to bf16.");

    // Float32 two-pass statistics and final normalization both need full-mantissa values in DEST.
    // Register in0_welford / in_welford as UnpackToDest aliases of the input DFBs so transpose_tile can
    // consume them during statistics and the fused SFPU normalizer can consume them during finalization.
    // The primary in0 / in DFBs retain the default unpack mode for the non-FP32 FPU fallback.
    // ex_global_fp32 / ex2pe_fp32 similarly alias the mean and inverse-standard-deviation state consumed
    // by the fused finalizer; no intermediate (x - mean) DFB is required on that path.
    const bool welford_fp32_alias = use_welford && fp32_dest_acc_en && in_data_format == tt::DataFormat::Float32;
    const bool fp32_sfpu_normalizer = welford_fp32_alias;
    // The welford-fp32 aliases select compute's alias DFB bindings, so they reach the kernel as
    // defines. Only the welford compute kernel reads them.
    if (welford_fp32_alias) {
        eltwise_binary_defines["WELFORD_FP32_ALIAS"] = "1";
    }
    if (fp32_sfpu_normalizer) {
        eltwise_binary_defines["FP32_SFPU_NORMALIZER"] = "1";
    }

    const bool enable_fp32_reconfig = groupnorm_needs_fp32_reconfig(
        {in_data_format,
         out_data_format,
         dfb_data_format,
         gamma_beta_dfb_data_format,
         in_mask_dfb_data_format,
         in_negative_mask_dfb_data_format});
    // enable_fp32_reconfig is read by both compute kernels; the reciprocal only by the welford one.
    auto make_compute_args = [&](bool is_mcast_sender) {
        KernelSpec::CompileTimeArgs args = make_compute_compile_time_args(is_mcast_sender);
        args["enable_fp32_reconfig"] = static_cast<uint32_t>(enable_fp32_reconfig);
        if (use_welford) {
            const auto local_count = block_ht * num_datum_row_per_group;
            args["sfpu_two_pass_reciprocal"] = std::bit_cast<uint32_t>(1.0f / static_cast<float>(local_count));
        }
        return args;
    };

    const char* compute_kernel_path =
        (use_welford
             ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/"
               "welford_groupnorm_sharded_v2.cpp"
             : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/groupnorm_sharded_v2.cpp");
    KernelSpec compute_sender_spec{
        .unique_id = COMPUTE_SENDER,
        .source = compute_kernel_path,
        // A compute kernel with no explicit level built at O3 under the legacy API.
        .compiler_options = {.defines = eltwise_binary_defines, .opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = make_compute_args(true),
        .hw_config = to_compute_hardware_config(compute_kernel_config),
    };
    KernelSpec compute_receiver_spec{
        .unique_id = COMPUTE_RECEIVER,
        .source = compute_kernel_path,
        .compiler_options = {.defines = eltwise_binary_defines, .opt_level = KernelBuildOptLevel::O3},
        .compile_time_args = make_compute_args(false),
        .hw_config = to_compute_hardware_config(compute_kernel_config),
    };

    if (split_groups) {
        // (start, width) of each channel segment on the core, in processing order.
        const ArrayArgDecl split_segments{.name = "split_segments", .size = 2 * num_groups_per_core};
        writer_spec.runtime_arg_schema.runtime_array_args.push_back(split_segments);
        compute_sender_spec.runtime_arg_schema.runtime_array_args.push_back(split_segments);
        compute_receiver_spec.runtime_arg_schema.runtime_array_args.push_back(split_segments);
    }

    // ---- Dataflow buffers ----
    ProgramSpec spec{.name = "groupnorm_sharded"};
    auto add_dfb = [&](const DFBSpecName& name,
                       uint32_t total_size,
                       uint32_t page_size,
                       tt::DataFormat data_format,
                       std::optional<TensorParamName> borrowed_from = std::nullopt) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = page_size,
            .num_entries = total_size / page_size,
            .data_format_metadata = data_format,
            .borrowed_from = std::move(borrowed_from),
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
    auto bind = [](KernelSpec& kernel, const DFBSpecName& dfb, DFBEndpointType endpoint_type, std::string accessor) {
        kernel.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = dfb,
            .accessor_name = std::move(accessor),
            .endpoint_type = endpoint_type,
        });
    };
    auto bind_readers = [&](const DFBSpecName& dfb, DFBEndpointType endpoint_type) {
        bind(reader_mcast_sender_spec, dfb, endpoint_type, dfb.get());
        bind(reader_mcast_receiver_spec, dfb, endpoint_type, dfb.get());
    };
    auto bind_computes = [&](const DFBSpecName& dfb, DFBEndpointType endpoint_type, std::string accessor) {
        bind(compute_sender_spec, dfb, endpoint_type, accessor);
        bind(compute_receiver_spec, dfb, endpoint_type, std::move(accessor));
    };
    auto self_loop_computes = [&](const DFBSpecName& dfb, const std::string& accessor) {
        bind_computes(dfb, DFBEndpointType::PRODUCER, accessor);
        bind_computes(dfb, DFBEndpointType::CONSUMER, accessor);
    };
    auto writer_to_computes = [&](const DFBSpecName& dfb) {
        bind(writer_spec, dfb, DFBEndpointType::PRODUCER, dfb.get());
        bind_computes(dfb, DFBEndpointType::CONSUMER, dfb.get());
    };
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;

    uint32_t in0_dfb_page_size = reader_repack_output ? a.mesh_buffer().page_size() : in_single_tile_size;
    // in0: the input shard itself. Readers peek it (repack), compute reads / tilizes it.
    add_dfb(DFB_IN0, in0_DFB_size, in0_dfb_page_size, in_data_format, INPUT);
    bind_readers(DFB_IN0, PRODUCER);
    bind_computes(DFB_IN0, CONSUMER, "in0");
    if (welford_fp32_alias) {
        add_dfb(DFB_IN0_WELFORD, in0_DFB_size, in0_dfb_page_size, in_data_format, INPUT);
        self_loop_computes(DFB_IN0_WELFORD, "in0_welford");
    }
    if (inplace) {
        // input and output share the same buffer
        add_dfb(DFB_OUT0, in0_DFB_size, in0_dfb_page_size, in_data_format, INPUT);
        std::vector<DFBSpecName> in0_group = {DFB_IN0, DFB_OUT0};
        if (welford_fp32_alias) {
            in0_group.push_back(DFB_IN0_WELFORD);
        }
        alias_group(in0_group);
    } else {
        if (welford_fp32_alias) {
            alias_group({DFB_IN0, DFB_IN0_WELFORD});
        }
        uint32_t out_dfb_total_size =
            reader_repack_output ? output.mesh_buffer().aligned_size_per_bank() : out_DFB_size;
        uint32_t out_dfb_page_size = reader_repack_output ? output.mesh_buffer().page_size() : out_single_tile_size;
        add_dfb(DFB_OUT0, out_dfb_total_size, out_dfb_page_size, out_data_format, OUTPUT);
    }
    // out0: compute packs the result; readers write it directly under repack.
    // Tile output with both gamma and beta: compute writes the normalized block to out0, reads it back
    // for gamma, then writes the final result to it, so compute is out0's only reader and drains it.
    // The readers don't touch out0 then.
    const bool compute_reads_back_out0 = !use_welford && !untilize_out && gamma.has_value() && beta.has_value();
    if (compute_reads_back_out0) {
        self_loop_computes(DFB_OUT0, "out0");
    } else {
        bind_computes(DFB_OUT0, PRODUCER, "out0");
        bind_readers(DFB_OUT0, CONSUMER);
    }

    // in - stores tilized input
    add_dfb(DFB_IN, static_cb.in_CB_size, in_single_tile_size, in_data_format);
    self_loop_computes(DFB_IN, "in");
    if (welford_fp32_alias) {
        add_dfb(DFB_IN_WELFORD, static_cb.in_CB_size, in_single_tile_size, in_data_format);
        self_loop_computes(DFB_IN_WELFORD, "in_welford");
        alias_group({DFB_IN, DFB_IN_WELFORD});
    }
    if (!(negative_mask.has_value() || synth_neg_mask) && untilize_out) {
        add_dfb(DFB_OUT_RM, static_cb.in_CB_size, in_single_tile_size, in_data_format);
        self_loop_computes(DFB_OUT_RM, "out_rm");
    }
    // in2 scaler - for partial Ex. Welford uses it as compute-only scratch (xmm).
    add_dfb(DFB_SCALER, static_cb.in2_CB_size, in2_single_tile_size, in2_dfb_data_format);
    if (use_welford) {
        self_loop_computes(DFB_SCALER, "xmm");
    } else {
        writer_to_computes(DFB_SCALER);
    }
    // in3 eps
    add_dfb(DFB_EPS, static_cb.in3_CB_size, eps_single_tile_size, eps_dfb_data_format);
    writer_to_computes(DFB_EPS);
    // in4 scaler-c
    if (!use_welford) {
        add_dfb(DFB_SCALER_GLOBAL, static_cb.in2_CB_size, scalar_single_tile_size, eps_dfb_data_format);
        writer_to_computes(DFB_SCALER_GLOBAL);
    }
    // gamma
    if (gamma.has_value()) {
        add_dfb(DFB_GAMMA, static_cb.in5_CB_size, gamma_beta_single_tile_size, gamma_beta_dfb_data_format);
        writer_to_computes(DFB_GAMMA);
    }
    // beta
    if (beta.has_value()) {
        add_dfb(DFB_BETA, static_cb.in6_CB_size, gamma_beta_single_tile_size, gamma_beta_dfb_data_format);
        writer_to_computes(DFB_BETA);
    }
    // input mask: DFB is needed whenever the writer kernel will populate it,
    // either by reading from DRAM (has_value) or by synthesizing in-L1.
    if (input_mask.has_value() || synth_mask) {
        add_dfb(DFB_INPUT_MASK, static_cb.in_mask_CB_size, in_mask_single_tile_size, in_mask_dfb_data_format);
        writer_to_computes(DFB_INPUT_MASK);
    }
    // negative mask: DFB is needed whenever the writer will populate it,
    // either by reading from DRAM (has_value) or by synthesizing in-L1.
    if (negative_mask.has_value() || synth_neg_mask) {
        add_dfb(
            DFB_NEGATIVE_MASK,
            static_cb.in_negative_mask_CB_size,
            in_negative_mask_single_tile_size,
            in_negative_mask_dfb_data_format);
        writer_to_computes(DFB_NEGATIVE_MASK);
    }
    if (reader_repack_output) {
        // repack (readers fill, compute tilizes) and repack_out (compute untilizes, readers drain)
        // share one allocation.
        add_dfb(DFB_REPACK, static_cb.repack_CB_size, in_single_tile_size, in_data_format);
        add_dfb(DFB_REPACK_OUT, static_cb.repack_CB_size, in_single_tile_size, in_data_format);
        bind_readers(DFB_REPACK, PRODUCER);
        bind_computes(DFB_REPACK, CONSUMER, "repack");
        bind_computes(DFB_REPACK_OUT, PRODUCER, "repack_out");
        bind_readers(DFB_REPACK_OUT, CONSUMER);
        alias_group({DFB_REPACK, DFB_REPACK_OUT});
    }
    // x
    add_dfb(DFB_X, static_cb.x_CB_size, single_tile_size, dfb_data_format);
    self_loop_computes(DFB_X, "x");

    // ex_partial: compute packs the partial statistics, the readers read them.
    add_dfb(DFB_EX_PARTIAL, static_cb.ex_partial_CB_size, single_tile_size, dfb_data_format);
    if (compute_owns_ex_partial) {
        // One core per mcast group (non-Welford): compute reads its partial statistics back as the global
        // ones and the reader never touches them.
        self_loop_computes(DFB_EX_PARTIAL, "ex_partial");
    } else {
        bind_computes(DFB_EX_PARTIAL, PRODUCER, "ex_partial");
        bind_readers(DFB_EX_PARTIAL, CONSUMER);
    }

    // Split groups: neighbour-slot area on each column sender. Layout:
    // [from left: mean | var][from right: mean | var], each 2 * num_cores_per_mcast_group slots.
    if (split_groups) {
        const uint32_t split_nbr_bytes = 4 * 2 * num_cores_per_mcast_group * dfb_ex_external_slot_pitch_bytes;
        TT_FATAL(
            split_nbr_bytes <= static_cb.split_nbr_CB_size,
            "group_norm: groups that span channel cores keep {} bytes of neighbour slots for {} cores per column, but "
            "the circular buffer holds {}. Use fewer cores along the height.",
            split_nbr_bytes,
            num_cores_per_mcast_group,
            static_cb.split_nbr_CB_size);
        // Scratch for the sender reader only (counted in GroupNormShardedStaticCbSizes::total).
        add_dfb(DFB_SPLIT_NBR, static_cb.split_nbr_CB_size, single_tile_size, dfb_data_format);
        bind(reader_mcast_sender_spec, DFB_SPLIT_NBR, PRODUCER, "split_nbr");
        bind(reader_mcast_sender_spec, DFB_SPLIT_NBR, CONSUMER, "split_nbr");
    }

    // ex_external: Not used by Welford. The sender reader gathers every core's partial into it.
    if (!use_welford) {
        add_dfb(DFB_EX_EXTERNAL, single_tile_size, single_tile_size, dfb_data_format);
        bind_readers(DFB_EX_EXTERNAL, PRODUCER);
        bind_computes(DFB_EX_EXTERNAL, CONSUMER, "ex_external");
    }

    // ex_global: the readers fill it on every node (the sender reader copies its own ex in and multicasts
    // ex to the receivers at the same write position); compute only reads it.
    add_dfb(DFB_EX_GLOBAL, static_cb.ex_global_CB_size, single_tile_size, dfb_data_format);
    bind_readers(DFB_EX_GLOBAL, PRODUCER);
    bind_computes(DFB_EX_GLOBAL, CONSUMER, "ex_global");
    // ex (non-welford): the sender compute writes the combined statistic, the sender reader sends it on.
    // Its own one-tile allocation; welford never names it.
    if (!use_welford) {
        add_dfb(DFB_EX, single_tile_size, single_tile_size, dfb_data_format);
        bind_computes(DFB_EX, PRODUCER, "ex");
        bind_readers(DFB_EX, CONSUMER);
    }
    if (fp32_sfpu_normalizer) {
        add_dfb(DFB_EX_GLOBAL_FP32, static_cb.ex_global_CB_size, single_tile_size, dfb_data_format);
        self_loop_computes(DFB_EX_GLOBAL_FP32, "ex_global_fp32");
        alias_group({DFB_EX_GLOBAL, DFB_EX_GLOBAL_FP32});
    }

    // ex2pe
    add_dfb(DFB_EX2PE, static_cb.ex2pe_CB_size, single_tile_size, dfb_data_format);
    self_loop_computes(DFB_EX2PE, "ex2pe");
    if (fp32_sfpu_normalizer) {
        add_dfb(DFB_EX2PE_FP32, static_cb.ex2pe_CB_size, single_tile_size, dfb_data_format);
        self_loop_computes(DFB_EX2PE_FP32, "ex2pe_fp32");
        alias_group({DFB_EX2PE, DFB_EX2PE_FP32});
    }

    // ones: no welford kernel references it.
    if (!use_welford) {
        add_dfb(DFB_ONES, scalar_single_tile_size, scalar_single_tile_size, eps_dfb_data_format);
        writer_to_computes(DFB_ONES);
    }

    // Pad correction: rowvalid (written once per core by the writer, never popped) and
    // mask_last the composed per-(batch,group) mask -- rowvalid x column selector, produced and
    // consumed by compute.
    if (pad.active) {
        add_dfb(DFB_ROWVALID, scalar_single_tile_size, scalar_single_tile_size, eps_dfb_data_format);
        writer_to_computes(DFB_ROWVALID);
        add_dfb(DFB_MASK_LAST, block_wt * scalar_single_tile_size, scalar_single_tile_size, eps_dfb_data_format);
        self_loop_computes(DFB_MASK_LAST, "mask_last");
    }

    // Unpack modes. The welford-fp32 aliases unpack to DEST; every other Float32 DFB compute consumes
    // keeps the default (unpack to SrcA/B), which Metal 2.0 requires to be stated under fp32 DEST.
    for (KernelSpec* compute : {&compute_sender_spec, &compute_receiver_spec}) {
        auto& compute_hw = std::get<ComputeHardwareConfig>(compute->hw_config);
        if (welford_fp32_alias) {
            compute_hw.unpack_modes[DFB_IN0_WELFORD] = UnpackMode::UnpackToDest;
            compute_hw.unpack_modes[DFB_IN_WELFORD] = UnpackMode::UnpackToDest;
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
    const auto& input_tensor = a.mesh_tensor();
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()});
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input_tensor);
    if (!inplace) {
        const auto& output_tensor = output.mesh_tensor();
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()});
        run_args.tensor_args.emplace(OUTPUT, output_tensor);
    }
    auto add_optional_tensor = [&](const TensorParamName& name, const std::optional<Tensor>& tensor) {
        if (tensor.has_value()) {
            const auto& mesh_tensor = tensor.value().mesh_tensor();
            spec.tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = mesh_tensor.tensor_spec()});
            run_args.tensor_args.emplace(name, mesh_tensor);
        }
    };
    add_optional_tensor(GAMMA, gamma);
    add_optional_tensor(BETA, beta);
    add_optional_tensor(INPUT_MASK, input_mask);
    add_optional_tensor(NEGATIVE_MASK, negative_mask);

    // Runtime Args
    uint32_t eps_u = std::bit_cast<uint32_t>(eps);

    log_debug(tt::LogOp, "num_rows_per_batch_per_core: {}", num_rows_per_batch_per_core);
    log_debug(tt::LogOp, "num_datum_row_per_group: {}", num_datum_row_per_group);
    log_debug(tt::LogOp, "num_cores_per_batch: {}", num_cores_per_batch);
    log_debug(tt::LogOp, "num_cores_per_group: {}", num_cores_per_group);

    KernelRunArgs reader_mcast_sender_run_args{.kernel = READER_SENDER};
    KernelRunArgs reader_mcast_receiver_run_args{.kernel = READER_RECEIVER};
    // mcast_groups are built column by column (core_coords2D), one group per batch slice within a column, so
    // for split groups group k is channel core k / groups_per_col, and the neighbour column's group for the
    // same batch slice is k +- groups_per_col.
    const uint32_t split_groups_per_col = split_groups ? mcast_groups.size() / num_shards_c : 1;
    TT_FATAL(
        !split_groups || split_groups_per_col * num_shards_c == mcast_groups.size(),
        "group_norm: unexpected multicast group layout for groups that span channel cores");
    uint32_t mcast_group_index = 0;
    KernelRunArgs compute_sender_run_args{.kernel = COMPUTE_SENDER};
    KernelRunArgs compute_receiver_run_args{.kernel = COMPUTE_RECEIVER};
    for (auto group : mcast_groups) {
        const uint32_t split_k = mcast_group_index++;
        const uint32_t split_col = split_k / split_groups_per_col;
        bool rectangle_grid = is_rectangle_grid(group);
        TT_FATAL(
            !split_groups || rectangle_grid,
            "group_norm: groups that span channel cores need each reduction column to be a rectangle of cores");

        for (size_t j = 0; j < group.size(); ++j) {
            CoreCoord core = group[j];

            if (j == 0) {  // mcast sender
                // get the bounding box for the mcast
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
                        {"has_mcast_first_group", static_cast<uint32_t>(!mcast_group_first.empty())},
                        {"has_mcast_last_group", static_cast<uint32_t>(!mcast_group_last.empty())},
                        {"mcast_dest_noc_start_x", mcast_start.x},
                        {"mcast_dest_noc_start_y", mcast_start.y},
                        {"mcast_dest_noc_end_x", mcast_end.x},
                        {"mcast_dest_noc_end_y", mcast_end.y},
                    });
                if (!mcast_group_first.empty()) {
                    reader_mcast_sender_run_args.runtime_arg_values["num_mcast_cores_mid_group"][core] =
                        mcast_group_mid.size();
                    log_debug(tt::LogOp, "mcast mid group size: {}", mcast_group_mid.size());
                } else {
                    reader_mcast_sender_run_args.runtime_arg_values["num_mcast_cores_mid_group"][core] =
                        mcast_group_mid.size() - 1;  // mcast w/o itself
                    log_debug(tt::LogOp, "mcast mid group size: {}", mcast_group_mid.size() - 1);
                }

                log_debug(
                    tt::LogOp,
                    "mcast mid group start coord: {} {} end coord: {} {}",
                    mcast_start.x,
                    mcast_start.y,
                    mcast_end.x,
                    mcast_end.y);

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
                    num_mcast_cores_first_group = mcast_group_first.size() - 1;  // mcast w/0 itself

                    log_debug(
                        tt::LogOp,
                        "mcast first group start coord: {} {} end coord: {} {}",
                        mcast_first_start.x,
                        mcast_first_start.y,
                        mcast_first_end.x,
                        mcast_first_end.y);
                    log_debug(tt::LogOp, "mcast first group size: {}", mcast_group_first.size() - 1);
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

                    log_debug(
                        tt::LogOp,
                        "mcast last group start coord: {} {} end coord: {} {}",
                        mcast_last_start.x,
                        mcast_last_start.y,
                        mcast_last_end.x,
                        mcast_last_end.y);
                    log_debug(tt::LogOp, "mcast last group size: {}", mcast_group_last.size());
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

                // add all coords within a group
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
                if (split_groups) {
                    // Step of the segment shared with the left / right column (or none), and the left / right
                    // sender's noc x / y. A column with no neighbour on a side points at itself.
                    const uint32_t left_step = split_layout.left_share_step[split_col];
                    const uint32_t right_step = split_layout.right_share_step[split_col];
                    const CoreCoord self_noc = device->worker_core_from_logical_core(core);
                    const CoreCoord left_noc = split_neighbour_sender_noc(
                        device, mcast_groups, split_k - split_groups_per_col, left_step, self_noc);
                    const CoreCoord right_noc = split_neighbour_sender_noc(
                        device, mcast_groups, split_k + split_groups_per_col, right_step, self_noc);
                    AddRuntimeArgsForNode(
                        reader_mcast_sender_run_args.runtime_arg_values,
                        core,
                        {
                            {"split_left_share_step", left_step},
                            {"split_right_share_step", right_step},
                            {"split_left_noc_x", left_noc.x},
                            {"split_left_noc_y", left_noc.y},
                            {"split_right_noc_x", right_noc.x},
                            {"split_right_noc_y", right_noc.y},
                        });
                }

            } else {  // mcast receiver
                log_debug(tt::LogOp, "mcast receiver receive from coord: {} {}", group.front().x, group.front().y);
                AddRuntimeArgsForNode(
                    reader_mcast_receiver_run_args.runtime_arg_values,
                    core,
                    {
                        {"mcast_sender_noc_x", device->worker_core_from_logical_core(group.front()).x},
                        {"mcast_sender_noc_y", device->worker_core_from_logical_core(group.front()).y},
                    });
            }
        }
    }

    // writer
    uint32_t gamma_tile_start_id = 0;
    uint32_t beta_tile_start_id = 0;
    uint32_t input_mask_tile_start_id = 0;
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (uint32_t core_index = 0; core_index < core_coords.size(); ++core_index) {
        const auto& core = core_coords[core_index];
        // Which shard of the height dimension this core holds. core_coords is ordered row-wise for
        // ROW_MAJOR shards and column-wise for COL_MAJOR, and in both cases the N dimension is the
        // fast axis, so dividing by the number of N-shards recovers the M index.
        const uint32_t m_index = core_index / num_shards_c;
        // The core's valid-row count for the rowvalid tile. Only the core holding a batch's final
        // row-tile gets a partial count; the rest get tile_height, making their rowvalid tile all-ones.
        const bool owns_pad_tile = pad.active && group_norm_core_owns_pad_tile(m_index, num_cores_per_batch);
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {
                {"eps", eps_u},
                {"gamma_tile_start_id", gamma_tile_start_id},
                {"beta_tile_start_id", beta_tile_start_id},
                {"input_mask_tile_start_id", input_mask_tile_start_id},
                // only read when PAD_CORRECTION.
                {"pad_scaler_bits", pad_scaler_bits},
                {"rows_valid_this_core", owns_pad_tile ? pad.rows_in_last_tile : tile_height},
            });
        if (split_groups) {
            // (start, width) of each channel segment on this core, in processing order: the writer builds the
            // masks from them and compute walks them.
            const std::vector<uint32_t> seg_args = split_segment_args(split_layout, core_index % num_shards_c);
            writer_run_args.runtime_array_arg_values["split_segments"][core] = seg_args;
            auto& compute_run_args = mcast_sender_core_ranges.contains(CoreRange(core)) ? compute_sender_run_args
                                                                                        : compute_receiver_run_args;
            compute_run_args.runtime_array_arg_values["split_segments"][core] = seg_args;
        }

        if (gamma.has_value()) {
            gamma_tile_start_id = (gamma_tile_start_id + gamma_beta_num_cols_tile_per_core) %
                                  (gamma.value().physical_volume() / tile_width);
        }
        if (beta.has_value()) {
            beta_tile_start_id = (beta_tile_start_id + gamma_beta_num_cols_tile_per_core) %
                                 (beta.value().physical_volume() / tile_width);
        }
        if (input_mask.has_value()) {
            // Tile id for negative mask is same as input mask. Wrap on the set size, not the whole
            // tensor: under the pad correction the caller's mask carries a second (row-masked) set
            // beyond the first that the sharded writer never reads.
            input_mask_tile_start_id = (input_mask_tile_start_id + input_mask_num_tiles_per_core) % mask_set_tiles;
        }
    }

    // ---- Assemble ----
    spec.semaphores = {
        SemaphoreSpec{.unique_id = REDUCE_SENDER_SEM, .target_nodes = all_cores},
        SemaphoreSpec{.unique_id = REDUCE_RECEIVER_SEM, .target_nodes = all_cores},
    };
    if (split_groups) {
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = SPLIT_FROM_LEFT_SEM, .target_nodes = mcast_sender_cores});
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = SPLIT_FROM_RIGHT_SEM, .target_nodes = mcast_sender_cores});
    }
    spec.kernels = {reader_mcast_sender_spec, writer_spec, compute_sender_spec};
    spec.work_units = {WorkUnitSpec{
        .name = "senders",
        .kernels = {READER_SENDER, WRITER, COMPUTE_SENDER},
        .target_nodes = mcast_sender_cores,
    }};
    run_args.kernel_run_args = {reader_mcast_sender_run_args, writer_run_args};
    if (split_groups) {
        run_args.kernel_run_args.push_back(compute_sender_run_args);
    }
    if (has_receiver_kernel) {
        spec.kernels.push_back(reader_mcast_receiver_spec);
        spec.kernels.push_back(compute_receiver_spec);
        spec.work_units.push_back(WorkUnitSpec{
            .name = "receivers",
            .kernels = {READER_RECEIVER, WRITER, COMPUTE_RECEIVER},
            .target_nodes = mcast_receiver_cores,
        });
        run_args.kernel_run_args.push_back(reader_mcast_receiver_run_args);
        if (split_groups) {
            run_args.kernel_run_args.push_back(compute_receiver_run_args);
        }
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim

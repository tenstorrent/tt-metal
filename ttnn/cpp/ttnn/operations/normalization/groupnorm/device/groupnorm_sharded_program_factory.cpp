// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_device_operation.hpp"
#include "groupnorm_program_utils.hpp"

#include <bit>
#include <map>
#include <string>
#include <optional>

#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt_stl/fmt.hpp>
#include "ttnn/operations/math.hpp"

using uint32_t = std::uint32_t;
using namespace tt::tt_metal;

namespace ttnn::prim {

tt::tt_metal::ProgramDescriptor GroupNormDeviceOperation::GroupNormShardedProgramFactory::create_descriptor(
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
    tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(im_data_format);
    // Tells the welford reader kernels to combine mean/variance as fp32 (see welford_reader_*_sharded_gn_v2.cpp).
    const bool stats_is_fp32 = cb_data_format == tt::DataFormat::Float32;
    tt::DataFormat gamma_beta_cb_data_format = tt::DataFormat::Float16_b;
    if (gamma.has_value()) {
        gamma_beta_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(gamma.value().dtype());
    }
    if (beta.has_value()) {
        gamma_beta_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(beta.value().dtype());
    }
    tt::DataFormat in_mask_cb_data_format =
        input_mask.has_value() ? tt::tt_metal::datatype_to_dataformat_converter(input_mask.value().dtype())
                               : tt::DataFormat::Float16_b;
    tt::DataFormat in_negative_mask_cb_data_format =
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
    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    uint32_t out_single_tile_size = tt::tile_size(out_data_format);
    uint32_t gamma_beta_single_tile_size = tt::tile_size(gamma_beta_cb_data_format);
    uint32_t in_mask_single_tile_size = tt::tile_size(in_mask_cb_data_format);
    uint32_t in_negative_mask_single_tile_size = tt::tile_size(in_negative_mask_cb_data_format);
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
    uint32_t num_datum_row_per_group = W / num_groups;
    uint32_t num_datum_row_per_group_mod_tile_w =
        num_datum_row_per_group % tile_width == 0 ? tile_width : num_datum_row_per_group % tile_width;
    uint32_t group_size = W / num_groups;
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
        split_groups || per_core_N % num_datum_row_per_group == 0,
        "per_core_N ({}) must be divisible by num_datum_row_per_group ({})",
        per_core_N,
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

    TT_FATAL(W % num_groups == 0, "Tensor W ({}) must be divisible by num_groups ({})", W, num_groups);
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
    auto [block_wt, num_groups_per_reset] = find_max_tile_span(per_core_N, group_size);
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
    TT_FATAL(W % num_groups == 0, "tensor width ({}) must be divisible by num_groups ({})", W, num_groups);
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
    uint32_t in0_CB_size = a.mesh_buffer().aligned_size_per_bank();  // use buffer size to handle both RM and Tile
    // Scalar CBs (scaler c_2, scaler-c c_4, eps c_3, ones c_26) are written as bf16 bit patterns, so
    // they stay bf16 even on the legacy fp32 path where cb_data_format is Float32.
    const tt::DataFormat eps_cb_data_format = tt::DataFormat::Float16_b;
    uint32_t eps_single_tile_size = tt::tile_size(eps_cb_data_format);
    uint32_t scalar_single_tile_size = eps_single_tile_size;
    // Welford repurposes c_2 as the fp32 cb_xmm intermediate; legacy uses it as the bf16 scaler.
    const tt::DataFormat in2_cb_data_format = use_welford ? cb_data_format : eps_cb_data_format;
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
    uint32_t out_CB_size = in0_block_tiles * out_single_tile_size;

    log_debug(tt::LogOp, "per_core_Nt: {}", per_core_Nt);
    log_debug(tt::LogOp, "per_core_Mt: {}", per_core_Mt);
    log_debug(tt::LogOp, "in0_CB_size: {}", in0_CB_size);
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

    // ---- Build ProgramDescriptor ----
    ProgramDescriptor desc;

    // Mcast args - semaphore IDs assigned sequentially in descriptor.semaphores
    constexpr uint32_t reduce_sender_semaphore_id = 0;
    constexpr uint32_t reduce_receiver_semaphore_id = 1;
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = reduce_sender_semaphore_id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = all_cores,
        .initial_value = 0});
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = reduce_receiver_semaphore_id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = all_cores,
        .initial_value = 0});
    // Split groups: count of partial sets received from the left / right column sender (never reset).
    constexpr uint32_t split_from_left_semaphore_id = 2;
    constexpr uint32_t split_from_right_semaphore_id = 3;
    if (split_groups) {
        for (uint32_t id : {split_from_left_semaphore_id, split_from_right_semaphore_id}) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
        }
    }
    // reader defines
    std::map<std::string, std::string> reader_mcast_sender_defines;
    std::map<std::string, std::string> reader_mcast_receiver_defines;
    if (split_groups) {
        reader_mcast_sender_defines["GN_SPLIT_GROUPS"] = "1";
    }
    if (gamma.has_value()) {
        reader_mcast_sender_defines["FUSE_GAMMA"] = "1";
        reader_mcast_receiver_defines["FUSE_GAMMA"] = "1";
    }
    if (beta.has_value()) {
        reader_mcast_sender_defines["FUSE_BETA"] = "1";
        reader_mcast_receiver_defines["FUSE_BETA"] = "1";
    }
    if (reader_repack_output) {
        reader_mcast_sender_defines["READER_REPACK"] = "1";
        reader_mcast_receiver_defines["READER_REPACK"] = "1";
    }
    if (tilize_in) {
        reader_mcast_sender_defines["TILIZE_IN"] = "1";
        reader_mcast_receiver_defines["TILIZE_IN"] = "1";
    }
    if (untilize_out) {
        reader_mcast_sender_defines["UNTILIZE_OUT"] = "1";
        reader_mcast_receiver_defines["UNTILIZE_OUT"] = "1";
    }
    // reader compile time args
    std::vector<uint32_t> reader_mcast_sender_compile_time_args = {
        reduce_receiver_semaphore_id,
        reduce_sender_semaphore_id,
        num_cores_per_mcast_group,
        num_batches_per_core * (use_welford ? 1 : num_groups_per_core),
        per_core_Nt,
        per_core_N_bytes_padded,
        per_core_Nt * tile_width * datum_size_bytes,
        datum_size_bytes,
        per_core_Mt,
        tile_height};
    if (use_welford) {
        reader_mcast_sender_compile_time_args.push_back(block_ht * block_wt);
        reader_mcast_sender_compile_time_args.push_back(num_groups_per_core);
        reader_mcast_sender_compile_time_args.push_back(tile_width);
        reader_mcast_sender_compile_time_args.push_back(static_cast<uint32_t>(stats_is_fp32));
    }
    std::vector<uint32_t> reader_mcast_receiver_compile_time_args = {
        reduce_receiver_semaphore_id,
        reduce_sender_semaphore_id,
        num_batches_per_core * (use_welford ? 1 : num_groups_per_core),
        per_core_Nt,
        per_core_N_bytes_padded,
        per_core_Nt * tile_width * datum_size_bytes,
        per_core_Mt,
        tile_height};
    if (use_welford) {
        reader_mcast_receiver_compile_time_args.push_back(block_ht * block_wt);
        reader_mcast_receiver_compile_time_args.push_back(num_groups_per_core);
        reader_mcast_receiver_compile_time_args.push_back(tile_width);
        reader_mcast_receiver_compile_time_args.push_back(static_cast<uint32_t>(stats_is_fp32));
    }
    tt::tt_metal::NOC writer_noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch());
    tt::tt_metal::NOC reader_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());

    // reader sender kernel
    KernelDescriptor reader_mcast_sender_desc;
    reader_mcast_sender_desc.kernel_source =
        (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "welford_reader_mcast_sender_unary_sharded_gn_v2.cpp"
                     : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "reader_mcast_sender_unary_sharded_gn_v2.cpp");
    reader_mcast_sender_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_mcast_sender_desc.core_ranges = mcast_sender_cores;
    reader_mcast_sender_desc.compile_time_args = reader_mcast_sender_compile_time_args;
    reader_mcast_sender_desc.defines =
        KernelDescriptor::Defines(reader_mcast_sender_defines.begin(), reader_mcast_sender_defines.end());
    reader_mcast_sender_desc.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = reader_noc,
    };
    if (split_groups) {
        reader_mcast_sender_desc.named_compile_time_args = {
            {"split_from_left_sem_id", split_from_left_semaphore_id},
            {"split_from_right_sem_id", split_from_right_semaphore_id},
            {"split_segments_per_batch", num_groups_per_core},
        };
    }

    // reader receiver kernel (only when mcast is in use)
    KernelDescriptor reader_mcast_receiver_desc;
    bool has_receiver_kernel = use_mcast;
    if (has_receiver_kernel) {
        reader_mcast_receiver_desc.kernel_source =
            (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "welford_reader_mcast_receiver_unary_sharded_gn_v2.cpp"
                         : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                           "reader_mcast_receiver_unary_sharded_gn_v2.cpp");
        reader_mcast_receiver_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
        reader_mcast_receiver_desc.core_ranges = mcast_receiver_cores;
        reader_mcast_receiver_desc.compile_time_args = reader_mcast_receiver_compile_time_args;
        reader_mcast_receiver_desc.defines =
            KernelDescriptor::Defines(reader_mcast_receiver_defines.begin(), reader_mcast_receiver_defines.end());
        reader_mcast_receiver_desc.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = reader_noc,
        };
    }

    const uint32_t pad_scaler_bits = pad.scaler_bits(num_rows_per_batch_per_core * num_datum_row_per_group);

    // writer defines
    std::map<std::string, std::string> writer_defines;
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
    std::vector<uint32_t> writer_mcast_sender_compile_time_args = {
        1,
        static_cast<uint32_t>(gamma.has_value()),
        static_cast<uint32_t>(beta.has_value()),
        gamma_beta_num_cols_tile_per_core,
        per_core_N,
        per_core_N * datum_size_bytes,
        per_core_Nt * tile_width * datum_size_bytes,
        num_groups_per_core,
        num_batches_per_core,
        block_wt};

    if (gamma.has_value() && gamma.value().layout() == Layout::ROW_MAJOR) {
        auto gamma_stick_size = gamma.value().padded_shape()[3] * gamma.value().element_size();
        writer_mcast_sender_compile_time_args.push_back(gamma_stick_size);
    } else if (beta.has_value() && beta.value().layout() == Layout::ROW_MAJOR) {
        auto beta_stick_size = beta.value().padded_shape()[3] * beta.value().element_size();
        writer_mcast_sender_compile_time_args.push_back(beta_stick_size);
    } else {
        writer_mcast_sender_compile_time_args.push_back(tile_hw * datum_size_bytes);
    }
    // Split groups use the sum form: the local scaler divides by the whole batch's count (all row
    // cores of the column) and the global combine is a plain sum, so unequal segments weigh right.
    writer_mcast_sender_compile_time_args.push_back(
        split_groups ? num_rows_per_batch_per_core * num_cores_per_batch * num_datum_row_per_group
                     : num_rows_per_batch_per_core * num_datum_row_per_group);  // reduce_factor_w
    writer_mcast_sender_compile_time_args.push_back(
        split_groups ? 1u : num_cores_per_batch * num_cores_per_group);  // reduce_factor_c

    // Append TensorAccessorArgs for sharded writer kernel
    tt::tt_metal::TensorAccessorArgs(gamma.has_value() ? gamma.value().buffer() : nullptr)
        .append_to(writer_mcast_sender_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(beta.has_value() ? beta.value().buffer() : nullptr)
        .append_to(writer_mcast_sender_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(input_mask.has_value() ? input_mask.value().buffer() : nullptr)
        .append_to(writer_mcast_sender_compile_time_args);

    // writer kernel
    if (negative_mask.has_value()) {
        TensorAccessorArgs(*negative_mask.value().buffer()).append_to(writer_mcast_sender_compile_time_args);
    } else {
        TensorAccessorArgs().append_to(writer_mcast_sender_compile_time_args);  // placeholder
    }

    // writer kernel
    std::string writer_kernel =
        (use_welford ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "welford_writer_unary_sharded_gn_rm_gb_v2.cpp"
                     : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/dataflow/"
                       "writer_unary_sharded_gn_rm_gb_v2.cpp");

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = writer_kernel;
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = all_cores;
    writer_desc.compile_time_args = writer_mcast_sender_compile_time_args;
    // Read under MASK_SYNTHESIZE / NEGATIVE_MASK_SYNTHESIZE to drive the per-group
    // start_stride recurrence. Passed unconditionally, as the interleaved factories do.
    writer_desc.named_compile_time_args = {{"num_channels_per_group", num_datum_row_per_group}};
    writer_desc.defines = KernelDescriptor::Defines(writer_defines.begin(), writer_defines.end());
    writer_desc.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = writer_noc,
    };

    // defines
    std::map<std::string, std::string> eltwise_binary_defines;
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
    if (split_groups) {
        eltwise_binary_defines["GN_SPLIT_GROUPS"] = "1";
    }
    // compute kernel compile time args
    std::vector<uint32_t> mcast_sender_compute_compile_time_args = {
        1,
        static_cast<uint32_t>(gamma.has_value()),
        static_cast<uint32_t>(beta.has_value()),
        num_cores_per_mcast_group,
        num_batches_per_core,
        num_groups_per_core,

        num_datum_row_per_group_mod_tile_w,

        block_ht,
        block_wt,
        block_ht * block_wt,

        subblock_wt,
        num_subblocks_w,

        per_core_Mt,
        per_core_Nt,
        per_core_Mt * per_core_Nt,

        per_core_Nt * tile_hw * datum_size_bytes,  // per_core_N_tile_bytes
        num_groups_per_reset,
        single_tile_size,
        per_core_Mt * per_core_Nt / num_batches_per_core,
        num_groups_per_core * block_wt,
        block_wt_last,
        static_cast<uint32_t>((num_datum_row_per_group_mod_tile_w & (num_datum_row_per_group_mod_tile_w - 1)) == 0),
        static_cast<uint32_t>(num_datum_row_per_group < tile_width),
        num_datum_row_per_group - ((block_wt - 1) * tile_width)};
    if (use_welford) {
        mcast_sender_compute_compile_time_args.push_back(num_datum_row_per_group);  // num_cols_per_group
    }
    mcast_sender_compute_compile_time_args.push_back(tile_width);
    // Appended last: index is 25/26 without Welford, 26/27 with it (the conditional arg
    // above shifts them). Only the two-pass kernel reads them.
    mcast_sender_compute_compile_time_args.push_back(pad.kernel_logical_hw);
    mcast_sender_compute_compile_time_args.push_back(pad.padded_hw);
    mcast_sender_compute_compile_time_args.push_back(static_cast<uint32_t>(pad.active));
    std::vector<uint32_t> mcast_receiver_compute_compile_time_args = {
        0,
        static_cast<uint32_t>(gamma.has_value()),
        static_cast<uint32_t>(beta.has_value()),
        num_cores_per_mcast_group,
        num_batches_per_core,
        num_groups_per_core,

        num_datum_row_per_group_mod_tile_w,

        block_ht,
        block_wt,
        block_ht * block_wt,

        subblock_wt,
        num_subblocks_w,

        per_core_Mt,
        per_core_Nt,
        per_core_Mt * per_core_Nt,

        per_core_Nt * tile_hw * datum_size_bytes,  // per_core_N_tile_bytes
        num_groups_per_reset,
        single_tile_size,
        per_core_Mt * per_core_Nt / num_batches_per_core,
        num_groups_per_core * block_wt,
        block_wt_last,
        static_cast<uint32_t>((num_datum_row_per_group_mod_tile_w & (num_datum_row_per_group_mod_tile_w - 1)) == 0),
        static_cast<uint32_t>(num_datum_row_per_group < tile_width),
        num_datum_row_per_group - ((block_wt - 1) * tile_width)};
    if (use_welford) {
        mcast_receiver_compute_compile_time_args.push_back(num_datum_row_per_group);  // num_cols_per_group
    }
    mcast_receiver_compute_compile_time_args.push_back(tile_width);
    mcast_receiver_compute_compile_time_args.push_back(pad.kernel_logical_hw);
    mcast_receiver_compute_compile_time_args.push_back(pad.padded_hw);
    mcast_receiver_compute_compile_time_args.push_back(static_cast<uint32_t>(pad.active));
    // compute kernel
    eltwise_binary_defines["FP32_DEST_ACC"] = fp32_dest_acc_en ? "true" : "false";
    const bool use_sfpu_local_combine =
        groupnorm_use_sfpu_local_combine(use_welford, device->arch(), fp32_dest_acc_en, tile_width);
    if (use_sfpu_local_combine) {
        reader_mcast_sender_desc.defines.emplace_back("WELFORD_SFPU_LOCAL_COMBINE", "1");
        if (has_receiver_kernel) {
            reader_mcast_receiver_desc.defines.emplace_back("WELFORD_SFPU_LOCAL_COMBINE", "1");
        }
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
    // Register c_29/c_31 as UnpackToDestFp32 aliases of the input CBs so transpose_tile can consume
    // them during statistics and the fused SFPU normalizer can consume them during finalization.
    // The primary c_0/c_1 indices retain the default unpack mode for the non-FP32 FPU fallback.
    // c_20/c_21 similarly alias the mean and inverse-standard-deviation state consumed by the
    // fused finalizer; no intermediate (x - mean) CB is required on that path.
    const bool welford_fp32_alias = use_welford && fp32_dest_acc_en && in_data_format == tt::DataFormat::Float32;
    const bool fp32_sfpu_normalizer = welford_fp32_alias;
    constexpr uint32_t ex_global_fp32_alias_index = tt::CBIndex::c_20;
    constexpr uint32_t ex2pe_fp32_alias_index = tt::CBIndex::c_21;
    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
        NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
    if (welford_fp32_alias) {
        unpack_to_dest_mode[static_cast<uint32_t>(tt::CBIndex::c_29)] =
            tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[static_cast<uint32_t>(tt::CBIndex::c_31)] =
            tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[ex_global_fp32_alias_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        unpack_to_dest_mode[ex2pe_fp32_alias_index] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
    }

    // Welford-fp32 alias args. Only attached on the welford compute kernel; the non-welford
    // groupnorm_sharded_v2.cpp never references these alias names. Read by welford_groupnorm_sharded_v2.cpp.
    const uint32_t cb_in0_welford_arg =
        welford_fp32_alias ? static_cast<uint32_t>(tt::CBIndex::c_29) : static_cast<uint32_t>(tt::CBIndex::c_0);
    const uint32_t cb_in_welford_arg =
        welford_fp32_alias ? static_cast<uint32_t>(tt::CBIndex::c_31) : static_cast<uint32_t>(tt::CBIndex::c_1);
    const bool enable_fp32_reconfig = groupnorm_needs_fp32_reconfig(
        {in_data_format,
         out_data_format,
         cb_data_format,
         gamma_beta_cb_data_format,
         in_mask_cb_data_format,
         in_negative_mask_cb_data_format});
    // enable_fp32_reconfig is read by both compute kernels; the alias args only by the welford one.
    KernelDescriptor::NamedCompileTimeArgs compute_named_compile_time_args = {
        {"enable_fp32_reconfig", static_cast<uint32_t>(enable_fp32_reconfig)},
    };
    if (use_welford) {
        const auto local_count = block_ht * num_datum_row_per_group;
        compute_named_compile_time_args.push_back({"welford_fp32_alias", static_cast<uint32_t>(welford_fp32_alias)});
        compute_named_compile_time_args.push_back({"cb_in0_welford", cb_in0_welford_arg});
        compute_named_compile_time_args.push_back({"cb_in_welford", cb_in_welford_arg});
        compute_named_compile_time_args.push_back(
            {"fp32_sfpu_normalizer", static_cast<uint32_t>(fp32_sfpu_normalizer)});
        compute_named_compile_time_args.push_back(
            {"cb_ex_global_fp32", fp32_sfpu_normalizer ? ex_global_fp32_alias_index : tt::CBIndex::c_15});
        compute_named_compile_time_args.push_back(
            {"cb_ex2pe_fp32", fp32_sfpu_normalizer ? ex2pe_fp32_alias_index : tt::CBIndex::c_17});
        compute_named_compile_time_args.push_back(
            {"sfpu_two_pass_reciprocal", std::bit_cast<uint32_t>(1.0f / static_cast<float>(local_count))});
    }

    KernelDescriptor compute_sender_desc;
    compute_sender_desc.kernel_source =
        (use_welford
             ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/"
               "welford_groupnorm_sharded_v2.cpp"
             : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/groupnorm_sharded_v2.cpp");
    compute_sender_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_sender_desc.core_ranges = mcast_sender_cores;
    compute_sender_desc.compile_time_args = mcast_sender_compute_compile_time_args;
    compute_sender_desc.named_compile_time_args = compute_named_compile_time_args;
    compute_sender_desc.defines =
        KernelDescriptor::Defines(eltwise_binary_defines.begin(), eltwise_binary_defines.end());
    compute_sender_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = unpack_to_dest_mode,
        .math_approx_mode = math_approx_mode,
    };

    KernelDescriptor compute_receiver_desc;
    compute_receiver_desc.kernel_source =
        (use_welford
             ? "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/"
               "welford_groupnorm_sharded_v2.cpp"
             : "ttnn/cpp/ttnn/operations/normalization/groupnorm/device/kernels/compute/groupnorm_sharded_v2.cpp");
    compute_receiver_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_receiver_desc.core_ranges = mcast_receiver_cores;
    compute_receiver_desc.compile_time_args = mcast_receiver_compute_compile_time_args;
    compute_receiver_desc.named_compile_time_args = std::move(compute_named_compile_time_args);
    compute_receiver_desc.defines =
        KernelDescriptor::Defines(eltwise_binary_defines.begin(), eltwise_binary_defines.end());
    compute_receiver_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = unpack_to_dest_mode,
        .math_approx_mode = math_approx_mode,
    };

    // Create circular buffers
    constexpr uint32_t in0_cb_index = tt::CBIndex::c_0;
    constexpr uint32_t in0_welford_alias_index = tt::CBIndex::c_29;
    constexpr uint32_t output_cb_index = tt::CBIndex::c_16;
    uint32_t in0_cb_page_size = reader_repack_output ? a.mesh_buffer().page_size() : in_single_tile_size;
    if (inplace) {
        // input and output share the same CB and globally allocated buffer
        CBDescriptor in0_desc{
            .total_size = in0_CB_size,
            .core_ranges = all_cores,
            .format_descriptors =
                {{CBFormatDescriptor{
                      .buffer_index = static_cast<uint8_t>(in0_cb_index),
                      .data_format = in_data_format,
                      .page_size = in0_cb_page_size,
                  },
                  CBFormatDescriptor{
                      .buffer_index = static_cast<uint8_t>(output_cb_index),
                      .data_format = in_data_format,
                      .page_size = in0_cb_page_size,
                  }}},
            .buffer = a.buffer(),
        };
        if (welford_fp32_alias) {
            in0_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in0_welford_alias_index),
                .data_format = in_data_format,
                .page_size = in0_cb_page_size,
            });
        }
        desc.cbs.push_back(std::move(in0_desc));
    } else {
        CBDescriptor in0_desc{
            .total_size = in0_CB_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in0_cb_index),
                .data_format = in_data_format,
                .page_size = in0_cb_page_size,
            }}},
            .buffer = a.buffer(),
        };
        if (welford_fp32_alias) {
            in0_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in0_welford_alias_index),
                .data_format = in_data_format,
                .page_size = in0_cb_page_size,
            });
        }
        desc.cbs.push_back(std::move(in0_desc));

        uint32_t out_cb_total_size = reader_repack_output ? output.mesh_buffer().aligned_size_per_bank() : out_CB_size;
        uint32_t out_cb_page_size = reader_repack_output ? output.mesh_buffer().page_size() : out_single_tile_size;
        desc.cbs.push_back(CBDescriptor{
            .total_size = out_cb_total_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(output_cb_index),
                .data_format = out_data_format,
                .page_size = out_cb_page_size,
            }}},
            .buffer = output.buffer(),
        });
    }

    constexpr uint32_t in_welford_alias_index = tt::CBIndex::c_31;
    auto make_in_cb_desc = [&](uint32_t total_size) {
        CBDescriptor in_desc{
            .total_size = total_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(tt::CBIndex::c_1),
                .data_format = in_data_format,
                .page_size = in_single_tile_size,
            }}},
        };
        if (welford_fp32_alias) {
            in_desc.format_descriptors.push_back(CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in_welford_alias_index),
                .data_format = in_data_format,
                .page_size = in_single_tile_size,
            });
        }
        return in_desc;
    };
    if (!(negative_mask.has_value() || synth_neg_mask)) {
        // in - stores tilized input
        desc.cbs.push_back(make_in_cb_desc(static_cb.in_CB_size));
        if (untilize_out) {
            constexpr uint32_t out_cb_index = tt::CBIndex::c_30;
            desc.cbs.push_back(CBDescriptor{
                .total_size = static_cb.in_CB_size,
                .core_ranges = all_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(out_cb_index),
                    .data_format = in_data_format,
                    .page_size = in_single_tile_size,
                }}},
            });
        }
    } else {
        // in - stores tilized input
        // tilized in is overlapped with it
        desc.cbs.push_back(make_in_cb_desc(static_cb.in_CB_size));
    }
    // in2 scaler - for partial Ex
    constexpr uint32_t in2_cb_index = tt::CBIndex::c_2;
    desc.cbs.push_back(CBDescriptor{
        .total_size = static_cb.in2_CB_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(in2_cb_index),
            .data_format = in2_cb_data_format,
            .page_size = in2_single_tile_size,
        }}},
    });
    // in3 eps
    constexpr uint32_t in3_cb_index = tt::CBIndex::c_3;
    desc.cbs.push_back(CBDescriptor{
        .total_size = static_cb.in3_CB_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(in3_cb_index),
            .data_format = eps_cb_data_format,
            .page_size = eps_single_tile_size,
        }}},
    });
    // in4 scaler-c
    if (!use_welford) {
        constexpr uint32_t in4_cb_index = tt::CBIndex::c_4;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.in2_CB_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in4_cb_index),
                .data_format = eps_cb_data_format,
                .page_size = scalar_single_tile_size,
            }}},
        });
    }
    // gamma
    if (gamma.has_value()) {
        constexpr uint32_t in5_cb_index = tt::CBIndex::c_5;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.in5_CB_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in5_cb_index),
                .data_format = gamma_beta_cb_data_format,
                .page_size = gamma_beta_single_tile_size,
            }}},
        });
    }
    // beta
    if (beta.has_value()) {
        constexpr uint32_t in6_cb_index = tt::CBIndex::c_6;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.in6_CB_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in6_cb_index),
                .data_format = gamma_beta_cb_data_format,
                .page_size = gamma_beta_single_tile_size,
            }}},
        });
    }
    // input mask: CB is needed whenever the writer kernel will populate it,
    // either by reading from DRAM (has_value) or by synthesizing in-L1.
    if (input_mask.has_value() || synth_mask) {
        constexpr uint32_t in_mask_cb_index = tt::CBIndex::c_7;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.in_mask_CB_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in_mask_cb_index),
                .data_format = in_mask_cb_data_format,
                .page_size = in_mask_single_tile_size,
            }}},
        });
    }
    // negative mask: CB is needed whenever the writer will populate it,
    // either by reading from DRAM (has_value) or by synthesizing in-L1.
    if (negative_mask.has_value() || synth_neg_mask) {
        constexpr uint32_t in_negative_mask_cb_index = tt::CBIndex::c_14;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.in_negative_mask_CB_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(in_negative_mask_cb_index),
                .data_format = in_negative_mask_cb_data_format,
                .page_size = in_negative_mask_single_tile_size,
            }}},
        });
    }
    if (reader_repack_output) {
        constexpr uint32_t repack_cb_index = tt::CBIndex::c_11;
        constexpr uint32_t repack_out_cb_index = tt::CBIndex::c_12;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.repack_CB_size,
            .core_ranges = all_cores,
            .format_descriptors =
                {{CBFormatDescriptor{
                      .buffer_index = static_cast<uint8_t>(repack_cb_index),
                      .data_format = in_data_format,
                      .page_size = in_single_tile_size,
                  },
                  CBFormatDescriptor{
                      .buffer_index = static_cast<uint8_t>(repack_out_cb_index),
                      .data_format = in_data_format,
                      .page_size = in_single_tile_size,
                  }}},
        });
    }
    // x
    constexpr uint32_t x_cb_index = tt::CBIndex::c_13;
    desc.cbs.push_back(CBDescriptor{
        .total_size = static_cb.x_CB_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(x_cb_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
    });

    // ex_partial
    constexpr uint32_t ex_cb_partial_index = tt::CBIndex::c_8;
    desc.cbs.push_back(CBDescriptor{
        .total_size = static_cb.ex_partial_CB_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(ex_cb_partial_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
    });

    // ex_external: Not used by Welford.
    if (!use_welford) {
        constexpr uint32_t ex_cb_external_index = tt::CBIndex::c_10;
        desc.cbs.push_back(CBDescriptor{
            .total_size = single_tile_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(ex_cb_external_index),
                .data_format = cb_data_format,
                .page_size = single_tile_size,
            }}},
        });
    }

    // Split groups: neighbour-slot area on each column sender. Layout:
    // [from left: mean | var][from right: mean | var], each 2 * num_cores_per_mcast_group slots.
    if (split_groups) {
        constexpr uint32_t split_slot_pitch_bytes = 16;
        const uint32_t split_nbr_bytes = 4 * 2 * num_cores_per_mcast_group * split_slot_pitch_bytes;
        TT_FATAL(
            split_nbr_bytes <= static_cb.split_nbr_CB_size,
            "group_norm: groups that span channel cores keep {} bytes of neighbour slots for {} cores per column, but "
            "the circular buffer holds {}. Use fewer cores along the height.",
            split_nbr_bytes,
            num_cores_per_mcast_group,
            static_cb.split_nbr_CB_size);
        constexpr uint32_t split_nbr_cb_index = tt::CBIndex::c_24;
        desc.cbs.push_back(CBDescriptor{
            .total_size = static_cb.split_nbr_CB_size,  // counted in GroupNormShardedStaticCbSizes::total
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(split_nbr_cb_index),
                .data_format = cb_data_format,
                .page_size = single_tile_size,
            }}},
        });
    }

    // ex_global
    constexpr uint32_t ex_cb_index = tt::CBIndex::c_9;
    constexpr uint32_t ex_global_cb_index = tt::CBIndex::c_15;
    CBDescriptor ex_global_desc{
        .total_size = static_cb.ex_global_CB_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(ex_global_cb_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
    };
    // ex: the mcast sender's compute writes the combined statistic here, and its reader copies it
    // into ex_global (locally and to the receivers). It needs its own memory so the reader can be
    // ex_global's only filler on every core. Welford never touches c_9, so it stays on ex_global's
    // allocation there.
    CBFormatDescriptor ex_format{
        .buffer_index = static_cast<uint8_t>(ex_cb_index),
        .data_format = cb_data_format,
        .page_size = single_tile_size,
    };
    if (use_welford) {
        ex_global_desc.format_descriptors.push_back(ex_format);
    } else {
        desc.cbs.push_back(CBDescriptor{
            .total_size = single_tile_size,
            .core_ranges = all_cores,
            .format_descriptors = {{ex_format}},
        });
    }
    if (fp32_sfpu_normalizer) {
        ex_global_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(ex_global_fp32_alias_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        });
    }
    desc.cbs.push_back(std::move(ex_global_desc));

    // ex2pe
    constexpr uint32_t cb_ex2pe_index = tt::CBIndex::c_17;
    CBDescriptor ex2pe_desc{
        .total_size = static_cb.ex2pe_CB_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_ex2pe_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        }}},
    };
    if (fp32_sfpu_normalizer) {
        ex2pe_desc.format_descriptors.push_back(CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(ex2pe_fp32_alias_index),
            .data_format = cb_data_format,
            .page_size = single_tile_size,
        });
    }
    desc.cbs.push_back(std::move(ex2pe_desc));

    constexpr uint32_t cb_ones_index = tt::CBIndex::c_26;
    desc.cbs.push_back(CBDescriptor{
        .total_size = scalar_single_tile_size,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_ones_index),
            .data_format = eps_cb_data_format,
            .page_size = scalar_single_tile_size,
        }}},
    });

    // Pad correction: c_18 rowvalid (written once per core by the writer, never popped) and
    // c_19 the composed per-(batch,group) mask -- rowvalid x column selector, produced and
    // consumed by compute.
    if (pad.active) {
        constexpr uint32_t cb_rowvalid_index = tt::CBIndex::c_18;
        desc.cbs.push_back(CBDescriptor{
            .total_size = scalar_single_tile_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_rowvalid_index),
                .data_format = eps_cb_data_format,
                .page_size = scalar_single_tile_size,
            }}},
        });
        constexpr uint32_t cb_composed_mask_index = tt::CBIndex::c_19;
        desc.cbs.push_back(CBDescriptor{
            .total_size = block_wt * scalar_single_tile_size,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_composed_mask_index),
                .data_format = eps_cb_data_format,
                .page_size = scalar_single_tile_size,
            }}},
        });
    }

    // Runtime Args
    uint32_t eps_u = std::bit_cast<uint32_t>(eps);

    log_debug(tt::LogOp, "num_rows_per_batch_per_core: {}", num_rows_per_batch_per_core);
    log_debug(tt::LogOp, "num_datum_row_per_group: {}", num_datum_row_per_group);
    log_debug(tt::LogOp, "num_cores_per_batch: {}", num_cores_per_batch);
    log_debug(tt::LogOp, "num_cores_per_group: {}", num_cores_per_group);

    // mcast_groups are built column by column (core_coords2D), one group per batch slice within a column, so
    // for split groups group k is channel core k / groups_per_col, and the neighbour column's group for the
    // same batch slice is k +- groups_per_col.
    const uint32_t split_groups_per_col = split_groups ? mcast_groups.size() / num_shards_c : 1;
    TT_FATAL(
        !split_groups || split_groups_per_col * num_shards_c == mcast_groups.size(),
        "group_norm: unexpected multicast group layout for groups that span channel cores");
    uint32_t mcast_group_index = 0;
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
                std::vector<uint32_t> mcast_sender_args;
                mcast_sender_args.reserve(17 + group.size() * 2);
                mcast_sender_args.push_back(static_cast<uint32_t>(!mcast_group_first.empty()));
                mcast_sender_args.push_back(static_cast<uint32_t>(!mcast_group_last.empty()));
                mcast_sender_args.push_back(mcast_start.x);
                mcast_sender_args.push_back(mcast_start.y);
                mcast_sender_args.push_back(mcast_end.x);
                mcast_sender_args.push_back(mcast_end.y);
                if (!mcast_group_first.empty()) {
                    mcast_sender_args.push_back(mcast_group_mid.size());
                    log_debug(tt::LogOp, "mcast mid group size: {}", mcast_group_mid.size());
                } else {
                    mcast_sender_args.push_back(mcast_group_mid.size() - 1);  // mcast w/o itself
                    log_debug(tt::LogOp, "mcast mid group size: {}", mcast_group_mid.size() - 1);
                }

                log_debug(
                    tt::LogOp,
                    "mcast mid group start coord: {} {} end coord: {} {}",
                    mcast_start.x,
                    mcast_start.y,
                    mcast_end.x,
                    mcast_end.y);

                if (!mcast_group_first.empty()) {
                    CoreCoord mcast_first_start = device->worker_core_from_logical_core(mcast_group_first.front());
                    CoreCoord mcast_first_end = device->worker_core_from_logical_core(mcast_group_first.back());

                    if (reader_noc == NOC::NOC_1) {
                        std::swap(mcast_start, mcast_end);
                    }
                    mcast_sender_args.push_back(mcast_first_start.x);
                    mcast_sender_args.push_back(mcast_first_start.y);
                    mcast_sender_args.push_back(mcast_first_end.x);
                    mcast_sender_args.push_back(mcast_first_end.y);
                    mcast_sender_args.push_back(mcast_group_first.size() - 1);  // mcast w/0 itself

                    log_debug(
                        tt::LogOp,
                        "mcast first group start coord: {} {} end coord: {} {}",
                        mcast_first_start.x,
                        mcast_first_start.y,
                        mcast_first_end.x,
                        mcast_first_end.y);
                    log_debug(tt::LogOp, "mcast first group size: {}", mcast_group_first.size() - 1);
                }
                if (!mcast_group_last.empty()) {
                    CoreCoord mcast_last_start = device->worker_core_from_logical_core(mcast_group_last.front());
                    CoreCoord mcast_last_end = device->worker_core_from_logical_core(mcast_group_last.back());

                    if (reader_noc == NOC::NOC_1) {
                        std::swap(mcast_start, mcast_end);
                    }
                    mcast_sender_args.push_back(mcast_last_start.x);
                    mcast_sender_args.push_back(mcast_last_start.y);
                    mcast_sender_args.push_back(mcast_last_end.x);
                    mcast_sender_args.push_back(mcast_last_end.y);
                    mcast_sender_args.push_back(mcast_group_last.size());

                    log_debug(
                        tt::LogOp,
                        "mcast last group start coord: {} {} end coord: {} {}",
                        mcast_last_start.x,
                        mcast_last_start.y,
                        mcast_last_end.x,
                        mcast_last_end.y);
                    log_debug(tt::LogOp, "mcast last group size: {}", mcast_group_last.size());
                }

                // add all coords within a group
                std::vector<uint32_t> mcast_noc_xy;
                mcast_noc_xy.reserve(group.size() * 2);
                for (const auto& gcore : group) {
                    CoreCoord coord = device->worker_core_from_logical_core(gcore);
                    mcast_noc_xy.push_back(coord.x);
                }
                for (const auto& gcore : group) {
                    CoreCoord coord = device->worker_core_from_logical_core(gcore);
                    mcast_noc_xy.push_back(coord.y);
                }
                mcast_sender_args.insert(mcast_sender_args.end(), mcast_noc_xy.begin(), mcast_noc_xy.end());
                if (split_groups) {
                    // [7 + 2 * cores]: step of the segment shared with the left / right column (or none),
                    // left sender noc x/y, right sender noc x/y. The kernel reads them at that fixed offset, which
                    // holds only for a rectangular column (7 base args + the cores' noc x/y, no first/last
                    // sub-groups); split layouts require rectangle_grid above.
                    const uint32_t left_step = split_layout.left_share_step[split_col];
                    const uint32_t right_step = split_layout.right_share_step[split_col];
                    const CoreCoord self_noc = device->worker_core_from_logical_core(core);
                    const CoreCoord left_noc = left_step != kGroupNormNoShare
                                                   ? device->worker_core_from_logical_core(
                                                         mcast_groups[split_k - split_groups_per_col].front())
                                                   : self_noc;
                    const CoreCoord right_noc = right_step != kGroupNormNoShare
                                                    ? device->worker_core_from_logical_core(
                                                          mcast_groups[split_k + split_groups_per_col].front())
                                                    : self_noc;
                    mcast_sender_args.push_back(left_step);
                    mcast_sender_args.push_back(right_step);
                    mcast_sender_args.push_back(left_noc.x);
                    mcast_sender_args.push_back(left_noc.y);
                    mcast_sender_args.push_back(right_noc.x);
                    mcast_sender_args.push_back(right_noc.y);
                }
                reader_mcast_sender_desc.runtime_args.emplace_back(core, std::move(mcast_sender_args));

            } else {  // mcast receiver
                log_debug(tt::LogOp, "mcast receiver receive from coord: {} {}", group.front().x, group.front().y);
                std::vector<uint32_t> mcast_receiver_args;
                mcast_receiver_args.push_back(device->worker_core_from_logical_core(group.front()).x);
                mcast_receiver_args.push_back(device->worker_core_from_logical_core(group.front()).y);
                reader_mcast_receiver_desc.runtime_args.emplace_back(core, std::move(mcast_receiver_args));
            }
        }
    }

    // writer
    uint32_t gamma_tile_start_id = 0;
    uint32_t beta_tile_start_id = 0;
    uint32_t input_mask_tile_start_id = 0;
    for (uint32_t core_index = 0; core_index < core_coords.size(); ++core_index) {
        const auto& core = core_coords[core_index];
        // Which shard of the height dimension this core holds. core_coords is ordered row-wise for
        // ROW_MAJOR shards and column-wise for COL_MAJOR, and in both cases the N dimension is the
        // fast axis, so dividing by the number of N-shards recovers the M index.
        const uint32_t m_index = core_index / num_shards_c;
        tt::tt_metal::KernelDescriptor::RTArgList writer_mcast_sender_args;
        // 8 base args plus the two #50682 pad-correction args pushed unconditionally below, then (split groups
        // only) 2 per segment.
        writer_mcast_sender_args.reserve(10 + (split_groups ? 2 * num_groups_per_core : 0));
        writer_mcast_sender_args.push_back(eps_u);
        if (gamma.has_value()) {
            writer_mcast_sender_args.push_back(gamma.value().buffer());
        } else {
            writer_mcast_sender_args.push_back(0u);
        }
        if (beta.has_value()) {
            writer_mcast_sender_args.push_back(beta.value().buffer());
        } else {
            writer_mcast_sender_args.push_back(0u);
        }
        if (input_mask.has_value()) {
            writer_mcast_sender_args.push_back(input_mask.value().buffer());
        } else {
            writer_mcast_sender_args.push_back(0u);
        }
        if (negative_mask.has_value()) {
            writer_mcast_sender_args.push_back(negative_mask.value().buffer());
        } else {
            writer_mcast_sender_args.push_back(0u);
        }
        writer_mcast_sender_args.push_back(gamma_tile_start_id);
        writer_mcast_sender_args.push_back(beta_tile_start_id);
        writer_mcast_sender_args.push_back(input_mask_tile_start_id);
        // args 8, 9: only read when PAD_CORRECTION.
        writer_mcast_sender_args.push_back(pad_scaler_bits);
        // Arg 9: the core's valid-row count for the c_18 rowvalid tile. Only the core holding
        // a batch's final row-tile gets a partial count; the rest get tile_height, making their
        // rowvalid tile all-ones.
        const bool owns_pad_tile = pad.active && group_norm_core_owns_pad_tile(m_index, num_cores_per_batch);
        writer_mcast_sender_args.push_back(owns_pad_tile ? pad.rows_in_last_tile : tile_height);
        if (split_groups) {
            // [10 + 2 * s]: segment s start (core-local channel), width. Same table goes to compute at [2 * s].
            std::vector<uint32_t> seg_args;
            for (const auto& seg : split_layout.segments[core_index % num_shards_c]) {
                seg_args.push_back(seg.start);
                seg_args.push_back(seg.width);
            }
            for (uint32_t v : seg_args) {
                writer_mcast_sender_args.push_back(v);
            }
            if (mcast_sender_core_ranges.contains(CoreRange(core))) {
                compute_sender_desc.runtime_args.emplace_back(core, seg_args);
            } else {
                compute_receiver_desc.runtime_args.emplace_back(core, seg_args);
            }
        }
        writer_desc.emplace_runtime_args(core, writer_mcast_sender_args);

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

    desc.kernels.push_back(std::move(reader_mcast_sender_desc));
    if (has_receiver_kernel) {
        desc.kernels.push_back(std::move(reader_mcast_receiver_desc));
    }
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_sender_desc));
    desc.kernels.push_back(std::move(compute_receiver_desc));

    return desc;
}

}  // namespace ttnn::prim

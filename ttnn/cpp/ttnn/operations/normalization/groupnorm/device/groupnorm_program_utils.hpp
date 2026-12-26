// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>
#include <cstdint>
#include <initializer_list>
#include <optional>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/specification/kernel_hardware_types.hpp>
#include "ttnn/tensor/tensor.hpp"  // ttnn::Tensor, tt::tt_metal::DataType
#include "groupnorm_device_operation_types.hpp"

namespace ttnn::prim {

enum class GroupNormMode : uint32_t { TILE_REDUCTION = 0, TWO_PASS = 1 };

// Non-tile-aligned H*W: the reduce scaler must divide by the real element count (`scaler_bits`),
// and the padding rows must be excluded from both accumulation passes. The interleaved kernels do
// that by switching to a row-masked set of input-mask tiles on each batch's final row-tile, of
// which `rows_in_last_tile` are real; the sharded kernels compose that row mask on device from a
// rowvalid tile (c_18) and the column selector. This correction is shared by the tile-reduction
// route in all three GroupNorm factories; the SFPU two-pass route accepts only tile-aligned H*W.
// Kernels re-derive `active` from (padded_hw != logical_hw), hence kernel_logical_hw reporting
// padded_hw when off.
struct GroupNormPadCorrection {
    bool active = false;
    uint32_t logical_hw = 0;
    uint32_t padded_hw = 0;
    uint32_t kernel_logical_hw = 0;  // logical when active, else padded
    uint32_t rows_in_last_tile = 0;  // logical_hw % tile_height

    // Reduce scaler that divides by the real element count rather than the padded one. The sqrt is
    // because the AVG/REDUCE_SCALAR LLK applies the scaler twice (row then col). Scaling the divisor
    // rather than masking the scaler tile is forced: prepare_reduce_scaler's
    // `valid_reduce_dim_elements_in_tile` is ignored under REDUCE_SCALAR. L/P being a ratio makes
    // this invariant to how H*W splits across cores -- reduce_factor_c still yields L * C_g.
    uint32_t scaler_bits(uint32_t reduce_factor_w) const;
};

GroupNormPadCorrection make_group_norm_pad_correction(
    uint32_t logical_hw, uint32_t padded_hw, bool use_welford, uint32_t tile_height = 32);

// A batch's padding rows sit in its LAST row-tile, so only the core holding that row-tile applies
// the row mask. `m_index` is virtual_core.y for the interleaved factories, core_index /
// num_shards_c for the sharded one.
inline bool group_norm_core_owns_pad_tile(uint32_t m_index, uint32_t num_cores_per_batch) {
    return (m_index % num_cores_per_batch) == (num_cores_per_batch - 1);
}

// Optional mean/rstd outputs (interleaved tile-reduction path). Both helpers are no-ops when neither is
// requested, so the default kernels compile as before.
// Adds the mean/rstd tensors, their one-tile mean_out / rstd_out DFBs (compute produces, writer consumes),
// the writer bindings and runtime-arg names, and the MEAN_OUT / RSTD_OUT defines.
void add_group_norm_mean_rstd_spec(
    tt::tt_metal::ProgramSpec& spec,
    tt::tt_metal::ProgramRunArgs& run_args,
    const std::vector<tt::tt_metal::KernelSpec*>& writers,
    const std::vector<tt::tt_metal::KernelSpec*>& computes,
    const GroupNormInputs& tensor_args,
    uint32_t tile_size,
    tt::DataFormat data_format);

// Only the first core of a batch writes: cores splitting a batch's rows hold the same statistics.
void add_group_norm_mean_rstd_writer_args(
    tt::tt_metal::ProgramRunArgs::KernelRunArgs::RuntimeArgValues& values,
    const tt::tt_metal::CoreCoord& core,
    const GroupNormInputs& tensor_args,
    uint32_t out_tile_start_id,
    uint32_t width_tiles,
    uint32_t height_tiles_per_batch,
    uint32_t channels_per_group,
    uint32_t tile_width);

// True when any reconfig-relevant CB format is fp32, so the compute kernel must run its
// reconfig_data_format calls. When all are bf16 those calls are no-ops and the kernel skips them.
bool groupnorm_needs_fp32_reconfig(std::initializer_list<tt::DataFormat> reconfig_formats);

// The SFPU local statistics combiner is shared by Wormhole and Blackhole. Quasar does not support
// the two-pass GroupNorm path.
bool groupnorm_use_sfpu_local_combine(bool use_welford, tt::ARCH arch, bool fp32_dest_acc_en, uint32_t tile_width);

// Opt level for the compute kernel of the two interleaved factories. On Quasar that kernel is always
// groupnorm.cpp (use_welford is rejected there), and at O3 its TRISC0 code overflows the 0x6000-byte region
// (#70589). O2 fits, and on ttsim it runs within 2% of O3 where O3 fits, while Os is up to 2.1x slower.
// Other architectures keep O3.
tt::tt_metal::KernelBuildOptLevel groupnorm_compute_opt_level(tt::ARCH arch);

// Welford row_stats_normalize CB (c_1); the replay-plan footprint must use the same condition.
inline bool groupnorm_uses_row_stats_cb(
    bool use_welford, bool fp32_sfpu_normalizer, uint32_t channels_per_group, uint32_t tile_width) {
    return use_welford && !fp32_sfpu_normalizer && channels_per_group < tile_width;
}

// Welford row_affine CB: FP32 per-channel scale and beta tiles that let the row_stats normalize pack each tile
// once. It needs FP32 DEST and TILE output. A core with one tile column writes its output to one or two DRAM
// banks, which bounds normalize, so faster compute only makes those writes burstier: keep its separate stages.
// Blackhole only: the tiles are built with ROW broadcasts into FP32 DEST, which Wormhole does with MOVB2D, and
// MOVB2D cannot write a 32-bit DEST.
inline bool groupnorm_uses_row_affine_cb(
    tt::ARCH arch, bool row_stats_cb, bool untilize_output, bool fp32_dest_acc_en, uint32_t per_core_width_tiles) {
    return arch == tt::ARCH::BLACKHOLE && row_stats_cb && !untilize_output && fp32_dest_acc_en &&
           per_core_width_tiles > 1;
}

// Geometry shared by the interleaved program factories and their replay selector. Keeping these
// values together ensures the program hash prices the same per-core workload that the descriptor
// eventually constructs.
struct GroupNormInterleavedGeometry {
    bool valid = false;
    uint32_t height_tiles = 0;
    uint32_t width_tiles = 0;
    uint32_t num_virtual_cols = 0;
    uint32_t num_actual_cols = 0;
    uint32_t num_actual_rows = 0;
    uint32_t num_virtual_rows = 0;
    uint32_t num_cores = 0;
    uint32_t per_core_height_tiles_group_1 = 0;
    uint32_t per_core_height_tiles_group_2 = 0;
    uint32_t per_core_height_group_1 = 0;
    uint32_t per_core_height_group_2 = 0;
    uint32_t per_core_width = 0;
    uint32_t per_core_width_tiles = 0;
    uint32_t channels_per_group = 0;
    uint32_t channels_per_group_mod_tile_width = 0;
    uint32_t num_row_shards = 0;
    uint32_t num_cores_per_batch = 0;
    uint32_t num_col_shards = 0;
    uint32_t num_cores_per_group = 0;
    uint32_t batches_per_core_group_1 = 0;
    uint32_t batches_per_core_group_2 = 0;
    uint32_t groups_per_core = 0;
    uint32_t rows_per_batch_per_core_group_1 = 0;
    uint32_t rows_per_batch_per_core_group_2 = 0;
    uint32_t block_width_tiles = 0;
    uint32_t num_groups_per_reset = 0;
    uint32_t block_height_tiles_group_1 = 0;
    uint32_t block_height_tiles_group_2 = 0;
    uint32_t last_block_width_tiles = 0;
    bool equal_batches_per_core = true;
    uint32_t last_row_with_extra_batch = 0;
};

// width is the padded C (tile counts); logical_width is the logical C (group size).
GroupNormInterleavedGeometry derive_groupnorm_interleaved_geometry(
    uint32_t height,
    uint32_t width,
    uint32_t logical_width,
    uint32_t num_batches,
    uint32_t num_groups,
    tt::tt_metal::CoreCoord grid,
    uint32_t tile_height,
    uint32_t tile_width);

// Two-pass interleaved replay footprint; tile-reduction-only buffers are not allocated.
struct GroupNormInterleavedCbFootprint {
    std::uint64_t output = 0;
    std::uint64_t input_staging = 0;
    std::uint64_t untilize_output = 0;
    std::uint64_t epsilon = 0;
    std::uint64_t gamma = 0;
    std::uint64_t beta = 0;
    std::uint64_t input_mask = 0;
    std::uint64_t repack = 0;
    std::uint64_t x = 0;
    std::uint64_t xmm = 0;
    std::uint64_t xmm3 = 0;
    std::uint64_t partial_stats = 0;
    std::uint64_t global_stats = 0;
    std::uint64_t normalisation_stats = 0;
    std::uint64_t row_stats = 0;
    std::uint64_t row_affine = 0;
    constexpr std::uint64_t total_with_input(std::uint64_t input) const {
        return input + output + input_staging + untilize_output + epsilon + gamma + beta + input_mask + repack + x +
               xmm + xmm3 + partial_stats + global_stats + normalisation_stats + row_stats + row_affine;
    }
};

int get_max_subblock(uint32_t n, uint32_t max_subblock_w);

bool is_rectangle_grid(const std::vector<tt::tt_metal::CoreCoord>& core_coords);

// Each output rectangle follows group order, from its low to its high corner.
void split_and_form_rectangle_grids(
    std::vector<tt::tt_metal::CoreCoord>& group,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_first,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_mid,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_last);

std::pair<uint32_t, uint32_t> find_max_tile_span(uint32_t W, uint32_t group_size, uint32_t tile_width = 32);

// Groups that straddle channel cores (#40280). Each channel core takes its channels whatever the group
// edges are, as segments: a whole group, or the part of one that lies on this core. A group cut by a
// core edge is a segment on both cores; their senders swap partial sums for it.
struct GroupNormSplitSegment {
    uint32_t start;  // core-local channel
    uint32_t width;  // channels
};
inline constexpr uint32_t kGroupNormNoShare = 0xFFFFFFFFu;
struct GroupNormSplitLayout {
    // [core column][step]: the segments in the order the kernels process them. Both columns of a shared
    // group reach it at the same step (even columns: right-shared, left-shared, interior...; odd columns:
    // left-shared, right-shared, interior...; an empty segment holds step 0 when a column has nothing else
    // to put there), so no column waits for a neighbour's later work.
    std::vector<std::vector<GroupNormSplitSegment>> segments;
    std::vector<uint32_t> left_share_step;   // step of the segment shared with the left column, or kGroupNormNoShare
    std::vector<uint32_t> right_share_step;  // same, right column
    uint32_t block_width_tiles = 0;          // tiles spanned by the widest segment
};
// Pads every column to the same segment count with empty segments; TT_FATALs if a group touches more than 2 cores.
GroupNormSplitLayout make_groupnorm_split_layout(
    uint32_t num_core_cols, uint32_t channels_per_core, uint32_t group_size, uint32_t num_groups, uint32_t tile_width);

// True when a block-sharded layout has a group that crosses a channel-core edge, i.e. exactly the layouts the
// one-group-per-core checks reject: a core's channels are not whole groups, or the cores do not split num_groups.
// Shared by the sharded factory and its static CB sizing so both pick the same layout.
inline bool groupnorm_sharded_splits_groups(
    uint32_t width, uint32_t per_core_width, uint32_t num_groups, bool is_height_sharding) {
    if (is_height_sharding || num_groups == 0 || per_core_width == 0 || width < num_groups) {
        return false;
    }
    const uint32_t group_size = width / num_groups;
    const uint32_t num_cores_c = width / per_core_width;
    const bool core_edge_cuts_a_group = per_core_width % group_size != 0;
    const bool cores_do_not_split_groups_evenly =
        num_groups >= num_cores_c ? num_groups % num_cores_c != 0 : num_cores_c % num_groups != 0;
    return core_edge_cuts_a_group || cores_do_not_split_groups_evenly;
}

// Tiles the row-major path keeps resident in c_17 for one per-core group.
uint32_t groupnorm_tilized_group_tiles(uint32_t block_ht, uint32_t num_out_blocks, uint32_t block_wt);

// Memory-based num_out_blocks heuristic: next power of two, capped at 256.
// Shared by the program factories and the L1-fit estimate. The factories may then
// increase a single block to two via groupnorm_bf16_num_out_blocks for accuracy;
// the L1-fit estimate deliberately retains the conservative, unsplit CB footprint.
// `volume` is H * W * C (padded), `num_virtual_cores` is num_virtual_cols * num_virtual_rows.
uint32_t groupnorm_heuristic_num_out_blocks(uint32_t volume, uint32_t num_virtual_cores);

// The memory heuristic can leave a long BF16 mean/variance reduction in a single DEST
// accumulator. Split that case into two partials to reduce repeated BF16 truncation.
// Existing chunking is retained to avoid increasing global-reduction traffic on large tensors.
// Call only for auto-selected, non-Welford BF16 accumulation; explicit configs are unchanged.
inline uint32_t groupnorm_bf16_num_out_blocks(uint32_t memory_blocks, uint32_t block_ht, uint32_t block_wt) {
    constexpr uint32_t max_unchunked_tiles = 8;
    return memory_blocks == 1 && block_ht > 1 && static_cast<uint64_t>(block_ht) * block_wt > max_unchunked_tiles
               ? 2
               : memory_blocks;
}

// Percent of usable L1 we allow the estimate to reach; the margin covers the approximated small CBs.
inline constexpr uint64_t kGroupnormTilizedL1UsagePercent = 95;

// Flat tile budget covering the small 1-tile CBs (eps, ex/ex2 partials, etc.)
inline constexpr uint32_t kGroupnormSmallCbAllowanceTiles = 32;

// At or below this many active cores, prefer composite over fused RM.
inline constexpr uint32_t kGroupnormLegacyRmMinCoresForOnChip = 32;

// Estimates whether a legacy (non-Welford) group_norm fits in L1; if not, group_norm()
// tilizes/untilizes as separate ops. Over-estimates on purpose so "fits" is always safe.
// `tilize_in` adds the resident group; `untilize_out` adds the RM output scratch.
bool groupnorm_legacy_rm_input_fits_l1(
    uint32_t Ht,
    uint32_t W,
    uint32_t per_batch_hw,
    uint32_t num_batches,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t num_groups,
    int num_out_blocks_arg,
    uint32_t tile_width,
    uint32_t single_tile_size,
    bool has_gamma,
    bool has_beta,
    bool tilize_in,
    bool untilize_out,
    uint64_t available_l1);

// Prefer composite (host tilize + TILE GN) over fused RM for small grids or uneven batch mapping.
// num_cores = num_virtual_cols * num_virtual_rows.
bool groupnorm_legacy_rm_prefer_composite_for_perf(uint32_t num_cores, uint32_t num_virtual_rows, uint32_t num_batches);

// Which of the optional static CBs the sharded factory will emit.
struct GroupNormShardedCbFlags {
    // Selects the negative-mask CB (c_14) in place of the untilize-out copy (c_30) -- the
    // overlap trick the negative mask exists for. True whenever the factory sees either a
    // caller-supplied negative_mask or synthesize_negative_mask.
    bool with_negative_mask = false;
    bool untilize_out = false;
    bool has_gamma = false;
    bool has_beta = false;
    bool reader_repack_output = false;
    bool use_welford = false;
    bool pad_correction_active = false;
};

// Per-core byte sizes of the statically-allocated circular buffers used by the sharded
// group-norm program factory.
struct GroupNormShardedStaticCbSizes {
    uint32_t in_CB_size = 0;                // c_1  tilized input (and the c_30 untilize-out copy)
    uint32_t in2_CB_size = 0;               // c_2  scaler (and c_4 scaler-c when !welford)
    uint32_t in3_CB_size = 0;               // c_3  eps
    uint32_t in5_CB_size = 0;               // c_5  gamma
    uint32_t in6_CB_size = 0;               // c_6  beta
    uint32_t in_mask_CB_size = 0;           // c_7  input mask
    uint32_t in_negative_mask_CB_size = 0;  // c_14 negative mask
    uint32_t repack_CB_size = 0;            // c_11/c_12 repack
    uint32_t x_CB_size = 0;                 // c_13 x
    uint32_t ex_partial_CB_size = 0;        // c_8  ex_partial
    uint32_t ex_global_CB_size = 0;         // c_15 ex_global (c_9 aliases it under Welford)
    uint32_t ex2pe_CB_size = 0;             // c_17 ex2pe
    uint32_t single_tile_size = 0;          // c_10 ex_external, and c_9 ex when !welford
    uint32_t scalar_tile_size = 0;          // c_26 ones -- bf16 even on the legacy fp32 path
    uint32_t rowvalid_CB_size = 0;          // c_18, bf16, 1 tile, pad correction only
    uint32_t composed_mask_CB_size = 0;     // c_19, bf16, block_wt tiles, pad correction only
    uint32_t split_nbr_CB_size = 0;         // c_24 neighbour slots, groups that span channel cores only

    // Total per-core L1 occupied by the static CB region.
    uint32_t total(const GroupNormShardedCbFlags& flags) const;
};

GroupNormShardedStaticCbSizes compute_sharded_gn_static_cb_sizes(
    const ttnn::Tensor& input,
    tt::tt_metal::DataType im_data_format,
    std::optional<tt::tt_metal::DataType> gamma_dtype,
    std::optional<tt::tt_metal::DataType> beta_dtype,
    std::optional<tt::tt_metal::DataType> input_mask_dtype,
    std::optional<tt::tt_metal::DataType> negative_mask_dtype,
    bool use_welford,
    uint32_t num_groups);

}  // namespace ttnn::prim

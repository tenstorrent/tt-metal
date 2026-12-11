// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose.h"
#include "api/compute/welford.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// The optional fused activation is applied to the final output tile in DEST, right before it is
// packed into dfb_out (see "Write out the final output" below). The UNTILIZE_OUT branch routes the
// output through a different DFB chain (dfb_untilize_in_id), so that insertion point would not be
// the last touch of the data — fail the build rather than fuse into the wrong place.
#if defined(UNTILIZE_OUT) && defined(SFPU_OP_INIT_ACTIVATION)
#error "fused activation + UNTILIZE_OUT not wired: untilize consumes dfb_untilize_in, not dfb_out"
#endif

// Quasar's pack_tile writes to the DFB the last pack_init set up (pack_reconfig_data_format changes only the
// format), so every raw pack below names its DFB first. WH/BH pack to the DFB given to pack_tile.
ALWI void pack_select(uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    pack_init(dfb_id);
#endif
}

// Quasar needs a packer op between a reserve and its push, and an unpacker op between a wait and its pop, on
// the same DFB (TEN-4746). These stand in for one where the kernel only moves a DFB's counters (the fp32 alias
// DFBs mirror another DFB's counters, and some DFBs are only read through their alias).
ALWI void counters_only_push(uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    dummy_pack(dfb_id);
#endif
}
ALWI void counters_only_pop(uint32_t dfb_id) {
#ifdef ARCH_QUASAR
    dummy_unpack(dfb_id);
#endif
}

void kernel_main() {
    /*
     * Definitions
     * block_h: This the length of the row we wish to processes in terms of tiles
     *
     * out_block_...: This is the length of our Circular Buffer, sometimes the length of out
     *                tensors(block_h) are larger than L1 space, so we have to process chunks of
     *                this data at a time. This chunk is called an out_block.
     *
     * num_out_blocks: This is the number of chunks specified by the use, such that a CBs
     *                (length defined by out_block) fit in L1.
     *                Users should minimize the number of num_out_blocks for better perf.
     *
     * ...normal:  If num_out_blocks evenly divides block_h, then all chunks are the size normal.
     * ...last: If num_out_blocks does not divides block_h, the leftovers are put into a chunk of
     *          length last.
     *
     * This is a high level description of the stages of this kernel, tags will be added to show
     * where in the code each stage starts and ends.
     *
     * Two-pass Statistics for Group Normalization:
     * The first pass computes each group's mean and the second accumulates centered squared
     * residuals. Both passes use FP32 SFPU accumulation.
     *
     * Batch Loop:
     *   Input tiles:
     *       For each group, accumulate its mean and centered M2 across all local channels
     *       Intermediate results are stored in dst registers between tiles
     *   Statistics Aggregation:
     *       Local aggregation per core:
     *           Convert accumulated centered M2 to variance
     *           Store per-group statistics in dfb_ex_partial_id for inter-core communication
     *       Global reduction across cores:
     *           Reader kernels aggregate local statistics from all cores into dfb_ex_global_id
     *           Designated sender core produces final global mean and variance per group
     *   Normalization Factor Calculation:
     *       Add epsilon to variance: Var + eps
     *       Compute reciprocal square root: 1/sqrt(Var + eps)
     *       Store normalization factor in dfb_ex2pe_id for use in final calculation
     *   Final Normalization:
     *       Center inputs: x - μ (mean subtraction)
     *       Apply input mask to handle padding/ignored elements
     *       Scale by normalization factor: (x - μ) * (1/sqrt(Var + eps))
     *       Optional affine transform:
     *         Gamma scaling: result * γ
     *         Beta shift: result + β
     *
     * To find code sections, search for "Start LABEL" or "End LABEL" comments
     * Examples: "Start Statistics Aggregation" or "End Statistics Aggregation"
     */

#ifdef FUSE_GAMMA
    constexpr bool do_gamma = true;
#else
    constexpr bool do_gamma = false;
#endif
#ifdef FUSE_BETA
    constexpr bool do_beta = true;
#else
    constexpr bool do_beta = false;
#endif
    constexpr uint32_t num_cores_per_mcast_group = get_arg(args::num_cores_per_mcast_group);

    constexpr uint32_t num_batches = get_arg(args::batch);
    constexpr uint32_t num_groups = get_arg(args::group);

    constexpr uint32_t block_h = get_arg(args::block_h);
    constexpr uint32_t block_w = get_arg(args::block_w);

    constexpr uint32_t per_core_M = get_arg(args::per_core_M);
    constexpr uint32_t per_core_N = get_arg(args::per_core_N);
    constexpr uint32_t per_core_MN = get_arg(args::per_core_MN);

    constexpr uint32_t single_tile_size_bytes = get_arg(args::single_tile_size_bytes);
    constexpr uint32_t num_tiles_input_mask = get_arg(args::num_tiles_input_mask);
    constexpr uint32_t num_out_blocks = get_arg(args::num_out_blocks);

    // These are numbers in absolute terms, on a per group, per batch without tiling
    constexpr uint32_t num_channels_per_group = get_arg(args::num_channels_per_group);
    constexpr uint32_t tile_width = get_arg(args::tile_width);

    // dst regs
    constexpr uint32_t dst0 = 0;
    constexpr uint32_t input_dst = 0;
    constexpr uint32_t mean_dst = 1;
    // Global statistics store each group's mean followed by its variance.
    constexpr uint32_t stats_tiles_per_group = 2;

    // input dfbs
    constexpr uint32_t dfb_in0_id = dfb::in0;
    constexpr uint32_t dfb_in_id = dfb::in;
    // Welford-fp32 alias for dfb_in0 (non-TILIZE_IN path). Shares L1 memory with dfb_in0 but has
    // its own buffer configured with unpack_to_dest_mode=UnpackToDestFp32
    // dfb_in0 is in Default mode so the final-stage sub_tiles_bcast_scalar (FPU on SrcA) keeps working.
    // Boolean indicating whether the welford kernel uses the alias DFB.
#ifdef WELFORD_FP32_ALIAS
    constexpr uint32_t dfb_in0_welford_id = dfb::in0_welford;
    constexpr bool welford_fp32_alias = true;
#else
    // Without the alias, the welford intake reads the input buffer itself.
    constexpr uint32_t dfb_in0_welford_id = dfb_in0_id;
    constexpr bool welford_fp32_alias = false;
#endif
    // True when the statistics intake DFB is configured with UnpackToDestFp32.
    constexpr bool welford_unpack_fp32_active = get_arg(args::welford_unpack_fp32_active) != 0;
#ifdef SFPU_OP_INIT_ACTIVATION
    constexpr bool has_fused_activation = true;
#else
    constexpr bool has_fused_activation = false;
#endif
#ifdef FP32_SFPU_NORMALIZER
    constexpr bool fp32_sfpu_normalizer = true;
    constexpr uint32_t dfb_ex_global_fp32_id = dfb::ex_global_fp32;
    constexpr uint32_t dfb_ex2pe_fp32_id = dfb::ex2pe_fp32;
#else
    // Without the fp32 normalizer, the finalizer reads the statistics buffers themselves.
    constexpr bool fp32_sfpu_normalizer = false;
    constexpr uint32_t dfb_ex_global_fp32_id = dfb::ex_global;
    constexpr uint32_t dfb_ex2pe_fp32_id = dfb::ex2pe;
#endif
    // Input of the fused fp32 normalizer: the tilized input, or the input's unpack-to-DEST alias.
#ifdef TILIZE_IN
    constexpr uint32_t dfb_normalize_in_fp32_id = dfb_in_id;
#else
    constexpr uint32_t dfb_normalize_in_fp32_id = dfb_in0_welford_id;
#endif
    // True when a reconfig-relevant operand is fp32: the per-tile reconfig_data_format calls below
    // are then required. All-bf16 compiles them out (no-ops). See program factory.
    constexpr bool enable_fp32_reconfig = get_arg(args::enable_fp32_reconfig) != 0;
    constexpr bool sfpu_two_pass_l1_replay = get_arg(args::sfpu_two_pass_l1_replay) != 0;
    constexpr uint32_t sfpu_two_pass_reciprocal = get_arg(args::sfpu_two_pass_reciprocal);
    constexpr uint32_t dfb_eps_id = dfb::eps;
#ifdef FUSE_GAMMA
    constexpr uint32_t dfb_gamma_id = dfb::gamma;
#endif
#ifdef FUSE_BETA
    constexpr uint32_t dfb_beta_id = dfb::beta;
#endif
    constexpr uint32_t dfb_input_mask_id = dfb::input_mask;

    // interim dfbs
#ifdef READER_REPACK
    constexpr uint32_t dfb_repack_id = dfb::repack;
    constexpr uint32_t dfb_repack_out_id = dfb::repack_out;
#endif
    constexpr uint32_t dfb_x_id = dfb::x;
    constexpr uint32_t dfb_xmm_id = dfb::xmm;
    constexpr uint32_t dfb_ex_partial_id = dfb::ex_partial;
    constexpr uint32_t dfb_ex_global_id = dfb::ex_global;
    constexpr uint32_t dfb_ex2pe_id = dfb::ex2pe;
#ifdef ROW_STATS_NORMALIZE
    // Per-channel mean and 1/std rows, used when a tile can hold several groups.
    constexpr uint32_t dfb_row_stats_id = dfb::row_stats;
    constexpr bool row_stats_normalize = true;
#else
    constexpr bool row_stats_normalize = false;
#endif
    static_assert(
        row_stats_normalize == (!fp32_sfpu_normalizer && (num_channels_per_group < tile_width)),
        "ROW_STATS_NORMALIZE must match groupnorm_uses_row_stats_cb in the program factory");
#ifdef ROW_AFFINE_FP32
    // FP32 per-channel scale (1/std * gamma) tiles, then beta tiles: the row-stats normalize packs each tile once.
    constexpr uint32_t dfb_row_affine_id = dfb::row_affine;
    constexpr uint32_t row_affine_tiles = (do_beta ? 2 : 1) * per_core_N;
    constexpr bool row_affine_fp32 = true;
#else
    constexpr bool row_affine_fp32 = false;
#endif
    static_assert(!row_affine_fp32 || row_stats_normalize, "ROW_AFFINE_FP32 requires ROW_STATS_NORMALIZE");

    // interim dfbs reuse
    constexpr uint32_t dfb_reread_write_out_id = dfb::reread_write_out;

    // output dfb
    constexpr uint32_t dfb_out0_id = dfb::out0;
#ifdef UNTILIZE_OUT
    constexpr uint32_t dfb_out_id = dfb::out_rm;
#else
    constexpr uint32_t dfb_out_id = (do_gamma or do_beta) ? dfb_out0_id : dfb_reread_write_out_id;
#endif

#ifdef UNTILIZE_OUT
    constexpr int dfb_outgamma_id = dfb_in_id;
    constexpr int dfb_inbeta_id = do_gamma ? dfb_outgamma_id : dfb_reread_write_out_id;
    constexpr int dfb_outbeta_id = do_gamma ? dfb_out_id : dfb_in_id;
    constexpr int dfb_untilize_in_id = (do_gamma and not do_beta) ? dfb_outgamma_id
                                       : do_beta                  ? dfb_outbeta_id
                                                                  : dfb_reread_write_out_id;
    constexpr int dfb_untilize_out_id =
#ifdef READER_REPACK
        dfb_repack_out_id;
#else
        dfb_out0_id;
#endif
#else
    constexpr int dfb_outgamma_id = do_beta ? dfb_in_id : dfb_out0_id;
    constexpr int dfb_inbeta_id = do_gamma ? dfb_outgamma_id : dfb_reread_write_out_id;
    constexpr int dfb_outbeta_id = dfb_out0_id;
#endif

    // SrcB format left by the stage before beta (gamma, else the normalize multiply) and before the
    // final copy (beta, else the normalize multiply).
#ifdef FUSE_GAMMA
    constexpr uint32_t dfb_before_beta_srcb_id = dfb_gamma_id;
#else
    constexpr uint32_t dfb_before_beta_srcb_id = dfb_xmm_id;
#endif
#ifdef FUSE_BETA
    constexpr uint32_t dfb_before_copy_srcb_id = dfb_beta_id;
#else
    constexpr uint32_t dfb_before_copy_srcb_id = dfb_xmm_id;
#endif

#ifdef FUSE_BETA
    DataflowBuffer dfb_beta(dfb_beta_id);
#endif
    DataflowBuffer dfb_eps(dfb_eps_id);
    DataflowBuffer dfb_ex2pe(dfb_ex2pe_id);
    DataflowBuffer dfb_ex_global(dfb_ex_global_id);
    DataflowBuffer dfb_ex_partial(dfb_ex_partial_id);
#ifdef FUSE_GAMMA
    DataflowBuffer dfb_gamma(dfb_gamma_id);
#endif
    DataflowBuffer dfb_in(dfb_in_id);
    DataflowBuffer dfb_in0(dfb_in0_id);
    DataflowBuffer dfb_in0_welford(dfb_in0_welford_id);
    const DataflowBuffer dfb_normalize_in_fp32(dfb_normalize_in_fp32_id);
    DataflowBuffer dfb_ex_global_fp32(dfb_ex_global_fp32_id);
    DataflowBuffer dfb_ex2pe_fp32(dfb_ex2pe_fp32_id);
    DataflowBuffer dfb_input_mask(dfb_input_mask_id);
    DataflowBuffer dfb_out(dfb_out_id);
    DataflowBuffer dfb_x(dfb_x_id);
    DataflowBuffer dfb_xmm(dfb_xmm_id);
#ifdef ROW_STATS_NORMALIZE
    DataflowBuffer dfb_row_stats(dfb_row_stats_id);
#endif
#if defined(TILIZE_IN) && defined(READER_REPACK)
    DataflowBuffer dfb_repack(dfb_repack_id);
#endif
#ifdef UNTILIZE_OUT
    DataflowBuffer dfb_reread_write_out(dfb_reread_write_out_id);
    static_assert(
        dfb_untilize_in_id == dfb_in_id || dfb_untilize_in_id == dfb_out_id ||
        dfb_untilize_in_id == dfb_reread_write_out_id);
    auto& dfb_untilize_in = dfb_untilize_in_id == dfb_in_id    ? dfb_in
                            : dfb_untilize_in_id == dfb_out_id ? dfb_out
                                                               : dfb_reread_write_out;
    DataflowBuffer dfb_untilize_out(dfb_untilize_out_id);
#endif
#ifdef ROW_AFFINE_FP32
    DataflowBuffer dfb_row_affine(dfb_row_affine_id);
#endif

// tilize input from RM to tile layout
#ifdef TILIZE_IN
    compute_kernel_hw_startup(dfb_in0_id, dfb_in0_id, dfb_in_id);
// Tilize in0 -> in (row-major to tiled)
#ifdef READER_REPACK
    constexpr uint32_t dfb_in_rm_id = dfb_repack_id;
    compute_kernel_lib::tilize<
        per_core_N,
        dfb_in_rm_id,
        dfb_in_id,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
        dfb_repack, dfb_in, per_core_M);
#else
    constexpr uint32_t dfb_in_rm_id = dfb_in0_id;
    compute_kernel_lib::tilize<
        per_core_N,
        dfb_in_rm_id,
        dfb_in_id,
        compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
        compute_kernel_lib::tilize_config::WaitMode::NoWait,
        compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(dfb_in0, dfb_in, per_core_M);
#endif
    dfb_in.wait_front(per_core_MN);
#else
    compute_kernel_hw_startup(dfb_in0_id, dfb_in0_id, dfb_in0_id);
#endif

    constexpr uint32_t out_block_h_normal = block_h / num_out_blocks;
    uint32_t num_out_blocks_padded = num_out_blocks;
    bool extra_out_block = false;
    uint32_t out_block_h_last = out_block_h_normal;
    if constexpr (block_h % num_out_blocks != 0) {
        extra_out_block = true;
        num_out_blocks_padded++;
        out_block_h_last = (block_h % num_out_blocks);
    }

    dfb_eps.wait_front(1);
    dfb_input_mask.wait_front(num_tiles_input_mask);

#ifdef FUSE_GAMMA
    if constexpr (do_gamma) {
        dfb_gamma.wait_front(per_core_N);
    }
#endif
#ifdef FUSE_BETA
    if constexpr (do_beta) {
        dfb_beta.wait_front(per_core_N);
    }
#endif

    for (uint32_t b = 0; b < num_batches; ++b) {
        // Aim the unpacker at the welford intake DFB; the tail stage leaves SrcA on dfb_x, so this
        // repeats every batch. Only the fp32 path needs the reconfig, and it must precede the init:
        // transpose_init's LLK assert checks the unpack config registers against the operand it is given.
        if constexpr (welford_unpack_fp32_active) {
#ifdef TILIZE_IN
            reconfig_data_format_srca(dfb_in_id);
#else
            reconfig_data_format_srca(dfb_in0_welford_id);
#endif
        }
#ifdef TILIZE_IN
        transpose_init(dfb_in_id);
#else
        transpose_init(dfb_in0_welford_id);
#endif
        dfb_ex_partial.reserve_back(2);
        tile_regs_acquire();
#ifdef ARCH_QUASAR
        // The group seeding below is an SFPU-only write into this Dest section, which leaves the section
        // without a data format on Quasar (ttsim: "sfpu_dest_mode: fmt=255"). Unpack the batch's first
        // input tile into Dest first to give it one; the first-pass loop overwrites it.
#ifdef TILIZE_IN
        transpose_tile(dfb_in_id, 0, input_dst);
#else
        dfb_in0.wait_front(1);
        if constexpr (welford_fp32_alias) {
            dfb_in0_welford.wait_front(1);
        }
        transpose_tile(dfb_in0_welford_id, 0, input_dst);
#endif
#endif
        two_pass_stats_init_shifted();
        two_pass_stats_clear();
        uint32_t active_group = 0;

        // Two-pass reuses Welford's register save/restore layout to retain each
        // group's anchor and partial sums while traversal switches between groups.
        // Initialise the inactive groups with the cleared state.
        for (uint32_t g = 1; g < num_groups; ++g) {
            welford_save_state(mean_dst, g);
        }

        // First statistics traversal: accumulate sums relative to each group's first value.
        for (uint32_t mt = 0; mt < block_h; ++mt) {
            if constexpr (num_groups > 1) {
                if (mt > 0) {
                    two_pass_stats_switch_group<false /* dual_accumulator */>(mean_dst, active_group, 0);
                    active_group = 0;
                }
            }

            uint32_t min_group = 0;
            uint32_t channels_left = num_channels_per_group;

            for (uint32_t nt = 0; nt < per_core_N; ++nt) {
                const uint32_t stats_input_tile = (mt * per_core_N) + nt;
                dfb_in0.wait_front(static_cast<uint16_t>(sfpu_two_pass_l1_replay ? stats_input_tile + 1 : 1));
                if constexpr (welford_fp32_alias) {
                    dfb_in0_welford.wait_front(
                        static_cast<uint16_t>(sfpu_two_pass_l1_replay ? stats_input_tile + 1 : 1));
                }
#ifdef TILIZE_IN
                transpose_init(dfb_in_id);
                transpose_tile(dfb_in_id, 0, input_dst);
#else
                transpose_init(dfb_in0_welford_id);
                transpose_tile(dfb_in0_welford_id, sfpu_two_pass_l1_replay ? stats_input_tile : 0, input_dst);
#endif

                uint32_t group_offset = 0;
                for (uint32_t g = min_group; g < num_groups; ++g) {
                    const uint32_t cols_available = tile_width - group_offset;
                    const uint32_t cols_consumed = std::min(cols_available, channels_left);

                    if (mt == 0 && channels_left == num_channels_per_group) {
                        two_pass_stats_update_shifted_rows<
                            TwoPassAccumulation::ShiftedSum,
                            TwoPassAnchor::Initialise,
                            num_groups == 1 /* dual_accumulator */>(input_dst, group_offset, cols_consumed);
                    } else {
                        two_pass_stats_update_shifted_rows<
                            TwoPassAccumulation::ShiftedSum,
                            TwoPassAnchor::Reuse,
                            num_groups == 1 /* dual_accumulator */>(input_dst, group_offset, cols_consumed);
                    }

                    channels_left -= cols_consumed;
                    group_offset += cols_consumed;
                    if (channels_left > 0) {
                        break;
                    }

                    ++min_group;
                    if (min_group < num_groups) {
                        two_pass_stats_switch_group<false /* dual_accumulator */>(mean_dst, active_group, min_group);
                        active_group = min_group;
                    }
                    channels_left = num_channels_per_group;
                    if (group_offset == tile_width) {
                        break;
                    }
                }
                if constexpr (!sfpu_two_pass_l1_replay) {
                    if constexpr (welford_fp32_alias) {
                        // With the alias, the transpose above read in0_welford, not in0.
                        counters_only_pop(dfb_in0_id);
                    }
                    dfb_in0.pop_front(1);
                    if constexpr (welford_fp32_alias) {
                        dfb_in0_welford.pop_front(1);
                    }
                }
            }
        }

        // Convert each group's shifted sum into its mean, leaving group zero
        // resident for the centered-M2 traversal.
        two_pass_stats_finish_shifted_mean<num_groups == 1 /* dual_sum */>(sfpu_two_pass_reciprocal);
        if constexpr (num_groups > 1) {
            welford_save_state(mean_dst, active_group);
        }
        for (uint32_t g = 1; g + 1 < num_groups; ++g) {
            welford_restore_state(mean_dst, g);
            two_pass_stats_finish_shifted_mean<num_groups == 1 /* dual_sum */>(sfpu_two_pass_reciprocal);
            welford_save_state(mean_dst, g);
        }
        if constexpr (num_groups > 1) {
            welford_restore_state(mean_dst, 0);
            two_pass_stats_finish_shifted_mean<num_groups == 1 /* dual_sum */>(sfpu_two_pass_reciprocal);
        }

        // The reader streams the same local input tiles a second time.
        active_group = 0;
        for (uint32_t mt = 0; mt < block_h; ++mt) {
            if constexpr (num_groups > 1) {
                if (mt > 0) {
                    two_pass_stats_switch_group<false /* dual_accumulator */>(mean_dst, active_group, 0);
                    active_group = 0;
                }
            }
            uint32_t min_group = 0;
            uint32_t channels_left = num_channels_per_group;
            for (uint32_t nt = 0; nt < per_core_N; ++nt) {
                const uint32_t stats_input_tile = (mt * per_core_N) + nt;
                dfb_in0.wait_front(static_cast<uint16_t>(sfpu_two_pass_l1_replay ? stats_input_tile + 1 : 1));
                if constexpr (welford_fp32_alias) {
                    dfb_in0_welford.wait_front(
                        static_cast<uint16_t>(sfpu_two_pass_l1_replay ? stats_input_tile + 1 : 1));
                }
#ifdef TILIZE_IN
                transpose_init(dfb_in_id);
                transpose_tile(dfb_in_id, 0, input_dst);
#else
                transpose_init(dfb_in0_welford_id);
                transpose_tile(dfb_in0_welford_id, sfpu_two_pass_l1_replay ? stats_input_tile : 0, input_dst);
#endif
                uint32_t group_offset = 0;
                for (uint32_t g = min_group; g < num_groups; ++g) {
                    const uint32_t cols_available = tile_width - group_offset;
                    const uint32_t cols_consumed = std::min(cols_available, channels_left);
                    two_pass_stats_update_rows<num_groups == 1 /* dual_m2 */>(input_dst, group_offset, cols_consumed);
                    channels_left -= cols_consumed;
                    group_offset += cols_consumed;
                    if (channels_left > 0) {
                        break;
                    }
                    ++min_group;
                    if (min_group < num_groups) {
                        two_pass_stats_switch_group<false /* dual_accumulator */>(mean_dst, active_group, min_group);
                        active_group = min_group;
                    }
                    channels_left = num_channels_per_group;
                    if (group_offset == tile_width) {
                        break;
                    }
                }
                if constexpr (!sfpu_two_pass_l1_replay) {
                    if constexpr (welford_fp32_alias) {
                        // With the alias, the transpose above read in0_welford, not in0.
                        counters_only_pop(dfb_in0_id);
                    }
                    dfb_in0.pop_front(1);
                    if constexpr (welford_fp32_alias) {
                        dfb_in0_welford.pop_front(1);
                    }
                }
            }
        }

#ifdef WELFORD_SFPU_LOCAL_COMBINE
        two_pass_stats_finalize_and_combine_to_face<num_groups == 1 /* dual_m2 */>(
            mean_dst, active_group, sfpu_two_pass_reciprocal);
#else
        two_pass_stats_finalize_to_face<num_groups == 1 /* dual_m2 */>(
            mean_dst, active_group, sfpu_two_pass_reciprocal);
#endif
        for (uint32_t g = 0; g + 1 < num_groups; ++g) {
            welford_restore_state(mean_dst, g);
#ifdef WELFORD_SFPU_LOCAL_COMBINE
            two_pass_stats_finalize_and_combine_to_face<false /* dual_m2 */>(mean_dst, g, sfpu_two_pass_reciprocal);
#else
            two_pass_stats_finalize_to_face<false /* dual_m2 */>(mean_dst, g, sfpu_two_pass_reciprocal);
#endif
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_select(dfb_ex_partial_id);
        pack_block(mean_dst, dfb_ex_partial_id, 2);
        tile_regs_release();
        dfb_ex_partial.push_back(2);
        // End Statistics Aggregation

        // Start Normalization Factor Calculation
        // Wait for final welford values in dfb_ex_global_id
        dfb_ex_global.wait_front(2 * num_groups);
        if constexpr (fp32_sfpu_normalizer) {
            // These aliases share the populated statistic buffers but carry
            // independent FIFO state and UnpackToDestFp32 configuration.
            dfb_ex_global_fp32.reserve_back(2 * num_groups);
            counters_only_push(dfb_ex_global_fp32_id);
            dfb_ex_global_fp32.push_back(2 * num_groups);
        }
        dfb_ex2pe.reserve_back(num_groups);
        if constexpr (fp32_sfpu_normalizer) {
            dfb_ex2pe_fp32.reserve_back(num_groups);
        }
        // (Var + eps)
        // fp32: dfb_ex_global is fp32 (var), dfb_eps is bf16; the welford intake left SrcA on the fp32 input alias.
        // Reset both srcs so they match the operands read below. no-op for bf16.
        if constexpr (enable_fp32_reconfig) {
            reconfig_data_format_srca(dfb_ex_global_id);
        }
        reconfig_data_format_srcb(dfb_eps_id);
        add_init(dfb_ex_global_id, dfb_eps_id);
        pack_select(dfb_ex2pe_id);
        for (uint32_t g = 0; g < num_groups; ++g) {
            tile_regs_acquire();
            add_tiles(dfb_ex_global_id, dfb_eps_id, (g * stats_tiles_per_group) + 1, 0, dst0);

            // 1/[sqrt(Var + eps)]
            rsqrt_tile_init();
            rsqrt_tile(dst0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(dst0, dfb_ex2pe_id);
            tile_regs_release();
        }
        dfb_ex2pe.push_back(num_groups);
        if constexpr (fp32_sfpu_normalizer) {
            // The packs above went to ex2pe; its alias only mirrors the push.
            counters_only_push(dfb_ex2pe_fp32_id);
            dfb_ex2pe_fp32.push_back(num_groups);
        }
        // End Normalization Factor Calculation

        dfb_ex2pe.wait_front(num_groups);
        if constexpr (fp32_sfpu_normalizer) {
            dfb_ex_global_fp32.wait_front(2 * num_groups);
            dfb_ex2pe_fp32.wait_front(num_groups);
        }

#ifdef ROW_STATS_NORMALIZE
        {
            // Each channel gets its group's mean in row_stats tiles [0, per_core_N)
            // and its 1/std in tiles [per_core_N, 2 * per_core_N).
            for (uint32_t stat = 0; stat < 2; ++stat) {
                const uint32_t stats_dfb_id = stat == 0 ? dfb_ex_global_id : dfb_ex2pe_id;
                const uint32_t stats_tiles_per_entry = stat == 0 ? stats_tiles_per_group : 1;
                for (uint32_t g = 0; g < num_groups; ++g) {
                    const uint32_t first_ch = g * num_channels_per_group;
                    const uint32_t last_ch = first_ch + num_channels_per_group - 1;
                    for (uint32_t nt = first_ch / tile_width; nt <= last_ch / tile_width; ++nt) {
                        reconfig_data_format(dfb_input_mask_id, stats_dfb_id);
                        mul_bcast_scalar_init(dfb_input_mask_id, stats_dfb_id);
                        tile_regs_acquire();
                        mul_tiles_bcast_scalar(
                            dfb_input_mask_id,
                            stats_dfb_id,
                            (g * block_w) + nt - (first_ch / tile_width),
                            g * stats_tiles_per_entry,
                            dst0);
                        if (first_ch > nt * tile_width) {
                            // The previous group's part of this row is in dfb_x.
                            reconfig_data_format_srca(dfb_x_id);
                            if constexpr (enable_fp32_reconfig) {
                                reconfig_data_format_srcb(stats_dfb_id, dfb_x_id);
                            }
                            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(dfb_x_id);
                            dfb_x.wait_front(1);
                            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(dfb_x_id, 0, dst0);
                            dfb_x.pop_front(1);
                        }
                        tile_regs_commit();
                        // A finished row goes to row_stats; a partial one waits in dfb_x for the next group.
                        // (Two branches, not a DataflowBuffer reference: on Quasar DataflowBuffer is a
                        // template, so the reference does not build.)
                        const bool row_done = last_ch >= ((nt + 1) * tile_width) - 1;
                        const uint32_t pack_dfb_id = row_done ? dfb_row_stats_id : dfb_x_id;
                        if (row_done) {
                            dfb_row_stats.reserve_back(1);
                        } else {
                            dfb_x.reserve_back(1);
                        }
                        tile_regs_wait();
                        pack_select(pack_dfb_id);
                        pack_tile(dst0, pack_dfb_id);
                        tile_regs_release();
                        if (row_done) {
                            dfb_row_stats.push_back(1);
                        } else {
                            dfb_x.push_back(1);
                        }
                    }
                }
            }
            dfb_row_stats.wait_front(2 * per_core_N);
#ifdef ROW_AFFINE_FP32
            // row_stats may be valid in row 0 only (synthesized mask), so row 0 is broadcast to full tiles.
            pack_reconfig_data_format(dfb_row_affine_id);
            for (uint32_t nt = 0; nt < per_core_N; ++nt) {
                tile_regs_acquire();
                reconfig_data_format(dfb_row_stats_id, dfb_row_stats_id);
                unary_bcast_init<BroadcastType::ROW>(dfb_row_stats_id);
                unary_bcast<BroadcastType::ROW>(dfb_row_stats_id, per_core_N + nt, dst0);
#ifdef FUSE_GAMMA
                constexpr uint32_t gamma_dst = 1;
                reconfig_data_format(dfb_gamma_id, dfb_gamma_id);
                unary_bcast_init<BroadcastType::ROW>(dfb_gamma_id);
                unary_bcast<BroadcastType::ROW>(dfb_gamma_id, nt, gamma_dst);
                mul_binary_tile_init();
                mul_binary_tile(dst0, gamma_dst, dst0);
#endif
                tile_regs_commit();
                dfb_row_affine.reserve_back(1);
                tile_regs_wait();
                pack_tile(dst0, dfb_row_affine_id);
                tile_regs_release();
                dfb_row_affine.push_back(1);
            }
#ifdef FUSE_BETA
            reconfig_data_format(dfb_beta_id, dfb_beta_id);
            unary_bcast_init<BroadcastType::ROW>(dfb_beta_id);
            for (uint32_t nt = 0; nt < per_core_N; ++nt) {
                tile_regs_acquire();
                unary_bcast<BroadcastType::ROW>(dfb_beta_id, nt, dst0);
                tile_regs_commit();
                dfb_row_affine.reserve_back(1);
                tile_regs_wait();
                pack_tile(dst0, dfb_row_affine_id);
                tile_regs_release();
                dfb_row_affine.push_back(1);
            }
#endif
            pack_reconfig_data_format(dfb_x_id);
            dfb_row_affine.wait_front(row_affine_tiles);
#endif
        }
#endif

        // Start Final Normalization
        if constexpr (fp32_sfpu_normalizer) {
            sfpu_normalize_bcast_scalar_init();
        }
        for (uint32_t out_block_index = 0; out_block_index < num_out_blocks_padded; out_block_index++) {
            uint32_t out_block_h_actual = out_block_h_normal;
            if (extra_out_block && (out_block_index == (num_out_blocks_padded - 1))) {
                out_block_h_actual = out_block_h_last;
            }

            for (uint32_t mt = 0; mt < out_block_h_actual; ++mt) {
                // This indicates the smallest group that is yet to be processed for this block
                // As we iterate over nt, some of the groups will be completed, and we will update
                // this variable
                uint32_t min_group = 0;

                // This indicates the number of channels left to be processed for the min_group
                // As we iterate over nt, some of the channels will be completed, and we will
                // update this variable
                // It is mainly used when we move from one tile to the next, if there are channels
                // left to be processed for the min_group, we will process them in the next tile
                uint32_t channels_left = num_channels_per_group;

                // This tracks the correct index to use for the mask.
                // For each group, there are block_w number of mask tiles. As we iterate over nt,
                // we will update this variable to track the correct index to use for the mask.
                uint32_t block_w_index = 0;

                for (uint32_t nt = 0; nt < per_core_N; ++nt) {
                    dfb_in0.wait_front(1);
                    if constexpr (welford_fp32_alias) {
                        // The reader pushes dfb_in0 and dfb_in0_welford in lockstep; wait on the
                        // alias so its rd_ptr advance (via pop_front below) is synchronized with
                        // the reader's wr_ptr advance on the alias.
                        dfb_in0_welford.wait_front(1);
                    }

#ifdef ROW_AFFINE_FP32
                    {
                        // (x - mean_row) * scale + beta normalizes every group in the tile, packed once. The
                        // multiply and add move DEST into SrcA, so SrcA is FP32 to keep TF32 precision.
                        reconfig_data_format(dfb_in0_id, dfb_row_stats_id);
                        sub_bcast_rows_init(dfb_in0_id, dfb_row_stats_id);
                        tile_regs_acquire();
                        sub_tiles_bcast_rows(dfb_in0_id, dfb_row_stats_id, 0, nt, dst0);
                        reconfig_data_format(dfb_in0_id, dfb_row_affine_id, dfb_row_stats_id, dfb_row_affine_id);
                        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_row_affine_id);
                        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_row_affine_id, nt, dst0);
#ifdef FUSE_BETA
                        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb_row_affine_id);
                        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                            dfb_row_affine_id, per_core_N + nt, dst0);
#endif
#ifdef SFPU_OP_INIT_ACTIVATION
                        SFPU_OP_INIT_ACTIVATION
                        SFPU_OP_FUNC_ACTIVATION
#endif
                        tile_regs_commit();
                        dfb_out.reserve_back(1);
                        tile_regs_wait();
                        // dfb_out may be FP32 while the packer is set for dfb_x.
                        if constexpr (enable_fp32_reconfig) {
                            pack_reconfig_data_format(dfb_out_id);
                        }
                        pack_tile(dst0, dfb_out_id);
                        if constexpr (enable_fp32_reconfig) {
                            pack_reconfig_data_format(dfb_x_id);
                        }
                        tile_regs_release();
                        dfb_out.push_back(1);
                        min_group = num_groups;  // Skip the per-group loop.
                    }
#elif defined(ROW_STATS_NORMALIZE)
                    {
                        // (x - mean_row) * inv_std_row normalizes every group in the tile at once.
                        reconfig_data_format(dfb_in0_id, dfb_row_stats_id);
                        sub_bcast_rows_init(dfb_in0_id, dfb_row_stats_id);
                        tile_regs_acquire();
                        sub_tiles_bcast_rows(dfb_in0_id, dfb_row_stats_id, 0, nt, dst0);
                        tile_regs_commit();
                        dfb_xmm.reserve_back(1);
                        tile_regs_wait();
                        pack_select(dfb_xmm_id);
                        pack_tile(dst0, dfb_xmm_id);
                        tile_regs_release();
                        dfb_xmm.push_back(1);

                        reconfig_data_format_srca(dfb_in0_id, dfb_xmm_id);
                        mul_bcast_rows_init(dfb_xmm_id, dfb_row_stats_id);
                        dfb_xmm.wait_front(1);
                        tile_regs_acquire();
                        mul_tiles_bcast_rows(dfb_xmm_id, dfb_row_stats_id, 0, per_core_N + nt, dst0);
                        tile_regs_commit();
                        dfb_xmm.pop_front(1);
                        dfb_x.reserve_back(1);
                        tile_regs_wait();
                        pack_select(dfb_x_id);
                        pack_tile(dst0, dfb_x_id);
                        tile_regs_release();
                        dfb_x.push_back(1);
                        // The affine blocks below expect srcb in dfb_xmm's format.
                        reconfig_data_format_srcb(dfb_xmm_id);
                        min_group = num_groups;  // Skip the per-group loop.
                    }
#endif

                    uint32_t group_offset = 0;
                    for (uint32_t g = min_group; g < num_groups; ++g) {
                        dfb_xmm.reserve_back(1);

                        // // Now let us do the actual computation for the current group here
                        // // a/b. (x-u) * 1/[sqrt(Var + eps)]
                        if constexpr (fp32_sfpu_normalizer) {
                            constexpr uint32_t data_dst = 0;
                            constexpr uint32_t norm_mean_dst = 1;
                            constexpr uint32_t inv_std_dst = 2;
                            tile_regs_acquire();
                            // These DFBs unpack straight to Dest; on Quasar each copy needs a loan of the Dest
                            // section from MATH (no-ops elsewhere).
#ifdef TILIZE_IN
                            reconfig_data_format_srca(dfb_normalize_in_fp32_id);
                            copy_init(dfb_normalize_in_fp32_id);
                            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                            copy_tile(dfb_normalize_in_fp32_id, nt, data_dst);
                            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#else
                            reconfig_data_format_srca(dfb_normalize_in_fp32_id);
                            copy_init(dfb_normalize_in_fp32_id);
                            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                            copy_tile(dfb_normalize_in_fp32_id, 0, data_dst);
                            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#endif
                            reconfig_data_format_srca(dfb_normalize_in_fp32_id, dfb_ex_global_fp32_id);
                            copy_init(dfb_ex_global_fp32_id);
                            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                            copy_tile(dfb_ex_global_fp32_id, g * stats_tiles_per_group, norm_mean_dst);
                            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
                            reconfig_data_format_srca(dfb_ex_global_fp32_id, dfb_ex2pe_fp32_id);
                            copy_init(dfb_ex2pe_fp32_id);
                            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                            copy_tile(dfb_ex2pe_fp32_id, g, inv_std_dst);
                            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
                            sfpu_normalize_bcast_scalar(data_dst, norm_mean_dst, inv_std_dst);
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_select(dfb_xmm_id);
                            pack_tile(data_dst, dfb_xmm_id);
                            tile_regs_release();
                            dfb_xmm.push_back(1);
                            reconfig_data_format_srca(dfb_ex2pe_fp32_id, dfb_normalize_in_fp32_id);
                            copy_init(dfb_normalize_in_fp32_id);
                        } else {
                            // a. x-u: the previous group's multiply leaves SrcA on dfb_xmm.
                            // Configure both sources for the input and mean before subtracting.
                            if constexpr (enable_fp32_reconfig) {
                                reconfig_data_format_srca(dfb_in0_id);
                                reconfig_data_format_srcb(dfb_ex_global_id);
                            } else {
                                reconfig_data_format_srcb(dfb_eps_id, dfb_ex_global_id);
                            }
                            sub_bcast_scalar_init(dfb_in0_id, dfb_ex_global_id);

                            tile_regs_acquire();
                            sub_tiles_bcast_scalar(dfb_in0_id, dfb_ex_global_id, 0, g * stats_tiles_per_group, dst0);
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_select(dfb_xmm_id);
                            pack_tile(dst0, dfb_xmm_id);
                            tile_regs_release();
                            dfb_xmm.push_back(1);

                            // // b. (x - u) * 1/[sqrt(Var + eps)]
                            // Configure the next operation while PACK produces its input.
                            if constexpr (enable_fp32_reconfig) {
                                reconfig_data_format_srca(dfb_in0_id, dfb_xmm_id);
                            }
                            reconfig_data_format_srcb(dfb_ex_global_id, dfb_ex2pe_id);
                            mul_bcast_scalar_init(dfb_xmm_id, dfb_ex2pe_id);
                            dfb_xmm.wait_front(1);
                            tile_regs_acquire();
                            mul_tiles_bcast_scalar(dfb_xmm_id, dfb_ex2pe_id, 0, g, dst0);
                            tile_regs_commit();
                            dfb_xmm.pop_front(1);
                            dfb_xmm.reserve_back(1);
                            tile_regs_wait();
                            pack_select(dfb_xmm_id);
                            pack_tile(dst0, dfb_xmm_id);
                            tile_regs_release();
                            dfb_xmm.push_back(1);
                        }

                        // // c. [(x - u) * rsqrt] * mask
                        const uint32_t mask_offset = g * block_w;
                        const uint32_t mask_index = mask_offset + block_w_index;

                        // Keep configuration independent of the preceding pack's FIFO credit.
                        if constexpr (fp32_sfpu_normalizer) {
                            // Exit the UnpackToDestFp32 copy configuration before returning to
                            // the ordinary FPU mask and affine pipeline.
                            reconfig_data_format(dfb_xmm_id, dfb_input_mask_id);
                        } else {
                            reconfig_data_format_srcb(dfb_ex2pe_id, dfb_input_mask_id);
                        }
                        mul_bcast_rows_init(dfb_xmm_id, dfb_input_mask_id);
                        dfb_xmm.wait_front(1);
                        tile_regs_acquire();
                        mul_tiles_bcast_rows(dfb_xmm_id, dfb_input_mask_id, 0, mask_index, dst0);
                        dfb_xmm.pop_front(1);

                        // // d. Accumulate into dfb_x_id.
                        if (group_offset != 0) {
                            // Not the first group for this tile: add what is already in dfb_x.
                            reconfig_data_format_srca(dfb_x_id);
                            // DEST_TO_SRCB moves DEST into SrcB in SrcB's current format: the mask's, after the mask
                            // multiply. Use dfb_x's format so fp32 results are not truncated to the mask's format.
                            if constexpr (enable_fp32_reconfig) {
                                reconfig_data_format_srcb(dfb_input_mask_id, dfb_x_id);
                            }
                            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(dfb_x_id);
                            dfb_x.wait_front(1);
                            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(dfb_x_id, 0, dst0);
                            dfb_x.pop_front(1);
                        }
                        tile_regs_commit();

                        // Then we pack the result into dfb_x_id
                        dfb_x.reserve_back(1);
                        tile_regs_wait();
                        pack_select(dfb_x_id);
                        pack_tile(dst0, dfb_x_id);
                        tile_regs_release();
                        dfb_x.push_back(1);

                        // The blocks after this loop assume srcb still carries dfb_xmm's format.
                        reconfig_data_format_srcb(dfb_xmm_id);

                        const uint32_t cols_available = tile_width - group_offset;
                        const uint32_t cols_consumed = std::min(cols_available, channels_left);
                        channels_left -= cols_consumed;
                        group_offset += cols_consumed;

                        // There are still channels left to be processed for the current group
                        // This can only be done in the next tile. So we don't do any more groups
                        // for this tile.
                        if (channels_left > 0) {
                            // For the next tile, we need to use the next mask index
                            ++block_w_index;
                            break;
                        }

                        // Since we know that channels_left is 0, it also means that we have
                        // processed all the channels for the current group.
                        // We update the min_group so we never revisit this group again.
                        ++min_group;
                        channels_left = num_channels_per_group;
                        block_w_index = 0;

                        // All available columns have been used for this tile, so we don't do any
                        // more groups for this tile.
                        if (group_offset == tile_width) {
                            break;
                        }
                    }
                    if constexpr (fp32_sfpu_normalizer && welford_fp32_alias) {
                        // The SFPU normalizer read this tile through in0_welford, not in0.
                        counters_only_pop(dfb_in0_id);
                    }
                    dfb_in0.pop_front(1);
                    if constexpr (welford_fp32_alias) {
                        dfb_in0_welford.pop_front(1);
                    }

#ifdef FUSE_GAMMA
                    if constexpr (do_gamma && !row_affine_fp32) {
                        if constexpr (fp32_sfpu_normalizer) {
                            // The SFPU normalizer's copy path changes both unpacker inputs. Configure
                            // the complete operand pair at the affine boundary instead of relying on
                            // the legacy FPU path's incremental SrcA/SrcB state transitions.
                            reconfig_data_format(dfb_x_id, dfb_gamma_id);
                        } else if constexpr (enable_fp32_reconfig) {
                            reconfig_data_format_srca(dfb_x_id);
                            reconfig_data_format_srcb(dfb_xmm_id, dfb_gamma_id);
                        } else {
                            reconfig_data_format_srcb(dfb_xmm_id, dfb_gamma_id);
                        }
                        mul_bcast_rows_init(dfb_x_id, dfb_gamma_id);

                        dfb_x.wait_front(1);
                        tile_regs_acquire();
                        mul_tiles_bcast_rows(dfb_x_id, dfb_gamma_id, 0, nt, dst0);
                        tile_regs_commit();
                        dfb_x.pop_front(1);
                        if constexpr (do_beta || has_fused_activation) {
                            dfb_x.reserve_back(1);
                        } else {
                            dfb_out.reserve_back(1);
                        }
                        tile_regs_wait();
                        if constexpr (do_beta || has_fused_activation) {
                            pack_select(dfb_x_id);
                            pack_tile(dst0, dfb_x_id);
                        } else {
                            pack_select(dfb_out_id);
                            pack_tile(dst0, dfb_out_id);
                        }
                        tile_regs_release();
                        if constexpr (do_beta || has_fused_activation) {
                            dfb_x.push_back(1);
                        } else {
                            dfb_out.push_back(1);
                        }
                    }
#endif

#ifdef FUSE_BETA
                    if constexpr (do_beta && !row_affine_fp32) {
                        if constexpr (fp32_sfpu_normalizer) {
                            reconfig_data_format(dfb_x_id, dfb_beta_id);
                        } else if constexpr (enable_fp32_reconfig) {
                            reconfig_data_format_srca(dfb_x_id);
                            reconfig_data_format_srcb(dfb_before_beta_srcb_id, dfb_beta_id);
                        } else {
                            reconfig_data_format_srcb(dfb_before_beta_srcb_id, dfb_beta_id);
                        }
                        add_bcast_rows_init(dfb_x_id, dfb_beta_id);

                        dfb_x.wait_front(1);
                        tile_regs_acquire();
                        add_tiles_bcast_rows(dfb_x_id, dfb_beta_id, 0, nt, dst0);
                        tile_regs_commit();
                        dfb_x.pop_front(1);
                        if constexpr (has_fused_activation) {
                            dfb_x.reserve_back(1);
                        } else {
                            dfb_out.reserve_back(1);
                        }
                        tile_regs_wait();
                        if constexpr (has_fused_activation) {
                            pack_select(dfb_x_id);
                            pack_tile(dst0, dfb_x_id);
                        } else {
                            pack_select(dfb_out_id);
                            pack_tile(dst0, dfb_out_id);
                        }
                        tile_regs_release();
                        if constexpr (has_fused_activation) {
                            dfb_x.push_back(1);
                        } else {
                            dfb_out.push_back(1);
                        }
                    }
#endif

                    if constexpr (((!do_gamma && !do_beta) || has_fused_activation) && !row_affine_fp32) {
                        // Without affine parameters, move the normalized tile to the output DFB.
                        // A fused activation also needs the affine result back in DEST before output.
                        if constexpr (enable_fp32_reconfig) {
                            reconfig_data_format_srca(dfb_x_id);
                        }
                        reconfig_data_format_srcb(dfb_before_copy_srcb_id, dfb_x_id);
                        copy_init(dfb_x_id);

                        dfb_x.wait_front(1);
                        tile_regs_acquire();
                        // With the fp32 alias every unpack in this kernel goes to Dest, so the copy needs the loan
                        // too.
                        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
                        copy_tile(dfb_x_id, 0, dst0);
                        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
#ifdef SFPU_OP_INIT_ACTIVATION
                        // Apply the activation after affine and before the output is rounded.
                        SFPU_OP_INIT_ACTIVATION
                        SFPU_OP_FUNC_ACTIVATION
#endif
                        tile_regs_commit();
                        dfb_x.pop_front(1);
                        dfb_out.reserve_back(1);
                        tile_regs_wait();
                        pack_select(dfb_out_id);
#ifndef UNTILIZE_OUT
                        // Packer was last set for bf16 dfb_x; reconfigure to dfb_out_id (may be fp32) before pack,
                        // then restore it. This compiles out for the bf16 path.
                        if constexpr (enable_fp32_reconfig) {
                            pack_reconfig_data_format(dfb_out_id);
                        }
#endif
                        pack_tile(dst0, dfb_out_id);
#ifndef UNTILIZE_OUT
                        if constexpr (enable_fp32_reconfig) {
                            pack_reconfig_data_format(dfb_x_id);
                        }
#endif
                        tile_regs_release();
                        dfb_out.push_back(1);
                    }
                }
            }

#ifdef UNTILIZE_OUT
            // untilize - DEST capacity auto-detected
            compute_kernel_lib::untilize<
                per_core_N,
                dfb_untilize_in_id,
                dfb_untilize_out_id,
                compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                compute_kernel_lib::untilize_config::WaitMode::WaitUpfront,
                compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
                dfb_untilize_in, dfb_untilize_out, per_core_M);
#endif
        }
#ifdef ROW_AFFINE_FP32
        // The next batch's statistics intake expects SrcA on dfb_x.
        reconfig_data_format_srca(dfb_x_id);
#endif
        // End Final Normalization

        dfb_ex_global.pop_front(2 * num_groups);
        if constexpr (fp32_sfpu_normalizer) {
            // The SFPU normalizer reads 1/std through ex2pe's fp32 alias, never ex2pe itself.
            counters_only_pop(dfb_ex2pe_id);
        }
        dfb_ex2pe.pop_front(num_groups);
#ifdef ROW_STATS_NORMALIZE
        dfb_row_stats.pop_front(2 * per_core_N);
#endif
#ifdef ROW_AFFINE_FP32
        dfb_row_affine.pop_front(row_affine_tiles);
#endif
        if constexpr (fp32_sfpu_normalizer) {
            dfb_ex_global_fp32.pop_front(2 * num_groups);
            dfb_ex2pe_fp32.pop_front(num_groups);
        }
    }

    dfb_eps.pop_front(1);
    dfb_input_mask.pop_front(num_tiles_input_mask);

    // Pop all the dfb_beta_id and dfb_gamma_id if used
#ifdef FUSE_BETA
    if constexpr (do_beta) {
        dfb_beta.pop_front(per_core_N);
    }
#endif
#ifdef FUSE_GAMMA
    if constexpr (do_gamma) {
        dfb_gamma.pop_front(per_core_N);
    }
#endif
}

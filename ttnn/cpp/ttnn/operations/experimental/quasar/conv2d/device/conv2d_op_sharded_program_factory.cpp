// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 port of the non-width-sharded conv2d program factory.
//
// Scope (per CB_TAXONOMY_ANALYSIS.md / METAL2_PORT_REPORT.md):
//   - height-sharded conv
//   - block-sharded conv WITHOUT split_reader_cb_shared (the shared-overlap second-writer side-channel
//     co-fill is a hidden SPSC violation — resolution #3 — and is TT_FATAL-rejected here and deferred)
//   - 1D depthwise conv (height-sharded)
//
// Mirrors the already-ported width-sharded factory (conv2d_op_width_sharded_program_factory.cpp):
// get_cb_info() for sizing, DFBs from CBInfo, op_owned_tensors for the indices tensor,
// SemaphoreSpec/SemaphoreBinding for the act- and weights-mcast semaphores, mcast NoC rects -> named
// CTAs/RTAs, per-node X/Y NoC lookup tables -> runtime varargs.
//
// CB resolutions applied:
//   #1 OUT       -> borrowed_from = OUTPUT, compute packer is PRODUCER, the degenerate CONSUMER is bound
//                   to the DM output kernel (the writer_tiled_out / reader_writer_tiled_out kernel, which
//                   exists here unlike width-sharded).
//   #2 PARTIALS  -> self-loop DFB borrowed_from = OUTPUT when partials_cb_uses_output (in-place accumulate).
//   #3 ACT split_reader_cb_shared -> TT_FATAL-rejected (deferred); single-DM-fill ACT only.

#include <cstdint>
#include <cstdlib>  // std::getenv (Option C split-tilize test toggle)
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

#include "ttnn/operations/conv/conv2d/conv2d_op_program_factory_common.hpp"
#include "ttnn/operations/conv/conv2d/conv2d_utils.hpp"
#include "ttnn/operations/experimental/quasar/conv2d/device/conv2d_op_sharded_program_factory.hpp"
#include "ttnn/operations/conv/conv2d/device/conv2d_device_operation_types.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/sliding_window/sliding_window.hpp"
#include "ttnn/tensor/types.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/dataflow_buffer_spec.hpp>
#include <tt-metalium/workload/specification/semaphore_spec.hpp>
#include <tt-metalium/workload/specification/tensor_parameter.hpp>
#include <tt-metalium/vocabulary/node_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/operations/compute_throttle_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;
namespace m2 = tt::tt_metal;
namespace unary = ttnn::operations::unary;
using ttnn::operations::conv::conv_skip_mcast;
using ttnn::operations::conv::is_1d_depthwise_conv;
using ttnn::operations::conv::should_coalesce_1d_depthwise_conv_reads;
using ttnn::operations::conv::SkipMcast;
using ttnn::prim::access_cb_info_by_name;
using ttnn::prim::CBInfo;
using ttnn::prim::Conv2dCb;
using ttnn::prim::get_cb_info;
using ttnn::prim::get_cb_info_by_name;

// Compute kernel addressing mode divides addresses with 16
constexpr uint32_t COMPUTE_KERNEL_ADDRESS_DIVISOR = 16;

struct ActivationReuseConfig {
    uint32_t image_width_tiles = 0;
    uint32_t image_width_mod_tile = 0;
    uint32_t act_cb_num_tiles_split = 0;
    uint32_t act_cb_num_tiles_split_last = 0;
    uint32_t reuse_window_offset = 0;
    bool readers_process_full_image_widths = false;
    uint32_t tilized_cb_row_offset = 0;
    uint32_t tilized_cb_second_reader_offset = 0;
    // Configuration needed to handle cores with non-meaningful work
    uint32_t num_cores_with_non_meaningful_work = 0;
    std::set<CoreCoord> cores_with_non_meaningful_work;
    bool has_partial_core = false;
    CoreCoord partial_work_core{0, 0};
    uint32_t partial_core_reader_tiles_to_push = 0;
    uint32_t partial_core_writer_remaining_tiles_to_push_to_push = 0;
    bool single_core_processes_multiple_batches = false;
};

ActivationReuseConfig calculate_activation_reuse_params(
    uint32_t output_image_height,
    uint32_t output_image_width,
    uint32_t filter_w,
    uint32_t filter_h,
    uint32_t conv_act_c_read_bytes,
    uint32_t act_block_w_extra_align_bytes,
    uint32_t act_block_h_nsubblocks_split,
    uint32_t act_block_h_nsubblocks_split_last,
    uint32_t tilized_act_tile_size,
    uint32_t act_block_w_ntiles,
    uint32_t act_block_h_ntiles,
    uint32_t single_core_height_ntiles,
    uint32_t total_output_height_ntiles,
    uint32_t padded_total_output_height_ntiles,
    const std::vector<CBInfo>& cb_info,
    bool enable_split_reader,
    const CoreRangeSet& input_cores,
    uint32_t batch) {
    ActivationReuseConfig config;

    // Calculate compile time args needed for activation reuse feature
    config.image_width_tiles = tt::div_up(output_image_width, tt::constants::TILE_HEIGHT);
    config.image_width_mod_tile = output_image_width % tt::constants::TILE_HEIGHT;
    const uint32_t image_width_tile_leftover =
        config.image_width_mod_tile == 0 ? 0 : tt::constants::TILE_HEIGHT - config.image_width_mod_tile;

    // We rely that double buffering is turned off here
    // TODO(sjovic): avoid this assumption
    config.act_cb_num_tiles_split = get_cb_info_by_name(cb_info, Conv2dCb::ACT).num_pages;
    if (enable_split_reader) {
        config.act_cb_num_tiles_split_last = get_cb_info_by_name(cb_info, Conv2dCb::ACT_SECOND_READER).num_pages;
    }

    // Number of bytes to move the CB read pointer when passing on to the new output image row;
    // We need to skip the first kernel_w*in_channels_padded elements
    config.reuse_window_offset = filter_w * conv_act_c_read_bytes;
    // In case the output image width is not a multiple of the tile height, we need to skip the additional elements
    // we read to fill in the tile height
    if (image_width_tile_leftover) {
        config.reuse_window_offset +=
            (filter_w * filter_h * conv_act_c_read_bytes + act_block_w_extra_align_bytes) * image_width_tile_leftover;
    }

    // Precompute happy path for the feature - if each reader processes full image rows only, we can skip many if
    // conditions in the kernel. There are two cases which can affect this:
    // - shards are split in such way that one shard ends in the middle of the image width
    // - shards contain full image widths only, but split reader splits shard in the middle of the image width
    // - output image width is not a multiple of the tile height, so we need to process more than one image width at
    // once
    config.readers_process_full_image_widths = act_block_h_nsubblocks_split % config.image_width_tiles == 0 &&
                                               act_block_h_nsubblocks_split_last % config.image_width_tiles == 0 &&
                                               image_width_tile_leftover == 0;

    // Compute kernel interleaves tilizing data coming from two readers so it needs to calculate the address in the
    // tilized CB
    config.tilized_cb_row_offset = tilized_act_tile_size * act_block_w_ntiles;
    config.tilized_cb_second_reader_offset = tilized_act_tile_size * act_block_h_nsubblocks_split * act_block_w_ntiles;

    // Last cores sometime have less work to do, but we still need to push the same number of tiles
    // to avoid blocking compute kernels; Here we compute how many cores will be pushing the remaining tiles
    uint32_t total_remaining_tiles_to_push = padded_total_output_height_ntiles - total_output_height_ntiles;

    config.num_cores_with_non_meaningful_work = tt::div_up(total_remaining_tiles_to_push, single_core_height_ntiles);

    std::vector<CoreCoord> all_input_cores;
    for (const CoreRange& range : input_cores.ranges()) {
        for (const CoreCoord& core : range) {
            all_input_cores.push_back(core);
        }
    }

    // Calculate tiles for the partial core (the one core that may have less than full work)
    uint32_t partial_core_remaining_tiles = total_remaining_tiles_to_push % single_core_height_ntiles;
    config.has_partial_core = partial_core_remaining_tiles > 0;
    config.partial_core_reader_tiles_to_push = partial_core_remaining_tiles;

    if (partial_core_remaining_tiles > 0) {
        if (enable_split_reader) {
            uint32_t partial_core_act_blocks_to_push = partial_core_remaining_tiles / act_block_h_ntiles;
            config.partial_core_reader_tiles_to_push = partial_core_act_blocks_to_push * act_block_h_nsubblocks_split;
            config.partial_core_writer_remaining_tiles_to_push_to_push =
                partial_core_act_blocks_to_push * act_block_h_nsubblocks_split_last;

            uint32_t partial_core_leftover_tiles = partial_core_remaining_tiles % act_block_h_ntiles;
            if (partial_core_leftover_tiles > act_block_h_nsubblocks_split_last) {
                config.partial_core_writer_remaining_tiles_to_push_to_push += act_block_h_nsubblocks_split_last;
                config.partial_core_reader_tiles_to_push +=
                    partial_core_leftover_tiles - act_block_h_nsubblocks_split_last;
            } else {
                config.partial_core_writer_remaining_tiles_to_push_to_push += partial_core_leftover_tiles;
            }
        }
        uint32_t partial_core_idx = all_input_cores.size() - config.num_cores_with_non_meaningful_work;
        config.partial_work_core = all_input_cores[partial_core_idx];
    }

    // Put all cores with non-meaningful work to the set
    uint32_t start_idx = all_input_cores.size() - config.num_cores_with_non_meaningful_work;
    for (uint32_t i = start_idx; i < all_input_cores.size(); i++) {
        config.cores_with_non_meaningful_work.insert(all_input_cores[i]);
    }

    // If we have cores processing data from more than 1 batch, we need to trigger a check inside the kernel
    // to 'restart' the optimization and fill in the whole output image width
    // before the reuse for the new batch starts
    const uint32_t per_core_out_hw = single_core_height_ntiles * tt::constants::TILE_HEIGHT;
    const uint32_t total_batch_out_hw = output_image_height * output_image_width;
    config.single_core_processes_multiple_batches = (batch > 1) && (total_batch_out_hw % per_core_out_hw != 0);

    return config;
}

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

// ---- Metal 2.0 resource names (ProgramSpec scope) ----
// DFB accessor names surface kernel-side as dfb::<name> tokens; the ported sharded kernels reference
// these exact spellings.
const m2::DFBSpecName DFB_ACT{"act"};                              // mcast result / direct act (reader -> compute)
const m2::DFBSpecName DFB_ACT_SECOND_READER{"act_second_reader"};  // split-reader second half (writer -> compute)
const m2::DFBSpecName DFB_ACT_RM{"act_row_major"};                 // 2D reader -> compute (tilize input)
const m2::DFBSpecName DFB_ACT_TILIZED{"act_tilized"};          // compute (tilize) -> 2D reader (mcast src) / depthwise
const m2::DFBSpecName DFB_WEIGHTS{"weights"};                  // weights reader/writer -> compute
const m2::DFBSpecName DFB_BIAS{"bias"};                        // weights writer -> compute (optional)
const m2::DFBSpecName DFB_MATMUL_PARTIALS{"matmul_partials"};  // compute self-loop (borrows OUTPUT when aliased)
const m2::DFBSpecName DFB_OUT{"out"};                          // compute packer -> OUTPUT (degenerate DM consumer)
// Fresh L1 landing for the reader-indices slice (DRAM-config path only). A scratchpad, not a DFB: only the
// act reader fills and reads it, and a DM kernel cannot self-loop a DFB on Quasar.
const m2::ScratchpadSpecName SCRATCH_READER_INDICES{"reader_indices"};
const m2::DFBSpecName DFB_IN_SCALAR{"in_scalar"};              // reduce scalar srcB (unpack-tilize probe only)

const m2::TensorParamName TP_INPUT{"input"};
const m2::TensorParamName TP_OUTPUT{"output"};
const m2::TensorParamName TP_WEIGHTS{"weights"};
const m2::TensorParamName TP_BIAS{"bias"};
const m2::TensorParamName TP_READER_INDICES{"reader_indices"};

const m2::SemaphoreSpecName SEM_ACT_MCAST_SENDER{"act_mcast_sender"};
const m2::SemaphoreSpecName SEM_ACT_MCAST_RECEIVER{"act_mcast_receiver"};
const m2::SemaphoreSpecName SEM_WEIGHTS_MCAST_SENDER{"weights_mcast_sender"};
const m2::SemaphoreSpecName SEM_WEIGHTS_MCAST_RECEIVER{"weights_mcast_receiver"};

const m2::KernelSpecName KERNEL_READER{"reader"};
const m2::KernelSpecName KERNEL_WRITER_SENDER{"writer_mcast_sender"};
const m2::KernelSpecName KERNEL_WRITER_RECEIVER{"writer_mcast_receiver"};
const m2::KernelSpecName KERNEL_COMPUTE{"compute"};
const m2::KernelSpecName KERNEL_OUT_DRAIN{"out_drain"};  // Program A: credit-only OUT-drain DM kernel

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

// [#48552] Per-kernel runtime-arg population helpers, extracted from create_program_artifacts to keep its
// clang-tidy cognitive complexity under threshold. Pure code motion: each fills the per-kernel run-args map
// that the orchestration function then moves into ProgramRunArgs; no logic changes. Namespace scope here
// (ttnn::prim::qsr, with `using namespace tt::tt_metal` and `namespace m2 = tt::tt_metal` active) so all
// types resolve.
// Multicast destination rectangle. Mirrors the fix already applied to the Quasar
// matmul factories (matmul_multicore_reuse_mcast_2d_program_factory.cpp):
//   * WH/BH (2 NOCs, torus): a NOC_1 multicast runs high->low, so start/end are swapped.
//   * Quasar (single NOC, non-torus): the rectangle must be ASCENDING regardless of NOC. reader_noc /
//     writer_mcast_noc derive from preferred_noc_for_dram_*(arch), which returns NOC_1 on Quasar too,
//     so the WH/BH swap degenerates the rectangle to [max..min] and the sender blocks forever on
//     multicast acks.
//
// Observed before this fix, on the block-sharded 3x3 repro: the act-mcast rectangle reached the kernel
// as start=(1,1) end=(0,1) (end_x < start_x). Confirmed twice over -- the reader's ring buffer reported
// that rectangle (0xAD041001) and the NOC sanitizer independently flagged the same coords as
// "Tensix core range w/ virtual coords 1-1-0-1 (multicast invalid range)". DM2 then hung inside
// noc_async_write_multicast (waypoint NMLW) with the semaphore handshake already satisfied and the NOC
// drained clean on entry, which starved compute of tilized activations and produced the 0x19
// ERROR_TRISC MEM_READ_NO_RESPONSE downstream.
//
// This is the Quasar-only conv factory, so normalising unconditionally would be correct; the arch guard
// is kept so the intent stays explicit and the WH/BH branch is greppable next to the matmul version.
static std::array<uint32_t, 4> setup_mcast_args(
    tt::ARCH arch, bool is_noc_0, uint32_t start_x, uint32_t start_y, uint32_t end_x, uint32_t end_y) {
    if (arch == tt::ARCH::QUASAR) {
        return std::array<uint32_t, 4>{
            std::min(start_x, end_x), std::min(start_y, end_y), std::max(start_x, end_x), std::max(start_y, end_y)};
    }
    return is_noc_0 ? std::array<uint32_t, 4>{start_x, start_y, end_x, end_y}
                    : std::array<uint32_t, 4>{end_x, end_y, start_x, start_y};
}

static void populate_reader_runtime_args(
    m2::KernelRunArgs& reader_run_args,
    bool block_sharded,
    bool transpose_mcast,
    bool is_conv_1d_depthwise_conv,
    uint32_t in_num_cores_x,
    uint32_t in_num_cores_y,
    uint32_t num_cores_x,
    uint32_t num_cores_y,
    distributed::MeshDevice* device,
    NOC reader_noc,
    const CoreRangeSet& all_cores,
    const CoreRangeSet& input_cores,
    const CoreRangeSet& output_cores,
    const CoreCoord& top_left_core_physical) {
    if (block_sharded) {
        std::vector<uint32_t> act_mcast_noc_y;  // X table for non-transpose, Y table for transpose
        if (transpose_mcast) {
            act_mcast_noc_y.reserve(in_num_cores_y);
            for (uint32_t core_idx_y = 0; core_idx_y < in_num_cores_y; ++core_idx_y) {
                act_mcast_noc_y.push_back(device->worker_core_from_logical_core({0, core_idx_y}).y);
            }
        } else {
            act_mcast_noc_y.reserve(in_num_cores_x);
            for (uint32_t core_idx_x = 0; core_idx_x < in_num_cores_x; ++core_idx_x) {
                act_mcast_noc_y.push_back(device->worker_core_from_logical_core({core_idx_x, 0}).x);
            }
        }
        const CoreCoord out_bottom_right_core = {(std::size_t)num_cores_x - 1, (std::size_t)num_cores_y - 1};
        const CoreCoord out_bottom_right_core_physical = device->worker_core_from_logical_core(out_bottom_right_core);
        const bool reader_is_noc_0 = reader_noc == tt::tt_metal::NOC::NOC_0;

        for (const CoreRange& core_range : all_cores.ranges()) {
            for (const CoreCoord& core : core_range) {
                const bool is_receiver_core = output_cores.contains(core);
                const bool is_sender_core = input_cores.contains(core);
                std::array<uint32_t, 4> mcast;
                uint32_t act_mcast_sender_id, act_mcast_sender_noc_x;
                if (transpose_mcast) {
                    CoreCoord bottom_core = {(std::size_t)core.x, (std::size_t)num_cores_y - 1};
                    CoreCoord bottom_core_physical = device->worker_core_from_logical_core(bottom_core);
                    mcast = setup_mcast_args(
                        device->arch(),
                        reader_is_noc_0,
                        bottom_core_physical.x,
                        top_left_core_physical.y,
                        bottom_core_physical.x,
                        bottom_core_physical.y);
                    act_mcast_sender_id = core.y;
                    act_mcast_sender_noc_x = bottom_core_physical.x;
                } else {
                    CoreCoord core_physical = device->worker_core_from_logical_core(core);
                    mcast = setup_mcast_args(
                        device->arch(),
                        reader_is_noc_0,
                        top_left_core_physical.x,
                        core_physical.y,
                        out_bottom_right_core_physical.x,
                        core_physical.y);
                    act_mcast_sender_id = core.x;
                    act_mcast_sender_noc_x = core_physical.y;
                }
                m2::AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {
                        {"mcast_dest_noc_start_x", mcast[0]},
                        {"mcast_dest_noc_start_y", mcast[1]},
                        {"mcast_dest_noc_end_x", mcast[2]},
                        {"mcast_dest_noc_end_y", mcast[3]},
                        {"act_mcast_sender_id", act_mcast_sender_id},
                        {"act_mcast_sender_noc_x", act_mcast_sender_noc_x},
                        {"is_receiver_core", (uint32_t)is_receiver_core},
                        {"is_sender_core", (uint32_t)is_sender_core},
                        {"dram_config_reader_index", transpose_mcast ? core.x : core.y},
                    });
                m2::experimental::AdvancedKernelRunArgs::Varargs varargs(
                    act_mcast_noc_y.begin(), act_mcast_noc_y.end());
                reader_run_args.advanced_options.runtime_varargs.insert({core, std::move(varargs)});
            }
        }
    } else if (is_conv_1d_depthwise_conv) {
        // Depthwise reader has no runtime args.
    } else {
        // Height-sharded reader: {core_index, remaining_tiles_to_push}.  Activation reuse is deferred, so
        // remaining_tiles_to_push is always 0.
        uint32_t core_index = 0;
        for (const CoreRange& core_range : input_cores.ranges()) {
            for (const CoreCoord& core : core_range) {
                m2::AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {
                        {"core_index", core_index},
                        {"remaining_tiles_to_push", 0u},
                    });
                core_index++;
            }
        }
    }
}

// Block-sharded: a core outside the output grid's last column (transposed: last row) skips the matmul.
static bool is_skip_compute_core(const CoreCoord& core, bool transpose_mcast, const CoreRangeSet& output_cores) {
    const CoreCoord out_end = output_cores.bounding_box().end_coord;
    return transpose_mcast ? core.y > out_end.y : core.x > out_end.x;
}

static void populate_writer_sender_runtime_args(
    m2::KernelRunArgs& writer_sender_run_args,
    const CoreRangeSet& mcast_sender_cores,
    const CoreRangeSet& input_cores,
    const CoreRangeSet& output_cores,
    bool populate_skipped_work_cores,
    bool block_sharded,
    bool transpose_mcast,
    bool has_bias,
    uint32_t per_core_out_matrix_width_ntiles,
    uint32_t bias_ntiles,
    uint32_t num_cores_x,
    uint32_t num_cores_y,
    uint32_t total_active_num_cores,
    uint32_t total_num_cores,
    distributed::MeshDevice* device,
    NOC writer_mcast_noc,
    const CoreCoord& top_left_core_physical,
    const CoreCoord& top_left_core_plus_one_physical,
    const CoreCoord& bottom_right_core_physical) {
    m2::KernelRunArgs::RuntimeArgValues& writer_sender_rtas = writer_sender_run_args.runtime_arg_values;
    for (const CoreRange& core_range : mcast_sender_cores.ranges()) {
        for (const CoreCoord& core : core_range) {
            if (populate_skipped_work_cores && !output_cores.contains(core)) {
                // Pad-out path: zeros with only the bias-flag/skip slots populated.
                m2::AddRuntimeArgsForNode(
                    writer_sender_rtas,
                    core,
                    {
                        {"out_start_tile_id_w", 0u},
                        {"bias_tile_offset", 0u},
                        {"mcast_dest_noc_start_x", 0u},
                        {"mcast_dest_noc_start_y", 0u},
                        {"mcast_dest_noc_end_x", 0u},
                        {"mcast_dest_noc_end_y", 0u},
                        {"weights_mcast_num_dests", 0u},
                        {"weights_mcast_num_cores", 0u},
                        {"is_sender_core", 1u},
                        {"skip_work", 1u},
                    });
                continue;
            }
            uint32_t weight_slice_i = ((block_sharded && transpose_mcast) || !block_sharded) ? core.y : core.x;
            uint32_t out_start_tile_id_w = weight_slice_i * per_core_out_matrix_width_ntiles;
            uint32_t bias_tile_offset = out_start_tile_id_w;
            TT_FATAL(
                bias_tile_offset < bias_ntiles || !has_bias,
                "bias_tile_offset {} should be less than bias_ntiles {}",
                bias_tile_offset,
                bias_ntiles);

            if (block_sharded) {
                const bool is_sender_core = input_cores.contains(core);
                std::array<uint32_t, 4> mcast;
                if (transpose_mcast) {
                    CoreCoord right_core = {(std::size_t)num_cores_x - 1, (std::size_t)core.y};
                    CoreCoord right_core_physical = device->worker_core_from_logical_core(right_core);
                    TT_FATAL(core.x == 0, "Expected core.x to be 0 for sender in 2D mcast setup");
                    mcast = setup_mcast_args(
                        device->arch(),
                        writer_mcast_noc == tt::tt_metal::NOC::NOC_0,
                        top_left_core_plus_one_physical.x,
                        right_core_physical.y,
                        bottom_right_core_physical.x,
                        right_core_physical.y);
                    m2::AddRuntimeArgsForNode(
                        writer_sender_rtas,
                        core,
                        {
                            {"out_start_tile_id_w", out_start_tile_id_w},
                            {"bias_tile_offset", bias_tile_offset},
                            {"mcast_dest_noc_start_x", mcast[0]},
                            {"mcast_dest_noc_start_y", mcast[1]},
                            {"mcast_dest_noc_end_x", mcast[2]},
                            {"mcast_dest_noc_end_y", mcast[3]},
                            {"weights_mcast_num_dests", num_cores_x - 1},
                            {"weights_mcast_num_cores", num_cores_x - 1},
                            {"is_sender_core", (uint32_t)is_sender_core},
                            {"skip_work", 0u},
                        });
                } else {
                    CoreCoord top_core = {(std::size_t)core.x, 0};
                    CoreCoord top_core_physical = device->worker_core_from_logical_core(top_core);
                    TT_FATAL(core.y == 0, "Expected core.y to be 0 for sender in 2D mcast setup");
                    mcast = setup_mcast_args(
                        device->arch(),
                        writer_mcast_noc == tt::tt_metal::NOC::NOC_0,
                        top_core_physical.x,
                        top_left_core_plus_one_physical.y,
                        top_core_physical.x,
                        bottom_right_core_physical.y);
                    m2::AddRuntimeArgsForNode(
                        writer_sender_rtas,
                        core,
                        {
                            {"out_start_tile_id_w", out_start_tile_id_w},
                            {"bias_tile_offset", bias_tile_offset},
                            {"mcast_dest_noc_start_x", mcast[0]},
                            {"mcast_dest_noc_start_y", mcast[1]},
                            {"mcast_dest_noc_end_x", mcast[2]},
                            {"mcast_dest_noc_end_y", mcast[3]},
                            {"weights_mcast_num_dests", num_cores_y - 1},
                            {"weights_mcast_num_cores", num_cores_y - 1},
                            {"is_sender_core", (uint32_t)is_sender_core},
                            {"skip_work", 0u},
                        });
                }
            } else {
                std::array<uint32_t, 4> mcast = setup_mcast_args(
                    device->arch(),
                    writer_mcast_noc == tt::tt_metal::NOC::NOC_0,
                    top_left_core_physical.x,
                    top_left_core_physical.y,
                    bottom_right_core_physical.x,
                    bottom_right_core_physical.y);
                m2::AddRuntimeArgsForNode(
                    writer_sender_rtas,
                    core,
                    {
                        {"out_start_tile_id_w", out_start_tile_id_w},
                        {"mcast_dest_noc_start_x", mcast[0]},
                        {"mcast_dest_noc_start_y", mcast[1]},
                        {"mcast_dest_noc_end_x", mcast[2]},
                        {"mcast_dest_noc_end_y", mcast[3]},
                        {"weights_mcast_num_dests", total_active_num_cores - 1},
                        {"weights_mcast_num_cores", total_num_cores - 1},
                        // remaining_tiles_to_push is always in the 1D schema (activation reuse deferred -> 0).
                        {"remaining_tiles_to_push", 0u},
                    });
                if (has_bias) {
                    writer_sender_rtas["bias_tile_offset"][core] = bias_tile_offset;
                }
            }
        }
    }
}

static void populate_writer_receiver_runtime_args(
    m2::KernelRunArgs& writer_receiver_run_args,
    const CoreRangeSet& mcast_receiver_cores,
    const CoreRangeSet& input_cores,
    bool block_sharded,
    bool transpose_mcast,
    uint32_t num_cores_x,
    distributed::MeshDevice* device,
    const CoreCoord& top_left_core_physical) {
    m2::KernelRunArgs::RuntimeArgValues& writer_receiver_rtas = writer_receiver_run_args.runtime_arg_values;
    for (const CoreRange& core_range : mcast_receiver_cores.ranges()) {
        for (const CoreCoord& core : core_range) {
            if (block_sharded) {
                uint32_t sender_noc_x, sender_noc_y;
                if (transpose_mcast) {
                    CoreCoord right_core = {(std::size_t)num_cores_x - 1, (std::size_t)core.y};
                    CoreCoord right_core_physical = device->worker_core_from_logical_core(right_core);
                    sender_noc_x = top_left_core_physical.x;
                    sender_noc_y = right_core_physical.y;
                } else {
                    CoreCoord top_core = {(std::size_t)core.x, 0};
                    CoreCoord top_core_physical = device->worker_core_from_logical_core(top_core);
                    sender_noc_x = top_core_physical.x;
                    sender_noc_y = top_left_core_physical.y;
                }
                const bool is_sender_core = input_cores.contains(core);
                m2::AddRuntimeArgsForNode(
                    writer_receiver_rtas,
                    core,
                    {
                        {"weights_mcast_sender_noc_x", sender_noc_x},
                        {"weights_mcast_sender_noc_y", sender_noc_y},
                        {"is_sender_core", (uint32_t)is_sender_core},
                    });
            } else {
                bool is_no_op_core = !input_cores.contains(core);
                m2::AddRuntimeArgsForNode(
                    writer_receiver_rtas,
                    core,
                    {
                        {"noop", (uint32_t)is_no_op_core},
                        {"weights_mcast_sender_noc_x", top_left_core_physical.x},
                        {"weights_mcast_sender_noc_y", top_left_core_physical.y},
                        // remaining_tiles_to_push is always in the 1D receiver schema (reuse deferred -> 0).
                        {"remaining_tiles_to_push", 0u},
                    });
            }
        }
    }
}

static void populate_compute_runtime_args(
    m2::KernelRunArgs& compute_run_args,
    bool check_skip_compute,
    bool is_conv_1d_depthwise_conv,
    bool transpose_mcast,
    const CoreRangeSet& all_cores,
    const CoreRangeSet& output_cores) {
    if (check_skip_compute && !is_conv_1d_depthwise_conv) {
        for (const CoreRange& range : all_cores.ranges()) {
            for (const CoreCoord& core : range) {
                const bool skip_compute = is_skip_compute_core(core, transpose_mcast, output_cores);
                compute_run_args.runtime_arg_values["skip_compute"][core] = (uint32_t)skip_compute;
            }
        }
    }
}

ttnn::device_operation::ProgramArtifacts Conv2dShardedProgramFactory::create_program_artifacts(
    const Conv2dParams& operation_attributes, const Conv2dInputs& tensor_args, Tensor& output_tensor) {
    using namespace CMAKE_UNIQUE_NAMESPACE;  // resolve the file-local ids/helpers below
    const auto& a = tensor_args.a;
    const auto& b = tensor_args.b;
    const auto& ashape = ttnn::Shape(operation_attributes.input_tensor_shape);
    const auto& bias = tensor_args.bias;
    const auto& sliding_window_config = operation_attributes.sliding_window_config;

    ttnn::operations::sliding_window::ParallelConfig parallel_config{
        .grid = a.shard_spec().value().grid,
        .shard_scheme = a.memory_config().memory_layout(),
        .shard_orientation = a.shard_spec().value().orientation};

    std::vector<uint32_t> op_trace_metadata =
        ttnn::operations::sliding_window::generate_op_trace_metadata(sliding_window_config);
    std::vector<sliding_window::ShardBoundary> shard_boundaries =
        ttnn::operations::sliding_window::generate_shard_boundaries(sliding_window_config);

    const auto output_channels = operation_attributes.output_channels;
    const auto groups = operation_attributes.groups;
    const auto untilize_out = operation_attributes.untilize_out;
    const auto has_bias = operation_attributes.has_bias;
    const auto& fused_activation = operation_attributes.activation;
    const auto& parallelization_config = operation_attributes.parallelization_config;
    const auto& block_config = operation_attributes.block_config;
    const auto transpose_mcast = a.shard_spec().value().orientation == ShardOrientation::COL_MAJOR;
    auto& output = output_tensor;
    // Copies the config because dst_full_sync_en maybe overwritten
    auto compute_kernel_config = operation_attributes.compute_kernel_config;
    const auto enable_act_double_buffer = operation_attributes.enable_act_double_buffer;
    const auto enable_weights_double_buffer = operation_attributes.enable_weights_double_buffer;
    const auto full_inner_dim = operation_attributes.full_inner_dim;
    // enable_activation_reuse requires the split reader (deferred in this Metal 2.0 port). It is a
    // read optimization (reuse of overlapping halo rows across blocks) — the non-reuse path produces
    // the same conv result, just with more activation reads. Downgrade the request to the non-reuse
    // path instead of aborting so callers that pass activation_reuse=1 (e.g. resnet50) run correctly.
    if (operation_attributes.enable_activation_reuse) {
        log_warning(
            tt::LogOp,
            "conv2d Metal 2.0 sharded factory: enable_activation_reuse is not yet supported (it needs the "
            "split reader); falling back to the non-reuse path (correct, slightly slower).");
    }
    const auto enable_activation_reuse = false;
    const auto config_tensors_in_dram = operation_attributes.config_tensors_in_dram;
    const auto& force_split_reader = operation_attributes.force_split_reader;

    distributed::MeshDevice* device = a.device();
    TT_FATAL(a.layout() == Layout::ROW_MAJOR, "Conv activation should be in row major layout");
    TT_FATAL(a.memory_config().is_sharded(), "Conv activation must be sharded.");
    TT_FATAL(output_channels <= b.padded_shape()[3], "Invalid weight shape. Incorrect weight tensor.");
    const uint32_t act_block_h_ntiles = block_config.act_block_h_ntiles;
    const uint32_t act_block_w_ntiles = block_config.act_block_w_ntiles;
    const uint32_t weight_block_w_ntiles = parallelization_config.per_core_out_matrix_width_ntile;
    const uint32_t out_block_h_ntiles = parallelization_config.per_core_out_matrix_height_ntile;
    const bool arch_is_quasar = device->arch() == tt::ARCH::QUASAR;
    const uint32_t out_subblock_h_ntiles = block_config.out_subblock_h_ntiles;
    const uint32_t out_subblock_w_ntiles = block_config.out_subblock_w_ntiles;

    const SkipMcast skip_mcast = conv_skip_mcast(parallelization_config, a.memory_config().memory_layout());
    const bool skip_activation_mcast = skip_mcast.skip_activation_mcast;
    const bool skip_weights_mcast = skip_mcast.skip_weights_mcast;

    // The tilized activation normally takes the output format. An MX output keeps it (and the other intermediates,
    // see the retarget after get_cb_info below) in the activation's own float format: the packer only converts to
    // MX on the final pack into OUT.
    const bool mx_output = tt::tt_metal::is_mx(output.dtype());
    const tt::DataFormat tilized_act_df =
        mx_output ? (a.dtype() == DataType::FLOAT32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b)
                  : tt::tt_metal::datatype_to_dataformat_converter(output.dtype());

    const auto& packer_l1_acc = compute_kernel_config.packer_l1_acc;
    auto& dst_full_sync_en = compute_kernel_config.dst_full_sync_en;

    TT_FATAL(
        out_block_h_ntiles >= act_block_h_ntiles,
        "Output block height (in # of tiles) ({}) should be greater than or equal to activation block height (in # of "
        "tiles) ({})",
        out_block_h_ntiles,
        act_block_h_ntiles);

    // Tensor b has weights and it should be tiled layout after converting conv weights into weight matrix
    TT_FATAL(b.layout() == Layout::TILE, "Conv weights should be in tiled layout");
    TT_FATAL(b.padded_shape()[0] == 1, "Conv weight matrix shape is invalid");
    TT_FATAL(b.padded_shape()[1] == 1, "Conv weight matrix shape is invalid");
    uint32_t weight_matrix_height = b.padded_shape()[2];
    uint32_t weight_matrix_width = b.padded_shape()[3];
    uint32_t weight_matrix_width_ntiles = weight_matrix_width / tt::constants::TILE_WIDTH;

    const std::array<uint32_t, 2> shard_shape = a.shard_spec().value().shape;

    const bool block_sharded = a.memory_config().memory_layout() == TensorMemoryLayout::BLOCK_SHARDED;
    const bool height_sharded = a.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
    // Block-sharded with only one core along the act-mcast direction: the reader skips the act mcast
    // (SKIP_MCAST) and get_cb_info() overlaps ACT onto ACT_TILIZED (ACT gets 0 pages).
    const bool block_sharded_skip_act_mcast = block_sharded && skip_activation_mcast;

    // [#47797] Force full DEST sync on the block-sharded 2D-mcast path. With half-sync DEST the BH MATH
    // coprocessor overlaps and backs up at the height-block boundary (h's matmul/output DEST not drained
    // before h+1's tilize-init), deadlocking the cross-core tilize->mcast->matmul loop from the second
    // height-block on (works on WH, hangs on BH). Full sync drains DEST per op, preventing the backup.
    // (This also selects the standard tilize, since can_use_fast_tilize() requires !dst_full_sync.)
    // Numerically identical; localized perf cost on this conv only.
    // Also force it on height-sharded to route WH/BH off the racy fast_tilize path onto regular tilize_block
    // (the fixed-latency PACK nop race-guard could not mask the fast_tilize dest handshake race).
    //
    // EXPERIMENT (Quasar height-sharded): do NOT force full DEST sync here. On Quasar the height-sharded
    // conv still 0x19s (Risc IB interrupt on MATH) in the per-tile tilize datacopy<->pack DEST[0] reuse.
    // Full sync uses a single DEST section, so tile t+1's datacopy MOP collides with tile t's pack drain;
    // half sync double-buffers DEST across two sections, which can hide that reuse. Full sync was only
    // forced on height-sharded to route WH/BH off fast_tilize -- Quasar has no fast_tilize (can_use_fast
    // is already false), so the force serves no purpose on Quasar and may be causing the race. Let Quasar
    // height-sharded fall back to half sync. WH/BH and block-sharded keep full sync.
    // [#48552 EXPERIMENT] Quasar block-sharded ALSO falls back to SyncHalf (was pinned to SyncFull below).
    // SyncFull's single DEST section makes tile t+1's datacopy MOP collide with tile t's pack drain ->
    // ERROR_TRISC1 (MATH) 0x19 in conv_bmm_tilize (207 tilize blocks complete, then the matmul faults; the
    // dvalid scrub did NOT help). SyncHalf double-buffers DEST across two sections and hides that reuse -- the
    // SAME reason Quasar height-sharded was already excluded here. The SyncFull #47797 pin fixes a half-sync
    // mcast-loop deadlock that is documented BH-specific ("works on WH, hangs on BH"); Quasar may not need it.
    // RISK: if the Quasar block-sharded 2D-mcast loop also deadlocks under SyncHalf, this trades the 0x19 for a
    // hang -- if so, revert to forcing SyncFull for block_sharded on Quasar.
    // [#48552 WH EXPERIMENT] Do NOT force SyncFull on HEIGHT-sharded for WH/BH. The mainline ttnn.conv2d
    // control PASSES on these exact shapes/config with SyncHalf + fast_tilize (test_regular_conv2d_wh_control),
    // so forcing SyncFull here (which routes off fast_tilize onto the datacopy tilize_block, per the comment
    // above) is precisely what deadlocks the WH height-sharded/split path in tilize_block's per-tile MATH<->PACK
    // DEST handshake. Let height-sharded fall through to the config default (SyncHalf) -> fast_tilize, matching
    // mainline. Block-sharded keeps SyncFull (the original #47797 BH-mcast-loop reason). Quasar already excluded.
    if (block_sharded && !arch_is_quasar) {
        dst_full_sync_en = true;
    }

    // parallelization config
    CoreRangeSet input_cores = a.memory_config().shard_spec().value().grid;
    CoreRangeSet output_cores = output.memory_config().shard_spec().value().grid;
    TT_ASSERT(
        input_cores == output_cores || block_sharded,
        "For height sharded convs input and output cores must be the same");

    // Anchor the compute / kernel-placement rectangle on the INPUT shard grid's bounding box rather than a
    // (0,0)-origin grid_size rectangle.  For height-sharded, input_cores == output_cores and their bbox
    // equals (grid_size.x, grid_size.y) whenever the grid starts at (0,0) — so this is byte-identical on
    // the default grid.  On an offset grid (conv_config.core_grid placed away from (0,0), e.g. a 2-core
    // sub-grid at logical y=1) it keeps the kernels on the tensor's actual cores instead of requesting
    // non-existent logical coords (e.g. (1,1) on a 2x1 grid).
    CoreRangeSet all_cores;
    if (height_sharded) {
        all_cores = CoreRangeSet(input_cores.bounding_box());
    } else {
        all_cores = input_cores.merge(output_cores);
    }

    const uint32_t num_cores_x = parallelization_config.grid_size.x;
    const uint32_t num_cores_y = parallelization_config.grid_size.y;
    const uint32_t total_num_cores = all_cores.num_cores();

    const uint32_t per_core_out_matrix_width_ntiles = parallelization_config.per_core_out_matrix_width_ntile;
    const uint32_t per_core_out_matrix_height_ntiles = parallelization_config.per_core_out_matrix_height_ntile;

    // full_inner_dim => keep the whole reduction dim in one K-block (num_blocks_act_w = 1, no matmul-partials
    // accumulate). For height-sharded this is the Quasar fit-guarded "no-spill" path (set upstream in conv2d.cpp
    // for small-K convs whose full window fits L1); block-sharded already used it. When full_inner_dim is false we
    // slice by kernel row and spill as before.
    const bool slice_inner_dim =
        (height_sharded && !enable_activation_reuse && !full_inner_dim) || (block_sharded && !full_inner_dim);

    uint32_t conv_act_c_blocks = 1;
    uint32_t out_conv_c_blocks = 1;
    uint32_t input_channels_padded = shard_shape[1];
    if (block_sharded) {
        TT_ASSERT(input_cores.size() == 1, "Block sharded convs should have only one input core range!");
        const uint32_t in_num_cores_x = input_cores.bounding_box().end_coord.x + 1;
        const uint32_t in_num_cores_y = input_cores.bounding_box().end_coord.y + 1;

        conv_act_c_blocks =
            a.shard_spec().value().orientation == ShardOrientation::ROW_MAJOR ? in_num_cores_x : in_num_cores_y;
        out_conv_c_blocks =
            output.shard_spec().value().orientation == ShardOrientation::ROW_MAJOR ? num_cores_x : num_cores_y;
        if (transpose_mcast) {
            TT_FATAL(conv_act_c_blocks == in_num_cores_y, "Expected conv_act_c_blocks to be equal to height of grid");
            input_channels_padded = shard_shape[1] * in_num_cores_y;
        } else {
            TT_FATAL(conv_act_c_blocks == in_num_cores_x, "Expected conv_act_c_blocks to be equal to width of grid");
            input_channels_padded = shard_shape[1] * in_num_cores_x;
        }
    }

    const ttnn::Shape ashape_with_channels_padded({ashape[0], ashape[1], ashape[2], input_channels_padded});
    uint32_t conv_act_size_w = ashape_with_channels_padded[2];
    const uint32_t conv_act_size_c = ashape_with_channels_padded[3];
    const uint32_t filter_h = (uint32_t)sliding_window_config.window_hw.first;   // filter_h
    const uint32_t filter_w = (uint32_t)sliding_window_config.window_hw.second;  // filter_W
    uint32_t pad_w = (uint32_t)sliding_window_config.get_pad_w();
    const uint32_t dilation_h = (uint32_t)sliding_window_config.dilation_hw.first;
    const uint32_t dilation_w = (uint32_t)sliding_window_config.dilation_hw.second;
    const uint32_t stride_w = sliding_window_config.is_transpose ? 1 : (uint32_t)sliding_window_config.stride_hw.second;

    if (sliding_window_config.is_transpose) {
        auto input_shape = sliding_window_config.get_transposed_full_input_shape();
        conv_act_size_w = input_shape[2];
        pad_w = 0;
    }

    const bool is_conv_1d_depthwise_conv =
        is_1d_depthwise_conv(groups, ashape[3], output_channels, filter_h, ashape[1], has_bias);
    const uint32_t conv_act_c_read_bytes = conv_act_size_c * a.element_size() / conv_act_c_blocks;
    const bool coalesce_1d_depthwise_kw_reads = should_coalesce_1d_depthwise_conv_reads(
        is_conv_1d_depthwise_conv,
        a.memory_config().memory_layout(),
        input_channels_padded,
        filter_w,
        dilation_w,
        a.dtype(),
        device->arch());
    TT_FATAL(
        !coalesce_1d_depthwise_kw_reads || filter_h == 1,
        "Coalesced 1D depthwise reads require filter_h == 1, got {}",
        filter_h);

    // ---- Split reader: deferred in the Metal 2.0 sharded port (single-DM-fill ACT only) ----
    // The legacy split reader has the WRITER kernel co-read the second half of the activation block,
    // sharing the borrowed ACT_SHARDED (input shard) and READER_INDICES address-source CBs with the
    // READER kernel on the SAME node.  Under Quasar's per-node SPSC DFB invariant that is two
    // producer/consumer instances of those borrowed DFBs on one node — structurally unsupported.
    // Per resolution #3 the sanctioned fallback is single-DM-fill: the reader fills the entire ACT block
    // and the writer does weights/bias only.  We therefore force split_reader off here.  When the caller
    // explicitly forces it on we reject with a clear message (deferred optimization).
    // Only a caller-forced split reader needs rejecting, so the timing check (is_split_reader_viable) is
    // never run: its tilize-cycle table has no entries for MX output dtypes and throws on them.
    TT_FATAL(
        !(force_split_reader.value_or(false) &&
          is_split_reader_supported(a.memory_config().memory_layout(), is_conv_1d_depthwise_conv, act_block_h_ntiles)),
        "conv2d Metal 2.0 sharded factory: split reader is deferred (single-DM-fill ACT only). The legacy "
        "split reader shares the borrowed ACT_SHARDED / READER_INDICES address-source CBs between the reader "
        "and writer kernels on the same node, which violates the Quasar per-node SPSC DFB invariant. Disable "
        "force_split_reader (and enable_activation_reuse, which requires it).");
    // Force single-DM-fill: the reader fills the whole ACT block; the writer does weights/bias only.
    const bool enable_split_reader = false;
    log_debug(
        tt::LogOp,
        "force_split_reader: {}, enable_split_reader (forced single-DM-fill): {}, num_blocks_act_h: {}, "
        "per_core_out_matrix_height_ntiles: {}, act_block_h_ntiles: {}",
        force_split_reader,
        enable_split_reader,
        per_core_out_matrix_height_ntiles / block_config.act_block_h_ntiles,
        per_core_out_matrix_height_ntiles,
        block_config.act_block_h_ntiles);

    // Activation reuse depends on split reader, which is deferred above — reject it here.
    TT_FATAL(
        !enable_activation_reuse,
        "conv2d Metal 2.0 sharded factory: enable_activation_reuse is deferred (it requires the split reader, "
        "which is not supported in this port — see the split-reader note above).");

    TT_FATAL(input_channels_padded >= ashape[3], "Incorrect padding of input channels!");
    if (is_conv_1d_depthwise_conv && height_sharded) {
        const uint32_t expected_act_block_w_ntiles =
            tt::round_up(
                input_channels_padded * (coalesce_1d_depthwise_kw_reads ? filter_w : 1), tt::constants::TILE_WIDTH) /
            tt::constants::TILE_WIDTH;
        TT_FATAL(
            act_block_w_ntiles == expected_act_block_w_ntiles,
            "1D depthwise activation block width mismatch. Got {} tiles, expected {} tiles",
            act_block_w_ntiles,
            expected_act_block_w_ntiles);
    }
    // check is for 16-byte alignment
    TT_FATAL(
        // Since fp16 is smalleset data format used for halo output, 8 input_channels is enough for 16 byte alignment
        input_channels_padded % 8 == 0,
        "Expected input channels to be padded for 16 byte alignment in L1 ({} % 16 != 0)",
        input_channels_padded);

    const uint32_t act_matrix_height_ntiles = out_block_h_ntiles * parallelization_config.num_cores_nhw;
    const uint32_t act_matrix_height = act_matrix_height_ntiles * tt::constants::TILE_HEIGHT;

    if (has_bias) {
        if (is_conv_1d_depthwise_conv) {
            TT_THROW("Bias is not supported for depthwise conv1d");
        }
        // Tensor bias is of shape {output_channels}
        TT_FATAL(bias.has_value(), "Bias tensor must be provided when has_bias is true");
        TT_FATAL(bias.value().is_allocated(), "Bias tensor buffer must not be null");
        auto bias_shape_without_padding = bias.value().logical_shape();
        TT_FATAL(bias_shape_without_padding[0] == 1, "Bias should have batch == 1");
    }

    // Tile size divisibility checks
    TT_FATAL(
        weight_matrix_height % tt::constants::TILE_HEIGHT == 0, "Height of weight matrix needs to be divisible by 32");
    TT_FATAL(
        weight_matrix_width % tt::constants::TILE_WIDTH == 0, "Width of weight matrix needs to be divisible by 32");

    // Device compatibility checks
    TT_FATAL(
        a.storage_type() == StorageType::DEVICE && b.storage_type() == StorageType::DEVICE,
        "Operands to large matmul need to be on device!");
    TT_FATAL(a.device() == b.device(), "Operands to conv need to be on the same device!");
    TT_FATAL(a.is_allocated() && b.is_allocated(), "Operands to conv need to be allocated in buffers on device!");
    if (has_bias) {
        TT_FATAL(bias.value().storage_type() == StorageType::DEVICE, "Bias should be on device");
        TT_FATAL(bias.value().device() == a.device(), "Bias should be on the same device as act tensor");
    }

    TT_FATAL(
        act_matrix_height_ntiles % act_block_h_ntiles == 0,
        "act_matrix_height_ntiles {} should be divisible by act_block_h_ntiles {}",
        act_matrix_height_ntiles,
        act_block_h_ntiles);
    TT_FATAL(
        weight_matrix_width_ntiles % weight_block_w_ntiles == 0,
        "weight_matrix_width_ntiles {} should be divisible by weight_block_w_ntiles {}",
        weight_matrix_width_ntiles,
        weight_block_w_ntiles);
    TT_FATAL(
        act_matrix_height_ntiles % out_block_h_ntiles == 0,
        "act_matrix_height_ntiles {} should be divisible by out_block_h_ntiles {}",
        act_matrix_height_ntiles,
        out_block_h_ntiles);

    const uint32_t num_blocks_act_h = act_matrix_height_ntiles / act_block_h_ntiles;
    const uint32_t num_blocks_act_w = is_conv_1d_depthwise_conv
                                          ? (coalesce_1d_depthwise_kw_reads ? 1 : filter_h * filter_w)
                                          : (slice_inner_dim ? filter_h : 1);
    const uint32_t num_blocks_weight_w = weight_matrix_width_ntiles / weight_block_w_ntiles;
    // A height-sharded conv that does not slice by kernel row has the reader gather the whole window per output
    // stick, so the ACT block must be at least that wide. A narrower block overruns the ACT buffer and leaves the
    // compute kernel waiting for tiles the reader never pushes.
    TT_FATAL(
        !height_sharded || slice_inner_dim || enable_activation_reuse || is_conv_1d_depthwise_conv ||
            act_block_w_ntiles * tt::constants::TILE_WIDTH >= input_channels_padded * filter_h * filter_w,
        "conv2d (Quasar copy): full_inner_dim on a height-sharded conv needs act_block_w to cover the whole window "
        "({} x {} x {} channels) but it is {} tiles",
        filter_h,
        filter_w,
        input_channels_padded,
        act_block_w_ntiles);

    // act block info
    uint32_t act_block_h_datums = act_matrix_height / num_blocks_act_h;

    uint32_t act_block_h_nsubblocks_split = block_config.act_block_h_ntiles;
    uint32_t act_block_h_nsubblocks_split_last = 0;
    if (enable_split_reader) {
        act_block_h_nsubblocks_split_last = block_config.act_block_h_ntiles / 2;
        act_block_h_nsubblocks_split = block_config.act_block_h_ntiles - act_block_h_nsubblocks_split_last;
    }
    uint32_t act_block_h_datums_split = act_block_h_nsubblocks_split * tt::constants::TILE_HEIGHT;

    uint32_t act_block_num_tiles_split = act_block_h_nsubblocks_split * act_block_w_ntiles;
    uint32_t act_block_num_tiles_split_last = act_block_h_nsubblocks_split_last * act_block_w_ntiles;

    // weight block info
    uint32_t weight_block_w_datums = weight_matrix_width / num_blocks_weight_w;
    TT_FATAL(
        weight_block_w_ntiles % out_subblock_w_ntiles == 0,
        "weight_block_w_ntiles {} should be divisible by weight_block_w_ntiles {}",
        weight_block_w_ntiles,
        out_subblock_w_ntiles);
    uint32_t weight_num_subblocks = weight_block_w_ntiles / out_subblock_w_ntiles;
    uint32_t weight_block_h_ntiles = is_conv_1d_depthwise_conv
                                         ? act_block_h_ntiles * (coalesce_1d_depthwise_kw_reads ? filter_w : 1)
                                         : act_block_w_ntiles;
    uint32_t weight_block_num_tiles = weight_block_w_ntiles * weight_block_h_ntiles;

    // writer of conv op partially removes padding on the width
    // it removes the padding done for block width but it doesn't remove padding done for tiled width
    uint32_t output_channels_padded_to_tile_width = tt::round_up(output_channels, tt::constants::TILE_WIDTH);
    TT_FATAL(
        output_channels_padded_to_tile_width <= weight_matrix_width,
        "output_channels_padded_to_tile_width {} should be less than or equal to weight_matrix_width {}",
        output_channels_padded_to_tile_width,
        weight_matrix_width);
    uint32_t last_block_width_datums = (output_channels_padded_to_tile_width % weight_block_w_datums == 0)
                                           ? weight_block_w_datums
                                           : (output_channels_padded_to_tile_width % weight_block_w_datums);
    TT_FATAL(
        last_block_width_datums % tt::constants::TILE_WIDTH == 0,
        "last_block_width_datums {} should be divisible by TILE_WIDTH",
        last_block_width_datums);

    TT_FATAL(output.is_sharded(), "Output buffer must be sharded!");

    // out
    uint32_t out_subblock_num_tiles = out_subblock_h_ntiles * out_subblock_w_ntiles;
    TT_FATAL(out_subblock_num_tiles <= 8, "Need to ensure that matmul partials fit in dst");

    TT_FATAL(
        act_block_h_ntiles % out_subblock_h_ntiles == 0,
        "act_block_h_ntiles {} should be divisible by out_subblock_h_ntiles {}",
        act_block_h_ntiles,
        out_subblock_h_ntiles);

    const uint32_t act_num_subblocks = act_block_h_ntiles / out_subblock_h_ntiles;
    const uint32_t act_block_num_tiles = act_block_h_ntiles * act_block_w_ntiles;
    const uint32_t act_subblock_h_ntiles = out_subblock_h_ntiles;
    const uint32_t act_subblock_num_tiles = act_subblock_h_ntiles * act_block_w_ntiles;

    const uint32_t in0_num_blocks_w = conv_act_c_blocks * num_blocks_act_w;

    // bias
    uint32_t bias_ntiles = 0;
    if (has_bias) {
        bias_ntiles =
            bias.value().padded_shape()[3] / tt::constants::TILE_WIDTH;  // TODO: support non tile multiple sizes
    }

    const uint32_t window_outer = num_blocks_act_w;
    const uint32_t window_inner = block_sharded ? filter_h : filter_h * filter_w / num_blocks_act_w;
    log_debug(tt::LogOp, "window_outer: {}, window_inner: {}", window_outer, window_inner);

    TT_FATAL(
        weight_matrix_width_ntiles % per_core_out_matrix_width_ntiles == 0,
        "weight_matrix_width_ntiles {} should be divisible by per_core_out_matrix_width_ntiles {}",
        weight_matrix_width_ntiles,
        per_core_out_matrix_width_ntiles);
    TT_FATAL(
        per_core_out_matrix_width_ntiles % weight_block_w_ntiles == 0,
        "per_core_out_matrix_width_ntiles {} should be divisible by weight_block_w_ntiles {}",
        per_core_out_matrix_width_ntiles,
        weight_block_w_ntiles);
    uint32_t num_blocks_weight_w_per_core = per_core_out_matrix_width_ntiles / weight_block_w_ntiles;
    if (height_sharded) {
        TT_FATAL(
            num_blocks_weight_w_per_core == num_blocks_weight_w,
            "num_blocks_weight_w_per_core {} should be equal to num_blocks_weight_w {}",
            num_blocks_weight_w_per_core,
            num_blocks_weight_w);
    }
    uint32_t num_weight_slices_width = weight_matrix_width_ntiles / per_core_out_matrix_width_ntiles;
    uint32_t total_num_cores_per_weight_slice = 0;
    if (block_sharded) {
        if (transpose_mcast) {
            TT_FATAL(
                num_cores_y % num_weight_slices_width == 0,
                "num_cores_y {} should be divisible by num_weight_slices_width {}",
                num_cores_y,
                num_weight_slices_width);
            uint32_t num_cores_y_per_weight_slice_width = num_cores_y / num_weight_slices_width;
            total_num_cores_per_weight_slice = num_cores_y_per_weight_slice_width * num_cores_x;
        } else {
            TT_FATAL(
                num_cores_x % num_weight_slices_width == 0,
                "num_cores_x {} should be divisible by num_weight_slices_width {}",
                num_cores_x,
                num_weight_slices_width);
            uint32_t num_cores_x_per_weight_slice_width = num_cores_x / num_weight_slices_width;
            total_num_cores_per_weight_slice = num_cores_x_per_weight_slice_width * num_cores_y;
        }
        TT_FATAL(
            total_num_cores_per_weight_slice * per_core_out_matrix_height_ntiles == act_matrix_height_ntiles,
            "total_num_cores_per_weight_slice {} * per_core_out_matrix_height_ntiles {} should be equal to "
            "act_matrix_height_ntiles {}",
            total_num_cores_per_weight_slice,
            per_core_out_matrix_height_ntiles,
            act_matrix_height_ntiles);
    } else {
        TT_FATAL(
            num_cores_y % num_weight_slices_width == 0,
            "num_cores_y {} should be divisible by num_weight_slices_width {}",
            num_cores_y,
            num_weight_slices_width);
        uint32_t num_cores_y_per_weight_slice_width = num_cores_y / num_weight_slices_width;
        total_num_cores_per_weight_slice = num_cores_y_per_weight_slice_width * num_cores_x;
        TT_FATAL(
            total_num_cores * per_core_out_matrix_height_ntiles >= act_matrix_height_ntiles,
            "total_num_cores {} * per_core_out_matrix_height_ntiles {} should be greater than or equal to "
            "act_matrix_height_ntiles {}",
            total_num_cores,
            per_core_out_matrix_height_ntiles,
            act_matrix_height_ntiles);
    }
    TT_FATAL(
        per_core_out_matrix_height_ntiles % act_block_h_ntiles == 0,
        "per_core_out_matrix_height_ntiles {} should be divisible by act_block_h_ntiles {}",
        per_core_out_matrix_height_ntiles,
        act_block_h_ntiles);
    uint32_t num_blocks_act_h_per_core = per_core_out_matrix_height_ntiles / act_block_h_ntiles;

    // 1D depthwise multi-height-block accumulation needs a DEDICATED read-back scratch. out_cb (the
    // persistent borrowed sharded output) cannot double as the dest-reuse scratch when there is more
    // than one height block: earlier blocks' finished tiles are never popped, so block N's read-back
    // would consume block N-1's output. Mirrors the shared cb_info's depthwise_dest_reuse_scratch
    // gate (conv2d_op_program_factory_common.cpp) and upstream conv2d_op_sharded_program_factory.cpp,
    // and matches the compute kernel's use_partials_scratch CTA (issue #51270, items 4/5). Single
    // height block keeps the in-place accumulate on out_cb.
    const bool depthwise_uses_partials_scratch =
        is_conv_1d_depthwise_conv && !coalesce_1d_depthwise_kw_reads && num_blocks_act_h_per_core > 1;

    // OPTION B — PROGRAM A (tilize-only, standalone). When TT_METAL_QSR_CONV_SPLIT_PROGRAM is set, this conv
    // op runs ONLY the gather+tilize half in a fresh tilize-oriented Metal program (conv_tilize_only_metal2.cpp)
    // and OUTPUTS the tilized activations — no matmul, no weights reader, no output writer. This isolates the
    // tilize into its own program (its own tilize-oriented compute_kernel_hw_startup, no preceding matmul) to
    // confirm the Quasar 0x19 (stale MATH DEST-dvalid left by the matmul rejecting the tilize datacopy) clears.
    // Program B (the matmul over these tilized activations) is chained separately at the host level in a later
    // increment. Same eligibility as Option C: the resnet stem / 1x1 height-sharded single-K-block shape.
    // OPTION B — UNPACK-TILIZE PROBE (TT_METAL_QSR_CONV_UNPACK_TILIZE). Runs the conv's gathered activation
    // through the MAXPOOL-style unpack-tilize path (unpack_tilizeA_B_block + reduce) instead of tilize_block,
    // to localize the intrinsic Quasar 0x19 to tilize_block vs unpack-tilize. Shares ALL the standalone
    // Program-A plumbing below (folded into split_program_tilize_only); differs only in the compute kernel,
    // an extra reduce-scalar (srcB) DFB, and REDUCE_OP/REDUCE_DIM compute defines.
    const bool split_program_unpack_tilize = (std::getenv("TT_METAL_QSR_CONV_UNPACK_TILIZE") != nullptr) &&
                                             height_sharded && full_inner_dim && !is_conv_1d_depthwise_conv &&
                                             !enable_split_reader && !enable_activation_reuse &&
                                             (in0_num_blocks_w == 1) && (num_blocks_weight_w_per_core == 1);

    // "Standalone Program A" plumbing flag — TRUE for BOTH the tilize-only kernel (TT_METAL_QSR_CONV_SPLIT_PROGRAM)
    // AND the unpack-tilize probe (above): reader gather + tilize into a PLAIN ACT_TILIZED, no matmul / weights /
    // writer, borrowed OUT kept only to satisfy TP_OUTPUT. They differ only where split_program_unpack_tilize is
    // consulted (compute kernel selection, scalar DFB, compute defines, compute bindings).
    // [#48552 Stage2] block_sharded also eligible for the tilize-only Program A (split path). Must stay aligned
    // with conv2d.cpp's split_program_active gate and the device op's output spec, or Program A tilizes but
    // Program B never runs (RBFAIL). A height-sharded 1x1 conv without full_inner_dim also has one K-block, so
    // full_inner_dim is checked directly rather than through in0_num_blocks_w.
    const bool split_program_tilize_only =
        ((std::getenv("TT_METAL_QSR_CONV_SPLIT_PROGRAM") != nullptr) || split_program_unpack_tilize) &&
        ((height_sharded && full_inner_dim) || block_sharded) && !is_conv_1d_depthwise_conv && !enable_split_reader &&
        !enable_activation_reuse && (in0_num_blocks_w == 1) && (num_blocks_weight_w_per_core == 1);

    // Program A (tilize-only) EXPERIMENT: the pure tilize (conv_tilize_only_metal2.cpp) faults with ERROR_TRISC1
    // 0x19 mid-stream (after several 4-wide blocks tilize cleanly, config identical to the PASSING standalone
    // tilize), which matches the residual Quasar tilize DEST-bank-release LLK issue in HALF sync (syncfull=0 —
    // the Quasar height-sharded default here). Force FULL DEST sync for the split tilize path: full sync
    // collapses DEST to one section, eliminating the per-tile half-sync bank rotation whose release appears to
    // stop freeing banks. This was never actually run on the conv (the earlier "half sync" try just re-set the
    // default). If it clears the 0x19, full sync is the workaround; if not, this is a clean LLK escalation.
    // The old FULL-sync force for the split datacopy tilize path is REMOVED. It was a workaround from before the
    // per-tile FPU dest-dvalid clear (tilize.h datacopy loop) fixed the half-sync bank-rotation leak / 0x19.
    // Empirically SyncFull datacopy HANGS early (dprint_tr13: block 6) while SyncHalf datacopy runs cleanly (the
    // real stem ran TZBLK=89, no 0x19 — dprint_s1). So keep the SyncHalf (dst_full_sync default) for the split
    // tilize-only datacopy path too, matching the fused conv.
    // SyncFull for the UTD tilize — TRIED, REVERTED (dprint_tr12): under the semaphore scheme SyncFull stalled
    // EARLIER than SyncHalf (both cores stuck at 6/2 blocks vs SyncHalf's core0=32). Single-bank serialization is
    // not the fix, and it rules out the SyncHalf bank-FLIP as the cause (SyncFull has no flip yet stalls sooner).
    // The residual stall is at the UNPACR_TILIZE->DEST fill / semaphore boundary itself, not the double-buffer.
    // Left as SyncHalf (semaphore scheme; core0 completes all 32, core1 stalls -> LLK-level DEST-fill issue).

    // OPTION B — Program A must produce the FULL im2col contraction dim K, not just one act_block_w K-sub-block.
    // On Quasar force_conv_no_spill is off, so full_inner_dim does NOT bump act_block_w to the full K; here
    // act_block_w_ntiles = in_ch*kw/32 (ONE window row) while the true matmul K = in_ch*kh*kw/32 = the prepared
    // weights' K-height (b_shape[-2]) = act_block_w_ntiles * filter_h. The fused conv contracts the extra
    // filter_h window-rows via a window-accumulation loop; the split's single tilize must instead tilize ALL
    // filter_h K-sub-blocks into a contiguous [M, full_K] activation so Program B's plain matmul matches the
    // [full_K, N] weights. The reader already gathers the full window (ACTFILL nt = full_K tiles per tile-row);
    // we just tilize all of it. (RISK: the reader's gathered K-ordering — window-position x channel — must match
    // the weights' [r][s][c] flattening; if not, PCC needs a weight reorder. Verified by the e2e PCC test.)
    // FULL im2col contraction dim (K), in tiles. Use the PREPARED weights' K-height (= in_ch_padded*kh*kw),
    // which is the intrinsic K and is arch-independent. The old `act_block_w_ntiles * filter_h` was WRONG on
    // WH/BH: there conv2d.cpp's no-spill path collapses the whole K into act_block_w (act_block_w == full_K,
    // num_blocks_act_w == 1), so `* filter_h` double-counts by filter_h (e.g. stem: 16*4=64 vs true 16), which
    // over-sized OUT/the output tensor 4x AND drove num_blocks 4x too high -> tilize starved after full_K/act_bw
    // blocks (WH hang at block 4). On Quasar act_block_w stays one window-row so both formulas coincide.
    const uint32_t full_k_ntiles = weight_matrix_height / tt::constants::TILE_HEIGHT;

    TT_FATAL(
        act_matrix_height_ntiles % per_core_out_matrix_height_ntiles == 0,
        "Activation matrix height in tiles ({}) must be divisible by per-core output matrix height in tiles ({})",
        act_matrix_height_ntiles,
        per_core_out_matrix_height_ntiles);
    uint32_t total_noop_cores = total_num_cores_per_weight_slice - parallelization_config.num_cores_nhw;
    uint32_t total_active_num_cores = parallelization_config.num_cores_nhw * num_weight_slices_width;
    TT_FATAL(!block_sharded || total_noop_cores == 0, "All cores should be active for block sharded convs");

    if (has_bias) {
        TT_FATAL(
            bias_ntiles == weight_matrix_width_ntiles,
            "Bias tiles ({}) must equal weight matrix width in tiles ({})",
            bias_ntiles,
            weight_matrix_width_ntiles);
    }
    uint32_t bias_ntiles_per_core = bias_ntiles / num_weight_slices_width;

    const uint32_t act_block_w_logical_scalars =
        is_conv_1d_depthwise_conv
            ? shard_shape[1] * (coalesce_1d_depthwise_kw_reads ? filter_w : 1)
            : (!slice_inner_dim ? shard_shape[1] * filter_h * filter_w : shard_shape[1] * filter_w);
    uint32_t act_block_w_extra_align_bytes =
        (tt::round_up(act_block_w_logical_scalars, tt::constants::TILE_WIDTH) - act_block_w_logical_scalars) *
        a.element_size();
    const uint32_t act_block_w_extra_align_scalars = act_block_w_extra_align_bytes / a.element_size();
    // The reader fills only the logical part of each act row, so zero the CB once up front whenever the row is
    // padded to the tile width. Stale L1 in the pad meets zero weights in the matmul, but 0 * NaN is NaN.
    const bool needs_act_block_zero_out = act_block_w_extra_align_scalars != 0;

    const uint32_t tilized_act_tile_size = tt::tile_size(tilized_act_df);

    const bool packer_l1_acc_en = ttnn::prim::determine_packer_l1_acc(packer_l1_acc, has_bias, in0_num_blocks_w);
    const uint32_t batch = sliding_window_config.get_output_shape()[0];
    const uint32_t output_image_width = sliding_window_config.get_output_shape()[2];
    const uint32_t output_image_height = sliding_window_config.get_output_shape()[1];
    const uint32_t total_output_height_ntiles =
        (batch * output_image_height * output_image_width) / tt::constants::TILE_HEIGHT;

    Conv2dConfig conv_config = Conv2dConfig{
        .weights_dtype = b.dtype(),
        .config_tensors_in_dram = config_tensors_in_dram,
        .shard_layout = a.memory_config().memory_layout(),
        .output_layout = (untilize_out ? Layout::ROW_MAJOR : Layout::TILE),
        .enable_act_double_buffer = enable_act_double_buffer,
        .enable_weights_double_buffer = enable_weights_double_buffer,
        .enable_activation_reuse = enable_activation_reuse,
        // This factory forces single-DM-fill (enable_split_reader = false below): the reader fills the
        // WHOLE ACT block into the ACT CB alone. get_cb_info() independently decides split-reader via
        // is_split_reader_viable() when force_split_reader is nullopt, and would then size ACT for the
        // split layout (half-blocks + a separate ACT_SECOND_READER CB) — inconsistent with the reader,
        // which deadlocks the act producer/consumer. Force it off here so the CB sizing matches.
        .force_split_reader = false};

    // ---- Determine split_reader_cb_shared up front so we can reject it (resolution #3) ----
    // get_cb_info needs the indices page size first; compute the shared-overlap flag after CB info.

    // ---- Allocate the op-owned conv_reader_indices tensor ----
    // This intermediate config tensor must outlive the cached program; it is parked on
    // ProgramArtifacts::op_owned_tensors.  move_config_tensor_to_device() picks the correct
    // (HEIGHT_SHARDED/L1_SMALL, BLOCK_SHARDED-replicated, or INTERLEAVED/DRAM) layout per shard scheme;
    // we then release_mesh_tensor() the moved device Tensor to hand back a SOLE-OWNER MeshTensor
    // (#44565) without the ~Tensor force-deallocate hazard the legacy WorkloadDescriptor::buffers
    // parking guarded against.
    const uint32_t reader_act_block_h_datums = enable_split_reader ? act_block_h_datums_split : act_block_h_datums;
    const uint32_t reader_act_block_h_datums_last =
        enable_split_reader ? act_block_h_nsubblocks_split_last * tt::constants::TILE_HEIGHT : 0;
    std::vector<std::vector<uint16_t>> conv_sharded_input_top_left_indices =
        ttnn::operations::sliding_window::generate_sliding_window_op_config(
            op_trace_metadata,
            shard_boundaries,
            stride_w,
            true,
            reader_act_block_h_datums,
            reader_act_block_h_datums_last);
    Tensor conv_reader_indices_tensor = ttnn::operations::sliding_window::construct_on_host_config_tensor(
        conv_sharded_input_top_left_indices, parallel_config, config_tensors_in_dram);
    conv_reader_indices_tensor = ttnn::operations::sliding_window::move_config_tensor_to_device(
        conv_reader_indices_tensor, parallel_config, block_sharded, a.device(), config_tensors_in_dram);
    log_trace(tt::LogOp, "Conv2D Config Tensor : {}", conv_reader_indices_tensor);

    const auto* conv_reader_indices_buffer = &conv_reader_indices_tensor.mesh_buffer();
    const uint32_t reader_indices_actual_page_size = conv_reader_indices_buffer->page_size();
    // Release the sole-owner MeshTensor (the source Tensor is left deallocated; ~Tensor will not
    // force-free the device buffer that the cached program still references).
    tt::tt_metal::MeshTensor reader_indices_mesh_tensor =
        conv_reader_indices_tensor.device_storage().release_mesh_tensor();

    // ---- Query CB sizing/format/backing via the shared conv2d helper ----
    std::vector<CBInfo> cb_info = get_cb_info(
        *device,
        compute_kernel_config,
        block_config,
        parallelization_config,
        b.padded_shape(),
        {filter_h, filter_w},
        {sliding_window_config.input_hw.first, sliding_window_config.input_hw.second},
        {dilation_h, dilation_w},
        conv_config,
        a.dtype(),
        output.dtype(),
        shard_shape,
        output_image_width,
        has_bias,
        is_conv_1d_depthwise_conv,
        skip_activation_mcast,
        input_channels_padded,
        reader_indices_actual_page_size);

    // MX output: the shared get_cb_info() declares ACT_TILIZED, the block-sharded ACT (mcast of the tilized
    // activation) and, without packer_l1_acc, MATMUL_PARTIALS in the output format. In an MX format the activation
    // would be quantized before the matmul and the partial sums re-quantized on every K block, so retarget them to
    // Float16_b / Float32; only OUT is MX.
    if (mx_output) {
        TT_FATAL(
            !is_conv_1d_depthwise_conv,
            "Quasar conv2d: the 1D depthwise conv does not support an MX output ({}): it accumulates the kernel taps "
            "in place on the output buffer, which would re-quantize the sum to MX on every tap. Use a BFLOAT16 "
            "output and typecast.",
            output.dtype());
        TT_FATAL(
            !split_program_tilize_only,
            "Quasar conv2d: the split-program path (TT_METAL_QSR_CONV_SPLIT_PROGRAM) does not support an MX output "
            "({}): its first program emits the tilized activation in the output format.",
            output.dtype());
        const tt::DataFormat mx_output_df = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
        const auto retarget = [&](Conv2dCb name, tt::DataFormat df) {
            CBInfo& info = access_cb_info_by_name(cb_info, name);
            if (info.data_format == mx_output_df) {
                info.data_format = df;
                info.page_size = tt::tile_size(df);
            }
        };
        retarget(Conv2dCb::ACT_TILIZED, tilized_act_df);
        retarget(Conv2dCb::ACT, tilized_act_df);
        retarget(
            Conv2dCb::MATMUL_PARTIALS,
            compute_kernel_config.fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b);
    }

    // [#48552] QSR: disable the height-sharded "fully buffered weights" optimization, self-contained here.
    // The shared get_cb_info() inflates the WEIGHTS CB by kernel_size[0] (e.g. 3x for a 3x3 kernel) so the
    // writer reads every kernel-row weight block from DRAM once and keeps them resident across activation
    // height blocks. That inflation overruns L1 on the bf16 layer conv2 on Quasar. So rather than add a flag
    // to the shared Conv2dConfig, we undo the inflation on the WEIGHTS CBInfo right here, reproducing exactly
    // the sizing the (removed) disable_fully_buffered_weights=true path produced:
    //   base_tiles * (enable_weights_double_buffer ? 2 : 1).
    //
    // NO-SPILL ONLY (num_blocks_act_w == 1). This is the crucial scope: it must match exactly the ONE conv the
    // model disabled at the known-good baseline (conv2, the 3x3 layer conv on the no-spill path), and it must
    // NOT touch the folded 4x4 stem. The stem runs on the SLICED path (num_blocks_act_w == filter_h == 4):
    // there the kernel-row weight blocks are consumed across the K-slices and MUST stay resident, so shrinking
    // its WEIGHTS CB corrupts the stem (op002 stem_conv1 drops to ~0.80 and poisons everything downstream).
    // On the no-spill path K is a single block, so the inflation is pure height-block DRAM-reuse headroom and
    // is safe to drop (weights are simply re-read per height block; numerics unchanged). Only the WEIGHTS DFB
    // size changes -- the factory computes the weight-reader CTA (weight_block_num_tiles, below) independently.
    // Non-depthwise only (the get_cb_info depthwise divisor is num_blocks_act_w computed internally; depthwise
    // weights are tiny and off the resnet path).
    // The inflation in get_cb_info() is keyed on the PER-CORE height-block count, so the undo must use the same
    // count. The all-core count (num_blocks_act_h) is > 1 whenever the conv spans several cores, and undoing an
    // inflation that never happened leaves the WEIGHTS DFB smaller than one weight block: the writer then waits
    // forever in reserve_back and the compute kernel in wait_front on the weights.
    if (height_sharded && !enable_activation_reuse && !is_conv_1d_depthwise_conv && num_blocks_act_h_per_core > 1 &&
        filter_h > 1 && num_blocks_act_w == 1) {
        CBInfo& weights_cb = access_cb_info_by_name(cb_info, Conv2dCb::WEIGHTS);
        const uint32_t base_num_tiles = weights_cb.num_pages / filter_h;
        weights_cb.num_pages = base_num_tiles * (enable_weights_double_buffer ? 2u : 1u);
    }

    // split_reader_cb_shared (block-sharded split-reader overlapped ACT CB, CB_TAXONOMY_ANALYSIS.md §2) is
    // subsumed by the split-reader deferral above (enable_split_reader is forced false), so it can never
    // arise here.

    // 1D depthwise compute uses dest-reuse for accumulation — no MATMUL_PARTIALS CB is allocated.
    //
    // matmul_partials in-place accumulate: the shared get_cb_info() borrows it onto the OUTPUT allocation
    // (is_globally_allocated) and, for a MULTI-BLOCK per-core output, places it at a NON-ZERO address_offset --
    // the END of the output region, so the scratch overlaps only the last-finalized output block. The Metal-2.0
    // borrowed-DFB API (DataflowBufferSpec::borrowed_from, set below) has NO offset field: it can only alias at
    // OFFSET 0 (the FRONT of the output). So when the mainline's address_offset is non-zero
    // (num_blocks_act_h_per_core > 1), a borrow places the partials scratch over output block 0 and clobbers it
    // the moment the second output block is produced -> corrupted, finite-but-wrong output. This is the WH
    // batch-16 folded stem (HEIGHT_SHARDED, per_core_M=98 -> 2 height blocks): op002 stem_conv1 PCC ~0.52. It
    // does NOT reproduce at batch 1 (single block, address_offset==0) nor under DRAM height-slicing (each slice
    // is a single block), which is exactly what test_conv2d_stem_bisect.py showed.
    //
    // Fix: only borrow onto the output when the mainline offset is 0 (single output block, where FRONT==the whole
    // region and the alias is safe); otherwise give matmul_partials its OWN L1 DFB, and the compute kernel takes
    // its !partials_cb_uses_output path (dedicated-ring RESTORE_PARTIALS). On Quasar is_globally_allocated is
    // already false (get_cb_info gates partials_use_output_cb on arch != QUASAR), so this is a no-op there; it
    // only changes the multi-block case on WH/BH, which is where the offset-0 clobber bites.
    const auto& matmul_partials_cb_info = get_cb_info_by_name(cb_info, Conv2dCb::MATMUL_PARTIALS);
    const bool partials_cb_uses_output = !is_conv_1d_depthwise_conv && matmul_partials_cb_info.is_globally_allocated &&
                                         matmul_partials_cb_info.address_offset == 0;
    log_debug(
        tt::LogOp,
        "partials_cb_uses_output: {} (is_globally_allocated={} address_offset={})",
        partials_cb_uses_output,
        matmul_partials_cb_info.is_globally_allocated,
        matmul_partials_cb_info.address_offset);

    const bool reader_indices_globally_allocated =
        get_cb_info_by_name(cb_info, Conv2dCb::READER_INDICES).is_globally_allocated;

    // Convenience accessor for CB sizing.
    auto cb = [&](Conv2dCb name) -> const CBInfo& { return get_cb_info_by_name(cb_info, name); };

    bool pack_relu = fused_activation.has_value() && fused_activation.value().op_type == unary::UnaryOpType::RELU;

    const bool check_skip_compute = input_cores != output_cores;
    // Block-sharded with input-only cores (input grid wider than output, e.g. 320 -> 128 channels on 8x4): their
    // compute still runs (it tilizes the act block the reader mcasts) with skip_compute, so it is bound to the
    // local weights/bias DFBs, and a local DFB needs a producer on every node it lives on. Give those cores the
    // sender writer with skip_work=1 (returns before touching any DFB) instead of no writer as on WH/BH.
    const CoreRangeSet input_only_cores = input_cores.subtract(output_cores);
    const bool populate_skipped_work_cores = block_sharded && input_only_cores.num_cores() > 0;
    if (populate_skipped_work_cores) {
        // A skip_work writer never pushes weights/bias, so compute on that core must skip the matmul, or it waits on
        // them forever.
        for (const CoreRange& range : input_only_cores.ranges()) {
            for (const CoreCoord& core : range) {
                TT_FATAL(
                    !is_conv_1d_depthwise_conv && is_skip_compute_core(core, transpose_mcast, output_cores),
                    "Conv2d: input-only core {} gets a skip_work weights writer but does not skip compute",
                    core.str());
            }
        }
    }

    // ============================================================================
    //  Mcast geometry (mirrors the legacy build_program_descriptor_sharded)
    // ============================================================================
    const uint32_t in_num_cores_x = input_cores.bounding_box().end_coord.x + 1;
    const uint32_t in_num_cores_y = input_cores.bounding_box().end_coord.y + 1;

    // Anchor mcast geometry on the actual grid origin (input shard bbox top-left) so an offset core_grid
    // (e.g. a sub-grid at logical y=1) works; grid_start == (0,0) on the default grid, so every derived
    // coord below is unchanged there.
    const CoreCoord grid_start = input_cores.bounding_box().start_coord;
    const CoreCoord top_left_core = grid_start;
    // Clamp the +1 per dimension: on a degenerate block-sharded grid (only 1 core in x or y, e.g. a 2x1 or
    // 1x2 sub-grid on the emulator) the unconditional +{1,1} names a logical core that does not exist (e.g.
    // (1,1)), and resolving it below throws "No core coordinate found at (1,1)". Only step into a dimension
    // that actually spans >1 core. Mirrors the matmul 2D-mcast single-row/col grid fix. On a full 2D grid
    // (num_cores_x>1 && num_cores_y>1) this is unchanged: {grid_start.x+1, grid_start.y+1}.
    const CoreCoord top_left_core_plus_one = {
        grid_start.x + (num_cores_x > 1 ? 1u : 0u), grid_start.y + (num_cores_y > 1 ? 1u : 0u)};
    const CoreCoord bottom_right_core = {(std::size_t)in_num_cores_x - 1, (std::size_t)in_num_cores_y - 1};
    const CoreCoord top_left_core_physical = device->worker_core_from_logical_core(top_left_core);
    // top_left_core_plus_one (logical origin + {1,1}) is consumed ONLY by the block-sharded 2D
    // weights-mcast sender path.  Resolving its physical coord unconditionally throws on grids that don't
    // contain that logical coord (a height-sharded 1D conv on a 2x1 grid, or any 2-core sub-grid), so only
    // resolve it when block-sharded; height-sharded leaves it unused.
    const CoreCoord top_left_core_plus_one_physical =
        block_sharded ? device->worker_core_from_logical_core(top_left_core_plus_one) : CoreCoord{0, 0};
    const CoreCoord bottom_right_core_physical = device->worker_core_from_logical_core(bottom_right_core);

    CoreRangeSet mcast_sender_cores =
        CoreRangeSet(CoreRange(top_left_core, top_left_core));  // If single core, this kernel doesn't do mcasting
    CoreRangeSet mcast_receiver_cores;

    if (block_sharded) {
        const CoreCoord out_bottom_right_core = {(std::size_t)num_cores_x - 1, (std::size_t)num_cores_y - 1};
        if (transpose_mcast) {
            mcast_sender_cores = CoreRangeSet(CoreRange(top_left_core, CoreCoord(0, num_cores_y - 1)));
            if (!skip_weights_mcast) {
                mcast_receiver_cores = CoreRange(CoreCoord(1, 0), out_bottom_right_core);
            }
        } else {
            mcast_sender_cores = CoreRangeSet(CoreRange(top_left_core, CoreCoord(num_cores_x - 1, 0)));
            if (!skip_weights_mcast) {
                mcast_receiver_cores = CoreRange(CoreCoord(0, 1), out_bottom_right_core);
            }
        }
        if (populate_skipped_work_cores) {
            mcast_sender_cores = input_cores.subtract(mcast_receiver_cores);
        }
    } else {
        if (!skip_weights_mcast) {
            // Height-sharded / depthwise: place the receiver only on the ACTIVE (compute) cores minus the
            // sender, NOT on the full grid.  The legacy placed it on all_cores and let noop cores early-
            // return, but under the Metal 2.0 DFB model a writer on a noop node would be a WEIGHTS producer
            // with no compute consumer there (producer-without-consumer).  Active cores = input_cores
            // (reader/compute placement); the noop cores never consumed weights anyway and never
            // incremented the mcast semaphore, so dropping them is behaviorally identical.
            mcast_receiver_cores = input_cores.subtract(mcast_sender_cores);
        }
    }

    const bool create_writer_mcast_receiver = !skip_weights_mcast;

    uint32_t reader_arg_act_block_h_datums = (enable_split_reader ? act_block_h_datums_split : act_block_h_datums);
    TT_FATAL(reader_arg_act_block_h_datums % 2 == 0, "2 Indices are packed in one uint32_t word.");

    ActivationReuseConfig activation_reuse_config;
    if (enable_activation_reuse) {
        activation_reuse_config = calculate_activation_reuse_params(
            output_image_height,
            output_image_width,
            filter_w,
            filter_h,
            conv_act_c_read_bytes,
            act_block_w_extra_align_bytes,
            act_block_h_nsubblocks_split,
            act_block_h_nsubblocks_split_last,
            tilized_act_tile_size,
            act_block_w_ntiles,
            act_block_h_ntiles,
            out_block_h_ntiles,
            total_output_height_ntiles,
            act_matrix_height_ntiles,
            cb_info,
            enable_split_reader,
            input_cores,
            batch);
    }

    // ---- compute defines ----
    std::map<std::string, std::string> compute_defines;
    if (fused_activation.has_value() && !pack_relu) {
        // Non-RELU fused activations (GELU, SILU, ...) take the SFPU path. RELU uses packer relu
        // (`pack_relu` above) and skips this branch. Pass the activation input dtype: several unary
        // ops branch float-vs-int in get_op_init_and_func and TT_FATAL if it is absent. The
        // activation runs on the accumulated conv result that becomes the output, so use the output
        // dtype.
        compute_defines.merge(ttnn::operations::unary::utils::get_defines(
            fused_activation.value().op_type, fused_activation.value().params, "ACTIVATION", "i", output.dtype()));
    }
    ttnn::operations::compute_throttle_utils::throttle_mm_perf(
        device->arch(), output_cores.num_cores(), compute_defines, ttnn::get_throttle_level(compute_kernel_config));

    // ============================================================================
    //  Build the ProgramSpec
    // ============================================================================
    m2::ProgramSpec spec;
    spec.name = is_conv_1d_depthwise_conv ? "conv2d_depthwise"
                                          : (block_sharded ? "conv2d_block_sharded" : "conv2d_height_sharded");

    // ---- Tensor parameters ----
    spec.tensor_parameters.push_back(m2::TensorParameter{.unique_id = TP_INPUT, .spec = a.mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(
        m2::TensorParameter{.unique_id = TP_OUTPUT, .spec = output.mesh_tensor().tensor_spec()});
    // Program A (split_program_tilize_only) has no weights reader / writer / matmul, so NO kernel binds
    // TP_WEIGHTS or TP_BIAS. The Metal-2.0 spec validator (program_spec.cpp:575) rejects any TensorParameter
    // that is declared but bound by no kernel, so we must not declare them in the tilize-only program.
    if (!split_program_tilize_only) {
        spec.tensor_parameters.push_back(
            m2::TensorParameter{.unique_id = TP_WEIGHTS, .spec = b.mesh_tensor().tensor_spec()});
        if (has_bias) {
            spec.tensor_parameters.push_back(
                m2::TensorParameter{.unique_id = TP_BIAS, .spec = bias.value().mesh_tensor().tensor_spec()});
        }
    }
    spec.tensor_parameters.push_back(
        m2::TensorParameter{.unique_id = TP_READER_INDICES, .spec = reader_indices_mesh_tensor.tensor_spec()});

    // ---- Semaphores ----
    // act mcast: block-sharded reader only.  weights mcast: always declared because the writer kernels
    // construct Semaphore(sem::weights_mcast_*) unconditionally (the mcast bodies are #ifndef SKIP_MCAST,
    // but the semaphore objects are built up-front), so the tokens must exist even when mcast is skipped.
    // target_nodes spans all kernel-placement cores (sender ∪ receiver ⊆ all_cores).
    if (block_sharded) {
        spec.semaphores.push_back(m2::SemaphoreSpec{.unique_id = SEM_ACT_MCAST_SENDER, .target_nodes = all_cores});
        spec.semaphores.push_back(m2::SemaphoreSpec{.unique_id = SEM_ACT_MCAST_RECEIVER, .target_nodes = all_cores});
    }
    // Program A (split_program_tilize_only) registers no writer kernels, so nothing constructs the weights
    // mcast Semaphore objects — do not declare their tokens (an unbound semaphore is at best dead, and the
    // spec validator may reject it the same way it rejects unbound tensor parameters).
    if (!split_program_tilize_only) {
        spec.semaphores.push_back(m2::SemaphoreSpec{.unique_id = SEM_WEIGHTS_MCAST_SENDER, .target_nodes = all_cores});
        spec.semaphores.push_back(
            m2::SemaphoreSpec{.unique_id = SEM_WEIGHTS_MCAST_RECEIVER, .target_nodes = all_cores});
    }

    // ---- Dataflow buffers ----
    auto make_dfb = [&](const m2::DFBSpecName& id, Conv2dCb name) {
        const CBInfo& info = cb(name);
        return m2::DataflowBufferSpec{
            .unique_id = id,
            .entry_size = info.page_size,
            .num_entries = info.num_pages,
            .data_format_metadata = info.data_format,
        };
    };

    // ACT: real FIFO (height-sharded direct reader->compute, or block-sharded mcast result).
    // Block-sharded with the act mcast skipped (one core along the mcast direction): get_cb_info() gives
    // ACT 0 pages and overlaps it onto ACT_TILIZED, so the legacy factory's matmul read the tilized block
    // in place. A 0-entry DFB is rejected, so here there is no ACT DFB at all: compute matmuls ACT_TILIZED
    // directly (SKIP_ACT_MCAST define), as on the height-sharded path.
    if (!block_sharded_skip_act_mcast) {
        spec.dataflow_buffers.push_back(make_dfb(DFB_ACT, Conv2dCb::ACT));
    }
    // WEIGHTS: weights reader/writer -> compute.  (Program A / tilize-only has no matmul: no weights/bias.)
    if (!split_program_tilize_only) {
        spec.dataflow_buffers.push_back(make_dfb(DFB_WEIGHTS, Conv2dCb::WEIGHTS));
        // BIAS (optional).
        if (has_bias) {
            spec.dataflow_buffers.push_back(make_dfb(DFB_BIAS, Conv2dCb::BIAS));
        }
    }
    // ACT_SECOND_READER (split reader, non-shared): writer fills, compute consumes.
    if (enable_split_reader) {
        spec.dataflow_buffers.push_back(make_dfb(DFB_ACT_SECOND_READER, Conv2dCb::ACT_SECOND_READER));
    }
    // ACT_ROW_MAJOR + ACT_TILIZED: block-sharded path (reader tilize input / mcast source) and the
    // depthwise path (tilized_in0).  Height-sharded conv reads directly into ACT (no separate RM/tilized
    // handoff in the reader); still emit ACT_TILIZED for depthwise.  Emit both when block_sharded; emit
    // ACT_TILIZED for depthwise.
    if (block_sharded) {
        // get_cb_info() overlaps ACT_ROW_MAJOR onto ACT (num_pages = 0) when conv_input_df == output_df
        // (the legacy `overlap_im2col_cb` L1 optimization — true for bf16-in/bf16-out). The Metal 2.0
        // aliased-DFB form of that overlap isn't wired up in this port yet, and a 0-entry DFB is rejected.
        // DEFER the optimization: give ACT_ROW_MAJOR its own buffer (sized like ACT, which is what the
        // non-overlapped path uses) so it is a valid DFB. Slightly more L1; identical numerics, and the
        // existing reader-producer / compute-consumer bindings + HAS_ACT_ROW_MAJOR define already assume
        // a real ACT_ROW_MAJOR DFB.
        const CBInfo& act_rm_info = cb(Conv2dCb::ACT_ROW_MAJOR_BFLOAT16);
        if (act_rm_info.num_pages > 0) {
            spec.dataflow_buffers.push_back(make_dfb(DFB_ACT_RM, Conv2dCb::ACT_ROW_MAJOR_BFLOAT16));
        } else {
            spec.dataflow_buffers.push_back(m2::DataflowBufferSpec{
                .unique_id = DFB_ACT_RM,
                .entry_size = act_rm_info.page_size,
                .num_entries = cb(Conv2dCb::ACT).num_pages,
                .data_format_metadata = act_rm_info.data_format,
            });
        }
        spec.dataflow_buffers.push_back(make_dfb(DFB_ACT_TILIZED, Conv2dCb::ACT_TILIZED));
    } else {
        // Non-block-sharded paths consume ACT_TILIZED from compute:
        // - depthwise path emits/consumes ACT_TILIZED in compute
        // - height-sharded non-depthwise path tilizes ACT internally in compute
        // (The 2x ACT_TILIZED double-buffering diagnostic was reverted: a 392-tile K-block is ~800 KB
        //  = 50,176 units of 16 B, and 2x = 100,352 units overflows the uint16_t DFB ring-extent field
        //  (max 65,536 = 1 MB). Capacity double-buffering of a full K-block is structurally impossible
        //  on Quasar — see dfb_conv2d_analysis.md.)
        if (split_program_unpack_tilize) {
            // UNPACK-TILIZE PROBE (diagnostic): tilize into a PLAIN (non-borrowed) ACT_TILIZED DFB sized to hold
            // the WHOLE per-core tilized activation (num_blocks_act_h_per_core x one ACT_TILIZED block = M*K
            // tiles); the probe reduce writes here (throwaway). Plus a reduce-scalar (srcB) DFB — one tile, face
            // geometry {face_r_dim=1, num_faces=4} mirroring the pool's scalar CB — credited as a compute
            // self-loop, value unfilled.
            const CBInfo& tilized_info = cb(Conv2dCb::ACT_TILIZED);
            spec.dataflow_buffers.push_back(m2::DataflowBufferSpec{
                .unique_id = DFB_ACT_TILIZED,
                .entry_size = tilized_info.page_size,
                .num_entries = tilized_info.num_pages * num_blocks_act_h_per_core,
                .data_format_metadata = tilized_info.data_format,
            });
            spec.dataflow_buffers.push_back(m2::DataflowBufferSpec{
                .unique_id = DFB_IN_SCALAR,
                .entry_size = tilized_info.page_size,
                .num_entries = 1,
                .data_format_metadata = tilized_info.data_format,
                // Four single-row faces: a 2x2 grid of 1x16 faces.
                .tile_format_metadata = tt::tt_metal::Tile::from_face_grid(2, 2, {1, tt::constants::FACE_WIDTH}),
            });
        } else if (split_program_tilize_only) {
            // OPTION B / Program A: the tilize writes STRAIGHT INTO the borrowed OUT (sized to M*K below,
            // borrowed_from OUTPUT — the op's output IS the tilized activation). No separate ACT_TILIZED DFB.
            // (fix #3 tried a fresh intermediate DFB + writer here; REVERTED — it still deadlocked identically
            // in fast_tilize_block, so the borrowed output was NOT the cause. See the WH split memory.)
        } else {
            spec.dataflow_buffers.push_back(make_dfb(DFB_ACT_TILIZED, Conv2dCb::ACT_TILIZED));
        }
    }

    // MATMUL_PARTIALS: self-loop accumulator (resolution #2).  Borrowed-from OUTPUT when
    // partials_cb_uses_output.  1D depthwise normally accumulates in-place on out_cb (dest-reuse) and
    // allocates no partials CB — EXCEPT the multi-height-block non-coalesced path, which needs a
    // DEDICATED (never borrowed) scratch so block N doesn't read back block N-1's already-written
    // output (#51270 item 4). The shared cb_info sizes MATMUL_PARTIALS to act_block_num_tiles for that
    // case.
    if ((!is_conv_1d_depthwise_conv && !split_program_tilize_only) || depthwise_uses_partials_scratch) {
        auto dfb = make_dfb(DFB_MATMUL_PARTIALS, Conv2dCb::MATMUL_PARTIALS);
        if (partials_cb_uses_output) {  // never true for depthwise -> depthwise scratch stays dedicated
            dfb.borrowed_from = TP_OUTPUT;
        }
        spec.dataflow_buffers.push_back(std::move(dfb));
    }

    // OUT: borrowed from the OUTPUT tensor — compute packs the conv result directly into the output shard.
    {
        m2::DataflowBufferSpec dfb;
        if (split_program_tilize_only) {
            // OPTION B / Program A: the op output IS the FULL tilized im2col activation — M tile-rows x full_K
            // tile-cols (full_K = act_block_w_ntiles * filter_h = the prepared weights' K-height), so Program B's
            // matmul [M, full_K] x [full_K, N] matches. compute_output_specs sizes the output tensor to the same
            // [M*32, full_K*32] shard, so the borrowed OUT matches. (Was mis-sized to M x act_block_w = one
            // window-row's K-sub-block, causing the K=128 vs 512 matmul mismatch.)
            //
            // [#48552] HOST-side guard: the borrowed OUT below tilizes per_core_M * full_K tiles, so the output
            // tensor (which this DFB borrows) MUST be [M, full_K] tiles wide. If compute_output_specs sized it as
            // the conv result [M, N] instead (i.e. its tilize-only gate disagreed with this factory's gate), the
            // borrowed-OUT reserve_back(M*full_K) would exceed the M*N capacity and fault as a device
            // reserve_back RBFAIL (dataflow_buffer.inl "line 84"). Catch it here as a single, clear
            // program-creation error so the disagreement is fixed in compute_output_specs, not chased on-device.
            const uint32_t out_w_ntiles = output.padded_shape()[-1] / tt::constants::TILE_WIDTH;
            TT_FATAL(
                out_w_ntiles == full_k_ntiles,
                "Split-conv Program A (tilize-only): output tensor width is {} tiles but the tilize produces "
                "full_K = {} tiles. The output was sized as the conv result [M, N] instead of the tilized "
                "activation [M, full_K] -- compute_output_specs' tilize-only gate (keyed on the INPUT "
                "activation's HEIGHT_SHARDED layout) disagreed with this factory's split_program_tilize_only "
                "gate. Align compute_output_specs so both classify this conv as tilize-only.",
                out_w_ntiles,
                full_k_ntiles);
            const CBInfo& tilized_info = cb(Conv2dCb::ACT_TILIZED);
            dfb = m2::DataflowBufferSpec{
                .unique_id = DFB_OUT,
                .entry_size = tilized_info.page_size,
                .num_entries = per_core_out_matrix_height_ntiles * full_k_ntiles,
                .data_format_metadata = tilized_info.data_format,
            };
            // QSR OUT headroom REMOVED (red herring): the borrowed-output exact-fill it guarded doesn't stall
            // (reserve waits free >= n; last block has free == n) and the matching +1 shard row broke the strict
            // emulator sharded readback. num_entries = M*full_K exact.
        } else {
            dfb = make_dfb(DFB_OUT, Conv2dCb::OUT);
            // QSR OUT headroom REMOVED (red herring): the borrowed-output exact-fill it guarded doesn't stall
            // (reserve waits free >= n; the last block has free == n, so it passes — same as WH/BH's borrowed
            // conv OUT, which uses no headroom). The matching +1 shard row broke the strict emulator sharded
            // readback (tile_read_bytes 80 vs 81). The real stalls were the DEST-dvalid race (fixed via
            // set_up_dest_dvalid_per_thread) and the trailing unpacker pop. num_entries stays exact.
        }
        dfb.borrowed_from = TP_OUTPUT;
        spec.dataflow_buffers.push_back(std::move(dfb));
    }

    // ACT_SHARDED: the resident input shard is read by address via tensor::act_sharded (a local
    // TensorAccessor) in the reader — no borrowed self-loop DFB.

    // READER_INDICES: L1-resident indices are read by address via tensor::reader_indices. Only the
    // DRAM-config path needs a fresh L1 landing scratchpad (the reader DMAs the slice into it, then reads it).
    if (!reader_indices_globally_allocated) {
        const CBInfo& info = cb(Conv2dCb::READER_INDICES);
        spec.scratchpads.push_back(m2::ScratchpadSpec{
            .unique_id = SCRATCH_READER_INDICES,
            .size_per_node = info.page_size * info.num_pages,
        });
    }

    const tt::tt_metal::NOC writer_mcast_noc = tt::tt_metal::detail::preferred_noc_for_dram_read(device->arch());
    const tt::tt_metal::NOC reader_noc =
        writer_mcast_noc == tt::tt_metal::NOC::NOC_0 ? tt::tt_metal::NOC::NOC_1 : tt::tt_metal::NOC::NOC_0;

    // grid (for the block-sharded act-mcast Y/X lookup varargs)

    // ============================================================================
    //  Kernel sources
    // ============================================================================
    const std::string reader_kernel = [&]() -> std::string {
        if (!is_conv_1d_depthwise_conv && block_sharded) {
            return "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                   "reader_conv_activations_2d_mcast_padded_with_halo_3x3_weights_v2_metal2.cpp";
        } if (is_conv_1d_depthwise_conv) {
            return "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                   "reader_depthwise_conv1d_metal2.cpp";
        }
        return "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
               "reader_conv_activations_padded_with_halo_3x3_weights_v2_metal2.cpp";
    }();
    const std::string compute_kernel =
        is_conv_1d_depthwise_conv     ? "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                                        "compute_depthwise_conv1d_metal2.cpp"
        : split_program_unpack_tilize ? "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                                        "conv_unpack_tilize_probe_metal2.cpp"
        : split_program_tilize_only   ? "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                                        "conv_tilize_only_metal2.cpp"
                                      : "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                                        "conv_bmm_tilize_metal2.cpp";
    const std::string writer_sender_kernel =
        block_sharded ? "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                        "writer_tiled_out_2d_mcast_sender_conv_weights_tiled_col_to_rm_blocks_metal2.cpp"
                      : "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                        "reader_writer_tiled_out_1d_mcast_sender_conv_weights_tiled_col_to_rm_blocks_metal2.cpp";
    const std::string writer_receiver_kernel =
        block_sharded ? "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                        "writer_tiled_out_2d_mcast_receiver_conv_weights_tiled_col_to_rm_blocks_metal2.cpp"
                      : "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/"
                        "reader_writer_tiled_out_1d_mcast_receiver_conv_weights_tiled_col_to_rm_blocks_metal2.cpp";

    // ============================================================================
    //  READER kernel
    // ============================================================================
    // DFB bindings differ per sub-layout.
    std::vector<m2::DFBBinding> reader_dfb_bindings;
    std::vector<m2::TensorBinding> reader_tensor_bindings;
    std::vector<m2::SemaphoreBinding> reader_sem_bindings;
    if (block_sharded) {
        // 2D reader: produces ACT_ROW_MAJOR + ACT (mcast), consumes ACT_TILIZED (mcast source); self-loops
        // borrowed ACT_SHARDED + READER_INDICES; uses act mcast semaphores.
        reader_dfb_bindings = {
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_RM,
                .accessor_name = "act_row_major",
                .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
        // With the act mcast skipped (SKIP_MCAST) the reader never touches ACT or ACT_TILIZED: compute
        // both produces and consumes ACT_TILIZED (see the compute bindings).
        if (!block_sharded_skip_act_mcast) {
            reader_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_ACT, .accessor_name = "act", .endpoint_type = m2::DFBEndpointType::PRODUCER});
            reader_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        reader_sem_bindings = {
            m2::SemaphoreBinding{.semaphore_spec_name = SEM_ACT_MCAST_SENDER, .accessor_name = "act_mcast_sender"},
            m2::SemaphoreBinding{.semaphore_spec_name = SEM_ACT_MCAST_RECEIVER, .accessor_name = "act_mcast_receiver"},
        };
    } else {
        // Height-sharded / depthwise reader: produces ACT (direct). act_sharded + reader_indices are read
        // by address via tensor bindings (no self-loop DFBs).
        reader_dfb_bindings = {
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT, .accessor_name = "act", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
    }
    // The resident activation shard and (L1-resident) reader-indices are read by address via local
    // TensorAccessors — tensor::act_sharded and tensor::reader_indices — rather than borrowed self-loop CBs.
    reader_tensor_bindings.push_back(
        m2::TensorBinding{.tensor_parameter_name = TP_INPUT, .accessor_name = "act_sharded"});
    reader_tensor_bindings.push_back(
        m2::TensorBinding{.tensor_parameter_name = TP_READER_INDICES, .accessor_name = "reader_indices"});

    // The depthwise reader has no CONFIG_TENSOR_IN_DRAM path (its indices are always L1-resident); only
    // the height-/block-sharded readers DMA the config slice into the private reader_indices scratchpad.
    TT_FATAL(
        !(config_tensors_in_dram && is_conv_1d_depthwise_conv),
        "conv2d Metal 2.0 sharded factory: config_tensors_in_dram is not supported for the 1D depthwise path.");
    std::vector<m2::ScratchpadBinding> reader_scratchpad_bindings;
    if (!reader_indices_globally_allocated) {
        // DRAM-config: the reader DMAs the indices slice from tensor::reader_indices into this private L1
        // scratchpad and then reads it.
        reader_scratchpad_bindings.push_back(m2::ScratchpadBinding{
            .scratchpad_spec_name = SCRATCH_READER_INDICES, .accessor_name = "reader_indices_scratch"});
    }

    m2::DataMovementHardwareConfig reader_hw;
    if (device->arch() == tt::ARCH::QUASAR) {
        // QSR: this conv activation reader fills the ACT/ACT_ROW_MAJOR DFB via per-window "stick" sub-tile NOC
        // reads (read_sticks()); that pattern stalls the DFB implicit-sync credit accounting (reader pinned at
        // NRBW). Opt out so explicit reserve/push credits stay authoritative (mirrors tilize/transpose HC-sharded).
        reader_hw = m2::DataMovementHardwareConfig{
            .config_2xx =
                m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        reader_hw = m2::DataMovementHardwareConfig{
            .config_1xx =
                m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt::tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = reader_noc,
                },
        };
    }
    m2::KernelSpec reader_kernel_spec{
        .unique_id = KERNEL_READER,
        .source = std::filesystem::path(reader_kernel),
        .dfb_bindings = std::move(reader_dfb_bindings),
        .semaphore_bindings = std::move(reader_sem_bindings),
        .scratchpad_bindings = std::move(reader_scratchpad_bindings),
        .tensor_bindings = std::move(reader_tensor_bindings),
        .hw_config = std::move(reader_hw),
    };

    // Reader compile-time args (per sub-layout).
    auto& r_cta = reader_kernel_spec.compile_time_args;
    if (block_sharded) {
        r_cta = {
            {"dilation_h", (uint32_t)dilation_h},
            {"dilation_w", (uint32_t)dilation_w},
            {"stride_w", (uint32_t)stride_w},
            {"conv_act_c_read_bytes", (uint32_t)conv_act_c_read_bytes},
            {"window_outer", (uint32_t)window_outer},
            {"act_block_num_tiles_read",
             (uint32_t)(enable_split_reader ? act_block_num_tiles_split : act_block_num_tiles)},
            {"weight_size_h", (uint32_t)filter_h},
            {"weight_size_w", (uint32_t)filter_w},
            {"padded_conv_act_size_w", (uint32_t)conv_act_size_w + pad_w},
            {"act_block_w_extra_align_bytes", (uint32_t)act_block_w_extra_align_bytes},
            {"act_num_blocks_h", (uint32_t)num_blocks_act_h_per_core},
            {"act_block_num_tiles", (uint32_t)act_block_num_tiles},
            {"act_w_num_outer", (uint32_t)conv_act_c_blocks},
            {"act_mcast_num_dests", (uint32_t)(transpose_mcast ? num_cores_y - 1 : num_cores_x - 1)},
            {"act_mcast_num_cores", (uint32_t)(transpose_mcast ? num_cores_y - 1 : num_cores_x - 1)},
            {"act_mcast_tile_size_bytes", (uint32_t)tilized_act_tile_size},
            {"transpose_mcast", (uint32_t)(transpose_mcast ? 1 : 0)},
            {"needs_act_block_zero_out", (uint32_t)needs_act_block_zero_out},
            {"split_reader_enabled", (uint32_t)enable_split_reader},
        };
        if (config_tensors_in_dram) {
            r_cta.insert({"config_page_size", conv_reader_indices_buffer->page_size()});
        }
    } else if (is_conv_1d_depthwise_conv) {
        // Depthwise reader (reader_depthwise_conv1d_metal2): no dilation/zero-out/reuse args; carries
        // window_inner and the coalesce flag.
        r_cta = {
            {"stride_w", (uint32_t)stride_w},
            {"conv_act_c_read_bytes", (uint32_t)conv_act_c_read_bytes},
            {"window_outer", (uint32_t)window_outer},
            {"window_inner", (uint32_t)window_inner},
            {"act_block_num_tiles", (uint32_t)act_block_num_tiles},
            {"weight_size_h", (uint32_t)filter_h},
            {"weight_size_w", (uint32_t)filter_w},
            {"conv_act_size_w_padded", (uint32_t)conv_act_size_w + pad_w},
            {"act_block_w_extra_align_bytes", (uint32_t)act_block_w_extra_align_bytes},
            {"act_num_blocks_h", (uint32_t)num_blocks_act_h_per_core},
            {"coalesce_kw_reads", (uint32_t)coalesce_1d_depthwise_kw_reads},
        };
    } else {
        // Height-sharded reader (reader_conv_activations_padded_with_halo_..._metal2): no window_inner;
        // carries the activation-reuse block (present-but-inert, reuse deferred).
        r_cta = {
            {"dilation_h", (uint32_t)dilation_h},
            {"dilation_w", (uint32_t)dilation_w},
            {"stride_w", (uint32_t)stride_w},
            {"conv_act_c_read_bytes", (uint32_t)conv_act_c_read_bytes},
            {"window_outer", (uint32_t)window_outer},
            {"act_block_num_tiles", (uint32_t)act_block_num_tiles},
            {"weight_size_h", (uint32_t)filter_h},
            {"weight_size_w", (uint32_t)filter_w},
            {"conv_act_size_w_padded", (uint32_t)conv_act_size_w + pad_w},
            {"act_block_w_extra_align_bytes", (uint32_t)act_block_w_extra_align_bytes},
            {"act_num_blocks_h", (uint32_t)num_blocks_act_h_per_core},
            {"needs_act_block_zero_out", (uint32_t)needs_act_block_zero_out},
            {"split_reader_enabled", (uint32_t)enable_split_reader},
            {"activation_reuse_enabled", (uint32_t)enable_activation_reuse},
        };
        if (config_tensors_in_dram) {
            r_cta.insert({"config_page_size", conv_reader_indices_buffer->page_size()});
        }
        // Activation-reuse block (8 args), present-but-inert (reuse deferred -> 0).
        r_cta.insert({"act_reuse_cb_tiles", 0u});
        r_cta.insert({"act_block_w_tiles", 0u});
        r_cta.insert({"readers_process_full_image_widths", 0u});
        r_cta.insert({"image_width_tiles", 0u});
        r_cta.insert({"output_image_width", 0u});
        r_cta.insert({"window_reuse_offset", 0u});
        r_cta.insert({"need_to_push_remaining_tiles", 0u});
        r_cta.insert({"single_core_processes_multiple_batches", 0u});
    }

    // Reader runtime-arg schema / defines.
    if (block_sharded) {
        reader_kernel_spec.runtime_arg_schema = {
            .runtime_arg_names =
                {"mcast_dest_noc_start_x",
                 "mcast_dest_noc_start_y",
                 "mcast_dest_noc_end_x",
                 "mcast_dest_noc_end_y",
                 "act_mcast_sender_id",
                 "act_mcast_sender_noc_x",
                 "is_receiver_core",
                 "is_sender_core",
                 "dram_config_reader_index"},
        };
        // Per-node Y (or X, for non-transpose) NoC lookup table -> runtime varargs.
        reader_kernel_spec.advanced_options.num_runtime_varargs = transpose_mcast ? in_num_cores_y : in_num_cores_x;
    } else if (is_conv_1d_depthwise_conv) {
        // Depthwise reader reads no runtime args.
    } else {
        reader_kernel_spec.runtime_arg_schema = {
            .runtime_arg_names = {"core_index", "remaining_tiles_to_push"},
        };
    }
    if (skip_activation_mcast && block_sharded) {
        // SKIP_MCAST is only meaningful on the block-sharded (act-mcast) reader.
        reader_kernel_spec.compiler_options.defines.insert({"SKIP_MCAST", "1"});
    }
    if (config_tensors_in_dram && !is_conv_1d_depthwise_conv) {
        reader_kernel_spec.compiler_options.defines.insert({"CONFIG_TENSOR_IN_DRAM", "1"});
    }
    // SPLIT_READER / ACTIVATION_REUSE are deferred (enable_split_reader / enable_activation_reuse are
    // forced false above), so those reader defines are never set.

    // ============================================================================
    //  WRITER (weights/bias mcast) sender + receiver kernels
    // ============================================================================
    // Writer compile-time args.  The 1D (height-sharded/depthwise) and 2D (block-sharded) writer forks
    // read DIFFERENT named-CTA sets, and the sender reads a few geometry CTAs the receiver does not.  These
    // are NAMED CTAs (codegen produces args::<name>), so every name a kernel reads must be emitted.  Split
    // reader is deferred, so the split-reader/activation-reuse CTAs are present-but-inert (value 0).
    auto append_reuse_dummy = [&](m2::KernelSpec::CompileTimeArgs& ctas) {
        ctas.insert({"act_reuse_cb_tiles", 0u});
        ctas.insert({"act_block_w_tiles", 0u});
        ctas.insert({"readers_process_full_image_widths", 0u});
        ctas.insert({"image_width_tiles", 0u});
        ctas.insert({"output_image_width", 0u});
        ctas.insert({"window_reuse_offset", 0u});
        ctas.insert({"need_to_push_remaining_tiles", 0u});
        ctas.insert({"single_core_processes_multiple_batches", 0u});
    };
    auto build_writer_ctas = [&](bool is_sender) {
        m2::KernelSpec::CompileTimeArgs ctas;
        if (block_sharded) {
            // 2D writer CTA set (writer_tiled_out_2d_..._metal2).
            ctas.insert({"num_blocks_weight_h", num_blocks_act_w});
            ctas.insert({"weight_block_num_tiles", weight_block_num_tiles});
            // Loop count = INPUT channel-block count (conv_act_c_blocks): the writer pushes one weights
            // block per input channel-block that compute consumes (in0_num_blocks_w = conv_act_c_blocks *
            // num_blocks_act_w). Using out_conv_c_blocks here under/over-pushes when the input and output
            // shard grids differ in the channel dim -> compute's cb_in1.wait_front hangs (#51270 item 2).
            // The tile-id stride keeps out_conv_c_blocks via weight_block_height_num_outer_in below.
            ctas.insert({"weight_block_height_num_outer", conv_act_c_blocks});
            if (is_sender) {
                ctas.insert({"weight_block_height_ntiles", weight_block_h_ntiles});
                ctas.insert({"weight_block_width_ntiles", weight_block_w_ntiles});
                ctas.insert({"weight_stride_h", weight_matrix_width_ntiles});
                ctas.insert({"weight_next_block_stride_w", weight_block_w_ntiles});
            }
            ctas.insert({"bias_ntiles", bias_ntiles_per_core});
            ctas.insert({"out_num_blocks_h", num_blocks_act_h_per_core});
            ctas.insert({"out_num_blocks_w", num_blocks_weight_w_per_core});
            if (is_sender) {
                ctas.insert({"weight_block_height_num_outer_in", out_conv_c_blocks});
            }
            ctas.insert({"fuse_bias", (uint32_t)has_bias});
            ctas.insert({"split_reader_enabled", (uint32_t)enable_split_reader});
            ctas.insert({"window_outer", (uint32_t)window_outer});
            ctas.insert({"act_block_num_tiles_split_last", (uint32_t)act_block_num_tiles_split_last});
            ctas.insert({"conv_act_c_read_bytes", (uint32_t)conv_act_c_read_bytes});
            ctas.insert({"weight_size_w", (uint32_t)filter_w});
            ctas.insert({"padded_conv_act_size_w", (uint32_t)(conv_act_size_w + pad_w)});
            ctas.insert({"act_block_w_extra_align_bytes", (uint32_t)act_block_w_extra_align_bytes});
            ctas.insert({"needs_act_block_zero_out", (uint32_t)needs_act_block_zero_out});
            ctas.insert({"dilation_h", (uint32_t)dilation_h});
            ctas.insert({"dilation_w", (uint32_t)dilation_w});
            ctas.insert({"stride_w", (uint32_t)stride_w});
            ctas.insert({"weight_size_h", (uint32_t)filter_h});
        } else {
            // 1D writer CTA set (reader_writer_tiled_out_1d_..._metal2).
            ctas.insert({"num_blocks_weight_h", num_blocks_act_w});
            ctas.insert({"weight_block_num_tiles", weight_block_num_tiles});
            if (is_sender) {
                // Loop count = input channel-block count (see the 2D branch above). Inert for non-block-
                // sharded convs (both quantities are 1), fixed for consistency (#51270 item 2).
                ctas.insert({"weight_block_height_num_outer", conv_act_c_blocks});
                ctas.insert({"weight_block_height_ntiles", weight_block_h_ntiles});
                ctas.insert({"weight_block_width_ntiles", weight_block_w_ntiles});
                ctas.insert({"weight_stride_h", weight_matrix_width_ntiles});
                ctas.insert({"weight_next_block_stride_h", weight_matrix_width_ntiles * weight_block_h_ntiles});
            }
            ctas.insert({"bias_ntiles", bias_ntiles_per_core});
            ctas.insert({"out_num_blocks_h", num_blocks_act_h_per_core});
            ctas.insert({"fuse_bias", (uint32_t)has_bias});
            ctas.insert({"split_reader_enabled", (uint32_t)enable_split_reader});
            ctas.insert({"activation_reuse_enabled", (uint32_t)(enable_activation_reuse && height_sharded)});
            ctas.insert({"act_block_num_tiles", (uint32_t)act_block_num_tiles});
            ctas.insert({"conv_act_c_read_bytes", (uint32_t)conv_act_c_read_bytes});
            ctas.insert({"weight_size_w", (uint32_t)filter_w});
            ctas.insert({"conv_act_size_w_padded", (uint32_t)(conv_act_size_w + pad_w)});
            ctas.insert({"act_block_w_extra_align_bytes", (uint32_t)act_block_w_extra_align_bytes});
            ctas.insert({"needs_act_block_zero_out", (uint32_t)needs_act_block_zero_out});
            ctas.insert({"dilation_h", (uint32_t)dilation_h});
            ctas.insert({"dilation_w", (uint32_t)dilation_w});
            ctas.insert({"stride_w", (uint32_t)stride_w});
            ctas.insert({"weights_size_h", (uint32_t)filter_h});
        }
        // Split reader is deferred -> activation-reuse block is present-but-inert.
        append_reuse_dummy(ctas);
        return ctas;
    };

    // Writer DFB / tensor bindings.
    // WEIGHTS/BIAS mcast: BOTH the sender and the receiver are PRODUCERS of their own local WEIGHTS/BIAS CB
    // — the sender reads from DRAM and the receiver's CB is filled by the inbound mcast; each kernel does
    // reserve_back/push_back to publish the block to compute (the WEIGHTS/BIAS consumer).  Sender and
    // receiver run on disjoint node sets, so per node there is exactly one WEIGHTS producer.
    // OUT (resolution #1): packer-into-output, producer-only on compute.  The DM writer kernels here do
    // NOT actually drain OUT (they only mcast weights/bias), and they run on all_cores while compute runs
    // on input_cores in the height-sharded path — so binding the degenerate OUT consumer to the writers
    // would leave consumer-without-producer noop nodes.  Instead we bind the degenerate OUT consumer as a
    // compute self-loop (INTRA), exactly as the width-sharded factory does; this is node-coverage-safe and
    // equally faithful (the consumer is degenerate either way).
    // (split reader is deferred, so no ACT_SECOND_READER / borrowed-address-source bindings here.)
    auto build_writer_dfb_bindings = [&]() {
        std::vector<m2::DFBBinding> bindings;
        bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = DFB_WEIGHTS, .accessor_name = "weights", .endpoint_type = m2::DFBEndpointType::PRODUCER});
        if (has_bias) {
            bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_BIAS, .accessor_name = "bias", .endpoint_type = m2::DFBEndpointType::PRODUCER});
        }
        return bindings;
    };
    auto build_writer_tensor_bindings = [&]() {
        std::vector<m2::TensorBinding> bindings = {
            m2::TensorBinding{.tensor_parameter_name = TP_WEIGHTS, .accessor_name = "weights"},
        };
        if (has_bias) {
            bindings.push_back(m2::TensorBinding{.tensor_parameter_name = TP_BIAS, .accessor_name = "bias"});
        }
        return bindings;
    };

    // ---- writer mcast SENDER ----
    m2::DataMovementHardwareConfig writer_sender_hw;
    if (device->arch() == tt::ARCH::QUASAR) {
        // The sender does explicit reserve_back/push_back on WEIGHTS/BIAS/ACT_SECOND to publish blocks to
        // compute. On Quasar the implicit-sync ISR would ALSO bump those tile counters -> double-count ->
        // 16-bit counter overflow -> TILE_COUNTERS fault on the compute unpack that consumes WEIGHTS. Opt out
        // so explicit credits stay authoritative (mirrors the reader + matmul mcast fix).
        writer_sender_hw = m2::DataMovementHardwareConfig{
            .config_2xx =
                m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        writer_sender_hw = m2::DataMovementHardwareConfig{
            .config_1xx =
                m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = writer_mcast_noc,
                },
        };
    }
    m2::KernelSpec writer_sender_spec{
        .unique_id = KERNEL_WRITER_SENDER,
        .source = std::filesystem::path(writer_sender_kernel),
        .dfb_bindings = build_writer_dfb_bindings(),
        .semaphore_bindings = {},
        .tensor_bindings = build_writer_tensor_bindings(),
        .compile_time_args = build_writer_ctas(/*is_sender=*/true),
        .hw_config = std::move(writer_sender_hw),
    };
    // The sender always builds the weights-mcast Semaphore objects (even under SKIP_MCAST), so always bind.
    writer_sender_spec.semaphore_bindings = {
        m2::SemaphoreBinding{.semaphore_spec_name = SEM_WEIGHTS_MCAST_SENDER, .accessor_name = "weights_mcast_sender"},
        m2::SemaphoreBinding{
            .semaphore_spec_name = SEM_WEIGHTS_MCAST_RECEIVER, .accessor_name = "weights_mcast_receiver"},
    };
    if (block_sharded) {
        writer_sender_spec.runtime_arg_schema = {
            .runtime_arg_names =
                {"out_start_tile_id_w",
                 "bias_tile_offset",
                 "mcast_dest_noc_start_x",
                 "mcast_dest_noc_start_y",
                 "mcast_dest_noc_end_x",
                 "mcast_dest_noc_end_y",
                 "weights_mcast_num_dests",
                 "weights_mcast_num_cores",
                 "is_sender_core",
                 "skip_work"},
        };
    } else {
        // 1D sender: bias_tile_offset is read only under #ifdef FUSE_BIAS; remaining_tiles_to_push is
        // always referenced (in a constexpr-false ternary), so its name must exist.
        std::vector<std::string> names = {"out_start_tile_id_w"};
        if (has_bias) {
            names.push_back("bias_tile_offset");
        }
        names.insert(
            names.end(),
            {"mcast_dest_noc_start_x",
             "mcast_dest_noc_start_y",
             "mcast_dest_noc_end_x",
             "mcast_dest_noc_end_y",
             "weights_mcast_num_dests",
             "weights_mcast_num_cores",
             "remaining_tiles_to_push"});
        writer_sender_spec.runtime_arg_schema = {.runtime_arg_names = names};
    }

    // ---- writer mcast RECEIVER ----
    m2::DataMovementHardwareConfig writer_receiver_hw;
    if (device->arch() == tt::ARCH::QUASAR) {
        // Same as the sender: the receiver does explicit reserve_back/push_back on WEIGHTS/BIAS/ACT_SECOND;
        // opt out of implicit sync so those tile counters aren't double-bumped (else TILE_COUNTERS overflow
        // on the compute unpack consuming WEIGHTS).
        writer_receiver_hw = m2::DataMovementHardwareConfig{
            .config_2xx =
                m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        writer_receiver_hw = m2::DataMovementHardwareConfig{
            .config_1xx =
                m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = writer_mcast_noc,
                },
        };
    }
    m2::KernelSpec writer_receiver_spec{
        .unique_id = KERNEL_WRITER_RECEIVER,
        .source = std::filesystem::path(writer_receiver_kernel),
        .dfb_bindings = build_writer_dfb_bindings(),
        .semaphore_bindings = {},
        .tensor_bindings = build_writer_tensor_bindings(),
        .compile_time_args = build_writer_ctas(/*is_sender=*/false),
        .hw_config = std::move(writer_receiver_hw),
    };
    if (create_writer_mcast_receiver) {
        writer_receiver_spec.semaphore_bindings = {
            m2::SemaphoreBinding{
                .semaphore_spec_name = SEM_WEIGHTS_MCAST_SENDER, .accessor_name = "weights_mcast_sender"},
            m2::SemaphoreBinding{
                .semaphore_spec_name = SEM_WEIGHTS_MCAST_RECEIVER, .accessor_name = "weights_mcast_receiver"},
        };
    }
    if (block_sharded) {
        writer_receiver_spec.runtime_arg_schema = {
            .runtime_arg_names = {"weights_mcast_sender_noc_x", "weights_mcast_sender_noc_y", "is_sender_core"},
        };
    } else {
        // 1D receiver: remaining_tiles_to_push is always referenced (constexpr-false ternary).
        writer_receiver_spec.runtime_arg_schema = {
            .runtime_arg_names = {
                "noop", "weights_mcast_sender_noc_x", "weights_mcast_sender_noc_y", "remaining_tiles_to_push"}};
    }

    // Writer defines.
    auto apply_writer_defines = [&](m2::KernelSpec& k, bool is_sender) {
        if (has_bias) {
            k.compiler_options.defines.insert({"FUSE_BIAS", "1"});
        }
        if (enable_split_reader) {
            k.compiler_options.defines.insert({"SPLIT_READER", "1"});
        }
        if (enable_activation_reuse) {
            k.compiler_options.defines.insert({"ACTIVATION_REUSE", "1"});
        }
        if (config_tensors_in_dram) {
            k.compiler_options.defines.insert({"CONFIG_TENSOR_IN_DRAM", "1"});
        }
        if (is_sender && skip_weights_mcast) {
            k.compiler_options.defines.insert({"SKIP_MCAST", "1"});
        }
    };
    apply_writer_defines(writer_sender_spec, /*is_sender=*/true);
    apply_writer_defines(writer_receiver_spec, /*is_sender=*/false);

    // ============================================================================
    //  COMPUTE kernel
    // ============================================================================
    std::vector<m2::DFBBinding> compute_dfb_bindings;
    if (split_program_unpack_tilize) {
        // UNPACK-TILIZE PROBE (diagnostic): compute consumes ACT + reduces into the PLAIN ACT_TILIZED DFB
        // (PRODUCER + degenerate CONSUMER, throwaway) with the IN_SCALAR reduce-scalar as a self-loop. OUT is
        // dead-but-bound so TP_OUTPUT stays satisfied. No weights / bias / matmul_partials.
        compute_dfb_bindings = {
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT, .accessor_name = "act", .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_IN_SCALAR,
                .accessor_name = "in_scalar",
                .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_IN_SCALAR,
                .accessor_name = "in_scalar",
                .endpoint_type = m2::DFBEndpointType::CONSUMER},
        };
    } else if (split_program_tilize_only) {
        // OPTION B / Program A: compute consumes ACT (gathered by the reader) and tilizes it STRAIGHT INTO OUT
        // (borrowed from the op's output tensor — the op output IS the tilized activation). Compute is the OUT
        // PRODUCER only; the OUT CONSUMER is the dedicated credit-only drain DM kernel (KERNEL_OUT_DRAIN below),
        // NOT a compute self-loop. On Quasar a borrowed-output ring holds num_entries-1, so a self-consumer that
        // never pops makes the packer's LAST reserve_back exact-fill-stall (dprint_tr14). The drain DM pops OUT
        // in lockstep on a free DM core so the ring never fills. No weights / act_tilized / matmul_partials.
        compute_dfb_bindings = {
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT, .accessor_name = "act", .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
    } else if (is_conv_1d_depthwise_conv) {
        // Depthwise: consumes ACT (raw RM) + WEIGHTS, produces ACT_TILIZED (tilize out) and consumes it,
        // produces OUT (dest-reuse accumulate, packer-into-output; no MATMUL_PARTIALS CB).
        compute_dfb_bindings = {
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT, .accessor_name = "act", .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_WEIGHTS,
                .accessor_name = "weights",
                .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::PRODUCER},
            // OUT is also self-consumed: for a single height block the dest-reuse accumulate reads the
            // prior partial back from out_cb (in-place). For the multi-height-block scratch path below,
            // out_cb is only produced (last tap) and this consumer is degenerate (never popped) — the
            // same shape the coalesced path uses.
            m2::DFBBinding{
                .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::CONSUMER},
        };
        if (depthwise_uses_partials_scratch) {
            // Dedicated read-back scratch for multi-height-block accumulation (producer + consumer
            // self-loop). Earlier taps pack the partial here and read it back; only the last tap writes
            // out_cb (#51270 item 4).
            compute_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_MATMUL_PARTIALS,
                .accessor_name = "matmul_partials",
                .endpoint_type = m2::DFBEndpointType::PRODUCER});
            compute_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_MATMUL_PARTIALS,
                .accessor_name = "matmul_partials",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
    } else {
        compute_dfb_bindings = {
            m2::DFBBinding{
                .dfb_spec_name = DFB_WEIGHTS,
                .accessor_name = "weights",
                .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_MATMUL_PARTIALS,
                .accessor_name = "matmul_partials",
                .endpoint_type = m2::DFBEndpointType::PRODUCER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_MATMUL_PARTIALS,
                .accessor_name = "matmul_partials",
                .endpoint_type = m2::DFBEndpointType::CONSUMER},
            m2::DFBBinding{
                .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::PRODUCER},
        };
        // OUT: compute packs the borrowed OUTPUT shard in place (degenerate self-consumer).
        compute_dfb_bindings.push_back(m2::DFBBinding{
            .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::CONSUMER});
        if (!block_sharded_skip_act_mcast) {
            compute_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_ACT, .accessor_name = "act", .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        if (block_sharded) {
            // 2D path: compute consumes ACT_ROW_MAJOR (tilize input) and PRODUCES ACT_TILIZED; the READER
            // consumes ACT_TILIZED (mcast source).  So ACT_TILIZED is producer-only on compute here (the
            // CONSUMER lives on the reader — see the reader bindings), NOT a compute self-loop.
            compute_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_RM,
                .accessor_name = "act_row_major",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
            if (block_sharded_skip_act_mcast) {
                // No act mcast: compute matmuls the block it just tilized, so it also consumes ACT_TILIZED
                // (INTRA self-loop, as on the height-sharded path below).
                compute_dfb_bindings.push_back(m2::DFBBinding{
                    .dfb_spec_name = DFB_ACT_TILIZED,
                    .accessor_name = "act_tilized",
                    .endpoint_type = m2::DFBEndpointType::CONSUMER});
            }
        } else {
            // Height-sharded path: compute tilizes ACT -> ACT_TILIZED then matmuls ACT_TILIZED, so compute is
            // BOTH producer and consumer of ACT_TILIZED (INTRA self-loop; the reader produces ACT directly).
            compute_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_ACT_TILIZED,
                .accessor_name = "act_tilized",
                .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
        if (has_bias) {
            compute_dfb_bindings.push_back(m2::DFBBinding{
                .dfb_spec_name = DFB_BIAS, .accessor_name = "bias", .endpoint_type = m2::DFBEndpointType::CONSUMER});
        }
    }

    // Every DFB the conv compute kernel consumes is read through SrcA/SrcB (matmul, tilize, partials
    // reload, untilize copy, bias add); none is unpacked straight into Dest. Metal 2.0 requires an explicit unpack mode
    // for each consumed Float32 DFB when 32-bit Dest is on, so state UnpackToSrc (the TT-1.x default) for
    // all of them. UnpackToDest would be wrong here: on Quasar it switches every unpack in the kernel to Dest.
    auto compute_hw_config = ttnn::to_compute_hardware_config(compute_kernel_config);
    for (const auto& binding : compute_dfb_bindings) {
        if (binding.endpoint_type == m2::DFBEndpointType::CONSUMER) {
            compute_hw_config.unpack_modes.emplace(binding.dfb_spec_name, m2::UnpackMode::UnpackToSrc);
        }
    }

    m2::KernelSpec compute_kernel_spec{
        .unique_id = KERNEL_COMPUTE,
        .source = std::filesystem::path(compute_kernel),
        .compiler_options = {.defines = m2::KernelSpec::CompilerOptions::Defines(compute_defines)},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .hw_config = std::move(compute_hw_config),
    };

    if (is_conv_1d_depthwise_conv) {
        compute_kernel_spec.compile_time_args = {
            {"in0_block_w", act_block_w_ntiles},
            {"in0_num_subblocks", act_num_subblocks},
            {"in0_block_num_tiles", act_block_num_tiles},
            {"in0_num_blocks_h", num_blocks_act_h_per_core},
            {"in0_num_blocks_w", in0_num_blocks_w},
            {"kernel_width", filter_w},
            {"coalesce_kw_reads", (uint32_t)coalesce_1d_depthwise_kw_reads},
            {"use_partials_scratch", (uint32_t)depthwise_uses_partials_scratch},
        };
    } else {
        compute_kernel_spec.compile_time_args = {
            {"in0_block_w", act_block_w_ntiles},
            {"in0_num_subblocks", act_num_subblocks},
            {"in0_block_num_tiles", act_block_num_tiles},
            {"in0_subblock_num_tiles", act_subblock_num_tiles},
            // OPTION B / Program A (tilize-only, NOT the reduce probe): the tilize kernel computes
            // num_blocks = in0_num_blocks_h * reader_num_h_subblocks and tilizes num_blocks x in0_block_w
            // (=act_block_w) tiles. To cover the FULL im2col K it must produce M*full_K tiles total, so scale
            // reader_num_h_subblocks by (full_K / act_block_w) = number of act_block_w-wide sub-blocks per K row.
            // On WH/BH (no-spill) act_block_w == full_K so this is 1 (num_blocks == M); on Quasar act_block_w is
            // one window-row so this is filter_h (num_blocks == M*filter_h). Using `filter_h` unconditionally
            // over-counted 4x on WH -> starvation hang. (Only the tilize-only kernel reads this scaled value.)
            {"reader_num_h_subblocks",
             (enable_split_reader ? act_block_h_ntiles : act_subblock_h_ntiles * act_num_subblocks) *
                 ((split_program_tilize_only && !split_program_unpack_tilize) ? (full_k_ntiles / act_block_w_ntiles)
                                                                              : 1u)},
            {"in1_num_subblocks", weight_num_subblocks},
            {"in1_block_num_tiles", weight_block_num_tiles},
            {"in1_block_w", weight_block_w_ntiles},
            {"in0_num_blocks_h", num_blocks_act_h_per_core},
            {"in0_num_blocks_w", in0_num_blocks_w},
            {"in1_num_blocks_w", num_blocks_weight_w_per_core},
            {"out_subblock_h", out_subblock_h_ntiles},
            {"out_subblock_w", out_subblock_w_ntiles},
            {"out_subblock_num_tiles", out_subblock_num_tiles},
            {"height_sharded", (uint32_t)height_sharded},
            {"untilize_out", (uint32_t)untilize_out},
            {"bias_ntiles_w", bias_ntiles_per_core},
            {"partials_cb_uses_output", (uint32_t)partials_cb_uses_output},
            {"in0_nblocks_w_tilize", conv_act_c_blocks},
            {"pack_relu", (uint32_t)pack_relu},
            {"packer_untilize", (uint32_t)(weight_block_w_ntiles <= 8)},
            {"packer_l1_acc", (uint32_t)packer_l1_acc_en},
            {"fuse_bias", (uint32_t)has_bias},
            {"split_reader", (uint32_t)enable_split_reader},
            {"activation_reuse", (uint32_t)enable_activation_reuse},
        };
        if (enable_activation_reuse) {
            compute_kernel_spec.compile_time_args.insert(
                {"image_width_in_tiles", activation_reuse_config.image_width_tiles});
            compute_kernel_spec.compile_time_args.insert(
                {"window_reuse_offset", activation_reuse_config.reuse_window_offset / COMPUTE_KERNEL_ADDRESS_DIVISOR});
            compute_kernel_spec.compile_time_args.insert(
                {"tilized_cb_row_offset",
                 activation_reuse_config.tilized_cb_row_offset / COMPUTE_KERNEL_ADDRESS_DIVISOR});
            compute_kernel_spec.compile_time_args.insert(
                {"tilized_cb_second_reader_offset",
                 activation_reuse_config.tilized_cb_second_reader_offset / COMPUTE_KERNEL_ADDRESS_DIVISOR});
        } else {
            compute_kernel_spec.compile_time_args.insert({"image_width_in_tiles", 0u});
            compute_kernel_spec.compile_time_args.insert({"window_reuse_offset", 0u});
            compute_kernel_spec.compile_time_args.insert({"tilized_cb_row_offset", 0u});
            compute_kernel_spec.compile_time_args.insert({"tilized_cb_second_reader_offset", 0u});
        }
        compute_kernel_spec.compile_time_args.insert({"split_reader_cb_shared", 0u});

        if (has_bias) {
            compute_kernel_spec.compiler_options.defines.insert({"FUSE_BIAS", "1"});
        }
        if (block_sharded) {
            // Only the block-sharded (mcast) path binds dfb::act_row_major on compute; the define guards
            // the kernel's in0_pretilize_cb_id = dfb::act_row_major reference (height-sharded has no
            // act_row_major DFB and tilizes dfb::act directly).
            compute_kernel_spec.compiler_options.defines.insert({"HAS_ACT_ROW_MAJOR", "1"});
        }
        if (block_sharded_skip_act_mcast) {
            compute_kernel_spec.compiler_options.defines.insert({"SKIP_ACT_MCAST", "1"});
        }
        if (enable_split_reader) {
            compute_kernel_spec.compiler_options.defines.insert({"SPLIT_READER", "1"});
        }
        if (enable_activation_reuse) {
            compute_kernel_spec.compiler_options.defines.insert({"ACTIVATION_REUSE", "1"});
        }
        if (check_skip_compute) {
            compute_kernel_spec.compiler_options.defines.insert({"CHECK_SKIP_COMPUTE", "1"});
            compute_kernel_spec.runtime_arg_schema = {.runtime_arg_names = {"skip_compute"}};
        }
        if (split_program_unpack_tilize) {
            // UNPACK-TILIZE PROBE: tilizeA_B_reduce_init + reduce_tile_math read REDUCE_OP / REDUCE_DIM macros
            // (mirroring the pool). MAX / REDUCE_ROW — the reduce output is throwaway; only completion matters.
            compute_kernel_spec.compiler_options.defines.insert({"REDUCE_OP", "PoolType::MAX"});
            compute_kernel_spec.compiler_options.defines.insert({"REDUCE_DIM", "ReduceDim::REDUCE_ROW"});
        }
    }

    // OPTION B / Program A: credit-only OUT-drain DM kernel (drain_out_metal2.cpp). Pops DFB_OUT in lockstep
    // with the compute's per-block push so the borrowed-output ring never exact-fill-stalls (dprint_tr14).
    // RISCV_0 is free (the weights writer is skipped in Program A) and is a DIFFERENT DM processor than the
    // reader (RISCV_1) -> per-node SPSC satisfied. Explicit pop_front -> opt out of implicit sync (mirrors the
    // reader/writer). Gated to the PURE tilize path (not the reduce probe, which never fills OUT).
    const bool build_out_drain = split_program_tilize_only && !split_program_unpack_tilize;
    m2::KernelSpec out_drain_spec{
        .unique_id = KERNEL_OUT_DRAIN,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels/drain_out_metal2.cpp"),
        .dfb_bindings = {m2::DFBBinding{
            .dfb_spec_name = DFB_OUT, .accessor_name = "out", .endpoint_type = m2::DFBEndpointType::CONSUMER}},
        // Same three CTAs the compute kernel uses (conv_tilize_only_metal2.cpp), so num_blocks/block_width match
        // 1:1 and the drain pops exactly what the tilize pushes. split_reader is forced off for this path.
        .compile_time_args =
            {{"in0_block_w", act_block_w_ntiles},
             {"in0_num_blocks_h", num_blocks_act_h_per_core},
             // Must MATCH the compute kernel's reader_num_h_subblocks exactly (num_blocks tracks 1:1). Scale by
             // (full_K / act_block_w), NOT filter_h — see the compute CTA above (filter_h over-counted on WH).
             {"reader_num_h_subblocks",
              act_subblock_h_ntiles * act_num_subblocks * (full_k_ntiles / act_block_w_ntiles)}},
        .hw_config =
            (device->arch() == tt::ARCH::QUASAR)
                ? m2::DataMovementHardwareConfig{
                      .config_2xx =
                          m2::DataMovementHardwareConfig::DataMovement2XXConfig{
                              .disable_dfb_implicit_sync_for_all = true,
                          },
                  }
                : m2::DataMovementHardwareConfig{
                      .config_1xx =
                          m2::DataMovementHardwareConfig::DataMovement1XXConfig{
                              .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                              .noc = writer_mcast_noc,
                          },
                  },
    };

    // ---- Register kernels ----
    spec.kernels.push_back(std::move(reader_kernel_spec));
    if (build_out_drain) {
        spec.kernels.push_back(std::move(out_drain_spec));
    }
    // OPTION B / Program A has no weights/bias mcast: register only reader + compute (no writer kernels).
    if (!split_program_tilize_only) {
        spec.kernels.push_back(std::move(writer_sender_spec));
        if (create_writer_mcast_receiver) {
            spec.kernels.push_back(std::move(writer_receiver_spec));
        }
    }
    spec.kernels.push_back(std::move(compute_kernel_spec));

    // ---- Work units ----
    // reader + compute run on input_cores (height-sharded) / all_cores (block-sharded).  The writer
    // sender runs on mcast_sender_cores, the receiver on mcast_receiver_cores.  We emit one work unit per
    // kernel-placement set (the variant adapter realizes them).
    const CoreRangeSet reader_compute_cores = height_sharded ? input_cores : all_cores;
    // WorkUnitSpecs must have DISJOINT target_nodes; each lists ALL kernels that run on those nodes
    // (a kernel may appear in several WUs — its placement is the union of their nodes). A sender core
    // runs reader+compute+writer_sender; a receiver core runs reader+compute+writer_receiver; any
    // remaining reader/compute cores (block-sharded: output cores outside input_cores) run reader+compute.
    if (split_program_tilize_only) {
        // OPTION B / Program A: reader + compute (+ OUT-drain) only (no writer), across all reader/compute cores.
        m2::WorkUnitSpec wu{.name = "reader_compute", .target_nodes = reader_compute_cores};
        wu.kernels = {KERNEL_READER, KERNEL_COMPUTE};
        if (build_out_drain) {
            wu.kernels.push_back(KERNEL_OUT_DRAIN);
        }
        spec.work_units.push_back(std::move(wu));
    } else {
        {
            m2::WorkUnitSpec wu{.name = "sender", .target_nodes = mcast_sender_cores};
            wu.kernels = {KERNEL_READER, KERNEL_COMPUTE, KERNEL_WRITER_SENDER};
            spec.work_units.push_back(std::move(wu));
        }
        if (create_writer_mcast_receiver) {
            m2::WorkUnitSpec wu{.name = "receiver", .target_nodes = mcast_receiver_cores};
            wu.kernels = {KERNEL_READER, KERNEL_COMPUTE, KERNEL_WRITER_RECEIVER};
            spec.work_units.push_back(std::move(wu));
        }
        {
            CoreRangeSet reader_only_cores = reader_compute_cores.subtract(mcast_sender_cores);
            if (create_writer_mcast_receiver) {
                reader_only_cores = reader_only_cores.subtract(mcast_receiver_cores);
            }
            if (reader_only_cores.num_cores() > 0) {
                m2::WorkUnitSpec wu{.name = "reader_compute", .target_nodes = reader_only_cores};
                wu.kernels = {KERNEL_READER, KERNEL_COMPUTE};
                spec.work_units.push_back(std::move(wu));
            }
        }
    }

    // ============================================================================
    //  ProgramRunArgs
    // ============================================================================
    m2::ProgramRunArgs run_args;

    // ---- Reader RTAs ----
    m2::KernelRunArgs reader_run_args{.kernel = KERNEL_READER};
    populate_reader_runtime_args(
        reader_run_args,
        block_sharded,
        transpose_mcast,
        is_conv_1d_depthwise_conv,
        in_num_cores_x,
        in_num_cores_y,
        num_cores_x,
        num_cores_y,
        device,
        reader_noc,
        all_cores,
        input_cores,
        output_cores,
        top_left_core_physical);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));

    // ---- Writer SENDER RTAs ----
    // OPTION B / Program A registers no writer kernels, so emit no writer run-args for it.
    if (!split_program_tilize_only) {
        m2::KernelRunArgs writer_sender_run_args{.kernel = KERNEL_WRITER_SENDER};
        populate_writer_sender_runtime_args(
            writer_sender_run_args,
            mcast_sender_cores,
            input_cores,
            output_cores,
            populate_skipped_work_cores,
            block_sharded,
            transpose_mcast,
            has_bias,
            per_core_out_matrix_width_ntiles,
            bias_ntiles,
            num_cores_x,
            num_cores_y,
            total_active_num_cores,
            total_num_cores,
            device,
            writer_mcast_noc,
            top_left_core_physical,
            top_left_core_plus_one_physical,
            bottom_right_core_physical);
        run_args.kernel_run_args.push_back(std::move(writer_sender_run_args));
    }  // if (!split_program_tilize_only) — writer SENDER RTAs

    // ---- Writer RECEIVER RTAs ----
    if (create_writer_mcast_receiver && !split_program_tilize_only) {
        m2::KernelRunArgs writer_receiver_run_args{.kernel = KERNEL_WRITER_RECEIVER};
        populate_writer_receiver_runtime_args(
            writer_receiver_run_args,
            mcast_receiver_cores,
            input_cores,
            block_sharded,
            transpose_mcast,
            num_cores_x,
            device,
            top_left_core_physical);
        run_args.kernel_run_args.push_back(std::move(writer_receiver_run_args));
    }

    // ---- Compute RTAs ----
    m2::KernelRunArgs compute_run_args{.kernel = KERNEL_COMPUTE};
    populate_compute_runtime_args(
        compute_run_args, check_skip_compute, is_conv_1d_depthwise_conv, transpose_mcast, all_cores, output_cores);
    run_args.kernel_run_args.push_back(std::move(compute_run_args));

    // OPTION B / Program A OUT-drain: no per-node runtime args (all block counts are compile-time).
    if (build_out_drain) {
        run_args.kernel_run_args.push_back(m2::KernelRunArgs{.kernel = KERNEL_OUT_DRAIN});
    }

    // ---- Op-owned tensors ----
    std::vector<tt::tt_metal::MeshTensor> op_owned_tensors;
    op_owned_tensors.reserve(1);
    op_owned_tensors.push_back(std::move(reader_indices_mesh_tensor));
    const tt::tt_metal::MeshTensor& reader_indices_owned = op_owned_tensors[0];

    // ---- Tensor args ----
    run_args.tensor_args.emplace(TP_INPUT, std::cref(a.mesh_tensor()));
    run_args.tensor_args.emplace(TP_OUTPUT, std::cref(output.mesh_tensor()));
    // Program A declares no TP_WEIGHTS/TP_BIAS parameters (see tensor-parameter block above) — the run args
    // must match the declared parameters, so only pass them on the fused/matmul path.
    if (!split_program_tilize_only) {
        run_args.tensor_args.emplace(TP_WEIGHTS, std::cref(b.mesh_tensor()));
        if (has_bias) {
            run_args.tensor_args.emplace(TP_BIAS, std::cref(bias.value().mesh_tensor()));
        }
    }
    run_args.tensor_args.emplace(TP_READER_INDICES, std::cref(reader_indices_owned));

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
        .op_owned_tensors = std::move(op_owned_tensors),
    };
}

}  // namespace ttnn::prim::qsr

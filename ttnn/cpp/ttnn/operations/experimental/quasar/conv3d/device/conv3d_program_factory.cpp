// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <functional>
#include "conv3d_program_factory.hpp"
#include "conv3d_device_operation_types.hpp"
#include "kernels/conv3d_gather_tuning.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/cb_utils.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include <algorithm>
#include <array>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <hostdevcommon/common_values.hpp>

namespace ttnn::experimental::prim::qsr {

namespace mcast = ttnn::kernel_lib::host;

// Largest divisor of n that is <= cap. Always returns at least 1.
static uint32_t largest_divisor_up_to(uint32_t n, uint32_t cap) {
    for (uint32_t d = std::min(n, cap); d >= 1; d--) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

Conv3dCbGeometry derive_cb_geometry(const Conv3dParams& operation_attributes, const Conv3dInputs& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& config = operation_attributes.config;
    Conv3dCbGeometry g;

    const uint32_t C_in = input_tensor.logical_shape()[4];
    const uint32_t padded_C_out = tt::round_up(operation_attributes.output_channels, tt::constants::TILE_WIDTH);
    const uint32_t C_out_block = config.C_out_block > 0 ? config.C_out_block : padded_C_out;
    const uint32_t C_in_block = config.C_in_block > 0 ? config.C_in_block : C_in;
    const uint32_t patch_size = operation_attributes.kernel_size[0] * operation_attributes.kernel_size[1] *
                                operation_attributes.kernel_size[2] * C_in_block;
    const uint32_t num_patches = config.T_out_block * config.H_out_block * config.W_out_block;
    g.C_in_num_blocks = tt::div_up(C_in, C_in_block);
    g.matmul_M_t = tt::div_up(num_patches, tt::constants::TILE_HEIGHT);
    g.matmul_K_t = tt::div_up(patch_size, tt::constants::TILE_WIDTH);
    g.matmul_N_t = tt::div_up(C_out_block, tt::constants::TILE_WIDTH);

    const auto data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const uint32_t dtype_bytes = input_tensor.element_size();
    g.tile_size = tt::tile_size(data_format);
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(input_tensor.device()->arch(), operation_attributes.compute_kernel_config);
    // fp32-exact output path: whenever the conv computes in fp32 with fp32 dest, the tail (bias add, untilize,
    // and -- with multiple C_in blocks -- the partial reduction) reads its fp32 tiles back through
    // UnpackToDestFp32 + SFPU instead of the TF32-rounding Src path.
    g.use_fp32_exact = fp32_dest_acc_en && data_format == tt::DataFormat::Float32;
    // fp32 partials whenever there are multiple C_in blocks and fp32 dest is enabled: no bf16 truncation
    // between C_in block partial sums.
    g.use_fp32_partials = fp32_dest_acc_en && g.C_in_num_blocks > 1;
    g.partial_tile_size = tt::tile_size(g.use_fp32_partials ? tt::DataFormat::Float32 : data_format);
    g.use_bias = tensor_args.bias_tensor.has_value();
    g.operand_split = config.enable_fp32_operand_split;

    g.padded_patch_size_bytes = tt::round_up(patch_size, tt::constants::TILE_WIDTH) * dtype_bytes;
    g.C_in_block_bytes = C_in_block * dtype_bytes;
    // vol2col_rm only needs TILE_HEIGHT pages since tilize consumes each row before the next is pushed;
    // double-buffered when num_patches is not tile-aligned, so reader pushes and compute tilize pops cannot
    // deadlock on the partial last row.
    g.vol2col_rm_pages = (num_patches % tt::constants::TILE_HEIGHT == 0)
                             ? std::min(num_patches, (uint32_t)tt::constants::TILE_HEIGHT)
                             : std::min(num_patches, 2 * tt::constants::TILE_HEIGHT);

    // Matmul subblock sizing. out_subblock_w fills the dst register row; out_subblock_h batches multiple
    // tile-rows per matmul call for weight reuse. On Wormhole B0 the matmul unit benefits from sub_h > 1
    // (preferred 2x4 subblock). On Blackhole the row-by-row fused tilize+matmul is faster with the current
    // row-major subblock layout, so keep sub_h = 1 with optimized blockings.
    const uint32_t dst_size = ttnn::get_dest_reg_count(operation_attributes.compute_kernel_config);
    const uint32_t out_subblock_w = std::min(g.matmul_N_t, dst_size);
    const bool scale_subblock_h =
        input_tensor.device()->arch() == tt::ARCH::WORMHOLE_B0 && out_subblock_w == g.matmul_N_t;
    g.out_subblock_h = scale_subblock_h ? largest_divisor_up_to(g.matmul_M_t, dst_size / out_subblock_w) : 1;

    g.in_row_size_bytes = input_tensor.buffer()->aligned_page_size();
    g.num_dram_banks = static_cast<uint32_t>(input_tensor.device()->num_dram_channels());
    TT_FATAL(g.num_dram_banks > 0, "Device must report at least one DRAM channel");
    g.input_is_dram_interleaved =
        input_tensor.buffer()->is_dram() &&
        input_tensor.buffer()->buffer_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
        !input_tensor.buffer()->buffer_distribution_spec().has_value();
    g.dram_read_alignment = tt::tt_metal::experimental::get_device_properties(*input_tensor.device()).dram_alignment();
    const bool input_pages_are_dram_read_aligned = g.in_row_size_bytes % g.dram_read_alignment == 0;
    const bool c_in_slice_is_dram_read_aligned = g.C_in_block_bytes % g.dram_read_alignment == 0;
    g.enable_dram_read_staging =
        g.input_is_dram_interleaved && input_pages_are_dram_read_aligned && !c_in_slice_is_dram_read_aligned;
    // The staged reader rounds the DRAM source down by at most alignment - 1 bytes and reads a full aligned
    // window. The scratch CB itself may only be L1-aligned, so reserve one extra alignment chunk to let the
    // kernel round its scratch base up safely.
    const uint32_t max_staged_dram_window_bytes =
        tt::round_up(g.C_in_block_bytes + g.dram_read_alignment - 1, g.dram_read_alignment);
    g.dram_read_scratch_page_bytes =
        g.enable_dram_read_staging ? max_staged_dram_window_bytes + g.dram_read_alignment : 0;
    // Logical-pad masking: opt-in. The per-device [h_start, w_start] offset page lands in a tiny CB.
    g.mask_mode = tensor_args.pad_offset_tensor.has_value() &&
                  (operation_attributes.logical_h_mask != 0 || operation_attributes.logical_w_mask != 0);
    g.pad_offset_page_bytes =
        g.mask_mode ? tt::round_up(2u * static_cast<uint32_t>(sizeof(uint32_t)), g.dram_read_alignment) : 0;

    // The prefetch shard covers the full receptive field span for one spatial block, including padding
    // positions: not capped at T_in/H_in/W_in, since padding positions outside the input are stored in the
    // shard (zero-filled or clamped) so that the gather can index without boundary checks.
    const auto& kernel = operation_attributes.kernel_size;
    const auto& stride = operation_attributes.stride;
    const auto& dilation = operation_attributes.dilation;
    const bool has_spatial_reuse = kernel[0] > 1 || kernel[1] > 1 || kernel[2] > 1;
    const bool has_no_dilation = dilation[0] == 1 && dilation[1] == 1 && dilation[2] == 1;
    const uint32_t W_shard_full = (config.W_out_block - 1) * stride[2] + kernel[2];
    if (has_spatial_reuse && has_no_dilation) {
        g.T_shard = (config.T_out_block - 1) * stride[0] + kernel[0];
        g.H_shard = (config.H_out_block - 1) * stride[1] + kernel[1];
        g.W_shard = W_shard_full;
        g.shard_positions = g.T_shard * g.H_shard * g.W_shard;
        g.shard_rows = g.T_shard * g.H_shard;
    }
    // Coalescing pays for a scratch L1 reorder pass; require enough columns to give each DRAM bank multiple
    // pages so the larger bank-local bursts amortize the extra L1 traffic.
    g.coalesced_candidate = g.input_is_dram_interleaved && g.C_in_num_blocks == 1 &&
                            g.C_in_block_bytes == g.in_row_size_bytes && W_shard_full >= 2 * g.num_dram_banks;
    return g;
}

Conv3dL1Plan plan_l1(const Conv3dCbGeometry& g, const Conv3dL1Budget& budget) {
    // The static circular buffers at a given out_subblock_h: every CB but the prefetch shard.
    auto static_cb_bytes_for = [&](uint32_t sub_h) -> uint32_t {
        uint32_t bytes = g.vol2col_rm_pages * g.padded_patch_size_bytes +     // vol2col_rm
                         sub_h * g.matmul_K_t * g.tile_size +                 // vol2col_tiled
                         g.matmul_K_t * g.matmul_N_t * g.tile_size +          // weight_tiled
                         g.matmul_M_t * g.matmul_N_t * g.partial_tile_size +  // matmul_interm (may be fp32)
                         g.matmul_M_t * g.matmul_N_t * g.tile_size +          // matmul_result_rm
                         g.dram_read_scratch_page_bytes + g.pad_offset_page_bytes;
        if (g.C_in_num_blocks > 1) {
            bytes += g.matmul_M_t * g.matmul_N_t * g.partial_tile_size + g.tile_size;  // reduction + worker_ack
            if (g.use_fp32_partials && g.use_fp32_exact) {
                bytes += g.matmul_M_t * g.matmul_N_t * g.partial_tile_size;  // reduction_acc
            }
        }
        if (g.use_bias) {
            bytes += g.matmul_N_t * g.tile_size;
        }
        if (g.operand_split) {
            bytes += 2 * sub_h * g.matmul_K_t * g.tile_size +
                     g.matmul_K_t * g.matmul_N_t * g.tile_size;  // x_hi, x_lo, weight_lo
        }
        return bytes;
    };

    Conv3dL1Plan plan;
    // Wormhole's sub_h scaling multiplies vol2col_tiled and, with the fp32 operand split, the x_hi/x_lo CBs by
    // out_subblock_h; blockings swept on Blackhole's larger L1 can overrun Wormhole's. Shrink sub_h toward 1
    // until the static CBs fit the planning budget; the prefetch shard below is budgeted from whatever is left.
    plan.out_subblock_h = g.out_subblock_h;
    while (plan.out_subblock_h > 1 && static_cb_bytes_for(plan.out_subblock_h) > budget.planning) {
        const uint32_t shrunk = largest_divisor_up_to(g.matmul_M_t, plan.out_subblock_h - 1);
        log_debug(
            tt::LogOp,
            "conv3d: static CBs at out_subblock_h={} ({} B) do not fit the {} B budget; trying {}",
            plan.out_subblock_h,
            static_cb_bytes_for(plan.out_subblock_h),
            budget.planning,
            shrunk);
        plan.out_subblock_h = shrunk;
    }

    // The loop stops at out_subblock_h=1 whether or not the CBs fit. A blocking whose static CBs cannot be
    // placed below the top of L1 at all fails here, where the message can say what was asked for, rather than at
    // enqueue where only the region clash is reported. One that fits the span but not the planning budget runs
    // with less than the headroom left for L1 buffers; nothing warns, and a clash with a live L1 buffer is
    // reported by the enqueue-time region check.
    plan.static_cb_bytes = static_cb_bytes_for(plan.out_subblock_h);
    TT_FATAL(
        plan.static_cb_bytes <= budget.span,
        "conv3d: the static circular buffers need {} B at out_subblock_h={} (M_t={}, K_t={}, N_t={}, C_in blocks={}) "
        "but only {} B of L1 lie above the allocator base; shrink the blocking (C_in_block, C_out_block, "
        "T/H/W_out_block)",
        plan.static_cb_bytes,
        plan.out_subblock_h,
        g.matmul_M_t,
        g.matmul_K_t,
        g.matmul_N_t,
        g.C_in_num_blocks,
        budget.span);

    // L1 pre-fetch buffer for kernels > 1x1x1 with no dilation: gathers the spatial receptive field from DRAM
    // once per spatial block, then vol2col reads from L1. Budget: what the static CBs leave of the planning
    // budget, capped; none when the static CBs already exceed it.
    constexpr uint32_t L1_PREFETCH_HARD_CAP = 500 * 1024;
    plan.l1_prefetch_max_bytes = plan.static_cb_bytes < budget.planning
                                     ? std::min(budget.planning - plan.static_cb_bytes, L1_PREFETCH_HARD_CAP)
                                     : 0;
    if (g.shard_positions == 0) {
        return plan;
    }
    const uint32_t shard_bytes = g.shard_positions * g.C_in_block_bytes;
    const uint32_t coalesced_scratch_row_bytes = g.W_shard * g.C_in_block_bytes;
    const uint32_t coalesced_scratch_rows_fit =
        (coalesced_scratch_row_bytes > 0 && shard_bytes < plan.l1_prefetch_max_bytes)
            ? (plan.l1_prefetch_max_bytes - shard_bytes) / coalesced_scratch_row_bytes
            : 0;
    const uint32_t coalesced_scratch_rows_candidate =
        g.coalesced_candidate ? std::min(g.shard_rows, coalesced_scratch_rows_fit) : 0;
    // Keep at least one row per DRAM bank in scratch when possible; smaller batches underfill the coalesced
    // gather and tend to lose to the direct reader after the L1 reorder cost.
    const uint32_t coalesced_scratch_rows_min = g.coalesced_candidate ? std::min(g.shard_rows, g.num_dram_banks) : 0;
    const uint32_t shard_bytes_with_coalesced_scratch =
        (g.shard_positions + coalesced_scratch_rows_candidate * g.W_shard) * g.C_in_block_bytes;
    if (shard_bytes <= plan.l1_prefetch_max_bytes) {
        plan.prefetch_shard = true;
        const bool coalesced = g.coalesced_candidate &&
                               coalesced_scratch_rows_candidate >= coalesced_scratch_rows_min &&
                               shard_bytes_with_coalesced_scratch <= plan.l1_prefetch_max_bytes;
        plan.coalesced_scratch_rows = coalesced ? coalesced_scratch_rows_candidate : 0;
    }
    return plan;
}

Conv3dL1Budget conv3d_l1_cb_budget(const tt::tt_metal::IDevice* device) {
    // Circular buffers are placed upward from the allocator's L1 base and L1 buffers are allocated downward
    // from the top of L1. The plan keeps a fixed headroom below the top for the L1 buffers that are live when
    // the program runs (sharded operands of neighbouring ops, CCL and semaphore buffers). The budget is a
    // function of the device configuration only: the program cache keys on the attributes and the tensor
    // specs, and a traced program replays under whatever L1 state exists then, so a plan drawn from the live
    // allocator frontier at create time would describe neither.
    Conv3dL1Budget budget;
    budget.span = static_cast<uint32_t>(
        device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1));
    TT_FATAL(
        budget.span > L1_TENSOR_HEADROOM,
        "conv3d: {} B of L1 above the allocator base cannot hold the {} B headroom for L1 buffers",
        budget.span,
        L1_TENSOR_HEADROOM);
    budget.planning = budget.span - L1_TENSOR_HEADROOM;
    return budget;
}

Conv3dL1Plan select_l1_plan(const Conv3dParams& operation_attributes, const Conv3dInputs& tensor_args) {
    return plan_l1(
        derive_cb_geometry(operation_attributes, tensor_args), conv3d_l1_cb_budget(tensor_args.input_tensor.device()));
}

ttnn::device_operation::ProgramArtifacts Conv3dProgramFactory::create_program_artifacts(
    const Conv3dParams& operation_attributes, const Conv3dInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace tt::tt_metal;

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& weight_tensor = tensor_args.weight_tensor;
    const auto& bias_tensor = tensor_args.bias_tensor;
    const auto& output_tensor = tensor_return_value;

    // Extract config from operation_attributes
    const auto& config = operation_attributes.config;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;

    // The CB sizes and the L1 plan. Both follow from the attributes, the tensor specs and the device
    // configuration, like the program cache key, so a cached program is the one this call would build.
    const Conv3dCbGeometry geometry = derive_cb_geometry(operation_attributes, tensor_args);
    const Conv3dL1Plan plan = plan_l1(geometry, conv3d_l1_cb_budget(input_tensor.device()));

    auto grid_size = config.compute_with_storage_grid_size;
    auto core_grid = CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    auto num_cores = core_grid.size();
    auto input_tensor_shape = input_tensor.logical_shape();
    uint32_t N = input_tensor_shape[0];
    uint32_t T_in = input_tensor_shape[1];
    uint32_t H_in = input_tensor_shape[2];
    uint32_t W_in = input_tensor_shape[3];
    uint32_t C_in = input_tensor_shape[4];
    auto [T_out, H_out, W_out] = detail::compute_output_dims(
        T_in,
        H_in,
        W_in,
        operation_attributes.padding,
        operation_attributes.stride,
        operation_attributes.kernel_size,
        operation_attributes.dilation);
    uint32_t C_out = operation_attributes.output_channels;
    uint32_t padded_C_out = tt::round_up(C_out, tt::constants::TILE_WIDTH);

    auto data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    auto dtype_bytes = input_tensor.element_size();
    auto tile_size = tt::tile_size(data_format);

    bool use_bias = bias_tensor.has_value();

    // Extract compute kernel config early (needed for CB format decisions)
    [[maybe_unused]] auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(input_tensor.device()->arch(), compute_kernel_config);

    /* Shapes/sizes needed in the kernel
        Reader does volume2column to convert some `T_block x H_block x W_block` of activation
        to `T_block x H_block x W_block, kD x kH x kW x C_in` patches.
        Compute takes this `num_patches x patch_size` CB and tilizes it.

        Writer reads the weights of size `kD x kH x kW x C_in, C_out`, tilized.
        Writer reads the bias of size `1, C_out`, tilized.
        Compute runs matmul on `patches @ kernel` and adds bias.
        Compute untilizes the result.
        Writer writes the result to the output tensor.


    Padding/tilizing constraints:
        - ceil(num_patches / TILE_HEIGHT) is number of tile rows of matmul
        - `kD x kH x kW x C_in` of the kernel weight is padded to tile size (since it's tilized)
            and must be padded with zeros so the MM result is correct.
    */

    // If C_out_block is set, use it. Otherwise, use the full number of output channels.
    uint32_t C_out_block = config.C_out_block > 0 ? config.C_out_block : padded_C_out;
    uint32_t C_in_block = config.C_in_block > 0 ? config.C_in_block : C_in;

    uint32_t patch_size = operation_attributes.kernel_size[0] * operation_attributes.kernel_size[1] *
                          operation_attributes.kernel_size[2] * C_in_block;
    uint32_t padded_patch_size = tt::round_up(patch_size, tt::constants::TILE_WIDTH);
    uint32_t num_patches = config.T_out_block * config.H_out_block * config.W_out_block;

    uint32_t C_in_num_blocks = tt::div_up(C_in, C_in_block);
    TT_FATAL(C_in_num_blocks * C_in_block == C_in, "C_in_num_blocks * C_in_block must equal C_in");
    uint32_t C_out_num_blocks = tt::div_up(padded_C_out, C_out_block);
    TT_FATAL(
        C_out_num_blocks * C_out_block == padded_C_out,
        "C_out_num_blocks * C_out_block must equal padded_C_out ({}). Got C_out_num_blocks={}, C_out_block={}.",
        padded_C_out,
        C_out_num_blocks,
        C_out_block);

    const uint32_t matmul_M_t = geometry.matmul_M_t;
    const uint32_t matmul_K_t = geometry.matmul_K_t;
    const uint32_t matmul_N_t = geometry.matmul_N_t;

    // Matmul subblock sizing is derive_cb_geometry's; out_subblock_h is the plan's, after the L1 shrink.
    const uint32_t dst_size = ttnn::get_dest_reg_count(compute_kernel_config);
    const uint32_t out_subblock_w = std::min(matmul_N_t, dst_size);
    const uint32_t out_subblock_h = plan.out_subblock_h;
    const uint32_t output_write_bytes_per_transaction = C_out_block * dtype_bytes;
    const bool small_output_write_transactions =
        output_write_bytes_per_transaction <= tt::constants::TILE_WIDTH * dtype_bytes;
    const bool enable_streaming_output = C_in_num_blocks == 1 && matmul_M_t > 1 && small_output_write_transactions;

    uint32_t num_patches_tile_padded = tt::round_up(num_patches, tt::constants::TILE_HEIGHT);

    uint32_t patch_size_bytes = patch_size * dtype_bytes;                // bytes of actual data per patch row
    uint32_t padded_patch_size_bytes = padded_patch_size * dtype_bytes;  // bytes per CB page (tile-aligned)
    uint32_t patch_pad_bytes = padded_patch_size_bytes - patch_size_bytes;
    uint32_t C_out_block_bytes = C_out_block * dtype_bytes;  // bytes per output channel row
    uint32_t C_in_block_bytes = C_in_block * dtype_bytes;    // bytes per input channel row

    log_debug(tt::LogOp, "Block sizes:");
    log_debug(tt::LogOp, "  T_out_block: {}", config.T_out_block);
    log_debug(tt::LogOp, "  H_out_block: {}", config.H_out_block);
    log_debug(tt::LogOp, "  W_out_block: {}", config.W_out_block);
    log_debug(tt::LogOp, "  C_out_block: {}", C_out_block);
    log_debug(tt::LogOp, "  C_out_num_blocks: {}", C_out_num_blocks);
    log_debug(tt::LogOp, "Patch size: {}", patch_size);
    log_debug(tt::LogOp, "Num patches: {}", num_patches);
    log_debug(tt::LogOp, "Patch size bytes: {}", patch_size_bytes);
    log_debug(tt::LogOp, "C_out block bytes: {}", C_out_block_bytes);
    log_debug(tt::LogOp, "Num patches tile padded: {}", num_patches_tile_padded);
    log_debug(tt::LogOp, "Matmul M_t: {}", matmul_M_t);
    log_debug(tt::LogOp, "Matmul K_t: {}", matmul_K_t);
    log_debug(tt::LogOp, "Matmul N_t: {}", matmul_N_t);

    // ---- Resource names ----
    const DFBSpecName VOL2COL_RM{"vol2col_rm"};
    const DFBSpecName VOL2COL_TILED{"vol2col_tiled"};
    const DFBSpecName WEIGHT_TILED{"weight_tiled"};
    const DFBSpecName INTERM{"interm"};
    const DFBSpecName RESULT_RM{"result_rm"};
    const DFBSpecName REDUCTION{"reduction"};
    const DFBSpecName PARTIALS_READY{"partials_ready"};
    const DFBSpecName WORKER_ACK{"worker_ack"};
    const DFBSpecName REDUCTION_ACC{"reduction_acc"};
    const DFBSpecName BIAS_TILED{"bias_tiled"};
    const DFBSpecName X_HI{"x_hi"};
    const DFBSpecName X_LO{"x_lo"};
    const DFBSpecName WEIGHT_LO_TILED{"weight_lo_tiled"};
    const ScratchpadSpecName DRAM_READ_SCRATCH{"dram_read_scratch"};
    const ScratchpadSpecName PAD_OFFSET_SCRATCH{"pad_offset_scratch"};
    const ScratchpadSpecName INPUT_SHARD{"input_shard"};
    const SemaphoreSpecName REDUCTION_SEM{"reduction"};
    const TensorParamName INPUT{"input"};
    const TensorParamName HALO{"halo"};
    const TensorParamName PAD_OFFSET{"pad_offset"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName WEIGHT{"weight"};
    const TensorParamName BIAS{"bias"};
    const TensorParamName WEIGHT_LO{"weight_lo"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};

    // Fused tilize+matmul: compute tilizes row-by-row but batches out_subblock_h tile-rows before each matmul
    // call, so vol2col_tiled needs out_subblock_h*K_t tiles instead of the full M_t*K_t. The page counts, the
    // fp32 flags and the sub_h shrink that keeps the static CBs inside L1 are derive_cb_geometry's / plan_l1's.
    const uint32_t vol2col_rm_pages = geometry.vol2col_rm_pages;
    const bool use_fp32_exact = geometry.use_fp32_exact;
    const bool use_fp32_partials = geometry.use_fp32_partials;
    auto partial_data_format = use_fp32_partials ? tt::DataFormat::Float32 : data_format;
    const uint32_t partial_tile_size = geometry.partial_tile_size;
    const uint32_t output_tiles = matmul_M_t * matmul_N_t;
    const bool has_reduction = C_in_num_blocks > 1;
    const bool use_reduction_acc = use_fp32_partials && use_fp32_exact;

    // NOTE: Most kernels create RM CB with tile_size pages and num_tile number of pages.
    // Using stick pages led to PCC issues. untilize writes padded rows, so result_rm holds whole tiles.
    Group<DataflowBufferSpec> dataflow_buffers = {
        {.unique_id = VOL2COL_RM,
         .entry_size = padded_patch_size_bytes,
         .num_entries = vol2col_rm_pages,
         .data_format_metadata = data_format},
        {.unique_id = VOL2COL_TILED,
         .entry_size = tile_size,
         .num_entries = out_subblock_h * matmul_K_t,
         .data_format_metadata = data_format},
        {.unique_id = WEIGHT_TILED,
         .entry_size = tile_size,
         .num_entries = matmul_K_t * matmul_N_t,
         .data_format_metadata = data_format},
        {.unique_id = INTERM,
         .entry_size = partial_tile_size,
         .num_entries = output_tiles,
         .data_format_metadata = partial_data_format,
         .advanced_options = {.alias_with = has_reduction ? Group<DFBSpecName>{PARTIALS_READY} : Group<DFBSpecName>{}}},
        {.unique_id = RESULT_RM,
         .entry_size = tile_size,
         .num_entries = output_tiles,
         .data_format_metadata = data_format},
    };
    if (has_reduction) {
        // Multi-core reduction step: each core computes a partial sum, then they reduce
        // Use same format as partials CB so reduction adds matching formats
        dataflow_buffers.push_back(
            {.unique_id = REDUCTION,
             .entry_size = partial_tile_size,
             .num_entries = output_tiles,
             .data_format_metadata = partial_data_format});
        dataflow_buffers.push_back(
            {.unique_id = WORKER_ACK, .entry_size = tile_size, .num_entries = 1, .data_format_metadata = data_format});
        // A worker's compute tells its writer that the partials in interm are ready by pushing partials_ready; a
        // reducer's writer reads a worker's partials at the base of partials_ready, which is interm's base.
        dataflow_buffers.push_back(
            {.unique_id = PARTIALS_READY,
             .entry_size = partial_tile_size,
             .num_entries = output_tiles,
             .data_format_metadata = partial_data_format,
             .advanced_options = {.alias_with = {INTERM}}});
    }

    // fp32 running-partial accumulator for the exact reduction (see reduce_block_fp32_sfpu in
    // the compute kernel); avoids round-tripping the running partial through the interm CB.
    if (use_reduction_acc) {
        dataflow_buffers.push_back(
            {.unique_id = REDUCTION_ACC,
             .entry_size = partial_tile_size,
             .num_entries = output_tiles,
             .data_format_metadata = partial_data_format});
    }

    if (use_bias) {
        dataflow_buffers.push_back(
            {.unique_id = BIAS_TILED,
             .entry_size = tile_size,
             .num_entries = matmul_N_t,
             .data_format_metadata = data_format});
    }

    const bool operand_split = config.enable_fp32_operand_split;
    TT_FATAL(
        !operand_split || (use_fp32_exact && tensor_args.weight_lo_tensor.has_value()),
        "enable_fp32_operand_split needs float32 data with fp32 dest accumulation and a weight_lo_tensor");
    if (operand_split) {
        for (const auto& name : {X_HI, X_LO}) {
            dataflow_buffers.push_back(
                {.unique_id = name,
                 .entry_size = tile_size,
                 .num_entries = out_subblock_h * matmul_K_t,
                 .data_format_metadata = data_format});
        }
        dataflow_buffers.push_back(
            {.unique_id = WEIGHT_LO_TILED,
             .entry_size = tile_size,
             .num_entries = matmul_K_t * matmul_N_t,
             .data_format_metadata = data_format});
    }

    log_debug(
        tt::LogOp,
        "CB vol2col_rm: page_size={} bytes (padded from {}), num_pages={}",
        padded_patch_size_bytes,
        patch_size_bytes,
        vol2col_rm_pages);
    log_debug(tt::LogOp, "CB vol2col_tiled: page_size={} bytes, num_pages={}", tile_size, out_subblock_h * matmul_K_t);
    log_debug(tt::LogOp, "CB weight_tiled: page_size={} bytes, num_pages={}", tile_size, matmul_K_t * matmul_N_t);
    log_debug(
        tt::LogOp, "CB matmul_interm_tiled: page_size={} bytes, num_pages={}", tile_size, matmul_M_t * matmul_N_t);
    log_debug(tt::LogOp, "CB matmul_result_rm: page_size={} bytes, num_pages={}", tile_size, matmul_M_t * matmul_N_t);

    bool is_padding_zeros = operation_attributes.padding_mode == "zeros";
    // validate() fatals on a halo buffer with any other padding mode, so presence is the whole test.
    const bool halo_mode = tensor_args.halo_buffer.has_value();
    // Logical-pad masking (opt-in) and the reader's DRAM read staging are derive_cb_geometry's.
    const bool mask_mode = geometry.mask_mode;

    const uint32_t in_row_size_bytes = geometry.in_row_size_bytes;
    uint32_t out_row_size_bytes = output_tensor.buffer()->aligned_page_size();

    // The reader's private L1: the DRAM read staging page, the pad-offset landing page and the input shard.
    Group<ScratchpadSpec> scratchpads;
    const uint32_t device_num_dram_banks = geometry.num_dram_banks;
    const uint32_t dram_read_alignment = geometry.dram_read_alignment;
    const bool enable_dram_read_staging = geometry.enable_dram_read_staging;
    const uint32_t dram_read_scratch_page_bytes = geometry.dram_read_scratch_page_bytes;
    if (enable_dram_read_staging) {
        scratchpads.push_back({.unique_id = DRAM_READ_SCRATCH, .size_per_node = dram_read_scratch_page_bytes});
    }

    // Tiny landing page for the per-device [h_start, w_start] offset page (mask mode only).
    if (mask_mode) {
        scratchpads.push_back({.unique_id = PAD_OFFSET_SCRATCH, .size_per_node = geometry.pad_offset_page_bytes});
    }

    // L1 pre-fetch buffer for kernels > 1x1x1 with no dilation: gathers the spatial receptive field from DRAM
    // once per spatial block, then vol2col reads from L1. Whether it exists, and how many rows of
    // coalesced-read scratch it carries, is the plan's decision (plan_l1).
    const uint32_t W_shard_full_for_coalesce =
        (config.W_out_block - 1) * operation_attributes.stride[2] + operation_attributes.kernel_size[2];
    const uint32_t coalesced_read_row_bytes = C_in_block_bytes;

    uint32_t T_shard_max = 0;
    uint32_t H_shard_max = 0;
    uint32_t W_shard_max = 0;
    bool enable_coalesced_shard_reads = false;
    uint32_t coalesced_scratch_rows = 0;

    if (geometry.shard_positions > 0) {
        T_shard_max = geometry.T_shard;
        H_shard_max = geometry.H_shard;
        W_shard_max = geometry.W_shard;
        const uint32_t shard_bytes = geometry.shard_positions * C_in_block_bytes;
        if (plan.prefetch_shard) {
            coalesced_scratch_rows = plan.coalesced_scratch_rows;
            enable_coalesced_shard_reads = coalesced_scratch_rows > 0;
            const uint32_t shard_positions_alloc = geometry.shard_positions + coalesced_scratch_rows * W_shard_max;
            const uint32_t shard_bytes_alloc = shard_positions_alloc * C_in_block_bytes;
            scratchpads.push_back({.unique_id = INPUT_SHARD, .size_per_node = shard_bytes_alloc});

            log_debug(
                tt::LogOp,
                "L1 prefetch: T_shard_max={}, H_shard_max={}, W_shard_max={}, shard_positions={}, "
                "scratch_positions={}, shard_bytes={}",
                T_shard_max,
                H_shard_max,
                W_shard_max,
                geometry.shard_positions,
                coalesced_scratch_rows * W_shard_max,
                shard_bytes_alloc);
        } else {
            log_debug(
                tt::LogOp,
                "L1 prefetch shard ({} bytes) exceeds limit ({} bytes), falling back to direct reader",
                shard_bytes,
                plan.l1_prefetch_max_bytes);
            T_shard_max = 0;
            H_shard_max = 0;
            W_shard_max = 0;
        }
    }

    const uint32_t coalesced_max_chunk_bytes =
        enable_coalesced_shard_reads
            ? tt::div_up(W_shard_full_for_coalesce, device_num_dram_banks) * coalesced_read_row_bytes
            : 0;

    log_debug(tt::LogOp, "Input tensor shape: N={}, T={}, H={}, W={}, C={}", N, T_in, H_in, W_in, C_in);
    log_debug(tt::LogOp, "Output tensor shape: T={}, H={}, W={}, C={}", T_out, H_out, W_out, C_out);
    log_debug(
        tt::LogOp,
        "Kernel size: {}x{}x{}",
        operation_attributes.kernel_size[0],
        operation_attributes.kernel_size[1],
        operation_attributes.kernel_size[2]);
    log_debug(
        tt::LogOp,
        "Stride: {}x{}x{}",
        operation_attributes.stride[0],
        operation_attributes.stride[1],
        operation_attributes.stride[2]);
    log_debug(
        tt::LogOp,
        "Dilation: {}x{}x{}",
        operation_attributes.dilation[0],
        operation_attributes.dilation[1],
        operation_attributes.dilation[2]);
    log_debug(
        tt::LogOp,
        "Padding: {}x{}x{}",
        operation_attributes.padding[0],
        operation_attributes.padding[1],
        operation_attributes.padding[2]);
    log_debug(tt::LogOp, "Groups: {}", operation_attributes.groups);
    log_debug(tt::LogOp, "Patch size: {}", patch_size);
    log_debug(tt::LogOp, "Input row size (bytes): {}", in_row_size_bytes);
    log_debug(tt::LogOp, "Output row size (bytes): {}", out_row_size_bytes);
    log_debug(tt::LogOp, "Data format: {}", data_format);
    log_debug(
        tt::LogOp,
        "Coalesced shard reads: enable={}, dram_banks={}, W_shard_full={}, scratch_rows={}, read_row_bytes={}, "
        "max_chunk_bytes={}, streaming_output={}, out_subblock={}x{}",
        enable_coalesced_shard_reads,
        device_num_dram_banks,
        W_shard_full_for_coalesce,
        coalesced_scratch_rows,
        coalesced_read_row_bytes,
        coalesced_max_chunk_bytes,
        enable_streaming_output,
        out_subblock_h,
        out_subblock_w);
    log_debug(
        tt::LogOp,
        "DRAM read staging: enable={}, alignment={}, scratch_page_bytes={}",
        enable_dram_read_staging,
        dram_read_alignment,
        dram_read_scratch_page_bytes);

    /**
     * Compute parallelism for multi-core.
     * We now parallelize across C_in as the outermost dimension, followed by
     * C_out, T_out, H_out, and W_out dimensions. Cores working on the same output block
     * but different C_in ranges will need to synchronize for reduction.
     */

    // Calculate number of blocks along each dimension
    uint32_t T_out_blocks = tt::div_up(T_out, config.T_out_block);
    uint32_t H_out_blocks = tt::div_up(H_out, config.H_out_block);
    uint32_t W_out_blocks = tt::div_up(W_out, config.W_out_block);

    // Define parallelization factors for each dimension
    // C_in is the outermost parallelization dimension
    uint32_t c_in_parallel_factor = std::min(C_in_num_blocks, (uint32_t)num_cores);

    // Remaining cores per output block
    uint32_t cores_per_output = std::max(1u, (uint32_t)(num_cores / c_in_parallel_factor));

    // Distribute output parallelism across dimensions
    uint32_t c_out_parallel_factor = std::min(C_out_num_blocks, cores_per_output);
    uint32_t remaining_parallel = cores_per_output / c_out_parallel_factor;

    uint32_t t_out_parallel_factor = std::min(T_out_blocks, remaining_parallel);
    remaining_parallel = remaining_parallel / t_out_parallel_factor;

    uint32_t h_out_parallel_factor = std::min(H_out_blocks, remaining_parallel);
    remaining_parallel = remaining_parallel / h_out_parallel_factor;

    uint32_t w_out_parallel_factor = std::min(W_out_blocks, remaining_parallel);

    // Calculate total output blocks that will be processed in parallel
    uint32_t total_output_parallel =
        c_out_parallel_factor * t_out_parallel_factor * h_out_parallel_factor * w_out_parallel_factor;

    // Verify parallelization is valid
    TT_FATAL(
        c_in_parallel_factor * total_output_parallel <= num_cores,
        "Parallelism must not exceed number of cores. Got {}, expected at most {}.",
        c_in_parallel_factor * total_output_parallel,
        num_cores);

    log_debug(tt::LogOp, "Parallelization scheme:");
    log_debug(tt::LogOp, "C_in_num_blocks: {}, C_in_parallel_factor: {}", C_in_num_blocks, c_in_parallel_factor);
    log_debug(tt::LogOp, "C_out_parallel_factor: {}", c_out_parallel_factor);
    log_debug(tt::LogOp, "T_out_parallel_factor: {}", t_out_parallel_factor);
    log_debug(tt::LogOp, "H_out_parallel_factor: {}", h_out_parallel_factor);
    log_debug(tt::LogOp, "W_out_parallel_factor: {}", w_out_parallel_factor);
    log_debug(tt::LogOp, "Total output parallel blocks: {}", total_output_parallel);

    // Calculate blocks per core using ceiling division
    const uint32_t c_in_per_core = tt::div_up(C_in_num_blocks, c_in_parallel_factor);

    // When c_in_per_core > 1, a single core processes multiple C_in blocks sequentially.
    // The writer overwrites (not accumulates) each block's output at the same DRAM address,
    // and the bias is re-added on each iteration. Until the kernel supports accumulation
    // across C_in blocks on a single core, restrict to 1 block per core.
    TT_FATAL(
        c_in_per_core == 1,
        "Each core must handle exactly 1 C_in block, but got c_in_per_core={}. "
        "C_in_num_blocks={}, c_in_parallel_factor={}, num_cores={}",
        c_in_per_core,
        C_in_num_blocks,
        c_in_parallel_factor,
        num_cores);

    const uint32_t c_out_per_core = tt::div_up(C_out_num_blocks, c_out_parallel_factor);
    const uint32_t t_out_per_core = tt::div_up(T_out_blocks, t_out_parallel_factor);
    const uint32_t h_out_per_core = tt::div_up(H_out_blocks, h_out_parallel_factor);
    const uint32_t w_out_per_core = tt::div_up(W_out_blocks, w_out_parallel_factor);

    // Weight groups have the same (C_in, C_out) slice. Prefer one full-width row strip per
    // group when all strips fit; otherwise pack active assignments consecutively in row-major
    // order. The family chooses the transport from the resulting logical receiver sets.
    // Ceiling-sized chunks can leave empty spatial partitions, so placement uses active counts.
    auto active_slots = [](uint32_t blocks, uint32_t factor) { return tt::div_up(blocks, tt::div_up(blocks, factor)); };
    const uint32_t group_size = active_slots(T_out_blocks, t_out_parallel_factor) *
                                active_slots(H_out_blocks, h_out_parallel_factor) *
                                active_slots(W_out_blocks, w_out_parallel_factor);
    const uint32_t num_groups = c_in_parallel_factor * c_out_parallel_factor;
    const bool share_weights = group_size > 1 && !operand_split;
    const uint32_t rows_per_group = tt::div_up(group_size, (uint32_t)grid_size.x);
    const bool place_in_rectangles = share_weights && (uint64_t)num_groups * rows_per_group <= grid_size.y;
    log_debug(
        tt::LogOp,
        "Weight placement: row_strips={}, active group_size={}, num_groups={}",
        place_in_rectangles,
        group_size,
        num_groups);

    // Trid-ring depth for gather_rows_to_shard.  Per-shape autotune (see
    // conv3d_trid_pipeline_findings.md).  Cutoff constants live in
    // kernels/conv3d_gather_tuning.hpp so the kernel-side per-call fast-path stays
    // pinned to the same numbers.  Two data-movement metrics gate the ring:
    //
    //   1. Reader-vs-compute balance — bytes per matmul tile op:
    //      intensity = T_shard * H_shard * W_shard * C_in_block_bytes / (M_t * K_t * N_t)
    //      Below kGatherIntensityCutoffBytes the kernel is compute-bound; ring overhead
    //      exceeds reader gain.
    //
    //   2. Representative gather burst size — reads per inner gather:
    //      inner_burst = T_shard * W_shard
    //      Below kGatherInnerBurstCutoff the host does not compile ring support. The
    //      reader still applies the stricter 2 * selected_trid_depth per-call guard
    //      before using the ring, so small edge gathers fall back to a single barrier.
    //
    // When either threshold fails, gather_trids = 0 and all ring code in the kernel is
    // constexpr-elided.
    const uint32_t k_T = operation_attributes.kernel_size[0];
    const uint32_t k_H = operation_attributes.kernel_size[1];
    const uint32_t k_W = operation_attributes.kernel_size[2];
    const uint32_t T_shard = (config.T_out_block - 1) * operation_attributes.stride[0] + k_T;
    const uint32_t H_shard = (config.H_out_block - 1) * operation_attributes.stride[1] + k_H;
    const uint32_t W_shard = (config.W_out_block - 1) * operation_attributes.stride[2] + k_W;
    const uint64_t reader_bytes_per_block = static_cast<uint64_t>(T_shard) * H_shard * W_shard * C_in_block_bytes;
    const uint64_t matmul_tiles = static_cast<uint64_t>(matmul_M_t) * matmul_K_t * matmul_N_t;
    const uint64_t bytes_per_tile = matmul_tiles == 0 ? 0 : (reader_bytes_per_block / matmul_tiles);
    const uint32_t inner_gather_burst = T_shard * W_shard;
    // Adaptive depth: shapes with inner_burst >= kGatherTridDepthHigh fill the deeper
    // ring; smaller bursts that still clear the lower cutoff use the shallower ring
    // (depth-8 drain on a small burst would barrier-on-(i-N) before earlier reads
    // had time to drain — same anti-pattern that the cutoff guards against, just at
    // a finer granularity). Below the lower cutoff or below the intensity floor,
    // ring is fully off.
    const bool intensity_pass = bytes_per_tile >= conv3d_gather_tuning::kGatherIntensityCutoffBytes;
    // Scratch-backed reader modes already issue larger or serialized reads; the trid ring
    // only affects fallback edge gathers there and measured as overhead.
    const bool gather_trid_ring_allowed = !enable_coalesced_shard_reads && !enable_dram_read_staging;
    uint32_t gather_trids = 0;
    if (gather_trid_ring_allowed && intensity_pass) {
        if (inner_gather_burst >= conv3d_gather_tuning::kGatherTridDepthHigh) {
            gather_trids = conv3d_gather_tuning::kGatherTridDepthHigh;
        } else if (inner_gather_burst >= conv3d_gather_tuning::kGatherInnerBurstCutoff) {
            gather_trids = conv3d_gather_tuning::kGatherTridDepthLow;
        }
    }

    log_debug(
        tt::LogOp,
        "gather trid ring: bytes_per_tile={}, inner_burst={}, gather_trids={}",
        bytes_per_tile,
        inner_gather_burst,
        gather_trids);

    const Group<std::string> work_range_arg_names = {
        "c_in_block_start",
        "c_in_block_end",
        "c_out_block_start",
        "c_out_block_end",
        "t_out_start",
        "t_out_end",
        "h_out_start",
        "h_out_end",
        "w_out_start",
        "w_out_end"};

    KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/conv3d/device/kernels/reader_vol2col.cpp",
        .dfb_bindings = {ProducerOf(VOL2COL_RM, "vol2col_rm")},
        .tensor_bindings = {{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"N", N},
             {"T_in", T_in},
             {"H_in", H_in},
             {"W_in", W_in},
             {"padding_t", operation_attributes.padding[0]},
             {"padding_h", operation_attributes.padding[1]},
             {"padding_w", operation_attributes.padding[2]},
             {"kT", operation_attributes.kernel_size[0]},
             {"kH", operation_attributes.kernel_size[1]},
             {"kW", operation_attributes.kernel_size[2]},
             {"T_block_size", config.T_out_block},
             {"H_block_size", config.H_out_block},
             {"W_block_size", config.W_out_block},
             {"in_row_size_bytes", in_row_size_bytes},
             {"C_in_block_bytes", C_in_block_bytes},
             {"is_padding_zeros", static_cast<uint32_t>(is_padding_zeros)},
             {"stride_t", operation_attributes.stride[0]},
             {"stride_h", operation_attributes.stride[1]},
             {"stride_w", operation_attributes.stride[2]},
             {"dilation_t", operation_attributes.dilation[0]},
             {"dilation_h", operation_attributes.dilation[1]},
             {"dilation_w", operation_attributes.dilation[2]},
             {"T_shard_max", T_shard_max},
             {"H_shard_max", H_shard_max},
             {"W_shard_max", W_shard_max},
             {"patch_pad_bytes", patch_pad_bytes},
             {"gather_trids", gather_trids},
             {"enable_coalesced_shard_reads", static_cast<uint32_t>(enable_coalesced_shard_reads)},
             {"coalesced_scratch_rows", coalesced_scratch_rows},
             {"enable_dram_read_staging", static_cast<uint32_t>(enable_dram_read_staging)},
             {"dram_read_alignment", dram_read_alignment},
             {"mask_mode", static_cast<uint32_t>(mask_mode)},
             {"logical_h_mask", operation_attributes.logical_h_mask},
             {"logical_w_mask", operation_attributes.logical_w_mask}},
        .runtime_arg_schema = {.runtime_arg_names = work_range_arg_names},
        // The reader fills vol2col_rm one patch row at a time with sub-entry NoC reads.
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    for (const auto& scratchpad : scratchpads) {
        reader.scratchpad_bindings.push_back(
            {.scratchpad_spec_name = scratchpad.unique_id, .accessor_name = *scratchpad.unique_id});
    }
    if (halo_mode) {
        // The halo accessor is used as a whole-kernel object, so its presence is a define, not a lookup.
        reader.compiler_options.defines.emplace("HALO_MODE", "1");
        reader.tensor_bindings.push_back({.tensor_parameter_name = HALO, .accessor_name = "halo"});
    }
    if (mask_mode) {
        reader.tensor_bindings.push_back({.tensor_parameter_name = PAD_OFFSET, .accessor_name = "pad_offset"});
    }

    // Matmul parameters (out_subblock_h, out_subblock_w, dst_size computed earlier for CB sizing)
    const uint32_t in0_block_w = matmul_K_t;

    TT_FATAL(matmul_N_t % out_subblock_w == 0, "matmul_N_t must be divisible by out_subblock_w");
    TT_FATAL(
        matmul_M_t % out_subblock_h == 0,
        "matmul_M_t ({}) must be divisible by out_subblock_h ({})",
        matmul_M_t,
        out_subblock_h);
    const uint32_t in0_num_subblocks = 1;
    const uint32_t in1_num_subblocks = matmul_N_t / out_subblock_w;

    log_debug(tt::LogOp, "Matmul parameters:");
    log_debug(tt::LogOp, "  matmul_M_t: {}", matmul_M_t);
    log_debug(tt::LogOp, "  matmul_K_t: {}", matmul_K_t);
    log_debug(tt::LogOp, "  matmul_N_t: {}", matmul_N_t);
    log_debug(tt::LogOp, "  dst_size: {}", dst_size);
    log_debug(tt::LogOp, "  in0_block_w: {}", in0_block_w);
    log_debug(tt::LogOp, "  out_subblock_w: {}", out_subblock_w);
    log_debug(tt::LogOp, "  out_subblock_h: {}", out_subblock_h);
    log_debug(tt::LogOp, "  in0_num_subblocks: {}", in0_num_subblocks);
    log_debug(tt::LogOp, "  in1_num_subblocks: {}", in1_num_subblocks);

    // Deliver every DFB the fp32 tail reads UnpackToDest -- interm (untilize/bias read-back),
    // bias, and, with multiple C_in blocks, reduction + acc. Without it the unpacker rounds
    // their fp32 tiles to TF32 on the way into DST; for the bias specifically, an UnpackToSrc
    // DFB also breaks unary_bcast on Wormhole (see add_bias_inplace_sfpu in the compute kernel).
    // Every other fp32 DFB compute consumes under fp32 dest takes the legacy default, UnpackToSrc,
    // which Metal 2.0 requires spelled out.
    auto compute_config = ttnn::to_compute_hardware_config(compute_kernel_config);
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/conv3d/device/kernels/compute.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {ConsumerOf(VOL2COL_RM, "vol2col_rm"),
             ProducerOf(VOL2COL_TILED, "vol2col_tiled"),
             ConsumerOf(VOL2COL_TILED, "vol2col_tiled"),
             ConsumerOf(WEIGHT_TILED, "weight_tiled"),
             ProducerOf(INTERM, "interm"),
             ConsumerOf(INTERM, "interm"),
             ProducerOf(RESULT_RM, "result_rm")},
        .compile_time_args =
            {{"N", N},
             {"num_patches", num_patches},
             {"matmul_M_t", matmul_M_t},
             {"matmul_K_t", matmul_K_t},
             {"matmul_N_t", matmul_N_t},
             {"use_bias", static_cast<uint32_t>(use_bias)},
             {"T_block_size", config.T_out_block},
             {"H_block_size", config.H_out_block},
             {"W_block_size", config.W_out_block},
             {"in0_num_subblocks", in0_num_subblocks},
             {"in1_num_subblocks", in1_num_subblocks},
             {"in0_block_w", in0_block_w},
             {"subblock_h", out_subblock_h},
             {"subblock_w", out_subblock_w},
             {"use_fp32_partials", static_cast<uint32_t>(use_fp32_partials)},
             // Stream final output rows only for many small output writes when there is a writer tail to overlap.
             {"enable_streaming_output", static_cast<uint32_t>(enable_streaming_output)},
             {"use_fp32_exact", static_cast<uint32_t>(use_fp32_exact)},
             {"operand_split", static_cast<uint32_t>(operand_split)}},
        .runtime_arg_schema = {.runtime_arg_names = work_range_arg_names},
    };
    compute.runtime_arg_schema.runtime_arg_names.push_back("is_reducer");
    compute.runtime_arg_schema.runtime_arg_names.push_back("num_workers");
    if (has_reduction) {
        compute.dfb_bindings.push_back(ConsumerOf(REDUCTION, "reduction"));
        compute.dfb_bindings.push_back(ProducerOf(PARTIALS_READY, "partials_ready"));
        compute.dfb_bindings.push_back(ConsumerOf(WORKER_ACK, "worker_ack"));
    }
    if (use_reduction_acc) {
        compute.dfb_bindings.push_back(ProducerOf(REDUCTION_ACC, "reduction_acc"));
        compute.dfb_bindings.push_back(ConsumerOf(REDUCTION_ACC, "reduction_acc"));
    }
    if (use_bias) {
        compute.dfb_bindings.push_back(ConsumerOf(BIAS_TILED, "bias_tiled"));
    }
    if (operand_split) {
        for (const auto& [name, accessor] : {std::pair{X_HI, "x_hi"}, std::pair{X_LO, "x_lo"}}) {
            compute.dfb_bindings.push_back(ProducerOf(name, accessor));
            compute.dfb_bindings.push_back(ConsumerOf(name, accessor));
        }
        compute.dfb_bindings.push_back(ConsumerOf(WEIGHT_LO_TILED, "weight_lo_tiled"));
    }
    if (fp32_dest_acc_en) {
        const auto unpacks_to_dest = [&](const DFBSpecName& name) {
            if (!use_fp32_exact) {
                return false;
            }
            if (name == INTERM || name == BIAS_TILED) {
                return true;
            }
            if (use_fp32_partials && (name == REDUCTION || name == REDUCTION_ACC)) {
                return true;
            }
            return operand_split && (name == VOL2COL_RM || name == VOL2COL_TILED);
        };
        for (const auto& binding : compute.dfb_bindings) {
            const auto& dfb = *std::find_if(dataflow_buffers.begin(), dataflow_buffers.end(), [&](const auto& spec) {
                return spec.unique_id == binding.dfb_spec_name;
            });
            if (binding.endpoint_type == DFBEndpointType::CONSUMER &&
                dfb.data_format_metadata == tt::DataFormat::Float32) {
                compute_config.unpack_modes.emplace(
                    binding.dfb_spec_name,
                    unpacks_to_dest(binding.dfb_spec_name) ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
            }
        }
    }
    compute.hw_config = std::move(compute_config);

    KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/conv3d/device/kernels/writer.cpp",
        .dfb_bindings = {ConsumerOf(RESULT_RM, "result_rm"), ProducerOf(WEIGHT_TILED, "weight_tiled")},
        .semaphore_bindings = {{.semaphore_spec_name = REDUCTION_SEM, .accessor_name = "reduction"}},
        .tensor_bindings =
            {{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
             {.tensor_parameter_name = WEIGHT, .accessor_name = "weight"}},
        .compile_time_args =
            {{"N", N},
             {"T_out", T_out},
             {"H_out", H_out},
             {"W_out", W_out},
             {"T_block_size", config.T_out_block},
             {"H_block_size", config.H_out_block},
             {"W_block_size", config.W_out_block},
             {"C_out_num_blocks", C_out_num_blocks},
             {"matmul_M_t", matmul_M_t},
             {"matmul_K_t", matmul_K_t},
             {"matmul_N_t", matmul_N_t},
             {"tile_bytes", tile_size},
             {"partials_tile_bytes", partial_tile_size},
             {"C_out_block_bytes", C_out_block_bytes},
             {"use_bias", static_cast<uint32_t>(use_bias)},
             {"enable_streaming_output", static_cast<uint32_t>(enable_streaming_output)},
             {"output_pad_h", operation_attributes.output_pad_h},
             {"output_pad_w", operation_attributes.output_pad_w},
             {"operand_split", static_cast<uint32_t>(operand_split)}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    // Every member of a reduction group but its reducer is a worker; the reducer reads them in this order.
    const uint32_t max_workers = std::max(1u, c_in_parallel_factor - 1);
    writer.runtime_arg_schema.runtime_arg_names = work_range_arg_names;
    for (const char* name : {"is_reducer", "num_workers", "reducer_core_x", "reducer_core_y"}) {
        writer.runtime_arg_schema.runtime_arg_names.push_back(name);
    }
    writer.runtime_arg_schema.runtime_array_args = {
        {.name = "worker_core_xs", .size = max_workers}, {.name = "worker_core_ys", .size = max_workers}};
    if (has_reduction) {
        writer.dfb_bindings.push_back(ProducerOf(REDUCTION, "reduction"));
        writer.dfb_bindings.push_back(ConsumerOf(PARTIALS_READY, "partials_ready"));
        writer.dfb_bindings.push_back(ProducerOf(WORKER_ACK, "worker_ack"));
    }
    if (use_bias) {
        writer.dfb_bindings.push_back(ProducerOf(BIAS_TILED, "bias_tiled"));
        writer.tensor_bindings.push_back({.tensor_parameter_name = BIAS, .accessor_name = "bias"});
    }
    if (operand_split) {
        writer.dfb_bindings.push_back(ProducerOf(WEIGHT_LO_TILED, "weight_lo_tiled"));
        writer.tensor_bindings.push_back({.tensor_parameter_name = WEIGHT_LO, .accessor_name = "weight_lo"});
    }

    // Per-core work assignments. Unassigned cores retain empty work ranges.
    struct CoreWork {
        bool has_work = false;
        bool is_reducer = false;
        uint32_t c_in_idx = 0;
        uint32_t c_out_idx = 0;
        uint32_t t_out_idx = 0;
        uint32_t h_out_idx = 0;
        uint32_t w_out_idx = 0;
        uint32_t reduction_group_id = 0;
        uint32_t mcast_group_id = 0;
        uint32_t c_in_block_start = 0, c_in_block_end = 0;
        uint32_t c_out_block_start = 0, c_out_block_end = 0;
        uint32_t t_out_start = 0, t_out_end = 0;
        uint32_t h_out_start = 0, h_out_end = 0;
        uint32_t w_out_start = 0, w_out_end = 0;
    };

    auto cores = corerange_to_cores(core_grid, num_cores, true);
    auto* device = input_tensor.device();
    std::vector<CoreWork> core_work;
    mcast::McastSenderConfig weight_senders = mcast::McastFixedSenderConfig{};

    auto compute_block_ranges = [&](CoreWork& cw) {
        cw.c_in_block_start = cw.c_in_idx * c_in_per_core;
        cw.c_in_block_end = std::min(cw.c_in_block_start + c_in_per_core, C_in_num_blocks);
        cw.c_out_block_start = cw.c_out_idx * c_out_per_core;
        cw.c_out_block_end = std::min(cw.c_out_block_start + c_out_per_core, C_out_num_blocks);
        const uint32_t t_block_start = cw.t_out_idx * t_out_per_core;
        const uint32_t t_block_end = std::min(t_block_start + t_out_per_core, T_out_blocks);
        const uint32_t h_block_start = cw.h_out_idx * h_out_per_core;
        const uint32_t h_block_end = std::min(h_block_start + h_out_per_core, H_out_blocks);
        const uint32_t w_block_start = cw.w_out_idx * w_out_per_core;
        const uint32_t w_block_end = std::min(w_block_start + w_out_per_core, W_out_blocks);
        cw.t_out_start = t_block_start * config.T_out_block;
        cw.t_out_end = std::min(t_block_end * config.T_out_block, T_out);
        cw.h_out_start = h_block_start * config.H_out_block;
        cw.h_out_end = std::min(h_block_end * config.H_out_block, H_out);
        cw.w_out_start = w_block_start * config.W_out_block;
        cw.w_out_end = std::min(w_block_end * config.W_out_block, W_out);
        cw.has_work = (cw.c_in_block_end > cw.c_in_block_start) && (cw.c_out_block_end > cw.c_out_block_start) &&
                      (cw.t_out_end > cw.t_out_start) && (cw.h_out_end > cw.h_out_start) &&
                      (cw.w_out_end > cw.w_out_start);
        cw.is_reducer = cw.has_work && cw.c_in_idx == 0;
        cw.reduction_group_id = cw.c_out_idx * (t_out_parallel_factor * h_out_parallel_factor * w_out_parallel_factor) +
                                cw.t_out_idx * (h_out_parallel_factor * w_out_parallel_factor) +
                                cw.h_out_idx * w_out_parallel_factor + cw.w_out_idx;
        cw.mcast_group_id = cw.c_in_idx * c_out_parallel_factor + cw.c_out_idx;
    };

    // Collect active assignments in C_in -> C_out -> T -> H -> W order. Compact placement retains
    // this order; rectangular placement arranges each weight-sharing group into a full-row strip.
    const uint32_t hw_par = h_out_parallel_factor * w_out_parallel_factor;
    const uint32_t num_slots = c_in_parallel_factor * total_output_parallel;
    std::vector<CoreWork> active_work;
    active_work.reserve(num_slots);
    for (uint32_t slot = 0; slot < num_slots; ++slot) {
        CoreWork cw;
        const uint32_t output_idx = slot % total_output_parallel;
        cw.c_in_idx = slot / total_output_parallel;
        cw.c_out_idx = output_idx / (t_out_parallel_factor * hw_par);
        const uint32_t rem0 = output_idx % (t_out_parallel_factor * hw_par);
        cw.t_out_idx = rem0 / hw_par;
        const uint32_t rem1 = rem0 % hw_par;
        cw.h_out_idx = rem1 / w_out_parallel_factor;
        cw.w_out_idx = rem1 % w_out_parallel_factor;
        compute_block_ranges(cw);
        if (cw.has_work) {
            active_work.push_back(cw);
        }
    }
    log_debug(
        tt::LogOp,
        "Core placement: {} active assignments out of {} nominal slots on {} cores",
        active_work.size(),
        num_slots,
        num_cores);
    // Compact row-major groups use their first member as sender by default.
    if (place_in_rectangles) {
        // Runtime args are emitted for every core. Rectangular placement fills only the
        // active slots in each row strip; the remaining entries stay idle.
        core_work.resize(num_cores);
        // Row-strip placement: each (c_in_idx, c_out_idx) group occupies
        // ceil(members / grid.x) contiguous full-width rows; strips stack along Y in group order.
        // Members fill their strip row-major; unused tail slots receive writes but do not acknowledge.
        // Every group has the same
        // member count by the partitioning invariants above, so reduction partners (same slot,
        // different c_in strip) stay vertically aligned. Cores beyond the last strip get no work
        // and no role.
        //
        // Sender column staggering (SDPA-style): for each group we pick the sender slot inside
        // the bbox whose physical column is furthest from the columns already chosen by
        // previous groups' senders. This spreads DRAM weight reads (and ack convergence)
        // across columns / DRAM channels instead of stacking every sender on column 0. The
        // chosen slot still runs compute as a normal group member.

        std::vector<std::vector<uint32_t>> group_members(num_groups);  // indices into active_work
        for (uint32_t i = 0; i < active_work.size(); ++i) {
            group_members[active_work[i].mcast_group_id].push_back(i);
        }

        // Track physical-x columns already used as senders so we can max-min the next pick.
        std::vector<uint32_t> used_sender_phys_xs;
        used_sender_phys_xs.reserve(num_groups);
        mcast::McastExplicitFixedSenderConfig strip_senders;
        strip_senders.senders_per_group.reserve(num_groups);

        auto pick_sender_within_idx = [&](uint32_t bbox_y_start_log, uint32_t num_members) {
            // Return a within-bbox active slot.  The first group keeps the historical top-left
            // sender; later groups choose the active slot whose physical column is furthest from
            // already-used sender columns.
            uint32_t sender_within_idx = 0;
            if (!used_sender_phys_xs.empty()) {
                uint32_t best_min_dist = 0;
                for (uint32_t cand_idx = 0; cand_idx < num_members; ++cand_idx) {
                    const uint32_t cand_x = cand_idx % grid_size.x;
                    const uint32_t cand_y = bbox_y_start_log + cand_idx / grid_size.x;
                    const uint32_t cand_phys_x =
                        (uint32_t)device->worker_core_from_logical_core(CoreCoord{cand_x, cand_y}).x;
                    uint32_t min_dist = UINT32_MAX;
                    for (uint32_t used_x : used_sender_phys_xs) {
                        const uint32_t d = cand_phys_x > used_x ? cand_phys_x - used_x : used_x - cand_phys_x;
                        min_dist = std::min(min_dist, d);
                    }
                    if (min_dist > best_min_dist) {
                        best_min_dist = min_dist;
                        sender_within_idx = cand_idx;
                    }
                }
            }
            return sender_within_idx;
        };

        uint32_t next_row = 0;
        for (uint32_t gid = 0; gid < num_groups; ++gid) {
            const auto& members = group_members[gid];
            const uint32_t num_members = (uint32_t)members.size();
            TT_FATAL(num_members == group_size, "Conv3D weight-sharing groups must have equal active membership");
            const uint32_t rows_this_group = tt::div_up(num_members, (uint32_t)grid_size.x);
            const uint32_t c_in_idx = gid / c_out_parallel_factor;
            const uint32_t c_out_idx = gid % c_out_parallel_factor;

            const uint32_t bbox_y_start_log = next_row;
            const uint32_t bbox_y_end_log = bbox_y_start_log + rows_this_group - 1;
            const uint32_t bbox_x_end_log = grid_size.x - 1;
            const uint32_t bbox_num_cores = grid_size.x * rows_this_group;
            next_row += rows_this_group;

            const uint32_t sender_within_idx = pick_sender_within_idx(bbox_y_start_log, num_members);
            const uint32_t sender_x_log = sender_within_idx % grid_size.x;
            const uint32_t sender_y_log = bbox_y_start_log + sender_within_idx / grid_size.x;
            const auto sender_phys = device->worker_core_from_logical_core(CoreCoord{sender_x_log, sender_y_log});
            used_sender_phys_xs.push_back((uint32_t)sender_phys.x);

            strip_senders.senders_per_group.push_back(CoreCoord{sender_x_log, sender_y_log});

            // Weight CB storage is allocated across core_grid, including the unused row tails.
            // Leave those cores idle: hardware can land payloads there without a receiving kernel.
            for (uint32_t within_idx = 0; within_idx < num_members; ++within_idx) {
                const uint32_t x = within_idx % grid_size.x;
                const uint32_t y = bbox_y_start_log + within_idx / grid_size.x;
                const uint32_t target_core_id = y * grid_size.x + x;
                core_work[target_core_id] = active_work[members[within_idx]];
            }

            log_debug(
                tt::LogOp,
                "Weight group {} (c_in={}, c_out={}): {} members + {} passive; bbox logical(0,{})..({},{}); "
                "sender logical({},{}) phys_x={} within_idx={}",
                gid,
                c_in_idx,
                c_out_idx,
                num_members,
                bbox_num_cores - num_members,
                bbox_y_start_log,
                bbox_x_end_log,
                bbox_y_end_log,
                sender_x_log,
                sender_y_log,
                sender_phys.x,
                sender_within_idx);
        }
        weight_senders = std::move(strip_senders);
    } else {
        // Compact placement preserves active row-major assignments, then appends idle entries.
        core_work = std::move(active_work);
        core_work.resize(num_cores);
    }

    std::optional<mcast::Mcast> weights_mcast;
    if (share_weights) {
        std::vector<CoreRange> active_ranges;
        for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
            if (core_work[core_id].has_work) {
                active_ranges.emplace_back(cores[core_id], cores[core_id]);
            }
        }
        const CoreRangeSet active_cores(std::move(active_ranges));
        const CoreRangeSet receivers =
            place_in_rectangles ? CoreRangeSet(CoreRange({0, 0}, {grid_size.x - 1, num_groups * rows_per_group - 1}))
                                : active_cores;
        weights_mcast.emplace(
            *device,
            mcast::McastConfig{
                .noc = device->arch() == tt::ARCH::QUASAR
                           ? tt::tt_metal::NOC::NOC_0
                           : tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch()),
                .handshake_cores = place_in_rectangles ? std::make_optional(active_cores) : std::nullopt,
                .irregular_receiver_set_mode = dataflow_kernel_lib::TransferMode::ChainUnicast},
            receivers,
            /*receiver_group_size=*/place_in_rectangles ? rows_per_group * grid_size.x : group_size,
            weight_senders);
    }

    // Build reduction groups from logical reduction keys (c_out_idx, t_out_idx, h_out_idx, w_out_idx).
    const uint32_t num_reduction_groups = total_output_parallel;
    std::vector<std::vector<uint32_t>> reduction_groups(num_reduction_groups);
    std::vector<uint32_t> reducer_core_ids(num_reduction_groups, UINT32_MAX);
    std::vector<std::vector<uint32_t>> worker_core_ids(num_reduction_groups);
    std::vector<uint32_t> reducer_core_physical_xs(num_reduction_groups, 0);
    std::vector<uint32_t> reducer_core_physical_ys(num_reduction_groups, 0);
    std::vector<std::vector<uint32_t>> worker_core_physical_xs(num_reduction_groups);
    std::vector<std::vector<uint32_t>> worker_core_physical_ys(num_reduction_groups);

    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
        const CoreWork& cw = core_work[core_id];
        if (!cw.has_work) {
            continue;
        }
        CoreCoord core = cores.at(core_id);
        const auto core_physical = device->worker_core_from_logical_core(core);
        const uint32_t group_id = cw.reduction_group_id;
        reduction_groups[group_id].push_back(core_id);
        if (cw.is_reducer) {
            reducer_core_ids[group_id] = core_id;
            reducer_core_physical_xs[group_id] = (uint32_t)core_physical.x;
            reducer_core_physical_ys[group_id] = (uint32_t)core_physical.y;
        } else {
            worker_core_ids[group_id].push_back(core_id);
            worker_core_physical_xs[group_id].push_back((uint32_t)core_physical.x);
            worker_core_physical_ys[group_id].push_back((uint32_t)core_physical.y);
        }
    }

    // Log reduction groups.
    for (uint32_t group_id = 0; group_id < reduction_groups.size(); group_id++) {
        const auto& group = reduction_groups[group_id];
        if (!group.empty()) {
            std::string cores_str;
            for (uint32_t core_id : group) {
                CoreCoord core = cores.at(core_id);
                if (!cores_str.empty()) {
                    cores_str += ", ";
                }
                cores_str += "(" + std::to_string(core.x) + "," + std::to_string(core.y) + ")";
            }
            log_debug(
                tt::LogOp,
                "Reduction Group {}: {} cores [{}], ReducerPhysical: ({},{})",
                group_id,
                group.size(),
                cores_str,
                reducer_core_physical_xs[group_id],
                reducer_core_physical_ys[group_id]);
        }
    }

    // Build and set runtime args.
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
        CoreCoord core = cores.at(core_id);
        const CoreWork& cw = core_work[core_id];
        const uint32_t group_id = cw.reduction_group_id;

        const uint32_t num_workers = cw.has_work ? (uint32_t)worker_core_ids[group_id].size() : 0u;
        TT_FATAL(
            num_workers <= max_workers, "Conv3D reduction group has {} workers, over {}", num_workers, max_workers);

        for (auto* run_args : {&reader_run_args, &compute_run_args, &writer_run_args}) {
            AddRuntimeArgsForNode(
                run_args->runtime_arg_values,
                core,
                {{"c_in_block_start", cw.c_in_block_start},
                 {"c_in_block_end", cw.c_in_block_end},
                 {"c_out_block_start", cw.c_out_block_start},
                 {"c_out_block_end", cw.c_out_block_end},
                 {"t_out_start", cw.t_out_start},
                 {"t_out_end", cw.t_out_end},
                 {"h_out_start", cw.h_out_start},
                 {"h_out_end", cw.h_out_end},
                 {"w_out_start", cw.w_out_start},
                 {"w_out_end", cw.w_out_end}});
        }
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"is_reducer", static_cast<uint32_t>(cw.is_reducer)}, {"num_workers", num_workers}});

        // Reducer coordinates and the worker coordinates matter only where num_workers > 0.
        std::vector<uint32_t> worker_xs(max_workers, 0);
        std::vector<uint32_t> worker_ys(max_workers, 0);
        if (num_workers > 0) {
            std::copy(
                worker_core_physical_xs[group_id].begin(), worker_core_physical_xs[group_id].end(), worker_xs.begin());
            std::copy(
                worker_core_physical_ys[group_id].begin(), worker_core_physical_ys[group_id].end(), worker_ys.begin());
        }
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"is_reducer", static_cast<uint32_t>(cw.is_reducer)},
             {"num_workers", num_workers},
             {"reducer_core_x", num_workers > 0 ? reducer_core_physical_xs[group_id] : 0u},
             {"reducer_core_y", num_workers > 0 ? reducer_core_physical_ys[group_id] : 0u}});
        writer_run_args.runtime_array_arg_values["worker_core_xs"][core] = worker_xs;
        writer_run_args.runtime_array_arg_values["worker_core_ys"][core] = worker_ys;

        log_debug(
            tt::LogOp,
            "Core ({},{}): HasWork={}, IsReducer={}, "
            "ReductionGroup={}, C_in_idx={}, C_out_idx={}, NumWorkers={}",
            core.x,
            core.y,
            cw.has_work,
            cw.is_reducer,
            group_id,
            cw.c_in_idx,
            cw.c_out_idx,
            num_workers);
    }

    Group<TensorParameter> tensor_parameters = {
        {.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
        {.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
        {.unique_id = WEIGHT, .spec = weight_tensor.tensor_spec()},
    };
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(compute_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
        {WEIGHT, weight_tensor.mesh_tensor()}};
    const auto add_tensor = [&](const TensorParamName& name, const Tensor& tensor) {
        tensor_parameters.push_back({.unique_id = name, .spec = tensor.tensor_spec()});
        run_args.tensor_args.emplace(name, tensor.mesh_tensor());
    };
    if (halo_mode) {
        add_tensor(HALO, tensor_args.halo_buffer.value());
    }
    if (mask_mode) {
        add_tensor(PAD_OFFSET, tensor_args.pad_offset_tensor.value());
    }
    if (use_bias) {
        add_tensor(BIAS, bias_tensor.value());
    }
    if (operand_split) {
        add_tensor(WEIGHT_LO, tensor_args.weight_lo_tensor.value());
    }

    ProgramSpec spec{
        .name = "conv3d",
        .kernels = {std::move(reader), std::move(compute), std::move(writer)},
        .dataflow_buffers = std::move(dataflow_buffers),
        // Dual-purpose: on a reducer it counts the workers done with an output block; on a worker it is the valid bit
        // that lets the worker continue.
        .semaphores = {{.unique_id = REDUCTION_SEM, .target_nodes = core_grid}},
        .scratchpads = std::move(scratchpads),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = {{.name = "conv3d", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = core_grid}},
    };

    const std::array<KernelSpecName, 1> mcast_kernels{WRITER};
    if (weights_mcast) {
        weights_mcast->attach(spec, run_args, "weights_mcast", mcast_kernels);
    } else {
        mcast::attach_absent_mcast(spec, "weights_mcast", mcast_kernels);
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim::qsr

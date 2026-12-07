// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <functional>
#include "conv3d_program_factory.hpp"
#include "conv3d_device_operation_types.hpp"
#include "kernels/conv3d_gather_tuning.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/cb_utils.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include <algorithm>
#include <array>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <hostdevcommon/common_values.hpp>

namespace ttnn::experimental::prim {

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
    g.dram_read_alignment = tt::tt_metal::hal::get_dram_alignment();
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

namespace {

// A core's place in the program. Every member owns one (c_in, c_out) weight group and one spatial slot in it, for
// every input size; which output rectangle the slot covers is decided per call.
struct Conv3dCoreRole {
    bool member = false;
    uint32_t c_in_idx = 0;
    uint32_t c_out_idx = 0;
    uint32_t slot = 0;
    uint32_t reduction_group_id = 0;  // c_out_idx * spatial_slots + slot; its members differ in c_in_idx only
};

// The per-core work layout of a conv3d program. It follows from the attributes, the channel counts and the grid,
// never from the input's spatial size, so a cached program and a call at any size agree on it.
struct Conv3dPlacement {
    CoreCoord grid_size;
    uint32_t num_cores = 0;
    std::vector<CoreCoord> cores;  // row-major over the grid; core ids index this
    uint32_t C_in_num_blocks = 0;
    uint32_t C_out_num_blocks = 0;
    uint32_t c_in_parallel_factor = 0;
    uint32_t c_out_parallel_factor = 0;
    uint32_t c_in_per_core = 0;
    uint32_t c_out_per_core = 0;
    uint32_t spatial_slots = 0;  // spatial work slots per (c_in, c_out) group
    uint32_t num_groups = 0;
    uint32_t rows_per_group = 0;
    bool share_weights = false;
    bool place_in_rectangles = false;
    std::vector<Conv3dCoreRole> roles;  // by core id
    // Per reduction group: the reducer (c_in_idx 0) and the workers, physical NoC coordinates.
    std::vector<uint32_t> reducer_xs, reducer_ys;
    std::vector<std::vector<uint32_t>> worker_xs, worker_ys;
};

Conv3dPlacement conv3d_placement(const Conv3dParams& operation_attributes, const Conv3dInputs& tensor_args) {
    const auto& config = operation_attributes.config;
    const auto& input_tensor = tensor_args.input_tensor;
    auto* device = input_tensor.device();
    Conv3dPlacement p;
    p.grid_size = config.compute_with_storage_grid_size;
    const auto core_grid = CoreRange({0, 0}, {p.grid_size.x - 1, p.grid_size.y - 1});
    p.num_cores = core_grid.size();
    p.cores = corerange_to_cores(core_grid, p.num_cores, true);

    const uint32_t C_in = input_tensor.logical_shape()[4];
    const uint32_t padded_C_out = tt::round_up(operation_attributes.output_channels, tt::constants::TILE_WIDTH);
    const uint32_t C_out_block = config.C_out_block > 0 ? config.C_out_block : padded_C_out;
    const uint32_t C_in_block = config.C_in_block > 0 ? config.C_in_block : C_in;
    p.C_in_num_blocks = tt::div_up(C_in, C_in_block);
    p.C_out_num_blocks = tt::div_up(padded_C_out, C_out_block);

    // C_in is the outermost parallel dimension, then C_out; the cores left per output channel block are the
    // spatial slots, all of them members whatever the size of a call.
    p.c_in_parallel_factor = std::min(p.C_in_num_blocks, p.num_cores);
    const uint32_t cores_per_output = std::max(1u, p.num_cores / p.c_in_parallel_factor);
    p.c_out_parallel_factor = std::min(p.C_out_num_blocks, cores_per_output);
    p.spatial_slots = cores_per_output / p.c_out_parallel_factor;
    TT_FATAL(
        p.c_in_parallel_factor * p.c_out_parallel_factor * p.spatial_slots <= p.num_cores,
        "Parallelism must not exceed number of cores. Got {}, expected at most {}.",
        p.c_in_parallel_factor * p.c_out_parallel_factor * p.spatial_slots,
        p.num_cores);

    p.c_in_per_core = tt::div_up(p.C_in_num_blocks, p.c_in_parallel_factor);
    // When c_in_per_core > 1, a single core processes multiple C_in blocks sequentially.
    // The writer overwrites (not accumulates) each block's output at the same DRAM address,
    // and the bias is re-added on each iteration. Until the kernel supports accumulation
    // across C_in blocks on a single core, restrict to 1 block per core.
    TT_FATAL(
        p.c_in_per_core == 1,
        "Each core must handle exactly 1 C_in block, but got c_in_per_core={}. "
        "C_in_num_blocks={}, c_in_parallel_factor={}, num_cores={}",
        p.c_in_per_core,
        p.C_in_num_blocks,
        p.c_in_parallel_factor,
        p.num_cores);
    p.c_out_per_core = tt::div_up(p.C_out_num_blocks, p.c_out_parallel_factor);

    // Weight groups have the same (C_in, C_out) slice. Prefer one full-width row strip per group when all strips
    // fit; otherwise pack the members consecutively in row-major order.
    p.num_groups = p.c_in_parallel_factor * p.c_out_parallel_factor;
    p.share_weights = p.spatial_slots > 1 && !config.enable_fp32_operand_split;
    p.rows_per_group = tt::div_up(p.spatial_slots, (uint32_t)p.grid_size.x);
    p.place_in_rectangles = p.share_weights && (uint64_t)p.num_groups * p.rows_per_group <= p.grid_size.y;

    // Members in C_in -> C_out -> slot order. A (c_in, c_out) pair whose C_out range is empty has no members.
    p.roles.resize(p.num_cores);
    uint32_t next_compact_core = 0;
    std::vector<uint32_t> group_member_count(p.num_groups, 0);
    for (uint32_t c_in_idx = 0; c_in_idx < p.c_in_parallel_factor; ++c_in_idx) {
        for (uint32_t c_out_idx = 0; c_out_idx < p.c_out_parallel_factor; ++c_out_idx) {
            const bool has_c_in = c_in_idx * p.c_in_per_core < p.C_in_num_blocks;
            const bool has_c_out = c_out_idx * p.c_out_per_core < p.C_out_num_blocks;
            if (!has_c_in || !has_c_out) {
                continue;
            }
            const uint32_t gid = c_in_idx * p.c_out_parallel_factor + c_out_idx;
            for (uint32_t slot = 0; slot < p.spatial_slots; ++slot) {
                // Row strips stack along Y in group order and members fill their strip row-major, so reduction
                // partners (same slot, other c_in strip) stay vertically aligned.
                const uint32_t core_id =
                    p.place_in_rectangles ? (gid * p.rows_per_group * p.grid_size.x) + slot : next_compact_core++;
                p.roles[core_id] = Conv3dCoreRole{
                    .member = true,
                    .c_in_idx = c_in_idx,
                    .c_out_idx = c_out_idx,
                    .slot = slot,
                    .reduction_group_id = (c_out_idx * p.spatial_slots) + slot};
                group_member_count[gid]++;
            }
        }
    }
    if (p.place_in_rectangles) {
        for (uint32_t count : group_member_count) {
            TT_FATAL(count == p.spatial_slots, "Conv3D weight-sharing groups must have equal membership");
        }
    }

    const uint32_t num_reduction_groups = p.c_out_parallel_factor * p.spatial_slots;
    p.reducer_xs.assign(num_reduction_groups, 0);
    p.reducer_ys.assign(num_reduction_groups, 0);
    p.worker_xs.assign(num_reduction_groups, {});
    p.worker_ys.assign(num_reduction_groups, {});
    for (uint32_t core_id = 0; core_id < p.num_cores; ++core_id) {
        const auto& role = p.roles[core_id];
        if (!role.member) {
            continue;
        }
        const auto physical = device->worker_core_from_logical_core(p.cores[core_id]);
        if (role.c_in_idx == 0) {
            p.reducer_xs[role.reduction_group_id] = (uint32_t)physical.x;
            p.reducer_ys[role.reduction_group_id] = (uint32_t)physical.y;
        } else {
            p.worker_xs[role.reduction_group_id].push_back((uint32_t)physical.x);
            p.worker_ys[role.reduction_group_id].push_back((uint32_t)physical.y);
        }
    }
    return p;
}

struct Conv3dOutputRange {
    uint32_t t_start = 0, t_end = 0;
    uint32_t h_start = 0, h_end = 0;
    uint32_t w_start = 0, w_end = 0;
};

// The output rectangle of each spatial slot for this call's output size. The T x H x W block grid is split over the
// slots T first, then H, then W, in ceiling-sized chunks; the non-empty rectangles go to the first slots in order and
// the remaining slots get an empty one.
std::vector<Conv3dOutputRange> conv3d_slot_ranges(
    const Conv3dPlacement& p, const Conv3dConfig& config, uint32_t T_out, uint32_t H_out, uint32_t W_out) {
    const uint32_t T_out_blocks = tt::div_up(T_out, config.T_out_block);
    const uint32_t H_out_blocks = tt::div_up(H_out, config.H_out_block);
    const uint32_t W_out_blocks = tt::div_up(W_out, config.W_out_block);
    const uint32_t t_factor = std::min(T_out_blocks, p.spatial_slots);
    uint32_t remaining = p.spatial_slots / t_factor;
    const uint32_t h_factor = std::min(H_out_blocks, remaining);
    remaining /= h_factor;
    const uint32_t w_factor = std::min(W_out_blocks, remaining);
    const uint32_t t_per_slot = tt::div_up(T_out_blocks, t_factor);
    const uint32_t h_per_slot = tt::div_up(H_out_blocks, h_factor);
    const uint32_t w_per_slot = tt::div_up(W_out_blocks, w_factor);

    std::vector<Conv3dOutputRange> ranges;
    ranges.reserve(p.spatial_slots);
    for (uint32_t t_idx = 0; t_idx < t_factor; ++t_idx) {
        for (uint32_t h_idx = 0; h_idx < h_factor; ++h_idx) {
            for (uint32_t w_idx = 0; w_idx < w_factor; ++w_idx) {
                const uint32_t t_block_start = t_idx * t_per_slot;
                const uint32_t h_block_start = h_idx * h_per_slot;
                const uint32_t w_block_start = w_idx * w_per_slot;
                Conv3dOutputRange r{
                    .t_start = t_block_start * config.T_out_block,
                    .t_end = std::min(std::min(t_block_start + t_per_slot, T_out_blocks) * config.T_out_block, T_out),
                    .h_start = h_block_start * config.H_out_block,
                    .h_end = std::min(std::min(h_block_start + h_per_slot, H_out_blocks) * config.H_out_block, H_out),
                    .w_start = w_block_start * config.W_out_block,
                    .w_end = std::min(std::min(w_block_start + w_per_slot, W_out_blocks) * config.W_out_block, W_out)};
                if (r.t_end > r.t_start && r.h_end > r.h_start && r.w_end > r.w_start) {
                    ranges.push_back(r);
                }
            }
        }
    }
    ranges.resize(p.spatial_slots);
    return ranges;
}

// Kernel order in the program: reader, compute, writer.
constexpr uint32_t kReaderKernel = 0;
constexpr uint32_t kComputeKernel = 1;
constexpr uint32_t kWriterKernel = 2;

// Every core's runtime arguments for this call, by kernel and core id. The writer's multicast arguments follow
// these and are not part of them.
std::array<std::vector<std::vector<uint32_t>>, 3> conv3d_runtime_args(
    const Conv3dPlacement& p,
    const Conv3dParams& operation_attributes,
    const Conv3dInputs& tensor_args,
    const Tensor& output_tensor) {
    const auto& input_shape = tensor_args.input_tensor.logical_shape();
    const uint32_t N = input_shape[0];
    const uint32_t T_in = input_shape[1];
    const uint32_t H_in = input_shape[2];
    const uint32_t W_in = input_shape[3];
    const auto [T_out, H_out, W_out] = detail::compute_output_dims(
        T_in,
        H_in,
        W_in,
        operation_attributes.padding,
        operation_attributes.stride,
        operation_attributes.kernel_size,
        operation_attributes.dilation);
    const auto ranges = conv3d_slot_ranges(p, operation_attributes.config, T_out, H_out, W_out);

    const bool halo_mode = tensor_args.halo_buffer.has_value();
    const bool mask_mode = tensor_args.pad_offset_tensor.has_value() &&
                           (operation_attributes.logical_h_mask != 0 || operation_attributes.logical_w_mask != 0);
    const uint32_t input_addr = tensor_args.input_tensor.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();
    const uint32_t weight_addr = tensor_args.weight_tensor.buffer()->address();
    const uint32_t bias_addr = tensor_args.bias_tensor.has_value() ? tensor_args.bias_tensor->buffer()->address() : 0;
    const uint32_t weight_lo_addr =
        operation_attributes.config.enable_fp32_operand_split ? tensor_args.weight_lo_tensor->buffer()->address() : 0;

    std::array<std::vector<std::vector<uint32_t>>, 3> args;
    for (auto& kernel_args : args) {
        kernel_args.resize(p.num_cores);
    }
    for (uint32_t core_id = 0; core_id < p.num_cores; ++core_id) {
        const auto& role = p.roles[core_id];
        uint32_t c_in_start = 0, c_in_end = 0, c_out_start = 0, c_out_end = 0, num_workers = 0;
        bool is_reducer = false;
        Conv3dOutputRange r;
        if (role.member) {
            c_in_start = role.c_in_idx * p.c_in_per_core;
            c_in_end = std::min(c_in_start + p.c_in_per_core, p.C_in_num_blocks);
            c_out_start = role.c_out_idx * p.c_out_per_core;
            c_out_end = std::min(c_out_start + p.c_out_per_core, p.C_out_num_blocks);
            r = ranges[role.slot];
            is_reducer = role.c_in_idx == 0;
            num_workers = (uint32_t)p.worker_xs[role.reduction_group_id].size();
        }
        const std::array<uint32_t, 10> work = {
            c_in_start, c_in_end, c_out_start, c_out_end, r.t_start, r.t_end, r.h_start, r.h_end, r.w_start, r.w_end};

        auto& reader = args[kReaderKernel][core_id];
        reader.push_back(input_addr);
        reader.insert(reader.end(), work.begin(), work.end());
        reader.insert(reader.end(), {N, T_in, H_in, W_in});
        if (halo_mode) {
            reader.push_back(tensor_args.halo_buffer->buffer()->address());
        }
        if (mask_mode) {
            reader.push_back(tensor_args.pad_offset_tensor->buffer()->address());
        }

        auto& compute = args[kComputeKernel][core_id];
        compute.insert(compute.end(), work.begin(), work.end());
        compute.insert(compute.end(), {N, (uint32_t)is_reducer, num_workers});

        auto& writer = args[kWriterKernel][core_id];
        writer.insert(writer.end(), {output_addr, weight_addr, bias_addr, weight_lo_addr});
        writer.insert(writer.end(), work.begin(), work.end());
        writer.insert(writer.end(), {N, T_out, H_out, W_out, (uint32_t)is_reducer, num_workers});
        if (num_workers > 0) {
            const uint32_t g = role.reduction_group_id;
            writer.insert(writer.end(), {p.reducer_xs[g], p.reducer_ys[g]});
            writer.insert(writer.end(), p.worker_xs[g].begin(), p.worker_xs[g].end());
            writer.insert(writer.end(), p.worker_ys[g].begin(), p.worker_ys[g].end());
        }
    }
    return args;
}

}  // namespace

tt::tt_metal::ProgramDescriptor Conv3dProgramFactory::create_descriptor(
    const Conv3dParams& operation_attributes, const Conv3dInputs& tensor_args, Tensor& tensor_return_value) {
    using tt::tt_metal::CBDescriptor;
    using tt::tt_metal::CBFormatDescriptor;
    using tt::tt_metal::ComputeConfigDescriptor;
    using tt::tt_metal::DataMovementConfigDescriptor;
    using tt::tt_metal::KernelDescriptor;
    using tt::tt_metal::ProgramDescriptor;
    using tt::tt_metal::ReaderConfigDescriptor;
    using tt::tt_metal::SemaphoreDescriptor;
    using tt::tt_metal::WriterConfigDescriptor;

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& weight_tensor = tensor_args.weight_tensor;
    const auto& bias_tensor = tensor_args.bias_tensor;
    const auto& output_tensor = tensor_return_value;

    // Extract config from operation_attributes
    const auto& config = operation_attributes.config;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;
    ProgramDescriptor desc;

    // The CB sizes and the L1 plan. Both follow from the attributes, the tensor specs and the device
    // configuration, like the program cache key, so a cached program is the one this call would build.
    const Conv3dCbGeometry geometry = derive_cb_geometry(operation_attributes, tensor_args);
    const Conv3dL1Plan plan = plan_l1(geometry, conv3d_l1_cb_budget(input_tensor.device()));

    auto grid_size = config.compute_with_storage_grid_size;
    auto core_grid = CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    auto num_cores = core_grid.size();
    // The input's spatial size reaches the kernels as runtime arguments only (conv3d_runtime_args).
    uint32_t C_in = input_tensor.logical_shape()[4];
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
    // Create circular buffers for vol2col, weights, bias and matmul intermediates
    uint32_t next_cb_index = tt::CBIndex::c_0;

    // Fused tilize+matmul: compute tilizes row-by-row but batches out_subblock_h tile-rows before each matmul
    // call, so vol2col_tiled needs out_subblock_h*K_t tiles instead of the full M_t*K_t. The page counts, the
    // fp32 flags and the sub_h shrink that keeps the static CBs inside L1 are derive_cb_geometry's / plan_l1's.
    const uint32_t vol2col_rm_pages = geometry.vol2col_rm_pages;
    const bool use_fp32_exact = geometry.use_fp32_exact;
    const bool use_fp32_partials = geometry.use_fp32_partials;
    auto partial_data_format = use_fp32_partials ? tt::DataFormat::Float32 : data_format;
    const uint32_t partial_tile_size = geometry.partial_tile_size;

    uint32_t cb_vol2col_rm_id = next_cb_index++;
    desc.cbs.push_back(CBDescriptor{
        .total_size = vol2col_rm_pages * padded_patch_size_bytes,
        .core_ranges = CoreRangeSet(core_grid),
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_vol2col_rm_id),
            .data_format = data_format,
            .page_size = padded_patch_size_bytes,
        }}},
    });

    uint32_t cb_vol2col_tiled_id = next_cb_index++;
    desc.cbs.push_back(CBDescriptor{
        .total_size = out_subblock_h * matmul_K_t * tile_size,
        .core_ranges = CoreRangeSet(core_grid),
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_vol2col_tiled_id),
            .data_format = data_format,
            .page_size = tile_size,
        }}},
    });

    uint32_t cb_weight_tiled_id = next_cb_index++;
    desc.cbs.push_back(CBDescriptor{
        .total_size = matmul_K_t * matmul_N_t * tile_size,
        .core_ranges = CoreRangeSet(core_grid),
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_weight_tiled_id),
            .data_format = data_format,
            .page_size = tile_size,
        }}},
    });

    uint32_t cb_matmul_interm_tiled_id = next_cb_index++;
    desc.cbs.push_back(CBDescriptor{
        .total_size = matmul_M_t * matmul_N_t * partial_tile_size,
        .core_ranges = CoreRangeSet(core_grid),
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_matmul_interm_tiled_id),
            .data_format = partial_data_format,
            .page_size = partial_tile_size,
        }}},
    });

    // NOTE: Most kernels create RM CB with tile_size pages and num_tile number of pages.
    // Using stick pages led to PCC issues.
    uint32_t cb_matmul_result_rm_id = next_cb_index++;
    desc.cbs.push_back(CBDescriptor{
        // untilize will write padded rows, so this must be sized to avoid overflowing CB
        .total_size = matmul_M_t * matmul_N_t * tile_size,
        .core_ranges = CoreRangeSet(core_grid),
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_matmul_result_rm_id),
            .data_format = data_format,
            .page_size = tile_size,
        }}},
    });

    uint32_t cb_reduction_tiled_id =
        32;  // Invalid value for cb index since there is only 32 of them and the indices go from 0 to 31
    uint32_t cb_worker_ack_back_id =
        32;  // Invalid value for cb index since there is only 32 of them and the indices go from 0 to 31
    if (C_in_num_blocks > 1) {
        // Multi-core reduction step: each core computes a partial sum, then they reduce
        // Use same format as partials CB so reduction adds matching formats
        cb_reduction_tiled_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = matmul_M_t * matmul_N_t * partial_tile_size,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_reduction_tiled_id),
                .data_format = partial_data_format,
                .page_size = partial_tile_size,
            }}},
        });

        cb_worker_ack_back_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = tile_size,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_worker_ack_back_id),
                .data_format = data_format,
                .page_size = tile_size,
            }}},
        });
    }

    // fp32 running-partial accumulator for the exact reduction (see reduce_block_fp32_sfpu in
    // the compute kernel); avoids round-tripping the running partial through the interm CB.
    uint32_t cb_reduction_acc_tiled_id = 32;
    if (use_fp32_partials && use_fp32_exact) {
        cb_reduction_acc_tiled_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = matmul_M_t * matmul_N_t * partial_tile_size,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_reduction_acc_tiled_id),
                .data_format = partial_data_format,
                .page_size = partial_tile_size,
            }}},
        });
    }

    uint32_t cb_bias_tiled_id =
        32;  // Invalid value for cb index since there is only 32 of them and the indices go from 0 to 31
    if (use_bias) {
        cb_bias_tiled_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = matmul_N_t * tile_size,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_bias_tiled_id),
                .data_format = data_format,
                .page_size = tile_size,
            }}},
        });
    }

    const bool operand_split = config.enable_fp32_operand_split;
    TT_FATAL(
        !operand_split || (use_fp32_exact && tensor_args.weight_lo_tensor.has_value()),
        "enable_fp32_operand_split needs float32 data with fp32 dest accumulation and a weight_lo_tensor");
    uint32_t cb_x_hi_tiled_id = 32;
    uint32_t cb_x_lo_tiled_id = 32;
    uint32_t cb_weight_lo_tiled_id = 32;
    if (operand_split) {
        for (uint32_t* id : {&cb_x_hi_tiled_id, &cb_x_lo_tiled_id}) {
            *id = next_cb_index++;
            desc.cbs.push_back(CBDescriptor{
                .total_size = out_subblock_h * matmul_K_t * tile_size,
                .core_ranges = CoreRangeSet(core_grid),
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(*id),
                    .data_format = data_format,
                    .page_size = tile_size,
                }}},
            });
        }
        cb_weight_lo_tiled_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = matmul_K_t * matmul_N_t * tile_size,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_weight_lo_tiled_id),
                .data_format = data_format,
                .page_size = tile_size,
            }}},
        });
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

    const uint32_t device_num_dram_banks = geometry.num_dram_banks;
    const uint32_t dram_read_alignment = geometry.dram_read_alignment;
    const bool enable_dram_read_staging = geometry.enable_dram_read_staging;
    const uint32_t dram_read_scratch_page_bytes = geometry.dram_read_scratch_page_bytes;
    uint32_t cb_dram_read_scratch_id = 32;  // Invalid; set below if DRAM read staging is needed
    if (enable_dram_read_staging) {
        cb_dram_read_scratch_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = dram_read_scratch_page_bytes,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_dram_read_scratch_id),
                .data_format = data_format,
                .page_size = dram_read_scratch_page_bytes,
            }}},
        });
    }

    // Tiny landing CB for the per-device [h_start, w_start] offset page (mask mode only).
    uint32_t cb_pad_offset_id = 32;  // Invalid; set below if masking is enabled
    if (mask_mode) {
        const uint32_t pad_offset_page_bytes = geometry.pad_offset_page_bytes;
        cb_pad_offset_id = next_cb_index++;
        desc.cbs.push_back(CBDescriptor{
            .total_size = pad_offset_page_bytes,
            .core_ranges = CoreRangeSet(core_grid),
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb_pad_offset_id),
                .data_format = tt::DataFormat::UInt32,
                .page_size = pad_offset_page_bytes,
            }}},
        });
    }

    // L1 pre-fetch buffer for kernels > 1x1x1 with no dilation: gathers the spatial receptive field from DRAM
    // once per spatial block, then vol2col reads from L1. Whether it exists, and how many rows of
    // coalesced-read scratch it carries, is the plan's decision (plan_l1).
    const uint32_t W_shard_full_for_coalesce =
        (config.W_out_block - 1) * operation_attributes.stride[2] + operation_attributes.kernel_size[2];
    const uint32_t coalesced_read_row_bytes = C_in_block_bytes;

    uint32_t cb_input_shard_id = 32;  // Invalid; set below if using L1 prefetch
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
            cb_input_shard_id = next_cb_index++;
            desc.cbs.push_back(CBDescriptor{
                .total_size = shard_bytes_alloc,
                .core_ranges = CoreRangeSet(core_grid),
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<uint8_t>(cb_input_shard_id),
                    .data_format = data_format,
                    .page_size = C_in_block_bytes,
                }}},
            });

            log_debug(
                tt::LogOp,
                "L1 prefetch: T_shard_max={}, H_shard_max={}, W_shard_max={}, shard_positions={}, "
                "scratch_positions={}, shard_bytes={}, cb_id={}",
                T_shard_max,
                H_shard_max,
                W_shard_max,
                geometry.shard_positions,
                coalesced_scratch_rows * W_shard_max,
                shard_bytes_alloc,
                cb_input_shard_id);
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

    log_debug(tt::LogOp, "Channels: C_in={}, C_out={}", C_in, C_out);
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
        "DRAM read staging: enable={}, alignment={}, scratch_page_bytes={}, cb_id={}",
        enable_dram_read_staging,
        dram_read_alignment,
        dram_read_scratch_page_bytes,
        cb_dram_read_scratch_id);

    // The per-core work layout follows from the attributes, the channels and the grid only; each call places its
    // output rectangles on it (conv3d_slot_ranges), so one program serves every input size.
    const Conv3dPlacement placement = conv3d_placement(operation_attributes, tensor_args);
    log_debug(
        tt::LogOp,
        "Parallelization: C_in_num_blocks={}, c_in_parallel_factor={}, c_out_parallel_factor={}, spatial_slots={}, "
        "row_strips={}, num_groups={}",
        placement.C_in_num_blocks,
        placement.c_in_parallel_factor,
        placement.c_out_parallel_factor,
        placement.spatial_slots,
        placement.place_in_rectangles,
        placement.num_groups);

    // Set up semaphore for synchronization. It is dual-purpose.
    // On the reducer core, it tracks the number of workers that are done with an output block.
    // On the worker core, it is a valid bit indicating the worker can continue.
    uint32_t semaphore_id = static_cast<uint32_t>(desc.semaphores.size());
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = semaphore_id,
        .core_ranges = CoreRangeSet(core_grid),
        .initial_value = 0,
    });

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

    std::vector<uint32_t> reader_compile_time_args = {
        cb_vol2col_rm_id,
        C_in,
        C_out,
        operation_attributes.padding[0],
        operation_attributes.padding[1],
        operation_attributes.padding[2],
        operation_attributes.kernel_size[0],
        operation_attributes.kernel_size[1],
        operation_attributes.kernel_size[2],
        config.T_out_block,
        config.H_out_block,
        config.W_out_block,
        C_out_num_blocks,
        in_row_size_bytes,
        C_in_block_bytes,
        out_row_size_bytes,
        is_padding_zeros,
        semaphore_id,
        operation_attributes.stride[0],
        operation_attributes.stride[1],
        operation_attributes.stride[2],
        operation_attributes.dilation[0],
        operation_attributes.dilation[1],
        operation_attributes.dilation[2],
        cb_input_shard_id,
        T_shard_max,
        H_shard_max,
        W_shard_max,
        patch_pad_bytes,
        gather_trids,
        static_cast<uint32_t>(enable_coalesced_shard_reads),
        coalesced_scratch_rows,
        cb_dram_read_scratch_id,
        static_cast<uint32_t>(enable_dram_read_staging),
        dram_read_alignment,
        static_cast<uint32_t>(halo_mode),
        static_cast<uint32_t>(mask_mode),
        operation_attributes.logical_h_mask,
        operation_attributes.logical_w_mask,
        cb_pad_offset_id};
    tt::tt_metal::TensorAccessorArgs(*input_tensor.buffer()).append_to(reader_compile_time_args);
    // Halo buffer accessor follows the input accessor (nullptr when not in halo mode, like bias).
    tt::tt_metal::TensorAccessorArgs(halo_mode ? tensor_args.halo_buffer.value().buffer() : nullptr)
        .append_to(reader_compile_time_args);
    // Per-device offset accessor follows the halo accessor (nullptr when not masking).
    tt::tt_metal::TensorAccessorArgs(mask_mode ? tensor_args.pad_offset_tensor.value().buffer() : nullptr)
        .append_to(reader_compile_time_args);

    KernelDescriptor reader_desc;
    reader_desc.kernel_source = "ttnn/cpp/ttnn/operations/experimental/conv3d/device/kernels/reader_vol2col.cpp";
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = CoreRangeSet(core_grid);
    reader_desc.compile_time_args = std::move(reader_compile_time_args);
    reader_desc.config = ReaderConfigDescriptor{};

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

    std::vector<uint32_t> compute_compile_time_args = {
        cb_vol2col_rm_id,
        cb_vol2col_tiled_id,
        cb_weight_tiled_id,
        cb_bias_tiled_id,
        cb_matmul_interm_tiled_id,
        cb_matmul_result_rm_id,
        cb_reduction_tiled_id,
        cb_worker_ack_back_id,
        num_patches,
        matmul_M_t,
        matmul_K_t,
        matmul_N_t,
        (uint32_t)use_bias,
        config.T_out_block,
        config.H_out_block,
        config.W_out_block,
        C_out_num_blocks,
        in0_num_subblocks,
        in1_num_subblocks,
        in0_block_w,
        out_subblock_h,
        out_subblock_w,
        semaphore_id,
        (uint32_t)use_fp32_partials,
        // Stream final output rows only for many small output writes when there is a writer tail to overlap.
        (uint32_t)(enable_streaming_output ? 1 : 0),
        cb_reduction_acc_tiled_id,
        (uint32_t)use_fp32_exact,
        cb_x_hi_tiled_id,
        cb_x_lo_tiled_id,
        cb_weight_lo_tiled_id,
        (uint32_t)operand_split};

    // Deliver every CB the fp32 tail reads UnpackToDestFp32 -- interm (untilize/bias read-back),
    // bias, and, with multiple C_in blocks, reduction + acc. Without the flag the unpacker rounds
    // their fp32 tiles to TF32 on the way into DST; for the bias specifically, an unflagged CB
    // also breaks unary_bcast on Wormhole (see add_bias_inplace_sfpu in the compute kernel).
    // Empty (default) when use_fp32_exact is off.
    std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode;
    if (use_fp32_exact) {
        unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
        unpack_to_dest_mode[cb_matmul_interm_tiled_id] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        if (use_bias) {
            unpack_to_dest_mode[cb_bias_tiled_id] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        }
        if (use_fp32_partials) {
            unpack_to_dest_mode[cb_reduction_tiled_id] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[cb_reduction_acc_tiled_id] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        }
        if (operand_split) {
            unpack_to_dest_mode[cb_vol2col_rm_id] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
            unpack_to_dest_mode[cb_vol2col_tiled_id] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        }
    }

    KernelDescriptor compute_desc;
    compute_desc.kernel_source = "ttnn/cpp/ttnn/operations/experimental/conv3d/device/kernels/compute.cpp";
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = CoreRangeSet(core_grid);
    compute_desc.compile_time_args = std::move(compute_compile_time_args);
    compute_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = unpack_to_dest_mode,
        .math_approx_mode = math_approx_mode,
    };

    std::vector<uint32_t> writer_compile_time_args = {
        cb_matmul_result_rm_id,
        cb_weight_tiled_id,
        cb_bias_tiled_id,
        cb_matmul_interm_tiled_id,
        cb_reduction_tiled_id,
        cb_worker_ack_back_id,
        config.T_out_block,
        config.H_out_block,
        config.W_out_block,
        C_out_num_blocks,
        matmul_M_t,
        matmul_K_t,
        matmul_N_t,
        num_patches_tile_padded,
        out_row_size_bytes,
        C_out_block_bytes,
        (uint32_t)use_bias,
        semaphore_id,
        static_cast<uint32_t>(enable_streaming_output),
        operation_attributes.output_pad_h,
        operation_attributes.output_pad_w,
        cb_weight_lo_tiled_id,
        (uint32_t)operand_split};
    tt::tt_metal::TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(*weight_tensor.buffer()).append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(bias_tensor.has_value() ? bias_tensor.value().buffer() : nullptr)
        .append_to(writer_compile_time_args);
    tt::tt_metal::TensorAccessorArgs(operand_split ? tensor_args.weight_lo_tensor.value().buffer() : nullptr)
        .append_to(writer_compile_time_args);

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = "ttnn/cpp/ttnn/operations/experimental/conv3d/device/kernels/writer.cpp";
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = CoreRangeSet(core_grid);
    writer_desc.compile_time_args = std::move(writer_compile_time_args);
    writer_desc.config = WriterConfigDescriptor{};

    const auto runtime_args = conv3d_runtime_args(placement, operation_attributes, tensor_args, output_tensor);
    reader_desc.runtime_args.reserve(num_cores);
    compute_desc.runtime_args.reserve(num_cores);
    writer_desc.runtime_args.reserve(num_cores);
    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
        const CoreCoord& core = placement.cores[core_id];
        const auto& role = placement.roles[core_id];
        log_debug(
            tt::LogOp,
            "Core ({},{}): member={}, c_in_idx={}, c_out_idx={}, slot={}, reduction_group={}",
            core.x,
            core.y,
            role.member,
            role.c_in_idx,
            role.c_out_idx,
            role.slot,
            role.reduction_group_id);
        reader_desc.runtime_args.emplace_back(core, runtime_args[kReaderKernel][core_id]);
        compute_desc.runtime_args.emplace_back(core, runtime_args[kComputeKernel][core_id]);
        writer_desc.runtime_args.emplace_back(core, runtime_args[kWriterKernel][core_id]);
    }

    std::optional<mcast::Mcast> weights_mcast;
    if (placement.share_weights) {
        auto* device = input_tensor.device();
        const auto& grid = placement.grid_size;
        std::vector<CoreRange> member_ranges;
        for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
            if (placement.roles[core_id].member) {
                member_ranges.emplace_back(placement.cores[core_id], placement.cores[core_id]);
            }
        }
        const CoreRangeSet member_cores(std::move(member_ranges));
        // Compact groups use their first member as sender.
        mcast::McastSenderConfig weight_senders = mcast::McastFixedSenderConfig{};
        if (placement.place_in_rectangles) {
            // Sender column staggering (SDPA-style): for each group pick the slot inside its strip whose physical
            // column is furthest from the columns already chosen by previous groups' senders. This spreads DRAM
            // weight reads (and ack convergence) across columns / DRAM channels instead of stacking every sender
            // on column 0. The first group keeps the top-left sender. The sender still runs compute as a normal
            // group member. Strip cells beyond the members receive the weights but do not acknowledge.
            std::vector<uint32_t> used_sender_phys_xs;
            used_sender_phys_xs.reserve(placement.num_groups);
            mcast::McastExplicitFixedSenderConfig strip_senders;
            strip_senders.senders_per_group.reserve(placement.num_groups);
            for (uint32_t gid = 0; gid < placement.num_groups; ++gid) {
                const uint32_t strip_y_start = gid * placement.rows_per_group;
                uint32_t sender_slot = 0;
                if (!used_sender_phys_xs.empty()) {
                    uint32_t best_min_dist = 0;
                    for (uint32_t slot = 0; slot < placement.spatial_slots; ++slot) {
                        const CoreCoord cand{slot % grid.x, strip_y_start + (slot / grid.x)};
                        const uint32_t cand_phys_x = (uint32_t)device->worker_core_from_logical_core(cand).x;
                        uint32_t min_dist = UINT32_MAX;
                        for (uint32_t used_x : used_sender_phys_xs) {
                            min_dist =
                                std::min(min_dist, cand_phys_x > used_x ? cand_phys_x - used_x : used_x - cand_phys_x);
                        }
                        if (min_dist > best_min_dist) {
                            best_min_dist = min_dist;
                            sender_slot = slot;
                        }
                    }
                }
                const CoreCoord sender{sender_slot % grid.x, strip_y_start + (sender_slot / grid.x)};
                used_sender_phys_xs.push_back((uint32_t)device->worker_core_from_logical_core(sender).x);
                strip_senders.senders_per_group.push_back(sender);
                log_debug(
                    tt::LogOp,
                    "Weight group {}: {} members in rows {}..{}, sender logical({},{})",
                    gid,
                    placement.spatial_slots,
                    strip_y_start,
                    strip_y_start + placement.rows_per_group - 1,
                    sender.x,
                    sender.y);
            }
            weight_senders = std::move(strip_senders);
        }
        const CoreRangeSet receivers =
            placement.place_in_rectangles
                ? CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, (placement.num_groups * placement.rows_per_group) - 1}))
                : member_cores;
        weights_mcast.emplace(
            *device,
            mcast::McastConfig{
                .noc = tt::tt_metal::detail::preferred_noc_for_dram_write(device->arch()),
                .handshake_cores = placement.place_in_rectangles ? std::make_optional(member_cores) : std::nullopt,
                .irregular_receiver_set_mode = dataflow_kernel_lib::TransferMode::ChainUnicast},
            receivers,
            /*receiver_group_size=*/placement.place_in_rectangles ? placement.rows_per_group * grid.x
                                                                  : placement.spatial_slots,
            weight_senders);
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(compute_desc));
    if (weights_mcast) {
        weights_mcast->attach(
            desc, "weights_mcast", std::array{std::ref(writer_desc)}, static_cast<uint32_t>(desc.semaphores.size()));
    } else {
        mcast::attach_absent_mcast(writer_desc, "weights_mcast");
    }
    desc.kernels.push_back(std::move(writer_desc));

    return desc;
}

void Conv3dProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const Conv3dParams& operation_attributes,
    const Conv3dInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const Conv3dPlacement placement = conv3d_placement(operation_attributes, tensor_args);
    const auto runtime_args = conv3d_runtime_args(placement, operation_attributes, tensor_args, tensor_return_value);
    for (uint32_t kernel : {kReaderKernel, kComputeKernel, kWriterKernel}) {
        for (uint32_t core_id = 0; core_id < placement.num_cores; ++core_id) {
            const auto& args = runtime_args[kernel][core_id];
            auto& cached = tt::tt_metal::GetRuntimeArgs(program, kernel, placement.cores[core_id]);
            TT_FATAL(
                args.size() <= cached.size(),
                "conv3d: kernel {} core ({},{}) takes {} runtime args but the cached program has {}",
                kernel,
                placement.cores[core_id].x,
                placement.cores[core_id].y,
                args.size(),
                cached.size());
            std::copy(args.begin(), args.end(), cached.data());
        }
    }
}

}  // namespace ttnn::experimental::prim

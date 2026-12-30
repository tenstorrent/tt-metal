// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw_q_program_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/sdpa_bw_grouping.hpp"
#include "metal/common/sdpa_work_split.hpp"
#include "sdpa_bw_q_device_operation.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/dataflow/sdpa_bw_q_reader_kernel.cpp";

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/dataflow/sdpa_bw_q_writer_kernel.cpp";

constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/compute/sdpa_bw_q_compute_kernel.cpp";

// Reader runtime args
constexpr uint32_t kGradOutputBufferIdx = 0;
constexpr uint32_t kAttnOutputBufferIdx = 1U;
constexpr uint32_t kQueryBufferIdx = 2U;
constexpr uint32_t kKeyBufferIdx = 3U;
constexpr uint32_t kValueBufferIdx = 4U;
constexpr uint32_t kAttnMaskBufferIdx = 5U;
constexpr uint32_t kIntermediatesBufferIdx = 6U;
constexpr uint32_t kGateBufferIdx = 7U;

// Writer runtime args
constexpr uint32_t kGradQueryBufferIdx = 0;
constexpr uint32_t kUScalerOutputBufferIdx = 1U;
constexpr uint32_t kGradGateBufferIdx = 2U;
constexpr uint32_t kGatedGradOutputBufferIdx = 3U;

// Kernel handles in the built Program: the push order of ProgramDescriptor::kernels. The group 2 compute kernel (3)
// exists only for an uneven row split. override_runtime_arguments() rewrites the reader's and the writer's addresses,
// and the reader's and the compute kernels' tile ranges.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;
constexpr uint32_t kComputeGroup1Kernel = 2U;
constexpr uint32_t kComputeGroup2Kernel = 3U;

// Circular buffer indices
constexpr auto kGradOutputCbIndex = tt::CBIndex::c_0;
constexpr auto kAttnOutputCbIndex = tt::CBIndex::c_1;
constexpr auto kQueryCbIndex = tt::CBIndex::c_2;
constexpr auto kKeyCbIndex = tt::CBIndex::c_3;
constexpr auto kValueCbIndex = tt::CBIndex::c_4;
constexpr auto kAttnMaskCbIndex = tt::CBIndex::c_5;
constexpr auto kIntermediatesCbIndex = tt::CBIndex::c_6;
constexpr auto kMatMulReduceCbIndex = tt::CBIndex::c_7;
constexpr auto kGradQueryAccumCbIndex = tt::CBIndex::c_8;
constexpr auto kAttentionWeightsCbIndex = tt::CBIndex::c_9;
constexpr auto kGradAttentionCbIndex = tt::CBIndex::c_10;
constexpr auto kGradScoresCbIndex = tt::CBIndex::c_11;
constexpr auto kUScalarRowCbIndex = tt::CBIndex::c_12;
constexpr auto kGradQueryCbIndex = tt::CBIndex::c_13;
constexpr auto kUScalerOutputCbIndex = tt::CBIndex::c_14;
constexpr auto kGateCbIndex = tt::CBIndex::c_15;                  // Input: gate G row
constexpr auto kGradGateCbIndex = tt::CBIndex::c_16;              // Output: grad_gate = dY * Y * (1 - sigmoid(G))
constexpr auto kGatedGradOutputCbIndex = tt::CBIndex::c_17;       // Output: gated dO to DRAM for KV kernel
constexpr auto kGatedGradOutputLocalCbIndex = tt::CBIndex::c_18;  // Compute-local gated dO for dP matmul

constexpr uint32_t kSingleTileBuffer = 1U;
constexpr uint32_t kNumOfIntermCBTiles = 1U;  // single FP32 logsumexp tile per Q row

const std::string kUseAttnMaskDefKey = "USE_ATTN_MASK";
const std::string kCausalMaskDefKey = "CAUSAL_MASK";
const std::string kBalancedParallelismDefKey = "BALANCED_PARALLELISM";
const std::string kHasGateDefKey = "HAS_GATE";
const std::string kComputeGradQueryDefKey = "COMPUTE_GRAD_QUERY";
const std::string kComputeUScalerDefKey = "COMPUTE_U_SCALER";
const std::string kComputeGradGateDefKey = "COMPUTE_GRAD_GATE";
const std::string kComputeGatedGradOutputDefKey = "COMPUTE_GATED_GRAD_OUTPUT";
const std::string kComputeUDefKey = "COMPUTE_U";
const std::string kReadAttnOutputDefKey = "READ_ATTN_OUTPUT";
const std::string kReadGateDefKey = "READ_GATE";

// Which outputs to produce and which inputs they read, derived once from the requested outputs and passed to the
// kernels as defines, so the CBs and the kernels agree on them. Without grad_Q there is no K/V loop: Q, K, V, the
// mask, the intermediates and the dP/dS/dQ chain are all unused, and u_scaler and the gate outputs only need dY, Y
// and G. u = rowsum(dY * Y) feeds grad_Q's dS and the u_scaler output; Y feeds u and grad_gate (the gated dO alone
// doesn't read it); G feeds the gate helper, which produces grad_gate, the gated dO output and grad_Q's dP operand.
struct QFlags {
    bool grad_query = false;
    bool u_scaler = false;
    bool grad_gate = false;
    bool gated_grad_output = false;
    bool u = false;
    bool read_attn_output = false;
    bool read_gate = false;
    // dY is the dP operand (grad_Q without a gate), so a work item keeps all its heads' dY rows; otherwise each
    // head's dY row is popped once the u / gate prologue has used it.
    bool keep_grad_output = false;
};

QFlags q_flags(const ttml::metal::ops::sdpa_bw::device::q::operation_attributes_t& args) {
    QFlags f;
    f.grad_query = args.outputs.grad_query;
    f.u_scaler = args.outputs.u_scaler;
    f.grad_gate = args.outputs.grad_gate;
    f.gated_grad_output = args.outputs.gated_grad_output;
    f.u = f.grad_query || f.u_scaler;
    f.read_attn_output = f.u || f.grad_gate;
    f.read_gate = args.has_gate && (f.grad_query || f.gated_grad_output || f.grad_gate);
    f.keep_grad_output = f.grad_query && !args.has_gate;
    return f;
}

// q_cb_plan is the one place that sizes the CBs: the factory pushes them from it and the heads_per_item pick sums it
// (program_utils.hpp's push_cbs and l1_bytes), so the L1 fit cannot drift from the program. A work item holds
// heads_per_item heads' Q, lse, u and dQ accumulator (and dY when it is the dP operand); Y, G and the outputs stream
// one head row at a time.
constexpr size_t kNumQCbs = 19U;

std::array<ttml::metal::CbPlanEntry, kNumQCbs> q_cb_plan(
    const QFlags& f,
    bool has_gate,
    ttml::metal::AttentionMaskType mask_type,
    uint32_t qWt,
    uint32_t kWt,
    uint32_t vWt,
    uint32_t heads_per_item) {
    constexpr auto bf16 = tt::DataFormat::Float16_b;
    constexpr auto fp32 = tt::DataFormat::Float32;
    const uint32_t d = heads_per_item;
    const auto if_ = [](bool cond, uint32_t tiles) { return cond ? tiles : 0U; };
    const bool q = f.grad_query;
    return {{
        {kGradOutputCbIndex, bf16, 2U * (f.keep_grad_output ? d : 1U) * vWt},
        {kAttnOutputCbIndex, bf16, if_(f.read_attn_output, 2U * vWt)},
        {kQueryCbIndex, bf16, if_(q, 2U * d * qWt)},
        {kKeyCbIndex, bf16, if_(q, 2U * kWt)},
        {kValueCbIndex, bf16, if_(q, 2U * vWt)},
        {kAttnMaskCbIndex, bf16, if_(q && mask_type != ttml::metal::AttentionMaskType::None, 2U * kSingleTileBuffer)},
        {kIntermediatesCbIndex, fp32, if_(q, 2U * d * kNumOfIntermCBTiles)},
        {kGradQueryAccumCbIndex, fp32, if_(q, d * qWt)},
        {kAttentionWeightsCbIndex, fp32, if_(q, kSingleTileBuffer)},
        {kGradAttentionCbIndex, fp32, if_(q, kSingleTileBuffer)},
        {kGradScoresCbIndex, fp32, if_(q, kSingleTileBuffer)},
        {kGradQueryCbIndex, bf16, if_(q, 2U * qWt)},
        // compute_u_scalar_row also uses cb_u_scalar_row as the scratch of the row reduction when an item has one
        // head; with more it keeps one u tile per head and reduces through cb_grad_attn_weights.
        {kMatMulReduceCbIndex, fp32, if_(f.u, kSingleTileBuffer)},
        {kUScalarRowCbIndex, fp32, if_(f.u, d * kSingleTileBuffer)},
        {kUScalerOutputCbIndex, fp32, if_(f.u_scaler, kSingleTileBuffer)},
        {kGateCbIndex, bf16, if_(has_gate && f.read_gate, 2U * vWt)},
        {kGradGateCbIndex, bf16, if_(has_gate && f.grad_gate, 2U * vWt)},
        {kGatedGradOutputCbIndex, bf16, if_(has_gate && f.gated_grad_output, 2U * vWt)},
        // Gated dO as the dP operand, so only for grad_Q.
        {kGatedGradOutputLocalCbIndex, bf16, if_(has_gate && q, d * vWt)},
    }};
}

// How the rows split over the cores: for causal attention with an even number of sequence tiles and more rows than
// cores, pairs of a light and a heavy row (balanced parallelism), else split_work_to_cores' row split. Either way the
// cores with work are the first `num_cores` of the walk, core i being {i / num_cores_y, i % num_cores_y}. Pairing
// balances the causal K/V loop, which only runs for grad_Q; without it every row costs the same. A paired item
// covers heads_per_item heads of one K/V group (sdpa_bw_grouping.hpp); elsewhere it is one head's row.
struct QLayout {
    QFlags flags;
    bool balanced = false;
    uint32_t heads_per_item = 1U;
    uint32_t num_cores = 0U;
    std::array<ttml::metal::CbPlanEntry, kNumQCbs> cbs{};
};

QLayout plan_q(
    const ttml::metal::ops::sdpa_bw::device::q::operation_attributes_t& args,
    const ttml::metal::ops::sdpa_bw::device::q::tensor_args_t& tensor_args) {
    const auto [qB, qNH, qS, qEmbd] = tensor_args.query.padded_shape().to_array_4D();
    const uint32_t kNH = tensor_args.key.padded_shape()[1];
    const uint32_t qWt = qEmbd / tt::constants::TILE_WIDTH;
    const uint32_t kWt = tensor_args.key.padded_shape()[3] / tt::constants::TILE_WIDTH;
    const uint32_t vWt = tensor_args.value.padded_shape()[3] / tt::constants::TILE_WIDTH;
    const uint32_t St = qS / tt::constants::TILE_HEIGHT;
    const uint32_t NC = qB * qNH;
    const uint32_t heads_per_group = qNH / kNH;
    auto* device = tensor_args.query.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_available_cores = grid.x * grid.y;

    QLayout layout;
    layout.flags = q_flags(args);
    layout.balanced = layout.flags.grad_query && (args.mask_type == ttml::metal::AttentionMaskType::Causal) &&
                      (St % 2 == 0) && (NC * St > num_available_cores) && (St > 0);

    const auto plan_for = [&](uint32_t d) {
        return q_cb_plan(layout.flags, args.has_gate, args.mask_type, qWt, kWt, vWt, d);
    };
    const uint64_t l1_budget = ttml::metal::available_l1_bytes(*device);
    const auto fits = [&](uint32_t d) { return ttml::metal::l1_bytes(plan_for(d)) <= l1_budget; };
    if (args.heads_per_item > 1U) {
        TT_FATAL(
            layout.balanced,
            "SDPABackwardQ: heads_per_item {} needs causal attention with light/heavy pairing (grad_query, an even "
            "number of sequence tiles and more rows than cores)",
            args.heads_per_item);
        TT_FATAL(
            fits(args.heads_per_item),
            "SDPABackwardQ: heads_per_item {} needs {} bytes of L1 per core but only {} are available",
            args.heads_per_item,
            ttml::metal::l1_bytes(plan_for(args.heads_per_item)),
            l1_budget);
        layout.heads_per_item = args.heads_per_item;
    } else if (args.heads_per_item == 0U && layout.balanced) {
        layout.heads_per_item = ttml::metal::sdpa_bw_grouping::pick_heads_per_item(
            heads_per_group, uint64_t{qB} * kNH * (St / 2U), St, kWt, vWt, num_available_cores, fits);
    }

    const uint32_t units = layout.balanced ? NC / layout.heads_per_item * (St / 2U) : NC * St;
    layout.num_cores = std::min(num_available_cores, units);
    layout.cbs = plan_for(layout.heads_per_item);
    return layout;
}

}  // namespace

namespace ttml::metal::ops::sdpa_bw::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPABackwardQDeviceOperation, SDPABackwardQProgramFactory);
TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPABackwardQDeviceOperation, SDPABackwardQPerDeviceProgramFactory);

/**
 * Set up the runtime arguments for the 4 relevant kernels (reader, writer, compute G1, compute G2)
 *        for each core in the grid.
 */
/**
 * Set up the runtime arguments for balanced parallelism mode.
 * In this mode, work is distributed by pairs rather than rows.
 * Each pair consists of a "light" row (early in sequence, less work) and
 * a "heavy" row (late in sequence, more work), providing balanced total work.
 */
void assign_per_core_runtime_args_balanced(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::Buffer* grad_output_buffer,
    tt::tt_metal::Buffer* attn_output_buffer,
    tt::tt_metal::Buffer* query_buffer,
    tt::tt_metal::Buffer* key_buffer,
    tt::tt_metal::Buffer* value_buffer,
    tt::tt_metal::Buffer* intermediates_buffer,
    tt::tt_metal::Buffer* gate_buffer,
    tt::tt_metal::Buffer* grad_gate_buffer,
    tt::tt_metal::Buffer* gated_grad_output_buffer,
    tt::tt_metal::Buffer* grad_query_buffer,
    tt::tt_metal::Buffer* u_scaler_buffer,
    const uint32_t num_cores,
    const uint32_t num_cores_y,
    const std::vector<CoreItemRuns>& pair_distribution) {
    for (uint32_t i = 0; i < num_cores; i++) {
        const tt::tt_metal::CoreCoord core = {i / num_cores_y, i % num_cores_y};
        const auto [start_pair_idx, num_pairs] = pair_distribution[i].front();

        // Reader kernel: reuses num_rows_to_process = num_pairs, start_row = start_pair_idx
        tt::tt_metal::KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(grad_output_buffer);
        reader_args.push_back(attn_output_buffer);
        reader_args.push_back(query_buffer);
        reader_args.push_back(key_buffer);
        reader_args.push_back(value_buffer);
        reader_args.push_back(0U);  // mask_addr unused for balanced causal
        reader_args.push_back(intermediates_buffer);
        // An absent optional tensor's buffer is null: RTArgList writes 0 for it, with no binding.
        reader_args.push_back(gate_buffer);
        reader_args.push_back(num_pairs);
        reader_args.push_back(start_pair_idx);
        desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);

        // Writer kernel: num_rows_to_process = num_pairs, start_row = start_pair_idx
        tt::tt_metal::KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(grad_query_buffer);
        writer_args.push_back(u_scaler_buffer);
        writer_args.push_back(grad_gate_buffer);
        writer_args.push_back(gated_grad_output_buffer);
        writer_args.push_back(num_pairs);
        writer_args.push_back(start_pair_idx);
        desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);

        // Compute kernel: (start_pair_idx, num_pairs)
        desc.kernels[kComputeGroup1Kernel].emplace_runtime_args(core, {start_pair_idx, num_pairs});
    }
}

tt::tt_metal::ProgramDescriptor SDPABackwardQProgramFactory::create_with_ranges(
    const q::operation_attributes_t& args,
    const q::tensor_args_t& tensor_args,
    q::tensor_return_value_t& output,
    const std::vector<uint32_t>& key_tile_ranges) {
    const QLayout layout = plan_q(args, tensor_args);
    const bool compute_grad_query = layout.flags.grad_query;
    const bool compute_u_scaler = layout.flags.u_scaler;
    const bool compute_grad_gate = layout.flags.grad_gate;
    const bool compute_gated_grad_output = layout.flags.gated_grad_output;
    const bool compute_u = layout.flags.u;
    const bool read_attn_output = layout.flags.read_attn_output;
    const bool read_gate = layout.flags.read_gate;
    const uint32_t heads_per_item = layout.heads_per_item;

    // -------------------------------------------------------------------------
    // 1) Setup device, data formats, tile sizes, and compute split
    // -------------------------------------------------------------------------
    const auto& grad_output = tensor_args.grad_output;
    const auto& attn_output = tensor_args.attn_output;
    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    const auto& intermediates = tensor_args.intermediates;
    const auto& gate = tensor_args.gate;

    auto* device = grad_output.device();
    tt::tt_metal::ProgramDescriptor desc;

    // Get tensor dimensions and extract heads from shapes
    const auto [qB, qNH, qS, qEmbd] = query.padded_shape().to_array_4D();
    const auto [kB, kNH, kS, kEmbd] = key.padded_shape().to_array_4D();
    const auto [vB, vNH, vS, vEmbd] = value.padded_shape().to_array_4D();

    // For query backward pass we split work over rows of Q
    const uint32_t St = qS / tt::constants::TILE_HEIGHT;  // num of tiles in seq len dim
    const uint32_t Kt = kS / tt::constants::TILE_HEIGHT;  // num of tiles in key/value seq len dim
    const uint32_t NC = qB * qNH;
    const uint32_t total_rows_to_process =
        NC * St;                   // total rows to process = batch_size * num_heads * num_tiles_in_seq_len
    const uint32_t q_heads = qNH;  // number of heads in Query
    const uint32_t kv_heads = kNH;
    const uint32_t heads_per_group =
        qNH / kv_heads;  // we read one group of K and V for every heads_per_group heads from Q

    const uint32_t qWt = qEmbd / tt::constants::TILE_WIDTH;  // num of tiles in Q/K inner dim
    const uint32_t vWt = vEmbd / tt::constants::TILE_WIDTH;  // num of tiles in V/dO/O inner dim

    // Scale factor from Q/K dimension (not V dimension)
    const float per_head_dim = static_cast<float>(qEmbd);
    const uint32_t scaler = std::bit_cast<uint32_t>(1.0F / std::sqrt(per_head_dim));
    const uint32_t minus_one = std::bit_cast<uint32_t>(-1.0F);
    const uint32_t custom_inf = std::bit_cast<uint32_t>(tt::tt_metal::hal::get_inf());

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;

    // -------------------------------------------------------------------------
    // Balanced Parallelism Decision
    // -------------------------------------------------------------------------
    // A paired sequence is one stack of heads_per_item heads of a K/V group: (batch * q_heads + head) / heads_per_item.
    const uint32_t pairs_per_seq = St / 2;
    const uint32_t total_pairs = NC / heads_per_item * pairs_per_seq;
    const bool use_balanced_parallelism = layout.balanced;

    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores{};
    tt::tt_metal::CoreRangeSet core_group_1{};
    tt::tt_metal::CoreRangeSet core_group_2{};
    uint32_t num_rows_per_core_group_1 = 0;
    uint32_t num_rows_per_core_group_2 = 0;
    std::vector<CoreItemRuns> pair_distribution;

    if (use_balanced_parallelism) {
        num_cores = layout.num_cores;
        all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size, false);
        core_group_1 = all_cores;

        // Light/heavy pairs go out as contiguous blocks, the same rule as the forward work split.
        pair_distribution = split_items_contiguous(total_pairs, num_cores);
        num_rows_per_core_group_1 = pair_distribution.empty() ? 0 : pair_distribution[0].front().num_items * 2;
    } else {
        auto work_split = tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, total_rows_to_process);
        num_cores = std::get<0>(work_split);
        all_cores = std::get<1>(work_split);
        core_group_1 = std::get<2>(work_split);
        core_group_2 = std::get<3>(work_split);
        num_rows_per_core_group_1 = std::get<4>(work_split);
        num_rows_per_core_group_2 = std::get<5>(work_split);
    }

    const uint32_t block_size = get_block_size(qWt, 4U);

    // -------------------------------------------------------------------------
    // 2) Create and configure circular buffers
    // -------------------------------------------------------------------------
    ttml::metal::push_cbs(desc, all_cores, layout.cbs);

    // -------------------------------------------------------------------------
    // 3) Create reader/writer kernels
    // -------------------------------------------------------------------------

    auto* grad_output_buffer = grad_output.buffer();
    auto* attn_output_buffer = attn_output.buffer();
    auto* query_buffer = query.buffer();
    auto* key_buffer = key.buffer();
    auto* value_buffer = value.buffer();
    auto* attn_mask_buffer = get_buffer_or_null(tensor_args.attn_mask);
    auto* intermediates_buffer = intermediates.buffer();

    auto* gate_buffer = args.has_gate ? gate.value().buffer() : nullptr;

    // An output is nullopt when it was not requested; its buffer is then null and gets placeholder accessor args
    // and a 0 address, so the writer's accessor offsets do not depend on the flags.
    auto& [grad_query_output, u_scaler_output, grad_gate_output, gated_grad_output_output] = output;
    auto* grad_query_buffer = get_buffer_or_null(grad_query_output);
    auto* u_scaler_buffer = get_buffer_or_null(u_scaler_output);
    auto* grad_gate_buffer = get_buffer_or_null(grad_gate_output);
    auto* gated_grad_output_buffer = get_buffer_or_null(gated_grad_output_output);

    // Configure defines
    std::map<std::string, std::string> reader_defines;
    std::map<std::string, std::string> writer_defines;
    std::map<std::string, std::string> compute_defines;

    // Common defines for all kernels
    compute_defines["REDUCE_OP"] = "PoolType::SUM";
    compute_defines["REDUCE_DIM"] = "ReduceDim::REDUCE_ROW";

    // Set defines based on mask type (mutually exclusive). The mask is only applied in the K/V loop, so without
    // grad_Q there is no mask CB and no mask define.
    if (compute_grad_query && args.mask_type == AttentionMaskType::Causal) {
        reader_defines[kCausalMaskDefKey] = "1";
        writer_defines[kCausalMaskDefKey] = "1";
        compute_defines[kCausalMaskDefKey] = "1";
    } else if (compute_grad_query && args.mask_type == AttentionMaskType::Arbitrary) {
        reader_defines[kUseAttnMaskDefKey] = "1";
        compute_defines[kUseAttnMaskDefKey] = "1";
    }

    // Add balanced parallelism define on top of mask type
    if (use_balanced_parallelism) {
        reader_defines[kBalancedParallelismDefKey] = "1";
        writer_defines[kBalancedParallelismDefKey] = "1";
        compute_defines[kBalancedParallelismDefKey] = "1";
    }
    // The ranges restrict the K/V loop, which only grad_Q runs.
    const bool has_ranges = !key_tile_ranges.empty() && compute_grad_query;
    if (has_ranges) {
        reader_defines["KV_RANGES"] = "1";
        compute_defines["KV_RANGES"] = "1";
    }

    // Gate: reader streams G, compute produces grad_gate + gated dO, writer flushes both
    if (args.has_gate) {
        reader_defines[kHasGateDefKey] = "1";
        writer_defines[kHasGateDefKey] = "1";
        compute_defines[kHasGateDefKey] = "1";
    }

    // Requested outputs
    const auto set_define_on_all = [&](const std::string& key) {
        reader_defines[key] = "1";
        writer_defines[key] = "1";
        compute_defines[key] = "1";
    };
    if (compute_grad_query) {
        set_define_on_all(kComputeGradQueryDefKey);
    }
    if (compute_u_scaler) {
        set_define_on_all(kComputeUScalerDefKey);
    }
    if (compute_grad_gate) {
        set_define_on_all(kComputeGradGateDefKey);
    }
    if (compute_gated_grad_output) {
        set_define_on_all(kComputeGatedGradOutputDefKey);
    }
    if (compute_u) {
        writer_defines[kComputeUDefKey] = "1";
        compute_defines[kComputeUDefKey] = "1";
    }
    if (read_attn_output) {
        reader_defines[kReadAttnOutputDefKey] = "1";
        compute_defines[kReadAttnOutputDefKey] = "1";
    }
    if (read_gate) {
        reader_defines[kReadGateDefKey] = "1";
        compute_defines[kReadGateDefKey] = "1";
    }

    // Per-arch math fidelity. Wormhole has HW bug TT #38306: HiFi4 + fp32_dest_acc + matmul_block
    // corrupts FP32 dest accumulation, so we use HiFi3 there. Blackhole is unaffected and uses HiFi4.
    const auto math_fidelity = (device->arch() == tt::ARCH::WORMHOLE_B0) ? tt::tt_metal::MathFidelity::HiFi3
                                                                         : tt::tt_metal::MathFidelity::HiFi4;

    // Reader compile-time arguments
    std::vector<uint32_t> reader_compile_args = {
        qWt,              // 0: Q/K width in tiles
        vWt,              // 1: V/dO/O width in tiles
        St,               // 2: sequence length in tiles
        q_heads,          // 3: number of query heads
        heads_per_group,  // 4: heads per group
        Kt,               // 5: key/value sequence length in tiles
        heads_per_item,   // 6: Q heads per work item (1 unless balanced)
    };
    tt::tt_metal::TensorAccessorArgs(grad_output_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(attn_output_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(query_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(key_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(value_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(attn_mask_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(intermediates_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(gate_buffer).append_to(reader_compile_args);

    // Kernels are pushed in the order of the k*Kernel handles: reader, writer, then the compute kernels.
    desc.kernels.push_back(
        make_reader_kernel_descriptor(all_cores, reader_compile_args, reader_defines, kReaderKernelPath));

    // Writer compile-time arguments
    std::vector<uint32_t> writer_compile_args = {
        qWt,             // 0: query width in tiles
        St,              // 1: sequence length in tiles
        vWt,             // 2: V/dO width in tiles (grad_gate / gated dO rows)
        heads_per_item,  // 3: Q heads per work item (1 unless balanced)
    };
    tt::tt_metal::TensorAccessorArgs(grad_query_buffer).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(u_scaler_buffer).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(grad_gate_buffer).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(gated_grad_output_buffer).append_to(writer_compile_args);

    desc.kernels.push_back(
        make_writer_kernel_descriptor(all_cores, writer_compile_args, writer_defines, kWriterKernelPath));

    // -------------------------------------------------------------------------
    // 4) Create compute kernels
    // -------------------------------------------------------------------------

    // Set UnpackToDestFp32 for buffers that must preserve full FP32 in DST registers.
    // These buffers use unpack-to-dest + SFPU path, never FPU (which truncates to TF32).
    auto create_unpack_to_dest_mode = []() {
        std::vector<tt::tt_metal::UnpackToDestMode> mode(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
        mode[tt::CBIndex::c_8] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kGradQueryAccumCbIndex
        mode[tt::CBIndex::c_9] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kAttentionWeightsCbIndex
        return mode;
    };

    if (use_balanced_parallelism) {
        const uint32_t max_pairs_per_core = pair_distribution.empty() ? 0 : pair_distribution[0].front().num_items;

        std::vector<uint32_t> compute_args = {
            max_pairs_per_core,  // 0: num_pairs (max pairs per core)
            qWt,                 // 1: Q/K inner dim in tiles
            vWt,                 // 2: V/dO/O inner dim in tiles
            St,                  // 3: num_seq_len / TILE_H
            scaler,              // 4: sqrt(Et) - sdpa scaler factor
            minus_one,           // 5: used to transform mask from 1/0 to 0/-1
            custom_inf,          // 6: used to transform mask from 0/-1 to 0/-inf
            block_size,          // 7: block size
            Kt,                  // 8: key/value seq len in tiles
            heads_per_item       // 9: Q heads per work item
        };

        desc.kernels.push_back(make_compute_kernel_descriptor(
            all_cores,
            compute_args,
            compute_defines,
            kComputeKernelPath,
            /*fp32_dest_acc_en=*/true,
            create_unpack_to_dest_mode(),
            math_fidelity,
            /*math_approx_mode=*/false));
    } else {
        // Group 1 compile-time arguments
        std::vector<uint32_t> compute_group_1_args = {
            num_rows_per_core_group_1,  // 0: per_core_block_cnt
            qWt,                        // 1: Q/K inner dim in tiles
            vWt,                        // 2: V/dO/O inner dim in tiles
            St,                         // 3: num_seq_len / TILE_H
            scaler,                     // 4: sqrt(Et) - sdpa scaler factor
            minus_one,                  // 5: used to transform mask from 1/0 to 0/-1
            custom_inf,                 // 6: used to transform mask from 0/-1 to 0/-inf
            block_size,                 // 7: block size
            Kt,                         // 8: key/value seq len in tiles
            1U                          // 9: Q heads per work item
        };
        desc.kernels.push_back(make_compute_kernel_descriptor(
            core_group_1,
            compute_group_1_args,
            compute_defines,
            kComputeKernelPath,
            /*fp32_dest_acc_en=*/true,
            create_unpack_to_dest_mode(),
            math_fidelity,
            /*math_approx_mode=*/false));

        // Group 2 compile-time arguments
        if (!core_group_2.ranges().empty()) {
            std::vector<uint32_t> compute_group_2_args = {
                num_rows_per_core_group_2,  // 0: per_core_block_cnt
                qWt,                        // 1: Q/K inner dim in tiles
                vWt,                        // 2: V/dO/O inner dim in tiles
                St,                         // 3: num_seq_len / TILE_H
                scaler,                     // 4: sqrt(Et) - sdpa scaler factor
                minus_one,                  // 5: used to transform mask from 1/0 to 0/-1
                custom_inf,                 // 6: used to transform mask from 0/-1 to 0/-inf
                block_size,                 // 7: block size
                Kt,                         // 8: key/value seq len in tiles
                1U                          // 9: Q heads per work item
            };
            desc.kernels.push_back(make_compute_kernel_descriptor(
                core_group_2,
                compute_group_2_args,
                compute_defines,
                kComputeKernelPath,
                /*fp32_dest_acc_en=*/true,
                create_unpack_to_dest_mode(),
                math_fidelity,
                /*math_approx_mode=*/false));
        }
    }

    // -------------------------------------------------------------------------
    // 5) Assign runtime args for each core
    // -------------------------------------------------------------------------
    // On a cache hit override_runtime_arguments() rewrites the buffer addresses (the k*BufferIdx slots) on the reader
    // and the writer. Row counts and offsets follow from the input shapes, which the program hash keys on.
    if (use_balanced_parallelism) {
        assign_per_core_runtime_args_balanced(
            desc,
            grad_output_buffer,
            attn_output_buffer,
            query_buffer,
            key_buffer,
            value_buffer,
            intermediates_buffer,
            gate_buffer,
            grad_gate_buffer,
            gated_grad_output_buffer,
            grad_query_buffer,
            u_scaler_buffer,
            num_cores,
            num_cores_y,
            pair_distribution);
    } else {
        for_each_core_with_work(
            num_cores,
            num_cores_y,
            core_group_1,
            core_group_2,
            num_rows_per_core_group_1,
            num_rows_per_core_group_2,
            [&](const CoreWork& work) {
                const auto& [core, core_index, num_rows, start_row, in_group_1] = work;
                tt::tt_metal::KernelDescriptor::RTArgList reader_args;
                reader_args.push_back(grad_output_buffer);
                reader_args.push_back(attn_output_buffer);
                reader_args.push_back(query_buffer);
                reader_args.push_back(key_buffer);
                reader_args.push_back(value_buffer);
                reader_args.push_back(attn_mask_buffer);
                reader_args.push_back(intermediates_buffer);
                reader_args.push_back(gate_buffer);
                reader_args.push_back(num_rows);
                reader_args.push_back(start_row);
                std::vector<uint32_t> compute_args = {start_row};
                if (has_ranges) {
                    // The fixed reader slots in this buffer are placeholders: only the ranges are appended.
                    std::vector<uint32_t> reader_vals(
                        sdpa_range_args::kQReaderFixedArgs + ttml::metal::kRangeValuesPerRow * num_rows);
                    compute_args.resize(sdpa_range_args::kQComputeFixedArgs + num_rows);
                    ttml::metal::write_q_range_args(
                        key_tile_ranges, start_row, num_rows, St, reader_vals, compute_args);
                    reader_args.append(std::vector<uint32_t>(
                        reader_vals.begin() + sdpa_range_args::kQReaderFixedArgs, reader_vals.end()));
                }
                desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);
                tt::tt_metal::KernelDescriptor::RTArgList writer_args;
                writer_args.push_back(grad_query_buffer);
                writer_args.push_back(u_scaler_buffer);
                writer_args.push_back(grad_gate_buffer);
                writer_args.push_back(gated_grad_output_buffer);
                writer_args.push_back(num_rows);
                writer_args.push_back(start_row);
                desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);
                tt::tt_metal::KernelDescriptor::RTArgList compute_rt;
                compute_rt.append(compute_args);
                desc.kernels[in_group_1 ? kComputeGroup1Kernel : kComputeGroup2Kernel].emplace_runtime_args(
                    core, compute_rt);
            });
    }

    // -------------------------------------------------------------------------
    // 6) Return the program descriptor
    // -------------------------------------------------------------------------
    return desc;
}

void SDPABackwardQProgramFactory::override_with_ranges(
    tt::tt_metal::Program& program,
    const q::operation_attributes_t& args,
    const q::tensor_args_t& tensor_args,
    q::tensor_return_value_t& tensor_return_value,
    const std::vector<uint32_t>& key_tile_ranges) {
    // Buffer addresses change, and in key-tile-range mode the ranges (below); row counts follow from the input shapes,
    // which the program hash keys on.
    const auto* grad_output_buffer = tensor_args.grad_output.buffer();
    const auto* attn_output_buffer = tensor_args.attn_output.buffer();
    const auto* query_buffer = tensor_args.query.buffer();
    const auto* key_buffer = tensor_args.key.buffer();
    const auto* value_buffer = tensor_args.value.buffer();
    const auto* mask_buffer = get_buffer_or_null(tensor_args.attn_mask);
    const auto* intermediates_buffer = tensor_args.intermediates.buffer();
    const auto* gate_buffer = get_buffer_or_null(tensor_args.gate);

    auto& [grad_query_tensor, u_scaler_tensor, grad_gate_tensor, gated_grad_output_tensor] = tensor_return_value;
    const auto* grad_query_buffer = get_buffer_or_null(grad_query_tensor);
    const auto* u_scaler_buffer = get_buffer_or_null(u_scaler_tensor);
    const auto* grad_gate_buffer = get_buffer_or_null(grad_gate_tensor);
    const auto* gated_grad_output_buffer = get_buffer_or_null(gated_grad_output_tensor);

    // The cores with work are the ones create_descriptor() gave runtime args; re-planning here would re-run the
    // grouping pick and the L1 query on every cache hit.

    auto& reader_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);

    ttml::metal::for_each_core_with_runtime_args(reader_runtime_args, [&](const tt::tt_metal::CoreCoord& core) {
        // Update input buffers for reader kernel
        {
            auto& runtime_args = reader_runtime_args[core.x][core.y];
            runtime_args[kGradOutputBufferIdx] = grad_output_buffer->address();
            runtime_args[kAttnOutputBufferIdx] = attn_output_buffer->address();
            runtime_args[kQueryBufferIdx] = query_buffer->address();
            runtime_args[kKeyBufferIdx] = key_buffer->address();
            runtime_args[kValueBufferIdx] = value_buffer->address();
            runtime_args[kAttnMaskBufferIdx] = get_address_or_zero(mask_buffer);
            runtime_args[kIntermediatesBufferIdx] = intermediates_buffer->address();
            runtime_args[kGateBufferIdx] = get_address_or_zero(gate_buffer);
        }

        // Update output buffers for writer kernel
        {
            auto& runtime_args = writer_runtime_args[core.x][core.y];
            runtime_args[kGradQueryBufferIdx] = get_address_or_zero(grad_query_buffer);
            runtime_args[kUScalerOutputBufferIdx] = get_address_or_zero(u_scaler_buffer);
            runtime_args[kGradGateBufferIdx] = get_address_or_zero(grad_gate_buffer);
            runtime_args[kGatedGradOutputBufferIdx] = get_address_or_zero(gated_grad_output_buffer);
        }
    });

    // Tile ranges change per call (they are not in the program hash): validate and rewrite each core's.
    // Key-tile-range mode is never paired (it needs an arbitrary mask), so the cores follow the unpaired row split.
    if (!key_tile_ranges.empty() && args.outputs.grad_query) {
        const auto [qB, qNH, qS, qEmbd] = tensor_args.query.padded_shape().to_array_4D();
        const auto [kB, kNH, kS, kEmbd] = tensor_args.key.padded_shape().to_array_4D();
        const auto grid = tensor_args.query.device()->compute_with_storage_grid_size();
        const uint32_t St = qS / tt::constants::TILE_HEIGHT;
        const uint32_t Kt = kS / tt::constants::TILE_HEIGHT;
        ttml::metal::validate_tile_ranges(key_tile_ranges, St, Kt, "SDPABackwardQ");
        const WorkSplit split = compute_work_split(grid, qB * qNH * St);
        auto& group_1_args = tt::tt_metal::GetRuntimeArgs(program, kComputeGroup1Kernel);
        for_each_core_with_work(split, [&](const CoreWork& work) {
            const auto& [core, core_index, num_rows, start_row, in_group_1] = work;
            auto& compute_args = in_group_1
                                     ? group_1_args[core.x][core.y]
                                     : tt::tt_metal::GetRuntimeArgs(program, kComputeGroup2Kernel)[core.x][core.y];
            ttml::metal::write_q_range_args(
                key_tile_ranges, start_row, num_rows, St, reader_runtime_args[core.x][core.y], compute_args);
        });
    }
}

tt::tt_metal::ProgramDescriptor SDPABackwardQProgramFactory::create_descriptor(
    const q::operation_attributes_t& args, const q::tensor_args_t& tensor_args, q::tensor_return_value_t& output) {
    return create_with_ranges(args, tensor_args, output, ttml::metal::shared_tile_ranges(args.key_tile_ranges));
}

void SDPABackwardQProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const q::operation_attributes_t& args,
    const q::tensor_args_t& tensor_args,
    q::tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    override_with_ranges(program, args, tensor_args, output, ttml::metal::shared_tile_ranges(args.key_tile_ranges));
}

tt::tt_metal::ProgramDescriptor SDPABackwardQPerDeviceProgramFactory::create_descriptor(
    const q::operation_attributes_t& args,
    const q::tensor_args_t& tensor_args,
    q::tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    return SDPABackwardQProgramFactory::create_with_ranges(
        args,
        tensor_args,
        output,
        ttml::metal::tile_ranges_of_device(args.key_tile_ranges, mesh_coordinate, tensor_args.query.device()->shape()));
}

void SDPABackwardQPerDeviceProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const q::operation_attributes_t& args,
    const q::tensor_args_t& tensor_args,
    q::tensor_return_value_t& output,
    const std::optional<ttnn::MeshCoordinate>& mesh_coordinate) {
    SDPABackwardQProgramFactory::override_with_ranges(
        program,
        args,
        tensor_args,
        output,
        ttml::metal::tile_ranges_of_device(args.key_tile_ranges, mesh_coordinate, tensor_args.query.device()->shape()));
}

}  // namespace ttml::metal::ops::sdpa_bw::device

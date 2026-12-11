// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw_q_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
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
// exists only for an uneven row split; override_runtime_arguments() touches only the reader and the writer.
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
constexpr auto kUExactCbIndex = tt::CBIndex::c_19;                // FP32 partial sums of u (UnpackToDestFp32)
constexpr auto kULoCbIndex = tt::CBIndex::c_20;                   // their TF32 remainder (compute_u_scalar_row)
// finalize_grad_query_row's row-sum correction of dS:
constexpr auto kPMmCbIndex = tt::CBIndex::c_21;        // P, default unpack mode, for P @ K
constexpr auto kPKAccumCbIndex = tt::CBIndex::c_22;    // sum_j P_j K_j
constexpr auto kDSDefaultCbIndex = tt::CBIndex::c_23;  // dS row sums: default-mode scratch
constexpr auto kDSSumCbIndex = tt::CBIndex::c_24;      // running dS sum
constexpr auto kRCbIndex = tt::CBIndex::c_25;          // dS row sums in every column
// With KV_RANGES the reader's per-row ranges follow its 10 fixed arguments, and the compute kernel's per-row counts
// follow its start row.
constexpr uint32_t kReaderRangeArgsBase = 10U;
constexpr uint32_t kComputeRangeArgsBase = 1U;

constexpr uint32_t kSingleTileBuffer = 1U;
constexpr uint32_t kNumOfIntermCBTiles = 1U;  // single FP32 logsumexp tile per Q row

const std::string kUseAttnMaskDefKey = "USE_ATTN_MASK";
const std::string kCausalMaskDefKey = "CAUSAL_MASK";
const std::string kBalancedParallelismDefKey = "BALANCED_PARALLELISM";
const std::string kHasGateDefKey = "HAS_GATE";

/**
 * Calculate work-balanced pair distribution for causal SDPA backward.
 *
 * For causal attention, row i within a sequence processes (i+1) K/V tiles.
 * By pairing row i with row (St-1-i), each pair has constant work = St+1.
 * This enables perfect work balance across cores.
 *
 * @param total_pairs Total number of pairs = NC * St / 2
 * @param num_cores Number of cores to distribute across
 * @return Vector of (start_pair_idx, num_pairs) for each core
 */
std::vector<std::pair<uint32_t, uint32_t>> calculate_balanced_pair_distribution(
    uint32_t total_pairs, uint32_t num_cores) {
    TT_FATAL(num_cores > 0, "calculate_balanced_pair_distribution: num_cores must be > 0");
    std::vector<std::pair<uint32_t, uint32_t>> distribution;
    distribution.reserve(num_cores);

    const uint32_t pairs_per_core = total_pairs / num_cores;
    const uint32_t remainder = total_pairs % num_cores;

    uint32_t current_pair = 0;
    for (uint32_t core = 0; core < num_cores; ++core) {
        const uint32_t pairs_for_this_core = pairs_per_core + (core < remainder ? 1 : 0);
        distribution.emplace_back(current_pair, pairs_for_this_core);
        current_pair += pairs_for_this_core;
    }

    return distribution;
}

// How the rows split over the cores: for causal attention with an even number of sequence tiles and more rows than
// cores, pairs of a light and a heavy row (balanced parallelism), else split_work_to_cores' row split. Either way the
// cores with work are the first `num_cores` of the walk, core i being {i / num_cores_y, i % num_cores_y}.
struct RowSplit {
    bool balanced = false;
    uint32_t num_cores = 0U;
};

RowSplit choose_row_split(
    ttml::metal::AttentionMaskType mask_type, uint32_t St, uint32_t NC, uint32_t num_available_cores) {
    const uint32_t total_rows = NC * St;
    const bool balanced = (mask_type == ttml::metal::AttentionMaskType::Causal) && (St % 2 == 0) &&
                          (total_rows > num_available_cores) && (St > 0);
    const uint32_t units = balanced ? NC * (St / 2U) : total_rows;
    return RowSplit{.balanced = balanced, .num_cores = std::min(num_available_cores, units)};
}

}  // namespace

namespace ttml::metal::ops::sdpa_bw::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPABackwardQDeviceOperation, SDPABackwardQProgramFactory);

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
    const std::vector<std::pair<uint32_t, uint32_t>>& pair_distribution) {
    for (uint32_t i = 0; i < num_cores; i++) {
        const tt::tt_metal::CoreCoord core = {i / num_cores_y, i % num_cores_y};
        const auto& [start_pair_idx, num_pairs] = pair_distribution[i];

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

tt::tt_metal::ProgramDescriptor SDPABackwardQProgramFactory::create_descriptor(
    const q::operation_attributes_t& args, const q::tensor_args_t& tensor_args, q::tensor_return_value_t& output) {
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
    auto input_data_format = datatype_to_dataformat_converter(grad_output.dtype());
    const uint32_t bfloat16_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t float32_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float32);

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
    const uint32_t kWt = kEmbd / tt::constants::TILE_WIDTH;
    const uint32_t vWt = vEmbd / tt::constants::TILE_WIDTH;  // num of tiles in V/dO/O inner dim

    // Scale factor from Q/K dimension (not V dimension)
    const float per_head_dim = static_cast<float>(qEmbd);
    const uint32_t scaler = std::bit_cast<uint32_t>(1.0F / std::sqrt(per_head_dim));
    const uint32_t minus_one = std::bit_cast<uint32_t>(-1.0F);
    const uint32_t custom_inf = std::bit_cast<uint32_t>(tt::tt_metal::hal::get_inf());

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;
    const uint32_t num_available_cores = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;

    // -------------------------------------------------------------------------
    // Balanced Parallelism Decision
    // -------------------------------------------------------------------------
    const uint32_t pairs_per_seq = St / 2;
    const uint32_t total_pairs = NC * pairs_per_seq;
    const RowSplit row_split = choose_row_split(args.mask_type, St, NC, num_available_cores);
    const bool use_balanced_parallelism = row_split.balanced;

    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores{};
    tt::tt_metal::CoreRangeSet core_group_1{};
    tt::tt_metal::CoreRangeSet core_group_2{};
    uint32_t num_rows_per_core_group_1 = 0;
    uint32_t num_rows_per_core_group_2 = 0;
    std::vector<std::pair<uint32_t, uint32_t>> pair_distribution;

    if (use_balanced_parallelism) {
        num_cores = std::min(num_available_cores, total_pairs);
        all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size, false);
        core_group_1 = all_cores;

        pair_distribution = calculate_balanced_pair_distribution(total_pairs, num_cores);
        num_rows_per_core_group_1 = pair_distribution.empty() ? 0 : pair_distribution[0].second * 2;
    } else {
        auto work_split = tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, total_rows_to_process);
        num_cores = std::get<0>(work_split);
        all_cores = std::get<1>(work_split);
        core_group_1 = std::get<2>(work_split);
        core_group_2 = std::get<3>(work_split);
        num_rows_per_core_group_1 = std::get<4>(work_split);
        num_rows_per_core_group_2 = std::get<5>(work_split);
    }

    const auto data_format = input_data_format;
    const auto precise_data_format = tt::DataFormat::Float32;

    const uint32_t block_size = get_block_size(qWt, 4U);

    // -------------------------------------------------------------------------
    // 2) Create and configure circular buffers
    // -------------------------------------------------------------------------

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kGradOutputCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * vWt));

    // O in its own dtype: FP32 when the forward wrote it in FP32 (fp32_output), for an FP32 u.
    const auto attn_output_data_format = datatype_to_dataformat_converter(tensor_args.attn_output.dtype());
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kAttnOutputCbIndex, attn_output_data_format, tt::tile_size(attn_output_data_format), 2 * vWt));

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kQueryCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * qWt));

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kKeyCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * kWt));

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kValueCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * vWt));

    // Create mask buffer if using attention mask from DRAM or generating causal mask on-the-fly
    // Not needed for AttentionMaskType::None
    if (args.mask_type != AttentionMaskType::None) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kAttnMaskCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * kSingleTileBuffer));
    }

    desc.cbs.push_back(make_cb_descriptor(
        all_cores,
        kIntermediatesCbIndex,
        precise_data_format,
        float32_single_tile_size_bytes,
        2 * kNumOfIntermCBTiles));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kMatMulReduceCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kGradQueryAccumCbIndex, precise_data_format, float32_single_tile_size_bytes, qWt));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kAttentionWeightsCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kGradAttentionCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kGradScoresCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kUScalarRowCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kPMmCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kPKAccumCbIndex, precise_data_format, float32_single_tile_size_bytes, qWt));
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kDSDefaultCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kDSSumCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kRCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kUExactCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kULoCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kGradQueryCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * qWt));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kUScalerOutputCbIndex, precise_data_format, float32_single_tile_size_bytes, kSingleTileBuffer));

    if (args.has_gate) {
        desc.cbs.push_back(
            make_cb_descriptor(all_cores, kGateCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * vWt));

        desc.cbs.push_back(
            make_cb_descriptor(all_cores, kGradGateCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * vWt));

        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kGatedGradOutputCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * vWt));

        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kGatedGradOutputLocalCbIndex, data_format, bfloat16_single_tile_size_bytes, vWt));
    }

    // -------------------------------------------------------------------------
    // 3) Create reader/writer kernels
    // -------------------------------------------------------------------------

    auto* grad_output_buffer = grad_output.buffer();
    auto* attn_output_buffer = attn_output.buffer();
    auto* query_buffer = query.buffer();
    auto* key_buffer = key.buffer();
    auto* value_buffer = value.buffer();
    auto* attn_mask_buffer = tensor_args.attn_mask.has_value() ? tensor_args.attn_mask.value().buffer() : nullptr;
    auto* intermediates_buffer = intermediates.buffer();

    auto* gate_buffer = args.has_gate ? gate.value().buffer() : nullptr;

    auto& [grad_query_output, u_scaler_output, grad_gate_output, gated_grad_output_output] = output;
    auto* grad_query_buffer = grad_query_output.buffer();
    auto* u_scaler_buffer = u_scaler_output.buffer();
    auto* grad_gate_buffer = args.has_gate ? grad_gate_output.value().buffer() : nullptr;
    auto* gated_grad_output_buffer = args.has_gate ? gated_grad_output_output.value().buffer() : nullptr;

    // Configure defines
    std::map<std::string, std::string> reader_defines;
    std::map<std::string, std::string> writer_defines;
    std::map<std::string, std::string> compute_defines;

    // Common defines for all kernels
    // FP32 O (no gate): compute_u_scalar_row forms dO * O on the SFPU from an exact FP32 copy of O.
    const bool attn_output_fp32 =
        tensor_args.attn_output.dtype() == tt::tt_metal::DataType::FLOAT32 && !tensor_args.gate.has_value();
    if (attn_output_fp32) {
        compute_defines["ATTN_OUTPUT_FP32"] = "1";
    }
    compute_defines["INV_SCALER_BITS"] = std::to_string(std::bit_cast<uint32_t>(std::sqrt(per_head_dim)));
    compute_defines["REDUCE_OP"] = "PoolType::SUM";
    compute_defines["REDUCE_DIM"] = "ReduceDim::REDUCE_ROW";

    // Set defines based on mask type (mutually exclusive)
    if (args.mask_type == AttentionMaskType::Causal) {
        reader_defines[kCausalMaskDefKey] = "1";
        writer_defines[kCausalMaskDefKey] = "1";
        compute_defines[kCausalMaskDefKey] = "1";
    } else if (args.mask_type == AttentionMaskType::Arbitrary) {
        reader_defines[kUseAttnMaskDefKey] = "1";
        compute_defines[kUseAttnMaskDefKey] = "1";
    }

    // Add balanced parallelism define on top of mask type
    if (use_balanced_parallelism) {
        reader_defines[kBalancedParallelismDefKey] = "1";
        writer_defines[kBalancedParallelismDefKey] = "1";
        compute_defines[kBalancedParallelismDefKey] = "1";
    }
    const bool has_ranges = !args.tile_ranges.empty();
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
        qWt,  // 0: query width in tiles
        St,   // 1: sequence length in tiles
        vWt,  // 2: V/dO width in tiles (grad_gate / gated dO rows)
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
    auto create_unpack_to_dest_mode = [attn_output_fp32]() {
        std::vector<tt::tt_metal::UnpackToDestMode> mode(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
        mode[tt::CBIndex::c_8] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kGradQueryAccumCbIndex
        mode[tt::CBIndex::c_9] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kAttentionWeightsCbIndex
        // The forward lse (in every column): apply_softmax_statistics_on_dst copies it at full FP32.
        mode[kUExactCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        mode[kPKAccumCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        mode[kDSSumCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        mode[kRCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        if (attn_output_fp32) {
            mode[kAttnOutputCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // O, read only for u
        }
        // dP, read only by compute_grad_scores (load_dp_minus_u_fp32).
        mode[tt::CBIndex::c_10] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kGradAttentionCbIndex
        mode[kIntermediatesCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        return mode;
    };

    if (use_balanced_parallelism) {
        const uint32_t max_pairs_per_core = pair_distribution.empty() ? 0 : pair_distribution[0].second;

        std::vector<uint32_t> compute_args = {
            max_pairs_per_core,  // 0: num_pairs (max pairs per core)
            qWt,                 // 1: Q/K inner dim in tiles
            vWt,                 // 2: V/dO/O inner dim in tiles
            St,                  // 3: num_seq_len / TILE_H
            scaler,              // 4: sqrt(Et) - sdpa scaler factor
            minus_one,           // 5: used to transform mask from 1/0 to 0/-1
            custom_inf,          // 6: used to transform mask from 0/-1 to 0/-inf
            block_size,          // 7: block size
            Kt                   // 8: key/value seq len in tiles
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
            Kt                          // 8: key/value seq len in tiles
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
                Kt                          // 8: key/value seq len in tiles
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
                tt::tt_metal::KernelDescriptor::RTArgList compute_args;
                compute_args.push_back(start_row);
                if (has_ranges) {
                    std::vector<uint32_t> reader_ranges;
                    std::vector<uint32_t> compute_ranges;
                    ttml::metal::append_range_args(
                        args.tile_ranges, 1U, start_row, num_rows, St, reader_ranges, compute_ranges);
                    for (const uint32_t v : reader_ranges) {
                        reader_args.push_back(v);
                    }
                    for (const uint32_t v : compute_ranges) {
                        compute_args.push_back(v);
                    }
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
                desc.kernels[in_group_1 ? kComputeGroup1Kernel : kComputeGroup2Kernel].emplace_runtime_args(
                    core, compute_args);
            });
    }

    // -------------------------------------------------------------------------
    // 6) Return the program descriptor
    // -------------------------------------------------------------------------
    return desc;
}

void SDPABackwardQProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const q::operation_attributes_t& args,
    const q::tensor_args_t& tensor_args,
    q::tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    // Only buffer addresses change: row counts follow from the input shapes, which the program hash keys on.
    const auto* grad_output_buffer = tensor_args.grad_output.buffer();
    const auto* attn_output_buffer = tensor_args.attn_output.buffer();
    const auto* query_buffer = tensor_args.query.buffer();
    const auto* key_buffer = tensor_args.key.buffer();
    const auto* value_buffer = tensor_args.value.buffer();
    const auto* mask_buffer = tensor_args.attn_mask.has_value() ? tensor_args.attn_mask.value().buffer() : nullptr;
    const auto* intermediates_buffer = tensor_args.intermediates.buffer();
    const auto* gate_buffer = tensor_args.gate.has_value() ? tensor_args.gate.value().buffer() : nullptr;

    auto& [grad_query_tensor, u_scaler_tensor, grad_gate_tensor, gated_grad_output_tensor] = tensor_return_value;
    const auto* grad_query_buffer = grad_query_tensor.buffer();
    const auto* u_scaler_buffer = u_scaler_tensor.buffer();
    const auto* grad_gate_buffer = grad_gate_tensor.has_value() ? grad_gate_tensor.value().buffer() : nullptr;
    const auto* gated_grad_output_buffer =
        gated_grad_output_tensor.has_value() ? gated_grad_output_tensor.value().buffer() : nullptr;

    const auto [qB, qNH, qS, qEmbd] = tensor_args.query.padded_shape().to_array_4D();
    const auto grid = tensor_args.query.device()->compute_with_storage_grid_size();
    const RowSplit row_split = choose_row_split(
        args.mask_type, qS / tt::constants::TILE_HEIGHT, qB * qNH, static_cast<uint32_t>(grid.x * grid.y));

    auto& reader_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);

    for_each_core(row_split.num_cores, static_cast<uint32_t>(grid.y), [&](const tt::tt_metal::CoreCoord& core) {
        // Update input buffers for reader kernel
        {
            auto& runtime_args = reader_runtime_args[core.x][core.y];
            runtime_args[kGradOutputBufferIdx] = grad_output_buffer->address();
            runtime_args[kAttnOutputBufferIdx] = attn_output_buffer->address();
            runtime_args[kQueryBufferIdx] = query_buffer->address();
            runtime_args[kKeyBufferIdx] = key_buffer->address();
            runtime_args[kValueBufferIdx] = value_buffer->address();
            runtime_args[kAttnMaskBufferIdx] = mask_buffer != nullptr ? mask_buffer->address() : 0U;
            runtime_args[kIntermediatesBufferIdx] = intermediates_buffer->address();
            runtime_args[kGateBufferIdx] = gate_buffer != nullptr ? gate_buffer->address() : 0U;
        }

        // Update output buffers for writer kernel
        {
            auto& runtime_args = writer_runtime_args[core.x][core.y];
            runtime_args[kGradQueryBufferIdx] = grad_query_buffer->address();
            runtime_args[kUScalerOutputBufferIdx] = u_scaler_buffer->address();
            runtime_args[kGradGateBufferIdx] = grad_gate_buffer != nullptr ? grad_gate_buffer->address() : 0U;
            runtime_args[kGatedGradOutputBufferIdx] =
                gated_grad_output_buffer != nullptr ? gated_grad_output_buffer->address() : 0U;
        }
    });

    // Tile ranges change per call (they are not in the program hash): rewrite each core's. Ranges are only used with
    // the plain row split, which create_descriptor recomputes the same way here.
    if (!args.tile_ranges.empty()) {
        TT_FATAL(!row_split.balanced, "SDPA key ranges: not supported with the balanced causal split");
        const uint32_t St = qS / tt::constants::TILE_HEIGHT;
        const auto [num_cores, all_cores, core_group_1, core_group_2, rows_g1, rows_g2] =
            tt::tt_metal::split_work_to_cores(grid, qB * qNH * St);
        auto& group_1_args = tt::tt_metal::GetRuntimeArgs(program, kComputeGroup1Kernel);
        for_each_core_with_work(
            num_cores,
            static_cast<uint32_t>(grid.y),
            core_group_1,
            core_group_2,
            rows_g1,
            rows_g2,
            [&](const CoreWork& work) {
                const auto& [core, core_index, num_rows, start_row, in_group_1] = work;
                auto& compute_args = in_group_1
                                         ? group_1_args[core.x][core.y]
                                         : tt::tt_metal::GetRuntimeArgs(program, kComputeGroup2Kernel)[core.x][core.y];
                ttml::metal::write_range_args(
                    args.tile_ranges,
                    1U,
                    start_row,
                    num_rows,
                    St,
                    reader_runtime_args[core.x][core.y],
                    kReaderRangeArgsBase,
                    compute_args,
                    kComputeRangeArgsBase);
            });
    }
}

}  // namespace ttml::metal::ops::sdpa_bw::device

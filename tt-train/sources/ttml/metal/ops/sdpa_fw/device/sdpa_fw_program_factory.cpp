// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fw_program_factory.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <optional>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "metal/common/kv_tile_ranges.hpp"
#include "metal/common/program_utils.hpp"
#include "sdpa_fw_device_operation.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/dataflow/sdpa_fw_reader_kernel.cpp";

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/dataflow/sdpa_fw_writer_kernel.cpp";

constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_fw/device/kernels/compute/sdpa_fw_compute_kernel.cpp";

// reader runtime args
constexpr uint32_t kQueryBufferIdx = 0;
constexpr uint32_t kKeyBufferIdx = 1U;
constexpr uint32_t kValueBufferIdx = 2U;
constexpr uint32_t kMaskBufferIdx = 3U;
constexpr uint32_t kGateBufferIdx = 4U;
// With KV_RANGES the reader's per-row ranges follow its 7 fixed arguments, and the compute kernel's per-row chunk
// counts follow its start row.
constexpr uint32_t kReaderRangeArgsBase = 7U;
constexpr uint32_t kComputeRangeArgsBase = 1U;

// writer runtime args
constexpr uint32_t kOutputBufferIdx = 0;
constexpr uint32_t kIntermediateBufferIdx = 1U;

// Kernel handles in the built Program: the push order of ProgramDescriptor::kernels. The group 2 compute kernel (3)
// exists only for an uneven row split; override_runtime_arguments() touches only the reader and the writer.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;
constexpr uint32_t kComputeGroup1Kernel = 2U;
constexpr uint32_t kComputeGroup2Kernel = 3U;

constexpr auto kQueryCbIndex = tt::CBIndex::c_0;
constexpr auto kKeyCbIndex = tt::CBIndex::c_1;
constexpr auto kValueCbIndex = tt::CBIndex::c_2;
constexpr auto kAttnMaskCbIndex = tt::CBIndex::c_3;
constexpr auto kIntermediateCbIndex = tt::CBIndex::c_4;
constexpr auto kReductionScalerCbIndex = tt::CBIndex::c_5;
constexpr auto kMatMulReduceCbIndex = tt::CBIndex::c_6;  // used for matmul reduction
constexpr auto kAttentionWeightsCbIndex = tt::CBIndex::c_7;

constexpr auto kPrevMaxValueCbIndex = tt::CBIndex::c_8;  // used for holding max value during reduce
constexpr auto kCurMaxValueCbIndex = tt::CBIndex::c_9;   // used for holding max value during reduce
constexpr auto kExpMaxDiffCbIndex = tt::CBIndex::c_10;   // used for holding exp sum diff during reduce
constexpr auto kPrevSumExpCbIndex = tt::CBIndex::c_11;   // used for holding exp sum during reduce
constexpr auto kCurSumExpCbIndex = tt::CBIndex::c_12;    // used for holding exp sum during reduce
constexpr auto kPrevMmOutCbIndex = tt::CBIndex::c_13;    // used for holding previous matmul output
constexpr auto kCurMmOutCbIndex = tt::CBIndex::c_14;     // used for holding current matmul output

constexpr auto kOutputCbIndex = tt::CBIndex::c_15;
constexpr auto kGateCbIndex = tt::CBIndex::c_16;
// A second FP32 copy of the masked QK^T scores, UnpackToDestFp32: apply_exp_inplace_and_find_exp_sum copies it into
// DST at full FP32 for the score - max subtraction. cb_attention_weights itself must stay in the default unpack mode,
// since the FPU row-max reduce and the P @ V matmul read it.
constexpr auto kExactScoresCbIndex = tt::CBIndex::c_17;

constexpr uint32_t kNumScalerTiles = 1U;
constexpr uint32_t kNumCausalMaskTiles = 2U;  // [0] = causal-diag pattern (0 kept / -1e9 masked),
                                              // [1] = all -1e9 (strictly past the diagonal)
constexpr uint32_t kMaxValueHolderTiles = 1U;
constexpr uint32_t kExpMaxDiffTiles = 1U;
constexpr uint32_t kExpSumTiles = 1U;
constexpr uint32_t kIntermediateTiles = 1U;  // logsumexp = max + log(sum_exp), single FP32 tile

const std::string kReturnIntermediates = "RETURN_INTERMEDIATES";
const std::string kUseAttnMaskDefKey = "USE_ATTN_MASK";
const std::string kCausalMaskDefKey = "CAUSAL_MASK";
const std::string kBalancedParallelismDefKey = "BALANCED_PARALLELISM";

const std::string kHasGateDefKey = "HAS_GATE";

// Pick the multi-tile K/V chunk size. Returns the number of K tiles processed per inner-loop
// iteration of the compute kernel.
//
// Constraints:
//   1. Must divide Ht (so the diagonal of the causal mask falls cleanly within a chunk,
//      and so the reader never reads past the end of the sequence).
//   2. Must fit DST under fp32_dest_acc_en=true (DST has 4 tiles): the chunked softmax
//      holds Sk_chunk_t score tiles plus the broadcast row max live across one tile_regs cycle
//      (apply_exp_inplace_and_find_exp_sum), so at most 3; as a power of two, 2.
//   3. Larger chunks amortize softmax / correction overhead more, but consume L1
//      proportionally for cb_key, cb_value, and cb_attention_weights.
//
// We pick the largest power-of-2 in {1, 2} that divides Ht. Bumping past that would require
// either fp32_dest_acc_en=false (loses precision) or splitting the exp pass into multiple
// DST cycles.
uint32_t pick_sk_chunk_t(uint32_t Ht) {
    constexpr uint32_t kMaxSkChunkT = 2U;
    for (uint32_t c = kMaxSkChunkT; c > 1U; c /= 2U) {
        if (Ht % c == 0U) {
            return c;
        }
    }
    return 1U;
}

/**
 * Calculate work-balanced pair distribution for causal SDPA.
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
        // First 'remainder' cores get one extra pair
        const uint32_t pairs_for_this_core = pairs_per_core + (core < remainder ? 1 : 0);
        distribution.emplace_back(current_pair, pairs_for_this_core);
        current_pair += pairs_for_this_core;
    }

    return distribution;
}

// How the rows split over the cores: for causal attention with an even number of sequence tiles and at least one pair
// per core, pairs of a light and a heavy row (balanced parallelism) on the whole grid, else split_work_to_cores' row
// split. Either way the cores with work are the first `num_cores` of the walk, core i being {i / num_cores_y,
// i % num_cores_y}.
struct RowSplit {
    bool balanced = false;
    uint32_t num_cores = 0U;
};

RowSplit choose_row_split(
    ttml::metal::AttentionMaskType mask_type, uint32_t St, uint32_t NC, uint32_t num_available_cores) {
    const uint32_t total_pairs = NC * (St / 2U);
    const bool balanced = (mask_type == ttml::metal::AttentionMaskType::Causal) && (St % 2 == 0) &&
                          (total_pairs >= num_available_cores) && (St > 0);
    const uint32_t units = balanced ? total_pairs : NC * St;
    return RowSplit{.balanced = balanced, .num_cores = std::min(num_available_cores, units)};
}

}  // namespace

namespace ttml::metal::ops::sdpa_fw::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPAForwardDeviceOperation, SDPAForwardProgramFactory);

/**
 * Set up the runtime arguments for the 4 relevant kernels (reader, writer, compute G1, compute G2)
 *        for each core in the grid. (Standard row-based distribution)
 */
/**
 * Set up the runtime arguments for balanced parallelism mode.
 * In this mode, work is distributed by pairs rather than rows.
 * Each pair consists of a "light" row (early in sequence, less work) and
 * a "heavy" row (late in sequence, more work), providing balanced total work.
 */
void assign_per_core_runtime_args_balanced(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::Buffer* query_buffer,
    tt::tt_metal::Buffer* key_buffer,
    tt::tt_metal::Buffer* value_buffer,
    tt::tt_metal::Buffer* gate_buffer,
    tt::tt_metal::Buffer* output_buffer,
    tt::tt_metal::Buffer* intermediates_buffer,
    uint32_t num_cores,
    uint32_t num_cores_y,
    const std::vector<std::pair<uint32_t, uint32_t>>& pair_distribution) {
    for (uint32_t i = 0; i < num_cores; i++) {
        const tt::tt_metal::CoreCoord core = {i / num_cores_y, i % num_cores_y};
        const auto& [start_pair_idx, num_pairs] = pair_distribution[i];

        // Reader kernel: (query_addr, key_addr, value_addr, mask_addr(unused), gate_addr (optional), num_pairs,
        // start_pair_idx)
        tt::tt_metal::KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(query_buffer);
        reader_args.push_back(key_buffer);
        reader_args.push_back(value_buffer);
        reader_args.push_back(0U);  // mask_addr unused for balanced causal - mask generated on chip
        // An absent optional tensor's buffer is null: RTArgList writes 0 for it, with no binding.
        reader_args.push_back(gate_buffer);
        reader_args.push_back(num_pairs);
        reader_args.push_back(start_pair_idx);
        desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);

        // Writer kernel: (output_addr, intermediates_addr, num_pairs, start_pair_idx)
        tt::tt_metal::KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(output_buffer);
        writer_args.push_back(intermediates_buffer);
        writer_args.push_back(num_pairs);
        writer_args.push_back(start_pair_idx);
        desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);

        // Compute kernel: (start_pair_idx, num_pairs)
        desc.kernels[kComputeGroup1Kernel].emplace_runtime_args(core, {start_pair_idx, num_pairs});
    }
}

tt::tt_metal::ProgramDescriptor SDPAForwardProgramFactory::create_descriptor(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output) {
    // -------------------------------------------------------------------------
    // 1) Setup device, data formats, tile sizes, and compute split
    // -------------------------------------------------------------------------
    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    const auto& attn_mask = tensor_args.mask;
    const AttentionMaskType mask_type = args.mask_type;
    const auto& gate = tensor_args.gate;
    /*
    Shape note:
    Q: B x qNH x S x qE
    K: B x kNH x S x kE
    V: B x vNH x S x vE
    attn_mask: 1 x 1 x S x S
    */

    auto* device = query.device();

    tt::tt_metal::ProgramDescriptor desc;
    const auto input_data_format = datatype_to_dataformat_converter(query.dtype());
    const uint32_t bfloat16_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t float32_single_tile_size_bytes = tt::tile_size(tt::DataFormat::Float32);

    auto [qB, qNH, qS, qEmbd] = query.padded_shape().to_array_4D();
    auto [kB, kNH, kS, kEmbd] = key.padded_shape().to_array_4D();
    auto [vB, vNH, vS, vEmbd] = value.padded_shape().to_array_4D();
    TT_FATAL(
        query.physical_volume() % tt::constants::TILE_WIDTH == 0 &&
            key.physical_volume() % tt::constants::TILE_WIDTH == 0 &&
            value.physical_volume() % tt::constants::TILE_WIDTH == 0,
        "Physical volume of input tensors must be multiple of TILE_WIDTH. Got query {}, key {}, value {}",
        query.physical_volume(),
        key.physical_volume(),
        value.physical_volume());

    const uint32_t St = qS / tt::constants::TILE_HEIGHT;  // num of tiles in seq len dim
    const uint32_t Kt = kS / tt::constants::TILE_HEIGHT;  // num of tiles in the key/value seq len dim
    const uint32_t NC = qB * qNH;
    const uint32_t total_rows_to_process =
        NC * St;  // total rows to process = batch_size * num_heads * num_tiles_in_seq_len

    const uint32_t heads_per_group = qNH / kNH;  // we read heads_per_group heads from Q for one group of K and V
    const uint32_t qWt = qEmbd / tt::constants::TILE_WIDTH;  // num of tiles in inner dim
    const uint32_t kWt = kEmbd / tt::constants::TILE_WIDTH;
    const uint32_t vWt = vEmbd / tt::constants::TILE_WIDTH;

    const float scale = 1.0F / std::sqrt(static_cast<float>(qEmbd));
    const uint32_t scaler = std::bit_cast<uint32_t>(scale);
    // BF16 copy of the scale for the WH fused scale+exp path (SFPU multiplies P by a BF16
    // immediate there, while the LSE and the backward pass use the full FP32 scale). RNE
    // instead of `>> 16` truncation halves the worst-case rounding gap so it stays noise
    // rather than a systematic fw/bw mismatch. The conversion runs on host because the
    // kernel TU cannot see the host bfloat16 implementation.
    const uint32_t scaler_bf16 = fp32_to_bf16_bits_round_to_nearest_even(scale);
    const uint32_t minus_one = std::bit_cast<uint32_t>(-1.0F);  // used to transform mask from 1/0 to 0/-1
    const uint32_t custom_inf = std::bit_cast<uint32_t>(1e9F);  // used to transform mask from 0/-1 to 0/-1e9F

    const auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;
    const uint32_t num_available_cores = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;

    // -------------------------------------------------------------------------
    // Balanced Parallelism Decision
    // -------------------------------------------------------------------------
    // For causal SDPA, work per row follows triangular pattern: row i processes (i+1) K/V tiles.
    // By pairing row i with row (St-1-i), each pair has constant work = St+1.
    // This enables near-perfect work balance across cores.
    //
    // Conditions for balanced parallelism:
    // 1. Causal mask (triangular workload pattern)
    // 2. Even number of sequence tiles (St % 2 == 0) for clean pairing
    // 3. Enough work for all cores (total_pairs >= num_available_cores)
    const uint32_t pairs_per_seq = St / 2;
    const uint32_t total_pairs = NC * pairs_per_seq;
    const RowSplit row_split = choose_row_split(mask_type, St, NC, num_available_cores);
    const bool use_balanced_parallelism = row_split.balanced;

    // Variables for work distribution (will be set based on parallelism mode)
    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores{};
    tt::tt_metal::CoreRangeSet core_group_1{};
    tt::tt_metal::CoreRangeSet core_group_2{};
    uint32_t num_rows_per_core_group_1 = 0;
    uint32_t num_rows_per_core_group_2 = 0;
    std::vector<std::pair<uint32_t, uint32_t>> pair_distribution;

    if (use_balanced_parallelism) {
        // Use all available cores for balanced distribution
        num_cores = std::min(num_available_cores, total_pairs);
        all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size, true);
        core_group_1 = all_cores;  // All cores in one group for balanced mode

        // Calculate pair distribution across cores
        pair_distribution = calculate_balanced_pair_distribution(total_pairs, num_cores);

        // For balanced mode, num_rows_per_core is 2 * num_pairs (each pair = 2 rows)
        // But kernels will loop over pairs, not rows directly
        num_rows_per_core_group_1 = pair_distribution.empty() ? 0 : pair_distribution[0].second * 2;
    } else {
        // Standard row-based distribution (existing approach)
        auto work_split = tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, total_rows_to_process);
        num_cores = std::get<0>(work_split);
        all_cores = std::get<1>(work_split);
        core_group_1 = std::get<2>(work_split);
        core_group_2 = std::get<3>(work_split);
        num_rows_per_core_group_1 = std::get<4>(work_split);
        num_rows_per_core_group_2 = std::get<5>(work_split);
    }

    // DST register budget. fp32_dest_acc_en=true → 4 slots (FP32 accumulator);
    // fp32_dest_acc_en=false → 8 slots (BF16). Mirrors TTNN's `dst_size` convention in their
    // SDPA program factory. Two derived granularities follow:
    //
    //   * `block_size`     (cap = dst_size - 1) — for SFPU ops (`update_cur_mm_out`,
    //     final normalization) that load `block_size` data tiles plus a 1-tile scratch
    //     for `unary_bcast<COL>`. Needs `block_size + 1 <= dst_size`.
    //   * `pv_block_size`  (cap = dst_size)     — for `matmul_block` in PV. The MOP writes
    //     `ct_dim` output tiles directly, no scratch needed; can use the full DST budget.
    //
    // Both are clamped to divisors of `vWt` by `get_block_size`, so the matmul outer loop
    // and the SFPU outer loop each tile `vWt` evenly without remainder handling.
    constexpr bool fp32_dest_acc_en = true;
    const uint32_t dst_size = fp32_dest_acc_en ? 4U : 8U;
    const uint32_t block_size = get_block_size(vWt, dst_size - 1U);
    const uint32_t pv_block_size = get_block_size(vWt, dst_size);

    // Multi-tile K/V chunking factor. Compute kernel processes Sk_chunk_t K and V tiles per
    // inner-loop iteration; reader pre-stages chunk-sized K/V blocks in L1.
    const uint32_t Sk_chunk_t = pick_sk_chunk_t(std::gcd(St, Kt));
    TT_FATAL(
        Sk_chunk_t > 0U && (St % Sk_chunk_t == 0U) && (Kt % Sk_chunk_t == 0U),
        "Sk_chunk_t={} must be > 0 and divide St={} and Kt={}",
        Sk_chunk_t,
        St,
        Kt);

    const auto data_format = input_data_format;
    const auto precise_data_format = tt::DataFormat::Float32;

    // -------------------------------------------------------------------------
    // 2) Create and configure circular buffers
    // -------------------------------------------------------------------------

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kQueryCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * qWt));

    // K and V are read in Sk_chunk_t-tile chunks. Double-buffer the chunks so the reader
    // can overlap next-chunk DRAM with current-chunk compute.
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kKeyCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * Sk_chunk_t * kWt));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kValueCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * Sk_chunk_t * vWt));

    // create mask buffer if using attention mask from DRAM or generating causal mask on-the-fly.
    // Not needed for AttentionMaskType::None.
    //
    // Sizing depends on the mask type:
    //   - Causal (incl. balanced parallelism): two persistently-fronted pre-transformed tiles
    //     generated on chip
    //       [0] = causal-diagonal (0.0 on/below diagonal, -1e9 above) — applied on the
    //             diagonal K tile of every row.
    //       [1] = all -1e9 — applied on K tiles strictly past the diagonal inside the
    //             diagonal chunk when Sk_chunk_t > 1.
    //   - Arbitrary: Sk_chunk_t mask tiles per K chunk are streamed from DRAM; double-buffer them.
    if (mask_type != AttentionMaskType::None) {
        const uint32_t num_attn_mask_tiles =
            (mask_type == AttentionMaskType::Causal) ? kNumCausalMaskTiles : (2U * Sk_chunk_t);
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kAttnMaskCbIndex, data_format, bfloat16_single_tile_size_bytes, num_attn_mask_tiles));
    }

    // Create gate buffer if the model has a gating mechanism. Double-buffered to overlap DRAM reads with compute.
    if (args.has_gate) {
        desc.cbs.push_back(
            make_cb_descriptor(all_cores, kGateCbIndex, data_format, bfloat16_single_tile_size_bytes, 2 * vWt));
    }

    // create intermediate buffer only if we need to return intermediates
    // Intermediate shape: (B, H, S, 32) = 1 FP32 tile wide (logsumexp = max + log(sum_exp))
    if (args.return_intermediates) {
        desc.cbs.push_back(make_cb_descriptor(
            all_cores, kIntermediateCbIndex, precise_data_format, float32_single_tile_size_bytes, kIntermediateTiles));
    }

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kReductionScalerCbIndex, data_format, bfloat16_single_tile_size_bytes, kNumScalerTiles));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kMatMulReduceCbIndex, data_format, bfloat16_single_tile_size_bytes, kNumScalerTiles));

    // Holds the Sk_chunk_t QK^T score tiles for the current K chunk. Sized to one chunk
    // (not double-buffered) since softmax overwrites in-place, then the PV matmul consumes it.
    //
    // TODO: once LLK provides SFPU row-reduce-max and sub_bcast_col, the softmax can run
    // entirely in DST at FP32 after the QK matmul, eliminating the pack/unpack round-trip
    // through this CB for the softmax critical path (~20 ms regression).
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kAttentionWeightsCbIndex, precise_data_format, float32_single_tile_size_bytes, Sk_chunk_t));
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kExactScoresCbIndex, precise_data_format, float32_single_tile_size_bytes, Sk_chunk_t));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kPrevMaxValueCbIndex, data_format, bfloat16_single_tile_size_bytes, kMaxValueHolderTiles));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kCurMaxValueCbIndex, data_format, bfloat16_single_tile_size_bytes, kMaxValueHolderTiles));

    // lets try to use precise data format for holding exp sum/diff values
    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kExpMaxDiffCbIndex, precise_data_format, float32_single_tile_size_bytes, kExpMaxDiffTiles));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kPrevSumExpCbIndex, precise_data_format, float32_single_tile_size_bytes, kExpSumTiles));

    desc.cbs.push_back(make_cb_descriptor(
        all_cores, kCurSumExpCbIndex, precise_data_format, float32_single_tile_size_bytes, kExpSumTiles));

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kPrevMmOutCbIndex, precise_data_format, float32_single_tile_size_bytes, vWt));

    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kCurMmOutCbIndex, precise_data_format, float32_single_tile_size_bytes, vWt));

    // The output CB takes the output tensor's format: bf16 normally, FP32 with fp32_output.
    const auto output_data_format = datatype_to_dataformat_converter(output.front().dtype());
    desc.cbs.push_back(
        make_cb_descriptor(all_cores, kOutputCbIndex, output_data_format, tt::tile_size(output_data_format), vWt));

    // -------------------------------------------------------------------------
    // 3) Create reader/writer kernels
    // -------------------------------------------------------------------------

    auto* query_buffer = query.buffer();
    TT_FATAL(
        query_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Query buffer must be in DRAM. Query buffer of type {}",
        enchantum::to_string(query_buffer->buffer_type()));

    auto* key_buffer = key.buffer();
    TT_FATAL(
        key_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Key buffer must be in DRAM. Key buffer of type {}",
        enchantum::to_string(key_buffer->buffer_type()));

    auto* value_buffer = value.buffer();
    TT_FATAL(
        value_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Value buffer must be in DRAM. Value buffer of type {}",
        enchantum::to_string(value_buffer->buffer_type()));

    auto* mask_buffer = attn_mask.has_value() ? attn_mask.value().buffer() : nullptr;
    if (mask_buffer != nullptr) {
        TT_FATAL(
            mask_buffer->buffer_type() == ttnn::BufferType::DRAM,
            "Mask buffer must be in DRAM. Mask buffer of type {}",
            enchantum::to_string(mask_buffer->buffer_type()));
    }

    auto* gate_buffer = args.has_gate ? gate.value().buffer() : nullptr;
    if (gate_buffer != nullptr) {
        TT_FATAL(
            gate_buffer->buffer_type() == ttnn::BufferType::DRAM,
            "Gate buffer must be in DRAM. Gate buffer of type {}",
            enchantum::to_string(gate_buffer->buffer_type()));
    }

    auto* output_buffer = output.front().buffer();
    TT_FATAL(
        output_buffer->buffer_type() == ttnn::BufferType::DRAM,
        "Output buffer must be in DRAM. Output buffer of type {}",
        enchantum::to_string(output_buffer->buffer_type()));

    auto* intermediates_buffer = args.return_intermediates ? output.back().buffer() : nullptr;
    if (intermediates_buffer != nullptr) {
        TT_FATAL(
            intermediates_buffer->buffer_type() == ttnn::BufferType::DRAM,
            "Intermediates buffer must be in DRAM. Intermediates buffer of type {}",
            enchantum::to_string(intermediates_buffer->buffer_type()));
    }

    // configure defines
    std::map<std::string, std::string> defines;
    // setup defines for reduce
    // Compute kernel does not compile without these defines
    // LLK reduction uses define values as default template parameters
    defines["REDUCE_OP"] = "PoolType::SUM";
    defines["REDUCE_DIM"] = "ReduceDim::REDUCE_ROW";

    if (args.return_intermediates) {
        defines[kReturnIntermediates] = "1";
    }

    // Set defines based on mask type (mutually exclusive)
    switch (mask_type) {
        case AttentionMaskType::Causal: defines[kCausalMaskDefKey] = "1"; break;
        case AttentionMaskType::Arbitrary: defines[kUseAttnMaskDefKey] = "1"; break;
        case AttentionMaskType::None:
            // No mask define - kernel will just scale attention scores
            break;
    }

    if (args.has_gate) {
        defines[kHasGateDefKey] = "1";
    }

    // Add balanced parallelism define if using that mode
    if (use_balanced_parallelism) {
        defines[kBalancedParallelismDefKey] = "1";
    }
    const bool has_ranges = !args.kv_tile_ranges.empty();
    if (has_ranges) {
        defines["KV_RANGES"] = "1";
    }

    // Per-arch math fidelity. Wormhole has HW bug TT #38306: HiFi4 + fp32_dest_acc + matmul_block
    // corrupts FP32 dest accumulation, so we use HiFi3 there. Blackhole is unaffected and uses HiFi4.
    const auto math_fidelity = (device->arch() == tt::ARCH::WORMHOLE_B0) ? tt::tt_metal::MathFidelity::HiFi3
                                                                         : tt::tt_metal::MathFidelity::HiFi4;

    // Reader compile-time arguments
    std::vector<uint32_t> reader_compile_args = {
        qWt,              // num tile in inner dim in query/key (d_qk/TILE_W)
        vWt,              // num tile in inner dim in value (d_v/TILE_W)
        St,               // num tile in seq len dim (S/TILE_H)
        qNH,              // number of heads in query
        heads_per_group,  // number of heads per group
        Sk_chunk_t,       // multi-tile K/V chunking factor
        Kt,               // num tile in key/value seq len dim
    };
    tt::tt_metal::TensorAccessorArgs(query_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(key_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(value_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(mask_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(gate_buffer).append_to(reader_compile_args);

    // Kernels are pushed in the order of the k*Kernel handles: reader, writer, then the compute kernels.
    desc.kernels.push_back(make_reader_kernel_descriptor(
        all_cores, /* reader_compile_args */ reader_compile_args, defines, kReaderKernelPath));

    std::vector<uint32_t> writer_compile_args = {
        vWt,  // num tile in inner dim in output/value (d_v/TILE_W)
        St,   // num tile in seq len dim (S/TILE_H)
        qNH,  // number of heads in query
    };
    tt::tt_metal::TensorAccessorArgs(output_buffer).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(intermediates_buffer).append_to(writer_compile_args);
    desc.kernels.push_back(make_writer_kernel_descriptor(
        all_cores, /* writer_compile_args */ writer_compile_args, defines, kWriterKernelPath));

    // -------------------------------------------------------------------------
    // 4) Create compute kernels
    // -------------------------------------------------------------------------

    // UnpackToDestFp32 for mm_out accum buffers and broadcast scratch:
    // copy_tile from these CBs bypasses SrcA and DMAs directly to DST at full FP32.
    // Only SFPU operations (mul_binary_tile, etc.) may be used on data loaded this way.
    auto create_unpack_to_dest_mode = []() {
        std::vector<tt::tt_metal::UnpackToDestMode> mode(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
        mode[kPrevMmOutCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        mode[kCurMmOutCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        // The scores' FP32 copy: apply_exp_inplace_and_find_exp_sum subtracts the row max from them in FP32.
        mode[kExactScoresCbIndex] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
        return mode;
    };

    if (use_balanced_parallelism) {
        // For balanced parallelism, all cores are in one group with uniform work
        // num_pairs is passed as compile-time arg (max pairs per core)
        const uint32_t max_pairs_per_core = pair_distribution.empty() ? 0 : pair_distribution[0].second;

        std::vector<uint32_t> compute_args = {
            max_pairs_per_core,  // num_pairs (or max_pairs if some cores have fewer)
            block_size,          // SFPU per-core block size (cap = dst_size - 1, needs scratch)
            qWt,                 // num tile in inner dim in query/key (d_qk/TILE_W)
            vWt,                 // num tile in inner dim in value (d_v/TILE_W)
            St,                  // num_seq_len / TILE_H
            scaler,              // sqrt(Et) - sdpa scaler factor
            minus_one,           // used to transform mask from 1/0 to 0/-1
            custom_inf,          // used to transform mask from 0/-1 to 0/-1e9F
            Sk_chunk_t,          // multi-tile K/V chunking factor
            pv_block_size,       // PV matmul_block ct_dim (cap = dst_size, no scratch)
            scaler_bf16,         // BF16 (RNE) scale for the WH fused scale+exp path
            Kt,                  // num tile in key/value seq len dim
        };

        desc.kernels.push_back(make_compute_kernel_descriptor(
            all_cores,
            compute_args,
            defines,
            kComputeKernelPath,
            /*fp32_dest_acc_en=*/true,
            create_unpack_to_dest_mode(),
            math_fidelity,
            /*math_approx_mode=*/false));
    } else {
        // Standard mode: two potential core groups with different row counts

        // Group 1 compile-time arguments
        std::vector<uint32_t> compute_group_1_args = {
            num_rows_per_core_group_1,  // per_core_block_cnt
            block_size,                 // SFPU per-core block size (cap = dst_size - 1, needs scratch)
            qWt,                        // num tile in inner dim in query/key (d_qk/TILE_W)
            vWt,                        // num tile in inner dim in value (d_v/TILE_W)
            St,                         // num_seq_len / TILE_H
            scaler,                     // sqrt(Et) - sdpa scaler factor
            minus_one,                  // used to transform mask from 1/0 to 0/-1
            custom_inf,                 // used to transform mask from 0/-1 to 0/-1e9F
            Sk_chunk_t,                 // multi-tile K/V chunking factor
            pv_block_size,              // PV matmul_block ct_dim (cap = dst_size, no scratch)
            scaler_bf16,                // BF16 (RNE) scale for the WH fused scale+exp path
            Kt,                         // num tile in key/value seq len dim
        };

        desc.kernels.push_back(make_compute_kernel_descriptor(
            core_group_1,
            compute_group_1_args,
            defines,
            kComputeKernelPath,
            /*fp32_dest_acc_en=*/true,
            create_unpack_to_dest_mode(),
            math_fidelity,
            /*math_approx_mode=*/false));

        // Group 2 (if present) compile-time arguments
        if (!core_group_2.ranges().empty()) {
            std::vector<uint32_t> compute_group_2_args = {
                num_rows_per_core_group_2,  // per_core_block_cnt
                block_size,                 // SFPU per-core block size (cap = dst_size - 1, needs scratch)
                qWt,                        // num tile in inner dim in query/key (d_qk/TILE_W)
                vWt,                        // num tile in inner dim in value (d_v/TILE_W)
                St,                         // num_seq_len / TILE_H
                scaler,                     // sqrt(Et) - sdpa scaler factor
                minus_one,                  // used to transform mask from 1/0 to 0/-1
                custom_inf,                 // used to transform mask from 0/-1 to 0/-1e9F
                Sk_chunk_t,                 // multi-tile K/V chunking factor
                pv_block_size,              // PV matmul_block ct_dim (cap = dst_size, no scratch)
                scaler_bf16,                // BF16 (RNE) scale for the WH fused scale+exp path
                Kt,                         // num tile in key/value seq len dim
            };

            desc.kernels.push_back(make_compute_kernel_descriptor(
                core_group_2,
                compute_group_2_args,
                defines,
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
            query_buffer,
            key_buffer,
            value_buffer,
            gate_buffer,
            output_buffer,
            intermediates_buffer,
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
                reader_args.push_back(query_buffer);
                reader_args.push_back(key_buffer);
                reader_args.push_back(value_buffer);
                reader_args.push_back(mask_buffer);
                reader_args.push_back(gate_buffer);
                reader_args.push_back(num_rows);
                reader_args.push_back(start_row);
                tt::tt_metal::KernelDescriptor::RTArgList compute_args;
                compute_args.push_back(start_row);
                if (has_ranges) {
                    std::vector<uint32_t> reader_ranges;
                    std::vector<uint32_t> compute_ranges;
                    ttml::metal::append_range_args(
                        args.kv_tile_ranges, Sk_chunk_t, start_row, num_rows, St, reader_ranges, compute_ranges);
                    for (const uint32_t v : reader_ranges) {
                        reader_args.push_back(v);
                    }
                    for (const uint32_t v : compute_ranges) {
                        compute_args.push_back(v);
                    }
                }
                desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);
                tt::tt_metal::KernelDescriptor::RTArgList writer_args;
                writer_args.push_back(output_buffer);
                writer_args.push_back(intermediates_buffer);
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

void SDPAForwardProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    const auto* query_buffer = tensor_args.query.buffer();
    const auto* key_buffer = tensor_args.key.buffer();
    const auto* value_buffer = tensor_args.value.buffer();
    const auto* mask_buffer = tensor_args.mask.has_value() ? tensor_args.mask.value().buffer() : nullptr;
    const auto* gate_buffer = tensor_args.gate.has_value() ? tensor_args.gate.value().buffer() : nullptr;
    const auto* output_buffer = tensor_return_value.front().buffer();
    const auto* intermediates_buffer =
        operation_attributes.return_intermediates ? tensor_return_value.back().buffer() : nullptr;

    // Row counts stay as create_descriptor() wrote them; choose_row_split() gives the same cores with work.
    const auto [qB, qNH, qS, qEmbd] = tensor_args.query.padded_shape().to_array_4D();
    const auto grid = tensor_args.query.device()->compute_with_storage_grid_size();
    const RowSplit row_split = choose_row_split(
        operation_attributes.mask_type,
        qS / tt::constants::TILE_HEIGHT,
        qB * qNH,
        static_cast<uint32_t>(grid.x * grid.y));

    // Only address arguments need updating here; tile counts remain the same as in create_descriptor().
    // No runtime args to update for compute kernels.
    auto& reader_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);

    for_each_core(row_split.num_cores, static_cast<uint32_t>(grid.y), [&](const tt::tt_metal::CoreCoord& core) {
        // Update input buffers for the reader kernel
        {
            auto& runtime_args = reader_runtime_args[core.x][core.y];
            runtime_args[kQueryBufferIdx] = query_buffer->address();
            runtime_args[kKeyBufferIdx] = key_buffer->address();
            runtime_args[kValueBufferIdx] = value_buffer->address();
            // For causal mask, mask is generated on-chip (mask_buffer is nullptr)
            // For DRAM mask, use actual mask buffer address
            runtime_args[kMaskBufferIdx] = (mask_buffer != nullptr) ? mask_buffer->address() : 0;
            runtime_args[kGateBufferIdx] = (gate_buffer != nullptr) ? gate_buffer->address() : 0;
        }

        // Update output buffer for the writer kernel
        {
            auto& runtime_args = writer_runtime_args[core.x][core.y];
            runtime_args[kOutputBufferIdx] = output_buffer->address();
            runtime_args[kIntermediateBufferIdx] =
                intermediates_buffer != nullptr ? intermediates_buffer->address() : 0;
        }
    });

    // Key ranges change per call (they are not in the program hash): rewrite each core's. Ranges are only used with the
    // plain row split, which create_descriptor recomputes the same way here.
    if (!operation_attributes.kv_tile_ranges.empty()) {
        TT_FATAL(!row_split.balanced, "SDPA key ranges: not supported with the balanced causal split");
        const uint32_t St = qS / tt::constants::TILE_HEIGHT;
        const uint32_t Kt = tensor_args.key.padded_shape()[-2] / tt::constants::TILE_HEIGHT;
        const uint32_t Sk_chunk_t = pick_sk_chunk_t(std::gcd(St, Kt));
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
                    operation_attributes.kv_tile_ranges,
                    Sk_chunk_t,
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

}  // namespace ttml::metal::ops::sdpa_fw::device

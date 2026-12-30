// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_bw_kv_program_factory.hpp"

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
#include "sdpa_bw_kv_device_operation.hpp"

namespace {

constexpr auto kReaderKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/dataflow/sdpa_bw_kv_reader_kernel.cpp";

constexpr auto kWriterKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/dataflow/sdpa_bw_kv_writer_kernel.cpp";

constexpr auto kComputeKernelPath =
    "tt-train/sources/ttml/metal/ops/sdpa_bw/device/kernels/compute/sdpa_bw_kv_compute_kernel.cpp";

// Reader runtime args (fixed order — u_scaler slot always present, 0 when absent; attn_output removed)
constexpr uint32_t kReaderGradOutputIdx = 0;
constexpr uint32_t kReaderQueryIdx = 1U;
constexpr uint32_t kReaderKeyIdx = 2U;
constexpr uint32_t kReaderValueIdx = 3U;
constexpr uint32_t kReaderMaskIdx = 4U;
constexpr uint32_t kReaderIntermediatesIdx = 5U;
constexpr uint32_t kReaderUScalerIdx = 6U;

// Writer runtime args
constexpr uint32_t kGradKeyBufferIdx = 0;
constexpr uint32_t kGradValueBufferIdx = 1U;

// Kernel handles in the built Program: the push order of ProgramDescriptor::kernels. The group 2 compute kernel (3)
// exists only for an uneven row split; override_runtime_arguments() touches only the reader and the writer.
constexpr uint32_t kReaderKernel = 0U;
constexpr uint32_t kWriterKernel = 1U;
constexpr uint32_t kComputeGroup1Kernel = 2U;
constexpr uint32_t kComputeGroup2Kernel = 3U;

// Circular buffer indices
constexpr auto kGradOutputCbIndex = tt::CBIndex::c_0;
constexpr auto kQueryCbIndex = tt::CBIndex::c_2;
constexpr auto kKeyCbIndex = tt::CBIndex::c_3;
constexpr auto kValueCbIndex = tt::CBIndex::c_4;
constexpr auto kAttnMaskCbIndex = tt::CBIndex::c_5;
constexpr auto kIntermediatesCbIndex = tt::CBIndex::c_6;
constexpr auto kGradValueAccumCbIndex = tt::CBIndex::c_8;
constexpr auto kGradKeyAccumCbIndex = tt::CBIndex::c_9;
constexpr auto kAttentionWeightsCbIndex = tt::CBIndex::c_10;
constexpr auto kGradAttentionCbIndex = tt::CBIndex::c_11;
constexpr auto kGradScoresTransposedCbIndex = tt::CBIndex::c_12;   // dS^T, packed directly from DST
constexpr auto kAttnWeightsTransposedCbIndex = tt::CBIndex::c_13;  // P^T, packed directly from DST
constexpr auto kUScalarRowCbIndex = tt::CBIndex::c_14;
constexpr auto kGradKeyCbIndex = tt::CBIndex::c_15;
constexpr auto kGradValueCbIndex = tt::CBIndex::c_16;
constexpr auto kZeroCbIndex = tt::CBIndex::c_17;  // key-tile-range mode: one zero tile for the unused head slots

constexpr uint32_t kSingleTileBuffer = 1U;
constexpr uint32_t kNumOfIntermCBTiles = 1U;  // single FP32 logsumexp tile per Q row

const std::string kUseAttnMaskDefKey = "USE_ATTN_MASK";
const std::string kCausalMaskDefKey = "CAUSAL_MASK";
const std::string kBalancedParallelismDefKey = "BALANCED_PARALLELISM";
const std::string kComputeGradKeyDefKey = "COMPUTE_GRAD_KEY";
const std::string kComputeGradValueDefKey = "COMPUTE_GRAD_VALUE";

// kv_cb_plan is the one place that sizes the CBs: the factory pushes them from it and the kv_rows_per_item pick sums
// it (program_utils.hpp's push_cbs and l1_bytes), so the L1 fit cannot drift from the program. A work item holds
// kv_rows_per_item K/V rows and their dK/dV accumulators; the Q-side rows stream. Both outputs need P (recomputed from
// Q, K, mask and lse) and dO. grad_V = P^T @ dO needs nothing else; grad_K additionally needs V (for dP = dO @ V^T),
// u_scaler and dS. Key-tile-range mode writes fp32 partial sums per head slot (summed by sdpa_bw) and keeps a zero tile
// for the slots a unit covers beyond its first.
constexpr size_t kNumKVCbs = 16U;

std::array<ttml::metal::CbPlanEntry, kNumKVCbs> kv_cb_plan(
    bool grad_key,
    bool grad_value,
    ttml::metal::AttentionMaskType mask_type,
    uint32_t qWt,
    uint32_t kWt,
    uint32_t vWt,
    uint32_t kv_rows_per_item,
    bool has_ranges) {
    constexpr auto bf16 = tt::DataFormat::Float16_b;
    constexpr auto fp32 = tt::DataFormat::Float32;
    const auto out = has_ranges ? fp32 : bf16;
    const uint32_t r = kv_rows_per_item;
    const auto if_ = [](bool cond, uint32_t tiles) { return cond ? tiles : 0U; };
    return {{
        {kGradOutputCbIndex, bf16, 2U * vWt},
        {kQueryCbIndex, bf16, 2U * qWt},
        {kKeyCbIndex, bf16, 2U * r * kWt},
        // V only feeds dP = dO @ V^T, which only grad_K uses.
        {kValueCbIndex, bf16, if_(grad_key, 2U * r * vWt)},
        {kAttnMaskCbIndex, bf16, if_(mask_type != ttml::metal::AttentionMaskType::None, 2U * kSingleTileBuffer)},
        {kIntermediatesCbIndex, fp32, 2U * kNumOfIntermCBTiles},
        {kAttentionWeightsCbIndex, fp32, kSingleTileBuffer},
        // grad_V chain: P^T @ dO, accumulated in L1.
        {kGradValueAccumCbIndex, fp32, if_(grad_value, r * vWt)},
        {kAttnWeightsTransposedCbIndex, fp32, if_(grad_value, kSingleTileBuffer)},
        // grad_K chain: dP = dO @ V^T, dS = P * (dP - u), dS^T @ Q, accumulated in L1.
        {kGradKeyAccumCbIndex, fp32, if_(grad_key, r * kWt)},
        {kGradAttentionCbIndex, fp32, if_(grad_key, kSingleTileBuffer)},
        {kGradScoresTransposedCbIndex, fp32, if_(grad_key, kSingleTileBuffer)},
        {kUScalarRowCbIndex, fp32, if_(grad_key, kSingleTileBuffer)},
        // Output gradient buffers (grad_query is computed by Q kernel, not KV kernel)
        {kGradKeyCbIndex, out, if_(grad_key, 2U * kWt)},
        {kGradValueCbIndex, out, if_(grad_value, 2U * vWt)},
        {kZeroCbIndex, fp32, if_(has_ranges, kSingleTileBuffer)},
    }};
}

// How the rows split over the cores: for causal attention with an even number of sequence tiles and more rows than
// cores, pairs of a light and a heavy item (balanced parallelism), else split_work_to_cores' row split. Either way the
// cores with work are the first `num_cores` of the walk, core i being {i / num_cores_y, i % num_cores_y}. A paired item
// is kv_rows_per_item consecutive K/V rows (sdpa_bw_grouping.hpp); elsewhere it is one row. Key-tile-range mode uses
// every core and assigns units per call (assign_kv_units).
struct KVLayout {
    bool balanced = false;
    uint32_t kv_rows_per_item = 1U;
    uint32_t num_cores = 0U;
    std::array<ttml::metal::CbPlanEntry, kNumKVCbs> cbs{};
};

KVLayout plan_kv(
    const ttml::metal::ops::sdpa_bw::device::kv::operation_attributes_t& args,
    const ttml::metal::ops::sdpa_bw::device::kv::tensor_args_t& tensor_args) {
    const auto [kB, kNH, kS, kEmbd] = tensor_args.key.padded_shape().to_array_4D();
    const uint32_t qWt = tensor_args.query.padded_shape()[3] / tt::constants::TILE_WIDTH;
    const uint32_t kWt = kEmbd / tt::constants::TILE_WIDTH;
    const uint32_t vWt = tensor_args.value.padded_shape()[3] / tt::constants::TILE_WIDTH;
    // The work is K/V rows, so the split walks the key sequence (Kt); pairing is causal only, where Kt == St.
    const uint32_t Kt = kS / tt::constants::TILE_HEIGHT;
    const uint32_t NC = kB * kNH;
    const uint32_t heads_per_group = tensor_args.query.padded_shape()[1] / kNH;
    auto* device = tensor_args.query.device();
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_available_cores = grid.x * grid.y;

    KVLayout layout;
    layout.balanced = (args.mask_type == ttml::metal::AttentionMaskType::Causal) && (Kt % 2 == 0) &&
                      (NC * Kt > num_available_cores) && (Kt > 0);

    const bool has_ranges = !args.tile_ranges.empty();
    const auto plan_for = [&](uint32_t r) {
        return kv_cb_plan(args.outputs.grad_key, args.outputs.grad_value, args.mask_type, qWt, kWt, vWt, r, has_ranges);
    };
    const uint64_t l1_budget = ttml::metal::available_l1_bytes(*device);
    const auto fits = [&](uint32_t r) { return ttml::metal::l1_bytes(plan_for(r)) <= l1_budget; };
    if (args.kv_rows_per_item > 1U) {
        TT_FATAL(
            layout.balanced,
            "SDPABackwardKV: kv_rows_per_item {} needs causal attention with light/heavy pairing (an even number of "
            "sequence tiles and more rows than cores)",
            args.kv_rows_per_item);
        TT_FATAL(
            fits(args.kv_rows_per_item),
            "SDPABackwardKV: kv_rows_per_item {} needs {} bytes of L1 per core but only {} are available",
            args.kv_rows_per_item,
            ttml::metal::l1_bytes(plan_for(args.kv_rows_per_item)),
            l1_budget);
        layout.kv_rows_per_item = args.kv_rows_per_item;
    } else if (args.kv_rows_per_item == 0U && layout.balanced) {
        layout.kv_rows_per_item = ttml::metal::sdpa_bw_grouping::pick_kv_rows_per_item(
            Kt, uint64_t{NC} * (Kt / 2U), heads_per_group, qWt, vWt, num_available_cores, fits);
    }

    const uint32_t units = layout.balanced ? NC * (Kt / layout.kv_rows_per_item / 2U) : NC * Kt;
    layout.num_cores = has_ranges ? num_available_cores : std::min(num_available_cores, units);
    layout.cbs = plan_for(layout.kv_rows_per_item);
    return layout;
}

// Key-tile-range mode: the work of key row r is (its visited query tiles) x (query heads of its group). A unit is a
// block of consecutive key rows and a range of query heads. The blocks are single rows unless the rows outnumber the
// units the cores' runtime arguments hold (kv_row_blocks). A block holding more than a core's even share is split
// into 2 or 4 (up to kv_partial_slots) equal query head ranges while the unit budget allows, and the units go to cores
// longest first, each to the least loaded core (LPT). A unit writes its fp32 partial dK/dV to its slot (zeros to the
// slots of the pieces it covers beyond its first), and sdpa_bw sums the slots: one key row's work no longer bounds the
// op's time.
constexpr uint32_t kMaxUnitsPerCore = 40U;
constexpr uint32_t kReaderUnitArgs = 8U;   // first row, rows, h0, h1, 4 range values
constexpr uint32_t kComputeUnitArgs = 4U;  // h0, h1, query tiles, rows
constexpr uint32_t kWriterUnitArgs = 4U;   // first row, rows, h0, h1
constexpr uint32_t kReaderFixedArgs = 9U;
constexpr uint32_t kWriterFixedArgs = 4U;
static_assert(kReaderFixedArgs + kReaderUnitArgs * kMaxUnitsPerCore <= tt::tt_metal::max_runtime_args);

struct KVUnit {
    uint32_t row;   // first key row (global: batch, KV head, key tile)
    uint32_t rows;  // consecutive key rows; they share the query tile ranges, the union of theirs
    uint32_t h0;
    uint32_t h1;
    std::array<uint32_t, 4> ranges;
    uint32_t q_tiles;
};

// Blocks of consecutive key rows, at most `capacity` of them: `rows_per_block` rows from the start of each
// `sequence_rows`-row sequence (the last block of a sequence may be shorter). Within a sequence when one block per
// sequence fits (a sequence is the Kt key rows of one batch and KV head), otherwise across sequences.
struct KVRowBlocks {
    uint32_t rows_per_block = 1U;
    uint32_t sequence_rows = 1U;
};

KVRowBlocks kv_row_blocks(uint32_t num_rows, uint32_t Kt, uint32_t capacity) {
    if (num_rows <= capacity) {
        return {1U, Kt};
    }
    const uint32_t num_sequences = num_rows / Kt;
    if (num_sequences > capacity) {
        return {tt::div_up(num_rows, capacity), num_rows};
    }
    uint32_t rows_per_block = tt::div_up(num_rows, capacity);
    while (num_sequences * tt::div_up(Kt, rows_per_block) > capacity) {
        ++rows_per_block;
    }
    return {rows_per_block, Kt};
}

std::vector<std::vector<KVUnit>> assign_kv_units(
    const std::vector<uint32_t>& q_tile_ranges,
    uint32_t num_rows,
    uint32_t Kt,
    uint32_t St,
    uint32_t heads,
    uint32_t num_cores) {
    const uint32_t slots = ttml::metal::kv_partial_slots(heads);
    const uint32_t capacity = num_cores * kMaxUnitsPerCore;
    const KVRowBlocks layout = kv_row_blocks(num_rows, Kt, capacity);
    std::vector<KVUnit> blocks;
    uint64_t total = 0;
    for (uint32_t seq_start = 0; seq_start < num_rows; seq_start += layout.sequence_rows) {
        for (uint32_t offset = 0; offset < layout.sequence_rows; offset += layout.rows_per_block) {
            const uint32_t row = seq_start + offset;
            const uint32_t rows = std::min(layout.rows_per_block, layout.sequence_rows - offset);
            const auto c = rows == 1U ? ttml::metal::chunk_ranges(q_tile_ranges, row % Kt, 1U)
                                      : ttml::metal::union_chunk_ranges(q_tile_ranges, row, rows, Kt, 1U, St);
            const uint32_t q_tiles = ttml::metal::range_length(c);
            blocks.push_back(KVUnit{row, rows, 0U, heads, c, q_tiles});
            total += (static_cast<uint64_t>(q_tiles) * heads + 1U) * rows;
        }
    }
    TT_FATAL(blocks.size() <= capacity, "SDPA backward KV: {} row blocks exceed {} units", blocks.size(), capacity);

    // Head pieces, heaviest blocks first, within the units left over by the blocks.
    const uint64_t share = std::max<uint64_t>(1U, (total + num_cores - 1U) / num_cores);
    const auto work_of = [&](const KVUnit& b) { return static_cast<uint64_t>(b.q_tiles) * heads * b.rows; };
    std::vector<uint32_t> order(blocks.size());
    for (uint32_t b = 0; b < blocks.size(); ++b) {
        order[b] = b;
    }
    std::stable_sort(
        order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return work_of(blocks[a]) > work_of(blocks[b]); });
    std::vector<uint32_t> pieces(blocks.size(), 1U);
    uint64_t spare = capacity - blocks.size();
    for (const uint32_t b : order) {
        const uint64_t work = work_of(blocks[b]);
        while (pieces[b] < slots && work > share * pieces[b] && spare >= pieces[b]) {
            spare -= pieces[b];
            pieces[b] *= 2U;
        }
    }

    std::vector<std::pair<uint64_t, KVUnit>> units;  // (work, unit)
    units.reserve(blocks.size());
    for (uint32_t b = 0; b < blocks.size(); ++b) {
        for (uint32_t i = 0; i < pieces[b]; ++i) {
            KVUnit u = blocks[b];
            u.h0 = i * heads / pieces[b];
            u.h1 = (i + 1U) * heads / pieces[b];
            units.emplace_back((static_cast<uint64_t>(u.q_tiles) * (u.h1 - u.h0) + 1U) * u.rows, u);
        }
    }
    std::stable_sort(units.begin(), units.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    // At most capacity units, so the least loaded core with room always exists.
    std::vector<std::vector<KVUnit>> per_core(num_cores);
    std::vector<uint64_t> load(num_cores, 0U);
    for (const auto& [work, u] : units) {
        uint32_t best = num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (per_core[c].size() < kMaxUnitsPerCore && (best == num_cores || load[c] < load[best])) {
                best = c;
            }
        }
        TT_FATAL(best < num_cores, "SDPA backward KV: {} units do not fit {} cores", units.size(), num_cores);
        per_core[best].push_back(u);
        load[best] += work;
    }
    return per_core;
}

// Each core's unit arguments after the fixed ones (zero-padded to kMaxUnitsPerCore, so cached programs keep their
// argument counts); the reader's 8th, the writer's 3rd and the compute kernel's 1st argument hold the unit count.
template <typename Args>
void write_kv_unit_args(const std::vector<KVUnit>& units, Args& reader, Args& compute, Args& writer) {
    reader[kReaderFixedArgs - 2U] = static_cast<uint32_t>(units.size());
    compute[0] = static_cast<uint32_t>(units.size());
    writer[kWriterFixedArgs - 2U] = static_cast<uint32_t>(units.size());
    for (uint32_t i = 0; i < units.size(); ++i) {
        const auto& u = units[i];
        const uint32_t rb = kReaderFixedArgs + kReaderUnitArgs * i;
        reader[rb] = u.row;
        reader[rb + 1] = u.rows;
        reader[rb + 2] = u.h0;
        reader[rb + 3] = u.h1;
        for (uint32_t k = 0; k < 4U; ++k) {
            reader[rb + 4 + k] = u.ranges[k];
        }
        const uint32_t cb = 1U + kComputeUnitArgs * i;
        compute[cb] = u.h0;
        compute[cb + 1] = u.h1;
        compute[cb + 2] = u.q_tiles;
        compute[cb + 3] = u.rows;
        const uint32_t wb = kWriterFixedArgs + kWriterUnitArgs * i;
        writer[wb] = u.row;
        writer[wb + 1] = u.rows;
        writer[wb + 2] = u.h0;
        writer[wb + 3] = u.h1;
    }
}

}  // namespace

namespace ttml::metal::ops::sdpa_bw::device {

TTML_ASSERT_DESCRIPTOR_OVERRIDE(SDPABackwardKVDeviceOperation, SDPABackwardKVProgramFactory);

/**
 * Set up the runtime arguments for the 4 relevant kernels (reader, writer, compute G1, compute G2)
 *        for each core in the grid.
 */
/**
 * Set up the runtime arguments for balanced parallelism mode.
 * Work is distributed by pairs rather than rows.
 * Each pair consists of a "light" K/V row (late in sequence, less Q work) and
 * a "heavy" K/V row (early in sequence, more Q work), providing balanced total work.
 */
void assign_per_core_runtime_args_balanced(
    tt::tt_metal::ProgramDescriptor& desc,
    tt::tt_metal::Buffer* grad_output_buffer,
    tt::tt_metal::Buffer* query_buffer,
    tt::tt_metal::Buffer* key_buffer,
    tt::tt_metal::Buffer* value_buffer,
    tt::tt_metal::Buffer* intermediates_buffer,
    tt::tt_metal::Buffer* u_scaler_buffer,
    tt::tt_metal::Buffer* grad_key_buffer,
    tt::tt_metal::Buffer* grad_value_buffer,
    const uint32_t num_cores,
    const uint32_t num_cores_y,
    const std::vector<CoreItemRuns>& pair_distribution) {
    for (uint32_t i = 0; i < num_cores; i++) {
        const tt::tt_metal::CoreCoord core = {i / num_cores_y, i % num_cores_y};
        const auto [start_pair_idx, num_pairs] = pair_distribution[i].front();

        tt::tt_metal::KernelDescriptor::RTArgList reader_args;
        reader_args.push_back(grad_output_buffer);
        reader_args.push_back(query_buffer);
        reader_args.push_back(key_buffer);
        reader_args.push_back(value_buffer);
        reader_args.push_back(0U);  // mask_addr unused for balanced causal
        reader_args.push_back(intermediates_buffer);
        reader_args.push_back(u_scaler_buffer);
        reader_args.push_back(num_pairs);
        reader_args.push_back(start_pair_idx);
        desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);

        tt::tt_metal::KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(grad_key_buffer);
        writer_args.push_back(grad_value_buffer);
        writer_args.push_back(num_pairs);
        writer_args.push_back(start_pair_idx);
        desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);

        desc.kernels[kComputeGroup1Kernel].emplace_runtime_args(core, {start_pair_idx, num_pairs});
    }
}

tt::tt_metal::ProgramDescriptor SDPABackwardKVProgramFactory::create_descriptor(
    const kv::operation_attributes_t& args, const kv::tensor_args_t& tensor_args, kv::tensor_return_value_t& output) {
    // Which outputs to produce. Both need P (recomputed from Q, K, mask and lse) and dO. grad_V = P^T @ dO needs
    // nothing else; grad_K additionally needs V (for dP = dO @ V^T), u_scaler and dS.
    const bool compute_grad_key = args.outputs.grad_key;
    const bool compute_grad_value = args.outputs.grad_value;

    // -------------------------------------------------------------------------
    // 1) Setup device, data formats, tile sizes, and compute split
    // -------------------------------------------------------------------------
    const auto& grad_output = tensor_args.grad_output;
    const auto& query = tensor_args.query;
    const auto& key = tensor_args.key;
    const auto& value = tensor_args.value;
    const auto& intermediates = tensor_args.intermediates;

    auto* device = grad_output.device();

    tt::tt_metal::ProgramDescriptor desc;

    // Get tensor dimensions and extract heads from shapes
    const auto [qB, qNH, qS, qEmbd] = query.padded_shape().to_array_4D();
    const auto [kB, kNH, kS, kEmbd] = key.padded_shape().to_array_4D();
    const auto [vB, vNH, vS, vEmbd] = value.padded_shape().to_array_4D();

    // For backward pass we split work over rows of K and V
    // Each row corresponds to a group in K and V, and all associated heads in Q
    // TODO[improvement](vmelnykov): explore splitting work over cores using assumption that attn_mask is
    // causal(triangular).
    const uint32_t St = qS / tt::constants::TILE_HEIGHT;  // num of tiles in seq len dim
    const uint32_t Kt = kS / tt::constants::TILE_HEIGHT;  // num of tiles in key/value seq len dim (rows of dK/dV)
    const uint32_t NC = kB * kNH;
    const uint32_t total_rows_to_process =
        NC * Kt;                    // total rows to process = batch_size * kv_heads * num_tiles_in_key_seq_len
    const uint32_t kv_heads = kNH;  // number of heads in Key and Value
    const uint32_t heads_per_group = qNH / kv_heads;  // we read heads_per_group heads from Q for one group of K and V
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

    // -------------------------------------------------------------------------
    // Balanced Parallelism Decision
    // -------------------------------------------------------------------------
    // A paired item is kv_rows_per_item consecutive K/V rows, so a key sequence has Kt / kv_rows_per_item items.
    const KVLayout layout = plan_kv(args, tensor_args);
    const uint32_t kv_rows_per_item = layout.kv_rows_per_item;
    const uint32_t pairs_per_seq = Kt / kv_rows_per_item / 2;
    const uint32_t total_pairs = NC * pairs_per_seq;
    const bool use_balanced_parallelism = layout.balanced;
    const bool has_ranges = !args.tile_ranges.empty();

    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores{};
    tt::tt_metal::CoreRangeSet core_group_1{};
    tt::tt_metal::CoreRangeSet core_group_2{};
    uint32_t num_rows_per_core_group_1 = 0;
    uint32_t num_rows_per_core_group_2 = 0;
    std::vector<CoreItemRuns> pair_distribution;

    if (has_ranges) {
        // Key-tile-range mode: every core, units assigned per call (assign_kv_units).
        num_cores = layout.num_cores;
        all_cores = tt::tt_metal::num_cores_to_corerangeset(num_cores, compute_with_storage_grid_size, false);
        core_group_1 = all_cores;
    } else if (use_balanced_parallelism) {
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

    const uint32_t block_size_q = get_block_size(qWt, 4U);
    const uint32_t block_size_v = get_block_size(vWt, 4U);

    // -------------------------------------------------------------------------
    // 2) Create and configure circular buffers
    // -------------------------------------------------------------------------

    ttml::metal::push_cbs(desc, all_cores, layout.cbs);

    // -------------------------------------------------------------------------
    // 3) Create reader/writer kernels
    // -------------------------------------------------------------------------

    auto* grad_output_buffer = grad_output.buffer();
    auto* query_buffer = query.buffer();
    auto* key_buffer = key.buffer();
    auto* value_buffer = value.buffer();
    auto* mask_buffer = get_buffer_or_null(tensor_args.attn_mask);
    auto* intermediates_buffer = intermediates.buffer();
    auto* u_scaler_buffer = get_buffer_or_null(tensor_args.u_scaler);

    // An output is nullopt when it was not requested; its buffer is then null and gets placeholder accessor args
    // and a 0 address, so the writer's accessor offsets do not depend on the flags.
    auto& [grad_key, grad_value] = output;
    auto* grad_key_buffer = get_buffer_or_null(grad_key);
    auto* grad_value_buffer = get_buffer_or_null(grad_value);

    // Configure defines
    std::map<std::string, std::string> reader_defines;
    std::map<std::string, std::string> writer_defines;
    std::map<std::string, std::string> compute_defines;

    // Common defines for all kernels
    compute_defines["REDUCE_OP"] = "PoolType::SUM";
    compute_defines["REDUCE_DIM"] = "ReduceDim::REDUCE_ROW";

    // Mask type defines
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
    if (has_ranges) {
        reader_defines["KV_RANGES"] = "1";
        compute_defines["KV_RANGES"] = "1";
        writer_defines["KV_RANGES"] = "1";
    }

    // Requested outputs
    const auto set_define_on_all = [&](const std::string& key) {
        reader_defines[key] = "1";
        writer_defines[key] = "1";
        compute_defines[key] = "1";
    };
    if (compute_grad_key) {
        set_define_on_all(kComputeGradKeyDefKey);
    }
    if (compute_grad_value) {
        set_define_on_all(kComputeGradValueDefKey);
    }

    // Per-arch math fidelity. Wormhole has HW bug TT #38306: HiFi4 + fp32_dest_acc + matmul_block
    // corrupts FP32 dest accumulation, so we use HiFi3 there. Blackhole is unaffected and uses HiFi4.
    const auto math_fidelity = (device->arch() == tt::ARCH::WORMHOLE_B0) ? tt::tt_metal::MathFidelity::HiFi3
                                                                         : tt::tt_metal::MathFidelity::HiFi4;

    // Reader compile-time arguments
    std::vector<uint32_t> reader_compile_args = {
        qWt,               // 0: Q/K width in tiles (Q@K^T path)
        kWt,               // 1: key width in tiles (K read)
        vWt,               // 2: value/dO/O width in tiles
        St,                // 3: sequence length in tiles
        qNH,               // 4: number of query heads
        heads_per_group,   // 5: heads per group
        Kt,                // 6: key/value sequence length in tiles
        kv_rows_per_item,  // 7: K/V rows per work item (1 unless balanced)
    };
    tt::tt_metal::TensorAccessorArgs(grad_output_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(query_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(key_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(value_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(mask_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(intermediates_buffer).append_to(reader_compile_args);
    tt::tt_metal::TensorAccessorArgs(u_scaler_buffer).append_to(reader_compile_args);

    // Kernels are pushed in the order of the k*Kernel handles: reader, writer, then the compute kernels.
    desc.kernels.push_back(
        make_reader_kernel_descriptor(all_cores, reader_compile_args, reader_defines, kReaderKernelPath));

    // Writer compile-time arguments
    std::vector<uint32_t> writer_compile_args = {
        kWt,               // 0: key width in tiles (grad_K)
        vWt,               // 1: value width in tiles (grad_V)
        Kt,                // 2: key/value sequence length in tiles (the rows this op writes)
        qNH,               // 3: number of query heads
        heads_per_group,   // 4: heads per group
        kv_rows_per_item,  // 5: K/V rows per work item (1 unless balanced)
        ttml::metal::kv_partial_slots(heads_per_group)  // 6: partial slots per KV head (key-tile-range mode)
    };
    tt::tt_metal::TensorAccessorArgs(grad_key_buffer).append_to(writer_compile_args);
    tt::tt_metal::TensorAccessorArgs(grad_value_buffer).append_to(writer_compile_args);

    desc.kernels.push_back(
        make_writer_kernel_descriptor(all_cores, writer_compile_args, writer_defines, kWriterKernelPath));

    // -------------------------------------------------------------------------
    // 4) Create compute kernels
    // -------------------------------------------------------------------------

    auto create_unpack_to_dest_mode = []() {
        std::vector<tt::tt_metal::UnpackToDestMode> mode(NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
        mode[tt::CBIndex::c_8] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kGradValueAccumCbIndex
        mode[tt::CBIndex::c_9] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kGradKeyAccumCbIndex
        // P (c_10) is consumed only via copy-to-dest in the compute kernel (never through a
        // Src-register unpack), so unpack-to-dest keeps it at full FP32 through the
        // elementwise dS chain. dS never leaves DST untransposed: P^T and dS^T are produced
        // by in-DST transpose_dest and packed directly to c_13/c_12, which stay Default —
        // they feed matmul Src registers, where Float32 unpack is not supported.
        mode[tt::CBIndex::c_10] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;  // kAttentionWeightsCbIndex
        return mode;
    };

    if (use_balanced_parallelism) {
        const uint32_t max_pairs_per_core = pair_distribution.empty() ? 0 : pair_distribution[0].front().num_items;

        std::vector<uint32_t> compute_args = {
            max_pairs_per_core,  // 0: num_pairs (max pairs per core)
            block_size_q,        // 1: block size for Q/K matmuls (divides qWt)
            block_size_v,        // 2: block size for V/dO matmuls (divides vWt)
            qWt,                 // 3: Q/K inner dim in tiles
            vWt,                 // 4: V/dO/O inner dim in tiles
            St,                  // 5: sequence length in tiles
            heads_per_group,     // 6: heads per group
            scaler,              // 7: scale factor
            minus_one,           // 8: mask transform constant
            custom_inf,          // 9: used to transform mask from 0/-1 to 0/-inf
            kv_rows_per_item     // 10: K/V rows per work item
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
            block_size_q,               // 1: block size for Q/K matmuls (divides qWt)
            block_size_v,               // 2: block size for V/dO matmuls (divides vWt)
            qWt,                        // 3: Q/K inner dim in tiles
            vWt,                        // 4: V/dO/O inner dim in tiles
            St,                         // 5: sequence length in tiles
            heads_per_group,            // 6: heads per group
            scaler,                     // 7: scale factor
            minus_one,                  // 8: mask transform constant
            custom_inf,                 // 9: used to transform mask from 0/-1 to 0/-inf
            1U                          // 10: K/V rows per work item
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

        // Group 2 (if present)
        if (!core_group_2.ranges().empty()) {
            std::vector<uint32_t> compute_group_2_args = {
                num_rows_per_core_group_2,  // 0: per_core_block_cnt
                block_size_q,               // 1: block size for Q/K matmuls (divides qWt)
                block_size_v,               // 2: block size for V/dO matmuls (divides vWt)
                qWt,                        // 3: Q/K inner dim in tiles
                vWt,                        // 4: V/dO/O inner dim in tiles
                St,                         // 5: sequence length in tiles
                heads_per_group,            // 6: heads per group
                scaler,                     // 7: scale factor
                minus_one,                  // 8: mask transform constant
                custom_inf,                 // 9: used to transform mask from 0/-1 to 0/-inf
                1U                          // 10: K/V rows per work item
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
    // On a cache hit override_runtime_arguments() rewrites the buffer addresses (the kReader*Idx and k*BufferIdx slots)
    // on the reader and the writer. Row counts and offsets follow from the input shapes, which the program hash keys
    // on.
    if (use_balanced_parallelism) {
        assign_per_core_runtime_args_balanced(
            desc,
            grad_output_buffer,
            query_buffer,
            key_buffer,
            value_buffer,
            intermediates_buffer,
            u_scaler_buffer,
            grad_key_buffer,
            grad_value_buffer,
            num_cores,
            num_cores_y,
            pair_distribution);
    } else if (has_ranges) {
        const auto units = assign_kv_units(args.tile_ranges, total_rows_to_process, Kt, St, heads_per_group, num_cores);
        for_each_core(num_cores, num_cores_y, [&](const tt::tt_metal::CoreCoord& core, uint32_t i) {
            std::vector<uint32_t> reader_vals(kReaderFixedArgs + kReaderUnitArgs * kMaxUnitsPerCore, 0U);
            std::vector<uint32_t> compute_vals(1U + kComputeUnitArgs * kMaxUnitsPerCore, 0U);
            std::vector<uint32_t> writer_vals(kWriterFixedArgs + kWriterUnitArgs * kMaxUnitsPerCore, 0U);
            write_kv_unit_args(units[i], reader_vals, compute_vals, writer_vals);

            tt::tt_metal::KernelDescriptor::RTArgList reader_args;
            reader_args.push_back(grad_output_buffer);
            reader_args.push_back(query_buffer);
            reader_args.push_back(key_buffer);
            reader_args.push_back(value_buffer);
            reader_args.push_back(mask_buffer);
            reader_args.push_back(intermediates_buffer);
            reader_args.push_back(u_scaler_buffer);
            reader_args.append(std::vector<uint32_t>(reader_vals.begin() + kReaderUScalerIdx + 1U, reader_vals.end()));
            desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);

            tt::tt_metal::KernelDescriptor::RTArgList writer_args;
            writer_args.push_back(grad_key_buffer);
            writer_args.push_back(grad_value_buffer);
            writer_args.append(
                std::vector<uint32_t>(writer_vals.begin() + kGradValueBufferIdx + 1U, writer_vals.end()));
            desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);

            tt::tt_metal::KernelDescriptor::RTArgList compute_rt;
            compute_rt.append(compute_vals);
            desc.kernels[kComputeGroup1Kernel].emplace_runtime_args(core, compute_rt);
        });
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
                reader_args.push_back(query_buffer);
                reader_args.push_back(key_buffer);
                reader_args.push_back(value_buffer);
                // An absent optional tensor's buffer is null: RTArgList writes 0 for it, with no binding.
                reader_args.push_back(mask_buffer);
                reader_args.push_back(intermediates_buffer);
                reader_args.push_back(u_scaler_buffer);
                reader_args.push_back(num_rows);
                reader_args.push_back(start_row);
                desc.kernels[kReaderKernel].emplace_runtime_args(core, reader_args);
                tt::tt_metal::KernelDescriptor::RTArgList writer_args;
                writer_args.push_back(grad_key_buffer);
                writer_args.push_back(grad_value_buffer);
                writer_args.push_back(num_rows);
                writer_args.push_back(start_row);
                desc.kernels[kWriterKernel].emplace_runtime_args(core, writer_args);
                desc.kernels[in_group_1 ? kComputeGroup1Kernel : kComputeGroup2Kernel].emplace_runtime_args(
                    core, {start_row});
            });
    }

    return desc;
}

void SDPABackwardKVProgramFactory::override_runtime_arguments(
    tt::tt_metal::Program& program,
    const kv::operation_attributes_t& operation_attributes,
    const kv::tensor_args_t& tensor_args,
    kv::tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    // Buffer addresses change, and in key-tile-range mode the units (below); row counts follow from the input shapes,
    // which the program hash keys on.
    const auto* grad_output_buffer = tensor_args.grad_output.buffer();
    const auto* query_buffer = tensor_args.query.buffer();
    const auto* key_buffer = tensor_args.key.buffer();
    const auto* value_buffer = tensor_args.value.buffer();
    const auto* mask_buffer = get_buffer_or_null(tensor_args.attn_mask);
    const auto* intermediates_buffer = tensor_args.intermediates.buffer();
    const auto* u_scaler_buffer = get_buffer_or_null(tensor_args.u_scaler);
    auto& [grad_key, grad_value] = tensor_return_value;
    const auto* grad_key_buffer = get_buffer_or_null(grad_key);
    const auto* grad_value_buffer = get_buffer_or_null(grad_value);

    // The cores with work are the ones create_descriptor() gave runtime args; re-planning here would re-run the
    // grouping pick and the L1 query on every cache hit.

    auto& reader_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kReaderKernel);
    auto& writer_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kWriterKernel);

    ttml::metal::for_each_core_with_runtime_args(reader_runtime_args, [&](const tt::tt_metal::CoreCoord& core) {
        {
            auto& runtime_args = reader_runtime_args[core.x][core.y];
            runtime_args[kReaderGradOutputIdx] = grad_output_buffer->address();
            runtime_args[kReaderQueryIdx] = query_buffer->address();
            runtime_args[kReaderKeyIdx] = key_buffer->address();
            runtime_args[kReaderValueIdx] = value_buffer->address();
            runtime_args[kReaderMaskIdx] = get_address_or_zero(mask_buffer);
            runtime_args[kReaderIntermediatesIdx] = intermediates_buffer->address();
            runtime_args[kReaderUScalerIdx] = get_address_or_zero(u_scaler_buffer);
        }
        {
            auto& runtime_args = writer_runtime_args[core.x][core.y];
            runtime_args[kGradKeyBufferIdx] = get_address_or_zero(grad_key_buffer);
            runtime_args[kGradValueBufferIdx] = get_address_or_zero(grad_value_buffer);
        }
    });

    // Tile ranges change per call (they are not in the program hash): validate and reassign the LPT units.
    if (!operation_attributes.tile_ranges.empty()) {
        const auto [kB, kNH, kS, kEmbd] = tensor_args.key.padded_shape().to_array_4D();
        const auto& query_shape = tensor_args.query.padded_shape();
        const auto grid = tensor_args.query.device()->compute_with_storage_grid_size();
        const uint32_t num_cores = static_cast<uint32_t>(grid.x * grid.y);
        const uint32_t Kt = kS / tt::constants::TILE_HEIGHT;
        const uint32_t St = query_shape[2] / tt::constants::TILE_HEIGHT;
        ttml::metal::validate_tile_ranges(operation_attributes.tile_ranges, Kt, St, "SDPABackwardKV");
        const uint32_t rows = kB * kNH * Kt;
        const uint32_t heads = query_shape[1] / kNH;
        const auto units = assign_kv_units(operation_attributes.tile_ranges, rows, Kt, St, heads, num_cores);
        auto& compute_runtime_args = tt::tt_metal::GetRuntimeArgs(program, kComputeGroup1Kernel);
        for_each_core(num_cores, static_cast<uint32_t>(grid.y), [&](const tt::tt_metal::CoreCoord& core, uint32_t i) {
            write_kv_unit_args(
                units[i],
                reader_runtime_args[core.x][core.y],
                compute_runtime_args[core.x][core.y],
                writer_runtime_args[core.x][core.y]);
        });
    }
}

}  // namespace ttml::metal::ops::sdpa_bw::device

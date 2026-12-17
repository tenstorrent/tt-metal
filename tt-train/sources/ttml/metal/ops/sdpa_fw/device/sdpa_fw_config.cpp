// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fw_config.hpp"

#include <algorithm>
#include <tt-metalium/workload/legacy/kernel_types.hpp>

#include "metal/common/sdpa_item_math.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::sdpa_fw::device {

namespace {

constexpr uint32_t kIntermediateTiles = 1U;  // lse: one fp32 tile per row

// Runtime args per core: the buffer addresses (the reader has the most), then the work list: num_runs
// and two words per run.
constexpr uint32_t kWorkListHeaderWords = 1U;
constexpr uint32_t kWordsPerRun = 2U;

bool fits_runtime_args(const std::vector<CoreItemRuns>& per_core_runs) {
    for (const auto& runs : per_core_runs) {
        if (kReaderAddressArgs + kWorkListHeaderWords + kWordsPerRun * runs.size() > tt::tt_metal::max_runtime_args) {
            return false;
        }
    }
    return true;
}

// Chunk knob in elements -> tiles. 0 = unset; otherwise it must be a tile multiple that divides the length of
// its axis (num_tiles tiles: the query length for q_chunk_size, the key length for k_chunk_size).
uint32_t chunk_size_to_tiles(uint32_t chunk_size, uint32_t num_tiles, const char* name) {
    if (chunk_size == 0U) {
        return 0U;
    }
    const uint32_t S = num_tiles * tt::constants::TILE_HEIGHT;
    TT_FATAL(
        chunk_size % tt::constants::TILE_HEIGHT == 0U && S % chunk_size == 0U,
        "{} ({}) must be a multiple of {} that divides the sequence length ({})",
        name,
        chunk_size,
        tt::constants::TILE_HEIGHT,
        S);
    return chunk_size / tt::constants::TILE_HEIGHT;
}

}  // namespace

SDPAForwardCbTiles cb_tiles(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks) {
    const uint32_t rows = chunks.rows();
    const uint32_t Sq = chunks.Sq_chunk_t;
    const uint32_t Sk = chunks.Sk_chunk_t;
    uint32_t attn_mask = 0U;
    if (shape.mask_type == AttentionMaskType::Causal) {
        attn_mask = sdpa_items::kNumCausalMaskTiles;
    } else if (shape.mask_type == AttentionMaskType::Arbitrary) {
        attn_mask = 2U * Sq * Sk;  // per step, shared by the stacked heads, double-buffered
    }
    return SDPAForwardCbTiles{
        .query = 2U * rows * shape.qWt,
        .key = 2U * Sk * shape.qWt,
        .value = 2U * Sk * shape.vWt,
        .attn_mask = attn_mask,
        .gate = shape.has_gate ? 2U * rows * shape.vWt : 0U,
        .intermediate = shape.return_intermediates ? rows * kIntermediateTiles : 0U,
        // The compute kernel rewrites the attention weights and the stats in place (pop, reserve, pack at
        // the same offsets). That only works while each CB holds exactly one block, so these must stay
        // single-buffered.
        .attention_weights = rows * Sk,
        .stat = rows,
        .mm_out = rows * shape.vWt,
        .output = rows * shape.vWt,
        .reduction_scaler = 1U,
        .matmul_reduce = 1U,
        // The row reduce goes one DST pass of rows at a time: at most 4 fp32 tiles.
        .sum_reduce = std::min(rows, 4U),
        .exact_scores = shape.high_precision ? rows * Sk : 0U,
        .fp32_output = fp32_output(shape.high_precision, shape.has_gate)};
}

std::array<SDPAForwardCb, kNumSDPAForwardCbs> cb_plan(const SDPAForwardCbTiles& t) {
    // The inputs, the constant tiles, the max and the output are bf16 like the tensors; the scores, the
    // running sums, the rescale factor, the P @ V accumulator and the lse are fp32. The max can stay bf16
    // although the scores are fp32: P, alpha and the lse all use the same rounded max, so its rounding
    // cancels in O / sum and in the lse.
    constexpr auto bf16 = tt::DataFormat::Float16_b;
    constexpr auto fp32 = tt::DataFormat::Float32;
    return {{
        {kQueryCbIndex, bf16, t.query},
        {kKeyCbIndex, bf16, t.key},
        {kValueCbIndex, bf16, t.value},
        {kAttnMaskCbIndex, bf16, t.attn_mask},
        {kIntermediateCbIndex, fp32, t.intermediate},
        {kReductionScalerCbIndex, bf16, t.reduction_scaler},
        {kMatMulReduceCbIndex, bf16, t.matmul_reduce},
        {kAttentionWeightsCbIndex, fp32, t.attention_weights},
        {kPrevMaxValueCbIndex, bf16, t.stat},
        {kCurMaxValueCbIndex, bf16, t.stat},
        {kExpMaxDiffCbIndex, fp32, t.stat},
        {kPrevSumExpCbIndex, fp32, t.stat},
        {kCurSumExpCbIndex, fp32, t.stat},
        {kPrevMmOutCbIndex, fp32, t.mm_out},
        {kCurMmOutCbIndex, fp32, t.mm_out},
        {kOutputCbIndex, t.fp32_output ? fp32 : bf16, t.output},
        {kGateCbIndex, bf16, t.gate},
        {kSumReduceCbIndex, fp32, t.sum_reduce},
        {kExactScoresCbIndex, fp32, t.exact_scores},
    }};
}

uint64_t l1_bytes(const SDPAForwardCbTiles& tiles) {
    uint64_t bytes = 0U;
    for (const SDPAForwardCb& cb : cb_plan(tiles)) {
        bytes += static_cast<uint64_t>(cb.tiles) * tt::tile_size(cb.format);
    }
    return bytes;
}

uint32_t num_work_items(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks) {
    const uint32_t num_stacks = shape.batch * shape.q_heads / chunks.heads_per_item;
    return sdpa_items::num_items(num_stacks, shape.St / chunks.Sq_chunk_t);
}

uint32_t num_causal_pairs(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks) {
    const bool pairs = shape.mask_type == AttentionMaskType::Causal && (shape.St / chunks.Sq_chunk_t) % 2U == 0U;
    return pairs ? num_work_items(shape, chunks) / 2U : 0U;
}

namespace {

// Main's rule: the balanced pairs only when every core gets one; fewer pairs than cores would idle cores.
bool pairs_causal_chunks(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_available_cores) {
    const uint32_t pairs = num_causal_pairs(shape, chunks);
    return pairs > 0U && pairs >= num_available_cores;
}

}  // namespace

uint32_t num_work_units(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_available_cores) {
    return pairs_causal_chunks(shape, chunks, num_available_cores) ? num_causal_pairs(shape, chunks)
                                                                   : num_work_items(shape, chunks);
}

SDPAForwardShape shape_of(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type,
    bool has_gate,
    bool return_intermediates,
    bool high_precision) {
    const auto [qB, qNH, qS, qE] = query.padded_shape().to_array_4D();
    return SDPAForwardShape{
        .batch = qB,
        .q_heads = qNH,
        .kv_heads = key.padded_shape()[1],
        .St = qS / tt::constants::TILE_HEIGHT,
        .Kt = key.padded_shape()[-2] / tt::constants::TILE_HEIGHT,
        .qWt = qE / tt::constants::TILE_WIDTH,
        .vWt = value.padded_shape()[-1] / tt::constants::TILE_WIDTH,
        .mask_type = mask_type,
        .has_gate = has_gate,
        .return_intermediates = return_intermediates,
        .high_precision = high_precision};
}

std::vector<CoreItemRuns> split_work(
    const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores, uint32_t num_available_cores) {
    const uint32_t total_units = num_work_units(shape, chunks, num_available_cores);
    TT_FATAL(num_cores > 0 && num_cores <= total_units, "split_work: need 1..{} cores, got {}", total_units, num_cores);
    if (pairs_causal_chunks(shape, chunks, num_available_cores)) {
        const uint32_t q_num_chunks = shape.St / chunks.Sq_chunk_t;
        const uint32_t num_stacks = shape.batch * shape.q_heads / chunks.heads_per_item;
        auto per_core_runs = split_items_paired(num_stacks, q_num_chunks, num_cores);
        // A core gets at most three runs from the paired split (a pair is two runs, consecutive pairs fold
        // into one), far below the runtime-arg limit. Falling back to the contiguous split would silently
        // trade the balance away, so a list that does not fit is an error.
        TT_FATAL(
            fits_runtime_args(per_core_runs),
            "SDPA forward: the paired work list of {} cores does not fit the runtime args",
            num_cores);
        return per_core_runs;
    }
    return split_items_contiguous(num_work_items(shape, chunks), num_cores);  // one run per core: always fits
}

namespace {

// The user's knobs in tiles, 0 = unset; throws on an invalid knob.
SDPAForwardChunks user_chunks(const SDPAForwardProgramConfig& config, const SDPAForwardShape& shape) {
    const uint32_t heads_per_group = shape.q_heads / shape.kv_heads;
    const SDPAForwardChunks user{
        .Sq_chunk_t = chunk_size_to_tiles(config.q_chunk_size, shape.St, "q_chunk_size"),
        .Sk_chunk_t = chunk_size_to_tiles(config.k_chunk_size, shape.Kt, "k_chunk_size"),
        .heads_per_item = config.heads_per_item};
    TT_FATAL(
        heads_per_group % std::max(user.heads_per_item, 1U) == 0U,
        "heads_per_item ({}) must divide the number of query heads per key/value head ({})",
        user.heads_per_item,
        heads_per_group);
    return user;
}

void check_l1(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint64_t l1_budget_bytes) {
    const uint64_t bytes = l1_bytes(cb_tiles(shape, chunks));
    TT_FATAL(
        bytes <= l1_budget_bytes,
        "SDPA forward circular buffers need {} bytes of L1 per core but only {} are available at q_chunk_size {} "
        "rows, k_chunk_size {} rows, heads_per_item {}. Reduce the pinned knobs; 0 = pick.",
        bytes,
        l1_budget_bytes,
        chunks.Sq_chunk_t * tt::constants::TILE_HEIGHT,
        chunks.Sk_chunk_t * tt::constants::TILE_HEIGHT,
        chunks.heads_per_item);
}

}  // namespace

void check_chunks(const SDPAForwardProgramConfig& config, const SDPAForwardShape& shape, uint64_t l1_budget_bytes) {
    const SDPAForwardChunks user = user_chunks(config, shape);
    // The pick only shrinks the unset knobs, down to one tile / one head, so the config fits at all iff it
    // fits with every unset knob at one. With all three pinned this is the final check.
    const SDPAForwardChunks floor{
        .Sq_chunk_t = std::max(user.Sq_chunk_t, 1U),
        .Sk_chunk_t = std::max(user.Sk_chunk_t, 1U),
        .heads_per_item = std::max(user.heads_per_item, 1U)};
    check_l1(shape, floor, l1_budget_bytes);
}

SDPAForwardChunks resolve_chunks(
    const SDPAForwardProgramConfig& config,
    const SDPAForwardShape& shape,
    uint64_t l1_budget_bytes,
    uint32_t num_available_cores) {
    const SDPAForwardChunks user = user_chunks(config, shape);
    if (user.Sq_chunk_t != 0U && user.Sk_chunk_t != 0U && user.heads_per_item != 0U) {
        check_l1(shape, user, l1_budget_bytes);
        return user;
    }

    // Shape rule for the unset knobs, from the chunk sweep on Blackhole (S=2048/4096, D=64/128, every mask
    // mode): four tile-rows per item and eight K/V tiles per step win or tie everywhere they fit; four K/V
    // tiles do better once the inner dim reaches 128 tiles-wide traffic, or with a mask tensor and a single
    // head per item (the step then reads mask tiles on top of K/V). With a mask tensor the item stacks up to
    // four heads of the K/V group and keeps four rows: the stacked heads share the step's mask tiles as they
    // share K/V, which halves or quarters the reader's traffic per head. Measured on p150b against the
    // one-head pick: TinyLlama (D=64, 8 heads per group) 1843 -> 1377 us at one row, four heads, eight K/V
    // tiles; Llama-3-8B (D=128, 4 heads per group) 3307 -> 2085 us at one row, four heads, four K/V tiles.
    // Without a mask tensor the stacking does not pay (no mask reads to share; the unmasked TinyLlama shape
    // ties at best), and the causal rows go out as light/heavy chunk pairs, where more rows per item only
    // pay off once the work is scheduled by cost rather than paired; so those keep one head per item.
    // The chunks shrink while they do not fit L1 or would leave cores idle: causal work goes out as
    // light/heavy chunk pairs once there is a pair per core (main's rule), so on a causal shape that can
    // pair (an even tile count, which main always paired) a pair per core is the floor (main's one-row
    // chunks on every core), an item per core otherwise. An odd chunk count has no pairs, so it shrinks
    // too: three four-row chunks of a twelve-tile sequence would go out contiguously and unbalanced where
    // main paired. The picked rows shrink before the picked stacking: the stacking is the reuse.
    //
    // The units >= cores rule is main's, not a measured optimum, and it misses K/V reuse at the tensor-
    // parallel shapes: 8 query heads at S=2048 on 130 cores give 128 two-row pairs, so the pick drops to
    // one-row chunks although two-row pairs on 128 cores do the same per-core compute with half the K/V
    // reads; and at 110 cores and S=4096 it keeps four-row chunks with 128 pairs, so 18 cores carry two.
    // The cost-based scheduler (https://github.com/tenstorrent/tt-metal/pull/62646) replaces this rule.
    constexpr uint32_t kDefaultRows = 4U;
    constexpr uint32_t kMaxPickedHeads = 4U;
    const bool has_mask_tensor = shape.mask_type == AttentionMaskType::Arbitrary;
    SDPAForwardChunks chunks = user;
    if (chunks.heads_per_item == 0U) {
        // The largest of 4, 2, 1 that divides the K/V group.
        const uint32_t heads_per_group = shape.q_heads / shape.kv_heads;
        chunks.heads_per_item = has_mask_tensor ? kMaxPickedHeads : 1U;
        while (heads_per_group % chunks.heads_per_item != 0U) {
            chunks.heads_per_item /= 2U;
        }
    }
    if (chunks.Sq_chunk_t == 0U) {
        chunks.Sq_chunk_t = std::max(kDefaultRows / chunks.heads_per_item, 1U);
        while (chunks.Sq_chunk_t > 1U && shape.St % chunks.Sq_chunk_t != 0U) {
            chunks.Sq_chunk_t /= 2U;
        }
    }
    // Shrink the picked (not the pinned) knobs while cores would idle: the rows first, then the stacking.
    const bool can_pair = shape.mask_type == AttentionMaskType::Causal && shape.St % 2U == 0U;
    const auto units_for_balance = [&]() {
        return can_pair ? num_causal_pairs(shape, chunks) : num_work_items(shape, chunks);
    };
    while (units_for_balance() < num_available_cores) {
        if (user.Sq_chunk_t == 0U && chunks.Sq_chunk_t > 1U) {
            chunks.Sq_chunk_t /= 2U;
        } else if (user.heads_per_item == 0U && chunks.heads_per_item > 1U) {
            chunks.heads_per_item /= 2U;
        } else {
            break;
        }
    }
    if (chunks.Sk_chunk_t == 0U) {
        const bool single_head_with_mask = has_mask_tensor && chunks.heads_per_item == 1U;
        chunks.Sk_chunk_t = (shape.qWt >= 4U || single_head_with_mask) ? 4U : 8U;
        // Only the K/V loop walks the key sequence in steps (causal already needs equal lengths), so the
        // step divides the key length alone.
        while (chunks.Sk_chunk_t > 1U && shape.Kt % chunks.Sk_chunk_t != 0U) {
            chunks.Sk_chunk_t /= 2U;
        }
    }
    // Shrink the picked (not the pinned) knobs until the circular buffers fit: the K/V step first, then the
    // rows, then the stacking, so the floor is every unset knob at one, as check_chunks assumes.
    while (l1_bytes(cb_tiles(shape, chunks)) > l1_budget_bytes) {
        if (user.Sk_chunk_t == 0U && chunks.Sk_chunk_t > 1U) {
            chunks.Sk_chunk_t /= 2U;
        } else if (user.Sq_chunk_t == 0U && chunks.Sq_chunk_t > 1U) {
            chunks.Sq_chunk_t /= 2U;
        } else if (user.heads_per_item == 0U && chunks.heads_per_item > 1U) {
            chunks.heads_per_item /= 2U;
        } else {
            break;
        }
    }
    check_l1(shape, chunks, l1_budget_bytes);
    return chunks;
}

}  // namespace ttml::metal::ops::sdpa_fw::device

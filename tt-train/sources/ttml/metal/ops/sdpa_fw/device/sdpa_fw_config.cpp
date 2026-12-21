// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_fw_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <tt-metalium/workload/legacy/kernel_types.hpp>

#include "metal/common/sdpa_item_math.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::sdpa_fw::device {

namespace {

constexpr uint32_t kIntermediateTiles = 1U;  // lse: one fp32 tile per row
// Tile sizes of the cost model's DRAM terms (the CB formats themselves come from cb_plan).
const uint32_t kBf16TileBytes = tt::tile_size(tt::DataFormat::Float16_b);
const uint32_t kFp32TileBytes = tt::tile_size(tt::DataFormat::Float32);

// Runtime args per core: the buffer addresses (the reader has the most), then the work list: num_units
// and three words per unit.
constexpr uint32_t kWorkListHeaderWords = 1U;

bool fits_runtime_args(const std::vector<CoreUnits>& per_core_units) {
    for (const auto& units : per_core_units) {
        if (kReaderAddressArgs + kWorkListHeaderWords + kWordsPerUnit * units.size() > tt::tt_metal::max_runtime_args) {
            return false;
        }
    }
    return true;
}

// The runs metal/common/sdpa_work_split.hpp hands out, as whole work units. The forward's fallbacks and
// its whole-item folding are that header's split_items_contiguous, split_items_paired and append_item on
// ItemRun; only the WorkUnit wrapping lives here.
CoreUnits whole_units_of(const ttml::metal::CoreItemRuns& runs) {
    CoreUnits units;
    units.reserve(runs.size());
    for (const ttml::metal::ItemRun& run : runs) {
        units.push_back(WorkUnit{.item = run.first_item, .role = UnitRole::Whole, .num_items = run.num_items});
    }
    return units;
}

std::vector<CoreUnits> whole_units_of(const std::vector<ttml::metal::CoreItemRuns>& per_core) {
    std::vector<CoreUnits> per_core_units;
    per_core_units.reserve(per_core.size());
    for (const ttml::metal::CoreItemRuns& runs : per_core) {
        per_core_units.push_back(whole_units_of(runs));
    }
    return per_core_units;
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

// ---- cost model -------------------------------------------------------------------------------------
// Microseconds on Blackhole p150b (110 cores), measured by knocking phases out of the kernel one at a
// time (q=128, k=256, D=64 and D=128, S=2048). The reader's DRAM time and the compute passes did not
// overlap in those measurements, so the per-step cost is their sum, although K and V are double-buffered
// and could; the merge and K/V-loop passes have changed since the constants were taken.
// The model is only ever used to compare candidates against each other, so a uniform error is harmless
// and drift is what matters. sdpa_fw_benchmark prints predicted_us and pred/meas beside the measured
// time of every row, which is where to see both the drift and whether the DRAM and compute terms should
// be a max rather than a sum.
constexpr double kExpUsPerScoreTile = 0.16;    // scaled exp, fp32
constexpr double kMaxUsPerScoreTile = 0.066;   // row-max reduce
constexpr double kPassUsPerScoreTile = 0.14;   // pack/unpack traffic of the score block
constexpr double kQkUsPerTileMatmul = 0.03;    // HiFi4 fp32-dest tile matmul
constexpr double kPvUsPerTileMatmul = 0.035;   // incl. the rescale of the accumulator
constexpr double kStatUsPerRow = 0.3;          // alpha + sum fold passes
constexpr double kStepFixedUs = 3.0;           // per-step inits, CB handshakes, reconfigs
constexpr double kFinalizeUsPerRow = 0.5;      // row reduce, lse, recip
constexpr double kFinalizeUsPerOutTile = 0.1;  // normalize (and gate)
constexpr double kSendUsPerPartialTile = 0.2;  // copy + pack of one partial tile
constexpr double kMergeUsPerRow = 1.5;         // max, alphas, sum passes per row per partial
constexpr double kMergeUsPerOutTile = 0.6;     // output tile pass per partial
constexpr uint32_t kMinStepsPerPiece = 2U;
constexpr double kDramGBps = 420.0;     // aggregate, all cores reading
constexpr double kCoreDramGBps = 25.0;  // one core's share can not exceed its NoC link

double dram_us(uint64_t bytes, uint32_t num_cores) {
    const double per_core_gbps = std::min(kDramGBps / num_cores, kCoreDramGBps);
    return static_cast<double>(bytes) / (per_core_gbps * 1e3);  // GB/s = 1e3 bytes/us
}

double step_us(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores) {
    const double rows = chunks.rows();
    const double score_tiles = rows * chunks.Sk_chunk_t;
    const double compute = score_tiles * (kExpUsPerScoreTile + kMaxUsPerScoreTile + kPassUsPerScoreTile) +
                           score_tiles * shape.qWt * kQkUsPerTileMatmul + score_tiles * shape.vWt * kPvUsPerTileMatmul +
                           rows * kStatUsPerRow + kStepFixedUs;
    uint64_t bytes = static_cast<uint64_t>(chunks.Sk_chunk_t) * (shape.qWt + shape.vWt) * kBf16TileBytes;
    if (shape.mask_type == AttentionMaskType::Arbitrary) {
        bytes += static_cast<uint64_t>(chunks.Sq_chunk_t) * chunks.Sk_chunk_t * kBf16TileBytes;
    }
    return compute + dram_us(bytes, num_cores);
}

double item_fixed_us(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores) {
    const double rows = chunks.rows();
    uint64_t bytes = static_cast<uint64_t>(chunks.rows()) * (shape.qWt + shape.vWt) * kBf16TileBytes;  // Q in, out
    if (shape.has_gate) {
        bytes += static_cast<uint64_t>(chunks.rows()) * shape.vWt * kBf16TileBytes;
    }
    if (shape.return_intermediates) {
        bytes += static_cast<uint64_t>(chunks.rows()) * kFp32TileBytes;
    }
    return rows * (kFinalizeUsPerRow + shape.vWt * kFinalizeUsPerOutTile) + dram_us(bytes, num_cores);
}

}  // namespace

SDPAForwardCbTiles cb_tiles(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, bool with_partials) {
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
        // The partials stream through a fixed window of whole NoC batches; the merge keeps a whole item's
        // rescale factors live, so alpha holds one tile per row (the program factory checks both).
        .partial = with_partials ? sdpa_items::kPartialCbRows * partial_tiles_per_row(shape) : 0U,
        .alpha = with_partials ? rows : 0U};
}

std::array<SDPAForwardCb, kNumSDPAForwardCbs> cb_plan(const SDPAForwardCbTiles& t) {
    // The inputs, the constant tiles, the max and the output are bf16 like the tensors; the scores, the
    // running sums, the rescale factor, the P @ V accumulator, the lse and the split units' partials are
    // fp32. The max can stay bf16 although the scores are fp32: P, alpha and the lse all use the same
    // rounded max, so its rounding cancels in O / sum and in the lse.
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
        {kOutputCbIndex, bf16, t.output},
        {kGateCbIndex, bf16, t.gate},
        {kPartialInCbIndex, fp32, t.partial},
        {kPartialOutCbIndex, fp32, t.partial},
        {kPartialAlphaCbIndex, fp32, t.alpha},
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

SDPAForwardShape shape_of(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    const ttnn::Tensor& value,
    AttentionMaskType mask_type,
    bool has_gate,
    bool return_intermediates) {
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
        .return_intermediates = return_intermediates};
}

uint32_t num_kv_steps(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t item) {
    const uint32_t q_num_chunks = shape.St / chunks.Sq_chunk_t;
    return sdpa_items::num_kv_steps_of_chunk(
        shape.mask_type == AttentionMaskType::Causal,
        shape.Kt,
        chunks.Sq_chunk_t,
        chunks.Sk_chunk_t,
        sdpa_items::first_row_tile_of(item, q_num_chunks, chunks.Sq_chunk_t));
}

void append_unit_words(
    std::vector<uint32_t>& words, const WorkUnit& unit, uint32_t merger_noc_x, uint32_t merger_noc_y) {
    using namespace sdpa_items;
    TT_FATAL(
        unit.item <= unit_field_max(kUnitItemBits) && unit.num_partials <= unit_field_max(kUnitPartialsBits) &&
            unit.sem_idx < kMaxMergersPerCore && unit.step_end <= unit_field_max(kUnitStepBits) &&
            unit.slot <= unit_field_max(kUnitSlotBits) && merger_noc_x <= unit_field_max(kUnitNocBits) &&
            merger_noc_y <= unit_field_max(kUnitNocBits),
        "work unit does not fit its words");
    const UnitWords w = encode_unit(WorkUnitFields{
        .item = unit.item,
        .role = static_cast<uint32_t>(unit.role),
        .num_items = unit.num_items,
        .step_begin = unit.step_begin,
        .step_end = unit.step_end,
        .num_partials = unit.num_partials,
        .sem_idx = unit.sem_idx,
        .slot = unit.slot,
        .merger_x = merger_noc_x,
        .merger_y = merger_noc_y});
    words.push_back(w.w0);
    words.push_back(w.w1);
    words.push_back(w.w2);
}

uint32_t partial_tiles_per_row(const SDPAForwardShape& shape) {
    return sdpa_items::partial_row_tiles(shape.vWt);
}

uint32_t effective_max_pieces(const SDPAForwardProgramConfig& config) {
    if (config.causal_pairs) {
        return 1U;
    }
    return config.max_pieces == 0U ? kDefaultMaxPieces : config.max_pieces;
}

uint32_t effective_num_cores(const SDPAForwardProgramConfig& config, uint32_t grid_cores) {
    return config.num_cores == 0U ? grid_cores : std::min(config.num_cores, grid_cores);
}

namespace {

double send_us(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores) {
    const uint64_t tiles = static_cast<uint64_t>(chunks.rows()) * partial_tiles_per_row(shape);
    return tiles * kSendUsPerPartialTile + dram_us(tiles * kFp32TileBytes, num_cores);
}

double merge_us(const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores) {
    const double rows = chunks.rows();
    const uint64_t tiles = static_cast<uint64_t>(chunks.rows()) * partial_tiles_per_row(shape);
    return rows * (kMergeUsPerRow + shape.vWt * kMergeUsPerOutTile) + dram_us(tiles * kFp32TileBytes, num_cores);
}

double unit_us(
    const SDPAForwardShape& shape,
    const SDPAForwardChunks& chunks,
    const WorkUnit& unit,
    double step,
    double fixed,
    uint32_t num_cores) {
    switch (unit.role) {
        case UnitRole::Whole: {
            double us = 0.0;
            for (uint32_t item = unit.item; item < unit.item + unit.num_items; ++item) {
                us += fixed + step * num_kv_steps(shape, chunks, item);
            }
            return us;
        }
        case UnitRole::Sender:
            return fixed + step * (unit.step_end - unit.step_begin) + send_us(shape, chunks, num_cores);
        case UnitRole::Merger:
            return fixed + step * (unit.step_end - unit.step_begin) +
                   unit.num_partials * merge_us(shape, chunks, num_cores);
    }
    return 0.0;
}

struct Piece {
    WorkUnit unit;
    double cost;
    uint32_t core = 0;
};

// Longest first with pieces: see make_schedule. Returns an empty schedule when it does not fit the args.
SDPAForwardSchedule schedule_pieces(
    const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores, uint32_t max_pieces) {
    const uint32_t total_items = num_work_items(shape, chunks);
    const double step = step_us(shape, chunks, num_cores);
    const double fixed = item_fixed_us(shape, chunks, num_cores);

    double total = 0.0;
    for (uint32_t item = 0; item < total_items; ++item) {
        total += fixed + step * num_kv_steps(shape, chunks, item);
    }
    // An item is cut when it is heavier than the fair share by a margin: equal items on as many cores sum
    // to a fair share one rounding away from an item's cost, and a tie must not cut every item in two.
    const double fair = total / num_cores;
    const double cut_above = fair * (1.0 + 1e-6);

    // Cut the heavy items. Pieces of one item are consecutive in `pieces`, the merger last.
    std::vector<Piece> pieces;
    struct Cut {
        uint32_t first_piece;
        uint32_t n;
    };
    std::vector<Cut> cuts;
    const uint32_t q_num_chunks = shape.St / chunks.Sq_chunk_t;
    for (uint32_t item = 0; item < total_items; ++item) {
        const uint32_t steps = num_kv_steps(shape, chunks, item);
        const double cost = fixed + step * steps;
        // The merger always owns the band the diagonal crosses, so a sender's steps are unmasked on every
        // row of the item and a piece never sees a row that is masked end to end. ring_joint's K split
        // keeps the same rule (ring_joint_ksplit.hpp: "the last split always owns the final chunk, which
        // holds the diagonal"); here the band is wider than one step whenever Sq_chunk_t > Sk_chunk_t, so
        // it is the item's first row tile, not its last, that bounds what the senders may take. Steps
        // [0, below_band) are below every row's diagonal.
        const uint32_t below_band =
            sdpa_items::first_row_tile_of(item, q_num_chunks, chunks.Sq_chunk_t) / chunks.Sk_chunk_t;
        uint32_t n = 1U;
        if (max_pieces > 1U && cost > cut_above && steps >= 2U * kMinStepsPerPiece) {
            n = std::min(
                {static_cast<uint32_t>(std::ceil(cost / fair)),
                 max_pieces,
                 steps / kMinStepsPerPiece,
                 below_band / kMinStepsPerPiece + 1U});
        }
        // Equal pieces would put the merger's at steps - steps / n; it starts at the band instead when the
        // band begins earlier. At every default pick the band is the last step or two of a long item, so
        // the equal split already lies inside it and nothing moves; a pinned Sq_chunk_t above 2 * Sk_chunk_t
        // is what gives the merger more than its share, or stops the cut. An item that holds tile row 0 is
        // never cut: below_band is 0 there, so there is nothing a sender may own.
        const uint32_t merger_begin = n > 1U ? std::min(steps - steps / n, below_band) : 0U;
        const uint32_t senders = n > 1U ? std::min(n - 1U, merger_begin / kMinStepsPerPiece) : 0U;
        if (senders == 0U) {
            pieces.push_back({WorkUnit{.item = item, .role = UnitRole::Whole, .num_items = 1U}, cost});
            continue;
        }
        n = senders + 1U;
        cuts.push_back({static_cast<uint32_t>(pieces.size()), n});
        const uint32_t base = merger_begin / senders;
        const uint32_t extra = merger_begin % senders;  // the senders take the leftover steps
        uint32_t begin = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const bool is_merger = k + 1U == n;
            const uint32_t end = is_merger ? steps : begin + base + (k < extra ? 1U : 0U);
            WorkUnit unit{.item = item, .step_begin = begin, .step_end = end};
            unit.role = is_merger ? UnitRole::Merger : UnitRole::Sender;
            unit.num_partials = is_merger ? n - 1U : 0U;
            pieces.push_back({unit, unit_us(shape, chunks, unit, step, fixed, num_cores)});
            begin = end;
        }
    }

    // Longest first, in two passes. Senders and whole items go to the least loaded core. Then each merger
    // goes where it ends earliest given its own steps, when its senders' partials are ready and the core's
    // load, at most kMaxMergersPerCore per core (one semaphore each). The kernels run a core's senders
    // first, in this assignment order, which is what fixes when each partial is ready; then the whole items;
    // then the mergers, in their assignment order. So the placement sees the loads the kernels will see.
    const double merge = merge_us(shape, chunks, num_cores);
    std::vector<uint32_t> order(pieces.size());
    std::iota(order.begin(), order.end(), 0U);
    auto sort_cost = [&](uint32_t p) {
        const Piece& piece = pieces[p];
        return piece.unit.role == UnitRole::Merger ? piece.cost - piece.unit.num_partials * merge : piece.cost;
    };
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return sort_cost(a) > sort_cost(b); });
    std::vector<double> loads(num_cores, 0.0);
    std::vector<double> sender_load(num_cores, 0.0);  // the senders' part of the load, they run first
    std::vector<double> finish(pieces.size(), 0.0);   // senders: when the partial is in scratch
    std::vector<uint32_t> seq(pieces.size(), 0U);     // assignment order, the kernels' order within a role
    uint32_t next_seq = 0U;
    for (const uint32_t p : order) {
        Piece& piece = pieces[p];
        if (piece.unit.role == UnitRole::Merger) {
            continue;
        }
        const uint32_t best = static_cast<uint32_t>(std::min_element(loads.begin(), loads.end()) - loads.begin());
        piece.core = best;
        seq[p] = next_seq++;
        loads[best] += piece.cost;
        if (piece.unit.role == UnitRole::Sender) {
            sender_load[best] += piece.cost;
            finish[p] = sender_load[best];
        }
    }
    std::vector<uint32_t> mergers(num_cores, 0U);
    std::vector<uint32_t> cut_of_piece(pieces.size(), 0U);
    for (uint32_t c = 0; c < cuts.size(); ++c) {
        for (uint32_t k = 0; k < cuts[c].n; ++k) {
            cut_of_piece[cuts[c].first_piece + k] = c;
        }
    }
    for (const uint32_t p : order) {
        Piece& piece = pieces[p];
        if (piece.unit.role != UnitRole::Merger) {
            continue;
        }
        const Cut& cut = cuts[cut_of_piece[p]];
        double ready = 0.0;
        for (uint32_t k = 0; k + 1U < cut.n; ++k) {
            ready = std::max(ready, finish[cut.first_piece + k]);
        }
        const double own = sort_cost(p);
        uint32_t best = num_cores;
        double best_end = 0.0;
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (mergers[core] >= kMaxMergersPerCore) {
                continue;
            }
            const double end = std::max(loads[core] + own, ready) + piece.unit.num_partials * merge;
            if (best == num_cores || end < best_end) {
                best = core;
                best_end = end;
            }
        }
        TT_FATAL(best < num_cores, "sdpa schedule: no core can take another merger");
        piece.core = best;
        seq[p] = next_seq++;
        loads[best] = best_end;
        ++mergers[best];
    }

    // Scratch slots (consecutive per item) and semaphores (per merger on its core).
    SDPAForwardSchedule schedule;
    std::vector<uint32_t> sem_on_core(num_cores, 0U);
    for (const Cut& cut : cuts) {
        Piece& merger = pieces[cut.first_piece + cut.n - 1U];
        merger.unit.slot = schedule.num_slots;
        merger.unit.sem_idx = sem_on_core[merger.core]++;
        for (uint32_t k = 0; k + 1U < cut.n; ++k) {
            Piece& sender = pieces[cut.first_piece + k];
            sender.unit.slot = schedule.num_slots + k;
            sender.unit.sem_idx = merger.unit.sem_idx;
            sender.unit.merger_core = merger.core;
        }
        schedule.num_slots += cut.n - 1U;
    }

    // Per core: senders in assignment order, then whole items folded into runs, then mergers in
    // assignment order.
    schedule.per_core.assign(num_cores, {});
    std::vector<std::vector<uint32_t>> senders(num_cores);
    std::vector<std::vector<uint32_t>> whole_items(num_cores);
    std::vector<std::vector<uint32_t>> merger_pieces(num_cores);
    for (uint32_t p = 0; p < pieces.size(); ++p) {
        const Piece& piece = pieces[p];
        switch (piece.unit.role) {
            case UnitRole::Sender: senders[piece.core].push_back(p); break;
            case UnitRole::Whole: whole_items[piece.core].push_back(piece.unit.item); break;
            case UnitRole::Merger: merger_pieces[piece.core].push_back(p); break;
        }
    }
    auto by_seq = [&](uint32_t a, uint32_t b) { return seq[a] < seq[b]; };
    for (uint32_t core = 0; core < num_cores; ++core) {
        std::sort(senders[core].begin(), senders[core].end(), by_seq);
        for (const uint32_t p : senders[core]) {
            schedule.per_core[core].push_back(pieces[p].unit);
        }
        std::sort(whole_items[core].begin(), whole_items[core].end());
        ttml::metal::CoreItemRuns runs;
        for (const uint32_t item : whole_items[core]) {
            ttml::metal::append_item(runs, item);
        }
        for (const WorkUnit& unit : whole_units_of(runs)) {
            schedule.per_core[core].push_back(unit);
        }
        std::sort(merger_pieces[core].begin(), merger_pieces[core].end(), by_seq);
        for (const uint32_t p : merger_pieces[core]) {
            schedule.per_core[core].push_back(pieces[p].unit);
        }
    }
    if (!fits_runtime_args(schedule.per_core)) {
        return {};
    }
    schedule.predicted_us = *std::max_element(loads.begin(), loads.end());
    return schedule;
}

// The busiest core's units summed: the makespan of a schedule without mergers.
double makespan_us(
    const SDPAForwardShape& shape,
    const SDPAForwardChunks& chunks,
    const std::vector<CoreUnits>& per_core,
    uint32_t num_cores) {
    const double step = step_us(shape, chunks, num_cores);
    const double fixed = item_fixed_us(shape, chunks, num_cores);
    double makespan = 0.0;
    for (const CoreUnits& units : per_core) {
        double load = 0.0;
        for (const WorkUnit& unit : units) {
            load += unit_us(shape, chunks, unit, step, fixed, num_cores);
        }
        makespan = std::max(makespan, load);
    }
    return makespan;
}

// Heavy/light chunk pairs (main's causal placement) when the chunk count is even and the pairs cover the
// cores and fit the runtime args; empty otherwise.
std::vector<CoreUnits> paired_units(
    const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint32_t num_cores) {
    const uint32_t q_num_chunks = shape.St / chunks.Sq_chunk_t;
    const uint32_t num_stacks = shape.batch * shape.q_heads / chunks.heads_per_item;
    if (q_num_chunks % 2U != 0U || num_stacks * (q_num_chunks / 2U) < num_cores) {
        return {};
    }
    std::vector<CoreUnits> per_core =
        whole_units_of(ttml::metal::split_items_paired(num_stacks, q_num_chunks, num_cores));
    if (!fits_runtime_args(per_core)) {
        per_core.clear();
    }
    return per_core;
}

// From this head width on, an uncut causal schedule keeps main's heavy/light pairs instead of going longest
// first. The model ranks the two placements right up to D = 128 but not at D = 256, where it under-rates
// longest first (pred/meas 0.93 to 0.98 against 1.25 to 1.38 at D <= 128). p150b, 110 cores, warmup 3 and
// 20 launches, longest first against pairs at the same chunking (us):
//   D = 256: qwen3_8_tp4_s8192 6562.5 / 6098.4 (+7.6%), gemma7b_h16_s8k 17598.4 / 17512.7 (+0.5%),
//            qwen38_h6kv1_s16k 26121.6 / 26561.3 (-1.7%)
//   D <= 128: longest first 1.6% (llama3_8b_s16k) to 43% (gpt2s_h12_s2k) faster on every shape where
//            the two placements differ
// So at D = 256 the uncut program is main's, never slower than it; a cut schedule still has to beat it.
constexpr uint32_t kPairsFromQkTiles = 8U;

}  // namespace

SDPAForwardSchedule make_schedule(
    const SDPAForwardShape& shape,
    const SDPAForwardChunks& chunks,
    uint32_t num_cores,
    uint32_t max_pieces,
    bool causal_pairs) {
    const uint32_t total_items = num_work_items(shape, chunks);
    TT_FATAL(num_cores > 0, "make_schedule: num_cores must be > 0");
    TT_FATAL(!causal_pairs || max_pieces == 1U, "make_schedule: causal_pairs never cuts, max_pieces must be 1");
    SDPAForwardSchedule schedule;
    if (shape.mask_type == AttentionMaskType::Causal && !causal_pairs) {
        // The cut schedule is kept only when the model rates it faster than the items uncut: the cut test
        // alone (an item heavier than the fair share) says nothing about where the mergers land. Both are
        // modelled on the same core count, which is how the model's DRAM share was calibrated; uncut items
        // can not keep more cores busy than there are items, and the idle cores are dropped below.
        const uint32_t uncut_cores = max_pieces > 1U ? num_cores : std::min(num_cores, total_items);
        schedule = schedule_pieces(shape, chunks, uncut_cores, 1U);
        if (shape.qWt >= kPairsFromQkTiles) {
            std::vector<CoreUnits> pairs = paired_units(shape, chunks, num_cores);
            if (!pairs.empty()) {
                const double pairs_us = makespan_us(shape, chunks, pairs, num_cores);
                schedule = SDPAForwardSchedule{.per_core = std::move(pairs), .predicted_us = pairs_us};
            }
        }
        if (max_pieces > 1U) {
            SDPAForwardSchedule cut = schedule_pieces(shape, chunks, num_cores, max_pieces);
            // A cut run that finds nothing to cut is longest first again; it must not displace the pairs.
            if (!cut.per_core.empty() && cut.num_slots > 0U &&
                (schedule.per_core.empty() || cut.predicted_us < schedule.predicted_us)) {
                schedule = std::move(cut);
            }
        }
    }
    if (schedule.per_core.empty() && shape.mask_type == AttentionMaskType::Causal) {
        // Longest-first scatters a stack's items over the cores, so its lists outgrow the runtime args at
        // about 112 items per core. Heavy/light pairs balance nearly as well and fold into a few runs.
        schedule.per_core = paired_units(shape, chunks, num_cores);
    }
    if (schedule.per_core.empty()) {
        schedule.per_core =
            whole_units_of(ttml::metal::split_items_contiguous(total_items, std::min(num_cores, total_items)));
    }
    // Longest first fills the cores from the first, so the cores without work are the last ones. The
    // prediction stays the one made on num_cores (the model's DRAM share is per core count), so the pick
    // compares its candidates on one count; only the fallbacks, which schedule_pieces did not rate, are
    // rated here.
    while (!schedule.per_core.empty() && schedule.per_core.back().empty()) {
        schedule.per_core.pop_back();
    }
    if (schedule.predicted_us == 0.0) {
        schedule.predicted_us = makespan_us(shape, chunks, schedule.per_core, num_cores);
    }
    return schedule;
}

SDPAForwardSchedule schedule_for(
    const SDPAForwardProgramConfig& config,
    const SDPAForwardShape& shape,
    const SDPAForwardChunks& chunks,
    uint32_t grid_cores) {
    // All of the config's cores, even when the items (or their pieces) can not fill them: the idle trailing
    // cores are dropped by make_schedule, and rating every chunking on one core count is what lets the pick
    // compare them. Capping at items * max_pieces rated a one-row chunking of 16 items on 64 cores against a
    // two-row one on 32, giving the two-row items twice the DRAM share, and the pick took them: 21 to 33%
    // slower on device for a single head at S <= 1024.
    return make_schedule(
        shape,
        chunks,
        effective_num_cores(config, grid_cores),
        chunks.allow_split ? effective_max_pieces(config) : 1U,
        config.causal_pairs);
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

// The smallest chunking the pick can reach from the user's knobs: every unset chunk size at one tile.
SDPAForwardChunks floor_chunks(const SDPAForwardChunks& user) {
    return SDPAForwardChunks{
        .Sq_chunk_t = std::max(user.Sq_chunk_t, 1U),
        .Sk_chunk_t = std::max(user.Sk_chunk_t, 1U),
        .heads_per_item = std::max(user.heads_per_item, 1U)};
}

void check_l1(
    const SDPAForwardShape& shape, const SDPAForwardChunks& chunks, uint64_t l1_budget_bytes, bool with_partials) {
    const uint64_t bytes = l1_bytes(cb_tiles(shape, chunks, with_partials));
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

// Split units (and their CBs) only exist for causal masks with max_pieces > 1.
bool may_split(const SDPAForwardProgramConfig& config, const SDPAForwardShape& shape) {
    return shape.mask_type == AttentionMaskType::Causal && effective_max_pieces(config) > 1U;
}

void check_chunks(
    const SDPAForwardProgramConfig& config,
    const SDPAForwardShape& shape,
    uint64_t l1_budget_bytes,
    uint32_t grid_cores) {
    TT_FATAL(config.max_pieces <= kMaxPieces, "max_pieces ({}) must be at most {}", config.max_pieces, kMaxPieces);
    TT_FATAL(
        !config.causal_pairs || config.max_pieces <= 1U,
        "causal_pairs never cuts the items: max_pieces ({}) must be 0 or 1",
        config.max_pieces);
    TT_FATAL(
        config.num_cores <= grid_cores,
        "num_cores ({}) must be at most the compute grid ({})",
        config.num_cores,
        grid_cores);
    // Items are numbered in a 20-bit field of the work list; one tile-row of one head is the most items.
    const uint64_t max_items = static_cast<uint64_t>(shape.batch) * shape.q_heads * shape.St;
    TT_FATAL(
        max_items <= sdpa_items::unit_field_max(sdpa_items::kUnitItemBits) + 1ULL,
        "batch * heads * sequence tile-rows ({}) exceeds the work list's item range",
        max_items);
    // The pick only shrinks the unset chunk sizes, down to one tile, so the config fits at all iff it fits
    // with every unset chunk size at one tile (heads_per_item 0 = 1). The split units' CBs are not reserved
    // here: resolve_chunks gives up the cuts when they do not fit beside the floor chunks (allow_split).
    check_l1(shape, floor_chunks(user_chunks(config, shape)), l1_budget_bytes, /* with_partials */ false);
}

SDPAForwardPlan resolve_plan(
    const SDPAForwardProgramConfig& config,
    const SDPAForwardShape& shape,
    uint64_t l1_budget_bytes,
    uint32_t grid_cores) {
    check_chunks(config, shape, l1_budget_bytes, grid_cores);
    const uint32_t num_available_cores = effective_num_cores(config, grid_cores);
    SDPAForwardChunks user = user_chunks(config, shape);
    // The partials' CBs are created only when the schedule cuts, so they count against the budget only
    // then: a pinned-free causal run that cuts nothing keeps the full L1 for its chunks (at D=256 with the
    // gate, and from D=384, reserving them would halve a chunk). When they do not fit even beside the floor
    // chunks (D >= 704 at d_v = d_qk with nothing pinned), the schedule never cuts instead of the shape
    // being refused; validate checks the floor without them for the same reason.
    const bool may_cut = may_split(config, shape);
    user.allow_split = l1_bytes(cb_tiles(shape, floor_chunks(user), /* with_partials */ true)) <= l1_budget_bytes;
    // One make_schedule per distinct chunking. The pick rates a candidate, asks the same candidate whether
    // it cuts (for the L1 filter) and the L1 shrink asks again, and the factory wants the schedule of the
    // chunking that wins; building each from scratch cost nine make_schedule calls on a miss, tens of
    // milliseconds at 32 heads and S=16k.
    std::map<std::array<uint32_t, 4>, SDPAForwardSchedule> rated;
    const auto schedule_of = [&](const SDPAForwardChunks& candidate) -> const SDPAForwardSchedule& {
        const std::array<uint32_t, 4> key{
            candidate.Sq_chunk_t,
            candidate.Sk_chunk_t,
            candidate.heads_per_item,
            static_cast<uint32_t>(candidate.allow_split)};
        const auto it = rated.find(key);
        if (it != rated.end()) {
            return it->second;
        }
        return rated.emplace(key, schedule_for(config, shape, candidate, grid_cores)).first->second;
    };
    if (user.Sq_chunk_t != 0U && user.Sk_chunk_t != 0U && user.heads_per_item != 0U) {
        return SDPAForwardPlan{user, schedule_of(user)};
    }
    const auto cuts = [&](const SDPAForwardChunks& candidate) {
        return may_cut && candidate.allow_split && schedule_of(candidate).num_slots > 0U;
    };

    // Shape rule for the unset knobs, from the chunk sweep on Blackhole (S=2048/4096, D=64/128, every mask
    // mode): four tile-rows per item and eight K/V tiles per step win or tie everywhere they fit; four K/V
    // tiles do better once the inner dim reaches 128 tiles-wide traffic, or with a mask tensor and a single
    // head per item (the step then reads mask tiles on top of K/V). With a mask tensor the item stacks up to
    // four heads of the K/V group and keeps four rows: the stacked heads share the step's mask tiles as they
    // share K/V, which halves or quarters the reader's traffic per head. Measured on p150b against the
    // one-head pick: TinyLlama (D=64, 8 heads per group) 1843 -> 1377 us at one row, four heads, eight K/V
    // tiles; Llama-3-8B (D=128, 4 heads per group) 3307 -> 2085 us at one row, four heads, four K/V tiles.
    // Without a mask tensor the stacking does not pay (no mask reads to share; the unmasked TinyLlama shape
    // ties at best), so those keep one head per item. The chunks shrink while they do not fit L1 or would
    // leave cores idle, the picked rows before the picked stacking (the stacking is the reuse); when the
    // schedule may cut items, fewer and heavier items can keep the cores busy as pieces, so the query chunk
    // is the one of four, two or one rows whose schedule the cost model rates fastest (8 heads at S=2048 on
    // 130 cores: 128 four-row items cut beat 256 two-row items uncut).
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
    if (!may_cut) {
        // Shrink the picked (not the pinned) knobs while cores would idle: the rows first, then the stacking.
        while (num_work_items(shape, chunks) < num_available_cores) {
            if (user.Sq_chunk_t == 0U && chunks.Sq_chunk_t > 1U) {
                chunks.Sq_chunk_t /= 2U;
            } else if (user.heads_per_item == 0U && chunks.heads_per_item > 1U) {
                chunks.heads_per_item /= 2U;
            } else {
                break;
            }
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
    if (user.Sq_chunk_t == 0U && may_cut) {
        // Each candidate is rated by the schedule the factory would build for it (schedule_for), so the
        // pick, the L1 filter above and the program agree on whether it cuts. The model over-predicts a
        // cut schedule against an uncut one by about a tenth (p150b calibration), so a smaller chunk,
        // whose schedule cuts less, must win by that much; the larger chunk also reads K/V fewer times,
        // which the model only approximates.
        //
        // At wide heads the factor is doing all the work, so it is measured there too. p150b, 110 cores,
        // warmup 3 and 20 launches, the default against the same shape at max_pieces = 1:
        //   B=1 Hq=6 Hkv=1 S=2048 D=256: cut 550.9 us (16.9 MiB), uncut 681.1 us (7.6 MiB) -- 24% faster
        //                                for 9.3 MiB, where the model rates them 750.9 and 742.2, 1.2% apart
        //   qwen3_8_tp4_s1024 (D=256):   cut 250.2 us (8.5 MiB), uncut 320.9 us (3.8 MiB) -- 28% faster
        //                                for 4.7 MiB, rated 303.0 and 351.3
        // So the cut is worth its scratch at this head width, and the ratings landing within 1% at S=2048
        // is the model's own cut over-prediction (pred/meas 1.36 cut against 1.09 uncut in the benchmark),
        // which is what this factor absorbs. Re-measure it if those two columns converge.
        constexpr double kSmallerChunkMustWinBy = 0.9;
        SDPAForwardChunks best = chunks;
        double best_us = std::numeric_limits<double>::infinity();
        for (uint32_t Sq_chunk_t = chunks.Sq_chunk_t; Sq_chunk_t >= 1U; Sq_chunk_t /= 2U) {
            if (shape.St % Sq_chunk_t != 0U) {
                continue;
            }
            // The L1 shrink below halves the picked K/V step before the rows, so a row count that does not
            // fit at the step picked above can still fit at a smaller one. Shrink the candidate's step here
            // too, or a wide head is rejected at every row count but the smallest and loses its rows: at
            // D=512 that left the default rated 1.2 to 1.7x slower than the same shape at max_pieces = 1.
            // Each candidate starts from the picked step again, since a smaller one only costs L1.
            SDPAForwardChunks candidate = chunks;
            candidate.Sq_chunk_t = Sq_chunk_t;
            while (l1_bytes(cb_tiles(shape, candidate, cuts(candidate))) > l1_budget_bytes &&
                   user.Sk_chunk_t == 0U && candidate.Sk_chunk_t > 1U) {
                candidate.Sk_chunk_t /= 2U;
            }
            if (l1_bytes(cb_tiles(shape, candidate, cuts(candidate))) > l1_budget_bytes) {
                continue;  // not even at one K/V tile per step
            }
            const double us = schedule_of(candidate).predicted_us;
            if (us < best_us * kSmallerChunkMustWinBy) {
                best = candidate;
                best_us = us;
            }
        }
        chunks = best;
    }
    // Shrink the picked (not the pinned) knobs until the circular buffers fit: the K/V step first, then the
    // rows, then the stacking, so the floor is every unset knob at one, as check_chunks assumes.
    while (l1_bytes(cb_tiles(shape, chunks, cuts(chunks))) > l1_budget_bytes) {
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
    check_l1(shape, chunks, l1_budget_bytes, cuts(chunks));
    return SDPAForwardPlan{chunks, schedule_of(chunks)};
}

SDPAForwardChunks resolve_chunks(
    const SDPAForwardProgramConfig& config,
    const SDPAForwardShape& shape,
    uint64_t l1_budget_bytes,
    uint32_t grid_cores) {
    return resolve_plan(config, shape, l1_budget_bytes, grid_cores).chunks;
}

}  // namespace ttml::metal::ops::sdpa_fw::device

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_streaming_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>

#include "ozaki_common.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

constexpr uint32_t kMaxDestColTiles = 8u;
constexpr uint32_t kMaxEpilogueDestColTiles = 4u;
constexpr uint32_t kQuantizeTmpPages = 4u;
constexpr uint32_t kMaxSplitK = 32u;
constexpr uint32_t kMinKTilesForSplitK = 32u;
constexpr uint32_t kMinKTilesPerSplit = 16u;
constexpr uint32_t kMinKBlockTilesForDualNocA = 8u;

constexpr uint64_t kMaxL1BudgetBytes = 1'260'000ULL;

constexpr std::array<uint32_t, 3> kWaveMultipliers = {2u, 3u, 4u};
constexpr std::array<uint32_t, 11> kTargetMBlockTiles = {32u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 2u, 1u};
constexpr std::array<uint32_t, 10> kCandidateKBlockTiles = {32u, 24u, 16u, 12u, 8u, 6u, 4u, 3u, 2u, 1u};

// Roofline cost-model constants for Blackhole (1.35 GHz clock, ~380 GB/s sustained DRAM).
constexpr double kClockGhz = 1.35;
constexpr double kSustainedDramBwGbPerSec = 380.0;
constexpr double kDualNocOverlapFactor = 0.65;
constexpr double kDualNocInputToWeightBytesRatio = 2.0;
constexpr double kMinTermWeight = 0.15;
constexpr double kMatmulCyclesPerColTile = 16.0;
constexpr double kMatmulFixedCyclesPerPair = 14.0;
constexpr double kSliceCyclesPerTile = 45.0;
constexpr double kInlineWeightSliceCyclesPerTile = 220.0;
constexpr double kKIterOverheadCycles = 60.0;
constexpr double kSplitKReduceBaseCyclesPerRow = 220.0;
constexpr double kSplitKReduceCyclesPerColTile = 32.0;
constexpr double kScoreTolerance = 1e-6;

struct StreamingGridPlan {
    bool feasible = false;
    uint32_t m_blocks = 1;
    uint32_t n_blocks = 1;
    uint32_t m_block_tiles = 1;
    uint32_t n_block_tiles = 1;
    uint32_t k_block_tiles = 1;
    uint32_t k_splits = 1;
    bool needs_k_accumulation = false;
    bool use_direct_l1_acc = false;
    bool use_dual_noc_a = false;
};

StreamingGridPlan plan_streaming_grid(
    uint32_t total_batches,
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t num_pairs,
    bool has_bias,
    bool bias_is_single_row,
    bool has_gelu,
    bool has_residual,
    bool inline_slice_b,
    uint32_t max_cores,
    uint64_t l1_budget_bytes) {
    const uint32_t fp32_tile_bytes = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile_bytes = tile_size(tt::DataFormat::Bfp8_b);
    const bool has_epilogue = has_bias || has_gelu || has_residual;

    StreamingGridPlan best{};
    double best_score = std::numeric_limits<double>::infinity();

    // Candidate n_blocks with n_block_tiles = ceil(n_tiles / n_blocks) in [1, kMaxDestColTiles].
    std::set<uint32_t> n_block_candidates;
    const uint32_t max_target_n_tiles = std::min(n_tiles, kMaxDestColTiles);
    for (uint32_t target_n_tiles = 1; target_n_tiles <= max_target_n_tiles; ++target_n_tiles) {
        n_block_candidates.insert(tt::div_up(n_tiles, target_n_tiles));
    }

    const uint32_t n_scan_limit = std::min(n_tiles, max_cores);
    for (uint32_t candidate_n_blocks = 1; candidate_n_blocks <= n_scan_limit; ++candidate_n_blocks) {
        if (tt::div_up(n_tiles, candidate_n_blocks) <= kMaxDestColTiles) {
            n_block_candidates.insert(candidate_n_blocks);
        }
    }

    for (uint32_t n_blocks : n_block_candidates) {
        const uint32_t n_block_tiles = tt::div_up(n_tiles, n_blocks);
        if (n_block_tiles > kMaxDestColTiles) {
            continue;
        }

        // Collect candidate m_blocks balancing 1-wave/multi-wave core fill against L1-resident m_block_tiles.
        std::set<uint32_t> m_block_candidates;
        const uint32_t batch_n_blocks = total_batches * n_blocks;
        const uint32_t max_m_blocks_per_wave = std::max(1u, max_cores / batch_n_blocks);
        m_block_candidates.insert(1u);
        m_block_candidates.insert(std::min(m_tiles, max_m_blocks_per_wave));

        for (uint32_t waves : kWaveMultipliers) {
            const uint32_t wave_m_blocks = std::max(1u, (waves * max_cores) / batch_n_blocks);
            m_block_candidates.insert(std::min(m_tiles, wave_m_blocks));
        }

        for (uint32_t target_m_tiles : kTargetMBlockTiles) {
            const uint32_t m_blocks_for_target = std::min(m_tiles, tt::div_up(m_tiles, target_m_tiles));
            m_block_candidates.insert(m_blocks_for_target);

            if (batch_n_blocks * m_blocks_for_target > max_cores && max_m_blocks_per_wave > 1) {
                const uint32_t wave_aligned =
                    std::min(m_tiles, tt::round_up(m_blocks_for_target, max_m_blocks_per_wave));
                m_block_candidates.insert(wave_aligned);
            }
        }
        m_block_candidates.insert(m_tiles);

        for (uint32_t m_blocks : m_block_candidates) {
            const uint32_t m_block_tiles = tt::div_up(m_tiles, m_blocks);
            const uint32_t total_out_blocks = total_batches * m_blocks * n_blocks;

            // Candidate split-K factors: always evaluate k_splits = 1, plus cross-core split-K when
            // total_out_blocks leaves idle cores and K is tall enough to amortize reduction.
            std::array<uint32_t, 3> k_split_candidates = {1u, 0u, 0u};
            uint32_t num_k_split_candidates = 1u;
            if (total_out_blocks < max_cores && k_tiles >= kMinKTilesForSplitK) {
                const uint32_t max_splits_by_cores = max_cores / total_out_blocks;
                const uint32_t max_splits_by_k = k_tiles / kMinKTilesPerSplit;
                const uint32_t max_k_splits = std::min({max_splits_by_cores, max_splits_by_k, kMaxSplitK});
                if (max_k_splits >= 2u) {
                    k_split_candidates[num_k_split_candidates++] = max_k_splits;
                    if (max_k_splits >= 4u) {
                        k_split_candidates[num_k_split_candidates++] = max_k_splits / 2u;
                    }
                }
            }

            for (uint32_t k_split_candidate_idx = 0; k_split_candidate_idx < num_k_split_candidates;
                 ++k_split_candidate_idx) {
                const uint32_t k_splits = k_split_candidates[k_split_candidate_idx];
                const bool use_split_k = (k_splits >= 2u);
                const uint32_t k_tiles_per_split = tt::div_up(k_tiles, k_splits);

                // Pick the largest k_block_tiles that fits within the L1 budget.
                // When A dominates DRAM read bytes (input_bytes > 2 * weight_bytes) and m_block_tiles >= 2,
                // split A reads 50/50 across reader (NOC0) and writer (NOC1) via a second input CB (`cb_input_a_alt`).
                uint64_t weight_tile_dram_bytes = uint64_t(num_slices_b) * bf16_tile_bytes;
                if (inline_slice_b) {
                    weight_tile_dram_bytes = uint64_t(fp32_tile_bytes);
                }
                const double total_weight_dram_bytes = double(total_batches) * double(m_blocks) * double(k_tiles) *
                                                       double(n_tiles) * double(weight_tile_dram_bytes);
                const double total_input_dram_bytes = double(total_batches) * double(n_blocks) * double(m_tiles) *
                                                      double(k_tiles) * double(fp32_tile_bytes);
                const bool prefer_dual_noc_a =
                    (m_block_tiles >= 2u) &&
                    (total_input_dram_bytes > kDualNocInputToWeightBytesRatio * total_weight_dram_bytes);

                uint32_t best_k_block_tiles = 0;
                bool best_needs_k_accumulation = false;
                bool best_use_direct_l1_acc = false;
                bool best_use_dual_noc_a = false;

                int initial_dual_noc_pass = 0;
                if (prefer_dual_noc_a) {
                    initial_dual_noc_pass = 1;
                }
                for (int dual_noc_pass = initial_dual_noc_pass; dual_noc_pass >= 0 && best_k_block_tiles == 0;
                     --dual_noc_pass) {
                    const bool try_dual_noc_a = (dual_noc_pass == 1);
                    for (uint32_t candidate_k_block_tiles : kCandidateKBlockTiles) {
                        const uint32_t k_block_tiles = std::min(candidate_k_block_tiles, k_tiles_per_split);
                        const bool needs_k_accumulation = use_split_k || (k_tiles > k_block_tiles);
                        if (try_dual_noc_a && (!needs_k_accumulation || k_block_tiles < kMinKBlockTilesForDualNocA)) {
                            continue;
                        }

                        // Without K-accumulation, fused epilogues use DEST[4..7] for bias/residual so n_block_tiles <= 4.
                        if (!needs_k_accumulation && has_epilogue && n_block_tiles > kMaxEpilogueDestColTiles) {
                            continue;
                        }
                        const bool use_direct_l1_acc = (needs_k_accumulation && !has_epilogue);

                        uint64_t l1_bytes = 0;
                        l1_bytes += 2ULL * k_block_tiles * fp32_tile_bytes;                                // cb_a
                        if (try_dual_noc_a) {
                            l1_bytes += 2ULL * k_block_tiles * fp32_tile_bytes;                            // cb_a_alt
                        }
                        if (inline_slice_b) {
                            l1_bytes += 2ULL * k_block_tiles * n_block_tiles * fp32_tile_bytes;            // cb_w_raw
                            l1_bytes += uint64_t(num_slices_b) * k_block_tiles * n_block_tiles * bf16_tile_bytes;  // cb_w (1-buf)
                        } else {
                            l1_bytes += 2ULL * num_slices_b * k_block_tiles * n_block_tiles * bf16_tile_bytes;     // cb_w (2-buf)
                        }
                        l1_bytes += uint64_t(num_slices_a) * k_block_tiles * bfp8_tile_bytes;              // cb_s
                        l1_bytes += uint64_t(kQuantizeTmpPages) * bfp8_tile_bytes;                         // cb_q

                        if (use_direct_l1_acc) {
                            l1_bytes += uint64_t(m_block_tiles) * n_block_tiles * fp32_tile_bytes;         // cb_o (L1-acc)
                        } else {
                            l1_bytes += 2ULL * n_block_tiles * fp32_tile_bytes;                            // cb_o (row DB)
                            if (needs_k_accumulation) {
                                l1_bytes += uint64_t(m_block_tiles) * n_block_tiles * fp32_tile_bytes;     // cb_acc
                            }
                        }

                        if (use_split_k) {
                            l1_bytes += 2ULL * n_block_tiles * fp32_tile_bytes;                            // cb_splitk_recv
                        }

                        if (has_bias) {
                            l1_bytes += uint64_t(n_block_tiles) * fp32_tile_bytes;                         // cb_b_raw
                            if (bias_is_single_row) {
                                l1_bytes += uint64_t(n_block_tiles) * fp32_tile_bytes;                     // cb_b_bcast
                            }
                        }

                        if (has_residual) {
                            l1_bytes += 2ULL * n_block_tiles * fp32_tile_bytes;                            // cb_re
                        }

                        if (l1_bytes <= l1_budget_bytes) {
                            best_k_block_tiles = k_block_tiles;
                            best_needs_k_accumulation = needs_k_accumulation;
                            best_use_direct_l1_acc = use_direct_l1_acc;
                            best_use_dual_noc_a = try_dual_noc_a;
                            break;
                        }
                    }
                }

                if (best_k_block_tiles == 0) {
                    continue;
                }

                const uint32_t num_groups = std::min(max_cores / k_splits, total_out_blocks);
                const uint32_t max_blocks_per_group = tt::div_up(total_out_blocks, num_groups);
                const uint32_t num_k_iters = tt::div_up(k_tiles_per_split, best_k_block_tiles);

                const double matmul_cycles =
                    double(max_blocks_per_group) * double(m_block_tiles) * double(k_tiles_per_split) *
                    double(num_pairs) * (kMatmulCyclesPerColTile * double(n_block_tiles) + kMatmulFixedCyclesPerPair);
                const double slice_cycles =
                    double(max_blocks_per_group) * double(m_block_tiles) * double(k_tiles_per_split) *
                    double(num_slices_a) * kSliceCyclesPerTile;
                const double k_iter_cycles =
                    double(max_blocks_per_group) * double(m_block_tiles) * double(num_k_iters) * kKIterOverheadCycles;
                double split_k_reduce_cycles = 0.0;
                if (use_split_k) {
                    split_k_reduce_cycles =
                        double(max_blocks_per_group) * double(k_splits - 1u) * double(m_block_tiles) *
                        (kSplitKReduceBaseCyclesPerRow + kSplitKReduceCyclesPerColTile * double(n_block_tiles));
                }
                double inline_b_slice_cycles = 0.0;
                if (inline_slice_b) {
                    inline_b_slice_cycles = double(max_blocks_per_group) * double(k_tiles_per_split) *
                                            double(n_block_tiles) * kInlineWeightSliceCyclesPerTile;
                }
                const double compute_ns =
                    (matmul_cycles + slice_cycles + inline_b_slice_cycles + k_iter_cycles + split_k_reduce_cycles) /
                    kClockGhz;

                const double dram_ns = ((total_weight_dram_bytes + total_input_dram_bytes) / kSustainedDramBwGbPerSec) *
                                       kDualNocOverlapFactor;

                const double score = std::max(compute_ns, dram_ns) + kMinTermWeight * std::min(compute_ns, dram_ns);
                if (!best.feasible || score < best_score - kScoreTolerance) {
                    best.feasible = true;
                    best.m_blocks = m_blocks;
                    best.n_blocks = n_blocks;
                    best.m_block_tiles = m_block_tiles;
                    best.n_block_tiles = n_block_tiles;
                    best.k_block_tiles = best_k_block_tiles;
                    best.k_splits = k_splits;
                    best.needs_k_accumulation = best_needs_k_accumulation;
                    best.use_direct_l1_acc = best_use_direct_l1_acc;
                    best.use_dual_noc_a = best_use_dual_noc_a;
                    best_score = score;
                }
            }
        }
    }

    TT_FATAL(best.feasible, "OzakiMatmulStreamingProgramFactory could not find a feasible L1 tiling plan");
    return best;
}

}  // namespace

OzakiMatmulStreamingProgramFactory::cached_program_t OzakiMatmulStreamingProgramFactory::create(
    const OzakiMatmulParams& operation_attributes,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    Program program = CreateProgram();

    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight_sliced_tensor;
    const bool transpose_a = operation_attributes.transpose_a;
    const bool inline_slice_b = operation_attributes.inline_slice_b;
    const bool transpose_b = inline_slice_b && operation_attributes.transpose_b;
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const bool has_residual = tensor_args.residual_tensor.has_value();
    const bool has_gelu = (operation_attributes.activation == OzakiActivation::GELU);
    const bool has_epilogue = has_bias || has_gelu || has_residual;

    bool bias_is_single_row = false;
    if (has_bias) {
        const auto& bias_shape = tensor_args.bias_tensor->logical_shape();
        bias_is_single_row = (bias_shape.rank() == 1 || bias_shape[-2] == 1);
    }

    const auto batch_info = compute_broadcast_batch_info(input.logical_shape(), weight.logical_shape());
    std::array<uint32_t, kMaxBatchDims> bias_strides = {0, 0, 0, 0};
    if (has_bias) {
        bias_strides = compute_bias_broadcast_strides(tensor_args.bias_tensor->logical_shape(), batch_info);
    }

    uint32_t logical_m = input.logical_shape()[-2];
    uint32_t logical_k = input.logical_shape()[-1];
    if (transpose_a) {
        logical_m = input.logical_shape()[-1];
        logical_k = input.logical_shape()[-2];
    }
    uint32_t logical_n = weight.logical_shape()[-1];
    if (transpose_b) {
        logical_n = weight.logical_shape()[-2];
    }
    const uint32_t m_tiles = tt::div_up(logical_m, TILE_HEIGHT);
    const uint32_t k_tiles = tt::div_up(logical_k, TILE_WIDTH);
    const uint32_t n_tiles = tt::div_up(logical_n, TILE_WIDTH);
    const uint32_t k_tail = logical_k % TILE_HEIGHT;

    const uint32_t num_slices_a = operation_attributes.num_slices_a;
    const uint32_t num_slices_b = operation_attributes.num_slices_b;
    const auto pairs = make_ozaki_pairs(
        num_slices_a, num_slices_b, operation_attributes.max_bit_sum, kDefaultBitsA, kDefaultBitsB);
    const uint32_t num_pairs = static_cast<uint32_t>(pairs.size());

    const auto all_cores = corerange_to_cores(operation_attributes.worker_core_grid, std::nullopt, true);
    const uint32_t max_cores = static_cast<uint32_t>(all_cores.size());

    auto* device = input.device();
    const uint64_t l1_budget_bytes = std::min<uint64_t>(kMaxL1BudgetBytes, operation_attributes.l1_budget_bytes);

    const auto plan = plan_streaming_grid(
        batch_info.total_batches,
        m_tiles,
        k_tiles,
        n_tiles,
        num_slices_a,
        num_slices_b,
        num_pairs,
        has_bias,
        bias_is_single_row,
        has_gelu,
        has_residual,
        inline_slice_b,
        max_cores,
        l1_budget_bytes);

    const uint32_t m_block_tiles = plan.m_block_tiles;
    const uint32_t n_block_tiles = plan.n_block_tiles;
    const uint32_t k_block_tiles = plan.k_block_tiles;
    const uint32_t m_blocks = plan.m_blocks;
    const uint32_t n_blocks = plan.n_blocks;
    const uint32_t k_splits = plan.k_splits;
    const bool use_split_k = (k_splits >= 2u);
    const bool needs_k_accumulation = plan.needs_k_accumulation;
    const bool use_direct_l1_acc = plan.use_direct_l1_acc;
    const bool use_dual_noc_a = plan.use_dual_noc_a;

    const uint32_t total_blocks = batch_info.total_batches * m_blocks * n_blocks;
    const uint32_t num_groups = std::min(max_cores / k_splits, total_blocks);
    const uint32_t num_active_cores = num_groups * k_splits;

    std::vector<CoreCoord> active_cores(all_cores.begin(), all_cores.begin() + num_active_cores);
    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(active_cores.size());
    for (const auto& core : active_cores) {
        active_ranges.emplace_back(core, core);
    }
    CoreRangeSet active_core_set(active_ranges);

    // Circular buffers
    const uint32_t fp32_tile_bytes = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile_bytes = tile_size(tt::DataFormat::Bfp8_b);

    auto make_cb = [&](uint32_t cb_index, uint32_t num_pages, uint32_t page_bytes, tt::DataFormat data_format) {
        CircularBufferConfig config(num_pages * page_bytes, {{cb_index, data_format}});
        config.set_page_size(cb_index, page_bytes);
        CreateCircularBuffer(program, active_core_set, config);
    };

    make_cb(0, 2 * k_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    if (use_dual_noc_a) {
        make_cb(13, 2 * k_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);  // cb_input_a_alt (NOC0)
    }
    if (inline_slice_b) {
        make_cb(5, 2 * k_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);  // cb_weight_raw
        make_cb(1, num_slices_b * k_block_tiles * n_block_tiles, bf16_tile_bytes, tt::DataFormat::Float16_b);
    } else {
        make_cb(1, 2 * num_slices_b * k_block_tiles * n_block_tiles, bf16_tile_bytes, tt::DataFormat::Float16_b);
    }
    make_cb(2, num_slices_a * k_block_tiles, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);
    make_cb(12, kQuantizeTmpPages, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);

    if (use_direct_l1_acc) {
        make_cb(16, m_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    } else {
        make_cb(16, 2 * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        if (needs_k_accumulation) {
            make_cb(14, m_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        }
    }

    if (use_split_k) {
        make_cb(15, 2 * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);  // cb_splitk_recv
        CreateSemaphore(program, active_core_set, 0);                              // sem 0: partial ready (workers -> leader)
        CreateSemaphore(program, active_core_set, 0);                              // sem 1: partial consumed (leader -> worker)
    }

    if (has_bias) {
        make_cb(3, n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        if (bias_is_single_row) {
            make_cb(4, n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        }
    }

    if (has_residual) {
        make_cb(10, 2 * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    }

    auto bool_to_define_flag = [](bool enabled) -> std::string {
        if (enabled) {
            return "1";
        }
        return "0";
    };

    std::map<std::string, std::string> defines = {
        {"HAS_BIAS", bool_to_define_flag(has_bias)},
        {"BIAS_IS_1ROW", bool_to_define_flag(bias_is_single_row)},
        {"HAS_GELU", bool_to_define_flag(has_gelu)},
        {"HAS_RESID", bool_to_define_flag(has_residual)},
        {"HAS_EPILOGUE", bool_to_define_flag(has_epilogue)},
        {"NEED_ACC", bool_to_define_flag(needs_k_accumulation)},
        {"DIRECT_L1_ACC", bool_to_define_flag(use_direct_l1_acc)},
        {"TRANSPOSE_A", bool_to_define_flag(transpose_a)},
        {"INLINE_SLICE_B", bool_to_define_flag(inline_slice_b)},
        {"TRANSPOSE_B", bool_to_define_flag(transpose_b)},
        {"SPLIT_K", bool_to_define_flag(use_split_k)},
        {"DUAL_NOC_A", bool_to_define_flag(use_dual_noc_a)},
    };

    const auto& out_batch_dims = batch_info.out_dims;

    // Reader kernel (NCRISC / NOC0): streams B weight slices continuously into double-buffered cb_w
    // (and odd rows of A into cb_input_a_alt when DUAL_NOC_A == 1).
    std::vector<uint32_t> reader_compile_args = {
        m_tiles,
        k_tiles,
        n_tiles,
        m_block_tiles,
        k_block_tiles,
        n_block_tiles,
        num_slices_b,
        m_blocks,
        n_blocks,
        out_batch_dims[0],
        out_batch_dims[1],
        out_batch_dims[2],
        out_batch_dims[3],
        batch_info.b_strides[0],
        batch_info.b_strides[1],
        batch_info.b_strides[2],
        batch_info.b_strides[3],
        k_splits,
        batch_info.a_strides[0],
        batch_info.a_strides[1],
        batch_info.a_strides[2],
        batch_info.a_strides[3],
        k_tail,
    };
    TensorAccessorArgs(*weight.buffer()).append_to(reader_compile_args);
    if (use_dual_noc_a) {
        TensorAccessorArgs(*input.buffer()).append_to(reader_compile_args);
    }

    auto reader_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_stream_reader.cpp",
        active_core_set,
        ReaderDataMovementConfig(reader_compile_args, defines));

    // Writer kernel (BRISC / NOC1): streams A (+ optional bias/residual) in parallel with B, and writes O to DRAM.
    std::vector<uint32_t> writer_compile_args = {
        m_tiles,
        k_tiles,
        n_tiles,
        m_block_tiles,
        k_block_tiles,
        n_block_tiles,
        m_blocks,
        n_blocks,
        out_batch_dims[0],
        out_batch_dims[1],
        out_batch_dims[2],
        out_batch_dims[3],
        batch_info.a_strides[0],
        batch_info.a_strides[1],
        batch_info.a_strides[2],
        batch_info.a_strides[3],
        bias_strides[0],
        bias_strides[1],
        bias_strides[2],
        bias_strides[3],
        k_splits,
    };
    TensorAccessorArgs(*input.buffer()).append_to(writer_compile_args);
    TensorAccessorArgs(*output_tensor.buffer()).append_to(writer_compile_args);
    if (has_bias) {
        TensorAccessorArgs(*tensor_args.bias_tensor->buffer()).append_to(writer_compile_args);
    }
    if (has_residual) {
        TensorAccessorArgs(*tensor_args.residual_tensor->buffer()).append_to(writer_compile_args);
    }

    auto writer_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/dataflow/ozaki_mm_stream_writer.cpp",
        active_core_set,
        WriterDataMovementConfig(writer_compile_args, defines));

    // Compute kernel
    std::vector<uint32_t> compute_compile_args;
    compute_compile_args.reserve(12 + 2 * kMaxPairs);
    compute_compile_args.push_back(m_tiles);
    compute_compile_args.push_back(k_tiles);
    compute_compile_args.push_back(n_tiles);
    compute_compile_args.push_back(m_block_tiles);
    compute_compile_args.push_back(k_block_tiles);
    compute_compile_args.push_back(n_block_tiles);
    compute_compile_args.push_back(num_pairs);
    compute_compile_args.push_back(num_slices_a);
    compute_compile_args.push_back(num_slices_b);
    compute_compile_args.push_back(m_blocks);
    compute_compile_args.push_back(n_blocks);

    for (uint32_t pair_idx = 0; pair_idx < kMaxPairs; ++pair_idx) {
        uint32_t a_slice_idx = 0u;
        if (pair_idx < num_pairs) {
            a_slice_idx = pairs[pair_idx].a_idx;
        }
        compute_compile_args.push_back(a_slice_idx);
    }
    for (uint32_t pair_idx = 0; pair_idx < kMaxPairs; ++pair_idx) {
        uint32_t b_slice_idx = 0u;
        if (pair_idx < num_pairs) {
            b_slice_idx = pairs[pair_idx].b_idx;
        }
        compute_compile_args.push_back(b_slice_idx);
    }
    compute_compile_args.push_back(k_splits);

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[0] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[3] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[4] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[10] = UnpackToDestMode::UnpackToDestFp32;
    unpack_to_dest_mode[14] = UnpackToDestMode::UnpackToDestFp32;
    if (inline_slice_b) {
        unpack_to_dest_mode[5] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (use_dual_noc_a) {
        unpack_to_dest_mode[13] = UnpackToDestMode::UnpackToDestFp32;
    }
    if (use_split_k) {
        unpack_to_dest_mode[15] = UnpackToDestMode::UnpackToDestFp32;
    }

    auto compute_kernel_id = CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/experimental/ozaki_matmul/device/kernels/compute/ozaki_mm_stream_compute.cpp",
        active_core_set,
        ComputeConfig{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,
            .unpack_to_dest_mode = std::move(unpack_to_dest_mode),
            .math_approx_mode = false,
            .compile_args = compute_compile_args,
            .defines = defines,
        });

    // Runtime arguments per core
    const uint32_t input_addr = input.buffer()->address();
    const uint32_t weight_addr = weight.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();
    uint32_t bias_addr = 0u;
    if (has_bias) {
        bias_addr = tensor_args.bias_tensor->buffer()->address();
    }
    uint32_t residual_addr = 0u;
    if (has_residual) {
        residual_addr = tensor_args.residual_tensor->buffer()->address();
    }

    const uint32_t base_blocks_per_group = total_blocks / num_groups;
    const uint32_t extra_blocks = total_blocks % num_groups;
    uint32_t block_cursor = 0;

    for (uint32_t group_idx = 0; group_idx < num_groups; ++group_idx) {
        uint32_t blocks_for_group = base_blocks_per_group;
        if (group_idx < extra_blocks) {
            blocks_for_group += 1u;
        }
        const uint32_t group_core_base = group_idx * k_splits;
        const auto leader_physical_core = device->worker_core_from_logical_core(active_cores[group_core_base]);

        for (uint32_t split_idx = 0; split_idx < k_splits; ++split_idx) {
            const auto& core = active_cores[group_core_base + split_idx];

            SetRuntimeArgs(
                program, reader_kernel_id, core, {weight_addr, block_cursor, blocks_for_group, split_idx, input_addr});
            SetRuntimeArgs(program, compute_kernel_id, core, {block_cursor, blocks_for_group, split_idx});

            std::vector<uint32_t> writer_runtime_args = {
                input_addr, output_addr, bias_addr, residual_addr, block_cursor, blocks_for_group};
            if (use_split_k) {
                writer_runtime_args.push_back(split_idx);
                if (split_idx == 0) {
                    for (uint32_t worker_split_idx = 1; worker_split_idx < k_splits; ++worker_split_idx) {
                        const auto worker_physical_core =
                            device->worker_core_from_logical_core(active_cores[group_core_base + worker_split_idx]);
                        writer_runtime_args.push_back(static_cast<uint32_t>(worker_physical_core.x));
                        writer_runtime_args.push_back(static_cast<uint32_t>(worker_physical_core.y));
                    }
                } else {
                    writer_runtime_args.push_back(static_cast<uint32_t>(leader_physical_core.x));
                    writer_runtime_args.push_back(static_cast<uint32_t>(leader_physical_core.y));
                }
            }
            SetRuntimeArgs(program, writer_kernel_id, core, writer_runtime_args);
        }

        block_cursor += blocks_for_group;
    }

    return cached_program_t{
        std::move(program),
        shared_variables_t{
            .reader_kernel_id = reader_kernel_id,
            .writer_kernel_id = writer_kernel_id,
            .active_cores = std::move(active_cores),
        }};
}

void OzakiMatmulStreamingProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program,
    const OzakiMatmulParams& /*operation_attributes*/,
    const OzakiMatmulInputs& tensor_args,
    Tensor& output_tensor) {
    auto& program = cached_program.program;
    const auto& shared = cached_program.shared_variables;

    const uint32_t input_addr = tensor_args.input_tensor.buffer()->address();
    const uint32_t weight_addr = tensor_args.weight_sliced_tensor.buffer()->address();
    const uint32_t output_addr = output_tensor.buffer()->address();

    uint32_t bias_addr = 0u;
    if (tensor_args.bias_tensor.has_value()) {
        bias_addr = tensor_args.bias_tensor->buffer()->address();
    }

    uint32_t residual_addr = 0u;
    if (tensor_args.residual_tensor.has_value()) {
        residual_addr = tensor_args.residual_tensor->buffer()->address();
    }

    auto& reader_args_by_core = GetRuntimeArgs(program, shared.reader_kernel_id);
    auto& writer_args_by_core = GetRuntimeArgs(program, shared.writer_kernel_id);

    for (const auto& core : shared.active_cores) {
        auto& core_reader_args = reader_args_by_core[core.x][core.y];
        core_reader_args[0] = weight_addr;
        core_reader_args[4] = input_addr;
        auto& core_writer_args = writer_args_by_core[core.x][core.y];
        core_writer_args[0] = input_addr;
        core_writer_args[1] = output_addr;
        core_writer_args[2] = bias_addr;
        core_writer_args[3] = residual_addr;
    }
}

}  // namespace ttnn::operations::experimental::ozaki_matmul

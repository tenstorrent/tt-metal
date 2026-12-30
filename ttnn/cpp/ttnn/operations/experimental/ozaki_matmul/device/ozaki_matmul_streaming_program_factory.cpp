// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_streaming_program_factory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ozaki_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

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

}  // namespace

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
    if (total_batches == 0 || m_tiles == 0 || k_tiles == 0 || n_tiles == 0 || max_cores == 0) {
        return best;
    }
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

    return best;
}

ttnn::device_operation::ProgramArtifacts OzakiMatmulStreamingProgramFactory::create_program_artifacts(
    const OzakiMatmulParams& operation_attributes, const OzakiMatmulInputs& tensor_args, Tensor& output_tensor) {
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
    TT_FATAL(plan.feasible, "OzakiMatmulStreamingProgramFactory could not find a feasible L1 tiling plan");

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

    // Dataflow buffers, the same on every active core so a worker's k-accumulation buffer sits at the leader's
    // address of it.
    const uint32_t fp32_tile_bytes = tile_size(tt::DataFormat::Float32);
    const uint32_t bf16_tile_bytes = tile_size(tt::DataFormat::Float16_b);
    const uint32_t bfp8_tile_bytes = tile_size(tt::DataFormat::Bfp8_b);

    ProgramSpec spec;
    const DFBSpecName input_a_dfb{"input_a"};
    const DFBSpecName input_a_alt_dfb{"input_a_alt"};
    const DFBSpecName weight_raw_dfb{"weight_raw"};
    const DFBSpecName weight_slices_dfb{"weight_slices"};
    const DFBSpecName a_slices_dfb{"a_slices"};
    const DFBSpecName quantized_slice_tmp_dfb{"quantized_slice_tmp"};
    const DFBSpecName output_dfb{"output"};
    const DFBSpecName accum_dfb{"accum"};
    const DFBSpecName partial_dfb{"partial"};
    const DFBSpecName splitk_recv_dfb{"splitk_recv"};
    const DFBSpecName bias_raw_dfb{"bias_raw"};
    const DFBSpecName bias_broadcast_dfb{"bias_broadcast"};
    const DFBSpecName residual_dfb{"residual"};
    auto push_dfb = [&](const DFBSpecName& name, uint32_t num_entries, uint32_t entry_size, tt::DataFormat format) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = num_entries,
            .data_format_metadata = format,
        });
    };

    // Declared first so it gets DFB id 0: on Blackhole the split-K shapes run 2-4% slower with it on a higher id.
    push_dfb(
        weight_slices_dfb,
        (inline_slice_b ? 1 : 2) * num_slices_b * k_block_tiles * n_block_tiles,
        bf16_tile_bytes,
        tt::DataFormat::Float16_b);
    push_dfb(input_a_dfb, 2 * k_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    if (use_dual_noc_a) {
        push_dfb(input_a_alt_dfb, 2 * k_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);  // odd rows (NOC0)
    }
    if (inline_slice_b) {
        push_dfb(weight_raw_dfb, 2 * k_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    }
    push_dfb(a_slices_dfb, num_slices_a * k_block_tiles, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);
    push_dfb(quantized_slice_tmp_dfb, kQuantizeTmpPages, bfp8_tile_bytes, tt::DataFormat::Bfp8_b);

    const bool has_accum_dfb = !use_direct_l1_acc && needs_k_accumulation;
    if (use_direct_l1_acc) {
        push_dfb(output_dfb, m_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    } else {
        push_dfb(output_dfb, 2 * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        if (needs_k_accumulation) {
            push_dfb(accum_dfb, m_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        }
    }

    const SemaphoreSpecName sem_ready{"sem_ready"};
    const SemaphoreSpecName sem_done{"sem_done"};
    if (use_split_k) {
        push_dfb(splitk_recv_dfb, 2 * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        // sem_ready: partial ready (workers -> leader); sem_done: partial consumed (leader -> worker)
        spec.semaphores = {
            SemaphoreSpec{.unique_id = sem_ready, .target_nodes = active_core_set},
            SemaphoreSpec{.unique_id = sem_done, .target_nodes = active_core_set},
        };
        if (has_accum_dfb) {
            // On the leader the compute's epilogue drains accum; on a worker the writer drains the partial sums,
            // through `partial`, a second DFB over accum's L1.
            push_dfb(partial_dfb, m_block_tiles * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
            for (auto& dfb : spec.dataflow_buffers) {
                if (dfb.unique_id == accum_dfb) {
                    dfb.advanced_options.alias_with = {partial_dfb};
                } else if (dfb.unique_id == partial_dfb) {
                    dfb.advanced_options.alias_with = {accum_dfb};
                }
            }
        }
    }

    if (has_bias) {
        push_dfb(bias_raw_dfb, n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        if (bias_is_single_row) {
            push_dfb(bias_broadcast_dfb, n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
        }
    }

    if (has_residual) {
        push_dfb(residual_dfb, 2 * n_block_tiles, fp32_tile_bytes, tt::DataFormat::Float32);
    }

    const TensorParamName input_param{"input"};
    const TensorParamName weight_param{"weight"};
    const TensorParamName bias_param{"bias"};
    const TensorParamName residual_param{"residual"};
    const TensorParamName output_param{"output"};
    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& weight_mesh_tensor = weight.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();
    spec.tensor_parameters = {
        TensorParameter{.unique_id = input_param, .spec = input_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = weight_param, .spec = weight_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = output_param, .spec = output_mesh_tensor.tensor_spec()},
    };
    if (has_bias) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = bias_param, .spec = tensor_args.bias_tensor->mesh_tensor().tensor_spec()});
    }
    if (has_residual) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = residual_param, .spec = tensor_args.residual_tensor->mesh_tensor().tensor_spec()});
    }

    auto bool_to_define_flag = [](bool enabled) -> std::string {
        if (enabled) {
            return "1";
        }
        return "0";
    };

    const KernelSpec::CompilerOptions::Defines defines = {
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
    const uint32_t peer_xy_size = use_split_k ? 2 * (k_splits - 1) : 0u;

    const KernelSpecName reader_name{"reader"};
    const KernelSpecName writer_name{"writer"};
    const KernelSpecName compute_name{"compute"};
    // Reader kernel (NCRISC / NOC0): streams B weight slices continuously into double-buffered weight_slices
    // (and odd rows of A into input_a_alt when DUAL_NOC_A == 1).
    KernelSpec reader{
        .unique_id = reader_name,
        .source = std::string(kKernelDir) + "dataflow/ozaki_mm_stream_reader.cpp",
        .compiler_options = {.defines = defines},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = weight_param, .accessor_name = "weight"}},
        .compile_time_args =
            {
                {"m_tiles_total", m_tiles},
                {"k_tiles_total", k_tiles},
                {"n_tiles_total", n_tiles},
                {"k_block_max_tiles", k_block_tiles},
                {"n_block_max_tiles", n_block_tiles},
                {"num_slices_b", num_slices_b},
                {"m_blocks", m_blocks},
                {"n_blocks", n_blocks},
                {"out_batch_dim_1", out_batch_dims[1]},
                {"out_batch_dim_2", out_batch_dims[2]},
                {"out_batch_dim_3", out_batch_dims[3]},
                {"b_batch_stride_0", batch_info.b_strides[0]},
                {"b_batch_stride_1", batch_info.b_strides[1]},
                {"b_batch_stride_2", batch_info.b_strides[2]},
                {"b_batch_stride_3", batch_info.b_strides[3]},
                {"k_splits", k_splits},
                {"a_batch_stride_0", batch_info.a_strides[0]},
                {"a_batch_stride_1", batch_info.a_strides[1]},
                {"a_batch_stride_2", batch_info.a_strides[2]},
                {"a_batch_stride_3", batch_info.a_strides[3]},
                {"k_tail", k_tail},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"block_start", "num_blocks", "split_idx"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (inline_slice_b) {
        reader.dfb_bindings.push_back(ProducerOf(weight_raw_dfb, "weight_raw"));
    } else {
        reader.dfb_bindings.push_back(ProducerOf(weight_slices_dfb, "weight_slices"));
    }
    if (use_dual_noc_a) {
        reader.dfb_bindings.push_back(ProducerOf(input_a_alt_dfb, "input_a_alt"));
        reader.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = input_param, .accessor_name = "input"});
    }

    // Writer kernel (BRISC / NOC1): streams A (+ optional bias/residual) in parallel with B, and writes O to DRAM.
    KernelSpec writer{
        .unique_id = writer_name,
        .source = std::string(kKernelDir) + "dataflow/ozaki_mm_stream_writer.cpp",
        .compiler_options = {.defines = defines},
        .dfb_bindings = {ProducerOf(input_a_dfb, "input_a"), ConsumerOf(output_dfb, "output")},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = input_param, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = output_param, .accessor_name = "output"},
            },
        .compile_time_args =
            {
                {"m_tiles_total", m_tiles},
                {"k_tiles_total", k_tiles},
                {"n_tiles_total", n_tiles},
                {"m_block_max_tiles", m_block_tiles},
                {"k_block_max_tiles", k_block_tiles},
                {"n_block_max_tiles", n_block_tiles},
                {"m_blocks", m_blocks},
                {"n_blocks", n_blocks},
                {"out_batch_dim_1", out_batch_dims[1]},
                {"out_batch_dim_2", out_batch_dims[2]},
                {"out_batch_dim_3", out_batch_dims[3]},
                {"a_batch_stride_0", batch_info.a_strides[0]},
                {"a_batch_stride_1", batch_info.a_strides[1]},
                {"a_batch_stride_2", batch_info.a_strides[2]},
                {"a_batch_stride_3", batch_info.a_strides[3]},
                {"bias_batch_stride_0", bias_strides[0]},
                {"bias_batch_stride_1", bias_strides[1]},
                {"bias_batch_stride_2", bias_strides[2]},
                {"bias_batch_stride_3", bias_strides[3]},
                {"k_splits", k_splits},
                {"k_tail", k_tail},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"block_start", "num_blocks", "split_idx"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (has_bias) {
        writer.dfb_bindings.push_back(ProducerOf(bias_raw_dfb, "bias_raw"));
        writer.tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = bias_param, .accessor_name = "bias"});
    }
    if (has_residual) {
        writer.dfb_bindings.push_back(ProducerOf(residual_dfb, "residual"));
        writer.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = residual_param, .accessor_name = "residual"});
    }
    if (use_split_k) {
        writer.dfb_bindings.push_back(ProducerOf(splitk_recv_dfb, "splitk_recv"));
        if (has_accum_dfb) {
            writer.dfb_bindings.push_back(ConsumerOf(partial_dfb, "partial"));
        }
        writer.semaphore_bindings = {
            SemaphoreBinding{.semaphore_spec_name = sem_ready, .accessor_name = "sem_ready"},
            SemaphoreBinding{.semaphore_spec_name = sem_done, .accessor_name = "sem_done"},
        };
        writer.runtime_arg_schema.runtime_array_args = {ArrayArgDecl{.name = "peer_xy", .size = peer_xy_size}};
    }

    // Ordered (A slice, B slice) pairs, zero-padded to kMaxPairs.
    std::vector<uint32_t> pair_a_slice_idx(kMaxPairs, 0u);
    std::vector<uint32_t> pair_b_slice_idx(kMaxPairs, 0u);
    for (uint32_t pair_idx = 0; pair_idx < num_pairs; ++pair_idx) {
        pair_a_slice_idx[pair_idx] = pairs[pair_idx].a_idx;
        pair_b_slice_idx[pair_idx] = pairs[pair_idx].b_idx;
    }

    KernelSpec compute{
        .unique_id = compute_name,
        .source = std::string(kKernelDir) + "compute/ozaki_mm_stream_compute.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.defines = defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(input_a_dfb, "input_a"),
                ConsumerOf(weight_slices_dfb, "weight_slices"),
                ProducerOf(a_slices_dfb, "a_slices"),
                ConsumerOf(a_slices_dfb, "a_slices"),
                ProducerOf(quantized_slice_tmp_dfb, "quantized_slice_tmp"),
                ConsumerOf(quantized_slice_tmp_dfb, "quantized_slice_tmp"),
                ProducerOf(output_dfb, "output"),
            },
        .compile_time_args =
            {
                {"m_tiles_total", m_tiles},
                {"k_tiles_total", k_tiles},
                {"n_tiles_total", n_tiles},
                {"m_block_max_tiles", m_block_tiles},
                {"k_block_max_tiles", k_block_tiles},
                {"n_block_max_tiles", n_block_tiles},
                {"num_slice_pairs", num_pairs},
                {"num_slices_a", num_slices_a},
                {"num_slices_b", num_slices_b},
                {"m_blocks", m_blocks},
                {"n_blocks", n_blocks},
                {"k_splits", k_splits},
            },
        .compile_time_array_args =
            {
                {"pair_a_slice_idx", std::move(pair_a_slice_idx)},
                {"pair_b_slice_idx", std::move(pair_b_slice_idx)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"block_start", "num_blocks", "split_idx"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::LoFi,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = true,
                .double_buffer_dest = false,
                .unpack_modes = {{input_a_dfb, UnpackMode::UnpackToDest}},
            },
    };
    auto& compute_hw = std::get<ComputeHardwareConfig>(compute.hw_config);
    if (inline_slice_b) {
        // The compute slices each raw B block into weight_slices itself.
        compute.dfb_bindings.push_back(ConsumerOf(weight_raw_dfb, "weight_raw"));
        compute.dfb_bindings.push_back(ProducerOf(weight_slices_dfb, "weight_slices"));
        compute_hw.unpack_modes.emplace(weight_raw_dfb, UnpackMode::UnpackToDest);
    }
    if (use_dual_noc_a) {
        compute.dfb_bindings.push_back(ConsumerOf(input_a_alt_dfb, "input_a_alt"));
        compute_hw.unpack_modes.emplace(input_a_alt_dfb, UnpackMode::UnpackToDest);
    }
    if (has_accum_dfb) {
        compute.dfb_bindings.push_back(ProducerOf(accum_dfb, "accum"));
        compute.dfb_bindings.push_back(ConsumerOf(accum_dfb, "accum"));
        compute_hw.unpack_modes.emplace(accum_dfb, UnpackMode::UnpackToDest);
        if (use_split_k) {
            compute.dfb_bindings.push_back(ProducerOf(partial_dfb, "partial"));
        }
    }
    if (use_split_k) {
        compute.dfb_bindings.push_back(ConsumerOf(splitk_recv_dfb, "splitk_recv"));
        compute_hw.unpack_modes.emplace(splitk_recv_dfb, UnpackMode::UnpackToDest);
    }
    if (has_bias) {
        compute.dfb_bindings.push_back(ConsumerOf(bias_raw_dfb, "bias_raw"));
        compute_hw.unpack_modes.emplace(bias_raw_dfb, UnpackMode::UnpackToDest);
        if (bias_is_single_row) {
            compute.dfb_bindings.push_back(ProducerOf(bias_broadcast_dfb, "bias_broadcast"));
            compute.dfb_bindings.push_back(ConsumerOf(bias_broadcast_dfb, "bias_broadcast"));
            compute_hw.unpack_modes.emplace(bias_broadcast_dfb, UnpackMode::UnpackToDest);
        }
    }
    if (has_residual) {
        compute.dfb_bindings.push_back(ConsumerOf(residual_dfb, "residual"));
        compute_hw.unpack_modes.emplace(residual_dfb, UnpackMode::UnpackToDest);
    }

    spec.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    spec.work_units = {WorkUnitSpec{
        .name = "ozaki_mm_streaming",
        .kernels = {reader_name, writer_name, compute_name},
        .target_nodes = active_core_set,
    }};

    // Runtime arguments per core.
    KernelRunArgs reader_run_args{.kernel = reader_name};
    KernelRunArgs writer_run_args{.kernel = writer_name};
    KernelRunArgs compute_run_args{.kernel = compute_name};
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
            for (auto* run_args : {&reader_run_args, &compute_run_args, &writer_run_args}) {
                AddRuntimeArgsForNode(
                    run_args->runtime_arg_values,
                    core,
                    {{"block_start", block_cursor}, {"num_blocks", blocks_for_group}, {"split_idx", split_idx}});
            }

            if (use_split_k) {
                // The leader pulls every worker's partials; a worker signals the leader. Unused entries stay 0.
                std::vector<uint32_t> peer_xy(peer_xy_size, 0u);
                if (split_idx == 0) {
                    for (uint32_t worker_split_idx = 1; worker_split_idx < k_splits; ++worker_split_idx) {
                        const auto worker_physical_core =
                            device->worker_core_from_logical_core(active_cores[group_core_base + worker_split_idx]);
                        peer_xy[2 * (worker_split_idx - 1)] = static_cast<uint32_t>(worker_physical_core.x);
                        peer_xy[2 * (worker_split_idx - 1) + 1] = static_cast<uint32_t>(worker_physical_core.y);
                    }
                } else {
                    peer_xy[0] = static_cast<uint32_t>(leader_physical_core.x);
                    peer_xy[1] = static_cast<uint32_t>(leader_physical_core.y);
                }
                writer_run_args.runtime_array_arg_values["peer_xy"][core] = peer_xy;
            }
        }

        block_cursor += blocks_for_group;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.emplace(input_param, input_mesh_tensor);
    run_args.tensor_args.emplace(weight_param, weight_mesh_tensor);
    run_args.tensor_args.emplace(output_param, output_mesh_tensor);
    if (has_bias) {
        run_args.tensor_args.emplace(bias_param, tensor_args.bias_tensor->mesh_tensor());
    }
    if (has_residual) {
        run_args.tensor_args.emplace(residual_param, tensor_args.residual_tensor->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::ozaki_matmul

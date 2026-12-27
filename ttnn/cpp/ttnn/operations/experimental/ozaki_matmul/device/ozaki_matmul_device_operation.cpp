// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ozaki_matmul_device_operation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ozaki_common.hpp"
#include "ttnn/operations/core/program_cache_l1.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

namespace {

using namespace tt::constants;

constexpr uint64_t kMaxL1ResidentBudgetBytes = 1'260'000ULL;
constexpr uint64_t kMaxStreamingL1BudgetBytes = 1'260'000ULL;
constexpr uint64_t kL1SafetyMarginBytes = 65'536ULL;
constexpr uint64_t kL1BudgetSnapBytes = 65'536ULL;
constexpr uint64_t kFp32TileBytes = 4096ULL;
constexpr uint64_t kBf16TileBytes = 2048ULL;
constexpr uint64_t kBfp8TileBytes = 1088ULL;

uint64_t saturating_sub_u64(uint64_t lhs, uint64_t rhs) {
    if (lhs > rhs) {
        return lhs - rhs;
    }
    return 0ULL;
}

void validate_default_tile(const Tensor& tensor, const char* name) {
    const auto tile = tensor.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH && !tile.get_transpose_within_face() &&
            !tile.get_transpose_of_faces(),
        "ozaki_matmul: {} must use standard non-transposed 32x32 tiles, got tile shape ({}, {}) "
        "transpose_within_face={} transpose_of_faces={}",
        name,
        tile.get_height(),
        tile.get_width(),
        tile.get_transpose_within_face(),
        tile.get_transpose_of_faces());
}

uint32_t resolve_logical_m(const ttnn::Shape& input_shape, bool transpose_a) {
    if (transpose_a) {
        return input_shape[-1];
    }
    return input_shape[-2];
}

uint32_t resolve_logical_k(const ttnn::Shape& input_shape, bool transpose_a) {
    if (transpose_a) {
        return input_shape[-2];
    }
    return input_shape[-1];
}

uint32_t resolve_logical_n(const ttnn::Shape& weight_shape, bool inline_slice_b, bool transpose_b) {
    if (inline_slice_b && transpose_b) {
        return weight_shape[-2];
    }
    return weight_shape[-1];
}

// Computes the per-core L1 circular-buffer budget available to `ozaki_matmul` given live L1 tensors
// and the pending output tensor allocation (when output_mem_config is L1). Quantizes to 64 KiB below
// `kMaxStreamingL1BudgetBytes` so the program cache stays stable while preventing CB/L1-buffer clashes.
uint64_t compute_ozaki_l1_budget_bytes(
    const Tensor& input_tensor,
    const Tensor& weight_tensor,
    bool transpose_a,
    bool inline_slice_b,
    bool transpose_b,
    const MemoryConfig& output_mem_config) {
    auto* device = input_tensor.device();
    if (device == nullptr) {
        return kMaxStreamingL1BudgetBytes;
    }

    uint64_t available_l1_bytes = ttnn::operations::core::available_program_l1_capacity(device);

    // `invoke()` runs before `create_output_tensors()`; reserve the pending L1 interleaved output buffer
    // so CB sizing accounts for the space `output_tensor` will occupy at the top of L1.
    if (output_mem_config.is_l1() && !output_mem_config.is_sharded() &&
        input_tensor.logical_shape().rank() >= 2 && weight_tensor.logical_shape().rank() >= 2) {
        const auto& input_shape = input_tensor.logical_shape();
        const auto& weight_shape = weight_tensor.logical_shape();
        const auto batch_info = compute_broadcast_batch_info(input_shape, weight_shape);
        const uint32_t output_m = resolve_logical_m(input_shape, transpose_a);
        const uint32_t output_n = resolve_logical_n(weight_shape, inline_slice_b, transpose_b);
        const uint64_t total_output_tiles = static_cast<uint64_t>(batch_info.total_batches) *
                                            tt::div_up(output_m, TILE_HEIGHT) * tt::div_up(output_n, TILE_WIDTH);
        const uint32_t num_l1_banks = device->allocator()->get_num_banks(tt::tt_metal::BufferType::L1);
        uint64_t output_tiles_per_bank = total_output_tiles;
        if (num_l1_banks > 0) {
            output_tiles_per_bank = tt::div_up(total_output_tiles, static_cast<uint64_t>(num_l1_banks));
        }
        const uint64_t pending_output_bytes_per_bank = output_tiles_per_bank * kFp32TileBytes;
        available_l1_bytes = saturating_sub_u64(available_l1_bytes, pending_output_bytes_per_bank);
    }

    const uint64_t usable_l1_bytes = saturating_sub_u64(available_l1_bytes, kL1SafetyMarginBytes);
    if (usable_l1_bytes >= kMaxStreamingL1BudgetBytes) {
        return kMaxStreamingL1BudgetBytes;
    }
    if (usable_l1_bytes >= kL1BudgetSnapBytes) {
        return (usable_l1_bytes / kL1BudgetSnapBytes) * kL1BudgetSnapBytes;
    }
    return usable_l1_bytes;
}

bool bias_has_batch_dims(const std::optional<Tensor>& bias_tensor) {
    if (!bias_tensor.has_value()) {
        return false;
    }

    const auto& shape = bias_tensor->logical_shape();
    const uint32_t rank = shape.rank();
    if (rank <= 2) {
        return false;
    }

    for (uint32_t dim = 0; dim + 2 < rank; ++dim) {
        if (shape[dim] != 1) {
            return true;
        }
    }
    return false;
}

bool bias_is_single_row(const std::optional<Tensor>& bias_tensor) {
    if (!bias_tensor.has_value()) {
        return false;
    }

    const auto& shape = bias_tensor->logical_shape();
    if (shape.rank() == 1) {
        return true;
    }
    return shape[-2] == 1;
}

}  // namespace

L1ResidentGridPlan plan_l1_resident_grid(
    uint32_t total_batches,
    uint32_t m_tiles,
    uint32_t k_tiles,
    uint32_t n_tiles,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t num_pairs,
    bool has_bias,
    bool bias_is_single_row_flag,
    bool has_gelu,
    bool has_residual,
    bool per_batch_partition,
    uint32_t num_cores,
    uint64_t l1_budget_bytes) {
    L1ResidentGridPlan best{};
    best.feasible = false;
    if (total_batches == 0 || m_tiles == 0 || k_tiles == 0 || n_tiles == 0 || num_cores == 0) {
        return best;
    }

    const uint64_t effective_l1_budget_bytes = std::min<uint64_t>(kMaxL1ResidentBudgetBytes, l1_budget_bytes);

    const uint32_t total_m_tiles = total_batches * m_tiles;
    const uint32_t max_col_groups = std::min(n_tiles, num_cores);
    double best_score = std::numeric_limits<double>::infinity();

    for (uint32_t col_groups = 1; col_groups <= max_col_groups; ++col_groups) {
        const uint32_t max_row_groups = num_cores / col_groups;
        if (max_row_groups == 0) {
            continue;
        }

        uint32_t row_groups = 0;
        uint32_t max_rows_per_core = 0;
        if (per_batch_partition) {
            // Each row-group owns rows from a single batch so B and bias remain pinned in L1 for the whole op.
            if (max_row_groups < total_batches) {
                continue;
            }
            const uint32_t base_row_groups_per_batch = max_row_groups / total_batches;
            const uint32_t extra_row_groups = max_row_groups % total_batches;
            for (uint32_t batch_idx = 0; batch_idx < total_batches; ++batch_idx) {
                uint32_t row_groups_for_batch = base_row_groups_per_batch;
                if (batch_idx < extra_row_groups) {
                    row_groups_for_batch += 1u;
                }
                const uint32_t clamped_batch_row_groups = std::min(m_tiles, row_groups_for_batch);
                row_groups += clamped_batch_row_groups;
            }
            const uint32_t min_row_groups_per_batch = std::min(m_tiles, base_row_groups_per_batch);
            max_rows_per_core = tt::div_up(m_tiles, min_row_groups_per_batch);
        } else {
            row_groups = std::min(total_m_tiles, max_row_groups);
            max_rows_per_core = tt::div_up(total_m_tiles, row_groups);
        }

        const uint32_t max_cols_per_core = tt::div_up(n_tiles, col_groups);
        const uint32_t min_cols_per_core = n_tiles / col_groups;

        const bool use_ksplit =
            (col_groups >= 2 && col_groups <= 4 && (k_tiles % col_groups) == 0 && k_tiles >= col_groups &&
             max_rows_per_core >= 2);

        uint32_t k_tiles_per_core = k_tiles;
        if (use_ksplit) {
            k_tiles_per_core = k_tiles / col_groups;
        }

        // For wide K/N shapes where L1-resident is forced to use very narrow columns (max_cols_per_core < 4)
        // without KSPLIT, the streaming factory (Nb up to 8, dual-NoC prefetch, hardware packer_l1_acc) is faster.
        if (n_tiles >= 4 && max_cols_per_core < 4 && col_groups > 4) {
            continue;
        }

        const bool use_pack_gelu_overlap = (has_gelu && !has_residual && min_cols_per_core >= 4);
        uint32_t overlap_chunk_cols = 2u;
        if (min_cols_per_core >= 5) {
            overlap_chunk_cols = 4u;
        }

        // Exact circular-buffer L1 memory footprint per core for a given multi-row block size `m_block`.
        // Batching `m_block > 1` rows fills Phase-1 (4-tile A-slicing DEST) when `k_tiles < 4` and fills
        // Phase-2 (4..8-tile matmul DEST with B reuse) when `max_cols_per_core < 4`, while also
        // amortizing reader/writer CB barriers and bias unpacks across `m_block` rows.
        uint64_t a_slices_buffers = 1ULL;
        if (use_ksplit) {
            a_slices_buffers = 2ULL;
        }

        auto choose_a_read_rows = [&](uint32_t m_block) -> uint32_t {
            // Stream 1 row at a time whenever a single row already has >= 4 K-tiles (fills Phase-1's
            // 4-tile ping-pong DEST groups while shrinking cb_input_a and overlapping DRAM reads with slicing).
            if (m_block > 1u && k_tiles_per_core >= 4u) {
                return 1u;
            }
            return m_block;
        };

        auto compute_l1_bytes = [&](uint32_t m_block) -> uint64_t {
            const uint32_t a_read_rows_for_block = choose_a_read_rows(m_block);
            uint64_t bytes = 0;
            bytes += 2ULL * a_read_rows_for_block * k_tiles_per_core * kFp32TileBytes;       // cb_input_a
            bytes += uint64_t(num_slices_b) * k_tiles * max_cols_per_core * kBf16TileBytes;  // cb_weight_slices
            bytes += a_slices_buffers * num_slices_a * m_block * k_tiles * kBfp8TileBytes;   // cb_a_slices_all
            bytes += 4ULL * kBfp8TileBytes;                                                  // cb_quantized_slice_tmp
            bytes += 2ULL * m_block * max_cols_per_core * kFp32TileBytes;                    // cb_output

            if (use_ksplit) {
                // Single-buffered local A-slice CB: guarantees rd_ptr == wr_ptr for single-pack Phase-1 ping-pong.
                bytes += uint64_t(num_slices_a) * m_block * k_tiles_per_core * kBfp8TileBytes;  // cb_a_slices_local
            }
            if (has_bias) {
                bytes += uint64_t(max_cols_per_core) * kFp32TileBytes;                       // cb_bias_raw
                if (bias_is_single_row_flag) {
                    bytes += uint64_t(max_cols_per_core) * kFp32TileBytes;                   // cb_bias_broadcast
                }
            }
            if (has_residual) {
                bytes += 2ULL * m_block * max_cols_per_core * kFp32TileBytes;                // cb_residual
            }
            return bytes;
        };

        uint32_t m_block_tiles = 1u;
        uint64_t l1_bytes = compute_l1_bytes(1u);
        if (l1_bytes > effective_l1_budget_bytes) {
            continue;
        }

        if (max_rows_per_core >= 2u) {
            uint32_t desired_m_block = 1u;
            if (!use_ksplit && !use_pack_gelu_overlap && max_cols_per_core == 1u) {
                // Single output column: batch up to 4..8 rows into one matmul_block_k call (`rt_dim = m_block`)
                // to fill all FP32 DEST registers and reuse B slices across rows.
                if (has_bias || has_residual) {
                    desired_m_block = 4u;
                } else {
                    desired_m_block = 8u;
                }
            } else if (k_tiles_per_core < 4u || max_cols_per_core < 4u) {
                // Small K or narrow N: batch up to 4 rows to saturate Phase-1 4-tile DEST and amortize barriers.
                desired_m_block = 4u;
            } else if (use_ksplit || use_pack_gelu_overlap || has_bias) {
                // Batch 2 rows to halve KSPLIT all-gather barriers, sustain USE_LINOVL overlap across row
                // boundaries, and enable DEST bias caching across rows.
                desired_m_block = 2u;
            }
            for (uint32_t candidate_m_block : {8u, 4u, 2u}) {
                if (candidate_m_block > desired_m_block || candidate_m_block > max_rows_per_core) {
                    continue;
                }
                const uint64_t candidate_l1_bytes = compute_l1_bytes(candidate_m_block);
                if (candidate_l1_bytes <= effective_l1_budget_bytes) {
                    m_block_tiles = candidate_m_block;
                    l1_bytes = candidate_l1_bytes;
                    break;
                }
            }
        }
        const uint32_t a_read_rows = choose_a_read_rows(m_block_tiles);

        // Performance model per core (cycles-proportional):
        //  - matmul_block_k reuses A across up to 4..8 columns per chunk (or reuses B across `m_block_tiles`
        //    rows when `max_cols_per_core == 1`).
        //  - A-slicing + DRAM read scales with `k_tiles_per_core` and amortizes DEST sync overhead over `m_block_tiles`.
        //  - LINOVL hides GELU latency behind the pair matmuls.
        uint32_t col_chunk_size = 4u;
        if (!has_bias && !has_residual) {
            col_chunk_size = 8u;
        } else if (max_cols_per_core <= 6 && max_cols_per_core != 4) {
            col_chunk_size = 6u;
        }

        const uint32_t num_col_chunks = tt::div_up(max_cols_per_core, col_chunk_size);
        double chunk_overhead_divisor = 1.0;
        if (max_cols_per_core == 1u) {
            chunk_overhead_divisor = double(m_block_tiles);
        }
        const double matmul_work = double(num_pairs) * double(k_tiles) *
                                   (double(max_cols_per_core) + 0.35 * double(num_col_chunks) / chunk_overhead_divisor);
        const uint32_t phase1_slice_groups = tt::div_up(m_block_tiles * k_tiles_per_core, 4u);
        const double slice_work =
            double(num_slices_a) *
            (double(k_tiles_per_core) * 2.0 + 0.5 * double(phase1_slice_groups) * 4.0 / double(m_block_tiles));

        double ksplit_comm_work = 0.0;
        if (use_ksplit) {
            ksplit_comm_work = double(col_groups) * double(num_slices_a) * double(k_tiles_per_core) * 0.35;
        }

        double gelu_work = 0.0;
        if (has_gelu && !use_pack_gelu_overlap) {
            gelu_work = double(max_cols_per_core) * 10.0;
        }

        const double score = double(max_rows_per_core) * (matmul_work + slice_work + ksplit_comm_work + gelu_work);

        const bool is_better = !best.feasible || score < best_score - 1e-6 ||
                               (std::abs(score - best_score) <= 1e-6 && col_groups < best.col_groups);
        if (is_better) {
            best.feasible = true;
            best.col_groups = col_groups;
            best.row_groups = row_groups;
            best.max_cols_per_core = max_cols_per_core;
            best.min_cols_per_core = min_cols_per_core;
            best.k_tiles_per_core = k_tiles_per_core;
            best.m_block_tiles = m_block_tiles;
            best.a_read_rows = a_read_rows;
            best.use_ksplit = use_ksplit;
            best.use_pack_gelu_overlap = use_pack_gelu_overlap;
            best.overlap_chunk_cols = overlap_chunk_cols;
            best.per_batch_partition = per_batch_partition;
            best.l1_bytes = l1_bytes;
            best_score = score;
        }
    }

    return best;
}

bool OzakiMatmulDeviceOperation::should_inline_slice_b(
    const Tensor& input_tensor,
    const Tensor& weight_tensor,
    const std::optional<Tensor>& bias_tensor,
    const std::optional<Tensor>& residual_tensor,
    OzakiActivation activation,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t max_bit_sum,
    bool transpose_a,
    bool transpose_b,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    if (input_tensor.device() == nullptr || weight_tensor.dtype() != DataType::FLOAT32 ||
        input_tensor.logical_shape().rank() < 2 || weight_tensor.logical_shape().rank() < 2) {
        return false;
    }
    if (transpose_a) {
        return true;
    }

    const auto& input_shape = input_tensor.logical_shape();
    const auto& weight_shape = weight_tensor.logical_shape();
    const auto batch_info = compute_broadcast_batch_info(input_shape, weight_shape);

    const uint32_t M = input_shape[-2];
    const uint32_t K = input_shape[-1];
    const uint32_t N = resolve_logical_n(weight_shape, /*inline_slice_b=*/true, transpose_b);
    if (batch_info.total_batches == 0 || M == 0 || K == 0 || N == 0) {
        return false;
    }

    const uint32_t m_tiles = tt::div_up(M, TILE_HEIGHT);
    const uint32_t k_tiles = tt::div_up(K, TILE_WIDTH);
    const uint32_t n_tiles = tt::div_up(N, TILE_WIDTH);
    const bool per_batch_partition =
        (batch_info.b_batches > 1) || bias_has_batch_dims(bias_tensor) ||
        (batch_info.a_batches != batch_info.total_batches);

    const auto pairs = make_ozaki_pairs(num_slices_a, num_slices_b, max_bit_sum, kDefaultBitsA, kDefaultBitsB);
    const auto grid_size = input_tensor.device()->compute_with_storage_grid_size();
    uint32_t num_cores = grid_size.x * grid_size.y;
    if (sub_core_grids.has_value()) {
        num_cores = static_cast<uint32_t>(sub_core_grids->num_cores());
    }

    const MemoryConfig resolved_output_mem_config = memory_config.value_or(input_tensor.memory_config());
    const uint64_t l1_budget_bytes = compute_ozaki_l1_budget_bytes(
        input_tensor, weight_tensor, transpose_a, /*inline_slice_b=*/true, transpose_b, resolved_output_mem_config);

    const auto plan = plan_l1_resident_grid(
        batch_info.total_batches,
        m_tiles,
        k_tiles,
        n_tiles,
        num_slices_a,
        num_slices_b,
        static_cast<uint32_t>(pairs.size()),
        bias_tensor.has_value(),
        bias_is_single_row(bias_tensor),
        activation == OzakiActivation::GELU,
        residual_tensor.has_value(),
        per_batch_partition,
        num_cores,
        l1_budget_bytes);

    return !plan.feasible;
}

OzakiMatmulDeviceOperation::program_factory_t OzakiMatmulDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (operation_attributes.inline_slice_b) {
        return OzakiMatmulStreamingProgramFactory{};
    }

    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight_sliced_tensor;
    const auto batch_info = compute_broadcast_batch_info(input.logical_shape(), weight.logical_shape());

    if (!operation_attributes.transpose_a) {
        const uint32_t M = input.logical_shape()[-2];
        const uint32_t K = input.logical_shape()[-1];
        const uint32_t N = weight.logical_shape()[-1];

        const uint32_t m_tiles = tt::div_up(M, TILE_HEIGHT);
        const uint32_t k_tiles = tt::div_up(K, TILE_WIDTH);
        const uint32_t n_tiles = tt::div_up(N, TILE_WIDTH);
        const bool per_batch_partition =
            (batch_info.b_batches > 1) || bias_has_batch_dims(tensor_args.bias_tensor) ||
            (batch_info.a_batches != batch_info.total_batches);

        const auto pairs = make_ozaki_pairs(
            operation_attributes.num_slices_a,
            operation_attributes.num_slices_b,
            operation_attributes.max_bit_sum,
            kDefaultBitsA,
            kDefaultBitsB);

        const auto plan = plan_l1_resident_grid(
            batch_info.total_batches,
            m_tiles,
            k_tiles,
            n_tiles,
            operation_attributes.num_slices_a,
            operation_attributes.num_slices_b,
            static_cast<uint32_t>(pairs.size()),
            tensor_args.bias_tensor.has_value(),
            bias_is_single_row(tensor_args.bias_tensor),
            operation_attributes.activation == OzakiActivation::GELU,
            tensor_args.residual_tensor.has_value(),
            per_batch_partition,
            static_cast<uint32_t>(operation_attributes.worker_core_grid.num_cores()),
            operation_attributes.l1_budget_bytes);

        if (plan.feasible) {
            return OzakiMatmulL1ResidentProgramFactory{};
        }
    }

    return OzakiMatmulStreamingProgramFactory{};
}

ttsl::hash::hash_t OzakiMatmulDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Hash all static attributes EXCEPT `l1_budget_bytes` (which reflects live allocator state),
    // plus the selected program factory and concrete tiling plan. Unrelated L1 allocations that
    // do not change the selected plan therefore stay program-cache hits.
    const auto base_hash = ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<OzakiMatmulDeviceOperation>,
        operation_attributes.num_slices_a,
        operation_attributes.num_slices_b,
        operation_attributes.max_bit_sum,
        operation_attributes.activation,
        operation_attributes.transpose_a,
        operation_attributes.inline_slice_b,
        operation_attributes.transpose_b,
        operation_attributes.output_mem_config,
        operation_attributes.worker_core_grid,
        tensor_args);

    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight_sliced_tensor;
    const uint32_t num_cores = static_cast<uint32_t>(operation_attributes.worker_core_grid.num_cores());
    if (input.logical_shape().rank() < 2 || weight.logical_shape().rank() < 2 || num_cores == 0) {
        return base_hash;
    }

    const uint32_t logical_m = resolve_logical_m(input.logical_shape(), operation_attributes.transpose_a);
    const uint32_t logical_k = resolve_logical_k(input.logical_shape(), operation_attributes.transpose_a);
    const uint32_t logical_n =
        resolve_logical_n(weight.logical_shape(), operation_attributes.inline_slice_b, operation_attributes.transpose_b);
    if (logical_m == 0 || logical_k == 0 || logical_n == 0) {
        return base_hash;
    }

    const auto pairs = make_ozaki_pairs(
        operation_attributes.num_slices_a,
        operation_attributes.num_slices_b,
        operation_attributes.max_bit_sum,
        kDefaultBitsA,
        kDefaultBitsB);
    if (pairs.empty()) {
        return base_hash;
    }

    const auto batch_info = compute_broadcast_batch_info(input.logical_shape(), weight.logical_shape());
    if (batch_info.total_batches == 0) {
        return base_hash;
    }
    const uint32_t m_tiles = tt::div_up(logical_m, TILE_HEIGHT);
    const uint32_t k_tiles = tt::div_up(logical_k, TILE_WIDTH);
    const uint32_t n_tiles = tt::div_up(logical_n, TILE_WIDTH);
    const uint32_t num_pairs = static_cast<uint32_t>(pairs.size());
    const bool has_bias = tensor_args.bias_tensor.has_value();
    const bool bias_is_1row = bias_is_single_row(tensor_args.bias_tensor);
    const bool has_gelu = (operation_attributes.activation == OzakiActivation::GELU);
    const bool has_residual = tensor_args.residual_tensor.has_value();

    if (!operation_attributes.inline_slice_b && !operation_attributes.transpose_a) {
        const bool per_batch_partition =
            (batch_info.b_batches > 1) || bias_has_batch_dims(tensor_args.bias_tensor) ||
            (batch_info.a_batches != batch_info.total_batches);
        const auto l1_plan = plan_l1_resident_grid(
            batch_info.total_batches,
            m_tiles,
            k_tiles,
            n_tiles,
            operation_attributes.num_slices_a,
            operation_attributes.num_slices_b,
            num_pairs,
            has_bias,
            bias_is_1row,
            has_gelu,
            has_residual,
            per_batch_partition,
            num_cores,
            operation_attributes.l1_budget_bytes);
        if (l1_plan.feasible) {
            constexpr uint32_t kL1ResidentFactoryTag = 0u;
            return ttsl::hash::hash_objects_with_default_seed(
                base_hash,
                kL1ResidentFactoryTag,
                l1_plan.col_groups,
                l1_plan.row_groups,
                l1_plan.max_cols_per_core,
                l1_plan.min_cols_per_core,
                l1_plan.k_tiles_per_core,
                l1_plan.m_block_tiles,
                l1_plan.a_read_rows,
                l1_plan.use_ksplit,
                l1_plan.use_pack_gelu_overlap,
                l1_plan.overlap_chunk_cols,
                l1_plan.per_batch_partition);
        }
    }

    const uint64_t streaming_l1_budget_bytes =
        std::min<uint64_t>(kMaxStreamingL1BudgetBytes, operation_attributes.l1_budget_bytes);
    const auto stream_plan = plan_streaming_grid(
        batch_info.total_batches,
        m_tiles,
        k_tiles,
        n_tiles,
        operation_attributes.num_slices_a,
        operation_attributes.num_slices_b,
        num_pairs,
        has_bias,
        bias_is_1row,
        has_gelu,
        has_residual,
        operation_attributes.inline_slice_b,
        num_cores,
        streaming_l1_budget_bytes);
    constexpr uint32_t kStreamingFactoryTag = 1u;
    return ttsl::hash::hash_objects_with_default_seed(
        base_hash,
        kStreamingFactoryTag,
        stream_plan.feasible,
        stream_plan.m_blocks,
        stream_plan.n_blocks,
        stream_plan.m_block_tiles,
        stream_plan.n_block_tiles,
        stream_plan.k_block_tiles,
        stream_plan.k_splits,
        stream_plan.needs_k_accumulation,
        stream_plan.use_direct_l1_acc,
        stream_plan.use_dual_noc_a);
}

void OzakiMatmulDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_on_program_cache_miss(operation_attributes, tensor_args);
}

void OzakiMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input_tensor;
    const auto& weight = tensor_args.weight_sliced_tensor;

    // Device and storage checks
    TT_FATAL(
        input.storage_type() == StorageType::DEVICE && weight.storage_type() == StorageType::DEVICE,
        "ozaki_matmul: input and weight tensors must be on device");
    TT_FATAL(
        input.buffer() != nullptr && weight.buffer() != nullptr,
        "ozaki_matmul: input and weight must be allocated");
    TT_FATAL(
        weight.device() == input.device(),
        "ozaki_matmul: input and weight tensors must reside on the same device");
    TT_FATAL(
        input.device()->arch() == tt::ARCH::BLACKHOLE,
        "ozaki_matmul is only supported on Blackhole architecture, got {}",
        input.device()->arch());
    TT_FATAL(
        !input.is_sharded() && !weight.is_sharded(),
        "ozaki_matmul: sharded inputs are not currently supported");
    TT_FATAL(
        !operation_attributes.output_mem_config.is_sharded(),
        "ozaki_matmul: sharded output memory_config is not currently supported");

    // Dtype and layout checks
    TT_FATAL(
        input.dtype() == DataType::FLOAT32,
        "ozaki_matmul: input_tensor must be FLOAT32, got {}",
        input.dtype());
    if (operation_attributes.inline_slice_b) {
        TT_FATAL(
            weight.dtype() == DataType::FLOAT32,
            "ozaki_matmul: raw weight tensor must be FLOAT32 when inline_slice_b=true, got {}",
            weight.dtype());
    } else {
        TT_FATAL(
            weight.dtype() == DataType::BFLOAT16,
            "ozaki_matmul: pre-sliced weight tensor must be BFLOAT16, got {}",
            weight.dtype());
    }
    TT_FATAL(
        input.layout() == Layout::TILE && weight.layout() == Layout::TILE,
        "ozaki_matmul: inputs must be TILE_LAYOUT");
    validate_default_tile(input, "input_tensor");
    validate_default_tile(weight, "weight_tensor");

    // Shape and slice configuration checks
    const auto& input_shape = input.logical_shape();
    const auto& weight_shape = weight.logical_shape();

    TT_FATAL(input_shape.rank() >= 2 && weight_shape.rank() >= 2, "ozaki_matmul: inputs must have rank >= 2");
    TT_FATAL(
        input.logical_volume() > 0 && weight.logical_volume() > 0,
        "ozaki_matmul: zero-volume input ({}) or weight ({}) is not supported",
        input_shape,
        weight_shape);
    TT_FATAL(
        operation_attributes.num_slices_a >= 1 && operation_attributes.num_slices_a <= kMaxSlicesA,
        "ozaki_matmul: num_slices_a must be in [1, {}], got {}",
        kMaxSlicesA,
        operation_attributes.num_slices_a);
    TT_FATAL(
        operation_attributes.num_slices_b >= 1 && operation_attributes.num_slices_b <= kMaxSlicesB,
        "ozaki_matmul: num_slices_b must be in [1, {}], got {}",
        kMaxSlicesB,
        operation_attributes.num_slices_b);

    const uint32_t M = resolve_logical_m(input_shape, operation_attributes.transpose_a);
    const uint32_t K = resolve_logical_k(input_shape, operation_attributes.transpose_a);
    const uint32_t N =
        resolve_logical_n(weight_shape, operation_attributes.inline_slice_b, operation_attributes.transpose_b);
    const uint32_t k_tiles = tt::div_up(K, TILE_WIDTH);

    TT_FATAL(M > 0 && K > 0 && N > 0, "ozaki_matmul: M, K, N must be > 0");
    if (operation_attributes.inline_slice_b) {
        uint32_t raw_weight_k = weight_shape[-2];
        if (operation_attributes.transpose_b) {
            raw_weight_k = weight_shape[-1];
        }
        TT_FATAL(
            raw_weight_k == K,
            "ozaki_matmul: raw weight K dimension ({}) does not match input K ({})",
            raw_weight_k,
            K);
    } else {
        const uint32_t expected_weight_rows = operation_attributes.num_slices_b * k_tiles * TILE_HEIGHT;
        TT_FATAL(
            weight_shape[-2] == expected_weight_rows,
            "ozaki_matmul: pre-sliced weight height {} does not match num_slices_b ({}) * ceil32(K) ({}) = {}",
            weight_shape[-2],
            operation_attributes.num_slices_b,
            k_tiles * TILE_HEIGHT,
            expected_weight_rows);
    }

    const auto pairs = make_ozaki_pairs(
        operation_attributes.num_slices_a,
        operation_attributes.num_slices_b,
        operation_attributes.max_bit_sum,
        kDefaultBitsA,
        kDefaultBitsB);
    TT_FATAL(
        !pairs.empty() && pairs.size() <= kMaxPairs,
        "ozaki_matmul: active slice pairs ({}) must be in [1, {}]",
        pairs.size(),
        kMaxPairs);

    const auto batch_info = compute_broadcast_batch_info(input_shape, weight_shape);

    // Optional bias checks
    if (tensor_args.bias_tensor.has_value()) {
        const auto& bias = tensor_args.bias_tensor.value();
        TT_FATAL(
            bias.storage_type() == StorageType::DEVICE && bias.buffer() != nullptr,
            "ozaki_matmul: bias must be on device");
        TT_FATAL(
            bias.device() == input.device(),
            "ozaki_matmul: bias tensor must reside on the same device as input_tensor");
        TT_FATAL(!bias.is_sharded(), "ozaki_matmul: sharded bias is not supported");
        TT_FATAL(bias.dtype() == DataType::FLOAT32, "ozaki_matmul: bias must be FLOAT32, got {}", bias.dtype());
        TT_FATAL(bias.layout() == Layout::TILE, "ozaki_matmul: bias must be TILE_LAYOUT");
        validate_default_tile(bias, "bias_tensor");

        const auto& bias_shape = bias.logical_shape();
        TT_FATAL(bias_shape.rank() >= 1, "ozaki_matmul: bias rank must be >= 1");
        TT_FATAL(bias_shape[-1] == N, "ozaki_matmul: bias last dim ({}) must match N ({})", bias_shape[-1], N);

        if (bias_shape.rank() >= 2) {
            // Height 1 is broadcast on-device across all M rows; height 32 is accepted as a pre-broadcast
            // row bias tile whose 32 rows must be identical (added to every M tile without on-device broadcast).
            TT_FATAL(
                bias_shape[-2] == 1 || bias_shape[-2] == TILE_HEIGHT,
                "ozaki_matmul: bias height ({}) must be 1 (row bias) or 32 (pre-broadcast identical-row bias)",
                bias_shape[-2]);
        }

        // Validate broadcastability of bias leading dims against output batch dims.
        if (bias_shape.rank() > 2) {
            const uint32_t bias_batch_rank = bias_shape.rank() - 2;
            TT_FATAL(
                bias_batch_rank <= batch_info.leading_shape.size(),
                "ozaki_matmul: bias batch rank ({}) exceeds output batch rank ({})",
                bias_batch_rank,
                batch_info.leading_shape.size());

            const uint32_t batch_dim_offset =
                static_cast<uint32_t>(batch_info.leading_shape.size()) - bias_batch_rank;
            for (uint32_t dim = 0; dim < bias_batch_rank; ++dim) {
                const uint32_t bias_dim = bias_shape[dim];
                const uint32_t output_dim = batch_info.leading_shape[batch_dim_offset + dim];
                TT_FATAL(
                    bias_dim == 1 || bias_dim == output_dim,
                    "ozaki_matmul: bias batch dim {} ({}) is not broadcastable to output batch dim ({})",
                    dim,
                    bias_dim,
                    output_dim);
            }
        }
    }

    // Optional residual checks
    if (tensor_args.residual_tensor.has_value()) {
        const auto& residual = tensor_args.residual_tensor.value();
        TT_FATAL(
            residual.storage_type() == StorageType::DEVICE && residual.buffer() != nullptr,
            "ozaki_matmul: residual must be on device");
        TT_FATAL(
            residual.device() == input.device(),
            "ozaki_matmul: residual tensor must reside on the same device as input_tensor");
        TT_FATAL(!residual.is_sharded(), "ozaki_matmul: sharded residual is not supported");
        TT_FATAL(
            residual.dtype() == DataType::FLOAT32,
            "ozaki_matmul: residual must be FLOAT32, got {}",
            residual.dtype());
        TT_FATAL(residual.layout() == Layout::TILE, "ozaki_matmul: residual must be TILE_LAYOUT");
        validate_default_tile(residual, "residual_tensor");

        const auto output_spec = compute_output_specs(operation_attributes, tensor_args);
        TT_FATAL(
            residual.logical_shape() == output_spec.logical_shape(),
            "ozaki_matmul: residual shape {} must match output shape {}",
            residual.logical_shape(),
            output_spec.logical_shape());
    }

    // Core grid check
    TT_FATAL(
        operation_attributes.worker_core_grid.num_cores() > 0,
        "ozaki_matmul: worker core grid must contain at least 1 core");
}

OzakiMatmulDeviceOperation::spec_return_value_t OzakiMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_shape = tensor_args.input_tensor.logical_shape();
    const auto& weight_shape = tensor_args.weight_sliced_tensor.logical_shape();
    const auto batch_info = compute_broadcast_batch_info(input_shape, weight_shape);

    ttsl::SmallVector<uint32_t> out_dims;
    out_dims.reserve(batch_info.leading_shape.size() + 2);
    for (uint32_t batch_dim : batch_info.leading_shape) {
        out_dims.push_back(batch_dim);
    }
    out_dims.push_back(resolve_logical_m(input_shape, operation_attributes.transpose_a));
    out_dims.push_back(
        resolve_logical_n(weight_shape, operation_attributes.inline_slice_b, operation_attributes.transpose_b));

    return tt::tt_metal::TensorSpec(
        ttnn::Shape(out_dims),
        tt::tt_metal::TensorLayout(
            DataType::FLOAT32,
            tt::tt_metal::PageConfig(Layout::TILE),
            operation_attributes.output_mem_config));
}

OzakiMatmulDeviceOperation::tensor_return_value_t OzakiMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor.device());
}

std::tuple<OzakiMatmulDeviceOperation::operation_attributes_t, OzakiMatmulDeviceOperation::tensor_args_t>
OzakiMatmulDeviceOperation::invoke(
    const Tensor& input_tensor,
    const Tensor& weight_sliced_tensor,
    const std::optional<Tensor>& bias_tensor,
    const std::optional<Tensor>& residual_tensor,
    OzakiActivation activation,
    uint32_t num_slices_a,
    uint32_t num_slices_b,
    uint32_t max_bit_sum,
    bool transpose_a,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool inline_slice_b,
    bool transpose_b) {
    const auto grid_size = input_tensor.device()->compute_with_storage_grid_size();
    const CoreRangeSet default_grid(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    const CoreRangeSet resolved_grid = sub_core_grids.value_or(default_grid);
    const MemoryConfig output_mem_config = memory_config.value_or(input_tensor.memory_config());
    const uint64_t l1_budget_bytes = compute_ozaki_l1_budget_bytes(
        input_tensor, weight_sliced_tensor, transpose_a, inline_slice_b, transpose_b, output_mem_config);

    return {
        OzakiMatmulParams{
            .num_slices_a = num_slices_a,
            .num_slices_b = num_slices_b,
            .max_bit_sum = max_bit_sum,
            .activation = activation,
            .transpose_a = transpose_a,
            .inline_slice_b = inline_slice_b,
            .transpose_b = transpose_b,
            .output_mem_config = output_mem_config,
            .worker_core_grid = resolved_grid,
            .l1_budget_bytes = l1_budget_bytes,
        },
        OzakiMatmulInputs{
            .input_tensor = input_tensor,
            .weight_sliced_tensor = weight_sliced_tensor,
            .bias_tensor = bias_tensor,
            .residual_tensor = residual_tensor,
        },
    };
}

}  // namespace ttnn::operations::experimental::ozaki_matmul

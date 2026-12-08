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
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::ozaki_matmul {

namespace {

using namespace tt::constants;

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
    uint32_t num_cores) {
    L1ResidentGridPlan best{};
    best.feasible = false;

    constexpr uint64_t kL1BudgetBytes = 1'120'000;
    constexpr uint64_t kFp32TileBytes = 4096;
    constexpr uint64_t kBf16TileBytes = 2048;
    constexpr uint64_t kBfp8TileBytes = 1088;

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
            const uint32_t base_rg_per_batch = max_row_groups / total_batches;
            const uint32_t extra_rg = max_row_groups % total_batches;
            for (uint32_t b = 0; b < total_batches; ++b) {
                const uint32_t rg_b = std::min(m_tiles, base_rg_per_batch + (b < extra_rg ? 1u : 0u));
                row_groups += rg_b;
            }
            const uint32_t min_rg_per_batch = std::min(m_tiles, base_rg_per_batch);
            max_rows_per_core = tt::div_up(m_tiles, min_rg_per_batch);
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

        // Exact circular-buffer L1 memory footprint per core.
        uint64_t a_slices_buffers = 1ULL;
        if (use_ksplit) {
            a_slices_buffers = 2ULL;
        }

        uint64_t l1_bytes = 0;
        l1_bytes += 2ULL * k_tiles_per_core * kFp32TileBytes;                         // cb_input_a
        l1_bytes += uint64_t(num_slices_b) * k_tiles * max_cols_per_core * kBf16TileBytes;  // cb_weight_slices
        l1_bytes += a_slices_buffers * num_slices_a * k_tiles * kBfp8TileBytes;       // cb_a_slices_all
        l1_bytes += 4ULL * kBfp8TileBytes;                                            // cb_quantized_slice_tmp
        l1_bytes += 2ULL * max_cols_per_core * kFp32TileBytes;                        // cb_output

        if (use_ksplit) {
            l1_bytes += 2ULL * num_slices_a * k_tiles_per_core * kBfp8TileBytes;      // cb_a_slices_local
        }
        if (has_bias) {
            l1_bytes += uint64_t(max_cols_per_core) * kFp32TileBytes;                 // cb_bias_raw
            if (bias_is_single_row_flag) {
                l1_bytes += uint64_t(max_cols_per_core) * kFp32TileBytes;             // cb_bias_broadcast
            }
        }
        if (has_residual) {
            l1_bytes += 2ULL * max_cols_per_core * kFp32TileBytes;                    // cb_residual
        }

        if (l1_bytes > kL1BudgetBytes) {
            continue;
        }

        const bool use_linovl = (has_gelu && !has_residual && min_cols_per_core >= 4);
        uint32_t overlap_chunk_cols = 2u;
        if (min_cols_per_core >= 5) {
            overlap_chunk_cols = 4u;
        }

        // Performance model per core (cycles-proportional):
        //  - matmul_block_k reuses A across up to 4..8 columns per chunk (so fewer chunks & wider columns win).
        //  - A-slicing + DRAM read scales with k_tiles_per_core.
        //  - LINOVL hides GELU latency behind the pair matmuls.
        uint32_t col_chunk_size = 4u;
        if (!has_bias && !has_residual) {
            col_chunk_size = 8u;
        } else if (max_cols_per_core <= 6 && max_cols_per_core != 4) {
            col_chunk_size = 6u;
        }

        const uint32_t num_col_chunks = tt::div_up(max_cols_per_core, col_chunk_size);
        const double matmul_work =
            double(num_pairs) * double(k_tiles) * (double(max_cols_per_core) + 0.35 * double(num_col_chunks));
        const double slice_work = double(num_slices_a) * double(k_tiles_per_core) * 2.5;

        double ksplit_comm_work = 0.0;
        if (use_ksplit) {
            ksplit_comm_work = double(col_groups) * double(num_slices_a) * double(k_tiles_per_core) * 0.35;
        }

        double gelu_work = 0.0;
        if (has_gelu && !use_linovl) {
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
            best.use_ksplit = use_ksplit;
            best.use_pack_gelu_overlap = use_linovl;
            best.overlap_chunk_cols = overlap_chunk_cols;
            best.per_batch_partition = per_batch_partition;
            best.l1_bytes = l1_bytes;
            best_score = score;
        }
    }

    return best;
}

OzakiMatmulDeviceOperation::program_factory_t OzakiMatmulDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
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
            static_cast<uint32_t>(operation_attributes.worker_core_grid.num_cores()));

        if (plan.feasible) {
            return OzakiMatmulL1ResidentProgramFactory{};
        }
    }

    return OzakiMatmulStreamingProgramFactory{};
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
        input.device()->arch() == tt::ARCH::BLACKHOLE,
        "ozaki_matmul is currently implemented for Blackhole architecture");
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
    TT_FATAL(
        weight.dtype() == DataType::BFLOAT16,
        "ozaki_matmul: pre-sliced weight tensor must be BFLOAT16, got {}",
        weight.dtype());
    TT_FATAL(
        input.layout() == Layout::TILE && weight.layout() == Layout::TILE,
        "ozaki_matmul: inputs must be TILE_LAYOUT");

    // Shape and slice configuration checks
    const auto& input_shape = input.logical_shape();
    const auto& weight_shape = weight.logical_shape();

    TT_FATAL(input_shape.rank() >= 2 && weight_shape.rank() >= 2, "ozaki_matmul: inputs must have rank >= 2");
    TT_FATAL(
        operation_attributes.num_slices_a >= 1 && operation_attributes.num_slices_a <= 8,
        "ozaki_matmul: num_slices_a must be in [1, 8], got {}",
        operation_attributes.num_slices_a);
    TT_FATAL(
        operation_attributes.num_slices_b >= 1 && operation_attributes.num_slices_b <= 8,
        "ozaki_matmul: num_slices_b must be in [1, 8], got {}",
        operation_attributes.num_slices_b);

    const uint32_t M = operation_attributes.transpose_a ? input_shape[-1] : input_shape[-2];
    const uint32_t K = operation_attributes.transpose_a ? input_shape[-2] : input_shape[-1];
    const uint32_t N = weight_shape[-1];
    const uint32_t k_tiles = tt::div_up(K, TILE_WIDTH);
    const uint32_t expected_weight_rows = operation_attributes.num_slices_b * k_tiles * TILE_HEIGHT;

    TT_FATAL(M > 0 && K > 0 && N > 0, "ozaki_matmul: M, K, N must be > 0");
    TT_FATAL(
        weight_shape[-2] == expected_weight_rows,
        "ozaki_matmul: pre-sliced weight height {} does not match num_slices_b ({}) * ceil32(K) ({}) = {}",
        weight_shape[-2],
        operation_attributes.num_slices_b,
        k_tiles * TILE_HEIGHT,
        expected_weight_rows);

    const auto pairs = make_ozaki_pairs(
        operation_attributes.num_slices_a,
        operation_attributes.num_slices_b,
        operation_attributes.max_bit_sum,
        kDefaultBitsA,
        kDefaultBitsB);
    TT_FATAL(
        !pairs.empty() && pairs.size() <= 32,
        "ozaki_matmul: active slice pairs ({}) must be in [1, 32]",
        pairs.size());

    const auto batch_info = compute_broadcast_batch_info(input_shape, weight_shape);

    // Optional bias checks
    if (tensor_args.bias_tensor.has_value()) {
        const auto& bias = tensor_args.bias_tensor.value();
        TT_FATAL(
            bias.storage_type() == StorageType::DEVICE && bias.buffer() != nullptr,
            "ozaki_matmul: bias must be on device");
        TT_FATAL(!bias.is_sharded(), "ozaki_matmul: sharded bias is not supported");
        TT_FATAL(bias.dtype() == DataType::FLOAT32, "ozaki_matmul: bias must be FLOAT32, got {}", bias.dtype());
        TT_FATAL(bias.layout() == Layout::TILE, "ozaki_matmul: bias must be TILE_LAYOUT");

        const auto& bias_shape = bias.logical_shape();
        TT_FATAL(bias_shape.rank() >= 1, "ozaki_matmul: bias rank must be >= 1");
        TT_FATAL(bias_shape[-1] == N, "ozaki_matmul: bias last dim ({}) must match N ({})", bias_shape[-1], N);

        if (bias_shape.rank() >= 2) {
            TT_FATAL(
                bias_shape[-2] == 1 || bias_shape[-2] == TILE_HEIGHT,
                "ozaki_matmul: bias height ({}) must be 1 or 32",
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
        TT_FATAL(!residual.is_sharded(), "ozaki_matmul: sharded residual is not supported");
        TT_FATAL(
            residual.dtype() == DataType::FLOAT32,
            "ozaki_matmul: residual must be FLOAT32, got {}",
            residual.dtype());
        TT_FATAL(residual.layout() == Layout::TILE, "ozaki_matmul: residual must be TILE_LAYOUT");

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
    out_dims.push_back(operation_attributes.transpose_a ? input_shape[-1] : input_shape[-2]);
    out_dims.push_back(weight_shape[-1]);

    return TensorSpec(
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
    const std::optional<CoreRangeSet>& sub_core_grids) {
    const auto grid_size = input_tensor.device()->compute_with_storage_grid_size();
    const CoreRangeSet default_grid(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    const CoreRangeSet resolved_grid = sub_core_grids.value_or(default_grid);
    const MemoryConfig output_mem_config = memory_config.value_or(input_tensor.memory_config());

    return {
        OzakiMatmulParams{
            .num_slices_a = num_slices_a,
            .num_slices_b = num_slices_b,
            .max_bit_sum = max_bit_sum,
            .activation = activation,
            .transpose_a = transpose_a,
            .output_mem_config = output_mem_config,
            .worker_core_grid = resolved_grid,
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
